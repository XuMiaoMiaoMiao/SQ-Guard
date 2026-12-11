"""SO(3)-equivariant SuperFlex with anchored slots and the independent Dual-SE (the cavity-up scratch run's network).

What changes against AnchoredDualSE, and why the rest can stay:
- The voxel encoder becomes EquivariantEncoder. Its scalars feed the existing transformer as memory, so queries,
  attention, assignment logits and every scalar head (scale, shape, existence, tapering, bending, family choice,
  Dual-SE geometry) see only rotation-invariant inputs and stay invariant.
- Rotations and translations no longer come from linear heads on the queries. SlotFrames builds them from vectors:
  anchor and pooled point vectors give two axes per slot (Gram-Schmidt), and translation is the anchor plus a vector
  offset in units of the object's RMS radius. The original head code still runs; it is handed these frames where it used rot_head, quat2mat and t_head,
  so everything it derives from them (the SE flip of the last slot, the Dual-SE inner shift along its local z,
  the nested inner part) is computed exactly as before, from equivariant inputs.
- The Dual-SE cavity can start along an optional 'up' input instead of a world axis written into a bias.
  up rotates with the points, so the network stays equivariant. cavity_start='shape' drops it: then the cavity axis
  comes from the shape alone.
Vectors use the (..., 3, C) layout of vn_layers.
"""
import torch
from torch import nn
from superflex.experiments.anchor_slot.model import AnchoredDualSE, farthest_point_anchors
from superflex.experiments.dualse_matched.independent import IndependentDualSE
from .encoder import EquivariantEncoder
from .vn_layers import VNLinear, VNLinearAct, VNGate

EPS = 1e-8


def gram_schmidt(first, second):
    """Two vectors (..., 3) -> rotation (..., 3, 3) whose first column follows `first`."""
    e1 = first/(first.norm(dim=-1, keepdim=True) + EPS)
    second = second - (second*e1).sum(-1, keepdim=True)*e1
    e2 = second/(second.norm(dim=-1, keepdim=True) + EPS)
    return torch.stack([e1, e2, torch.linalg.cross(e1, e2, dim=-1)], -1)


class SlotFrames(nn.Module):
    """Equivariant rotation and translation of every slot from its invariant query.

    Each slot attends to the points with invariant weights (H heads from query and point scalars). The weights pool
    two kinds of vectors: point positions relative to the slot's anchor, and the encoder's point vectors. With the
    anchor's own vectors and two reference directions (anchor minus centroid, first anchor minus centroid) they form
    the slot's vector features; the reference directions keep a second axis defined on axisymmetric parts.

    Translation offsets are multiplied by the object's RMS radius (points to centroid). The vector features are divided
    by their per-object RMS in every VNNorm, so on their own they cannot follow the object's size: under the training
    scale augmentation (0.5 to 1.5) offsets would keep one length. The radius does not change under rotation or shift,
    so the offsets stay equivariant and now grow with the object.
    """
    def __init__(self, c_scalar=128, c_vector=42, heads=8, width=32, cavity_start='up', up_length=4.):
        super().__init__()
        if cavity_start not in ('up', 'shape'):
            raise ValueError('cavity_start must be up or shape')
        self.heads, self.cavity_start = heads, cavity_start
        self.query, self.key = nn.Linear(c_scalar, heads*width), nn.Linear(c_scalar, heads*width)
        self.point_vectors = VNLinear(c_vector, heads)
        self.mix = VNLinearAct(c_vector + 2*heads + 2, width)
        self.gate = VNGate(c_scalar, width)
        self.refine = VNLinearAct(width, width)
        self.se = VNLinear(width, 3)
        self.dual = VNLinear(width, 3)
        if cavity_start == 'up':
            # As in the cavity-up run: the cavity's raw direction starts as a constant of length 4 and its weights at
            # zero, so the start is exactly 'up'; both stay trainable. The head flips the last slot's local y and z
            # (pre_rotate_trailing_180), so the raw axis points down for the cavity to open up.
            with torch.no_grad():
                self.dual.map.weight[0].zero_()
            self.up_length = nn.Parameter(torch.tensor(float(up_length)))

    def forward(self, h, s, v, points, anchors, anchor_vectors, centre, up, bias=None):
        """bias: optional (B, H, P, N) added to the attention scores (anchor routing)."""
        b, p, _ = h.shape
        n, width = s.shape[1], self.query.out_features//self.heads
        logits = torch.einsum('bphw,bnhw->bhpn', self.query(h).view(b, p, self.heads, width),
                              self.key(s).view(b, n, self.heads, width))/width**.5
        if bias is not None:
            logits = logits + bias
        weight = logits.softmax(-1)
        relative = torch.einsum('bhpn,bnd->bpdh', weight, points) - anchors[..., None]
        pooled = torch.einsum('bhpn,bndh->bpdh', weight, self.point_vectors(v))
        radial = anchors - centre[:, None]
        first = (anchors[:, :1] - centre[:, None]).expand_as(radial)
        z = torch.cat([anchor_vectors, relative, pooled, radial[..., None], first[..., None]], -1)
        z = self.refine(self.gate(self.mix(z), h))
        se, dual = self.se(z), self.dual(z[:, -1:])
        radius = (points - centre[:, None]).pow(2).sum(-1).mean(1).sqrt()[:, None, None]
        cavity = dual[..., 0]
        if self.cavity_start == 'up':
            cavity = cavity - self.up_length*up[:, None]
        cavity_frame = gram_schmidt(cavity, dual[..., 1])[..., [1, 2, 0]]
        return dict(se_rotation=gram_schmidt(se[..., 0], se[..., 1]), se_translation=anchors + radius*se[..., 2],
                    dual_rotation=cavity_frame, dual_translation=anchors[:, -1:] + radius*dual[..., 2])


class _Pending(nn.Module):
    """Takes the place of a linear head: returns what SlotFrames computed for the current call."""
    def __init__(self, store, key):
        super().__init__()
        self.store, self.key = store, key

    def forward(self, x):
        return self.store[self.key]


class _QueuedRotations:
    """Takes the place of quat2mat. The head converts rotations twice per call, ordinary slots first and the
    Dual-SE second; each call receives the matching equivariant rotation."""
    def __init__(self, store):
        self.store = store

    def __call__(self, quaternion):
        return self.store['rotations'].pop(0)


class _EncoderOutput(nn.Module):
    """Gives SuperFlex.forward the scalars it expects as point features and keeps the whole output for SlotFrames."""
    def __init__(self, encoder):
        super().__init__()
        self.encoder = encoder
        self.last = None

    def forward(self, x):
        self.last = self.encoder(x)
        return self.last['scalar']


class EquivariantDualSE(AnchoredDualSE):
    def __init__(self, ctx, cavity_start='up', graph='dynamic', pooling='smooth'):
        super().__init__(ctx)
        # The new layers must not consume the control's initialization stream: every layer built above then has the
        # control's weights, and the random state after construction, which seeds the data loader, is the control's.
        with torch.random.fork_rng(devices=[]):
            encoder = EquivariantEncoder(out_scalar=self.emb_dims, graph=graph, pooling=pooling)
            self.point_encoder = _EncoderOutput(encoder)
            self.frames = SlotFrames(self.emb_dims, encoder.out_vector.feature.map.out_features, cavity_start=cavity_start)
        self.register_buffer('default_up', torch.tensor((0., 1., 0.)))
        store = self._store = {}
        heads = self.heads
        heads.rot_head, heads.t_head = _Pending(store, 'quaternion'), _Pending(store, 'se_translation')
        heads.independent_dual_heads['rot_head'] = _Pending(store, 'quaternion')
        heads.independent_dual_heads['t_head'] = _Pending(store, 'dual_translation_all')
        heads.quat2mat = _QueuedRotations(store)
        heads.register_forward_pre_hook(self._frames_for_heads)
        heads.register_forward_hook(self._check_rotations_used)

    def decode_point_features(self, point_features, points, partfield_features=None):
        """AnchoredDualSE's anchors, kept so SlotFrames can use the anchor points and their vectors.
        Farthest-point sampling runs in float64 for the same reason as kNN: each step takes an argmax, and in
        float32 a near-tie would be settled by rounding that differs between poses."""
        self._set_anchors(point_features, points)
        return IndependentDualSE.decode_point_features(self, point_features, points, partfield_features)

    def _set_anchors(self, point_features, points):
        index = farthest_point_anchors(points.double(), self.n_queries - 1)
        gathered = index[..., None]
        feature = torch.cat([point_features.gather(1, gathered.expand(-1, -1, self.emb_dims)),
                             point_features.mean(1, keepdim=True)], 1)
        query = self.anchor_embed(feature)
        self._anchor_query = torch.cat([query, torch.zeros_like(query[:, :1])], 1)
        self._anchor_position = torch.cat([points.gather(1, gathered.expand(-1, -1, 3)), points.mean(1, keepdim=True)], 1)
        v = self.point_encoder.last['vector']
        batch = torch.arange(v.shape[0], device=v.device)[:, None]
        self._anchor_vectors = torch.cat([v[batch, index], v.mean(1, keepdim=True)], 1)

    def forward(self, x, partfield_features=None, up=None):
        """up: (B, 3) unit vectors pointing up, rotated with x. Without it the data's own up (+y) is used."""
        self._points = x
        self._up = self.default_up.expand(x.shape[0], 3) if up is None else up
        return super().forward(x, partfield_features)

    def _frames_for_heads(self, heads, args):
        h, e = args[0], self.point_encoder.last
        frames = self.frames(h, e['scalar'], e['vector'], self._points, self._anchor_position, self._anchor_vectors,
                             e['centre'], self._up.to(h.dtype), bias=self._frame_bias())
        self._store.update(
            quaternion=h.new_zeros(h.shape[:2] + (4,)), se_translation=frames['se_translation'],
            dual_translation_all=torch.cat([frames['se_translation'][:, :-1], frames['dual_translation']], 1),
            rotations=[frames['se_rotation'], torch.cat([frames['se_rotation'][:, :-1], frames['dual_rotation']], 1)])

    def _frame_bias(self):
        """No extra attention score here; AnchorRoutedDualSE adds the anchor distance."""
        return None

    def _check_rotations_used(self, heads, args, out):
        if self._store['rotations']:
            raise RuntimeError('The head did not use both equivariant rotations')
