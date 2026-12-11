"""EQ1000's network with every primitive's sizes and exponents read in the primitive's own frame (arm FR600).

Why. EquivariantTensorSE builds a primitive's frame from its points (tensor_frames: z is the eigenvector of a learned
tensor whose eigenvalue stands apart, which is the long axis of a rod and the normal of a plate; x is the larger
in-plane spread) but predicts its three sizes and two exponents from the slot's invariant query alone. The query does
not see the frame, so it cannot know which axis the rule made z. Local measurements on EQ1000 at epoch 550 (2026-11-30
night, outputs/SO3_RootFix_20261130): the best permutation of the three sizes is not the identity for 16% of the
primitives (SuperDec's network: 4%); primitives are rounder than the points they own; with the grouping held fixed,
refitting the sizes alone raises IoU from 49.7 to 56.5 (SuperDec's network: +0.5).

What (the principle of Invariant Slot Attention, Biza et al., ICML 2023: describe each slot's inputs in the slot's own
reference frame and decode there). For slot k with frame R_k and centre t_k, the points in that frame,
l_nk = R_k^T (p_n - t_k) / r (r the object's RMS radius), do not change when the input turns. A shared point MLP reads
[l, l^2, |l|] together with the point's invariant encoder scalars; the slot's assignment (as a constant, as
tensor_frames takes it) averages them into one vector g_k; a linear layer of [g_k, h_k] adds a correction to the size
and exponent pre-activations. Axis j's size then comes from what lies along axis j of the frame.

Start: the last layer is zero, so every output equals EquivariantTensorSE's for the same weights (checked locally,
difference 0). The new layers are built from a forked random stream. Turning the input turns centres and frames and
leaves sizes, exponents, existence and assignment unchanged (float32 rounding). 18,762 new parameters.

Frame rule (2026-12-03, package GatedFrames_MeluXina_20261203): the configuration key superdec.frames chooses how each
primitive's frame is built. 'moment' (the default, and every earlier configuration, which has no such key) is
tensor_frames, unchanged. 'gated' is gated_tensor_frames (equivariant/gated_frames.py): the same tensor and main axis,
with the in-plane direction taken from the learned tensor wherever the section is elongated and from the fourth moment
only near square sections, blended smoothly. No parameter depends on the rule.
"""
import torch
from torch import nn

from superflex.experiments.anchor_slot.model import farthest_point_anchors
from superflex.experiments.equivariant.tensor_frames import tensor_frames, quaternion_matrix
from superflex.experiments.equivariant.gated_frames import gated_tensor_frames
from .equivariant_net import EquivariantTensorSE

EPS = 1e-8
# Speed switch (2026-12-01 night, outputs/EQ_Speed_20261201/round3); the default keeps the sealed behaviour.
# COMPILE = True: FrameReadout.forward runs through torch.compile (fused kernels; results differ by rounding order only).
#   The compiled wrapper lives outside the module tree, so parameters and state dicts are unchanged.
COMPILE = False


class FrameReadout(nn.Module):
    """Per-slot correction of the size (3) and exponent (2) pre-activations from the slot's points in its own frame."""

    def __init__(self, c_scalar=128, width=64):
        super().__init__()
        self.local = nn.Linear(9, width)
        self.point = nn.Linear(c_scalar, width, bias=False)
        self.mlp = nn.Sequential(nn.ReLU(), nn.Linear(width, width), nn.ReLU(), nn.Linear(width, width), nn.ReLU())
        self.out = nn.Linear(width + c_scalar, 5)
        with torch.no_grad():
            self.out.weight.zero_()
            self.out.bias.zero_()

    def forward(self, h, scalars, points, trans, rotate, weight):
        """h (B,P,C) slot queries, scalars (B,N,C), points (B,N,3), trans (B,P,3), rotate (B,P,3,3), weight (B,N,P)."""
        radius = (points - points.mean(1, keepdim=True)).pow(2).sum(-1).mean(1).clamp_min(EPS).sqrt()
        local = torch.einsum('bpij,bnpi->bnpj', rotate, points[:, :, None] - trans[:, None])/radius[:, None, None, None]
        z = self.local(torch.cat([local, local**2, local.abs()], -1)) + self.point(scalars)[:, :, None]
        z = self.mlp(z)                                                                          # (B, N, P, W)
        w = weight/weight.sum(1, keepdim=True).clamp_min(EPS)
        g = torch.einsum('bnp,bnpw->bpw', w, z)
        return self.out(torch.cat([g, h], -1))


FRAME_RULES = {'moment': tensor_frames, 'gated': gated_tensor_frames}


class FrameReadoutSE(EquivariantTensorSE):
    def __init__(self, ctx, **kwargs):
        super().__init__(ctx, **kwargs)
        with torch.random.fork_rng(devices=[]):
            self.readout = FrameReadout(self.emb_dims)
        self.frame_rule = ctx.get('frames', 'moment')
        if self.frame_rule not in FRAME_RULES:
            raise ValueError('superdec.frames must be one of %s' % sorted(FRAME_RULES))

    def forward(self, x):
        # EquivariantTensorSE.forward unchanged up to the heads.
        e = self.encoder(x)
        memory, vectors = e['scalar'], e['vector']
        b, n = memory.shape[:2]
        index = farthest_point_anchors(x.double(), self.n_queries)
        gathered = index[..., None]
        anchors = x.gather(1, gathered.expand(-1, -1, 3))
        anchor_vectors = vectors[torch.arange(b, device=x.device)[:, None], index]
        query = self.anchor_embed(memory.gather(1, gathered.expand(-1, -1, self.emb_dims)))
        query = torch.cat([query, torch.zeros_like(query[:, :1])], 1)
        radius = (x - x.mean(1, keepdim=True)).pow(2).sum(-1).mean(1).clamp_min(EPS)
        distance = (x[:, None] - anchors[:, :, None]).pow(2).sum(-1)/radius[:, None, None]
        layers = self.layers
        heads = layers.layers[0].multihead_attn.num_heads
        attention = torch.cat([-self.beta_attention*distance, distance.new_zeros(b, 1, n)], 1).repeat_interleave(heads, 0)
        bias = (-self.beta_assignment*distance).transpose(1, 2)
        output = layers.positional_encoding(self.init_queries.repeat(b, 1, 1)) + query
        for layer in layers.layers:
            output = layer(output, memory, memory_mask=attention)
            logits = memory @ layers.project_queries(output).transpose(-1, -2)[..., :-1] + bias
        h = output[:, :-1]
        assign = torch.softmax(logits, dim=2)
        translation = self.frames(h, memory, vectors, x, anchors, anchor_vectors, e['centre'],
                                  -self.beta_frames.view(1, -1, 1, 1)*distance[:, None])
        frame = FRAME_RULES[self.frame_rule](x, vectors, assign.detach(), self.tensor_head(h))
        rotation = frame @ quaternion_matrix(self.residual_rotation(h))
        # The one change: sizes and exponents read in each primitive's own frame.
        readout = self.readout
        if COMPILE:
            cache = self.__dict__.setdefault('_compiled_readout', {})
            if 'fn' not in cache:
                cache['fn'] = torch.compile(self.readout)
            readout = cache['fn']
        delta = readout(h, memory, x, translation, rotation, assign.detach())
        hd = self.heads
        return {'scale': hd.scale_activation(hd.scale_head(h) + delta[..., :3]),
                'shape': hd.shape_activation(hd.shape_head(h) + delta[..., 3:]),
                'rotate': rotation, 'trans': translation,
                'exist': hd.exist_activation(hd.exist_head(h)),
                'assign_matrix': assign}
