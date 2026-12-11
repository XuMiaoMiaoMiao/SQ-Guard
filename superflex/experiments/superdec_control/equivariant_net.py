"""The main-line SO(3)-equivariant network with sixteen plain superquadrics and no Dual-SE: arm EQ1000.

It is TensorAxesDualSE (experiments/equivariant/tensor_frames.py, with the backward fixed on 2026-11-25) without the
parts that exist only for the Dual-SE slot, on SuperDec's decoder and heads:
- encoder: EquivariantEncoder, run as LeanEncoder (same arithmetic, less memory kept for backward). Its scalars are
  the decoder's memory, so the queries, the attention, the assignment logits and the scale, shape and existence heads
  see rotation-invariant inputs only;
- slots: sixteen farthest-point anchors (float64 search, starting at the point farthest from the centroid); each slot
  query gets the anchor's point feature through anchor_embed, added after the positional encoding as in the anchored
  network; the decoder's extra 17th token is left as SuperDec has it;
- anchor routing: -beta |p - a_k|^2 / r^2 (r the cloud's RMS radius) in the assignment logits, the cross-attention
  and the frame attention, one free beta each (one per frame head), starting at 1 (routing.py);
- translation: SlotFrames' construction (model.py): invariant attention pools point positions relative to the anchor
  and the encoder's point vectors; with the anchor's vectors and two reference directions (anchor minus centroid,
  first anchor minus centroid) they give one vector offset, and translation = anchor + RMS radius x offset;
- rotation: tensor_frames (local z from the eigenvector of a learned second-order tensor whose eigenvalue stands
  apart, in-plane angle in closed form from the block's points, signs from third moments), then a learned residual
  rotation from the query, starting at identity; the tensor is weighted by the slot's assignment (softmax of the
  logits, as a constant), exactly as TensorAxesDualSE.
Removed against the main line: the Dual-SE slot and its heads, the 'up' input, the family choice, tapering and
bending (plain superquadrics, as SuperDec). SlotFrames' two rotation vectors are not built, since the tensor gives
the rotation (in TensorAxesDualSE they were computed and went unused).

Initial weights. SuperDec.__init__ runs first and unchanged, so the decoder, project_queries and the scale, shape and
existence heads start with exactly SD1000's weights. All new layers are built from a forked random stream, so the
random state after construction (which seeds nothing else here, but is checked) is SD1000's too. SuperDec's voxel
encoder and its rotation and translation heads are deleted: they would get no gradient.

Only the last decoder layer's queries reach the heads and the loss (SuperDec computes all three and returns the
last); the earlier layers' frames are not built, which changes no output and no gradient.
"""
import math

import torch
from torch import nn

from superflex.experiments.anchor_slot.model import farthest_point_anchors
from superflex.experiments.equivariant.encoder import EquivariantEncoder
from superflex.experiments.equivariant.lean import LeanEncoder
from superflex.experiments.equivariant.tensor_frames import tensor_frames, quaternion_matrix
from superflex.experiments.equivariant.vn_layers import VNLinear, VNLinearAct, VNGate
from .official_net import SuperDec

EPS = 1e-8
BETA_START = 1.


class SlotTranslation(nn.Module):
    """SlotFrames (experiments/equivariant/model.py) for ordinary slots, translation only."""

    def __init__(self, c_scalar=128, c_vector=42, heads=8, width=32):
        super().__init__()
        self.heads = heads
        self.query, self.key = nn.Linear(c_scalar, heads*width), nn.Linear(c_scalar, heads*width)
        self.point_vectors = VNLinear(c_vector, heads)
        self.mix = VNLinearAct(c_vector + 2*heads + 2, width)
        self.gate = VNGate(c_scalar, width)
        self.refine = VNLinearAct(width, width)
        self.offset = VNLinear(width, 1)

    def forward(self, h, s, v, points, anchors, anchor_vectors, centre, bias):
        """h (B,P,C) slot queries, s (B,N,C) point scalars, v (B,N,3,Cv) point vectors, bias (B,H,P,N)."""
        b, p, _ = h.shape
        n, width = s.shape[1], self.query.out_features//self.heads
        logits = torch.einsum('bphw,bnhw->bhpn', self.query(h).view(b, p, self.heads, width),
                              self.key(s).view(b, n, self.heads, width))/width**.5
        weight = (logits + bias).softmax(-1)
        relative = torch.einsum('bhpn,bnd->bpdh', weight, points) - anchors[..., None]
        pooled = torch.einsum('bhpn,bndh->bpdh', weight, self.point_vectors(v))
        radial = anchors - centre[:, None]
        first = (anchors[:, :1] - centre[:, None]).expand_as(radial)
        z = torch.cat([anchor_vectors, relative, pooled, radial[..., None], first[..., None]], -1)
        offset = self.offset(self.refine(self.gate(self.mix(z), h)))[..., 0]                      # (B, P, 3)
        radius = (points - centre[:, None]).pow(2).sum(-1).mean(1).sqrt()[:, None, None]
        return anchors + radius*offset


class EquivariantTensorSE(SuperDec):
    def __init__(self, ctx, beta_start=BETA_START):
        super().__init__(ctx)
        if self.layers.masked_attention:
            raise ValueError('Anchor routing adds a float memory mask; masked attention is not supported')
        d = self.emb_dims
        del self.point_encoder, self.heads.rot_head, self.heads.t_head
        with torch.random.fork_rng(devices=[]):
            encoder = EquivariantEncoder(out_scalar=d, graph='dynamic', pooling='smooth')
            encoder.__class__ = LeanEncoder
            self.encoder = encoder
            channels = encoder.out_vector.feature.map.out_features
            self.frames = SlotTranslation(d, channels)
            self.anchor_embed = nn.Linear(d, d)
            self.tensor_head = nn.Linear(d, channels + 1)
            self.residual_rotation = nn.Linear(d, 4)
        with torch.no_grad():
            # TensorAxesDualSE's start: a ~ 0, b = 1 (the tensor is the block's covariance), residual = identity.
            self.tensor_head.weight.mul_(.01)
            self.tensor_head.bias.zero_()
            self.tensor_head.bias[channels] = 1.
            self.residual_rotation.weight.zero_()
            self.residual_rotation.bias.copy_(torch.tensor((1., 0., 0., 0.)))
        self.beta_assignment = nn.Parameter(torch.tensor(float(beta_start)))
        self.beta_attention = nn.Parameter(torch.tensor(float(beta_start)))
        self.beta_frames = nn.Parameter(torch.full((self.frames.heads,), float(beta_start)))

    def forward(self, x):
        e = self.encoder(x)
        memory, vectors = e['scalar'], e['vector']
        b, n = memory.shape[:2]
        index = farthest_point_anchors(x.double(), self.n_queries)                                  # (B, 16)
        gathered = index[..., None]
        anchors = x.gather(1, gathered.expand(-1, -1, 3))
        anchor_vectors = vectors[torch.arange(b, device=x.device)[:, None], index]
        query = self.anchor_embed(memory.gather(1, gathered.expand(-1, -1, self.emb_dims)))
        query = torch.cat([query, torch.zeros_like(query[:, :1])], 1)                              # token 17 unchanged
        radius = (x - x.mean(1, keepdim=True)).pow(2).sum(-1).mean(1).clamp_min(EPS)
        distance = (x[:, None] - anchors[:, :, None]).pow(2).sum(-1)/radius[:, None, None]          # (B, 16, N)

        # TransformerDecoder.forward (masked attention off) with the distance terms.
        layers = self.layers
        heads = layers.layers[0].multihead_attn.num_heads
        attention = torch.cat([-self.beta_attention*distance, distance.new_zeros(b, 1, n)], 1).repeat_interleave(heads, 0)
        bias = (-self.beta_assignment*distance).transpose(1, 2)                                     # (B, N, 16)
        output = layers.positional_encoding(self.init_queries.repeat(b, 1, 1)) + query
        for layer in layers.layers:
            output = layer(output, memory, memory_mask=attention)
            logits = memory @ layers.project_queries(output).transpose(-1, -2)[..., :-1] + bias

        h = output[:, :-1]
        assign = torch.softmax(logits, dim=2)
        translation = self.frames(h, memory, vectors, x, anchors, anchor_vectors, e['centre'],
                                  -self.beta_frames.view(1, -1, 1, 1)*distance[:, None])
        frame = tensor_frames(x, vectors, assign.detach(), self.tensor_head(h))
        rotation = frame @ quaternion_matrix(self.residual_rotation(h))
        heads = self.heads
        return {'scale': heads.scale_activation(heads.scale_head(h)),
                'shape': heads.shape_activation(heads.shape_head(h)),
                'rotate': rotation, 'trans': translation,
                'exist': heads.exist_activation(heads.exist_head(h)),
                'assign_matrix': assign}
