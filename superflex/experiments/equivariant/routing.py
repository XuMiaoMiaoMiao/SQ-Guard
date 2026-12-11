"""Anchor routing: the equivariant network with the point-to-anchor distance in its point scores (fix of 2026-11-04).

Why. On an exactly symmetric object a point and its symmetric image have the same invariant scalars, and everything
that scored points from scalars alone gave both the same weights: the assignment logits, the transformer's
cross-attention and SlotFrames' attention. The anchors separated the slots' positions (anchor plus offset) but not the
points each slot owns, and the surface loss weights every point-to-primitive distance by that assignment. On an exact
4-fold copy of a table, untrained: slot centres up to 0.82 from their 90-degree images (object radius 0.79), while
the assignment rows of a point and its image agreed to 2e-14. A slot sitting on one leg paid for all four.

What. Point i gets the extra score -beta*|p_i - a_k|^2/r^2 for an ordinary slot k (anchor a_k from farthest point
sampling; r the cloud's RMS radius), in the same three places:
- the assignment logits, which the loss, the gates and the exported segmentation read;
- the transformer's cross-attention, as an additive memory mask;
- SlotFrames' attention, one beta per head.
Distances and r do not change under rotation or shift, so the network stays equivariant. Each beta is a free
parameter starting at BETA_START and builds no random numbers, so all other initial tensors stay the control's.
The Dual-SE slot (anchor at the centroid) and the decoder's extra 17th token get no distance in either attention. In
the assignment the Dual-SE slot gets the log-mean-exp of the ordinary slots' terms: the distance then decides which
ordinary slot takes a point, not how much goes to the Dual-SE slot (exactly so when the ordinary logits are equal).
"""
import math
import torch
from torch import nn
from .model import EquivariantDualSE

BETA_START = 1.
EPS = 1e-8


class AnchorRouting(nn.Module):
    """The three weights of the distance term."""
    def __init__(self, frame_heads, start=BETA_START):
        super().__init__()
        self.assignment = nn.Parameter(torch.tensor(float(start)))
        self.attention = nn.Parameter(torch.tensor(float(start)))
        self.frames = nn.Parameter(torch.full((frame_heads,), float(start)))


class AnchorRoutedDualSE(EquivariantDualSE):
    def __init__(self, ctx, cavity_start='up', graph='dynamic', pooling='smooth', beta_start=BETA_START):
        super().__init__(ctx, cavity_start=cavity_start, graph=graph, pooling=pooling)
        if self.layers.masked_attention:
            raise ValueError('Anchor routing adds a float memory mask; masked attention is not supported')
        self.routing = AnchorRouting(self.frames.heads, beta_start)

    def decode_point_features(self, point_features, points, partfield_features=None):
        if partfield_features is not None:
            raise ValueError('This model has no PartField fusion branch')
        self._set_anchors(point_features, points)
        anchors = self._anchor_position[:, :-1]
        radius = (points - points.mean(1, keepdim=True)).pow(2).sum(-1).mean(1).clamp_min(EPS)
        self._distance = (points[:, None] - anchors[:, :, None]).pow(2).sum(-1)/radius[:, None, None]   # (B, 15, N)
        return self._decode(point_features)

    def _decode(self, memory):
        """TransformerDecoder.forward with the distance terms (masked attention is off in this recipe)."""
        layers, distance = self.layers, self._distance
        b, n = memory.shape[:2]
        heads = layers.layers[0].multihead_attn.num_heads
        rest = distance.new_zeros(b, layers.max_len + 1 - distance.shape[1], n)
        attention = torch.cat([-self.routing.attention*distance, rest], 1).repeat_interleave(heads, 0)
        ordinary = -self.routing.assignment*distance
        dual = torch.logsumexp(ordinary, 1, keepdim=True) - math.log(ordinary.shape[1])
        assignment = torch.cat([ordinary, dual], 1).transpose(1, 2)                                    # (B, N, 16)
        output = layers.positional_encoding(self.init_queries.repeat(b, 1, 1))
        outputs, assignments = [], []
        for layer in layers.layers:
            output = layer(output, memory, memory_mask=attention)
            queries = layers.project_queries(output)
            assignments.append(memory @ queries.transpose(-1, -2)[..., :-1] + assignment)
            outputs.append(output)
        return outputs, assignments

    def _frame_bias(self):
        ordinary = -self.routing.frames.view(1, -1, 1, 1)*self._distance[:, None]                       # (B, H, 15, N)
        return torch.cat([ordinary, ordinary.new_zeros(ordinary.shape[:2] + (1, ordinary.shape[-1]))], 2)
