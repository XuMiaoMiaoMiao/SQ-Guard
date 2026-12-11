"""Anchored slots on the HI078 network (arm A1 of the anchor pilot). No equivariance yet.

Slots keep their rank encoding, so the query tensor of A0 is untouched. What changes is that each
slot also receives the feature of one input point and predicts its translation as an offset from
that point. Fifteen anchors come from farthest point sampling; slot 16 uses the centroid.
"""
import torch
from torch import nn
from superflex.experiments.dualse_matched.independent import IndependentDualSE


@torch.no_grad()
def farthest_point_anchors(points, count):
    """(B,N,3) -> (B,count) indices. Starts at the point farthest from the centroid."""
    batch = torch.arange(points.shape[0], device=points.device)
    index = torch.linalg.vector_norm(points - points.mean(1, keepdim=True), dim=-1).argmax(1)
    chosen = [index]
    distance = torch.linalg.vector_norm(points - points[batch, index][:, None], dim=-1)
    for _ in range(count - 1):
        index = distance.argmax(1)
        chosen.append(index)
        distance = torch.minimum(distance, torch.linalg.vector_norm(points - points[batch, index][:, None], dim=-1))
    return torch.stack(chosen, 1)


class AnchoredDualSE(IndependentDualSE):
    def __init__(self, ctx):
        super().__init__(ctx)
        # The new layer must not consume the shared initialization stream of A0.
        with torch.random.fork_rng(devices=[]):
            self.anchor_embed = nn.Linear(self.emb_dims, self.emb_dims)
        self._anchor_query = self._anchor_position = None
        self.layers.positional_encoding.register_forward_hook(lambda m, i, o: o + self._anchor_query)
        offset = lambda m, i, o: o + self._anchor_position
        self.heads.t_head.register_forward_hook(offset)
        self.heads.independent_dual_heads['t_head'].register_forward_hook(offset)

    def decode_point_features(self, point_features, points, partfield_features=None):
        index = farthest_point_anchors(points, self.n_queries - 1)[..., None]
        feature = torch.cat([point_features.gather(1, index.expand(-1, -1, self.emb_dims)),
                             point_features.mean(1, keepdim=True)], 1)
        query = self.anchor_embed(feature)
        self._anchor_query = torch.cat([query, torch.zeros_like(query[:, :1])], 1)   # token 17 stays as in A0
        self._anchor_position = torch.cat([points.gather(1, index.expand(-1, -1, 3)), points.mean(1, keepdim=True)], 1)
        return super().decode_point_features(point_features, points, partfield_features)
