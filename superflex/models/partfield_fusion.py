"""Opt-in frozen-feature fusion. No clustering, labels, or extra loss is introduced."""
import torch
from torch import nn
from torch.nn import functional as F


class PartFieldFusion(nn.Module):
    def __init__(self, mode, width=128, feature_dim=448, heads=1, layers=3):
        super().__init__()
        if mode not in ('residual', 'dual_attention'):
            raise ValueError(f'Unknown fusion mode: {mode}')
        self.mode, self.feature_dim = mode, feature_dim
        self.adapter = nn.Sequential(nn.LayerNorm(feature_dim),
                                     nn.Linear(feature_dim, width), nn.GELU(),
                                     nn.Linear(width, width), nn.LayerNorm(width))
        # Zero starts from the EXACT original network (in eval mode). The gate
        # learns first; adapter/attention gradients become nonzero subsequently.
        self.memory_gate = nn.Parameter(torch.zeros(()))
        if mode == 'dual_attention':
            self.attention = nn.ModuleList([
                nn.MultiheadAttention(width, heads, batch_first=True, dropout=0.)
                for _ in range(layers)])
            self.attention_gates = nn.Parameter(torch.zeros(layers))
            self.position = nn.Linear(3, width, bias=False)
            self.assignment_query = nn.Linear(width, width)

    def encode(self, features, geometry):
        if features is None or features.shape != (*geometry.shape[:2], self.feature_dim):
            raise ValueError('PartField features must align one-to-one with input points')
        if not torch.isfinite(features).all() or torch.any(features.float().norm(dim=-1) <= 0):
            raise ValueError('Invalid/zero PartField vectors; do not silently mask points')
        return self.adapter(F.normalize(features.detach().to(geometry), dim=-1))

    def forward(self, decoder, initial, geometry, points, features):
        h = self.encode(features, geometry)
        if self.mode == 'residual':
            return decoder(initial, geometry + self.memory_gate.tanh() * h)
        if decoder.masked_attention:
            raise ValueError('Dual-stream pilot supports unmasked attention only')
        q = decoder.positional_encoding(initial.repeat(geometry.shape[0], 1, 1))
        queries, assignments = [], []
        keys = h + self.position(points.to(h))
        for i, layer in enumerate(decoder.layers):
            def cross(x):
                g = layer._mha_block(x, geometry, None, None, False)
                p = self.attention[i](x, keys, h, need_weights=False)[0]
                return g + self.attention_gates[i].tanh() * p

            # Preserve existing self/cross/FF order and weight sharing exactly.
            for kind in (('cross', 'self') if layer.swapped_attention else ('self', 'cross')):
                norm = layer.norm2 if kind == 'cross' else layer.norm1
                x = norm(q) if layer.norm_first else q
                update = cross(x) if kind == 'cross' else layer._sa_block(x, None, None, False)
                q = q + update
                if not layer.norm_first:
                    q = norm(q)
            if layer.norm_first:
                q = q + layer._ff_block(layer.norm3(q))
            else:
                q = layer.norm3(q + layer._ff_block(q))
            logits = geometry @ decoder.project_queries(q).transpose(-1, -2)[..., :-1]
            # These are actual point-to-primitive logits, NOT cross-attention maps.
            logits = logits + self.memory_gate.tanh() * (
                h @ self.assignment_query(q).transpose(-1, -2)[..., :-1])
            queries.append(q)
            assignments.append(logits)
        return queries, assignments

    def strengths(self):
        result = {'feature_assignment_or_memory_gate': float(self.memory_gate.detach().tanh())}
        if self.mode == 'dual_attention':
            result.update({f'feature_attention_gate_{i}': float(v)
                           for i, v in enumerate(self.attention_gates.detach().tanh())})
        return result
