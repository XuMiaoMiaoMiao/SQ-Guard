"""CPU-testable geometry adapter for the exact Task1 initialized head."""
import torch
from superflex.models.heads import SuperFlexHead


class MatchedHead(SuperFlexHead):
    def forward(self, x):
        out = super().forward(x)
        raw = self.dualse_geometry_head(x[:, -1:])
        xy = .55 + .43 * raw[..., :2].sigmoid()
        bottom = .03 + .42 * raw[..., 2:3].sigmoid()
        protrusion = .03 + .57 * raw[..., 3:4].sigmoid()
        scale = out['scale'][:, -1:]
        inner = scale * torch.cat((xy, 1 - bottom + protrusion), -1)
        shift = scale[..., 2:3] * (bottom + protrusion) * out['rotate'][:, -1:, :, 2]
        # Raw shared shape-head weights are interpreted in the SE range.
        # Like Task1's SP candidate, Dual-SE has tapering but NO bending.
        # Ordinary SE candidates keep their original bending unchanged.
        out.update(
            dualse_outer_top=.03 + 1.87 * raw[..., 4].sigmoid(),
            dualse_inner_scale=inner,
            dualse_inner_trans=out['trans'][:, -1:] + shift,
            dualse_inner_shape=torch.stack((.1 + 1.8 * raw[..., 5].sigmoid(),
                                           out['family_se_shape'][..., 1]), -1),
            dualse_inner_top=.03 + 1.87 * raw[..., 6].sigmoid(),
            dualse_revision=torch.ones((), dtype=torch.int64, device=x.device),
        )
        out['negative_scale_ratio'] = inner / scale
        # Fail closed in legacy SP mesh/occupancy exporters.
        out['primitive_type'] = out['primitive_type'].clone()
        out['primitive_type'][:, -1] = 2
        return out
