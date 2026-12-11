"""New 500-sample radial baseline and SuperDec squared-Chamfer surface arm.

This module changes no archived run. Both new arms use the same new sampler,
the same legacy warmup, and unchanged occupancy/selector/containment settings.
Only the SuperDec surface arm uses unnormalised squared Euclidean distances
and existence-only reverse aggregation. This is a surface-term adaptation,
not a claim to reproduce the complete SuperDec model/training procedure.
"""
import torch

from superflex.experiments.dualse_matched.loss import MatchedLoss
from superflex.experiments.dualse_matched.geometry import distances, dual_constraint
from .sampling import SuperDecBoundarySampler
from .distances import squared_bidirectional_distances


def safe_sqrt(value):
    # torch.sqrt(0) has infinite derivative; zero distance gets zero subgradient.
    return torch.where(value > 0, value.clamp_min(1e-20).sqrt(), torch.zeros_like(value))


class SuperDecSamplingLoss(MatchedLoss):
    def __init__(self, cfg):
        self.surface_mode = str(cfg.surface_mode)
        if self.surface_mode not in ('radial', 'superdec_squared_chamfer'):
            raise ValueError('Unknown surface_mode')
        super().__init__(cfg, 'radial' if self.surface_mode == 'radial' else 'bidir')
        self.sampler = SuperDecBoundarySampler(self.n_surface_samples)
        self.primitive_chunk_size = int(getattr(cfg, 'nn_primitive_chunk_size', 4))
        self.containment_samples = int(getattr(cfg, 'containment_samples', 4096))
        if self.primitive_chunk_size < 1:
            raise ValueError('nn_primitive_chunk_size must be positive')
        if self.containment_samples < 32 or self.containment_samples % 16:
            raise ValueError('Containment retains a valid legacy quadrature budget')
        if self.surface_mode == 'superdec_squared_chamfer':
            if self.w_surface != 1. or self.lambda_support != 1.:
                raise ValueError('SuperDec w_cd=1 requires unit surface/support weights')

    def _surface_support_weights(self, detached_usage, effective_gate):
        if self.surface_mode == 'superdec_squared_chamfer':
            # SuperDec: sum_m(existence_m * mean_s d^2) / (sum_m existence_m + eps).
            return effective_gate / (effective_gate.sum(-1, keepdim=True) + 1e-6)
        return super()._surface_support_weights(detached_usage, effective_gate)

    def _prepare_geometry_costs(self, points, out):
        diagonal = torch.linalg.vector_norm(points.amax(1)-points.amin(1), dim=-1).clamp_min(self.eps)
        p = self._family_probability(out)
        warmup = self.training and self.current_epoch < self.warmup_epochs
        self._containment_cache = dual_constraint(
            out, self.containment_samples, diagonal, self._robust_containment)
        samples = self.sampler(out)
        f2, b2 = squared_bidirectional_distances(
            points, torch.cat((samples.se, samples.dual), 1),
            primitive_chunk_size=self.primitive_chunk_size,
            compute_forward=(self.surface_mode == 'superdec_squared_chamfer' or warmup))
        self._sampling_metrics = dict(
            sampler_superdec_equal_distance=1.,
            surface_samples_per_candidate=float(self.n_surface_samples),
            dualse_proposals_per_half=float(samples.proposal_count_per_half),
            dualse_sample_inner_fraction=samples.dual_is_inner.float().mean().item(),
            surface_squared_chamfer=float(self.surface_mode == 'superdec_squared_chamfer'),
            containment_samples=float(self.containment_samples),
            nn_primitive_chunk_size=float(self.primitive_chunk_size))
        # Preserve the previous warmup's distance transform in BOTH arms.
        # Sampling itself is the new 500-point method and is labelled as such.
        if warmup:
            wf = safe_sqrt(f2) / diagonal[:, None, None]
            wb = self._robust(safe_sqrt(b2) / diagonal[:, None, None]).mean(-1)
            self._warmup_cache = (
                torch.cat((wf[:, :-2], self._mix_family_candidates(wf[:, -2:-1], wf[:, -1:], p)), 1),
                torch.cat((wb[:, :-2], self._mix_family_candidates(wb[:, -2:-1], wb[:, -1:], p)), 1))
        if self.surface_mode == 'radial':
            ds, do, di = distances(points, out)
            dd = torch.maximum(do, -di)
            scale = 16 * self.radial_weight / self.w_surface
            sc, dc = scale * self.phi(ds), scale * self.phi(dd)
            sf, df = ds.abs(), dd.abs()
            reverse = self.radial_reverse_weight * self._robust(
                safe_sqrt(b2) / diagonal[:, None, None]).mean(-1)
        else:
            sc, dc = f2[:, :-1], f2[:, -1:]
            sf, df = safe_sqrt(sc), safe_sqrt(dc)  # distance diagnostics only
            reverse = b2.mean(-1)
        ss, support = reverse[:, :-1], reverse[:, -1:]
        mixed_c = torch.cat((sc[:, :-1], self._mix_family_candidates(sc[:, -1:], dc, p)), 1)
        mixed_f = torch.cat((sf[:, :-1], self._mix_family_candidates(sf[:, -1:], df, p)), 1)
        mixed_s = torch.cat((ss[:, :-1], self._mix_family_candidates(ss[:, -1:], support, p)), 1)
        return (diagonal, p, mixed_c, mixed_f, mixed_s,
                sc[:, -1:], ss[:, -1:], dc, df, support)

    def forward(self, batch, out):
        try:
            value, metrics = super().forward(batch, out)
            metrics.update(self._sampling_metrics)
            return value, metrics
        finally:
            self._sampling_metrics = None
