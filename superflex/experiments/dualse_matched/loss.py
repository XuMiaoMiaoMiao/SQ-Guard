"""Two arms, ONE geometry/occupancy/gating implementation.

_frozen_loss.py is generated from the verified submitted Task 1 module with
three narrow forward hooks and one hard-diagnostic dispatch; see patch_source.
No copy of the live, concurrently edited repository loss is used.
"""
import torch
from torch.nn import functional as F
from superflex.primitive_mesh import build_primitive_surfaces
from superflex.loss.distances import indexed_bidirectional_distances
from ._frozen_loss import BidirectionalSurfaceLoss
from .geometry import components, distances, dual_samples_and_constraint, dual_constraint


class MatchedLoss(BidirectionalSurfaceLoss):
    def __init__(self, cfg, arm):
        super().__init__(cfg)
        if arm not in ('bidir', 'radial'):
            raise ValueError('Unknown surface arm')
        self.arm = arm
        self.radial_weight = float(cfg.w_sdf)
        self.truncation = float(cfg.truncation)
        self.leaky = float(cfg.leaky_relu)
        self.radial_reverse_weight = float(getattr(cfg, 'radial_reverse_weight', 0.0))
        if self.radial_reverse_weight < 0:
            raise ValueError('radial_reverse_weight must be nonnegative')

    def phi(self, d):
        return F.leaky_relu(self.truncation * torch.tanh(d/self.truncation), self.leaky).abs()

    def _primitive_occupancies(self, queries, out_dict, n_se, diagonal,
                               family_probability_override=None):
        ds, do, di = distances(queries, out_dict)
        temperature = (self.global_occupancy_temperature * diagonal[:, None, None]).clamp_min(self.eps)
        se = torch.sigmoid(-ds / temperature)
        dual = torch.sigmoid(-do / temperature) * torch.sigmoid(di / temperature)
        p = self._family_probability(out_dict) if family_probability_override is None else family_probability_override
        return torch.cat((se[:, :-1], self._mix_family_candidates(se[:, -1:], dual, p)), 1)

    def _prepare_geometry_costs(self, points, out):
        diagonal = torch.linalg.vector_norm(points.amax(1)-points.amin(1), dim=-1).clamp_min(self.eps)
        if self.approximate_search and not self._checked_input_scale:
            self._check_input_scale(points, diagonal)
        p = self._family_probability(out)
        warmup = self.training and self.current_epoch < self.warmup_epochs
        # Revised radial needs the exposed boundary also after warm-up.
        # The original arm retains its previous fast path and zero support.
        need_samples = self.arm == 'bidir' or warmup or self.radial_reverse_weight > 0
        if need_samples:
            dp, dw, raw, penalty = dual_samples_and_constraint(
                out, self.n_surface_samples, diagonal, self._robust_containment)
        else:
            raw, penalty = dual_constraint(
                out, self.n_surface_samples, diagonal, self._robust_containment)
        self._containment_cache = (raw, penalty)
        if need_samples:
            se, _, _ = components(out)
            s = build_primitive_surfaces(se['scale'], se['shape'], se['tapering'],
                se['bending_k'], se['bending_a'], se['rotate'], se['trans'],
                n_superparaboloid=0, n_samples=self.n_surface_samples)
            def nn_cost(samples, weights):
                f, b = indexed_bidirectional_distances(points, samples,
                    point_chunk_size=self.point_chunk_size, surface_chunk_size=self.surface_chunk_size,
                    approximate_search=self.approximate_search)
                return f, self._robust(f / diagonal[:, None, None]), (
                    weights * self._robust(b / diagonal[:, None, None])).sum(-1)
            sf, sc, ss = nn_cost(s.quadrature_points, s.quadrature_weights)
            df, dc, support = nn_cost(dp, dw)
            sampled_f = torch.cat((sf[:, :-1], self._mix_family_candidates(sf[:, -1:], df, p)), 1)
            sampled_s = torch.cat((ss[:, :-1], self._mix_family_candidates(ss[:, -1:], support, p)), 1)
            self._warmup_cache = (sampled_f / diagonal[:, None, None], sampled_s)
        if self.arm == 'radial':
            ds, do, di = distances(points, out)
            dd = torch.maximum(do, -di)
            # Native SuperFlex surface convention: 16 * w_sdf * psi(d), world units.
            # Express it through Task 1's unchanged surface/candidate assembly.
            scale = 16 * self.radial_weight / self.w_surface
            sc, dc = scale * self.phi(ds), scale * self.phi(dd)
            sf, df = ds.abs(), dd.abs()
            if self.radial_reverse_weight > 0:
                # Area-weighted Huber(d_s2p / bbox_diagonal), assembled by
                # the unchanged detached-usage / live-existence gate below.
                # With w_surface=lambda_support=1 the coefficient is exactly
                # radial_reverse_weight. Candidate SE/Dual-SE costs also see it.
                ss = self.radial_reverse_weight * ss
                support = self.radial_reverse_weight * support
            else:
                ss, support = sc.new_zeros(sc.shape[:2]), dc.new_zeros(dc.shape[:2])
        mixed_c = torch.cat((sc[:, :-1], self._mix_family_candidates(sc[:, -1:], dc, p)), 1)
        mixed_f = torch.cat((sf[:, :-1], self._mix_family_candidates(sf[:, -1:], df, p)), 1)
        mixed_s = torch.cat((ss[:, :-1], self._mix_family_candidates(ss[:, -1:], support, p)), 1)
        return (diagonal, p, mixed_c, mixed_f, mixed_s,
                sc[:, -1:], ss[:, -1:], dc, df, support)

    def _containment_terms(self, out, p):
        raw, penalty = self._containment_cache
        value = (self._dual_containment_weight(out, p) * penalty[:, None]).mean()
        weighted = self.w_dual_containment * value
        return weighted, penalty, raw, dict(
            dual_containment=value.item(), dual_containment_raw_mean=raw.mean().item(),
            dual_containment_penalty_mean=penalty.mean().item(), weighted_dual_containment=weighted.item(),
            negative_scale_ratio=out['negative_scale_ratio'].mean().item(),
            dual_containment_violation_only=1., containment_lower_half_only=1.)

    def _warmup(self, batch, out, distance, support, *sizes):
        # Both arms receive precisely the SAME sampled warmup objective.
        return super()._warmup(batch, out, *self._warmup_cache, *sizes)

    def forward(self, batch, out):
        try:
            loss, metrics = super().forward(batch, out)
            metrics.update(surface_objective_radial=float(self.arm == 'radial'),
                           radial_surface_weighted=metrics['weighted_p2s'] if self.arm == 'radial' else 0.,
                           radial_reverse_weighted=metrics['weighted_s2p'] if self.arm == 'radial' else 0.,
                           radial_inside_weight=self.leaky,
                           radial_reverse_coefficient=self.radial_reverse_weight,
                           dualse_soft_probability=metrics['sp_family_soft_probability'],
                           dualse_point_share=metrics['sp_usage'],
                           dualse_surface_samples=float(self.n_surface_samples))
            return loss, metrics
        finally:
            self._warmup_cache = self._containment_cache = None
