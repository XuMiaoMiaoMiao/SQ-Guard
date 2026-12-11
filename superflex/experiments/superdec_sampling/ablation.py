"""Five-arm interventions. Candidate targets use TRAINING labels only.

C/D retain the primary reconstruction with detached family probabilities.
Both q16 candidates additionally minimize the equal-weight forced-union cost;
other 15 candidates and hard existence gates are detached in that extra loss.
No label is inferred from the object category. No validation-label tuning.
"""
import torch
from .loss import SuperDecSamplingLoss


class AblationLoss(SuperDecSamplingLoss):
    def __init__(self, cfg):
        super().__init__(cfg)
        self.selector_objective = str(cfg.selector_objective)
        self.balanced_candidates = bool(cfg.balanced_candidate_training)
        if self.selector_objective not in ('historical_composite', 'occupancy_iou'):
            raise ValueError('Unknown selector objective')
        if self.balanced_candidates != (self.selector_objective == 'occupancy_iou'):
            raise ValueError('C/D require the complete selector intervention')
        if self.balanced_candidates and (self.last_choice_reconstruction_gradients or
                self.w_last_choice_candidate_geometry != 1. or not self.binary_last_choice_objective):
            raise ValueError('Require detached binary selector and unit balanced candidate loss')

    def _family_probability(self, out):
        p = super()._family_probability(out)
        # The inherited flag detached only the older TERNARY selector. This
        # explicit binary-family detach is essential for C/D, including IoU,
        # containment, and the mixed surface terms.
        return p.detach() if self.balanced_candidates and self.training else p

    def _selector_cost(self, composite_cost, occupancy_cost):
        if self.selector_objective == 'historical_composite':
            return composite_cost
        # Occupancy cost is -log(soft IoU) of each complete forced union.
        # softmax(-(1-I)/tau) is equivalent to softmax(I/tau).
        # Explicit detach also prevents selector targets from training geometry.
        return 1. - torch.exp(-occupancy_cost.detach())

    def _candidate_geometry_training_active(self):
        return (self.balanced_candidates and self.training
                and self.current_epoch >= self.last_choice_start_epoch)

    def _last_choice_candidate_geometry_loss(self, surface_costs, occupancy_costs=None,
                                             overlap_costs=None, containment_cost=None):
        if not self.balanced_candidates:
            return super()._last_choice_candidate_geometry_loss(
                surface_costs, occupancy_costs, overlap_costs, containment_cost)
        if occupancy_costs is None:
            raise ValueError('C/D need labeled occupancy queries')
        total = surface_costs + self.w_iou * occupancy_costs
        if overlap_costs is not None and self._global_overlap_enabled():
            total = total + self.w_overlap * overlap_costs
        if containment_cost is not None:
            z = torch.zeros_like(containment_cost)
            total = total + self.w_dual_containment * torch.stack((z,z,containment_cost),-1)
        # Equal .5/.5 weight independent of family prediction, usage, category.
        # No detached cost-dependent clipping: log raw costs for diagnosis.
        value = total[:,1:].mean()
        return value, dict(last_choice_candidate_geometry=value.item(),
            last_choice_candidate_se_cost=total[:,1].mean().item(),
            last_choice_candidate_sp_cost=total[:,2].mean().item(),
            last_choice_candidate_se_gradient_scale=1.,
            last_choice_candidate_sp_gradient_scale=1.)

    def _global_occupancy_queries(self, batch, device, dtype):
        queries, targets = super()._global_occupancy_queries(batch, device, dtype)
        # Read-only coverage diagnostics; do not change query sampling.
        self._occupancy_coverage = dict(occupancy_material_fraction=targets.mean().item(),
            occupancy_min_material_points=targets.sum(-1).min().item(),
            occupancy_min_air_points=(1-targets).sum(-1).min().item(),
            occupancy_queries_per_object=float(targets.shape[1]))
        return queries, targets

    def forward(self, batch, out):
        value, terms = super().forward(batch, out)
        terms.update(self._occupancy_coverage)
        terms.update(selector_uses_iou=float(self.selector_objective=='occupancy_iou'),
                     selector_reconstruction_detached=float(self.balanced_candidates),
                     geometry_occupancy_weight=self.w_iou)
        return value, terms
