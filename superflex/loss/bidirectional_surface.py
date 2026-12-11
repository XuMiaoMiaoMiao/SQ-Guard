"""Symmetric bidirectional surface objective for mixed SE/SP primitives.

Both families are treated identically:

* the shared sampler produces the same budget of surface samples;
* both Chamfer directions come from the same SuperDec-style bidirectional
  nearest-neighbour search over those samples;
* distances are normalised by the input's bounding-box diagonal and passed
  through the same Smooth-L1, which keeps a unit gradient far from the surface
  instead of saturating like a truncated ``tanh``;
* both directions are used, so no family can trade an unpenalised surface for a
  lower routing cost.

The earlier surface loss gave the superparaboloid a surface-to-point term that
superellipsoids never paid, which biased any comparison between the families
and let a single oversized superellipsoid absorb an object for free.
"""

from __future__ import annotations

from contextlib import nullcontext

import torch
import torch.nn as nn
import torch.nn.functional as F

from superflex.geometry import PRIMITIVE_SUPERPARABOLOID
from superflex.loss.distances import indexed_bidirectional_distances
from superflex.loss.shell_occupancy import (
    dual_superparaboloid_occupancy,
    superparaboloid_solid_containment_violation,
    superparaboloid_solid_occupancy,
)
from superflex.loss.utils import sdf_batch
from superflex.primitive_mesh import (
    build_dual_superparaboloid_surface,
    build_primitive_surfaces,
)
from superflex.primitive_replacement import normalize_gated_assignments


NEGATIVE_GEOMETRY_KEYS = (
    "negative_scale",
    "negative_shape",
    "negative_tapering",
    "negative_trans",
)
FAMILY_SE_GEOMETRY_KEYS = (
    "family_se_shape",
    "family_se_tapering",
    "family_se_bending_k",
    "family_se_bending_a",
)
class BidirectionalSurfaceLoss(nn.Module):
    """Family-agnostic ``L_p2s + lambda_support * L_s2p`` surface objective."""

    supports_occupancy = False
    supports_superparaboloid = True

    def __init__(self, cfg):
        super().__init__()
        # loss = w_surface * (p2s + lambda_support * s2p), so scaling
        # w_surface against sparsity moves the whole geometric objective.
        self.w_surface = float(getattr(cfg, "w_surface", 1.0))
        self.lambda_support = float(
            getattr(cfg, "lambda_support", getattr(cfg, "w_support", 1.0))
        )
        self.w_sps = float(getattr(cfg, "w_sps", 0.0))
        self.w_ext = float(getattr(cfg, "w_ext", 0.0))
        self.huber_beta = float(getattr(cfg, "huber_beta", 0.02))
        self.n_surface_samples = int(getattr(cfg, "n_surface_samples", 4096))
        self.point_chunk_size = int(getattr(cfg, "point_chunk_size", 256))
        self.surface_chunk_size = int(getattr(cfg, "surface_chunk_size", 1024))
        self.w_dual_containment = float(
            getattr(cfg, "w_dual_containment", 0.0)
        )
        self.dual_containment_temperature = float(
            getattr(cfg, "dual_containment_temperature", 0.02)
        )
        self.dual_containment_mode = str(
            getattr(cfg, "dual_containment_mode", "soft_occupancy")
        )
        # The analytic violation is intentionally zero throughout a valid
        # shell, but an almost-degenerate SP exponent can make a single
        # invalid point millions of times larger than ordinary violations.
        # A positive scale enables scale * log1p(v / scale): it is first-order
        # equivalent to v near zero, remains monotone, and prevents a handful
        # of dormant candidates from dominating the batch objective.
        self.dual_containment_robust_scale = float(
            getattr(cfg, "dual_containment_robust_scale", 0.0)
        )
        self.w_iou = float(getattr(cfg, "w_iou", 0.0))
        self.w_overlap = float(getattr(cfg, "w_overlap", 0.0))
        self.global_occupancy_samples = int(
            getattr(cfg, "global_occupancy_samples", 8192)
        )
        self.global_occupancy_eval_samples = int(
            getattr(cfg, "global_occupancy_eval_samples", 100000)
        )
        self.global_occupancy_chunk_size = int(
            getattr(cfg, "global_occupancy_chunk_size", 4096)
        )
        self.global_occupancy_temperature = float(
            getattr(cfg, "global_occupancy_temperature", 0.005)
        )
        self.global_dual_temperature = float(
            getattr(cfg, "global_dual_temperature", 0.02)
        )
        # The historical ``global_occupancy_hard_iou`` thresholds the soft
        # probabilistic union.  That is useful as a cheap training diagnostic,
        # but it is not the Boolean geometry exported by the model: several
        # existence gates below 0.5 can still form a soft union above 0.5.
        # Controlled evaluation runs can request the exact exported metric
        # under a separate, unambiguous name.
        self.record_exact_hard_material_iou = bool(
            getattr(cfg, "record_exact_hard_material_iou", False)
        )
        self.global_overlap_start_epoch = int(
            getattr(cfg, "global_overlap_start_epoch", 0)
        )
        # Object-conditioned model selection for the heterogeneous trailing
        # query.  Its three mutually exclusive states are [off, SE, Dual-SP].
        # The target is computed from the same reconstruction terms under all
        # three interventions, rather than from the circular legacy rule
        # "received more than 24 routed points".
        self.last_choice_start_epoch = int(
            getattr(cfg, "last_choice_start_epoch", 0)
        )
        # Binary SE/Dual-SP choice for each eligible token.  This is separate
        # from the historical ternary last-token selector: existence remains
        # the ordinary per-token gate and only the geometry family is mixed.
        self.family_choice_start_epoch = int(
            getattr(
                cfg,
                "family_choice_start_epoch",
                self.last_choice_start_epoch,
            )
        )
        self.w_sp_family_complexity = float(
            getattr(cfg, "w_sp_family_complexity", 0.0)
        )
        self.w_last_choice = float(getattr(cfg, "w_last_choice", 0.0))
        # Opt-in Task 1 binary protocol. OFF remains a read-only diagnostic,
        # never a class/target of the SE/Dual-SP classifier. Historical K
        # sweeps and ternary runs do not enable this flag.
        self.binary_last_choice_objective = bool(
            getattr(cfg, "binary_last_choice_objective", False)
        )
        self.last_choice_target_temperature = float(
            getattr(cfg, "last_choice_target_temperature", 0.002)
        )
        self.last_choice_activation_cost = float(
            getattr(cfg, "last_choice_activation_cost", 0.0)
        )
        self.last_choice_sp_extra_cost = float(
            getattr(cfg, "last_choice_sp_extra_cost", 0.0)
        )
        # Training already evaluates the complete off/SE/Dual-SP
        # counterfactual whenever the selector is active.  Validation used to
        # skip that calculation, which meant history.csv could contain only
        # the training total and no fixed-validation component trajectories.
        # New diagnostic runs may opt in without changing the validation loss
        # or the exported primitive choice.
        self.record_last_choice_objective_components_in_eval = bool(
            getattr(
                cfg,
                "record_last_choice_objective_components_in_eval",
                False,
            )
        )
        # Historical runs let reconstruction losses update the choice head
        # through its soft gate and family probability.  A controlled selector
        # arm can detach those routing values so the head learns only from the
        # explicit counterfactual off/SE/Dual-SP objective.  Keep the historical
        # behaviour as the default for exact checkpoint/config reproduction.
        self.last_choice_reconstruction_gradients = bool(
            getattr(cfg, "last_choice_reconstruction_gradients", True)
        )
        # In the decoupled single-stage arm, the ordinary reconstruction path
        # trains the first 15 SEs under the exported ``off`` intervention.  The
        # final query's SE and Dual-SP candidates receive their own forced,
        # counterfactual objective below.  Consequently a temporarily large
        # p(off) can no longer starve either candidate of geometry gradients.
        self.last_choice_geometry_training_mode = str(
            getattr(cfg, "last_choice_geometry_training_mode", "selector")
        )
        self.w_last_choice_candidate_geometry = float(
            getattr(cfg, "w_last_choice_candidate_geometry", 0.0)
        )
        # Per-object candidate costs can contain very large early containment
        # violations.  A detached normalizer limits their forward contribution
        # and rescales, rather than clips away, their gradients.  The historical
        # selector mode never uses this value.
        self.last_choice_candidate_cost_scale = float(
            getattr(cfg, "last_choice_candidate_cost_scale", 0.0)
        )
        # Optional responsibility protection for the sampled-hard arm.  The
        # main reconstruction still follows one sampled off/SE/Dual-SP mode,
        # but the forced SE and Dual-SP candidates additionally receive the
        # assignment-independent union objective.  This isolates whether a
        # useful candidate disappears merely because the current point router
        # assigns it no points.  The explicit flag keeps all historical
        # sampled-hard configs bit-for-bit on their old objective.
        self.responsibility_protected_candidate_geometry = bool(
            getattr(
                cfg,
                "responsibility_protected_candidate_geometry",
                False,
            )
        )
        # The unified hard-routing arm samples one complete intervention per
        # object from a detached mixture of the counterfactual soft target and
        # a uniform exploration prior.  Reconstruction therefore trains the
        # sampled geometry/routing path, while the selector itself still sees
        # only the explicit counterfactual cross-entropy below.
        self.last_choice_exploration_start = float(
            getattr(cfg, "last_choice_exploration_start", 1.0)
        )
        self.last_choice_exploration_end = float(
            getattr(cfg, "last_choice_exploration_end", 0.1)
        )
        self.last_choice_exploration_decay_epochs = int(
            getattr(cfg, "last_choice_exploration_decay_epochs", 1)
        )
        # The exact search is ~100x slower on GPU because it is bandwidth
        # bound.  The matmul shortcut only mis-selects a neighbour when the
        # cloud sits far from the origin relative to the spacing; SuperFlex
        # inputs are mean-centred into [-0.5, 0.5], where it was measured to
        # pick the exact same neighbour down to 1e-5 spacing.  The precondition
        # is checked once on the first batch.
        #
        # This governs *every* nearest-neighbour search in the objective.  It
        # briefly did not: the point-to-mesh search kept taking the shortcut
        # whatever the flag said, and the precondition check was gated on the
        # flag being on -- so asking for the safe setting turned the only
        # guard off while leaving the approximation in place.
        self.approximate_search = bool(getattr(cfg, "approximate_search", True))
        self.max_centre_offset = float(getattr(cfg, "max_centre_offset", 4.0))

        self._checked_input_scale = False
        # Validation diagnostics reuse the exact counterfactual computations
        # from the training objective.  The flag is enabled only by
        # ``last_choice_diagnostics``; ordinary train/eval calls retain their
        # previous scalar outputs and control flow.
        self._capture_last_choice_diagnostics = False
        self._captured_last_choice_diagnostics = None
        configured = getattr(cfg, "num_sp_tokens", None)
        self._num_sp_tokens = None if configured is None else int(configured)

        # The published checkpoint leaves its last query dormant, so every
        # configuration that exposes that query needs an explicit warm-up.
        # Historical runs used a family-neutral mixture; the family probability
        # is configurable below for the diagnosed SP-specific follow-up.
        self.warmup_tokens = int(getattr(cfg, "warmup_tokens", 0))
        self.warmup_epochs = int(getattr(cfg, "warmup_epochs", 0))
        self.w_warmup_geometry = float(getattr(cfg, "w_warmup_geometry", 1.0))
        self.w_warmup_routing = float(getattr(cfg, "w_warmup_routing", 1.0))
        self.warmup_support = float(getattr(cfg, "warmup_support", 1.0))
        # Target gap between the trailing query and its best competitor,
        # expressed in logit standard deviations.
        self.warmup_target_gap = float(getattr(cfg, "warmup_target_gap", 1.0))
        self.warmup_require_mask = bool(getattr(cfg, "warmup_require_mask", True))
        # Backward-compatible default: all retained checkpoints warmed the two
        # candidate families equally.  New experiments can explicitly force
        # the trailing query to learn its Dual-SP branch before selection.
        self.warmup_sp_probability = float(
            getattr(cfg, "warmup_sp_probability", 0.5)
        )
        # The legacy append-only objective regularised the routing matrix that
        # the model had already gated with the live selector.  Keep that as the
        # default for exact reproduction, while allowing new warm-ups to route
        # sparsity through the same detached/forced gate as every other term.
        self.warmup_freeze_last_choice = bool(
            getattr(cfg, "warmup_freeze_last_choice", False)
        )

        self.current_epoch = 0
        self.eps = 1e-8

        if self.huber_beta <= 0.0:
            raise ValueError("huber_beta must be positive")
        if self.w_dual_containment < 0.0:
            raise ValueError("w_dual_containment must not be negative")
        if self.dual_containment_temperature <= 0.0:
            raise ValueError("dual_containment_temperature must be positive")
        if self.dual_containment_robust_scale < 0.0:
            raise ValueError(
                "dual_containment_robust_scale must not be negative"
            )
        if self.dual_containment_mode not in (
            "soft_occupancy",
            "violation_only",
        ):
            raise ValueError(
                "dual_containment_mode must be soft_occupancy or "
                "violation_only"
            )
        if self.global_occupancy_samples <= 0:
            raise ValueError("global_occupancy_samples must be positive")
        if self.global_occupancy_eval_samples <= 0:
            raise ValueError("global_occupancy_eval_samples must be positive")
        if self.global_occupancy_chunk_size <= 0:
            raise ValueError("global_occupancy_chunk_size must be positive")
        if self.global_occupancy_temperature <= 0.0:
            raise ValueError("global_occupancy_temperature must be positive")
        if self.global_dual_temperature <= 0.0:
            raise ValueError("global_dual_temperature must be positive")
        if self.global_overlap_start_epoch < 0:
            raise ValueError("global_overlap_start_epoch must not be negative")
        if self.last_choice_start_epoch < 0:
            raise ValueError("last_choice_start_epoch must not be negative")
        if self.family_choice_start_epoch < 0:
            raise ValueError("family_choice_start_epoch must not be negative")
        if self.w_sp_family_complexity < 0.0:
            raise ValueError("w_sp_family_complexity must not be negative")
        if self.w_last_choice < 0.0:
            raise ValueError("w_last_choice must not be negative")
        if self.last_choice_target_temperature <= 0.0:
            raise ValueError(
                "last_choice_target_temperature must be positive"
            )
        if self.last_choice_activation_cost < 0.0:
            raise ValueError("last_choice_activation_cost must not be negative")
        if self.last_choice_sp_extra_cost < 0.0:
            raise ValueError("last_choice_sp_extra_cost must not be negative")
        if self.last_choice_geometry_training_mode not in (
            "selector",
            "counterfactual_candidates",
            "sampled_hard",
        ):
            raise ValueError(
                "last_choice_geometry_training_mode must be selector, "
                "counterfactual_candidates, or sampled_hard"
            )
        if self.w_last_choice_candidate_geometry < 0.0:
            raise ValueError(
                "w_last_choice_candidate_geometry must not be negative"
            )
        if self.last_choice_candidate_cost_scale < 0.0:
            raise ValueError(
                "last_choice_candidate_cost_scale must not be negative"
            )
        if (
            self.last_choice_geometry_training_mode
            == "counterfactual_candidates"
        ):
            if self.responsibility_protected_candidate_geometry:
                raise ValueError(
                    "responsibility-protected candidate geometry is only "
                    "valid with sampled_hard training"
                )
            if self.last_choice_reconstruction_gradients:
                raise ValueError(
                    "counterfactual candidate training requires "
                    "last_choice_reconstruction_gradients=false"
                )
            if self.w_last_choice_candidate_geometry <= 0.0:
                raise ValueError(
                    "counterfactual candidate training requires a positive "
                    "w_last_choice_candidate_geometry"
                )
            if self.last_choice_candidate_cost_scale <= 0.0:
                raise ValueError(
                    "counterfactual candidate training requires a positive "
                    "last_choice_candidate_cost_scale"
                )
        if self.last_choice_geometry_training_mode == "sampled_hard":
            if self.last_choice_reconstruction_gradients:
                raise ValueError(
                    "sampled hard training requires "
                    "last_choice_reconstruction_gradients=false"
                )
            if self.w_last_choice <= 0.0:
                raise ValueError(
                    "sampled hard training requires a positive w_last_choice"
                )
            if self.responsibility_protected_candidate_geometry:
                if self.w_last_choice_candidate_geometry <= 0.0:
                    raise ValueError(
                        "responsibility-protected sampled hard training "
                        "requires a positive "
                        "w_last_choice_candidate_geometry"
                    )
                if self.last_choice_candidate_cost_scale <= 0.0:
                    raise ValueError(
                        "responsibility-protected sampled hard training "
                        "requires a positive last_choice_candidate_cost_scale"
                    )
            elif (
                self.w_last_choice_candidate_geometry != 0.0
                or self.last_choice_candidate_cost_scale != 0.0
            ):
                raise ValueError(
                    "sampled hard candidate geometry weights require "
                    "responsibility_protected_candidate_geometry=true"
                )
        elif self.responsibility_protected_candidate_geometry:
            raise ValueError(
                "responsibility-protected candidate geometry is only valid "
                "with sampled_hard training"
            )
        for name, value in (
            ("last_choice_exploration_start", self.last_choice_exploration_start),
            ("last_choice_exploration_end", self.last_choice_exploration_end),
        ):
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must lie in [0, 1]")
        if self.last_choice_exploration_decay_epochs <= 0:
            raise ValueError(
                "last_choice_exploration_decay_epochs must be positive"
            )
        if self.warmup_tokens < 0:
            raise ValueError("warmup_tokens must not be negative")
        if self.warmup_target_gap < 0.0:
            raise ValueError("warmup_target_gap must not be negative")
        if not 0.0 <= self.warmup_sp_probability <= 1.0:
            raise ValueError("warmup_sp_probability must lie in [0, 1]")

    def set_epoch(self, epoch):
        self.current_epoch = int(epoch)

    def _counterfactual_candidate_training_active(self):
        return (
            self.training
            and self._intervention_geometry_mode("counterfactual_candidates")
            and self.current_epoch >= self.last_choice_start_epoch
        )

    def _candidate_geometry_training_active(self):
        """Whether forced candidates receive assignment-independent gradients."""

        return self._counterfactual_candidate_training_active() or (
            self._sampled_hard_training_active()
            and self.responsibility_protected_candidate_geometry
        )

    def _intervention_geometry_mode(self, expected=None):
        if expected is not None:
            return self.last_choice_geometry_training_mode == expected
        return self.last_choice_geometry_training_mode in (
            "counterfactual_candidates",
            "sampled_hard",
        )

    def _sampled_hard_training_active(self):
        return (
            self.training
            and self._intervention_geometry_mode("sampled_hard")
            and self.current_epoch >= self.last_choice_start_epoch
        )

    def _intervention_geometry_training_active(self):
        return (
            self._counterfactual_candidate_training_active()
            or self._sampled_hard_training_active()
        )

    def _last_choice_exploration_probability(self):
        elapsed = max(0, self.current_epoch - self.last_choice_start_epoch)
        progress = min(
            float(elapsed) / self.last_choice_exploration_decay_epochs,
            1.0,
        )
        return (
            self.last_choice_exploration_start
            + progress
            * (
                self.last_choice_exploration_end
                - self.last_choice_exploration_start
            )
        )

    def _sample_last_choice(self, target):
        """Sample detached [off, SE, Dual-SP] interventions per object."""

        if target.ndim != 2 or target.shape[-1] != 3:
            raise ValueError("last-choice target must have shape [B, 3]")
        epsilon = self._last_choice_exploration_probability()
        distribution = (
            (1.0 - epsilon) * target.detach()
            + epsilon / target.shape[-1]
        )
        distribution = distribution / distribution.sum(
            dim=-1, keepdim=True
        ).clamp_min(self.eps)
        index = torch.multinomial(distribution, 1).squeeze(-1)
        choice = F.one_hot(index, num_classes=3).to(target.dtype)
        return choice.detach(), distribution.detach(), epsilon

    def _robust_containment(self, violation):
        """Compress only extreme violations while preserving small ones."""

        scale = self.dual_containment_robust_scale
        if scale <= 0.0:
            return violation
        scale_tensor = violation.new_tensor(scale)
        return scale_tensor * torch.log1p(violation / scale_tensor)

    def _selection_probabilities(self, out_dict):
        probability = out_dict["exist"].squeeze(-1)
        if ("last_choice_probability" in out_dict
                or "family_choice_probability" in out_dict):
            # Eval uses an actual ternary decision; keep an off token exactly
            # off rather than resurrecting it with an epsilon clamp.
            return probability.clamp(0.0, 1.0)
        return probability.clamp(self.eps, 1.0 - self.eps)

    def _gated_assignments(self, out_dict, batch=None, hard_choice=None):
        """Return routing controlled by the same gate used for export.

        ``assign_matrix_raw`` is the decoder softmax before primitive
        existence is applied.  The ternary head supplies the trailing token's
        on-probability during training and an exact off/on choice at inference.
        """

        raw = out_dict.get("assign_matrix_raw")
        if raw is None:
            raw = out_dict["assign_matrix"]
        gate = self._selection_probabilities(out_dict)
        ternary_selector = "last_choice_probability" in out_dict

        replacement = out_dict.get("last_choice_replacement_mask")
        if replacement is not None:
            legacy = out_dict.get("legacy_exist")
            if legacy is None:
                raise ValueError(
                    "replacement-aware routing requires legacy_exist"
                )
            legacy_gate = legacy.squeeze(-1).clamp(0.0, 1.0)
            expected = (legacy_gate.shape[0], legacy_gate.shape[1] - 1)
            if replacement.shape != expected:
                raise ValueError(
                    "last_choice_replacement_mask must have shape [B, P-1]"
                )
            on_probability = gate[:, -1:]
        else:
            legacy_gate = None
            on_probability = gate[:, -1:]

        detach_last_choice = (
            ternary_selector
            and self.training
            and (
                self.current_epoch < self.last_choice_start_epoch
                or not self.last_choice_reconstruction_gradients
            )
        )
        if detach_last_choice:
            # The first 15 legacy existence channels keep their original
            # gradients.  The trailing decision either waits for warm-up or,
            # in the isolated arm, learns only from its explicit selector loss.
            on_probability = on_probability.detach()
            if replacement is None:
                gate = torch.cat((gate[:, :-1], on_probability), dim=1)

        warmup_active = (
            self.training
            and self.warmup_tokens > 0
            and self.warmup_epochs > 0
            and self.current_epoch < self.warmup_epochs
        )
        if warmup_active and ternary_selector:
            if batch is None:
                raise ValueError("warm-up gating requires the input batch")
            mask = self._warmup_mask(
                batch, gate.shape[0], gate.device, gate.dtype
            ).unsqueeze(-1)
            start = gate.shape[1] - self.warmup_tokens
            if replacement is not None and self.warmup_tokens != 1:
                raise ValueError(
                    "replacement-aware warm-up requires warmup_tokens=1"
                )
            forced = on_probability * (1.0 - mask) + mask
            if replacement is None:
                gate = torch.cat((gate[:, :start], forced), dim=1)
            on_probability = forced

        if (
            ternary_selector
            and self._counterfactual_candidate_training_active()
        ):
            # The base reconstruction is the real ``off`` intervention.  The
            # active SE/SP alternatives are trained explicitly by the forced
            # candidate objective, never by the selector's current prediction.
            on_probability = torch.zeros_like(on_probability)
            if replacement is None:
                gate = torch.cat((gate[:, :-1], on_probability), dim=1)

        if hard_choice is not None:
            if not self._sampled_hard_training_active():
                raise ValueError(
                    "hard_choice is only valid during sampled hard training"
            )
            if hard_choice.shape != (gate.shape[0], 3):
                raise ValueError("hard_choice must have shape [B, 3]")
            # Both active alternatives turn on the trailing query.  The family
            # choice is applied separately to its SE/Dual-SP geometry.
            on_probability = hard_choice[:, 1:].sum(
                dim=-1, keepdim=True
            ).detach()
            if replacement is None:
                gate = torch.cat((gate[:, :-1], on_probability), dim=1)

        if replacement is not None:
            suppression = on_probability * replacement
            base_gate = legacy_gate[:, :-1] * (1.0 - suppression)
            gate = torch.cat((base_gate, on_probability), dim=1)
        stable_intervention = (
            ternary_selector
            and self._intervention_geometry_mode()
        )
        if stable_intervention:
            assign_logits = out_dict.get("assign_logits")
            if assign_logits is None:
                raise ValueError(
                    "intervention routing requires assign_logits; enable "
                    "superflex.emit_assign_logits for this configuration"
                )
            assignments = normalize_gated_assignments(
                raw,
                gate.unsqueeze(-1),
                assign_logits=assign_logits,
                eps=self.eps,
            )
        else:
            assignments = normalize_gated_assignments(
                raw,
                gate.unsqueeze(-1),
                assign_logits=out_dict.get("assign_logits"),
                eps=self.eps,
            )
        return assignments.transpose(1, 2), gate

    def _existence_assignments(self, out_dict, effective_assignments=None):
        """Routing used to supervise the legacy SE existence head.

        Replacement is conditional: suppressing an SE while the trailing
        query is on must not teach the legacy existence head that this SE has
        ceased to exist.  In that case, compute the target under the exported
        ``off`` intervention, where all legacy SEs are restored.  The decoupled
        append-only arm likewise uses its already-computed forced-off routing;
        otherwise the selector could still change the first 15 existence
        targets even though every reconstruction term sees the final query off.
        """

        if self._intervention_geometry_mode():
            if effective_assignments is None:
                raise ValueError(
                    "intervention existence supervision requires "
                    "effective_assignments"
                )
            return effective_assignments
        if "last_choice_replacement_mask" not in out_dict:
            return out_dict["assign_matrix"]
        legacy = out_dict.get("legacy_exist")
        raw = out_dict.get("assign_matrix_raw")
        if legacy is None or raw is None:
            raise ValueError(
                "replacement-aware existence supervision requires "
                "legacy_exist and assign_matrix_raw"
            )
        base_gate = legacy[:, :-1, 0].clamp(0.0, 1.0)
        off_gate = torch.cat(
            (base_gate, base_gate.new_zeros(base_gate.shape[0], 1)), dim=1
        )
        return normalize_gated_assignments(
            raw,
            off_gate.unsqueeze(-1),
            assign_logits=out_dict.get("assign_logits"),
            eps=self.eps,
        )

    def _global_overlap_enabled(self):
        return (
            self.w_overlap > 0.0
            and self.current_epoch >= self.global_overlap_start_epoch
        )

    def _family_probability(self, out_dict):
        """Dual-SP probability ``[B, K]`` for selectable trailing tokens.

        Before the declared start epoch the probability is fixed and detached.
        The isolated arm also detaches it afterward so reconstruction trains
        geometry without competing with the explicit family classifier loss.
        """

        probability = out_dict.get("sp_family_probability")
        if probability is None:
            return None
        if probability.ndim != 3 or probability.shape[-1] != 1:
            raise ValueError(
                "sp_family_probability must have shape [B, K, 1]"
            )
        n_candidates = self._resolve_sp_tokens(out_dict)
        if probability.shape[1] != n_candidates:
            raise ValueError(
                "sp_family_probability candidate count does not match "
                "num_sp_tokens"
            )
        ternary_selector = "last_choice_probability" in out_dict
        if ternary_selector and n_candidates != 1:
            raise ValueError("ternary selection requires exactly one candidate")
        probability = probability.squeeze(-1)
        if not self.training:
            probability = probability.clamp(0.0, 1.0)
        else:
            probability = probability.clamp(self.eps, 1.0 - self.eps)
        if (
            self.training
            and self.current_epoch
            < (
                self.last_choice_start_epoch
                if ternary_selector
                else self.family_choice_start_epoch
            )
        ):
            if ternary_selector:
                # Do not let the head's arbitrary initial family preference
                # starve either real geometry candidate during warm-up.
                probability = torch.full_like(
                    probability, self.warmup_sp_probability
                )
            elif self.binary_last_choice_objective:
                probability = torch.full_like(probability, self.warmup_sp_probability)
            else:
                probability = probability.detach()
        elif self._intervention_geometry_training_active():
            # The primary branch is forced off, so this neutral value is used
            # only until the decoupled path stays off or the hard path replaces
            # it with its sampled family.  It keeps this provisional numerical
            # path independent of selector predictions.
            probability = torch.full_like(probability, 0.5)
        elif (
            ternary_selector
            and self.training
            and not self.last_choice_reconstruction_gradients
        ):
            probability = probability.detach()
        return probability

    def _dual_containment_weight(self, out_dict, family_probability):
        """Weight Dual-SP containment without leaking through warm-up."""

        weight = family_probability
        if "last_choice_probability" not in out_dict:
            # Binary family probabilities are conditional on the ordinary
            # existence gate.  An off token has no exported Dual-SP and must
            # pay no containment term.  Detach existence so an invalid inner
            # branch is repaired or switched to SE instead of teaching the
            # whole primitive to disappear.
            count = family_probability.shape[1]
            existence = self._selection_probabilities(out_dict)[:, -count:]
            return weight * existence.detach()
        if self._intervention_geometry_training_active():
            # Containment for the dormant base branch is zero; the forced SP
            # branch pays later through either the candidate objective or the
            # sampled hard reconstruction.
            return torch.zeros_like(weight)
        # Preserve the historical [B] return shape for the one-token ternary
        # helper; the multi-token forward path normalizes it to [B, 1].
        weight = out_dict["last_choice_probability"][:, 0, 2]
        if self.training and self.current_epoch < self.last_choice_start_epoch:
            return torch.full_like(weight, self.warmup_sp_probability)
        if self.training and not self.last_choice_reconstruction_gradients:
            return weight.detach()
        return weight

    @staticmethod
    def _mix_family_candidates(se_value, sp_value, sp_probability):
        """Expected value of two real candidate geometries, never a fake mesh."""

        while sp_probability.ndim < se_value.ndim:
            sp_probability = sp_probability.unsqueeze(-1)
        return (1.0 - sp_probability) * se_value + sp_probability * sp_value

    def _resolve_sp_tokens(self, out_dict) -> int:
        """Read the token layout once; the hot path then stays sync free."""

        if self._num_sp_tokens is None:
            family_shape = out_dict.get("family_se_shape")
            negative_scale = out_dict.get("negative_scale")
            if family_shape is not None:
                self._num_sp_tokens = int(family_shape.shape[1])
            elif negative_scale is not None:
                self._num_sp_tokens = int(negative_scale.shape[1])
            else:
                primitive_type = out_dict.get("primitive_type")
                if primitive_type is None:
                    self._num_sp_tokens = 0
                else:
                    self._num_sp_tokens = int(
                        (
                            primitive_type[0]
                            == PRIMITIVE_SUPERPARABOLOID
                        ).sum().item()
                    )
        return self._num_sp_tokens

    def _robust(self, normalized_distance):
        return F.smooth_l1_loss(
            normalized_distance,
            torch.zeros_like(normalized_distance),
            beta=self.huber_beta,
            reduction="none",
        )

    @staticmethod
    def _existence_loss(assign_matrix, exist, ignore_last=False):
        target = (assign_matrix.sum(1) > 24).to(torch.float32).detach()
        prediction = exist.squeeze(-1)
        if ignore_last:
            target = target[:, :-1]
            prediction = prediction[:, :-1]
        if prediction.numel() == 0:
            return exist.new_zeros(())
        return F.binary_cross_entropy(prediction, target)

    @staticmethod
    def _sparsity_loss(assign_matrix):
        num_points = assign_matrix.shape[1]
        return (
            (assign_matrix.sum(1) / num_points + 0.01).sqrt().mean(1).pow(2).mean()
        )

    def _sparsity_assignments(self, out_dict, effective_assignments):
        """Preserve append-only sparsity and opt in only for replacement.

        Historical configurations regularize the model's exported
        ``assign_matrix``.  Replacement-aware warm-up needs the recomputed
        intervention routing instead; changing every configuration to that
        routing would silently alter the retained append-only objective.
        """

        freeze_selector = (
            (
                self.warmup_freeze_last_choice
                and self.current_epoch < self.last_choice_start_epoch
            )
            or not self.last_choice_reconstruction_gradients
        ) and self.training and (
            "last_choice_probability" in out_dict
        )
        if "last_choice_replacement_mask" in out_dict or freeze_selector:
            return effective_assignments
        return out_dict["assign_matrix"]

    @staticmethod
    def _replacement_diagnostics(replacement, learned_gate):
        """Distinguish a valid candidate from a selector-enabled replacement."""

        if replacement is None:
            return {
                "last_choice_replacement_available_fraction": 0.0,
                "last_choice_replacement_active_fraction": 0.0,
            }
        replacement_available = (replacement.sum(dim=-1) > 0).to(
            learned_gate.dtype
        )
        return {
            "last_choice_replacement_available_fraction": (
                replacement_available.mean().detach().item()
            ),
            "last_choice_replacement_active_fraction": (
                replacement_available * learned_gate[:, -1]
            ).mean().detach().item(),
        }

    def _last_choice_option_gates(self, out_dict):
        """Hard exported gates for counterfactual off/SE/Dual-SP.

        A replacement-aware model keeps all ordinary SEs for ``off`` and
        suppresses the same routing-selected SE for both active families.
        Older checkpoints have no replacement mask and retain their original
        append-only behaviour.
        """

        replacement = out_dict.get("last_choice_replacement_mask")
        if replacement is None:
            base_probability = self._selection_probabilities(out_dict).detach()
        else:
            legacy = out_dict.get("legacy_exist")
            if legacy is None:
                raise ValueError(
                    "replacement-aware counterfactuals require legacy_exist"
                )
            base_probability = legacy.squeeze(-1).detach()
        base_active = (base_probability[:, :-1] > 0.5).to(
            base_probability.dtype
        )
        empty = base_active.sum(dim=-1, keepdim=True) == 0
        fallback_index = base_probability[:, :-1].argmax(
            dim=-1, keepdim=True
        )
        fallback = torch.zeros_like(base_active).scatter(
            1, fallback_index, 1.0
        )
        off_active = torch.where(empty, fallback, base_active)

        if replacement is None:
            on_active = base_active
        else:
            if replacement.shape != base_active.shape:
                raise ValueError(
                    "last_choice_replacement_mask must have shape [B, P-1]"
                )
            on_active = base_active * (1.0 - replacement.detach())

        batch_size = base_active.shape[0]
        zeros = base_active.new_zeros(batch_size, 1)
        ones = base_active.new_ones(batch_size, 1)
        return torch.stack(
            (
                torch.cat((off_active, zeros), dim=1),
                torch.cat((on_active, ones), dim=1),
                torch.cat((on_active, ones), dim=1),
            ),
            dim=1,
        )

    def _last_choice_surface_costs(
        self,
        out_dict,
        base_p2s_cost,
        se_p2s_cost,
        sp_p2s_cost,
        base_support,
        se_support,
        sp_support,
        *,
        require_grad=False,
        candidate_only_grad=False,
        return_components=False,
    ):
        """Per-object surface loss under [off, SE, Dual-SP].

        This is a real intervention on the *exported union*, not on decoder
        routing.  Point-to-surface takes the closest active primitive and
        surface-to-point averages the active surfaces.  Reusing routing here
        would make selection circular again: a useful primitive could be
        labelled unnecessary merely because the current segmenter did not
        assign it the right points.  All arguments are distances/supports from
        one shared input cloud and one already-built quadrature sample per
        candidate.  This function only changes gates along the option axis; it
        never resamples a surface independently for off, SE, or Dual-SP.
        """

        if candidate_only_grad and not require_grad:
            raise ValueError("candidate_only_grad requires require_grad=true")
        option_gate = self._last_choice_option_gates(out_dict)
        costs = []
        p2s_costs = []
        s2p_costs = []
        context = nullcontext() if require_grad else torch.no_grad()
        with context:
            if candidate_only_grad:
                # Forced candidate training must not count the same base-SE
                # gradient two extra times.  The existing union remains a
                # fixed reference while only the final candidate improves.
                base_p2s_cost = base_p2s_cost.detach()
                base_support = base_support.detach()
            for option, (last_p2s, last_support) in enumerate(
                (
                    (se_p2s_cost, se_support),
                    (se_p2s_cost, se_support),
                    (sp_p2s_cost, sp_support),
                )
            ):
                gate = option_gate[:, option]
                p2s_cost = torch.cat((base_p2s_cost, last_p2s), dim=1)
                infinity = torch.finfo(p2s_cost.dtype).max
                p2s = p2s_cost.masked_fill(
                    ~gate.bool().unsqueeze(-1), infinity
                ).amin(dim=1).mean(dim=-1)

                support = torch.cat((base_support, last_support), dim=1)
                s2p = (gate * support).sum(dim=-1) / gate.sum(
                    dim=-1
                ).clamp_min(1.0)
                weighted_p2s = self.w_surface * p2s
                weighted_s2p = self.w_surface * self.lambda_support * s2p
                p2s_costs.append(weighted_p2s)
                s2p_costs.append(weighted_s2p)
                costs.append(weighted_p2s + weighted_s2p)
        stacked_costs = torch.stack(costs, dim=-1)
        if not return_components:
            return stacked_costs
        return (
            stacked_costs,
            torch.stack(p2s_costs, dim=-1),
            torch.stack(s2p_costs, dim=-1),
        )

    def _last_choice_occupancy_costs(
        self,
        batch,
        out_dict,
        n_se,
        diagonal,
        *,
        require_grad=False,
        candidate_only_grad=False,
        shared_occupancy_sample=None,
    ):
        """Per-object IoU and overlap under [off, SE, Dual-SP].

        shared_occupancy_sample is one (queries, targets) pair reused by all
        three interventions. Sampling separately per option would add
        Monte-Carlo noise to the selector target and is deliberately not
        supported by this vectorized option-axis implementation.
        """

        if candidate_only_grad and not require_grad:
            raise ValueError("candidate_only_grad requires require_grad=true")
        if shared_occupancy_sample is None:
            shared_occupancy_sample = self._global_occupancy_queries(
                batch, out_dict["scale"].device, out_dict["scale"].dtype
            )
        if len(shared_occupancy_sample) != 2:
            raise ValueError(
                "shared_occupancy_sample must be a (queries, targets) pair"
            )
        queries, targets = shared_occupancy_sample
        if queries.ndim != 3 or queries.shape[-1] != 3:
            raise ValueError("shared occupancy queries must have shape [B, Q, 3]")
        if targets.shape != queries.shape[:2]:
            raise ValueError("shared occupancy targets must have shape [B, Q]")
        if queries.device != out_dict["scale"].device:
            raise ValueError("shared occupancy queries must use the model device")
        if queries.dtype != out_dict["scale"].dtype:
            raise ValueError("shared occupancy queries must use the model dtype")
        batch_size = queries.shape[0]
        option_gate = self._last_choice_option_gates(out_dict)
        if require_grad:
            intersection_chunks = []
            union_chunks = []
            overlap_chunks = []
            inside_chunks = []
        else:
            # Preserve the historical no-grad accumulation order exactly for
            # all retained configurations and checkpoint reproductions.
            intersection = queries.new_zeros(batch_size, 3)
            union = queries.new_zeros(batch_size, 3)
            overlap_sum = queries.new_zeros(batch_size, 3)
            inside_count = queries.new_zeros(batch_size, 1)

        context = nullcontext() if require_grad else torch.no_grad()
        with context:
            for start in range(
                0, queries.shape[1], self.global_occupancy_chunk_size
            ):
                stop = min(
                    start + self.global_occupancy_chunk_size, queries.shape[1]
                )
                query = queries[:, start:stop]
                target = targets[:, start:stop]
                zeros = query.new_zeros(batch_size, 1)
                ones = query.new_ones(batch_size, 1)
                se_primitive = self._primitive_occupancies(
                    query,
                    out_dict,
                    n_se,
                    diagonal,
                    family_probability_override=zeros,
                )
                sp_primitive = self._primitive_occupancies(
                    query,
                    out_dict,
                    n_se,
                    diagonal,
                    family_probability_override=ones,
                )
                primitive = torch.stack(
                    (se_primitive, se_primitive, sp_primitive), dim=1
                )
                if candidate_only_grad:
                    # Primitive dimension is 2: detach the first 15 SEs but
                    # retain gradients for the trailing SE/SP alternative.
                    primitive = torch.cat(
                        (
                            primitive[:, :, :-1].detach(),
                            primitive[:, :, -1:],
                        ),
                        dim=2,
                    )
                weighted = (
                    option_gate[..., None] * primitive
                ).clamp(0.0, 1.0 - 1e-6)
                predicted = -torch.expm1(torch.log1p(-weighted).sum(dim=2))
                target = target[:, None, :]
                chunk_intersection = (predicted * target).sum(dim=-1)
                chunk_union = (
                    predicted + target - predicted * target
                ).sum(dim=-1)
                chunk_overlap = (
                    target * torch.relu(weighted.sum(dim=2) - 1.0)
                ).sum(dim=-1)
                chunk_inside = target.sum(dim=-1)
                if require_grad:
                    intersection_chunks.append(chunk_intersection)
                    union_chunks.append(chunk_union)
                    overlap_chunks.append(chunk_overlap)
                    inside_chunks.append(chunk_inside)
                else:
                    intersection += chunk_intersection
                    union += chunk_union
                    overlap_sum += chunk_overlap
                    inside_count += chunk_inside

        if require_grad:
            intersection = torch.stack(intersection_chunks).sum(dim=0)
            union = torch.stack(union_chunks).sum(dim=0)
            overlap_sum = torch.stack(overlap_chunks).sum(dim=0)
            inside_count = torch.stack(inside_chunks).sum(dim=0)

        iou_cost = -torch.log(
            ((intersection + self.eps) / (union + self.eps)).clamp_min(self.eps)
        )
        overlap = overlap_sum / inside_count.clamp_min(1.0)
        return iou_cost, overlap

    def _last_choice_candidate_geometry_loss(
        self,
        surface_costs,
        occupancy_costs=None,
        overlap_costs=None,
        containment_cost=None,
    ):
        """Train both active candidates independently of selector output.

        The off branch is the primary reconstruction path.  This auxiliary
        objective robustly normalizes and averages the exact forced-SE and
        forced-Dual-SP costs using fixed configuration weights.  Complexity
        priors are intentionally excluded: they should decide whether a
        trained candidate is worth using, not make that candidate
        geometrically worse.
        """

        if surface_costs.ndim != 2 or surface_costs.shape[-1] != 3:
            raise ValueError("surface_costs must have shape [B, 3]")
        total = surface_costs
        if occupancy_costs is not None:
            total = total + self.w_iou * occupancy_costs
        if overlap_costs is not None and self._global_overlap_enabled():
            total = total + self.w_overlap * overlap_costs
        if containment_cost is not None:
            zeros = torch.zeros_like(containment_cost)
            total = total + self.w_dual_containment * torch.stack(
                (zeros, zeros, containment_cost), dim=-1
            )

        candidate_costs = total[:, 1:]
        scale = total.new_tensor(self.last_choice_candidate_cost_scale)
        # For a cost below ``scale`` this is the identity.  Above the scale,
        # the detached ratio makes the forward contribution equal to ``scale``
        # while retaining a non-zero gradient proportional to scale / cost.
        # This prevents early containment outliers from dominating the retained
        # 15-SE reconstruction without starving an invalid candidate.
        gradient_scale = torch.clamp(
            scale / candidate_costs.detach().clamp_min(self.eps), max=1.0
        )
        stabilized_costs = candidate_costs * gradient_scale

        # Both candidates train on every object with the same fixed weight.
        # This is deliberately category-agnostic: suitability is learned by
        # the selector objective, not encoded as a dataset-class rule.
        candidate = stabilized_costs.mean()
        terms = {
            "last_choice_candidate_geometry": candidate.item(),
            "last_choice_candidate_se_cost": total[:, 1].mean().item(),
            "last_choice_candidate_sp_cost": total[:, 2].mean().item(),
            "last_choice_candidate_se_gradient_scale": (
                gradient_scale[:, 0].mean().item()
            ),
            "last_choice_candidate_sp_gradient_scale": (
                gradient_scale[:, 1].mean().item()
            ),
        }
        return candidate, terms

    def _has_last_choice_objective(self, out_dict):
        if self.binary_last_choice_objective:
            return "family_choice_logits" in out_dict
        return "last_choice_logits" in out_dict

    def _last_choice_loss(
        self,
        out_dict,
        surface_costs,
        occupancy_costs=None,
        overlap_costs=None,
        containment_cost=None,
        return_diagnostics=False,
        return_target=False,
    ):
        """Cross-entropy to the soft counterfactual winner distribution."""

        binary = self.binary_last_choice_objective
        key = "family_choice_logits" if binary else "last_choice_logits"
        logits = out_dict[key].squeeze(1)
        if logits.ndim != 2 or logits.shape[-1] != (2 if binary else 3):
            raise ValueError("Last-token objective requires exactly one compatible selector")
        surface = surface_costs.detach().clone()
        zeros = torch.zeros_like(surface)
        occupancy = (
            zeros
            if occupancy_costs is None
            else occupancy_costs.detach().clone()
        )
        weighted_occupancy = self.w_iou * occupancy
        overlap = (
            zeros
            if overlap_costs is None
            else overlap_costs.detach().clone()
        )
        weighted_overlap = (
            self.w_overlap * overlap
            if overlap_costs is not None and self._global_overlap_enabled()
            else zeros
        )
        containment = zeros.clone()
        if containment_cost is not None:
            containment[:, 2] = containment_cost.detach()
        weighted_containment = self.w_dual_containment * containment
        complexity_vector = surface.new_tensor(
            (
                0.0,
                self.last_choice_activation_cost,
                self.last_choice_activation_cost + self.last_choice_sp_extra_cost,
            )
        )
        complexity = complexity_vector.unsqueeze(0).expand_as(surface)
        total = (
            surface
            + weighted_occupancy
            + weighted_overlap
            + weighted_containment
            + complexity
        )
        selectable_cost = total[:, 1:] if binary else total
        target = torch.softmax(
            -(selectable_cost - selectable_cost.amin(dim=-1, keepdim=True))
            / self.last_choice_target_temperature,
            dim=-1,
        )
        selector_per_object = -(
            target * F.log_softmax(logits, dim=-1)
        ).sum(dim=-1)
        selector = selector_per_object.mean()
        probability = torch.softmax(logits.detach(), dim=-1)
        winner = selectable_cost.argmin(dim=-1)
        predicted = probability.argmax(dim=-1)
        best_cost = selectable_cost.amin(dim=-1)
        regret = selectable_cost.gather(1, predicted.unsqueeze(-1)).squeeze(-1) - best_cost
        sorted_cost = selectable_cost.sort(dim=-1).values
        margin = sorted_cost[:, 1] - sorted_cost[:, 0]
        if binary:
            # Retain the established component-file schema for plotting.
            # Index 0 is diagnostic OFF, with exactly zero classifier mass.
            target = F.pad(target, (1, 0))
            probability = F.pad(probability, (1, 0))
            winner = winner + 1
            predicted = predicted + 1
        terms = {
            "last_choice_loss": selector.item(),
            "last_choice_off_probability": probability[:, 0].mean().item(),
            "last_choice_se_probability": probability[:, 1].mean().item(),
            "last_choice_sp_probability": probability[:, 2].mean().item(),
            "last_choice_target_off": target[:, 0].mean().item(),
            "last_choice_target_se": target[:, 1].mean().item(),
            "last_choice_target_sp": target[:, 2].mean().item(),
            "last_choice_oracle_off_fraction": (winner == 0).float().mean().item(),
            "last_choice_oracle_se_fraction": (winner == 1).float().mean().item(),
            "last_choice_oracle_sp_fraction": (winner == 2).float().mean().item(),
            "last_choice_off_cost": total[:, 0].mean().item(),
            "last_choice_se_cost": total[:, 1].mean().item(),
            "last_choice_sp_cost": total[:, 2].mean().item(),
        }
        component_values = {
            "surface_cost": surface,
            "occupancy_cost": occupancy,
            "weighted_occupancy_cost": weighted_occupancy,
            "overlap_cost": overlap,
            "weighted_overlap_cost": weighted_overlap,
            "containment_cost": containment,
            "weighted_containment_cost": weighted_containment,
            "complexity_cost": complexity,
            "total_cost": total,
        }
        for component, values in component_values.items():
            for mode_index, mode in enumerate(("off", "se", "sp")):
                terms[f"last_choice_{component}_{mode}"] = (
                    values[:, mode_index].detach().mean().item()
                )
        if return_diagnostics and return_target:
            raise ValueError(
                "return_diagnostics and return_target are mutually exclusive"
            )
        if return_target:
            return selector, terms, target.detach()
        if not return_diagnostics:
            return selector, terms
        diagnostics = {
            "surface_cost": surface,
            "occupancy_cost": occupancy,
            "weighted_occupancy_cost": weighted_occupancy,
            "overlap_cost": overlap,
            "weighted_overlap_cost": weighted_overlap,
            "containment_cost": containment,
            "weighted_containment_cost": weighted_containment,
            "complexity_cost": complexity,
            "total_cost": total,
            "target_probability": target,
            "predicted_probability": probability,
            "objective_oracle": winner,
            "predicted_choice": predicted,
            "selection_regret": regret,
            "objective_margin": margin,
            "selector_cross_entropy": selector_per_object,
        }
        return selector, terms, diagnostics

    def last_choice_diagnostics(self, batch, out_dict):
        """Return exact per-object ternary objective terms in evaluation mode.

        This deliberately calls the ordinary forward path so surface sampling,
        occupancy queries, loss weights, epoch gates and primitive semantics
        cannot drift away from training.  Capturing tensors never adds the
        selector loss to evaluation ``all`` and never mutates model outputs.
        """

        if self.training:
            raise RuntimeError(
                "last-choice objective diagnostics require loss.eval()"
            )
        if self._capture_last_choice_diagnostics:
            raise RuntimeError("last-choice diagnostics are already active")
        if not self._has_last_choice_objective(out_dict):
            raise ValueError(
                "last-choice diagnostics require compatible selector logits"
            )
        if self.w_last_choice <= 0.0:
            raise ValueError(
                "last-choice diagnostics require loss.w_last_choice > 0"
            )
        if self.current_epoch < self.last_choice_start_epoch:
            raise ValueError(
                "last-choice diagnostics require an epoch at or after "
                f"{self.last_choice_start_epoch}, got {self.current_epoch}"
            )

        self._capture_last_choice_diagnostics = True
        self._captured_last_choice_diagnostics = None
        try:
            self.forward(batch, out_dict)
            captured = self._captured_last_choice_diagnostics
        finally:
            self._capture_last_choice_diagnostics = False
            self._captured_last_choice_diagnostics = None
        if captured is None:
            raise RuntimeError("last-choice objective diagnostics were not captured")
        return captured

    def _primitive_occupancies(
        self,
        queries,
        out_dict,
        n_se,
        diagonal,
        family_probability_override=None,
    ):
        """Soft material occupancy ``[B, P, Q]`` for SE/family candidates."""

        occupancies = []
        if n_se:
            se = {
                key: value[:, :n_se]
                for key, value in out_dict.items()
                if key
                in (
                    "scale",
                    "shape",
                    "rotate",
                    "trans",
                    "tapering",
                    "bending_k",
                    "bending_a",
                )
                and torch.is_tensor(value)
            }
            se_sdf = sdf_batch(queries, se, use_floor=True)
            temperature = (
                self.global_occupancy_temperature * diagonal[:, None, None]
            ).clamp_min(self.eps)
            occupancies.append(torch.sigmoid(-se_sdf / temperature))

        if n_se < out_dict["scale"].shape[1]:
            missing = [
                key for key in NEGATIVE_GEOMETRY_KEYS if key not in out_dict
            ]
            if missing:
                raise ValueError(
                    f"Dual-SP occupancy is missing parameters: {missing}"
                )
            dual_occupancy = dual_superparaboloid_occupancy(
                queries,
                out_dict["scale"][:, n_se:],
                out_dict["shape"][:, n_se:],
                out_dict["tapering"][:, n_se:],
                out_dict["rotate"][:, n_se:],
                out_dict["trans"][:, n_se:],
                out_dict["negative_scale"],
                out_dict["negative_shape"],
                out_dict["negative_tapering"],
                out_dict["negative_trans"],
                temperature=self.global_dual_temperature,
            )
            family_probability = family_probability_override
            if family_probability is None:
                family_probability = self._family_probability(out_dict)
            if family_probability is not None:
                missing_family = [
                    key for key in FAMILY_SE_GEOMETRY_KEYS if key not in out_dict
                ]
                if missing_family:
                    raise ValueError(
                        "Selectable family occupancy is missing parameters: "
                        f"{missing_family}"
                    )
                family_se = {
                    "scale": out_dict["scale"][:, n_se:],
                    "shape": out_dict["family_se_shape"],
                    "rotate": out_dict["rotate"][:, n_se:],
                    "trans": out_dict["trans"][:, n_se:],
                    "tapering": out_dict["family_se_tapering"],
                    "bending_k": out_dict["family_se_bending_k"],
                    "bending_a": out_dict["family_se_bending_a"],
                }
                se_sdf = sdf_batch(queries, family_se, use_floor=True)
                temperature = (
                    self.global_occupancy_temperature
                    * diagonal[:, None, None]
                ).clamp_min(self.eps)
                family_se_occupancy = torch.sigmoid(-se_sdf / temperature)
                dual_occupancy = self._mix_family_candidates(
                    family_se_occupancy,
                    dual_occupancy,
                    family_probability,
                )
            occupancies.append(dual_occupancy)
        return torch.cat(occupancies, dim=1)

    def _global_occupancy_queries(self, batch, device, dtype):
        missing = [
            key for key in ("points_iou", "occupancies") if key not in batch
        ]
        if missing:
            raise ValueError(
                "Global occupancy loss is active, but the batch is missing "
                f"{missing}. Prepare points.npz and enable occupancy loading."
            )
        points = batch["points_iou"]
        targets = batch["occupancies"]
        if points.ndim != 3 or points.shape[-1] != 3:
            raise ValueError("points_iou must have shape [B, Q, 3]")
        if targets.shape != points.shape[:2]:
            raise ValueError("occupancies must have shape [B, Q]")

        limit = (
            self.global_occupancy_samples
            if self.training
            else self.global_occupancy_eval_samples
        )
        if limit < points.shape[1]:
            if self.training:
                indices = torch.randperm(points.shape[1], device=points.device)[
                    :limit
                ]
            else:
                indices = torch.linspace(
                    0, points.shape[1] - 1, limit, device=points.device
                ).round().long()
            points = points.index_select(1, indices)
            targets = targets.index_select(1, indices)
        return (
            points.to(device=device, dtype=dtype, non_blocking=True),
            targets.to(device=device, dtype=dtype, non_blocking=True),
        )

    def _global_occupancy_regularizers(
        self,
        batch,
        out_dict,
        n_se,
        diagonal,
        existence=None,
        family_probability_override=None,
    ):
        """SuperFlex union-IoU and overlap applied to mixed material volumes."""

        queries, targets = self._global_occupancy_queries(
            batch, out_dict["scale"].device, out_dict["scale"].dtype
        )
        if existence is None:
            existence = out_dict["exist"].squeeze(-1)
        existence = existence.clamp(0.0, 1.0)
        batch_size = queries.shape[0]
        intersection = queries.new_zeros(batch_size)
        union = queries.new_zeros(batch_size)
        overlap_sum = queries.new_zeros(batch_size)
        inside_prediction = queries.new_zeros(batch_size)
        outside_prediction = queries.new_zeros(batch_size)
        inside_count = queries.new_zeros(batch_size)
        outside_count = queries.new_zeros(batch_size)
        hard_intersection = queries.new_zeros(batch_size)
        hard_union = queries.new_zeros(batch_size)
        exact_hard_intersection = queries.new_zeros(batch_size)
        exact_hard_union = queries.new_zeros(batch_size)

        for start in range(0, queries.shape[1], self.global_occupancy_chunk_size):
            stop = min(start + self.global_occupancy_chunk_size, queries.shape[1])
            query = queries[:, start:stop]
            target = targets[:, start:stop]
            primitive = self._primitive_occupancies(
                query,
                out_dict,
                n_se,
                diagonal,
                family_probability_override=family_probability_override,
            )
            weighted = (existence[..., None] * primitive).clamp(
                0.0, 1.0 - 1e-6
            )
            predicted = -torch.expm1(
                torch.log1p(-weighted).sum(dim=1)
            )
            intersection += (predicted * target).sum(dim=-1)
            union += (predicted + target - predicted * target).sum(dim=-1)

            overlap_sum += (
                target * torch.relu(weighted.sum(dim=1) - 1.0)
            ).sum(dim=-1)
            inside_prediction += (predicted * target).sum(dim=-1)
            outside = 1.0 - target
            outside_prediction += (predicted * outside).sum(dim=-1)
            inside_count += target.sum(dim=-1)
            outside_count += outside.sum(dim=-1)

            predicted_hard = predicted.detach() >= 0.5
            target_hard = target >= 0.5
            hard_intersection += (predicted_hard & target_hard).sum(dim=-1)
            hard_union += (predicted_hard | target_hard).sum(dim=-1)
            if self.record_exact_hard_material_iou:
                # Local import avoids coupling the differentiable occupancy
                # module to the export helper at import time.  This diagnostic
                # is deliberately gradient-free and uses the same hard family
                # and existence decisions as mesh/occupancy export.
                from superflex.material_occupancy import hard_material_occupancy

                with torch.no_grad():
                    exact_prediction = hard_material_occupancy(out_dict, query)
                exact_hard_intersection += (
                    exact_prediction & target_hard
                ).sum(dim=-1)
                exact_hard_union += (
                    exact_prediction | target_hard
                ).sum(dim=-1)

        iou = (intersection + self.eps) / (union + self.eps)
        iou_loss = -torch.log(iou.clamp_min(self.eps)).mean()
        overlap = (overlap_sum / inside_count.clamp_min(1.0)).mean()
        thresholded_soft_iou = (
            hard_intersection / hard_union.clamp_min(1.0)
        ).mean()
        exact_hard_iou = (
            exact_hard_intersection / exact_hard_union.clamp_min(1.0)
        ).mean()
        diagnostics = {
            "global_occupancy_iou": iou.detach().mean().item(),
            # Backward-compatible legacy field.  Keep its historical meaning
            # explicit instead of silently changing old experiment semantics.
            "global_occupancy_hard_iou": thresholded_soft_iou.item(),
            "global_occupancy_thresholded_soft_iou": (
                thresholded_soft_iou.item()
            ),
            "global_occupancy_exact_hard_iou": (
                exact_hard_iou.item()
                if self.record_exact_hard_material_iou
                else 0.0
            ),
            "global_occupancy_exact_hard_iou_enabled": float(
                self.record_exact_hard_material_iou
            ),
            "global_inside_coverage": (
                inside_prediction / inside_count.clamp_min(1.0)
            ).detach().mean().item(),
            "global_outside_leak": (
                outside_prediction / outside_count.clamp_min(1.0)
            ).detach().mean().item(),
            "global_occupancy_points": float(queries.shape[1]),
        }
        return iou_loss, overlap, diagnostics

    def forward(self, batch, out_dict):
        if self.binary_last_choice_objective:
            if ("last_choice_logits" in out_dict
                    or "family_choice_logits" not in out_dict
                    or out_dict["family_choice_logits"].shape[1:] != (1, 2)
                    or self.last_choice_geometry_training_mode != "selector"):
                raise ValueError("Binary last-token objective requires one soft SE/Dual-SP selector")
        device = out_dict["scale"].device
        points = batch["points"].to(device=device, dtype=out_dict["scale"].dtype)
        assign_probs, effective_gate = self._gated_assignments(
            out_dict, batch=batch
        )
        batch_size, n_primitives, n_points = assign_probs.shape
        if points.shape[:2] != (batch_size, n_points):
            raise ValueError("assign_matrix and surface point dimensions disagree")

        n_sp = self._resolve_sp_tokens(out_dict)
        if not 0 <= n_sp <= n_primitives:
            raise ValueError("num_sp_tokens must lie in [0, P]")
        n_se = n_primitives - n_sp
        zeros = out_dict["scale"].new_zeros((batch_size, n_primitives, 3))
        # Build every candidate quadrature exactly once from this batch.  The
        # counterfactual off/SE/SP costs below reuse these tensors and the same
        # input points; no mode-specific forward or surface resampling is
        # allowed in the selector target.
        # Use the predicted scales, exactly as occupancy and mesh export do.
        # A loss-only scale floor changes the geometry (and the inner rim
        # alignment), then tests that changed inner wall against the original
        # outer solid. It can therefore penalize a perfectly nested Dual-SP.
        # Numerical safeguards belong inside the shared geometry operations,
        # not in a separate rescaling of the surface-loss candidates.
        surface_set = build_primitive_surfaces(
            out_dict["scale"],
            out_dict["shape"],
            out_dict.get("tapering", zeros[..., :2]),
            out_dict.get("bending_k", zeros),
            out_dict.get("bending_a", zeros),
            out_dict["rotate"],
            out_dict["trans"],
            n_superparaboloid=n_sp,
            n_samples=self.n_surface_samples,
        )
        surfaces = surface_set.quadrature_points
        area_weights = surface_set.quadrature_weights
        dual_surface = None
        present_negative = {
            key for key in NEGATIVE_GEOMETRY_KEYS if key in out_dict
        }
        if present_negative and present_negative != set(NEGATIVE_GEOMETRY_KEYS):
            missing = sorted(set(NEGATIVE_GEOMETRY_KEYS) - present_negative)
            raise ValueError(f"incomplete Dual-SP outputs; missing {missing}")
        if present_negative:
            if n_sp < 1:
                raise ValueError("Dual-SP geometry requires a family token")
            for key in NEGATIVE_GEOMETRY_KEYS:
                if out_dict[key].shape[:2] != (batch_size, n_sp):
                    raise ValueError(
                        f"{key} must share [B, K] with the family tokens"
                    )
            dual_surface = build_dual_superparaboloid_surface(
                out_dict["scale"][:, n_se:],
                out_dict["shape"][:, n_se:],
                out_dict["tapering"][:, n_se:],
                out_dict["rotate"][:, n_se:],
                out_dict["trans"][:, n_se:],
                out_dict["negative_scale"],
                out_dict["negative_shape"],
                out_dict["negative_tapering"],
                out_dict["negative_trans"],
                n_samples=self.n_surface_samples,
            )
            surfaces = torch.cat(
                (surfaces[:, :n_se], dual_surface.points), dim=1
            )
            area_weights = torch.cat(
                (area_weights[:, :n_se], dual_surface.weights), dim=1
            )

        family_probability = self._family_probability(out_dict)
        family_se_surface = None
        if family_probability is not None:
            if n_sp < 1 or dual_surface is None:
                raise ValueError(
                    "Selectable family geometry requires Dual-SP candidates"
                )
            missing_family = [
                key for key in FAMILY_SE_GEOMETRY_KEYS if key not in out_dict
            ]
            if missing_family:
                raise ValueError(
                    "Selectable family geometry is missing parameters: "
                    f"{missing_family}"
                )
            family_se_surface = build_primitive_surfaces(
                out_dict["scale"][:, n_se:],
                out_dict["family_se_shape"],
                out_dict["family_se_tapering"],
                out_dict["family_se_bending_k"],
                out_dict["family_se_bending_a"],
                out_dict["rotate"][:, n_se:],
                out_dict["trans"][:, n_se:],
                n_superparaboloid=0,
                n_samples=self.n_surface_samples,
            )

        diagonal = torch.linalg.norm(
            points.max(dim=1).values - points.min(dim=1).values, dim=-1
        ).clamp_min(self.eps)
        if self.approximate_search and not self._checked_input_scale:
            self._check_input_scale(points, diagonal)

        # SuperDec-style Chamfer computation: search both directions in one
        # pass over the sampled primitive surfaces.  The no-grad search keeps
        # only nearest-neighbour indices, then recomputes the selected
        # Euclidean distances with gradients.
        point_to_surface, surface_to_point = indexed_bidirectional_distances(
            points,
            surfaces,
            point_chunk_size=self.point_chunk_size,
            surface_chunk_size=self.surface_chunk_size,
            approximate_search=self.approximate_search,
        )
        normalized_point_to_surface = point_to_surface / diagonal[:, None, None]
        p2s_cost = self._robust(normalized_point_to_surface)
        s2p_cost = self._robust(surface_to_point / diagonal[:, None, None])

        family_se_p2s_cost = None
        family_se_support = None
        dual_p2s_cost = None
        dual_p2s_distance = None
        dual_support = None
        if family_se_surface is not None:
            family_se_p2s_distance, family_se_s2p_distance = (
                indexed_bidirectional_distances(
                    points,
                    family_se_surface.quadrature_points,
                    point_chunk_size=self.point_chunk_size,
                    surface_chunk_size=self.surface_chunk_size,
                    approximate_search=self.approximate_search,
                )
            )
            family_se_p2s_cost = self._robust(
                family_se_p2s_distance / diagonal[:, None, None]
            )
            family_se_s2p_cost = self._robust(
                family_se_s2p_distance / diagonal[:, None, None]
            )
            dual_p2s_cost = p2s_cost[:, n_se:]
            dual_p2s_distance = point_to_surface[:, n_se:]
            dual_support = (
                area_weights[:, n_se:] * s2p_cost[:, n_se:]
            ).sum(dim=-1)
            family_se_support = (
                family_se_surface.quadrature_weights * family_se_s2p_cost
            ).sum(dim=-1)
            mixed_p2s = self._mix_family_candidates(
                family_se_p2s_cost, dual_p2s_cost, family_probability
            )
            p2s_cost = torch.cat((p2s_cost[:, :n_se], mixed_p2s), dim=1)
            mixed_distance = self._mix_family_candidates(
                family_se_p2s_distance,
                dual_p2s_distance,
                family_probability,
            )
            point_to_surface = torch.cat(
                (point_to_surface[:, :n_se], mixed_distance), dim=1
            )

        # Point routing keeps a live assignment so segmentation still trains.
        p2s_per_primitive = (assign_probs * p2s_cost).sum(dim=-1) / n_points
        p2s = p2s_per_primitive.sum(dim=1).mean()

        # Support uses detached weights and usage: geometry only, never the
        # assignment or the existence head.  Normalising by the usage sum
        # rather than averaging over P keeps the term independent of how many
        # dormant queries the decoder happens to expose; a plain mean would
        # divide the only active token's support by the token count.
        detached_usage = assign_probs.mean(dim=-1).detach()
        support_per_primitive = (area_weights * s2p_cost).sum(dim=-1)
        if family_se_support is not None:
            mixed_support = self._mix_family_candidates(
                family_se_support, dual_support, family_probability
            )
            support_per_primitive = torch.cat(
                (support_per_primitive[:, :n_se], mixed_support), dim=1
            )
        last_choice_ready = (
            self._has_last_choice_objective(out_dict)
            and self.w_last_choice > 0.0
            and self.current_epoch >= self.last_choice_start_epoch
        )
        last_choice_active = self.training and last_choice_ready
        candidate_training_active = self._candidate_geometry_training_active()
        sampled_hard_active = self._sampled_hard_training_active()
        eval_counterfactual_logging = (
            (not self.training or self.binary_last_choice_objective)
            and self.record_last_choice_objective_components_in_eval
            and self._has_last_choice_objective(out_dict)
        )
        if sampled_hard_active and not last_choice_ready:
            raise ValueError(
                "sampled hard training requires last_choice_logits and an "
                "active selector objective"
            )
        last_choice_costs_required = (
            last_choice_active
            or candidate_training_active
            or sampled_hard_active
            or eval_counterfactual_logging
            or self._capture_last_choice_diagnostics
        )
        last_choice_surface_costs = None
        last_choice_surface_p2s_costs = None
        last_choice_surface_s2p_costs = None
        if last_choice_costs_required:
            if n_sp != 1:
                raise ValueError(
                    "ternary last-token counterfactuals require exactly one "
                    "family candidate"
                )
            if family_se_p2s_cost is None:
                raise ValueError(
                    "ternary last-token selection requires both SE and Dual-SP "
                    "surface candidates"
                )
            (
                last_choice_surface_costs,
                last_choice_surface_p2s_costs,
                last_choice_surface_s2p_costs,
            ) = self._last_choice_surface_costs(
                out_dict,
                p2s_cost[:, :-1],
                family_se_p2s_cost,
                dual_p2s_cost,
                support_per_primitive[:, :-1],
                family_se_support,
                dual_support,
                require_grad=candidate_training_active,
                candidate_only_grad=candidate_training_active,
                return_components=True,
            )
        # Routing is detached so s2p remains a geometry/support term, while
        # the explicit gate stays live: a primitive whose surface is not worth
        # its support cost can now be switched off consistently.
        support_weights = normalize_gated_assignments(
            detached_usage.unsqueeze(1), effective_gate.unsqueeze(-1), eps=self.eps
        ).squeeze(1)
        s2p = (
            support_weights * support_per_primitive
        ).sum(dim=-1).mean()

        surface = p2s + self.lambda_support * s2p
        loss = self.w_surface * surface

        loss_dict = {
            "p2s": p2s.item(),
            "s2p": s2p.item(),
            "s2p_raw": support_per_primitive.mean().item(),
            "surface": surface.item(),
            "weighted_p2s": (self.w_surface * p2s).item(),
            "weighted_s2p": (
                self.w_surface * self.lambda_support * s2p
            ).item(),
            "weighted_surface": loss.item(),
        }
        if family_probability is not None:
            trailing_assignment = assign_probs[:, n_se:]
            family_se_p2s = (
                (trailing_assignment * family_se_p2s_cost).sum(dim=-1)
                / n_points
            ).sum(dim=1).mean()
            family_dual_p2s = (
                (trailing_assignment * dual_p2s_cost).sum(dim=-1)
                / n_points
            ).sum(dim=1).mean()
            loss_dict.update(
                {
                    "family_se_p2s": family_se_p2s.item(),
                    "family_dual_sp_p2s": family_dual_p2s.item(),
                    "family_se_s2p": family_se_support.mean().item(),
                    "family_dual_sp_s2p": dual_support.mean().item(),
                }
            )
        else:
            for key in (
                "family_se_p2s",
                "family_dual_sp_p2s",
                "family_se_s2p",
                "family_dual_sp_s2p",
            ):
                loss_dict[key] = 0.0

        containment_per_object = None
        raw_containment_per_object = None
        if dual_surface is not None:
            layer_samples = (
                self.n_surface_samples - self.n_surface_samples // 8
            ) // 2
            inner_points = dual_surface.points[
                :, :, layer_samples : 2 * layer_samples
            ]
            inner_sample_count = inner_points.shape[2]
            flat_inner_points = inner_points.reshape(
                batch_size * n_sp, inner_sample_count, 3
            )
            outer_geometry = (
                out_dict["scale"][:, n_se:].reshape(batch_size * n_sp, 1, 3),
                out_dict["shape"][:, n_se:].reshape(batch_size * n_sp, 1, 2),
                out_dict["tapering"][:, n_se:].reshape(
                    batch_size * n_sp, 1, 2
                ),
                out_dict["rotate"][:, n_se:].reshape(
                    batch_size * n_sp, 1, 3, 3
                ),
                out_dict["trans"][:, n_se:].reshape(batch_size * n_sp, 1, 3),
            )
            if self.dual_containment_mode == "violation_only":
                raw_containment = superparaboloid_solid_containment_violation(
                    flat_inner_points, *outer_geometry
                )
                containment = self._robust_containment(raw_containment)
            else:
                outer_occupancy = superparaboloid_solid_occupancy(
                    flat_inner_points,
                    *outer_geometry,
                    temperature=self.dual_containment_temperature,
                )
                containment = 1.0 - outer_occupancy
                raw_containment = containment
            raw_containment_per_token = raw_containment.reshape(
                batch_size, n_sp, inner_sample_count
            ).mean(dim=-1)
            containment_per_token = containment.reshape(
                batch_size, n_sp, inner_sample_count
            ).mean(dim=-1)
            raw_containment_per_object = raw_containment_per_token.mean(dim=1)
            containment_per_object = containment_per_token.mean(dim=1)
            if family_probability is None:
                dual_containment = containment_per_token.mean()
            else:
                # Conditional p(SP | active) is correct for choosing a
                # surface, but an off token must pay no Dual-SP penalty.
                dual_weight = self._dual_containment_weight(
                    out_dict, family_probability
                )
                if dual_weight.ndim == 1:
                    dual_weight = dual_weight.unsqueeze(-1)
                dual_containment = (
                    dual_weight * containment_per_token
                ).mean()
            weighted_dual_containment = (
                self.w_dual_containment * dual_containment
            )
            loss = loss + weighted_dual_containment
            loss_dict.update(
                {
                    "dual_containment": dual_containment.item(),
                    "dual_containment_raw_mean": (
                        raw_containment_per_object.mean().item()
                    ),
                    "dual_containment_penalty_mean": (
                        containment_per_object.mean().item()
                    ),
                    "weighted_dual_containment": weighted_dual_containment.item(),
                    "negative_scale_ratio": out_dict[
                        "negative_scale_ratio"
                    ].detach().mean().item(),
                    "dual_containment_violation_only": float(
                        self.dual_containment_mode == "violation_only"
                    ),
                }
            )
        else:
            loss_dict.update(
                {
                    "dual_containment": 0.0,
                    "dual_containment_raw_mean": 0.0,
                    "dual_containment_penalty_mean": 0.0,
                    "weighted_dual_containment": 0.0,
                    "negative_scale_ratio": 0.0,
                    "dual_containment_violation_only": float(
                        self.dual_containment_mode == "violation_only"
                    ),
                }
            )

        if family_probability is not None:
            mean_sp_probability = family_probability.detach().mean()
            learned_probability = self._selection_probabilities(out_dict)
            eligible_existence = learned_probability[:, n_se:]
            expected_sp_count = family_probability.sum(dim=1).mean()
            expected_active_sp_count = (
                eligible_existence * family_probability
            ).sum(dim=1).mean()
            # A family-complexity prior must teach an active query to prefer
            # SE; it must not find the cheaper shortcut of switching the
            # whole primitive off through the existence head.
            family_complexity = (
                eligible_existence.detach() * family_probability
            ).sum(dim=1).mean()
            weighted_family_complexity = (
                self.w_sp_family_complexity * family_complexity
                if "family_choice_probability" in out_dict
                else family_complexity.new_zeros(())
            )
            loss = loss + weighted_family_complexity
            raw_family_probability = out_dict.get("family_choice_probability")
            if raw_family_probability is None:
                soft_sp_probability = mean_sp_probability
            else:
                soft_sp_probability = (
                    raw_family_probability[..., 1].detach().mean()
                )
            loss_dict.update(
                {
                    "sp_family_probability": mean_sp_probability.item(),
                    "se_family_probability": (1.0 - mean_sp_probability).item(),
                    "sp_family_soft_probability": soft_sp_probability.item(),
                    "expected_sp_family_num": expected_sp_count.detach().item(),
                    "expected_active_sp_num": (
                        expected_active_sp_count.detach().item()
                    ),
                    "sp_family_complexity": family_complexity.detach().item(),
                    "weighted_sp_family_complexity": (
                        weighted_family_complexity.detach().item()
                    ),
                }
            )
        else:
            for key in (
                "sp_family_probability",
                "se_family_probability",
                "sp_family_soft_probability",
                "expected_sp_family_num",
                "expected_active_sp_num",
                "sp_family_complexity",
                "weighted_sp_family_complexity",
            ):
                loss_dict[key] = 0.0

        if last_choice_costs_required:
            occupancy_costs = None
            overlap_costs = None
            if self.w_iou > 0.0 or self.w_overlap > 0.0:
                # Draw once, then evaluate all three option gates on this exact
                # same Monte-Carlo sample. Keeping the draw at the call site
                # makes the common-random-number constraint explicit.
                shared_occupancy_sample = self._global_occupancy_queries(
                    batch,
                    out_dict["scale"].device,
                    out_dict["scale"].dtype,
                )
                occupancy_costs, overlap_costs = (
                    self._last_choice_occupancy_costs(
                        batch,
                        out_dict,
                        n_se,
                        diagonal,
                        require_grad=candidate_training_active,
                        candidate_only_grad=candidate_training_active,
                        shared_occupancy_sample=shared_occupancy_sample,
                    )
                )
            selector_result = self._last_choice_loss(
                out_dict,
                last_choice_surface_costs,
                occupancy_costs=occupancy_costs,
                overlap_costs=overlap_costs,
                containment_cost=containment_per_object,
                return_diagnostics=self._capture_last_choice_diagnostics,
                return_target=sampled_hard_active,
            )
            if self._capture_last_choice_diagnostics:
                selector, selector_terms, diagnostics = selector_result
                self._captured_last_choice_diagnostics = {
                    key: value.detach().clone()
                    for key, value in diagnostics.items()
                }
            elif sampled_hard_active:
                selector, selector_terms, last_choice_target = selector_result
            else:
                selector, selector_terms = selector_result
            for component, values in (
                ("surface_p2s_cost", last_choice_surface_p2s_costs),
                ("surface_s2p_cost", last_choice_surface_s2p_costs),
            ):
                for mode_index, mode in enumerate(("off", "se", "sp")):
                    selector_terms[f"last_choice_{component}_{mode}"] = (
                        values[:, mode_index].detach().mean().item()
                    )

        hard_family_probability = None
        if sampled_hard_active:
            hard_choice, sampling_probability, exploration = (
                self._sample_last_choice(last_choice_target)
            )
            assign_probs, effective_gate = self._gated_assignments(
                out_dict,
                batch=batch,
                hard_choice=hard_choice,
            )
            hard_family_probability = hard_choice[:, 2:3]
            family_probability = hard_family_probability

            # Replace the provisional selector-independent mixture with the
            # one sampled complete mode.  Every primary reconstruction term
            # below now sees exactly the same hard off/SE/Dual-SP decision.
            hard_last_p2s = self._mix_family_candidates(
                family_se_p2s_cost,
                dual_p2s_cost,
                hard_family_probability,
            )
            p2s_cost = torch.cat((p2s_cost[:, :-1], hard_last_p2s), dim=1)
            hard_last_distance = self._mix_family_candidates(
                family_se_p2s_distance,
                dual_p2s_distance,
                hard_family_probability,
            )
            point_to_surface = torch.cat(
                (point_to_surface[:, :-1], hard_last_distance), dim=1
            )
            hard_last_support = self._mix_family_candidates(
                family_se_support,
                dual_support,
                hard_family_probability,
            )
            support_per_primitive = torch.cat(
                (support_per_primitive[:, :-1], hard_last_support), dim=1
            )

            p2s_per_primitive = (
                assign_probs * p2s_cost
            ).sum(dim=-1) / n_points
            p2s = p2s_per_primitive.sum(dim=1).mean()
            detached_usage = assign_probs.mean(dim=-1).detach()
            support_weights = normalize_gated_assignments(
                detached_usage.unsqueeze(1), effective_gate.unsqueeze(-1), eps=self.eps
            ).squeeze(1)
            s2p = (
                support_weights * support_per_primitive
            ).sum(dim=-1).mean()
            surface = p2s + self.lambda_support * s2p
            weighted_surface = self.w_surface * surface
            # No other objective has been added except the provisional
            # containment term, which is exactly zero in this mode.
            loss = weighted_surface
            loss_dict.update(
                {
                    "p2s": p2s.item(),
                    "s2p": s2p.item(),
                    "s2p_raw": support_per_primitive.mean().item(),
                    "surface": surface.item(),
                    "weighted_p2s": (self.w_surface * p2s).item(),
                    "weighted_s2p": (
                        self.w_surface * self.lambda_support * s2p
                    ).item(),
                    "weighted_surface": weighted_surface.item(),
                }
            )

            trailing_assignment = assign_probs[:, -1:]
            loss_dict.update(
                {
                    "family_se_p2s": (
                        (trailing_assignment * family_se_p2s_cost)
                        .sum(dim=-1)
                        .div(n_points)
                        .mean()
                        .item()
                    ),
                    "family_dual_sp_p2s": (
                        (trailing_assignment * dual_p2s_cost)
                        .sum(dim=-1)
                        .div(n_points)
                        .mean()
                        .item()
                    ),
                    "sp_family_probability": (
                        hard_family_probability.mean().item()
                    ),
                    "se_family_probability": (
                        1.0 - hard_family_probability.mean().item()
                    ),
                }
            )

            if containment_per_object is not None:
                dual_containment = (
                    hard_family_probability[:, 0]
                    * containment_per_object
                ).mean()
                weighted_dual_containment = (
                    self.w_dual_containment * dual_containment
                )
                loss = loss + weighted_dual_containment
                loss_dict["dual_containment"] = dual_containment.item()
                loss_dict["weighted_dual_containment"] = (
                    weighted_dual_containment.item()
                )

            def conditional_mean(value, mask):
                return (
                    (value * mask).sum() / mask.sum().clamp_min(1.0)
                ).item()

            off_mask, se_mask, sp_mask = hard_choice.unbind(dim=-1)
            active_count = (effective_gate > 0.5).to(
                effective_gate.dtype
            ).sum(dim=-1)
            base_usage = detached_usage[:, :-1].sum(dim=-1)
            trailing_usage = detached_usage[:, -1]
            base_used_count = (
                assign_probs[:, :-1].sum(dim=-1) > 24
            ).to(assign_probs.dtype).sum(dim=-1)
            loss_dict.update(
                {
                    "hard_mode_enabled": 1.0,
                    "hard_mode_exploration_probability": exploration,
                    "hard_mode_sample_probability_off": (
                        sampling_probability[:, 0].mean().item()
                    ),
                    "hard_mode_sample_probability_se": (
                        sampling_probability[:, 1].mean().item()
                    ),
                    "hard_mode_sample_probability_sp": (
                        sampling_probability[:, 2].mean().item()
                    ),
                    "hard_mode_off_fraction": off_mask.mean().item(),
                    "hard_mode_se_fraction": se_mask.mean().item(),
                    "hard_mode_sp_fraction": sp_mask.mean().item(),
                    "hard_mode_active_primitive_num": active_count.mean().item(),
                    "hard_mode_off_active_primitive_num": conditional_mean(
                        active_count, off_mask
                    ),
                    "hard_mode_se_active_primitive_num": conditional_mean(
                        active_count, se_mask
                    ),
                    "hard_mode_sp_active_primitive_num": conditional_mean(
                        active_count, sp_mask
                    ),
                    "hard_mode_sp_base_usage": conditional_mean(
                        base_usage, sp_mask
                    ),
                    "hard_mode_sp_trailing_usage": conditional_mean(
                        trailing_usage, sp_mask
                    ),
                    "hard_mode_sp_assignment_takeover": conditional_mean(
                        trailing_usage, sp_mask
                    ),
                    "hard_mode_sp_base_used_primitive_num": conditional_mean(
                        base_used_count, sp_mask
                    ),
                }
            )
        else:
            for key in (
                "hard_mode_enabled",
                "hard_mode_exploration_probability",
                "hard_mode_sample_probability_off",
                "hard_mode_sample_probability_se",
                "hard_mode_sample_probability_sp",
                "hard_mode_off_fraction",
                "hard_mode_se_fraction",
                "hard_mode_sp_fraction",
                "hard_mode_active_primitive_num",
                "hard_mode_off_active_primitive_num",
                "hard_mode_se_active_primitive_num",
                "hard_mode_sp_active_primitive_num",
                "hard_mode_sp_base_usage",
                "hard_mode_sp_trailing_usage",
                "hard_mode_sp_assignment_takeover",
                "hard_mode_sp_base_used_primitive_num",
            ):
                loss_dict[key] = 0.0

        if candidate_training_active:
            candidate_geometry, candidate_terms = (
                self._last_choice_candidate_geometry_loss(
                    last_choice_surface_costs,
                    occupancy_costs=occupancy_costs,
                    overlap_costs=overlap_costs,
                    containment_cost=containment_per_object,
                )
            )
            weighted_candidate_geometry = (
                self.w_last_choice_candidate_geometry * candidate_geometry
            )
            loss = loss + weighted_candidate_geometry
            loss_dict.update(candidate_terms)
            loss_dict["weighted_last_choice_candidate_geometry"] = (
                weighted_candidate_geometry.item()
            )
            loss_dict["last_choice_candidate_geometry_enabled"] = 1.0
        else:
            for key in (
                "last_choice_candidate_geometry",
                "last_choice_candidate_se_cost",
                "last_choice_candidate_sp_cost",
                "last_choice_candidate_se_gradient_scale",
                "last_choice_candidate_sp_gradient_scale",
                "weighted_last_choice_candidate_geometry",
            ):
                loss_dict[key] = 0.0
            loss_dict["last_choice_candidate_geometry_enabled"] = 0.0
        if last_choice_active:
            weighted_selector = self.w_last_choice * selector
            loss = loss + weighted_selector
            loss_dict.update(selector_terms)
            loss_dict["weighted_last_choice"] = weighted_selector.item()
            loss_dict["last_choice_enabled"] = 1.0
            loss_dict["last_choice_counterfactual_logged"] = 1.0
        elif eval_counterfactual_logging:
            # These metrics are read-only: validation (and binary warm-up)
            # ``all`` remains the
            # ordinary reconstruction objective and no selector loss is
            # added.  The fixed validation set and deterministic occupancy
            # subsampling make the epoch trajectories directly comparable.
            loss_dict.update(selector_terms)
            loss_dict["weighted_last_choice"] = 0.0
            loss_dict["last_choice_enabled"] = 0.0
            loss_dict["last_choice_counterfactual_logged"] = 1.0
        else:
            for key in (
                "last_choice_loss",
                "weighted_last_choice",
                "last_choice_off_probability",
                "last_choice_se_probability",
                "last_choice_sp_probability",
                "last_choice_target_off",
                "last_choice_target_se",
                "last_choice_target_sp",
                "last_choice_oracle_off_fraction",
                "last_choice_oracle_se_fraction",
                "last_choice_oracle_sp_fraction",
                "last_choice_off_cost",
                "last_choice_se_cost",
                "last_choice_sp_cost",
            ):
                loss_dict[key] = 0.0
            for component in (
                "surface_p2s_cost",
                "surface_s2p_cost",
                "surface_cost",
                "occupancy_cost",
                "weighted_occupancy_cost",
                "overlap_cost",
                "weighted_overlap_cost",
                "containment_cost",
                "weighted_containment_cost",
                "complexity_cost",
                "total_cost",
            ):
                for mode in ("off", "se", "sp"):
                    loss_dict[f"last_choice_{component}_{mode}"] = 0.0
            loss_dict["last_choice_enabled"] = 0.0
            loss_dict["last_choice_counterfactual_logged"] = 0.0

        if self.w_iou > 0.0 or self.w_overlap > 0.0:
            (
                global_iou_loss,
                global_overlap,
                global_terms,
            ) = (
                self._global_occupancy_regularizers(
                    batch,
                    out_dict,
                    n_se,
                    diagonal,
                    existence=effective_gate,
                    family_probability_override=hard_family_probability,
                )
            )
            weighted_global_iou = self.w_iou * global_iou_loss
            overlap_enabled = self._global_overlap_enabled()
            weighted_global_overlap = (
                self.w_overlap * global_overlap
                if overlap_enabled
                else global_overlap.new_zeros(())
            )
            loss = (
                loss
                + weighted_global_iou
                + weighted_global_overlap
            )
            loss_dict.update(global_terms)
            loss_dict.update(
                {
                    "iou": global_terms["global_occupancy_iou"],
                    "global_occupancy_iou_loss": global_iou_loss.item(),
                    "global_occupancy_overlap": global_overlap.item(),
                    "weighted_global_occupancy_iou": weighted_global_iou.item(),
                    "weighted_global_occupancy_overlap": weighted_global_overlap.item(),
                    "global_occupancy_overlap_enabled": float(overlap_enabled),
                }
            )
        else:
            for key in (
                "global_occupancy_iou",
                "global_occupancy_hard_iou",
                "global_occupancy_thresholded_soft_iou",
                "global_occupancy_exact_hard_iou",
                "global_occupancy_exact_hard_iou_enabled",
                "global_occupancy_iou_loss",
                "global_inside_coverage",
                "global_outside_leak",
                "global_occupancy_overlap",
                "weighted_global_occupancy_iou",
                "weighted_global_occupancy_overlap",
                "global_occupancy_overlap_enabled",
                "global_occupancy_points",
            ):
                loss_dict[key] = 0.0
        for name, start, end in (("se", 0, n_se), ("sp", n_se, n_primitives)):
            if end > start:
                loss_dict[f"{name}_p2s"] = (
                    p2s_per_primitive[:, start:end].sum(dim=1).mean().item()
                )
                loss_dict[f"{name}_s2p"] = (
                    support_per_primitive[:, start:end].mean().item()
                )
                loss_dict[f"{name}_usage"] = (
                    detached_usage[:, start:end].sum(dim=1).mean().item()
                )
                learned_probability = self._selection_probabilities(out_dict)
                loss_dict[f"{name}_exist_probability"] = (
                    learned_probability[:, start:end].mean().detach().item()
                )
            else:
                for suffix in ("p2s", "s2p", "usage", "exist_probability"):
                    loss_dict[f"{name}_{suffix}"] = 0.0
        if family_probability is not None:
            trailing_usage = detached_usage[:, n_se:]
            loss_dict["family_token_usage"] = (
                trailing_usage.sum(dim=1).mean().item()
            )
            loss_dict["sp_usage"] = (
                trailing_usage * family_probability.detach()
            ).sum(dim=1).mean().item()
            loss_dict["family_se_usage"] = (
                trailing_usage * (1.0 - family_probability.detach())
            ).sum(dim=1).mean().item()
        else:
            loss_dict["family_token_usage"] = 0.0
            loss_dict["family_se_usage"] = 0.0

        learned_gate = self._selection_probabilities(out_dict)

        warmup_active = (
            self.training
            and self.warmup_tokens > 0
            and self.warmup_epochs > 0
            and self.current_epoch < self.warmup_epochs
        )
        if warmup_active:
            warmup_loss, warmup_terms = self._warmup(
                batch,
                out_dict,
                point_to_surface / diagonal[:, None, None],
                support_per_primitive,
                batch_size,
                n_points,
                n_primitives,
            )
            loss = loss + warmup_loss
            loss_dict.update(warmup_terms)
        else:
            for key in (
                "warmup_geometry",
                "warmup_routing",
                "warmup_logit_gap",
                "warmup_sp_probability",
                "weighted_warmup",
            ):
                loss_dict[key] = 0.0

        if self.w_ext > 0.0:
            existence_prediction = out_dict.get(
                "legacy_exist", out_dict["exist"]
            )
            existence = self._existence_loss(
                self._existence_assignments(
                    out_dict,
                    effective_assignments=assign_probs.transpose(1, 2),
                ),
                existence_prediction,
                ignore_last="last_choice_probability" in out_dict,
            )
            loss = loss + self.w_ext * existence
            loss_dict["exist_loss"] = existence.item()
            loss_dict["weighted_existence"] = (self.w_ext * existence).item()
        else:
            loss_dict["weighted_existence"] = 0.0

        if self.w_sps > 0.0:
            sparsity = self._sparsity_loss(
                self._sparsity_assignments(
                    out_dict, assign_probs.transpose(1, 2)
                )
            )
            loss = loss + self.w_sps * sparsity
            loss_dict["sparsity_loss"] = sparsity.item()
            loss_dict["weighted_sparsity"] = (self.w_sps * sparsity).item()
        else:
            loss_dict["weighted_sparsity"] = 0.0

        loss_dict["expected_prim_num"] = learned_gate.sum(dim=-1).mean().detach().item()
        loss_dict.update(
            self._replacement_diagnostics(
                out_dict.get("last_choice_replacement_mask"), learned_gate
            )
        )
        # Scalars only: the trainer accumulates and formats every entry.
        token_usage = detached_usage.mean(dim=0)
        token_support = support_per_primitive.detach().mean(dim=0)
        raw_family_choice = out_dict.get("family_choice_probability")
        per_token_soft_sp = None
        per_token_selected_sp = None
        if raw_family_choice is not None:
            if (
                raw_family_choice.ndim != 3
                or raw_family_choice.shape[-1] != 2
            ):
                raise ValueError(
                    "family_choice_probability must have shape [B, K, 2]"
                )
            per_token_soft_sp = raw_family_choice[..., 1].detach()
            per_token_selected_sp = (
                raw_family_choice.detach().argmax(dim=-1) == 1
            ).to(raw_family_choice.dtype)
        for index in range(n_primitives):
            loss_dict[f"token_{index:02d}_usage"] = token_usage[index].item()
            loss_dict[f"token_{index:02d}_support"] = token_support[index].item()
            eligible_index = index - n_se
            eligible = family_probability is not None and eligible_index >= 0
            loss_dict[f"token_{index:02d}_family_eligible"] = float(eligible)
            if eligible:
                token_sp_probability = family_probability[
                    :, eligible_index
                ].detach()
                loss_dict[f"token_{index:02d}_sp_probability"] = (
                    token_sp_probability.mean().item()
                )
                loss_dict[f"token_{index:02d}_sp_usage"] = (
                    detached_usage[:, index] * token_sp_probability
                ).mean().item()
            else:
                loss_dict[f"token_{index:02d}_sp_probability"] = 0.0
                loss_dict[f"token_{index:02d}_sp_usage"] = 0.0
            # These unambiguous fields are emitted only by the new per-token
            # family architecture.  Keeping them out of legacy runs preserves
            # resumed history.csv schemas for older ternary checkpoints.
            if per_token_soft_sp is not None:
                if eligible:
                    soft_probability = per_token_soft_sp[:, eligible_index]
                    selected_fraction = per_token_selected_sp[
                        :, eligible_index
                    ]
                    loss_dict[
                        f"token_{index:02d}_sp_soft_probability"
                    ] = soft_probability.mean().item()
                    # Keep the historical name as a soft-probability alias in
                    # this architecture; hard routing has its own field.
                    loss_dict[f"token_{index:02d}_sp_probability"] = (
                        soft_probability.mean().item()
                    )
                    loss_dict[
                        f"token_{index:02d}_sp_selected_fraction"
                    ] = selected_fraction.mean().item()
                else:
                    loss_dict[
                        f"token_{index:02d}_sp_soft_probability"
                    ] = 0.0
                    loss_dict[
                        f"token_{index:02d}_sp_selected_fraction"
                    ] = 0.0
        loss_dict["all"] = loss.item()
        return loss, loss_dict

    def _check_input_scale(self, points, diagonal):
        """Verify once that the fast search's precondition actually holds.

        The matmul distance shortcut loses the true nearest neighbour when the
        cloud is far from the origin compared with its own size.  One reduction
        on the first batch is cheap; a silently mis-centred dataset is not.
        """

        self._checked_input_scale = True
        offset = points.mean(dim=1).norm(dim=-1) / diagonal
        worst = offset.max().item()
        if worst > self.max_centre_offset:
            raise ValueError(
                f"Input clouds are centred {worst:.1f} diagonals from the "
                "origin; the fast nearest-neighbour search is only validated "
                "for mean-centred inputs. Normalise the data or set "
                "loss.approximate_search=false."
            )

    def _warmup_mask(self, batch, batch_size, device, dtype):
        mask = batch.get("sp_warmup_mask")
        if mask is None:
            if self.warmup_require_mask:
                raise ValueError(
                    "Warm-up is active, but the batch has no sp_warmup_mask. "
                    "Provide an explicit sample mask or set warmup_epochs=0."
                )
            return torch.ones(batch_size, device=device, dtype=dtype)
        mask = torch.as_tensor(mask, device=device)
        if mask.ndim == 2 and mask.shape[1] == 1:
            mask = mask[:, 0]
        if mask.ndim != 1 or mask.shape[0] != batch_size:
            raise ValueError("sp_warmup_mask must have shape [B] or [B, 1]")
        return mask.to(dtype=dtype).clamp(0.0, 1.0)

    def _warmup_logit_spread(self, assign_logits):
        """Default local statistic; distributed experiments may supply a global one."""
        return assign_logits.detach().std().clamp_min(self.eps)

    def _warmup(
        self,
        batch,
        out_dict,
        normalized_point_to_surface,
        support_per_primitive,
        batch_size,
        n_points,
        n_primitives,
    ):
        """Wake trailing queries using the configured fixed family mixture."""

        if self.warmup_tokens > n_primitives:
            raise ValueError("warmup_tokens exceeds the number of primitives")
        start = n_primitives - self.warmup_tokens
        device = normalized_point_to_surface.device
        mask = self._warmup_mask(
            batch, batch_size, device, normalized_point_to_surface.dtype
        )
        selected = mask.sum().clamp_min(1.0)

        # Unclipped on purpose: a dormant query starts far from the object.
        geometry_per_sample = normalized_point_to_surface[:, start:].min(
            dim=1
        ).values.mean(dim=-1) + self.warmup_support * support_per_primitive[
            :, start:
        ].mean(dim=-1)
        geometry = (mask * geometry_per_sample).sum() / selected

        assign_logits = out_dict.get("assign_logits")
        if assign_logits is None:
            raise ValueError(
                "Warm-up requires pre-softmax assign_logits; enable "
                "superflex.emit_assign_logits for this configuration"
            )
        expected = (batch_size, n_points, n_primitives)
        if assign_logits.shape != expected:
            raise ValueError(
                f"assign_logits must have shape {expected}, got "
                f"{tuple(assign_logits.shape)}"
            )
        # A softmax-mass objective is useless here: the decoder's logits are
        # unnormalised dot products with a spread of order 100, so a dormant
        # query sits ~2 standard deviations below its competitors and its mass
        # gradient vanishes with the mass itself.  Hinge on the normalised
        # logit gap instead, which keeps an O(1/spread) gradient.
        spread = self._warmup_logit_spread(assign_logits)
        if start == 0:
            routing = normalized_point_to_surface.new_zeros(())
            gap = routing
        else:
            best_other = assign_logits[..., :start].max(dim=-1).values.detach()
            gap = (best_other.unsqueeze(-1) - assign_logits[..., start:]) / spread
            routing_per_sample = torch.relu(
                gap - self.warmup_target_gap
            ).mean(dim=(-1, -2))
            routing = (mask * routing_per_sample).sum() / selected

        warmup_loss = (
            self.w_warmup_geometry * geometry
            + self.w_warmup_routing * routing
        )
        return warmup_loss, {
            "warmup_geometry": geometry.item(),
            "warmup_routing": routing.item(),
            "warmup_logit_gap": gap.mean().item(),
            "warmup_sp_probability": self.warmup_sp_probability,
            "weighted_warmup": warmup_loss.item(),
        }


__all__ = ["BidirectionalSurfaceLoss"]
