"""Deterministic replacement gates for the adaptive trailing primitive.

The trailing SE/Dual-SP candidate should compete with an ordinary SE rather
than always being appended to an already complete decomposition.  Selection
is based only on decoder routing: among active legacy SEs, replace the one
whose spatial routing distribution has the largest cosine overlap with the
trailing query.  No category labels or ground-truth primitive types enter
this decision.
"""

from __future__ import annotations

import torch


def normalize_gated_assignments(
    assign_matrix_raw: torch.Tensor,
    existence: torch.Tensor,
    *,
    assign_logits: torch.Tensor | None = None,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Apply primitive gates and normalize point routing stably.

    Using logits avoids the underflow in ``softmax(logits) * gate`` when a
    forced intervention disables the previously dominant query.  The raw
    matrix fallback keeps compatibility with synthetic and older outputs that
    do not carry decoder logits.
    """

    if assign_matrix_raw.ndim != 3:
        raise ValueError("assign_matrix_raw must have shape [B, N, P]")
    if existence.shape != (
        assign_matrix_raw.shape[0],
        assign_matrix_raw.shape[2],
        1,
    ):
        raise ValueError("existence must have shape [B, P, 1]")
    if eps <= 0.0:
        raise ValueError("eps must be positive")

    gate = existence.squeeze(-1).clamp(0.0, 1.0)
    if assign_logits is not None:
        if assign_logits.shape != assign_matrix_raw.shape:
            raise ValueError("assign_logits and assign_matrix_raw must match")
        positive = gate > 0.0
        # Keep this path tensor-only: a Python conditional on a CUDA reduction
        # synchronizes the device once per decoder layer.  Normal callers
        # already guarantee a live primitive, while this deterministic fallback
        # also makes the helper well-defined for an accidentally all-zero row.
        has_positive = positive.any(dim=-1, keepdim=True)
        fallback = torch.zeros_like(gate).scatter(
            1, gate.argmax(dim=-1, keepdim=True), 1.0
        )
        gate = torch.where(has_positive, gate, fallback)
        positive = gate > 0.0
        safe_gate = torch.where(positive, gate, torch.ones_like(gate))
        log_gate = safe_gate.log().masked_fill(~positive, -torch.inf)
        return torch.softmax(assign_logits + log_gate.unsqueeze(1), dim=-1)

    # Legacy/synthetic outputs cannot recover logits already lost to
    # underflow. Still preserve unit mass: never divide positive mass by a
    # larger epsilon, which silently discounts reconstruction losses.
    gated = assign_matrix_raw * gate.unsqueeze(1)
    mass = gated.sum(dim=-1, keepdim=True)
    gate_mass = gate.sum(dim=-1, keepdim=True)
    fallback = gate / torch.where(gate_mass > 0, gate_mass, torch.ones_like(gate_mass))
    first = torch.zeros_like(gate).scatter(1, gate.argmax(-1, keepdim=True), 1.0)
    fallback = torch.where(gate_mass > 0, fallback, first).unsqueeze(1)
    normalized = gated / torch.where(mass > 0, mass, torch.ones_like(mass))
    return torch.where(mass > 0, normalized, fallback)


def select_overlapping_se(
    legacy_exist: torch.Tensor,
    assign_matrix_raw: torch.Tensor,
    *,
    assign_logits: torch.Tensor | None = None,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Return a one-hot mask over replaceable ordinary SE queries.

    Args:
        legacy_exist: Legacy existence probabilities with shape ``[B, P, 1]``.
        assign_matrix_raw: Ungated decoder routing with shape ``[B, N, P]``.
        assign_logits: Optional pre-softmax routing logits with the same shape.

    The trailing query is never part of the returned mask.  A row is all zero
    when no ordinary SE is active, so turning the trailing query on cannot
    accidentally remove the only available reconstruction.
    """

    if legacy_exist.ndim != 3 or legacy_exist.shape[-1] != 1:
        raise ValueError("legacy_exist must have shape [B, P, 1]")
    if assign_matrix_raw.ndim != 3:
        raise ValueError("assign_matrix_raw must have shape [B, N, P]")
    if (
        assign_matrix_raw.shape[0] != legacy_exist.shape[0]
        or assign_matrix_raw.shape[2] != legacy_exist.shape[1]
    ):
        raise ValueError("replacement inputs must have matching B and P")
    if legacy_exist.shape[1] < 2:
        raise ValueError("replacement requires at least one ordinary SE")
    if assign_logits is not None and assign_logits.shape != assign_matrix_raw.shape:
        raise ValueError("assign_logits and assign_matrix_raw must match")
    if eps <= 0.0:
        raise ValueError("eps must be positive")

    with torch.no_grad():
        if assign_logits is not None:
            # ``assign_matrix_raw`` is softmaxed over queries.  A dormant query
            # can therefore underflow to exact zeros when another query wins a
            # point by hundreds of logits.  log_softmax keeps those relative
            # values finite; normalizing over points then reconstructs a stable
            # spatial distribution for every query.
            log_routing = torch.log_softmax(assign_logits, dim=-1)
            spatial_routing = torch.softmax(log_routing, dim=1)
            informative = torch.ones(
                spatial_routing.shape[0],
                spatial_routing.shape[2],
                dtype=torch.bool,
                device=spatial_routing.device,
            )
        else:
            # Compatibility path for synthetic/older outputs without logits.
            # Explicitly mark zero-mass columns as uninformative instead of
            # allowing an arbitrary cosine argmax over all-zero vectors.
            nonnegative = assign_matrix_raw.clamp_min(0.0)
            mass = nonnegative.sum(dim=1, keepdim=True)
            informative = mass.squeeze(1) > eps
            spatial_routing = nonnegative / mass.clamp_min(eps)

        base_assignment = spatial_routing[..., :-1]
        trailing_assignment = spatial_routing[..., -1:]
        numerator = (base_assignment * trailing_assignment).sum(dim=1)
        denominator = (
            base_assignment.square().sum(dim=1).sqrt()
            * trailing_assignment.square().sum(dim=1).sqrt()
        ).clamp_min(eps)
        overlap = numerator / denominator

        active = legacy_exist[:, :-1, 0] > 0.5
        routing_candidate = (
            active
            & informative[:, :-1]
            & informative[:, -1:].expand_as(active)
        )
        routing_index = overlap.masked_fill(
            ~routing_candidate, -torch.inf
        ).argmax(dim=-1, keepdim=True)

        # Raw-only callers can contain no routing information.  They still
        # obey replacement semantics by choosing the most confidently active
        # legacy SE, rather than silently defaulting to query zero.
        existence_score = legacy_exist[:, :-1, 0].masked_fill(
            ~active, -torch.inf
        )
        fallback_index = existence_score.argmax(dim=-1, keepdim=True)
        index = torch.where(
            routing_candidate.any(dim=-1, keepdim=True),
            routing_index,
            fallback_index,
        )
        mask = torch.zeros_like(overlap).scatter(1, index, 1.0)
        mask = mask * active.any(dim=-1, keepdim=True).to(mask.dtype)
    return mask


def apply_last_choice_replacement(
    legacy_exist: torch.Tensor,
    on_probability: torch.Tensor,
    replacement_mask: torch.Tensor,
    *,
    ensure_nonempty: bool,
) -> torch.Tensor:
    """Apply one replacement with the same soft/hard trailing on gate.

    During training, a soft on-probability smoothly suppresses the selected
    ordinary SE.  At inference it is exactly zero or one.  The optional
    non-empty fallback matches SuperFlex export semantics for the off case.
    """

    if legacy_exist.ndim != 3 or legacy_exist.shape[-1] != 1:
        raise ValueError("legacy_exist must have shape [B, P, 1]")
    if on_probability.shape != (legacy_exist.shape[0], 1, 1):
        raise ValueError("on_probability must have shape [B, 1, 1]")
    expected = (legacy_exist.shape[0], legacy_exist.shape[1] - 1)
    if replacement_mask.shape != expected:
        raise ValueError(f"replacement_mask must have shape {expected}")

    base = legacy_exist[:, :-1]
    suppression = on_probability * replacement_mask.unsqueeze(-1)
    base = base * (1.0 - suppression)
    existence = torch.cat((base, on_probability), dim=1)

    if ensure_nonempty:
        empty = (existence > 0.5).sum(dim=1, keepdim=True) == 0
        fallback_index = legacy_exist[:, :-1].argmax(dim=1, keepdim=True)
        fallback = torch.zeros_like(existence)
        fallback.scatter_(1, fallback_index, 1.0)
        existence = torch.where(empty, fallback, existence)
    return existence


def replacement_gate_from_output(
    output: dict,
    assign_matrix_raw: torch.Tensor,
    *,
    assign_logits: torch.Tensor | None = None,
    ensure_nonempty: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build the replacement mask and unified existence gate for a model output."""

    missing = [key for key in ("legacy_exist", "exist") if key not in output]
    if missing:
        raise ValueError(f"replacement output is missing {missing}")
    mask = select_overlapping_se(
        output["legacy_exist"],
        assign_matrix_raw,
        assign_logits=assign_logits,
    )
    existence = apply_last_choice_replacement(
        output["legacy_exist"],
        output["exist"][:, -1:],
        mask,
        ensure_nonempty=ensure_nonempty,
    )
    return existence, mask


__all__ = [
    "apply_last_choice_replacement",
    "normalize_gated_assignments",
    "replacement_gate_from_output",
    "select_overlapping_se",
]
