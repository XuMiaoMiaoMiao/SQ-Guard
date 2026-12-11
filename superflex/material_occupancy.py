"""Exact exported material occupancy for SE and adaptive Dual-SP models.

This module is deliberately independent of the differentiable occupancy loss.
Evaluation should compare models with the same Boolean definition instead of
thresholding two different soft approximations of the primitive union.
"""

from __future__ import annotations

import torch

from superflex.geometry import (
    PRIMITIVE_SUPERELLIPSOID,
    PRIMITIVE_SUPERPARABOLOID,
)
from superflex.loss.shell_occupancy import dual_superparaboloid_occupancy
from superflex.loss.utils import sdf_batch


HARD_MATERIAL_IOU_DEFINITION = "hard_material_union_v1"

_NEGATIVE_KEYS = (
    "negative_scale",
    "negative_shape",
    "negative_tapering",
    "negative_trans",
)
_FAMILY_SE_KEYS = (
    "family_se_shape",
    "family_se_tapering",
    "family_se_bending_k",
    "family_se_bending_a",
)
_SE_KEYS = (
    "scale",
    "shape",
    "rotate",
    "trans",
    "tapering",
    "bending_k",
    "bending_a",
)


def _require_complete(output: dict, keys: tuple[str, ...], label: str) -> None:
    present = {key for key in keys if key in output}
    if present != set(keys):
        missing = sorted(set(keys) - present)
        raise ValueError(f"{label} is incomplete; missing {missing}")


def _se_geometry(output: dict, start: int, stop: int) -> dict:
    return {
        key: value[:, start:stop]
        for key, value in output.items()
        if key in _SE_KEYS and torch.is_tensor(value)
    }


def _hard_se_occupancy(
    output: dict, points: torch.Tensor, start: int, stop: int
) -> torch.Tensor:
    if stop <= start:
        return torch.empty(
            points.shape[0],
            0,
            points.shape[1],
            dtype=torch.bool,
            device=points.device,
        )
    return sdf_batch(
        points, _se_geometry(output, start, stop), use_floor=True
    ) <= 0.0


def _adaptive_candidate_occupancy(
    output: dict,
    points: torch.Tensor,
    primitive_type: torch.Tensor,
    n_candidates: int,
) -> torch.Tensor:
    _require_complete(output, _NEGATIVE_KEYS, "Dual-SP geometry")
    _require_complete(output, _FAMILY_SE_KEYS, "candidate SE geometry")
    _require_complete(output, ("tapering",), "Dual-SP outer geometry")

    candidate_se = {
        "scale": output["scale"][:, -n_candidates:],
        "shape": output["family_se_shape"],
        "rotate": output["rotate"][:, -n_candidates:],
        "trans": output["trans"][:, -n_candidates:],
        "tapering": output["family_se_tapering"],
        "bending_k": output["family_se_bending_k"],
        "bending_a": output["family_se_bending_a"],
    }
    se_inside = sdf_batch(points, candidate_se, use_floor=True) <= 0.0
    sp_inside = dual_superparaboloid_occupancy(
        points,
        output["scale"][:, -n_candidates:],
        output["shape"][:, -n_candidates:],
        output["tapering"][:, -n_candidates:],
        output["rotate"][:, -n_candidates:],
        output["trans"][:, -n_candidates:],
        output["negative_scale"],
        output["negative_shape"],
        output["negative_tapering"],
        output["negative_trans"],
        hard=True,
    )
    selected_sp = (
        primitive_type[:, -n_candidates:] == PRIMITIVE_SUPERPARABOLOID
    ).unsqueeze(-1)
    return torch.where(selected_sp, sp_inside, se_inside)


def _candidate_count(
    output: dict, batch_size: int, n_primitives: int
) -> int:
    """Validate and return the number of trailing selectable candidates."""

    shape = output["family_se_shape"]
    if shape.ndim != 3 or shape.shape[0] != batch_size:
        raise ValueError("family_se_shape must have shape [B, K, 2]")
    count = int(shape.shape[1])
    if count < 1 or count > n_primitives:
        raise ValueError("selectable family candidate count must lie in [1, P]")
    for key in _FAMILY_SE_KEYS:
        value = output[key]
        if value.shape[:2] != (batch_size, count):
            raise ValueError(f"{key} must share [B, K] with family_se_shape")
    for key in _NEGATIVE_KEYS:
        value = output[key]
        if value.shape[:2] != (batch_size, count):
            raise ValueError(f"{key} must share [B, K] with family_se_shape")
    probability = output.get("sp_family_probability")
    if probability is not None and probability.shape != (
        batch_size,
        count,
        1,
    ):
        raise ValueError("sp_family_probability must have shape [B, K, 1]")
    return count


def hard_material_occupancy(output: dict, points: torch.Tensor) -> torch.Tensor:
    """Return the exported Boolean material union with shape ``[B, Q]``.

    Ordinary primitives use the exact ``SDF <= 0`` SE test.  For each adaptive
    trailing query, the exported family chooses either its separately decoded
    SE geometry or the Boolean difference ``outer-SP AND NOT inner-SP``.
    Primitive existence is thresholded once at ``> 0.5`` before a Boolean
    union.  No loss temperature or soft family probability is used.
    """

    if points.ndim != 3 or points.shape[-1] != 3:
        raise ValueError("points must have shape [B, Q, 3]")
    required = ("scale", "shape", "rotate", "trans", "exist")
    missing = [key for key in required if key not in output]
    if missing:
        raise ValueError(f"material occupancy output is missing {missing}")

    scale = output["scale"]
    if scale.ndim != 3 or scale.shape[-1] != 3:
        raise ValueError("scale must have shape [B, P, 3]")
    batch_size, n_primitives = scale.shape[:2]
    if points.shape[0] != batch_size:
        raise ValueError("points and primitive outputs must have matching batches")
    if points.device != scale.device:
        raise ValueError("points and primitive outputs must be on the same device")
    existence = output["exist"]
    if existence.shape != (batch_size, n_primitives, 1):
        raise ValueError("exist must have shape [B, P, 1]")

    primitive_type = output.get("primitive_type")
    if primitive_type is None:
        primitive_type = torch.full(
            (batch_size, n_primitives),
            PRIMITIVE_SUPERELLIPSOID,
            dtype=torch.uint8,
            device=scale.device,
        )
    if primitive_type.shape != (batch_size, n_primitives):
        raise ValueError("primitive_type must have shape [B, P]")
    valid = (primitive_type == PRIMITIVE_SUPERELLIPSOID) | (
        primitive_type == PRIMITIVE_SUPERPARABOLOID
    )
    if not torch.all(valid):
        raise ValueError("primitive_type contains an unknown primitive family")

    adaptive = any(key in output for key in _FAMILY_SE_KEYS) or (
        "last_choice_probability" in output
    )
    if adaptive:
        _require_complete(output, _FAMILY_SE_KEYS, "candidate SE geometry")
        _require_complete(output, _NEGATIVE_KEYS, "Dual-SP geometry")
        n_candidates = _candidate_count(output, batch_size, n_primitives)
        n_base = n_primitives - n_candidates
        if torch.any(
            primitive_type[:, :n_base] != PRIMITIVE_SUPERELLIPSOID
        ):
            raise ValueError(
                "only trailing selectable tokens may select Dual-SP"
            )
        base = _hard_se_occupancy(output, points, 0, n_base)
        candidate = _adaptive_candidate_occupancy(
            output, points, primitive_type, n_candidates
        )
        per_primitive = torch.cat((base, candidate), dim=1)
    elif torch.any(primitive_type == PRIMITIVE_SUPERPARABOLOID):
        _require_complete(output, _NEGATIVE_KEYS, "Dual-SP geometry")
        _require_complete(output, ("tapering",), "Dual-SP outer geometry")
        if not torch.all(
            primitive_type[:, -1] == PRIMITIVE_SUPERPARABOLOID
        ) or torch.any(
            primitive_type[:, :-1] != PRIMITIVE_SUPERELLIPSOID
        ):
            raise ValueError("the supported fixed Dual-SP must be the trailing token")
        base = _hard_se_occupancy(output, points, 0, n_primitives - 1)
        candidate = dual_superparaboloid_occupancy(
            points,
            output["scale"][:, -1:],
            output["shape"][:, -1:],
            output["tapering"][:, -1:],
            output["rotate"][:, -1:],
            output["trans"][:, -1:],
            output["negative_scale"],
            output["negative_shape"],
            output["negative_tapering"],
            output["negative_trans"],
            hard=True,
        )
        per_primitive = torch.cat((base, candidate), dim=1)
    else:
        per_primitive = _hard_se_occupancy(
            output, points, 0, n_primitives
        )

    active = existence.squeeze(-1) > 0.5
    return (per_primitive & active.unsqueeze(-1)).any(dim=1)


def hard_material_iou(
    output: dict, points: torch.Tensor, target: torch.Tensor
) -> torch.Tensor:
    """Per-object IoU under :data:`HARD_MATERIAL_IOU_DEFINITION`."""

    if target.shape != points.shape[:2]:
        raise ValueError("target must have shape [B, Q]")
    prediction = hard_material_occupancy(output, points)
    target = target.to(device=prediction.device).bool()
    intersection = (prediction & target).sum(dim=-1).float()
    union = (prediction | target).sum(dim=-1).float().clamp_min(1.0)
    return intersection / union


__all__ = [
    "HARD_MATERIAL_IOU_DEFINITION",
    "hard_material_iou",
    "hard_material_occupancy",
]
