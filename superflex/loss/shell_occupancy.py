"""Differentiable material occupancy for the positive-negative Dual-SP."""

from __future__ import annotations

import math

import torch


_EPS = 1e-8
_LOG_POWER_MIN = -30.0
_LOG_POWER_MAX = math.log(1e6)


def _positive_power(base: torch.Tensor, exponent: torch.Tensor) -> torch.Tensor:
    """Stable positive power, including the zero and far-field cases."""

    positive = base > 0
    safe = torch.where(positive, base, torch.ones_like(base))
    log_value = (exponent * torch.log(safe)).clamp(
        min=_LOG_POWER_MIN, max=_LOG_POWER_MAX
    )
    return torch.where(positive, torch.exp(log_value), torch.zeros_like(base))


def _solid_margins(
    points: torch.Tensor,
    scale: torch.Tensor,
    shape: torch.Tensor,
    tapering: torch.Tensor,
    rotation: torch.Tensor,
    translation: torch.Tensor,
) -> torch.Tensor:
    """Inside margins for a rim-capped superparaboloid solid."""

    if points.ndim != 3 or points.shape[-1] != 3:
        raise ValueError("points must have shape [B, Q, 3]")
    if scale.ndim != 3 or scale.shape[-1] != 3:
        raise ValueError("scale must have shape [B, P, 3]")
    if shape.shape != (*scale.shape[:2], 2):
        raise ValueError("shape must have shape [B, P, 2]")
    if tapering.shape != shape.shape:
        raise ValueError("tapering must have shape [B, P, 2]")

    centred = points[:, None] - translation[:, :, None]
    local = torch.einsum(
        "bpij,bpqj->bpqi", rotation.transpose(-2, -1), centred
    )
    z_normalized = local[..., 2] / scale[..., 2, None].clamp_min(_EPS)

    factor_x = (1.0 + tapering[..., 0, None] * z_normalized).clamp_min(_EPS)
    factor_y = (1.0 + tapering[..., 1, None] * z_normalized).clamp_min(_EPS)
    x = local[..., 0] / factor_x
    y = local[..., 1] / factor_y

    epsilon_1 = shape[..., 0, None].clamp_min(1e-4)
    epsilon_2 = shape[..., 1, None].clamp_min(1e-4)
    x_unit = (x / scale[..., 0, None].clamp_min(_EPS)).abs()
    y_unit = (y / scale[..., 1, None].clamp_min(_EPS)).abs()
    radial_power = _positive_power(x_unit, 2.0 / epsilon_2) + _positive_power(
        y_unit, 2.0 / epsilon_2
    )
    radius = _positive_power(radial_power, 0.5 * epsilon_2)
    surface_height = 2.0 * _positive_power(radius, 2.0 / epsilon_1) - 1.0
    return torch.stack(
        (1.0 - radius, 1.0 - z_normalized, z_normalized - surface_height),
        dim=-1,
    )


def _solid_occupancy(
    points,
    scale,
    shape,
    tapering,
    rotation,
    translation,
    *,
    temperature,
    hard,
):
    if temperature <= 0.0:
        raise ValueError("temperature must be positive")
    margins = _solid_margins(
        points, scale, shape, tapering, rotation, translation
    )
    if hard:
        return (margins >= 0.0).all(dim=-1)
    return torch.sigmoid(margins / temperature).prod(dim=-1)


def superparaboloid_solid_occupancy(
    points,
    scale,
    shape,
    tapering,
    rotation,
    translation,
    *,
    temperature=0.01,
    hard=False,
):
    """Occupancy of one rim-capped SP solid."""

    return _solid_occupancy(
        points,
        scale,
        shape,
        tapering,
        rotation,
        translation,
        temperature=temperature,
        hard=hard,
    )


def superparaboloid_solid_containment_violation(
    points,
    scale,
    shape,
    tapering,
    rotation,
    translation,
):
    """Dimensionless amount by which points lie outside an SP solid.

    The three analytic solid margins are non-negative for every point inside
    the rim-capped superparaboloid.  Taking the largest negative-margin
    violation therefore gives exactly zero throughout the valid interior,
    including arbitrarily close to the boundary, and a positive gradient only
    after a point has actually escaped the outer solid.
    """

    margins = _solid_margins(
        points, scale, shape, tapering, rotation, translation
    )
    return torch.relu(-margins).amax(dim=-1)


def dual_superparaboloid_occupancy(
    points,
    outer_scale,
    outer_shape,
    outer_tapering,
    rotation,
    outer_translation,
    inner_scale,
    inner_shape,
    inner_tapering,
    inner_translation,
    *,
    temperature=0.01,
    hard=False,
):
    """Occupancy of the Boolean difference outer-SP minus inner-SP."""

    outer = _solid_occupancy(
        points,
        outer_scale,
        outer_shape,
        outer_tapering,
        rotation,
        outer_translation,
        temperature=temperature,
        hard=hard,
    )
    inner = _solid_occupancy(
        points,
        inner_scale,
        inner_shape,
        inner_tapering,
        rotation,
        inner_translation,
        temperature=temperature,
        hard=hard,
    )
    return outer & ~inner if hard else outer * (1.0 - inner)


__all__ = [
    "dual_superparaboloid_occupancy",
    "superparaboloid_solid_containment_violation",
    "superparaboloid_solid_occupancy",
]
