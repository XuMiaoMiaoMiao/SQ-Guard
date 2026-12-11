"""Object-level frozen-network oracle for structured cavity primitives.

The network output is immutable.  This module optimizes only a small cavity
candidate for one validation object and composes it with the checkpoint's
hard-gated SE decomposition.  It intentionally has no dataset or category
logic so semantic labels cannot leak into parent selection or optimization.
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass
from typing import Iterable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from superflex.loss.shell_occupancy import superparaboloid_solid_occupancy
from superflex.utils.safe_operations import safe_mul, safe_pow


ARMS = (
    "control_16se",
    "standalone_dual_sp",
    "anchored_dual_sp",
    "anchored_carved_se",
)
DIRECTIONS = ("+x", "-x", "+y", "-y", "+z", "-z")
_SE_KEYS = (
    "scale",
    "shape",
    "rotate",
    "trans",
    "tapering",
    "bending_k",
    "bending_a",
)


@dataclass(frozen=True)
class OracleWeights:
    """Weights shared by every arm and every hypothesis."""

    occupancy_bce: float = 0.25
    surface_boundary: float = 0.10
    complexity: float = 1e-4

    def __post_init__(self) -> None:
        if min(self.occupancy_bce, self.surface_boundary, self.complexity) < 0:
            raise ValueError("oracle weights must be non-negative")


@dataclass(frozen=True)
class OracleHypothesis:
    arm: str
    parent: int
    direction: str
    disabled: tuple[int, ...]

    def __post_init__(self) -> None:
        if self.arm not in ARMS[1:]:
            raise ValueError(f"unknown cavity arm: {self.arm}")
        if self.direction not in DIRECTIONS:
            raise ValueError(f"unknown opening direction: {self.direction}")
        if not self.disabled or self.disabled[0] != self.parent:
            raise ValueError("disabled must begin with the parent")
        if len(self.disabled) not in (1, 2, 3):
            raise ValueError("oracle replaces exactly 1, 2, or 3 SEs")
        if len(set(self.disabled)) != len(self.disabled):
            raise ValueError("disabled SE indices must be unique")


def _validate_output(output: dict) -> tuple[int, torch.device, torch.dtype]:
    missing = [key for key in ("scale", "shape", "rotate", "trans", "exist") if key not in output]
    if missing:
        raise ValueError(f"frozen oracle output is missing {missing}")
    scale = output["scale"]
    if scale.ndim != 3 or scale.shape[0] != 1 or scale.shape[-1] != 3:
        raise ValueError("frozen oracle currently requires scale shape [1, P, 3]")
    primitive_type = output.get("primitive_type")
    if primitive_type is not None and torch.any(primitive_type != 0):
        raise ValueError("the frozen oracle base decomposition must contain only SEs")
    if output["exist"].shape != (1, scale.shape[1], 1):
        raise ValueError("exist must have shape [1, P, 1]")
    return scale.shape[1], scale.device, scale.dtype


def _geometry_slice(output: dict, index: int) -> dict[str, torch.Tensor]:
    n_primitives, _, _ = _validate_output(output)
    if not 0 <= index < n_primitives:
        raise IndexError(f"primitive index {index} is outside [0, {n_primitives})")
    geometry = {
        # ``model_output`` is intentionally produced under inference mode.
        # Candidate buffers must be ordinary tensors because restoring the
        # best optimization iterate uses an in-place ``load_state_dict`` copy.
        key: output[key][:, index : index + 1].detach().clone()
        for key in _SE_KEYS
        if key in output and torch.is_tensor(output[key])
    }
    return geometry


def _bounded(raw: torch.Tensor, lower: float, upper: float) -> torch.Tensor:
    return lower + (upper - lower) * torch.sigmoid(raw)


def _bounded_initial(value: torch.Tensor, lower: float, upper: float) -> torch.Tensor:
    ratio = ((value - lower) / (upper - lower)).clamp(1e-4, 1.0 - 1e-4)
    return torch.logit(ratio)


def _direction_vector(direction: str, *, device, dtype) -> torch.Tensor:
    axis = {"x": 0, "y": 1, "z": 2}[direction[1]]
    vector = torch.zeros(3, device=device, dtype=dtype)
    vector[axis] = 1.0 if direction[0] == "+" else -1.0
    return vector


def direction_frame(direction: str, *, device, dtype) -> torch.Tensor:
    """Right-handed frame whose local +z is the requested parent direction."""

    z_axis = _direction_vector(direction, device=device, dtype=dtype)
    reference = torch.tensor([1.0, 0.0, 0.0], device=device, dtype=dtype)
    if abs(float(torch.dot(reference, z_axis))) > 0.9:
        reference = torch.tensor([0.0, 1.0, 0.0], device=device, dtype=dtype)
    x_axis = F.normalize(reference - torch.dot(reference, z_axis) * z_axis, dim=0)
    y_axis = torch.linalg.cross(z_axis, x_axis)
    return torch.stack((x_axis, y_axis, z_axis), dim=1)


def _rotation_from_rotvec(rotvec: torch.Tensor) -> torch.Tensor:
    """Differentiable Rodrigues map for one bounded rotation vector."""

    if rotvec.shape != (3,):
        raise ValueError("rotvec must have shape [3]")
    theta = torch.linalg.vector_norm(rotvec)
    zero = rotvec.new_zeros(())
    skew = torch.stack(
        (
            torch.stack((zero, -rotvec[2], rotvec[1])),
            torch.stack((rotvec[2], zero, -rotvec[0])),
            torch.stack((-rotvec[1], rotvec[0], zero)),
        )
    )
    a = torch.sinc(theta / math.pi)
    b = 0.5 * torch.sinc(theta / (2.0 * math.pi)).square()
    identity = torch.eye(3, device=rotvec.device, dtype=rotvec.dtype)
    return identity + a * skew + b * (skew @ skew)


def carved_se_occupancy(
    parent: torch.Tensor,
    inner: torch.Tensor,
    gate: torch.Tensor | float,
) -> torch.Tensor:
    """Soft structured subtraction; gate zero is exactly the parent."""

    if parent.shape != inner.shape:
        raise ValueError("parent and inner occupancy must have identical shapes")
    gate_tensor = torch.as_tensor(gate, device=parent.device, dtype=parent.dtype)
    if torch.any((gate_tensor < 0.0) | (gate_tensor > 1.0)):
        raise ValueError("cavity gate must be in [0, 1]")
    return parent * (1.0 - gate_tensor * inner)


def _inverse_bending_axis(x, y, z, curvature, angle, axis):
    if axis == "z":
        u, v, w = x, y, z
    elif axis == "x":
        u, v, w = y, z, x
    elif axis == "y":
        u, v, w = z, x, y
    else:
        raise ValueError(f"unknown bending axis {axis}")
    inverse = 1.0 / (curvature + 1e-6)
    angle_offset = torch.atan2(v, u)
    radius_projected = torch.sqrt(u.square() + v.square()) * torch.cos(
        angle - angle_offset
    )
    gamma = torch.atan2(w, inverse - radius_projected)
    radius = inverse - torch.sqrt(w.square() + (inverse - radius_projected).square())
    u = u - (radius_projected - radius) * torch.cos(angle)
    v = v - (radius_projected - radius) * torch.sin(angle)
    w = inverse * gamma
    if axis == "z":
        return u, v, w
    if axis == "x":
        return w, u, v
    return v, w, u


def _se_sdf(points: torch.Tensor, geometry: dict[str, torch.Tensor]) -> torch.Tensor:
    """Local copy of SuperFlex's floor-SDF without its SciPy-only imports."""

    transposed = points.transpose(1, 2)
    scale = geometry["scale"]
    exponents = geometry["shape"]
    rotation = geometry["rotate"]
    translation = geometry["trans"]
    centred = transposed.unsqueeze(1) - translation.unsqueeze(-1)
    local = torch.matmul(rotation.transpose(-2, -1), centred)
    epsilon_1 = exponents[..., 0].unsqueeze(-1)
    epsilon_2 = exponents[..., 1].unsqueeze(-1)
    sx = scale[..., 0].unsqueeze(-1)
    sy = scale[..., 1].unsqueeze(-1)
    sz = scale[..., 2].unsqueeze(-1)
    epsilon = 1e-6
    x, y, z = (
        torch.where(value > 0, 1.0, -1.0) * value.abs().clamp_min(epsilon)
        for value in (local[:, :, 0], local[:, :, 1], local[:, :, 2])
    )
    radius_zero = torch.sqrt(x.square() + y.square() + z.square())
    if "bending_k" in geometry and "bending_a" in geometry:
        curvature = geometry["bending_k"]
        angle = geometry["bending_a"]
        x, y, z = _inverse_bending_axis(
            x, y, z, curvature[..., 0].unsqueeze(-1), angle[..., 0].unsqueeze(-1), "z"
        )
        x, y, z = _inverse_bending_axis(
            x, y, z, curvature[..., 1].unsqueeze(-1), angle[..., 1].unsqueeze(-1), "x"
        )
        x, y, z = _inverse_bending_axis(
            x, y, z, curvature[..., 2].unsqueeze(-1), angle[..., 2].unsqueeze(-1), "y"
        )
    if "tapering" in geometry:
        tapering = geometry["tapering"]
        factor_x = safe_mul(tapering[..., 0].unsqueeze(-1) / sz, z) + 1.0
        factor_y = safe_mul(tapering[..., 1].unsqueeze(-1) / sz, z) + 1.0
        factor_x = torch.where(factor_x > 0, 1.0, -1.0) * factor_x.abs().clamp_min(epsilon)
        factor_y = torch.where(factor_y > 0, 1.0, -1.0) * factor_y.abs().clamp_min(epsilon)
        x = x / factor_x
        y = y / factor_y
    term_x = safe_pow(safe_pow(x / sx, 2), 1 / epsilon_2)
    term_y = safe_pow(safe_pow(y / sy, 2), 1 / epsilon_2)
    term_z = safe_pow(safe_pow(z / sz, 2), 1 / epsilon_1)
    implicit = safe_pow(
        safe_pow(term_x + term_y, epsilon_2 / epsilon_1) + term_z,
        -epsilon_1 / 2,
    )
    sdf = safe_mul(radius_zero, 1.0 - implicit)
    bounding_radius = torch.sqrt(
        sx.squeeze(-1).square() + sy.squeeze(-1).square() + sz.squeeze(-1).square()
    )
    floor = radius_zero - bounding_radius.unsqueeze(-1)
    return torch.maximum(sdf, floor)


def _se_occupancy(
    points: torch.Tensor,
    geometry: dict[str, torch.Tensor],
    *,
    temperature: float,
    hard: bool,
) -> torch.Tensor:
    if temperature <= 0.0:
        raise ValueError("temperature must be positive")
    sdf = _se_sdf(points, geometry)
    return sdf <= 0.0 if hard else torch.sigmoid(-sdf / temperature)


def base_se_occupancies(
    output: dict,
    points: torch.Tensor,
    *,
    temperature: float,
    hard: bool,
) -> torch.Tensor:
    """Per-SE occupancies with shape [1, P, Q]."""

    _validate_output(output)
    geometry = {
        key: output[key].detach()
        for key in _SE_KEYS
        if key in output and torch.is_tensor(output[key])
    }
    return _se_occupancy(points, geometry, temperature=temperature, hard=hard)


def material_union(
    per_group: torch.Tensor,
    active: torch.Tensor | None = None,
    *,
    hard: bool,
) -> torch.Tensor:
    """Boolean or noisy-OR union over the group dimension."""

    if per_group.ndim != 3:
        raise ValueError("per_group must have shape [B, G, Q]")
    if active is not None:
        if active.shape != per_group.shape[:2]:
            raise ValueError("active must have shape [B, G]")
        if hard:
            per_group = per_group & active.bool().unsqueeze(-1)
        else:
            per_group = per_group * active.to(per_group.dtype).unsqueeze(-1)
    if hard:
        return per_group.bool().any(dim=1)
    values = per_group.clamp(0.0, 1.0 - 1e-6)
    return -torch.expm1(torch.log1p(-values).sum(dim=1))


class DualSPCandidate(nn.Module):
    """Dual-SP initialized from a frozen parent, optionally pose-anchored."""

    def __init__(self, parent: dict[str, torch.Tensor], direction: str, *, anchored: bool):
        super().__init__()
        self.anchored = anchored
        scale = parent["scale"].detach().reshape(3)
        shape = parent["shape"].detach().reshape(2).clamp(0.15, 1.9)
        rotation = parent["rotate"].detach().reshape(3, 3)
        translation = parent["trans"].detach().reshape(3)
        frame = direction_frame(direction, device=scale.device, dtype=scale.dtype)
        oriented_scale = frame.abs().transpose(0, 1) @ scale
        self.register_buffer("base_scale", oriented_scale)
        self.register_buffer("base_rotation", rotation @ frame)
        self.register_buffer("base_translation", translation)
        factor_bounds = (0.80, 1.20) if anchored else (0.50, 1.50)
        self.scale_bounds = factor_bounds
        self.raw_outer_scale = nn.Parameter(
            _bounded_initial(torch.ones_like(scale), *factor_bounds)
        )
        self.raw_outer_shape = nn.Parameter(_bounded_initial(shape, 0.15, 1.9))
        self.raw_inner_ratio = nn.Parameter(
            _bounded_initial(scale.new_tensor([0.70, 0.70, 0.75]), 0.20, 0.92)
        )
        self.raw_inner_shape = nn.Parameter(_bounded_initial(shape, 0.15, 1.9))
        self.raw_inner_xy = nn.Parameter(scale.new_zeros(2))
        self.raw_protrusion = nn.Parameter(scale.new_zeros(()))
        if anchored:
            self.register_buffer("raw_translation", scale.new_zeros(3))
            self.register_buffer("raw_rotation", scale.new_zeros(3))
        else:
            self.raw_translation = nn.Parameter(scale.new_zeros(3))
            self.raw_rotation = nn.Parameter(scale.new_zeros(3))

    def geometry(self) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
        factor = _bounded(self.raw_outer_scale, *self.scale_bounds)
        outer_scale = self.base_scale * factor
        outer_shape = _bounded(self.raw_outer_shape, 0.15, 1.9)
        translation_limit = 0.45 if not self.anchored else 0.0
        outer_translation = self.base_translation + (
            torch.tanh(self.raw_translation) * self.base_scale * translation_limit
        )
        rotation_delta = _rotation_from_rotvec(torch.tanh(self.raw_rotation) * 0.45)
        outer_rotation = self.base_rotation @ rotation_delta
        inner_scale = outer_scale * _bounded(self.raw_inner_ratio, 0.20, 0.92)
        inner_shape = _bounded(self.raw_inner_shape, 0.15, 1.9)
        protrusion = _bounded(self.raw_protrusion, 0.05, 0.25)
        local_offset = torch.cat(
            (
                torch.tanh(self.raw_inner_xy) * outer_scale[:2] * 0.18,
                (outer_scale[2] - (1.0 - protrusion) * inner_scale[2]).reshape(1),
            )
        )
        inner_translation = outer_translation + outer_rotation @ local_offset
        zero_taper = outer_scale.new_zeros(1, 1, 2)
        outer = {
            "scale": outer_scale.reshape(1, 1, 3),
            "shape": outer_shape.reshape(1, 1, 2),
            "tapering": zero_taper,
            "rotate": outer_rotation.reshape(1, 1, 3, 3),
            "trans": outer_translation.reshape(1, 1, 3),
        }
        inner = {
            "scale": inner_scale.reshape(1, 1, 3),
            "shape": inner_shape.reshape(1, 1, 2),
            "tapering": zero_taper,
            "rotate": outer_rotation.reshape(1, 1, 3, 3),
            "trans": inner_translation.reshape(1, 1, 3),
        }
        return outer, inner

    def occupancies(
        self, points: torch.Tensor, *, temperature: float, hard: bool
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        outer, inner = self.geometry()
        positive = superparaboloid_solid_occupancy(
            points,
            outer["scale"],
            outer["shape"],
            outer["tapering"],
            outer["rotate"],
            outer["trans"],
            temperature=temperature,
            hard=hard,
        )
        negative = superparaboloid_solid_occupancy(
            points,
            inner["scale"],
            inner["shape"],
            inner["tapering"],
            inner["rotate"],
            inner["trans"],
            temperature=temperature,
            hard=hard,
        )
        group = positive & ~negative if hard else positive * (1.0 - negative)
        return group, positive, negative


class CarvedSECandidate(nn.Module):
    """Frozen parent SE with a relative, one-sided internal negative SE."""

    def __init__(self, parent: dict[str, torch.Tensor], direction: str):
        super().__init__()
        self.parent = {key: value.detach() for key, value in parent.items()}
        scale = parent["scale"].detach().reshape(3)
        self.direction = direction
        self.axis = {"x": 0, "y": 1, "z": 2}[direction[1]]
        self.sign = 1.0 if direction[0] == "+" else -1.0
        self.raw_inner_ratio = nn.Parameter(
            _bounded_initial(scale.new_full((3,), 0.70), 0.15, 0.94)
        )
        self.raw_inner_shape = nn.Parameter(
            _bounded_initial(parent["shape"].detach().reshape(2).clamp(0.15, 1.9), 0.15, 1.9)
        )
        self.raw_lateral = nn.Parameter(scale.new_zeros(2))
        self.raw_protrusion = nn.Parameter(scale.new_zeros(()))

    def inner_geometry(self) -> dict[str, torch.Tensor]:
        parent_scale = self.parent["scale"].reshape(3)
        inner_scale = parent_scale * _bounded(self.raw_inner_ratio, 0.15, 0.94)
        protrusion = _bounded(self.raw_protrusion, 0.05, 0.25)
        local_offset = parent_scale.new_zeros(3)
        lateral_axes = [axis for axis in range(3) if axis != self.axis]
        local_offset[lateral_axes] = (
            torch.tanh(self.raw_lateral) * parent_scale[lateral_axes] * 0.18
        )
        local_offset[self.axis] = self.sign * (
            parent_scale[self.axis]
            - (1.0 - protrusion) * inner_scale[self.axis]
        )
        rotation = self.parent["rotate"].reshape(3, 3)
        translation = self.parent["trans"].reshape(3) + rotation @ local_offset
        geometry = {
            "scale": inner_scale.reshape(1, 1, 3),
            "shape": _bounded(self.raw_inner_shape, 0.15, 1.9).reshape(1, 1, 2),
            "rotate": self.parent["rotate"],
            "trans": translation.reshape(1, 1, 3),
        }
        for key in ("tapering", "bending_k", "bending_a"):
            if key in self.parent:
                geometry[key] = self.parent[key]
        return geometry

    def occupancies(
        self, points: torch.Tensor, *, temperature: float, hard: bool
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        positive = _se_occupancy(
            points, self.parent, temperature=temperature, hard=hard
        )
        negative = _se_occupancy(
            points, self.inner_geometry(), temperature=temperature, hard=hard
        )
        group = positive & ~negative if hard else carved_se_occupancy(positive, negative, 1.0)
        return group, positive, negative


def make_candidate(output: dict, hypothesis: OracleHypothesis) -> nn.Module:
    parent = _geometry_slice(output, hypothesis.parent)
    if hypothesis.arm == "standalone_dual_sp":
        return DualSPCandidate(parent, hypothesis.direction, anchored=False)
    if hypothesis.arm == "anchored_dual_sp":
        return DualSPCandidate(parent, hypothesis.direction, anchored=True)
    if hypothesis.arm == "anchored_carved_se":
        return CarvedSECandidate(parent, hypothesis.direction)
    raise ValueError(f"cannot create candidate for {hypothesis.arm}")


def active_se_mask(output: dict) -> torch.Tensor:
    _validate_output(output)
    return output["exist"].detach().squeeze(-1) > 0.5


def parent_candidates(output: dict, limit: int) -> list[int]:
    """Highest-responsibility active SEs, independent of semantic labels."""

    if limit <= 0:
        raise ValueError("parent candidate limit must be positive")
    active = active_se_mask(output)[0]
    if not torch.any(active):
        raise ValueError("the frozen decomposition has no active SE")
    assignment = output.get("assign_matrix")
    if assignment is None:
        score = output["exist"].detach()[0, :, 0]
    else:
        if assignment.ndim != 3 or assignment.shape[0] != 1:
            raise ValueError("assign_matrix must have shape [1, N, P]")
        score = assignment.detach()[0].mean(dim=0)
    score = score.masked_fill(~active, -torch.inf)
    count = min(limit, int(active.sum()))
    return [int(index) for index in torch.topk(score, count).indices.cpu()]


def neighbor_order(output: dict, parent: int) -> list[int]:
    """Active neighbours ranked by spatial assignment cosine overlap."""

    active = active_se_mask(output)[0]
    if not active[parent]:
        raise ValueError("parent must be an active SE")
    logits = output.get("assign_logits")
    assignment = output.get("assign_matrix_raw", output.get("assign_matrix"))
    if logits is not None:
        spatial = torch.softmax(torch.log_softmax(logits.detach(), dim=-1), dim=1)[0]
    elif assignment is not None:
        nonnegative = assignment.detach()[0].clamp_min(0.0)
        spatial = nonnegative / nonnegative.sum(dim=0, keepdim=True).clamp_min(1e-8)
    else:
        existence = output["exist"].detach()[0, :, 0]
        indices = [i for i in range(len(existence)) if active[i] and i != parent]
        return sorted(indices, key=lambda index: float(existence[index]), reverse=True)
    parent_column = spatial[:, parent]
    numerator = (spatial * parent_column[:, None]).sum(dim=0)
    denominator = (
        spatial.square().sum(dim=0).sqrt()
        * parent_column.square().sum().sqrt()
    ).clamp_min(1e-8)
    overlap = numerator / denominator
    valid = active.clone()
    valid[parent] = False
    indices = torch.argsort(overlap.masked_fill(~valid, -torch.inf), descending=True)
    return [int(index) for index in indices.cpu() if bool(valid[index])]


def replacement_set(output: dict, parent: int, count: int) -> tuple[int, ...]:
    if count not in (1, 2, 3):
        raise ValueError("replacement count must be 1, 2, or 3")
    neighbours = neighbor_order(output, parent)
    if len(neighbours) < count - 1:
        raise ValueError("not enough active neighbours for requested replacement")
    return (parent, *neighbours[: count - 1])


def _compose_candidate(
    base: torch.Tensor,
    active: torch.Tensor,
    group: torch.Tensor,
    disabled: Iterable[int],
    *,
    hard: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    keep = active.clone()
    for index in disabled:
        keep[:, index] = False if hard else 0.0
    other = material_union(base, keep, hard=hard)
    groups = torch.stack((other, group[:, 0]), dim=1)
    prediction = material_union(groups, hard=hard)
    return prediction, other


def soft_iou(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    target = target.to(prediction.dtype)
    intersection = (prediction * target).sum(dim=-1)
    union = (prediction + target - prediction * target).sum(dim=-1).clamp_min(1e-8)
    return intersection / union


def hard_iou(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    prediction = prediction.bool()
    target = target.bool()
    intersection = (prediction & target).sum(dim=-1).float()
    union = (prediction | target).sum(dim=-1).float().clamp_min(1.0)
    return intersection / union


def _balanced_bce(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    target = target.to(prediction.dtype)
    prediction = prediction.clamp(1e-6, 1.0 - 1e-6)
    positive = target.sum(dim=-1).clamp_min(1.0)
    negative = (1.0 - target).sum(dim=-1).clamp_min(1.0)
    loss = -0.5 * (
        (target * prediction.log()).sum(dim=-1) / positive
        + ((1.0 - target) * torch.log1p(-prediction)).sum(dim=-1) / negative
    )
    return loss


def objective_terms(
    prediction: torch.Tensor,
    target: torch.Tensor,
    surface_prediction: torch.Tensor,
    logical_group_count: int,
    weights: OracleWeights,
) -> dict[str, torch.Tensor]:
    iou = soft_iou(prediction, target)
    iou_loss = -torch.log(iou.clamp_min(1e-8))
    bce = _balanced_bce(prediction, target)
    boundary = (surface_prediction - 0.5).abs().mean(dim=-1)
    complexity = prediction.new_full((prediction.shape[0],), float(logical_group_count))
    total = (
        iou_loss
        + weights.occupancy_bce * bce
        + weights.surface_boundary * boundary
        + weights.complexity * complexity
    )
    return {
        "total": total,
        "soft_iou": iou,
        "iou_loss": iou_loss,
        "balanced_bce": bce,
        "surface_boundary": boundary,
        "complexity": complexity,
    }


def evaluate_hypothesis_soft(
    output: dict,
    candidate: nn.Module,
    hypothesis: OracleHypothesis,
    queries: torch.Tensor,
    target: torch.Tensor,
    surface_points: torch.Tensor,
    *,
    temperature: float,
    weights: OracleWeights,
    base_queries: torch.Tensor | None = None,
    base_surface: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    active = active_se_mask(output).to(dtype=queries.dtype)
    if base_queries is None:
        with torch.no_grad():
            base_queries = base_se_occupancies(
                output, queries, temperature=temperature, hard=False
            )
    if base_surface is None:
        with torch.no_grad():
            base_surface = base_se_occupancies(
                output, surface_points, temperature=temperature, hard=False
            )
    if base_queries.shape[:2] != (1, output["scale"].shape[1]):
        raise ValueError("cached base_queries has incompatible shape")
    if base_surface.shape[:2] != (1, output["scale"].shape[1]):
        raise ValueError("cached base_surface has incompatible shape")
    group_queries, _, _ = candidate.occupancies(
        queries, temperature=temperature, hard=False
    )
    group_surface, _, _ = candidate.occupancies(
        surface_points, temperature=temperature, hard=False
    )
    prediction, _ = _compose_candidate(
        base_queries, active, group_queries, hypothesis.disabled, hard=False
    )
    surface_prediction, _ = _compose_candidate(
        base_surface, active, group_surface, hypothesis.disabled, hard=False
    )
    group_count = int(active.sum().item()) - len(hypothesis.disabled) + 1
    return objective_terms(
        prediction,
        target,
        surface_prediction,
        group_count,
        weights,
    )


def optimize_hypothesis(
    output: dict,
    hypothesis: OracleHypothesis,
    queries: torch.Tensor,
    target: torch.Tensor,
    surface_points: torch.Tensor,
    *,
    steps: int,
    learning_rate: float,
    temperature: float,
    weights: OracleWeights,
    base_queries: torch.Tensor | None = None,
    base_surface: torch.Tensor | None = None,
) -> tuple[nn.Module, dict]:
    """Optimize one candidate and restore the lowest-objective iterate."""

    if steps < 0:
        raise ValueError("optimization steps must be non-negative")
    if learning_rate <= 0.0:
        raise ValueError("learning rate must be positive")
    candidate = make_candidate(output, hypothesis).to(queries.device)
    initial_terms = evaluate_hypothesis_soft(
        output,
        candidate,
        hypothesis,
        queries,
        target,
        surface_points,
        temperature=temperature,
        weights=weights,
        base_queries=base_queries,
        base_surface=base_surface,
    )
    initial = {key: float(value.detach()[0].cpu()) for key, value in initial_terms.items()}
    best_value = initial["total"]
    best_step = 0
    best_state = copy.deepcopy(candidate.state_dict())
    optimizer = torch.optim.Adam(candidate.parameters(), lr=learning_rate)
    trace = [initial["total"]]
    for step in range(1, steps + 1):
        optimizer.zero_grad(set_to_none=True)
        terms = evaluate_hypothesis_soft(
            output,
            candidate,
            hypothesis,
            queries,
            target,
            surface_points,
            temperature=temperature,
            weights=weights,
            base_queries=base_queries,
            base_surface=base_surface,
        )
        loss = terms["total"].mean()
        if not torch.isfinite(loss):
            raise FloatingPointError(
                f"non-finite oracle objective for {hypothesis} at step {step}"
            )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(candidate.parameters(), max_norm=10.0)
        optimizer.step()
        value = float(loss.detach().cpu())
        trace.append(value)
        if value < best_value:
            best_value = value
            best_step = step
            best_state = copy.deepcopy(candidate.state_dict())
    candidate.load_state_dict(best_state)
    final_terms = evaluate_hypothesis_soft(
        output,
        candidate,
        hypothesis,
        queries,
        target,
        surface_points,
        temperature=temperature,
        weights=weights,
        base_queries=base_queries,
        base_surface=base_surface,
    )
    final = {key: float(value.detach()[0].cpu()) for key, value in final_terms.items()}
    return candidate, {
        "initial": initial,
        "final": final,
        "best_step": best_step,
        "steps": steps,
        "trace_first": trace[: min(5, len(trace))],
        "trace_last": trace[max(0, len(trace) - 5) :],
    }


@torch.inference_mode()
def evaluate_hard(
    output: dict,
    candidate: nn.Module,
    hypothesis: OracleHypothesis,
    queries: torch.Tensor,
    target: torch.Tensor,
    *,
    temperature: float,
    replacement_coverage_threshold: float = 0.5,
    base_occupancy: torch.Tensor | None = None,
) -> dict:
    active = active_se_mask(output)
    base = base_occupancy
    if base is None:
        base = base_se_occupancies(output, queries, temperature=temperature, hard=True)
    if base.shape != (1, output["scale"].shape[1], queries.shape[1]):
        raise ValueError("cached hard base occupancy has incompatible shape")
    group, positive, negative = candidate.occupancies(
        queries, temperature=temperature, hard=True
    )
    prediction, other = _compose_candidate(
        base, active, group, hypothesis.disabled, hard=True
    )
    cavity = positive & negative
    refill = cavity[:, 0] & other
    coverage = []
    for index in hypothesis.disabled:
        region = base[:, index] & target.bool()
        denominator = int(region.sum().item())
        coverage.append(
            float((group[:, 0] & region).sum().item() / max(denominator, 1))
        )
    return {
        "hard_iou": float(hard_iou(prediction, target)[0].cpu()),
        "active_se_count": int(active.sum().item()),
        "logical_group_count": int(active.sum().item()) - len(hypothesis.disabled) + 1,
        "requested_replacement_count": len(hypothesis.disabled),
        "effective_replacement_count": int(
            sum(value >= replacement_coverage_threshold for value in coverage)
        ),
        "replacement_coverage": coverage,
        "query_cavity_fraction": float(cavity.float().mean().cpu()),
        "query_refill_rate": float(
            refill.sum().item() / max(int(cavity[:, 0].sum().item()), 1)
        ),
    }


@torch.inference_mode()
def control_metrics(
    output: dict,
    queries: torch.Tensor,
    target: torch.Tensor,
    surface_points: torch.Tensor,
    *,
    temperature: float,
    weights: OracleWeights,
) -> dict:
    active_hard = active_se_mask(output)
    hard_base = base_se_occupancies(output, queries, temperature=temperature, hard=True)
    hard_prediction = material_union(hard_base, active_hard, hard=True)
    soft_base = base_se_occupancies(output, queries, temperature=temperature, hard=False)
    soft_surface = base_se_occupancies(
        output, surface_points, temperature=temperature, hard=False
    )
    soft_prediction = material_union(
        soft_base, active_hard.to(queries.dtype), hard=False
    )
    surface_prediction = material_union(
        soft_surface, active_hard.to(queries.dtype), hard=False
    )
    count = int(active_hard.sum().item())
    terms = objective_terms(
        soft_prediction, target, surface_prediction, count, weights
    )
    return {
        "arm": "control_16se",
        "hard_iou": float(hard_iou(hard_prediction, target)[0].cpu()),
        "active_se_count": count,
        "logical_group_count": count,
        "soft": {key: float(value[0].cpu()) for key, value in terms.items()},
    }


def _grid_points(
    bounds: tuple[tuple[float, float, float], tuple[float, float, float]],
    resolution: int,
    *,
    device,
    dtype,
) -> tuple[torch.Tensor, tuple[float, float, float]]:
    if resolution < 8:
        raise ValueError("voxel resolution must be at least 8")
    lower = torch.tensor(bounds[0], device=device, dtype=dtype)
    upper = torch.tensor(bounds[1], device=device, dtype=dtype)
    if torch.any(upper <= lower):
        raise ValueError("voxel bounds must have positive extent")
    axes = [
        torch.linspace(lower[index], upper[index], resolution, device=device, dtype=dtype)
        for index in range(3)
    ]
    grid = torch.stack(torch.meshgrid(*axes, indexing="ij"), dim=-1)
    spacing = tuple(float(value) for value in ((upper - lower) / (resolution - 1)).cpu())
    return grid.reshape(1, -1, 3), spacing


def _shift_zero(array: np.ndarray, axis: int, amount: int) -> np.ndarray:
    """Shift a 3-D Boolean array by one cell with a false exterior."""

    if array.ndim != 3 or amount not in (-1, 1):
        raise ValueError("6-neighbour shifts require a 3-D array and amount +/-1")
    result = np.zeros_like(array, dtype=bool)
    source = [slice(None)] * 3
    target = [slice(None)] * 3
    if amount == 1:
        source[axis] = slice(None, -1)
        target[axis] = slice(1, None)
    else:
        source[axis] = slice(1, None)
        target[axis] = slice(None, -1)
    result[tuple(target)] = array[tuple(source)]
    return result


def _binary_dilation6(array: np.ndarray) -> np.ndarray:
    result = array.astype(bool, copy=True)
    for axis in range(3):
        result |= _shift_zero(array, axis, -1)
        result |= _shift_zero(array, axis, 1)
    return result


def _binary_erosion6(array: np.ndarray) -> np.ndarray:
    result = array.astype(bool, copy=True)
    for axis in range(3):
        result &= _shift_zero(array, axis, -1)
        result &= _shift_zero(array, axis, 1)
    return result


def _outside_reachable6(void: np.ndarray) -> np.ndarray:
    boundary = np.zeros_like(void, dtype=bool)
    boundary[[0, -1], :, :] = True
    boundary[:, [0, -1], :] = True
    boundary[:, :, [0, -1]] = True
    reachable = boundary & void
    while True:
        expanded = _binary_dilation6(reachable) & void
        if np.array_equal(expanded, reachable):
            return reachable
        reachable = expanded


def _inside_distance6(inside: np.ndarray, spacing: tuple[float, float, float]) -> np.ndarray:
    """Conservative 6-neighbour distance to the exterior, without SciPy."""

    remaining = inside.astype(bool, copy=True)
    distance = np.zeros(inside.shape, dtype=np.float64)
    step = min(spacing)
    level = 0
    while np.any(remaining):
        level += 1
        eroded = _binary_erosion6(remaining)
        layer = remaining & ~eroded
        distance[layer] = level * step
        remaining = eroded
    return distance


def automatic_bounds(surface_points: torch.Tensor, margin_fraction: float = 0.15):
    if surface_points.ndim != 3 or surface_points.shape[0] != 1:
        raise ValueError("surface_points must have shape [1, N, 3]")
    lower = surface_points[0].amin(dim=0)
    upper = surface_points[0].amax(dim=0)
    extent = (upper - lower).clamp_min(1e-3)
    lower = lower - margin_fraction * extent
    upper = upper + margin_fraction * extent
    return tuple(float(x) for x in lower.cpu()), tuple(float(x) for x in upper.cpu())


@torch.inference_mode()
def voxel_geometry_metrics(
    output: dict,
    candidate: nn.Module,
    hypothesis: OracleHypothesis,
    surface_points: torch.Tensor,
    *,
    temperature: float,
    resolution: int,
    bounds=None,
) -> dict:
    """Approximate connectivity, rim, refill, volume and wall thickness."""

    if bounds is None:
        bounds = automatic_bounds(surface_points)
    points, spacing = _grid_points(
        bounds,
        resolution,
        device=surface_points.device,
        dtype=surface_points.dtype,
    )
    active = active_se_mask(output)
    base = base_se_occupancies(output, points, temperature=temperature, hard=True)
    group, positive, negative = candidate.occupancies(
        points, temperature=temperature, hard=True
    )
    final, other = _compose_candidate(
        base, active, group, hypothesis.disabled, hard=True
    )
    shape = (resolution, resolution, resolution)
    positive_np = positive[0, 0].reshape(shape).cpu().numpy().astype(bool)
    negative_np = negative[0, 0].reshape(shape).cpu().numpy().astype(bool)
    cavity_np = positive_np & negative_np
    final_np = final[0].reshape(shape).cpu().numpy().astype(bool)
    other_np = other[0].reshape(shape).cpu().numpy().astype(bool)
    refill_np = cavity_np & other_np
    reachable = _outside_reachable6(~final_np)
    parent_boundary = positive_np & ~_binary_erosion6(positive_np)
    opening = parent_boundary & negative_np
    rim = parent_boundary & _binary_dilation6(opening) & ~opening
    cavity_boundary = cavity_np & _binary_dilation6(positive_np & ~cavity_np)
    distance_to_outer = _inside_distance6(positive_np, spacing)
    thickness_values = distance_to_outer[cavity_boundary]
    voxel_volume = float(np.prod(spacing))
    face_area = float(np.mean((spacing[0] * spacing[1], spacing[0] * spacing[2], spacing[1] * spacing[2])))
    cavity_count = int(cavity_np.sum())
    return {
        "voxel_resolution": resolution,
        "voxel_bounds": [list(bounds[0]), list(bounds[1])],
        "cavity_volume": cavity_count * voxel_volume,
        "open_connectivity_fraction": float(
            (reachable & cavity_np).sum() / max(cavity_count, 1)
        ),
        "refill_rate": float(refill_np.sum() / max(cavity_count, 1)),
        "opening_contact_area": float(opening.sum()) * face_area,
        "rim_area": float(rim.sum()) * face_area,
        "wall_thickness_median": (
            float(np.median(thickness_values)) if thickness_values.size else 0.0
        ),
        "wall_thickness_p10": (
            float(np.quantile(thickness_values, 0.10)) if thickness_values.size else 0.0
        ),
    }


__all__ = [
    "ARMS",
    "DIRECTIONS",
    "CarvedSECandidate",
    "DualSPCandidate",
    "OracleHypothesis",
    "OracleWeights",
    "active_se_mask",
    "automatic_bounds",
    "base_se_occupancies",
    "carved_se_occupancy",
    "control_metrics",
    "direction_frame",
    "evaluate_hard",
    "evaluate_hypothesis_soft",
    "hard_iou",
    "make_candidate",
    "material_union",
    "neighbor_order",
    "objective_terms",
    "optimize_hypothesis",
    "parent_candidates",
    "replacement_set",
    "soft_iou",
    "voxel_geometry_metrics",
]
