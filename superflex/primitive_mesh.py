"""One surface definition per primitive, shared by sampling and export.

This module builds one object -- :class:`PrimitiveSurfaces` -- carrying

``quadrature_points`` / ``quadrature_weights``
    midpoint samples and detached area weights for the surface-to-point term.
    Zero-measure boundaries are deliberately absent: they carry no area.

``mesh_vertices`` / ``mesh_faces`` (per family block)
    the matching triangulated surface used by the exporter.  The quadrature
    points are literally a slice of the vertices.

Topology
--------
Both families are a stack of rings closed by an axis point at the bottom:

* superellipsoid: south pole, ``R`` rings, north pole; triangle fans at both
  ends, so the surface is closed;
* superparaboloid: apex, ``R - 1`` interior rings, then the *exact* rim ring;
  one fan at the apex and nothing at the rim, so the surface stays open.

The angular direction never repeats its first column -- the faces wrap instead
-- so there is no seam of duplicated vertices.

Coordinate parameterisation
---------------------------
Nodes are placed by the coordinate ``g = |cos t| ** epsilon`` rather than by
the angle ``t``.  Going through the angle costs an ``acos -> cos -> ** e`` round
trip which collapses in float32: at ``epsilon = 0.1`` the smallest reachable
axial radius was 0.056 in float32 against 0.013 in float64.  Working in ``g``
removes the round trip -- the companion coordinate is
``h = (1 - g ** (2 / epsilon)) ** (epsilon / 2)`` -- and the axis points are
written out exactly instead of being approached.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Tuple

import torch

from superflex.deformations import deform_and_place
from superflex.geometry import (
    PRIMITIVE_SUPERELLIPSOID,
    PRIMITIVE_SUPERPARABOLOID,
)


# Nodes per set and per quadrant of the arc-length profile.  Two sets are
# merged (uniform in each of the two coordinates), because a boxy superellipse
# is resolved by neither one alone: uniform ``g`` covers the flat face and
# leaves the side unsampled, uniform ``h`` does the opposite.
_QUADRANT_NODES = 128

# Only guards ``2 / epsilon``.  The heads emit ``epsilon >= 0.01``, so this is
# four orders of magnitude below anything training can reach.
_EXPONENT_FLOOR = 1e-4
_EPS = 1e-12

MIN_MERIDIAN = 2
MIN_ANGULAR = 3


# --------------------------------------------------------------------------
# coordinate parameterisation
# --------------------------------------------------------------------------


def _guarded_power(base, exponent):
    """``base ** exponent`` on ``[0, inf)``, exactly zero at zero.

    The substitution happens *before* the logarithm, so the backward pass never
    evaluates ``log`` at zero; masking afterwards would not help, because the
    infinite derivative has already been recorded by then.
    """

    positive = base > 0
    safe = torch.where(positive, base, torch.ones_like(base))
    return torch.where(
        positive,
        torch.exp(exponent * torch.log(safe)),
        torch.zeros_like(base),
    )


def _companion_coordinate(g, epsilon):
    """``h`` such that ``g ** (2 / e) + h ** (2 / e) == 1`` for ``g`` in [0, 1]."""

    inverse = 2.0 / epsilon.clamp_min(_EXPONENT_FLOOR)
    g_power = _guarded_power(g, inverse)
    return _guarded_power((1.0 - g_power).clamp_min(0.0), 0.5 * epsilon)


def superellipse_coordinates(tau, epsilon):
    """``(|cos t| ** e * sign, |sin t| ** e * sign)`` from a quadrant parameter.

    ``tau`` counts one unit per quadrant: ``tau = 0`` is ``(1, 0)``, ``tau = 1``
    is ``(0, 1)``, and the map is continuous and periodic with period four.
    No angle is ever formed, so the ``acos -> cos -> ** e`` round trip that
    collapsed in float32 is gone.

    Within a quadrant the parameter drives *the smaller of the two
    coordinates*, switching at the diagonal ``g == h == 2 ** (-e / 2)``.  That
    matters: writing the free coordinate as ``1 - frac(tau)`` looks simpler but
    reintroduces the same failure one step later.  A boxy superellipse spends
    its whole flat face within ``1e-8`` of ``g == 1``, so in float32 the entire
    face collapses onto the pole -- rings of radius zero, faces of zero area.
    Driving the small coordinate never forms ``1 - (1 - epsilon)``, and the
    partner coordinate, which is the one near one and locally flat, absorbs the
    rounding harmlessly.

    ``tau`` is a placement constant and carries no gradient; ``epsilon`` does.
    """

    quadrant = torch.floor(tau)
    sigma = tau - quadrant
    # Coordinate of the diagonal, where the two halves of the quadrant meet.
    diagonal = _guarded_power(torch.full_like(sigma, 0.5), 0.5 * epsilon)
    lower = sigma <= 0.5
    free = torch.where(lower, 2.0 * sigma, 2.0 - 2.0 * sigma).clamp(0.0, 1.0)
    free = free * diagonal
    partner = _companion_coordinate(free, epsilon)
    g = torch.where(lower, partner, free)
    h = torch.where(lower, free, partner)

    index = torch.remainder(quadrant, 4.0)
    first = index == 0
    second = index == 1
    third = index == 2
    cosine = torch.where(first, g, torch.where(second, -h, torch.where(third, -g, h)))
    sine = torch.where(first, h, torch.where(second, g, torch.where(third, -h, -g)))
    return cosine, sine


def _profile_tau(epsilon, quadrants):
    """An ascending fine ``tau`` sequence covering ``quadrants``.

    Uniform ``sigma`` is already a good profile: on each half of a quadrant it
    is uniform in whichever coordinate varies there, so a boxy superellipse
    gets its flat face and its side resolved by the same nodes.  Consecutive
    quadrants share one endpoint, which appears once.
    """

    fraction = torch.linspace(
        0.0, 1.0, 2 * _QUADRANT_NODES, device=epsilon.device, dtype=epsilon.dtype
    ).expand(*epsilon.shape, 2 * _QUADRANT_NODES)
    pieces = [fraction[..., :1] + quadrants[0]]
    for quadrant in quadrants:
        pieces.append(fraction[..., 1:] + quadrant)
    return torch.cat(pieces, dim=-1)


def _resample_by_arclength(positions, parameters, targets):
    """Invert the chord-length CDF of ``positions`` at ``targets``.

    Args:
        positions: ``[B, P, K, D]`` profile positions.
        parameters: ``[B, P, K]`` the parameter each position came from.
        targets: ``[n_out]`` fractions of the total length, in ``[0, 1]``.

    Returns:
        ``[B, P, n_out]`` parameter values.  Interpolation is in the parameter,
        never in the position, so every result maps back onto the exact
        surface; the profile density only limits how evenly spaced they are.
    """

    steps = torch.linalg.norm(
        positions[..., 1:, :] - positions[..., :-1, :], dim=-1
    )
    cumulative = torch.cumsum(steps, dim=-1)
    cumulative = torch.cat(
        (torch.zeros_like(cumulative[..., :1]), cumulative), dim=-1
    )
    cumulative = cumulative / cumulative[..., -1:].clamp_min(_EPS)

    flat = cumulative.reshape(-1, cumulative.shape[-1]).contiguous()
    queries = targets.to(flat.dtype).expand(flat.shape[0], targets.shape[0])
    queries = queries.contiguous()
    upper = torch.searchsorted(flat, queries).clamp(1, flat.shape[-1] - 1)

    low_value = torch.gather(flat, 1, upper - 1)
    high_value = torch.gather(flat, 1, upper)
    weight = (queries - low_value) / (high_value - low_value).clamp_min(_EPS)
    flat_parameters = parameters.reshape(-1, parameters.shape[-1])
    low = torch.gather(flat_parameters, 1, upper - 1)
    high = torch.gather(flat_parameters, 1, upper)
    values = low + weight.clamp(0.0, 1.0) * (high - low)
    return values.reshape(*positions.shape[:-2], targets.shape[0])


def _midpoint_targets(count, *, device, dtype):
    return (torch.arange(count, device=device, dtype=dtype) + 0.5) / count


def _angular_parameters(scale, epsilon_2, n_angular):
    """Arc-length equalised angular nodes over the full turn, no seam node."""

    tau = _profile_tau(epsilon_2, (-2, -1, 0, 1))
    cosine, sine = superellipse_coordinates(tau, epsilon_2.unsqueeze(-1))
    positions = torch.stack(
        (scale[..., 0:1] * cosine, scale[..., 1:2] * sine), dim=-1
    )
    targets = _midpoint_targets(
        n_angular, device=scale.device, dtype=scale.dtype
    )
    return _resample_by_arclength(positions, tau, targets)


def _superellipsoid_meridian(scale, epsilon_1, n_meridian):
    """Arc-length equalised latitudes strictly between the two poles.

    The meridian profile ``(r, z)`` is itself a superellipse with exponent
    ``epsilon_1``, so it uses the same coordinate parameterisation.
    """

    tau = _profile_tau(epsilon_1, (-1, 0))
    radial_unit, axial_unit = superellipse_coordinates(tau, epsilon_1.unsqueeze(-1))
    radial = 0.5 * (scale[..., 0:1] + scale[..., 1:2])
    positions = torch.stack(
        (radial * radial_unit, scale[..., 2:3] * axial_unit), dim=-1
    )
    targets = _midpoint_targets(
        n_meridian, device=scale.device, dtype=scale.dtype
    )
    return _resample_by_arclength(positions, tau, targets)


def _superparaboloid_meridian(scale, epsilon_1, n_meridian):
    """Arc-length equalised radial parameters ``m`` in ``(0, 1)``.

    The profile merges nodes uniform in ``m`` (which resolve the dish) with
    nodes uniform in height (which resolve the near-vertical wall a small
    ``epsilon_1`` produces near the rim).
    """

    device, dtype = scale.device, scale.dtype
    uniform_m = torch.linspace(0.0, 1.0, _QUADRANT_NODES, device=device, dtype=dtype)
    uniform_height = torch.linspace(
        0.0, 1.0, _QUADRANT_NODES + 2, device=device, dtype=dtype
    )[1:-1]
    exponent = 0.5 * epsilon_1.unsqueeze(-1)
    from_height = _guarded_power(
        uniform_height.expand(*epsilon_1.shape, _QUADRANT_NODES), exponent
    )
    merged = torch.cat(
        (uniform_m.expand(*epsilon_1.shape, _QUADRANT_NODES), from_height), dim=-1
    )
    m = torch.sort(merged, dim=-1).values

    radial = 0.5 * (scale[..., 0:1] + scale[..., 1:2])
    height = _guarded_power(m, 2.0 / epsilon_1.unsqueeze(-1).clamp_min(_EXPONENT_FLOOR))
    positions = torch.stack(
        (radial * m, scale[..., 2:3] * (2.0 * height - 1.0)), dim=-1
    )
    targets = _midpoint_targets(n_meridian, device=device, dtype=dtype)
    return _resample_by_arclength(positions, m, targets)


# --------------------------------------------------------------------------
# topology
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class MeshTopology:
    """Index layout of the ring mesh.

    Vertex ``0`` is the bottom axis point, ring ``r`` column ``j`` is
    ``1 + r * n_angular + j``, and a closed surface adds a single top axis
    point at ``1 + n_rings * n_angular``.
    """

    n_rings: int
    n_angular: int
    closed_top: bool
    faces: torch.Tensor

    @property
    def n_vertices(self) -> int:
        return 1 + self.n_rings * self.n_angular + int(self.closed_top)


def _ring_faces(n_rings, n_angular, *, closed_top, device):
    """Outward-oriented triangles of the ring topology."""

    column = torch.arange(n_angular, device=device, dtype=torch.long)
    following = (column + 1) % n_angular
    blocks = []

    # Bottom fan.  Reversed relative to the side quads so the normal points
    # away from the axis point rather than into the body.
    blocks.append(
        torch.stack((torch.zeros_like(column), 1 + following, 1 + column), dim=-1)
    )
    for row in range(n_rings - 1):
        lower = 1 + row * n_angular
        upper = lower + n_angular
        blocks.append(
            torch.stack(
                (lower + column, lower + following, upper + following), dim=-1
            )
        )
        blocks.append(
            torch.stack((lower + column, upper + following, upper + column), dim=-1)
        )
    if closed_top:
        top = 1 + n_rings * n_angular
        last = 1 + (n_rings - 1) * n_angular
        blocks.append(
            torch.stack(
                (torch.full_like(column, top), last + column, last + following),
                dim=-1,
            )
        )
    return torch.cat(blocks, dim=0)


_FACE_CACHE: dict = {}


def ring_topology(n_rings, n_angular, *, closed_top, device) -> MeshTopology:
    """Cached :class:`MeshTopology`; the index layout never depends on data."""

    key = (n_rings, n_angular, closed_top, str(device))
    topology = _FACE_CACHE.get(key)
    if topology is None:
        topology = MeshTopology(
            n_rings=n_rings,
            n_angular=n_angular,
            closed_top=closed_top,
            faces=_ring_faces(
                n_rings, n_angular, closed_top=closed_top, device=device
            ),
        )
        _FACE_CACHE[key] = topology
    return topology


# --------------------------------------------------------------------------
# surfaces
# --------------------------------------------------------------------------


@dataclass
class SurfaceBlock:
    """One family's primitives: ``[B, stop - start, ...]`` tensors."""

    family: int
    start: int
    stop: int
    mesh_vertices: torch.Tensor
    topology: MeshTopology

    @property
    def mesh_faces(self) -> torch.Tensor:
        return self.topology.faces


@dataclass
class PrimitiveSurfaces:
    quadrature_points: torch.Tensor
    quadrature_weights: torch.Tensor
    quadrature_areas: torch.Tensor
    quadrature_grid: torch.Tensor
    blocks: Tuple[SurfaceBlock, ...]
    n_meridian: int
    n_angular: int


@dataclass
class DualSuperparaboloidSurface:
    """Differentiable boundary quadrature of one positive-minus-negative SP."""

    points: torch.Tensor
    weights: torch.Tensor
    areas: torch.Tensor


def _area_measure(grid):
    """Detached normalized weights and total area of a surface grid.

    The angular direction is periodic; the meridian direction is open and uses
    one-sided differences at its ends.
    """

    with torch.no_grad():
        points = grid.detach()
        meridian_step = torch.zeros_like(points)
        meridian_step[:, :, 1:-1] = 0.5 * (points[:, :, 2:] - points[:, :, :-2])
        meridian_step[:, :, 0] = points[:, :, 1] - points[:, :, 0]
        meridian_step[:, :, -1] = points[:, :, -1] - points[:, :, -2]

        angular_step = 0.5 * (
            torch.roll(points, shifts=-1, dims=3)
            - torch.roll(points, shifts=1, dims=3)
        )
        area = torch.linalg.cross(meridian_step, angular_step, dim=-1)
        measure = torch.linalg.norm(area, dim=-1).flatten(2)
        total = measure.sum(dim=-1)
        weights = measure / total.unsqueeze(-1).clamp_min(_EPS)
        return weights, total


def _superellipsoid_block(
    meridian_tau,
    angular_tau,
    scale,
    shape,
    tapering,
    bending_k,
    bending_a,
    rotation,
    translation,
    n_meridian,
    n_angular,
):
    radial_unit, axial_unit = superellipse_coordinates(
        meridian_tau.unsqueeze(-1), shape[..., 0:1].unsqueeze(-1)
    )
    cosine, sine = superellipse_coordinates(
        angular_tau.unsqueeze(-2), shape[..., 1:2].unsqueeze(-1)
    )
    batch_size, n_primitives = scale.shape[:2]
    ring_shape = (batch_size, n_primitives, n_meridian * n_angular)

    x = (scale[..., 0:1].unsqueeze(-1) * radial_unit * cosine).reshape(ring_shape)
    y = (scale[..., 1:2].unsqueeze(-1) * radial_unit * sine).reshape(ring_shape)
    z = (
        (scale[..., 2:3].unsqueeze(-1) * axial_unit)
        .expand(batch_size, n_primitives, n_meridian, n_angular)
        .reshape(ring_shape)
    )

    # The poles are written out, not approached: they are the images of the
    # exact local points (0, 0, -a3) and (0, 0, +a3).
    axis = x.new_zeros((batch_size, n_primitives, 1))
    height = scale[..., 2:3]
    local_x = torch.cat((axis, x, axis), dim=-1)
    local_y = torch.cat((axis, y, axis), dim=-1)
    local_z = torch.cat((-height, z, height), dim=-1)
    return deform_and_place(
        local_x,
        local_y,
        local_z,
        scale,
        tapering,
        bending_k,
        bending_a,
        rotation,
        translation,
    )


def _superparaboloid_block(
    meridian,
    angular_tau,
    scale,
    shape,
    tapering,
    rotation,
    translation,
    n_meridian,
    n_angular,
):
    cosine, sine = superellipse_coordinates(
        angular_tau.unsqueeze(-2), shape[..., 1:2].unsqueeze(-1)
    )
    batch_size, n_primitives = scale.shape[:2]
    # Interior rings first, then the exact rim at m = 1.
    radius = torch.cat(
        (meridian, torch.ones_like(meridian[..., :1])), dim=-1
    ).unsqueeze(-1)
    n_rings = n_meridian + 1
    ring_shape = (batch_size, n_primitives, n_rings * n_angular)

    x = (scale[..., 0:1].unsqueeze(-1) * radius * cosine).reshape(ring_shape)
    y = (scale[..., 1:2].unsqueeze(-1) * radius * sine).reshape(ring_shape)
    height = _guarded_power(
        radius, 2.0 / shape[..., 0:1].unsqueeze(-1).clamp_min(_EXPONENT_FLOOR)
    )
    z = (
        (scale[..., 2:3].unsqueeze(-1) * (2.0 * height - 1.0))
        .expand(batch_size, n_primitives, n_rings, n_angular)
        .reshape(ring_shape)
    )

    axis = x.new_zeros((batch_size, n_primitives, 1))
    local_x = torch.cat((axis, x), dim=-1)
    local_y = torch.cat((axis, y), dim=-1)
    local_z = torch.cat((-scale[..., 2:3], z), dim=-1)
    # Superparaboloids ignore bending by design, so it never enters the graph.
    return deform_and_place(
        local_x,
        local_y,
        local_z,
        scale,
        tapering,
        None,
        None,
        rotation,
        translation,
    )


def factor_budget(n_samples: int) -> Tuple[int, int]:
    """Split a sample budget into the most square ``(meridian, angular)`` grid.

    The area weights need at least two meridian rows for a one-sided difference
    and three angular columns for a periodic central difference, so budgets
    that cannot be factored that way are rejected instead of silently producing
    degenerate weights.
    """

    if not isinstance(n_samples, int) or isinstance(n_samples, bool):
        raise TypeError("n_samples must be an int")
    if n_samples < MIN_MERIDIAN * MIN_ANGULAR:
        raise ValueError(f"n_samples must be at least {MIN_MERIDIAN * MIN_ANGULAR}")
    meridian = 1
    for candidate in range(1, math.isqrt(n_samples) + 1):
        if n_samples % candidate == 0:
            meridian = candidate
    angular = n_samples // meridian
    if meridian < MIN_MERIDIAN or angular < MIN_ANGULAR:
        raise ValueError(
            f"n_samples={n_samples} factors into a degenerate "
            f"{meridian}x{angular} grid; use a budget whose most square "
            f"factorisation has at least {MIN_MERIDIAN} meridian rows and "
            f"{MIN_ANGULAR} angular columns (for example 6, 8, 9, 256, 1024, "
            f"4096)"
        )
    return meridian, angular


def resolve_superparaboloid_count(
    primitive_type, n_superparaboloid, batch_size, n_primitives
) -> int:
    """Number of trailing superparaboloid tokens, from either input form."""

    if n_superparaboloid is not None:
        if primitive_type is not None:
            raise ValueError(
                "pass either n_superparaboloid or primitive_type, not both: "
                "the integer would silently win and hide a disagreement"
            )
        if isinstance(n_superparaboloid, bool) or not isinstance(
            n_superparaboloid, int
        ):
            raise TypeError("n_superparaboloid must be an int")
        if not 0 <= n_superparaboloid <= n_primitives:
            raise ValueError("n_superparaboloid must lie in [0, n_primitives]")
        return n_superparaboloid

    # Validation path: reading primitive_type synchronises with the device.
    if primitive_type is None:
        return 0
    if primitive_type.shape != (batch_size, n_primitives):
        raise ValueError("primitive_type must have shape [B, P]")
    valid = (primitive_type == PRIMITIVE_SUPERELLIPSOID) | (
        primitive_type == PRIMITIVE_SUPERPARABOLOID
    )
    if not torch.all(valid):
        raise ValueError("primitive_type contains an unknown primitive family")
    is_superparaboloid = primitive_type == PRIMITIVE_SUPERPARABOLOID
    if not torch.all(is_superparaboloid == is_superparaboloid[:1]):
        raise ValueError("Fixed primitive types must be identical across a batch")
    count = int(is_superparaboloid[0].sum().item())
    if count and not torch.all(is_superparaboloid[0, n_primitives - count :]):
        raise ValueError("The superparaboloid tokens must be the last ones")
    return count


def build_primitive_surfaces(
    scale,
    shape,
    tapering,
    bending_k,
    bending_a,
    rotation,
    translation,
    primitive_type=None,
    *,
    n_superparaboloid: int | None = None,
    n_samples: int = 4096,
    n_meridian: int | None = None,
    n_angular: int | None = None,
) -> PrimitiveSurfaces:
    """Build quadrature samples and the explicit mesh for every primitive.

    Args:
        scale: ``[B, P, 3]`` half extents.
        shape: ``[B, P, 2]`` exponents.
        tapering: ``[B, P, 2]`` taper coefficients.
        bending_k, bending_a: ``[B, P, 3]`` bending, superellipsoids only.
        rotation: ``[B, P, 3, 3]``.
        translation: ``[B, P, 3]``.
        primitive_type: ``[B, P]`` family per primitive.  Reading it costs a
            device synchronisation; the training path passes
            ``n_superparaboloid`` instead.
        n_superparaboloid: number of trailing superparaboloid tokens.
        n_samples: quadrature budget per primitive, split into the most square
            grid.  Ignored when ``n_meridian`` and ``n_angular`` are given.
        n_meridian, n_angular: explicit grid, used by the exporter.

    Returns:
        A :class:`PrimitiveSurfaces`.  ``quadrature_points`` is a slice of each
        block's ``mesh_vertices``, so the integrated surface and the
        triangulated one cannot drift apart.
    """

    if scale.ndim != 3 or shape.ndim != 3:
        raise ValueError("scale and shape must have shape [B, P, C]")
    batch_size, n_primitives = scale.shape[:2]

    if (n_meridian is None) != (n_angular is None):
        raise ValueError("give both n_meridian and n_angular, or neither")
    if n_meridian is None:
        n_meridian, n_angular = factor_budget(n_samples)
    elif n_meridian < MIN_MERIDIAN or n_angular < MIN_ANGULAR:
        raise ValueError(
            f"the grid needs at least {MIN_MERIDIAN} meridian rows and "
            f"{MIN_ANGULAR} angular columns"
        )

    n_sp = resolve_superparaboloid_count(
        primitive_type, n_superparaboloid, batch_size, n_primitives
    )
    n_se = n_primitives - n_sp

    with torch.no_grad():
        detached_scale = scale.detach().clamp_min(1e-4)
        detached_shape = shape.detach().clamp_min(_EXPONENT_FLOOR)
        angular_tau = _angular_parameters(
            detached_scale, detached_shape[..., 1], n_angular
        )
        meridian = torch.empty(
            (batch_size, n_primitives, n_meridian),
            device=scale.device,
            dtype=scale.dtype,
        )
        if n_se:
            meridian[:, :n_se] = _superellipsoid_meridian(
                detached_scale[:, :n_se], detached_shape[:, :n_se, 0], n_meridian
            )
        if n_sp:
            meridian[:, n_se:] = _superparaboloid_meridian(
                detached_scale[:, n_se:], detached_shape[:, n_se:, 0], n_meridian
            )

    blocks = []
    grids = []
    if n_se:
        vertices = _superellipsoid_block(
            meridian[:, :n_se],
            angular_tau[:, :n_se],
            scale[:, :n_se],
            shape[:, :n_se],
            tapering[:, :n_se],
            bending_k[:, :n_se],
            bending_a[:, :n_se],
            rotation[:, :n_se],
            translation[:, :n_se],
            n_meridian,
            n_angular,
        )
        blocks.append(
            SurfaceBlock(
                family=PRIMITIVE_SUPERELLIPSOID,
                start=0,
                stop=n_se,
                mesh_vertices=vertices,
                topology=ring_topology(
                    n_meridian, n_angular, closed_top=True, device=scale.device
                ),
            )
        )
        grids.append(
            vertices[:, :, 1 : 1 + n_meridian * n_angular].reshape(
                batch_size, n_se, n_meridian, n_angular, 3
            )
        )
    if n_sp:
        vertices = _superparaboloid_block(
            meridian[:, n_se:],
            angular_tau[:, n_se:],
            scale[:, n_se:],
            shape[:, n_se:],
            tapering[:, n_se:],
            rotation[:, n_se:],
            translation[:, n_se:],
            n_meridian,
            n_angular,
        )
        blocks.append(
            SurfaceBlock(
                family=PRIMITIVE_SUPERPARABOLOID,
                start=n_se,
                stop=n_primitives,
                mesh_vertices=vertices,
                topology=ring_topology(
                    n_meridian + 1, n_angular, closed_top=False, device=scale.device
                ),
            )
        )
        grids.append(
            vertices[:, :, 1 : 1 + n_meridian * n_angular].reshape(
                batch_size, n_sp, n_meridian, n_angular, 3
            )
        )

    grid = torch.cat(grids, dim=1) if len(grids) > 1 else grids[0]
    quadrature_weights, quadrature_areas = _area_measure(grid)
    return PrimitiveSurfaces(
        quadrature_points=grid.reshape(
            batch_size, n_primitives, n_meridian * n_angular, 3
        ),
        quadrature_weights=quadrature_weights,
        quadrature_areas=quadrature_areas,
        quadrature_grid=grid,
        blocks=tuple(blocks),
        n_meridian=n_meridian,
        n_angular=n_angular,
    )


def nested_superparaboloid_inner_parameters(
    outer_scale, rotation, translation, scale_ratio
):
    """Nest an inner SP while keeping the positive and negative rims coplanar."""

    if outer_scale.ndim != 3 or outer_scale.shape[-1] != 3:
        raise ValueError("outer_scale must have shape [B, P, 3]")
    if scale_ratio.shape != outer_scale.shape:
        raise ValueError("scale_ratio must have shape [B, P, 3]")
    if rotation.shape != (*outer_scale.shape[:2], 3, 3):
        raise ValueError("rotation must have shape [B, P, 3, 3]")
    if translation.shape != outer_scale.shape:
        raise ValueError("translation must have shape [B, P, 3]")
    if torch.any((scale_ratio <= 0.0) | (scale_ratio >= 1.0)):
        raise ValueError("scale_ratio must lie strictly inside (0, 1)")

    inner_scale = outer_scale * scale_ratio
    lost_height = outer_scale[..., 2] - inner_scale[..., 2]
    inner_translation = (
        translation + lost_height.unsqueeze(-1) * rotation[..., :, 2]
    )
    return inner_scale, inner_translation


def build_dual_superparaboloid_surface(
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
    n_samples=4096,
):
    """Sample outer wall, inner wall and rim with one fixed token budget."""

    if n_samples < 32 or n_samples % 16:
        raise ValueError("Dual-SP n_samples must be >= 32 and divisible by 16")
    for name, value, channels in (
        ("outer_scale", outer_scale, 3),
        ("outer_shape", outer_shape, 2),
        ("outer_tapering", outer_tapering, 2),
        ("outer_translation", outer_translation, 3),
        ("inner_scale", inner_scale, 3),
        ("inner_shape", inner_shape, 2),
        ("inner_tapering", inner_tapering, 2),
        ("inner_translation", inner_translation, 3),
    ):
        if value.ndim != 3 or value.shape[-1] != channels:
            raise ValueError(f"{name} must have shape [B, P, {channels}]")
        if value.shape[:2] != outer_scale.shape[:2]:
            raise ValueError(f"{name} must share [B, P] with outer_scale")
    if rotation.shape != (*outer_scale.shape[:2], 3, 3):
        raise ValueError("rotation must have shape [B, P, 3, 3]")

    rim_samples = n_samples // 8
    layer_samples = (n_samples - rim_samples) // 2
    zeros = torch.zeros_like(outer_scale)

    def layer(scale, shape, tapering, translation):
        return build_primitive_surfaces(
            scale,
            shape,
            tapering,
            zeros,
            zeros,
            rotation,
            translation,
            n_superparaboloid=scale.shape[1],
            n_samples=layer_samples,
        )

    outer = layer(outer_scale, outer_shape, outer_tapering, outer_translation)
    inner = layer(inner_scale, inner_shape, inner_tapering, inner_translation)

    n_radial = 4
    n_angular = rim_samples // n_radial
    if n_angular < MIN_ANGULAR or n_radial * n_angular != rim_samples:
        raise ValueError("Dual-SP rim budget cannot form a valid 4 x V grid")

    def rim(scale, shape, tapering, translation):
        surface = build_primitive_surfaces(
            scale,
            shape,
            tapering,
            zeros,
            zeros,
            rotation,
            translation,
            n_superparaboloid=scale.shape[1],
            n_meridian=MIN_MERIDIAN,
            n_angular=n_angular,
        )
        vertices = surface.blocks[0].mesh_vertices
        start = 1 + MIN_MERIDIAN * n_angular
        return vertices[:, :, start : start + n_angular]

    outer_rim = rim(outer_scale, outer_shape, outer_tapering, outer_translation)
    inner_rim = rim(inner_scale, inner_shape, inner_tapering, inner_translation)
    fraction = (
        (
            torch.arange(
                n_radial, device=outer_scale.device, dtype=outer_scale.dtype
            )
            + 0.5
        )
        / n_radial
    ).reshape(1, 1, n_radial, 1, 1)
    rim_grid = (
        outer_rim[:, :, None] * (1.0 - fraction)
        + inner_rim[:, :, None] * fraction
    )
    rim_weights, rim_areas = _area_measure(rim_grid)
    rim_points = rim_grid.flatten(2, 3)

    points = torch.cat(
        (outer.quadrature_points, inner.quadrature_points, rim_points), dim=2
    )
    measure = torch.cat(
        (
            outer.quadrature_weights * outer.quadrature_areas.unsqueeze(-1),
            inner.quadrature_weights * inner.quadrature_areas.unsqueeze(-1),
            rim_weights * rim_areas.unsqueeze(-1),
        ),
        dim=-1,
    )
    areas = measure.sum(dim=-1)
    weights = measure / areas.unsqueeze(-1).clamp_min(_EPS)
    return DualSuperparaboloidSurface(points, weights, areas)


# --------------------------------------------------------------------------
# numpy entry point for the exporter
# --------------------------------------------------------------------------


def primitive_mesh_numpy(
    scale,
    shape,
    tapering,
    bending,
    rotation,
    translation,
    *,
    family: int,
    n_meridian: int,
    n_angular: int,
):
    """Vertices and faces of one primitive, for export.

    Args:
        scale: ``(3,)`` half extents.
        shape: ``(2,)`` exponents.
        tapering: ``(2,)`` taper coefficients.
        bending: ``(6,)`` interleaved ``(k, alpha)`` for the z, x and y axes,
            or ``None``.
        rotation: ``(3, 3)``.
        translation: ``(3,)``.
        family: ``PRIMITIVE_SUPERELLIPSOID`` or ``PRIMITIVE_SUPERPARABOLOID``.

    Returns:
        ``(vertices, faces)`` float64 / int64 numpy arrays, produced by the
        same builder the loss uses.
    """

    import numpy as np

    def batched(array, shape_):
        return torch.as_tensor(
            np.asarray(array, dtype=np.float64).reshape(shape_), dtype=torch.float64
        ).unsqueeze(0).unsqueeze(0)

    scale_t = batched(scale, (3,))
    shape_t = batched(shape, (2,))
    taper_t = batched(tapering, (2,))
    rotation_t = batched(rotation, (3, 3))
    translation_t = batched(translation, (3,))
    if bending is None:
        bending_k = torch.zeros(1, 1, 3, dtype=torch.float64)
        bending_a = torch.zeros(1, 1, 3, dtype=torch.float64)
    else:
        flat = np.asarray(bending, dtype=np.float64).reshape(6)
        bending_k = batched(flat[0::2], (3,))
        bending_a = batched(flat[1::2], (3,))

    surfaces = build_primitive_surfaces(
        scale_t,
        shape_t,
        taper_t,
        bending_k,
        bending_a,
        rotation_t,
        translation_t,
        n_superparaboloid=1 if family == PRIMITIVE_SUPERPARABOLOID else 0,
        n_meridian=n_meridian,
        n_angular=n_angular,
    )
    block = surfaces.blocks[0]
    return (
        block.mesh_vertices[0, 0].detach().cpu().numpy(),
        block.mesh_faces.detach().cpu().numpy(),
    )


def dual_superparaboloid_mesh_numpy(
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
    n_meridian: int,
    n_angular: int,
):
    """Watertight mesh of an aligned positive-minus-negative SP."""

    import numpy as np

    # ``inner_translation`` is analytically derived by the head, but stored as
    # float32 in checkpoints/PredictionHandler.  Re-evaluating the rim-plane
    # identity after promoting those rounded values to float64 can therefore
    # miss by slightly more than the former fixed 1e-8 threshold (1.12e-8 was
    # observed on the test set).  Validate the complete nesting relation at
    # the precision in which the parameters were produced, then reconstruct
    # its exact float64 value for export.  A genuinely independent or corrupt
    # negative translation still fails instead of being silently projected.
    source_values = (
        outer_scale,
        rotation,
        outer_translation,
        inner_scale,
        inner_translation,
    )
    source_dtype = np.result_type(*(np.asarray(value).dtype for value in source_values))
    if not np.issubdtype(source_dtype, np.floating):
        raise TypeError("Dual-SP mesh parameters must be floating point")

    rotation = np.asarray(rotation, dtype=np.float64).reshape(3, 3)
    outer_scale = np.asarray(outer_scale, dtype=np.float64).reshape(3)
    inner_scale = np.asarray(inner_scale, dtype=np.float64).reshape(3)
    outer_translation = np.asarray(
        outer_translation, dtype=np.float64
    ).reshape(3)
    supplied_inner_translation = np.asarray(
        inner_translation, dtype=np.float64
    ).reshape(3)
    local_z_axis = rotation[:, 2]
    expected_inner_translation = outer_translation + (
        outer_scale[2] - inner_scale[2]
    ) * local_z_axis
    nesting_error = np.linalg.norm(
        supplied_inner_translation - expected_inner_translation
    )
    reach = max(
        1.0,
        np.linalg.norm(outer_translation),
        np.linalg.norm(supplied_inner_translation),
        np.max(np.abs(outer_scale)),
        np.max(np.abs(inner_scale)),
    )
    nesting_tolerance = 8.0 * np.finfo(source_dtype).eps * reach
    if nesting_error > nesting_tolerance:
        raise ValueError(
            "negative SP translation violates the aligned nesting constraint: "
            f"error={nesting_error:.3e}, tolerance={nesting_tolerance:.3e}"
        )
    inner_translation = expected_inner_translation

    outer_vertices, outer_faces = primitive_mesh_numpy(
        outer_scale, outer_shape, outer_tapering, None, rotation,
        outer_translation, family=PRIMITIVE_SUPERPARABOLOID,
        n_meridian=n_meridian, n_angular=n_angular,
    )
    inner_vertices, inner_faces = primitive_mesh_numpy(
        inner_scale, inner_shape, inner_tapering, None, rotation,
        inner_translation, family=PRIMITIVE_SUPERPARABOLOID,
        n_meridian=n_meridian, n_angular=n_angular,
    )

    rim_start = 1 + n_meridian * n_angular
    # The head's float32 quaternion conversion is orthogonal up to rounding,
    # not symbolically.  The normal of the transformed local-z plane is the
    # cross product of its two spanning columns; using column 2 itself assumes
    # exact orthogonality and recreates the same precision-sensitive failure.
    rim_normal = np.cross(rotation[:, 0], rotation[:, 1])
    rim_normal_norm = np.linalg.norm(rim_normal)
    if rim_normal_norm <= np.finfo(np.float64).eps:
        raise ValueError("Dual-SP rotation has a degenerate rim plane")
    rim_normal = rim_normal / rim_normal_norm
    outer_height = (
        outer_vertices[rim_start:] - outer_translation
    ) @ rim_normal
    inner_height = (
        inner_vertices[rim_start:] - outer_translation
    ) @ rim_normal
    mesh_tolerance = 32.0 * np.finfo(np.float64).eps * reach
    if not np.allclose(
        outer_height, inner_height, rtol=0.0, atol=mesh_tolerance
    ):
        raise ValueError("positive and negative SP rims are not coplanar")

    offset = outer_vertices.shape[0]
    connectors = []
    for index in range(n_angular):
        following = (index + 1) % n_angular
        outer_here = rim_start + index
        outer_next = rim_start + following
        inner_here = offset + rim_start + index
        inner_next = offset + rim_start + following
        connectors.extend(
            (
                (outer_here, outer_next, inner_next),
                (outer_here, inner_next, inner_here),
            )
        )
    vertices = np.concatenate((outer_vertices, inner_vertices))
    faces = np.concatenate(
        (
            outer_faces,
            inner_faces[:, [0, 2, 1]] + offset,
            np.asarray(connectors, dtype=np.int64),
        )
    )
    return vertices, faces


__all__ = [
    "DualSuperparaboloidSurface",
    "MeshTopology",
    "PrimitiveSurfaces",
    "SurfaceBlock",
    "build_primitive_surfaces",
    "build_dual_superparaboloid_surface",
    "dual_superparaboloid_mesh_numpy",
    "factor_budget",
    "primitive_mesh_numpy",
    "nested_superparaboloid_inner_parameters",
    "resolve_superparaboloid_count",
    "ring_topology",
    "superellipse_coordinates",
]
