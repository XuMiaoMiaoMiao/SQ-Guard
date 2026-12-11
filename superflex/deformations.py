"""Tapering, bending and placement, shared by every surface construction.

These were previously nested inside ``parametric_to_points_extended`` and could
not be imported, which forced anything that wanted to build points from
coordinates rather than from angles either to duplicate the bending formulas or
to keep going through the trigonometric round trip.  They are ordinary module
level functions here so that the sampler, the mesh builder and the exporter all
apply *the same* deformation to *the same* local coordinates.

The bending projection is written as a dot product rather than as
``|(u, v)| * cos(alpha - atan2(v, u))``.  The two are algebraically identical --
``u = R cos(beta)`` and ``v = R sin(beta)`` -- but the closed form has no
``sqrt`` and no ``atan2``, both of which have undefined derivatives on the
axis.  That matters now: the axis is exactly where a superellipsoid's poles and
a superparaboloid's apex sit, and those points are explicit mesh vertices.
"""

from __future__ import annotations

import torch


BENDING_ACTIVATION_THRESHOLD = 1e-3


def apply_taper(x, y, z, scale, tapering):
    """Linear ``z``-dependent scaling of the two lateral coordinates.

    Args:
        x, y, z: ``[B, P, N]`` local coordinates.
        scale: ``[B, P, 3]`` half extents.
        tapering: ``[B, P, 2]`` taper coefficients.
    """

    z_normalized = z / scale[..., 2:3]
    return (
        x * (1.0 + tapering[..., 0:1] * z_normalized),
        y * (1.0 + tapering[..., 1:2] * z_normalized),
        z,
    )


def bend_axis(x, y, z, curvature, direction, axis):
    """Circular bending of the coordinate triple around one axis.

    Args:
        x, y, z: ``[B, P, N]`` local coordinates.
        curvature: ``[B, P, 1]`` bending curvature ``k``.
        direction: ``[B, P, 1]`` bending direction ``alpha``.
        axis: ``"x"``, ``"y"`` or ``"z"``.
    """

    if axis == "z":
        u, v, w = x, y, z
    elif axis == "x":
        u, v, w = y, z, x
    elif axis == "y":
        u, v, w = z, x, y
    else:
        raise ValueError(f"unknown bending axis {axis!r}")

    sin_direction = torch.sin(direction)
    cos_direction = torch.cos(direction)
    # |(u, v)| * cos(direction - atan2(v, u)), without the singular sqrt/atan2.
    radius = u * cos_direction + v * sin_direction

    active = curvature.abs() >= BENDING_ACTIVATION_THRESHOLD
    safe_curvature = torch.where(
        active, curvature, torch.full_like(curvature, BENDING_ACTIVATION_THRESHOLD)
    )
    inverse = 1.0 / safe_curvature
    gamma = w * safe_curvature
    rho = inverse - radius
    displacement = inverse - rho * torch.cos(gamma) - radius

    u_out = torch.where(active, u + displacement * cos_direction, u)
    v_out = torch.where(active, v + displacement * sin_direction, v)
    w_out = torch.where(active, rho * torch.sin(gamma), w)

    if axis == "z":
        return u_out, v_out, w_out
    if axis == "x":
        return w_out, u_out, v_out
    return v_out, w_out, u_out


def deform_and_place(
    x,
    y,
    z,
    scale,
    tapering,
    bending_k,
    bending_a,
    rotation,
    translation,
):
    """Taper, bend, rotate and translate local coordinates.

    Args:
        x, y, z: ``[B, P, N]`` local coordinates.
        scale: ``[B, P, 3]`` half extents.
        tapering: ``[B, P, 2]`` taper coefficients.
        bending_k: ``[B, P, 3]`` curvatures ordered ``(z, x, y)``, or ``None``
            to skip bending entirely.  Passing ``None`` is not the same as
            passing zeros: it also keeps the bending tensors out of the graph.
        bending_a: ``[B, P, 3]`` directions ordered ``(z, x, y)``.
        rotation: ``[B, P, 3, 3]``.
        translation: ``[B, P, 3]``.

    Returns:
        ``[B, P, N, 3]`` world points.
    """

    x, y, z = apply_taper(x, y, z, scale, tapering)
    if bending_k is not None:
        if bending_a is None:
            raise ValueError("bending_k was given without bending_a")
        # The published order: y first, then x, then z.
        for index, axis in ((2, "y"), (1, "x"), (0, "z")):
            x, y, z = bend_axis(
                x,
                y,
                z,
                bending_k[..., index : index + 1],
                bending_a[..., index : index + 1],
                axis,
            )
    local = torch.stack((x, y, z), dim=-1)
    return torch.matmul(
        rotation.unsqueeze(2), local.unsqueeze(-1)
    ).squeeze(-1) + translation.unsqueeze(2)


__all__ = ["apply_taper", "bend_axis", "deform_and_place"]
