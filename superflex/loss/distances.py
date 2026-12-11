"""Memory-efficient exact bidirectional point/surface distances.

The nearest-neighbour search runs under ``torch.no_grad`` and only its indices
leave that scope.  The returned distances are then recomputed from the selected
pairs, so the autograd graph holds ``O(B * P * (N + S))`` values instead of the
``O(B * P * N * S)`` distance matrix a ``cdist`` graph would keep alive.

With the default exact search, values and gradients are identical to a full
``cdist`` followed by ``min`` except at ties, where any of the tied pairs is a
valid subgradient.  The optional approximate search trades that guarantee for
speed: its matmul distance shortcut cancels catastrophically in float32 when
several candidates sit much closer to each other than to the coordinate
origin, and can then return a neighbour that is not the nearest one.
"""

from __future__ import annotations

from typing import Tuple

import torch


def _search(
    points: torch.Tensor,
    surfaces: torch.Tensor,
    point_chunk_size: int,
    surface_chunk_size: int,
    compute_mode: str,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return nearest-neighbour indices for both directions."""

    batch_size, n_points, _ = points.shape
    _, n_primitives, n_surface, _ = surfaces.shape
    device = points.device
    flat = batch_size * n_primitives

    point_to_surface = torch.zeros(
        (batch_size, n_primitives, n_points), dtype=torch.long, device=device
    )
    surface_to_point = torch.zeros(
        (batch_size, n_primitives, n_surface), dtype=torch.long, device=device
    )
    best_point = torch.full(
        (batch_size, n_primitives, n_points),
        float("inf"),
        dtype=points.dtype,
        device=device,
    )
    best_surface = torch.full(
        (batch_size, n_primitives, n_surface),
        float("inf"),
        dtype=points.dtype,
        device=device,
    )

    for start_p in range(0, n_points, point_chunk_size):
        end_p = min(start_p + point_chunk_size, n_points)
        point_block = (
            points[:, start_p:end_p]
            .unsqueeze(1)
            .expand(batch_size, n_primitives, end_p - start_p, 3)
            .reshape(flat, end_p - start_p, 3)
        )
        for start_s in range(0, n_surface, surface_chunk_size):
            end_s = min(start_s + surface_chunk_size, n_surface)
            surface_block = surfaces[:, :, start_s:end_s].reshape(
                flat, end_s - start_s, 3
            )
            distances = torch.cdist(
                point_block, surface_block, compute_mode=compute_mode
            ).reshape(batch_size, n_primitives, end_p - start_p, end_s - start_s)

            values, indices = distances.min(dim=-1)
            improved = values < best_point[:, :, start_p:end_p]
            best_point[:, :, start_p:end_p] = torch.where(
                improved, values, best_point[:, :, start_p:end_p]
            )
            point_to_surface[:, :, start_p:end_p] = torch.where(
                improved,
                indices + start_s,
                point_to_surface[:, :, start_p:end_p],
            )

            values, indices = distances.min(dim=-2)
            improved = values < best_surface[:, :, start_s:end_s]
            best_surface[:, :, start_s:end_s] = torch.where(
                improved, values, best_surface[:, :, start_s:end_s]
            )
            surface_to_point[:, :, start_s:end_s] = torch.where(
                improved,
                indices + start_p,
                surface_to_point[:, :, start_s:end_s],
            )

    return point_to_surface, surface_to_point


def indexed_bidirectional_distances(
    points: torch.Tensor,
    surfaces: torch.Tensor,
    *,
    point_chunk_size: int = 256,
    surface_chunk_size: int = 1024,
    approximate_search: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Nearest-neighbour distances between input points and sampled surfaces.

    Args:
        points: ``[B, N, 3]`` input point cloud.
        surfaces: ``[B, P, S, 3]`` sampled surface of every primitive.
        point_chunk_size: query tile used by the no-grad search.
        surface_chunk_size: surface tile used by the no-grad search.
        approximate_search: use the matmul distance shortcut while searching.
            It is faster on large tiles, but in float32 it can select a
            neighbour that is not the nearest one once several candidates are
            much closer to each other than to the coordinate origin.  Leave it
            off whenever the result feeds a metric or an audit.

    Returns:
        ``point_to_surface`` of shape ``[B, P, N]`` and ``surface_to_point`` of
        shape ``[B, P, S]``.
    """

    if points.ndim != 3 or points.shape[-1] != 3:
        raise ValueError("points must have shape [B, N, 3]")
    if surfaces.ndim != 4 or surfaces.shape[-1] != 3:
        raise ValueError("surfaces must have shape [B, P, S, 3]")
    if points.shape[0] != surfaces.shape[0]:
        raise ValueError("points and surfaces must share a batch dimension")
    if points.dtype != surfaces.dtype:
        raise TypeError("points and surfaces must share a dtype")
    if not torch.is_floating_point(points):
        raise TypeError("points and surfaces must be floating point")
    if points.device != surfaces.device:
        raise ValueError("points and surfaces must be on the same device")
    if min(points.shape[0], points.shape[1]) == 0:
        raise ValueError("points must not be empty")
    if min(surfaces.shape[1], surfaces.shape[2]) == 0:
        raise ValueError("surfaces must not be empty")
    if point_chunk_size < 1 or surface_chunk_size < 1:
        raise ValueError("chunk sizes must be positive")

    batch_size, n_points, _ = points.shape
    _, n_primitives, n_surface, _ = surfaces.shape
    compute_mode = (
        "use_mm_for_euclid_dist_if_necessary"
        if approximate_search
        else "donot_use_mm_for_euclid_dist"
    )

    with torch.no_grad():
        point_indices, surface_indices = _search(
            points.detach(),
            surfaces.detach(),
            point_chunk_size,
            surface_chunk_size,
            compute_mode,
        )

    expanded_points = points.unsqueeze(1).expand(
        batch_size, n_primitives, n_points, 3
    )
    nearest_surface = torch.gather(
        surfaces, 2, point_indices.unsqueeze(-1).expand(-1, -1, -1, 3)
    )
    # vector_norm defines a zero (sub)gradient at the origin, so exact hits
    # stay finite without an artificial distance floor.
    point_to_surface = torch.linalg.vector_norm(
        expanded_points - nearest_surface, dim=-1
    )

    nearest_point = torch.gather(
        expanded_points, 2, surface_indices.unsqueeze(-1).expand(-1, -1, -1, 3)
    )
    surface_to_point = torch.linalg.vector_norm(surfaces - nearest_point, dim=-1)

    return point_to_surface, surface_to_point


__all__ = ["indexed_bidirectional_distances"]
