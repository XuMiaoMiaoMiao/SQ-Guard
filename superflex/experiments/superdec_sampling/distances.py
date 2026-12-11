"""SuperDec squared pairwise distances and reductions, with bounded autograd.

Search uses direct broadcast subtraction (no cdist/matmul cancellation).
The selected pairs are recomputed with gradients, reproducing the minimum's
gradient without retaining the full B*P*S*N*3 difference tensor for backward.
Optional primitive-axis chunks change peak memory only, not the loss formula.
"""
import torch


def squared_bidirectional_distances(points, surfaces, *, primitive_chunk_size=4,
                                    compute_forward=True):
    if points.ndim != 3 or surfaces.ndim != 4 or points.shape[0] != surfaces.shape[0]:
        raise ValueError('Expected points [B,N,3] and surfaces [B,P,S,3]')
    if points.shape[-1] != 3 or surfaces.shape[-1] != 3:
        raise ValueError('Coordinates must have dimension 3')
    if points.device != surfaces.device or points.dtype != surfaces.dtype:
        raise ValueError('Points and samples must share device and dtype')
    if min(*points.shape, *surfaces.shape) < 1:
        raise ValueError('Empty sample dimension')
    count = surfaces.shape[1]
    chunk = primitive_chunk_size or count
    if chunk < 1:
        raise ValueError('Invalid primitive chunk size')
    forwards, reverses = [], []
    for start in range(0, count, chunk):
        surface = surfaces[:, start:start+chunk]
        expanded = points[:, None].expand(-1, surface.shape[1], -1, -1)
        with torch.no_grad():
            diff = surface.detach().unsqueeze(3) - expanded.detach().unsqueeze(2)
            # A private no-grad buffer: square in place to avoid a second
            # B*chunk*S*N*3 temporary. Inputs themselves are never mutated.
            distances = diff.square_().sum(-1)
            reverse_index = distances.min(dim=3).indices
            if compute_forward:
                forward_index = distances.min(dim=2).indices
            del diff, distances
        nearest_point = expanded.gather(2, reverse_index[..., None].expand(-1, -1, -1, 3))
        reverses.append((surface - nearest_point).square().sum(-1))
        if compute_forward:
            nearest_surface = surface.gather(2, forward_index[..., None].expand(-1, -1, -1, 3))
            forwards.append((expanded - nearest_surface).square().sum(-1))
    return (torch.cat(forwards, 1) if compute_forward else None, torch.cat(reverses, 1))


def superdec_surface_loss(points, surfaces, assignments, existence, **kwargs):
    """Literal upstream p2s/s2p weighting for already-placed sample points."""
    f, b = squared_bidirectional_distances(points, surfaces, **kwargs)
    if f is None:
        raise ValueError('SuperDec bidirectional loss requires both directions')
    if assignments.shape != (points.shape[0], points.shape[1], surfaces.shape[1]):
        raise ValueError('assignments must be [B,N,P]')
    p2s = (f.transpose(1, 2) * assignments).sum(-1).mean()
    e = existence.squeeze(-1)
    s2p = ((b.mean(-1) * e).sum(-1) / (e.sum(-1) + 1e-6)).mean()
    return p2s, s2p
