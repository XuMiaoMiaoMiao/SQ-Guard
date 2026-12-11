"""Exposed SE/CSG samples for the temporary, assignment-independent warmup.

Reuse the historical area quadrature, NN search and bbox normalization:
point-to-surface is UNSMOOTHED distance; only surface-to-point uses Huber.
Only the surface construction changes from Dual-SP to Dual-SE.
Never include inner surfaces outside the positive body or buried outer faces.
"""
import torch
from torch.nn import functional as F
from superflex.primitive_mesh import build_primitive_surfaces
from superflex.loss.distances import indexed_bidirectional_distances
from .geometry import components, canonical_points, radial_distance


def layer_samples(g, budget):
    # Single object and component; variable-length exposed sets are intentional.
    points, weights = [], []
    for upper in (False, True):
        e = g.get('top_epsilon', g['shape'][..., 0]) if upper else g['shape'][..., 0]
        shape = torch.stack((e, g['shape'][..., 1]), -1)
        sample = build_primitive_surfaces(g['scale'], shape, g.get('tapering'),
            g.get('bending_k'), g.get('bending_a'), g['rotate'], g['trans'],
            n_superparaboloid=0, n_samples=budget)
        p = sample.quadrature_points[0, 0]
        area = (sample.quadrature_weights * sample.quadrature_areas[..., None])[0, 0]
        with torch.no_grad():
            z = canonical_points(p[None], g)[1][0, 0, :, 2]
            keep = z >= 0 if upper else z < 0
        points.append(p[keep]); weights.append(area[keep])
    return torch.cat(points), torch.cat(weights)


def candidate_samples(output, index, dual, budget):
    se, outer, inner = components(output)
    groups = (outer, inner) if dual else ({k: v[:, -1:] for k, v in se.items()},)
    groups = [{k: v[index:index+1] for k, v in g.items()} for g in groups]
    points, areas = [], []
    for j, g in enumerate(groups):
        p, w = layer_samples(g, budget // len(groups))
        if dual:
            with torch.no_grad():
                opposite = radial_distance(p[None], groups[1-j])[0, 0]
                keep = opposite <= 0 if j == 1 else opposite >= 0
            p, w = p[keep], w[keep]
        points.append(p); areas.append(w)
    p, w = torch.cat(points), torch.cat(areas)
    if not len(p) or not torch.isfinite(p).all() or not torch.isfinite(w).all() or w.sum() <= 0:
        raise ValueError('Empty/nonfinite exposed warmup surface; do not silently skip geometry')
    return p, w / w.sum()


def geometry_loss(points, output, cfg, dual_enabled=True):
    values = []
    diagonal = torch.linalg.vector_norm(points.amax(1)-points.amin(1), dim=-1).clamp_min(1e-6)
    for index in range(len(points)):
        candidates = []
        for dual in ((False, True) if dual_enabled else (False,)):
            p, w = candidate_samples(output, index, dual, int(cfg.warmup_surface_samples))
            fwd, back = indexed_bidirectional_distances(points[index:index+1], p[None, None],
                point_chunk_size=256, surface_chunk_size=1024,
                approximate_search=bool(cfg.warmup_approximate_search))
            def robust(distance):
                value = distance / diagonal[index]
                return F.smooth_l1_loss(value, torch.zeros_like(value),
                    beta=float(cfg.warmup_huber_beta), reduction='none')
            # Historical _warmup receives raw normalized p2s distances, NOT
            # the Huber-transformed p2s cost used by the main surface loss.
            candidates.append((fwd / diagonal[index]).mean() + float(cfg.warmup_support) *
                              (robust(back)[0, 0] * w).sum())
        values.append(torch.stack(candidates).mean())  # fixed .5/.5, no selector gradients
    return torch.stack(values).mean()
