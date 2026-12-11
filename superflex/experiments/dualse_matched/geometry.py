"""Representation-specific operators; ordinary SEs remain Task 1 byte-equivalent."""
import torch
from superflex.loss.utils import sdf_batch
from superflex.material_occupancy import hard_material_occupancy as reference_hard
from superflex.primitive_mesh import (
    factor_budget, _angular_parameters, _superellipsoid_meridian,
    _superellipsoid_block, _area_measure, _EXPONENT_FLOOR,
)
from .radial_geometry import canonical_points, radial_distance


def components(out):
    keys = ('scale', 'shape', 'rotate', 'trans', 'tapering', 'bending_k', 'bending_a')
    se = {k: out[k] for k in keys}
    for k in ('shape', 'tapering', 'bending_k', 'bending_a'):
        se[k] = torch.cat((se[k][:, :-1], out['family_se_' + k]), 1)
    outer = {k: out[k][:, -1:] for k in keys}
    outer['shape'] = out['family_se_shape']
    if 'dualse_independent_revision' in out:
        if int(out['dualse_independent_revision']) != 1:
            raise ValueError('Unsupported independent Dual-SE geometry revision')
        for key in ('scale', 'trans', 'rotate', 'shape', 'tapering'):
            outer[key] = out['dualse_outer_' + key]
    outer['top_epsilon'] = out['dualse_outer_top']
    inner = dict(outer, scale=out['dualse_inner_scale'], trans=out['dualse_inner_trans'],
                 shape=out['dualse_inner_shape'], top_epsilon=out['dualse_inner_top'])
    return se, outer, inner


def distances(points, out):
    se, outer, inner = components(out)
    ds = sdf_batch(points, se, use_floor=True)  # exact original SE numerical convention
    outer, inner = _without_zero_bending(outer), _without_zero_bending(inner)
    do, di = radial_distance(points, outer), radial_distance(points, inner)
    return ds, do, di


def hard_occupancy(out, points):
    """Hard family + independent existence; negative subtracts its OWN outer only."""
    if 'dualse_revision' not in out:
        return reference_hard(out, points)
    se, outer, inner = components(out)
    ordinary = reference_hard(dict(se, exist=out['exist']), points)
    base = reference_hard({k: v[:, :-1] for k, v in dict(se, exist=out['exist']).items()}, points)
    do, di = radial_distance(points, outer), radial_distance(points, inner)
    material = ((do <= 0) & (di >= 0) & (out['exist'][:, -1:] > .5)).squeeze(1)
    choose = out['family_choice_probability'][..., 1] > out['family_choice_probability'][..., 0]
    return torch.where(choose, base | material, ordinary)


def _without_zero_bending(g):
    """Skip three inactive bends only when curvature is EXACTLY zero.

    The matched head guarantees this for Dual-SE, never for ordinary SE.
    Check once per component/batch, not on every point/refinement. Nonzero or
    nonfinite inputs retain the original path. The zero-curvature/direction
    gradients were already zero under the original activation mask.
    """
    if ('bending_k' in g and
            bool((g['bending_k'] == 0).all() & torch.isfinite(g['bending_a']).all())):
        return {k: v for k, v in g.items() if k not in ('bending_k', 'bending_a')}
    return g


def layer_samples(g, budget, *, with_weights=True):
    """Original singleton quadrature, reusing the identical angular profile.

    Both halves have the same scale and horizontal exponent. Reuse that
    detached placement calculation, but not the half-specific meridian/area.
    No mesh topology is needed by training. All numerical building blocks are
    the archived sampler's functions, not a replacement parameterization.
    """
    if g['scale'].shape[:2] != (1, 1):
        raise ValueError('layer_samples expects one object and one component')
    n_meridian, n_angular = factor_budget(budget)
    with torch.no_grad():
        scale = g['scale'].detach().clamp_min(1e-4)
        angular = _angular_parameters(scale, g['shape'][...,1].detach().clamp_min(_EXPONENT_FLOOR), n_angular)
    ps, ws = [], []
    for upper in (False, True):
        e = g['top_epsilon'] if upper else g['shape'][..., 0]
        shape = torch.stack((e, g['shape'][..., 1]), -1)
        with torch.no_grad():
            meridian = _superellipsoid_meridian(scale, e.detach().clamp_min(_EXPONENT_FLOOR), n_meridian)
        vertices = _superellipsoid_block(meridian, angular, g['scale'], shape,
            g['tapering'], g.get('bending_k'), g.get('bending_a'), g['rotate'], g['trans'], n_meridian, n_angular)
        grid = vertices[:, :, 1:1+budget].reshape(1, 1, n_meridian, n_angular, 3)
        p = grid.reshape(1, 1, budget, 3)[0, 0]
        with torch.no_grad():
            z = canonical_points(p[None], g)[1][0, 0, :, 2]
            keep = z >= 0 if upper else z < 0
        ps.append(p[keep])
        if with_weights:
            weights, area = _area_measure(grid)
            w = (weights * area[..., None])[0, 0]
            ws.append(w[keep])
    return torch.cat(ps), torch.cat(ws) if with_weights else None


def _check_budget(budget):
    if budget < 32 or budget % 16:
        raise ValueError('Boundary budget must be >=32 and divisible by16')


def _constraint(p, outer, diagonal, robust, opposite=None):
    if opposite is None:
        opposite = radial_distance(p[None], outer)[0, 0]
    with torch.no_grad():
        lower = canonical_points(p[None], outer)[1][0, 0, :, 2] <= 0
    violation = torch.relu(opposite / diagonal)
    denom = lower.sum().clamp_min(1)
    return ((violation * lower).sum() / denom,
            (robust(violation) * lower).sum() / denom)


def dual_constraint(out, budget, diagonal, robust):
    """Only the fixed inner grid; identical to the full path's constraint.

    The upper INNER half must still be sampled: the containment mask is in
    OUTER coordinates, so dropping an inner half would change the objective.
    """
    _check_budget(budget)
    _, outer, inner = components(out)
    outer, inner = _without_zero_bending(outer), _without_zero_bending(inner)
    raw, penalty = [], []
    for b in range(out['scale'].shape[0]):
        p, _ = layer_samples({k: v[b:b+1] for k, v in inner.items()}, budget // 2, with_weights=False)
        r, c = _constraint(p, {k: v[b:b+1] for k, v in outer.items()}, diagonal[b], robust)
        raw.append(r); penalty.append(c)
    return torch.stack(raw), torch.stack(penalty)


def _clean_boundary(p, w):
    if not (torch.isfinite(p).all() & torch.isfinite(w).all()):
        raise ValueError('Nonfinite exposed Dual-SE boundary')
    keep = w > 0
    p, w = p[keep], w[keep]
    # Preserve first occurrences/order and accumulate the same detached areas.
    # len(unique) avoids an extra device->host inverse.max().item() sync.
    unique, inverse = torch.unique(p.detach(), dim=0, return_inverse=True)
    first = torch.full((len(unique),), len(p), device=p.device, dtype=torch.long)
    first.scatter_reduce_(0, inverse, torch.arange(len(p), device=p.device), reduce='amin')
    order = first.argsort()
    mass = w.new_zeros(len(first)).scatter_add_(0, inverse, w)
    return p[first[order]], mass[order]


def _thin_boundary(clean, budget):
    counts = [len(p) for p, w in clean]
    n0 = min(counts[0], max(int(counts[0] > 0), budget*counts[0]//sum(counts)))
    n0 = max(n0, budget-counts[1])
    if counts[1] and n0 == budget: n0 -= 1
    chosen, masses = [], []
    for (p, w), n in zip(clean, (n0, budget-n0)):
        if not n: continue
        edges = torch.arange(n+1, device=p.device)*len(p)//n
        indices = (edges[:-1]+edges[1:]-1)//2
        cumulative = torch.cat((w.new_zeros(1).double(), w.double().cumsum(0)))
        chosen.append(p[indices]); masses.append((cumulative[edges[1:]]-cumulative[edges[:-1]]).to(w.dtype))
    p, w = torch.cat(chosen), torch.cat(masses)
    if len(p) != budget or len(torch.unique(p.detach(), dim=0)) != budget or not (w > 0).all():
        raise ValueError('Invalid fixed-budget area quadrature')
    return p, w/w.sum()


def dual_samples_and_constraint(out, budget, diagonal, robust):
    """Expose CSG boundary; lower-half containment leaves the mouth open.

    Containment = mean Huber(relu(d_outer / input_bbox_diagonal)) on inner
    lower-half samples. Upper half is intentionally exempt to allow an opening.
    This is NOT the old SP full-inner containment. No trainable opening plane.
    """
    _check_budget(budget)
    _, outer, inner = components(out)
    outer, inner = _without_zero_bending(outer), _without_zero_bending(inner)
    count = out['scale'].shape[0]
    sets, areas, raw_values, penalties = [], [], [], []
    # Preserve singleton numerical dispatch, ordering and refinement decisions.
    # CUDA-batched surface placement can change clipping/deduplication at ties.
    for b in range(count):
        gs = [{k: v[b:b+1] for k, v in g.items()} for g in (outer, inner)]
        for refinement in range(7):
            clean = []
            for j, g in enumerate(gs):
                p, w = layer_samples(g, (budget // 2) * 2**refinement)
                opposite = radial_distance(p[None], gs[1-j])[0, 0]
                if refinement == 0 and j == 1:
                    raw, penalty = _constraint(p, gs[0], diagonal[b], robust, opposite)
                    raw_values.append(raw); penalties.append(penalty)
                keep = (opposite <= 0 if j == 1 else opposite >= 0).detach()
                clean.append(_clean_boundary(p[keep], w[keep]))
            if sum(len(p) for p, _ in clean) >= budget:
                break
        else:
            raise ValueError('Insufficient unique exposed boundary samples after refinement')
        p, w = _thin_boundary(clean, budget)
        sets.append(p); areas.append(w)
    points = torch.stack(sets)[:, None]
    weights = torch.stack(areas)[:, None]
    return points, weights, torch.stack(raw_values), torch.stack(penalties)
