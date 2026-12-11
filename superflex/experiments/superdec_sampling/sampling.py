"""SuperDec equal-distance proposals, adapted to the exposed Dual-SE boundary.

Ordinary SEs use the upstream sampler and upstream coordinate convention.
SuperDec has no CSG/asymmetric Dual-SE sampler: the four half-layer proposal
sets and exposure rejection below are an explicitly separate adaptation.
No mesh, per-object Python loop, or triangle-area quadrature is constructed.
"""
from dataclasses import dataclass

import numpy as np
import torch

from superflex.deformations import deform_and_place
from superflex.loss.sampler import EqualDistanceSamplerSQ
from superflex.experiments.dualse_matched.geometry import components
from superflex.experiments.dualse_matched.radial_geometry import radial_distance


@dataclass
class SurfaceSamples:
    se: torch.Tensor
    dual: torch.Tensor
    dual_is_inner: torch.Tensor
    proposal_count_per_half: int
    accepted_outer: torch.Tensor
    accepted_inner: torch.Tensor


def _fexp(x, p):
    return torch.sign(x) * torch.abs(x).pow(p)


def canonical_samples(scale, shape, etas, omegas, *, official_clamp=True):
    """Upstream differentiable parameterization; angle selection is detached.

The official tiny coordinate floor is retained for ordinary SE compatibility.
For Dual-SE we omit this artificial coordinate displacement so exposure tests
and the sampled CSG boundary refer to the same geometry.
"""
    etas = torch.where(etas == 0, etas.new_tensor(1e-6), etas)
    omegas = torch.where(omegas == 0, omegas.new_tensor(1e-6), omegas)
    e1, e2 = shape[..., 0:1], shape[..., 1:2]
    x = scale[..., 0:1] * _fexp(etas.cos(), e1) * _fexp(omegas.cos(), e2)
    y = scale[..., 1:2] * _fexp(etas.cos(), e1) * _fexp(omegas.sin(), e2)
    z = scale[..., 2:3] * _fexp(etas.sin(), e1)
    if official_clamp:
        x, y, z = tuple(((a > 0).to(a.dtype) * 2 - 1) * a.abs().clamp_min(1e-6)
                        for a in (x, y, z))
    return x, y, z


class SuperDecBoundarySampler:
    def __init__(self, n_samples=500, max_refinements=6):
        if n_samples < 32:
            raise ValueError('At least 32 surface samples are required')
        self.n_samples = int(n_samples)
        self.max_refinements = int(max_refinements)
        self.samplers = {}

    def angles(self, scale, shape, count):
        if count not in self.samplers:
            self.samplers[count] = EqualDistanceSamplerSQ(
                n_samples=count, D_eta=.05, D_omega=.05)
        # Upstream Cython requires contiguous float32 CPU geometry. The pinned
        # upstream routine has its own fixed seed (0); no hidden torch RNG.
        s = np.ascontiguousarray(scale.detach().float().cpu().numpy())
        e = np.ascontiguousarray(shape.detach().float().cpu().numpy())
        if not (np.isfinite(s).all() and np.isfinite(e).all() and
                (s > 0).all() and (e > 0).all()):
            raise ValueError('Invalid sampler scale/shape')
        eta, omega = self.samplers[count].sample_on_batch(s, e)
        return (torch.as_tensor(eta, device=scale.device, dtype=scale.dtype),
                torch.as_tensor(omega, device=scale.device, dtype=scale.dtype))

    def ordinary(self, g):
        eta, omega = self.angles(g['scale'], g['shape'], self.n_samples)
        xyz = canonical_samples(g['scale'], g['shape'], eta, omega)
        return deform_and_place(*xyz, g['scale'], g['tapering'],
                                g.get('bending_k'), g.get('bending_a'),
                                g['rotate'], g['trans'])

    def dual_boundary(self, outer, inner):
        layers = []
        for g in (outer, inner):
            for top in (False, True):
                e = g['top_epsilon'] if top else g['shape'][..., 0]
                layers.append(dict(g, shape=torch.stack((e, g['shape'][..., 1]), -1)))
        keys = ('scale', 'shape', 'tapering', 'rotate', 'trans')
        merged = {k: torch.cat([g[k] for g in layers], dim=1) for k in keys}
        # The matched Dual-SE head explicitly disables bending. Refuse a new
        # representation instead of silently sampling different geometry.
        if any('bending_k' in g and bool((g['bending_k'] != 0).any())
               for g in (outer, inner)):
            raise ValueError('This adapter requires the matched unbent Dual-SE')
        # Curvature is exactly zero by the checked contract. Skipping the
        # inverse-bend machinery preserves the field and avoids six inactive
        # axis inversions for every proposal pool.
        outer, inner = ({k: v for k, v in g.items() if k not in ('bending_k', 'bending_a')}
                        for g in (outer, inner))
        selected = None
        for refinement in range(self.max_refinements + 1):
            count = self.n_samples * 2**refinement
            eta, omega = self.angles(merged['scale'], merged['shape'], count)
            # Clip/choose without retaining a graph for rejected proposals.
            with torch.no_grad():
                xyz = canonical_samples(merged['scale'], merged['shape'], eta, omega,
                                        official_clamp=False)
                world = deform_and_place(*xyz, merged['scale'], merged['tapering'],
                                         None, None, merged['rotate'], merged['trans'])
                flat = world.flatten(1, 2)
                outer_d = radial_distance(flat, outer).squeeze(1).reshape(-1, 4, count)
                inner_d = radial_distance(flat, inner).squeeze(1).reshape(-1, 4, count)
                keep_half = torch.stack((eta[:, 0] < 0, eta[:, 1] >= 0,
                                         eta[:, 2] < 0, eta[:, 3] >= 0), 1)
                exposed = torch.cat((inner_d[:, :2] >= 0, outer_d[:, 2:] <= 0), 1)
                valid = keep_half & exposed
                accepted_outer = valid[:, :2].sum((1, 2))
                accepted_inner = valid[:, 2:].sum((1, 2))
                enough = (accepted_outer + accepted_inner >= self.n_samples).all()
                if not bool(enough):
                    continue
                # Same fixed permutation for a given proposal budget. Pooling
                # avoids assigning 500 points to EACH complete inner/outer
                # layer. It approximates the accepted proposal distribution,
                # not guaranteed exact area-uniform sampling after deformation.
                generator = torch.Generator(device='cpu').manual_seed(1729 + refinement)
                priority = torch.rand(4 * count, generator=generator, dtype=torch.float64)
                priority = priority.to(device=eta.device).expand(eta.shape[0], -1)
                selected = priority.masked_fill(~valid.flatten(1), float('inf')).argsort(1)
                selected = selected[:, :self.n_samples]
                # Preserve at least one sample of each nonempty boundary part.
                is_inner = selected >= 2 * count
                for want_inner in (False, True):
                    part_mask = valid.flatten(1).clone()
                    part_mask[:, :2*count] &= not want_inner
                    part_mask[:, 2*count:] &= want_inner
                    missing = part_mask.any(1) & ~(is_inner == want_inner).any(1)
                    first = part_mask.to(torch.int64).argmax(1)
                    slot = -1 if want_inner else -2
                    selected[:, slot] = torch.where(missing, first, selected[:, slot])
                    is_inner = selected >= 2 * count
            break
        if selected is None:
            raise RuntimeError('Insufficient exposed Dual-SE samples; no invalid fallback used')
        layer = selected // count
        eta_flat = eta.flatten(1)
        omega_flat = omega.flatten(1)
        eta = eta_flat.gather(1, selected).unsqueeze(-1)
        omega = omega_flat.gather(1, selected).unsqueeze(-1)
        g = {}
        for key, value in merged.items():
            gather = layer.reshape(*layer.shape, *([1] * (value.ndim - 2)))
            g[key] = value.gather(1, gather.expand(*layer.shape, *value.shape[2:]))
        xyz = canonical_samples(g['scale'], g['shape'], eta, omega, official_clamp=False)
        points = deform_and_place(*xyz, g['scale'], g['tapering'], None, None,
                                  g['rotate'], g['trans']).squeeze(2).unsqueeze(1)
        return points, (layer >= 2).unsqueeze(1), count, accepted_outer, accepted_inner

    def __call__(self, out):
        se, outer, inner = components(out)
        points = self.ordinary(se)
        dual, tags, count, no, ni = self.dual_boundary(outer, inner)
        return SurfaceSamples(points, dual, tags, count, no, ni)
