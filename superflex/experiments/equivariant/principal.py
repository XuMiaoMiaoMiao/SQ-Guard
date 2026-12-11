"""Ordinary blocks take their axes from the points they own (2026-11-11).

Why. AnchorRoutedDualSE builds a block's frame from two learned vectors (Gram-Schmidt, the first one as local x).
Two things go wrong with that on simple parts (outputs/ConciseDual_20261110/ANALYSIS_zh.md):
- a superellipsoid is round only about its local z, but the one direction an equivariant network gets for free on an
  axisymmetric part, its axis, lands on x or y: in the formal 300-epoch run 9 of 10 validation cans are square prisms;
- a box centred on its centroid has three 180-degree symmetries, so every equivariant vector feature vanishes on it;
  its axes are second-order information. The formal run's big blocks are tilted against the object's axes by a
  median 8 to 34 degrees, where the non-equivariant network stays within 6.

What. The rotation of every ordinary block, and of the last slot's ordinary (SE) candidate, is computed from the
block's own points instead: the points weighted by the block's share of them (the assignment before the existence
gate, as a constant for the gradient).
- The covariance gives three principal axes. The one whose variance differs most from the other two becomes local z
  (the axis of a cylinder or a disc, the long or the thin axis of a box).
- In the plane of the other two the covariance cannot tell edges from diagonals when the section is square. The
  fourth harmonic of the in-plane coordinates, M4 = sum w (u + iv)^4, is real in a frame that runs along the edges of
  a rectangle or a square, so arg(M4)/4 is an edge or a diagonal; of the two (45 degrees apart) the edge is the one
  with the smaller bounding rectangle (product of the two 8th-moment extents). Local x gets the larger spread.
- z and x point to the heavier side (positive third moment), y completes a right-handed frame.
Everything is a closed-form function of the weighted points, so turning the input turns the frames with it; no 'up'
input is used. The Dual-SE candidate of the last slot keeps its own frame (cavity along 'up'), translations, sizes
and every other head are unchanged ('negative_trans', a legacy output derived from the last slot's rotation, changes
with it; this recipe's loss and evaluation do not read it). The two rotation vectors of SlotFrames are still computed
and go unused, so the class has exactly AnchorRoutedDualSE's parameters, names and initial values, and it draws no
random numbers.

Limits: a part with three equal variances has no axis that stands apart, and a block whose points are scattered over
the object gets the axes of that scatter.
"""
import torch
from .routing import AnchorRoutedDualSE

EPS = 1e-6


def principal_frames(points, weight):
    """(B, N, 3) points and (B, N, P) point weights -> (B, P, 3, 3) rotations; columns are local x, y, z.
    Computed in float64 without gradient."""
    with torch.no_grad():
        p, w = points.double(), weight.double()
        mass = w.sum(1).clamp_min(EPS)                                              # (B, P)
        mean = torch.einsum('bnp,bnd->bpd', w, p)/mass[..., None]
        centred = p[:, :, None] - mean[:, None]                                     # (B, N, P, 3)
        cov = torch.einsum('bnp,bnpd,bnpe->bpde', w, centred, centred)/mass[..., None, None]
        cov = cov + EPS*torch.eye(3, dtype=cov.dtype, device=cov.device)
        values, vectors = torch.linalg.eigh(cov)                                    # ascending
        low = (values[..., 1] - values[..., 0]) > (values[..., 2] - values[..., 1])  # the smallest stands apart
        order = torch.where(low[..., None], values.new_tensor((2, 1, 0)).long(), values.new_tensor((1, 0, 2)).long())
        vectors = vectors.gather(-1, order[..., None, :].expand_as(vectors))        # columns x, y, z
        u = torch.einsum('bnpd,bpd->bnp', centred, vectors[..., 0])
        v = torch.einsum('bnpd,bpd->bnp', centred, vectors[..., 1])
        real = torch.einsum('bnp,bnp->bp', w, u**4 - 6*u**2*v**2 + v**4)
        imag = torch.einsum('bnp,bnp->bp', w, 4*(u**3*v - u*v**3))
        theta = torch.atan2(imag, real)/4
        cost = []
        for angle in (theta, theta + torch.pi/4):
            c, s = angle.cos()[:, None], angle.sin()[:, None]
            cost.append(torch.einsum('bnp,bnp->bp', w, (u*c + v*s)**8)*torch.einsum('bnp,bnp->bp', w, (v*c - u*s)**8))
        theta = torch.where(cost[0] <= cost[1], theta, theta + torch.pi/4)
        c, s = theta.cos()[..., None], theta.sin()[..., None]
        x, y = vectors[..., 0]*c + vectors[..., 1]*s, vectors[..., 1]*c - vectors[..., 0]*s
        z = vectors[..., 2]
        along = lambda axis: torch.einsum('bnpd,bpd->bnp', centred, axis)
        swap = (torch.einsum('bnp,bnp->bp', w, along(y)**2) > torch.einsum('bnp,bnp->bp', w, along(x)**2))[..., None]
        x = torch.where(swap, y, x)                                                 # x keeps the larger spread
        heavier = lambda axis: torch.where(torch.einsum('bnp,bnp->bp', w, along(axis)**3) >= 0, 1., -1.)[..., None]
        x, z = x*heavier(x), z*heavier(z)
        return torch.stack([x, torch.linalg.cross(z, x, dim=-1), z], -1)


class PrincipalAxesDualSE(AnchorRoutedDualSE):
    """AnchorRoutedDualSE whose ordinary blocks are oriented by principal_frames. No new parameters, no random numbers."""

    def _decode(self, memory):
        outputs, assignments = super()._decode(memory)
        # The heads run once per decoder layer, in order; each call takes its own layer's assignment.
        self._layer_logits = list(assignments)
        return outputs, assignments

    def _frames_for_heads(self, heads, args):
        super()._frames_for_heads(heads, args)
        se, dual = self._store['rotations']
        frame = principal_frames(self._points, self._layer_logits.pop(0).softmax(-1)).to(se.dtype)
        self._store['rotations'] = [frame, torch.cat([frame[:, :-1], dual[:, -1:]], 1)]
