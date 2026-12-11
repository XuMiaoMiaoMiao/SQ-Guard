"""Primitive frames with the in-plane direction gated between the learned tensor and the fourth moment (2026-12-03).

Why. tensor_frames (FR1000's rule) takes the main axis z from a learned second-order tensor T and then ALWAYS takes the
in-plane direction from the block's points in closed form: the fourth harmonic M4 = sum w (u + iv)^4 gives an edge or a
diagonal, the 8th-moment bounding rectangle picks the edge, and x is held constant for the gradient. Two defects:
- M4 vanishes for a filled rectangle of aspect sqrt(3) (about 1.97 when only the edges carry points), so for sections of
  aspect about 1.6-2.3, which sofa seats, backs and bench planks have, the angle is set by noise. Measured on FR1000's
  sofas (FrameReadoutScratch_MeluXina_20261202/diagnosis): 67-74% of such primitives are tilted, against 31-41% elsewhere.
- the in-plane direction has no learnable parameter and no gradient at all: T only steers z.
For any section that is clearly elongated, the second-moment direction is well defined and has none of these zeros; the
fourth moment is needed only where the second moment cannot tell the axes apart, a section close to a square or a
circle (where it picks the edges of a square). Without retraining, using the second moment except near square sections
raised FR1000's sofa IoU by 2.35 points and its 13-class IoU by 0.65 (fit_test, network output, 2026-12-03).

What. The same T, z and in-plane candidate x0 (the in-plane eigenvector of T with the larger eigenvalue) as
tensor_frames. With the in-plane eigenvalues l1 >= l2 of T, the anisotropy g = (l1 - l2)/(|l1| + |l2|) is 0 for a
square or round section and grows with elongation (filled rectangle of side ratio r: (r^2 - 1)/(r^2 + 1)). The
denominator is at least SafeEigh's resolution of an eigenvalue gap, max(GAP * sum|lambda|, GAP_FLOOR) (1% of the
tensor's size, at least 1e-4): where T's two in-plane eigenvalues are too small to be told apart, x0 is not defined by
T (SafeEigh caps its gradient there too), g goes to 0 and the fourth moment takes over. This also bounds the gradient
when a tensor shrinks toward zero. On FR1000's trained tensors the bound changes the gate weight by more than 0.1 for
0.04% of the primitives (checks/floor_frequency.json). The weight of the fourth-moment direction is a smooth gate
    alpha = sigmoid((TAU - g)/WIDTH),   TAU = 0.2 (side ratio about 1.22), WIDTH = 0.05,
so alpha > 0.88 below g = 0.1 (r < 1.1) and alpha < 0.12 above g = 0.3 (r > 1.36), well before M4's zero at g = 0.5.
The fourth-moment direction x4 (closed form, no gradient) is first brought within 45 degrees of x0 (an edge direction of
a square is defined only up to 90 degrees), then
    x = normalise((1 - alpha) x0 + alpha x4, in the plane normal to z),
so x is continuous in T, follows T (with gradient to the tensor head and the encoder's vector features) wherever the
section is elongated, and becomes the fourth-moment edge only where T cannot fix the direction.
Localisation of x4 (pre-upload revision 2026-12-05): raw soft-assignment weights with 4th/8th powers let tiny distant
tail weights (e.g. w ~ 1e-3 at 3-10x radius from another part) swamp a small near-square primitive's own points. Inside
the no-grad x4 block, weights are smoothly localised to the primitive's own in-plane spread by 2 iterations of Gaussian
reweighting wm ~ w * exp(-r^2 / (2 * M4_SIGMA^2 * sig2)) (M4_SIGMA = 1.5, re-centred on wm), and edge vs diagonal is
chosen by 4th powers sum wm u'^4 * sum wm s'^4 (strictly smaller on edges than diagonals for every rectangle/square).
Signs (third moment, no gradient), y = z x x, the learned residual rotation and everything downstream are tensor_frames'
and FR1000's.
This follows the weighted-frame idea of Dym, Lawrence and Siegel (ICML 2024): a frame cannot be continuous everywhere,
so blend smoothly between candidates near the symmetric configurations instead of switching.
No parameters: a network built with it has exactly FR1000's weights and random stream.
Turning the input turns every output with it (all quantities above are equivariant or invariant; checked in float64).
"""
import torch

from .tensor_frames import SafeEigh, GAP, GAP_FLOOR

TAU = 0.2
WIDTH = 0.05
M4_SIGMA = 1.5


def gated_tensor_frames(points, vectors, weight, coef):
    """points (B, N, 3), vectors (B, N, 3, C), weight (B, N, P) (constant), coef (B, P, C+1) -> (B, P, 3, 3)."""
    C = vectors.shape[-1]
    w = weight/weight.sum(1, keepdim=True).clamp_min(1e-8)
    mean = torch.einsum('bnp,bnd->bpd', w, points)
    centred = points[:, :, None] - mean[:, None]                                       # (B, N, P, 3)
    cov = torch.einsum('bnp,bnpd,bnpe->bpde', w, centred, centred)
    trace = cov.diagonal(dim1=-2, dim2=-1).sum(-1).clamp_min(1e-8)                       # (B, P)
    wa = w[..., None]*coef[:, None, :, :C]                                             # (B, N, P, C)
    outer = vectors[:, :, :, None]*vectors[:, :, None, :]                              # (B, N, 3, 3, C)
    T = torch.einsum('bnpc,bndec->bpde', wa, outer) + coef[..., C, None, None]*cov/trace[..., None, None]
    T = T.double() + 1e-9*torch.eye(3, device=T.device, dtype=torch.float64)
    lam, E = SafeEigh.apply(T, GAP)
    low = ((lam[..., 1] - lam[..., 0]) > (lam[..., 2] - lam[..., 1]))[..., None]
    dtype = points.dtype
    z = torch.where(low, E[..., 0], E[..., 2]).to(dtype)
    x0 = torch.where(low, E[..., 2], E[..., 1]).to(dtype)
    y0 = torch.linalg.cross(z, x0, dim=-1)
    # In-plane eigenvalues: l1 belongs to x0 (the larger of the two), l2 to y0.
    l1 = torch.where(low[..., 0], lam[..., 2], lam[..., 1])
    l2 = torch.where(low[..., 0], lam[..., 1], lam[..., 0])
    resolution = (GAP*lam.abs().sum(-1)).clamp_min(GAP_FLOOR)                         # SafeEigh's smallest resolvable gap
    g = ((l1 - l2)/torch.maximum(l1.abs() + l2.abs(), resolution)).to(dtype)
    alpha = torch.sigmoid((TAU - g)/WIDTH)                                             # (B, P)
    with torch.no_grad():
        # Fourth-moment edge direction, localised to the primitive's own in-plane spread (2-step Gaussian reweighting)
        # with 4th-power edge-vs-diagonal selection so distant soft-assignment tails cannot dominate small sections.
        u, s = torch.einsum('bnpd,bpd->bnp', centred, x0), torch.einsum('bnpd,bpd->bnp', centred, y0)
        wm = w
        u_c, s_c = u, s
        for _ in range(2):
            r2 = u_c**2 + s_c**2
            sig2 = torch.einsum('bnp,bnp->bp', wm, r2).clamp_min(1e-12)
            w_loc = w*torch.exp(-r2/(2*(M4_SIGMA**2)*sig2[:, None, :]))
            s_loc = w_loc.sum(1, keepdim=True)
            wm = torch.where(s_loc > 1e-12, w_loc/s_loc.clamp_min(1e-12), w)
            u_c = u - torch.einsum('bnp,bnp->bp', wm, u)[:, None, :]
            s_c = s - torch.einsum('bnp,bnp->bp', wm, s)[:, None, :]
        re = torch.einsum('bnp,bnp->bp', wm, u_c**4 - 6*u_c**2*s_c**2 + s_c**4)
        im = torch.einsum('bnp,bnp->bp', wm, 4*(u_c**3*s_c - u_c*s_c**3))
        theta = torch.atan2(im, re)/4
        cost = []
        for angle in (theta, theta + torch.pi/4):
            c, sn = angle.cos()[:, None], angle.sin()[:, None]
            cost.append(torch.einsum('bnp,bnp->bp', wm, (u_c*c + s_c*sn)**4)*torch.einsum('bnp,bnp->bp', wm, (s_c*c - u_c*sn)**4))
        theta = torch.where(cost[0] <= cost[1], theta, theta + torch.pi/4)
        # An edge direction is defined up to 90 degrees: take the one within 45 degrees of x0.
        theta = torch.remainder(theta + torch.pi/4, torch.pi/2) - torch.pi/4
        x4 = x0*theta.cos()[..., None] + y0*theta.sin()[..., None]
    x = (1 - alpha)[..., None]*x0 + alpha[..., None]*x4
    x = x - (x*z).sum(-1, keepdim=True)*z
    x = x/x.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    with torch.no_grad():
        third = lambda axis: torch.einsum('bnp,bnp->bp', w, torch.einsum('bnpd,bpd->bnp', centred, axis)**3)
        sx = torch.where(third(x) >= 0, 1., -1.).to(dtype)
        sz = torch.where(third(z) >= 0, 1., -1.).to(dtype)
    x = x*sx[..., None]
    z = z*sz[..., None]
    return torch.stack([x, torch.linalg.cross(z, x, dim=-1), z], -1)
