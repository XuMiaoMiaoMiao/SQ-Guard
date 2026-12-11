"""Ordinary blocks read their axes from a learned second-order tensor (2026-11-15).

Why. AnchorRoutedDualSE builds a block's frame from two learned vectors (Gram-Schmidt, the first one as local x).
An equivariant function cannot break its input's symmetry: on a box centred on its centroid every vector feature is
zero, and on a cylinder only the axis survives, as a line. Second-order quantities (symmetric 3x3 matrices) are
left unchanged by those symmetries and carry the axes; a square cross-section needs the fourth order in its plane.
A synthetic test (outputs/SO3_Essence_20261115/checks/stabilizer_demo.py) gave the right frame for 3-27% of boxes,
square prisms and cylinders from two vectors, 0-91% from the fixed covariance (0% once the sampling is uneven), and
98-100% of boxes and cylinders from a learned second-order tensor.

What. For every ordinary block, and for the last slot's ordinary (SE) candidate, with w the block's share of each
point (the assignment before the existence gate, as a constant for the gradient):
  T = sum_n w_n sum_c a_c v_nc v_nc^T  +  b cov(points)/trace(cov)
v_nc are the encoder's vector channels, a (42 numbers) and b come from the block's invariant query through one linear
layer (tensor_head). Local z is the eigenvector of T whose eigenvalue stands apart from the other two, local x the
larger of the other two. In that plane the angle comes from the points in closed form, as in principal.py: the fourth
harmonic gives an edge or a diagonal, the 8th-moment bounding rectangle picks the edge, x keeps the larger spread
(no gradient through this angle). x and z point to the heavier side of the block's points (positive third moment),
y = z x x. Then a learned residual rotation from the query (residual_rotation, a quaternion starting at identity), as
the original network's rotation head; it carries any learned in-plane correction.
Start: a about 0 (weights 0.01 of the default initialisation, bias 0), b = 1 (T is the covariance), residual =
identity; so the starting axes are principal.py's, and T and the residual are trainable.
Fixed 2026-11-15 after an independent review: the first version applied the harmonic angle without the edge/diagonal
choice and put x on the diagonal of most rectangular and square sections (45 degrees off on 4 of 5 test boxes).
The eigendecomposition's backward caps 1/(lambda_j - lambda_i) at a gap of 1% of the trace (SafeEigh): without the
cap the gradient is unbounded where two eigenvalues tie and a local run turned NaN after 800 steps.

The two new layers are built from a forked random stream, so every other tensor and the random state after
construction are the control's. The Dual-SE candidate keeps its own frame (cavity along 'up'); translations, sizes,
the assignment and every other head are unchanged. The two rotation vectors of SlotFrames are still computed and go
unused. Turning the input turns every output with it (float64 check: 1e-14).
"""
import torch
from torch import nn
from .routing import AnchorRoutedDualSE

GAP = 0.01
# Absolute floor of the eigenvalue gap in the backward (2026-11-16, after review): with only the relative floor a block
# whose tensor shrinks toward zero could still get an unbounded gradient. Forward unchanged.
GAP_FLOOR = 1e-4


class SafeEigh(torch.autograd.Function):
    """torch.linalg.eigh with the backward's 1/(lambda_j - lambda_i) capped where two eigenvalues nearly tie: the gap is
    taken as at least max(rel x sum|lambda|, GAP_FLOOR)."""
    @staticmethod
    def forward(ctx, A, rel):
        lam, V = torch.linalg.eigh(A)
        ctx.save_for_backward(lam, V)
        ctx.rel = rel
        return lam, V

    @staticmethod
    def backward(ctx, glam, gV):
        lam, V = ctx.saved_tensors
        gap = lam[..., None, :] - lam[..., :, None]
        floor = (ctx.rel*lam.abs().sum(-1)[..., None, None]).clamp_min(GAP_FLOOR)
        safe = torch.where(gap.abs() < floor, torch.where(gap >= 0, floor, -floor), gap)
        F = 1/safe
        F = F - torch.diag_embed(F.diagonal(dim1=-2, dim2=-1))
        G = torch.diag_embed(glam) + F*(V.transpose(-1, -2) @ gV)
        gA = V @ G @ V.transpose(-1, -2)
        return (gA + gA.transpose(-1, -2))/2, None


def quaternion_matrix(q):
    """(..., 4) quaternions (w, x, y, z), any length -> (..., 3, 3) rotations."""
    q = q/q.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    w, x, y, z = q.unbind(-1)
    return torch.stack([1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w), 2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w),
                        2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)], -1).view(*q.shape[:-1], 3, 3)


def tensor_frames(points, vectors, weight, coef):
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
    with torch.no_grad():
        # In-plane angle, closed form from the block's points (principal.py's rule): the fourth harmonic
        # M4 = sum w (u + iv)^4 is real in a frame along the edges of a rectangle or a square, so arg(M4)/4 is an edge or
        # a diagonal; of the two candidates (45 degrees apart) the edge is the one with the smaller bounding rectangle
        # (product of the two 8th-moment extents). No gradient: atan2 has an unbounded derivative where M4 vanishes
        # (round sections); in-plane corrections are left to the learned residual rotation.
        u, s = torch.einsum('bnpd,bpd->bnp', centred, x0), torch.einsum('bnpd,bpd->bnp', centred, y0)
        re = torch.einsum('bnp,bnp->bp', w, u**4 - 6*u**2*s**2 + s**4)
        im = torch.einsum('bnp,bnp->bp', w, 4*(u**3*s - u*s**3))
        theta = torch.atan2(im, re)/4
        cost = []
        for angle in (theta, theta + torch.pi/4):
            c, sn = angle.cos()[:, None], angle.sin()[:, None]
            cost.append(torch.einsum('bnp,bnp->bp', w, (u*c + s*sn)**8)*torch.einsum('bnp,bnp->bp', w, (s*c - u*sn)**8))
        theta = torch.where(cost[0] <= cost[1], theta, theta + torch.pi/4)
        c, sn = theta.cos()[:, None], theta.sin()[:, None]
        # x keeps the larger in-plane spread.
        swap = (torch.einsum('bnp,bnp->bp', w, (s*c - u*sn)**2) > torch.einsum('bnp,bnp->bp', w, (u*c + s*sn)**2))
        theta = torch.where(swap, theta + torch.pi/2, theta)
    x = x0*theta.cos()[..., None] + y0*theta.sin()[..., None]
    third = lambda axis: torch.einsum('bnp,bnp->bp', w, torch.einsum('bnpd,bpd->bnp', centred, axis)**3)
    x = x*torch.where(third(x) >= 0, 1., -1.)[..., None]
    z = z*torch.where(third(z) >= 0, 1., -1.)[..., None]
    # Backward fix (2026-11-25, review): x above is x0 turned by the angle theta, which is computed without gradient
    # FROM x0. Turning x0 within its plane turns theta back, so the forward does not depend on x0's in-plane direction,
    # but the backward said it does (209-365% error against finite differences on a box). x is rebuilt from its own value
    # as a constant, projected onto the plane normal to z: same forward (to rounding), gradient only through z.
    held = x.detach()
    x = held - (held*z).sum(-1, keepdim=True)*z
    x = x/x.norm(dim=-1, keepdim=True)
    return torch.stack([x, torch.linalg.cross(z, x, dim=-1), z], -1)


class TensorAxesDualSE(AnchorRoutedDualSE):
    """AnchorRoutedDualSE whose ordinary blocks are oriented by tensor_frames and a residual rotation."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        channels = self.frames.point_vectors.map.in_features
        with torch.random.fork_rng(devices=[]):
            self.tensor_head = nn.Linear(self.emb_dims, channels + 1)
            self.residual_rotation = nn.Linear(self.emb_dims, 4)
        with torch.no_grad():
            self.tensor_head.weight.mul_(.01)
            self.tensor_head.bias.zero_()
            self.tensor_head.bias[channels] = 1.
            self.residual_rotation.weight.zero_()
            self.residual_rotation.bias.copy_(torch.tensor((1., 0., 0., 0.)))

    def _decode(self, memory):
        outputs, assignments = super()._decode(memory)
        # The heads run once per decoder layer, in order; each call takes its own layer's assignment.
        self._layer_logits = list(assignments)
        return outputs, assignments

    def _frames_for_heads(self, heads, args):
        super()._frames_for_heads(heads, args)
        se, dual = self._store['rotations']
        h = args[0]
        weight = self._layer_logits.pop(0).softmax(-1).detach().to(h.dtype)
        vectors = self.point_encoder.last['vector'].to(h.dtype)
        frame = tensor_frames(self._points.to(h.dtype), vectors, weight, self.tensor_head(h))
        frame = (frame @ quaternion_matrix(self.residual_rotation(h))).to(se.dtype)
        self._store['rotations'] = [frame, torch.cat([frame[:, :-1], dual[:, -1:]], 1)]
