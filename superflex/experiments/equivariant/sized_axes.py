"""Ordinary blocks take their half-sizes from their own points along their own axes, and the loss sees how the
points' assignment sets those sizes (2026-11-23, second version: the first one held the spread constant).

Why. tensor_frames.py reads a block's axes from a learned second-order tensor; which eigenvector becomes local x, y or
z follows the order of the eigenvalues. When two eigenvalues cross (another point draw, or a training step), the axes
swap names, while the ordinary size head sees only the block's invariant query and keeps its three numbers in the old
order: the box changes shape (a table top 0.46 x 0.28 x 0.02 turning into a wall; seen on the local bench 2026-11-22).
Frame probe (SO3_Vega64_SizeAxes_20261123/baseline): in the 64-object tensor arm at sparsity 0.78 (FT64, 2026-11-16),
28.4% of the furniture block pairs whose axes only swapped names changed box shape by more than 0.3, against 0.8% of
the pairs whose axes stayed.

What. The half-size of an ordinary block along its own axis k (k = x, y, z of the frame the heads use):
  s_k = clamp(1.4 * spread_k * 3 * sigmoid(g_k - ln 2), 1e-3, 1)
- spread_k: the standard deviation of the block's points along axis k, weighted by the block's share of each point
  (the weights tensor_frames uses: this decoder layer's assignment before the existence gate). The gradient flows
  through the weights into the assignment; the frame is a constant here (as in tensor_frames.py).
  Why the gradient (SO3_Vega64_SizeAxes_20261123/diagnosis): with the spread held constant, the first version
  collapsed to one block per object in the first 15 epochs of a local early check (16 objects, the real schedule),
  while the control did not. Taking points made a block wider and losing them narrower, and the loss could not see
  it, so one block took everything. With the gradient the same check kept 3.4-3.8 blocks (control 3.4).
- 1.4: half-size over spread for the surface points of a box or a cylinder (1.34 to 1.73). The 11-17 tensor model's
  learned half-sizes sit at 1.0-1.09 times 1.4 x spread at the median, and 8% of the simple objects' above 2, so the
  factor 3 sigmoid(g - ln 2) starts at 1 and can reach 3.
- g_k: one small network, the same for the three axes, whose input is the block's invariant query and the axis's own
  width (log spread_k, and log spread_k minus its mean over the three axes). It never sees which axis it is. So the
  three sizes commute with renaming the axes: when the axes swap names, the sizes swap with them and the box stays.
Start. The network's last layer is zero, so every factor starts at 1: s_k = 1.4 spread_k.
Unchanged: the axes (tensor_frames.py), centres, shape exponents, tapering, existence, the assignment, and the Dual-SE
candidate of the last slot with its own size head. The ordinary size head still runs and goes unused, as SlotFrames'
two rotation vectors do in tensor_frames.py (the trainer's DDP finds unused parameters). The new layers are built from
a forked random stream, so every other tensor and the random state after construction are the tensor arm's. The sizes
are invariant under turning the input, so the network stays equivariant.
"""
import math
import torch
from torch import nn
from .tensor_frames import TensorAxesDualSE

SPREAD_TO_SIZE = 1.4
FACTOR_MAX = 3.
HIDDEN = 64
SIZE_MIN, SIZE_MAX = 1e-3, 1.


def axis_spreads(points, weight, frame):
    """points (B, N, 3), weight (B, N, P), frame (B, P, 3, 3) columns = axes -> (B, P, 3) standard deviations of each
    block's points along each of its axes. Differentiable in the weights."""
    w = weight/weight.sum(1, keepdim=True).clamp_min(1e-8)
    mean = torch.einsum('bnp,bnd->bpd', w, points)
    local = torch.einsum('bnpd,bpde->bnpe', points[:, :, None] - mean[:, None], frame)
    return torch.einsum('bnp,bnpe->bpe', w, local.pow(2)).clamp_min(1e-8).sqrt()


class AxisSizeFactor(nn.Module):
    """g_k from the block's query and the width along axis k only; the same weights for the three axes."""

    def __init__(self, emb_dims, hidden=HIDDEN):
        super().__init__()
        self.query = nn.Linear(emb_dims, hidden)
        self.width = nn.Linear(2, hidden, bias=False)
        self.out = nn.Linear(hidden, 1)
        with torch.no_grad():
            self.out.weight.zero_()
            self.out.bias.zero_()

    def forward(self, h, spread):
        log = spread.log()
        width = torch.stack([log, log - log.mean(-1, keepdim=True)], -1)               # (B, P, 3, 2)
        hidden = torch.relu(self.query(h)[:, :, None] + self.width(width))              # (B, P, 3, hidden)
        return self.out(hidden).squeeze(-1)                                             # (B, P, 3)


def axis_sizes(spread, g):
    factor = FACTOR_MAX*torch.sigmoid(g - math.log(FACTOR_MAX - 1.))
    return (SPREAD_TO_SIZE*spread*factor).clamp(SIZE_MIN, SIZE_MAX)


class _QueuedSizes:
    """Takes the place of the heads' scale_activation. The head calls it twice per decoder layer, ordinary slots first
    and the Dual-SE candidate second: the first call returns the sizes bound to the axes, the second the head's own."""

    def __init__(self, store):
        self.store = store

    def __call__(self, x):
        sizes = self.store['sizes'].pop(0)
        return torch.sigmoid(x) if sizes is None else sizes.to(x.dtype)


class SizedTensorAxesDualSE(TensorAxesDualSE):
    """TensorAxesDualSE whose ordinary blocks take their half-sizes from their own points along their own axes."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        with torch.random.fork_rng(devices=[]):
            self.size_factor = AxisSizeFactor(self.emb_dims)
        self.heads.scale_activation = _QueuedSizes(self._store)
        self.heads.register_forward_hook(self._check_sizes_used)

    def _frames_for_heads(self, heads, args):
        # The weights tensor_frames uses for this layer (the parent pops them); here with their gradient.
        weight = self._layer_logits[0].softmax(-1)
        super()._frames_for_heads(heads, args)
        h = args[0]
        frame = self._store['rotations'][0]                                            # ordinary frames, all slots
        spread = axis_spreads(self._points.to(h.dtype), weight.to(h.dtype), frame.to(h.dtype).detach())
        self._store['sizes'] = [axis_sizes(spread, self.size_factor(h, spread)), None]

    def _check_sizes_used(self, heads, args, out):
        if self._store['sizes']:
            raise RuntimeError('The head did not use both size calls')
