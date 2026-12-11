"""Vector-neuron layers (Deng et al., ICCV 2021) plus the scalar <-> vector links of the two-channel plan.

Vector features have shape (..., 3, C): the axis of length 3 is space, C counts vector channels.
A rotation R acts as x -> R x on that axis. Every layer here mixes channels only, so it commutes with R.
Scalar features have shape (..., C) and do not change under rotation.
"""
import torch
from torch import nn
import torch.nn.functional as F

EPS = 1e-6


class VNLinear(nn.Module):
    """Channel mixing without bias: a constant vector would point in a fixed world direction."""
    def __init__(self, c_in, c_out):
        super().__init__()
        self.map = nn.Linear(c_in, c_out, bias=False)

    def forward(self, x):
        return self.map(x)


class VNNorm(nn.Module):
    """Divides all vectors of one object by their root-mean-square length, then scales each channel.
    One factor per object, so a short vector stays short next to the others. VN's batch norm on lengths, and a
    LayerNorm of the lengths at each point, give each length its own factor: near-zero vectors come out of
    length one, pointing wherever float rounding put them, and float32 rotation errors reached 0.6 to 0.9."""
    def __init__(self, c):
        super().__init__()
        self.scale = nn.Parameter(torch.ones(c))

    def forward(self, x):
        rms = (x*x).sum(-2).flatten(1).mean(1).add(EPS).sqrt()
        return x/rms.view(-1, *[1]*(x.dim() - 1))*self.scale


class ScalarNorm(nn.Module):
    """GroupNorm over all points (and edges) of one object, as the current encoder normalizes; not per point."""
    def __init__(self, c, groups=8):
        super().__init__()
        self.norm = nn.GroupNorm(groups, c)

    def forward(self, s):
        shape = s.shape
        return self.norm(s.reshape(shape[0], -1, shape[-1]).transpose(1, 2)).transpose(1, 2).reshape(shape)


def vn_leaky_relu(q, k, slope=.2):
    """Keep q where it lies on the side of the learned direction k, otherwise remove its part along k."""
    dot = (q*k).sum(-2, keepdim=True)
    clipped = q - (dot < 0)*dot/((k*k).sum(-2, keepdim=True) + EPS)*k
    return slope*q + (1 - slope)*clipped


class VNLinearAct(nn.Module):
    """VNLinearLeakyReLU of the official code: features and directions are both linear in the input."""
    def __init__(self, c_in, c_out, share_direction=False, slope=.2):
        super().__init__()
        self.feature = VNLinear(c_in, c_out)
        self.direction = VNLinear(c_in, 1 if share_direction else c_out)
        self.norm = VNNorm(c_out)
        self.slope = slope

    def forward(self, x):
        return vn_leaky_relu(self.norm(self.feature(x)), self.direction(x), self.slope)


class VNDot(nn.Module):
    """Vector -> scalar: inner products of two learned channel mixes, one scalar per output channel."""
    def __init__(self, c_in, c_out):
        super().__init__()
        self.left = VNLinear(c_in, c_out)
        self.right = VNLinear(c_in, c_out)

    def forward(self, x):
        return (self.left(x)*self.right(x)).sum(-2)


class VNGate(nn.Module):
    """Scalar -> vector: each vector channel is scaled by a factor computed from the scalars."""
    def __init__(self, c_scalar, c_vector):
        super().__init__()
        self.gate = nn.Linear(c_scalar, c_vector)

    def forward(self, v, s):
        return v*torch.sigmoid(self.gate(s)).unsqueeze(-2)


class ScalarMLP(nn.Module):
    """Ordinary layer on scalars, with the GroupNorm and Swish the current encoder uses."""
    def __init__(self, c_in, c_out):
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(c_in, c_out), ScalarNorm(c_out), nn.SiLU())

    def forward(self, s):
        return self.layers(s)
