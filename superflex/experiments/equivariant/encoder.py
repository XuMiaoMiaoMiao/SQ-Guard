"""SO(3)-equivariant point encoder: VN-DGCNN edge convolutions with a scalar channel next to the vector one.

Replaces StackedPVConv, whose voxel grids are cut along the world axes and which reads raw x, y, z as features.
Input (B, N, 3) points. Output per point: scalars (B, N, Cs) that do not change under rotation and vectors
(B, N, 3, Cv) that rotate with the input. Points are centred on their mean, so a shift of the input changes nothing.
kNN uses only distances, so the graph is the same in every pose; point order matters only on exact ties.
"""
import torch
from torch import nn
from .vn_layers import VNLinear, VNNorm, VNLinearAct, VNDot, VNGate, ScalarMLP, ScalarNorm, vn_leaky_relu


def neighbours(x, k, pooling='mean'):
    """(B, N, D) -> index (B, N, k) of the k nearest points, the point itself included, and pooling weights (B, N, k).
    Distances are taken in float64: in float32, near-ties at the k-th neighbour are settled by rounding, which
    differs between poses, so a rotation swapped neighbours of about 0.02% of the points.
    pooling='mean' weighs the k neighbours equally, as VN-DGCNN does. pooling='smooth' lets the weight fall linearly
    in squared distance to zero at the (k+1)-th neighbour, so a near-tie moves weight continuously instead of
    swapping a neighbour. Squared, because the square root multiplies the rounding of near-zero distances (cdist
    gave float64 rotation errors of 5e-7 instead of 1e-13). One object at a time keeps the float64 matrices small."""
    dtype = x.dtype
    distance, index = [], []
    for item in x.double():
        square = (item*item).sum(-1)
        d, i = (square[:, None] + square[None] - 2*item @ item.T).clamp_min(0).topk(k + 1, dim=-1, largest=False)
        distance.append(d)
        index.append(i)
    distance, index = torch.stack(distance), torch.stack(index)
    if pooling == 'smooth':
        weight = distance[..., -1:] - distance[..., :-1]
        weight = weight/weight.sum(-1, keepdim=True).clamp_min(1e-12)
    else:
        weight = torch.full_like(distance[..., :-1], 1/k)
    return index[..., :-1], weight.to(dtype)


def pool(edges, weight):
    """Weighted sum over the k edges: (B, N, k, ...) -> (B, N, ...)."""
    return (edges*weight.view(*weight.shape, *[1]*(edges.dim() - 3))).sum(2)


def gather(x, index):
    """x (B, N, ...) with index (B, N, k) -> (B, N, k, ...)."""
    return x[torch.arange(x.shape[0], device=x.device)[:, None, None], index]


class _Node(nn.Module):
    """Point update after pooling the edges: the global mean adds context, then scalars and vectors exchange
    information (vector -> scalar by inner products, scalar -> vector by a gate)."""
    def __init__(self, cs, cv, c_dot):
        super().__init__()
        self.node_vector = VNLinearAct(2*cv, cv)
        self.node_dot = VNDot(cv, c_dot)
        self.node_scalar = ScalarMLP(2*cs + c_dot, cs)
        self.gate = VNGate(cs, cv)

    def node(self, s, v):
        v = self.node_vector(torch.cat([v, v.mean(1, keepdim=True).expand_as(v)], -1))
        s = self.node_scalar(torch.cat([s, s.mean(1, keepdim=True).expand_as(s), self.node_dot(v)], -1))
        return s, self.gate(v, s)


class PositionBlock(_Node):
    """First edge convolution on centred positions with VN-DGCNN's edge vectors [p_j - p_i, p_i, p_j x p_i].
    The cross product flips under a mirror, so the network can tell left from right."""
    def __init__(self, cs, cv, c_dot):
        super().__init__(cs, cv, c_dot)
        self.edge_vector = VNLinearAct(3, cv)
        self.edge_dot = VNDot(cv, c_dot)
        self.edge_scalar = ScalarMLP(3 + c_dot, cs)

    def forward(self, p, index, weight):
        neighbour, centre = gather(p, index), p.unsqueeze(2).expand(-1, -1, index.shape[-1], -1)
        relative = neighbour - centre
        ev = self.edge_vector(torch.stack([relative, centre, torch.linalg.cross(neighbour, centre, dim=-1)], -1))
        lengths = torch.stack([v.norm(dim=-1) for v in (centre, neighbour, relative)], -1)
        es = self.edge_scalar(torch.cat([lengths, self.edge_dot(ev)], -1))
        return self.node(pool(es, weight), pool(ev, weight))


class EdgeBlock(_Node):
    """Later edge convolutions. A linear map of [x_j - x_i, x_i] equals A x_j + B x_i, so both maps run once
    per point and only their outputs are gathered onto the k edges."""
    def __init__(self, cs_in, cv_in, cs, cv, c_dot):
        super().__init__(cs, cv, c_dot)
        self.vector_neighbour, self.vector_centre = VNLinear(cv_in, cv), VNLinear(cv_in, cv)
        self.direction_neighbour, self.direction_centre = VNLinear(cv_in, cv), VNLinear(cv_in, cv)
        self.edge_norm = VNNorm(cv)
        self.edge_dot = VNDot(cv, c_dot)
        self.scalar_neighbour, self.scalar_centre = nn.Linear(cs_in, cs), nn.Linear(cs_in, cs, bias=False)
        self.scalar_dot = nn.Linear(c_dot, cs, bias=False)
        self.scalar_act = nn.Sequential(ScalarNorm(cs), nn.SiLU())

    def forward(self, s, v, index, weight):
        q = gather(self.vector_neighbour(v), index) + self.vector_centre(v).unsqueeze(2)
        d = gather(self.direction_neighbour(v), index) + self.direction_centre(v).unsqueeze(2)
        ev = vn_leaky_relu(self.edge_norm(q), d)
        es = gather(self.scalar_neighbour(s), index) + self.scalar_centre(s).unsqueeze(2) + self.scalar_dot(self.edge_dot(ev))
        return self.node(pool(self.scalar_act(es), weight), pool(ev, weight))


class EquivariantEncoder(nn.Module):
    """Three edge convolutions, like the three PVConv layers, then a fusion of all three as in DGCNN.
    Vector channels follow the VN paper's rule of a third of the scalar width (64, 64, 128 -> 21, 21, 42).
    graph='dynamic' recomputes kNN on the vector features after the first layer, as VN-DGCNN does;
    graph='static' keeps the kNN of the positions. pooling is explained in neighbours()."""
    def __init__(self, scalar=(64, 64, 128), vector=(21, 21, 42), out_scalar=128, out_vector=42, dots=16, k=20,
                 graph='dynamic', pooling='mean'):
        super().__init__()
        if graph not in ('dynamic', 'static') or pooling not in ('mean', 'smooth'):
            raise ValueError('graph must be dynamic or static, pooling mean or smooth')
        self.k, self.graph, self.pooling = k, graph, pooling
        self.blocks = nn.ModuleList([PositionBlock(scalar[0], vector[0], dots)] +
                                    [EdgeBlock(scalar[i-1], vector[i-1], scalar[i], vector[i], dots) for i in range(1, len(scalar))])
        self.out_vector = VNLinearAct(sum(vector), out_vector)
        self.out_dot = VNDot(out_vector, dots)
        self.out_scalar = ScalarMLP(sum(scalar) + dots, out_scalar)
        self.out_gate = VNGate(out_scalar, out_vector)

    def forward(self, points):
        centre = points.mean(1, keepdim=True)
        p = points - centre
        index, weight = neighbours(p, self.k, self.pooling)
        s, v = self.blocks[0](p, index, weight)
        scalars, vectors = [s], [v]
        for block in self.blocks[1:]:
            if self.graph == 'dynamic':
                index, weight = neighbours(v.flatten(-2), self.k, self.pooling)
            s, v = block(s, v, index, weight)
            scalars.append(s)
            vectors.append(v)
        v = self.out_vector(torch.cat(vectors, -1))
        s = self.out_scalar(torch.cat(scalars + [self.out_dot(v)], -1))
        return dict(scalar=s, vector=self.out_gate(v, s), centre=centre[:, 0])
