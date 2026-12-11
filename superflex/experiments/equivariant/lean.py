"""The anchor-routed network with less kept for backward: same arithmetic, about half the training memory (2026-11-05).

Why. At 32 objects per GPU the encoder alone keeps about 39 GiB for backward (1.22 GiB per object), more than an
A100 40 GB holds. Two things fill it:
- each edge convolution builds features for every point and its 20 neighbours (4,096 x 20 edges, vector channels
  times 3), and autograd keeps about ten such tensors per block;
- the dynamic graph finds neighbours in feature space through a 4,096 x 4,096 float64 distance table, and the
  smooth pooling weights depend on those distances, so autograd keeps the whole table (134 MB per object, twice).

What. Two changes to how the encoder runs, none to what it computes:
- neighbours() picks the k+1 nearest with the same float64 table and topk as encoder.neighbours, without gradient,
  and keeps only those k+1 distances; the table is freed at once. Their values are the table's, so the forward
  pass is unchanged bit for bit; their gradient comes from the direct difference, whose derivative is the table
  formula's, so the backward pass differs by float64 rounding only.
- every edge block runs under activation checkpointing: only its per-point inputs are kept, and backward
  recomputes the block. The blocks hold no random numbers, so the RNG is left alone (preserve_rng_state=False).
The encoder keeps its class's parameters and names, so state dicts and initial weights equal AnchorRoutedDualSE's.
Measured with the real loss and data (checks/test_lean.py, RTX 5080 laptop): 0.61 instead of 1.35 GiB per object
for a whole training step, about 17% slower; see checks/LEAN.json for the comparison of outputs and gradients.
"""
import torch
from torch.utils.checkpoint import checkpoint
from .encoder import EquivariantEncoder, gather
from .routing import AnchorRoutedDualSE

# Speed switches (2026-12-01, outputs/EQ_Speed_20261201). The defaults keep the behaviour of the sealed bundles.
# KNN = 'candidates32': the k+1+KNN_MARGIN nearest candidates are found in a float32 table, then ranked by the float64
#   distance computed for those candidates only. The neighbours equal the float64 table's unless a true neighbour
#   falls outside the float32 top k+1+KNN_MARGIN; the distances differ from the table's only by float64 rounding.
# KNN = 'candidates16': as 'candidates32', but the candidates are picked from the float32 table divided by its largest
#   entry and stored in float16 (the top-k selection on 16-bit keys takes about half the time); the float64 re-rank
#   then decides as before. A true neighbour is lost only if float16 rounding pushes it outside the k+1+KNN_MARGIN.
# RECOMPUTE = False: the edge blocks keep their activations instead of recomputing them in backward (same arithmetic;
#   about 1.15 instead of 0.61 GiB per object, so it needs 80 GB cards at 32 objects per GPU).
# COMPILE = True: the edge blocks run through torch.compile (inductor; fused kernels, so the results differ only by
#   rounding order). The compiled wrappers live outside the module tree, so parameters and state dicts are unchanged.
KNN = 'exact64'
KNN_MARGIN = 16
RECOMPUTE = True
COMPILE = False
# Round 3 (2026-12-01 night, outputs/EQ_Speed_20261201/round3). The defaults keep the behaviour above, op for op.
# KNN_UNSORTED = True: the float32 candidate top-k returns its k+1+KNN_MARGIN picks unsorted (sorted=False). They are
#   the same set; their order does not matter, because the float64 re-rank orders them.
# KNN_BATCHED = True: the 'candidates32' search runs for all objects of the batch at once (one batched matrix product
#   and one top-k over B x N rows instead of B of each). The float32 table can differ from the per-object one by
#   rounding, which moves only the candidates at the margin; the float64 re-rank decides as before.
# COMPILE_KNN = True: the 'candidates32' search (float32 table, top-k, float64 re-rank of the candidates) runs through
#   torch.compile: the table is built in one fused kernel and the re-rank's gathers and products are fused instead of
#   materialising the candidates' features; the top-k itself stays PyTorch's.
# COMPILE_DIRECT = True: the differentiable distances to the chosen neighbours and the pooling weights (float64
#   gather, difference, square, sum, and their backward) run through torch.compile instead of building the
#   (B, N, k+1, D) float64 intermediates.
KNN_UNSORTED = False
KNN_BATCHED = False
COMPILE_KNN = False
COMPILE_DIRECT = False
_COMPILED = {}


def _compiled(name, fn):
    """fn through torch.compile, built once per process (reset by clearing _COMPILED)."""
    if name not in _COMPILED:
        _COMPILED[name] = torch.compile(fn)
    return _COMPILED[name]


def _candidates_one(item, k: int, m: int, half: bool, unsorted: bool):
    """One object (N, D) -> float64 distances (N, k+1) and indices (N, k+1) of its k+1 nearest, nearest first."""
    f = item.float()
    sq = (f*f).sum(-1)
    table = sq[:, None] + sq[None] - 2*f @ f.T
    if half:
        table = (table/table.amax().clamp_min(1e-30)).half()
    candidates = table.topk(m, dim=-1, largest=False, sorted=not unsorted).indices                       # (N, m)
    e = item.double()
    square = (e*e).sum(-1)
    inner = torch.einsum('nd,nmd->nm', e, e[candidates])
    d, j = (square[:, None] + square[candidates] - 2*inner).clamp_min(0).topk(k + 1, dim=-1, largest=False)
    return d, candidates.gather(1, j)


def _candidates_batched(x, k: int, m: int, unsorted: bool):
    """All objects (B, N, D) at once -> float64 distances (B, N, k+1) and indices (B, N, k+1), nearest first."""
    f = x.float()
    sq = (f*f).sum(-1)
    table = sq[:, :, None] + sq[:, None] - 2*torch.bmm(f, f.transpose(1, 2))
    candidates = table.topk(m, dim=-1, largest=False, sorted=not unsorted).indices                    # (B, N, m)
    e = x.double()
    square = (e*e).sum(-1)
    inner = torch.einsum('bnd,bnmd->bnm', e, gather(e, candidates))
    near = square.gather(1, candidates.flatten(1)).view_as(inner)
    d, j = (square[..., None] + near - 2*inner).clamp_min(0).topk(k + 1, dim=-1, largest=False)
    return d, candidates.gather(2, j)


def _weights(x, index, chosen, k: int, smooth: bool):
    """Pooling weights (B, N, k) in x's dtype: values from the chosen float64 distances, gradient from the direct
    difference to each neighbour."""
    dtype, x = x.dtype, x.double()
    direct = (gather(x, index) - x.unsqueeze(2)).pow(2).sum(-1)
    distance = direct + (chosen - direct).detach()
    if smooth:
        weight = distance[..., -1:] - distance[..., :-1]
        weight = weight/weight.sum(-1, keepdim=True).clamp_min(1e-12)
    else:
        weight = torch.full_like(distance[..., :-1], 1/k)
    return weight.to(dtype)


def neighbours(x, k, pooling='mean'):
    """As encoder.neighbours, without keeping the full distance table for backward. The k+1 distances take their
    values from the same table (so the forward pass is bit for bit encoder.neighbours') and their gradient from the
    direct difference, whose derivative 2(x_i - x_j) is the table formula's."""
    with torch.no_grad():
        if KNN in ('candidates32', 'candidates16'):
            m = min(k + 1 + KNN_MARGIN, x.shape[1])
            if KNN_BATCHED:
                if KNN != 'candidates32':
                    raise ValueError('KNN_BATCHED needs KNN = candidates32')
                search = _compiled('batched', _candidates_batched) if COMPILE_KNN else _candidates_batched
                chosen, index = search(x, k, m, KNN_UNSORTED)
            else:
                search = _compiled('one', _candidates_one) if COMPILE_KNN else _candidates_one
                pairs = [search(item, k, m, KNN == 'candidates16', KNN_UNSORTED) for item in x]
                chosen, index = torch.stack([p[0] for p in pairs]), torch.stack([p[1] for p in pairs])
        elif KNN == 'exact64':
            chosen, index = [], []
            for item in x.double():
                square = (item*item).sum(-1)
                d, i = (square[:, None] + square[None] - 2*item @ item.T).clamp_min(0).topk(k + 1, dim=-1, largest=False)
                chosen.append(d)
                index.append(i)
            chosen, index = torch.stack(chosen), torch.stack(index)
        else:
            raise ValueError('Unknown KNN mode')
    weights = _compiled('direct', _weights) if COMPILE_DIRECT else _weights
    return index[..., :-1], weights(x, index, chosen, k, pooling == 'smooth')


def _recompute(block, *args):
    if RECOMPUTE and torch.is_grad_enabled():
        return checkpoint(block, *args, use_reentrant=False, preserve_rng_state=False)
    return block(*args)


def _block(encoder, i):
    """encoder.blocks[i], or its compiled wrapper (kept in the instance dict, not registered as a submodule)."""
    if not COMPILE:
        return encoder.blocks[i]
    cache = encoder.__dict__.setdefault('_compiled_blocks', {})
    if i not in cache:
        cache[i] = torch.compile(encoder.blocks[i])
    return cache[i]


class LeanEncoder(EquivariantEncoder):
    """EquivariantEncoder.forward with the two changes above. Built by re-classing an EquivariantEncoder."""
    def forward(self, points):
        centre = points.mean(1, keepdim=True)
        p = points - centre
        index, weight = neighbours(p, self.k, self.pooling)
        s, v = _recompute(_block(self, 0), p, index, weight)
        scalars, vectors = [s], [v]
        for i in range(1, len(self.blocks)):
            block = _block(self, i)
            if self.graph == 'dynamic':
                index, weight = neighbours(v.flatten(-2), self.k, self.pooling)
            s, v = _recompute(block, s, v, index, weight)
            scalars.append(s)
            vectors.append(v)
        v = self.out_vector(torch.cat(vectors, -1))
        s = self.out_scalar(torch.cat(scalars + [self.out_dot(v)], -1))
        return dict(scalar=s, vector=self.out_gate(v, s), centre=centre[:, 0])


class LeanAnchorRoutedDualSE(AnchorRoutedDualSE):
    """AnchorRoutedDualSE whose encoder runs as LeanEncoder. No new parameters and no random numbers."""
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        encoder = self.point_encoder.encoder
        if type(encoder) is not EquivariantEncoder:
            raise TypeError('Expected the plain equivariant encoder')
        encoder.__class__ = LeanEncoder
