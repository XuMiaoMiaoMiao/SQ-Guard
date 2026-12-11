"""Heavy-tailed geometric ownership on top of the tensor-axes network (2026-11-16).

Why. The anchor-distance term (-beta |p - a_k|^2 / r^2, routing.py) ties a block's points to a ball around its anchor:
equal tiles on phones cannot merge, because moving a point between two tiles changes nothing the sparsity term sees.
Scoring a point by its distance to block k's own surface lets a growing block take its neighbour's points (they lie
on its extended surface), but a square score has no bound: a leftover block keeps the points next to it with margins
of 11 to 34 against the features (outputs/SO3_Essence_20261115/ANALYSIS_zh.md, 4.5-4.7), and capping the distance
removes the long-range signal the start needs (everything collapses). A heavy-tailed (Cauchy) score
    s_k(p) = -gamma * log(1 + d_k(p)^2 / tau^2),    tau = 0.05 (the loss's own surface tolerance)
does both: far from every block the difference between two blocks is about 2 gamma log(d1/d2), a ratio, so it still
tells them apart; next to a block the margin grows only logarithmically, so the features can still move a point.
On the 8-object laptop bench with the tensor axes (two seeds, step 1600 of 4000) it gave 3.56 blocks / IoU 62.4
against the current network's 4.25 / 60.3.

What. The assignment logits of the ordinary blocks become the feature dot product plus s_k(p) instead of the anchor
term: the anchor term that the decoder added (routing.py: -beta |p - a_k|^2 / r^2, with the last slot's log-mean-exp)
is subtracted again from the final logits, and s_k(p) added; gamma (routing.geometry, starting at 1) is learned.
The decoder's logits are left as they are, so the tensor axes still weigh each block's points with the anchor term,
exactly as in the arm without ownership: the two arms differ in the assignment only. (A first version, used on the
laptop bench, held beta at 0 instead, which also took the anchor term out of the tensor axes' point weights; the
independent review of 2026-11-16 found it, and the user chose this clean version.) beta then receives exactly zero
gradient (the term enters and leaves the same logits) and stays at its start.
d_k is the loss's own radial field (superflex.loss.utils.sdf_batch) of the block geometry each decoder layer's heads
predict; gradients flow through it. The last slot keeps the convention of routing.py: the log-mean-exp of the ordinary
terms. The transformer's attention and the frames keep their anchor terms. Everything else is SuperFlex.forward
unchanged (gates, replacement, outputs). No random numbers are drawn; turning the input turns every output with it.
"""
import math
import torch
from torch import nn
from .tensor_frames import TensorAxesDualSE

TAU = 0.05
GAMMA_START = 1.
GEOMETRY_KEYS = ('scale', 'shape', 'rotate', 'trans', 'tapering', 'bending_k', 'bending_a')


class OwnershipTensorDualSE(TensorAxesDualSE):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.routing.geometry = nn.Parameter(torch.tensor(GAMMA_START))

    def _anchor_term(self):
        """The term AnchorRoutedDualSE._decode added to every layer's assignment logits, (B, N, 16)."""
        ordinary = -self.routing.assignment*self._distance
        dual = torch.logsumexp(ordinary, 1, keepdim=True) - math.log(ordinary.shape[1])
        return torch.cat([ordinary, dual], 1).transpose(1, 2)

    def forward(self, x, partfield_features=None, up=None):
        if partfield_features is not None:
            raise ValueError('This model has no PartField fusion branch')
        self._points = x
        self._up = self.default_up.expand(x.shape[0], 3) if up is None else up
        return self._forward_owned(x)

    def _forward_owned(self, x):
        from superflex.primitive_replacement import replacement_gate_from_output, normalize_gated_assignments
        from superflex.loss.utils import sdf_batch
        point_features = self.point_encoder(x)
        queries_list, assign_list = self.decode_point_features(point_features, x, None)
        anchor = self._anchor_term()
        out = None
        for i, q in enumerate(queries_list):
            out = self.heads(q[:, :-1, ...])
            geometry = {k: out[k] for k in GEOMETRY_KEYS if k in out}
            d = sdf_batch(x, geometry)                                                       # (B, 16, N)
            ordinary = -self.routing.geometry*torch.log1p(d[:, :-1].pow(2)/TAU**2)
            dual = torch.logsumexp(ordinary, 1, keepdim=True) - math.log(ordinary.shape[1])
            logits = assign_list[i] - anchor + torch.cat([ordinary, dual], 1).transpose(1, 2)   # (B, N, 16)
            raw = torch.softmax(logits, dim=2)
            if self.unified_primitive_gate:
                if self.last_choice_replace_one_se:
                    gate, mask = replacement_gate_from_output(out, raw, assign_logits=logits, ensure_nonempty=not self.training)
                    out['exist'] = gate
                    out['last_choice_replacement_mask'] = mask
                assign = normalize_gated_assignments(raw, out['exist'], assign_logits=logits)
                out['assign_matrix_raw'] = raw
            else:
                assign = raw
            out['assign_matrix'] = assign
            if self.num_sp_tokens > 0 or self.emit_assign_logits:
                out['assign_logits'] = logits
        return out
