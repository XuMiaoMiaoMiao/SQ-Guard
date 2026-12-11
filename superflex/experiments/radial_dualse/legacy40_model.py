"""Opt-in old-recipe adaptation. Existing radial checkpoints remain unchanged."""
import torch
from torch import nn
from .legacy40_head import Legacy40Head
from .model import RadialDualSE
from superflex.primitive_replacement import normalize_gated_assignments


class Legacy40DualSE(RadialDualSE):
    def __init__(self, ctx):
        if not ctx.radial_dualse_legacy40 or not ctx.emit_assign_logits:
            raise ValueError('Use the dedicated legacy40 configuration')
        if (int(getattr(ctx, 'radial_dualse_recipe_revision', -1)) != 2 or
                not getattr(ctx, 'pre_rotate_trailing_180', False)):
            raise ValueError('legacy40 revision 2 requires the restored trailing rotation')
        super().__init__(ctx)
        # Head construction must not perturb the shared data/dropout RNG stream.
        with torch.random.fork_rng(devices=[]):
            head = Legacy40Head(self.emb_dims, ctx)
        head.load_state_dict(self.heads.state_dict(), strict=False)
        self.heads = head
        self.register_buffer('_radial_dualse_recipe_revision', torch.tensor(2))

    def forward(self, x, partfield_features=None):
        out = super().forward(x, partfield_features)
        raw = out['assign_matrix']
        out['assign_matrix_raw'] = raw
        out['assign_matrix'] = normalize_gated_assignments(
            raw, out['exist'], assign_logits=out['assign_logits'])
        return out

    def load_state_dict(self, state_dict, strict=True, assign=False):
        modern = any(k in state_dict for k in ('_radial_dualse_revision', '_radial_dualse_recipe_revision')) or any(
            k.startswith(('heads.dualse_', 'heads.last_existence_head.')) for k in state_dict)
        if modern:
            if int(state_dict.get('_radial_dualse_recipe_revision', -1)) != 2 or int(
                    state_dict.get('_radial_dualse_revision', -1)) != 2:
                raise RuntimeError('Wrong recipe checkpoint; use its sealed source for evaluation, never resume pilot/legacy40-v1 as v2')
        result = nn.Module.load_state_dict(self, state_dict, strict=False, assign=assign)
        allowed = () if modern else (
            'heads.dualse_', 'heads.last_existence_head.', 'heads.tapering_head.',
            'heads.bending_k_head.', 'heads.bending_a_head.', '_radial_dualse_revision',
            '_radial_dualse_recipe_revision')
        missing = [k for k in result.missing_keys if not k.startswith(allowed)]
        if strict and (missing or result.unexpected_keys):
            raise RuntimeError(f'Checkpoint mismatch: missing={missing}; unexpected={result.unexpected_keys}')
        return result
