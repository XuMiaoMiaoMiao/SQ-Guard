"""Keep Task 1's encoder, routing, existence and shared head initialization."""
import torch
from torch import nn
from superflex.superflex import SuperFlex
from .head import MatchedHead


class MatchedDualSE(SuperFlex):
    def __init__(self, ctx):
        if not (ctx.decoder.n_queries == 16 and ctx.num_sp_tokens == 1
                and ctx.per_token_family_choice and ctx.unified_primitive_gate
                and not ctx.ternary_last_token):
            raise ValueError('Requires the sealed Task 1 binary, single-family architecture')
        super().__init__(ctx)
        # Do not reconstruct the original head or consume the shared RNG stream.
        self.heads.__class__ = MatchedHead
        with torch.random.fork_rng(devices=[]):
            layer = nn.Linear(self.emb_dims, 7)
            nn.init.zeros_(layer.weight)
            fractions = [(.9-.55)/.43, (.9-.55)/.43, (.15-.03)/.42,
                         (.2-.03)/.57, (1.-.03)/1.87, .5, (1.-.03)/1.87]
            with torch.no_grad():
                layer.bias.copy_(torch.logit(torch.tensor(fractions)))
        self.heads.dualse_geometry_head = layer
        self.register_buffer('_dualse_matched_revision', torch.tensor(1))

    def load_state_dict(self, state_dict, strict=True, assign=False):
        modern = '_dualse_matched_revision' in state_dict or any(
            k.startswith('heads.dualse_geometry_head.') for k in state_dict)
        if modern:
            if int(state_dict.get('_dualse_matched_revision', -1)) != 1:
                raise ValueError('Wrong or damaged Dual-SE experiment checkpoint')
            return nn.Module.load_state_dict(self, state_dict, strict=True, assign=assign)
        # Only the known official checkpoint may bootstrap this model (hash
        # checked by the runner). Preserve all original missing-head allowances.
        augmented = dict(state_dict)
        for k, v in self.state_dict().items():
            if k == '_dualse_matched_revision' or k.startswith('heads.dualse_geometry_head.'):
                augmented[k] = v
        return super().load_state_dict(augmented, strict=strict)
