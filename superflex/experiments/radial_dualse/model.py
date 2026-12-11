import torch
from superflex.superflex import SuperFlex
from .heads import RadialDualSEHead


class RadialDualSE(SuperFlex):
    def __init__(self,ctx):
        if ctx.decoder.n_queries!=16:raise ValueError('This experiment requires exactly 16 queries')
        super().__init__(ctx)
        # Preserve the original head initialization and checkpoint key layout.
        original=self.heads.state_dict();self.heads=RadialDualSEHead(self.emb_dims,ctx)
        self.heads.load_state_dict(original,strict=False)
        self.register_buffer('_radial_dualse_revision', torch.tensor(2, dtype=torch.int64))

    def load_state_dict(self,state_dict,strict=True,assign=False):
        new=('heads.dualse_family_head.','heads.dualse_cavity_head.','heads.dualse_shape_head.')
        legacy=('heads.tapering_head.','heads.bending_k_head.','heads.bending_a_head.')
        # A damaged variant may have lost ALL new heads. Its version marker
        # must still prevent treating it as an intentional SE bootstrap.
        is_variant=('_radial_dualse_revision' in state_dict or
                    any(k.startswith(new) for k in state_dict))
        if is_variant and int(state_dict.get('_radial_dualse_revision', -1)) != 2:
            raise RuntimeError('Checkpoint mismatch: pre-fix Dual-SE geometry cannot be silently resumed or exported as revision 2')
        result=torch.nn.Module.load_state_dict(self,state_dict,strict=False,assign=assign)
        allowed=() if is_variant else new+legacy+('_radial_dualse_revision',)
        missing=[k for k in result.missing_keys if not k.startswith(allowed)]
        if strict and (missing or result.unexpected_keys):
            raise RuntimeError(f'Checkpoint mismatch: missing={missing}; unexpected={result.unexpected_keys}')
        return result
