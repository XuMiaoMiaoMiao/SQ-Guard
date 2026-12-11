import torch
from torch import nn
from superflex.models.heads import SuperFlexHead
from .geometry import safe_bending


class RadialDualSEHead(SuperFlexHead):
    """16 ordinary existence heads; only query 16 has binary family choice."""
    def __init__(self,emb_dims,ctx):
        if int(getattr(ctx,'num_sp_tokens',0))!=0 or any(bool(getattr(ctx,k,False)) for k in
            ('dual_sp_enabled','ternary_last_token','per_token_family_choice','unified_primitive_gate')):
            raise ValueError('The radial Dual-SE variant cannot enable legacy SP/off gates')
        super().__init__(emb_dims,ctx)
        self.se_control = bool(getattr(ctx, 'radial_dualse_se_control', False))
        self.dualse_family_head=nn.Linear(emb_dims,2)
        self.dualse_cavity_head=nn.Linear(emb_dims,4)
        self.dualse_shape_head=nn.Linear(emb_dims,3)
        for layer in (self.dualse_family_head,self.dualse_cavity_head,self.dualse_shape_head):
            nn.init.zeros_(layer.weight);nn.init.zeros_(layer.bias)
        # New geometry defaults only; keep all original SE heads unchanged.
        # xy ratios .85, bottom .15, upper protrusion .20 (not a flat cap).
        fractions=[(.85-.55)/.42,(.85-.55)/.42,(.15-.03)/.42,(.20-.03)/.57]
        self.dualse_cavity_head.bias.data.copy_(torch.logit(torch.tensor(fractions)))
        # Neutral upper exponents 1; no enforced flat-top warmup.
        self.dualse_shape_head.bias.data.copy_(torch.logit(torch.tensor([(1.-.03)/1.87,.5,(1.-.03)/1.87])))

    def forward(self,x):
        out=super().forward(x);last=x[:,-1:]
        # One effective outer scale, shared by SE and Dual-SE. The inner
        # scale and offset are derived afterwards and are never reclamped.
        out['scale'] = out['scale'].clamp_min(.01)
        raw=self.dualse_cavity_head(last);ratios=.55+.42*raw[...,:2].sigmoid()
        bottom=.03+.42*raw[...,2:3].sigmoid();top=.03+.57*raw[...,3:4].sigmoid()
        scale=out['scale'][:,-1:];inner=scale*torch.cat((ratios,1-bottom+top),-1)
        shift=scale[...,2:3]*(bottom+top)*out['rotate'][:,-1:,:,2]
        shape=self.dualse_shape_head(last)
        family_logits=self.dualse_family_head(last)
        family_probability = family_logits.softmax(-1)
        if self.se_control:
            # Matched SE-only ablation: same initialization and numerical
            # distance path, but query 16 cannot use the cavity candidate.
            family_probability = torch.cat((torch.ones_like(family_probability[..., :1]),
                                            torch.zeros_like(family_probability[..., :1])), -1)
        out.update(dualse_family_logits=family_logits,dualse_family_probability=family_probability,
            dualse_outer_top=.03+1.87*shape[...,0].sigmoid(),
            dualse_inner_scale=inner,dualse_inner_trans=out['trans'][:,-1:]+shift,
            dualse_inner_shape=torch.stack((.1+1.8*shape[...,1].sigmoid(),out['shape'][:,-1:,1]),-1),
            dualse_inner_top=.03+1.87*shape[...,2].sigmoid())
        if 'bending_k' in out:
            requested = out['bending_k']
            out['dualse_bending_k'] = safe_bending(
                [scale, inner], [out['tapering'][:, -1:], out['tapering'][:, -1:]],
                requested[:, -1:], out['bending_a'][:, -1:])
            out['bending_k'] = safe_bending([out['scale']], [out['tapering']], requested, out['bending_a'])
        # Fail closed in legacy SE/SP SDF paths instead of silently exporting
        # the cavity as a solid SE. Dedicated exporter uses binary family argmax.
        family=torch.zeros(x.shape[:2],device=x.device,dtype=torch.uint8);family[:,-1]=2
        out['primitive_type']=family
        return out
