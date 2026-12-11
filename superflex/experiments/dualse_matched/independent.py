"""Independent q16 Dual outer geometry; unchanged SEs, routing and selection."""
import copy
import torch
from torch import nn
from torch.nn import functional as F
from superflex.superflex import SuperFlex
from .model import MatchedDualSE
from .head import MatchedHead


OUTER_HEADS = ('scale_head', 't_head', 'rot_head', 'shape_head', 'tapering_head')
OUTER_KEYS = ('scale', 'trans', 'rotate', 'shape', 'tapering')
STATE_PREFIX = 'heads.independent_dual_heads.'
REVISION = '_dualse_independent_revision'


def shared_initial_state(state):
    """Original state projection for initialization pairing, not checkpoint loading."""
    return {k: v for k, v in state.items() if k != REVISION and not k.startswith(STATE_PREFIX)}


def assert_cloned_heads(state):
    for name in OUTER_HEADS:
        for item in ('weight', 'bias'):
            if not torch.equal(state[STATE_PREFIX + name + '.' + item], state['heads.' + name + '.' + item]):
                raise ValueError('Independent head is not an exact initial clone: ' + name)


class IndependentHead(MatchedHead):
    def forward(self, x):
        # Preserve all original SE output tensors and selector/gate semantics.
        out = super().forward(x)
        heads = self.independent_dual_heads
        # Evaluate the same Bx16 linear shapes as the original heads, then slice;
        # this avoids changing the initial floating-point GEMM path just for q16.
        scale = self.scale_activation(heads['scale_head'](x))[:, -1:]
        trans = heads['t_head'](x)[:, -1:]
        rotation = self.quat2mat(F.normalize(heads['rot_head'](x), dim=-1, p=2))[:, -1:]
        if self.pre_rotate_trailing_180:
            rotation = rotation @ rotation.new_tensor(((1., 0., 0.), (0., -1., 0.), (0., 0., -1.)))
        shape = self.shape_activation(heads['shape_head'](x))[:, -1:]
        tapering = self.sp_taper_limit * torch.tanh(heads['tapering_head'](x)[:, -1:])
        raw = self.dualse_geometry_head(x[:, -1:])
        xy = .55 + .43 * raw[..., :2].sigmoid()
        bottom = .03 + .42 * raw[..., 2:3].sigmoid()
        protrusion = .03 + .57 * raw[..., 3:4].sigmoid()
        inner = scale * torch.cat((xy, 1 - bottom + protrusion), -1)
        shift = scale[..., 2:3] * (bottom + protrusion) * rotation[..., :, 2]
        out.update(
            dualse_outer_scale=scale, dualse_outer_trans=trans,
            dualse_outer_rotate=rotation, dualse_outer_shape=shape,
            dualse_outer_tapering=tapering,
            dualse_inner_scale=inner, dualse_inner_trans=trans + shift,
            dualse_inner_shape=torch.stack((.1 + 1.8 * raw[..., 5].sigmoid(), shape[..., 1]), -1),
            negative_scale_ratio=inner / scale,
            dualse_independent_revision=torch.ones((), dtype=torch.int64, device=x.device),
        )
        return out


class IndependentDualSE(MatchedDualSE):
    def __init__(self, ctx):
        if not bool(getattr(ctx, 'independent_dualse_geometry', False)):
            raise ValueError('Independent geometry must be explicitly configured')
        super().__init__(ctx)
        self.heads.__class__ = IndependentHead
        # Deep copies consume no RNG and never share parameter storage.
        self.heads.independent_dual_heads = nn.ModuleDict({
            name: copy.deepcopy(getattr(self.heads, name)) for name in OUTER_HEADS})
        self.register_buffer(REVISION, torch.tensor(1))

    def load_state_dict(self, state_dict, strict=True, assign=False):
        independent = REVISION in state_dict or any(k.startswith(STATE_PREFIX) for k in state_dict)
        if independent:
            if int(state_dict.get(REVISION, -1)) != 1 or int(state_dict.get('_dualse_matched_revision', -1)) != 1:
                raise ValueError('Invalid independent-geometry checkpoint revision')
            # Never regenerate trained branch weights during resume/evaluation.
            return nn.Module.load_state_dict(self, state_dict, strict=True, assign=assign)
        if '_dualse_matched_revision' in state_dict or any(k.startswith('heads.dualse_geometry_head.') for k in state_dict):
            raise ValueError('A trained shared-geometry checkpoint cannot initialize this arm')
        if assign or not strict:
            raise ValueError('Common-base initialization must be strict, without assignment')
        # The runner hashes the sealed common base before this bootstrap path.
        augmented = dict(state_dict)
        for key, value in self.state_dict().items():
            if key in (REVISION, '_dualse_matched_revision') or key.startswith((STATE_PREFIX, 'heads.dualse_geometry_head.')):
                augmented[key] = value
        SuperFlex.load_state_dict(self, augmented, strict=True)
        for name in OUTER_HEADS:
            self.heads.independent_dual_heads[name].load_state_dict(getattr(self.heads, name).state_dict())
        assert_cloned_heads(self.state_dict())
