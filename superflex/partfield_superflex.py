"""Explicit experimental model; legacy SuperFlex checkpoint loading is unchanged."""
from torch import nn
from superflex.superflex import SuperFlex
from superflex.models.partfield_fusion import PartFieldFusion


class PartFieldSuperFlex(SuperFlex):
    def __init__(self, ctx, mode):
        super().__init__(ctx)
        self.fusion_mode = mode
        if mode != 'baseline':
            self.partfield_fusion = PartFieldFusion(
                mode, self.emb_dims, heads=self.n_heads, layers=self.n_layers)

    def load_state_dict(self, state_dict, strict=True):
        # Experiment resumes must contain ALL fusion parameters. No relaxed load.
        return nn.Module.load_state_dict(self, state_dict, strict=strict)

    def warmstart_geometry(self, state):
        expected = {k: v for k, v in self.state_dict().items()
                    if not k.startswith('partfield_fusion.')}
        if state.keys() != expected.keys():
            raise ValueError(f'Base checkpoint keys differ: {set(state) ^ set(expected)}')
        if any(state[k].shape != expected[k].shape for k in state):
            raise ValueError('Base checkpoint tensor shapes differ')
        result = nn.Module.load_state_dict(self, state, strict=False)
        if result.unexpected_keys or any(not k.startswith('partfield_fusion.') for k in result.missing_keys):
            raise ValueError('Unexpected warmstart mismatch')
        return {'base_tensors': len(state), 'new_fusion_tensors': len(result.missing_keys)}

    def decode_point_features(self, point_features, points, partfield_features=None):
        if self.fusion_mode == 'baseline':
            return self.layers(self.init_queries, point_features)
        return self.partfield_fusion(self.layers, self.init_queries, point_features,
                                     points, partfield_features)
