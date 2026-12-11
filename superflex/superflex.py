import torch
import torch.nn as nn
import warnings

from superflex.models.decoder import TransformerDecoder
from superflex.models.decoder_layer import DecoderLayer
from superflex.models.point_encoder import StackedPVConv
from superflex.models.heads import SuperFlexHead
from superflex.primitive_replacement import (
    normalize_gated_assignments,
    replacement_gate_from_output,
)

class SuperFlex(nn.Module):
    def __init__(self, ctx):
        super(SuperFlex, self).__init__()
        self.n_layers = ctx.decoder.n_layers
        self.n_heads = ctx.decoder.n_heads
        self.n_queries = ctx.decoder.n_queries
        self.num_sp_tokens = int(getattr(ctx, 'num_sp_tokens', 0))
        self.emit_assign_logits = bool(
            getattr(ctx, 'emit_assign_logits', False)
        )
        self.unified_primitive_gate = bool(
            getattr(ctx, 'unified_primitive_gate', False)
        )
        self.last_choice_replace_one_se = bool(
            getattr(ctx, 'last_choice_replace_one_se', False)
        )
        self.deep_supervision = ctx.decoder.deep_supervision
        self.pos_encoding_type = ctx.decoder.pos_encoding_type
        self.dim_feedforward = ctx.decoder.dim_feedforward
        self.emb_dims = ctx.point_encoder.l3.out_channels # output dimension of pvcnn

        if not 0 <= self.num_sp_tokens <= self.n_queries:
            raise ValueError(
                "num_sp_tokens must be between zero and decoder.n_queries"
            )
        if self.num_sp_tokens > 0 and not getattr(ctx, 'extended', False):
            raise ValueError("Superparaboloid tokens require superflex.extended=true")
        if self.num_sp_tokens > 0 and self.pos_encoding_type == 'none':
            raise ValueError(
                "Fixed SE/SP token types require positional query encoding; "
                "pos_encoding_type='none' makes the initial queries indistinguishable"
            )
        if self.last_choice_replace_one_se and not getattr(
            ctx, 'ternary_last_token', False
        ):
            raise ValueError(
                "last_choice_replace_one_se requires ternary_last_token"
            )

        self.point_encoder = StackedPVConv(ctx.point_encoder)

        decoder_layer = DecoderLayer(d_model=self.emb_dims, nhead=self.n_heads, dim_feedforward=self.dim_feedforward, 
                                               batch_first=True, swapped_attention=ctx.decoder.swapped_attention)
        self.layers = TransformerDecoder(decoder_layer=decoder_layer, n_layers=self.n_layers, 
                                         max_len=self.n_queries, pos_encoding_type=self.pos_encoding_type, 
                                         masked_attention=ctx.decoder.masked_attention)
        
        self.layers.project_queries = nn.Sequential(
            nn.Linear(self.emb_dims, self.emb_dims),
            nn.ReLU(),
            nn.Linear(self.emb_dims, self.emb_dims),
        )
        

        self.heads = SuperFlexHead(emb_dims=self.emb_dims, ctx=ctx)            
        init_queries = torch.zeros(self.n_queries + 1, self.emb_dims)
        self.register_buffer('init_queries', init_queries) # TODO double check -> new codebase

    def load_state_dict(self, state_dict, strict=True):
        """Wrapper around nn.Module.load_state_dict that allows older checkpoints
        missing newly added head parameters (like tapering/bending) while still
        optionally enforcing strict loading for other keys. Also handles positional
        encoding type mismatches (e.g., loading sinusoidal PE checkpoint into a none PE model).
        """
        allowed_prefixes = [
            "heads.tapering_head",
            "heads.bending_k_head",
            "heads.bending_a_head",
            "heads.negative_scale_ratio_head",
            "heads.negative_shape_delta_head",
            "heads.negative_taper_delta_head",
            "heads.last_choice_head",
            "heads.family_choice_head",
        ]
        
        res = super(SuperFlex, self).load_state_dict(state_dict, strict=False)
        missing = list(res.missing_keys)
        unexpected = list(res.unexpected_keys)

        # Allow missing keys that belong to newly added heads
        filtered_missing = [k for k in missing if not any(k.startswith(p) for p in allowed_prefixes)]
        if strict:
            if filtered_missing or unexpected:
                msg = ''
                if filtered_missing:
                    msg += f"Missing key(s) in state_dict: {filtered_missing}. \n"
                if unexpected:
                    msg += f"Unexpected key(s) in state_dict: {unexpected}. \n"
                raise RuntimeError(msg)
        else:
            if missing or unexpected:
                warnings.warn(f"load_state_dict warnings -- missing: {missing}, unexpected: {unexpected}")
    
    def decode_point_features(self, point_features, points, partfield_features=None):
        """Default path remains unchanged; experimental subclasses may fuse features."""
        if partfield_features is not None:
            raise ValueError('This model has no PartField fusion branch')
        return self.layers(self.init_queries, point_features)

    def forward(self, x, partfield_features=None):
        point_features = self.point_encoder(x)

        refined_queries_list, assign_matrices = self.decode_point_features(
            point_features, x, partfield_features)
        outdict_list = []

        for i, q in enumerate(refined_queries_list): 
            primitive_queries = q[:, :-1, ...]
            outdict_list += [self.heads(primitive_queries)]
            assign_logits = assign_matrices[i]
            assign_matrix_raw = torch.softmax(assign_logits, dim=2)
            if self.unified_primitive_gate:
                if self.last_choice_replace_one_se:
                    output = outdict_list[i]
                    replacement_gate, replacement_mask = (
                        replacement_gate_from_output(
                            output,
                            assign_matrix_raw,
                            assign_logits=assign_logits,
                            ensure_nonempty=not self.training,
                        )
                    )
                    output['exist'] = replacement_gate
                    output['last_choice_replacement_mask'] = replacement_mask
                # Training uses soft gates.  At inference the ternary trailing
                # choice is already one-hot, so this same tensor controls both
                # routing and exported geometry.
                assign_matrix = normalize_gated_assignments(
                    assign_matrix_raw,
                    outdict_list[i]['exist'],
                    assign_logits=assign_logits,
                )
                # The loss recomputes routing from this raw distribution using
                # the same gate, avoiding a second selection rule.
                outdict_list[i]['assign_matrix_raw'] = assign_matrix_raw
            else:
                assign_matrix = assign_matrix_raw
            outdict_list[i]['assign_matrix'] = assign_matrix
            # Keep the legacy SE-only output dictionary byte-for-byte compatible.
            # Mixed training needs the pre-softmax values so a temperature-scaled
            # warm-up can recover a dormant query without changing the decoder.
            # An all-SE matched warm-up control needs them too, hence the flag.
            if self.num_sp_tokens > 0 or self.emit_assign_logits:
                outdict_list[i]['assign_logits'] = assign_logits
            # outdict_list[i]['exist'] = (assign_matrix.sum(1) > thred).to(torch.float32).detach()[...,None]
            
        return outdict_list[-1]
