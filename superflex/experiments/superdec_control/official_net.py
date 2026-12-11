"""SuperDec's network as released: arm SD1000.

Source: github.com/elisabettafedele/superdec, commit f21922493c0479adf9c6a8b3674b98c7b03be961, files
superdec/superdec.py and superdec/models/heads.py (MIT License, Copyright (c) 2025 Elisabetta Fedele; see
LICENSE_SuperDec next to this file). Copied verbatim except:
- import paths: this tree's point encoder and decoder layer are byte-identical to SuperDec's, and its decoder differs only
  by an extra positional-encoding option ('none') that the sinusoidal setting here never takes
  (checks/check_official.py compares the files and the forward pass against the upstream copy);
- the LM optimizer, switched off in the released code (lm_optimization = False), is left out.
The decoder repeats one layer object n_layers times, so the three layers share their weights. That is SuperDec's own
network (models/decoder.py) and is kept in both arms.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from superflex.models.decoder import TransformerDecoder
from superflex.models.decoder_layer import DecoderLayer
from superflex.models.point_encoder import StackedPVConv


class SuperDecHead(nn.Module):
    """Head for Superquadrics Prediction"""

    def __init__(self, emb_dims):
        super(SuperDecHead, self).__init__()
        self.emb_dims = emb_dims
        self.scale_head = nn.Linear(emb_dims, 3)
        self.shape_head = nn.Linear(emb_dims, 2)
        self.rot_head = nn.Linear(emb_dims, 4)
        self.t_head = nn.Linear(emb_dims, 3)
        self.exist_head = nn.Linear(emb_dims, 1)

    def forward(self, x):
        scale_pre_activation = self.scale_head(x)
        scale = self.scale_activation(scale_pre_activation)

        shape_before_activation = self.shape_head(x)
        shape = self.shape_activation(shape_before_activation)

        q = F.normalize(self.rot_head(x), dim=-1, p=2)
        rotation = self.quat2mat(q)

        translation = self.t_head(x)

        exist = self.exist_activation(self.exist_head(x))

        return {"scale": scale, "shape": shape, "rotate": rotation, "trans": translation, "exist": exist}

    @staticmethod
    def quat2mat(quat):
        """Normalize the quaternion and convert it to rotation matrix"""
        B = quat.shape[0]
        N = quat.shape[1]
        quat = F.normalize(quat, dim=2)
        quat = quat.contiguous().view(-1, 4)
        w, x, y, z = quat[:, 0], quat[:, 1], quat[:, 2], quat[:, 3]
        w2, x2, y2, z2 = w.pow(2), x.pow(2), y.pow(2), z.pow(2)
        wx, wy, wz = w*x, w*y, w*z
        xy, xz, yz = x*y, x*z, y*z
        rotMat = torch.stack([w2 + x2 - y2 - z2, 2*xy - 2*wz, 2*wy + 2*xz,
                              2*wz + 2*xy, w2 - x2 + y2 - z2, 2*yz - 2*wx,
                              2*xz - 2*wy, 2*wx + 2*yz, w2 - x2 - y2 + z2], dim=1).view(B, N, 3, 3)
        rotMat = rotMat.view(B, N, 3, 3)
        return rotMat

    def scale_activation(self, x):
        return torch.sigmoid(x)

    @staticmethod
    def shape_activation(x):
        return 0.1 + 1.8 * torch.sigmoid(x)

    @staticmethod
    def exist_activation(x):
        return torch.sigmoid(x)


class SuperDec(nn.Module):
    def __init__(self, ctx):
        super(SuperDec, self).__init__()
        self.n_layers = ctx.decoder.n_layers
        self.n_heads = ctx.decoder.n_heads
        self.n_queries = ctx.decoder.n_queries
        self.deep_supervision = ctx.decoder.deep_supervision
        self.pos_encoding_type = ctx.decoder.pos_encoding_type
        self.dim_feedforward = ctx.decoder.dim_feedforward
        self.emb_dims = ctx.point_encoder.l3.out_channels  # output dimension of pvcnn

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
        self.heads = SuperDecHead(emb_dims=self.emb_dims)
        init_queries = torch.zeros(self.n_queries + 1, self.emb_dims)
        self.register_buffer('init_queries', init_queries)

    def forward(self, x):
        point_features = self.point_encoder(x)

        refined_queries_list, assign_matrices = self.layers(self.init_queries, point_features)
        outdict_list = []

        for i, q in enumerate(refined_queries_list):
            outdict_list += [self.heads(q[:, :-1, ...])]
            assign_matrix = assign_matrices[i]
            assign_matrix = torch.softmax(assign_matrix, dim=2)
            outdict_list[i]['assign_matrix'] = assign_matrix

        return outdict_list[-1]
