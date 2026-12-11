import torch.nn as nn
import torch.nn.functional as F
import torch

from superflex.geometry import (
    PRIMITIVE_SUPERELLIPSOID,
    PRIMITIVE_SUPERPARABOLOID,
)
from superflex.primitive_mesh import nested_superparaboloid_inner_parameters


class SuperFlexHead(nn.Module):
    """Head for Superquadrics Prediction"""
    
    def __init__(self, emb_dims, ctx):
        super(SuperFlexHead, self).__init__()
        self.emb_dims = emb_dims
        self.scale_head = nn.Linear(emb_dims, 3)
        self.shape_head = nn.Linear(emb_dims, 2)
        self.rot_head = nn.Linear(emb_dims, 4)
        self.t_head = nn.Linear(emb_dims, 3)
        self.exist_head = nn.Linear(emb_dims, 1)
        self.gate_temperature = float(getattr(ctx, 'gate_temperature', 1.0))
        if self.gate_temperature <= 0.0:
            raise ValueError("gate_temperature must be positive")

        self.unified_primitive_gate = bool(
            getattr(ctx, 'unified_primitive_gate', False)
        )

        self.num_sp_tokens = int(getattr(ctx, 'num_sp_tokens', 0))
        # Mechanistic orientation ablation.  This is deliberately family
        # neutral: when enabled, the last *active* query is reparameterised by
        # the same fixed local-frame rotation whether it carries an SE or an
        # SP.  Right multiplication is required because local points are
        # placed as ``R @ x_local + t``; left multiplication would rotate the
        # already predicted world frame and would not isolate the query's
        # local +z initialisation.
        self.pre_rotate_trailing_180 = bool(
            getattr(ctx, 'pre_rotate_trailing_180', False)
        )
        self.sp_epsilon_1_min = float(getattr(ctx, 'sp_epsilon_1_min', 0.01))
        self.sp_epsilon_1_max = float(getattr(ctx, 'sp_epsilon_1_max', 0.3))
        self.sp_epsilon_2_min = float(getattr(ctx, 'sp_epsilon_2_min', 0.1))
        self.sp_epsilon_2_max = float(getattr(ctx, 'sp_epsilon_2_max', 1.0))
        self.sp_taper_limit = float(getattr(ctx, 'sp_taper_limit', 0.9))
        self.dual_sp_enabled = bool(getattr(ctx, 'dual_sp_enabled', False))
        self.ternary_last_token = bool(
            getattr(ctx, 'ternary_last_token', False)
        )
        # Architecture ablation: each of the trailing ``num_sp_tokens``
        # queries keeps its ordinary existence gate and independently chooses
        # between a decoded SE and Dual-SP geometry.  With K == n_queries this
        # removes the family asymmetry entirely while retaining the same
        # decoder, query count, routing head, and geometry parameter budgets.
        self.per_token_family_choice = bool(
            getattr(ctx, 'per_token_family_choice', False)
        )
        self.dual_sp_scale_ratio_min = float(
            getattr(ctx, 'dual_sp_scale_ratio_min', 0.55)
        )
        self.dual_sp_scale_ratio_max = float(
            getattr(ctx, 'dual_sp_scale_ratio_max', 0.98)
        )
        self.dual_sp_scale_ratio_init = float(
            getattr(ctx, 'dual_sp_scale_ratio_init', 0.90)
        )
        if self.dual_sp_enabled and self.num_sp_tokens < 1:
            raise ValueError("dual_sp_enabled requires at least one family token")
        if (
            self.dual_sp_enabled
            and self.num_sp_tokens != 1
            and not self.per_token_family_choice
        ):
            raise ValueError(
                "multiple Dual-SP candidates require per_token_family_choice"
            )
        if self.ternary_last_token and not self.dual_sp_enabled:
            raise ValueError("ternary_last_token requires dual_sp_enabled")
        if self.per_token_family_choice and not self.dual_sp_enabled:
            raise ValueError(
                "per_token_family_choice requires dual_sp_enabled"
            )
        if self.ternary_last_token and self.per_token_family_choice:
            raise ValueError(
                "ternary_last_token and per_token_family_choice are "
                "mutually exclusive"
            )
        if (
            self.per_token_family_choice
            and self.num_sp_tokens > 1
            and self.pre_rotate_trailing_180
        ):
            raise ValueError(
                "multi-token family choice cannot use the last-token-only "
                "pre-rotation"
            )
        if self.ternary_last_token and not self.unified_primitive_gate:
            raise ValueError(
                "ternary_last_token requires unified_primitive_gate"
            )
        if self.dual_sp_enabled and not (
            0.0
            < self.dual_sp_scale_ratio_min
            < self.dual_sp_scale_ratio_init
            < self.dual_sp_scale_ratio_max
            < 1.0
        ):
            raise ValueError("Invalid Dual-SP scale-ratio range/initial value")
        if self.dual_sp_enabled:
            self.negative_scale_ratio_head = nn.Linear(emb_dims, 3)
            self.negative_shape_delta_head = nn.Linear(emb_dims, 2)
            self.negative_taper_delta_head = nn.Linear(emb_dims, 2)
            for layer in (
                self.negative_scale_ratio_head,
                self.negative_shape_delta_head,
                self.negative_taper_delta_head,
            ):
                nn.init.zeros_(layer.weight)
                nn.init.zeros_(layer.bias)
            initial_fraction = (
                (self.dual_sp_scale_ratio_init - self.dual_sp_scale_ratio_min)
                / (self.dual_sp_scale_ratio_max - self.dual_sp_scale_ratio_min)
            )
            self.negative_scale_ratio_head.bias.data.fill_(
                torch.logit(torch.tensor(initial_fraction)).item()
            )
        if self.ternary_last_token:
            probabilities = torch.as_tensor(
                getattr(
                    ctx,
                    'last_choice_init_probabilities',
                    (0.02, 0.49, 0.49),
                ),
                dtype=torch.float32,
            )
            if probabilities.shape != (3,) or not torch.all(probabilities > 0):
                raise ValueError(
                    "last_choice_init_probabilities must contain three "
                    "positive values for [off, SE, Dual-SP]"
                )
            probabilities = probabilities / probabilities.sum()
            self.last_choice_head = nn.Linear(emb_dims, 3)
            nn.init.zeros_(self.last_choice_head.weight)
            with torch.no_grad():
                self.last_choice_head.bias.copy_(probabilities.log())
        if self.per_token_family_choice:
            probabilities = torch.as_tensor(
                getattr(
                    ctx,
                    'family_choice_init_probabilities',
                    (0.5, 0.5),
                ),
                dtype=torch.float32,
            )
            if probabilities.shape != (2,) or not torch.all(probabilities > 0):
                raise ValueError(
                    "family_choice_init_probabilities must contain two "
                    "positive values for [SE, Dual-SP]"
                )
            probabilities = probabilities / probabilities.sum()
            self.family_choice_head = nn.Linear(emb_dims, 2)
            nn.init.zeros_(self.family_choice_head.weight)
            with torch.no_grad():
                self.family_choice_head.bias.copy_(probabilities.log())
        if not 0.0 < self.sp_epsilon_1_min < self.sp_epsilon_1_max:
            raise ValueError("Invalid SP epsilon_1 range")
        if not 0.0 < self.sp_epsilon_2_min < self.sp_epsilon_2_max:
            raise ValueError("Invalid SP epsilon_2 range")
        if not 0.0 < self.sp_taper_limit < 1.0:
            raise ValueError("sp_taper_limit must lie in (0, 1)")
        
        self.extended = getattr(ctx, 'extended', False)
        if self.extended:
            extended_non_zero_init = getattr(ctx, 'extended_non_zero_init', False)
            self.tapering_head = nn.Linear(emb_dims, 2)
            self.bending_k_head = nn.Linear(emb_dims, 3)
            self.bending_a_head = nn.Linear(emb_dims, 6)
            
            if extended_non_zero_init:            
                # Initialize tapering and bending heads with small non-zero values
                nn.init.normal_(self.tapering_head.weight, mean=0.0, std=1e-4)
                nn.init.normal_(self.tapering_head.bias, mean=0.0, std=1e-4)
                nn.init.normal_(self.bending_a_head.weight, mean=0.0, std=1e-3)
                nn.init.normal_(self.bending_a_head.bias, mean=0.0, std=1e-3)
                # Initialize the 'cos' components (indices 1, 3, 5) near 1.0 so length is non-zero
                nn.init.normal_(self.bending_a_head.bias.data[1::2], mean=1.0, std=1e-3)
                nn.init.normal_(self.bending_k_head.weight, mean=0.0, std=1e-3)
                nn.init.constant_(self.bending_k_head.bias, -3.0)
            else:
                # Initialize tapering and bending heads: tapering and bending_a to 0,
                # and initialize bending_k bias to -6 so sigmoid produces a small
                # initial bending value (sigmoid(-6) ~ 0.0025 -> near zero)
                nn.init.zeros_(self.tapering_head.weight)
                nn.init.zeros_(self.tapering_head.bias)
                nn.init.zeros_(self.bending_a_head.weight)
                nn.init.zeros_(self.bending_a_head.bias)
                # Initialize the 'cos' components (indices 1, 3, 5) to 1.0 so length is non-zero
                self.bending_a_head.bias.data[1::2] = 1.0
                nn.init.zeros_(self.bending_k_head.weight)
                nn.init.constant_(self.bending_k_head.bias, -6.0)


    def forward(self, x):
        if self.num_sp_tokens > x.shape[1]:
            raise ValueError(
                f"num_sp_tokens={self.num_sp_tokens} exceeds "
                f"the {x.shape[1]} primitive tokens"
            )
        num_se_tokens = x.shape[1] - self.num_sp_tokens

        scale_pre_activation = self.scale_head(x)
        scale = self.scale_activation(scale_pre_activation)
        
        shape_before_activation = self.shape_head(x)
        se_shape_all = self.shape_activation(shape_before_activation)
        if self.num_sp_tokens == 0:
            shape = se_shape_all
        else:
            se_shape = self.shape_activation(
                shape_before_activation[:, :num_se_tokens]
            )
            sp_shape_raw = shape_before_activation[:, num_se_tokens:]
            sp_shape = torch.stack(
                (
                    self._bounded_sigmoid(
                        sp_shape_raw[..., 0],
                        self.sp_epsilon_1_min,
                        self.sp_epsilon_1_max,
                    ),
                    self._bounded_sigmoid(
                        sp_shape_raw[..., 1],
                        self.sp_epsilon_2_min,
                        self.sp_epsilon_2_max,
                    ),
                ),
                dim=-1,
            )
            shape = torch.cat((se_shape, sp_shape), dim=1)

        q = F.normalize(self.rot_head(x), dim=-1, p=2)
        rotation = self.quat2mat(q)
        if self.pre_rotate_trailing_180:
            local_x_180 = rotation.new_tensor(
                ((1.0, 0.0, 0.0), (0.0, -1.0, 0.0), (0.0, 0.0, -1.0))
            )
            # Avoid an in-place edit on a view needed by quaternion backward.
            trailing = torch.matmul(rotation[:, -1:], local_x_180)
            rotation = torch.cat((rotation[:, :-1], trailing), dim=1)

        translation = self.t_head(x)

        legacy_exist_logits = self.exist_head(x)
        legacy_exist = self.exist_activation(
            legacy_exist_logits / self.gate_temperature
        )

        out_dict = {
            "scale": scale,
            "shape": shape,
            "rotate": rotation,
            "trans": translation,
            "exist": legacy_exist,
            "exist_logits": legacy_exist_logits,
        }
        if self.extended:
            tapering_raw = self.tapering_head(x)
            se_tapering_all = self.tapering_activation(tapering_raw)
            if self.num_sp_tokens == 0:
                tapering = se_tapering_all
            else:
                se_tapering = se_tapering_all[:, :num_se_tokens]
                sp_tapering = self.sp_taper_limit * torch.tanh(
                    tapering_raw[:, num_se_tokens:]
                )
                tapering = torch.cat((se_tapering, sp_tapering), dim=1)
            bending_k_raw = self.bending_k_head(x)
            se_bending_k_all = self.bending_k_activation(
                bending_k_raw, scale, se_tapering_all
            )
            bending_k = self.bending_k_activation(bending_k_raw, scale, tapering)
            bend_a_raw = self.bending_a_head(x)
            bend_a_raw = bend_a_raw.view(*bend_a_raw.shape[:-1], 3, 2)
            bending_a = self.bending_a_activation(bend_a_raw)
            if self.num_sp_tokens > 0:
                bending_k = torch.cat(
                    (
                        bending_k[:, :num_se_tokens],
                        torch.zeros_like(bending_k[:, num_se_tokens:]),
                    ),
                    dim=1,
                )
                bending_a = torch.cat(
                    (
                        bending_a[:, :num_se_tokens],
                        torch.zeros_like(bending_a[:, num_se_tokens:]),
                    ),
                    dim=1,
                )
            out_dict.update({"tapering": tapering, "bending_k": bending_k, "bending_a": bending_a})
            if self.ternary_last_token or self.per_token_family_choice:
                family_start = -1 if self.ternary_last_token else num_se_tokens
                out_dict.update(
                    {
                        "family_se_shape": se_shape_all[:, family_start:],
                        "family_se_tapering": se_tapering_all[:, family_start:],
                        "family_se_bending_k": se_bending_k_all[:, family_start:],
                        "family_se_bending_a": self.bending_a_activation(
                            bend_a_raw
                        )[:, family_start:],
                    }
                )
        if self.num_sp_tokens > 0:
            primitive_type = torch.full(
                x.shape[:2],
                PRIMITIVE_SUPERELLIPSOID,
                dtype=torch.uint8,
                device=x.device,
            )
            primitive_type[:, num_se_tokens:] = PRIMITIVE_SUPERPARABOLOID
            out_dict["primitive_type"] = primitive_type
        if self.dual_sp_enabled:
            sp_queries = x[:, num_se_tokens:]
            outer_scale = scale[:, num_se_tokens:]
            outer_shape = shape[:, num_se_tokens:]
            outer_tapering = out_dict["tapering"][:, num_se_tokens:]
            ratio = self._bounded_sigmoid(
                self.negative_scale_ratio_head(sp_queries),
                self.dual_sp_scale_ratio_min,
                self.dual_sp_scale_ratio_max,
            )
            negative_scale, negative_translation = (
                nested_superparaboloid_inner_parameters(
                    outer_scale,
                    rotation[:, num_se_tokens:],
                    translation[:, num_se_tokens:],
                    ratio,
                )
            )
            shape_span = outer_shape.new_tensor(
                (
                    self.sp_epsilon_1_max - self.sp_epsilon_1_min,
                    self.sp_epsilon_2_max - self.sp_epsilon_2_min,
                )
            ).reshape(1, 1, 2)
            lower = outer_shape.new_tensor(
                (self.sp_epsilon_1_min, self.sp_epsilon_2_min)
            ).reshape(1, 1, 2)
            upper = outer_shape.new_tensor(
                (self.sp_epsilon_1_max, self.sp_epsilon_2_max)
            ).reshape(1, 1, 2)
            negative_shape = torch.clamp(
                outer_shape
                + 0.35
                * shape_span
                * torch.tanh(self.negative_shape_delta_head(sp_queries)),
                min=lower,
                max=upper,
            )
            negative_tapering = torch.clamp(
                outer_tapering
                + 0.30 * torch.tanh(self.negative_taper_delta_head(sp_queries)),
                min=-self.sp_taper_limit,
                max=self.sp_taper_limit,
            )
            out_dict.update(
                {
                    "negative_scale": negative_scale,
                    "negative_shape": negative_shape,
                    "negative_tapering": negative_tapering,
                    "negative_trans": negative_translation,
                    "negative_scale_ratio": ratio,
                }
            )
        if self.ternary_last_token:
            choice_logits = self.last_choice_head(x[:, -1:])
            choice_probability = torch.softmax(choice_logits, dim=-1)
            if self.training:
                exported_choice = choice_probability
            else:
                winner = choice_probability.argmax(dim=-1, keepdim=True)
                exported_choice = torch.zeros_like(choice_probability).scatter(
                    -1, winner, 1.0
                )

            on_probability = exported_choice[..., 1:].sum(dim=-1, keepdim=True)
            conditional_sp = exported_choice[..., 2:3] / on_probability.clamp_min(
                1e-8
            )
            combined_exist = torch.cat(
                (legacy_exist[:, :-1], on_probability), dim=1
            )
            if not self.training:
                if combined_exist.shape[1] < 2:
                    raise ValueError(
                        "ternary_last_token needs at least one ordinary SE token"
                    )
                empty = (combined_exist > 0.5).sum(dim=1, keepdim=True) == 0
                fallback_index = legacy_exist[:, :-1].argmax(
                    dim=1, keepdim=True
                )
                fallback = torch.zeros_like(combined_exist)
                fallback.scatter_(1, fallback_index, 1.0)
                combined_exist = torch.where(empty, fallback, combined_exist)
            out_dict.update(
                {
                    "legacy_exist": legacy_exist,
                    "legacy_exist_logits": legacy_exist_logits,
                    "last_choice_logits": choice_logits,
                    "last_choice_probability": choice_probability,
                    "sp_family_probability": conditional_sp,
                    "exist": combined_exist,
                }
            )

            selected_sp = exported_choice[..., 2] > 0.5
            out_dict["primitive_type"] = out_dict["primitive_type"].clone()
            out_dict["primitive_type"][:, -1] = torch.where(
                selected_sp.squeeze(-1),
                out_dict["primitive_type"].new_tensor(
                    PRIMITIVE_SUPERPARABOLOID
                ),
                out_dict["primitive_type"].new_tensor(
                    PRIMITIVE_SUPERELLIPSOID
                ),
            )
        elif self.per_token_family_choice:
            family_logits = self.family_choice_head(x[:, num_se_tokens:])
            family_probability = torch.softmax(family_logits, dim=-1)
            soft_sp_probability = family_probability[..., 1:2]
            if self.training:
                exported_family = family_probability
            else:
                winner = family_probability.argmax(dim=-1, keepdim=True)
                exported_family = torch.zeros_like(family_probability).scatter(
                    -1, winner, 1.0
                )
            sp_probability = exported_family[..., 1:2]
            selected_sp = sp_probability[..., 0] > 0.5
            out_dict["primitive_type"] = out_dict["primitive_type"].clone()
            out_dict["primitive_type"][:, num_se_tokens:] = torch.where(
                selected_sp,
                out_dict["primitive_type"].new_tensor(
                    PRIMITIVE_SUPERPARABOLOID
                ),
                out_dict["primitive_type"].new_tensor(
                    PRIMITIVE_SUPERELLIPSOID
                ),
            )
            out_dict.update(
                {
                    "family_choice_logits": family_logits,
                    "family_choice_probability": family_probability,
                    "sp_family_soft_probability": soft_sp_probability,
                    "sp_family_selected": (
                        family_probability.argmax(dim=-1, keepdim=True) == 1
                    ),
                    "sp_family_probability": sp_probability,
                }
            )
        return out_dict

    @staticmethod
    def _bounded_sigmoid(x, lower, upper):
        return lower + (upper - lower) * torch.sigmoid(x)
        
    @staticmethod  
    def quat2mat(quat):
        """Normalize the quaternion and convert it to rotation matrix"""
        B = quat.shape[0]
        N = quat.shape[1]
        quat = F.normalize(quat, dim=2)
        quat = quat.contiguous().view(-1,4)
        w, x, y, z = quat[:,0], quat[:,1], quat[:,2], quat[:,3]
        w2, x2, y2, z2 = w.pow(2), x.pow(2), y.pow(2), z.pow(2)
        wx, wy, wz = w*x, w*y, w*z
        xy, xz, yz = x*y, x*z, y*z
        rotMat = torch.stack([w2 + x2 - y2 - z2, 2*xy - 2*wz, 2*wy + 2*xz,
                            2*wz + 2*xy, w2 - x2 + y2 - z2, 2*yz - 2*wx,
                            2*xz - 2*wy, 2*wx + 2*yz, w2 - x2 - y2 + z2], dim=1).view(B, N, 3, 3)
        rotMat = rotMat.view(B,N,3,3)
        return rotMat
    
    @staticmethod 
    def scale_activation(x):
        return torch.sigmoid(x) 
    
    @staticmethod 
    def shape_activation(x):
        return 0.1 + 1.8 * torch.sigmoid(x)
    
    @staticmethod 
    def exist_activation(x):
        return torch.sigmoid(x)
    
    @staticmethod 
    def tapering_activation(x):
        return torch.tanh(x)
    
    @staticmethod 
    def bending_k_activation(x, scale, taper):
        s = scale#.detach()
        tap = taper#.detach()
        s_x, s_y, s_z = s[..., 0:1], s[..., 1:2], s[..., 2:3]
        
        # Apply tapering to effective scales
        s_x_eff = s_x * (1 + torch.abs(tap[..., 0:1]))
        s_y_eff = s_y * (1 + torch.abs(tap[..., 1:2]))
        s_z_eff = s_z
    
        # Thickness Constraint
        t_x = torch.amax(torch.cat([s_y_eff, s_z_eff], dim=-1), dim=-1, keepdim=True)
        t_y = torch.amax(torch.cat([s_x_eff, s_z_eff], dim=-1), dim=-1, keepdim=True)
        t_z = torch.amax(torch.cat([s_x_eff, s_y_eff], dim=-1), dim=-1, keepdim=True)
        thickness_limit = torch.cat([t_x, t_y, t_z], dim=-1)
        
        # Global Loop Constraint (Circumference > Length)
        loop_limit = torch.cat([s_x_eff, s_y_eff, s_z_eff], dim=-1) / torch.pi
        
        min_radius_xyz = torch.maximum(thickness_limit, loop_limit)
        
        # Reorder to (z, x, y) for bending channels
        min_radius = torch.cat([
            min_radius_xyz[..., 2:3],
            min_radius_xyz[..., 0:1],
            min_radius_xyz[..., 1:2],
        ], dim=-1)
        return torch.sigmoid(x) / min_radius
    
    @staticmethod 
    def bending_a_activation(x):
        # x is shape (..., 3, 2) representing (sin, cos)
        # atan2 natively returns an angle in the range [-pi, pi]
        return torch.atan2(x[..., 0], x[..., 1])
