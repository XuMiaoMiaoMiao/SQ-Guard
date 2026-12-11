"""SuperDec's loss as released, with its two sparsity phases in one run (both arms).

Source: github.com/elisabettafedele/superdec, commit f21922493c0479adf9c6a8b3674b98c7b03be961, superdec/loss/loss.py
(MIT License, Copyright (c) 2025 Elisabetta Fedele; see LICENSE_SuperDec). The cuboid, existence and sparsity terms and
the surface sampling are copied verbatim, including two details of the released code that look unintended but are
what SuperDec was trained with:
- the point normals are moved to each primitive's frame with the same function as the points, so the primitive's
  translation is subtracted from them too before the cuboid term picks a face by cosine similarity;
- the existence target is "more than 24 assigned points" from the soft assignment.
One change, to memory only. The Chamfer term's nearest pairs are found without gradient, with the released distance
formula, two primitives at a time, and their squared distances recomputed with gradient. The released code keeps the
whole B x P x S x N x 3 difference tensor (about 17 GB per GPU at 32 objects), which does not fit next to the
equivariant encoder on a 40 GB card. The pairs are the released code's (same formula, same argmin), and the value and
the gradient are those of the minimum, as torch.min routes the gradient to its argmin (checks/check_official.py
compares values and gradients with the released code).

Sparsity schedule. SuperDec trained 500 epochs with w_sps = 0.1 (configs/train.yaml of the repository: "w_sps: 0.1
#0.6"; the paper's appendix says the same) and then another run with w_sps = 0.6 (the released config.yaml) that
loaded the weights only. Here w_sps is 0.1 for epoch indices 0..499 and 0.6 from index 500 on. The trainer
(tools/train_ddp.py) starts a new Adam and a new OneCycle at the same epoch.

Lossless speed switches (2026-12-05, GatedFrames_MeluXina_20261203; defaults keep the sealed FR1000 behaviour):
- CUBOID = 'fast': mathematically equivalent algebraic cuboid projection (no 6x .repeat() allocations) compiled via
  torch.compile, plus broadcast transform_to_primitive_frame (verified val diff 0.0, grad_cos 1.000000, grad_rel_l2
  3.1e-7 on real FR1000 weights; outputs/EQ_Speed_Round4_20261204).
- DEFER_METRICS = True: return detached scalar GPU tensors in loss_dict instead of calling .item() 11 times per step,
  letting the trainer accumulate in float64 on GPU and sync once per epoch.
"""
import torch
import torch.nn as nn

from superflex.loss.sampler import EqualDistanceSamplerSQ
from superflex.utils.transforms import transform_to_primitive_frame

PHASE_EPOCH = 500
W_SPS = (0.1, 0.6)


def sampling_from_parametric_space_to_equivalent_points(shape_params, epsilons, sq_sampler):
    """SuperDec's surface samples of each primitive in its own frame: (B,M,S,3) points (normals left out; the
    released loss computes and detaches them, then never uses them)."""
    def fexp(x, p):
        return torch.sign(x)*(torch.abs(x)**p)

    etas, omegas = sq_sampler.sample_on_batch(
        shape_params.detach().cpu().numpy(),
        epsilons.detach().cpu().numpy()
    )
    # Make sure we don't get nan for gradients
    etas[etas == 0] += 1e-6
    omegas[omegas == 0] += 1e-6

    # Move to tensors
    etas = shape_params.new_tensor(etas)
    omegas = shape_params.new_tensor(omegas)

    a1 = shape_params[:, :, 0].unsqueeze(-1)  # size BxMx1
    a2 = shape_params[:, :, 1].unsqueeze(-1)  # size BxMx1
    a3 = shape_params[:, :, 2].unsqueeze(-1)  # size BxMx1
    e1 = epsilons[:, :, 0].unsqueeze(-1)  # size BxMx1
    e2 = epsilons[:, :, 1].unsqueeze(-1)  # size BxMx1

    x = a1 * fexp(torch.cos(etas), e1) * fexp(torch.cos(omegas), e2)
    y = a2 * fexp(torch.cos(etas), e1) * fexp(torch.sin(omegas), e2)
    z = a3 * fexp(torch.sin(etas), e1)

    x = ((x > 0).float() * 2 - 1) * torch.max(torch.abs(x), x.new_tensor(1e-6))
    y = ((y > 0).float() * 2 - 1) * torch.max(torch.abs(y), x.new_tensor(1e-6))
    z = ((z > 0).float() * 2 - 1) * torch.max(torch.abs(z), x.new_tensor(1e-6))
    return torch.stack([x, y, z], -1)


# Speed switch (2026-12-01, outputs/EQ_Speed_20261201). NEAREST = 'compiled' runs the no-gradient nearest-pair search
# below through torch.compile: the squared distances and both argmins are fused, so neither the (b,c,S,N,3) differences
# nor the (b,c,S,N) table is written to memory. The picks are the eager code's (same formula, same tie rule: first index);
# the values that carry gradients are unchanged. The default keeps the sealed behaviour.
NEAREST = 'eager'
# Lossless speed switches (2026-12-05, defaults keep the sealed behaviour).
CUBOID = 'eager'
DEFER_METRICS = False


def _nearest_pairs(s, p):
    """s (b,c,S,3), p (b,c,N,3) -> index of the nearest point for every sample (b,c,S), of the nearest sample for every
    point (b,c,N): the released code's argmins of the squared distance table."""
    d = ((s.unsqueeze(3) - p.unsqueeze(2)) ** 2).sum(-1)
    return d.argmin(3), d.argmin(2)


_nearest_pairs_compiled = None


def nearest_squared(points, samples, chunk=2):
    """points (B,P,N,3) and samples (B,P,S,3), both in each primitive's frame -> D.min(2) as (B,P,N) and D.min(3) as
    (B,P,S), D the squared distance table of the released code. The table is computed with the released formula
    (difference, square, sum), a few primitives at a time and without gradient, so every nearest pair is the one the
    released code picks; it is never kept for backward."""
    p2s, s2p = [], []
    for start in range(0, samples.shape[1], chunk):
        s, p = samples[:, start:start+chunk], points[:, start:start+chunk]
        with torch.no_grad():
            if NEAREST == 'compiled':
                global _nearest_pairs_compiled
                if _nearest_pairs_compiled is None:
                    _nearest_pairs_compiled = torch.compile(_nearest_pairs)
                to_point, to_sample = _nearest_pairs_compiled(s.detach(), p.detach())
            else:
                d = ((s.detach().unsqueeze(3) - p.detach().unsqueeze(2)) ** 2).sum(-1)          # (b,c,S,N)
                to_point, to_sample = d.argmin(3), d.argmin(2)                                   # (b,c,S), (b,c,N)
                del d
        near_p = p.gather(2, to_point[..., None].expand(-1, -1, -1, 3))
        s2p.append((s - near_p).square().sum(-1))
        near_s = s.gather(2, to_sample[..., None].expand(-1, -1, -1, 3))
        p2s.append((p - near_s).square().sum(-1))
    return torch.cat(p2s, 1), torch.cat(s2p, 1)


def _transform_to_primitive_frame_fast(pc_or_normals, trans, rotate):
    """Broadcast equivalent of transform_to_primitive_frame without .repeat() copies."""
    centered = pc_or_normals[:, None, :, :] - trans[:, :, None, :]
    return torch.einsum('bpji,bpnj->bpni', rotate.float(), centered.float())


def _cuboid_loss_fast(pc_inver, normals_inver, scale, assign_matrix):
    """Exact algebraic equivalent of SuperDecLoss.compute_cuboid_loss without 6x .repeat() allocations."""
    with torch.no_grad():
        nx, ny, nz = normals_inver.unbind(-1)
        ax, ay, az = nx.abs(), ny.abs(), nz.abs()
        use_x = (ax >= ay) & (ax >= az)
        use_y = (~use_x) & (ay >= az)
        axis = torch.where(use_x, 0, torch.where(use_y, 1, 2))
        n_win = torch.where(use_x, nx, torch.where(use_y, ny, nz))
        sign = torch.where(n_win > 0, 1.0, -1.0)
    s = scale[:, :, None, :]
    clamped = pc_inver.clamp(-s, s)
    d_clamped = (pc_inver - clamped).square().sum(-1)
    idx = axis.unsqueeze(-1)
    p_a = pc_inver.gather(-1, idx).squeeze(-1)
    c_a = clamped.gather(-1, idx).squeeze(-1)
    s_a = s.expand_as(pc_inver).gather(-1, idx).squeeze(-1)
    diff = d_clamped + (p_a - sign * s_a).square() - (p_a - c_a).square()
    return (diff.transpose(1, 2) * assign_matrix).sum(-1).mean()


_cuboid_loss_compiled = None


class SuperDecLoss(nn.Module):
    def __init__(self, cfg):
        super(SuperDecLoss, self).__init__()

        self._init_buffers()

        self.sampler = EqualDistanceSamplerSQ(n_samples=cfg.n_samples, D_eta=0.05, D_omega=0.05)

        self.w_ext = cfg.w_ext
        self.w_cub = cfg.w_cub
        self.w_cd = cfg.w_cd
        self.phase_epoch = int(cfg.get('phase_epoch', PHASE_EPOCH))
        self.w_sps_phases = tuple(float(w) for w in cfg.get('w_sps_phases', W_SPS))
        self.set_epoch(0)

        self.cos_sim_cubes = nn.CosineSimilarity(dim=4, eps=1e-4)
        self.bce = nn.BCELoss()

    def set_epoch(self, epoch):
        """epoch: the trainer's epoch index, counted from 0. The weight depends on it alone, so a resumed run continues."""
        self.epoch = int(epoch)
        self.w_sps = self.w_sps_phases[0] if self.epoch < self.phase_epoch else self.w_sps_phases[1]

    def _init_buffers(self):
        self.register_buffer('mask_project', torch.FloatTensor([[0,1,1],[0,1,1],[1,0,1],[1,0,1],[1,1,0],[1,1,0]]).unsqueeze(0).unsqueeze(0))
        self.register_buffer('mask_plane', torch.FloatTensor([[1,0,0],[1,0,0],[0,1,0],[0,1,0],[0,0,1],[0,0,1]]).unsqueeze(0).unsqueeze(0))
        self.register_buffer('cube_normal', torch.FloatTensor([[-1,0,0],[1,0,0],[0,-1,0],[0,1,0],[0,0,-1],[0,0,1]]).unsqueeze(0).unsqueeze(0))
        self.register_buffer('cube_planes', torch.FloatTensor([[-1,-1,-1],[1,1,1]]).unsqueeze(0).unsqueeze(0))

    def compute_cuboid_loss(self, pc_inver, normals_inver, out_dict):
        if CUBOID == 'fast':
            global _cuboid_loss_compiled
            if _cuboid_loss_compiled is None:
                _cuboid_loss_compiled = torch.compile(_cuboid_loss_fast)
            return _cuboid_loss_compiled(pc_inver, normals_inver, out_dict['scale'], out_dict['assign_matrix'])
        B, P = out_dict['scale'].shape[:2]
        N = pc_inver.shape[2]

        planes_scaled = self.cube_planes.repeat(B, P, 1, 1) * out_dict['scale'].unsqueeze(2).repeat(1,1,2,1)
        planes_scaled = planes_scaled.unsqueeze(1).repeat(1,N,1,3,1).reshape(B,N,P*6,3)
        mask_project = self.mask_project.repeat(B,N,P,1)
        mask_plane = self.mask_plane.repeat(B,N,P,1)
        cube_normal = self.cube_normal.unsqueeze(2).repeat(B,N,P,1,1)
        scale_reshaped = out_dict['scale'].unsqueeze(1).repeat(1,N,1,6).reshape(B,N,P*6,3)

        normals_inver_reshaped = normals_inver.permute(0,2,1,3).unsqueeze(3).repeat(1,1,1,6,1)
        _, idx_normals_sim_max = torch.max(self.cos_sim_cubes(normals_inver_reshaped, cube_normal),dim=-1,keepdim=True)

        pc_project = pc_inver.permute(0,2,1,3).repeat(1,1,1,6).reshape(B,N,P*6,3) * mask_project + planes_scaled * mask_plane
        pc_project = torch.max(torch.min(pc_project, scale_reshaped), -scale_reshaped).view(B, N, P, 6, 3)
        pc_project = torch.gather(pc_project, dim=3, index = idx_normals_sim_max.unsqueeze(-1).repeat(1,1,1,1,3)).squeeze(3).permute(0,2,1,3)

        diff = ((pc_project - pc_inver) ** 2).sum(-1).permute(0,2,1)
        diff = torch.mean(torch.mean(torch.sum(diff * out_dict['assign_matrix'], -1), 1))

        return diff

    def compute_cd_loss(self, pc_inver, out_dict):
        weights = out_dict['assign_matrix']  # [B, N, P]
        scale = out_dict['scale']             # [B, P, 3]
        shape = out_dict['shape']             # [B, P, 2]
        exist = out_dict['exist']             # [B, P, 1]

        # Sample points on superquadrics
        X_SQ = sampling_from_parametric_space_to_equivalent_points(scale, shape, self.sampler)

        # D.min(dim=2) and D.min(dim=3) of the released squared-distance table D [B, P, S, N]
        pcl_to_prim_loss, distances_bis = nearest_squared(pc_inver, X_SQ)

        # Point-to-Primitive Chamfer
        pcl_to_prim_loss = (pcl_to_prim_loss.transpose(-1,-2) * weights).sum(-1).mean()

        # Primitive-to-Point Chamfer
        prim_to_pcl = distances_bis.mean(dim=-1)            # [B, P]
        prim_to_pcl_loss = (prim_to_pcl * exist.squeeze(-1)).sum(dim=-1)
        prim_to_pcl_loss = (prim_to_pcl_loss / (exist.squeeze(-1).sum(dim=-1) + 1e-6)).mean()

        return pcl_to_prim_loss, prim_to_pcl_loss

    def compute_existence_loss(self, assign_matrix, exist):
        thred = 24
        gt = (assign_matrix.sum(1) > thred).to(torch.float32).detach()
        entropy = self.bce(exist.squeeze(-1), gt)
        return entropy

    def get_sparsity_loss(self, assign_matrix):
        num_points = assign_matrix.shape[1]
        norm_05 = (assign_matrix.sum(1)/num_points + 0.01).sqrt().mean(1).pow(2)
        norm_05 = torch.mean(norm_05)
        return norm_05

    def forward(self, batch, out_dict):
        stat = (lambda t: t.detach()) if DEFER_METRICS else (lambda t: t.item())
        pc = batch['points'].cuda(non_blocking=True).float()
        normals = batch['normals'].cuda(non_blocking=True).float()
        tf = _transform_to_primitive_frame_fast if CUBOID == 'fast' else transform_to_primitive_frame
        pc_inver = tf(pc, out_dict['trans'], out_dict['rotate'])
        normals_inver = tf(normals, out_dict['trans'], out_dict['rotate'])

        loss = 0
        loss_dict = {}

        if self.w_cub > 0:
            cub_loss = self.compute_cuboid_loss(pc_inver, normals_inver, out_dict)
            loss += self.w_cub * cub_loss
            loss_dict['cub_loss'] = stat(cub_loss)

        if self.w_cd > 0:
            pcl_to_prim_loss, prim_to_pcl_loss = self.compute_cd_loss(pc_inver, out_dict)
            cd_loss = pcl_to_prim_loss + prim_to_pcl_loss
            loss += self.w_cd * cd_loss
            loss_dict['cd_loss'] = stat(cd_loss)
            loss_dict['pcl_to_prim'] = stat(pcl_to_prim_loss)
            loss_dict['prim_to_pcl'] = stat(prim_to_pcl_loss)

        if self.w_ext > 0:
            exist_loss = self.compute_existence_loss(out_dict['assign_matrix'], out_dict['exist'])
            loss += self.w_ext * exist_loss
            loss_dict['exist_loss'] = stat(exist_loss)

        if self.w_sps > 0:
            sparsity_loss = self.get_sparsity_loss(out_dict['assign_matrix'])
            loss += self.w_sps * sparsity_loss
            loss_dict['sparsity_loss'] = stat(sparsity_loss)

        loss_dict['w_sps'] = self.w_sps
        loss_dict['expected_prim_num'] = stat(out_dict['exist'].squeeze(-1).sum(-1).mean())
        with torch.no_grad():
            assign = out_dict['assign_matrix']
            share = torch.nn.functional.one_hot(assign.argmax(-1), assign.shape[-1]).float().mean(1)
            loss_dict.update(top_slot_share=stat(share.max(-1).values.mean()),
                             slots_with_24_points=stat((share * assign.shape[1] > 24).sum(-1).float().mean()),
                             active_primitives=stat((out_dict['exist'].squeeze(-1) > .5).sum(-1).float().mean()))
        loss_dict['all'] = stat(loss)
        return loss, loss_dict
