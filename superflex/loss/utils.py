import torch 
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from scipy.optimize import linear_sum_assignment

from superflex.loss.sampler import EqualDistanceSamplerSQ
from superflex.utils.safe_operations import safe_pow, safe_mul

def parametric_to_points_extended(
    translation,
    rotation,
    scale,
    shape,
    tapering,
    bending_k,
    bending_a,
    etas,
    omegas
):
    """
    Given the sampling steps in the parametric space, get the actual 3D points
    with tapering and bending deformations applied.
    """
    def fexp(x, p):
        return torch.sign(x)*(torch.abs(x)**p)

    def apply_bending_axis_pt(x_c, y_c, z_c, val_kb, val_alpha, axis):
        """Batched, differentiable bending along a given axis."""
        if axis == 'z':
            u, v, w = x_c, y_c, z_c
        elif axis == 'x':
            u, v, w = y_c, z_c, x_c
        elif axis == 'y':
            u, v, w = z_c, x_c, y_c

        sin_alpha = torch.sin(val_alpha)
        cos_alpha = torch.cos(val_alpha)

        beta = torch.atan2(v, u)
        r = torch.sqrt(u**2 + v**2) * torch.cos(val_alpha - beta)

        # Differentiable check to avoid division by zero when kb ~ 0
        mask = (torch.abs(val_kb) >= 1e-3)
        kb_safe = torch.where(mask, val_kb, val_kb.new_tensor(1e-3))

        inv_kb = 1.0 / kb_safe
        gamma = w * kb_safe
        rho = inv_kb - r
        R = inv_kb - rho * torch.cos(gamma)

        expr = (R - r)
        u_bent = u + expr * cos_alpha
        v_bent = v + expr * sin_alpha
        w_bent = rho * torch.sin(gamma)

        # Apply transformation only where kb >= 1e-3
        u_out = torch.where(mask, u_bent, u)
        v_out = torch.where(mask, v_bent, v)
        w_out = torch.where(mask, w_bent, w)

        if axis == 'z':
            return u_out, v_out, w_out
        elif axis == 'x':
            return w_out, u_out, v_out
        elif axis == 'y':
            return v_out, w_out, u_out

    B = scale.shape[0]  # batch size
    M = scale.shape[1]  # number of primitives

    # Make sure that all tensors have the right shape
    a1 = scale[:, :, 0].unsqueeze(-1)  # size BxMx1
    a2 = scale[:, :, 1].unsqueeze(-1)  # size BxMx1
    a3 = scale[:, :, 2].unsqueeze(-1)  # size BxMx1
    e1 = shape[:, :, 0].unsqueeze(-1)  # size BxMx1
    e2 = shape[:, :, 1].unsqueeze(-1)  # size BxMx1

    x = a1 * fexp(torch.cos(etas), e1) * fexp(torch.cos(omegas), e2)
    y = a2 * fexp(torch.cos(etas), e1) * fexp(torch.sin(omegas), e2)
    z = a3 * fexp(torch.sin(etas), e1)

    # Clamp magnitude to avoid NaN/Inf in normal computation
    x = ((x > 0).float() * 2 - 1) * torch.max(torch.abs(x), x.new_tensor(1e-6))
    y = ((y > 0).float() * 2 - 1) * torch.max(torch.abs(y), y.new_tensor(1e-6))
    z = ((z > 0).float() * 2 - 1) * torch.max(torch.abs(z), z.new_tensor(1e-6))

    # --- Apply Tapering ---
    kx = tapering[:, :, 0].unsqueeze(-1)
    ky = tapering[:, :, 1].unsqueeze(-1)
    z_norm = z / a3
    fx = kx * z_norm + 1.0
    fy = ky * z_norm + 1.0
    x = x * fx
    y = y * fy

    # --- Apply Bending ---
    x, y, z = apply_bending_axis_pt(
        x, y, z,
        bending_k[:, :, 2].unsqueeze(-1),
        bending_a[:, :, 2].unsqueeze(-1),
        'y'
    )
    x, y, z = apply_bending_axis_pt(
        x, y, z,
        bending_k[:, :, 1].unsqueeze(-1),
        bending_a[:, :, 1].unsqueeze(-1),
        'x'
    )
    x, y, z = apply_bending_axis_pt(
        x, y, z,
        bending_k[:, :, 0].unsqueeze(-1),
        bending_a[:, :, 0].unsqueeze(-1),
        'z'
    )

    pts = torch.stack([x, y, z], -1)
    pts_world = torch.matmul(
        rotation.unsqueeze(2),    # (B, P, 1, 3, 3)
        pts.unsqueeze(-1)        # (B, P, N, 3, 1)
    ).squeeze(-1) + translation.unsqueeze(2)
    return pts_world

def inverse_bending_axis(x, y, z, kb, alpha, axis):
    if axis == 'z':
        u, v, w = x, y, z
    elif axis == 'x':
        u, v, w = y, z, x
    elif axis == 'y':
        u, v, w = z, x, y
    else:
            return x, y, z

    # Precompute reciprocal efficiently
    inv_kb = 1.0 / (kb + 1e-6)
    
    angle_offset = torch.atan2(v, u)
    R = torch.sqrt(u**2 + v**2) * torch.cos(alpha - angle_offset)
    gamma = torch.atan2(w, inv_kb - R)
    r = inv_kb - torch.sqrt(w**2 + (inv_kb - R)**2)
    
    u = u - (R - r) * torch.cos(alpha)
    v = v - (R - r) * torch.sin(alpha)
    w = inv_kb * gamma

    if axis == 'z':
        return u, v, w
    elif axis == 'x':
        return w, u, v
    elif axis == 'y':
        return v, w, u



def sdf_batch(points, out_dict, use_floor=False):
    """Corrected SE radial field; stable inverse deformation, no safe_mul bias.

    Ordinary SE only. Keep the original optional bounding-sphere floor.
    This is not a world-space Euclidean SDF for deformed primitives.
    The center has no unique radial direction; use the local x-axis limit.
    """
    from superflex.experiments.dualse_matched.radial_geometry import canonical_points
    primitive_type = out_dict.get('primitive_type')
    if primitive_type is not None and not bool((primitive_type == 0).all()):
        raise ValueError('Corrected sdf_batch accepts ordinary SE geometry only')
    scale, shape = out_dict['scale'], out_dict['shape']
    valid = (torch.isfinite(scale).all() & (scale > 0).all()
             & torch.isfinite(shape).all() & (shape > 0).all())
    if not bool(valid):
        raise ValueError('SE scales and shape exponents must be finite and strictly positive')
    local, canonical = canonical_points(points, out_dict)
    tiny = torch.finfo(points.dtype).tiny
    logxyz = canonical.abs().clamp_min(tiny).log() - scale[:, :, None].log()
    e1, e2 = shape[..., 0, None], shape[..., 1, None]
    logxy = torch.logaddexp(2 / e2 * logxyz[..., 0], 2 / e2 * logxyz[..., 1])
    logh = e1 / 2 * torch.logaddexp(e2 / e1 * logxy, 2 / e1 * logxyz[..., 2])
    r0 = torch.linalg.vector_norm(local, dim=-1)
    center = r0 <= 1e-10
    # Mask before exp: a discarded center branch must not create Inf/NaN
    # in backward. Evaluate radius as exp(log(r0)-logH), never exp(-logH)
    # alone, which could overflow at a tiny but valid radius.
    logr = r0.clamp_min(tiny).log()
    log_surface_radius = torch.where(center, torch.zeros_like(logr), logr - logh)
    radius = torch.exp(log_surface_radius)
    distance = torch.where(center, -scale[..., 0, None], r0 - radius)
    if use_floor:
        distance = torch.maximum(distance, r0 - torch.linalg.vector_norm(scale, dim=-1)[..., None])
    return distance
