"""Shared radial surrogate for ordinary and upper/lower asymmetric SEs.

Analytic radial distance without nonrigid deformation; with bending/tapering,
uses SuperFlex's inverse-deformation field convention, NOT exact world SDF.
CSG difference uses max(d_outer,-d_inner), also NOT an exact signed distance.
"""
import torch


def _taper_bounds(scale, tapering):
    if tapering is None:
        return scale
    return torch.cat((scale[..., :2] * (1 + tapering.abs()), scale[..., 2:]), -1)


def _bend_bounds(bounds, k, angle, axis):
    """Conservative AABB after one forward bend, including the k=0 limit."""
    indices = {'z': (0, 1, 2), 'x': (1, 2, 0), 'y': (2, 0, 1)}[axis]
    u, v, w = (bounds[..., j] for j in indices)
    ca, sa = angle.cos().abs(), angle.sin().abs()
    radius = ca*u + sa*v
    ak = torch.where(k.abs() >= 1e-3, k.abs(), torch.zeros_like(k))
    # 1-cos(theta) <= theta^2/2; |sin(theta)| <= |theta|.
    displacement = .5*ak*w.square()*(1 + ak*radius)
    changed = (u + ca*displacement, v + sa*displacement, w*(1 + ak*radius))
    return torch.stack([changed[indices.index(j)] for j in range(3)], -1)


def safe_bending(scales, taperings, requested_k, angles):
    """One shared k safe for EVERY supplied component and all three bends.

    Bounds are propagated in forward order (y,x,z). Both rho>0 and
    |k*w|<pi are enforced, so the atan2 inverse stays on its unique branch.
    The 5% margin is geometric, not a loss weight or a training warmup.
    """
    bounds = [_taper_bounds(s, t) for s, t in zip(scales, taperings)]
    result = [None, None, None]
    for index, axis in ((2, 'y'), (1, 'x'), (0, 'z')):
        indices = {'z': (0, 1, 2), 'x': (1, 2, 0), 'y': (2, 0, 1)}[axis]
        angle = angles[..., index]
        limits = []
        for b in bounds:
            u, v, w = (b[..., j] for j in indices)
            radial_extent = angle.cos().abs()*u + angle.sin().abs()*v
            limits.append(torch.minimum(.95/radial_extent.clamp_min(1e-12),
                                        (.95*torch.pi)/w.clamp_min(1e-12)))
        limit = torch.stack(limits).amin(0)
        requested = requested_k[..., index]
        k = requested.sign()*torch.minimum(requested.abs(), limit)
        result[index] = k
        bounds = [_bend_bounds(b, k, angle, axis) for b in bounds]
    return torch.stack(result, -1)


def component_bounds(g):
    """World AABB containing the complete forward-deformed component."""
    b = _taper_bounds(g['scale'], g.get('tapering'))
    if 'bending_k' in g:
        for index, axis in ((2, 'y'), (1, 'x'), (0, 'z')):
            b = _bend_bounds(b, g['bending_k'][..., index], g['bending_a'][..., index], axis)
    extent = torch.matmul(g['rotate'].abs(), b[..., None]).squeeze(-1)
    return g['trans'] - extent, g['trans'] + extent


def _inverse_axis(x,y,z,k,angle,axis):
    u,v,w={'z':(x,y,z),'x':(y,z,x),'y':(z,x,y)}[axis]
    # Match the shared forward deformation's activation threshold. Rationalized
    # inverse avoids subtracting two huge radii at small k in float32.
    active=k.abs()>=1e-3;safe=torch.where(active,k,torch.ones_like(k))
    ca,sa=angle.cos(),angle.sin();r=u*ca+v*sa
    length=torch.sqrt(((1-safe*r).square()+(safe*w).square()).clamp_min(1e-20))
    recovered=(2*r-safe*(r.square()+w.square()))/(1+length)
    uu=u+(recovered-r)*ca;vv=v+(recovered-r)*sa
    angle_y, angle_x = safe*w, 1-safe*r
    # Mask BEFORE atan2: masking its result still backpropagates 0 * NaN
    # through atan2(0, 0). The bend center has no unique inverse angle.
    # Use angle zero in a tiny dimensionless neighborhood (also outside the
    # safe component's radial margin), and for every inactive bend.
    regular = active & (angle_x.square()+angle_y.square() > 1e-20)
    angle_y = torch.where(regular, angle_y, torch.zeros_like(angle_y))
    angle_x = torch.where(regular, angle_x, torch.ones_like(angle_x))
    ww=torch.atan2(angle_y,angle_x)/safe
    uu=torch.where(active,uu,u);vv=torch.where(active,vv,v);ww=torch.where(active,ww,w)
    return {'z':(uu,vv,ww),'x':(ww,uu,vv),'y':(vv,ww,uu)}[axis]


def canonical_points(points,g):
    # [B,N,3] -> [B,P,N,3]
    local=torch.einsum('bpni,bpij->bpnj',points[:,None]-g['trans'][:,:,None],g['rotate'])
    x,y,z=local.unbind(-1)
    if 'bending_k' in g:
        for i,axis in enumerate(('z','x','y')):
            x,y,z=_inverse_axis(x,y,z,g['bending_k'][...,i,None],g['bending_a'][...,i,None],axis)
    if 'tapering' in g:
        sz=g['scale'][...,2,None]
        factors=1+g['tapering'][:,:,None,:]*z[...,None]/sz[...,None]
        factors=torch.where(factors>=0,1.,-1.)*factors.abs().clamp_min(1e-6)
        x=x/factors[...,0];y=y/factors[...,1]
    return local,torch.stack((x,y,z),-1)


def radial_distance(points,g):
    # The head clamps the OUTER scale before deriving the inner geometry.
    # Never independently enlarge the inner component here.
    scale=g['scale']
    local,canonical=canonical_points(points,g)
    # Choose the half AFTER undoing the placement/deformation.
    lower=g['shape'][...,0,None];top=g.get('top_epsilon',g['shape'][...,0])[...,None]
    e1=torch.where(canonical[...,2]>=0,top,lower);e2=g['shape'][...,1,None]
    logxyz=(canonical/scale[:,:,None]).abs().clamp_min(1e-12).log()
    logrho=(e2/2)*torch.logsumexp((2/e2[...,None])*logxyz[...,:2],dim=-1)
    logq=torch.logaddexp((2/e1)*logrho,(2/e1)*logxyz[...,2]);logh=(e1/2)*logq
    # Using r0/H directly is ill-conditioned at the exact center. Use a
    # deterministic local x-direction value there, rather than a false zero.
    r0=torch.linalg.vector_norm(local,dim=-1)
    distance=r0*(1-torch.exp(-logh))
    return torch.where(r0>1e-10,distance,-scale[...,0,None].expand_as(distance))


def components(output):
    keys=('scale','shape','rotate','trans','tapering','bending_k','bending_a')
    se={k:output[k] for k in keys if k in output}
    outer={k:v[:,-1:] for k,v in se.items()}
    outer['top_epsilon']=output['dualse_outer_top']
    inner={k:v for k,v in outer.items()}
    inner.update(scale=output['dualse_inner_scale'],shape=output['dualse_inner_shape'],
                 trans=output['dualse_inner_trans'],top_epsilon=output['dualse_inner_top'])
    if 'bending_k' in se:
        # Reapply deterministically for loaded prediction dictionaries too.
        requested = se['bending_k']
        se = dict(se, bending_k=safe_bending([se['scale']], [se.get('tapering')], requested, se['bending_a']))
        joint = safe_bending([outer['scale'], inner['scale']],
                             [outer.get('tapering'), inner.get('tapering')],
                             output.get('dualse_bending_k', requested[:, -1:]), outer['bending_a'])
        outer = dict(outer, bending_k=joint)
        inner = dict(inner, bending_k=joint)
    return se,outer,inner


def candidate_distances(points,output):
    se,outer,inner=components(output)
    ds=radial_distance(points,se)
    dd=torch.maximum(radial_distance(points,outer),-radial_distance(points,inner))
    return ds,dd


def hard_occupancy(points,output):
    ds,dd=candidate_distances(points,output)
    choose=output['dualse_family_probability'].argmax(-1)==1
    final=torch.where(choose[...,None],dd,ds[:,-1:])
    distances=torch.cat((ds[:,:-1],final),dim=1)
    return ((distances<=0)&(output['exist']>0.5)).any(dim=1)
