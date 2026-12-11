"""Dedicated material-mesh adapter, using exactly the evaluation operators.

No old Dual-SE component resolver, safe-bending remap, or SP interpretation of
the new head's compatibility fields. Scalar revision markers remain scalars.
"""
import numpy as np
import torch
from superflex.loss.utils import sdf_batch
from superflex.loss.shell_occupancy import _solid_margins
from .geometry import components, hard_occupancy
from .radial_geometry import radial_distance, component_bounds


def sample_output(out, index=0):
    return {k: (v[index:index+1] if v.ndim else v).detach()
            for k,v in out.items() if torch.is_tensor(v)}


def se_geometry(out):
    keys=('scale','shape','rotate','trans','tapering','bending_k','bending_a')
    se={k:out[k] for k in keys}
    for k in ('shape','tapering','bending_k','bending_a'):
        se[k]=torch.cat((se[k][:,:-1],out['family_se_'+k]),1)
    return se


def fields(out, points):
    """One signed implicit field per exported primitive, not a distance metric."""
    se=se_geometry(out)
    ds=sdf_batch(points,se,use_floor=True)
    if int(out['family_choice_probability'][0,0].argmax()) == 0: return ds
    if 'dualse_revision' in out:
        _,outer,inner=components(out)
        final=torch.maximum(radial_distance(points,outer),-radial_distance(points,inner))
    else:
        outer=-_solid_margins(points,out['scale'][:,-1:],out['shape'][:,-1:],out['tapering'][:,-1:],out['rotate'][:,-1:],out['trans'][:,-1:]).amin(-1)
        inner=-_solid_margins(points,out['negative_scale'],out['negative_shape'],out['negative_tapering'],out['rotate'][:,-1:],out['negative_trans']).amin(-1)
        final=torch.maximum(outer,-inner)
    return torch.cat((ds[:,:-1],final),1)


def bounds(out):
    # Native SE use_floor=True confines the material to this sphere even when
    # the archived inverse-bending numerical behavior differs from the mesh.
    se=se_geometry(out)
    radius=se['scale'].square().sum(-1,keepdim=True).sqrt()
    lo,hi=se['trans']-radius,se['trans']+radius
    if int(out['family_choice_probability'][0,0].argmax()) == 1:
        if 'dualse_revision' in out:
            outer=components(out)[1]
        else:
            outer={k:out[k][:,-1:] for k in ('scale','shape','rotate','trans','tapering')}
        ol,oh=component_bounds(outer)
        lo,hi=torch.cat((lo[:,:-1],ol),1),torch.cat((hi[:,:-1],oh),1)
    active=out['exist'][0,:,0]>.5
    return lo[0,active].amin(0).cpu().numpy(),hi[0,active].amax(0).cpu().numpy()


@torch.no_grad()
def export_mesh(output, resolution=192, batch_index=0):
    from skimage.measure import marching_cubes
    import trimesh
    if not 32 <= resolution <= 384: raise ValueError('Use extraction resolution32..384')
    out=sample_output(output,batch_index)
    if any(not torch.isfinite(v).all() for v in out.values()): raise ValueError('Nonfinite prediction')
    active=out['exist'][0,:,0]>.5
    if not active.any(): return None
    lo,hi=bounds(out)
    margin=np.maximum(.05*(hi-lo),.01);lo-=margin;hi+=margin
    grid=np.stack(np.meshgrid(*[np.linspace(lo[k],hi[k],resolution) for k in range(3)],indexing='ij'),-1)
    flat=grid.reshape(-1,3)
    values=[]
    for start in range(0,len(flat),8192):
        p=torch.as_tensor(flat[start:start+8192],device=out['scale'].device,dtype=out['scale'].dtype)[None]
        f=fields(out,p)[:,active].amin(1)
        exact=hard_occupancy(out,p)
        # A boundary convention can differ only AT zero, never in open regions.
        away=f.abs()>1e-6
        if ((f<=0)!=exact)[away].any(): raise ValueError('Mesh field and evaluation material disagree')
        values.append(f[0].cpu().numpy())
    f=np.concatenate(values).reshape((resolution,)*3)
    if not np.isfinite(f).all() or not (f<0).any(): raise ValueError('No resolved material; increase resolution')
    if any((np.take(f,j,axis=k)<=0).any() for k in range(3) for j in (0,-1)):
        raise ValueError('Extraction bounds clip active material')
    vertices,faces,_,_=marching_cubes(f,0,spacing=(hi-lo)/(resolution-1),gradient_direction='descent',allow_degenerate=False)
    mesh=trimesh.Trimesh(vertices+lo,faces,process=False)
    if not mesh.is_watertight: raise ValueError('Non-watertight extraction; increase resolution')
    if mesh.volume < 0: mesh.invert()
    return mesh


@torch.no_grad()
def vertex_owners(output, vertices):
    out=sample_output(output)
    active=out['exist'][0,:,0]>.5
    owners=[]
    for start in range(0,len(vertices),8192):
        p=torch.as_tensor(np.asarray(vertices[start:start+8192]),device=out['scale'].device,dtype=out['scale'].dtype)[None]
        f=fields(out,p)[0].masked_fill(~active[:,None],float('inf'))
        owners.append(f.argmin(0).cpu().numpy())
    return np.concatenate(owners)
