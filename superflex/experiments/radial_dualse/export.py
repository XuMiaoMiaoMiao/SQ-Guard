"""Extract exactly the hard family/existence prediction, including cavities."""
import numpy as np
import torch


@torch.no_grad()
def export_mesh(output,bounds=None,resolution=128,batch_index=0):
    from skimage.measure import marching_cubes
    import trimesh
    from .geometry import candidate_distances, components, component_bounds
    if resolution<16:raise ValueError('resolution must be at least 16')
    g={k:v[batch_index:batch_index+1] for k,v in output.items() if torch.is_tensor(v)}
    if not torch.isfinite(g['exist']).all() or not torch.isfinite(g['dualse_family_probability']).all():
        raise ValueError('Nonfinite existence or family probabilities')
    active=(g['exist'][0,:,0]>.5)
    if not active.any():return None  # Do not silently force a primitive on.
    choose=int(g['dualse_family_probability'][0,0].argmax())==1
    se, outer, _ = components(g)
    se_lo, se_hi = component_bounds(se)
    if choose:
        outer_lo, outer_hi = component_bounds(outer)
        se_lo = torch.cat((se_lo[:, :-1], outer_lo), 1)
        se_hi = torch.cat((se_hi[:, :-1], outer_hi), 1)
    needed_lo = se_lo[0, active].amin(0).cpu().numpy()
    needed_hi = se_hi[0, active].amax(0).cpu().numpy()
    if not np.isfinite([needed_lo, needed_hi]).all():
        raise ValueError('Nonfinite active geometry bounds')
    if bounds is None:
        margin = np.maximum(.05*(needed_hi-needed_lo), .01)
        lo, hi = needed_lo-margin, needed_hi+margin
    else:
        lo,hi=np.asarray(bounds[0]),np.asarray(bounds[1])
        if lo.shape!=(3,) or hi.shape!=(3,) or not np.isfinite([lo, hi]).all() or not np.all(hi>lo):
            raise ValueError('Invalid extraction bounds')
        # Face sign checks alone miss an entire component outside the box.
        # This conservative enclosure can reject a tight but valid box, never
        # silently certify an incomplete reconstruction. Auto bounds avoid it.
        if np.any(lo >= needed_lo) or np.any(hi <= needed_hi):
            raise ValueError(f'Extraction bounds may clip or omit active geometry; use auto bounds or strictly contain {needed_lo.tolist()} .. {needed_hi.tolist()}')
    grid=np.stack(np.meshgrid(*[np.linspace(lo[k],hi[k],resolution) for k in range(3)],indexing='ij'),-1)
    values=[];device=g['scale'].device;dtype=g['scale'].dtype
    for start in range(0,grid.size//3,4096):
        p=torch.as_tensor(grid.reshape(-1,3)[start:start+4096],device=device,dtype=dtype)[None]
        se,dual=candidate_distances(p,g)
        d=torch.cat((se[:,:-1],dual if choose else se[:,-1:]),1)
        values.append(d[:,active].amin(1)[0].cpu().numpy())
    f=np.concatenate(values).reshape((resolution,)*3)
    if not (np.isfinite(f).all() and (f<0).any()):raise ValueError('No finite material in extraction box')
    if any((np.take(f,j,axis=k)<=0).any() for k in range(3) for j in (0,-1)):
        raise ValueError('Extraction bounds clip material; enlarge the box')
    vertices,faces,_,_=marching_cubes(f,0,spacing=(hi-lo)/(resolution-1),gradient_direction='ascent',allow_degenerate=False)
    mesh=trimesh.Trimesh(vertices+lo,faces,process=True);mesh.fix_normals()
    if not mesh.is_volume:raise ValueError('Invalid volume mesh at this resolution')
    return mesh
