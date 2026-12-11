"""SuperFlex IoU objective with soft EXPECTATION over the last query's family.

Do not interpolate signed distances before applying nonlinear losses: opposite
signs could cancel into a spurious zero surface. Existence is independent.
"""
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from .geometry import candidate_distances


class RadialDualSELoss(nn.Module):
    # Prevent legacy Trainer's SE-only IoU override; compute correct hard IoU
    # ourselves while also recording the soft training IoU.
    supports_occupancy=False
    def __init__(self,cfg):
        super().__init__();self.cfg=cfg
        for key,default in dict(w_sps=1.26,w_ext=.02,w_sdf=.2,w_iou=.2,w_overlap=5.,w_bbox=0.,truncation=.05,leaky_relu=.1).items():
            setattr(self,key,getattr(cfg,key,default))
        if self.w_bbox!=0:raise ValueError('This first version inherits SuperFlex w_bbox=0; nonzero needs candidate-aware poles')
        self.point_chunk_size = int(getattr(cfg, 'point_chunk_size', 2048))
        self.checkpoint_chunks = bool(getattr(cfg, 'checkpoint_chunks', True))
        if self.point_chunk_size < 0:
            raise ValueError('point_chunk_size must be nonnegative; zero means unchunked reference')

    def transform(self,d):
        d=self.truncation*torch.tanh(d/self.truncation)
        return (F.leaky_relu(d,negative_slope=float(self.leaky_relu)) if self.leaky_relu else d).abs()

    @staticmethod
    def mix(se,dual,p):
        return torch.cat((se[:,:-1],(1-p)*se[:,-1:]+p*dual),dim=1)

    def _run_chunk(self, function, *args):
        if self.checkpoint_chunks and torch.is_grad_enabled():
            return checkpoint(function, *args, use_reentrant=False)
        return function(*args)

    def _surface_chunk(self, points, assign, out):
        ds, dd = candidate_distances(points, out)
        se, dual = self.transform(ds), self.transform(dd)
        p = out['dualse_family_probability'][..., 1:2]
        return ((assign*self.mix(se, dual, p)).sum((1, 2)),
                se[:, -1].sum(1), dual[:, 0].sum(1))

    def _occupancy_chunk(self, points, gt, out):
        si, di = candidate_distances(points, out)
        p = out['dualse_family_probability'][..., 1:2]
        exist = out['exist']
        occupancy = self.mix(torch.sigmoid(-si/1e-3), torch.sigmoid(-di/1e-3), p)
        weighted = (exist*occupancy).clamp(0, .9999)
        union = 1-torch.exp(torch.log1p(-weighted).sum(1))
        intersection = (union*gt).sum(1)
        denominator = (union+gt-union*gt).sum(1)
        interior = self.mix(torch.sigmoid(-(si+self.truncation)/1e-3),
                            torch.sigmoid(-(di+self.truncation)/1e-3), p)
        overlap_sum = torch.relu(((exist>.5)*interior).sum(1)-1).sum(1)
        with torch.no_grad():
            choose = out['dualse_family_probability'].argmax(-1)==1
            selected = torch.cat((si[:, :-1], torch.where(choose[..., None], di, si[:, -1:])), 1)
            hard = ((selected<=0)&(exist>.5)).any(1)
            hard_intersection = (hard & gt).sum(1)
            hard_union = (hard | gt).sum(1)
        return intersection, denominator, overlap_sum, hard_intersection, hard_union

    def _existence_objective(self, out, usage):
        exist = out['exist'].squeeze(-1)
        return F.binary_cross_entropy(exist, (usage>24).to(exist.dtype).detach())

    def forward(self,batch,out):
        pc=batch['points'].to(out['scale']);qi=batch['points_iou'].to(out['scale'])
        gt=batch['occupancies'].to(device=pc.device,dtype=torch.bool)
        if gt.ndim==3 and gt.shape[-1]==1:gt=gt.squeeze(-1)
        assign=out['assign_matrix'].transpose(1,2);exist=out['exist'];p=out['dualse_family_probability'][...,1:2]
        if assign.shape[1]!=16:raise ValueError('Expected 16 query routing columns')
        if not pc.shape[1] or not qi.shape[1]:raise ValueError('Empty surface or occupancy sample set')
        surface_terms = []
        step = self.point_chunk_size or pc.shape[1]
        for start in range(0, pc.shape[1], step):
            surface_terms.append(self._run_chunk(self._surface_chunk, pc[:, start:start+step],
                                                assign[:, :, start:start+step], out))
        surface_sum, se_sum, dual_sum = (torch.stack(items).sum(0) for items in zip(*surface_terms))
        sdf = 16*surface_sum.mean()/pc.shape[1]
        occupancy_terms = []
        step = self.point_chunk_size or qi.shape[1]
        for start in range(0, qi.shape[1], step):
            occupancy_terms.append(self._run_chunk(self._occupancy_chunk, qi[:, start:start+step],
                                                  gt[:, start:start+step], out))
        intersection, denominator, overlap_sum, hard_intersection, hard_union = (
            torch.stack(items).sum(0) for items in zip(*occupancy_terms))
        # Compute the ratio AFTER summing every point, never mean(chunk IoU).
        soft_iou=(intersection+1e-6)/(denominator.clamp_min(1)+1e-6)
        iou_loss=-soft_iou.log().mean()
        overlap=overlap_sum.mean()/qi.shape[1]
        usage=out['assign_matrix'].sum(1)
        existence=self._existence_objective(out, usage)
        sparsity=(usage/pc.shape[1]+.01).sqrt().mean(1).square().mean()
        total=self.w_sdf*sdf+self.w_iou*iou_loss+self.w_overlap*overlap+self.w_ext*existence+self.w_sps*sparsity
        hard_iou=(hard_intersection/hard_union.clamp_min(1)).float().mean()
        metrics=dict(all=total,sdf=sdf,iou_loss=iou_loss,soft_iou=soft_iou.mean(),iou=hard_iou,
            overlap=overlap,exist_loss=existence,sparsity_loss=sparsity,bbox=total.new_zeros(()),
            weighted_sdf=self.w_sdf*sdf,weighted_iou=self.w_iou*iou_loss,weighted_overlap=self.w_overlap*overlap,
            weighted_existence=self.w_ext*existence,weighted_sparsity=self.w_sps*sparsity,
            expected_prim_num=exist.sum(1).mean(),dualse_family_probability=p.mean(),last_query_existence=exist[:,-1].mean(),
            last_query_point_mass=usage[:,-1].mean(),dualse_expected_point_mass=(usage[:,-1:]*p.squeeze(-1)).mean(),
            last_se_surface_cost=se_sum.mean()/pc.shape[1],last_dualse_surface_cost=dual_sum.mean()/pc.shape[1])
        return total,{k:float(value.detach()) for k,value in metrics.items()}
