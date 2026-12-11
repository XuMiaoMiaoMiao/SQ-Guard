"""Current five-term radial objective with the old ten-epoch wake-up stage."""
import torch
from torch.nn import functional as F
from .loss import RadialDualSELoss
from .warmup_surface import geometry_loss
from superflex.primitive_replacement import normalize_gated_assignments


class Legacy40Loss(RadialDualSELoss):
    def __init__(self, cfg):
        super().__init__(cfg)
        self.current_epoch = 0
        if int(cfg.warmup_epochs) < 1 or int(cfg.warmup_surface_samples) < 64:
            raise ValueError('Invalid legacy40 warmup configuration')

    def set_epoch(self, epoch):
        self.current_epoch = int(epoch)  # Trainer calls this on resume as well.

    @property
    def warming(self):
        return self.training and self.current_epoch < int(self.cfg.warmup_epochs)

    def _existence_objective(self, out, usage):
        # Do not train the independent last existence head to close while we
        # explicitly protect it. First 15 retain their normal BCE throughout.
        exist = out['exist'].squeeze(-1)
        if self.warming:
            exist, usage = exist[:, :-1], usage[:, :-1]
        return F.binary_cross_entropy(exist, (usage > 24).to(exist.dtype).detach())

    def _occupancy_chunk(self, *args):
        values = super()._occupancy_chunk(*args)
        if self.current_epoch < int(self.cfg.global_overlap_start_epoch):
            values = (*values[:2], values[2] * 0, *values[3:])
        return values

    def forward(self, batch, out):
        native = out
        if self.warming:
            out = dict(out)
            # Family and ON decisions are protected only for training, never eval/export.
            out['dualse_family_probability'] = out['dualse_family_probability'].detach()
            out['exist'] = torch.cat((out['exist'][:, :-1], torch.ones_like(out['exist'][:, -1:])), 1)
            out['assign_matrix'] = normalize_gated_assignments(out['assign_matrix_raw'],
                out['exist'], assign_logits=out['assign_logits'])
        loss, metrics = super().forward(batch, out)
        geometry, routing = loss.new_zeros(()), loss.new_zeros(())
        if self.warming:
            # SE control sets family p exactly zero; experimental arm starts .5/.5.
            dual_enabled = bool(native['dualse_family_probability'][..., 1].detach().any())
            geometry = geometry_loss(batch['points'].to(out['scale']), out, self.cfg, dual_enabled)
            logits = out['assign_logits']
            spread = logits.detach().std().clamp_min(1e-6)
            gap = (logits[..., :-1].amax(-1).detach()-logits[..., -1]) / spread
            routing = torch.relu(gap-float(self.cfg.warmup_target_gap)).mean()
        weighted = float(self.cfg.w_warmup_geometry)*geometry + float(self.cfg.w_warmup_routing)*routing
        loss = loss + weighted
        metrics.update(all=float(loss.detach()), warmup_active=float(self.warming),
            warmup_geometry=float(geometry.detach()), warmup_routing=float(routing.detach()),
            weighted_warmup=float(weighted.detach()),
            native_last_query_existence=float(native['exist'][:, -1].detach().mean()),
            native_last_query_point_mass=float(native['assign_matrix'][:, :, -1].detach().sum(1).mean()))
        return loss, metrics
