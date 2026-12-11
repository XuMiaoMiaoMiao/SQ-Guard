import csv
import os
import sys
import numpy as np
from tqdm import tqdm
import torch
from utils import is_main_process
from superflex.utils.evaluation import compute_ious_sdf_from_outdict

try:
    from .rng_state import capture_rng_state
except ImportError:  # ``python train/train.py`` entry point
    from rng_state import capture_rng_state

try:
    import wandb
except ImportError:
    wandb = None
from wandb_viser import WandbViser

class Trainer:
    def __init__(self, model, optimizer, scheduler, dataloaders, loss_fn, ctx, wandb_run=None, start_epoch=0, best_val_loss=float('inf'), is_distributed=False, train_sampler=None):
        self.model = model
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.dataloaders = dataloaders
        self.loss_fn = loss_fn
        self.ctx = ctx
        self.num_epochs = ctx.num_epochs
        self.stop_after_epoch = int(
            getattr(ctx, 'stop_after_epoch', self.num_epochs)
        )
        if not 1 <= self.stop_after_epoch <= self.num_epochs:
            raise ValueError(
                "trainer.stop_after_epoch must lie in "
                f"[1, {self.num_epochs}], got {self.stop_after_epoch}"
            )
        if start_epoch >= self.stop_after_epoch:
            raise ValueError(
                "The requested training stage is empty: "
                f"start_epoch={start_epoch}, "
                f"stop_after_epoch={self.stop_after_epoch}"
            )
        self.save_path = ctx.save_path
        self.wandb_run = wandb_run
        self.wandb_viser = WandbViser(self.wandb_run)
        # Keys shown on the progress bar. Everything else is still recorded.
        self.progress_metrics = getattr(ctx, 'progress_metrics', None) or [
            'all',
            'surface',
            'p2s',
            's2p',
            'weighted_sparsity',
            'expected_prim_num',
            'sp_usage',
            'sp_exist_probability',
            'warmup_logit_gap',
        ]
        self.start_epoch = start_epoch
        self.is_distributed = is_distributed
        self.train_sampler = train_sampler

    @staticmethod
    def _batch_size(batch):
        points = batch.get('points')
        if points is None or not hasattr(points, 'shape') or len(points.shape) == 0:
            raise ValueError(
                "Every batch must expose a leading points batch dimension"
            )
        return int(points.shape[0])

    def _global_metric_averages(self, metric_sums, sample_count):
        """Return sample-weighted averages over all DDP ranks."""

        keys = sorted(metric_sums)
        if self.is_distributed:
            gathered_keys = [None] * torch.distributed.get_world_size()
            torch.distributed.all_gather_object(gathered_keys, keys)
            if any(rank_keys != keys for rank_keys in gathered_keys):
                raise RuntimeError(
                    "Metric keys differ across DDP ranks: "
                    f"{gathered_keys}"
                )
            device = next(self.model.parameters()).device
            values = torch.tensor(
                [float(metric_sums[key]) for key in keys]
                + [float(sample_count)],
                dtype=torch.float64,
                device=device,
            )
            torch.distributed.all_reduce(
                values, op=torch.distributed.ReduceOp.SUM
            )
            global_count = float(values[-1].item())
            global_sums = values[:-1].tolist()
        else:
            global_count = float(sample_count)
            global_sums = [float(metric_sums[key]) for key in keys]
        if global_count <= 0:
            raise RuntimeError("Cannot average metrics from an empty data loader")
        return {
            key: float(value) / global_count
            for key, value in zip(keys, global_sums)
        }

    def _barrier(self):
        if self.is_distributed:
            torch.distributed.barrier()


    def save_checkpoint(self, epoch, val_loss):
        """Save model checkpoint and log to wandb."""
        if self.save_path is None:
            return
        local_rng_state = capture_rng_state()
        if self.is_distributed:
            rng_state_by_rank = [
                None for _ in range(torch.distributed.get_world_size())
            ]
            torch.distributed.all_gather_object(
                rng_state_by_rank, local_rng_state
            )
        else:
            rng_state_by_rank = [local_rng_state]
        if not is_main_process():
            return
        # Save model.module.state_dict() if using DDP
        model_to_save = self.model.module if hasattr(self.model, 'module') else self.model
        checkpoint = {
            'model_state_dict': model_to_save.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict() if self.scheduler is not None else None,
            'epoch': epoch,
            'val_loss': val_loss,
            'rng_world_size': len(rng_state_by_rank),
            'rng_state_by_rank': rng_state_by_rank,
        }
        ckpt_filename = f'epoch_{epoch+1}.pt'
        ckpt_path = os.path.join(self.save_path, ckpt_filename)
        # Publish a checkpoint only after serialization finishes. A killed
        # process may leave a temporary file, never a truncated epoch_N.pt.
        import tempfile
        with tempfile.NamedTemporaryFile(dir=self.save_path, prefix=f'.{ckpt_filename}.',
                                         suffix='.tmp', delete=False) as handle:
            torch.save(checkpoint, handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(handle.name, ckpt_path)
        if self.wandb_run is not None and wandb is not None:
            artifact = wandb.Artifact(ckpt_filename, type='model')
            artifact.add_file(ckpt_path)
            self.wandb_run.log_artifact(artifact)

    @torch.no_grad()
    def evaluate(self, epoch):
        """Evaluate model on validation set."""
        self.model.eval()
        self.loss_fn.eval()
        loader = self.dataloaders['val']
        eval_model = self.model.module if hasattr(self.model, 'module') else self.model
        # All validation shards use the same running buffers as the saved
        # rank-zero checkpoint (DDP training leaves BN buffers rank-local).
        if self.is_distributed:
            for buffer in eval_model.buffers():
                torch.distributed.broadcast(buffer, src=0)
        pbar = tqdm(loader, desc=f"Eval  {epoch+1}/{self.num_epochs}", leave=False,
                    disable=(not is_main_process() or not sys.stderr.isatty()))

        sample_count = 0
        metric_sums = {}

        for batch_index, batch in enumerate(pbar):
            outdict = eval_model(batch['points'].cuda().float())
            loss, loss_dict = self.loss_fn(batch, outdict)
            batch_size = self._batch_size(batch)
            loss_dict = dict(loss_dict)
            loss_dict.setdefault('all', loss.item())

            if (
                getattr(self.loss_fn, 'supports_occupancy', True)
                and 'points_iou' in batch
                and 'occupancies' in batch
            ):
                points_iou = batch['points_iou'].cuda().float()
                occupancies = batch['occupancies'].cuda().bool()
                ious = compute_ious_sdf_from_outdict(outdict, points_iou, occupancies, device='cuda')
                loss_dict['iou'] = ious.mean().item()

            if (
                batch_index % 10 == 0
                and is_main_process()
                and self.wandb_run is not None
                and wandb is not None
            ):
                self.wandb_viser.accumulate_wandb_objects(epoch, outdict, batch, num_samples=2)

            sample_count += batch_size
            for k, v in loss_dict.items():
                value = v.item() if torch.is_tensor(v) else float(v)
                metric_sums[k] = (
                    metric_sums.get(k, 0.0) + value * batch_size
                )

            pbar.set_postfix({
                k: f"{metric_sums[k] / sample_count:.4f}"
                for k in self.progress_metrics if k in metric_sums
            })

        # Log accumulated objects
        if is_main_process() and self.wandb_run is not None and wandb is not None:
            self.wandb_viser.log_accumulated_wandb_objects(epoch)

        return self._global_metric_averages(metric_sums, sample_count)

    def train_one_epoch(self, epoch):
        """Train for one epoch."""

        self.model.train()
        self.loss_fn.train()
        if hasattr(self.loss_fn, 'set_epoch'):
            self.loss_fn.set_epoch(epoch)
        loader = self.dataloaders['train']
        if (
            self.train_sampler is not None
            and hasattr(self.train_sampler, 'set_epoch')
        ):
            self.train_sampler.set_epoch(epoch)
        # Piped output turns every tqdm refresh into a new log line, so keep
        # the bar for interactive runs only; epochs still print a summary.
        pbar = tqdm(loader, desc=f"Epoch {epoch+1}/{self.num_epochs}", leave=False,
                    disable=(not is_main_process() or not sys.stderr.isatty()))

        sample_count = 0
        metric_sums = {}

        optimizer_updates = 0
        for batch in pbar:
            outdict = self.model(batch['points'].cuda().float())
            loss, loss_dict = self.loss_fn(batch, outdict)

            # Backward pass
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
            optimizer_updates += 1

            if self.scheduler is not None:
                self.scheduler.step()

            batch_size = self._batch_size(batch)
            loss_dict = dict(loss_dict)
            loss_dict.setdefault('all', loss.item())
            sample_count += batch_size
            for k, v in loss_dict.items():
                value = v.item() if torch.is_tensor(v) else float(v)
                metric_sums[k] = (
                    metric_sums.get(k, 0.0) + value * batch_size
                )

            # Only a readable subset goes on the progress bar; the full
            # dictionary (including the per-token diagnostics) still reaches
            # the epoch average, WandB and the log parser.
            pbar.set_postfix({
                k: f"{loss_dict[k]:.4f}"
                for k in self.progress_metrics if k in loss_dict
            })

        avg_loss_dict = self._global_metric_averages(
            metric_sums, sample_count
        )
        avg_loss = avg_loss_dict['all']

        self.epoch_metrics = dict(avg_loss_dict)
        self.epoch_metrics['loss'] = avg_loss
        if getattr(self.ctx, 'record_training_budget', False):
            self.epoch_metrics['optimizer_updates'] = optimizer_updates
            self.epoch_metrics['cumulative_optimizer_updates'] = (
                self.scheduler.last_epoch if self.scheduler is not None
                else (epoch + 1) * len(loader)
            )
            self.epoch_metrics['training_samples_per_rank'] = sample_count
            self.epoch_metrics['training_samples'] = sample_count * (
                torch.distributed.get_world_size() if self.is_distributed else 1
            )
        if self.optimizer.param_groups:
            self.epoch_metrics['lr'] = self.optimizer.param_groups[0].get('lr', 0.0)

        # Log training metrics to wandb
        if self.wandb_run is not None and is_main_process():
            log_dict = {"train/loss": avg_loss}
            log_dict.update({f"train/{k}": v for k, v in avg_loss_dict.items()})
            
            # Log learning rate
            if self.optimizer.param_groups:
                lr = self.optimizer.param_groups[0].get('lr', None)
                if lr is not None:
                    log_dict["train/lr"] = lr
                    
            self.wandb_run.log(log_dict, step=epoch)

    def _append_history(self, epoch, val_metrics):
        """Append one row of epoch-averaged metrics to history.csv.

        The progress bar only ever shows the last batch of an epoch, so the
        averages are written out here where they are already computed.
        """

        if self.save_path is None:
            return
        train_metrics = getattr(self, 'epoch_metrics', {})
        row = {'epoch': epoch + 1}
        row.update({f'train_{k}': v for k, v in sorted(train_metrics.items())})
        row.update({f'val_{k}': v for k, v in sorted(val_metrics.items())})

        os.makedirs(self.save_path, exist_ok=True)
        history_path = os.path.join(self.save_path, 'history.csv')
        write_header = not os.path.exists(history_path)
        fieldnames = list(row.keys())
        if not write_header:
            with open(history_path, newline='') as handle:
                existing_fieldnames = next(csv.reader(handle), None)
            if existing_fieldnames is None:
                raise ValueError(f"Existing history is empty: {history_path}")
            if set(existing_fieldnames) != set(fieldnames):
                missing = sorted(set(existing_fieldnames) - set(fieldnames))
                extra = sorted(set(fieldnames) - set(existing_fieldnames))
                raise ValueError(
                    "Resumed history metric columns changed; "
                    f"missing={missing}, extra={extra}"
                )
            fieldnames = existing_fieldnames
        with open(history_path, 'a', newline='') as handle:
            writer = csv.DictWriter(
                handle, fieldnames=fieldnames, lineterminator="\n"
            )
            if write_header:
                writer.writeheader()
            writer.writerow(row)

        summary = ' '.join(
            f'train_{k}={train_metrics[k]:.4f}'
            for k in self.progress_metrics
            if k in train_metrics
        )
        print(f"[epoch {epoch + 1}/{self.num_epochs}] val_all={val_metrics['all']:.5f} {summary}", flush=True)

    def train(self):
        """Main training loop."""
        save_every = getattr(self.ctx, 'save_every_n_epochs', 1)
        evaluate_every = getattr(self.ctx, 'evaluate_every_n_epochs', 1)
        extra_checkpoints = set(getattr(self.ctx, 'extra_checkpoint_epochs', []))
        if any(not isinstance(e, int) or isinstance(e, bool) or not 1 <= e <= self.num_epochs
               for e in extra_checkpoints):
            raise ValueError('extra_checkpoint_epochs must contain one-based training epochs')
        val_loss = None
        
        for epoch in range(self.start_epoch, self.stop_after_epoch):
            # Training phase
            self.train_one_epoch(epoch)
            
            # All DDP ranks evaluate disjoint validation shards. The raw
            # module is used during evaluation, then scalar sums are reduced.
            do_eval = (
                ((epoch + 1) % evaluate_every == 0)
                or (epoch == self.stop_after_epoch - 1)
            )
            if do_eval:
                val_metrics = self.evaluate(epoch)
                val_loss = val_metrics.get('all')
                if val_loss is None:
                    raise KeyError(
                        "Validation loss metrics must contain the total "
                        "loss under the 'all' key"
                    )
                if is_main_process():
                    self._append_history(epoch, val_metrics)

                    # Log validation metrics to wandb
                    if self.wandb_run is not None:
                        self.wandb_run.log({f"val/{k}": v for k, v in val_metrics.items()}, step=epoch)

            do_save = (
                ((epoch + 1) % save_every == 0)
                or (epoch + 1 in extra_checkpoints)
                or (epoch == self.stop_after_epoch - 1)
            )
            if do_save:
                self.save_checkpoint(epoch, val_loss)

            # Rank zero may be writing history or serializing a checkpoint.
            # Do not let other ranks mutate parameters for the next epoch
            # until those reads have completed.
            self._barrier()
