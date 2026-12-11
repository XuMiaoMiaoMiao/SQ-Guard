import json
import os
import torch
import torch.distributed as dist
import hydra
from omegaconf import DictConfig, OmegaConf
from trainer import Trainer
from utils import build_model, build_optimizer, build_scheduler, build_dataloaders, build_loss, set_seed, setup_ddp, is_main_process
try:
    from .rng_state import restore_rank_rng_state
except ImportError:  # ``python train/train.py`` entry point
    from rng_state import restore_rank_rng_state
try:
    from .initialization import (
        initialize_model,
        validate_initialization_request,
    )
except ImportError:  # ``python train/train.py`` entry point
    from initialization import initialize_model, validate_initialization_request
try:
    import wandb
except ImportError:
    wandb = None

def to_str_dict(d):
    if isinstance(d, dict):
        return {str(k): to_str_dict(v) for k, v in d.items()}
    elif isinstance(d, list):
        return [to_str_dict(i) for i in d]
    else:
        return d

@hydra.main(config_path="../configs", config_name="train", version_base=None)
def main(cfg: DictConfig):
    checkpoint_path = getattr(cfg.checkpoints, 'resume_from', None)
    initialization_scope = str(
        getattr(cfg.checkpoints, 'initialization_scope', 'full')
    )
    if (
        getattr(cfg.checkpoints, 'require_resume_from', False)
        and not checkpoint_path
    ):
        raise ValueError(
            "This experiment requires checkpoints.resume_from to be supplied "
            "explicitly"
        )
    if checkpoint_path is not None and not os.path.isfile(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint does not exist: {checkpoint_path}")
    validate_initialization_request(
        initialization_scope,
        checkpoint_path,
        keep_epoch=bool(cfg.checkpoints.keep_epoch),
    )
    if cfg.dataset == 'shapenet':
        shapenet_path = getattr(cfg.shapenet, 'path', None)
        if not shapenet_path:
            raise ValueError(
                "ShapeNet training requires shapenet.path to be supplied "
                "explicitly"
            )
        if not os.path.isdir(shapenet_path):
            raise FileNotFoundError(
                f"ShapeNet data root does not exist: {shapenet_path}"
            )

    is_distributed = int(os.environ.get('WORLD_SIZE', 1)) > 1
    if is_distributed:
        local_rank = setup_ddp()
        global_rank = dist.get_rank()
        device = torch.device(f'cuda:{local_rank}')
    else:
        local_rank = 0
        global_rank = 0
        device = torch.device(cfg.device if torch.cuda.is_available() else "cpu")

    run_directory = os.path.join(cfg.trainer.save_path, cfg.run_name)
    refuse_existing_run = bool(
        getattr(cfg.trainer, 'refuse_existing_run', False)
    )
    if is_main_process():
        if refuse_existing_run:
            if cfg.checkpoints.keep_epoch:
                if not os.path.isdir(run_directory):
                    raise FileNotFoundError(
                        "A resumed run requires its existing output directory: "
                        f"{run_directory}"
                    )
                if not os.path.isfile(os.path.join(run_directory, 'config.yaml')):
                    raise FileNotFoundError(
                        "A resumed run requires its original config.yaml in: "
                        f"{run_directory}"
                    )
            elif os.path.lexists(run_directory):
                raise FileExistsError(
                    "Refusing to mix a fresh run with an existing output "
                    f"directory: {run_directory}"
                )
            else:
                os.makedirs(run_directory)
                source_commit = os.environ.get('SUPERFLEX_SOURCE_COMMIT')
                if source_commit:
                    with open(
                        os.path.join(run_directory, 'git_commit.txt'), 'x'
                    ) as fp:
                        fp.write(f"{source_commit}\n")
        else:
            os.makedirs(run_directory, exist_ok=True)
    if is_distributed:
        dist.barrier()
    if not os.path.isdir(run_directory):
        raise FileNotFoundError(
            f"Rank zero did not create the run directory: {run_directory}"
        )

    set_seed(cfg.seed + global_rank)

    run = None
    if cfg.use_wandb and wandb is not None and is_main_process():
        if hasattr(cfg.checkpoints, 'run_id'):
            run = wandb.init(
                project=cfg.wandb.project,
                name=cfg.run_name,
                id=cfg.checkpoints.run_id,
                resume='must'
            )
        else:
            run = wandb.init(
                project=cfg.wandb.project,
                name=cfg.run_name
            )

    model = build_model(cfg).to(device)
    
    dataloaders, train_sampler = build_dataloaders(cfg, is_distributed=is_distributed)

    optimizer = build_optimizer(cfg, model)
    scheduler = build_scheduler(cfg, optimizer, len(dataloaders['train'])) # None if disabled
    
    # Initialize from the requested checkpoint scope.  Optimizer/scheduler
    # state is restored only for a true full-run resume.
    start_epoch = 0
    best_val_loss = float('inf')
    optimizer_state_restored = False
    scheduler_state_restored = False
    rng_state_restored = False
    checkpoint = None
    if checkpoint_path is not None:
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    initialization_report = initialize_model(
        model,
        checkpoint,
        scope=initialization_scope,
        checkpoint_path=checkpoint_path,
    )
    if checkpoint is not None and initialization_scope == 'full':
        if cfg.checkpoints.keep_epoch:
            optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            optimizer_state_restored = True
            if scheduler is not None and checkpoint.get('scheduler_state_dict') is not None:
                scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
                scheduler_state_restored = True
            start_epoch = checkpoint.get('epoch', 0) + 1
        best_val_loss = checkpoint.get('val_loss', float('inf'))
        if is_main_process():
            print(
                f"Initialized scope={initialization_scope} from "
                f"{checkpoint_path} at epoch {start_epoch}, "
                f"best_val_loss={best_val_loss}"
            )
    else:
        if is_main_process():
            print(
                f"Initialized scope={initialization_scope}; "
                f"effective={initialization_report['effective_initialization']}"
            )
    if is_distributed:
        model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[local_rank], find_unused_parameters=True)

    loss_fn = build_loss(cfg).to(device)

    if (
        checkpoint is not None
        and initialization_scope == 'full'
        and cfg.checkpoints.keep_epoch
    ):
        rng_state_restored = restore_rank_rng_state(
            checkpoint,
            rank=global_rank,
            world_size=dist.get_world_size() if is_distributed else 1,
            require=bool(
                getattr(
                    cfg.checkpoints,
                    'require_rng_state_restore',
                    False,
                )
            ),
        )
        if not rng_state_restored and is_main_process():
            print(
                "WARNING: resumed checkpoint RNG state is unavailable or "
                "incompatible with this world size; stochastic streams will "
                "restart from cfg.seed",
                flush=True,
            )
    cfg.trainer.save_path = run_directory
    if is_main_process() and not os.path.exists(cfg.trainer.save_path):
        os.makedirs(cfg.trainer.save_path, exist_ok=True)
    # save cfg in save path as yaml
    if is_main_process():
        config_path = os.path.join(cfg.trainer.save_path, "config.yaml")
        initialization_report_path = os.path.join(
            cfg.trainer.save_path, "initialization_report.json"
        )
        preserve_resumed_config = (
            refuse_existing_run and cfg.checkpoints.keep_epoch
        )
        if not preserve_resumed_config:
            mode = 'x' if refuse_existing_run else 'w'
            with open(config_path, mode) as fp:
                OmegaConf.save(cfg, f=fp)
            with open(initialization_report_path, mode) as fp:
                json.dump(initialization_report, fp, indent=2, sort_keys=True)
                fp.write("\n")
        else:
            resume_report = dict(initialization_report)
            resume_report.update({
                'resume_start_epoch': start_epoch,
                'optimizer_state_restored': optimizer_state_restored,
                'scheduler_state_restored': scheduler_state_restored,
                'rng_state_restored': rng_state_restored,
                'world_size': dist.get_world_size() if is_distributed else 1,
            })
            resume_report_path = os.path.join(
                cfg.trainer.save_path,
                f"resume_report_epoch_{start_epoch}.json",
            )
            with open(resume_report_path, 'x') as fp:
                json.dump(resume_report, fp, indent=2, sort_keys=True)
                fp.write("\n")
        if run is not None:
            artifact = wandb.Artifact(name="config", type="config")
            artifact.add_file(config_path)
            run.log_artifact(artifact)
    if is_distributed:
        dist.barrier()

    # Configuration/WandB provenance may use process-level randomness.  Apply
    # the checkpoint state once more at the last possible point so the first
    # resumed DataLoader iterator and optimization step continue exactly from
    # the saved per-rank streams.
    if rng_state_restored:
        restore_rank_rng_state(
            checkpoint,
            rank=global_rank,
            world_size=dist.get_world_size() if is_distributed else 1,
            require=True,
        )
    del checkpoint

    trainer = Trainer(model, optimizer, scheduler, dataloaders, loss_fn, cfg.trainer, run, start_epoch=start_epoch, best_val_loss=best_val_loss, is_distributed=is_distributed, train_sampler=train_sampler)
    trainer.train()
    if run is not None:
        run.finish()
    if is_distributed:
        dist.destroy_process_group()

if __name__ == "__main__":
    main()
