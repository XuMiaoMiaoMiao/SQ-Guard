import torch
import torch.distributed as dist
import os
from torch.utils.data import DataLoader
from superflex.superflex import SuperFlex
from superflex.data.dataloader import ShapeNet, ABO, ASE_Object
from superflex.data.loader_options import dataloader_memory_options
from superflex.data.samplers import (
    CategoryBalancedSampler,
    DistributedCategoryBalancedSampler,
    DistributedEvalSampler,
)
from superflex.loss.loss import Loss
from torch.optim import Adam
import random
import numpy as np
import hydra
from torch.utils.data.distributed import DistributedSampler

def setup_ddp():
    local_rank = int(os.environ.get('LOCAL_RANK', 0))
    torch.cuda.set_device(local_rank)
    if not dist.is_initialized():
        dist.init_process_group(backend='nccl')
    return local_rank

def is_main_process():
    return not dist.is_initialized() or dist.get_rank() == 0

def build_model(cfg):
    # keep compatibility with superdec configs
    model_cfg = cfg.superflex if 'superflex' in cfg else cfg.superdec
    model = SuperFlex(model_cfg)
    return model.cuda() if torch.cuda.is_available() else model

def build_optimizer(cfg, model):
    if cfg.optimizer.only_heads:
        return Adam(model.heads.parameters(), lr=cfg.optimizer.lr, betas=cfg.optimizer.betas, weight_decay=cfg.optimizer.weight_decay)
    elif cfg.optimizer.all_but_heads:
        heads_params = set(model.heads.parameters())
        params = [p for p in model.parameters() if p not in heads_params]
        return Adam(params, lr=cfg.optimizer.lr, betas=cfg.optimizer.betas, weight_decay=cfg.optimizer.weight_decay)
    else:
        return Adam(model.parameters(), lr=cfg.optimizer.lr, betas=cfg.optimizer.betas, weight_decay=cfg.optimizer.weight_decay)

def build_scheduler(cfg, optimizer, step_per_epoch):
    if not cfg.optimizer.enable_scheduler:
        return None
    cfg.scheduler.steps_per_epoch = step_per_epoch
    return hydra.utils.instantiate(cfg.scheduler, optimizer=optimizer)


def build_dataloaders(cfg, is_distributed=False):
    if is_distributed:
        world_size = dist.get_world_size()
        expected_world_size = getattr(
            cfg.trainer, 'ddp_expected_world_size', None
        )
        if (
            expected_world_size is not None
            and int(expected_world_size) != world_size
        ):
            raise ValueError(
                "DDP world-size contract mismatch: "
                f"expected {expected_world_size}, got {world_size}"
            )
        expected_global_batch_size = getattr(
            cfg.trainer, 'ddp_global_batch_size', None
        )
        actual_global_batch_size = int(cfg.trainer.batch_size) * world_size
        if (
            expected_global_batch_size is not None
            and int(expected_global_batch_size) != actual_global_batch_size
        ):
            raise ValueError(
                "DDP global-batch contract mismatch: "
                f"expected {expected_global_batch_size}, got "
                f"{actual_global_batch_size}"
            )
    if cfg.dataset == 'shapenet':
        train_ds = ShapeNet(split='train', cfg=cfg)
        val_ds = ShapeNet(split='val', cfg=cfg)
    elif cfg.dataset == 'abo':
        train_ds = ABO(split='train', cfg=cfg)
        val_ds = ABO(split='val', cfg=cfg)
    elif cfg.dataset == 'ase_object':
        train_ds = ASE_Object(split='train', cfg=cfg)
        val_ds = ASE_Object(split='val', cfg=cfg)
    else:
        raise ValueError(f"Unsupported dataset {cfg.dataset}")

    balanced_cfg = getattr(cfg.trainer, 'balanced_sampling', None)
    balanced_sampling = bool(
        balanced_cfg is not None
        and getattr(balanced_cfg, 'enabled', False)
    )
    if balanced_sampling:
        if cfg.dataset != 'shapenet':
            raise ValueError(
                "category-balanced sampling is only supported for ShapeNet"
            )
        sampler_class = (
            DistributedCategoryBalancedSampler
            if is_distributed
            else CategoryBalancedSampler
        )
        sampler_kwargs = {}
        if is_distributed:
            sampler_kwargs["pad_to_world_size"] = bool(
                getattr(balanced_cfg, "pad_to_world_size", False)
            )
        train_sampler = sampler_class(
            train_ds,
            samples_per_category=int(balanced_cfg.samples_per_category),
            seed=int(getattr(balanced_cfg, 'seed', cfg.seed)),
            **sampler_kwargs,
        )
        if is_main_process():
            if is_distributed:
                global_samples = train_sampler.total_size
                requested_samples = len(train_sampler.global_sampler)
                padding = train_sampler.padding_size
                rank_suffix = (
                    f"; {len(train_sampler)} samples/rank; "
                    f"padding={padding}"
                )
            else:
                global_samples = len(train_sampler)
                requested_samples = global_samples
                rank_suffix = ""
            print(
                "Category-balanced training: "
                f"{len(train_sampler.categories)} categories x "
                f"{train_sampler.samples_per_category} requested = "
                f"{requested_samples}; {global_samples} global samples/epoch"
                f"{rank_suffix}"
            )
        shuffle = False
    elif is_distributed:
        train_sampler = DistributedSampler(train_ds)
        shuffle = False
    else:
        train_sampler = None
        shuffle = True

    memory_options = dataloader_memory_options(cfg.trainer)
    if is_main_process():
        print(
            "DataLoader memory policy per rank: "
            f"workers={memory_options['num_workers']} "
            f"prefetch_factor={memory_options.get('prefetch_factor', 'disabled')} "
            f"pin_memory={memory_options['pin_memory']}"
        )
    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.trainer.batch_size,
        shuffle=shuffle,
        sampler=train_sampler,
        **memory_options,
    )
    val_sampler = DistributedEvalSampler(val_ds) if is_distributed else None
    val_batch_size = int(
        getattr(cfg.trainer, 'validation_batch_size', cfg.trainer.batch_size)
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=val_batch_size,
        shuffle=False,
        sampler=val_sampler,
        **memory_options,
    )
    from superflex.data.epoch_contract import verify_epoch_contract
    budget = verify_epoch_contract(
        cfg, train_loader, val_loader, dist.get_world_size() if is_distributed else 1
    )
    if budget is not None and is_main_process():
        import json
        print('TRAINING_BUDGET ' + json.dumps(budget, sort_keys=True), flush=True)
    return {'train': train_loader, 'val': val_loader}, train_sampler


def build_loss(cfg):
    return Loss(cfg.loss)

def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
