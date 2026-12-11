"""Read-only enforcement of explicit natural or category-balanced budgets."""
from torch.utils.data import RandomSampler, SequentialSampler

from superflex.data.samplers import CategoryBalancedSampler, DistributedCategoryBalancedSampler, DistributedEvalSampler


def verify_epoch_contract(cfg, train_loader, val_loader, world_size):
    contract = getattr(cfg.trainer, 'epoch_contract', None)
    if contract is None:
        return None
    sampling = contract.get('sampling', 'natural')
    sampler = train_loader.sampler
    balanced_cfg = getattr(cfg.trainer, 'balanced_sampling', None)
    balanced = balanced_cfg is not None and balanced_cfg.get('enabled', False)
    if sampling == 'natural':
        if balanced or not isinstance(sampler, RandomSampler) or sampler.replacement:
            raise ValueError('Epoch contract requires natural sampling without replacement')
        if sampler.num_samples != len(train_loader.dataset):
            raise ValueError('Epoch contract requires one complete pass')
        sampling_description = 'shuffle without replacement; drop_last=false'
    elif sampling == 'category_balanced':
        expected_sampler = DistributedCategoryBalancedSampler if world_size > 1 else CategoryBalancedSampler
        if not balanced or not isinstance(sampler, expected_sampler):
            raise ValueError('Epoch contract requires the correct category-balanced sampler')
        if (sampler.samples_per_category != balanced_cfg.samples_per_category
                or sampler.seed != balanced_cfg.seed
                or set(sampler.categories) != set(map(str, cfg.shapenet.categories))):
            raise ValueError('Epoch contract category-balanced sampler settings differ')
        if len(sampler) * world_size != contract.get('train_samples_per_epoch'):
            raise ValueError('Epoch contract balanced draw count differs')
        if world_size > 1 and sampler.padding_size != 0:
            raise ValueError('This paired experiment does not allow padded training draws')
        expected_val_sampler = DistributedEvalSampler if world_size > 1 else SequentialSampler
        if not isinstance(val_loader.sampler, expected_val_sampler) or val_loader.drop_last:
            raise ValueError('Epoch contract requires complete, unresampled validation')
        sampling_description = 'category-balanced; large classes without replacement, small classes with replacement; drop_last=false'
    else:
        raise ValueError(f'Epoch contract unknown sampling mode: {sampling}')
    actual = {
        'world_size': world_size,
        'global_batch_size': train_loader.batch_size * world_size,
        'train_objects': len(train_loader.dataset),
        'val_objects': len(val_loader.dataset),
        'updates_per_epoch': len(train_loader),
    }
    for key, value in actual.items():
        if contract.get(key) != value:
            raise ValueError(f'Epoch contract mismatch: {key}={value}, expected {contract.get(key)}')
    if train_loader.drop_last:
        raise ValueError('Epoch contract must include the last partial batch')
    if cfg.scheduler.epochs != cfg.trainer.num_epochs:
        raise ValueError('Scheduler must span the full declared training budget')
    actual.update(
        epochs=int(cfg.trainer.num_epochs),
        warmup_epochs=int(cfg.loss.warmup_epochs),
        total_updates=len(train_loader) * int(cfg.trainer.num_epochs),
        warmup_updates=len(train_loader) * int(cfg.loss.warmup_epochs),
        train_samples_per_epoch=len(sampler) * world_size,
        sampling=sampling_description,
    )
    return actual
