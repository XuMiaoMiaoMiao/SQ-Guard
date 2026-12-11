def dataloader_memory_options(trainer_cfg):
    """Return memory-only DataLoader options for a trainer config.

    ``prefetch_factor`` changes only the number of already-selected batches
    queued by each worker. ``pin_memory`` changes only the host allocation used
    for CPU-to-GPU copies. Neither option changes sampling, worker assignment,
    batch order, worker seeds, augmentation, loss inputs, or optimization.

    Configurations that omit these fields retain PyTorch's previous defaults.
    """

    num_workers = int(trainer_cfg.num_workers)
    if num_workers < 0:
        raise ValueError("trainer.num_workers must be non-negative")

    options = {
        "num_workers": num_workers,
        "pin_memory": bool(getattr(trainer_cfg, "pin_memory", True)),
    }
    if num_workers > 0:
        prefetch_factor = int(getattr(trainer_cfg, "prefetch_factor", 2))
        if prefetch_factor <= 0:
            raise ValueError(
                "trainer.prefetch_factor must be positive when workers are "
                "enabled"
            )
        options["prefetch_factor"] = prefetch_factor
    return options


__all__ = ["dataloader_memory_options"]
