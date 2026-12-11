"""Deterministic sampling utilities for category-imbalanced datasets."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterator

import torch
import torch.distributed as dist
from torch.utils.data import Sampler


class CategoryBalancedSampler(Sampler[int]):
    """Draw the same number of training examples from every category.

    ShapeNet categories differ by almost two orders of magnitude in size.  A
    regular object-wise shuffle therefore makes the three added categories a
    negligible part of mixed-16 fine-tuning.  This sampler selects a fresh,
    deterministic subset from large categories and samples with replacement
    from categories smaller than ``samples_per_category``.

    The epoch is part of the random seed so a resumed run can reconstruct the
    exact sample sequence for any epoch without replaying earlier epochs.
    """

    def __init__(
        self,
        dataset,
        samples_per_category: int,
        seed: int = 0,
    ) -> None:
        if samples_per_category <= 0:
            raise ValueError("samples_per_category must be positive")
        models = getattr(dataset, "models", None)
        if models is None:
            raise TypeError("category-balanced sampling requires dataset.models")

        grouped: dict[str, list[int]] = defaultdict(list)
        for index, model in enumerate(models):
            if "category" not in model:
                raise ValueError(
                    "category-balanced sampling requires a category per model"
                )
            grouped[str(model["category"])].append(index)
        if not grouped:
            raise ValueError("cannot balance an empty dataset")

        self.samples_per_category = int(samples_per_category)
        self.seed = int(seed)
        self.epoch = 0
        self.category_indices = {
            category: tuple(indices)
            for category, indices in sorted(grouped.items())
        }
        self.categories = tuple(self.category_indices)

    def set_epoch(self, epoch: int) -> None:
        if epoch < 0:
            raise ValueError("epoch must not be negative")
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return len(self.categories) * self.samples_per_category

    def __iter__(self) -> Iterator[int]:
        generator = torch.Generator()
        generator.manual_seed(self.seed + self.epoch)
        selected: list[int] = []

        for category in self.categories:
            indices = self.category_indices[category]
            count = len(indices)
            if count >= self.samples_per_category:
                positions = torch.randperm(count, generator=generator)[
                    : self.samples_per_category
                ]
            else:
                positions = torch.randint(
                    count,
                    (self.samples_per_category,),
                    generator=generator,
                )
            selected.extend(indices[position] for position in positions.tolist())

        order = torch.randperm(len(selected), generator=generator).tolist()
        return iter(selected[position] for position in order)


class DistributedCategoryBalancedSampler(Sampler[int]):
    """Shard one deterministic balanced epoch across DDP ranks.

    Each rank receives every ``num_replicas``-th entry from the same global
    :class:`CategoryBalancedSampler` sequence.  If ``pad_to_world_size`` is
    enabled, the shortest prefix needed to make the sequence divisible by the
    world size is appended before sharding.  Padding is explicit because it
    introduces a very small number of duplicate training samples; it is needed
    for the 4095-sample three-category schedule to give all four ranks the same
    number of optimizer steps.
    """

    def __init__(
        self,
        dataset,
        samples_per_category: int,
        *,
        num_replicas: int | None = None,
        rank: int | None = None,
        seed: int = 0,
        pad_to_world_size: bool = False,
    ) -> None:
        if num_replicas is None:
            if not dist.is_available() or not dist.is_initialized():
                raise RuntimeError(
                    "num_replicas is required before torch.distributed is "
                    "initialized"
                )
            num_replicas = dist.get_world_size()
        if rank is None:
            if not dist.is_available() or not dist.is_initialized():
                raise RuntimeError(
                    "rank is required before torch.distributed is initialized"
                )
            rank = dist.get_rank()
        if num_replicas <= 0:
            raise ValueError("num_replicas must be positive")
        if not 0 <= rank < num_replicas:
            raise ValueError("rank must lie in [0, num_replicas)")

        self.global_sampler = CategoryBalancedSampler(
            dataset,
            samples_per_category=samples_per_category,
            seed=seed,
        )
        remainder = len(self.global_sampler) % num_replicas
        if remainder and not pad_to_world_size:
            raise ValueError(
                "The balanced global epoch must be divisible by the DDP world "
                f"size unless pad_to_world_size is enabled; got "
                f"{len(self.global_sampler)} samples and {num_replicas} ranks"
            )
        self.num_replicas = int(num_replicas)
        self.rank = int(rank)
        self.padding_size = (self.num_replicas - remainder) % self.num_replicas
        self.total_size = len(self.global_sampler) + self.padding_size
        self.num_samples = self.total_size // self.num_replicas
        self.pad_to_world_size = bool(pad_to_world_size)
        self.samples_per_category = self.global_sampler.samples_per_category
        self.seed = self.global_sampler.seed
        self.epoch = self.global_sampler.epoch
        self.categories = self.global_sampler.categories

    def set_epoch(self, epoch: int) -> None:
        self.global_sampler.set_epoch(epoch)
        self.epoch = self.global_sampler.epoch

    def __len__(self) -> int:
        return self.num_samples

    def __iter__(self) -> Iterator[int]:
        global_indices = list(self.global_sampler)
        if self.padding_size:
            global_indices.extend(global_indices[: self.padding_size])
        local_indices = global_indices[self.rank : self.total_size : self.num_replicas]
        if len(local_indices) != self.num_samples:
            raise RuntimeError(
                "distributed balanced sampler produced an uneven shard"
            )
        return iter(local_indices)


class DistributedEvalSampler(Sampler[int]):
    """Partition evaluation data exactly once, without padding duplicates."""

    def __init__(
        self,
        dataset,
        *,
        num_replicas: int | None = None,
        rank: int | None = None,
    ) -> None:
        if num_replicas is None:
            if not dist.is_available() or not dist.is_initialized():
                raise RuntimeError(
                    "num_replicas requires initialized distributed state"
                )
            num_replicas = dist.get_world_size()
        if rank is None:
            if not dist.is_available() or not dist.is_initialized():
                raise RuntimeError("rank requires initialized distributed state")
            rank = dist.get_rank()
        if num_replicas <= 0 or not 0 <= rank < num_replicas:
            raise ValueError("invalid distributed evaluation rank/world size")
        self.dataset = dataset
        self.num_replicas = int(num_replicas)
        self.rank = int(rank)

    def __len__(self) -> int:
        size = len(self.dataset)
        if self.rank >= size:
            return 0
        return (size - 1 - self.rank) // self.num_replicas + 1

    def __iter__(self) -> Iterator[int]:
        return iter(range(self.rank, len(self.dataset), self.num_replicas))


__all__ = [
    "CategoryBalancedSampler",
    "DistributedCategoryBalancedSampler",
    "DistributedEvalSampler",
]
