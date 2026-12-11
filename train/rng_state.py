"""Capture and restore process-local random-number-generator state.

The training checkpoint stores one state per distributed rank.  DataLoader
workers are not persistent in this project, so restoring the main process
state before the next iterator is created also restores their deterministic
worker seeds.
"""

from __future__ import annotations

import random
from typing import Any

import numpy as np
import torch


def capture_rng_state() -> dict[str, Any]:
    """Return the complete RNG state owned by the current training process."""

    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
        "torch_cuda": (
            torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []
        ),
    }


def restore_rng_state(state: dict[str, Any]) -> None:
    """Restore a state produced by :func:`capture_rng_state`."""

    required = {"python", "numpy", "torch_cpu", "torch_cuda"}
    missing = sorted(required - set(state))
    if missing:
        raise ValueError(f"Checkpoint RNG state is missing fields: {missing}")
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch_cpu"].cpu())
    cuda_states = state["torch_cuda"]
    if torch.cuda.is_available():
        if len(cuda_states) != torch.cuda.device_count():
            raise ValueError(
                "Checkpoint CUDA RNG device count does not match this rank: "
                f"checkpoint={len(cuda_states)}, current={torch.cuda.device_count()}"
            )
        torch.cuda.set_rng_state_all([item.cpu() for item in cuda_states])
    elif cuda_states:
        raise ValueError(
            "Checkpoint contains CUDA RNG state but CUDA is unavailable"
        )


def restore_rank_rng_state(
    checkpoint: dict[str, Any],
    *,
    rank: int,
    world_size: int,
    require: bool = False,
) -> bool:
    """Restore the current rank from a distributed checkpoint.

    Legacy checkpoints intentionally return ``False`` so historical resume
    workflows remain loadable while new staged runs can assert exact RNG
    restoration through their provenance report.
    """

    states = checkpoint.get("rng_state_by_rank")
    if states is None:
        if require:
            raise ValueError(
                "Exact resume requires checkpoint rng_state_by_rank"
            )
        return False
    recorded_world_size = int(checkpoint.get("rng_world_size", len(states)))
    if recorded_world_size != world_size or len(states) != world_size:
        if require:
            raise ValueError(
                "Checkpoint RNG world size does not match the resumed run: "
                f"checkpoint={recorded_world_size}, current={world_size}"
            )
        return False
    if not 0 <= rank < world_size:
        raise ValueError(f"Invalid rank {rank} for world size {world_size}")
    restore_rng_state(states[rank])
    return True


__all__ = [
    "capture_rng_state",
    "restore_rng_state",
    "restore_rank_rng_state",
]
