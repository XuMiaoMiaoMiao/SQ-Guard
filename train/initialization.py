"""Auditable model initialization modes for controlled training ablations."""

from __future__ import annotations

from typing import Any

import torch


INITIALIZATION_SCOPES = ("full", "point_encoder", "none")


def validate_initialization_request(
    scope: str,
    checkpoint_path: str | None,
    *,
    keep_epoch: bool,
) -> None:
    """Reject ambiguous or internally inconsistent initialization requests."""

    if scope not in INITIALIZATION_SCOPES:
        raise ValueError(
            f"Unknown checkpoints.initialization_scope={scope!r}; "
            f"expected one of {INITIALIZATION_SCOPES}"
        )
    if scope == "point_encoder" and not checkpoint_path:
        raise ValueError(
            "point_encoder initialization requires checkpoints.resume_from"
        )
    if scope == "none" and checkpoint_path:
        raise ValueError(
            "scratch initialization requires checkpoints.resume_from=null; "
            "refusing to silently load a checkpoint"
        )
    if keep_epoch and scope != "full":
        raise ValueError(
            "checkpoints.keep_epoch=true is supported only with full "
            "checkpoint initialization"
        )


def _state_element_count(state: dict[str, Any]) -> int:
    return sum(value.numel() for value in state.values() if torch.is_tensor(value))


def initialize_model(
    model: torch.nn.Module,
    checkpoint: dict[str, Any] | None,
    *,
    scope: str,
    checkpoint_path: str | None,
) -> dict[str, Any]:
    """Initialize ``model`` and return a machine-readable audit report.

    ``full`` preserves the historical SuperFlex behavior, including the model's
    compatibility allowance for newly introduced heads. ``point_encoder`` is
    deliberately strict: every encoder tensor must exist and match. ``none``
    performs no load at all.
    """

    validate_initialization_request(
        scope,
        checkpoint_path,
        keep_epoch=False,
    )

    model_state = model.state_dict()
    encoder_state = model.point_encoder.state_dict()
    report: dict[str, Any] = {
        "initialization_scope": scope,
        "checkpoint_path": checkpoint_path,
        "loaded_state_tensor_count": 0,
        "loaded_state_element_count": 0,
        "model_state_tensor_count": len(model_state),
        "model_state_element_count": _state_element_count(model_state),
        "point_encoder_state_tensor_count": len(encoder_state),
        "point_encoder_state_element_count": _state_element_count(encoder_state),
    }

    if scope == "none" or checkpoint is None:
        report["effective_initialization"] = "scratch"
        return report

    if "model_state_dict" not in checkpoint:
        raise KeyError("Checkpoint is missing model_state_dict")
    source_state = checkpoint["model_state_dict"]

    if scope == "full":
        model.load_state_dict(source_state)
        loaded = {
            key: value
            for key, value in source_state.items()
            if key in model_state and model_state[key].shape == value.shape
        }
        report["effective_initialization"] = "full_checkpoint"
    elif scope == "point_encoder":
        prefix = "point_encoder."
        loaded = {
            key[len(prefix):]: value
            for key, value in source_state.items()
            if key.startswith(prefix)
        }
        if not loaded:
            raise RuntimeError(
                "Checkpoint contains no point_encoder.* tensors"
            )
        # Strict loading is essential: otherwise an apparent encoder-only arm
        # could unknowingly compare different encoder architectures.
        model.point_encoder.load_state_dict(loaded, strict=True)
        report["effective_initialization"] = "point_encoder_checkpoint"
    else:  # guarded by validate_initialization_request; defensive for API use
        raise ValueError(f"Unsupported initialization scope: {scope!r}")

    report["loaded_state_tensor_count"] = len(loaded)
    report["loaded_state_element_count"] = _state_element_count(loaded)
    return report
