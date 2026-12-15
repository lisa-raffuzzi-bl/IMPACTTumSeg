"""Partial initialization from a released IMPACT-Seg Safetensors checkpoint."""

from __future__ import annotations

import logging
from pathlib import Path

import torch
from safetensors import safe_open


CHECKPOINT_PREFIX = "Model/ImpactSegResidualEncoderUNet/"
OUTPUT_HEADS = ("Logits_2", "Logits_3", "Logits_4")
OLD_NUM_CLASSES = 132


def _is_output_tensor(name: str) -> bool:
    return any(name == f"{head}.{suffix}" for head in OUTPUT_HEADS for suffix in ("weight", "bias"))


def load_released_tumor_checkpoint(model: torch.nn.Module, checkpoint_path: str | Path) -> dict[str, object]:
    """Copy a released 132-class checkpoint into a compatible 133-class model."""

    checkpoint = Path(checkpoint_path)
    if not checkpoint.is_file():
        raise FileNotFoundError(f"IMPACT-Seg checkpoint not found: {checkpoint}")
    if checkpoint.suffix != ".safetensors":
        raise ValueError(f"Expected a .safetensors checkpoint, got: {checkpoint}")

    model_tensors = model.state_dict()
    loaded: list[str] = []
    expanded: list[str] = []
    with safe_open(str(checkpoint), framework="pt", device="cpu") as source:
        raw_keys = list(source.keys())
        unexpected_prefixes = [key for key in raw_keys if not key.startswith(CHECKPOINT_PREFIX)]
        checkpoint_tensors = {
            key.removeprefix(CHECKPOINT_PREFIX): source.get_tensor(key)
            for key in raw_keys
            if key.startswith(CHECKPOINT_PREFIX)
        }
        missing = sorted(set(model_tensors) - set(checkpoint_tensors))
        unexpected = sorted(set(checkpoint_tensors) - set(model_tensors))
        shape_errors: dict[str, tuple[list[int], list[int]]] = {}
        with torch.no_grad():
            for name in sorted(set(model_tensors) & set(checkpoint_tensors)):
                target = model_tensors[name]
                value = checkpoint_tensors[name]
                if _is_output_tensor(name):
                    expected_source_shape = list(value.shape)
                    expected_target_shape = list(value.shape)
                    expected_target_shape[0] += 1
                    if (
                        expected_source_shape[0] != OLD_NUM_CLASSES
                        or list(target.shape) != expected_target_shape
                    ):
                        shape_errors[name] = (list(value.shape), list(target.shape))
                        continue
                    target[0:OLD_NUM_CLASSES].copy_(value)
                    if name.endswith(".bias"):
                        target[OLD_NUM_CLASSES].fill_(-3.0)
                    expanded.append(name)
                elif list(value.shape) == list(target.shape):
                    target.copy_(value)
                    loaded.append(name)
                else:
                    shape_errors[name] = (list(value.shape), list(target.shape))

    if unexpected_prefixes or missing or unexpected or shape_errors:
        raise RuntimeError(
            "Checkpoint/model mismatch: "
            f"bad_prefixes={unexpected_prefixes}, missing={missing}, unexpected={unexpected}, "
            f"shape_errors={shape_errors}"
        )

    report: dict[str, object] = {
        "checkpoint": str(checkpoint),
        "loaded": loaded,
        "expanded": expanded,
        "missing": missing,
        "unexpected": unexpected,
        "new_channel_bias": -3.0,
    }
    logging.getLogger(__name__).info(
        "IMPACT-Seg checkpoint initialized: loaded=%d expanded=%d missing=%d unexpected=%d",
        len(loaded),
        len(expanded),
        len(missing),
        len(unexpected),
    )
    return report
