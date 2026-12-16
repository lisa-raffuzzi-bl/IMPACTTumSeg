#!/usr/bin/env python3
"""GPU smoke test for the released checkpoint and local inference pipeline."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
from pathlib import Path
import re
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from impactseg.inference import (  # noqa: E402
    ImpactSegInferencer,
    InferenceSettings,
    load_inference_checkpoint,
    save_inference_result,
)
from impactseg.models import ImpactSegResidualEncoderUNet  # noqa: E402


def _lock_differences(lock_path: Path) -> list[dict[str, str]]:
    differences: list[dict[str, str]] = []
    for line in lock_path.read_text(encoding="utf-8").splitlines():
        match = re.fullmatch(r"([^=<>!\s]+)==(.+)", line.strip())
        if not match:
            continue
        name, expected = match.groups()
        try:
            installed = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            differences.append({"package": name, "expected": expected, "installed": "MISSING"})
            continue
        if installed != expected:
            differences.append({"package": name, "expected": expected, "installed": installed})
    return differences


def _model(num_classes: int, device: torch.device) -> ImpactSegResidualEncoderUNet:
    model = ImpactSegResidualEncoderUNet(
        dim=3,
        in_channels=1,
        num_classes=num_classes,
        norm_mode="INSTANCE_AFFINE",
    )
    return torch.nn.Module.to(model, device)


def checkpoint_gate(checkpoint: Path, device: torch.device) -> dict[str, float]:
    released = _model(132, device)
    tumor = _model(133, device)
    load_inference_checkpoint(released, checkpoint)
    load_inference_checkpoint(tumor, checkpoint)
    released.eval()
    tumor.eval()
    torch.manual_seed(42)
    image = torch.randn(1, 1, 64, 64, 64, device=device)
    with torch.no_grad():
        old = dict(released.named_forward(image))
        new = dict(tumor.named_forward(image))
    return {
        **{
            f"Logits_{stage}_max_abs_difference": (
                new[f"Logits_{stage}"][:, :132] - old[f"Logits_{stage}"]
            ).abs().max().item()
            for stage in (2, 3, 4)
        },
        "tumor_probability_max": new["Softmax_4"][:, 132].max().item(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--patch-size", type=int, nargs=3, default=[128, 128, 128])
    parser.add_argument("--overlap", type=float, default=0.5)
    parser.add_argument("--spacing", type=float, nargs=3, default=[1.5, 1.5, 2.0])
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required for scripts/smoke_cluster.py")
    device = torch.device(f"cuda:{args.gpu}")
    torch.cuda.reset_peak_memory_stats(device)
    gate = checkpoint_gate(args.checkpoint, device)
    settings = InferenceSettings(
        spacing=tuple(args.spacing),
        patch_size=tuple(args.patch_size),
        overlap=args.overlap,
        num_classes=133,
    )
    result = ImpactSegInferencer(
        [args.checkpoint],
        num_classes=133,
        device=device,
        settings=settings,
    ).infer_path(args.input)
    outputs = save_inference_result(result, args.output)
    torch.cuda.synchronize(device)
    print(
        json.dumps(
            {
                "torch": torch.__version__,
                "konfai": importlib.metadata.version("konfai"),
                "cuda": torch.version.cuda,
                "device": torch.cuda.get_device_name(device),
                "checkpoint_gate": gate,
                "requirements_lock_differences": _lock_differences(ROOT / "requirements.lock"),
                "peak_gpu_memory_bytes": torch.cuda.max_memory_allocated(device),
                "outputs": outputs,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
