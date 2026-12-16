#!/usr/bin/env python3
"""Run local IMPACT-Seg inference with one or more local fold checkpoints."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from impactseg.inference import ImpactSegInferencer, InferenceSettings, save_inference_result  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--num-classes", type=int, choices=(132, 133), default=132)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--patch-size", type=int, nargs=3, default=[128, 128, 128])
    parser.add_argument("--overlap", type=float, default=0.5)
    parser.add_argument("--spacing", type=float, nargs=3, default=[1.5, 1.5, 2.0])
    args = parser.parse_args()
    settings = InferenceSettings(
        spacing=tuple(args.spacing),
        patch_size=tuple(args.patch_size),
        overlap=args.overlap,
        num_classes=args.num_classes,
    )
    result = ImpactSegInferencer(
        args.checkpoint,
        args.num_classes,
        args.device,
        settings,
    ).infer_path(args.input)
    print(json.dumps(save_inference_result(result, args.output), indent=2))


if __name__ == "__main__":
    main()
