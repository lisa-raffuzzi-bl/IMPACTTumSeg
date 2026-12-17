#!/usr/bin/env python3
"""Run a 20-iteration CPU KonfAI smoke test on synthetic CBCT/tumor data."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

import nibabel as nib
import numpy as np
from ruamel.yaml import YAML
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.build_tumor_dataset import build_dataset  # noqa: E402


def _write_source_case(root: Path, name: str, center: tuple[int, int, int]) -> None:
    case = root / name
    case.mkdir(parents=True)
    shape = (16, 16, 16)
    image = np.zeros(shape, dtype=np.float32)
    organ = np.zeros(shape, dtype=np.uint8)
    tumor = np.zeros(shape, dtype=np.uint8)
    z, y, x = np.ogrid[:shape[0], :shape[1], :shape[2]]
    left = (z - 8) ** 2 + (y - 6) ** 2 + (x - 5) ** 2 <= 16
    right = (z - 8) ** 2 + (y - 6) ** 2 + (x - 11) ** 2 <= 16
    organ[left] = 13
    organ[right] = 15
    image[left | right] = -0.8
    image[~(left | right)] = 0.2
    sphere = sum((axis - midpoint) ** 2 for axis, midpoint in zip((z, y, x), center)) <= 2
    tumor[sphere] = 1
    image[sphere] = 0.6
    affine = np.diag([2.0, 2.0, 2.0, 1.0])
    nib.save(nib.Nifti1Image(image, affine), case / "image.nii.gz")
    nib.save(nib.Nifti1Image(organ, affine), case / "organ.nii.gz")
    nib.save(nib.Nifti1Image(tumor, affine), case / "tumor.nii.gz")


def _smoke_config(template_path: Path, output_path: Path, dataset_root: Path, splits_root: Path) -> Path:
    yaml = YAML()
    document = yaml.load(template_path.read_text(encoding="utf-8"))
    trainer = document["Trainer"]
    trainer["train_name"] = "IMPACTSeg_tumor_cpu_smoke"
    trainer["autocast"] = False
    trainer["it_validation"] = 5
    model = trainer["Model"]["ImpactSegResidualEncoderUNet"]
    model["num_classes"] = 133
    model["n_stages"] = 3
    model["features_per_stage"] = [4, 8, 16]
    model["strides"] = [1, 2, 2]
    model["n_blocks_per_stage"] = [1, 1, 1]
    model["n_conv_per_stage_decoder"] = [1, 1]
    model["deep_supervision_outputs"] = 2
    model["init_checkpoint"] = None
    model["optimizer"]["lr"] = 1.0e-3
    scheduler = model["schedulers"]["PolyLRScheduler"]
    scheduler["initial_lr"] = 1.0e-3
    scheduler["max_steps"] = 20
    model["outputs_criterions"] = {
        "Logits_1": {
            "targets_criterions": {
                "mask_fine": {
                    "criterions_loader": {
                        "impactseg_losses:SegCrossEntropy": {
                            "is_loss": True,
                            "group": 0,
                            "start": 0,
                            "stop": None,
                            "accumulation": False,
                            "schedulers": {"Constant": {"nb_step": 0}},
                            "background_weight": 0.2,
                            "label_smoothing": 0.02,
                            "tumor_class": 132,
                            "tumor_weight": 5.0,
                        }
                    }
                }
            }
        },
        "Softmax_1": {
            "targets_criterions": {
                "mask_fine": {
                    "criterions_loader": {
                        "impactseg_losses:DiceNoBackground": {
                            "is_loss": True,
                            "group": 0,
                            "start": 0,
                            "stop": None,
                            "accumulation": False,
                            "schedulers": {"Constant": {"nb_step": 0}},
                            "smooth": 1.0e-6,
                            "only_present": True,
                            "tumor_class": 132,
                            "tumor_weight": 5.0,
                        }
                    }
                }
            }
        },
    }
    dataset = trainer["Dataset"]
    dataset["dataset_filenames"] = [f"{dataset_root}/CBCT:a:nii"]
    dataset["subset"] = str(splits_root / "fold1" / "fit.txt")
    dataset["validation"] = str(splits_root / "fold1" / "validation.txt")
    dataset["augmentations"] = None
    dataset["foreground_sampling"]["foreground_probability"] = 0.7
    dataset["foreground_sampling"]["tumor_probability"] = 0.5
    dataset["batch_size"] = 1
    dataset["memory_budget"] = "2 GiB"
    dataset["num_workers"] = 0
    dataset["pin_memory"] = False
    dataset["prefetch_factor"] = None
    dataset["persistent_workers"] = False
    dataset["Patch"]["patch_size"] = [16, 16, 16]
    trainer["data_log"] = None
    with output_path.open("w", encoding="utf-8") as handle:
        yaml.dump(document, handle)
    return output_path


def _run(command: list[str], env: dict[str, str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        command,
        cwd=ROOT,
        env=env,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        check=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, default=None)
    parser.add_argument("--keep-workspace", action="store_true")
    args = parser.parse_args()
    workspace = args.workspace.resolve() if args.workspace else Path(
        tempfile.mkdtemp(prefix="impactseg-tumor-smoke-")
    ).resolve()
    workspace.mkdir(parents=True, exist_ok=True)
    try:
        source = workspace / "source"
        _write_source_case(source, "P001", (7, 7, 5))
        _write_source_case(source, "P002", (9, 5, 11))
        manifest = workspace / "manifest.csv"
        manifest.write_text(
            "patient_id,timepoint,image_path,organ_label_path,tumor_label_path,"
            "tumor_label_provenance,include,fold\n"
            "P001,1,source/P001/image.nii.gz,source/P001/organ.nii.gz,"
            "source/P001/tumor.nii.gz,manual,true,1\n"
            "P002,1,source/P002/image.nii.gz,source/P002/organ.nii.gz,"
            "source/P002/tumor.nii.gz,manual,true,1\n",
            encoding="utf-8",
        )
        raw_root = workspace / "raw"
        build_dataset(
            manifest,
            raw_root,
            min_lung_volume_ml=0.0,
            max_lung_volume_ml=10000.0,
            max_lung_components=10,
        )
        splits = workspace / "splits" / "fold1"
        splits.mkdir(parents=True)
        (splits / "train.txt").write_text("P001__1\n", encoding="utf-8")
        (splits / "validation.txt").write_text("P002__1\n", encoding="utf-8")
        (splits / "fit.txt").write_text("P001__1\nP002__1\n", encoding="utf-8")
        preprocessed = workspace / "preprocessed"
        preprocessed.mkdir()
        _run(
            [
                sys.executable,
                str(ROOT / "tools" / "preprocess_training_dataset.py"),
                "--source-root",
                str(raw_root),
                "--destination-root",
                str(preprocessed),
                "--splits-root",
                str(workspace / "splits"),
                "--modalities",
                "CBCT",
                "--folds",
                "1",
                "--workers",
                "1",
                "--overwrite",
            ],
            os.environ.copy(),
        )
        config_path = _smoke_config(
            ROOT / "configs" / "train_3d_tumor.yml",
            workspace / "smoke.yml",
            preprocessed,
            workspace / "splits",
        )
        checkpoints = workspace / "checkpoints"
        statistics = workspace / "statistics"
        env = dict(os.environ)
        env["PYTHONPATH"] = str(ROOT)
        env["IMPACTSEG_MAX_ITERATIONS"] = "20"
        result = _run(
            [
                sys.executable,
                "-m",
                "impactseg.konfai_train",
                "TRAIN",
                "-y",
                "--cpu",
                "1",
                "--config",
                str(config_path),
                "--checkpoints-dir",
                str(checkpoints),
                "--statistics-dir",
                str(statistics),
            ],
            env,
        )
        checkpoint = next(checkpoints.rglob("*.pt"))
        state = torch.load(checkpoint, map_location="cpu", weights_only=False)
        loss_lines = [line for line in result.stdout.splitlines() if "loss" in line.lower()]
        ce_losses = [
            float(match.group(1))
            for line in loss_lines
            if (match := re.search(r"SegCrossEntropy\(1\.00\) : ([0-9.eE+-]+)", line))
        ]
        if not ce_losses or not np.isfinite(ce_losses).all():
            raise RuntimeError("Smoke training produced no finite CE loss")
        if ce_losses[-1] >= ce_losses[0]:
            raise RuntimeError(
                f"Smoke CE loss did not decrease: first={ce_losses[0]}, last={ce_losses[-1]}"
            )
        if int(state["it"]) != 20:
            raise RuntimeError(f"Expected 20 saved iterations, got {state['it']}")
        report = {
            "status": "PASS",
            "checkpoint": str(checkpoint),
            "checkpoint_keys": sorted(str(key) for key in state),
            "contains_model_state": "Model" in state,
            "contains_optimizer_state": any("optimizer_state_dict" in str(key) for key in state),
            "resume_compatible": "Model" in state and any(
                "optimizer_state_dict" in str(key) for key in state
            ),
            "ce_loss_first": ce_losses[0],
            "ce_loss_last": ce_losses[-1],
            "all_losses_finite": True,
            "saved_iteration": int(state["it"]),
            "loss_log_tail": loss_lines[-10:],
            "workspace": str(workspace),
        }
        print(json.dumps(report, indent=2))
    finally:
        if not args.keep_workspace:
            shutil.rmtree(workspace, ignore_errors=True)


if __name__ == "__main__":
    main()
