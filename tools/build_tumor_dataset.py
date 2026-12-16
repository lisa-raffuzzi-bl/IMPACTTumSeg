#!/usr/bin/env python3
"""Build RAS-oriented CBCT cases with tumor label 132 overriding organ labels.

The output retains each case's native shape, affine, and inverse orientation
transform in ``orientation.json`` so predictions can be restored for review.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path

import nibabel as nib
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from impactseg.labels import FINE_LABELS

TUMOR_LABEL = 132
TRUE_VALUES = {"1", "true", "yes", "y"}
FALSE_VALUES = {"0", "false", "no", "n"}
REQUIRED_COLUMNS = {
    "patient_id",
    "timepoint",
    "image_path",
    "organ_label_path",
    "tumor_label_path",
    "tumor_label_provenance",
    "include",
    "fold",
}


def _parse_bool(value: str, row_number: int) -> bool:
    normalized = value.strip().lower()
    if normalized in TRUE_VALUES:
        return True
    if normalized in FALSE_VALUES:
        return False
    raise ValueError(f"Manifest row {row_number}: include must be true/false, got {value!r}")


def _resolve(path_value: str, manifest_dir: Path) -> Path:
    path = Path(path_value).expanduser()
    return path if path.is_absolute() else manifest_dir / path


def _case_id(patient_id: str, timepoint: str) -> str:
    raw = f"{patient_id}__{timepoint}"
    case_id = re.sub(r"[^A-Za-z0-9_.-]+", "_", raw).strip("._")
    if not case_id:
        raise ValueError(f"Invalid patient/timepoint case ID from {patient_id!r}, {timepoint!r}")
    return case_id


def assert_matching_grids(
    image: nib.spatialimages.SpatialImage,
    organ: nib.spatialimages.SpatialImage,
    tumor: nib.spatialimages.SpatialImage,
) -> None:
    """Require all three source volumes to occupy the exact same voxel grid."""

    for name, label_image in (("organ_label", organ), ("tumor_label", tumor)):
        if image.shape != label_image.shape:
            raise ValueError(
                f"{name} shape mismatch: image={image.shape}, {name}={label_image.shape}"
            )
        if not np.allclose(image.affine, label_image.affine, rtol=0.0, atol=1e-5):
            raise ValueError(f"{name} affine does not match image affine")


def canonicalize_triplet(
    image: nib.spatialimages.SpatialImage,
    organ: nib.spatialimages.SpatialImage,
    tumor: nib.spatialimages.SpatialImage,
) -> tuple[nib.spatialimages.SpatialImage, nib.spatialimages.SpatialImage, nib.spatialimages.SpatialImage, dict]:
    """Reorient an already grid-matched triplet to RAS and retain native geometry."""

    assert_matching_grids(image, organ, tumor)
    orientation = nib.orientations.io_orientation(image.affine)
    ras_orientation = nib.orientations.axcodes2ornt(("R", "A", "S"))
    native_to_ras = nib.orientations.ornt_transform(orientation, ras_orientation)
    ras_to_native = nib.orientations.ornt_transform(ras_orientation, orientation)
    canonical = tuple(nib.as_closest_canonical(volume) for volume in (image, organ, tumor))
    assert_matching_grids(*canonical)
    record = {
        "schema": "impactseg-tumor-orientation/v1",
        "native_orientation": nib.aff2axcodes(image.affine),
        "target_orientation": ["R", "A", "S"],
        "native_shape": list(image.shape),
        "native_affine": image.affine.tolist(),
        "canonical_shape": list(canonical[0].shape),
        "canonical_affine": canonical[0].affine.tolist(),
        "native_to_ras": [[int(axis), int(flip)] for axis, flip in native_to_ras],
        "ras_to_native": [[int(axis), int(flip)] for axis, flip in ras_to_native],
    }
    return canonical[0], canonical[1], canonical[2], record


def merge_organ_tumor(organ: np.ndarray, tumor: np.ndarray) -> np.ndarray:
    """Overlay tumor ID 132, giving it priority over all organ labels."""

    if organ.shape != tumor.shape:
        raise ValueError(f"Shape mismatch while merging: organ={organ.shape}, tumor={tumor.shape}")
    if not np.issubdtype(tumor.dtype, np.integer):
        raise ValueError(f"Tumor mask must be integer, got {tumor.dtype}")
    invalid_organ = sorted(set(np.unique(organ)) - (set(FINE_LABELS) - {TUMOR_LABEL}))
    if invalid_organ:
        raise ValueError(f"Organ mask contains invalid labels {invalid_organ}")
    merged = np.asarray(organ, dtype=np.uint8).copy()
    merged[np.asarray(tumor) != 0] = TUMOR_LABEL
    return merged


def build_dataset(manifest_path: Path, output_root: Path, overwrite: bool = False) -> dict[str, object]:
    manifest_path = manifest_path.resolve()
    output_root = output_root.resolve()
    if output_root.exists() and any(output_root.iterdir()) and not overwrite:
        raise FileExistsError(f"Output root is not empty: {output_root}. Pass --overwrite.")
    output_root.mkdir(parents=True, exist_ok=True)
    modality_root = output_root / "CBCT"
    modality_root.mkdir(exist_ok=True)

    included: list[dict[str, str]] = []
    excluded: list[dict[str, object]] = []
    case_ids: set[str] = set()
    with manifest_path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        missing_columns = REQUIRED_COLUMNS - set(reader.fieldnames or [])
        if missing_columns:
            raise ValueError(f"Manifest missing columns: {sorted(missing_columns)}")
        for row_number, row in enumerate(reader, start=2):
            case_id = _case_id(row["patient_id"], row["timepoint"])
            if case_id in case_ids:
                raise ValueError(f"Duplicate patient/timepoint case ID: {case_id}")
            case_ids.add(case_id)
            if not _parse_bool(row["include"], row_number):
                excluded.append({"case_id": case_id, "reason": "include=false"})
                continue
            tumor_value = row["tumor_label_path"].strip()
            if not tumor_value:
                excluded.append({"case_id": case_id, "reason": "missing tumor mask"})
                continue
            paths = {
                "image": _resolve(row["image_path"], manifest_path.parent),
                "organ": _resolve(row["organ_label_path"], manifest_path.parent),
                "tumor": _resolve(tumor_value, manifest_path.parent),
            }
            missing_files = [name for name, path in paths.items() if not path.is_file()]
            if missing_files:
                excluded.append({"case_id": case_id, "reason": f"missing files: {missing_files}"})
                continue
            image, organ, tumor = (nib.load(str(paths[name])) for name in ("image", "organ", "tumor"))
            ras_image, ras_organ, ras_tumor, orientation = canonicalize_triplet(image, organ, tumor)
            merged = merge_organ_tumor(
                np.asanyarray(ras_organ.dataobj),
                np.asanyarray(ras_tumor.dataobj),
            )
            case_root = modality_root / case_id
            case_root.mkdir(parents=True, exist_ok=True)
            nib.save(ras_image, case_root / "image.nii.gz")
            nib.save(nib.Nifti1Image(merged, ras_image.affine), case_root / "mask_fine.nii.gz")
            (case_root / "orientation.json").write_text(
                json.dumps(orientation, indent=2) + "\n",
                encoding="utf-8",
            )
            included.append(
                {
                    "case_id": case_id,
                    "patient_id": row["patient_id"],
                    "timepoint": row["timepoint"],
                    "fold": row["fold"],
                    "tumor_label_provenance": row["tumor_label_provenance"],
                }
            )

    report = {
        "schema": "impactseg-tumor-dataset-build/v1",
        "source_manifest": str(manifest_path),
        "output_root": str(output_root),
        "included": len(included),
        "excluded": excluded,
        "cases": included,
    }
    (output_root / "build_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    print(json.dumps(build_dataset(args.manifest, args.output_root, args.overwrite), indent=2))


if __name__ == "__main__":
    main()
