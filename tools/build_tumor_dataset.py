#!/usr/bin/env python3
"""Build RAS-oriented CBCT cases with tumor label 132 overriding organ labels.

The output retains each case's native shape, affine, and inverse orientation
transform in ``orientation.json`` so predictions can be restored for review.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from impactseg.inference import ImpactSegInferencer, InferenceSettings  # noqa: E402
from impactseg.labels import FINE_LABELS

TUMOR_LABEL = 132
TRUE_VALUES = {"1", "true", "yes", "y"}
FALSE_VALUES = {"0", "false", "no", "n"}
LUNG_LABELS = tuple(range(13, 18))
DEFAULT_QC_MIN_LUNG_VOLUME_ML = 500.0
DEFAULT_QC_MAX_LUNG_VOLUME_ML = 10000.0
DEFAULT_QC_MAX_LUNG_COMPONENTS = 10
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


def _assert_pair_grid(image: nib.spatialimages.SpatialImage, other: nib.spatialimages.SpatialImage, name: str) -> None:
    if image.shape != other.shape:
        raise ValueError(f"{name} shape mismatch: image={image.shape}, {name}={other.shape}")
    if not np.allclose(image.affine, other.affine, rtol=0.0, atol=1e-5):
        raise ValueError(f"{name} affine does not match image affine")


def canonicalize_image(image: nib.spatialimages.SpatialImage) -> tuple[nib.Nifti1Image, dict]:
    """Reorient an image to RAS and retain native-grid restoration metadata."""

    orientation = nib.orientations.io_orientation(image.affine)
    ras_orientation = nib.orientations.axcodes2ornt(("R", "A", "S"))
    native_to_ras = nib.orientations.ornt_transform(orientation, ras_orientation)
    ras_to_native = nib.orientations.ornt_transform(ras_orientation, orientation)
    canonical_image = nib.as_closest_canonical(image)
    record = {
        "schema": "impactseg-tumor-orientation/v1",
        "native_orientation": nib.aff2axcodes(image.affine),
        "target_orientation": ["R", "A", "S"],
        "native_shape": list(image.shape),
        "native_affine": image.affine.tolist(),
        "canonical_shape": list(canonical_image.shape),
        "canonical_affine": canonical_image.affine.tolist(),
        "native_to_ras": [[int(axis), int(flip)] for axis, flip in native_to_ras],
        "ras_to_native": [[int(axis), int(flip)] for axis, flip in ras_to_native],
    }
    return canonical_image, record


def canonicalize_pair(
    image: nib.spatialimages.SpatialImage,
    other: nib.spatialimages.SpatialImage,
    other_name: str = "label",
) -> tuple[nib.spatialimages.SpatialImage, nib.spatialimages.SpatialImage, dict]:
    """Reorient an image and one grid-matched volume to RAS."""

    _assert_pair_grid(image, other, other_name)
    canonical_image, record = canonicalize_image(image)
    canonical_other = nib.as_closest_canonical(other)
    _assert_pair_grid(canonical_image, canonical_other, other_name)
    return canonical_image, canonical_other, record


def canonicalize_triplet(
    image: nib.spatialimages.SpatialImage,
    organ: nib.spatialimages.SpatialImage,
    tumor: nib.spatialimages.SpatialImage,
) -> tuple[nib.spatialimages.SpatialImage, nib.spatialimages.SpatialImage, nib.spatialimages.SpatialImage, dict]:
    """Reorient an already grid-matched triplet to RAS and retain native geometry."""

    assert_matching_grids(image, organ, tumor)
    canonical = tuple(nib.as_closest_canonical(volume) for volume in (image, organ, tumor))
    assert_matching_grids(*canonical)
    _, _, record = canonicalize_pair(image, tumor, "tumor_label")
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


def _file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def lung_qc(
    organ: np.ndarray,
    affine: np.ndarray,
    min_lung_volume_ml: float = DEFAULT_QC_MIN_LUNG_VOLUME_ML,
    max_lung_volume_ml: float = DEFAULT_QC_MAX_LUNG_VOLUME_ML,
    max_lung_components: int = DEFAULT_QC_MAX_LUNG_COMPONENTS,
) -> dict[str, object]:
    """Compute conservative software QC; thresholds are not clinical validation."""

    lungs = np.isin(organ, LUNG_LABELS)
    components = int(ndimage.label(lungs, structure=np.ones((3, 3, 3), dtype=np.uint8))[1])
    voxel_volume_ml = float(abs(np.linalg.det(affine[:3, :3])) / 1000.0)
    volume_ml = float(lungs.sum() * voxel_volume_ml)
    failures: list[str] = []
    if volume_ml < min_lung_volume_ml:
        failures.append("lung_volume_below_minimum")
    if volume_ml > max_lung_volume_ml:
        failures.append("lung_volume_above_maximum")
    if components > max_lung_components:
        failures.append("too_many_lung_components")
    return {
        "lung_volume_ml": volume_ml,
        "lung_component_count": components,
        "qc_pass": not failures,
        "qc_failures": ";".join(failures),
    }


def _auto_organ_labels(
    image_path: Path,
    canonical_image: nib.Nifti1Image,
    inferencer: ImpactSegInferencer,
    cache_root: Path,
    checkpoint_hash: str,
) -> nib.Nifti1Image:
    image_hash = _file_hash(image_path)
    cache_key = hashlib.sha256(
        f"{image_hash}:{checkpoint_hash}:{inferencer.settings.cache_key()}".encode()
    ).hexdigest()
    cache_entry = cache_root / cache_key
    cache_mask = cache_entry / "organ_labels.nii.gz"
    cache_metadata = cache_entry / "metadata.json"
    if cache_mask.is_file() and cache_metadata.is_file():
        cached = nib.load(cache_mask)
        _assert_pair_grid(canonical_image, cached, "cached_organ_label")
        return cached

    result = inferencer.infer_image(canonical_image, restore_native=False)
    if result.segmentation.shape != canonical_image.shape or not np.allclose(
        result.segmentation.affine, canonical_image.affine, rtol=0.0, atol=1e-5
    ):
        raise RuntimeError("Automatic organ inference did not return the canonical CBCT grid")
    cache_entry.mkdir(parents=True, exist_ok=True)
    nib.save(result.segmentation, cache_mask)
    cache_metadata.write_text(
        json.dumps(
            {
                "image_sha256": image_hash,
                "checkpoint_sha256": checkpoint_hash,
                "inference_settings_sha256": inferencer.settings.cache_key(),
            },
            indent=2,
        ) + "\n",
        encoding="utf-8",
    )
    return result.segmentation


def build_dataset(
    manifest_path: Path,
    output_root: Path,
    overwrite: bool = False,
    organ_source: str = "manifest",
    organ_checkpoints: list[str | Path] | None = None,
    organ_cache_root: Path | None = None,
    device: str = "cpu",
    inference_settings: InferenceSettings | None = None,
    min_lung_volume_ml: float = DEFAULT_QC_MIN_LUNG_VOLUME_ML,
    max_lung_volume_ml: float = DEFAULT_QC_MAX_LUNG_VOLUME_ML,
    max_lung_components: int = DEFAULT_QC_MAX_LUNG_COMPONENTS,
    organ_inferencer: ImpactSegInferencer | None = None,
    checkpoint_hash_override: str | None = None,
) -> dict[str, object]:
    if organ_source not in {"manifest", "auto"}:
        raise ValueError("organ_source must be manifest or auto")
    manifest_path = manifest_path.resolve()
    output_root = output_root.resolve()
    if output_root.exists() and any(output_root.iterdir()) and not overwrite:
        raise FileExistsError(f"Output root is not empty: {output_root}. Pass --overwrite.")
    output_root.mkdir(parents=True, exist_ok=True)
    modality_root = output_root / "CBCT"
    modality_root.mkdir(exist_ok=True)
    settings = inference_settings or InferenceSettings(num_classes=132)
    if settings.num_classes != 132:
        raise ValueError("Automatic organ inference requires the 132-class released model")
    cache_root = (organ_cache_root or output_root / ".organ_cache").resolve()
    inferencer = organ_inferencer
    checkpoint_hash = checkpoint_hash_override
    if organ_source == "auto" and inferencer is None:
        if not organ_checkpoints:
            raise ValueError("auto organ source requires --organ-checkpoint")
        inferencer = ImpactSegInferencer(
            [Path(path) for path in organ_checkpoints],
            num_classes=132,
            device=device,
            settings=settings,
        )
        checkpoint_hash = hashlib.sha256(
            "\0".join(_file_hash(Path(path)) for path in organ_checkpoints).encode()
        ).hexdigest()
    if inferencer is not None and checkpoint_hash is None:
        checkpoint_hash = "software-test"

    included: list[dict[str, str]] = []
    excluded: list[dict[str, object]] = []
    qc_rows: list[dict[str, object]] = []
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
                "tumor": _resolve(tumor_value, manifest_path.parent),
            }
            if row["organ_label_path"].strip():
                paths["organ"] = _resolve(row["organ_label_path"], manifest_path.parent)
            missing_files = [name for name, path in paths.items() if not path.is_file()]
            if missing_files:
                excluded.append({"case_id": case_id, "reason": f"missing files: {missing_files}"})
                continue
            image, tumor = nib.load(str(paths["image"])), nib.load(str(paths["tumor"]))
            if "organ" in paths:
                organ = nib.load(str(paths["organ"]))
                ras_image, ras_organ, ras_tumor, orientation = canonicalize_triplet(image, organ, tumor)
            elif organ_source == "auto":
                if inferencer is None or checkpoint_hash is None:
                    raise RuntimeError("Automatic organ source was not initialized")
                _assert_pair_grid(image, tumor, "tumor_label")
                ras_image, orientation = canonicalize_image(image)
                ras_organ = _auto_organ_labels(
                    paths["image"], ras_image, inferencer, cache_root, checkpoint_hash
                )
                ras_tumor = nib.as_closest_canonical(tumor)
                _assert_pair_grid(ras_image, ras_tumor, "tumor_label")
            else:
                excluded.append({"case_id": case_id, "reason": "missing organ mask"})
                continue
            organ_values = np.asanyarray(ras_organ.dataobj)
            qc = lung_qc(
                organ_values,
                ras_organ.affine,
                min_lung_volume_ml,
                max_lung_volume_ml,
                max_lung_components,
            )
            merged = merge_organ_tumor(
                organ_values,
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
            qc_rows.append(
                {
                    "case_id": case_id,
                    **qc,
                }
            )

    report = {
        "schema": "impactseg-tumor-dataset-build/v1",
        "source_manifest": str(manifest_path),
        "output_root": str(output_root),
        "included": len(included),
        "excluded": excluded,
        "cases": included,
        "qc_thresholds": {
            "min_lung_volume_ml": min_lung_volume_ml,
            "max_lung_volume_ml": max_lung_volume_ml,
            "max_lung_components": max_lung_components,
        },
    }
    (output_root / "build_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    with (output_root / "case_qc.csv").open("w", newline="", encoding="utf-8") as handle:
        fieldnames = [
            "case_id",
            "lung_volume_ml",
            "lung_component_count",
            "qc_pass",
            "qc_failures",
        ]
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(qc_rows)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--organ-source", choices=("manifest", "auto"), default="manifest")
    parser.add_argument("--organ-checkpoint", type=Path, action="append")
    parser.add_argument("--organ-cache-root", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--patch-size", type=int, nargs=3, default=[128, 128, 128])
    parser.add_argument("--overlap", type=float, default=0.5)
    parser.add_argument("--spacing", type=float, nargs=3, default=[1.5, 1.5, 2.0])
    parser.add_argument(
        "--qc-min-lung-volume-ml",
        type=float,
        default=DEFAULT_QC_MIN_LUNG_VOLUME_ML,
        help="Minimum lung volume for software QC in mL (default: 500).",
    )
    parser.add_argument(
        "--qc-max-lung-volume-ml",
        type=float,
        default=DEFAULT_QC_MAX_LUNG_VOLUME_ML,
        help="Maximum lung volume for software QC in mL (default: 10000).",
    )
    parser.add_argument(
        "--qc-max-lung-components",
        type=int,
        default=DEFAULT_QC_MAX_LUNG_COMPONENTS,
        help="Maximum 26-connected lung components for software QC (default: 10).",
    )
    args = parser.parse_args()
    settings = InferenceSettings(
        spacing=tuple(args.spacing),
        patch_size=tuple(args.patch_size),
        overlap=args.overlap,
        num_classes=132,
    )
    print(
        json.dumps(
            build_dataset(
                args.manifest,
                args.output_root,
                args.overwrite,
                organ_source=args.organ_source,
                organ_checkpoints=args.organ_checkpoint,
                organ_cache_root=args.organ_cache_root,
                device=args.device,
                inference_settings=settings,
                min_lung_volume_ml=args.qc_min_lung_volume_ml,
                max_lung_volume_ml=args.qc_max_lung_volume_ml,
                max_lung_components=args.qc_max_lung_components,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
