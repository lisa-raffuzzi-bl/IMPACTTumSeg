from pathlib import Path

import pytest

from tools.make_tumor_splits import make_splits, validate_patient_partitions


def _write_manifest(path: Path, rows: list[tuple[str, int, str]]) -> None:
    lines = ["patient_id,timepoint,image_path,organ_label_path,tumor_label_path,include,fold\n"]
    for patient, timepoint, fold in rows:
        lines.append(
            f"{patient},{timepoint},image.nii.gz,organ.nii.gz,tumor.nii.gz,true,{fold}\n"
        )
    path.write_text("".join(lines), encoding="utf-8")


def test_partition_validation_rejects_patient_leakage() -> None:
    with pytest.raises(ValueError, match="Patient leakage"):
        validate_patient_partitions({"train": ["P001"], "validation": ["P001"], "test": []})


def test_make_splits_keeps_all_patient_timepoints_together(tmp_path: Path) -> None:
    manifest = tmp_path / "manifest.csv"
    _write_manifest(
        manifest,
        [
            ("P001", 1, "1"),
            ("P001", 2, "1"),
            ("P002", 1, "2"),
            ("P002", 2, "2"),
            ("P003", 1, "3"),
            ("P004", 1, "4"),
            ("P005", 1, "5"),
        ],
    )
    output = tmp_path / "splits"
    make_splits(manifest, output, folds=5)
    for fold in range(1, 6):
        partition_lists = {
            name: (output / f"fold{fold}" / f"{name}.txt").read_text(encoding="utf-8").splitlines()
            for name in ("train", "validation", "test")
        }
        validate_patient_partitions(partition_lists)
        assert partition_lists["test"] == [
            f"P00{fold}"
        ]


def test_manifest_conflicting_patient_folds_fails(tmp_path: Path) -> None:
    manifest = tmp_path / "manifest.csv"
    _write_manifest(manifest, [("P001", 1, "1"), ("P001", 2, "2")])
    with pytest.raises(ValueError, match="split across folds"):
        make_splits(manifest, tmp_path / "splits", folds=5)
