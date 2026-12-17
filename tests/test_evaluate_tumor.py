from __future__ import annotations

import csv
import subprocess
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest

from impactseg.metrics_tumor import assert_same_grid
from impactseg.metrics_tumor import paired_patient_differences
from tools.evaluate_tumor import (
    build_breakdowns,
    evaluate_manifest,
    patient_and_trajectory_rows,
    validate_group_columns,
)


ROOT = Path(__file__).resolve().parents[1]


def _save(path: Path, data: np.ndarray, affine=np.eye(4)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    nib.save(nib.Nifti1Image(data.astype(np.uint8), affine), path)


def test_grid_mismatch_rejected_loudly() -> None:
    first = nib.Nifti1Image(np.zeros((3, 3, 3)), np.eye(4))
    second = nib.Nifti1Image(np.zeros((4, 3, 3)), np.eye(4))
    with pytest.raises(ValueError, match="shape mismatch"):
        assert_same_grid(first, second)


def test_breakdown_small_group_is_indicative() -> None:
    scans = [
        {
            "patient_id": f"P{i}",
            "timepoint": "1",
            "ref_volume_ml": 1.0,
            "tumor_label_provenance": "manual",
            "dice": 0.5 + i / 10.0,
            "surface_dice": 0.4,
            "hd95_mm": 2.0,
            "absolute_volume_error_ml": 1.0,
            "relative_volume_error_pct": 10.0,
            "pred_volume_ml": 1.0,
        }
        for i in range(4)
    ]
    rows = build_breakdowns(scans, [], ((None, 5.0, "<5 ml"),), n_resamples=20, seed=7)
    assert rows
    assert all(row["indicative_only"] for row in rows)


def test_evaluate_manifest_ends_to_end_and_tracks_grouping(tmp_path: Path) -> None:
    source = tmp_path / "source"
    pred = np.zeros((5, 5, 5), dtype=np.uint8)
    ref = np.zeros_like(pred)
    pred[2, 2, 2] = 132
    ref[2, 2, 2] = 1
    _save(source / "pred.nii.gz", pred)
    _save(source / "ref.nii.gz", ref)
    manifest = tmp_path / "manifest.csv"
    manifest.write_text(
        "patient_id,timepoint,pred_path,ref_path,tumor_label_provenance,scanner\n"
        "P001,1,source/pred.nii.gz,source/ref.nii.gz,manual,Elekta\n",
        encoding="utf-8",
    )
    output = tmp_path / "output"
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "tools" / "evaluate_tumor.py"),
            "--manifest",
            str(manifest),
            "--output",
            str(output),
            "--n-resamples",
            "20",
            "--seed",
            "3",
            "--group-by",
            "scanner",
        ],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    for name in (
        "per_scan.csv",
        "per_patient.csv",
        "summary.csv",
        "breakdowns.csv",
        "trajectories.csv",
        "summary.md",
    ):
        assert (output / name).is_file()
    with (output / "breakdowns.csv").open(newline="", encoding="utf-8") as handle:
        breakdowns = list(csv.DictReader(handle))
    assert any(row["group_field"] == "scanner" and row["group_value"] == "Elekta" for row in breakdowns)
    assert all(row["indicative_only"] == "True" for row in breakdowns)


def test_manifest_grid_mismatch_fails(tmp_path: Path) -> None:
    _save(tmp_path / "pred.nii.gz", np.zeros((3, 3, 3), dtype=np.uint8))
    _save(tmp_path / "ref.nii.gz", np.zeros((4, 3, 3), dtype=np.uint8))
    manifest = tmp_path / "manifest.csv"
    manifest.write_text(
        "patient_id,timepoint,pred_path,ref_path\nP001,1,pred.nii.gz,ref.nii.gz\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="shape mismatch"):
        evaluate_manifest(manifest)


def test_trajectory_rows_keep_patient_timepoints_ordered(tmp_path: Path) -> None:
    scans = [
        {
            "patient_id": "P001",
            "timepoint": "2",
            "dice": 0.8,
            "surface_dice": 0.7,
            "hd95_mm": 2.0,
            "absolute_volume_error_ml": 2.0,
            "relative_volume_error_pct": 20.0,
            "pred_volume_ml": 12.0,
            "ref_volume_ml": 10.0,
        },
        {
            "patient_id": "P001",
            "timepoint": "1",
            "dice": 0.7,
            "surface_dice": 0.6,
            "hd95_mm": 3.0,
            "absolute_volume_error_ml": 1.0,
            "relative_volume_error_pct": 10.0,
            "pred_volume_ml": 11.0,
            "ref_volume_ml": 10.0,
        },
    ]
    _, trajectories, patients, _ = patient_and_trajectory_rows(scans)
    assert [row["timepoint"] for row in trajectories] == ["1", "2"]
    assert patients[0]["trajectory_mae_ml"] == 1.5


def test_paired_patient_comparison_uses_patient_differences() -> None:
    primary = [
        {
            "patient_id": "P1",
            "dice": 0.7,
            "absolute_volume_error_ml": 2.0,
        },
        {
            "patient_id": "P2",
            "dice": 0.8,
            "absolute_volume_error_ml": 3.0,
        },
    ]
    comparison = [
        {
            "patient_id": "P1",
            "dice": 0.8,
            "absolute_volume_error_ml": 1.5,
        },
        {
            "patient_id": "P2",
            "dice": 0.9,
            "absolute_volume_error_ml": 2.0,
        },
    ]
    rows = paired_patient_differences(primary, comparison, n_resamples=20, seed=7)
    by_metric = {row["metric"]: row for row in rows}
    assert by_metric["dice"]["mean"] == pytest.approx(0.1)
    assert by_metric["absolute_volume_error_ml"]["mean"] == pytest.approx(-0.75)


def test_unknown_group_by_column_fails(tmp_path: Path) -> None:
    manifest = tmp_path / "manifest.csv"
    manifest.write_text(
        "patient_id,timepoint,pred_path,ref_path\nP001,1,pred,ref\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="not found"):
        validate_group_columns(manifest, ["scanner"])


def test_copy_prior_check_only_flags_large_reference_change(tmp_path: Path) -> None:
    pred = np.zeros((5, 5, 5), dtype=np.uint8)
    ref = pred.copy()
    prior = pred.copy()
    pred[2, 2, 2] = 1
    ref[2:4, 2:4, 2] = 1
    prior[2, 2, 2] = 1
    _save(tmp_path / "pred.nii.gz", pred)
    _save(tmp_path / "ref.nii.gz", ref)
    _save(tmp_path / "prior.nii.gz", prior)
    manifest = tmp_path / "manifest.csv"
    manifest.write_text(
        "patient_id,timepoint,pred_path,ref_path,prior_path\n"
        "P001,2,pred.nii.gz,ref.nii.gz,prior.nii.gz\n",
        encoding="utf-8",
    )
    result = evaluate_manifest(manifest, pred_kind="binary", change_threshold_pct=20.0)
    scan = result["per_scan"][0]
    assert bool(scan["copy_prior_qualifies"]) is True
    assert scan["prior_dice"] == 1.0
    assert scan["dice"] < scan["prior_dice"]
