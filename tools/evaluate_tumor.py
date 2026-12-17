#!/usr/bin/env python3
"""Evaluate tumor masks with physical metrics, patient-level aggregation, and optional trajectories."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import re
import sys
from typing import Iterable

import nibabel as nib
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from impactseg.metrics_tumor import (
    DEFAULT_SIZE_BINS,
    METRIC_NAMES,
    aggregate_patient_rows,
    aggregate_values,
    assert_same_grid,
    mask_metrics,
    paired_patient_differences,
    parse_size_bins,
    reference_size_bin,
    summarize_patient_rows,
    trajectory_metrics,
    tumor_metrics,
    volume_change_correlations,
)

BASE_COLUMNS = {"patient_id", "timepoint", "pred_path", "ref_path"}
OPTIONAL_COLUMNS = {
    "pred_prob_path",
    "disagreement_path",
    "lung_mask_path",
    "tumor_label_provenance",
    "prior_path",
}


def resolve_path(value: str, manifest_dir: Path) -> Path:
    path = Path(value.strip()).expanduser()
    return path if path.is_absolute() else manifest_dir / path


def load_mask(path: Path) -> nib.spatialimages.SpatialImage:
    if not path.is_file():
        raise FileNotFoundError(f"Volume not found: {path}")
    return nib.load(str(path))


def as_prediction(image: nib.spatialimages.SpatialImage, kind: str, tumor_id: int) -> np.ndarray:
    values = np.asanyarray(image.dataobj)
    if kind == "binary":
        return values != 0
    if kind == "combined":
        return values == tumor_id
    if kind == "auto":
        unique = np.unique(values)
        return values != 0 if len(unique) <= 2 and not np.any(unique == tumor_id) else values == tumor_id
    raise ValueError(f"Unknown prediction kind: {kind}")


def _optional_image(
    row: dict[str, str],
    column: str,
    manifest_dir: Path,
    pred_image: nib.spatialimages.SpatialImage,
) -> nib.spatialimages.SpatialImage | None:
    value = row.get(column, "").strip()
    if not value:
        return None
    image = load_mask(resolve_path(value, manifest_dir))
    assert_same_grid(pred_image, image, "prediction", column)
    return image


def evaluate_manifest(
    manifest_path: Path,
    tumor_id: int = 132,
    pred_kind: str = "auto",
    sdsc_tolerance_mm: float = 4.38,
    change_threshold_pct: float = 20.0,
) -> dict[str, object]:
    manifest_path = manifest_path.resolve()
    per_scan: list[dict] = []
    seen: set[tuple[str, str]] = set()
    with manifest_path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        missing = BASE_COLUMNS - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Manifest missing required columns: {sorted(missing)}")
        available_columns = set(reader.fieldnames or [])
        for row_number, row in enumerate(reader, start=2):
            patient_id = row["patient_id"].strip()
            timepoint = row["timepoint"].strip()
            if not patient_id or not timepoint:
                raise ValueError(f"Manifest row {row_number}: patient_id and timepoint are required")
            key = (patient_id, timepoint)
            if key in seen:
                raise ValueError(f"Duplicate patient/timepoint row: {key}")
            seen.add(key)
            pred_image = load_mask(resolve_path(row["pred_path"], manifest_path.parent))
            ref_image = load_mask(resolve_path(row["ref_path"], manifest_path.parent))
            assert_same_grid(ref_image, pred_image, "reference", "prediction")
            pred = as_prediction(pred_image, pred_kind, tumor_id)
            ref = np.asanyarray(ref_image.dataobj) != 0
            result = tumor_metrics(pred, ref, pred_image.affine, sdsc_tolerance_mm)
            probability_image = _optional_image(
                row, "pred_prob_path", manifest_path.parent, pred_image
            )
            disagreement_image = _optional_image(
                row, "disagreement_path", manifest_path.parent, pred_image
            )
            lung_image = _optional_image(row, "lung_mask_path", manifest_path.parent, pred_image)
            result.update(
                mask_metrics(
                    pred,
                    (
                        np.asanyarray(probability_image.dataobj)
                        if probability_image is not None
                        else None
                    ),
                    (
                        np.asanyarray(disagreement_image.dataobj)
                        if disagreement_image is not None
                        else None
                    ),
                    np.asanyarray(lung_image.dataobj) if lung_image is not None else None,
                )
            )
            prior_dice = np.nan
            prior_reference_change_pct = np.nan
            prior_qualifies = False
            prior_value = row.get("prior_path", "").strip()
            if prior_value:
                prior_image = load_mask(resolve_path(prior_value, manifest_path.parent))
                assert_same_grid(ref_image, prior_image, "reference", "prior")
                prior = np.asanyarray(prior_image.dataobj) != 0
                prior_volume = prior.sum() * abs(float(np.linalg.det(prior_image.affine[:3, :3]))) / 1000.0
                prior_dice = tumor_metrics(pred, prior, prior_image.affine)["dice"]
                if prior_volume > 0.0:
                    prior_reference_change_pct = (
                        100.0 * (result["ref_volume_ml"] - prior_volume) / prior_volume
                    )
                    prior_qualifies = abs(prior_reference_change_pct) > change_threshold_pct
            scan = {
                "patient_id": patient_id,
                "timepoint": timepoint,
                "tumor_label_provenance": row.get("tumor_label_provenance", "").strip(),
                **result,
                "prior_dice": prior_dice,
                "prior_reference_change_pct": prior_reference_change_pct,
                "copy_prior_qualifies": prior_qualifies,
            }
            for column in available_columns - BASE_COLUMNS - OPTIONAL_COLUMNS:
                scan[column] = row[column]
            per_scan.append(scan)
    return {"per_scan": per_scan, "manifest": str(manifest_path)}


def patient_and_trajectory_rows(per_scan: list[dict]) -> tuple[list[dict], list[dict], list[dict], dict]:
    patient_rows = aggregate_patient_rows(per_scan)
    patient_by_id = {row["patient_id"]: row for row in patient_rows}
    scans_by_patient: dict[str, list[dict]] = {}
    for row in per_scan:
        scans_by_patient.setdefault(row["patient_id"], []).append(row)
    trajectory_rows: list[dict] = []
    trajectory_patients: list[dict] = []
    for patient_id, scans in sorted(scans_by_patient.items()):
        ordered = sorted(scans, key=lambda row: _timepoint_key(row["timepoint"]))
        summary = trajectory_metrics(ordered)
        for index, scan in enumerate(ordered):
            previous = ordered[index - 1] if index > 0 else None
            trajectory_rows.append(
                {
                    "patient_id": patient_id,
                    "timepoint": scan["timepoint"],
                    "pred_volume_ml": scan["pred_volume_ml"],
                    "ref_volume_ml": scan["ref_volume_ml"],
                    "absolute_volume_error_ml": scan["absolute_volume_error_ml"],
                    "pred_change_from_first_pct": (
                        100.0
                        * (scan["pred_volume_ml"] - ordered[0]["pred_volume_ml"])
                        / ordered[0]["pred_volume_ml"]
                        if ordered[0]["pred_volume_ml"] > 0.0
                        else np.nan
                    ),
                    "ref_change_from_first_pct": (
                        100.0
                        * (scan["ref_volume_ml"] - ordered[0]["ref_volume_ml"])
                        / ordered[0]["ref_volume_ml"]
                        if ordered[0]["ref_volume_ml"] > 0.0
                        else np.nan
                    ),
                    "pred_change_from_prior_pct": (
                        100.0
                        * (scan["pred_volume_ml"] - previous["pred_volume_ml"])
                        / previous["pred_volume_ml"]
                        if previous and previous["pred_volume_ml"] > 0.0
                        else np.nan
                    ),
                    "ref_change_from_prior_pct": (
                        100.0
                        * (scan["ref_volume_ml"] - previous["ref_volume_ml"])
                        / previous["ref_volume_ml"]
                        if previous and previous["ref_volume_ml"] > 0.0
                        else np.nan
                    ),
                }
            )
        if len(ordered) >= 2:
            trajectory_patient = {
                "patient_id": patient_id,
                **summary,
                "pred_volume_change_ml": ordered[-1]["pred_volume_ml"] - ordered[0]["pred_volume_ml"],
                "ref_volume_change_ml": ordered[-1]["ref_volume_ml"] - ordered[0]["ref_volume_ml"],
            }
            trajectory_patients.append(trajectory_patient)
            patient_by_id[patient_id].update(
                {
                    "trajectory_mae_ml": trajectory_patient["trajectory_mae_ml"],
                    "volume_change_error_pct": trajectory_patient["volume_change_error_pct"],
                    "pred_volume_change_ml": trajectory_patient["pred_volume_change_ml"],
                    "ref_volume_change_ml": trajectory_patient["ref_volume_change_ml"],
                }
            )
    return patient_rows, trajectory_rows, trajectory_patients, volume_change_correlations(trajectory_patients)


def build_breakdowns(
    per_scan: list[dict],
    group_by: list[str],
    size_bins,
    n_resamples: int,
    seed: int,
) -> list[dict]:
    rows: list[dict] = []
    for scan in per_scan:
        scan["_size_bin"] = reference_size_bin(float(scan["ref_volume_ml"]), size_bins)
    group_fields = ["timepoint", "_size_bin", "tumor_label_provenance", *group_by]
    for field in group_fields:
        grouped: dict[str, list[dict]] = {}
        for scan in per_scan:
            value = str(scan.get(field, ""))
            grouped.setdefault(value, []).append(scan)
        for value, scans in sorted(grouped.items()):
            patients = aggregate_patient_rows(scans)
            indicative = len(patients) < 5
            for summary in summarize_patient_rows(
                patients, n_resamples=n_resamples, seed=seed
            ):
                rows.append(
                    {
                        "group_field": "reference_size_bin" if field == "_size_bin" else field,
                        "group_value": value,
                        "indicative_only": indicative,
                        "patient_n": len(patients),
                        **summary,
                    }
                )
    return rows


def copy_prior_summary(per_scan: list[dict]) -> dict[str, object]:
    qualifying = [row for row in per_scan if row.get("copy_prior_qualifies")]
    if not qualifying:
        return {"n": 0, "pred_vs_prior_dice": np.nan, "pred_vs_reference_dice": np.nan}
    return {
        "n": len(qualifying),
        "pred_vs_prior_dice": float(
            np.mean([row["prior_dice"] for row in qualifying if np.isfinite(row["prior_dice"])])
        ),
        "pred_vs_reference_dice": float(np.mean([row["dice"] for row in qualifying])),
    }


def write_csv(path: Path, rows: Iterable[dict], fieldnames: list[str] | None = None) -> None:
    rows = list(rows)
    if fieldnames is None:
        fieldnames = sorted({key for row in rows for key in row})
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _nan_counts(per_scan: list[dict]) -> dict[str, int]:
    return {
        metric: sum(
            1
            for row in per_scan
            if metric in row
            and isinstance(row[metric], (float, np.floating))
            and not np.isfinite(row[metric])
        )
        for metric in sorted(
            set(METRIC_NAMES)
            | {
                "predicted_tumor_fraction_outside_lung",
                "mean_disagreement_in_prediction",
                "prior_dice",
            }
        )
    }


def _safe_filename(patient_id: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", patient_id).strip("._") or "patient"


def write_trajectory_plots(trajectory_rows: list[dict], output_dir: Path) -> None:
    try:
        import matplotlib.pyplot as plt
    except ImportError as error:
        raise RuntimeError("--plot-trajectories requires matplotlib") from error
    plot_dir = output_dir / "trajectory_plots"
    plot_dir.mkdir(exist_ok=True)
    by_patient: dict[str, list[dict]] = {}
    for row in trajectory_rows:
        by_patient.setdefault(row["patient_id"], []).append(row)
    for patient_id, rows in by_patient.items():
        ordered = sorted(rows, key=lambda row: _timepoint_key(row["timepoint"]))
        positions = np.arange(len(ordered))
        labels = [str(row["timepoint"]) for row in ordered]
        figure, axis = plt.subplots()
        axis.plot(positions, [row["ref_volume_ml"] for row in ordered], marker="o", label="Reference")
        axis.plot(positions, [row["pred_volume_ml"] for row in ordered], marker="o", label="Prediction")
        axis.set_xticks(positions, labels)
        axis.set_xlabel("Timepoint")
        axis.set_ylabel("Tumor volume (ml)")
        axis.legend()
        axis.grid(alpha=0.25)
        figure.tight_layout()
        figure.savefig(plot_dir / f"{_safe_filename(patient_id)}.png", dpi=150)
        plt.close(figure)


def write_summary_markdown(
    output_dir: Path,
    summary: list[dict],
    per_scan: list[dict],
    patient_count: int,
    breakdowns: list[dict],
    trajectory_correlations: dict,
    prior_summary: dict,
) -> None:
    by_metric = {row["metric"]: row for row in summary}
    nan_counts = _nan_counts(per_scan)
    indicative = {
        (row["group_field"], row["group_value"])
        for row in breakdowns
        if row["indicative_only"]
    }
    lines = [
        "# Tumor evaluation summary",
        "",
        "> Reference-contour quality limits every metric. Propagated or registration-derived "
        "contours must not be used as the independent test reference.",
        "",
        f"- Patients: **{patient_count}**; scans: **{len(per_scan)}**; excluded rows: **0**.",
        f"- Missing/NaN metric values: `Dice {nan_counts['dice']}`, "
        f"`HD95 {nan_counts['hd95_mm']}`, `relative volume error {nan_counts['relative_volume_error_pct']}`.",
    ]
    for metric in ("dice", "surface_dice", "hd95_mm", "absolute_volume_error_ml"):
        row = by_metric[metric]
        lines.append(
            f"- {metric}: mean **{row['mean']:.4g}**, 95% CI "
            f"[{row['ci95_low']:.4g}, {row['ci95_high']:.4g}], "
            f"median {row['median']:.4g}, n={row['n']}."
        )
    lines.extend(
        [
            "",
            "## Longitudinal",
            f"- Volume-change correlation: n={trajectory_correlations['n']}, "
            f"Pearson={trajectory_correlations['pearson_r']}, "
            f"Spearman={trajectory_correlations['spearman_r']}.",
            f"- Copy-prior check: n={prior_summary['n']}, "
            f"Dice(pred, prior)={prior_summary['pred_vs_prior_dice']}, "
            f"Dice(pred, reference)={prior_summary['pred_vs_reference_dice']}.",
            "",
            f"- Indicative-only groups (<5 patients): **{len(indicative)}**.",
        ]
    )
    (output_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _timepoint_key(value: str) -> tuple[int, float | str]:
    try:
        return (0, float(value))
    except ValueError:
        return (1, str(value))


def validate_group_columns(manifest_path: Path, group_by: list[str]) -> None:
    if not group_by:
        return
    with manifest_path.open(newline="", encoding="utf-8-sig") as handle:
        columns = set(csv.DictReader(handle).fieldnames or [])
    missing = set(group_by) - columns
    if missing:
        raise ValueError(f"--group-by columns not found in manifest: {sorted(missing)}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--compare", type=Path)
    parser.add_argument("--tumor-id", type=int, default=132)
    parser.add_argument("--pred-kind", choices=("auto", "binary", "combined"), default="auto")
    parser.add_argument("--sdsc-tol-mm", type=float, default=4.38)
    parser.add_argument("--n-resamples", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--change-threshold", type=float, default=20.0)
    parser.add_argument(
        "--size-bin",
        action="append",
        default=[],
        help="Volume bin LABEL:LOWER-UPPER in ml; endpoints may be empty or inf.",
    )
    parser.add_argument("--group-by", action="append", default=[])
    parser.add_argument("--plot-trajectories", action="store_true")
    args = parser.parse_args()
    if args.n_resamples < 1:
        raise SystemExit("--n-resamples must be positive")
    validate_group_columns(args.manifest, args.group_by)
    size_bins = parse_size_bins(args.size_bin) if args.size_bin else DEFAULT_SIZE_BINS
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    evaluation = evaluate_manifest(
        args.manifest,
        args.tumor_id,
        args.pred_kind,
        args.sdsc_tol_mm,
        args.change_threshold,
    )
    per_scan = evaluation["per_scan"]
    patient_rows, trajectories, trajectory_patients, correlations = patient_and_trajectory_rows(per_scan)
    summary = summarize_patient_rows(
        patient_rows,
        n_resamples=args.n_resamples,
        seed=args.seed,
    )
    breakdowns = build_breakdowns(
        per_scan,
        args.group_by,
        size_bins,
        args.n_resamples,
        args.seed,
    )
    prior_summary = copy_prior_summary(per_scan)
    write_csv(output / "per_scan.csv", per_scan)
    write_csv(output / "per_patient.csv", patient_rows)
    write_csv(output / "summary.csv", summary)
    write_csv(output / "breakdowns.csv", breakdowns)
    write_csv(output / "trajectories.csv", trajectories)
    if args.compare is not None:
        comparison = evaluate_manifest(
            args.compare,
            args.tumor_id,
            args.pred_kind,
            args.sdsc_tol_mm,
            args.change_threshold,
        )
        comparison_patients, _, _, _ = patient_and_trajectory_rows(comparison["per_scan"])
        paired = paired_patient_differences(
            patient_rows,
            comparison_patients,
            n_resamples=args.n_resamples,
            seed=args.seed,
        )
        write_csv(output / "paired_comparison.csv", paired)
    if args.plot_trajectories:
        write_trajectory_plots(trajectories, output)
    write_summary_markdown(
        output,
        summary,
        per_scan,
        len(patient_rows),
        breakdowns,
        correlations,
        prior_summary,
    )
    report = {
        "status": "PASS",
        "patients": len(patient_rows),
        "scans": len(per_scan),
        "longitudinal_patients": len(trajectory_patients),
        "output": str(output),
    }
    (output / "run_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
