"""Pure physical-unit metrics for CBCT lung-tumor evaluation."""

from __future__ import annotations

from collections.abc import Sequence
import math

import numpy as np
from scipy import ndimage


DEFAULT_SIZE_BINS = ((None, 5.0, "<5 ml"), (5.0, 10.0, "5-10 ml"), (10.0, None, ">10 ml"))
METRIC_NAMES = (
    "dice",
    "surface_dice",
    "hd95_mm",
    "absolute_volume_error_ml",
    "relative_volume_error_pct",
    "pred_volume_ml",
    "ref_volume_ml",
    "lesion_found",
    "predicted_component_count",
    "false_positive_component_count",
    "predicted_tumor_fraction_outside_lung",
    "mean_disagreement_in_prediction",
)


def voxel_volume_ml(affine: np.ndarray) -> float:
    affine = np.asarray(affine, dtype=np.float64)
    if affine.shape != (4, 4):
        raise ValueError(f"Expected a 4x4 affine, got {affine.shape}")
    volume = abs(float(np.linalg.det(affine[:3, :3]))) / 1000.0
    if volume <= 0.0 or not np.isfinite(volume):
        raise ValueError(f"Affine has invalid voxel volume {volume}")
    return volume


def voxel_spacing_mm(affine: np.ndarray) -> tuple[float, float, float]:
    affine = np.asarray(affine, dtype=np.float64)
    if affine.shape != (4, 4):
        raise ValueError(f"Expected a 4x4 affine, got {affine.shape}")
    spacing = tuple(float(np.linalg.norm(affine[:3, axis])) for axis in range(3))
    if any(value <= 0.0 or not np.isfinite(value) for value in spacing):
        raise ValueError(f"Affine has invalid voxel spacing {spacing}")
    return spacing


def assert_same_grid(reference, comparison, reference_name: str = "reference", comparison_name: str = "prediction") -> None:
    if tuple(reference.shape) != tuple(comparison.shape):
        raise ValueError(
            f"{comparison_name} shape mismatch: {reference_name}={reference.shape}, "
            f"{comparison_name}={comparison.shape}"
        )
    if not np.allclose(reference.affine, comparison.affine, rtol=0.0, atol=1e-5):
        raise ValueError(f"{comparison_name} affine does not match {reference_name} affine")


def _surface(mask: np.ndarray, connectivity: int = 1) -> np.ndarray:
    structure = ndimage.generate_binary_structure(mask.ndim, connectivity)
    return mask & ~ndimage.binary_erosion(mask, structure=structure, border_value=0)


def _surface_distances(
    pred: np.ndarray,
    ref: np.ndarray,
    spacing: tuple[float, float, float],
) -> tuple[np.ndarray, np.ndarray]:
    pred_surface = _surface(pred)
    ref_surface = _surface(ref)
    if not pred_surface.any() or not ref_surface.any():
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)
    pred_to_ref = ndimage.distance_transform_edt(~ref_surface, sampling=spacing)[pred_surface]
    ref_to_pred = ndimage.distance_transform_edt(~pred_surface, sampling=spacing)[ref_surface]
    return pred_to_ref, ref_to_pred


def detection_metrics(pred: np.ndarray, ref: np.ndarray) -> dict[str, float]:
    pred = np.asarray(pred, dtype=bool)
    ref = np.asarray(ref, dtype=bool)
    structure = np.ones((3,) * pred.ndim, dtype=bool)
    predicted_labels, component_count = ndimage.label(pred, structure=structure)
    false_positive_count = 0
    if component_count:
        for label in range(1, component_count + 1):
            if not np.any((predicted_labels == label) & ref):
                false_positive_count += 1
    return {
        "lesion_found": float(bool(np.any(pred & ref))),
        "predicted_component_count": int(component_count),
        "false_positive_component_count": int(false_positive_count),
        "detection_status": (
            "true_positive"
            if ref.any() and np.any(pred & ref)
            else "missed"
            if ref.any()
            else "false_positive"
            if pred.any()
            else "true_negative"
        ),
    }


def tumor_metrics(
    pred: np.ndarray,
    ref: np.ndarray,
    affine: np.ndarray,
    sdsc_tolerance_mm: float = 4.38,
) -> dict[str, float | int | str]:
    """Compute overlap, distance, volume, and connected-component metrics."""

    pred = np.asarray(pred, dtype=bool)
    ref = np.asarray(ref, dtype=bool)
    if pred.shape != ref.shape:
        raise ValueError(f"Prediction shape {pred.shape} does not match reference shape {ref.shape}")
    if sdsc_tolerance_mm < 0.0:
        raise ValueError("sdsc_tolerance_mm must be non-negative")
    voxel_ml = voxel_volume_ml(affine)
    spacing = voxel_spacing_mm(affine)
    pred_count = int(pred.sum())
    ref_count = int(ref.sum())
    intersection = int(np.count_nonzero(pred & ref))
    dice = 1.0 if pred_count == ref_count == 0 else 2.0 * intersection / (pred_count + ref_count)
    pred_volume = pred_count * voxel_ml
    ref_volume = ref_count * voxel_ml
    absolute_error = abs(pred_volume - ref_volume)
    relative_error = 100.0 * absolute_error / ref_volume if ref_count else np.nan

    if pred_count == ref_count == 0:
        hd95 = 0.0
        surface_dice = 1.0
    elif pred_count == 0 or ref_count == 0:
        hd95 = np.nan
        surface_dice = 0.0
    else:
        pred_distances, ref_distances = _surface_distances(pred, ref, spacing)
        distances = np.concatenate((pred_distances, ref_distances))
        hd95 = float(np.percentile(distances, 95))
        surface_dice = float(
            (
                np.count_nonzero(pred_distances <= sdsc_tolerance_mm)
                / pred_distances.size
                + np.count_nonzero(ref_distances <= sdsc_tolerance_mm)
                / ref_distances.size
            )
            / 2.0
        )

    result: dict[str, float | int | str] = {
        "dice": dice,
        "surface_dice": surface_dice,
        "hd95_mm": hd95,
        "pred_volume_ml": pred_volume,
        "ref_volume_ml": ref_volume,
        "absolute_volume_error_ml": absolute_error,
        "relative_volume_error_pct": relative_error,
        **detection_metrics(pred, ref),
    }
    if ref_count == 0 and pred_count > 0:
        result["empty_case_status"] = "false_positive"
    elif ref_count > 0 and pred_count == 0:
        result["empty_case_status"] = "missed"
    elif ref_count == pred_count == 0:
        result["empty_case_status"] = "both_empty"
    else:
        result["empty_case_status"] = ""
    return result


def mask_metrics(
    pred: np.ndarray,
    probability: np.ndarray | None = None,
    disagreement: np.ndarray | None = None,
    lung: np.ndarray | None = None,
) -> dict[str, float]:
    pred = np.asarray(pred, dtype=bool)
    result: dict[str, float] = {}
    if lung is not None:
        if np.asarray(lung).shape != pred.shape:
            raise ValueError("Lung mask shape does not match prediction")
        result["predicted_tumor_fraction_outside_lung"] = (
            float(np.count_nonzero(pred & ~np.asarray(lung, dtype=bool)) / pred.sum())
            if pred.any()
            else np.nan
        )
    if disagreement is not None:
        if np.asarray(disagreement).shape != pred.shape:
            raise ValueError("Disagreement map shape does not match prediction")
        result["mean_disagreement_in_prediction"] = (
            float(np.mean(np.asarray(disagreement)[pred])) if pred.any() else np.nan
        )
    if probability is not None and np.asarray(probability).shape != pred.shape:
        raise ValueError("Probability map shape does not match prediction")
    return result


def aggregate_values(values: Sequence[float], n_resamples: int = 10000, seed: int = 42) -> dict[str, float | int]:
    finite = np.asarray([float(value) for value in values], dtype=np.float64)
    finite = finite[np.isfinite(finite)]
    if len(finite) == 0:
        return {
            "mean": np.nan,
            "ci95_low": np.nan,
            "ci95_high": np.nan,
            "median": np.nan,
            "iqr_low": np.nan,
            "iqr_high": np.nan,
            "n": 0,
        }
    rng = np.random.default_rng(seed)
    bootstrap = np.mean(
        rng.choice(finite, size=(n_resamples, len(finite)), replace=True),
        axis=1,
    )
    q25, median, q75 = np.percentile(finite, [25, 50, 75])
    low, high = np.percentile(bootstrap, [2.5, 97.5])
    return {
        "mean": float(np.mean(finite)),
        "ci95_low": float(low),
        "ci95_high": float(high),
        "median": float(median),
        "iqr_low": float(q25),
        "iqr_high": float(q75),
        "n": int(len(finite)),
    }


def aggregate_patient_rows(
    rows: Sequence[dict],
    metric_names: Sequence[str] = METRIC_NAMES,
) -> list[dict]:
    patient_rows: dict[str, list[dict]] = {}
    for row in rows:
        patient_rows.setdefault(str(row["patient_id"]), []).append(row)
    aggregated: list[dict] = []
    for patient_id, scans in sorted(patient_rows.items()):
        patient = {"patient_id": patient_id, "timepoint_count": len(scans)}
        for metric in metric_names:
            values = np.asarray([row.get(metric, np.nan) for row in scans], dtype=np.float64)
            finite = values[np.isfinite(values)]
            patient[metric] = float(np.mean(finite)) if finite.size else np.nan
        aggregated.append(patient)
    return aggregated


def summarize_patient_rows(
    patient_rows: Sequence[dict],
    metric_names: Sequence[str] = METRIC_NAMES,
    n_resamples: int = 10000,
    seed: int = 42,
) -> list[dict]:
    summary: list[dict] = []
    for metric in metric_names:
        item = aggregate_values(
            [row.get(metric, np.nan) for row in patient_rows],
            n_resamples=n_resamples,
            seed=seed,
        )
        summary.append({"metric": metric, **item})
    return summary


def paired_patient_differences(
    primary: Sequence[dict],
    comparison: Sequence[dict],
    metric_names: Sequence[str] = ("dice", "absolute_volume_error_ml"),
    n_resamples: int = 10000,
    seed: int = 42,
) -> list[dict]:
    primary_by_patient = {row["patient_id"]: row for row in primary}
    comparison_by_patient = {row["patient_id"]: row for row in comparison}
    shared = sorted(set(primary_by_patient) & set(comparison_by_patient))
    rows: list[dict] = []
    for metric in metric_names:
        differences = [
            float(comparison_by_patient[patient].get(metric, np.nan))
            - float(primary_by_patient[patient].get(metric, np.nan))
            for patient in shared
        ]
        rows.append(
            {
                "metric": metric,
                **aggregate_values(differences, n_resamples=n_resamples, seed=seed),
                "direction": "comparison_minus_primary",
            }
        )
    return rows


def trajectory_metrics(scans: Sequence[dict]) -> dict[str, float | int]:
    ordered = sorted(scans, key=lambda row: _timepoint_sort_key(row["timepoint"]))
    if len(ordered) < 2:
        return {
            "trajectory_mae_ml": np.nan,
            "volume_change_error_pct": np.nan,
            "timepoint_count": len(ordered),
        }
    predicted = np.asarray([row["pred_volume_ml"] for row in ordered], dtype=np.float64)
    reference = np.asarray([row["ref_volume_ml"] for row in ordered], dtype=np.float64)
    mae = float(np.mean(np.abs(predicted - reference)))
    if reference[0] > 0.0:
        predicted_change = 100.0 * (predicted - predicted[0]) / predicted[0] if predicted[0] > 0.0 else np.nan
        reference_change = 100.0 * (reference - reference[0]) / reference[0]
        change_error = float(np.nanmean(np.abs(predicted_change - reference_change)))
    else:
        change_error = np.nan
    return {
        "trajectory_mae_ml": mae,
        "volume_change_error_pct": change_error,
        "timepoint_count": len(ordered),
    }


def volume_change_correlations(patient_rows: Sequence[dict]) -> dict[str, float | int]:
    paired = [
        (
            float(row["pred_volume_change_ml"]),
            float(row["ref_volume_change_ml"]),
        )
        for row in patient_rows
        if np.isfinite(row.get("pred_volume_change_ml", np.nan))
        and np.isfinite(row.get("ref_volume_change_ml", np.nan))
    ]
    if len(paired) < 5:
        return {"n": len(paired), "pearson_r": np.nan, "spearman_r": np.nan}
    predicted, reference = np.asarray(paired).T
    if np.std(predicted) == 0.0 or np.std(reference) == 0.0:
        return {"n": len(paired), "pearson_r": np.nan, "spearman_r": np.nan}
    from scipy.stats import pearsonr, spearmanr

    return {
        "n": len(paired),
        "pearson_r": float(pearsonr(predicted, reference).statistic),
        "spearman_r": float(spearmanr(predicted, reference).statistic),
    }


def reference_size_bin(volume_ml: float, bins=DEFAULT_SIZE_BINS) -> str:
    if bins == DEFAULT_SIZE_BINS:
        if volume_ml < 5.0:
            return "<5 ml"
        if volume_ml <= 10.0:
            return "5-10 ml"
        return ">10 ml"
    for lower, upper, label in bins:
        if (lower is None or volume_ml >= lower) and (upper is None or volume_ml < upper):
            return label
    raise ValueError(f"No size bin for volume {volume_ml}")


def parse_size_bins(values: Sequence[str]) -> tuple[tuple[float | None, float | None, str], ...]:
    parsed: list[tuple[float | None, float | None, str]] = []
    for value in values:
        label, separator, bounds = value.partition(":")
        lower_text, delim, upper_text = bounds.partition("-")
        if not separator or not delim:
            raise ValueError("Size bins use LABEL:LOWER-UPPER, with 'inf' for an open endpoint")
        lower = None if lower_text in ("", "inf", "-inf") else float(lower_text)
        upper = None if upper_text in ("", "inf") else float(upper_text)
        parsed.append((lower, upper, label))
    return tuple(parsed)


def _timepoint_sort_key(value) -> tuple[int, float | str]:
    text = str(value)
    try:
        return (0, float(text))
    except ValueError:
        return (1, text)
