from __future__ import annotations

import numpy as np
import pytest

from impactseg.metrics_tumor import (
    aggregate_patient_rows,
    aggregate_values,
    mask_metrics,
    reference_size_bin,
    tumor_metrics,
    trajectory_metrics,
    volume_change_correlations,
)


def _affine(spacing=(1.0, 1.0, 1.0)) -> np.ndarray:
    return np.diag((*spacing, 1.0))


def _sphere(shape=(21, 21, 21), center=(10, 10, 10), radius=5) -> np.ndarray:
    z, y, x = np.ogrid[:shape[0], :shape[1], :shape[2]]
    return (z - center[0]) ** 2 + (y - center[1]) ** 2 + (x - center[2]) ** 2 <= radius**2


def test_known_geometry_sphere_dice_and_volume() -> None:
    ref = _sphere()
    pred = ref.copy()
    result = tumor_metrics(pred, ref, _affine((2.0, 3.0, 4.0)))
    assert result["dice"] == 1.0
    assert result["surface_dice"] == 1.0
    assert result["hd95_mm"] == 0.0
    assert result["ref_volume_ml"] == pytest.approx(ref.sum() * 0.024)
    assert result["absolute_volume_error_ml"] == 0.0
    assert result["lesion_found"] == 1.0
    pred_half = ref & np.indices(ref.shape)[2] >= ref.shape[2] // 2
    half = tumor_metrics(pred_half, ref, _affine())
    assert half["dice"] == pytest.approx(2.0 * pred_half.sum() / (ref.sum() + pred_half.sum()))


def test_anisotropic_hd95_and_volume_are_physical() -> None:
    ref = np.zeros((3, 3, 5), dtype=bool)
    pred = np.zeros_like(ref)
    ref[1, 1, 2] = True
    pred[1, 1, 4] = True
    result = tumor_metrics(pred, ref, _affine((2.0, 3.0, 4.0)))
    assert result["hd95_mm"] == pytest.approx(8.0)
    assert result["pred_volume_ml"] == pytest.approx(0.024)
    assert result["ref_volume_ml"] == pytest.approx(0.024)


def test_shifted_single_voxel_surface_dice_uses_tolerance() -> None:
    ref = np.zeros((3, 3, 5), dtype=bool)
    pred = np.zeros_like(ref)
    ref[1, 1, 1] = True
    pred[1, 1, 2] = True
    assert tumor_metrics(pred, ref, np.eye(4), 1.0)["surface_dice"] == 1.0
    assert tumor_metrics(pred, ref, np.eye(4), 0.999)["surface_dice"] == 0.0


def test_empty_case_rules() -> None:
    empty = np.zeros((5, 5, 5), dtype=bool)
    nonempty = empty.copy()
    nonempty[2, 2, 2] = True
    both_empty = tumor_metrics(empty, empty, np.eye(4))
    assert both_empty["dice"] == 1.0
    assert both_empty["hd95_mm"] == 0.0
    assert both_empty["empty_case_status"] == "both_empty"
    missed = tumor_metrics(empty, nonempty, np.eye(4))
    assert missed["dice"] == 0.0
    assert np.isnan(missed["hd95_mm"])
    assert missed["empty_case_status"] == "missed"
    false_positive = tumor_metrics(nonempty, empty, np.eye(4))
    assert false_positive["dice"] == 0.0
    assert np.isnan(false_positive["hd95_mm"])
    assert false_positive["empty_case_status"] == "false_positive"


def test_detection_counts_nonoverlapping_components() -> None:
    ref = np.zeros((8, 8, 8), dtype=bool)
    pred = np.zeros_like(ref)
    ref[1, 1, 1] = True
    pred[1, 1, 1] = True
    pred[6, 6, 6] = True
    result = tumor_metrics(pred, ref, np.eye(4))
    assert result["predicted_component_count"] == 2
    assert result["false_positive_component_count"] == 1
    assert result["lesion_found"] == 1.0


def test_patient_first_aggregation_prevents_many_scan_patient_dominance() -> None:
    rows = [{"patient_id": "A", "dice": 0.0} for _ in range(100)]
    rows.extend([{"patient_id": "B", "dice": 1.0}])
    patients = aggregate_patient_rows(rows)
    assert len(patients) == 2
    summary = np.mean([row["dice"] for row in patients])
    assert summary == 0.5


def test_bootstrap_reproducibility_with_fixed_seed() -> None:
    values = [0.1, 0.2, 0.4, 0.8]
    first = aggregate_values(values, n_resamples=100, seed=7)
    second = aggregate_values(values, n_resamples=100, seed=7)
    assert first == second


def test_trajectory_metrics_on_toy_series() -> None:
    rows = [
        {"timepoint": "1", "pred_volume_ml": 10.0, "ref_volume_ml": 8.0},
        {"timepoint": "2", "pred_volume_ml": 13.0, "ref_volume_ml": 10.0},
        {"timepoint": "3", "pred_volume_ml": 8.0, "ref_volume_ml": 6.0},
    ]
    result = trajectory_metrics(rows)
    assert result["trajectory_mae_ml"] == pytest.approx(7.0 / 3.0)
    assert result["volume_change_error_pct"] == pytest.approx(10.0 / 3.0)


def test_optional_lung_and_disagreement_metrics() -> None:
    pred = np.array([[[1, 0], [1, 0]]], dtype=bool)
    lung = np.array([[[1, 0], [0, 0]]], dtype=bool)
    disagreement = np.array([[[0.1, 0.0], [0.3, 0.0]]], dtype=np.float32)
    result = mask_metrics(pred, disagreement=disagreement, lung=lung)
    assert result["predicted_tumor_fraction_outside_lung"] == 0.5
    assert result["mean_disagreement_in_prediction"] == pytest.approx(0.2)


def test_default_size_bins_keep_ten_ml_in_middle_bin() -> None:
    assert reference_size_bin(4.999) == "<5 ml"
    assert reference_size_bin(10.0) == "5-10 ml"
    assert reference_size_bin(10.001) == ">10 ml"


def test_volume_change_correlation_requires_five_patients() -> None:
    rows = [
        {
            "pred_volume_change_ml": value,
            "ref_volume_change_ml": value * 2.0,
        }
        for value in range(4)
    ]
    result = volume_change_correlations(rows)
    assert result["n"] == 4
    assert np.isnan(result["pearson_r"])
    assert np.isnan(result["spearman_r"])
