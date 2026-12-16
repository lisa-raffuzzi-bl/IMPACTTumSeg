from __future__ import annotations

from pathlib import Path

import nibabel as nib
import numpy as np
import torch

from impactseg.inference import (
    InferenceSettings,
    ImpactSegInferencer,
    _prepare_image,
    combine_fold_predictions,
    most_confident_fusion,
    save_inference_result,
)


def test_most_confident_suppresses_unlearned_ids() -> None:
    def predictor(patch: torch.Tensor) -> torch.Tensor:
        probabilities = torch.zeros(1, 133, *patch.shape[2:])
        probabilities[:, 0] = 0.1
        probabilities[:, 115] = 0.99
        probabilities[:, 132] = (patch[0, 0] > 0).float() * 0.9
        probabilities[:, 1] = (patch[0, 0] <= 0).float() * 0.8
        return probabilities

    settings = InferenceSettings(patch_size=(4, 4, 4), overlap=0.5, num_classes=133)
    image = torch.ones(1, 4, 4, 4)
    labels, tumor = most_confident_fusion(image, predictor, settings)
    assert np.all(labels == 132)
    assert np.allclose(tumor, 0.9)


def test_synthetic_tumor_sphere_inference_restores_native_grid() -> None:
    shape = (8, 9, 10)
    native_orientation = np.array([[1, 1], [2, 1], [0, -1]], dtype=np.int64)
    canonical_values = np.zeros(shape, dtype=np.float32)
    z, y, x = np.ogrid[:shape[0], :shape[1], :shape[2]]
    sphere = (z - 4) ** 2 + (y - 4) ** 2 + (x - 5) ** 2 <= 4
    canonical_values[sphere] = 20.0
    native_values = nib.orientations.apply_orientation(canonical_values, native_orientation)
    native_affine = np.diag([1.0, 1.0, 1.0, 1.0]) @ nib.orientations.inv_ornt_aff(
        native_orientation, shape
    )
    image = nib.Nifti1Image(native_values, native_affine)
    settings = InferenceSettings(
        spacing=(1.0, 1.0, 1.0),
        patch_size=(4, 4, 4),
        overlap=0.5,
        num_classes=133,
    )
    prepared = _prepare_image(image, settings)

    def predictor(patch: torch.Tensor) -> torch.Tensor:
        probabilities = torch.zeros(1, 133, *patch.shape[2:])
        positive = patch[0, 0] > 0.5
        probabilities[:, 0] = 0.1
        probabilities[:, 1] = (~positive).float() * 0.9
        probabilities[:, 132] = positive.float() * 0.9
        return probabilities

    labels, tumor = most_confident_fusion(prepared.tensor, predictor, settings)
    result = ImpactSegInferencer._restore(
        prepared, labels, tumor, np.zeros_like(tumor), restore_native=True
    )
    assert result.segmentation.shape == image.shape
    assert np.allclose(result.segmentation.affine, image.affine)
    assert result.tumor_probability.shape == image.shape
    assert np.allclose(result.tumor_probability.affine, image.affine)
    assert np.asarray(result.segmentation.dataobj)[native_values > 0].max() == 132


def test_multifold_tumor_mean_and_disagreement() -> None:
    labels, tumor, disagreement = combine_fold_predictions(
        [
            np.array([[1, 2]], dtype=np.uint8),
            np.array([[1, 3]], dtype=np.uint8),
            np.array([[1, 3]], dtype=np.uint8),
        ],
        [np.array([[0.1, 0.2]]), np.array([[0.3, 0.4]]), np.array([[0.5, 0.6]])],
    )
    assert labels.tolist() == [[1, 3]]
    assert np.allclose(tumor, [[0.3, 0.4]])
    assert np.allclose(disagreement, np.std([[[0.1, 0.2]], [[0.3, 0.4]], [[0.5, 0.6]]], axis=0))


def test_single_fold_output_always_writes_organ_labels(tmp_path) -> None:
    segmentation = nib.Nifti1Image(np.ones((2, 3, 4), dtype=np.uint8), np.eye(4))
    paths = save_inference_result(
        type("Result", (), {
            "segmentation": segmentation,
            "tumor_probability": None,
            "fold_disagreement": None,
        })(),
        tmp_path,
    )
    assert "organ_labels" in paths
    assert Path(paths["organ_labels"]).is_file()
