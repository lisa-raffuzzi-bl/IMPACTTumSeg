from pathlib import Path

import SimpleITK as sitk
import numpy as np

from tools.preprocess_training_dataset import chains


def test_mask_resampling_is_explicitly_nearest() -> None:
    mask_transform = chains(Path("unused"))["mask_fine"]["mask_fine"][1]
    assert mask_transform.interpolation == "nearest"


def test_nearest_neighbor_resampling_preserves_label_ids() -> None:
    mask_transform = chains(Path("unused"))["mask_fine"]["mask_fine"][1]
    labels = np.array(
        [
            [[0, 13, 13], [0, 42, 42]],
            [[0, 115, 115], [0, 132, 132]],
        ],
        dtype=np.uint8,
    )
    source = sitk.GetImageFromArray(labels)
    source.SetSpacing((1.0, 1.0, 1.0))
    output_size = (7, 5, 5)
    interpolators = {"nearest": sitk.sitkNearestNeighbor, "linear": sitk.sitkLinear}
    interpolated = sitk.Resample(
        source,
        output_size,
        sitk.Transform(),
        interpolators[mask_transform.interpolation],
        source.GetOrigin(),
        tuple(source.GetSpacing()[axis] * (labels.shape[::-1][axis] - 1) / (output_size[axis] - 1) for axis in range(3)),
        source.GetDirection(),
        0,
        source.GetPixelID(),
    )
    assert set(np.unique(sitk.GetArrayFromImage(interpolated))) <= set(np.unique(labels))
