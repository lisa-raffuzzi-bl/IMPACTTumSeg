from __future__ import annotations

import json
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest

from tools.build_tumor_dataset import (
    TUMOR_LABEL,
    assert_matching_grids,
    build_dataset,
    canonicalize_triplet,
    merge_organ_tumor,
)


def _image(data: np.ndarray, affine: np.ndarray) -> nib.Nifti1Image:
    return nib.Nifti1Image(data, affine)


def test_tumor_label_overrides_organ_labels() -> None:
    organ = np.array([[[1, 13, 14], [0, 42, 49]]], dtype=np.uint8)
    tumor = np.array([[[0, 1, 0], [0, 1, 0]]], dtype=np.uint8)
    merged = merge_organ_tumor(organ, tumor)
    assert merged.tolist() == [[[1, TUMOR_LABEL, 14], [0, TUMOR_LABEL, 49]]]


def test_grid_mismatch_is_rejected() -> None:
    data = np.zeros((3, 4, 5), dtype=np.int16)
    affine = np.eye(4)
    image, organ = _image(data, affine), _image(data, affine)
    shifted = affine.copy()
    shifted[0, 3] = 1.0
    with pytest.raises(ValueError, match="affine"):
        assert_matching_grids(image, organ, _image(data, shifted))


def test_flipped_and_permuted_axes_are_canonicalized_identically() -> None:
    shape = (4, 5, 6)
    image_data = np.arange(np.prod(shape), dtype=np.int16).reshape(shape)
    organ_data = (image_data % 10).astype(np.uint8)
    tumor_data = (image_data == 17).astype(np.uint8)
    affine = np.diag([2.0, 2.5, 3.0, 1.0])
    expected_codes = ("R", "A", "S")
    permutation = np.array([[1, 1], [2, 1], [0, -1]], dtype=np.int64)
    native_affine = affine @ nib.orientations.inv_ornt_aff(permutation, shape)
    native_image_data = nib.orientations.apply_orientation(image_data, permutation)
    native_organ_data = nib.orientations.apply_orientation(organ_data, permutation)
    native_tumor_data = nib.orientations.apply_orientation(tumor_data, permutation)

    image, organ, tumor, record = canonicalize_triplet(
        _image(native_image_data, native_affine),
        _image(native_organ_data, native_affine),
        _image(native_tumor_data, native_affine),
    )
    assert nib.aff2axcodes(image.affine) == expected_codes
    assert nib.aff2axcodes(organ.affine) == expected_codes
    assert nib.aff2axcodes(tumor.affine) == expected_codes
    assert np.array_equal(np.asanyarray(image.dataobj), image_data)
    assert np.array_equal(np.asanyarray(organ.dataobj), organ_data)
    assert np.array_equal(np.asanyarray(tumor.dataobj), tumor_data)
    assert record["native_shape"] != record["canonical_shape"]
    assert record["target_orientation"] == list(expected_codes)
    restored = nib.orientations.apply_orientation(
        np.asanyarray(image.dataobj),
        np.asarray(record["ras_to_native"]),
    )
    assert np.array_equal(restored, native_image_data)


def test_builder_drops_excluded_and_missing_tumor_rows(tmp_path: Path) -> None:
    source = tmp_path / "source"
    source.mkdir()
    data = np.zeros((4, 5, 6), dtype=np.int16)
    affine = np.diag([-1.0, -1.0, 1.0, 1.0])
    organ = np.zeros(data.shape, dtype=np.uint8)
    organ[1, 2, 3] = 13
    tumor = np.zeros(data.shape, dtype=np.uint8)
    tumor[1, 2, 3] = 1
    for case in ("included", "excluded"):
        case_root = source / case
        case_root.mkdir()
        nib.save(_image(data, affine), case_root / "image.nii.gz")
        nib.save(_image(organ, affine), case_root / "organ.nii.gz")
        nib.save(_image(tumor, affine), case_root / "tumor.nii.gz")
    manifest = tmp_path / "manifest.csv"
    manifest.write_text(
        "patient_id,timepoint,image_path,organ_label_path,tumor_label_path,"
        "tumor_label_provenance,include,fold\n"
        "P001,1,source/included/image.nii.gz,source/included/organ.nii.gz,"
        "source/included/tumor.nii.gz,manual,true,1\n"
        "P002,1,source/excluded/image.nii.gz,source/excluded/organ.nii.gz,"
        "source/excluded/tumor.nii.gz,manual,false,2\n"
        "P003,1,source/included/image.nii.gz,source/included/organ.nii.gz,"
        ",manual,true,3\n",
        encoding="utf-8",
    )
    output = tmp_path / "dataset"
    report = build_dataset(manifest, output)
    assert report["included"] == 1
    assert len(report["excluded"]) == 2
    case_dir = output / "CBCT" / "P001__1"
    merged = np.asanyarray(nib.load(case_dir / "mask_fine.nii.gz").dataobj)
    assert merged.ravel().max() == TUMOR_LABEL
    assert (case_dir / "orientation.json").is_file()
    json.loads((case_dir / "orientation.json").read_text(encoding="utf-8"))
