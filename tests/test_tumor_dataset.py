from __future__ import annotations

import json
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest

from impactseg.inference import InferenceResult, InferenceSettings
from tools.build_tumor_dataset import (
    TUMOR_LABEL,
    assert_matching_grids,
    build_dataset,
    canonicalize_triplet,
    lung_qc,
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
    assert (output / "case_qc.csv").is_file()


def test_lung_qc_uses_configurable_volume_and_component_thresholds() -> None:
    organ = np.zeros((10, 10, 10), dtype=np.uint8)
    organ[1:4, 1:4, 1:4] = 13
    organ[6:9, 6:9, 6:9] = 14
    qc = lung_qc(
        organ,
        np.diag([10.0, 10.0, 10.0, 1.0]),
        min_lung_volume_ml=20.0,
        max_lung_volume_ml=100.0,
        max_lung_components=1,
    )
    assert qc["lung_volume_ml"] == pytest.approx(54.0)
    assert qc["lung_component_count"] == 2
    assert qc["qc_pass"] is False
    assert qc["qc_failures"] == "too_many_lung_components"


class _FakeOrganInferencer:
    settings = InferenceSettings(
        spacing=(1.0, 1.0, 1.0),
        patch_size=(4, 4, 4),
        overlap=0.5,
        num_classes=132,
    )

    def __init__(self) -> None:
        self.calls = 0

    def infer_image(self, image: nib.Nifti1Image, restore_native: bool = True) -> InferenceResult:
        self.calls += 1
        labels = np.zeros(image.shape, dtype=np.uint8)
        labels[1:3, 1:3, 1:3] = 13
        labels[5:7, 5:7, 5:7] = 17
        return InferenceResult(nib.Nifti1Image(labels, image.affine))


def test_auto_organ_source_uses_and_reuses_local_cache(tmp_path: Path) -> None:
    source = tmp_path / "source"
    source.mkdir()
    data = np.zeros((8, 8, 8), dtype=np.int16)
    data[1:3, 1:3, 1:3] = 100
    affine = np.eye(4)
    tumor = np.zeros(data.shape, dtype=np.uint8)
    tumor[2, 2, 2] = 1
    nib.save(_image(data, affine), source / "image.nii.gz")
    nib.save(_image(tumor, affine), source / "tumor.nii.gz")
    manifest = tmp_path / "manifest.csv"
    manifest.write_text(
        "patient_id,timepoint,image_path,organ_label_path,tumor_label_path,"
        "tumor_label_provenance,include,fold\n"
        "P001,1,source/image.nii.gz,,source/tumor.nii.gz,manual,true,1\n"
        "P002,1,source/image.nii.gz,,source/tumor.nii.gz,manual,true,2\n",
        encoding="utf-8",
    )
    inferencer = _FakeOrganInferencer()
    output = tmp_path / "dataset"
    report = build_dataset(
        manifest,
        output,
        organ_source="auto",
        organ_inferencer=inferencer,
        checkpoint_hash_override="synthetic-checkpoint",
        inference_settings=inferencer.settings,
        min_lung_volume_ml=0.0,
        max_lung_volume_ml=10000.0,
    )
    assert report["included"] == 2
    assert inferencer.calls == 1
    assert len(list((output / ".organ_cache").glob("*/organ_labels.nii.gz"))) == 1
