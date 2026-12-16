"""Local IMPACT-Seg inference matching the released fine-3D app."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import itertools
import json
from pathlib import Path
from typing import Callable

import nibabel as nib
from nibabel import processing
import numpy as np
import torch
from safetensors import safe_open
from scipy.stats import mode

from .checkpoint import CHECKPOINT_PREFIX, OLD_NUM_CLASSES, load_released_tumor_checkpoint
from .labels import NOT_PREDICTED_FINE_IDS
from .models import ImpactSegResidualEncoderUNet

DEFAULT_SPACING = (1.5, 1.5, 2.0)
DEFAULT_PATCH_SIZE = (128, 128, 128)
DEFAULT_OVERLAP = 0.5


@dataclass(frozen=True)
class InferenceSettings:
    spacing: tuple[float, float, float] = DEFAULT_SPACING
    patch_size: tuple[int, int, int] = DEFAULT_PATCH_SIZE
    overlap: float = DEFAULT_OVERLAP
    num_classes: int = 132

    def __post_init__(self) -> None:
        if self.num_classes not in (132, 133):
            raise ValueError("num_classes must be 132 or 133")
        if len(self.spacing) != 3 or any(value <= 0 for value in self.spacing):
            raise ValueError("spacing must contain three positive values")
        if len(self.patch_size) != 3 or any(value < 1 for value in self.patch_size):
            raise ValueError("patch_size must contain three positive values")
        if not 0.0 <= self.overlap < 1.0:
            raise ValueError("overlap must be in [0, 1)")

    def cache_key(self) -> str:
        return hashlib.sha256(
            json.dumps(
                {
                    "schema": "impactseg-inference-settings/v1",
                    "spacing": self.spacing,
                    "patch_size": self.patch_size,
                    "overlap": self.overlap,
                    "num_classes": self.num_classes,
                    "suppressed_labels": list(NOT_PREDICTED_FINE_IDS),
                },
                sort_keys=True,
            ).encode()
        ).hexdigest()


@dataclass
class InferenceResult:
    segmentation: nib.Nifti1Image
    tumor_probability: nib.Nifti1Image | None = None
    fold_disagreement: nib.Nifti1Image | None = None


@dataclass
class _PreparedImage:
    canonical: nib.Nifti1Image
    resampled: nib.Nifti1Image
    tensor: torch.Tensor
    native_affine: np.ndarray
    native_shape: tuple[int, ...]
    ras_to_native: np.ndarray


def _normalize_state_keys(raw_keys: list[str]) -> tuple[dict[str, str], bool]:
    prefixed = [key.startswith(CHECKPOINT_PREFIX) for key in raw_keys]
    if any(prefixed) and not all(prefixed):
        raise RuntimeError("Checkpoint mixes prefixed and unprefixed model keys")
    strip_prefix = all(prefixed)
    return {
        key.removeprefix(CHECKPOINT_PREFIX) if strip_prefix else key: key
        for key in raw_keys
    }, strip_prefix


def load_inference_checkpoint(model: torch.nn.Module, checkpoint_path: str | Path) -> dict[str, object]:
    """Load a released 132-class or fine-tuned 133-class Safetensors checkpoint."""

    checkpoint = Path(checkpoint_path)
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")
    if checkpoint.suffix != ".safetensors":
        raise ValueError(f"Expected a .safetensors checkpoint, got: {checkpoint}")
    with safe_open(str(checkpoint), framework="pt", device="cpu") as source:
        key_map, strip_prefix = _normalize_state_keys(list(source.keys()))
        source_heads = [key_map[name] for name in ("Logits_4.weight", "Logits_4.bias") if name in key_map]
        if not source_heads:
            raise RuntimeError("Checkpoint has no Logits_4 output head")
        source_channels = source.get_slice(source_heads[0]).get_shape()[0]
        if len(model.state_dict()["Logits_4.weight"]) == 133 and source_channels == OLD_NUM_CLASSES:
            if not strip_prefix:
                raise RuntimeError("Released 132-class checkpoint must use the known IMPACT-Seg prefix")
            return load_released_tumor_checkpoint(model, checkpoint)
        state = {name: source.get_tensor(raw) for name, raw in key_map.items()}
    incompatible = model.load_state_dict(state, strict=True)
    return {
        "checkpoint": str(checkpoint),
        "loaded": sorted(state),
        "expanded": [],
        "missing": incompatible.missing_keys,
        "unexpected": incompatible.unexpected_keys,
    }


def _prepare_image(image: nib.spatialimages.SpatialImage, settings: InferenceSettings) -> _PreparedImage:
    canonical = nib.as_closest_canonical(image)
    canonical_values = np.asanyarray(canonical.dataobj).astype(np.float32)
    mean = float(canonical_values.mean())
    standard_deviation = float(canonical_values.std())
    if standard_deviation == 0.0:
        raise ValueError("Cannot z-score an input volume with zero standard deviation")
    standardized = (canonical_values - mean) / standard_deviation
    standardized_image = nib.Nifti1Image(standardized, canonical.affine)
    resampled = processing.resample_to_output(
        standardized_image,
        voxel_sizes=settings.spacing,
        order=1,
        mode="constant",
        cval=-2.0,
    )
    resampled_values = np.asanyarray(resampled.dataobj).astype(np.float32)
    orientation = nib.orientations.io_orientation(image.affine)
    ras_orientation = nib.orientations.axcodes2ornt(("R", "A", "S"))
    return _PreparedImage(
        canonical=canonical,
        resampled=resampled,
        tensor=torch.from_numpy(resampled_values).unsqueeze(0),
        native_affine=np.asarray(image.affine),
        native_shape=tuple(image.shape),
        ras_to_native=nib.orientations.ornt_transform(ras_orientation, orientation),
    )


def _patch_starts(length: int, patch: int, overlap: float) -> list[int]:
    if length <= patch:
        return [0]
    step = max(1, int(round(patch * (1.0 - overlap))))
    starts = list(range(0, length - patch + 1, step))
    if starts[-1] != length - patch:
        starts.append(length - patch)
    return starts


PatchPredictor = Callable[[torch.Tensor], torch.Tensor]


def combine_fold_predictions(
    fold_labels: list[np.ndarray],
    fold_tumor: list[np.ndarray],
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
    """Vote fold labels and average tumor probabilities for ensemble outputs."""

    if not fold_labels:
        raise ValueError("At least one fold prediction is required")
    labels = (
        fold_labels[0]
        if len(fold_labels) == 1
        else mode(np.stack(fold_labels), axis=0, keepdims=False).mode.astype(np.uint8)
    )
    tumor_probability = np.mean(fold_tumor, axis=0) if fold_tumor else None
    disagreement = (
        np.std(fold_tumor, axis=0)
        if len(fold_tumor) > 1
        else np.zeros_like(tumor_probability)
        if tumor_probability is not None
        else None
    )
    return labels, tumor_probability, disagreement


def most_confident_fusion(
    image: torch.Tensor,
    predictor: PatchPredictor,
    settings: InferenceSettings,
    device: torch.device | str = "cpu",
) -> tuple[np.ndarray, np.ndarray | None]:
    """Fuse overlapping softmax patches by maximum patch confidence."""

    if image.ndim != 4 or image.shape[0] != 1:
        raise ValueError("Expected image shaped [1, X, Y, Z]")
    patch_size = np.asarray(settings.patch_size, dtype=np.int64)
    spatial_shape = np.asarray(image.shape[1:], dtype=np.int64)
    padded_shape = np.maximum(spatial_shape, patch_size)
    padding = padded_shape - spatial_shape
    padded = torch.nn.functional.pad(
        image,
        (0, int(padding[2]), 0, int(padding[1]), 0, int(padding[0])),
        value=-2.0,
    ).to(device)
    held_labels = torch.full(padded_shape.tolist(), -1, dtype=torch.int16, device="cpu")
    held_confidence = torch.full(padded_shape.tolist(), -np.inf, dtype=torch.float32, device="cpu")
    held_tumor = torch.zeros(padded_shape.tolist(), dtype=torch.float32, device="cpu") if settings.num_classes == 133 else None
    starts = [_patch_starts(int(size), int(patch), settings.overlap) for size, patch in zip(padded_shape, patch_size)]
    with torch.no_grad():
        for x, y, z in itertools.product(*starts):
            patch = padded[:, x:x + patch_size[0], y:y + patch_size[1], z:z + patch_size[2]].unsqueeze(0)
            probabilities = predictor(patch)
            if tuple(probabilities.shape[1:]) != (settings.num_classes, *settings.patch_size):
                raise ValueError(
                    f"Predictor returned {tuple(probabilities.shape)}, expected "
                    f"[B,{settings.num_classes},{patch_size.tolist()}]"
                )
            probabilities = probabilities[0].float().cpu()
            probabilities[list(NOT_PREDICTED_FINE_IDS)] = 0.0
            confidence, labels = probabilities.max(dim=0)
            region = np.s_[
                x:x + patch_size[0],
                y:y + patch_size[1],
                z:z + patch_size[2],
            ]
            replace = confidence >= held_confidence[region]
            held_confidence[region] = torch.where(replace, confidence, held_confidence[region])
            held_labels[region] = torch.where(replace, labels.to(torch.int16), held_labels[region])
            if held_tumor is not None:
                held_tumor[region] = torch.where(replace, probabilities[132], held_tumor[region])
    crop = tuple(slice(0, int(size)) for size in spatial_shape)
    labels = held_labels[crop].numpy().astype(np.uint8)
    tumor = held_tumor[crop].numpy() if held_tumor is not None else None
    return labels, tumor


class ImpactSegInferencer:
    """One or more local IMPACT-Seg fold checkpoints."""

    def __init__(
        self,
        checkpoint_paths: list[str | Path],
        num_classes: int,
        device: torch.device | str = "cpu",
        settings: InferenceSettings | None = None,
    ) -> None:
        if not checkpoint_paths:
            raise ValueError("At least one checkpoint path is required")
        self.settings = settings or InferenceSettings(num_classes=num_classes)
        if self.settings.num_classes != num_classes:
            raise ValueError("num_classes disagrees with inference settings")
        self.checkpoints = [Path(path) for path in checkpoint_paths]
        self.device = torch.device(device)
        self.models: list[ImpactSegResidualEncoderUNet] = []
        for checkpoint in self.checkpoints:
            model = ImpactSegResidualEncoderUNet(
                dim=3,
                in_channels=1,
                num_classes=num_classes,
                norm_mode="INSTANCE_AFFINE",
            )
            load_inference_checkpoint(model, checkpoint)
            torch.nn.Module.to(model, self.device)
            model.eval()
            self.models.append(model)

    def _predict_patch(self, model: ImpactSegResidualEncoderUNet) -> PatchPredictor:
        def predict(patch: torch.Tensor) -> torch.Tensor:
            return dict(model.named_forward(patch.to(self.device)))["Softmax_4"]

        return predict

    def infer_prepared(
        self,
        prepared: _PreparedImage,
        restore_native: bool = True,
    ) -> InferenceResult:
        fold_labels: list[np.ndarray] = []
        fold_tumor: list[np.ndarray] = []
        for model in self.models:
            labels, tumor = most_confident_fusion(
                prepared.tensor,
                self._predict_patch(model),
                self.settings,
                self.device,
            )
            fold_labels.append(labels)
            if tumor is not None:
                fold_tumor.append(tumor)

        labels, tumor_probability, disagreement = combine_fold_predictions(fold_labels, fold_tumor)
        return self._restore(
            prepared,
            labels,
            tumor_probability,
            disagreement,
            restore_native=restore_native,
        )

    def infer_image(
        self,
        image: nib.spatialimages.SpatialImage,
        restore_native: bool = True,
    ) -> InferenceResult:
        return self.infer_prepared(_prepare_image(image, self.settings), restore_native=restore_native)

    def infer_path(self, input_path: str | Path, restore_native: bool = True) -> InferenceResult:
        return self.infer_image(nib.load(str(input_path)), restore_native=restore_native)

    @staticmethod
    def _resample_to_canonical(
        values: np.ndarray,
        prepared: _PreparedImage,
        order: int,
    ) -> np.ndarray:
        source = nib.Nifti1Image(values, prepared.resampled.affine)
        restored = processing.resample_from_to(source, prepared.canonical, order=order, mode="constant", cval=0.0)
        return np.asanyarray(restored.dataobj)

    @classmethod
    def _restore(
        cls,
        prepared: _PreparedImage,
        labels: np.ndarray,
        tumor_probability: np.ndarray | None,
        disagreement: np.ndarray | None,
        restore_native: bool,
    ) -> InferenceResult:
        label_values = cls._resample_to_canonical(labels, prepared, order=0).astype(np.uint8)
        label_affine = prepared.canonical.affine
        probability_values = (
            cls._resample_to_canonical(tumor_probability, prepared, order=1).astype(np.float32)
            if tumor_probability is not None else None
        )
        disagreement_values = (
            cls._resample_to_canonical(disagreement, prepared, order=1).astype(np.float32)
            if disagreement is not None else None
        )
        if restore_native:
            label_values = nib.orientations.apply_orientation(label_values, prepared.ras_to_native)
            label_affine = prepared.native_affine
            if probability_values is not None:
                probability_values = nib.orientations.apply_orientation(probability_values, prepared.ras_to_native)
            if disagreement_values is not None:
                disagreement_values = nib.orientations.apply_orientation(disagreement_values, prepared.ras_to_native)
            if tuple(label_values.shape) != prepared.native_shape:
                raise RuntimeError(
                    f"Native restoration shape mismatch: got {label_values.shape}, expected {prepared.native_shape}"
                )
        segmentation = nib.Nifti1Image(label_values, label_affine)
        probability = (
            nib.Nifti1Image(probability_values, label_affine)
            if probability_values is not None else None
        )
        disagreement_image = (
            nib.Nifti1Image(disagreement_values, label_affine)
            if disagreement_values is not None else None
        )
        return InferenceResult(segmentation, probability, disagreement_image)


def save_inference_result(result: InferenceResult, output_dir: str | Path) -> dict[str, str]:
    """Write segmentation and optional tumor uncertainty maps."""

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    combined = np.asanyarray(result.segmentation.dataobj)
    paths = {"segmentation": str(output / "combined_labels.nii.gz")}
    nib.save(result.segmentation, paths["segmentation"])
    organ = np.where(combined == 132, 0, combined).astype(np.uint8)
    paths["organ_labels"] = str(output / "organ_labels.nii.gz")
    nib.save(nib.Nifti1Image(organ, result.segmentation.affine), paths["organ_labels"])
    if result.tumor_probability is not None:
        paths["tumor_probability"] = str(output / "tumor_probability.nii.gz")
        nib.save(result.tumor_probability, paths["tumor_probability"])
        binary = (np.asanyarray(result.tumor_probability.dataobj) >= 0.5).astype(np.uint8)
        paths["tumor_mask"] = str(output / "tumor_mask.nii.gz")
        nib.save(nib.Nifti1Image(binary, result.segmentation.affine), paths["tumor_mask"])
    if result.fold_disagreement is not None:
        paths["fold_disagreement"] = str(output / "fold_disagreement.nii.gz")
        nib.save(result.fold_disagreement, paths["fold_disagreement"])
    return paths
