from __future__ import annotations

from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from impactseg import konfai_train
from impactseg.checkpoint import CHECKPOINT_PREFIX, load_released_tumor_checkpoint
from impactseg.models import ImpactSegResidualEncoderUNet


def _model(num_classes: int) -> ImpactSegResidualEncoderUNet:
    return ImpactSegResidualEncoderUNet(
        dim=3,
        in_channels=1,
        num_classes=num_classes,
        norm_mode="INSTANCE_AFFINE",
    )


def _released_checkpoint(tmp_path: Path, old_model: ImpactSegResidualEncoderUNet | None = None) -> Path:
    old_model = old_model or _model(132)
    generator = torch.Generator().manual_seed(11)
    with torch.no_grad():
        for parameter in old_model.parameters():
            parameter.copy_(torch.randn(parameter.shape, generator=generator))
    tensors = {
        f"{CHECKPOINT_PREFIX}{name}": tensor.detach().cpu()
        for name, tensor in old_model.state_dict().items()
    }
    checkpoint = tmp_path / "fold1.safetensors"
    save_file(tensors, checkpoint)
    return checkpoint


def test_partial_checkpoint_preserves_released_logits_and_suppresses_tumor(tmp_path: Path) -> None:
    released = _model(132)
    checkpoint = _released_checkpoint(tmp_path, released)
    tumor = _model(133)
    report = load_released_tumor_checkpoint(tumor, checkpoint)

    released.eval()
    tumor.eval()
    torch.manual_seed(42)
    image = torch.randn(1, 1, 64, 64, 64)
    with torch.no_grad():
        released_logits = dict(released.named_forward(image))["Logits_4"]
        tumor_outputs = dict(tumor.named_forward(image))
        tumor_logits = tumor_outputs["Logits_4"]
        tumor_probability = tumor_outputs["Softmax_4"][:, 132]

    max_abs_difference = (tumor_logits[:, :132] - released_logits).abs().max().item()
    maximum_tumor_probability = tumor_probability.max().item()
    assert len(report["loaded"]) == 257
    assert len(report["expanded"]) == 6
    assert max_abs_difference == pytest.approx(0.0, abs=0.0)
    assert maximum_tumor_probability < 0.05
    print(f"max_abs_difference={max_abs_difference:.12g}")
    print(f"maximum_random_tumor_probability={maximum_tumor_probability:.12g}")


def test_partial_checkpoint_rejects_unexpected_tensor(tmp_path: Path) -> None:
    checkpoint = _released_checkpoint(tmp_path)
    from safetensors.torch import load_file

    tensors = load_file(checkpoint)
    tensors["unexpected.weight"] = torch.zeros(1)
    checkpoint.unlink()
    save_file(tensors, checkpoint)
    with pytest.raises(RuntimeError, match="Checkpoint/model mismatch"):
        load_released_tumor_checkpoint(_model(133), checkpoint)


def test_tumor_optimizer_groups_split_heads(tmp_path: Path) -> None:
    model = _model(133)
    model.trunk_lr = 1e-3
    model.head_lr = 1e-2
    model.optimizer = torch.optim.SGD(model.parameters(), lr=1e-3)
    model.schedulers = {}
    konfai_train.configure_optimizer_groups(model)
    assert len(model.optimizer.param_groups) == 2
    assert [group["lr"] for group in model.optimizer.param_groups] == [1e-3, 1e-2]
    head_ids = {
        id(parameter)
        for name, parameter in model.named_parameters()
        if name.startswith("Logits_")
    }
    assert {id(parameter) for parameter in model.optimizer.param_groups[1]["params"]} == head_ids


def test_training_load_hook_initializes_from_released_checkpoint(tmp_path: Path) -> None:
    checkpoint = _released_checkpoint(tmp_path)
    konfai_train._install_tumor_initialization()
    model = _model(133)
    model.init_checkpoint = checkpoint
    model.optimizer = torch.optim.SGD(model.parameters(), lr=1e-3)
    model.load({})
    assert model.Logits_4.bias[132].item() == -3.0
    assert model.optimizer.state == {}


def test_grouped_scheduler_preserves_lr_ratio() -> None:
    a = torch.nn.Parameter(torch.ones(1))
    b = torch.nn.Parameter(torch.ones(1))
    optimizer = torch.optim.SGD([{"params": [a], "lr": 1e-3}, {"params": [b], "lr": 1e-2}], lr=1e-3)
    from konfai.metric.schedulers import PolyLRScheduler

    scheduler = PolyLRScheduler(optimizer, initial_lr=1e-3, max_steps=10)
    model = type("GroupedModel", (), {
        "optimizer": optimizer,
        "trunk_lr": 1e-3,
        "head_lr": 1e-2,
        "schedulers": {scheduler: 0},
        "named_parameters": lambda self: iter([("Trunk.weight", a), ("Logits_4.weight", b)]),
    })()
    konfai_train.configure_optimizer_groups(model)
    scheduler.step(current_step=5)
    assert optimizer.param_groups[0]["lr"] == pytest.approx(1e-3 * 0.5**0.9)
    assert optimizer.param_groups[1]["lr"] == pytest.approx(1e-2 * 0.5**0.9)
    assert optimizer.param_groups[1]["lr"] / optimizer.param_groups[0]["lr"] == pytest.approx(10.0)
