import torch

from impactseg.losses import DiceNoBackground, SegCrossEntropy


def _inputs() -> tuple[torch.Tensor, torch.Tensor]:
    logits = torch.randn(2, 133, 3, 3, 3)
    target = torch.zeros(2, 1, 3, 3, 3, dtype=torch.long)
    target[0, 0, 1, 1, 1] = 13
    target[1, 0, 1, 1, 1] = 132
    return logits, target


def test_default_ce_matches_original_behavior() -> None:
    logits, target = _inputs()
    expected = torch.nn.functional.cross_entropy(
        logits,
        target.squeeze(1),
        weight=torch.tensor([0.2] + [1.0] * 132),
    )
    actual = SegCrossEntropy(label_smoothing=0.0)(logits, target)
    assert torch.allclose(actual, expected)


def test_tumor_ce_weight_changes_tumor_loss_only() -> None:
    logits, target = _inputs()
    default = SegCrossEntropy(label_smoothing=0.0)(logits, target)
    weighted = SegCrossEntropy(label_smoothing=0.0, tumor_weight=10.0)(logits, target)
    assert not torch.allclose(weighted, default)


def test_tumor_only_present_dice_is_ignored_when_absent() -> None:
    probabilities = torch.softmax(torch.zeros(1, 133, 3, 3, 3), dim=1)
    target = torch.zeros(1, 1, 3, 3, 3, dtype=torch.long)
    target[0, 0, 1, 1, 1] = 13
    default = DiceNoBackground(only_present=True)(probabilities, target)
    weighted = DiceNoBackground(only_present=True, tumor_weight=10.0)(probabilities, target)
    assert torch.allclose(default, weighted)
    assert weighted.item() >= 0.0


def test_absent_only_tumor_patch_has_no_only_present_dice_loss() -> None:
    probabilities = torch.softmax(torch.randn(1, 133, 2, 2, 2), dim=1)
    background = torch.zeros(1, 1, 2, 2, 2, dtype=torch.long)
    loss = DiceNoBackground(only_present=True, tumor_weight=10.0)(probabilities, background)
    assert loss.item() == 0.0


def test_tumor_dice_weight_changes_present_tumor_contribution() -> None:
    probabilities = torch.softmax(torch.randn(1, 133, 2, 2, 2), dim=1)
    target = torch.full((1, 1, 2, 2, 2), 13, dtype=torch.long)
    target[:, :, 1] = 132
    default = DiceNoBackground(only_present=True)(probabilities, target)
    weighted = DiceNoBackground(only_present=True, tumor_weight=10.0)(probabilities, target)
    assert not torch.allclose(default, weighted)
