import torch

from impactseg.models import _ArgmaxConfidence


def _probabilities(channels: int) -> torch.Tensor:
    probabilities = torch.zeros(1, channels, 1, 1, 1)
    for label in (115, 116, 127, 128, 129):
        probabilities[:, label] = 0.9 - label / 1000.0
    probabilities[:, 1] = 0.8
    if channels == 133:
        probabilities[:, 132] = 0.95
    return probabilities


def test_unlearned_label_suppression_is_index_based_for_132_and_133_channels() -> None:
    module = _ArgmaxConfidence()
    for channels, expected_label in ((132, 1), (133, 132)):
        labels, confidence = module(_probabilities(channels)).unbind(1)
        assert labels.item() == expected_label
        assert confidence.item() > 0
