import torch

from impactseg.sampling import ForegroundUniformSampler


class _ReadOrder:
    def __init__(self) -> None:
        self.order = None

    def publish(self, order) -> None:
        self.order = order


def test_tumor_sampling_stays_inside_seventy_percent_foreground_pool() -> None:
    mapping = [(case, 0, patch) for case in range(2) for patch in range(1000)]
    foreground = list(range(len(mapping)))
    tumor = [index for index in range(1000, 1500)]
    read_order = _ReadOrder()
    sampler = ForegroundUniformSampler(
        mapping,
        foreground,
        foreground_probability=0.7,
        read_order=read_order,
        tumor_indices=tumor,
        tumor_probability=0.5,
    )
    draws = list(sampler)
    assert len(draws) == len(mapping)
    assert sampler.last_foreground_count == 1400
    tumor_foreground_fraction = sampler.last_tumor_count / sampler.last_foreground_count
    assert 0.23 < tumor_foreground_fraction < 0.27
    assert len(read_order.order) == len(mapping)


def test_p_tumor_zero_matches_general_foreground_sampling() -> None:
    mapping = [(0, 0, patch) for patch in range(100)]
    foreground = list(range(100))
    sampler = ForegroundUniformSampler(
        mapping,
        foreground,
        foreground_probability=0.7,
        read_order=_ReadOrder(),
        tumor_indices=list(range(20)),
        tumor_probability=0.0,
    )
    list(sampler)
    assert sampler.last_foreground_count == 70
    assert sampler.last_tumor_count == 0
