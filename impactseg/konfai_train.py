"""KonfAI TRAIN entrypoint with the IMPACTSeg Dataset override installed."""

from __future__ import annotations

import itertools
import math
import os
import runpy
from types import MethodType

from impactseg.sampling import ForegroundSamplingDataTrain
from impactseg.streaming import install_extend_slice_region_streaming_fix
from impactseg.checkpoint_retention import install_checkpoint_retention
from impactseg.checkpoint import load_released_tumor_checkpoint
from impactseg.models import ImpactSegResidualEncoderUNet


class _IterationLimitedLoader:
    """Expose at most ``limit`` batches while preserving the loader dataset."""

    def __init__(self, loader, limit: int) -> None:
        self.loader = loader
        self.limit = int(limit)
        self.dataset = loader.dataset

    def __iter__(self):
        return itertools.islice(self.loader, self.limit)

    def __len__(self) -> int:
        return min(self.limit, len(self.loader))

    def __getattr__(self, name):
        return getattr(self.loader, name)


def _install_iteration_limit(trainer) -> None:
    """Stop exactly at IMPACTSEG_MAX_ITERATIONS without replacing KonfAI's train loop."""

    if getattr(trainer._Trainer, "_impactseg_iteration_limit", False):
        return
    original_run = trainer._Trainer.run
    original_train = trainer._Trainer.train

    def configured_limit() -> int | None:
        raw = os.environ.get("IMPACTSEG_MAX_ITERATIONS")
        if raw is None:
            return None
        value = int(raw)
        if value <= 0:
            raise ValueError("IMPACTSEG_MAX_ITERATIONS must be strictly positive.")
        return value

    def run(self):
        limit = configured_limit()
        if limit is not None and self.it < limit:
            remaining = limit - self.it
            required_epochs = self.epoch + math.ceil(remaining / len(self.dataloader_training))
            self.epochs = max(self.epochs, required_epochs)
        return original_run(self)

    def train(self):
        limit = configured_limit()
        if limit is None:
            return original_train(self)
        remaining = limit - self.it
        if remaining <= 0:
            self.early_stopping.stop()
            return None
        loader = self.dataloader_training
        if remaining < len(loader):
            self.dataloader_training = _IterationLimitedLoader(loader, remaining)
        try:
            result = original_train(self)
        finally:
            self.dataloader_training = loader
        if self.it >= limit:
            if self.global_rank == 0:
                print(f"[IMPACTSeg] reached exact training limit at iteration {self.it}.")
            self.early_stopping.stop()
        return result

    trainer._Trainer.run = run
    trainer._Trainer.train = train
    trainer._Trainer._impactseg_iteration_limit = True


def _install_tumor_initialization() -> None:
    """Load released weights after KonfAI's fresh model initialization."""

    if getattr(ImpactSegResidualEncoderUNet, "_impactseg_tumor_initialization", False):
        return
    original_load = ImpactSegResidualEncoderUNet.load

    def load(self, state_dict, init=True, ema=False, override_lr=None):
        result = original_load(
            self,
            state_dict,
            init=init,
            ema=ema,
            override_lr=override_lr,
        )
        if not ema and not state_dict and self.init_checkpoint is not None:
            report = load_released_tumor_checkpoint(self, self.init_checkpoint)
            print(
                f"[IMPACTSeg] initialized {self.init_checkpoint}: "
                f"loaded={len(report['loaded'])}, expanded={len(report['expanded'])}, "
                f"missing={len(report['missing'])}, unexpected={len(report['unexpected'])}"
            )
        return result

    ImpactSegResidualEncoderUNet.load = load
    ImpactSegResidualEncoderUNet._impactseg_tumor_initialization = True


def configure_optimizer_groups(model) -> bool:
    """Rebuild a model optimizer with trunk/head parameter groups."""

    if model.optimizer is None or model.trunk_lr is None and model.head_lr is None:
        return False
    trunk, head = [], []
    for name, parameter in model.named_parameters():
        (head if name.startswith("Logits_") else trunk).append(parameter)
    if not head or not trunk:
        raise RuntimeError("Unable to form non-empty IMPACT-Seg trunk/head optimizer groups")
    original_group = model.optimizer.param_groups[0]
    common = {
        key: value
        for key, value in original_group.items()
        if key not in ("params", "lr", "initial_lr")
    }
    trunk_lr = model.trunk_lr if model.trunk_lr is not None else original_group["lr"]
    head_lr = model.head_lr if model.head_lr is not None else original_group["lr"]
    model.optimizer.param_groups = [
        {"params": trunk, "lr": trunk_lr, "initial_lr": trunk_lr, **common},
        {"params": head, "lr": head_lr, "initial_lr": head_lr, **common},
    ]
    for scheduler in model.schedulers:
        if hasattr(scheduler, "base_lrs"):
            scheduler.base_lrs = [trunk_lr, head_lr]
        if hasattr(scheduler, "_last_lr"):
            scheduler._last_lr = [trunk_lr, head_lr]
        if hasattr(scheduler, "ctr") and hasattr(scheduler, "max_steps") and hasattr(scheduler, "exponent"):
            def grouped_poly_step(scheduler_self, current_step=None):
                if current_step is None:
                    if scheduler_self.last_epoch != -1:
                        current_step = scheduler_self.last_epoch
                        scheduler_self.last_epoch += 1
                    else:
                        current_step = scheduler_self.ctr
                        scheduler_self.ctr += 1
                current_step = min(current_step, scheduler_self.max_steps)
                factor = (1.0 - current_step / scheduler_self.max_steps) ** scheduler_self.exponent
                for group, base_lr in zip(
                    scheduler_self.optimizer.param_groups,
                    scheduler_self.base_lrs,
                    strict=True,
                ):
                    group["lr"] = base_lr * factor
                scheduler_self._last_lr = [
                    group["lr"] for group in scheduler_self.optimizer.param_groups
                ]

            scheduler.step = MethodType(grouped_poly_step, scheduler)
    print(
        f"[IMPACTSeg] optimizer groups: trunk_lr={trunk_lr}, "
        f"head_lr={head_lr}, trunk_parameters={len(trunk)}, head_parameters={len(head)}"
    )
    return True


def _install_optimizer_groups() -> None:
    """Split the existing optimizer into trunk/head parameter groups."""

    if getattr(ImpactSegResidualEncoderUNet, "_impactseg_optimizer_groups", False):
        return
    original_init = ImpactSegResidualEncoderUNet.init

    def init(self, *args, **kwargs):
        result = original_init(self, *args, **kwargs)
        configure_optimizer_groups(self)
        return result

    ImpactSegResidualEncoderUNet.init = init
    ImpactSegResidualEncoderUNet._impactseg_optimizer_groups = True


def install() -> None:
    """Bind KonfAI's trainer annotation to the IMPACTSeg dataset before YAML resolution."""

    import konfai.trainer as trainer

    install_extend_slice_region_streaming_fix()
    trainer.DataTrain = ForegroundSamplingDataTrain
    trainer.Trainer.__init__.__annotations__["dataset"] = ForegroundSamplingDataTrain
    _install_tumor_initialization()
    _install_optimizer_groups()
    _install_iteration_limit(trainer)
    install_checkpoint_retention(trainer)


def main() -> None:
    install()
    runpy.run_module("konfai.main", run_name="__main__")


if __name__ == "__main__":
    main()
