"""Stochastic weight averaging (SWA) over the per-epoch pretraining checkpoints.

The average is the equal-weight mean of the model weights over a range of epochs
(Izmailov et al., "Averaging Weights Leads to Wider Optima and Better Generalization",
UAI 2018). It is computed from the checkpoints that training saves after every epoch, so
it does not affect training and can also be built for a finished run
(``dino/average_checkpoints.py``).
"""

from pathlib import Path
from typing import Any

import torch

from .ckpt import get_checkpoints_path, save_checkpoint

# Checkpoint entries that are not model weights; they are left out of the average.
NON_MODEL_KEYS = {
    "epoch",
    "optimizer",
    "scheduler",
    "weight_decay_scheduler",
    "train_loss",
    "val_loss",
    "num_stale_epochs",
}


def average_checkpoints(paths: list[Path]) -> dict[str, Any]:
    """Return the equal-weight average of the model weights stored in ``paths``.

    Every state dict in the checkpoints (student, teacher, heads, embeddings) is averaged.
    Floating-point tensors are summed in float64 and cast back to their own dtype; other
    entries (e.g. integer buffers) are taken from the last checkpoint.
    """
    if not paths:
        raise ValueError("No checkpoints to average")

    sums: dict[str, dict[str, torch.Tensor]] = {}
    last: dict[str, Any] = {}
    for i, path in enumerate(paths):
        # mmap: the optimizer state is in the file but is never read
        checkpoint = torch.load(path, map_location="cpu", mmap=True)
        last = {k: v for k, v in checkpoint.items() if k not in NON_MODEL_KEYS}
        weights = {
            key: {
                name: value
                for name, value in state.items()
                if torch.is_tensor(value) and value.is_floating_point()
            }
            for key, state in last.items()
            if isinstance(state, dict)
        }
        if i == 0:
            sums = {
                key: {name: value.double() for name, value in state.items()}
                for key, state in weights.items()
            }
            continue
        if {k: v.keys() for k, v in weights.items()} != {
            k: v.keys() for k, v in sums.items()
        }:
            raise ValueError(f"{path} does not hold the same weights as {paths[0]}")
        for key, state in weights.items():
            for name, value in state.items():
                sums[key][name] += value

    averaged: dict[str, Any] = {}
    for key, state in last.items():
        if not isinstance(state, dict):
            averaged[key] = state
            continue
        averaged[key] = {
            name: (
                (sums[key][name] / len(paths)).to(value.dtype)
                if name in sums[key]
                else value
            )
            for name, value in state.items()
        }
    return averaged


def save_averaged_checkpoint(
    config: dict[str, Any], first_epoch: int, last_epoch: int
) -> Path:
    """Average the checkpoints of epochs ``first_epoch`` to ``last_epoch`` (inclusive).

    The result is saved next to them with the checkpoint tag ``swa``
    (``model_checkpoint_swa.pt``) and loads like any other checkpoint for inference and
    finetuning. It has no optimizer state, so training cannot be resumed from it.
    """
    epochs = list(range(first_epoch, last_epoch + 1))
    paths = [get_checkpoints_path(config=config, epoch_num=epoch) for epoch in epochs]
    missing = [epoch for epoch, path in zip(epochs, paths) if not path.exists()]
    if missing:
        raise FileNotFoundError(
            f"No checkpoint in {paths[0].parent} for epochs {missing}"
        )

    checkpoint = average_checkpoints(paths)
    checkpoint["epoch"] = last_epoch
    checkpoint["swa_epochs"] = epochs
    return save_checkpoint(checkpoint_dict=checkpoint, config=config, epoch_num="swa")
