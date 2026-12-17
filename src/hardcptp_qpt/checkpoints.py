"""Self-contained checkpoints (weights + architecture + input statistics).

File names written by the Fig. 1 experiment::

    model_hard_cptp_r{4,8,16}_N{N}_best.pt
    model_unconstrained_N{N}_best.pt

The format is identical to the one used to produce the paper, so the original
checkpoints load unchanged.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Tuple, Union

import torch
import torch.nn as nn

from .models import HardCPTPSurrogate, UnconstrainedMLP

PathLike = Union[str, Path]


def hard_cptp_path(directory: PathLike, rank: int, N: int) -> Path:
    return Path(directory) / f"model_hard_cptp_r{rank}_N{N}_best.pt"


def unconstrained_path(directory: PathLike, N: int) -> Path:
    return Path(directory) / f"model_unconstrained_N{N}_best.pt"


def save_checkpoint(model: HardCPTPSurrogate, path: PathLike, history: Optional[dict] = None) -> None:
    model = model.cpu()
    linears = [m for m in model.mlp.net if isinstance(m, nn.Linear)]
    torch.save({
        "state_dict": model.state_dict(),
        "d": model.d,
        "rank": model.rank,
        "hidden_dim": linears[0].out_features,
        "depth": len(linears),
        "input_mean": model.input_mean,
        "input_std": model.input_std,
        "hard_tp": getattr(model, "hard_tp", False),
        "tp_eps": getattr(model, "tp_eps", 1e-8),
        "history": history,
    }, path)
    print(f"Saved checkpoint: {path}")


def save_unconstrained_checkpoint(model: UnconstrainedMLP, path: PathLike) -> None:
    torch.save({
        "model_type": "unconstrained_mlp",
        "state_dict": model.state_dict(),
        "input_mean": None if model.input_mean is None else model.input_mean.detach().cpu(),
        "input_std": None if model.input_std is None else model.input_std.detach().cpu(),
        "hidden_dim": model.hidden_dim,
        "depth": model.depth,
    }, path)
    print(f"Saved checkpoint: {path}")


def load_checkpoint(path: PathLike) -> Tuple[HardCPTPSurrogate, Optional[dict]]:
    """Load a hard-CPTP checkpoint; returns ``(model_in_eval_mode, history)``."""
    # weights_only=False: the checkpoint stores a plain-python history dict.
    # Only load checkpoints you trust.
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model = HardCPTPSurrogate(
        d=ckpt["d"], rank=ckpt["rank"], hidden_dim=ckpt["hidden_dim"], depth=ckpt["depth"],
        activation="gelu", input_mean=ckpt["input_mean"], input_std=ckpt["input_std"],
        hard_tp=ckpt.get("hard_tp", False), tp_eps=ckpt.get("tp_eps", 1e-8))
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt.get("history")


def load_unconstrained_checkpoint(path: PathLike) -> UnconstrainedMLP:
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    if not (isinstance(ckpt, dict) and ckpt.get("model_type") == "unconstrained_mlp"):
        raise ValueError(f"{path} is not an unconstrained-MLP checkpoint")
    model = UnconstrainedMLP(hidden_dim=int(ckpt.get("hidden_dim", 256)),
                             depth=int(ckpt.get("depth", 5)),
                             input_mean=ckpt.get("input_mean"), input_std=ckpt.get("input_std"))
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model


def load_any_checkpoint(path: PathLike) -> nn.Module:
    """Load either checkpoint type, dispatching on the stored ``model_type``."""
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(ckpt, dict) and ckpt.get("model_type") == "unconstrained_mlp":
        return load_unconstrained_checkpoint(path)
    return load_checkpoint(path)[0]
