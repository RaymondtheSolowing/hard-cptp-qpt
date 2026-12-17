"""Training loops with the paper's protocol (Sec. II B).

* Adam, mini-batch 32, weight decay 1e-4.
* Cosine annealing to 1% of the initial learning rate over the maximum budget.
* Learning rate ``eta(N) = 1e-3 * sqrt(N / 512)``.
* 80/20 train/validation split; best-validation checkpoint restored.
* Early stopping after 200 epochs without improvement (minimum 100 epochs),
  at most 2e4 gradient updates.
"""

from __future__ import annotations

import copy
import math
from typing import Optional, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from .linalg import batch_complex_fro_sq
from .losses import ExtendedLoss, relative_frobenius_loss
from .models import DEPTH, HIDDEN_DIM, HardCPTPSurrogate, UnconstrainedMLP
from .physics import generate_qpt_dataset

D = 4
DEFAULT_RANK = 4
N_REF = 512
LR_BASE = 1e-3
BATCH_SIZE = 32
WEIGHT_DECAY = 1e-4
MAX_STEPS = 20000
PATIENCE = 200
MIN_EPOCHS = 100


def set_reproducibility(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def default_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def scaled_lr(N: int, lr_base: float = LR_BASE, N_ref: int = N_REF) -> float:
    """``lr(N) = lr_base * sqrt(N / N_ref)``."""
    return lr_base * math.sqrt(N / N_ref)


def to_torch_complex(x: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(x).to(torch.complex64)


def to_torch_real(x: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(x).to(torch.float32)


def make_train_val_split(N: int, seed: int = 42, val_fraction: float = 0.2):
    """Generate ``N`` ground-truth samples and split them 80/20 (seeded).

    Returns ``(X_train, S_train, X_val, S_val)`` as float32 / complex64 tensors.
    """
    data = generate_qpt_dataset(N=N, seed=seed)
    X_all = to_torch_real(data["X"])
    S_all = to_torch_complex(data["S_target"])
    n_val = max(1, int(N * val_fraction))
    g = torch.Generator()
    g.manual_seed(seed)
    perm = torch.randperm(N, generator=g)
    val_idx, train_idx = perm[:n_val], perm[n_val:]
    return X_all[train_idx], S_all[train_idx], X_all[val_idx], S_all[val_idx]


def _val_ferr(S_pred: torch.Tensor, S_val: torch.Tensor) -> float:
    return float(torch.sqrt(batch_complex_fro_sq(S_pred - S_val)).mean())


def train_with_val(
    model: HardCPTPSurrogate,
    X_train, S_train, X_val, S_val,
    lr: float = LR_BASE,
    weight_decay: float = WEIGHT_DECAY,
    batch_size: int = BATCH_SIZE,
    max_steps: int = MAX_STEPS,
    patience: int = PATIENCE,
    min_epochs: int = MIN_EPOCHS,
    rel_weight: float = 0.0,
    log_every: int = 50,
    device: Optional[torch.device] = None,
) -> Tuple[HardCPTPSurrogate, dict]:
    """Train a hard-CPTP surrogate; returns ``(best_model_on_cpu, history)``."""
    device = device or default_device()
    model = model.to(device)
    loss_fn = ExtendedLoss(d=model.d, rel_weight=rel_weight)

    N_train = X_train.shape[0]
    steps_per_epoch = max(1, math.ceil(N_train / batch_size))
    max_epochs = max(min_epochs, max_steps // steps_per_epoch)
    print(f"  N_train={N_train}  N_val={X_val.shape[0]}  lr={lr:.2e}  wd={weight_decay:.1e}  "
          f"batch={batch_size}  steps/epoch={steps_per_epoch}  max_epochs={max_epochs}  "
          f"patience={patience}")

    loader = DataLoader(TensorDataset(X_train, S_train), batch_size=batch_size, shuffle=True)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max_epochs, eta_min=lr * 0.01)
    X_val_dev, S_val_dev = X_val.to(device), S_val.to(device)

    best_val, best_state, no_imp = float("inf"), copy.deepcopy(model.state_dict()), 0
    history = {"train_loss": [], "val_ferr": [], "best_epoch": 0, "stopped_epoch": 0, "lr_used": lr}

    for epoch in range(1, max_epochs + 1):
        model.train()
        epoch_loss, nb = 0.0, 0
        for xb, sb in loader:
            xb, sb = xb.to(device), sb.to(device)
            opt.zero_grad(set_to_none=True)
            total, _ = loss_fn(model, xb, sb)
            total.backward()
            opt.step()
            epoch_loss += float(total.detach())
            nb += 1
        sched.step()

        model.eval()
        with torch.no_grad():
            val_ferr = _val_ferr(model(X_val_dev)["S"], S_val_dev)
        history["train_loss"].append(epoch_loss / nb)
        history["val_ferr"].append(val_ferr)

        if val_ferr < best_val:
            best_val, best_state, no_imp = val_ferr, copy.deepcopy(model.state_dict()), 0
            history["best_epoch"] = epoch
        else:
            no_imp += 1

        if epoch == 1 or epoch % log_every == 0:
            mark = " *" if epoch == history["best_epoch"] else ""
            print(f"  Epoch {epoch:4d} | train={epoch_loss / nb:.4e} | "
                  f"val_ferr={val_ferr:.4e} | no_imp={no_imp:3d}{mark}")

        if epoch >= min_epochs and no_imp >= patience:
            print(f"\n  Early stop at epoch {epoch} (no improvement for {patience} epochs)")
            history["stopped_epoch"] = epoch
            break

    if history["stopped_epoch"] == 0:
        history["stopped_epoch"] = max_epochs
    model.load_state_dict(best_state)
    model.eval()
    print(f"  Best: epoch {history['best_epoch']}  val_ferr={best_val:.4e}  "
          f"stopped at epoch {history['stopped_epoch']}")
    return model.cpu(), history


def build_and_train(
    N: int = 512,
    seed: int = 42,
    max_steps: int = MAX_STEPS,
    patience: int = PATIENCE,
    min_epochs: int = MIN_EPOCHS,
    val_fraction: float = 0.2,
    lr: Optional[float] = None,
    weight_decay: float = WEIGHT_DECAY,
    rel_weight: float = 0.0,
    batch_size: int = BATCH_SIZE,
    hidden_dim: int = HIDDEN_DIM,
    depth: int = DEPTH,
    rank: Optional[int] = None,
    hard_tp: bool = True,
    log_every: int = 50,
    split=None,
) -> Tuple[HardCPTPSurrogate, dict]:
    """Generate data, split, build a hard-CPTP surrogate and train it.

    ``lr=None`` uses :func:`scaled_lr`. ``split`` may pass a precomputed
    ``(X_train, S_train, X_val, S_val)`` to avoid re-solving the ODE.
    """
    X_train, S_train, X_val, S_val = split or make_train_val_split(N, seed, val_fraction)
    model = HardCPTPSurrogate(
        d=D, rank=DEFAULT_RANK if rank is None else int(rank),
        hidden_dim=hidden_dim, depth=depth, activation="gelu",
        input_mean=X_train.mean(0), input_std=X_train.std(0), hard_tp=hard_tp)
    return train_with_val(
        model, X_train, S_train, X_val, S_val,
        lr=scaled_lr(N) if lr is None else lr, weight_decay=weight_decay,
        batch_size=batch_size, max_steps=max_steps, patience=patience,
        min_epochs=min_epochs, rel_weight=rel_weight, log_every=log_every)


def train_unconstrained(
    X_train, S_train, X_val, S_val,
    lr: float,
    weight_decay: float = WEIGHT_DECAY,
    rel_weight: float = 0.0,
    batch_size: int = BATCH_SIZE,
    max_steps: int = MAX_STEPS,
    patience: int = PATIENCE,
    min_epochs: int = MIN_EPOCHS,
    hidden_dim: int = HIDDEN_DIM,
    depth: int = DEPTH,
    log_every: int = 100,
) -> UnconstrainedMLP:
    """Train the unconstrained baseline with the same budget (loss: L_proc only). CPU."""
    model = UnconstrainedMLP(hidden_dim=hidden_dim, depth=depth,
                             input_mean=X_train.mean(0), input_std=X_train.std(0))
    N_train = X_train.shape[0]
    steps_per_epoch = max(1, int(np.ceil(N_train / batch_size)))
    max_epochs = max(min_epochs, max_steps // steps_per_epoch)
    print(f"  Unconstrained: steps/epoch={steps_per_epoch}  max_epochs={max_epochs}  "
          f"lr={lr:.2e}  wd={weight_decay:.1e}  patience={patience}")

    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max_epochs, eta_min=lr * 0.01)
    loader = DataLoader(TensorDataset(X_train, S_train), batch_size=batch_size, shuffle=True)

    best_val, best_state, no_imp = float("inf"), copy.deepcopy(model.state_dict()), 0
    for epoch in range(1, max_epochs + 1):
        model.train()
        ep_loss = 0.0
        for xb, sb in loader:
            opt.zero_grad(set_to_none=True)
            S_p = model(xb)
            loss = batch_complex_fro_sq(S_p - sb).mean()
            if rel_weight > 0:
                loss = loss + rel_weight * relative_frobenius_loss(S_p, sb)
            loss.backward()
            opt.step()
            ep_loss += float(loss.detach())
        sched.step()

        model.eval()
        with torch.no_grad():
            val_ferr = _val_ferr(model(X_val), S_val)
        if val_ferr < best_val:
            best_val, best_state, no_imp = val_ferr, copy.deepcopy(model.state_dict()), 0
        else:
            no_imp += 1
        if epoch == 1 or epoch % log_every == 0:
            print(f"  Unconstrained epoch {epoch:4d} | train={ep_loss / len(loader):.4e} | "
                  f"val_ferr={val_ferr:.4e}")
        if epoch >= min_epochs and no_imp >= patience:
            print(f"  Early stop at epoch {epoch}")
            break

    model.load_state_dict(best_state)
    model.eval()
    print(f"  Best val_ferr={best_val:.4e}")
    return model
