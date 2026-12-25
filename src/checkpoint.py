import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
from torch import nn

LATEST_FILENAME = "checkpoint_latest.pth"
BEST_FILENAME = "best_model.pth"
LEGACY_SHARD_SIZE = 500


@dataclass
class ResumeState:
    start_epoch: int = 0
    start_shard: int = 0
    rows_processed: int = 0
    best_val_acc: float = -1.0
    best_val_loss: float = float("inf")
    early_stopping_counter: int = 0
    metrics_history: dict[str, list[dict[str, float]]] = field(
        default_factory=lambda: {"train": [], "val": []}
    )
    resumed_from: str | None = None


def _atomic_torch_save(payload: dict[str, Any], target_path: Path) -> None:
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target_path.with_suffix(target_path.suffix + ".tmp")
    torch.save(payload, tmp_path)
    os.replace(tmp_path, target_path)


def _safe_load(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    return torch.load(path, map_location="cpu", weights_only=False)


def _extract_rows_processed(ckpt: dict[str, Any]) -> int:
    if "rows_processed" in ckpt and ckpt["rows_processed"] is not None:
        return int(ckpt["rows_processed"])
    prev_shard = int(ckpt.get("shard_index", 0))
    prev_shard_size = int(ckpt.get("shard_size", LEGACY_SHARD_SIZE))
    return prev_shard * prev_shard_size


def inspect_checkpoints(checkpoint_dir: Path) -> dict[str, Any]:
    """Inspect existing latest and best-accuracy checkpoints on disk."""
    latest_path = checkpoint_dir / LATEST_FILENAME
    best_path = checkpoint_dir / BEST_FILENAME

    latest_ckpt = _safe_load(latest_path)
    best_ckpt = _safe_load(best_path)

    return {
        "latest_exists": latest_ckpt is not None,
        "latest_path": str(latest_path),
        "latest_epoch": latest_ckpt.get("epoch") if latest_ckpt else None,
        "latest_shard": latest_ckpt.get("shard_index") if latest_ckpt else None,
        "latest_rows_processed": _extract_rows_processed(latest_ckpt) if latest_ckpt else None,
        "best_exists": best_ckpt is not None,
        "best_path": str(best_path),
        "best_val_acc": best_ckpt.get("best_val_acc") if best_ckpt else None,
        "best_epoch": best_ckpt.get("epoch") if best_ckpt else None,
        "best_shard": best_ckpt.get("shard_index") if best_ckpt else None,
    }


def load_resume_state(
    checkpoint_dir: Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: Any = None,
    scaler: Any = None,
    current_shard_size: int = 2000,
) -> ResumeState:
    """
    Restore training from checkpoint_latest.pth (latest processed rows/shard) while
    tracking and preserving best_model.pth separately. Translates shard offsets
    cleanly if shard_size changed since the saved checkpoint.
    """
    state = ResumeState()
    latest_path = checkpoint_dir / LATEST_FILENAME
    best_path = checkpoint_dir / BEST_FILENAME

    best_ckpt = _safe_load(best_path)
    if best_ckpt is not None:
        state.best_val_acc = float(best_ckpt.get("best_val_acc", -1.0))
        state.best_val_loss = float(best_ckpt.get("best_val_loss", float("inf")))

    latest_ckpt = _safe_load(latest_path)
    chosen_ckpt = latest_ckpt if latest_ckpt is not None else best_ckpt
    chosen_label = (
        str(latest_path)
        if latest_ckpt is not None
        else (str(best_path) if best_ckpt is not None else None)
    )

    if chosen_ckpt is None:
        return state

    if "model_state_dict" in chosen_ckpt:
        model.load_state_dict(chosen_ckpt["model_state_dict"])
    else:
        model.load_state_dict(chosen_ckpt)

    if "optimizer_state_dict" in chosen_ckpt and chosen_ckpt["optimizer_state_dict"] is not None:
        optimizer.load_state_dict(chosen_ckpt["optimizer_state_dict"])

    if (
        scheduler is not None
        and "scheduler_state_dict" in chosen_ckpt
        and chosen_ckpt["scheduler_state_dict"] is not None
    ):
        scheduler.load_state_dict(chosen_ckpt["scheduler_state_dict"])

    if (
        scaler is not None
        and scaler.is_enabled()
        and "scaler_state_dict" in chosen_ckpt
        and chosen_ckpt["scaler_state_dict"] is not None
    ):
        scaler.load_state_dict(chosen_ckpt["scaler_state_dict"])

    state.start_epoch = int(chosen_ckpt.get("epoch", 0))
    state.rows_processed = _extract_rows_processed(chosen_ckpt)
    state.start_shard = state.rows_processed // max(1, current_shard_size)
    state.best_val_acc = max(state.best_val_acc, float(chosen_ckpt.get("best_val_acc", -1.0)))
    state.best_val_loss = min(
        state.best_val_loss, float(chosen_ckpt.get("best_val_loss", float("inf")))
    )
    state.early_stopping_counter = int(chosen_ckpt.get("early_stopping_counter", 0))
    if "metrics_history" in chosen_ckpt and isinstance(chosen_ckpt["metrics_history"], dict):
        state.metrics_history = chosen_ckpt["metrics_history"]
    state.resumed_from = chosen_label
    return state


def save_checkpoints(
    checkpoint_dir: Path,
    epoch: int,
    next_shard_index: int,
    rows_processed: int,
    shard_size: int,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    scaler: Any,
    best_val_acc: float,
    best_val_loss: float,
    early_stopping_counter: int,
    metrics_history: dict[str, list[dict[str, float]]],
    save_best: bool = False,
) -> None:
    """Atomically save checkpoint_latest.pth and optionally update best_model.pth."""
    payload: dict[str, Any] = {
        "epoch": epoch,
        "shard_index": next_shard_index,
        "rows_processed": rows_processed,
        "shard_size": shard_size,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
        "scaler_state_dict": (
            scaler.state_dict() if (scaler is not None and scaler.is_enabled()) else None
        ),
        "best_val_acc": best_val_acc,
        "best_val_loss": best_val_loss,
        "early_stopping_counter": early_stopping_counter,
        "metrics_history": metrics_history,
    }
    _atomic_torch_save(payload, checkpoint_dir / LATEST_FILENAME)
    if save_best:
        _atomic_torch_save(payload, checkpoint_dir / BEST_FILENAME)
