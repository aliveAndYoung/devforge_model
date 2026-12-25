import argparse
import gc
import logging
from pathlib import Path
import sys

from sklearn.metrics import accuracy_score, f1_score
import torch
import torch.nn as nn

# Ensure agy_model root is on sys.path whether invoked as script or module
PACKAGE_ROOT = Path(__file__).resolve().parent.parent
if str(PACKAGE_ROOT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_ROOT))

from src.checkpoint import inspect_checkpoints, load_resume_state, save_checkpoints
from src.config import HF_DATASET_REPO, TrainConfig
from src.model import GraphV1EmbLarge
from src.streaming import (
    load_cached_validation_loader,
    prefetch_shard_loaders,
    stream_shard_loaders,
    verify_hf_access,
)


def setup_logger(log_dir: Path) -> logging.Logger:
    log_dir.mkdir(parents=True, exist_ok=True)
    log_file = log_dir / "training.log"

    logger = logging.getLogger("agy_trainer")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s", "%Y-%m-%d %H:%M:%S")

    fh = logging.FileHandler(log_file, encoding="utf-8")
    fh.setFormatter(fmt)
    logger.addHandler(fh)

    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    logger.addHandler(sh)
    return logger


def _evaluate_loader(
    model: nn.Module,
    loader,
    criterion: nn.Module,
    device: torch.device,
    amp_enabled: bool,
    amp_dtype: torch.dtype,
    all_preds: list[int],
    all_targets: list[int],
) -> tuple[float, int]:
    total_loss = 0.0
    total_samples = 0

    for batch in loader:
        batch = batch.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=amp_enabled):
            out = model(batch)
            loss = criterion(out, batch.y)

        if torch.isfinite(loss):
            n_graphs = int(batch.num_graphs)
            total_loss += float(loss.item()) * n_graphs
            total_samples += n_graphs
            all_preds.extend(out.argmax(dim=-1).cpu().tolist())
            all_targets.extend(batch.y.cpu().tolist())
        del batch, out, loss

    return total_loss, total_samples


def evaluate(
    model: nn.Module,
    criterion: nn.Module,
    cfg: TrainConfig,
    device: torch.device,
    amp_enabled: bool,
    amp_dtype: torch.dtype,
    cached_val_loader=None,
) -> tuple[float, float, float, int]:
    """Evaluate using cached validation loader if available, else stream full validation split."""
    model.eval()
    all_preds: list[int] = []
    all_targets: list[int] = []
    total_loss = 0.0
    total_samples = 0

    with torch.inference_mode():
        if cached_val_loader is not None:
            total_loss, total_samples = _evaluate_loader(
                model,
                cached_val_loader,
                criterion,
                device,
                amp_enabled,
                amp_dtype,
                all_preds,
                all_targets,
            )
        else:
            val_stream = stream_shard_loaders(
                repo_id=cfg.dataset_repo,
                task=cfg.task,
                split="validation",
                shard_size=cfg.shard_size,
                batch_size=cfg.val_batch_size,
                start_row=0,
                max_shards=None,
                shuffle_within_shard=False,
                max_node_type_id=cfg.max_node_type_id,
                max_ast_nodes=cfg.max_ast_nodes,
                token=cfg.hf_token,
            )
            for _, _, loader in val_stream:
                if loader is None:
                    continue
                shard_loss, shard_n = _evaluate_loader(
                    model,
                    loader,
                    criterion,
                    device,
                    amp_enabled,
                    amp_dtype,
                    all_preds,
                    all_targets,
                )
                total_loss += shard_loss
                total_samples += shard_n
                del loader

    if total_samples == 0:
        return float("inf"), 0.0, 0.0, 0

    avg_loss = total_loss / total_samples
    acc = float(accuracy_score(all_targets, all_preds))
    f1 = float(f1_score(all_targets, all_preds, average="macro", zero_division=0))
    return avg_loss, acc, f1, total_samples


def train_one_shard(
    model: nn.Module,
    loader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    cfg: TrainConfig,
    device: torch.device,
    amp_enabled: bool,
    amp_dtype: torch.dtype,
) -> float:
    model.train()
    optimizer.zero_grad(set_to_none=True)
    num_batches = len(loader)
    if num_batches == 0:
        return 0.0

    accum = max(1, cfg.grad_accum_steps)
    running_loss = 0.0
    valid_batches = 0

    for step, batch in enumerate(loader):
        batch = batch.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=amp_enabled):
            out = model(batch)
            raw_loss = criterion(out, batch.y)

        if not torch.isfinite(raw_loss):
            optimizer.zero_grad(set_to_none=True)
            del batch, out, raw_loss
            continue

        scaled_loss = raw_loss / accum
        scaled_loss.backward()
        running_loss += float(raw_loss.item())
        valid_batches += 1

        is_step_boundary = (step + 1) % accum == 0 or (step + 1) == num_batches
        if is_step_boundary:
            if cfg.grad_clip_norm > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip_norm)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)

        del batch, out, raw_loss, scaled_loss

    return running_loss / valid_batches if valid_batches > 0 else float("nan")


def run_training(cfg: TrainConfig) -> None:
    logger = setup_logger(cfg.log_dir)
    cfg.checkpoint_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda" and cfg.use_amp and torch.cuda.is_bf16_supported():
        amp_dtype = torch.bfloat16
        amp_enabled = True
    else:
        amp_dtype = torch.float32
        amp_enabled = False

    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    logger.info(
        f"Device: {device} | Precision: {'bf16' if amp_enabled else 'fp32'} | "
        f"Task: {cfg.task} | Model: GraphV1EmbLarge | "
        f"shard_size={cfg.shard_size} | batch_size={cfg.batch_size} | accum={cfg.grad_accum_steps}"
    )

    hf_info = verify_hf_access(repo_id=cfg.dataset_repo, task=cfg.task, token=cfg.hf_token)
    logger.info(
        f"Hugging Face streaming verified: user={hf_info['identity']} | "
        f"repo={hf_info['repo_id']} | subset={hf_info['config']}"
    )

    ckpt_summary = inspect_checkpoints(cfg.checkpoint_dir)
    logger.info(
        f"Checkpoint check -> latest_exists={ckpt_summary['latest_exists']} "
        f"(epoch={ckpt_summary['latest_epoch']}, shard={ckpt_summary['latest_shard']}, "
        f"rows={ckpt_summary['latest_rows_processed']}) | "
        f"best_exists={ckpt_summary['best_exists']} "
        f"(best_val_acc={ckpt_summary['best_val_acc']})"
    )

    model = GraphV1EmbLarge(task=cfg.task, num_node_types=cfg.max_node_type_id).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=3
    )
    scaler = torch.amp.GradScaler("cuda", enabled=False)
    criterion = nn.CrossEntropyLoss()

    resume = load_resume_state(
        checkpoint_dir=cfg.checkpoint_dir,
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        scaler=scaler,
        current_shard_size=cfg.shard_size,
    )

    if resume.resumed_from:
        logger.info(
            f"Resumed from {resume.resumed_from} -> "
            f"epoch={resume.start_epoch}, rows_processed={resume.rows_processed}, "
            f"shard={resume.start_shard}, best_val_acc={resume.best_val_acc:.4f}, "
            f"best_val_loss={resume.best_val_loss:.4f}"
        )
    else:
        logger.info("No previous checkpoint found. Starting fresh from epoch=0, row=0.")

    if resume.start_epoch >= cfg.num_epochs:
        logger.info(
            f"Target epochs ({cfg.num_epochs}) already reached at epoch {resume.start_epoch}. Nothing to train."
        )
        return

    cached_val_loader = None
    if cfg.val_samples > 0:
        logger.info(f"Caching {cfg.val_samples} validation samples in RAM for fast periodic eval...")
        cached_val_loader = load_cached_validation_loader(
            repo_id=cfg.dataset_repo,
            task=cfg.task,
            val_samples=cfg.val_samples,
            batch_size=cfg.val_batch_size,
            max_node_type_id=cfg.max_node_type_id,
            max_ast_nodes=cfg.max_ast_nodes,
            token=cfg.hf_token,
        )
        if cached_val_loader is not None:
            logger.info(f"Cached {len(cached_val_loader.dataset)} validation graphs in RAM.")

    best_val_acc = resume.best_val_acc
    best_val_loss = resume.best_val_loss
    early_stopping_counter = resume.early_stopping_counter
    metrics_history = resume.metrics_history
    rows_processed = resume.rows_processed

    stop_training = False
    for epoch in range(resume.start_epoch, cfg.num_epochs):
        start_shard = rows_processed // max(1, cfg.shard_size)
        logger.info(
            f"=== Starting Epoch {epoch} from row={rows_processed} (shard={start_shard}) ==="
        )
        shard_stream = prefetch_shard_loaders(
            enabled=cfg.prefetch_shards,
            repo_id=cfg.dataset_repo,
            task=cfg.task,
            split="train",
            shard_size=cfg.shard_size,
            batch_size=cfg.batch_size,
            start_row=rows_processed,
            max_shards=None,
            shuffle_within_shard=True,
            max_node_type_id=cfg.max_node_type_id,
            max_ast_nodes=cfg.max_ast_nodes,
            token=cfg.hf_token,
        )

        last_shard_idx = start_shard - 1
        validated_on_last_shard = False

        for shard_idx, rows_in_shard, loader in shard_stream:
            last_shard_idx = shard_idx
            validated_on_last_shard = False
            rows_processed += rows_in_shard

            if loader is None:
                logger.warning(f"Epoch {epoch} | Shard {shard_idx} yielded 0 valid graphs; skipping.")
                save_checkpoints(
                    checkpoint_dir=cfg.checkpoint_dir,
                    epoch=epoch,
                    next_shard_index=shard_idx + 1,
                    rows_processed=rows_processed,
                    shard_size=cfg.shard_size,
                    model=model,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    scaler=scaler,
                    best_val_acc=best_val_acc,
                    best_val_loss=best_val_loss,
                    early_stopping_counter=early_stopping_counter,
                    metrics_history=metrics_history,
                    save_best=False,
                )
                continue

            train_loss = train_one_shard(
                model=model,
                loader=loader,
                optimizer=optimizer,
                criterion=criterion,
                cfg=cfg,
                device=device,
                amp_enabled=amp_enabled,
                amp_dtype=amp_dtype,
            )
            metrics_history["train"].append(
                {
                    "epoch": float(epoch),
                    "shard": float(shard_idx),
                    "rows": float(rows_processed),
                    "loss": train_loss,
                }
            )
            logger.info(
                f"Epoch {epoch} | Shard {shard_idx} (rows={rows_processed}) | Train Loss: {train_loss:.4f}"
            )

            del loader
            gc.collect()
            if device.type == "cuda" and (shard_idx + 1) % 10 == 0:
                torch.cuda.empty_cache()

            is_best = False
            if (shard_idx + 1) % cfg.val_every_n_shards == 0:
                val_loss, val_acc, val_f1, val_n = evaluate(
                    model=model,
                    criterion=criterion,
                    cfg=cfg,
                    device=device,
                    amp_enabled=amp_enabled,
                    amp_dtype=amp_dtype,
                    cached_val_loader=cached_val_loader,
                )
                validated_on_last_shard = True
                metrics_history["val"].append(
                    {
                        "epoch": float(epoch),
                        "shard": float(shard_idx),
                        "rows": float(rows_processed),
                        "loss": val_loss,
                        "acc": val_acc,
                        "f1": val_f1,
                    }
                )
                scheduler.step(val_acc)

                if val_acc > best_val_acc or (val_acc == best_val_acc and val_loss < best_val_loss):
                    best_val_acc = val_acc
                    best_val_loss = val_loss
                    early_stopping_counter = 0
                    is_best = True
                else:
                    early_stopping_counter += 1

                logger.info(
                    f"Validation (n={val_n}) @ Epoch {epoch} Shard {shard_idx} | "
                    f"Loss: {val_loss:.4f} | Acc: {val_acc:.4f} | F1: {val_f1:.4f} | "
                    f"Best Acc: {best_val_acc:.4f}" + (" [NEW BEST]" if is_best else "")
                )

            save_checkpoints(
                checkpoint_dir=cfg.checkpoint_dir,
                epoch=epoch,
                next_shard_index=shard_idx + 1,
                rows_processed=rows_processed,
                shard_size=cfg.shard_size,
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                scaler=scaler,
                best_val_acc=best_val_acc,
                best_val_loss=best_val_loss,
                early_stopping_counter=early_stopping_counter,
                metrics_history=metrics_history,
                save_best=is_best,
            )

            if (
                cfg.early_stopping_patience > 0
                and early_stopping_counter >= cfg.early_stopping_patience
            ):
                logger.info(
                    f"Early stopping triggered after {early_stopping_counter} validations without improvement."
                )
                stop_training = True
                break

        if stop_training:
            break

        is_best_eoe = False
        if not validated_on_last_shard and last_shard_idx >= 0:
            val_loss, val_acc, val_f1, val_n = evaluate(
                model=model,
                criterion=criterion,
                cfg=cfg,
                device=device,
                amp_enabled=amp_enabled,
                amp_dtype=amp_dtype,
                cached_val_loader=cached_val_loader,
            )
            metrics_history["val"].append(
                {
                    "epoch": float(epoch),
                    "shard": float(last_shard_idx),
                    "rows": float(rows_processed),
                    "loss": val_loss,
                    "acc": val_acc,
                    "f1": val_f1,
                }
            )
            scheduler.step(val_acc)
            if val_acc > best_val_acc or (val_acc == best_val_acc and val_loss < best_val_loss):
                best_val_acc = val_acc
                best_val_loss = val_loss
                early_stopping_counter = 0
                is_best_eoe = True
            else:
                early_stopping_counter += 1

            logger.info(
                f"End-of-Epoch {epoch} Validation (n={val_n}) | "
                f"Loss: {val_loss:.4f} | Acc: {val_acc:.4f} | F1: {val_f1:.4f} | "
                f"Best Acc: {best_val_acc:.4f}" + (" [NEW BEST]" if is_best_eoe else "")
            )

        rows_processed = 0
        save_checkpoints(
            checkpoint_dir=cfg.checkpoint_dir,
            epoch=epoch + 1,
            next_shard_index=0,
            rows_processed=0,
            shard_size=cfg.shard_size,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler,
            best_val_acc=best_val_acc,
            best_val_loss=best_val_loss,
            early_stopping_counter=early_stopping_counter,
            metrics_history=metrics_history,
            save_best=is_best_eoe,
        )

        if (
            cfg.early_stopping_patience > 0
            and early_stopping_counter >= cfg.early_stopping_patience
        ):
            logger.info(f"Early stopping triggered at end of epoch {epoch}.")
            break

    logger.info(f"Training Complete! Best Validation Accuracy: {best_val_acc:.4f}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Memory-optimized streaming GNN trainer for SemEval-2026 Task 13."
    )
    parser.add_argument("--task", choices=["a", "b", "c"], default="a")
    parser.add_argument("--repo-id", default=HF_DATASET_REPO)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--shard-size", type=int, default=2000)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--grad-accum-steps", type=int, default=1)
    parser.add_argument("--val-batch-size", type=int, default=128)
    parser.add_argument("--val-every-n-shards", type=int, default=5)
    parser.add_argument(
        "--val-samples",
        type=int,
        default=5000,
        help="Validation samples cached in RAM per validation check (0 = full streamed validation).",
    )
    parser.add_argument(
        "--val-shards",
        type=int,
        default=None,
        help="Legacy alias: sets val-samples = val-shards * 500 if provided.",
    )
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--checkpoint-dir", default=str(PACKAGE_ROOT / "checkpoints"))
    parser.add_argument("--log-dir", default=str(PACKAGE_ROOT / "logs"))
    parser.add_argument("--hf-token", default=None)
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--no-prefetch", action="store_true")
    parser.add_argument("--inspect-only", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.inspect_only:
        summary = inspect_checkpoints(Path(args.checkpoint_dir))
        print(summary)
        return

    val_samples = args.val_samples
    if args.val_shards is not None:
        val_samples = args.val_shards * 500

    cfg = TrainConfig(
        task=args.task,
        dataset_repo=args.repo_id,
        num_epochs=args.epochs,
        shard_size=args.shard_size,
        batch_size=args.batch_size,
        grad_accum_steps=args.grad_accum_steps,
        val_batch_size=args.val_batch_size,
        val_every_n_shards=args.val_every_n_shards,
        val_samples=val_samples,
        lr=args.lr,
        early_stopping_patience=args.patience,
        checkpoint_dir=Path(args.checkpoint_dir),
        log_dir=Path(args.log_dir),
        hf_token=args.hf_token,
        use_amp=not args.no_amp,
        prefetch_shards=not args.no_prefetch,
    )
    run_training(cfg)


if __name__ == "__main__":
    main()
