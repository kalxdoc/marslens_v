"""Two-stage PyTorch training CLI for MarsLens (native Windows 11 + CUDA)."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import random
import sys
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn

# Ensure cnn/src is importable regardless of current working directory
SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from data import create_dataloaders, load_class_weights, resolve_repo_root  # noqa: E402
from model import MarsLensNet, build_loss_fn  # noqa: E402


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def read_default_batch_size(artifacts_dir: Path, fallback: int = 128) -> int:
    profile_path = artifacts_dir / "gpu_profile.json"
    if profile_path.is_file():
        try:
            data = json.loads(profile_path.read_text(encoding="utf-8"))
            bs = int(data.get("recommended_batch_size", fallback))
            if bs > 0:
                return bs
        except (ValueError, KeyError, json.JSONDecodeError):
            pass
    return fallback


def compute_batch_correct(
    logits: torch.Tensor,
    targets: torch.Tensor,
    mode: str,
) -> int:
    if mode == "binary_crater":
        preds = (torch.sigmoid(logits.squeeze(1)) >= 0.5).long()
        return int((preds == targets.long()).sum().item())
    preds = logits.argmax(dim=1)
    return int((preds == targets).sum().item())


def run_epoch(
    model: MarsLensNet,
    loader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    device: torch.device,
    mode: str,
    optimizer: torch.optim.Optimizer | None = None,
    scaler: torch.amp.GradScaler | None = None,
) -> tuple[float, float]:
    is_train = optimizer is not None
    model.train(is_train)

    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    ctx = torch.enable_grad() if is_train else torch.no_grad()
    with ctx:
        for images, targets in loader:
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            batch_size = images.size(0)

            if is_train:
                optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast("cuda", dtype=torch.float16):
                logits = model(images)
                if mode == "binary_crater":
                    loss = criterion(logits.squeeze(1), targets)
                else:
                    loss = criterion(logits, targets)

            if is_train:
                assert scaler is not None
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()

            total_loss += float(loss.item()) * batch_size
            total_correct += compute_batch_correct(logits.detach(), targets, mode)
            total_samples += batch_size

    avg_loss = total_loss / max(total_samples, 1)
    avg_acc = total_correct / max(total_samples, 1)
    return avg_loss, avg_acc


def save_checkpoint(
    path: Path,
    model: MarsLensNet,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.ReduceLROnPlateau,
    scaler: torch.amp.GradScaler,
    stage: int,
    epoch: int,
    best_val_loss: float,
    patience_counter: int,
    history: list[dict[str, Any]],
    mode: str,
    num_classes: int,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "stage": stage,
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "scaler_state_dict": scaler.state_dict(),
            "best_val_loss": best_val_loss,
            "patience_counter": patience_counter,
            "history": history,
            "mode": mode,
            "num_classes": num_classes,
        },
        path,
    )


def write_history(
    history_path: Path,
    args: argparse.Namespace,
    batch_size: int,
    best_val_loss: float,
    epochs_log: list[dict[str, Any]],
    gpu_name: str,
) -> None:
    payload = {
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "gpu": gpu_name,
        "mode": args.mode,
        "dev_subset": bool(args.dev_subset),
        "smoke_test": bool(args.smoke_test),
        "batch_size": batch_size,
        "best_val_loss": round(best_val_loss, 6) if best_val_loss < float("inf") else None,
        "epochs": epochs_log,
    }
    history_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train MarsLens MobileNetV2 classifier.")
    parser.add_argument(
        "--mode",
        choices=["multiclass", "binary_crater"],
        default="multiclass",
        help="Classification mode (default: multiclass).",
    )
    parser.add_argument(
        "--dev-subset",
        action="store_true",
        help="Train on manifest_dev.csv instead of manifest_full.csv.",
    )
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Quick verification run: 2,000 train images, 1 epoch per stage.",
    )
    parser.add_argument("--epochs-stage1", type=int, default=15)
    parser.add_argument("--epochs-stage2", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume training from cnn/artifacts/checkpoints/latest.pt.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    assert torch.cuda.is_available(), (
        "CUDA is not available. Training must run on the NVIDIA GPU."
    )
    device = torch.device("cuda:0")
    gpu_name = torch.cuda.get_device_name(device)
    print(f"Active GPU: {gpu_name} (CUDA {torch.version.cuda}, PyTorch {torch.__version__})")

    set_seed(args.seed)
    repo_root = resolve_repo_root()
    artifacts_dir = repo_root / "cnn" / "artifacts"
    checkpoints_dir = artifacts_dir / "checkpoints"
    checkpoints_dir.mkdir(parents=True, exist_ok=True)
    best_model_path = artifacts_dir / "marslens.pt"
    history_path = artifacts_dir / "history.json"
    latest_ckpt_path = checkpoints_dir / "latest.pt"

    batch_size = args.batch_size or read_default_batch_size(artifacts_dir)
    epochs_stage1 = 1 if args.smoke_test else args.epochs_stage1
    epochs_stage2 = 1 if args.smoke_test else args.epochs_stage2

    _, _, id_to_name = load_class_weights(artifacts_dir, mode=args.mode)
    num_classes = len(id_to_name)

    print(
        f"Config | mode={args.mode} | dev_subset={args.dev_subset} | "
        f"smoke_test={args.smoke_test} | batch_size={batch_size} | "
        f"stage1_epochs={epochs_stage1} | stage2_epochs={epochs_stage2}"
    )

    loaders = create_dataloaders(
        repo_root=repo_root,
        dev_subset=args.dev_subset,
        smoke_test=args.smoke_test,
        smoke_train_limit=2000,
        batch_size=batch_size,
        mode=args.mode,
        num_workers=args.num_workers,
        seed=args.seed,
    )
    print(
        f"Dataset sizes | train={len(loaders['train'].dataset):,} | "
        f"val={len(loaders['val'].dataset):,} | test={len(loaders['test'].dataset):,}"
    )

    model = MarsLensNet(mode=args.mode, num_classes=num_classes, pretrained=True).to(device)
    criterion = build_loss_fn(mode=args.mode, artifacts_dir=artifacts_dir, device=device)
    scaler = torch.amp.GradScaler("cuda")

    best_val_loss = float("inf")
    history: list[dict[str, Any]] = []
    resume_stage = 1
    resume_epoch = 0
    resume_ckpt: dict[str, Any] | None = None

    if args.resume and latest_ckpt_path.is_file():
        resume_ckpt = torch.load(latest_ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(resume_ckpt["model_state_dict"])
        scaler.load_state_dict(resume_ckpt["scaler_state_dict"])
        best_val_loss = float(resume_ckpt["best_val_loss"])
        history = list(resume_ckpt["history"])
        resume_stage = int(resume_ckpt["stage"])
        resume_epoch = int(resume_ckpt["epoch"])
        print(f"Resuming from {latest_ckpt_path} (stage={resume_stage}, epoch={resume_epoch})")

    stages = [
        {
            "stage": 1,
            "name": "Stage 1 (Frozen Backbone)",
            "epochs": epochs_stage1,
            "lr": 1e-3,
            "opt_cls": torch.optim.AdamW,
        },
        {
            "stage": 2,
            "name": "Stage 2 (Fine-Tune Last ~30 Layers)",
            "epochs": epochs_stage2,
            "lr": 1e-5,
            "opt_cls": torch.optim.Adam,
        },
    ]

    for st in stages:
        stage_num = st["stage"]
        if stage_num < resume_stage:
            continue
        if st["epochs"] <= 0:
            continue

        if stage_num == 1:
            model.freeze_backbone()
        else:
            if resume_ckpt is None and best_model_path.is_file():
                best_blob = torch.load(best_model_path, map_location=device, weights_only=False)
                model.load_state_dict(best_blob["model_state_dict"])
            unfrozen = model.unfreeze_last_layers(30)
            print(f"\nUnfroze {unfrozen} backbone leaf modules (BatchNorm2d kept in eval()).")

        trainable_p, total_p = model.count_parameters()
        print(f"\n=== {st['name']} | trainable params: {trainable_p:,} / {total_p:,} ===")

        optimizer = st["opt_cls"](
            filter(lambda p: p.requires_grad, model.parameters()),
            lr=st["lr"],
        )
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=0.5, patience=2
        )

        start_epoch = 1
        patience_counter = 0
        if resume_ckpt is not None and resume_stage == stage_num:
            optimizer.load_state_dict(resume_ckpt["optimizer_state_dict"])
            scheduler.load_state_dict(resume_ckpt["scheduler_state_dict"])
            patience_counter = int(resume_ckpt["patience_counter"])
            start_epoch = resume_epoch + 1
            resume_ckpt = None

        early_stop_patience = 5
        for epoch in range(start_epoch, st["epochs"] + 1):
            torch.cuda.reset_peak_memory_stats(device)
            t0 = time.perf_counter()

            train_loss, train_acc = run_epoch(
                model=model,
                loader=loaders["train"],
                criterion=criterion,
                device=device,
                mode=args.mode,
                optimizer=optimizer,
                scaler=scaler,
            )
            val_loss, val_acc = run_epoch(
                model=model,
                loader=loaders["val"],
                criterion=criterion,
                device=device,
                mode=args.mode,
            )

            torch.cuda.synchronize(device)
            epoch_sec = time.perf_counter() - t0
            peak_vram_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
            current_lr = float(optimizer.param_groups[0]["lr"])

            scheduler.step(val_loss)

            improved = val_loss < best_val_loss
            if improved:
                best_val_loss = val_loss
                patience_counter = 0
                torch.save(
                    {
                        "model_state_dict": model.state_dict(),
                        "mode": args.mode,
                        "num_classes": num_classes,
                        "val_loss": val_loss,
                        "val_acc": val_acc,
                        "stage": stage_num,
                        "epoch": epoch,
                    },
                    best_model_path,
                )
            else:
                patience_counter += 1

            record = {
                "stage": stage_num,
                "epoch": epoch,
                "train_loss": round(train_loss, 6),
                "train_acc": round(train_acc, 6),
                "val_loss": round(val_loss, 6),
                "val_acc": round(val_acc, 6),
                "lr": current_lr,
                "epoch_sec": round(epoch_sec, 2),
                "peak_vram_gb": round(peak_vram_gb, 3),
                "is_best": improved,
            }
            history.append(record)
            write_history(history_path, args, batch_size, best_val_loss, history, gpu_name)

            epoch_ckpt = checkpoints_dir / f"stage{stage_num}_epoch{epoch:02d}.pt"
            for ckpt_target in (epoch_ckpt, latest_ckpt_path):
                save_checkpoint(
                    path=ckpt_target,
                    model=model,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    scaler=scaler,
                    stage=stage_num,
                    epoch=epoch,
                    best_val_loss=best_val_loss,
                    patience_counter=patience_counter,
                    history=history,
                    mode=args.mode,
                    num_classes=num_classes,
                )

            mark = " *" if improved else ""
            print(
                f"Stage {stage_num} Epoch {epoch:02d}/{st['epochs']:02d} | "
                f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} | "
                f"val_loss={val_loss:.4f} val_acc={val_acc:.4f} | "
                f"lr={current_lr:.2e} | {epoch_sec:.2f}s/epoch | "
                f"peak_vram={peak_vram_gb:.3f} GB{mark}"
            )

            if patience_counter >= early_stop_patience:
                print(
                    f"EarlyStopping triggered in Stage {stage_num} "
                    f"(no val_loss improvement for {early_stop_patience} epochs)."
                )
                break

    print(f"\nTraining complete. Best val_loss={best_val_loss:.4f}")
    print(f"Best weights saved to: {best_model_path}")
    print(f"History saved to:      {history_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
