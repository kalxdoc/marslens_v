"""Benchmark MobileNetV2 + 6-layer head throughput and peak VRAM across batch sizes."""

from datetime import datetime, timezone
import json
from pathlib import Path
import time

import torch
import torch.nn as nn
from torchvision.models import mobilenet_v2

BATCH_SIZES = [32, 64, 128, 256]
WARMUP_STEPS = 3
BENCH_STEPS = 20
NUM_CLASSES = 8
HEAD_UNITS = (256, 128, 128, 64, 32, 16)
HEAD_DROPOUTS = (0.3, 0.3, 0.25, 0.2, 0.2, 0.1)
VRAM_HEADROOM_FRACTION = 0.15


def build_model(num_classes: int = NUM_CLASSES) -> nn.Module:
    model = mobilenet_v2(weights=None)
    in_features = model.classifier[1].in_features
    layers: list[nn.Module] = []
    for units, p in zip(HEAD_UNITS, HEAD_DROPOUTS):
        layers.extend([
            nn.Linear(in_features, units),
            nn.BatchNorm1d(units),
            nn.ReLU(inplace=True),
            nn.Dropout(p=p),
        ])
        in_features = units
    layers.append(nn.Linear(in_features, num_classes))
    model.classifier = nn.Sequential(*layers)
    return model


def benchmark_batch_size(batch_size: int, device: torch.device) -> dict:
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)

    model = build_model().to(device)
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    criterion = nn.CrossEntropyLoss()
    scaler = torch.amp.GradScaler("cuda")

    x = torch.randn(batch_size, 3, 224, 224, device=device)
    y = torch.randint(0, NUM_CLASSES, (batch_size,), device=device)

    def step() -> None:
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            logits = model(x)
            loss = criterion(logits, y)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

    for _ in range(WARMUP_STEPS):
        step()
    torch.cuda.synchronize(device)

    t0 = time.perf_counter()
    for _ in range(BENCH_STEPS):
        step()
    torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - t0

    peak_bytes = torch.cuda.max_memory_allocated(device)
    peak_vram_gb = peak_bytes / (1024 ** 3)
    images_per_sec = (batch_size * BENCH_STEPS) / elapsed

    del model, optimizer, criterion, scaler, x, y
    torch.cuda.empty_cache()

    return {
        "batch_size": batch_size,
        "steps": BENCH_STEPS,
        "elapsed_sec": round(elapsed, 4),
        "images_per_sec": round(images_per_sec, 2),
        "peak_vram_gb": round(peak_vram_gb, 3),
    }


def main() -> int:
    assert torch.cuda.is_available(), "CUDA is required for GPU benchmarking."
    device = torch.device("cuda:0")
    props = torch.cuda.get_device_properties(device)
    total_vram_gb = props.total_memory / (1024 ** 3)
    max_allowed_vram_gb = total_vram_gb * (1.0 - VRAM_HEADROOM_FRACTION)

    print(f"GPU: {props.name} | Total VRAM: {total_vram_gb:.2f} GB | Budget (85%): {max_allowed_vram_gb:.2f} GB")
    results: list[dict] = []

    for bs in BATCH_SIZES:
        try:
            res = benchmark_batch_size(bs, device)
            results.append(res)
            print(
                f"Batch {bs:>3d}: {res['images_per_sec']:>8.2f} img/s | "
                f"peak VRAM {res['peak_vram_gb']:.3f} GB | {res['elapsed_sec']:.3f}s"
            )
        except torch.cuda.OutOfMemoryError:
            print(f"Batch {bs:>3d}: OOM - stopping sweep.")
            torch.cuda.empty_cache()
            break

    if not results:
        raise RuntimeError("All batch sizes failed with OOM.")

    within_budget = [r for r in results if r["peak_vram_gb"] <= max_allowed_vram_gb]
    recommended = max(within_budget, key=lambda r: r["batch_size"]) if within_budget else results[0]

    profile = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "gpu": {
            "name": props.name,
            "total_vram_gb": round(total_vram_gb, 2),
            "compute_capability": f"{props.major}.{props.minor}",
            "multi_processor_count": props.multi_processor_count,
        },
        "torch_version": torch.__version__,
        "amp_dtype": "float16",
        "vram_headroom_fraction": VRAM_HEADROOM_FRACTION,
        "recommended_batch_size": recommended["batch_size"],
        "recommended_throughput_img_per_sec": recommended["images_per_sec"],
        "benchmarks": results,
    }

    out_path = Path("cnn/artifacts/gpu_profile.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(profile, indent=2) + "\n", encoding="utf-8")
    print(f"\nRecommended batch size: {recommended['batch_size']} ({recommended['images_per_sec']:.2f} img/s)")
    print(f"Saved profile to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
