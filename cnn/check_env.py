"""Verify native Windows 11 + PyTorch CUDA environment and run a basic GPU matmul check."""

from pathlib import Path
import platform
import shutil
import subprocess
import sys
import time

import onnxruntime
import torch
import torchvision

MIN_DISK_GB = 10.0


def main() -> int:
    cwd = Path.cwd()
    free_gb = shutil.disk_usage(cwd).free / (1024 ** 3)

    print("=== Environment Check ===")
    print(f"OS: {platform.platform()}")
    print(f"CWD: {cwd}")
    print(f"Free disk space: {free_gb:.2f} GB (minimum required: {MIN_DISK_GB:.2f} GB)")

    print("\n=== nvidia-smi ===")
    smi = subprocess.run(["nvidia-smi"], capture_output=True, text=True, check=False)
    if smi.returncode == 0:
        print(smi.stdout.strip())
    else:
        print(f"nvidia-smi failed (exit {smi.returncode}): {smi.stderr.strip()}")

    print("\n=== Python & Packages ===")
    print(f"Python: {sys.version.split()[0]} ({sys.version})")
    print(f"torch: {torch.__version__}")
    print(f"torchvision: {torchvision.__version__}")
    print(f"onnxruntime: {onnxruntime.__version__}")

    cuda_ok = torch.cuda.is_available()
    print(f"torch.cuda.is_available(): {cuda_ok}")

    if not cuda_ok:
        print("ERROR: CUDA is not available.", file=sys.stderr)
        return 1

    if free_gb < MIN_DISK_GB:
        print(f"ERROR: Free disk space {free_gb:.2f} GB is below {MIN_DISK_GB:.2f} GB.", file=sys.stderr)
        return 1

    props = torch.cuda.get_device_properties(0)
    vram_gb = props.total_memory / (1024 ** 3)
    print(f"GPU device 0: {torch.cuda.get_device_name(0)}")
    print(f"Total VRAM: {vram_gb:.2f} GB")

    print("\n=== 4096x4096 Matmul Benchmark ===")
    a_cpu = torch.randn(4096, 4096, dtype=torch.float32)
    b_cpu = torch.randn(4096, 4096, dtype=torch.float32)

    t0 = time.perf_counter()
    _ = torch.matmul(a_cpu, b_cpu)
    cpu_ms = (time.perf_counter() - t0) * 1000.0

    a_gpu = a_cpu.to("cuda")
    b_gpu = b_cpu.to("cuda")
    # Warm up cuBLAS before timing.
    _ = torch.matmul(a_gpu, b_gpu)
    torch.cuda.synchronize()

    t0 = time.perf_counter()
    _ = torch.matmul(a_gpu, b_gpu)
    torch.cuda.synchronize()
    gpu_ms = (time.perf_counter() - t0) * 1000.0

    print(f"CPU 4096x4096 matmul:  {cpu_ms:.2f} ms")
    print(f"CUDA 4096x4096 matmul: {gpu_ms:.2f} ms")
    print(f"Speedup: {cpu_ms / gpu_ms:.1f}x")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
