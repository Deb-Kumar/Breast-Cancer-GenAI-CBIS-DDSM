"""Reproducibility, deterministic seeding, and environment snapshot utilities."""

from __future__ import annotations

import importlib.metadata
import json
import os
import platform
import random
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import psutil


def set_global_seed(seed: int) -> None:
    """Set deterministic seeds for Python, NumPy, and PyTorch (CPU + CUDA)."""
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)

    import torch

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def resolve_device(prefer_gpu: bool = True):
    """Select CUDA GPU if available and requested, otherwise fall back to CPU."""
    import torch

    if prefer_gpu and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def collect_environment_info(seed: int) -> dict[str, Any]:
    """Capture hardware, OS, Python, PyTorch, and key dependency versions."""
    import torch

    packages = [
        "torch",
        "torchvision",
        "pandas",
        "numpy",
        "pillow",
        "scikit-learn",
        "scipy",
        "matplotlib",
        "seaborn",
        "PyYAML",
        "tqdm",
        "psutil",
        "pytest",
    ]
    pkg_versions: dict[str, str] = {}
    for pkg in packages:
        try:
            pkg_versions[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            pkg_versions[pkg] = "NOT_INSTALLED"

    vm = psutil.virtual_memory()
    gpu_info: dict[str, Any] = {"cuda_available": bool(torch.cuda.is_available())}
    if torch.cuda.is_available():
        idx = torch.cuda.current_device()
        props = torch.cuda.get_device_properties(idx)
        free_b, total_b = torch.cuda.mem_get_info(idx)
        gpu_info.update(
            {
                "device_index": idx,
                "device_name": props.name,
                "cuda_runtime_version": torch.version.cuda,
                "cudnn_version": torch.backends.cudnn.version(),
                "vram_total_mib": round(total_b / (1024**2), 2),
                "vram_free_mib": round(free_b / (1024**2), 2),
                "multi_processor_count": props.multi_processor_count,
            }
        )

    return {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "seed": seed,
        "platform": platform.platform(),
        "python_version": sys.version.split()[0],
        "cpu_count": os.cpu_count(),
        "ram_total_gb": round(vm.total / (1024**3), 2),
        "ram_available_gb": round(vm.available / (1024**3), 2),
        "gpu": gpu_info,
        "packages": pkg_versions,
    }


def save_environment_snapshot(output_path: Path, seed: int) -> dict[str, Any]:
    """Collect and save environment metadata to JSON."""
    info = collect_environment_info(seed=seed)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(info, indent=2), encoding="utf-8")
    return info
