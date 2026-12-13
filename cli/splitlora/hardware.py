"""Detect what this machine can offer: backend (mlx / cuda / cpu) and usable memory."""

from __future__ import annotations

import importlib.util
import os
import platform
import shutil
import socket
import subprocess

GiB = 2**30

# Usable fraction of physical memory. Mac: Metal caps the GPU working set below physical RAM
# (12 of 16 GiB is the assumption used in memory_calculator.py). CUDA: 15 of 16 GiB on a T4.
MAC_USABLE_FRACTION = 0.75
CUDA_USABLE_FRACTION = 0.94
CPU_USABLE_FRACTION = 0.6


def _run(cmd: list[str]) -> str:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=5).stdout.strip()
    except Exception:
        return ""


def _total_ram_bytes() -> int:
    if platform.system() == "Darwin":
        out = _run(["sysctl", "-n", "hw.memsize"])
        return int(out) if out.isdigit() else 0
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemTotal:"):
                    return int(line.split()[1]) * 1024
    except OSError:
        pass
    return 0


def _mac_chip() -> str:
    return _run(["sysctl", "-n", "machdep.cpu.brand_string"]) or "Apple Silicon"


def _cuda_gpus() -> list[dict]:
    """Return [{'name', 'mem_bytes'}] using nvidia-smi (no torch import needed)."""
    if not shutil.which("nvidia-smi"):
        return []
    out = _run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"])
    gpus = []
    for line in out.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) == 2 and parts[1].isdigit():
            gpus.append({"name": parts[0], "mem_bytes": int(parts[1]) * 2**20})
    return gpus


def detect() -> dict:
    """Describe this machine. Override with SPLITLORA_FAKE_HW='backend:mem_gib:label' for demos and tests."""
    fake = os.environ.get("SPLITLORA_FAKE_HW")
    if fake:
        backend, mem, label = (fake.split(":", 2) + ["", "", ""])[:3]
        return {
            "hostname": socket.gethostname(),
            "backend": backend,
            "label": label or backend,
            "devices": 1,
            "total_gib": float(mem),
            "usable_gib": float(mem),
            "dtype": {"mlx": "bfloat16", "mps": "bfloat16", "cuda": "float16"}.get(backend, "float32"),
            "device": {"mlx": "mps", "mps": "mps", "cuda": "cuda"}.get(backend, "cpu"),
        }

    system, machine = platform.system(), platform.machine()
    gpus = _cuda_gpus()
    if gpus:
        total = sum(g["mem_bytes"] for g in gpus)
        names = {g["name"] for g in gpus}
        label = f"{len(gpus)}× {names.pop()}" if len(names) == 1 else ", ".join(g["name"] for g in gpus)
        return {
            "hostname": socket.gethostname(),
            "backend": "cuda",
            "label": label,
            "devices": len(gpus),
            "total_gib": round(total / GiB, 1),
            "usable_gib": round(total * CUDA_USABLE_FRACTION / GiB, 1),
            "dtype": "float16",
            "device": "cuda",
        }
    ram = _total_ram_bytes()
    if system == "Darwin" and machine == "arm64":
        has_mlx = importlib.util.find_spec("mlx") is not None
        return {
            "hostname": socket.gethostname(),
            "backend": "mlx" if has_mlx else "mps",
            "label": f"{_mac_chip()} · {round(ram / GiB)} GB",
            "devices": 1,
            "total_gib": round(ram / GiB, 1),
            "usable_gib": round(ram * MAC_USABLE_FRACTION / GiB, 1),
            "dtype": "bfloat16",
            "device": "mps",
        }
    return {
        "hostname": socket.gethostname(),
        "backend": "cpu",
        "label": f"{machine} CPU · {round(ram / GiB)} GB",
        "devices": 1,
        "total_gib": round(ram / GiB, 1),
        "usable_gib": round(ram * CPU_USABLE_FRACTION / GiB, 1),
        "dtype": "float32",
        "device": "cpu",
    }
