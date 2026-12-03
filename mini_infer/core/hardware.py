"""Hardware detection and auto-tuning for consumer laptop GPUs (e.g. RTX 4060 8 GB + 16 GB RAM)."""

from __future__ import annotations

import os
import platform
from dataclasses import dataclass

import torch

try:
    import psutil  # type: ignore

    _PSUTIL_AVAILABLE = True
except ImportError:
    _PSUTIL_AVAILABLE = False


@dataclass(slots=True)
class HardwareProfile:
    """Live snapshot of CPU, system RAM, and GPU VRAM resources."""

    cpu_name: str
    cpu_cores: int
    cpu_percent: float
    ram_total_mb: float
    ram_available_mb: float
    gpu_name: str
    gpu_vram_total_mb: float
    gpu_vram_free_mb: float
    cuda_available: bool
    is_constrained_gpu: bool  # True when VRAM <= 8.5 GB (e.g., RTX 4060 Laptop 8 GB)


def probe_hardware(device: str = "cuda:0") -> HardwareProfile:
    """Probe CPU, system RAM, and CUDA GPU memory without throwing if GPU/psutil is absent."""
    cpu_name = platform.processor() or "Ryzen / x86_64 CPU"
    cpu_cores = os.cpu_count() or 8

    if _PSUTIL_AVAILABLE:
        vm = psutil.virtual_memory()
        ram_total_mb = vm.total / (1024 * 1024)
        ram_available_mb = vm.available / (1024 * 1024)
        cpu_percent = float(psutil.cpu_percent(interval=None))
    else:
        ram_total_mb = 16384.0
        ram_available_mb = 8192.0
        cpu_percent = 0.0

    cuda_available = torch.cuda.is_available() and device.startswith("cuda")
    if cuda_available:
        try:
            dev_idx = int(device.split(":")[1]) if ":" in device else 0
            props = torch.cuda.get_device_properties(dev_idx)
            free_bytes, total_bytes = torch.cuda.mem_get_info(dev_idx)
            gpu_name = props.name
            gpu_vram_total_mb = total_bytes / (1024 * 1024)
            gpu_vram_free_mb = free_bytes / (1024 * 1024)
        except Exception:
            gpu_name = "CUDA GPU (unavailable)"
            gpu_vram_total_mb = 0.0
            gpu_vram_free_mb = 0.0
            cuda_available = False
    else:
        gpu_name = "CPU / Dry-Run"
        gpu_vram_total_mb = 0.0
        gpu_vram_free_mb = 0.0

    is_constrained_gpu = cuda_available and gpu_vram_total_mb <= 8704.0
    return HardwareProfile(
        cpu_name=cpu_name,
        cpu_cores=cpu_cores,
        cpu_percent=cpu_percent,
        ram_total_mb=round(ram_total_mb, 1),
        ram_available_mb=round(ram_available_mb, 1),
        gpu_name=gpu_name,
        gpu_vram_total_mb=round(gpu_vram_total_mb, 1),
        gpu_vram_free_mb=round(gpu_vram_free_mb, 1),
        cuda_available=cuda_available,
        is_constrained_gpu=is_constrained_gpu,
    )


def kv_block_size_bytes(
    num_hidden_layers: int,
    block_size: int,
    num_kv_heads: int,
    head_dim: int,
    dtype: str = "float16",
) -> int:
    """Compute bytes required for one physical KV cache block (K + V across all layers)."""
    dtype_bytes = 4 if dtype == "float32" else 2
    return 2 * num_hidden_layers * block_size * num_kv_heads * head_dim * dtype_bytes


def recommend_gpu_blocks(
    free_vram_mb: float,
    num_hidden_layers: int,
    block_size: int,
    num_kv_heads: int,
    head_dim: int,
    dtype: str = "float16",
    model_weights_mb: float = 0.0,
    safety_margin_mb: float = 640.0,
    kv_fraction: float = 0.65,
    min_blocks: int = 8,
    max_blocks: int = 512,
) -> int:
    """
    Compute a safe `num_gpu_blocks` for 8 GB VRAM laptops (e.g. RTX 4060 Laptop).

    Reserves `safety_margin_mb` for Windows WDDM + PyTorch activations + CUDA graphs,
    then allocates `kv_fraction` of remaining VRAM to the paged KV block pool.
    """
    usable_mb = max(0.0, free_vram_mb - model_weights_mb - safety_margin_mb) * kv_fraction
    block_bytes = kv_block_size_bytes(num_hidden_layers, block_size, num_kv_heads, head_dim, dtype)
    if block_bytes <= 0:
        return min_blocks
    blocks = int((usable_mb * 1024 * 1024) // block_bytes)
    return max(min_blocks, min(max_blocks, blocks))


def recommend_cpu_swap_blocks(
    ram_available_mb: float,
    num_hidden_layers: int,
    block_size: int,
    num_kv_heads: int,
    head_dim: int,
    dtype: str = "float16",
    ram_fraction: float = 0.25,
    max_swap_mb: float = 3072.0,
) -> int:
    """Cap CPU KV-swap blocks so a 16 GB RAM laptop never thrashes the OS pagefile."""
    budget_mb = min(max_swap_mb, max(256.0, ram_available_mb * ram_fraction))
    block_bytes = kv_block_size_bytes(num_hidden_layers, block_size, num_kv_heads, head_dim, dtype)
    if block_bytes <= 0:
        return 32
    return max(16, int((budget_mb * 1024 * 1024) // block_bytes))
