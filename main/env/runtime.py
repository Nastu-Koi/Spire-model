"""Explicit resource controls and reproducibility manifest."""

import faulthandler
import importlib.metadata
import os
import platform
import signal

import torch

GPU_BUDGET_CAP = 84 * 1024**3
GPU_RESERVE = 8 * 1024**3


def gpu_budget(free):
    """The bytes a process may allocate on a GPU with `free` bytes free: at most the cap,
    and the reserve left for the desktop and the process's memory outside the allocator."""
    budget = min(GPU_BUDGET_CAP, free - GPU_RESERVE)
    if budget <= 0:
        raise RuntimeError("Insufficient free GPU memory after 8 GiB reserve")
    return budget


def configure_runtime(device, *, threads=4):
    if hasattr(signal, "SIGUSR1"):
        try:
            faulthandler.register(signal.SIGUSR1, all_threads=True, chain=False)
        except (OSError, RuntimeError, ValueError):
            pass
    torch.set_num_threads(threads)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    world = int(os.environ.get("WORLD_SIZE", 1))
    # Avoid Eager fallbacks across token buckets and fork-induced deadlocks under CUDA/NCCL.
    if hasattr(torch, "_dynamo") and hasattr(torch._dynamo, "config"):
        torch._dynamo.config.recompile_limit = max(32, getattr(torch._dynamo.config, "recompile_limit", 8))
    try:
        torch.fx.experimental._config.use_duck_shape = False
    except AttributeError:
        pass
    try:
        if world > 1:
            rank = os.environ.get("RANK", "0")
            os.environ.setdefault("TRITON_CACHE_DIR", f"/tmp/triton_spire_r{rank}")
            os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", f"/tmp/torchinductor_spire_r{rank}")
            torch._inductor.config.compile_threads = 1
        torch._inductor.config.worker_start_method = "subprocess"
    except AttributeError:
        pass
    manifest = {
        "python": platform.python_version(),
        "torch": str(torch.__version__),
        "device": str(device),
        "cuda_build": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
    }
    for package in ("accelerate", "numpy", "triton"):
        try:
            manifest[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            pass
    if str(device).startswith("cuda"):
        if not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA unavailable; use --device cpu for small validation runs"
            )
        device = torch.device(device)
        if device.index is None and world > 1 and "LOCAL_RANK" in os.environ:
            local = int(os.environ["LOCAL_RANK"])
            torch.cuda.set_device(local)
            device = local
        else:
            device = (
                device.index if device.index is not None else torch.cuda.current_device()
            )
        free, total = torch.cuda.mem_get_info(device)
        budget = gpu_budget(free)
        torch.cuda.set_per_process_memory_fraction(budget / total, device)
        manifest.update(
            gpu=torch.cuda.get_device_name(device),
            capability=torch.cuda.get_device_capability(device),
            gpu_budget_bytes=budget,
        )
    return manifest
