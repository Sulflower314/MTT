"""GPU and FFmpeg capability inspection used by the web and CLI layers.

The module keeps all optional imports lazy.  A machine without NVIDIA drivers,
PyTorch or FFmpeg still receives a stable status dictionary with safe values.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path


def find_ffmpeg() -> str | None:
    """Return an executable FFmpeg path when one is available locally."""
    candidates: list[str] = []
    found = shutil.which("ffmpeg")
    if found:
        return found
    scripts = Path(sys.executable).resolve().parent
    candidates.extend((str(scripts / "ffmpeg.exe"), str(scripts / "ffmpeg")))
    # Windows Python installations commonly keep a sibling Scripts directory.
    candidates.extend((str(scripts.parent / "Scripts" / "ffmpeg.exe"),
                       str(scripts.parent / "Scripts" / "ffmpeg")))
    for candidate in candidates:
        if candidate and Path(candidate).is_file():
            return candidate
    return None


def ffmpeg_available() -> bool:
    return find_ffmpeg() is not None


def _has_encoder(path: str | None, name: str) -> bool:
    if not path:
        return False
    try:
        result = subprocess.run(
            [path, "-hide_banner", "-encoders"],
            capture_output=True,
            text=True,
            timeout=3,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return False
    return result.returncode == 0 and name.lower() in result.stdout.lower()


def nvenc_available() -> bool:
    """Whether both an NVIDIA CUDA device and an FFmpeg NVENC encoder exist."""
    status = _cuda_status()
    return bool(status["available"] and _has_encoder(find_ffmpeg(), "h264_nvenc"))


def _cuda_status() -> dict:
    status = {
        "available": False,
        "name": None,
        "gpu_util": 0.0,
        "encoder_util": 0.0,
        "decoder_util": 0.0,
        "memory_used_mb": 0.0,
        "memory_total_mb": 0.0,
        "power_w": 0.0,
        "power_limit_w": 0.0,
        "temperature_c": 0,
    }
    torch_available = False
    try:
        import torch
        torch_available = bool(torch.cuda.is_available())
    except Exception:
        torch = None
    status["available"] = torch_available
    try:
        if torch_available:
            index = torch.cuda.current_device()
            status["name"] = str(torch.cuda.get_device_name(index))
            props = torch.cuda.get_device_properties(index)
            status["memory_total_mb"] = round(float(props.total_memory) / 1048576, 1)
            allocated = float(torch.cuda.memory_allocated(index)) / 1048576
            if allocated:
                status["memory_used_mb"] = round(allocated, 1)
    except Exception:
        pass

    try:
        import pynvml
        pynvml.nvmlInit()
        try:
            handle = pynvml.nvmlDeviceGetHandleByIndex(0)
            status["available"] = True
            status["name"] = pynvml.nvmlDeviceGetName(handle).decode(errors="replace") \
                if isinstance(pynvml.nvmlDeviceGetName(handle), bytes) else str(pynvml.nvmlDeviceGetName(handle))
            memory = pynvml.nvmlDeviceGetMemoryInfo(handle)
            status["memory_used_mb"] = round(memory.used / 1048576, 1)
            status["memory_total_mb"] = round(memory.total / 1048576, 1)
            try:
                status["gpu_util"] = float(pynvml.nvmlDeviceGetUtilizationRates(handle).gpu)
            except Exception:
                pass
            try:
                status["encoder_util"] = float(pynvml.nvmlDeviceGetEncoderUtilization(handle)[0])
            except Exception:
                pass
            try:
                status["decoder_util"] = float(pynvml.nvmlDeviceGetDecoderUtilization(handle)[0])
            except Exception:
                pass
            try:
                status["power_w"] = round(float(pynvml.nvmlDeviceGetPowerUsage(handle)) / 1000, 1)
            except Exception:
                pass
            try:
                status["power_limit_w"] = round(float(pynvml.nvmlDeviceGetEnforcedPowerLimit(handle)) / 1000, 1)
            except Exception:
                pass
            try:
                status["temperature_c"] = int(pynvml.nvmlDeviceGetTemperature(
                    handle, pynvml.NVML_TEMPERATURE_GPU))
            except Exception:
                pass
        finally:
            try:
                pynvml.nvmlShutdown()
            except Exception:
                pass
    except Exception:
        pass
    return status


def query_gpu_status() -> dict:
    """Return the complete stable status object required by the web contract."""
    ffmpeg = find_ffmpeg()
    cuda = _cuda_status()
    has_nvenc = bool(cuda["available"] and _has_encoder(ffmpeg, "h264_nvenc"))
    return {
        "cuda_available": bool(cuda["available"]),
        "recommended_mode": "hybrid" if cuda["available"] else "cpu",
        "nvenc_available": has_nvenc,
        "ffmpeg_available": ffmpeg is not None,
        "gpu": cuda,
    }


__all__ = ["find_ffmpeg", "ffmpeg_available", "nvenc_available", "query_gpu_status"]
