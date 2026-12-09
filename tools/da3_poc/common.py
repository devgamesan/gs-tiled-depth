"""Shared settings and resource reporting for the local DA3 experiment."""

import json
import resource
import time
from pathlib import Path

import torch

from gs_tiled_depth.profiling import RunProfiler

VIEWS = 8
RESOLUTION = 504
ALPHA_MIN = 0.5


def start_profile(output: Path, device: torch.device) -> tuple[RunProfiler, float]:
    profiler = RunProfiler(str(device), output)
    profiler.sample_interval_seconds = 0.1
    profiler.start()
    return profiler, time.perf_counter()


def write_report(path: Path, report: dict) -> None:
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


def finish_profile(profiler: RunProfiler, started: float, device: torch.device) -> dict:
    elapsed = time.perf_counter() - started
    return {
        "wall_seconds": elapsed,
        "process_peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
        "nvml_process_peak_vram_bytes": profiler.finish()["process_vram_peak_bytes"],
        "nvml_sample_interval_seconds": profiler.sample_interval_seconds,
        "torch_peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
        "torch_peak_reserved_bytes": torch.cuda.max_memory_reserved(device),
        "torch_version": torch.__version__,
        "gpu": torch.cuda.get_device_name(device),
    }
