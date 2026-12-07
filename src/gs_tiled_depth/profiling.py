"""Optional process and device profiling for reconstruction runs."""

from __future__ import annotations

import os
import subprocess
import threading
from pathlib import Path


def _process_memory() -> dict[str, int | None]:
    values: dict[str, int | None] = {"rss_bytes": None, "pss_bytes": None}
    try:
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith("VmRSS:"):
                values["rss_bytes"] = int(line.split()[1]) * 1024
                break
        for line in Path("/proc/self/smaps_rollup").read_text().splitlines():
            if line.startswith("Pss:"):
                values["pss_bytes"] = int(line.split()[1]) * 1024
                break
    except OSError:
        pass
    return values


def _process_io() -> dict[str, int | None]:
    try:
        values = {}
        for line in Path("/proc/self/io").read_text().splitlines():
            name, value = line.split(":", 1)
            if name in {"read_bytes", "write_bytes"}:
                values[name] = int(value)
        return values
    except (OSError, ValueError):
        return {"read_bytes": None, "write_bytes": None}


class RunProfiler:
    """Collect opt-in stage measurements and sampled process VRAM."""

    def __init__(self, device: str, checkpoint_dir: Path):
        self.device = device
        self.checkpoint_dir = checkpoint_dir
        self.stages: dict[str, dict] = {}
        self.gpu_peak_memory_bytes = 0
        self.gpu_peak_memory_scope = "tile"
        self.sample_interval_seconds = 0.5
        self._process_vram_peak = 0
        self._last_io = _process_io()
        self._active_stage = "initialization"
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        self._thread = threading.Thread(target=self._sample_vram, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=3)

    def _sample_vram(self) -> None:
        while not self._stop.is_set():
            try:
                result = subprocess.run(
                    [
                        "nvidia-smi",
                        "--query-compute-apps=pid,used_gpu_memory",
                        "--format=csv,noheader,nounits",
                    ],
                    capture_output=True,
                    check=True,
                    text=True,
                    timeout=2,
                )
                process_memory_mib = 0
                for line in result.stdout.splitlines():
                    pid, memory_mib = (part.strip() for part in line.split(",", 1))
                    if int(pid) == os.getpid():
                        process_memory_mib += int(memory_mib)
                self._process_vram_peak = max(
                    self._process_vram_peak, process_memory_mib * 1024 * 1024
                )
            except (OSError, ValueError, subprocess.SubprocessError):
                pass
            memory = _process_memory()
            with self._lock:
                stage = self._stage_metrics(self._active_stage)
                if memory["rss_bytes"] is not None:
                    stage["rss_sampled_peak_bytes"] = max(
                        stage["rss_sampled_peak_bytes"] or 0, memory["rss_bytes"]
                    )
                if memory["pss_bytes"] is not None:
                    stage["pss_sampled_peak_bytes"] = max(
                        stage["pss_sampled_peak_bytes"] or 0, memory["pss_bytes"]
                    )
                self._add_io_delta(stage, _process_io())
            self._stop.wait(self.sample_interval_seconds)

    def _stage_metrics(self, name: str) -> dict:
        return self.stages.setdefault(
            name,
            {
                "elapsed_seconds": 0.0,
                "rss_sampled_peak_bytes": None,
                "pss_sampled_peak_bytes": None,
                "disk_read_bytes": 0,
                "disk_write_bytes": 0,
            },
        )

    def set_stage(self, name: str) -> None:
        with self._lock:
            self._active_stage = name

    def _add_io_delta(self, stage: dict, io: dict[str, int | None]) -> None:
        if io["read_bytes"] is None:
            return
        for source, target in (
            ("read_bytes", "disk_read_bytes"),
            ("write_bytes", "disk_write_bytes"),
        ):
            if io[source] is not None and self._last_io[source] is not None:
                stage[target] += max(0, io[source] - self._last_io[source])
        self._last_io = io

    def record(self, name: str, elapsed_seconds: float) -> None:
        with self._lock:
            stage = self._stage_metrics(name)
        stage["elapsed_seconds"] += elapsed_seconds
        memory = _process_memory()
        with self._lock:
            if memory["rss_bytes"] is not None:
                stage["rss_sampled_peak_bytes"] = max(
                    stage["rss_sampled_peak_bytes"] or 0, memory["rss_bytes"]
                )
            if memory["pss_bytes"] is not None:
                stage["pss_sampled_peak_bytes"] = max(
                    stage["pss_sampled_peak_bytes"] or 0, memory["pss_bytes"]
                )
        with self._lock:
            self._add_io_delta(stage, _process_io())

    def finish(self) -> dict:
        self.stop()
        return {
            "enabled": True,
            "stage_metrics": self.stages,
            "process_vram_peak_bytes": self._process_vram_peak or None,
            "process_vram_source": "nvidia-smi compute-apps query backed by NVML",
            "process_vram_sample_interval_seconds": self.sample_interval_seconds,
            "process_memory_source": (
                "/proc/self/status VmRSS and /proc/self/smaps_rollup Pss, sampled at stage "
                "boundaries and periodically"
            ),
            "process_io_source": (
                "/proc/self/io read_bytes and write_bytes, sampled at stage boundaries and "
                "periodically"
            ),
            "cuda_event_elapsed_seconds": self.stages.get("cuda_event_elapsed", {}).get(
                "elapsed_seconds", 0.0
            ),
            "first_rasterization_host_call_seconds": self.stages.get(
                "first_rasterization_host_call", {}
            ).get("elapsed_seconds", 0.0),
            "first_rasterization_cuda_event_seconds": self.stages.get(
                "first_rasterization_cuda_event", {}
            ).get("elapsed_seconds", 0.0),
            "gpu_peak_memory_bytes": self.gpu_peak_memory_bytes,
            "gpu_peak_memory_scope": self.gpu_peak_memory_scope,
            "cuda_timing_method": "CUDA events around each gsplat rasterization call",
            "cuda_synchronization_seconds": self.stages.get("cuda_event_synchronization", {}).get(
                "elapsed_seconds", 0.0
            ),
            "cuda_synchronization_note": (
                "Depth tensor copies to CPU synchronize CUDA work per view. The first "
                "rasterization event may include stream idle time while gsplat compiles its "
                "extension. Its host-call and event times are reported separately."
            ),
            "checkpoint_bytes": sum(
                path.stat().st_size for path in self.checkpoint_dir.rglob("*") if path.is_file()
            ),
        }
