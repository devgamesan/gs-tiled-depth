"""Optional process and device profiling for reconstruction runs."""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
import threading
import time
from pathlib import Path

import torch

from .console import log


def _proc_values(path: str, fields: dict[str, str], *, scale: int = 1) -> dict:
    values = dict.fromkeys(fields.values())
    try:
        for line in Path(path).read_text().splitlines():
            name, _, value = line.partition(":")
            if name in fields:
                values[fields[name]] = int(value.split()[0]) * scale
    except (OSError, ValueError, IndexError):
        pass
    return values


def _process_memory() -> dict:
    return _proc_values(
        "/proc/self/status", {"VmRSS": "rss_bytes", "VmHWM": "rss_high_water_bytes"}, scale=1024
    )


def _process_io() -> dict:
    return _proc_values("/proc/self/io", {"read_bytes": "read_bytes", "write_bytes": "write_bytes"})


def _process_vram(uuid: str, pid: int) -> int | None:
    try:
        result = subprocess.run(
            [
                "nvidia-smi",
                "--query-compute-apps=gpu_uuid,pid,used_gpu_memory",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            check=True,
            text=True,
            timeout=2,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    readings = []
    for line in result.stdout.splitlines():
        gpu, _, fields = line.partition(",")
        process, _, memory = fields.partition(",")
        if gpu.strip() == uuid and process.strip() == str(pid):
            try:
                readings.append(int(memory.strip()) * 1024**2)
            except ValueError:
                return None
    # A missing process row can also mean the driver cannot report the process.
    return sum(readings) if readings else None


_PEAK_FIELDS = {
    "rss_bytes": "rss_sampled_peak_bytes",
    "pss_bytes": "pss_sampled_peak_bytes",
    "process_vram_bytes": "process_vram_sampled_peak_bytes",
    "pytorch_allocated_bytes": "pytorch_allocated_sampled_peak_bytes",
    "pytorch_reserved_bytes": "pytorch_reserved_sampled_peak_bytes",
    "pytorch_allocated_interval_peak_bytes": "pytorch_allocated_peak_bytes",
    "pytorch_reserved_interval_peak_bytes": "pytorch_reserved_peak_bytes",
}

_ALLOCATOR_FIELDS = {
    "allocated_bytes.all.current": "pytorch_allocated_bytes",
    "reserved_bytes.all.current": "pytorch_reserved_bytes",
    "allocated_bytes.all.peak": "pytorch_allocated_interval_peak_bytes",
    "reserved_bytes.all.peak": "pytorch_reserved_interval_peak_bytes",
}

_DEVICE_MEMORY_HANDOFFS = {
    "gaussian_host_to_device_transfer",
    "mesh_extraction",
    "postprocess_smoothing",
    "postprocess_semantic",
    "tile_cleanup",
    "output",
}


def _metrics() -> dict:
    return dict.fromkeys(_PEAK_FIELDS.values()) | {
        "elapsed_seconds": 0.0,
        "memory_elapsed_seconds": 0.0,
        "memory_sample_counts": {},
        "disk_read_bytes": 0,
        "disk_write_bytes": 0,
    }


class RunProfiler:
    """Stream memory observations and retain aggregate peaks for the run report."""

    sample_interval_seconds = 0.5

    def __init__(self, output: Path):
        self.output = output
        self.checkpoint_dir: Path | None = None
        self.device: torch.device | None = None
        self.gpu_uuid: str | None = None
        self.stages: dict[str, dict] = {}
        self.tiles: dict[tuple[int, ...], dict] = {}
        self.peaks: dict[str, dict] = {}
        self.attributed_peaks: dict[str, dict] = {}
        self.sample_counts = dict.fromkeys((*_PEAK_FIELDS, "rss_high_water_bytes"), 0)
        self.device_memory_handoffs: list[dict] = []
        self._stage = "initialization"
        self._tile: tuple[int, ...] | None = None
        self._epoch = 0
        self._last_io = _process_io()
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._thread = threading.Thread(target=self._sample, name="memory-profiler", daemon=True)
        self._write_error: str | None = None
        self._finished = False

    def __enter__(self):
        self.output.parent.mkdir(parents=True, exist_ok=True)
        self._timeline = tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            prefix=f"{self.output.name}.profile-",
            suffix=".jsonl",
            dir=self.output.parent,
            delete=False,
            buffering=1,
        )
        self._started = self._stage_started = time.perf_counter()
        self._write({"event": "run_start", "schema_version": 1})
        self._boundary("stage_start")
        log(f"[profile] memory timeline: {self._timeline.name}")
        self._thread.start()
        return self

    def __exit__(self, exc_type, exc, traceback):
        try:
            if not self._finished:
                self.finish(error=exc_type.__name__ if exc_type is not None else None)
        finally:
            try:
                self._timeline.close()
            except OSError:
                if self._write_error is None:
                    raise

    def set_device(self, device: torch.device) -> None:
        self.device = device
        try:
            uuid = getattr(torch.cuda.get_device_properties(device), "uuid", None)
        except (AssertionError, RuntimeError):
            uuid = None
        with self._lock:
            self._allocator(reset=True)
            if uuid:
                self.gpu_uuid = "GPU-" + str(uuid).removeprefix("GPU-")
            self._write(
                {"event": "device", "device": str(device), "gpu_uuid": self.gpu_uuid},
            )

    def _write(self, event: dict) -> None:
        if self._write_error is None:
            try:
                self._timeline.write(json.dumps(event, separators=(",", ":")) + "\n")
            except OSError as exc:
                self._write_error = str(exc)
                log(f"[profile] memory timeline write failed: {exc}")

    def _allocator(self, *, reset: bool = False) -> dict:
        if self.device is None or not torch.cuda.is_initialized():
            return {}
        stats = torch.cuda.memory_stats(self.device)
        if reset and stats:
            torch.cuda.reset_peak_memory_stats(self.device)
        return {name: stats.get(key) for key, name in _ALLOCATOR_FIELDS.items()}

    def _sample(self) -> None:
        while not self._stop.is_set():
            started = time.perf_counter()
            with self._lock:
                self._observation("periodic", _process_memory() | self._allocator())
                epoch = self._epoch
            pss = _proc_values("/proc/self/smaps_rollup", {"Pss": "pss_bytes"}, scale=1024)
            with self._lock:
                self._observation("periodic_pss", pss, attributed=epoch == self._epoch)
                epoch, uuid = self._epoch, self.gpu_uuid
            if uuid is not None and not self._stop.is_set():
                reading = _process_vram(uuid, os.getpid())
                with self._lock:
                    self._observation(
                        "periodic_gpu",
                        {"process_vram_bytes": reading},
                        attributed=epoch == self._epoch,
                    )
            self._stop.wait(max(0, self.sample_interval_seconds - (time.perf_counter() - started)))

    def _observation(self, event: str, values: dict, *, attributed: bool = True) -> None:
        location = {
            "seconds": time.perf_counter() - self._started,
            "stage": self._stage if attributed else None,
            "tile": self._tile if attributed else None,
            "interval": self._epoch if attributed else None,
        }
        targets = []
        if attributed:
            targets.append(self.stages.setdefault(self._stage, _metrics()))
            if self._tile is not None:
                targets.append(self.tiles.setdefault(self._tile, _metrics()))
        for metric, value in values.items():
            if value is None:
                continue
            self.sample_counts[metric] += 1
            previous = self.peaks.get(metric)
            if previous is None or value > previous["bytes"]:
                self.peaks[metric] = {"bytes": value, **location}
            if attributed:
                previous_attributed = self.attributed_peaks.get(metric)
                if previous_attributed is None or value > previous_attributed["bytes"]:
                    self.attributed_peaks[metric] = {"bytes": value, **location}
            peak_field = _PEAK_FIELDS.get(metric)
            for target in targets:
                counts = target["memory_sample_counts"]
                counts[metric] = counts.get(metric, 0) + 1
                if peak_field is not None:
                    target[peak_field] = max(target[peak_field] or 0, value)
        self._write({"event": event, **location, **values})

    def _boundary(self, event: str) -> None:
        values = _process_memory() | self._allocator(reset=event == "stage_end")
        if event == "stage_start":
            for metric in tuple(values):
                if metric.endswith("_interval_peak_bytes"):
                    del values[metric]
        self._observation(event, values)
        if (
            self._stage in _DEVICE_MEMORY_HANDOFFS
            and self.device is not None
            and torch.cuda.is_initialized()
        ):
            try:
                free, total = torch.cuda.mem_get_info(self.device)
            except RuntimeError:
                return
            handoff = {
                "boundary": event,
                "seconds": time.perf_counter() - self._started,
                "stage": self._stage,
                "tile": self._tile,
                "device_free_bytes": free,
                "device_total_bytes": total,
            }
            self.device_memory_handoffs.append(handoff)
            self._write({"event": "device_memory_handoff", **handoff})

    def _end_stage(self) -> None:
        self._boundary("stage_end")
        stage = self.stages[self._stage]
        stage["memory_elapsed_seconds"] += time.perf_counter() - self._stage_started
        current = _process_io()
        for metric in ("read_bytes", "write_bytes"):
            old, new = self._last_io[metric], current[metric]
            if old is not None and new is not None:
                stage[f"disk_{metric}"] += max(0, new - old)
        self._last_io = current

    def _switch(self, stage: str, tile: tuple[int, ...] | None) -> None:
        with self._lock:
            if (stage, tile) != (self._stage, self._tile):
                self._end_stage()
                self._stage, self._tile = stage, tile
                self._epoch += 1
                self._stage_started = time.perf_counter()
                self._boundary("stage_start")

    def set_stage(self, stage: str) -> None:
        self._switch(stage, self._tile)

    def set_tile(self, tile: tuple[int, ...] | None, stage: str) -> None:
        self._switch(stage, tile)

    def record(self, name: str, elapsed_seconds: float) -> None:
        with self._lock:
            self.stages.setdefault(name, _metrics())["elapsed_seconds"] += elapsed_seconds

    def buffers(self, **sizes: int) -> None:
        with self._lock:
            self._write(
                {
                    "event": "buffers",
                    "seconds": time.perf_counter() - self._started,
                    "stage": self._stage,
                    "tile": self._tile,
                    "interval": self._epoch,
                    "sizes_bytes": sizes,
                }
            )

    def tile_peak_allocated(self) -> int:
        with self._lock:
            stats = self._allocator()
            # Only called while a tile is active; self._tile narrowing is not tracked.
            previous = self.tiles[self._tile]["pytorch_allocated_peak_bytes"]  # ty: ignore[invalid-argument-type]
        return max(previous or 0, stats.get("pytorch_allocated_interval_peak_bytes") or 0)

    def finish(
        self,
        *,
        error: str | None = None,
        tile_peak: int | None = None,
        checkpoint_reuse: dict | None = None,
    ) -> dict:
        self._stop.set()
        self._thread.join()
        self._end_stage()
        checkpoint_bytes = 0
        if self.checkpoint_dir is not None:
            try:
                checkpoint_bytes = sum(
                    path.stat().st_size for path in self.checkpoint_dir.rglob("*") if path.is_file()
                )
            except OSError:
                checkpoint_bytes = None
        elapsed = {stage: metrics["elapsed_seconds"] for stage, metrics in self.stages.items()}
        summary = {
            "enabled": True,
            "timeline_path": self._timeline.name,
            "timeline_write_error": self._write_error,
            "stage_metrics": self.stages,
            "tile_metrics": [{"tile": tile, **metrics} for tile, metrics in self.tiles.items()],
            "peaks": self.peaks,
            "attributed_peaks": self.attributed_peaks,
            "memory_sample_counts": self.sample_counts,
            "process_vram_peak_bytes": self.peaks.get("process_vram_bytes", {}).get("bytes"),
            "process_vram_source": "nvidia-smi compute-apps query backed by NVML, by GPU UUID and PID",
            "process_vram_sample_interval_seconds": self.sample_interval_seconds,
            "gpu_uuid": self.gpu_uuid,
            "device_memory_handoffs": self.device_memory_handoffs,
            "process_memory_source": (
                "/proc/self/status VmRSS and VmHWM at stage boundaries and periodically, "
                "/proc/self/smaps_rollup Pss periodically"
            ),
            "process_io_source": "/proc/self/io read_bytes and write_bytes at stage boundaries",
            "cuda_event_elapsed_seconds": elapsed.get("cuda_event_elapsed", 0.0),
            "first_rasterization_host_call_seconds": elapsed.get(
                "first_rasterization_host_call", 0.0
            ),
            "first_rasterization_cuda_event_seconds": elapsed.get(
                "first_rasterization_cuda_event", 0.0
            ),
            "gpu_peak_memory_bytes": tile_peak,
            "gpu_peak_memory_scope": "current-run-maximum-of-new-tiles",
            "cuda_timing_method": (
                "CUDA events around each depth render and separately around gsplat output, "
                "opacity median, depth masking, and NBV coverage"
            ),
            "cuda_synchronization_seconds": elapsed.get("cuda_event_synchronization", 0.0),
            "cuda_synchronization_note": (
                "Events are read at tile end. They can include idle time during compilation "
                "or host work within a stage. No synchronization is added for memory sampling."
            ),
            "checkpoint_bytes": checkpoint_bytes,
            "checkpoint_reuse": checkpoint_reuse,
        }
        self._write(
            {
                "event": "run_end",
                "seconds": time.perf_counter() - self._started,
                "status": "failed" if error is not None else "completed",
                "error_type": error,
                **summary,
            }
        )
        summary["timeline_write_error"] = self._write_error
        self._finished = True
        return summary
