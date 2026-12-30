import json
import subprocess
import threading
from pathlib import Path

import pytest
import torch

from gs_tiled_depth import profiling


def _events(profiler):
    return [
        json.loads(line)
        for line in Path(profiler._timeline.name).read_text(encoding="utf-8").splitlines()
    ]


def test_process_vram_matches_pid_and_device(monkeypatch):
    def query(*args, **kwargs):
        return subprocess.CompletedProcess(
            args,
            0,
            "GPU-first, 123, 12\nGPU-second, 456, 22\nGPU-second, 123, 0\nGPU-third, 123, N/A\n",
        )

    monkeypatch.setattr(profiling.subprocess, "run", query)
    assert profiling._process_vram("GPU-first", 123) == 12 * 1024**2
    assert profiling._process_vram("GPU-second", 123) == 0
    assert profiling._process_vram("GPU-third", 123) is None
    assert profiling._process_vram("GPU-second", 99) is None


def test_short_stage_peaks_and_tile_attribution(tmp_path, monkeypatch):
    monkeypatch.setattr(profiling.RunProfiler, "_sample", lambda self: None)
    memory = {"rss_bytes": 5, "rss_high_water_bytes": 6}
    monkeypatch.setattr(profiling, "_process_memory", memory.copy)
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
    stats = {
        "allocated_bytes.all.current": 0,
        "allocated_bytes.all.peak": 0,
        "reserved_bytes.all.current": 0,
        "reserved_bytes.all.peak": 0,
    }
    monkeypatch.setattr(torch.cuda, "memory_stats", lambda device: stats.copy())

    def reset(device):
        for metric in ("allocated", "reserved"):
            stats[f"{metric}_bytes.all.peak"] = stats[f"{metric}_bytes.all.current"]

    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", reset)
    with profiling.RunProfiler(tmp_path / "mesh.usdc") as profiler:
        profiler.device = torch.device("cuda:0")
        profiler.set_tile((2, -1), "render")
        stats.update({"allocated_bytes.all.peak": 30, "reserved_bytes.all.peak": 60})
        memory.update({"rss_bytes": 12, "rss_high_water_bytes": 17})
        profiler.set_stage("integration")
        stats["allocated_bytes.all.peak"] = 20
        assert profiler.tile_peak_allocated() == 30
        profiler.set_tile(None, "stitch")
        metrics = profiler.finish()

    assert metrics["peaks"]["pytorch_allocated_interval_peak_bytes"]["stage"] == "render"
    assert metrics["peaks"]["pytorch_reserved_interval_peak_bytes"]["tile"] == (2, -1)
    assert metrics["peaks"]["rss_high_water_bytes"]["bytes"] == 17
    assert metrics["stage_metrics"]["render"]["pytorch_allocated_sampled_peak_bytes"] == 0
    assert metrics["stage_metrics"]["render"]["pss_sampled_peak_bytes"] is None
    assert metrics["stage_metrics"]["integration"]["pytorch_allocated_peak_bytes"] == 20
    assert metrics["tile_metrics"][0]["pytorch_allocated_peak_bytes"] == 30
    observations = _events(profiler)
    assert any(e["stage"] == "stitch" and e["tile"] is None for e in observations[1:-1])
    assert any(e["stage"] == "render" and e["event"] == "stage_start" for e in observations[1:-1])
    assert any(e["stage"] == "render" and e["event"] == "stage_end" for e in observations[1:-1])


def test_gpu_query_spanning_stages_is_counted_at_run_level(tmp_path, monkeypatch):
    querying, changed = threading.Event(), threading.Event()
    monkeypatch.setattr(profiling.RunProfiler, "sample_interval_seconds", 0.01)

    def query(uuid, pid):
        querying.set()
        assert changed.wait(5)
        return 1024

    monkeypatch.setattr(profiling, "_process_vram", query)
    profiler = profiling.RunProfiler(tmp_path / "mesh.usdc")
    profiler.gpu_uuid = "GPU-second"
    with profiler:
        try:
            assert querying.wait(5)
            profiler.set_tile((1, 2, 3), "integration")
        finally:
            changed.set()
        summary = profiler.finish()
    observations = _events(profiler)
    first_sample = next(event for event in observations if event["event"] == "periodic_gpu")
    assert first_sample["stage"] is None
    assert first_sample["tile"] is None
    assert first_sample["process_vram_bytes"] == 1024
    assert summary["process_vram_peak_bytes"] == 1024


def test_device_memory_handoffs_only_query_initialized_cuda(tmp_path, monkeypatch):
    initialized = False
    device = torch.device("cuda:0")
    calls = []

    def memory_info(device):
        calls.append(device)
        return 11, 22

    monkeypatch.setattr(profiling.RunProfiler, "_sample", lambda self: None)
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: initialized)
    monkeypatch.setattr(torch.cuda, "mem_get_info", memory_info)
    monkeypatch.setattr(torch.cuda, "memory_stats", lambda _: {})
    with profiling.RunProfiler(tmp_path / "mesh.usdc") as profiler:
        profiler.device = device
        profiler.set_tile((1, 2), "gaussian_host_to_device_transfer")
        assert not calls
        initialized = True
        profiler.set_stage("gsplat_output")
        profiler.set_tile(None, "postprocess_semantic")
        summary = profiler.finish()

    assert calls == [device] * 3
    handoffs = summary["device_memory_handoffs"]
    assert [(entry["stage"], entry["boundary"]) for entry in handoffs] == [
        ("gaussian_host_to_device_transfer", "stage_end"),
        ("postprocess_semantic", "stage_start"),
        ("postprocess_semantic", "stage_end"),
    ]
    assert handoffs[0]["tile"] == (1, 2)
    assert handoffs[0]["device_free_bytes"] == 11
    assert handoffs[0]["device_total_bytes"] == 22
    assert any(event["event"] == "device_memory_handoff" for event in _events(profiler))


def test_failure_keeps_timeline_and_next_run_uses_new_file(tmp_path, monkeypatch):
    monkeypatch.setattr(profiling.RunProfiler, "_sample", lambda self: None)
    output = tmp_path / "mesh.usdc"
    with pytest.raises(torch.cuda.OutOfMemoryError), profiling.RunProfiler(output) as profiler:
        profiler.set_tile((4, 2), "render")
        raise torch.cuda.OutOfMemoryError("test allocation failed")

    events = _events(profiler)
    assert events[-2]["event"] == "stage_end"
    assert events[-2]["tile"] == [4, 2]
    assert events[-1]["status"] == "failed"
    assert events[-1]["error_type"] == "OutOfMemoryError"
    with profiling.RunProfiler(output) as next_run:
        assert next_run._timeline.name != profiler._timeline.name
