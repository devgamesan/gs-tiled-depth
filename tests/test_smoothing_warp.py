"""Tests for Warp GPU Taubin smoothing, config validation, and CPU fallback."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import torch
import trimesh
import yaml

from gs_tiled_depth import _smoothing_warp
from gs_tiled_depth.cli import build_parser
from gs_tiled_depth.config import load_config
from gs_tiled_depth.mesh_smoothing import smooth_mesh

_BASE_SETTINGS = {"iterations": 1, "lambda": 0.5, "mu": -0.53, "preserve_boundary": True}


def _fan(boundary, center):
    vertices = np.column_stack((np.array([*boundary, center]), np.zeros(len(boundary) + 1)))
    faces = [(len(boundary), index, (index + 1) % len(boundary)) for index in range(len(boundary))]
    return trimesh.Trimesh(vertices=vertices, faces=faces, process=False)


def _profile_mesh(profile):
    profile = np.asarray(profile, dtype=float)
    width = len(profile)
    vertices = [(x, y, z) for z in range(5) for x, y in profile]
    faces = []
    for row in range(4):
        for column in range(width - 1):
            a = row * width + column
            b, c, d = a + 1, a + width + 1, a + width
            faces.extend([(a, b, c), (a, c, d)])
    return trimesh.Trimesh(vertices=vertices, faces=faces, process=False)


def _load_sample_config_dict() -> dict:
    sample = Path(__file__).resolve().parent.parent / "pipeline_config.indoor.sample.yaml"
    return yaml.safe_load(sample.read_text(encoding="utf-8"))


def test_config_smoothing_backend_default_and_validation(tmp_path):
    raw = _load_sample_config_dict()
    raw["pipelines"]["mesh_postprocess"]["smoothing"].pop("backend", None)
    cfg_path = tmp_path / "default.yaml"
    cfg_path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    loaded = load_config(cfg_path)
    assert loaded["pipelines"]["mesh_postprocess"]["smoothing"]["backend"] == "auto"

    for backend in ("auto", "cpu", "cuda"):
        raw["pipelines"]["mesh_postprocess"]["smoothing"]["backend"] = backend
        cfg_path.write_text(yaml.safe_dump(raw), encoding="utf-8")
        assert (
            load_config(cfg_path)["pipelines"]["mesh_postprocess"]["smoothing"]["backend"]
            == backend
        )

    raw["pipelines"]["mesh_postprocess"]["smoothing"]["backend"] = "rocm"
    cfg_path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    with pytest.raises(ValueError, match="smoothing.backend"):
        load_config(cfg_path)


def test_cli_smooth_device_option():
    parser = build_parser()
    args = parser.parse_args(
        ["smooth", "in.ply", "--config", "cfg.yaml", "--output", "out.usdc", "--device", "cuda:1"]
    )
    assert args.command == "smooth"
    assert args.device == "cuda:1"


def test_estimate_smoothing_gpu_bytes_accounts_for_isolated():
    base = _smoothing_warp.estimate_smoothing_gpu_bytes(1000, 2000, 6000, has_isolated=False)
    with_iso = _smoothing_warp.estimate_smoothing_gpu_bytes(1000, 2000, 6000, has_isolated=True)
    assert base > 256 * 1024 * 1024
    assert with_iso > base


def test_available_smoothing_gpu_budget_respects_target_and_cap(monkeypatch):
    gib = 1024**3
    # Simulate 12 GiB card with 1 GiB resident usage: 8 GiB target allows 7 GiB.
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _dev: (11 * gib, 12 * gib))
    assert (
        _smoothing_warp.available_smoothing_gpu_budget(
            torch.device("cuda:0"), target_device_bytes=8 * gib
        )
        == 7 * gib
    )
    # Explicit cap below 7 GiB wins.
    assert (
        _smoothing_warp.available_smoothing_gpu_budget(
            torch.device("cuda:0"), memory_budget_bytes=2 * gib, target_device_bytes=8 * gib
        )
        == 2 * gib
    )
    # Simulate physical 8 GiB card with 3 GiB free.
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _dev: (3 * gib, 8 * gib))
    assert (
        _smoothing_warp.available_smoothing_gpu_budget(
            torch.device("cuda:0"), target_device_bytes=8 * gib
        )
        == 3 * gib
    )


def test_smoothing_cpu_backend_skips_warp(monkeypatch):
    mesh = _profile_mesh([(x, 0) for x in range(4)])
    with patch.object(_smoothing_warp, "smooth_mesh_warp") as warp_mock:
        smooth_mesh(mesh, {**_BASE_SETTINGS, "backend": "cpu"})
    warp_mock.assert_not_called()


def test_smoothing_cuda_backend_raises_when_cuda_unavailable(monkeypatch):
    mesh = _profile_mesh([(x, 0) for x in range(4)])
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="requires an available CUDA device"):
        smooth_mesh(mesh, {**_BASE_SETTINGS, "backend": "cuda"}, device="cuda:0")


def test_smoothing_reduced_budget_falls_back_to_cpu_exact_match(monkeypatch):
    mesh = _profile_mesh([(x, 0) for x in range(5)])
    x, _, z = mesh.vertices.T
    interior = (x > 0) & (x < 4) & (z > 0) & (z < 4)
    mesh.vertices[interior, 1] = np.where((x[interior] + z[interior]) % 2 == 0, 0.05, -0.05)

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _dev: (10 * 1024**3, 12 * 1024**3))
    logs: list[str] = []
    cpu_result = smooth_mesh(mesh, {**_BASE_SETTINGS, "iterations": 4, "backend": "cpu"})
    fallback_result = smooth_mesh(
        mesh,
        {**_BASE_SETTINGS, "iterations": 4, "backend": "cuda"},
        device="cuda:0",
        memory_budget_bytes=1024,
        log=logs.append,
    )
    assert any("falling back to CPU" in line for line in logs)
    np.testing.assert_array_equal(fallback_result.faces, cpu_result.faces)
    np.testing.assert_array_equal(fallback_result.vertices, cpu_result.vertices)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required for Warp parity")
def test_warp_smoothing_matches_cpu_on_safety_cases():
    cases = [
        (
            "flip_fan",
            _fan([(-3, -2), (3, -2), (3, 4), (0, 0), (-3, 4)], (0, -0.01)),
            np.zeros(3),
            1,
        ),
        (
            "collapse_fan",
            _fan(
                [(-3, -2), (3, -2), (3, 4), (0, 0), (-3, 4)],
                (0, -0.8 * (0.5 - 0.53 * 0.5) / (1 - (0.5 - 0.53 * 0.5))),
            ),
            np.zeros(3),
            1,
        ),
        (
            "world_origin",
            _fan([(0, 0), (4, 2), (0, 4), (0, 3), (0, 2), (0, 1)], (1.01, 2.1)),
            np.array([2**24, 0, 0], dtype=np.float64),
            2,
        ),
        ("sharp_step", _profile_mesh([(-1, 0), (0, 0), (0, 0.3), (1, 0.3)]), np.zeros(3), 5),
    ]
    for name, mesh, origin, iters in cases:
        cpu = smooth_mesh(
            mesh, {**_BASE_SETTINGS, "iterations": iters, "backend": "cpu"}, source_origin=origin
        )
        gpu = smooth_mesh(
            mesh,
            {**_BASE_SETTINGS, "iterations": iters, "backend": "cuda"},
            source_origin=origin,
            device="cuda:0",
        )
        np.testing.assert_array_equal(gpu.faces, cpu.faces)
        np.testing.assert_allclose(gpu.vertices, cpu.vertices, rtol=1e-12, atol=1e-12, err_msg=name)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required for Warp parity")
def test_warp_smoothing_preserves_isolated_and_early_stop():
    mesh = _profile_mesh([(x, 0) for x in range(5)])
    x, _, z = mesh.vertices.T
    interior = (x > 0) & (x < 4) & (z > 0) & (z < 4)
    mesh.vertices[interior, 1] = np.where((x[interior] + z[interior]) % 2 == 0, 0.06, -0.06)
    mesh.vertices = np.vstack((mesh.vertices, [10.0, 10.0, 10.0]))
    original = mesh.vertices.copy()
    fixed = np.r_[np.flatnonzero(~interior), len(original) - 1]

    cpu = smooth_mesh(mesh, {**_BASE_SETTINGS, "iterations": 6, "backend": "cpu"})
    gpu = smooth_mesh(mesh, {**_BASE_SETTINGS, "iterations": 6, "backend": "cuda"}, device="cuda:0")
    np.testing.assert_array_equal(gpu.vertices[fixed], original[fixed])
    np.testing.assert_array_equal(gpu.faces, cpu.faces)
    np.testing.assert_allclose(gpu.vertices, cpu.vertices, rtol=1e-12, atol=1e-12)

    # Exact Taubin restoration triggers early stop after 1 iteration.
    fan = _fan([(-1, -1), (1, -1), (1, 1), (-1, 1)], (0.75, 0))
    from gs_tiled_depth._smoothing import build_smoothing_graph_linear

    fan_fixed = np.zeros(len(fan.vertices), dtype=bool)
    indptr, indices = build_smoothing_graph_linear(
        fan.vertices, np.asarray(fan.faces, dtype=np.int32), len(fan.vertices), fan_fixed, True
    )
    stats: dict = {}
    early_vertices = _smoothing_warp.smooth_mesh_warp(
        fan.vertices,
        np.asarray(fan.faces, dtype=np.int32),
        indptr,
        indices,
        fan_fixed,
        None,
        np.zeros(3),
        8,
        1 / 3,
        -0.5,
        device="cuda:0",
        stats=stats,
    )
    assert early_vertices is not None
    assert stats["iterations_completed"] == 1
    np.testing.assert_allclose(early_vertices, fan.vertices, rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required for Warp parity")
def test_warp_smoothing_usd_recentering_matches_cpu():
    fan = _fan([(0, 0), (2, 2), (0, 4), (0, 3), (0, 1)], (0.51, 2.1))
    far_face = [[2**25, 0, 0], [2**25, 4, 0], [2**25, 4, 2]]
    vertices = np.vstack((fan.vertices, far_face))
    faces = np.vstack((fan.faces, [len(vertices) - 3, len(vertices) - 2, len(vertices) - 1]))
    mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)

    cpu = smooth_mesh(mesh, {**_BASE_SETTINGS, "iterations": 3, "backend": "cpu"})
    gpu = smooth_mesh(mesh, {**_BASE_SETTINGS, "iterations": 3, "backend": "cuda"}, device="cuda:0")
    np.testing.assert_array_equal(gpu.faces, cpu.faces)
    np.testing.assert_allclose(gpu.vertices, cpu.vertices, rtol=1e-12, atol=1e-12)
