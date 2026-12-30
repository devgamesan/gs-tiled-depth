"""Tests for Warp wp.Mesh semantic camera raycasts, config validation, and CPU fallback."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import numpy as np
import open3d as o3d
import pytest
import torch
import trimesh
import yaml

from gs_tiled_depth import _semantic_raycast_warp
from gs_tiled_depth.config import load_config
from gs_tiled_depth.semantic_inference import _indoor_freespace_cameras


def _load_sample_config_dict() -> dict:
    sample = Path(__file__).resolve().parent.parent / "pipeline_config.indoor.sample.yaml"
    return yaml.safe_load(sample.read_text(encoding="utf-8"))


def _make_closed_room_mesh(width: float = 6.0, height: float = 3.0) -> trimesh.Trimesh:
    box = trimesh.creation.box(extents=[width, height, width])
    box.apply_translation([0.0, height * 0.5, 0.0])
    box.invert()
    return box.subdivide().subdivide().subdivide().subdivide()


def _make_context() -> dict:
    return {
        "up_axis": "Y",
        "normalization_scale": 1.0,
        "normalization_center": np.zeros(3, dtype=np.float64),
        "coordinate_transform": np.eye(3, dtype=np.float64),
        "meters_per_unit": 1.0,
    }


def test_config_semantic_raycast_backend_default_and_validation(tmp_path):
    raw = _load_sample_config_dict()
    raw["pipelines"]["mesh_postprocess"]["plane_flattening"]["semantic"].pop(
        "raycast_backend", None
    )
    cfg_path = tmp_path / "default.yaml"
    cfg_path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    loaded = load_config(cfg_path)
    assert (
        loaded["pipelines"]["mesh_postprocess"]["plane_flattening"]["semantic"]["raycast_backend"]
        == "auto"
    )

    for backend in ("auto", "cpu", "cuda"):
        raw["pipelines"]["mesh_postprocess"]["plane_flattening"]["semantic"]["raycast_backend"] = (
            backend
        )
        cfg_path.write_text(yaml.safe_dump(raw), encoding="utf-8")
        assert (
            load_config(cfg_path)["pipelines"]["mesh_postprocess"]["plane_flattening"]["semantic"][
                "raycast_backend"
            ]
            == backend
        )

    raw["pipelines"]["mesh_postprocess"]["plane_flattening"]["semantic"]["raycast_backend"] = "rocm"
    cfg_path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    with pytest.raises(ValueError, match="plane_flattening.semantic.raycast_backend"):
        load_config(cfg_path)


def test_estimate_mesh_bvh_gpu_bytes_scales_with_mesh_and_queries():
    base = _semantic_raycast_warp.estimate_mesh_bvh_gpu_bytes(1_000, 2_000)
    with_queries = _semantic_raycast_warp.estimate_mesh_bvh_gpu_bytes(
        1_000, 2_000, num_dist_points=10_000, num_rays=20_000
    )
    larger_mesh = _semantic_raycast_warp.estimate_mesh_bvh_gpu_bytes(10_000, 20_000)
    assert base > 256 * 1024 * 1024
    assert with_queries > base
    assert larger_mesh > base


def test_available_raycast_gpu_budget_respects_target_and_cap(monkeypatch):
    gib = 1024**3
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _dev: (11 * gib, 12 * gib))
    assert (
        _semantic_raycast_warp.available_raycast_gpu_budget(
            torch.device("cuda:0"), target_device_bytes=8 * gib
        )
        == 7 * gib
    )
    assert (
        _semantic_raycast_warp.available_raycast_gpu_budget(
            torch.device("cuda:0"),
            target_device_bytes=8 * gib,
            memory_budget_bytes=512 * 1024**2,
        )
        == 512 * 1024**2
    )
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _dev: (5 * gib, 6 * gib))
    assert (
        _semantic_raycast_warp.available_raycast_gpu_budget(
            torch.device("cuda:0"), target_device_bytes=8 * gib
        )
        == 5 * gib
    )


def test_create_warp_mesh_raycaster_falls_back_over_budget_mocked(monkeypatch):
    room = _make_closed_room_mesh()
    gib = 1024**3
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _dev: (11 * gib, 12 * gib))
    logs: list[str] = []
    stats: dict = {}
    raycaster = _semantic_raycast_warp.create_warp_mesh_raycaster(
        room.vertices,
        room.faces,
        device="cuda:0",
        memory_budget_bytes=1024,
        log=logs.append,
        stats=stats,
    )
    assert raycaster is None
    assert stats["estimated_gpu_bytes"] > stats["gpu_budget_bytes"]
    assert any("falling back to CPU" in msg for msg in logs)


def test_indoor_freespace_cameras_cpu_backend_skips_warp():
    room = _make_closed_room_mesh()
    with patch.object(_semantic_raycast_warp, "create_warp_mesh_raycaster") as mock_create:
        cams, _, _, _ = _indoor_freespace_cameras(
            room,
            np.zeros(3, dtype=np.float64),
            _make_context(),
            16,
            (512, 512),
            60.0,
            raycast_backend="cpu",
        )
    assert len(cams) > 0
    mock_create.assert_not_called()


def test_indoor_freespace_cameras_cuda_backend_raises_without_cuda(monkeypatch):
    room = _make_closed_room_mesh()
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="raycast_backend 'cuda'"):
        _indoor_freespace_cameras(
            room,
            np.zeros(3, dtype=np.float64),
            _make_context(),
            16,
            (512, 512),
            60.0,
            raycast_backend="cuda",
        )


def test_indoor_freespace_cameras_mocked_over_budget_falls_back_to_cpu(monkeypatch):
    room = _make_closed_room_mesh()
    ctx = _make_context()
    cpu_cams, cpu_focal, cpu_near, cpu_far = _indoor_freespace_cameras(
        room,
        np.zeros(3, dtype=np.float64),
        ctx,
        16,
        (512, 512),
        60.0,
        raycast_backend="cpu",
    )
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    with patch.object(
        _semantic_raycast_warp, "create_warp_mesh_raycaster", return_value=None
    ) as mock_create:
        auto_cams, auto_focal, auto_near, auto_far = _indoor_freespace_cameras(
            room,
            np.zeros(3, dtype=np.float64),
            ctx,
            16,
            (512, 512),
            60.0,
            raycast_backend="auto",
        )
    mock_create.assert_called_once()
    assert len(auto_cams) == len(cpu_cams)
    assert auto_focal == pytest.approx(cpu_focal)
    assert auto_near == pytest.approx(cpu_near)
    assert auto_far == pytest.approx(cpu_far)


def test_indoor_freespace_cameras_invalid_backend_raises():
    room = _make_closed_room_mesh()
    with pytest.raises(ValueError, match="unsupported semantic raycast_backend"):
        _indoor_freespace_cameras(
            room,
            np.zeros(3, dtype=np.float64),
            _make_context(),
            16,
            (512, 512),
            60.0,
            raycast_backend="invalid",
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_warp_raycaster_single_and_chunked_match_open3d():
    room = _make_closed_room_mesh(width=6.0, height=3.0)
    rng = np.random.default_rng(42)
    dist_pts = rng.uniform([-4.0, -1.0, -4.0], [4.0, 4.0, 4.0], size=(64, 3)).astype(np.float32)

    origins = np.vstack(
        [
            rng.uniform([-2.5, 0.5, -2.5], [2.5, 2.5, 2.5], size=(32, 3)),
            np.array([[20.0, 20.0, 20.0], [0.0, 1.5, 0.0], [0.0, 1.5, 0.0]], dtype=np.float32),
        ]
    ).astype(np.float32)
    dirs = rng.normal(size=(32, 3)).astype(np.float32)
    dirs = np.divide(dirs, np.linalg.norm(dirs, axis=1, keepdims=True))
    # Include unnormalized ray, miss ray, and zero-length ray.
    extra_dirs = np.array([[1.0, 0.0, 0.0], [0.0, 2.5, 0.0], [0.0, 0.0, 0.0]], dtype=np.float32)
    dirs = np.vstack([dirs, extra_dirs])
    rays = np.hstack([origins, dirs]).astype(np.float32)

    t_mesh = o3d.t.geometry.TriangleMesh()
    t_mesh.vertex.positions = o3d.core.Tensor(np.ascontiguousarray(room.vertices, dtype=np.float32))
    t_mesh.triangle.indices = o3d.core.Tensor(np.ascontiguousarray(room.faces, dtype=np.int32))
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(t_mesh)
    o3d_dists = scene.compute_distance(o3d.core.Tensor(dist_pts)).numpy()
    # Skip zero-length ray for Open3D comparison (verified explicitly for Warp).
    o3d_hits = scene.cast_rays(o3d.core.Tensor(rays[:-1]))["t_hit"].numpy()

    stats_single: dict = {}
    raycaster_single = _semantic_raycast_warp.create_warp_mesh_raycaster(
        room.vertices,
        room.faces,
        device="cuda:0",
        max_dist_points=len(dist_pts),
        max_rays=len(rays),
        stats=stats_single,
    )
    assert raycaster_single is not None
    with raycaster_single:
        wp_dists_s, wp_hits_s = raycaster_single.query(dist_points=dist_pts, rays=rays)
    assert wp_dists_s is not None and wp_hits_s is not None
    assert stats_single["mode"] == "single"
    assert stats_single["num_chunks"] == 1
    assert "free_vram_after_bytes" in stats_single
    np.testing.assert_allclose(wp_dists_s, o3d_dists, rtol=1e-4, atol=1e-4)
    np.testing.assert_array_equal(np.isfinite(wp_hits_s[:-1]), np.isfinite(o3d_hits))
    finite_mask = np.isfinite(o3d_hits)
    np.testing.assert_allclose(
        wp_hits_s[:-1][finite_mask], o3d_hits[finite_mask], rtol=1e-4, atol=1e-4
    )
    assert np.isinf(wp_hits_s[-1])

    stats_chunked: dict = {}
    raycaster_chunked = _semantic_raycast_warp.create_warp_mesh_raycaster(
        room.vertices,
        room.faces,
        device="cuda:0",
        max_dist_points=len(dist_pts),
        max_rays=len(rays),
        chunk_faces=max(1, len(room.faces) // 3),
        stats=stats_chunked,
    )
    assert raycaster_chunked is not None
    with raycaster_chunked:
        wp_dists_c, wp_hits_c = raycaster_chunked.query(dist_points=dist_pts, rays=rays)
    assert wp_dists_c is not None and wp_hits_c is not None
    assert stats_chunked["mode"] == "chunked"
    assert stats_chunked["num_chunks"] >= 3
    np.testing.assert_allclose(wp_dists_c, wp_dists_s, rtol=1e-5, atol=1e-5)
    np.testing.assert_array_equal(np.isfinite(wp_hits_c), np.isfinite(wp_hits_s))
    finite_c = np.isfinite(wp_hits_s)
    np.testing.assert_allclose(wp_hits_c[finite_c], wp_hits_s[finite_c], rtol=1e-5, atol=1e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_indoor_freespace_cameras_warp_matches_cpu_and_releases_vram():
    room = _make_closed_room_mesh(width=6.0, height=3.0)
    ctx = _make_context()
    origin = np.zeros(3, dtype=np.float64)

    cpu_cams, cpu_focal, cpu_near, cpu_far = _indoor_freespace_cameras(
        room, origin, ctx, 16, (512, 512), 60.0, raycast_backend="cpu"
    )
    stats_warp: dict = {}
    warp_cams, warp_focal, warp_near, warp_far = _indoor_freespace_cameras(
        room, origin, ctx, 16, (512, 512), 60.0, raycast_backend="cuda", stats=stats_warp
    )
    assert len(cpu_cams) > 0
    assert len(warp_cams) == len(cpu_cams)
    assert warp_focal == pytest.approx(cpu_focal)
    assert warp_near == pytest.approx(cpu_near, rel=1e-5, abs=1e-5)
    assert warp_far == pytest.approx(cpu_far, rel=1e-5, abs=1e-5)
    for (c2w_w, w2c_w), (c2w_c, w2c_c) in zip(warp_cams, cpu_cams, strict=True):
        np.testing.assert_allclose(c2w_w, c2w_c, rtol=1e-4, atol=1e-4)
        np.testing.assert_allclose(w2c_w, w2c_c, rtol=1e-4, atol=1e-4)
    assert stats_warp["mode"] == "single"
    # Confirm single wp.Mesh BVH was reused across both query phases.
    assert stats_warp["num_chunks"] == 1
    assert "free_vram_after_bytes" in stats_warp

    stats_chunk: dict = {}
    chunk_cams, _, _, _ = _indoor_freespace_cameras(
        room,
        origin,
        ctx,
        16,
        (512, 512),
        60.0,
        raycast_backend="cuda",
        chunk_faces=max(1, len(room.faces) // 3),
        stats=stats_chunk,
    )
    assert stats_chunk["mode"] == "chunked"
    assert len(chunk_cams) == len(cpu_cams)

    stats_fallback: dict = {}
    fallback_cams, _, _, _ = _indoor_freespace_cameras(
        room,
        origin,
        ctx,
        16,
        (512, 512),
        60.0,
        raycast_backend="auto",
        memory_budget_bytes=1024,
        stats=stats_fallback,
    )
    assert len(fallback_cams) == len(cpu_cams)
    assert stats_fallback["estimated_gpu_bytes"] > stats_fallback["gpu_budget_bytes"]
    assert "num_chunks" not in stats_fallback
