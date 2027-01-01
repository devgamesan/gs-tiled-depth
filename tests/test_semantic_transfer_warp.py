"""Tests for Warp HashGrid semantic label transfer, config validation, and CPU fallback."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import torch
import trimesh
import yaml

from gs_tiled_depth import _semantic_transfer_warp
from gs_tiled_depth.config import load_config
from gs_tiled_depth.semantic_inference import _transfer_multiview, reproject_semantic_labels


def _load_sample_config_dict() -> dict:
    sample = Path(__file__).resolve().parent.parent / "pipeline_config.indoor.sample.yaml"
    return yaml.safe_load(sample.read_text(encoding="utf-8"))


def _make_grid_mesh(nx: int = 8, ny: int = 8, spacing: float = 0.05) -> trimesh.Trimesh:
    xs = np.arange(nx, dtype=np.float64) * spacing
    ys = np.arange(ny, dtype=np.float64) * spacing
    vertices = np.array([[x, y, 0.02 * np.sin(x + y)] for y in ys for x in xs], dtype=np.float64)
    faces = []
    for j in range(ny - 1):
        for i in range(nx - 1):
            a = j * nx + i
            b = a + 1
            c = a + nx + 1
            d = a + nx
            faces.extend([(a, b, c), (a, c, d)])
    return trimesh.Trimesh(
        vertices=vertices, faces=np.asarray(faces, dtype=np.int64), process=False
    )


def _make_field(
    rng: np.random.Generator, num_voxels: int, span: float = 0.4
) -> dict[str, np.ndarray]:
    centers = rng.uniform(-0.05, span, size=(num_voxels, 3)).astype(np.float32)
    normals = rng.normal(size=(num_voxels, 3)).astype(np.float32)
    norms = np.linalg.norm(normals, axis=1, keepdims=True)
    normals = np.divide(normals, norms, out=np.zeros_like(normals), where=norms > 1e-6)
    # Force a subset to have short normals to exercise the n_len < 0.2 bypass.
    normals[::7] *= 0.1
    scores = rng.uniform(0.0, 2.0, size=(num_voxels, 5)).astype(np.float32)
    view_counts = rng.integers(1, 8, size=(num_voxels,), dtype=np.int32)
    return {
        "centers": centers,
        "normals": normals,
        "scores": scores,
        "view_counts": view_counts,
    }


def test_config_semantic_transfer_backend_default_and_validation(tmp_path):
    raw = _load_sample_config_dict()
    raw["pipelines"]["mesh_postprocess"]["plane_flattening"]["semantic"].pop(
        "transfer_backend", None
    )
    cfg_path = tmp_path / "default.yaml"
    cfg_path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    loaded = load_config(cfg_path)
    assert (
        loaded["pipelines"]["mesh_postprocess"]["plane_flattening"]["semantic"]["transfer_backend"]
        == "auto"
    )

    for backend in ("auto", "cpu", "cuda"):
        raw["pipelines"]["mesh_postprocess"]["plane_flattening"]["semantic"]["transfer_backend"] = (
            backend
        )
        cfg_path.write_text(yaml.safe_dump(raw), encoding="utf-8")
        assert (
            load_config(cfg_path)["pipelines"]["mesh_postprocess"]["plane_flattening"]["semantic"][
                "transfer_backend"
            ]
            == backend
        )

    raw["pipelines"]["mesh_postprocess"]["plane_flattening"]["semantic"]["transfer_backend"] = (
        "rocm"
    )
    cfg_path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    with pytest.raises(ValueError, match="plane_flattening.semantic.transfer_backend"):
        load_config(cfg_path)


def test_choose_hash_grid_dims_bounded():
    centers = np.array([[0.0, 0.0, 0.0], [100.0, 100.0, 100.0]], dtype=np.float32)
    dims = _semantic_transfer_warp.choose_hash_grid_dims(centers, 0.05)
    assert all(1 <= d <= 256 for d in dims)
    assert dims[0] * dims[1] * dims[2] <= _semantic_transfer_warp._MAX_GRID_CELLS
    assert _semantic_transfer_warp.choose_hash_grid_dims(np.empty((0, 3)), 0.05) == (1, 1, 1)


def test_estimate_semantic_transfer_gpu_bytes_accounts_for_probs():
    base = _semantic_transfer_warp.estimate_semantic_transfer_gpu_bytes(
        100_000, 200_000, 100_000, include_probs=False
    )
    with_probs = _semantic_transfer_warp.estimate_semantic_transfer_gpu_bytes(
        100_000, 200_000, 100_000, include_probs=True
    )
    assert base > 256 * 1024 * 1024
    assert with_probs > base


def test_available_semantic_transfer_gpu_budget_respects_target_and_cap(monkeypatch):
    gib = 1024**3
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _dev: (11 * gib, 12 * gib))
    assert (
        _semantic_transfer_warp.available_semantic_transfer_gpu_budget(
            torch.device("cuda:0"), target_device_bytes=8 * gib
        )
        == 7 * gib
    )
    assert (
        _semantic_transfer_warp.available_semantic_transfer_gpu_budget(
            torch.device("cuda:0"), memory_budget_bytes=2 * gib, target_device_bytes=8 * gib
        )
        == 2 * gib
    )
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _dev: (3 * gib, 8 * gib))
    assert (
        _semantic_transfer_warp.available_semantic_transfer_gpu_budget(
            torch.device("cuda:0"), target_device_bytes=8 * gib
        )
        == 3 * gib
    )


def test_transfer_cpu_backend_skips_warp():
    rng = np.random.default_rng(7)
    mesh = _make_grid_mesh(4, 4)
    field = _make_field(rng, 64)
    with patch.object(_semantic_transfer_warp, "transfer_multiview_warp") as warp_mock:
        _transfer_multiview(mesh, field, 0.06, transfer_backend="cpu")
    warp_mock.assert_not_called()


def test_transfer_cuda_backend_raises_when_cuda_unavailable(monkeypatch):
    rng = np.random.default_rng(7)
    mesh = _make_grid_mesh(4, 4)
    field = _make_field(rng, 64)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="requires an available CUDA device"):
        _transfer_multiview(mesh, field, 0.06, device="cuda:0", transfer_backend="cuda")


def test_transfer_invalid_backend_raises():
    rng = np.random.default_rng(7)
    mesh = _make_grid_mesh(3, 3)
    field = _make_field(rng, 16)
    with pytest.raises(ValueError, match="unsupported semantic transfer_backend"):
        _transfer_multiview(mesh, field, 0.06, transfer_backend="invalid")


def test_transfer_reduced_budget_falls_back_to_cpu_exact_match(monkeypatch):
    rng = np.random.default_rng(11)
    mesh = _make_grid_mesh(6, 6)
    field = _make_field(rng, 200)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _dev: (10 * 1024**3, 12 * 1024**3))
    logs: list[str] = []

    cpu = _transfer_multiview(mesh, field, 0.06, include_probs=True, transfer_backend="cpu")
    fallback = _transfer_multiview(
        mesh,
        field,
        0.06,
        include_probs=True,
        device="cuda:0",
        transfer_backend="cuda",
        memory_budget_bytes=1024,
        log=logs.append,
    )
    assert any("falling back to CPU" in line for line in logs)
    for key in ("labels", "confidences", "views", "probs", "face_centroids"):
        np.testing.assert_array_equal(fallback[key], cpu[key])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required for Warp parity")
@pytest.mark.parametrize("include_probs", [False, True])
@pytest.mark.parametrize("normal_weight_power", [0.0, 2.0])
def test_warp_transfer_matches_cpu_parity(include_probs: bool, normal_weight_power: float):
    rng = np.random.default_rng(42)
    mesh = _make_grid_mesh(12, 12, spacing=0.04)
    field = _make_field(rng, 1200, span=0.5)
    source_origin = np.array([10.0, -5.0, 2.0], dtype=np.float64)

    cpu = _transfer_multiview(
        mesh,
        field,
        0.06,
        source_origin=source_origin,
        radius_voxels=1.5,
        normal_dot_min=0.3,
        normal_weight_power=normal_weight_power,
        batch_size=73,
        include_probs=include_probs,
        transfer_backend="cpu",
    )
    stats: dict = {}
    gpu = _transfer_multiview(
        mesh,
        field,
        0.06,
        source_origin=source_origin,
        radius_voxels=1.5,
        normal_dot_min=0.3,
        normal_weight_power=normal_weight_power,
        batch_size=73,
        include_probs=include_probs,
        device="cuda:0",
        transfer_backend="cuda",
        stats=stats,
    )
    np.testing.assert_array_equal(gpu["labels"], cpu["labels"])
    np.testing.assert_array_equal(gpu["views"], cpu["views"])
    np.testing.assert_allclose(gpu["confidences"], cpu["confidences"], rtol=1e-5, atol=1e-6)
    if include_probs:
        np.testing.assert_allclose(gpu["probs"], cpu["probs"], rtol=1e-5, atol=1e-6)
        np.testing.assert_array_equal(gpu["face_centroids"], cpu["face_centroids"])
    assert stats["free_vram_before_bytes"] > 0
    assert stats["free_vram_after_bytes"] > 0
    assert stats["total_seconds"] >= 0.0
    assert stats["hash_grid_build_seconds"] >= 0.0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required for Warp parity")
def test_warp_transfer_deterministic_tie_breaking_and_empty_inputs():
    # Single triangle centered at (0, 0, 0) with normal +Z.
    mesh = trimesh.Trimesh(
        vertices=np.array(
            [[-1.0, -1.0, 0.0], [2.0, -1.0, 0.0], [-1.0, 2.0, 0.0]], dtype=np.float64
        ),
        faces=np.array([[0, 1, 2]], dtype=np.int64),
        process=False,
    )
    # 12 voxels all at exact binary-representable distance 5/64 = 0.078125 from (0, 0, 0).
    offsets = np.array(
        [
            [5 / 64, 0.0, 0.0],
            [-5 / 64, 0.0, 0.0],
            [0.0, 5 / 64, 0.0],
            [0.0, -5 / 64, 0.0],
            [0.0, 0.0, 5 / 64],
            [0.0, 0.0, -5 / 64],
            [3 / 64, 4 / 64, 0.0],
            [-3 / 64, 4 / 64, 0.0],
            [3 / 64, -4 / 64, 0.0],
            [-3 / 64, -4 / 64, 0.0],
            [4 / 64, 0.0, 3 / 64],
            [-4 / 64, 0.0, 3 / 64],
        ],
        dtype=np.float32,
    )
    normals = np.tile(np.array([[0.0, 0.0, 1.0]], dtype=np.float32), (len(offsets), 1))
    scores = np.zeros((len(offsets), 5), dtype=np.float32)
    # Indices 0..7 are floor_ground, indices 8..11 are wall_ceiling with huge score.
    scores[:8, 1] = 1.0
    scores[8:, 2] = 100.0
    view_counts = np.arange(1, len(offsets) + 1, dtype=np.int32)
    field = {
        "centers": offsets,
        "normals": normals,
        "scores": scores,
        "view_counts": view_counts,
    }
    res1 = _transfer_multiview(
        mesh, field, 0.1, include_probs=True, device="cuda:0", transfer_backend="cuda"
    )
    res2 = _transfer_multiview(
        mesh, field, 0.1, include_probs=True, device="cuda:0", transfer_backend="cuda"
    )
    # Deterministic tie-breaking keeps voxel indices 0..7.
    assert res1["labels"][0] == 1
    assert res1["views"][0] == 8
    np.testing.assert_allclose(res1["confidences"], [1.0], atol=1e-6)
    for key in ("labels", "confidences", "views", "probs"):
        np.testing.assert_array_equal(res1[key], res2[key])

    # Empty field and empty mesh match CPU behavior.
    empty_field = {
        "centers": np.empty((0, 3), dtype=np.float32),
        "normals": np.empty((0, 3), dtype=np.float32),
        "scores": np.empty((0, 5), dtype=np.float32),
        "view_counts": np.empty(0, dtype=np.int32),
    }
    empty_out = _transfer_multiview(
        mesh, empty_field, 0.1, include_probs=True, device="cuda:0", transfer_backend="cuda"
    )
    assert empty_out["labels"][0] == 0
    assert empty_out["probs"].shape == (1, 5)
    assert empty_out["face_centroids"].shape == (1, 3)

    empty_mesh = trimesh.Trimesh(
        vertices=np.empty((0, 3), dtype=np.float64),
        faces=np.empty((0, 3), dtype=np.int64),
        process=False,
    )
    empty_mesh_out = _transfer_multiview(
        empty_mesh, field, 0.1, include_probs=True, device="cuda:0", transfer_backend="cuda"
    )
    assert len(empty_mesh_out["labels"]) == 0
    assert empty_mesh_out["probs"].shape == (0, 5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required for Warp parity")
def test_reproject_semantic_labels_warp_matches_cpu():
    rng = np.random.default_rng(123)
    mesh = _make_grid_mesh(8, 8, spacing=0.05)
    field = _make_field(rng, 400, span=0.4)
    sidecar = {"voxel_field": {**field, "voxel_size": 0.08}}

    cpu = reproject_semantic_labels(sidecar, mesh, 0.04, transfer_backend="cpu")
    gpu = reproject_semantic_labels(sidecar, mesh, 0.04, device="cuda:0", transfer_backend="cuda")
    np.testing.assert_array_equal(gpu["labels"], cpu["labels"])
    np.testing.assert_array_equal(gpu["views"], cpu["views"])
    np.testing.assert_allclose(gpu["confidences"], cpu["confidences"], rtol=1e-5, atol=1e-6)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required for Warp parity")
def test_warp_transfer_distinct_station_masks_parity():
    rng = np.random.default_rng(77)
    mesh = _make_grid_mesh(8, 8, spacing=0.05)
    field = _make_field(rng, 250, span=0.4)
    # Use 3 uint32 words including the sign bit (0x80000000) to verify int32 view safety.
    masks = rng.integers(0, 1 << 32, size=(len(field["centers"]), 3), dtype=np.uint32)
    masks[0, 0] = np.uint32(0x80000001)
    masks[1, 2] = np.uint32(0xF000000F)
    field["view_masks"] = masks

    cpu = _transfer_multiview(mesh, field, 0.08, include_probs=True, transfer_backend="cpu")
    gpu = _transfer_multiview(
        mesh, field, 0.08, include_probs=True, device="cuda:0", transfer_backend="cuda"
    )
    np.testing.assert_array_equal(gpu["labels"], cpu["labels"])
    np.testing.assert_array_equal(gpu["views"], cpu["views"])
    np.testing.assert_allclose(gpu["confidences"], cpu["confidences"], rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(gpu["probs"], cpu["probs"], rtol=1e-5, atol=1e-6)
