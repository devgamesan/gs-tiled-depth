"""Tests for stitched mesh assembly and checkpoint handling."""

from __future__ import annotations

import hashlib
import json
import struct
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import torch

from gs_tiled_depth import stitched
from gs_tiled_depth.config import load_config
from gs_tiled_depth.meshio import load_mesh

PROJECT_ROOT = Path(__file__).parents[1]


def _write_minimal_ply(path: Path) -> None:
    header = (
        "ply\nformat binary_little_endian 1.0\nelement vertex 4\n"
        + "\n".join(
            f"property float {name}"
            for name in (
                "x",
                "y",
                "z",
                "scale_0",
                "scale_1",
                "scale_2",
                "rot_0",
                "rot_1",
                "rot_2",
                "rot_3",
                "opacity",
            )
        )
        + "\nend_header\n"
    ).encode("ascii")
    rows = b"".join(
        struct.pack("<11f", x, y, z, -3.0, -3.0, -3.0, 1.0, 0.0, 0.0, 0.0, 2.0)
        for x, y, z in ((0, 0, 0), (10, 0, 0), (0, 10, 0), (10, 10, 10))
    )
    path.write_bytes(header + rows)


def _minimal_config(tsdf_backend: str) -> dict:
    cfg = load_config(PROJECT_ROOT / "pipeline_config.outdoor.sample.yaml")
    cfg["pipelines"]["reconstruction"]["tiling"]["tile_size"] = 5.0
    cfg["pipelines"]["reconstruction"]["tiling"]["overlap"] = 1.0
    cfg["pipelines"]["reconstruction"]["virtual_depth"]["median_backend"] = "torch"
    cfg["pipelines"]["reconstruction"]["tsdf"]["backend"] = tsdf_backend
    cfg["pipelines"]["mesh_postprocess"]["cleaning"]["enabled"] = False
    cfg["pipelines"]["mesh_postprocess"]["hole_filling"]["enabled"] = False
    cfg["pipelines"]["mesh_postprocess"]["smoothing"]["enabled"] = False
    cfg["pipelines"]["mesh_postprocess"]["plane_flattening"]["floor"] = False
    cfg["pipelines"]["mesh_postprocess"]["plane_flattening"]["stairs"] = False
    cfg["pipelines"]["mesh_postprocess"]["plane_flattening"]["semantic"]["enabled"] = False
    cfg["pipelines"]["mesh_postprocess"]["simplification"]["enabled"] = False
    return cfg


def _cuda_patches():
    return (
        patch.object(torch.cuda, "is_available", return_value=True),
        patch.object(torch.cuda, "device_count", return_value=1),
        patch.object(torch.cuda, "set_device", return_value=None),
        patch.object(torch.cuda, "reset_peak_memory_stats", return_value=None),
        patch.object(torch.cuda, "max_memory_allocated", return_value=0),
        patch.object(torch.cuda, "is_initialized", return_value=False),
        patch.object(torch.cuda, "empty_cache", return_value=None),
    )


def _fake_open3d_module(captured_bounds: dict[tuple[int, ...], tuple[np.ndarray, np.ndarray]]):
    class FakeSharedVolume:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

        def extract_triangle_mesh(self):
            pair_key = next(
                key for key in sorted(captured_bounds) if (key[0] + 1, key[1]) in captured_bounds
            )
            lower, upper = captured_bounds[pair_key]
            plane_x = float(upper[0])
            y0 = float(lower[1])
            y1 = float(upper[1])
            side = (y1 - y0) * 0.5
            verts = np.array(
                [
                    [plane_x, y0, 0.0],
                    [plane_x, y0 + side, 0.0],
                    [plane_x, y0, side],
                ],
                dtype=np.float64,
            )
            tris = np.array([[0, 1, 2]], dtype=np.int64)
            return SimpleNamespace(vertices=verts, triangles=tris)

    return SimpleNamespace(
        pipelines=SimpleNamespace(
            integration=SimpleNamespace(
                ScalableTSDFVolume=FakeSharedVolume,
                TSDFVolumeColorType=SimpleNamespace(NoColor=0),
            )
        )
    )


class _RecordingProfiler:
    def __init__(self) -> None:
        self.events: list[tuple[str, str]] = []
        self.recorded: list[str] = []

    def set_stage(self, stage: str) -> None:
        self.events.append(("stage", stage))

    def set_tile(self, tile: tuple[int, ...] | None, stage: str) -> None:
        self.events.append(("tile", stage))

    def record(self, name: str, elapsed: float) -> None:
        self.recorded.append(name)

    def buffers(self, **kwargs: int) -> None:
        pass


@pytest.mark.parametrize("tsdf_backend", ["open3d_scalable", "shared_grid"])
def test_fresh_and_reused_stitched_runs_match(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, tsdf_backend: str
) -> None:
    ply = tmp_path / "scene.ply"
    _write_minimal_ply(ply)
    cfg = _minimal_config(tsdf_backend)
    work_dir = tmp_path / "work"
    fresh_out = tmp_path / "fresh.usdc"
    reused_out = tmp_path / "reused.usdc"

    captured_bounds: dict[tuple[int, ...], tuple[np.ndarray, np.ndarray]] = {}
    if tsdf_backend == "shared_grid":
        monkeypatch.setitem(sys.modules, "open3d", _fake_open3d_module(captured_bounds))

    def fake_render(*args, **kwargs):
        key = kwargs["tile_key"]
        if tsdf_backend == "shared_grid":
            captured_bounds[key] = (kwargs["shared_core_lower"], kwargs["shared_core_upper"])
            return np.empty((0, 3), dtype=np.float64), np.empty((0, 3), dtype=np.int64), 10
        lower = kwargs["tile_lower"]
        upper = kwargs["tile_upper"]
        center = (lower + upper) * 0.5
        half = (upper - lower) * 0.25
        verts = np.array(
            [
                [center[0] - half[0], center[1] - half[1], 0.0],
                [center[0] + half[0], center[1] - half[1], 0.0],
                [center[0], center[1] + half[1], 0.0],
            ],
            dtype=np.float64,
        )
        return verts, np.array([[0, 1, 2]], dtype=np.int64), 10

    def run(output: Path) -> dict:
        p1, p2, p3, p4, p5, p6, p7 = _cuda_patches()
        with (
            p1,
            p2,
            p3,
            p4,
            p5,
            p6,
            p7,
            patch.object(stitched, "_render_tile_mesh", fake_render),
            patch.object(stitched, "clip_tile", lambda v, f, lo, hi: (v, f)),
        ):
            return stitched.reconstruct_stitched(
                ply,
                output,
                cfg,
                device_name="cuda:0",
                work_dir=work_dir,
                overwrite=True,
                profile=True,
            )

    fresh = run(fresh_out)
    reused = run(reused_out)

    assert fresh["stitched_checkpoint_reused"] is False
    assert reused["stitched_checkpoint_reused"] is True
    assert fresh["profile"]["checkpoint_reuse"]["stitched_mesh"] is False
    assert reused["profile"]["checkpoint_reuse"]["stitched_mesh"] is True

    if tsdf_backend == "shared_grid":
        assert "mesh_extraction_seconds" in fresh
        assert "mesh_extraction_seconds" not in reused
        assert "mesh_extraction_and_topology_seconds" in fresh
        assert "mesh_extraction_and_topology_seconds" in reused
        assert "stitching_seconds" not in fresh
        assert "stitching_seconds" not in reused
    else:
        assert "stitching_seconds" in fresh
        assert "stitching_seconds" in reused
        assert "mesh_extraction_seconds" not in fresh
        assert "mesh_extraction_and_topology_seconds" not in fresh
        assert fresh["checkpoint_reused_tiles"] == 0
        assert reused["checkpoint_reused_tiles"] == reused["tile_count"]

    for field in (
        "raw_vertices",
        "raw_faces",
        "output_vertices",
        "output_faces",
        "mesh_topology",
        "welded_pairs",
        "seam_boundary_edges",
    ):
        assert reused[field] == fresh[field]
    assert reused["seam_boundary_length"] == pytest.approx(fresh["seam_boundary_length"])

    fresh_mesh = load_mesh(fresh_out)
    reused_mesh = load_mesh(reused_out)
    np.testing.assert_allclose(reused_mesh.vertices, fresh_mesh.vertices, rtol=0.0, atol=1e-9)
    np.testing.assert_array_equal(reused_mesh.faces, fresh_mesh.faces)


def test_legacy_stitched_checkpoint_without_topology_triggers_fallback(tmp_path: Path) -> None:
    run_root = tmp_path / "run"
    run_root.mkdir()
    run_hash = "abc123"
    stitched_key = stitched._stitched_cache_key(run_hash, "open3d_scalable")
    vertices = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64)
    faces = np.array([[0, 1, 2]], dtype=np.int64)
    stitched._save_tile(
        run_root / "stitched.npz",
        stitched_key,
        vertices,
        faces,
        {"welded_pairs": 0, "seam_boundary_edges": 0, "seam_boundary_length": 0.0},
    )

    profiler = _RecordingProfiler()
    assembled = stitched._assemble_stitched_mesh(
        run_root=run_root,
        run_hash=run_hash,
        tsdf_backend="open3d_scalable",
        shared_volume_owner=[],
        tile_paths={},
        tiles={},
        normalization_center=np.zeros(3, dtype=np.float64),
        normalization_scale=1.0,
        coordinate_transform=np.eye(3, dtype=np.float64),
        normalized_voxel_size=0.05,
        weld_match_tolerance_voxels=2.0,
        seam_plane_tolerance_voxels=2.0,
        profiler=profiler,  # type: ignore[arg-type]
    )

    assert assembled.checkpoint_reused is True
    assert assembled.mesh_topology == {"stitched": {"boundary_edges": 3, "non_manifold_edges": 0}}
    assert assembled.seam_metrics["mesh_topology"] == assembled.mesh_topology
    assert [e for e in profiler.events if e[0] == "stage"] == [
        ("stage", "stitched_checkpoint_lookup"),
        ("stage", "topology_aggregation"),
        ("stage", "scene_transform"),
    ]
    assert "tile_stitching" in profiler.recorded


def test_shared_grid_releases_volume_before_checkpoint_write(tmp_path: Path) -> None:
    run_root = tmp_path / "run"
    run_root.mkdir()
    run_hash = "shared_hash"
    tiles = {
        (0, 0): (
            np.array([0.0, 0.0]),
            np.array([1.0, 1.0]),
            np.array([0.0, 0.0]),
            np.array([1.0, 1.0]),
        )
    }

    class FakeVolume:
        def extract_triangle_mesh(self):
            return SimpleNamespace(
                vertices=np.array(
                    [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64
                ),
                triangles=np.array([[0, 1, 2]], dtype=np.int64),
            )

    owner = [FakeVolume()]
    owner_lengths_at_save: list[int] = []
    owner_lengths_at_topology: list[int] = []
    real_save_tile = stitched._save_tile
    real_edge_topology_counts = stitched.edge_topology_counts

    def spy_save_tile(path, key, vertices, faces, metrics):
        owner_lengths_at_save.append(len(owner))
        real_save_tile(path, key, vertices, faces, metrics)

    def spy_topology(faces, vertex_count):
        owner_lengths_at_topology.append(len(owner))
        return real_edge_topology_counts(faces, vertex_count)

    profiler = _RecordingProfiler()
    with (
        patch.object(stitched, "_save_tile", side_effect=spy_save_tile),
        patch.object(stitched, "edge_topology_counts", side_effect=spy_topology),
    ):
        assembled = stitched._assemble_stitched_mesh(
            run_root=run_root,
            run_hash=run_hash,
            tsdf_backend="shared_grid",
            shared_volume_owner=owner,
            tile_paths={},
            tiles=tiles,
            normalization_center=np.zeros(3, dtype=np.float64),
            normalization_scale=2.0,
            coordinate_transform=np.eye(3, dtype=np.float64),
            normalized_voxel_size=0.05,
            weld_match_tolerance_voxels=2.0,
            seam_plane_tolerance_voxels=2.0,
            profiler=profiler,  # type: ignore[arg-type]
        )

    assert owner_lengths_at_topology == [0]
    assert owner_lengths_at_save == [0]
    assert assembled.checkpoint_reused is False
    assert "mesh_extraction_seconds" in assembled.report_timings
    assert "mesh_extraction_and_topology_seconds" in assembled.report_timings
    assert "stitching_seconds" not in assembled.report_timings
    assert [e for e in profiler.events if e[0] == "stage"] == [
        ("stage", "stitched_checkpoint_lookup"),
        ("stage", "mesh_extraction"),
        ("stage", "topology_aggregation"),
        ("stage", "stitched_checkpoint_write"),
        ("stage", "scene_transform"),
    ]
    assert "mesh_extraction" in profiler.recorded
    assert "tile_stitching" not in profiler.recorded


def test_open3d_scalable_fresh_profiler_stage_ordering(tmp_path: Path) -> None:
    run_root = tmp_path / "run"
    run_root.mkdir()
    run_hash = "scalable_hash"
    tile_key = (0, 0)
    tile_path = run_root / "tile-0-0.npz"
    bounds = (
        np.array([0.0, 0.0]),
        np.array([2.0, 2.0]),
        np.array([0.0, 0.0]),
        np.array([2.0, 2.0]),
    )
    stitched._save_tile(
        tile_path,
        stitched._tile_cache_key(run_hash, tile_key),
        np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64),
        np.array([[0, 1, 2]], dtype=np.int64),
        {"status": "completed"},
    )
    profiler = _RecordingProfiler()
    assembled = stitched._assemble_stitched_mesh(
        run_root=run_root,
        run_hash=run_hash,
        tsdf_backend="open3d_scalable",
        shared_volume_owner=[],
        tile_paths={tile_key: tile_path},
        tiles={tile_key: bounds},
        normalization_center=np.zeros(3, dtype=np.float64),
        normalization_scale=1.0,
        coordinate_transform=np.eye(3, dtype=np.float64),
        normalized_voxel_size=0.05,
        weld_match_tolerance_voxels=2.0,
        seam_plane_tolerance_voxels=2.0,
        profiler=profiler,  # type: ignore[arg-type]
    )

    assert assembled.checkpoint_reused is False
    assert (
        assembled.stitched_key
        == hashlib.sha256(
            json.dumps({"run": run_hash, "stitched_mesh": 2}, sort_keys=True).encode()
        ).hexdigest()
    )
    assert "stitching_seconds" in assembled.report_timings
    assert "mesh_extraction_seconds" not in assembled.report_timings
    assert "mesh_extraction_and_topology_seconds" not in assembled.report_timings
    stage_names = [e[1] for e in profiler.events if e[0] == "stage"]
    assert stage_names[0] == "stitched_checkpoint_lookup"
    assert stage_names[1] == "tile_stitching"
    assert "stitched_checkpoint_write" in stage_names
    assert stage_names[-1] == "scene_transform"
    assert "tile_stitching" in profiler.recorded


def test_shared_grid_checkpoint_reuse_clears_volume_owner(tmp_path: Path) -> None:
    run_root = tmp_path / "run"
    run_root.mkdir()
    run_hash = "shared_reuse"
    stitched_key = stitched._stitched_cache_key(run_hash, "shared_grid")
    stitched._save_tile(
        run_root / "stitched.npz",
        stitched_key,
        np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64),
        np.array([[0, 1, 2]], dtype=np.int64),
        {
            "welded_pairs": 0,
            "seam_boundary_edges": 0,
            "seam_boundary_length": 0.0,
            "shared_grid": True,
            "mesh_topology": {"stitched": {"boundary_edges": 3, "non_manifold_edges": 0}},
        },
    )
    owner = [object()]
    profiler = _RecordingProfiler()
    assembled = stitched._assemble_stitched_mesh(
        run_root=run_root,
        run_hash=run_hash,
        tsdf_backend="shared_grid",
        shared_volume_owner=owner,
        tile_paths={},
        tiles={},
        normalization_center=np.zeros(3, dtype=np.float64),
        normalization_scale=1.0,
        coordinate_transform=np.eye(3, dtype=np.float64),
        normalized_voxel_size=0.05,
        weld_match_tolerance_voxels=2.0,
        seam_plane_tolerance_voxels=2.0,
        profiler=profiler,  # type: ignore[arg-type]
    )

    assert owner == []
    assert assembled.checkpoint_reused is True
    assert "mesh_extraction_seconds" not in assembled.report_timings
    assert "mesh_extraction_and_topology_seconds" in assembled.report_timings
    assert [e for e in profiler.events if e[0] == "stage"] == [
        ("stage", "stitched_checkpoint_lookup"),
        ("stage", "scene_transform"),
    ]


def test_per_tile_checkpoint_rejects_stale_stitched_and_preserves_large_origin(
    tmp_path: Path,
) -> None:
    ply = tmp_path / "scene.ply"
    origin = np.array([100000.0, 200000.0, 300000.0], dtype=np.float64)
    header = (
        "ply\nformat binary_little_endian 1.0\nelement vertex 4\n"
        + "\n".join(
            f"property float {name}"
            for name in (
                "x",
                "y",
                "z",
                "scale_0",
                "scale_1",
                "scale_2",
                "rot_0",
                "rot_1",
                "rot_2",
                "rot_3",
                "opacity",
            )
        )
        + "\nend_header\n"
    ).encode("ascii")
    rows = b"".join(
        struct.pack(
            "<11f",
            float(origin[0] + dx),
            float(origin[1] + dy),
            float(origin[2] + dz),
            -3.0,
            -3.0,
            -3.0,
            1.0,
            0.0,
            0.0,
            0.0,
            2.0,
        )
        for dx, dy, dz in ((0, 0, 0), (10, 0, 0), (0, 10, 0), (10, 10, 10))
    )
    ply.write_bytes(header + rows)

    cfg = _minimal_config("open3d_scalable")
    cfg["scene"]["up_axis"] = "Z"
    work_dir = tmp_path / "work"
    render_calls = 0

    def fake_render(*args, **kwargs):
        nonlocal render_calls
        render_calls += 1
        lower = kwargs["tile_lower"]
        upper = kwargs["tile_upper"]
        center = (lower + upper) * 0.5
        half = (upper - lower) * 0.25
        verts = np.array(
            [
                [center[0] - half[0], center[1] - half[1], 0.0],
                [center[0] + half[0], center[1] - half[1], 0.0],
                [center[0], center[1] + half[1], 0.0],
            ],
            dtype=np.float64,
        )
        return verts, np.array([[0, 1, 2]], dtype=np.int64), 10

    def run(output: Path) -> dict:
        p1, p2, p3, p4, p5, p6, p7 = _cuda_patches()
        with (
            p1,
            p2,
            p3,
            p4,
            p5,
            p6,
            p7,
            patch.object(stitched, "_render_tile_mesh", fake_render),
            patch.object(stitched, "clip_tile", lambda v, f, lo, hi: (v, f)),
        ):
            return stitched.reconstruct_stitched(
                ply, output, cfg, device_name="cuda:0", work_dir=work_dir, overwrite=True
            )

    cold = run(tmp_path / "cold.usdc")
    assert cold["reconstruction_settings"]["seam_algorithm"] == 7
    assert cold["stitched_checkpoint_reused"] is False
    cold_render_calls = render_calls
    assert cold_render_calls > 0

    # Replace stitched.npz with a stale v1 key; tiles must still be reused while stitched reruns.
    run_hash = hashlib.sha256(
        json.dumps(cold["reconstruction_settings"], sort_keys=True).encode()
    ).hexdigest()
    run_root = work_dir / run_hash
    stale_key = hashlib.sha256(
        json.dumps({"run": run_hash, "stitched_mesh": 1}, sort_keys=True).encode()
    ).hexdigest()
    stitched._save_tile(
        run_root / "stitched.npz",
        stale_key,
        np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64),
        np.array([[0, 1, 2]], dtype=np.int64),
        {"welded_pairs": 999, "seam_boundary_edges": 0, "seam_boundary_length": 0.0},
    )

    resumed = run(tmp_path / "resumed.usdc")
    assert render_calls == cold_render_calls
    assert resumed["checkpoint_reused_tiles"] == resumed["tile_count"]
    assert resumed["stitched_checkpoint_reused"] is False
    assert resumed["welded_pairs"] == cold["welded_pairs"]

    # Source-frame coordinates with large origin must remain accurately placed.
    cold_mesh = load_mesh(tmp_path / "cold.usdc")
    resumed_mesh = load_mesh(tmp_path / "resumed.usdc")
    np.testing.assert_allclose(resumed_mesh.vertices, cold_mesh.vertices, rtol=0.0, atol=1e-6)
    assert np.all(cold_mesh.vertices[:, 0] > 99000.0)
    assert np.all(cold_mesh.vertices[:, 1] > 199000.0)
    assert np.all(cold_mesh.vertices[:, 2] > 299000.0)
