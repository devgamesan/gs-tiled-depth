"""Tests for tiling bucket boundaries, sparse grids, and shared-grid depth ownership (#375)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import torch
import yaml

from gs_tiled_depth import stitched, tiling
from gs_tiled_depth.virtual_depth import _mask_depth_to_tile_core

PROJECT_ROOT = Path(__file__).parents[1]


def _oracle_buckets(
    positions: np.ndarray,
    origin: np.ndarray,
    sizes: np.ndarray,
    overlap: np.ndarray,
    grid_low: np.ndarray,
    grid_high: np.ndarray,
    *,
    support_half_extents: np.ndarray | None = None,
    eligible: np.ndarray | None = None,
    source_indices: np.ndarray | None = None,
):
    ndim = len(sizes)
    pts = np.asarray(positions, dtype=np.float64)
    ext = (
        np.zeros_like(pts)
        if support_half_extents is None
        else np.asarray(support_half_extents[:, :ndim], dtype=np.float64)
    )
    vis = np.ones(len(pts), dtype=bool) if eligible is None else np.asarray(eligible, dtype=bool)
    core_counts: dict[tuple[int, ...], int] = {}
    candidates: dict[tuple[int, ...], np.ndarray] = {}
    ranges = [range(int(grid_low[d]), int(grid_high[d]) + 1) for d in range(ndim)]
    grid_tuples = (
        [(i, j) for i in ranges[0] for j in ranges[1]]
        if ndim == 2
        else [(i, j, k) for i in ranges[0] for j in ranges[1] for k in ranges[2]]
    )
    for tile in grid_tuples:
        tile_f = np.asarray(tile, dtype=np.float64)
        lower = origin + tile_f * sizes
        upper = origin + (tile_f + 1.0) * sizes
        is_final = [tile[d] == int(grid_high[d]) for d in range(ndim)]
        in_core = np.ones(len(pts), dtype=bool)
        for d in range(ndim):
            if is_final[d]:
                in_core &= (pts[:, d] >= lower[d]) & (pts[:, d] <= upper[d])
            else:
                in_core &= (pts[:, d] >= lower[d]) & (pts[:, d] < upper[d])
        count = int(np.count_nonzero(in_core))
        if count:
            core_counts[tile] = count

        exp_lower = lower - overlap
        exp_upper = upper + overlap
        in_exp = vis.copy()
        for d in range(ndim):
            if is_final[d]:
                in_exp &= (pts[:, d] + ext[:, d] >= exp_lower[d]) & (
                    pts[:, d] - ext[:, d] <= exp_upper[d]
                )
            else:
                in_exp &= (pts[:, d] + ext[:, d] >= exp_lower[d]) & (
                    pts[:, d] - ext[:, d] < exp_upper[d]
                )
        idx = np.flatnonzero(in_exp)
        if len(idx):
            candidates[tile] = source_indices[idx] if source_indices is not None else idx
    return core_counts, candidates


def test_buckets_match_direct_oracle_for_issue_357_rounded_boundary_2d_and_3d():
    # Issue #357 example: x = 0.25 - 2^-54 with origin=-1, size=0.25, overlap=0.125, extent=0.125.
    x_edge = np.float64(0.25 - 2.0**-54)
    origin_2d = np.array([-1.0, -1.0], dtype=np.float64)
    sizes_2d = np.array([0.25, 0.25], dtype=np.float64)
    overlap = 0.125
    grid_low_2d = np.array([0, 0], dtype=np.int64)
    grid_high_2d = np.array([7, 7], dtype=np.int64)

    positions_2d = np.array(
        [
            [x_edge, 0.125],  # Rounded subtraction shifts key from 4 to 5.
            [0.0, 0.0],  # Exact interior boundary.
            [1.0, 1.0],  # Exact outer corner.
            [np.nextafter(0.0, -1.0), 0.1],  # Adjacent float below boundary.
            [0.5, 0.5],  # Opacity-excluded.
            [0.375, 0.375],  # Conservative box corner test.
        ],
        dtype=np.float64,
    )
    support_2d = np.array(
        [
            [0.125, 0.0],
            [0.0, 0.0],
            [0.0, 0.0],
            [0.05, 0.05],
            [0.5, 0.5],
            [0.6, 0.6],
        ],
        dtype=np.float64,
    )
    eligible = np.array([True, True, True, True, False, True], dtype=bool)
    core_2d, buckets_2d = tiling._tile_gaussian_buckets_2d(
        positions_2d[:, 0],
        positions_2d[:, 1],
        origin_2d,
        0.25,
        overlap,
        None,
        support_2d,
        eligible,
        (grid_low_2d, grid_high_2d),
    )
    exp_core_2d, exp_buckets_2d = _oracle_buckets(
        positions_2d,
        origin_2d,
        sizes_2d,
        np.array([overlap, overlap]),
        grid_low_2d,
        grid_high_2d,
        support_half_extents=support_2d,
        eligible=eligible,
    )
    assert core_2d == exp_core_2d
    assert sum(core_2d.values()) == len(positions_2d)
    assert set(buckets_2d) == set(exp_buckets_2d)
    for key in exp_buckets_2d:
        np.testing.assert_array_equal(buckets_2d[key], exp_buckets_2d[key])
    # Key 3 is support-only for point 0 and must NOT be missed.
    assert 0 in buckets_2d[(3, 4)]

    # 3D counterpart.
    origin_3d = np.array([-1.0, -1.0, -1.0], dtype=np.float64)
    sizes_3d = np.array([0.25, 0.25, 0.25], dtype=np.float64)
    grid_low_3d = np.array([0, 0, 0], dtype=np.int64)
    grid_high_3d = np.array([7, 7, 7], dtype=np.int64)
    positions_3d = np.column_stack((positions_2d, np.array([0.125, 0.0, 1.0, 0.1, 0.5, 0.375])))
    support_3d = np.column_stack((support_2d, np.array([0.0, 0.0, 0.0, 0.05, 0.5, 0.6])))
    core_3d, buckets_3d = tiling._tile_gaussian_buckets_3d(
        positions_3d,
        origin_3d,
        sizes_3d,
        np.full(3, overlap),
        None,
        support_3d,
        eligible,
        (grid_low_3d, grid_high_3d),
    )
    exp_core_3d, exp_buckets_3d = _oracle_buckets(
        positions_3d,
        origin_3d,
        sizes_3d,
        np.full(3, overlap),
        grid_low_3d,
        grid_high_3d,
        support_half_extents=support_3d,
        eligible=eligible,
    )
    assert core_3d == exp_core_3d
    assert sum(core_3d.values()) == len(positions_3d)
    assert set(buckets_3d) == set(exp_buckets_3d)
    for key in exp_buckets_3d:
        np.testing.assert_array_equal(buckets_3d[key], exp_buckets_3d[key])
    assert 0 in buckets_3d[(3, 4, 4)]


def test_conservative_box_corner_coverage_3d():
    # Sphere of radius 0.6 centered at (0.5, 0.5, 0.5) has corner distance sqrt(0.5) > 0.6,
    # yet its axis-aligned support box intersects cell (1, 1, 0).
    positions = np.array([[0.5, 0.5, 0.5]], dtype=np.float64)
    support = np.array([[0.6, 0.6, 0.6]], dtype=np.float64)
    _, buckets = tiling._tile_gaussian_buckets_3d(
        positions,
        np.zeros(3),
        np.ones(3),
        np.zeros(3),
        support_half_extents=support,
        grid_bounds=(np.array([0, 0, 0]), np.array([1, 1, 1])),
    )
    assert (1, 1, 0) in buckets
    assert np.array_equal(buckets[(1, 1, 0)], [0])


def test_boundary_counts_sum_to_total_including_final_corner_and_multiple_groups():
    positions = np.array(
        [
            [0.5, 0.5, 0.5],  # Interior (0,0,0)
            [1.0, 0.5, 0.5],  # Interior boundary -> (1,0,0)
            [1.5, 1.5, 1.5],  # Final cell interior -> (1,1,1)
            [2.0, 1.5, 1.5],  # Final X face -> merged into (1,1,1)
            [1.5, 2.0, 1.5],  # Final Y face -> merged into (1,1,1)
            [1.5, 1.5, 2.0],  # Final Z face -> merged into (1,1,1)
            [2.0, 2.0, 2.0],  # Final corner -> merged into (1,1,1)
        ],
        dtype=np.float64,
    )
    core_2d, _ = tiling._tile_gaussian_buckets_2d(
        positions[:, 0],
        positions[:, 1],
        np.zeros(2),
        1.0,
        0.0,
        grid_bounds=(np.array([0, 0]), np.array([1, 1])),
    )
    assert sum(core_2d.values()) == len(positions)
    assert core_2d[(1, 1)] == 5

    core_3d, _ = tiling._tile_gaussian_buckets_3d(
        positions,
        np.zeros(3),
        np.ones(3),
        np.zeros(3),
        grid_bounds=(np.array([0, 0, 0]), np.array([1, 1, 1])),
    )
    assert sum(core_3d.values()) == len(positions)
    assert core_3d[(1, 1, 1)] == 5


def test_wide_vertical_origin_and_distant_anchor_retain_candidates_and_reject_overflow():
    # Vertical origin -4294967296 with Z in [0, 2] yields keys 4294967296 and 4294967297.
    spec = tiling._tile_grid_spec_3d(
        np.array([0.0, 0.0, 0.0]),
        np.array([2.0, 2.0, 2.0]),
        1.0,
        1.0,
        np.array([0.0, 0.0]),
        -4294967296.0,
    )
    assert spec.total_tiles == 8
    assert int(spec.low[2]) == 4294967296
    assert int(spec.high[2]) == 4294967297

    positions = np.array([[0.5, 0.5, 0.5], [1.5, 1.5, 1.5]], dtype=np.float64)
    core_counts, buckets = tiling._tile_gaussian_buckets_3d(
        positions,
        spec.origin,
        spec.sizes,
        np.zeros(3),
        grid_bounds=(spec.low, spec.high),
    )
    assert sum(core_counts.values()) == 2
    assert (0, 0, 4294967296) in buckets
    assert (1, 1, 4294967297) in buckets

    # Distant horizontal anchor beyond int32 range.
    spec_2d = tiling._tile_grid_spec(
        np.array([0.0, 0.0, 0.0]),
        np.array([2.0, 2.0, 1.0]),
        1.0,
        1.0,
        np.array([-5_000_000_000.0, 0.0]),
        np.array([0.0, 0.0]),
    )
    assert spec_2d.total_tiles == 4
    core_2d, buckets_2d = tiling._tile_gaussian_buckets_2d(
        positions[:, 0],
        positions[:, 1],
        spec_2d.origin,
        1.0,
        0.0,
        grid_bounds=(spec_2d.low, spec_2d.high),
    )
    assert sum(core_2d.values()) == 2
    assert len(buckets_2d) == 2

    # Unrepresentable keys must fail clearly before allocation.
    with pytest.raises(ValueError, match="representable integer range"):
        tiling._tile_grid_spec_3d(
            np.array([0.0, 0.0, 0.0]),
            np.array([2.0, 2.0, 2.0]),
            1.0,
            1.0,
            np.array([0.0, 0.0]),
            -1e18,
        )
    with pytest.raises(ValueError, match="representable integer range"):
        tiling._tile_gaussian_buckets_3d(
            positions,
            np.array([0.0, 0.0, -1e18]),
            np.ones(3),
            np.zeros(3),
        )


def test_sparse_grid_spec_avoids_full_allocation_and_preserves_seam_metrics():
    spec = tiling._tile_grid_spec_3d(
        np.array([0.0, 0.0, 0.0]),
        np.array([1024.0, 1024.0, 16.0]),
        1.0,
        1.0,
        np.array([0.0, 0.0]),
        0.0,
    )
    assert spec.total_tiles == 1024 * 1024 * 16
    active = spec.materialize([(0, 0, 0)])
    assert len(active) == 1
    assert np.all(np.isneginf(active[(0, 0, 0)][2]))
    assert np.all(np.isfinite(active[(0, 0, 0)][3]))

    # Seam metrics with grid_bounds match full materialized neighbor check.
    vertices = np.array([[1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [1.0, 0.0, 1.0]], dtype=np.float64)
    faces = np.array([[0, 1, 2]], dtype=np.int64)
    edges_sparse, length_sparse = tiling._shared_grid_seam_metrics(
        vertices, faces, active, 3, 1e-6, grid_bounds=(spec.low, spec.high)
    )
    assert edges_sparse == 3
    assert length_sparse == pytest.approx(2.0 + np.sqrt(2.0))


def test_explicit_selected_tiles_and_mixed_wide_support_splitting():
    rng = np.random.default_rng(0)
    n_ord = 999
    positions = np.full((n_ord + 1, 3), 0.5, dtype=np.float64)
    support = np.full((n_ord + 1, 3), 0.1, dtype=np.float64)
    support[-1] = 4.0  # One wide support spanning -4..4 on all axes.
    source_indices = np.arange(100, 100 + len(positions), dtype=np.int64)
    grid_bounds = (np.array([-4, -4, -4]), np.array([4, 4, 4]))

    subgroups = list(
        tiling._iter_support_subgroups(
            np.arange(len(positions)),
            positions,
            support,
            np.zeros(3),
            np.ones(3),
            np.full(3, 0.125),
            grid_bounds,
        )
    )
    # Mixed group splits into ordinary (999 pts, 1 tile) and wide (1 pt, 729 tiles).
    assert len(subgroups) == 2
    costs = sum(len(idx) * int(np.prod(hi - lo + 1)) for idx, _, _, lo, hi in subgroups)
    assert costs < 10_000

    _, full_buckets = tiling._tile_gaussian_buckets_3d(
        positions,
        np.zeros(3),
        np.ones(3),
        np.full(3, 0.125),
        source_indices,
        support,
        None,
        grid_bounds,
    )
    target = {(0, 0, 0), (3, -2, 1)}
    _, subset_buckets = tiling._tile_gaussian_buckets_3d(
        positions,
        np.zeros(3),
        np.ones(3),
        np.full(3, 0.125),
        source_indices,
        support,
        None,
        grid_bounds,
        selected_tiles=target,
    )
    assert set(subset_buckets) == target
    for key in target:
        np.testing.assert_array_equal(subset_buckets[key], full_buckets[key])

    # Sanity check with jittered positions and source_indices ordering.
    jitter = positions + rng.uniform(-0.01, 0.01, size=positions.shape)
    _, full_j = tiling._tile_gaussian_buckets_2d(
        jitter[:, 0], jitter[:, 1], np.zeros(2), 1.0, 0.125, source_indices, support
    )
    _, sub_j = tiling._tile_gaussian_buckets_2d(
        jitter[:, 0],
        jitter[:, 1],
        np.zeros(2),
        1.0,
        0.125,
        source_indices,
        support,
        selected_tiles={(0, 0)},
    )
    assert set(sub_j) == {(0, 0)}
    np.testing.assert_array_equal(sub_j[(0, 0)], full_j[(0, 0)])


def test_shared_grid_outer_boundary_ownership_2d_and_3d():
    # Single pixel centered at world point (x, y, z) using identity intrinsic/pose.
    intrinsic = np.array([[1.0, 0.0, 0.5], [0.0, 1.0, 0.5], [0.0, 0.0, 1.0]], dtype=np.float64)

    def _owners_for_point(point: tuple[float, float, float], grid_spec: tiling._TileGridSpec):
        x, y, z = point
        depth = np.array([[1.0]], dtype=np.float32)
        pose = np.eye(4, dtype=np.float64)
        pose[0, 3] = -x
        pose[1, 3] = -y
        pose[2, 3] = 1.0 - z
        ndim = grid_spec.dimensions
        owners = []
        for key, (lower, upper, _, clip_upper) in grid_spec.materialize().items():
            masked = _mask_depth_to_tile_core(
                depth,
                intrinsic,
                pose,
                lower,
                upper,
                ndim,
                upper_inclusive=np.isposinf(clip_upper[:ndim]),
            )
            if np.count_nonzero(masked):
                owners.append(key)
        return owners

    spec_2d = tiling._tile_grid_spec(
        np.array([-1.0, -1.0, 0.0]),
        np.array([1.0, 1.0, 1.0]),
        1.0,
        0.1,
        np.array([-1.0, -0.5]),
        np.array([0.0, 1.0]),
    )
    assert _owners_for_point((0.0, 0.5, 1.0), spec_2d) == [(1, 1)]
    assert _owners_for_point((1.0, 0.5, 1.0), spec_2d) == [(1, 1)]
    assert _owners_for_point((1.0, 1.0, 1.0), spec_2d) == [(1, 1)]
    assert _owners_for_point((1.01, 0.5, 1.0), spec_2d) == []
    assert _owners_for_point((0.5, 1.01, 1.0), spec_2d) == []

    spec_3d = tiling._tile_grid_spec_3d(
        np.array([-1.0, -1.0, -1.0]),
        np.array([1.0, 1.0, 1.0]),
        1.0,
        1.0,
        np.array([-1.0, -1.0]),
        -1.0,
    )
    assert _owners_for_point((0.0, 0.0, 0.0), spec_3d) == [(1, 1, 1)]
    assert _owners_for_point((1.0, 0.5, 0.5), spec_3d) == [(1, 1, 1)]
    assert _owners_for_point((1.0, 1.0, 1.0), spec_3d) == [(1, 1, 1)]
    assert _owners_for_point((1.01, 1.0, 1.0), spec_3d) == []
    assert _owners_for_point((1.0, 1.0, 1.01), spec_3d) == []


def test_shared_grid_zero_valid_pixels_reports_empty_depth(tmp_path: Path):
    run_root = tmp_path / "run"
    run_root.mkdir()
    bounds = (
        np.array([0.0, 0.0]),
        np.array([1.0, 1.0]),
        np.array([-np.inf, -np.inf]),
        np.array([np.inf, np.inf]),
    )
    with (
        patch.object(
            stitched,
            "_render_tile_mesh",
            return_value=(np.empty((0, 3)), np.empty((0, 3), dtype=np.int64), 0),
        ),
        patch.object(torch.cuda, "reset_peak_memory_stats", return_value=None),
        patch.object(torch.cuda, "max_memory_allocated", return_value=0),
        patch.object(torch.cuda, "empty_cache", return_value=None),
    ):
        entry, _, _, status, _ = stitched._reconstruct_single_tile(
            key=(0, 0),
            tile_label="[tile 1/1 (0, 0)]",
            tile_bounds=bounds,
            normalized_minimum=np.array([0.0, 0.0, 0.0]),
            normalized_maximum=np.array([1.0, 1.0, 1.0]),
            run_root=run_root,
            run_hash="h",
            tsdf_backend="shared_grid",
            use_3d_tiling=False,
            core_counts={(0, 0): 1},
            candidate_indices={(0, 0): np.array([0], dtype=np.int64)},
            data=SimpleNamespace(),
            normalization_center=np.zeros(3),
            normalization_scale=1.0,
            normalized_voxel_size=0.1,
            truncation_voxels=4.0,
            views=4,
            resolution=(32, 32),
            fov_degrees=60.0,
            alpha_threshold=0.5,
            camera_margin=1.1,
            clip_radius_factor=2.0,
            device=torch.device("cpu"),
            up_axis="Z",
            profiler=None,
            tsdf_settings={"backend": "shared_grid"},
            depth_method="expected",
            camera_layout="orbit",
            nbv_settings={},
            meters_per_unit=1.0,
            artifact_dir=None,
            shared_volume=object(),
            capture=None,
            capture_tile=lambda *args: None,
            tile_simplification_enabled=False,
            tile_simplification_ratio=1.0,
            tile_simplification_preserve_border=True,
            run_gpu_peak_memory_bytes=0,
        )
    assert status == "empty-depth"
    assert entry["status"] == "empty-depth"


def test_checkpoint_version_bump_and_other_backend_compatibility():
    common = {
        "source_sha256": "abc",
        "tile_size": 1.0,
        "overlap": 0.1,
        "voxel_size": 0.05,
        "views": 8,
        "resolution": (64, 64),
        "fov_degrees": 60.0,
        "alpha_threshold": 0.5,
        "camera_margin": 1.1,
        "clip_radius_factor": 2.0,
        "truncation_voxels": 4.0,
        "anchor_center": None,
        "anchor_size": None,
        "weld_match_tolerance_voxels": 0.5,
        "seam_plane_tolerance_voxels": 0.5,
        "normalization_scale": 1.0,
        "normalization_center": np.zeros(3),
        "normalized_tile_size": 1.0,
        "normalized_overlap": 0.1,
        "normalized_voxel_size": 0.05,
        "depth_method": "median",
        "camera_layout": "orbit",
        "nbv_settings": {},
        "meters_per_unit": 1.0,
        "tsdf_backend": "open3d_scalable",
        "tsdf_settings": {"backend": "open3d_scalable"},
        "use_3d_tiling": False,
        "vertical_tile_size": None,
        "vertical_overlap": 0.0,
        "vertical_grid_origin": 0.0,
        "normalized_vertical_origin": None,
        "floater_removal": {"enabled": False},
        "tile_simplification_enabled": False,
        "tile_simplification_ratio": 1.0,
        "tile_simplification_preserve_border": True,
        "up_axis": "Z",
        "selected_tiles": None,
    }
    meta = stitched._build_generation_metadata(**common)
    assert meta["tile_assignment"] == 3

    run_hash = "run123"
    assert (
        stitched._stitched_cache_key(run_hash, "open3d_scalable")
        == hashlib.sha256(
            json.dumps({"run": run_hash, "stitched_mesh": 1}, sort_keys=True).encode()
        ).hexdigest()
    )
    assert (
        stitched._stitched_cache_key(run_hash, "fvdb_sparse")
        == hashlib.sha256(
            json.dumps({"run": run_hash, "stitched_mesh": 1}, sort_keys=True).encode()
        ).hexdigest()
    )
    assert (
        stitched._stitched_cache_key(run_hash, "shared_grid")
        == hashlib.sha256(
            json.dumps({"run": run_hash, "stitched_mesh": 3}, sort_keys=True).encode()
        ).hexdigest()
    )
    assert (
        stitched._stitched_cache_key(run_hash, "shared_grid")
        != hashlib.sha256(
            json.dumps({"run": run_hash, "stitched_mesh": 2}, sort_keys=True).encode()
        ).hexdigest()
    )


def test_shared_grid_caller_skips_volume_and_render_on_cache_hit_and_guards_save_maps(
    tmp_path: Path,
):
    import sys

    from test_tiled_depth_cli import write_gaussian_ply

    from gs_tiled_depth.config import load_config

    ply = tmp_path / "scene.ply"
    write_gaussian_ply(
        ply,
        values=np.array(
            [
                [0.0, 0.0, 0.0, 4.0, -3.0, -3.0, -3.0, 1.0, 0.0, 0.0, 0.0],
                [1.5, 1.5, 0.0, 4.0, -3.0, -3.0, -3.0, 1.0, 0.0, 0.0, 0.0],
            ],
            dtype=np.float32,
        ),
    )
    raw_cfg = yaml.safe_load((PROJECT_ROOT / "pipeline_config.outdoor.sample.yaml").read_text())
    raw_cfg["scene"]["up_axis"] = "Z"
    raw_cfg["pipelines"]["reconstruction"]["floater_removal"]["enabled"] = False
    raw_cfg["pipelines"]["reconstruction"]["tiling"].update({"tile_size": 1.0, "overlap": 0.0})
    raw_cfg["pipelines"]["reconstruction"]["virtual_depth"].update(
        {"camera_layout": "orbit", "method": "expected", "views": 4, "resolution": [32, 32]}
    )
    raw_cfg["pipelines"]["reconstruction"]["tsdf"].update(
        {"backend": "shared_grid", "voxel_size": 0.1}
    )
    for section in (
        "cleaning",
        "hole_filling",
        "smoothing",
        "simplification",
        "remeshing",
        "local_shrinkwrap",
        "topology_validation",
    ):
        raw_cfg["pipelines"]["mesh_postprocess"][section]["enabled"] = False
    pf = raw_cfg["pipelines"]["mesh_postprocess"]["plane_flattening"]
    pf.update({"floor": False, "stairs": False, "walls": False, "ceiling": False})
    pf["semantic"]["enabled"] = False
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(yaml.safe_dump(raw_cfg), encoding="utf-8")
    cfg = load_config(cfg_path)

    volume_constructions = 0
    render_calls = 0

    class FakeScalableVolume:
        def __init__(self, **kwargs):
            nonlocal volume_constructions
            volume_constructions += 1

        def extract_triangle_mesh(self):
            return SimpleNamespace(
                vertices=np.array(
                    [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64
                ),
                triangles=np.array([[0, 1, 2]], dtype=np.int64),
            )

    fake_o3d = SimpleNamespace(
        pipelines=SimpleNamespace(
            integration=SimpleNamespace(
                ScalableTSDFVolume=FakeScalableVolume,
                TSDFVolumeColorType=SimpleNamespace(NoColor=0),
            )
        )
    )

    def fake_render(*args, **kwargs):
        nonlocal render_calls
        render_calls += 1
        return np.empty((0, 3)), np.empty((0, 3), dtype=np.int64), 12

    work_dir = tmp_path / "work"
    out = tmp_path / "out.usdc"
    with (
        patch.dict(sys.modules, {"open3d": fake_o3d}),
        patch.object(torch.cuda, "is_available", return_value=True),
        patch.object(torch.cuda, "device_count", return_value=1),
        patch.object(torch.cuda, "set_device", return_value=None),
        patch.object(torch.cuda, "reset_peak_memory_stats", return_value=None),
        patch.object(torch.cuda, "max_memory_allocated", return_value=1024),
        patch.object(torch.cuda, "empty_cache", return_value=None),
        patch.object(stitched, "_render_tile_mesh", fake_render),
    ):
        first = stitched._reconstruct_stitched(ply, out, cfg, "cuda:0", work_dir, None, True, None)
        assert volume_constructions == 1
        assert render_calls == first["tile_count"]
        assert first["stitched_checkpoint_reused"] is False

        # Second identical run must hit stitched.npz before volume setup or rendering.
        volume_constructions = 0
        render_calls = 0
        second = stitched._reconstruct_stitched(ply, out, cfg, "cuda:0", work_dir, None, True, None)
        assert volume_constructions == 0
        assert render_calls == 0
        assert second["stitched_checkpoint_reused"] is True
        assert second["checkpoint_reused_tiles"] == first["tile_count"]
        assert [t["valid_depth_pixels"] for t in second["tiles"]] == [
            t["valid_depth_pixels"] for t in first["tiles"]
        ]
        assert [t["status"] for t in second["tiles"]] == [t["status"] for t in first["tiles"]]
        assert second["seam_boundary_edges"] == first["seam_boundary_edges"]
        assert second["mesh_topology"] == first["mesh_topology"]

        # save_maps guard must still reject an existing work directory with stitched.npz.
        cfg_maps = yaml.safe_load(yaml.safe_dump(cfg))
        cfg_maps["pipelines"]["reconstruction"]["virtual_depth"]["save_maps"] = True
        with pytest.raises(ValueError, match="save_maps requires a fresh work directory"):
            stitched._reconstruct_stitched(
                ply, tmp_path / "out_maps.usdc", cfg_maps, "cuda:0", work_dir, None, True, None
            )
