"""Unit tests for NBV camera placement, config defaults, VRAM chunking, and checkpoints."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import torch
import yaml

from gs_tiled_depth import config as cfg_mod
from gs_tiled_depth import stitched, virtual_depth
from gs_tiled_depth.config import load_config

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _base_config() -> dict:
    return load_config(PROJECT_ROOT / "pipeline_config.outdoor.sample.yaml")


def _write_yaml(tmp_path: Path, data: dict) -> Path:
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    return path


def _hollow_box_points(half: float = 2.0, n_per_face: int = 20) -> tuple[np.ndarray, np.ndarray]:
    """Create a 6-sided hollow cube shell of Gaussians centered at the origin."""
    lin = np.linspace(-half, half, n_per_face)
    u, v = np.meshgrid(lin, lin)
    u, v = u.ravel(), v.ravel()
    faces = []
    for axis in range(3):
        for sign in (-half, half):
            pts = np.zeros((len(u), 3), dtype=np.float32)
            other = [a for a in range(3) if a != axis]
            pts[:, axis] = sign
            pts[:, other[0]] = u
            pts[:, other[1]] = v
            faces.append(pts)
    points = np.vstack(faces)
    opacity = np.full(len(points), 0.9, dtype=np.float32)
    return points, opacity


def test_config_defaults_and_nbv_validation(tmp_path: Path):
    cfg = _base_config()
    vd = cfg["pipelines"]["reconstruction"]["virtual_depth"]
    assert vd["camera_layout"] == "nbv"
    assert vd["method"] == "median"
    assert "nbv" not in vd
    assert virtual_depth.DEFAULT_NBV_SETTINGS["orbit_views"] == 24
    assert virtual_depth.DEFAULT_NBV_SETTINGS["patience"] == 3
    assert virtual_depth.DEFAULT_NBV_SETTINGS["preview_shortlist_size"] == 6
    assert virtual_depth.DEFAULT_NBV_SETTINGS["preview_resolution"] == 96
    assert cfg["pipelines"]["reconstruction"]["tiling"]["mode"] == "2d"

    # Omitting camera_layout and method defaults to nbv + median.
    omitted = _base_config()
    omitted["pipelines"]["reconstruction"]["virtual_depth"].pop("camera_layout")
    omitted["pipelines"]["reconstruction"]["virtual_depth"].pop("method")
    loaded = load_config(_write_yaml(tmp_path, omitted))
    assert loaded["pipelines"]["reconstruction"]["virtual_depth"]["camera_layout"] == "nbv"
    assert loaded["pipelines"]["reconstruction"]["virtual_depth"]["method"] == "median"

    # Omitting method with camera_layout: orbit keeps legacy expected default.
    orb = _base_config()
    orb["pipelines"]["reconstruction"]["virtual_depth"]["camera_layout"] = "orbit"
    orb["pipelines"]["reconstruction"]["virtual_depth"].pop("method")
    loaded_orb = load_config(_write_yaml(tmp_path, orb))
    assert loaded_orb["pipelines"]["reconstruction"]["virtual_depth"]["method"] == "expected"

    # Invalid camera_layout rejected.
    bad = _base_config()
    bad["pipelines"]["reconstruction"]["virtual_depth"]["camera_layout"] = "spiral"
    with pytest.raises(ValueError, match="camera_layout must be nbv or orbit"):
        load_config(_write_yaml(tmp_path, bad))

    # Unknown nbv key rejected.
    bad_key = _base_config()
    bad_key["pipelines"]["reconstruction"]["virtual_depth"]["nbv"] = {"extra": 1}
    with pytest.raises(ValueError, match="unknown setting virtual_depth.nbv.extra"):
        load_config(_write_yaml(tmp_path, bad_key))

    # Invalid nbv bounds rejected.
    for key, value, pattern in [
        ("orbit_views", -1, r"nbv\.orbit_views must be an integer ≥ 0"),
        ("max_positions", 0, r"nbv\.max_positions must be an integer ≥ 1"),
        ("interior_fov_degrees", 180, r"nbv\.interior_fov_degrees"),
        ("interior_near_units", 0.0, r"nbv\.interior_near_units"),
        ("target_coverage", 1.1, r"nbv\.target_coverage"),
        ("min_gain", -0.01, r"nbv\.min_gain"),
        ("patience", 0, r"nbv\.patience must be an integer ≥ 1"),
        (
            "preview_shortlist_size",
            -1,
            r"nbv\.preview_shortlist_size must be an integer ≥ 0",
        ),
        (
            "preview_resolution",
            31,
            r"nbv\.preview_resolution must be an integer ≥ 32",
        ),
    ]:
        invalid = _base_config()
        invalid["pipelines"]["reconstruction"]["virtual_depth"]["nbv"] = {key: value}
        with pytest.raises(ValueError, match=pattern):
            load_config(_write_yaml(tmp_path, invalid))


def test_enclosure_and_candidate_pool_stay_inside_room():
    points, opacity = _hollow_box_points(half=2.0, n_per_face=21)
    lo = np.array([-4.0, -4.0, -4.0], dtype=np.float64)
    hi = np.array([4.0, 4.0, 4.0], dtype=np.float64)
    grid, cell_size, dims, _ = virtual_depth._build_occupancy_grid(points, opacity, lo, hi, 0.25)

    inside = np.array([[0.0, 0.0, 0.0]], dtype=np.float64)
    outside = np.array([[3.2, 3.2, 3.2]], dtype=np.float64)
    assert virtual_depth._enclosure_scores(inside, grid, lo, cell_size, dims).sum() == 6
    assert virtual_depth._enclosure_scores(outside, grid, lo, cell_size, dims).sum() == 0

    cands1, _, _, _ = virtual_depth._build_nbv_candidate_pool(
        points, opacity, lo, hi, scale=1.0, voxel_size=0.05, seed=156
    )
    cands2, _, _, _ = virtual_depth._build_nbv_candidate_pool(
        points, opacity, lo, hi, scale=1.0, voxel_size=0.05, seed=156
    )
    assert len(cands1) > 0
    np.testing.assert_array_equal(cands1, cands2)
    # Every selected candidate must lie strictly inside the hollow box.
    assert np.all(np.abs(cands1) < 2.0)


def test_los_scorer_blocks_wall_and_direction_filter_selects_visible_axis():
    # Vertical wall at x = 0 blocking (+x) line of sight from (-1, 0, 0) to (+1, 0, 0).
    lin = np.linspace(-2.0, 2.0, 25)
    yy, zz = np.meshgrid(lin, lin)
    wall = np.column_stack((np.zeros(yy.size), yy.ravel(), zz.ravel())).astype(np.float32)
    opacity = np.full(len(wall), 0.9, dtype=np.float32)
    lo = np.array([-3.0, -3.0, -3.0], dtype=np.float64)
    hi = np.array([3.0, 3.0, 3.0], dtype=np.float64)
    grid, cell_size, dims, _ = virtual_depth._build_occupancy_grid(wall, opacity, lo, hi, 0.25)

    uncov = np.array([[1.2, 0.0, 0.0], [-1.8, 0.0, 0.0]], dtype=np.float32)
    cands = np.array([[-1.0, 0.0, 0.0], [0.5, 0.0, 0.0]], dtype=np.float64)
    scores = virtual_depth._score_nbv_candidates_los(cands, uncov, grid, lo, cell_size, dims, 1.0)
    # Both candidates see only the probe on their own side of the wall.
    np.testing.assert_array_equal(scores, np.array([1, 1], dtype=np.int32))

    # From (-1, 0, 0), only the -x direction (index 3) sees the uncovered probe at (-1.8, 0, 0).
    dir_counts = virtual_depth._nbv_visible_directions(
        np.array([-1.0, 0.0, 0.0]),
        uncov,
        virtual_depth._AXIAL_6_DIRECTIONS,
        90.0,
        grid,
        lo,
        cell_size,
        dims,
        1.0,
    )
    assert dir_counts[3] == 1  # -x
    assert dir_counts[0] == 0  # +x blocked by wall


def test_tile_interior_box_supports_2d_and_3d():
    pts = np.array([[0.0, 0.0, -1.0], [1.0, 1.0, 5.0]], dtype=np.float32)
    lo2, hi2 = virtual_depth._tile_interior_box(
        pts, np.array([0.0, 0.0]), np.array([2.0, 2.0]), 1.0
    )
    assert lo2.shape == (3,) and hi2.shape == (3,)
    assert hi2[2] - lo2[2] >= 3.0

    lo3, hi3 = virtual_depth._tile_interior_box(
        pts, np.array([0.0, 0.0, 1.0]), np.array([2.0, 2.0, 3.0]), 1.0
    )
    np.testing.assert_array_equal(lo3, np.array([0.0, 0.0, 1.0]))
    np.testing.assert_array_equal(hi3, np.array([2.0, 2.0, 3.0]))


def test_median_chunking_matches_unsplit_result(monkeypatch):
    """Forcing tiny chunks inside _render_opacity_median must produce identical depths."""
    import gsplat.cuda._wrapper as wrapper

    height, width = 8, 8
    # Build sorted pixel_ids with 3 Gaussians per pixel across 6 pixels.
    pixel_ids = torch.tensor([1, 1, 1, 2, 2, 5, 5, 5, 7, 7, 7, 7], dtype=torch.int32)
    gaussian_ids = torch.arange(len(pixel_ids), dtype=torch.int32)
    means2d = torch.stack(
        (
            (pixel_ids % width).float() + 0.5,
            torch.div(pixel_ids, width, rounding_mode="floor").float() + 0.5,
        ),
        dim=-1,
    )
    conics = torch.tensor([[1.0, 0.0, 1.0]], dtype=torch.float32).repeat(len(pixel_ids), 1)
    opacities = torch.linspace(0.25, 0.65, len(pixel_ids), dtype=torch.float32)
    depths = torch.linspace(1.0, 4.0, len(pixel_ids), dtype=torch.float32)
    final_alpha = torch.full((1, height, width, 1), 0.7, dtype=torch.float32)
    meta = {
        "means2d": means2d,
        "conics": conics,
        "opacities": opacities,
        "depths": depths,
        "isect_offsets": torch.tensor([[[0]]], dtype=torch.int32),
        "flatten_ids": torch.arange(len(pixel_ids), dtype=torch.int32),
        "width": width,
        "height": height,
        "tile_size": 16,
    }

    monkeypatch.setattr(
        wrapper,
        "rasterize_to_indices_in_range",
        lambda *args, **kwargs: (gaussian_ids, pixel_ids, None),
    )

    with monkeypatch.context() as m:
        m.setattr(virtual_depth, "_MEDIAN_CHUNK_INTERSECTIONS", 1_000_000)
        ref = virtual_depth._render_opacity_median(meta, final_alpha)

    with monkeypatch.context() as m:
        m.setattr(virtual_depth, "_MEDIAN_CHUNK_INTERSECTIONS", 2)
        chunked = virtual_depth._render_opacity_median(meta, final_alpha)

    torch.testing.assert_close(chunked, ref, rtol=0.0, atol=0.0)


def test_nbv_checkpoint_keys_invalidate_and_preserve_orbit(tmp_path: Path):
    """Run a tiny mock generation hash check via stitched._reconstruct_stitched."""
    import struct

    ply = tmp_path / "scene.ply"
    header = (
        "ply\nformat binary_little_endian 1.0\nelement vertex 4\n"
        + "".join(
            f"property float {p}\n"
            for p in (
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
        + "end_header\n"
    ).encode("ascii")
    rows = b"".join(
        struct.pack("<11f", x, y, z, -3.0, -3.0, -3.0, 1.0, 0.0, 0.0, 0.0, 2.0)
        for x, y, z in ((0, 0, 0), (1, 0, 0), (0, 1, 0), (1, 1, 1))
    )
    ply.write_bytes(header + rows)

    def run_hash_for(cfg: dict) -> dict:
        cfg["pipelines"]["reconstruction"]["virtual_depth"]["median_backend"] = "torch"
        out = tmp_path / "out.usdc"
        cfg["pipelines"]["mesh_postprocess"]["cleaning"]["enabled"] = False
        cfg["pipelines"]["mesh_postprocess"]["hole_filling"]["enabled"] = False
        cfg["pipelines"]["mesh_postprocess"]["smoothing"]["enabled"] = False
        cfg["pipelines"]["mesh_postprocess"]["plane_flattening"]["floor"] = False
        cfg["pipelines"]["mesh_postprocess"]["plane_flattening"]["stairs"] = False
        cfg["pipelines"]["mesh_postprocess"]["plane_flattening"]["semantic"]["enabled"] = False
        cfg["pipelines"]["mesh_postprocess"]["simplification"]["enabled"] = False

        def fake_render(*args, **kwargs):
            verts = np.array([[0.0, 0.0, 0.0], [0.5, 0.0, 0.0], [0.0, 0.5, 0.0]])
            faces = np.array([[0, 1, 2]], dtype=np.int64)
            return verts, faces, 100

        with (
            patch.object(torch.cuda, "is_available", return_value=True),
            patch.object(torch.cuda, "device_count", return_value=1),
            patch.object(torch.cuda, "set_device", return_value=None),
            patch.object(torch.cuda, "reset_peak_memory_stats", return_value=None),
            patch.object(torch.cuda, "max_memory_allocated", return_value=0),
            patch.object(torch.cuda, "empty_cache", return_value=None),
            patch.object(stitched, "_render_tile_mesh", fake_render),
        ):
            report = stitched._reconstruct_stitched(
                ply, out, cfg, "cuda:0", tmp_path / "work", None, True, None
            )
        return report["reconstruction_settings"]

    cfg_orbit = _base_config()
    cfg_orbit["pipelines"]["reconstruction"]["virtual_depth"]["camera_layout"] = "orbit"
    cfg_orbit["pipelines"]["reconstruction"]["virtual_depth"]["method"] = "expected"
    gen_orbit = run_hash_for(cfg_orbit)
    assert "virtual_depth_camera_layout" not in gen_orbit
    assert "virtual_depth_nbv_settings" not in gen_orbit

    cfg_nbv6 = _base_config()
    gen_nbv6 = run_hash_for(cfg_nbv6)
    assert gen_nbv6["virtual_depth_camera_layout"] == "nbv"
    assert gen_nbv6["virtual_depth_nbv_algorithm"] == 4
    assert gen_nbv6["virtual_depth_nbv_settings"]["orbit_views"] == 24
    assert gen_nbv6["virtual_depth_nbv_settings"]["patience"] == 3
    assert gen_nbv6["virtual_depth_nbv_settings"]["preview_shortlist_size"] == 6
    assert gen_nbv6["virtual_depth_nbv_settings"]["preview_resolution"] == 96

    full_config = load_config(PROJECT_ROOT / "docs/templates/pipeline_config.full.yaml")
    gen_full = run_hash_for(full_config)
    assert json.dumps(gen_nbv6, sort_keys=True) == json.dumps(gen_full, sort_keys=True)

    cfg_nbv_p2 = _base_config()
    cfg_nbv_p2["pipelines"]["reconstruction"]["virtual_depth"]["nbv"] = {"patience": 2}
    gen_nbv_p2 = run_hash_for(cfg_nbv_p2)

    cfg_nbv12 = _base_config()
    cfg_nbv12["pipelines"]["reconstruction"]["virtual_depth"]["nbv"] = {"orbit_views": 12}
    gen_nbv12 = run_hash_for(cfg_nbv12)

    cfg_nbv_k4 = _base_config()
    cfg_nbv_k4["pipelines"]["reconstruction"]["virtual_depth"]["nbv"] = {
        "preview_shortlist_size": 4
    }
    gen_nbv_k4 = run_hash_for(cfg_nbv_k4)

    cfg_nbv_r128 = _base_config()
    cfg_nbv_r128["pipelines"]["reconstruction"]["virtual_depth"]["nbv"] = {
        "preview_resolution": 128
    }
    gen_nbv_r128 = run_hash_for(cfg_nbv_r128)

    hashes = {
        hashlib.sha256(json.dumps(g, sort_keys=True).encode()).hexdigest()
        for g in (gen_orbit, gen_nbv6, gen_nbv_p2, gen_nbv12, gen_nbv_k4, gen_nbv_r128)
    }
    assert len(hashes) == 6
    assert (
        cfg_mod.load_config(PROJECT_ROOT / "pipeline_config.indoor.sample.yaml")["pipelines"][
            "reconstruction"
        ]["tiling"]["mode"]
        == "2d"
    )


def test_nbv_helpers_consistent_across_meter_and_cm_scales():
    points, opacity = _hollow_box_points(half=0.2, n_per_face=21)
    # Represent a 4 m hollow box normalized by scale=0.1 (meter) vs scale=0.001 (cm).
    lo_2d = np.array([-0.4, -0.4], dtype=np.float64)
    hi_2d = np.array([0.4, 0.4], dtype=np.float64)
    lo_m, hi_m = virtual_depth._tile_interior_box(
        points, lo_2d, hi_2d, scale=0.1, meters_per_unit=1.0
    )
    lo_cm, hi_cm = virtual_depth._tile_interior_box(
        points, lo_2d, hi_2d, scale=0.001, meters_per_unit=0.01
    )
    np.testing.assert_allclose(lo_cm, lo_m)
    np.testing.assert_allclose(hi_cm, hi_m)

    lo_3d = np.array([-0.4, -0.4, -0.4], dtype=np.float64)
    hi_3d = np.array([0.4, 0.4, 0.4], dtype=np.float64)
    voxel_norm = 0.005  # 5 cm voxel normalized by 0.1 (m) or 0.001 (cm)

    cands_m, grid_m, cell_m, dims_m = virtual_depth._build_nbv_candidate_pool(
        points,
        opacity,
        lo_3d,
        hi_3d,
        scale=0.1,
        voxel_size=voxel_norm,
        seed=156,
        meters_per_unit=1.0,
    )
    cands_cm, grid_cm, cell_cm, dims_cm = virtual_depth._build_nbv_candidate_pool(
        points,
        opacity,
        lo_3d,
        hi_3d,
        scale=0.001,
        voxel_size=voxel_norm,
        seed=156,
        meters_per_unit=0.01,
    )
    assert len(cands_m) > 0
    np.testing.assert_allclose(cands_cm, cands_m)
    np.testing.assert_array_equal(grid_cm, grid_m)
    assert cell_cm == pytest.approx(cell_m)
    np.testing.assert_array_equal(dims_cm, dims_m)

    uncov = np.array([[0.12, 0.0, 0.0], [-0.18, 0.0, 0.0]], dtype=np.float32)
    scores_m = virtual_depth._score_nbv_candidates_los(
        cands_m, uncov, grid_m, lo_3d, cell_m, dims_m, scale=0.1, meters_per_unit=1.0
    )
    scores_cm = virtual_depth._score_nbv_candidates_los(
        cands_cm, uncov, grid_cm, lo_3d, cell_cm, dims_cm, scale=0.001, meters_per_unit=0.01
    )
    assert int(scores_cm.max()) > 0
    np.testing.assert_array_equal(scores_cm, scores_m)

    pos = np.array([-0.1, 0.0, 0.0], dtype=np.float64)
    dirs_m = virtual_depth._nbv_visible_directions(
        pos,
        uncov,
        virtual_depth._AXIAL_6_DIRECTIONS,
        90.0,
        grid_m,
        lo_3d,
        cell_m,
        dims_m,
        scale=0.1,
        meters_per_unit=1.0,
    )
    dirs_cm = virtual_depth._nbv_visible_directions(
        pos,
        uncov,
        virtual_depth._AXIAL_6_DIRECTIONS,
        90.0,
        grid_cm,
        lo_3d,
        cell_cm,
        dims_cm,
        scale=0.001,
        meters_per_unit=0.01,
    )
    assert int(dirs_cm.sum()) > 0
    np.testing.assert_array_equal(dirs_cm, dirs_m)


def test_nbv_cm_scale_without_meters_per_unit_fails_but_with_it_succeeds():
    # 4 m room encoded in cm (half = 200 cm, voxel = 5 cm) normalized to [-0.5, 0.5] (scale=0.0025).
    points, opacity = _hollow_box_points(half=0.5, n_per_face=21)
    lo = np.array([-0.6, -0.6, -0.6], dtype=np.float64)
    hi = np.array([0.6, 0.6, 0.6], dtype=np.float64)
    scale = 0.0025
    voxel_norm = 5.0 * scale

    cands, grid, cell, dims = virtual_depth._build_nbv_candidate_pool(
        points, opacity, lo, hi, scale=scale, voxel_size=voxel_norm, seed=156, meters_per_unit=0.01
    )
    assert len(cands) > 0
    uncov = np.array([[0.45, 0.0, 0.0], [-0.45, 0.0, 0.0]], dtype=np.float32)

    # Without meters_per_unit (defaults to 1.0), max_dist = 6.0 * 0.0025 = 0.015 < min clearance.
    scores_unscaled = virtual_depth._score_nbv_candidates_los(
        cands, uncov, grid, lo, cell, dims, scale=scale, meters_per_unit=1.0
    )
    assert int(scores_unscaled.max()) == 0

    # With meters_per_unit=0.01, candidates see the interior probes.
    scores_scaled = virtual_depth._score_nbv_candidates_los(
        cands, uncov, grid, lo, cell, dims, scale=scale, meters_per_unit=0.01
    )
    assert int(scores_scaled.max()) > 0


def test_reconstruct_stitched_passes_meters_per_unit_and_separates_checkpoints(tmp_path: Path):
    import struct

    ply = tmp_path / "scene.ply"
    header = (
        "ply\nformat binary_little_endian 1.0\nelement vertex 4\n"
        + "".join(
            f"property float {p}\n"
            for p in (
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
        + "end_header\n"
    ).encode("ascii")
    rows = b"".join(
        struct.pack("<11f", x, y, z, -3.0, -3.0, -3.0, 1.0, 0.0, 0.0, 0.0, 2.0)
        for x, y, z in ((0, 0, 0), (1, 0, 0), (0, 1, 0), (1, 1, 1))
    )
    ply.write_bytes(header + rows)

    def run_with_mpu(mpu: float) -> tuple[dict, list[float]]:
        cfg = _base_config()
        cfg["pipelines"]["reconstruction"]["virtual_depth"]["median_backend"] = "torch"
        cfg["scene"]["meters_per_unit"] = mpu
        cfg["pipelines"]["mesh_postprocess"]["cleaning"]["enabled"] = False
        cfg["pipelines"]["mesh_postprocess"]["hole_filling"]["enabled"] = False
        cfg["pipelines"]["mesh_postprocess"]["smoothing"]["enabled"] = False
        cfg["pipelines"]["mesh_postprocess"]["plane_flattening"]["floor"] = False
        cfg["pipelines"]["mesh_postprocess"]["plane_flattening"]["stairs"] = False
        cfg["pipelines"]["mesh_postprocess"]["plane_flattening"]["semantic"]["enabled"] = False
        cfg["pipelines"]["mesh_postprocess"]["simplification"]["enabled"] = False
        seen_mpu: list[float] = []

        def fake_render(*args, **kwargs):
            seen_mpu.append(kwargs["meters_per_unit"])
            verts = np.array([[0.0, 0.0, 0.0], [0.5, 0.0, 0.0], [0.0, 0.5, 0.0]])
            faces = np.array([[0, 1, 2]], dtype=np.int64)
            return verts, faces, 100

        with (
            patch.object(torch.cuda, "is_available", return_value=True),
            patch.object(torch.cuda, "device_count", return_value=1),
            patch.object(torch.cuda, "set_device", return_value=None),
            patch.object(torch.cuda, "reset_peak_memory_stats", return_value=None),
            patch.object(torch.cuda, "max_memory_allocated", return_value=0),
            patch.object(torch.cuda, "empty_cache", return_value=None),
            patch.object(stitched, "_render_tile_mesh", fake_render),
        ):
            report = stitched._reconstruct_stitched(
                ply,
                tmp_path / f"out_{mpu}.usdc",
                cfg,
                "cuda:0",
                tmp_path / "work",
                None,
                True,
                None,
            )
        return report["reconstruction_settings"], seen_mpu

    gen_m, seen_m = run_with_mpu(1.0)
    gen_cm, seen_cm = run_with_mpu(0.01)

    assert seen_m and all(v == 1.0 for v in seen_m)
    assert seen_cm and all(v == 0.01 for v in seen_cm)
    assert "meters_per_unit" not in gen_m
    assert gen_cm["meters_per_unit"] == 0.01
    hash_m = hashlib.sha256(json.dumps(gen_m, sort_keys=True).encode()).hexdigest()
    hash_cm = hashlib.sha256(json.dumps(gen_cm, sort_keys=True).encode()).hexdigest()
    assert hash_m != hash_cm


def test_preview_dimensions_preserves_aspect_ratio_and_bounds():
    assert virtual_depth._preview_dimensions(768, 768, 96) == (96, 96)
    assert virtual_depth._preview_dimensions(1024, 512, 96) == (192, 96)
    assert virtual_depth._preview_dimensions(128, 768, 96) == (32, 96)
    assert virtual_depth._preview_dimensions(64, 64, 96) == (64, 64)


def test_rerank_nbv_shortlist_preview_counts_once_ties_and_falls_back(monkeypatch):
    device = torch.device("cpu")
    candidates = np.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]],
        dtype=np.float64,
    )
    # 2 probes placed along +x from candidate 0/1/2 (1.0 m in front when looking +x).
    probes = torch.tensor(
        [[1.0, 0.0, 0.0], [2.0, 0.0, 0.0], [3.0, 0.0, 0.0]],
        dtype=torch.float32,
        device=device,
    )
    agree_ref = torch.tensor([0, 0, 1], dtype=torch.int32, device=device)
    agree_before = agree_ref.clone()
    dummy = torch.zeros((1, 3), dtype=torch.float32, device=device)
    render_calls: list[tuple[int, int, str]] = []

    def _make_fake_render(depth_by_view: dict[tuple[int, int], float]):
        call_idx = 0

        def _fake(
            _rasterization,
            _pts,
            _quats,
            _scales,
            _op,
            _col,
            cam_t,
            intr,
            w,
            h,
            _near,
            _far,
            method,
        ):
            nonlocal call_idx
            render_calls.append((w, h, method))
            # Recover camera world position from inverse w2c.
            c2w = torch.linalg.inv(cam_t)
            cid = round(float(c2w[0, 3].item()))
            forward = c2w[:3, 2].numpy()
            # Map forward vector to axial direction index.
            di = int(np.argmax(virtual_depth._AXIAL_6_DIRECTIONS @ forward))
            val = depth_by_view.get((cid, di), 0.0)
            depth = torch.full((h, w), val, dtype=torch.float32, device=device)
            alpha = torch.full((h, w), 1.0 if val > 0 else 0.0, dtype=torch.float32, device=device)
            call_idx += 1
            return depth, alpha

        return _fake

    # Candidate 0 (2 dirs) hits probe[0] twice (same depth 1.0 from +x), so once-per-origin = 1 / 2 dirs = 0.5/view.
    # Candidate 1 (1 dir) hits probe[1] once (depth 1.0 from +x), so once-per-origin = 1 / 1 dir = 1.0/view -> MUST WIN.
    monkeypatch.setattr(
        virtual_depth,
        "_render_depth_view",
        _make_fake_render({(0, 0): 1.0, (0, 1): 1.0, (1, 0): 1.0}),
    )
    cid, dirs, n_prev, used_fb = virtual_depth._rerank_nbv_shortlist_preview(
        shortlist_cids=[0, 1],
        candidates=candidates,
        shortlist_dirs=[[0, 1], [0]],
        uncov_probes_gpu=probes,
        rasterization=None,
        points_gpu=dummy,
        quaternions_gpu=dummy,
        scales_gpu=dummy,
        opacity_gpu=dummy,
        colors_gpu=dummy,
        preview_width=96,
        preview_height=96,
        interior_fov=90.0,
        interior_near=0.05,
        far=10.0,
        alpha_threshold=0.5,
        voxel_size=0.05,
        device=device,
    )
    assert (cid, dirs, n_prev, used_fb) == (1, [0], 3, False)
    assert all(call == (96, 96, "expected") for call in render_calls)
    torch.testing.assert_close(agree_ref, agree_before)

    # Exact tie on matches/pixel and dir count -> smaller candidate index wins deterministically.
    monkeypatch.setattr(
        virtual_depth,
        "_render_depth_view",
        _make_fake_render({(2, 0): 1.0, (1, 0): 1.0}),
    )
    cid_tie, dirs_tie, _, fb_tie = virtual_depth._rerank_nbv_shortlist_preview(
        shortlist_cids=[2, 1],
        candidates=candidates,
        shortlist_dirs=[[0], [0]],
        uncov_probes_gpu=probes,
        rasterization=None,
        points_gpu=dummy,
        quaternions_gpu=dummy,
        scales_gpu=dummy,
        opacity_gpu=dummy,
        colors_gpu=dummy,
        preview_width=96,
        preview_height=96,
        interior_fov=90.0,
        interior_near=0.05,
        far=10.0,
        alpha_threshold=0.5,
        voxel_size=0.05,
        device=device,
    )
    assert (cid_tie, dirs_tie, fb_tie) == (1, [0], False)

    # Zero valid preview hits -> fallback to coarse top-1 (shortlist_cids[0], shortlist_dirs[0]).
    monkeypatch.setattr(virtual_depth, "_render_depth_view", _make_fake_render({}))
    cid_fb, dirs_fb, n_prev_fb, used_fb2 = virtual_depth._rerank_nbv_shortlist_preview(
        shortlist_cids=[2, 1],
        candidates=candidates,
        shortlist_dirs=[[0, 1], [0]],
        uncov_probes_gpu=probes,
        rasterization=None,
        points_gpu=dummy,
        quaternions_gpu=dummy,
        scales_gpu=dummy,
        opacity_gpu=dummy,
        colors_gpu=dummy,
        preview_width=96,
        preview_height=96,
        interior_fov=90.0,
        interior_near=0.05,
        far=10.0,
        alpha_threshold=0.5,
        voxel_size=0.05,
        device=device,
    )
    assert (cid_fb, dirs_fb, n_prev_fb, used_fb2) == (2, [0, 1], 3, True)


@pytest.mark.parametrize(
    ("resolution", "expect_15", "expect_075"),
    [
        ((1024, 512), True, True),  # landscape 2:1
        ((512, 1024), False, False),  # portrait 1:2
        ((768, 768), False, True),  # square 1:1
    ],
)
def test_nbv_visible_directions_matches_pixel_projection(
    resolution: tuple[int, int],
    expect_15: bool,
    expect_075: bool,
):
    width, height = resolution
    fov = 90.0
    focal = virtual_depth._focal_for_fov(height, fov)
    cx = width / 2.0
    cy = height / 2.0
    intrinsic = np.asarray(
        (
            (focal, 0.0, cx),
            (0.0, focal, cy),
            (0.0, 0.0, 1.0),
        ),
        dtype=np.float64,
    )
    position = np.zeros(3, dtype=np.float64)
    direction = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    c2w, w2c = virtual_depth._camera_matrices(position, position + direction)

    # Empty occupancy grid so LOS never blocks probes.
    lo = np.array([-10.0, -10.0, -10.0], dtype=np.float64)
    grid = np.zeros((4, 4, 4), dtype=bool)
    cell_size = 5.0
    dims = np.array([4, 4, 4], dtype=np.int64)

    eps = 1e-3
    cam_points = np.array(
        [
            [0.0, 0.0, 1.0],  # center
            [1.5, 0.0, 1.0],  # inside 2:1 landscape only
            [0.75, 0.0, 1.0],  # inside landscape and square, outside 1:2 portrait
            [-cx / focal, 0.0, 1.0],  # left edge u = 0 (inside)
            [(-eps - cx) / focal, 0.0, 1.0],  # just outside left edge
            [(width - eps - cx) / focal, 0.0, 1.0],  # just inside right edge
            [(width - cx) / focal, 0.0, 1.0],  # right edge u = width (outside)
            [0.0, -cy / focal, 1.0],  # top edge v = 0 (inside)
            [0.0, (-eps - cy) / focal, 1.0],  # just outside top edge
            [0.0, (height - eps - cy) / focal, 1.0],  # just inside bottom edge
            [0.0, (height - cy) / focal, 1.0],  # bottom edge v = height (outside)
            [0.0, 0.0, -1.0],  # behind camera
        ],
        dtype=np.float32,
    )
    world_points = (cam_points @ c2w[:3, :3].T.astype(np.float32)) + position.astype(np.float32)

    device = torch.device("cpu")
    depth = torch.full((height, width), 1.0, dtype=torch.float32, device=device)
    valid = torch.ones((height, width), dtype=torch.bool, device=device)
    gpu_hits = (
        virtual_depth._probe_hit_mask_gpu(
            torch.as_tensor(world_points, dtype=torch.float32, device=device),
            depth,
            valid,
            intrinsic,
            w2c,
            near=1e-4,
            far=10.0,
            voxel_size=0.05,
            device=device,
        )
        .cpu()
        .numpy()
    )

    assert bool(gpu_hits[1]) is expect_15
    assert bool(gpu_hits[2]) is expect_075

    # Compare per-probe and aggregate counts against _nbv_visible_directions.
    for idx, probe in enumerate(world_points):
        cnt = virtual_depth._nbv_visible_directions(
            position,
            probe[None, :],
            direction[None, :],
            fov,
            grid,
            lo,
            cell_size,
            dims,
            scale=1.0,
            max_range=10.0,
            resolution=resolution,
        )
        assert int(cnt[0]) == int(gpu_hits[idx]), (
            f"mismatch at resolution={resolution} probe[{idx}]={cam_points[idx].tolist()}"
        )

    all_counts = virtual_depth._nbv_visible_directions(
        position,
        world_points,
        virtual_depth._AXIAL_6_DIRECTIONS,
        fov,
        grid,
        lo,
        cell_size,
        dims,
        scale=1.0,
        max_range=10.0,
        resolution=resolution,
    )
    for di, dvec in enumerate(virtual_depth._AXIAL_6_DIRECTIONS):
        _, d_w2c = virtual_depth._camera_matrices(position, position + dvec)
        d_hits = virtual_depth._probe_hit_mask_gpu(
            torch.as_tensor(world_points, dtype=torch.float32, device=device),
            depth,
            valid,
            intrinsic,
            d_w2c,
            near=1e-4,
            far=10.0,
            voxel_size=10.0,
            device=device,
        )
        assert int(all_counts[di]) == int(d_hits.sum().item())


@pytest.mark.parametrize("shortlist_size", [6, 0])
def test_render_tile_mesh_passes_resolution_to_nbv_visible_directions(
    monkeypatch, shortlist_size: int
):
    import sys
    import types

    from gs_tiled_depth import tile_render

    class _FakeData:
        def __init__(self):
            pts = np.array(
                [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 1.0, 1.0]],
                dtype=np.float32,
            )
            self._pts = pts
            self.columns = {
                "scale_0": np.full(4, -3.0, dtype=np.float32),
                "scale_1": np.full(4, -3.0, dtype=np.float32),
                "scale_2": np.full(4, -3.0, dtype=np.float32),
                "rot_0": np.ones(4, dtype=np.float32),
                "rot_1": np.zeros(4, dtype=np.float32),
                "rot_2": np.zeros(4, dtype=np.float32),
                "rot_3": np.zeros(4, dtype=np.float32),
                "opacity": np.full(4, 2.0, dtype=np.float32),
            }

        def positions_at(self, idx):
            return self._pts[idx]

    class _FakeVolume:
        def integrate(self, *args, **kwargs):
            pass

        def extract_triangle_mesh(self):
            return types.SimpleNamespace(
                has_triangles=lambda: False,
                vertices=np.empty((0, 3)),
                triangles=np.empty((0, 3), dtype=np.int64),
            )

    fake_o3d = types.SimpleNamespace(
        pipelines=types.SimpleNamespace(
            integration=types.SimpleNamespace(
                ScalableTSDFVolume=lambda **kwargs: _FakeVolume(),
                TSDFVolumeColorType=types.SimpleNamespace(NoColor=0),
            )
        ),
        geometry=types.SimpleNamespace(
            Image=lambda arr: arr,
            RGBDImage=types.SimpleNamespace(create_from_color_and_depth=lambda *a, **k: object()),
        ),
        camera=types.SimpleNamespace(PinholeCameraIntrinsic=lambda *a, **k: object()),
    )
    fake_gsplat = types.SimpleNamespace(rasterization=lambda *a, **k: None)
    monkeypatch.setitem(sys.modules, "open3d", fake_o3d)
    monkeypatch.setitem(sys.modules, "gsplat", fake_gsplat)

    recorded_resolutions: list[tuple[int, int] | None] = []

    def _fake_visible_dirs(*args, **kwargs):
        recorded_resolutions.append(kwargs.get("resolution"))
        return np.array([10, 0, 0, 0, 0, 0], dtype=np.int32)

    def _fake_render_depth(_rast, _pts, _q, _s, _op, _col, _cam, _intr, w, h, *_args, **_kwargs):
        return (
            torch.zeros((h, w), dtype=torch.float32),
            torch.zeros((h, w), dtype=torch.float32),
        )

    monkeypatch.setattr(
        tile_render,
        "_build_nbv_probes",
        lambda *a, **k: np.array([[0.5, 0.5, 0.5], [0.6, 0.5, 0.5]], dtype=np.float32),
    )
    monkeypatch.setattr(
        tile_render,
        "_build_nbv_candidate_pool",
        lambda *a, **k: (
            np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=np.float64),
            np.zeros((2, 2, 2), dtype=bool),
            1.0,
            np.array([2, 2, 2], dtype=np.int64),
        ),
    )
    monkeypatch.setattr(
        tile_render,
        "_score_nbv_candidates_los",
        lambda cands, *a, **k: np.arange(len(cands), 0, -1, dtype=np.int32),
    )
    monkeypatch.setattr(tile_render, "_nbv_visible_directions", _fake_visible_dirs)
    monkeypatch.setattr(
        tile_render,
        "_rerank_nbv_shortlist_preview",
        lambda cids, _cands, sdirs, *a, **k: (cids[0], sdirs[0], 1, False),
    )
    monkeypatch.setattr(tile_render, "_render_depth_view", _fake_render_depth)

    tile_render._render_tile_mesh(
        _FakeData(),
        np.arange(4),
        np.zeros(3),
        1.0,
        0.05,
        4.0,
        4,
        (1024, 512),
        60.0,
        0.5,
        1.35,
        1.15,
        "cpu",
        "Z",
        tile_lower=np.array([-1.0, -1.0]),
        tile_upper=np.array([2.0, 2.0]),
        camera_layout="nbv",
        nbv_settings={
            "orbit_views": 0,
            "max_positions": 1,
            "preview_shortlist_size": shortlist_size,
        },
    )

    expected_calls = 2 if shortlist_size > 1 else 1
    assert len(recorded_resolutions) == expected_calls
    assert recorded_resolutions == [(1024, 512)] * expected_calls


@pytest.mark.parametrize(
    ("full_res", "target_res", "expected_prev", "cam_probe", "expect_full_in", "expect_prev_in"),
    [
        # Portrait example from issue #358: 128x768 -> 32x96 at 90 deg vFOV (full fx=384, cx=64; prev fx=96, cx=16).
        # Probe (0.25, 0, 1) -> full u=160 (outside), prev u=40 (outside).
        ((128, 768), 96, (32, 96), (0.25, 0.0, 1.0), False, False),
        # Probe (0.10, 0, 1) -> full u=102.4 (inside), prev u=25.6 (inside).
        ((128, 768), 96, (32, 96), (0.10, 0.0, 1.0), True, True),
        # Square 768x768 -> 96x96.
        ((768, 768), 96, (96, 96), (0.8, 0.8, 1.0), True, True),
        ((768, 768), 96, (96, 96), (1.1, 0.0, 1.0), False, False),
        # Exact-ratio landscape 1024x512 -> 192x96.
        ((1024, 512), 96, (192, 96), (1.8, 0.8, 1.0), True, True),
        ((1024, 512), 96, (192, 96), (2.1, 0.0, 1.0), False, False),
        # Non-exact-ratio landscape 1000x512 -> 188x96 (round(96 * 1000 / 512) = 188).
        ((1000, 512), 96, (188, 96), (1.94, 0.0, 1.0), True, True),
        ((1000, 512), 96, (188, 96), (1.96, 0.0, 1.0), False, False),
    ],
)
def test_preview_intrinsics_projection_parity(
    full_res, target_res, expected_prev, cam_probe, expect_full_in, expect_prev_in
):
    full_w, full_h = full_res
    prev_w, prev_h = virtual_depth._preview_dimensions(full_w, full_h, target_res)
    assert (prev_w, prev_h) == expected_prev

    fov = 90.0
    full_focal = virtual_depth._focal_for_fov(full_h, fov)
    prev_intr = virtual_depth._preview_intrinsics(full_w, full_h, prev_w, prev_h, fov)

    assert prev_intr[0, 0] == pytest.approx(full_focal * (prev_w / full_w))
    assert prev_intr[1, 1] == pytest.approx(full_focal * (prev_h / full_h))
    assert prev_intr[0, 2] == pytest.approx(prev_w / 2.0)
    assert prev_intr[1, 2] == pytest.approx(prev_h / 2.0)

    x, y, z = cam_probe
    u_full = math.floor(full_focal * x / z + full_w / 2.0)
    v_full = math.floor(full_focal * y / z + full_h / 2.0)
    u_prev = math.floor(prev_intr[0, 0] * x / z + prev_intr[0, 2])
    v_prev = math.floor(prev_intr[1, 1] * y / z + prev_intr[1, 2])

    assert ((0 <= u_full < full_w) and (0 <= v_full < full_h)) is expect_full_in
    assert ((0 <= u_prev < prev_w) and (0 <= v_prev < prev_h)) is expect_prev_in


def test_rerank_nbv_shortlist_preview_portrait_rejects_invisible_probe(monkeypatch):
    device = torch.device("cpu")
    # Candidate 0 faces +x; probe at (1.0, 0.25, 0.0) in world space sits at camera-space
    # (0.25, 0.0, 1.0) or (-0.25, 0.0, 1.0) depending on right-vector sign -> u=160 or -32 full.
    candidates = np.array([[0.0, 0.0, 0.0], [0.0, 2.0, 0.0]], dtype=np.float64)
    _, w2c = virtual_depth._camera_matrices(
        candidates[0], candidates[0] + virtual_depth._AXIAL_6_DIRECTIONS[0]
    )
    c2w = np.linalg.inv(w2c)
    outside_world = (c2w[:3, :3] @ np.array([0.25, 0.0, 1.0])) + c2w[:3, 3]
    inside_world = (c2w[:3, :3] @ np.array([0.10, 0.0, 1.0])) + c2w[:3, 3]
    probes = torch.tensor(
        np.stack([outside_world, inside_world]), dtype=torch.float32, device=device
    )
    dummy = torch.zeros((1, 3), dtype=torch.float32, device=device)

    seen_intrinsics: list[np.ndarray] = []

    def _fake_render(_rast, _p, _q, _s, _o, _c, _cam, intr, w, h, _n, _f, _m):
        seen_intrinsics.append(intr[0].numpy().copy())
        return (
            torch.full((h, w), 1.0, dtype=torch.float32, device=device),
            torch.ones((h, w), dtype=torch.float32, device=device),
        )

    monkeypatch.setattr(virtual_depth, "_render_depth_view", _fake_render)
    cid, dirs, n_prev, used_fb = virtual_depth._rerank_nbv_shortlist_preview(
        shortlist_cids=[0],
        candidates=candidates,
        shortlist_dirs=[[0]],
        uncov_probes_gpu=probes[:1],  # only the invisible probe
        rasterization=None,
        points_gpu=dummy,
        quaternions_gpu=dummy,
        scales_gpu=dummy,
        opacity_gpu=dummy,
        colors_gpu=dummy,
        preview_width=32,
        preview_height=96,
        interior_fov=90.0,
        interior_near=0.05,
        far=10.0,
        alpha_threshold=0.5,
        voxel_size=0.05,
        device=device,
        full_resolution=(128, 768),
    )
    assert (cid, dirs, n_prev, used_fb) == (0, [0], 1, True)
    expected_intr = virtual_depth._preview_intrinsics(128, 768, 32, 96, 90.0)
    np.testing.assert_allclose(seen_intrinsics[0], expected_intr.astype(np.float32), rtol=1e-6)

    # Confirm an in-frustum probe IS credited using the same preview matrix.
    cid_in, dirs_in, n_prev_in, used_fb_in = virtual_depth._rerank_nbv_shortlist_preview(
        shortlist_cids=[0],
        candidates=candidates,
        shortlist_dirs=[[0]],
        uncov_probes_gpu=probes[1:],
        rasterization=None,
        points_gpu=dummy,
        quaternions_gpu=dummy,
        scales_gpu=dummy,
        opacity_gpu=dummy,
        colors_gpu=dummy,
        preview_width=32,
        preview_height=96,
        interior_fov=90.0,
        interior_near=0.05,
        far=10.0,
        alpha_threshold=0.5,
        voxel_size=0.05,
        device=device,
        full_resolution=(128, 768),
    )
    assert (cid_in, dirs_in, n_prev_in, used_fb_in) == (0, [0], 1, False)


@pytest.mark.parametrize("n_qualifying", [499, 500])
def test_build_nbv_candidate_pool_reuses_occ_pts_at_threshold(monkeypatch, n_qualifying):
    from scipy.spatial import cKDTree

    rng = np.random.default_rng(42)
    n_total = 700
    points = rng.uniform(-2.0, 2.0, size=(n_total, 3)).astype(np.float32)
    opacity = np.full(n_total, 0.1, dtype=np.float32)
    opacity[:n_qualifying] = 0.9

    lo = np.array([-2.0, -2.0, -2.0], dtype=np.float64)
    hi = np.array([2.0, 2.0, 2.0], dtype=np.float64)

    grid_calls = 0
    orig_build_grid = virtual_depth._build_occupancy_grid
    captured_occ_pts: list[np.ndarray] = []
    captured_tree_pts: list[np.ndarray] = []

    def _spy_build_grid(*args, **kwargs):
        nonlocal grid_calls
        grid_calls += 1
        result = orig_build_grid(*args, **kwargs)
        captured_occ_pts.append(result[3])
        return result

    class _SpyKDTree(cKDTree):
        def __init__(self, data, *args, **kwargs):
            captured_tree_pts.append(data)
            super().__init__(data, *args, **kwargs)

    monkeypatch.setattr(virtual_depth, "_build_occupancy_grid", _spy_build_grid)
    monkeypatch.setattr(virtual_depth, "cKDTree", _SpyKDTree)

    virtual_depth._build_nbv_candidate_pool(points, opacity, lo, hi, scale=1.0, voxel_size=0.05)

    assert grid_calls == 1
    assert len(captured_tree_pts) == 1
    assert captured_tree_pts[0] is captured_occ_pts[0]
    expected_len = n_qualifying if n_qualifying >= 500 else n_total
    assert len(captured_tree_pts[0]) == expected_len


def test_checkpoint_metadata_invalidation_by_layout_and_method():
    base_kwargs = {
        "source_sha256": "abc123",
        "tile_size": 10.0,
        "overlap": 1.0,
        "voxel_size": 0.05,
        "views": 24,
        "resolution": (768, 768),
        "fov_degrees": 60.0,
        "alpha_threshold": 0.5,
        "camera_margin": 1.35,
        "clip_radius_factor": 1.15,
        "truncation_voxels": 4.0,
        "anchor_center": None,
        "anchor_size": None,
        "weld_match_tolerance_voxels": 0.25,
        "seam_plane_tolerance_voxels": 0.0001,
        "normalization_scale": 1.0,
        "normalization_center": np.zeros(3, dtype=np.float64),
        "normalized_tile_size": 10.0,
        "normalized_overlap": 1.0,
        "normalized_voxel_size": 0.05,
        "nbv_settings": dict(virtual_depth.DEFAULT_NBV_SETTINGS),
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
        "up_axis": "Y",
        "selected_tiles": None,
    }
    orbit_expected = stitched._build_generation_metadata(
        **base_kwargs, depth_method="expected", camera_layout="orbit"
    )
    orbit_median = stitched._build_generation_metadata(
        **base_kwargs, depth_method="median", camera_layout="orbit"
    )
    orbit_stereo = stitched._build_generation_metadata(
        **base_kwargs, depth_method="stereo", camera_layout="orbit"
    )
    orbit_hybrid = stitched._build_generation_metadata(
        **base_kwargs, depth_method="hybrid", camera_layout="orbit"
    )
    nbv_expected = stitched._build_generation_metadata(
        **base_kwargs, depth_method="expected", camera_layout="nbv"
    )
    nbv_median = stitched._build_generation_metadata(
        **base_kwargs, depth_method="median", camera_layout="nbv"
    )
    nbv_stereo = stitched._build_generation_metadata(
        **base_kwargs, depth_method="stereo", camera_layout="nbv"
    )
    nbv_hybrid = stitched._build_generation_metadata(
        **base_kwargs, depth_method="hybrid", camera_layout="nbv"
    )

    for meta in (orbit_expected, orbit_median):
        assert "virtual_depth_nbv_algorithm" not in meta
        assert "virtual_depth_stereo_algorithm" not in meta
    for meta in (orbit_stereo, orbit_hybrid):
        assert "virtual_depth_nbv_algorithm" not in meta
        assert meta["virtual_depth_stereo_algorithm"] == 3
    for meta in (nbv_expected, nbv_median):
        assert meta["virtual_depth_nbv_algorithm"] == 4
        assert "virtual_depth_stereo_algorithm" not in meta
    for meta in (nbv_stereo, nbv_hybrid):
        assert meta["virtual_depth_nbv_algorithm"] == 4
        assert meta["virtual_depth_stereo_algorithm"] == 3

    all_hashes = {
        hashlib.sha256(json.dumps(m, sort_keys=True).encode()).hexdigest()
        for m in (
            orbit_expected,
            orbit_median,
            orbit_stereo,
            orbit_hybrid,
            nbv_expected,
            nbv_median,
            nbv_stereo,
            nbv_hybrid,
        )
    }
    assert len(all_hashes) == 8
