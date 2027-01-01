"""Regression tests for Issue #351: normalization, exact Y-up rotation, and floater filtering."""

from __future__ import annotations

import hashlib
import json
import warnings
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from gs_tiled_depth import floater_filter, stitched
from gs_tiled_depth.cli import main
from gs_tiled_depth.config import load_config
from gs_tiled_depth.gaussian_geometry import _UP_Y_TO_Z, _normalize_scene_bounds
from gs_tiled_depth.plyio import read_gaussian_ply


def _sample_config() -> dict:
    return load_config(Path(__file__).resolve().parents[1] / "pipeline_config.outdoor.sample.yaml")


def _write_double_ply(
    path: Path,
    positions: np.ndarray,
    *,
    opacity: np.ndarray | None = None,
    scales: np.ndarray | None = None,
) -> Path:
    positions = np.asarray(positions, dtype=np.float64)
    count = len(positions)
    if opacity is None:
        opacity = np.full(count, 4.0, dtype=np.float64)
    if scales is None:
        scales = np.full((count, 3), -2.2, dtype=np.float64)
    values = np.column_stack(
        (
            positions,
            np.asarray(opacity, dtype=np.float64),
            np.asarray(scales, dtype=np.float64),
            np.tile(np.asarray([1.0, 0.0, 0.0, 0.0], dtype=np.float64), (count, 1)),
        )
    ).astype("<f8")
    header = (
        "ply\nformat binary_little_endian 1.0\n"
        f"element vertex {count}\n"
        "property double x\nproperty double y\nproperty double z\n"
        "property double opacity\n"
        "property double scale_0\nproperty double scale_1\nproperty double scale_2\n"
        "property double rot_0\nproperty double rot_1\nproperty double rot_2\nproperty double rot_3\n"
        "end_header\n"
    )
    path.write_bytes(header.encode("ascii") + values.tobytes())
    return path


def _mock_cuda(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(torch.cuda, "set_device", lambda device: None)
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda device=None: None)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda device=None: 0)
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: False)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)


def _metadata_kwargs(**overrides):
    base = {
        "source_sha256": "abc123",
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
        "seam_plane_tolerance_voxels": 0.001,
        "normalization_scale": 1.0,
        "normalization_center": np.zeros(3, dtype=np.float64),
        "normalized_tile_size": 1.0,
        "normalized_overlap": 0.1,
        "normalized_voxel_size": 0.05,
        "depth_method": "expected",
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
        "up_axis": "Y",
        "selected_tiles": None,
    }
    base.update(overrides)
    return base


def _disable_postprocess(config: dict) -> None:
    for stage in config["pipelines"]["mesh_postprocess"].values():
        if isinstance(stage, dict) and "enabled" in stage:
            stage["enabled"] = False
    plane_flattening = config["pipelines"]["mesh_postprocess"]["plane_flattening"]
    plane_flattening["floor"] = False
    plane_flattening["stairs"] = False
    plane_flattening["walls"] = False
    plane_flattening["ceiling"] = False
    plane_flattening["semantic"]["enabled"] = False


def test_large_gaussian_empty_support_set_removes_all_and_stops_before_checkpoint_reuse(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = _write_double_ply(
        tmp_path / "all_large.ply",
        np.asarray([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=np.float64),
        scales=np.zeros((2, 3), dtype=np.float64),
    )
    data = read_gaussian_ply(source)
    config = _sample_config()
    reconstruction = config["pipelines"]["reconstruction"]
    reconstruction["tsdf"]["voxel_size"] = 0.1
    reconstruction["floater_removal"].update(
        {
            "enabled": True,
            "low_opacity_enabled": False,
            "isolated_scale_enabled": True,
            "isolated_scale_threshold_voxels": 4,
            "isolated_scale_min_neighbors": 1,
        }
    )

    with pytest.raises(ValueError, match="removed every Gaussian"):
        floater_filter._filter_floater_gaussians(data, reconstruction, 0.1)

    # Disabling the scale check preserves the input.
    reconstruction_off = yaml.safe_load(yaml.safe_dump(reconstruction))
    reconstruction_off["floater_removal"]["isolated_scale_enabled"] = False
    retained, minimum, maximum, removed, low_count, large_count = (
        floater_filter._filter_floater_gaussians(data, reconstruction_off, 0.1)
    )
    assert retained is None
    assert removed == 0
    assert low_count == 0
    assert large_count == 0
    np.testing.assert_array_equal(minimum, data.minimum)
    np.testing.assert_array_equal(maximum, data.maximum)

    # Even with a populated work directory, filtering fails before checkpoint lookup/tile render.
    _mock_cuda(monkeypatch)
    _disable_postprocess(config)
    config["pipelines"]["reconstruction"]["virtual_depth"]["median_backend"] = "torch"
    config["pipelines"]["reconstruction"]["tiling"].update({"tile_size": 10.0, "overlap": 0.0})
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")

    work_dir = tmp_path / "work"
    fake_run_dir = work_dir / ("a" * 64)
    fake_run_dir.mkdir(parents=True)
    (fake_run_dir / "tile_0_0.npz").write_bytes(b"placeholder")

    def fail_if_called(*args, **kwargs):
        raise AssertionError(
            "checkpoint/tile access must not happen when all Gaussians are removed"
        )

    monkeypatch.setattr(stitched, "_load_tile", fail_if_called)
    monkeypatch.setattr(stitched, "_render_tile_mesh", fail_if_called)

    with pytest.raises(ValueError, match="removed every Gaussian"):
        stitched._reconstruct_stitched(
            source,
            tmp_path / "out.usdc",
            config,
            "cuda:0",
            work_dir,
            None,
            True,
            None,
        )


def test_large_gaussian_empty_support_set_keeps_all_when_min_neighbors_is_zero(
    tmp_path: Path,
) -> None:
    source = _write_double_ply(
        tmp_path / "all_large_keep.ply",
        np.asarray([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=np.float64),
        scales=np.zeros((2, 3), dtype=np.float64),
    )
    data = read_gaussian_ply(source)
    settings = _sample_config()["pipelines"]["reconstruction"]
    settings["floater_removal"].update(
        {
            "enabled": True,
            "low_opacity_enabled": False,
            "isolated_scale_enabled": True,
            "isolated_scale_threshold_voxels": 4,
            "isolated_scale_min_neighbors": 0,
        }
    )

    retained, minimum, maximum, removed, low_count, large_count = (
        floater_filter._filter_floater_gaussians(data, settings, 0.1)
    )
    assert retained is None
    assert removed == 0
    assert low_count == 0
    assert large_count == 2
    np.testing.assert_array_equal(minimum, data.minimum)
    np.testing.assert_array_equal(maximum, data.maximum)


@pytest.mark.parametrize("up_axis", ["Y", "Z"])
@pytest.mark.parametrize(
    ("minimum", "maximum", "pattern"),
    [
        ([1.0, 2.0, 3.0], [1.0, 2.0, 3.0], "no finite positive spatial extent"),
        ([1e308, 0.0, 0.0], [1.1e308, 1.0, 1.0], "center is non-finite"),
        ([0.0, 0.0, 0.0], [1e-310, 0.0, 0.0], "scale is non-finite"),
    ],
)
def test_normalize_scene_bounds_rejects_degenerate_and_non_finite_without_warnings(
    up_axis: str,
    minimum: list[float],
    maximum: list[float],
    pattern: str,
) -> None:
    min_arr = np.asarray(minimum, dtype=np.float64)
    max_arr = np.asarray(maximum, dtype=np.float64)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with pytest.raises(ValueError, match=pattern):
            _normalize_scene_bounds(min_arr, max_arr, up_axis)
    assert caught == []


@pytest.mark.parametrize("up_axis", ["Y", "Z"])
def test_reconstruct_rejects_coincident_bounds_with_floater_removal_disabled(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, up_axis: str
) -> None:
    _mock_cuda(monkeypatch)
    source = _write_double_ply(tmp_path / "single.ply", np.asarray([[1.0, 2.0, 3.0]]))
    config = _sample_config()
    config["scene"]["up_axis"] = up_axis
    config["pipelines"]["reconstruction"]["floater_removal"]["enabled"] = False
    config["pipelines"]["reconstruction"]["virtual_depth"]["median_backend"] = "torch"
    _disable_postprocess(config)

    monkeypatch.setattr(
        stitched,
        "_render_tile_mesh",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("should not tile")),
    )

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with pytest.raises(ValueError, match="no finite positive spatial extent"):
            stitched._reconstruct_stitched(
                source,
                tmp_path / "out.usdc",
                config,
                "cuda:0",
                None,
                None,
                True,
                None,
            )
    assert caught == []


@pytest.mark.parametrize("up_axis", ["Y", "Z"])
@pytest.mark.parametrize(
    ("minimum", "maximum"),
    [
        ([0.0, 2.0, 0.0], [4.0, 2.0, 2.0]),  # planar (1 zero-width axis)
        ([1.0, 2.0, 3.0], [1.0, 2.0, 7.0]),  # linear (2 zero-width axes)
    ],
)
def test_normalize_scene_bounds_allows_planar_and_linear_bounds(
    up_axis: str,
    minimum: list[float],
    maximum: list[float],
) -> None:
    min_arr = np.asarray(minimum, dtype=np.float64)
    max_arr = np.asarray(maximum, dtype=np.float64)
    center, scale, norm_min, norm_max = _normalize_scene_bounds(min_arr, max_arr, up_axis)
    assert np.isfinite(center).all()
    assert np.isfinite(scale) and scale > 0.0
    assert np.all(norm_min >= -1.0) and np.all(norm_max <= 1.0)
    transform = _UP_Y_TO_Z if up_axis == "Y" else np.eye(3, dtype=np.float64)
    restored_min = (norm_min / scale + center) @ transform
    restored_max = (norm_max / scale + center) @ transform
    np.testing.assert_allclose(
        np.minimum(restored_min, restored_max), min_arr, rtol=0.0, atol=1e-12
    )
    np.testing.assert_allclose(
        np.maximum(restored_min, restored_max), max_arr, rtol=0.0, atol=1e-12
    )


def test_exact_up_y_to_z_rotation_maps_endpoints_and_round_trips_large_offsets() -> None:
    assert set(np.unique(_UP_Y_TO_Z).tolist()).issubset({-1.0, 0.0, 1.0})
    np.testing.assert_array_equal(_UP_Y_TO_Z @ np.asarray([0.0, 1.0, 0.0]), [0.0, 0.0, 1.0])

    for minimum, maximum in (
        (np.asarray([1.0, 2.0, 3.0]), np.asarray([5.0, 4.0, 9.0])),
        (np.asarray([0.0, 2.0**53, 0.0]), np.asarray([1.0, 2.0**53, 1.0])),
    ):
        center, scale, norm_min, norm_max = _normalize_scene_bounds(minimum, maximum, "Y")
        for endpoint in (minimum, maximum):
            normalized = (endpoint @ _UP_Y_TO_Z.T - center) * scale
            assert np.all(normalized >= norm_min)
            assert np.all(normalized <= norm_max)
            restored = (normalized / scale + center) @ _UP_Y_TO_Z
            np.testing.assert_array_equal(restored, endpoint)


def test_generation_metadata_versions_only_y_up_transform() -> None:
    y_meta = stitched._build_generation_metadata(**_metadata_kwargs(up_axis="Y"))
    z_meta = stitched._build_generation_metadata(**_metadata_kwargs(up_axis="Z"))
    assert y_meta["up_y_to_z_transform_algorithm"] == 2
    assert "up_axis" not in y_meta
    assert z_meta["up_axis"] == "Z"
    assert "up_y_to_z_transform_algorithm" not in z_meta


@pytest.mark.parametrize("up_axis", ["Y", "Z"])
def test_up_y_to_z_checkpoint_invalidation_and_z_up_compatibility(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, up_axis: str
) -> None:
    _mock_cuda(monkeypatch)
    monkeypatch.setattr(
        stitched,
        "_render_tile_mesh",
        lambda *args, **kwargs: (
            np.asarray([[-0.5, -0.5, -0.5], [0.5, -0.5, 0.5], [-0.5, 0.5, 0.5]], dtype=np.float64),
            np.asarray([[0, 1, 2]], dtype=np.int64),
            3,
        ),
    )

    positions = np.asarray(
        [[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 2.0]],
        dtype=np.float64,
    )
    source = _write_double_ply(tmp_path / "scene.ply", positions)
    config = _sample_config()
    config["scene"].update({"up_axis": up_axis, "meters_per_unit": 1.0})
    config["pipelines"]["reconstruction"]["floater_removal"]["enabled"] = False
    config["pipelines"]["reconstruction"]["virtual_depth"]["median_backend"] = "torch"
    config["pipelines"]["reconstruction"]["tiling"].update({"tile_size": 100.0, "overlap": 0.0})
    _disable_postprocess(config)
    config["pipelines"]["mesh_postprocess"]["cleaning"]["enabled"] = True
    config["pipelines"]["mesh_postprocess"]["cleaning"]["min_component_area"] = 0.0
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")

    work_dir = tmp_path / "work"
    report_1 = tmp_path / "report_1.json"
    assert (
        main(
            [
                "reconstruct",
                str(source),
                "--config",
                str(config_path),
                "--output",
                str(tmp_path / "out1.usdc"),
                "--device",
                "cuda:0",
                "--work-dir",
                str(work_dir),
                "--report",
                str(report_1),
            ]
        )
        == 0
    )
    first = json.loads(report_1.read_text(encoding="utf-8"))
    new_run_dir = Path(first["tile_cache_directory"])
    assert (new_run_dir / "stitched.npz").exists()
    assert any(new_run_dir.glob("postprocess-*.npz"))

    # Simulate pre-#351 checkpoint directory where Y-up lacked up_y_to_z_transform_algorithm.
    legacy_generation = dict(first["reconstruction_settings"])
    legacy_generation.pop("up_y_to_z_transform_algorithm", None)
    legacy_hash = hashlib.sha256(json.dumps(legacy_generation, sort_keys=True).encode()).hexdigest()
    if up_axis == "Y":
        assert legacy_hash != new_run_dir.name
        legacy_dir = work_dir / legacy_hash
        new_run_dir.rename(legacy_dir)
    else:
        assert legacy_hash == new_run_dir.name

    report_2 = tmp_path / "report_2.json"
    assert (
        main(
            [
                "reconstruct",
                str(source),
                "--config",
                str(config_path),
                "--output",
                str(tmp_path / "out2.usdc"),
                "--device",
                "cuda:0",
                "--work-dir",
                str(work_dir),
                "--report",
                str(report_2),
            ]
        )
        == 0
    )
    second = json.loads(report_2.read_text(encoding="utf-8"))
    if up_axis == "Y":
        assert second["checkpoint_reused_tiles"] == 0
        assert second["stitched_checkpoint_reused"] is False
        assert second["postprocess_checkpoint_reused_stages"] == []
    else:
        assert second["checkpoint_reused_tiles"] == second["tile_count"]
        assert second["stitched_checkpoint_reused"] is True
        assert second["postprocess_checkpoint_reused_stages"] == ["cleaning"]


def test_floater_filter_skips_final_gather_when_no_points_removed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    positions = np.asarray([[0.0, 0.0, 0.0], [0.05, 0.0, 0.0], [0.0, 0.05, 0.0]], dtype=np.float64)
    source = _write_double_ply(
        tmp_path / "keep_all.ply",
        positions,
        opacity=np.asarray([-4.0, 4.0, 4.0], dtype=np.float64),
        scales=np.asarray([[0.0, 0.0, 0.0], [-2.2, -2.2, -2.2], [-2.2, -2.2, -2.2]]),
    )
    data = read_gaussian_ply(source)
    settings = _sample_config()["pipelines"]["reconstruction"]
    settings["floater_removal"].update(
        {
            "enabled": True,
            "low_opacity_enabled": True,
            "isolated_scale_enabled": True,
            "min_neighbors": 0,
            "isolated_scale_min_neighbors": 0,
        }
    )

    calls = []
    real_flatnonzero = np.flatnonzero

    def spy_flatnonzero(array):
        calls.append(np.asarray(array).dtype)
        return real_flatnonzero(array)

    monkeypatch.setattr(floater_filter.np, "flatnonzero", spy_flatnonzero)
    retained, minimum, maximum, removed, low_count, large_count = (
        floater_filter._filter_floater_gaussians(data, settings, 0.1)
    )
    assert retained is None
    assert removed == 0
    assert low_count == 1
    assert large_count == 1
    np.testing.assert_array_equal(minimum, data.minimum)
    np.testing.assert_array_equal(maximum, data.maximum)
    # Only the 2 chunk candidate scans ran; final retained_indices = np.flatnonzero(keep) skipped.
    assert len(calls) == 2

    # Coincident bounds with candidates and keep.all() still raise degenerate extent error.
    degenerate_source = _write_double_ply(
        tmp_path / "degenerate_candidates.ply",
        np.asarray([[1.0, 1.0, 1.0], [1.0, 1.0, 1.0]], dtype=np.float64),
        opacity=np.asarray([-4.0, 4.0], dtype=np.float64),
    )
    with pytest.raises(ValueError, match="no spatial extent"):
        floater_filter._filter_floater_gaussians(
            read_gaussian_ply(degenerate_source), settings, 0.1
        )
