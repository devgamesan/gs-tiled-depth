from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import trimesh
from pxr import Gf, Usd, UsdGeom, Vt

sys.path.insert(0, str(Path(__file__).parents[1]))

from tools import compare_mesh_quality


def _write_usd_box(path: Path, extent: float, meters_per_unit: float) -> None:
    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageMetersPerUnit(stage, meters_per_unit)
    points = [
        Gf.Vec3f(x, y, z)
        for x, y, z in (
            (0, 0, 0),
            (extent, 0, 0),
            (extent, extent, 0),
            (0, extent, 0),
            (0, 0, extent),
            (extent, 0, extent),
            (extent, extent, extent),
            (0, extent, extent),
        )
    ]
    mesh = UsdGeom.Mesh.Define(stage, "/Box")
    mesh.CreatePointsAttr(Vt.Vec3fArray(points))
    mesh.CreateFaceVertexCountsAttr(Vt.IntArray([4] * 6))
    mesh.CreateFaceVertexIndicesAttr(
        Vt.IntArray([0, 3, 2, 1, 4, 5, 6, 7, 0, 1, 5, 4, 1, 2, 6, 5, 2, 3, 7, 6, 3, 0, 4, 7])
    )
    mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    stage.GetRootLayer().Save()


def test_compare_scales_coordinates_camera_and_voxel_to_meters(tmp_path, monkeypatch):
    before_path = tmp_path / "before.ply"
    before = trimesh.creation.box(extents=(100.0, 100.0, 100.0))
    before.apply_translation((50.0, 50.0, 50.0))
    before.export(before_path)
    after_path = tmp_path / "after.usda"
    _write_usd_box(after_path, extent=100.0, meters_per_unit=0.01)
    camera_path = tmp_path / "cameras.json"
    view = {"eye": [200.0, -200.0, 200.0], "target": [50.0, 50.0, 50.0]}
    camera_path.write_text(
        json.dumps({"views": {name: view for name in compare_mesh_quality.VIEW_NAMES}}),
        encoding="utf-8",
    )
    monkeypatch.setattr(compare_mesh_quality, "SURFACE_SAMPLE_COUNT", 128)
    monkeypatch.setattr(compare_mesh_quality, "SURFACE_QUERY_BATCH", 256)
    monkeypatch.setattr(compare_mesh_quality, "WIDTH", 32)
    monkeypatch.setattr(compare_mesh_quality, "HEIGHT", 24)

    output_dir = tmp_path / "report"
    compare_mesh_quality.compare(
        before_path, after_path, camera_path, output_dir, voxel=10.0, meters_per_unit=0.01
    )

    report = json.loads((output_dir / "quality_before_after.json").read_text(encoding="utf-8"))
    assert report["units"]["before_meters_per_unit"] == pytest.approx(0.01)
    assert report["units"]["before_unit_source"] == "explicit override"
    assert report["units"]["after_meters_per_unit"] == pytest.approx(0.01)
    assert report["units"]["after_unit_source"] == "explicit override"
    assert report["voxel_size_m"] == pytest.approx(0.1)
    assert report["acceptance_criteria"]["depth_p95_abs_error_max_m"] == pytest.approx(0.1)
    assert report["area_sampled_surface_distance"]["symmetric_p99_m"] < 1e-5
    assert report["normal_error"]["symmetric_angle_p99_degrees"] < 1e-3
    assert report["topology"]["after"]["boundary_edges"] == 0
    assert report["topology"]["after"]["non_manifold_edges"] == 0
    assert report["topology"]["after"]["self_intersecting"] is False
    assert report["topology"]["self_intersection_checked"] is True
    assert report["topology"]["final_face_count"] == 12
    assert (output_dir / "quality_before_after.png").is_file()

    skipped_output_dir = tmp_path / "report-without-self-intersection"
    compare_mesh_quality.compare(
        before_path,
        after_path,
        camera_path,
        skipped_output_dir,
        voxel=10.0,
        meters_per_unit=0.01,
        check_self_intersection=False,
    )
    skipped_report = json.loads(
        (skipped_output_dir / "quality_before_after.json").read_text(encoding="utf-8")
    )
    assert skipped_report["topology"]["self_intersection_checked"] is False
    assert skipped_report["topology"]["before"]["self_intersecting"] is None
    assert skipped_report["topology"]["after"]["self_intersecting"] is None


def test_explicit_meters_per_unit_overrides_usd_metadata(tmp_path):
    usd_path = tmp_path / "box.usda"
    _write_usd_box(usd_path, extent=100.0, meters_per_unit=0.01)

    _, _, _, _, _, metadata_info = compare_mesh_quality._load_scene(usd_path)
    assert metadata_info["meters_per_unit"] == pytest.approx(0.01)
    assert metadata_info["source"] == "USD metadata"

    _, _, _, samples, _, unit_info = compare_mesh_quality._load_scene(usd_path, 0.02)

    assert unit_info["meters_per_unit"] == pytest.approx(0.02)
    assert unit_info["source"] == "explicit override"
    assert np.max(samples) <= 2.0
    assert np.max(samples) > 1.0


def test_non_usd_mesh_defaults_to_meters(tmp_path):
    mesh_path = tmp_path / "mesh.ply"
    trimesh.creation.box().export(mesh_path)

    _, _, _, _, _, unit_info = compare_mesh_quality._load_scene(mesh_path)

    assert unit_info["meters_per_unit"] == 1.0
    assert unit_info["source"] == "default meters"


def test_usd_without_authored_meters_per_unit_defaults_to_meters(tmp_path):
    usd_path = tmp_path / "unauthored.usda"
    stage = Usd.Stage.CreateNew(str(usd_path))
    points = [
        Gf.Vec3f(x, y, z)
        for x, y, z in (
            (0, 0, 0),
            (1, 0, 0),
            (1, 1, 0),
            (0, 1, 0),
            (0, 0, 1),
            (1, 0, 1),
            (1, 1, 1),
            (0, 1, 1),
        )
    ]
    mesh = UsdGeom.Mesh.Define(stage, "/Box")
    mesh.CreatePointsAttr(Vt.Vec3fArray(points))
    mesh.CreateFaceVertexCountsAttr(Vt.IntArray([4] * 6))
    mesh.CreateFaceVertexIndicesAttr(
        Vt.IntArray([0, 3, 2, 1, 4, 5, 6, 7, 0, 1, 5, 4, 1, 2, 6, 5, 2, 3, 7, 6, 3, 0, 4, 7])
    )
    mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    stage.GetRootLayer().Save()

    _, _, _, _, _, unit_info = compare_mesh_quality._load_scene(usd_path)

    assert unit_info["meters_per_unit"] == 1.0
    assert unit_info["source"] == "default meters"


def test_empty_common_hit_mask_renders_depth_difference(monkeypatch):
    monkeypatch.setattr(compare_mesh_quality, "WIDTH", 2)
    monkeypatch.setattr(compare_mesh_quality, "HEIGHT", 2)
    depth = np.full((2, 2), np.inf, dtype=np.float32)
    no_common_hits = np.zeros((2, 2), dtype=bool)

    panel = compare_mesh_quality._depth_difference(depth, depth, no_common_hits)

    assert panel.size == (2, 2)


def test_synthetic_benchmark_detects_feature_and_collision_regressions(tmp_path):
    report = compare_mesh_quality.run_benchmark(tmp_path, sample_count=1000)

    assert report["passed"] is True
    assert (
        report["regions"]["missing_column"]["column"][
            "feature_retention_fraction_within_half_voxel"
        ]
        < 0.9
    )
    assert (
        report["regions"]["collapsed_stair"]["stairs"][
            "feature_retention_fraction_within_half_voxel"
        ]
        < 0.9
    )
    assert report["regions"]["cracked_seam"]["seam"]["boundary_length_m"] > 1.0
    assert report["collision_probes"]["sphere_sweep_clearance_m"]["cracked_seam"] > 0.0
    assert report["collision_probes"]["capsule_sweep_clearance_m"]["protrusion"] <= 0.0
    assert (tmp_path / "quality_benchmark.json").is_file()
