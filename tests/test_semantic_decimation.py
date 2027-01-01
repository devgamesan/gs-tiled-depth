"""Unit tests for semantic-aware tolerance-based decimation (Issue #269)."""

from __future__ import annotations

import io
import queue
import threading
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import trimesh

from gs_tiled_depth.config import load_config
from gs_tiled_depth.mesh_simplification import simplify_mesh
from gs_tiled_depth.meshops import _postprocess_stage_key, apply_pipeline
from gs_tiled_depth.semantic_decimation import (
    CLASS_TO_ID,
    decimate_mesh_tolerance,
    default_tolerance_decimation_settings,
    resolve_face_classes,
)
from gs_tiled_depth.semantic_inference import FLOOR_ID, OBSTACLE_ID, STAIRS_ID, WALL_ID

PROJECT_ROOT = Path(__file__).parents[1]


def _bumpy_grid(
    nx: int = 24,
    ny: int = 24,
    *,
    spacing: float = 0.05,
    bump_amplitude: float = 0.015,
    z_offset: float = 0.0,
    flip_winding: bool = False,
) -> trimesh.Trimesh:
    """Create an open triangulated grid with sinusoidal z variation."""
    xs = np.arange(nx, dtype=np.float64) * spacing
    ys = np.arange(ny, dtype=np.float64) * spacing
    gx, gy = np.meshgrid(xs, ys, indexing="xy")
    # Smooth interior bumps that taper to zero at borders.
    wx = np.sin(np.pi * np.arange(nx) / (nx - 1))
    wy = np.sin(np.pi * np.arange(ny) / (ny - 1))
    window = np.outer(wy, wx)
    gz = z_offset + bump_amplitude * window * np.sin(2.0 * np.pi * gx / (nx * spacing * 0.5))
    verts = np.column_stack((gx.ravel(), gy.ravel(), gz.ravel()))
    faces = []
    for j in range(ny - 1):
        for i in range(nx - 1):
            a = j * nx + i
            b = a + 1
            c = a + nx
            d = c + 1
            if flip_winding:
                faces.append((a, c, b))
                faces.append((b, c, d))
            else:
                faces.append((a, b, c))
                faces.append((b, d, c))
    return trimesh.Trimesh(vertices=verts, faces=np.asarray(faces, dtype=np.int64), process=False)


def _uniform_semantic(n_faces: int, label: int, conf: float = 0.9, views: int = 4) -> dict:
    return {
        "labels": np.full(n_faces, label, dtype=np.int32),
        "confidences": np.full(n_faces, conf, dtype=np.float32),
        "views": np.full(n_faces, views, dtype=np.int32),
    }


def test_sample_configs_load_with_default_ratio_mode():
    for sample in ("pipeline_config.indoor.sample.yaml", "pipeline_config.outdoor.sample.yaml"):
        cfg = load_config(PROJECT_ROOT / sample)
        simp = cfg["pipelines"]["mesh_postprocess"]["simplification"]
        assert simp["mode"] == "ratio"
        assert simp["tolerance"]["class_tolerances_m"]["floor"] == pytest.approx(0.005)
        assert simp["tolerance"]["class_tolerances_m"]["wall"] == pytest.approx(0.015)
        assert simp["tolerance"]["class_tolerances_m"]["unknown"] == pytest.approx(0.015)
        assert simp["tolerance"]["class_tolerances_m"]["ceiling"] == pytest.approx(0.030)
        assert simp["tolerance"]["feature_angle_degrees"] == pytest.approx(60.0)


def test_scale_validation_and_unit_conversion():
    mesh = _bumpy_grid(16, 16, spacing=0.05, bump_amplitude=0.012)
    with pytest.raises(ValueError, match="meters_per_unit"):
        decimate_mesh_tolerance(mesh, meters_per_unit=None)
    with pytest.raises(ValueError, match="meters_per_unit"):
        decimate_mesh_tolerance(mesh, meters_per_unit=0.0)
    with pytest.raises(ValueError, match="meters_per_unit"):
        decimate_mesh_tolerance(mesh, meters_per_unit=-1.0)
    with pytest.raises(ValueError, match="meters_per_unit"):
        decimate_mesh_tolerance(mesh, meters_per_unit=float("nan"))

    metrics_m: dict = {}
    out_m = decimate_mesh_tolerance(
        mesh, default_tolerance_decimation_settings(), meters_per_unit=1.0, metrics=metrics_m
    )

    # Same geometry expressed in centimeters (meters_per_unit=0.01) must produce identical reduction.
    mesh_cm = mesh.copy()
    mesh_cm.vertices = mesh_cm.vertices * 100.0
    metrics_cm: dict = {}
    out_cm = decimate_mesh_tolerance(
        mesh_cm, default_tolerance_decimation_settings(), meters_per_unit=0.01, metrics=metrics_cm
    )
    assert abs(len(out_m.faces) - len(out_cm.faces)) <= 4
    assert metrics_m["achieved_reduction"] == pytest.approx(
        metrics_cm["achieved_reduction"], abs=0.01
    )
    assert metrics_m["conservative_error_bound_m"] == pytest.approx(
        metrics_cm["conservative_error_bound_m"], abs=1.5e-3
    )
    assert metrics_m["measured_surface_error_m"]["symmetric"]["p95"] == pytest.approx(
        metrics_cm["measured_surface_error_m"]["symmetric"]["p95"], abs=5e-4
    )
    assert metrics_cm["meters_per_unit"] == pytest.approx(0.01)


def test_tolerance_controls_reduction_monotonically():
    mesh = _bumpy_grid(24, 24, spacing=0.05, bump_amplitude=0.015)

    tight = default_tolerance_decimation_settings()
    tight["global_max_error_m"] = 0.002
    tight["class_tolerances_m"] = {k: 0.002 for k in tight["class_tolerances_m"]}
    tight["thin_obstacle_thickness_m"] = 0.0

    loose = default_tolerance_decimation_settings()
    loose["global_max_error_m"] = 0.030
    loose["class_tolerances_m"] = {k: 0.030 for k in loose["class_tolerances_m"]}
    loose["thin_obstacle_thickness_m"] = 0.0

    m_tight: dict = {}
    m_loose: dict = {}
    out_tight = decimate_mesh_tolerance(mesh, tight, meters_per_unit=1.0, metrics=m_tight)
    out_loose = decimate_mesh_tolerance(mesh, loose, meters_per_unit=1.0, metrics=m_loose)

    assert len(out_loose.faces) < len(out_tight.faces) < len(mesh.faces)
    assert m_tight["measured_surface_error_m"]["symmetric"]["p95"] <= 0.002 + 1e-4
    assert m_loose["measured_surface_error_m"]["symmetric"]["p95"] <= 0.030 + 1e-4
    # Conservative bound and measured sample max must both be reported separately.
    assert "conservative_error_bound_m" in m_loose
    assert "max" in m_loose["measured_surface_error_m"]["symmetric"]


def test_class_dependent_tolerance_floor_vs_ceiling():
    # Ceiling faces downward (-Z) and is above median height.
    floor_mesh = _bumpy_grid(20, 20, spacing=0.05, bump_amplitude=0.015, z_offset=0.0)
    ceil_mesh = _bumpy_grid(
        20, 20, spacing=0.05, bump_amplitude=0.015, z_offset=2.5, flip_winding=True
    )
    combined = trimesh.util.concatenate([floor_mesh, ceil_mesh])
    n_floor = len(floor_mesh.faces)
    n_ceil = len(ceil_mesh.faces)

    labels = np.empty(n_floor + n_ceil, dtype=np.int32)
    labels[:n_floor] = FLOOR_ID
    labels[n_floor:] = WALL_ID
    sem = {
        "labels": labels,
        "confidences": np.full(len(labels), 0.95, dtype=np.float32),
        "views": np.full(len(labels), 5, dtype=np.int32),
    }

    settings = default_tolerance_decimation_settings()
    settings["thin_obstacle_thickness_m"] = 0.0
    metrics: dict = {}
    decimate_mesh_tolerance(
        combined, settings, meters_per_unit=1.0, up_axis="Z", semantic_data=sem, metrics=metrics
    )

    assert metrics["semantics_available"] is True
    assert metrics["ceiling_classification"]["accepted"] == n_ceil
    floor_stats = metrics["per_class"]["floor"]
    ceil_stats = metrics["per_class"]["ceiling"]
    # Ceiling (30 mm) should reduce more aggressively than floor (5 mm) on identical bumps.
    assert ceil_stats["reduction"] > floor_stats["reduction"]
    assert floor_stats["measured_symmetric_m"]["p95"] <= 0.005 + 1e-4


def test_ceiling_misclassification_guard():
    # Upward-facing floor wrongly labeled as WALL_ID must NOT be treated as ceiling.
    floor_mesh = _bumpy_grid(12, 12, spacing=0.05, bump_amplitude=0.005, z_offset=0.0)
    ceil_mesh = _bumpy_grid(
        12, 12, spacing=0.05, bump_amplitude=0.005, z_offset=2.5, flip_winding=True
    )
    combined = trimesh.util.concatenate([floor_mesh, ceil_mesh])
    n_floor = len(floor_mesh.faces)
    sem = _uniform_semantic(len(combined.faces), WALL_ID, conf=0.95, views=5)
    class_ids, info = resolve_face_classes(
        np.asarray(combined.vertices),
        np.asarray(combined.faces),
        up_axis="Z",
        semantic_data=sem,
    )
    # Upward-facing floor stays "wall" (10 mm), NOT "ceiling" (30 mm).
    assert np.all(class_ids[:n_floor] == CLASS_TO_ID["wall"])
    assert np.all(class_ids[n_floor:] == CLASS_TO_ID["ceiling"])
    assert info["ceiling_rejected_as_wall"] == n_floor


def test_missing_and_uncertain_semantics_fallback_to_unknown():
    mesh = _bumpy_grid(16, 16, spacing=0.05, bump_amplitude=0.01)

    m_missing: dict = {}
    decimate_mesh_tolerance(
        mesh, default_tolerance_decimation_settings(), meters_per_unit=1.0, metrics=m_missing
    )
    assert m_missing["semantics_available"] is False
    assert m_missing["unknown_face_ratio"] == pytest.approx(1.0)

    # Low confidence -> unknown
    low_conf = _uniform_semantic(len(mesh.faces), WALL_ID, conf=0.2, views=5)
    ids_lc, info_lc = resolve_face_classes(
        np.asarray(mesh.vertices), np.asarray(mesh.faces), semantic_data=low_conf
    )
    assert np.all(ids_lc == CLASS_TO_ID["unknown"])
    assert info_lc["unknown_face_ratio"] == pytest.approx(1.0)

    # Insufficient views -> unknown
    low_views = _uniform_semantic(len(mesh.faces), OBSTACLE_ID, conf=0.99, views=1)
    ids_lv, info_lv = resolve_face_classes(
        np.asarray(mesh.vertices), np.asarray(mesh.faces), semantic_data=low_views
    )
    assert np.all(ids_lv == CLASS_TO_ID["unknown"])
    assert info_lv["unknown_face_ratio"] == pytest.approx(1.0)


def test_protects_corrected_faces_and_thin_obstacles():
    # Protected corrected faces remain untouched.
    mesh = _bumpy_grid(20, 20, spacing=0.05, bump_amplitude=0.002)
    mask = np.zeros(len(mesh.faces), dtype=bool)
    mask[:40] = True
    orig_protected_verts = np.asarray(mesh.vertices)[np.asarray(mesh.faces)[mask].ravel()].copy()

    settings = default_tolerance_decimation_settings()
    settings["thin_obstacle_thickness_m"] = 0.0
    metrics: dict = {}
    out = decimate_mesh_tolerance(
        mesh, settings, meters_per_unit=1.0, protected_face_mask=mask, metrics=metrics
    )
    assert metrics["protection_counts"]["protected_corrected_faces"] == 40
    # Every vertex from protected faces must still exist at identical coordinates.
    from scipy.spatial import cKDTree

    dists, _ = cKDTree(np.asarray(out.vertices)).query(orig_protected_verts)
    assert float(dists.max()) < 1e-10

    # Thin two-sided barrier (thickness 0.02 m < threshold 0.04 m) must be protected.
    barrier = trimesh.creation.box(extents=(0.02, 1.0, 1.0))
    barrier = barrier.subdivide().subdivide()
    m_thin: dict = {}
    thin_settings = default_tolerance_decimation_settings()
    thin_settings["thin_obstacle_thickness_m"] = 0.04
    thin_settings["feature_angle_degrees"] = 85.0
    decimate_mesh_tolerance(barrier, thin_settings, meters_per_unit=1.0, metrics=m_thin)
    assert m_thin["protection_counts"]["thin_obstacle_faces"] > 0
    assert m_thin["output_faces"] == len(barrier.faces)


def test_patch_rollback_and_rejection_reason_on_validation_failure():
    mesh = _bumpy_grid(18, 18, spacing=0.05, bump_amplitude=0.002)
    settings = default_tolerance_decimation_settings()
    settings["thin_obstacle_thickness_m"] = 0.0
    settings["check_self_intersections"] = True

    bad_report = {
        "counts": {
            "non_manifold_edges": 0,
            "duplicate_faces": 0,
            "degenerate_faces": 0,
            "self_intersections": 0,
        }
    }
    worse_report = {
        "counts": {
            "non_manifold_edges": 1,
            "duplicate_faces": 0,
            "degenerate_faces": 0,
            "self_intersections": 0,
        }
    }
    metrics: dict = {}
    topo_mock = patch(
        "gs_tiled_depth.semantic_decimation.patching.validate_mesh_topology",
        side_effect=[bad_report, worse_report],
    )
    with (
        topo_mock as mock_topo,
        patch(
            "gs_tiled_depth.semantic_decimation.validation.validate_mesh_topology",
            mock_topo,
        ),
    ):
        out = decimate_mesh_tolerance(mesh, settings, meters_per_unit=1.0, metrics=metrics)

    assert len(out.faces) == len(mesh.faces)
    assert metrics["kept_input"] is True
    assert metrics["rolled_back_patches"] == 1
    assert metrics["rollback_reasons"].get("topology_non_manifold_edges_increased") == 1


def test_ratio_mode_backward_compatibility_and_checkpoint_key():
    mesh = _bumpy_grid(16, 16, spacing=0.05, bump_amplitude=0.002)
    ratio_settings = {
        "enabled": True,
        "mode": "ratio",
        "target_face_ratio": 0.5,
        "target_face_count": None,
        "preserve_border": True,
        "partitioned": False,
    }
    m_ratio: dict = {}
    out_ratio = simplify_mesh(mesh, ratio_settings, metrics=m_ratio)
    assert len(out_ratio.faces) < len(mesh.faces)
    assert "mode" not in m_ratio  # existing ratio metrics shape unchanged

    # Checkpoint key for tolerance mode changes when meters_per_unit changes.
    cfg_m = load_config(PROJECT_ROOT / "pipeline_config.outdoor.sample.yaml")
    cfg_m["pipelines"]["mesh_postprocess"]["simplification"]["mode"] = "tolerance"
    cfg_cm = load_config(PROJECT_ROOT / "pipeline_config.outdoor.sample.yaml")
    cfg_cm["pipelines"]["mesh_postprocess"]["simplification"]["mode"] = "tolerance"
    cfg_cm["scene"]["meters_per_unit"] = 0.01

    simp_m = cfg_m["pipelines"]["mesh_postprocess"]["simplification"]
    simp_cm = cfg_cm["pipelines"]["mesh_postprocess"]["simplification"]
    k_m = _postprocess_stage_key(
        "base",
        "simplification",
        {**simp_m, "_meters_per_unit": 1.0, "_up_axis": "Z"},
        cfg_m,
        stairs_enabled=False,
    )
    k_cm = _postprocess_stage_key(
        "base",
        "simplification",
        {**simp_cm, "_meters_per_unit": 0.01, "_up_axis": "Z"},
        cfg_cm,
        stairs_enabled=False,
    )
    assert k_m != k_cm


def test_pipeline_tolerance_mode_end_to_end():
    cfg = load_config(PROJECT_ROOT / "pipeline_config.outdoor.sample.yaml")
    post = cfg["pipelines"]["mesh_postprocess"]
    post["cleaning"]["enabled"] = False
    post["hole_filling"]["enabled"] = False
    post["smoothing"]["enabled"] = False
    post["plane_flattening"]["floor"] = False
    post["plane_flattening"]["stairs"] = False
    post["plane_flattening"]["walls"] = False
    post["plane_flattening"]["ceiling"] = False
    post["plane_flattening"]["semantic"]["enabled"] = False
    post["simplification"]["enabled"] = True
    post["simplification"]["mode"] = "tolerance"
    post["simplification"]["tolerance"]["thin_obstacle_thickness_m"] = 0.0

    mesh = _bumpy_grid(18, 18, spacing=0.05, bump_amplitude=0.002)
    stage_metrics: dict = {}
    out = apply_pipeline(mesh, cfg, stage_metrics=stage_metrics)
    assert len(out.faces) < len(mesh.faces)
    assert stage_metrics["simplification"]["mode"] == "tolerance"
    assert stage_metrics["simplification"]["semantics_available"] is False


def test_ramp_and_stairs_classification():
    # Tilted plane (~25 deg slope from horizontal) labeled FLOOR_ID -> "ramp".
    ramp = _bumpy_grid(8, 8, spacing=0.05, bump_amplitude=0.0)
    rot = trimesh.transformations.rotation_matrix(np.deg2rad(25.0), [1.0, 0.0, 0.0])
    ramp.apply_transform(rot)
    sem_ramp = _uniform_semantic(len(ramp.faces), FLOOR_ID, conf=0.95, views=3)
    ids_ramp, info_ramp = resolve_face_classes(
        np.asarray(ramp.vertices), np.asarray(ramp.faces), up_axis="Z", semantic_data=sem_ramp
    )
    assert np.all(ids_ramp == CLASS_TO_ID["ramp"])
    assert info_ramp["ramp_faces"] == len(ramp.faces)

    # Stairs label -> "stairs" (5 mm).
    sem_stairs = _uniform_semantic(len(ramp.faces), STAIRS_ID, conf=0.95, views=3)
    ids_stairs, _ = resolve_face_classes(
        np.asarray(ramp.vertices), np.asarray(ramp.faces), up_axis="Z", semantic_data=sem_stairs
    )
    assert np.all(ids_stairs == CLASS_TO_ID["stairs"])


def test_multipatch_direct_shared_vertex_merge_preserves_seams():
    from gs_tiled_depth.mesh_topology import edge_topology_counts

    mesh = _bumpy_grid(24, 24, spacing=0.05, bump_amplitude=0.004)
    before_topo = edge_topology_counts(np.asarray(mesh.faces), len(mesh.vertices))
    settings = default_tolerance_decimation_settings()
    settings["patch_target_faces"] = 200
    settings["thin_obstacle_thickness_m"] = 0.0
    metrics: dict = {}
    out = decimate_mesh_tolerance(mesh, settings, meters_per_unit=1.0, metrics=metrics)

    assert metrics["patch_count"] > 1
    assert metrics["accepted_patches"] > 0
    assert len(out.faces) < len(mesh.faces)
    after_topo = edge_topology_counts(np.asarray(out.faces), len(out.vertices))
    assert after_topo["boundary_edges"] <= before_topo["boundary_edges"]
    assert after_topo["non_manifold_edges"] == before_topo["non_manifold_edges"]
    # Surviving open boundary vertices stay within 1 mm of the original boundary.
    from scipy.spatial import cKDTree

    from gs_tiled_depth._simplification import topology_with_boundary

    before_b, _, _, _ = topology_with_boundary(
        np.asarray(mesh.faces, dtype=np.int32), len(mesh.vertices)
    )
    after_b, _, _, _ = topology_with_boundary(
        np.asarray(out.faces, dtype=np.int32), len(out.vertices)
    )
    dists, _ = cKDTree(np.asarray(mesh.vertices)[before_b]).query(np.asarray(out.vertices)[after_b])
    assert float(dists.max()) <= 1e-3


@pytest.mark.parametrize("patch_errors", [(0.005, 0.002, None), (None, 0.002, 0.005)])
def test_shifted_pass_keeps_maximum_shared_error_with_rolled_back_neighbor(
    monkeypatch, patch_errors
):
    from gs_tiled_depth.semantic_decimation import patching

    angles = np.arange(6) * np.pi / 3
    vertices = np.vstack(
        (np.zeros(3), np.column_stack((np.cos(angles), np.sin(angles), np.zeros(6))))
    )
    rim = np.arange(1, 7)
    faces = np.column_stack((np.zeros(6, dtype=np.int64), rim, np.roll(rim, -1)))
    mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
    monkeypatch.setattr(
        patching, "_assign_partitions", lambda *_args, **_kwargs: np.repeat(np.arange(3), 2)
    )
    monkeypatch.setattr(patching, "_default_patch_workers", lambda: 1)
    shifted_errors = []

    def decimate_patch(local_vertices, local_faces, *_args, seed, local_base_err, **_kwargs):
        center = np.flatnonzero(np.all(local_vertices == 0.0, axis=1)).item()
        if local_base_err is not None:
            shifted_errors.append(local_base_err[center])
            return {"accepted": False, "reason": "no_valid_collapses", "collapse_stats": {}}
        error = patch_errors[(seed - 42) // 17]
        if error is None:
            return {"accepted": False, "reason": "no_valid_collapses", "collapse_stats": {}}
        vertex_error = np.zeros(len(local_vertices))
        vertex_error[center] = error
        empty_samples = np.empty(0)
        return {
            "accepted": True,
            "intra_pass2_accepted": False,
            "collapse_stats": {},
            "conservative_bound_units": error,
            "class_bounds_units": {},
            "d_ab": empty_samples,
            "c_ab": empty_samples,
            "d_ba": empty_samples,
            "c_ba": empty_samples,
            "surv_orig_ids": np.arange(len(local_faces)),
            "vertices": local_vertices,
            "faces": local_faces,
            "vertex_err_units": vertex_error,
            "comp_order": np.arange(len(local_vertices)),
        }

    monkeypatch.setattr(patching, "_decimate_single_patch", decimate_patch)
    metrics = {}
    decimate_mesh_tolerance(
        mesh,
        {"patch_target_faces": 2, "thin_obstacle_thickness_m": 0.0},
        meters_per_unit=1.0,
        metrics=metrics,
    )
    assert metrics["rolled_back_patches"] == 1
    assert shifted_errors == [0.005, 0.005, 0.005]


def test_sample_configs_have_issue276_tolerance_defaults():
    for sample in ("pipeline_config.indoor.sample.yaml", "pipeline_config.outdoor.sample.yaml"):
        cfg = load_config(PROJECT_ROOT / sample)
        tol = cfg["pipelines"]["mesh_postprocess"]["simplification"]["tolerance"]
        assert tol["patch_target_faces"] == 150_000
        assert tol["post_plane_flattening"] is True


def test_collinear_1d_collapse_on_ridge_and_boundary():
    # L-shaped folded sheet with a straight 90-degree sharp ridge along y == 0.5
    # and straight open boundaries on all 4 sides + 4 fixed corners.
    nx, ny = 21, 11
    xs = np.linspace(0.0, 2.0, nx)
    ys = np.linspace(0.0, 1.0, ny)
    gx, gy = np.meshgrid(xs, ys, indexing="xy")
    # Flat horizontal wing (y <= 0.5, z = 0) and vertical wing (y >= 0.5, z = y - 0.5).
    gz = np.where(gy <= 0.5, 0.0, gy - 0.5)
    gy_eff = np.where(gy <= 0.5, gy, 0.5)
    verts = np.column_stack((gx.ravel(), gy_eff.ravel(), gz.ravel()))
    faces = []
    for j in range(ny - 1):
        for i in range(nx - 1):
            a = j * nx + i
            b = a + 1
            c = a + nx
            d = c + 1
            faces.append((a, b, c))
            faces.append((b, d, c))
    faces_arr = np.asarray(faces, dtype=np.int64)
    mesh = trimesh.Trimesh(vertices=verts, faces=faces_arr, process=False)

    # Mark horizontal wing as FLOOR and vertical wing as WALL so ridge is also a semantic boundary.
    face_cy = verts[faces_arr].mean(axis=1)[:, 2]
    labels = np.where(face_cy > 1e-6, WALL_ID, FLOOR_ID).astype(np.int32)
    sem = {
        "labels": labels,
        "confidences": np.full(len(faces_arr), 0.95, dtype=np.float32),
        "views": np.full(len(faces_arr), 4, dtype=np.int32),
    }

    settings = default_tolerance_decimation_settings()
    settings["thin_obstacle_thickness_m"] = 0.0
    metrics: dict = {}
    out = decimate_mesh_tolerance(
        mesh, settings, meters_per_unit=1.0, semantic_data=sem, metrics=metrics
    )

    assert len(out.faces) < len(mesh.faces) * 0.6
    assert metrics["collapse_stats"].get("accepted_collinear_1d", 0) > 0
    assert metrics["measured_surface_error_m"]["symmetric"]["max"] < 1e-4

    # All 6 corner / ridge-endpoint vertices must remain exact.
    from scipy.spatial import cKDTree

    corners = np.array(
        [
            [0.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [0.0, 0.5, 0.0],
            [2.0, 0.5, 0.0],
            [0.0, 0.5, 0.5],
            [2.0, 0.5, 0.5],
        ]
    )
    dists, _ = cKDTree(np.asarray(out.vertices)).query(corners)
    assert float(dists.max()) < 1e-10


def test_two_pass_and_tighter_bound_preserves_tolerance():
    mesh = _bumpy_grid(36, 36, spacing=0.05, bump_amplitude=0.006)
    settings = default_tolerance_decimation_settings()
    settings["thin_obstacle_thickness_m"] = 0.0
    settings["patch_target_faces"] = 5000  # single patch to test intra-patch Pass 2
    metrics: dict = {}
    out = decimate_mesh_tolerance(mesh, settings, meters_per_unit=1.0, metrics=metrics)

    assert len(out.faces) < len(mesh.faces) * 0.5
    assert metrics["measured_surface_error_m"]["symmetric"]["p95"] <= 0.015 + 1e-4
    assert metrics["conservative_error_bound_m"] <= 0.015 + 1e-4


def test_shifted_boundary_second_pass_reduces_seam_strips():
    from gs_tiled_depth.mesh_topology import edge_topology_counts

    mesh = _bumpy_grid(32, 32, spacing=0.05, bump_amplitude=0.003)
    before_topo = edge_topology_counts(np.asarray(mesh.faces), len(mesh.vertices))
    settings = default_tolerance_decimation_settings()
    settings["patch_target_faces"] = 400
    settings["thin_obstacle_thickness_m"] = 0.0
    metrics: dict = {}
    out = decimate_mesh_tolerance(mesh, settings, meters_per_unit=1.0, metrics=metrics)

    assert metrics["patch_count"] > 1
    assert metrics["pass2_shifted"] is not None
    assert metrics["pass2_shifted"]["patch_count"] > 1
    assert len(out.faces) <= metrics["pass1_output_faces"]
    assert len(out.faces) < len(mesh.faces)
    assert metrics["measured_surface_error_m"]["symmetric"]["p95"] <= 0.015 + 1e-4
    after_topo = edge_topology_counts(np.asarray(out.faces), len(out.vertices))
    assert after_topo["non_manifold_edges"] == before_topo["non_manifold_edges"]
    assert after_topo["boundary_edges"] <= before_topo["boundary_edges"]


def test_post_plane_flattening_synergy_in_pipeline():
    cfg = load_config(PROJECT_ROOT / "pipeline_config.outdoor.sample.yaml")
    post = cfg["pipelines"]["mesh_postprocess"]
    post["cleaning"]["enabled"] = False
    post["hole_filling"]["enabled"] = False
    post["smoothing"]["enabled"] = False
    post["plane_flattening"]["floor"] = True
    post["plane_flattening"]["floor_mode"] = "planar"
    post["plane_flattening"]["stairs"] = False
    post["plane_flattening"]["walls"] = False
    post["plane_flattening"]["ceiling"] = False
    post["plane_flattening"]["semantic"]["enabled"] = False
    post["simplification"]["enabled"] = True
    post["simplification"]["mode"] = "tolerance"
    post["simplification"]["tolerance"]["post_plane_flattening"] = True
    post["simplification"]["tolerance"]["thin_obstacle_thickness_m"] = 0.0

    # Bumpy horizontal floor with 12 mm amplitude (exceeds 5 mm floor tolerance before flattening).
    mesh = _bumpy_grid(28, 28, spacing=0.05, bump_amplitude=0.012)
    stage_order: list[str] = []
    stage_metrics: dict = {}
    out = apply_pipeline(
        mesh,
        cfg,
        stage_changed=stage_order.append,
        stage_metrics=stage_metrics,
    )
    assert stage_order == ["plane_flattening", "simplification"]
    assert len(out.faces) < len(mesh.faces)
    assert stage_metrics["simplification"]["mode"] == "tolerance"

    # Ratio mode must preserve original order (simplification before plane_flattening).
    cfg_ratio = load_config(PROJECT_ROOT / "pipeline_config.outdoor.sample.yaml")
    rp = cfg_ratio["pipelines"]["mesh_postprocess"]
    rp["cleaning"]["enabled"] = False
    rp["hole_filling"]["enabled"] = False
    rp["smoothing"]["enabled"] = False
    rp["plane_flattening"]["floor"] = True
    rp["plane_flattening"]["stairs"] = False
    rp["plane_flattening"]["walls"] = False
    rp["plane_flattening"]["ceiling"] = False
    rp["plane_flattening"]["semantic"]["enabled"] = False
    rp["simplification"]["enabled"] = True
    rp["simplification"]["mode"] = "ratio"
    rp["simplification"]["target_face_ratio"] = 0.5
    ratio_order: list[str] = []
    apply_pipeline(mesh.copy(), cfg_ratio, stage_changed=ratio_order.append)
    assert ratio_order == ["simplification", "plane_flattening"]


def test_post_plane_flattening_protects_generated_faces_and_treads_after_resume(
    tmp_path, monkeypatch
):
    from gs_tiled_depth import (
        mesh_plane_flattening,
        meshops,
        semantic_inference,
        stair_flattening,
        surface_gaps,
    )

    config = load_config(PROJECT_ROOT / "pipeline_config.outdoor.sample.yaml")
    post = config["pipelines"]["mesh_postprocess"]
    for stage in ("cleaning", "hole_filling", "smoothing"):
        post[stage]["enabled"] = False
    post["plane_flattening"].update(
        floor=True, floor_mode="planar", stairs=True, walls=False, ceiling=False
    )
    post["plane_flattening"]["semantic"]["enabled"] = True
    post["simplification"].update(enabled=True, mode="tolerance")
    post["simplification"]["tolerance"]["post_plane_flattening"] = True

    # A coplanar fan rebuilds to two triangles. A neighboring projected triangle,
    # a stair tread, and an appended gap patch survive vertex index compaction.
    vertices = np.array(
        [
            [0, 0, 0],
            [1, 0, 0],
            [1, 1, 0],
            [0, 1, 0],
            [0.5, 0.5, 0],
            [2, 0, 0.02],
            [3, 0, 0],
            [2, 1, 0],
            [4, 0, 0],
            [5, 0, 0],
            [4, 1, 0],
            [6, 0, 0],
            [7, 0, 0],
            [6, 1, 0],
        ],
        dtype=float,
    )
    faces = np.array(
        [[0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4], [5, 6, 7], [8, 9, 10]],
    )
    mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
    monkeypatch.setattr(
        semantic_inference,
        "run_semantic_inference",
        lambda *_args, **_kwargs: _uniform_semantic(6, FLOOR_ID),
    )
    monkeypatch.setattr(
        stair_flattening,
        "flatten_stairs",
        lambda mesh, *_args, **_kwargs: (mesh, np.array([False] * 5 + [True])),
    )

    def project_floor(mesh, _up_axis, _voxel_size, metrics, regions, *_args, **_kwargs):
        projected = mesh.vertices.copy()
        projected[5, 2] = 0.0
        regions.append((np.arange(5), np.array([0.0, 0.0, 1.0]), 0.0))
        metrics.update(detected=True, replaced_area=1.0, vetoed_candidates=0, vetoed_faces=0)
        return trimesh.Trimesh(vertices=projected, faces=mesh.faces, process=False)

    def append_gap(_vertices, faces, *_args, **_kwargs):
        return np.vstack((faces, [11, 12, 13])), dict(bridge_faces=0, filled_loops=1)

    protections = []

    def capture_protection(mesh, *_args, protected_face_mask, **_kwargs):
        protections.append(protected_face_mask.copy())
        return mesh

    monkeypatch.setattr(mesh_plane_flattening, "_correct_floor", project_floor)
    monkeypatch.setattr(surface_gaps, "fill_observed_gaps", append_gap)
    monkeypatch.setattr(meshops, "simplify_mesh", capture_protection)
    pipeline_args = dict(
        checkpoint_dir=tmp_path,
        checkpoint_base_key="input",
        semantic_context={},
        log=lambda _: None,
    )

    def old_stage_key(previous_key, name, settings, *args, **kwargs):
        settings = settings.copy()
        settings.pop("_tolerance_face_protection_version", None)
        return _postprocess_stage_key(previous_key, name, settings, *args, **kwargs)

    with monkeypatch.context() as old_version:
        old_version.setattr(meshops, "_postprocess_stage_key", old_stage_key)
        apply_pipeline(mesh.copy(), config, **pipeline_args)

    stage_order = []
    reused_stages = []
    result = apply_pipeline(
        mesh.copy(),
        config,
        stage_changed=stage_order.append,
        reused_stages=reused_stages,
        **pipeline_args,
    )
    assert reused_stages == ["semantic"]
    assert stage_order == ["plane_flattening", "simplification"]
    np.testing.assert_array_equal(protections[-1], [False, True, True, True, True])
    np.testing.assert_allclose(result.triangles[0, :, 2], 0)
    assert len(result.vertices) == len(mesh.vertices) - 1


def test_patch_pass_multithreaded_matches_single_threaded():
    from gs_tiled_depth.mesh_topology import edge_topology_counts
    from gs_tiled_depth.semantic_decimation import CLASS_NAMES_DECIMATION, _run_patch_pass

    mesh = _bumpy_grid(32, 32, spacing=0.05, bump_amplitude=0.003)
    vertices = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    class_ids = np.full(len(faces), CLASS_TO_ID["wall"], dtype=np.int8)
    vertex_tol = np.full(len(vertices), 0.015, dtype=np.float64)
    hard_base = np.zeros(len(vertices), dtype=bool)
    class_tols = np.full(len(CLASS_NAMES_DECIMATION), 0.015, dtype=np.float64)

    common = {
        "class_tols_units": class_tols,
        "global_tol_units": 0.030,
        "scale_m": 1.0,
        "thin_thickness_units": 0.04,
        "feature_angle": 60.0,
        "cos_max_dev": float(np.cos(np.deg2rad(30.0))),
        "preserve_border": True,
        "patch_target_faces": 400,
        "validation_samples": 1024,
        "check_si": False,
        "voxel_size": 0.03,
        "global_floor": 0,
        "partition_shift": 0,
        "base_vertex_err": None,
        "enable_intra_pass2": True,
        "seed_offset": 42,
    }
    res_single = _run_patch_pass(
        vertices, faces, class_ids, vertex_tol, hard_base, max_workers=1, **common
    )
    res_multi = _run_patch_pass(
        vertices, faces, class_ids, vertex_tol, hard_base, max_workers=4, **common
    )

    assert res_single["patch_count"] > 1
    assert res_multi["patch_count"] == res_single["patch_count"]
    assert res_multi["accepted_patches"] == res_single["accepted_patches"]
    assert res_multi["rolled_back_patches"] == res_single["rolled_back_patches"]
    assert res_multi["collapse_stats"] == res_single["collapse_stats"]
    assert np.array_equal(res_multi["faces"], res_single["faces"])
    assert np.array_equal(res_multi["vertices"], res_single["vertices"])
    assert np.array_equal(res_multi["merged_thin_verts"], res_single["merged_thin_verts"])

    before_topo = edge_topology_counts(faces, len(vertices))
    after_topo = edge_topology_counts(res_multi["faces"], len(res_multi["vertices"]))
    assert after_topo["non_manifold_edges"] == before_topo["non_manifold_edges"]
    assert after_topo["boundary_edges"] <= before_topo["boundary_edges"]


def test_pass2_skips_thin_obstacle_raycast_and_preserves_protection(monkeypatch):
    import gs_tiled_depth.semantic_decimation as sd
    import gs_tiled_depth.semantic_decimation.patching as sd_patching

    # Multi-patch bumpy grid plus a thin two-sided 2 cm wall plate that triggers thin protection.
    floor = _bumpy_grid(32, 32, spacing=0.05, bump_amplitude=0.003)
    front = _bumpy_grid(8, 8, spacing=0.05, bump_amplitude=0.0)
    front_v = np.column_stack(
        (
            front.vertices[:, 0] + 0.5,
            np.full(len(front.vertices), 0.70),
            front.vertices[:, 1] + 0.05,
        )
    )
    back_v = front_v.copy()
    back_v[:, 1] = 0.72
    front_f = np.asarray(front.faces, dtype=np.int64)
    back_f = front_f[:, ::-1] + len(front_v)
    plate_v = np.vstack((front_v, back_v))
    plate_f = np.vstack((front_f, back_f))

    vertices = np.vstack((np.asarray(floor.vertices, dtype=np.float64), plate_v))
    faces = np.vstack((np.asarray(floor.faces, dtype=np.int64), plate_f + len(floor.vertices)))
    mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)

    orig_detect = sd._detect_thin_obstacle_vertices
    orig_run_pass = sd._run_patch_pass
    active_label = {"value": ""}
    thin_calls_by_label: dict[str, int] = {}

    def spy_run_pass(*args, **kwargs):
        active_label["value"] = kwargs.get("label", "unknown")
        thin_calls_by_label.setdefault(active_label["value"], 0)
        return orig_run_pass(*args, **kwargs)

    def spy_detect(*args, **kwargs):
        thin_calls_by_label[active_label["value"]] = (
            thin_calls_by_label.get(active_label["value"], 0) + 1
        )
        return orig_detect(*args, **kwargs)

    monkeypatch.setattr(sd, "_run_patch_pass", spy_run_pass)
    monkeypatch.setattr(sd_patching, "_detect_thin_obstacle_vertices", spy_detect)

    settings = default_tolerance_decimation_settings()
    settings["patch_target_faces"] = 400
    settings["thin_obstacle_thickness_m"] = 0.04
    metrics: dict = {}
    out = decimate_mesh_tolerance(mesh, settings, meters_per_unit=1.0, metrics=metrics)

    assert metrics["patch_count"] > 1
    assert metrics["pass2_shifted"] is not None
    assert thin_calls_by_label.get("pass1", 0) > 0
    assert thin_calls_by_label.get("pass2_shifted", 0) == 0
    assert metrics["protection_counts"]["thin_obstacle_vertices"] > 0
    # Every original thin-plate vertex must remain intact in the output mesh.
    out_v = np.asarray(out.vertices, dtype=np.float64)
    from scipy.spatial import cKDTree

    dists, _ = cKDTree(out_v).query(plate_v)
    assert float(dists.max()) <= 1e-10


def test_count_degenerate_faces_numba_matches_validate_mesh_topology():
    from gs_tiled_depth.mesh_validation import validate_mesh_topology
    from gs_tiled_depth.semantic_decimation import _count_degenerate_faces_numba

    verts = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [2.0, 0.0, 0.0],  # collinear with 0 and 1
            [np.nan, 0.0, 0.0],  # non-finite
            [0.0, 0.0, 1e-13],  # tiny area <= 1e-12
        ],
        dtype=np.float64,
    )
    faces = np.array(
        [
            [0, 1, 2],  # valid
            [0, 0, 1],  # repeated vertex
            [0, 1, 3],  # collinear (zero area)
            [0, 1, 4],  # non-finite vertex
            [0, 1, 5],  # area = 0.5e-13 <= 1e-12
        ],
        dtype=np.int32,
    )
    mesh = trimesh.Trimesh(vertices=verts, faces=faces, process=False)
    ref = validate_mesh_topology(
        mesh,
        voxel_size=0.05,
        settings={"check_self_intersections": False, "check_t_junctions": False},
    )["counts"]["degenerate_faces"]
    assert _count_degenerate_faces_numba(verts, faces) == ref == 4


def test_effective_simplify_pool_workers_respects_budget():
    from gs_tiled_depth.semantic_decimation import _effective_simplify_pool_workers

    # Default budget fits 6 workers at ~150k faces each (48 MiB + 150k * 450 B ~ 112 MiB/worker).
    assert _effective_simplify_pool_workers(150_000, 6) == 6
    # Larger patches reduce the worker count to stay within budget.
    assert _effective_simplify_pool_workers(300_000, 6) < 6
    assert _effective_simplify_pool_workers(300_000, 6) >= 2
    # Huge patches or tiny budgets fall back to the in-process lock (0).
    assert _effective_simplify_pool_workers(1_000_000, 6) == 0
    assert _effective_simplify_pool_workers(150_000, 6, budget_bytes=64 * 1024 * 1024) == 0
    assert _effective_simplify_pool_workers(150_000, 1) == 0


@pytest.mark.parametrize("survives", [False, True])
def test_worker_loss_releases_pending_requests_and_keeps_live_worker(monkeypatch, survives):
    from gs_tiled_depth import _simplify_worker as worker

    class ControlledStdout(io.BytesIO):
        def __init__(self, data):
            super().__init__(data)
            self.reading = threading.Event()
            self.ready = threading.Event()

        def read(self, size):
            self.reading.set()
            assert self.ready.wait(5)
            return super().read(size)

    class FakeWorker:
        def __init__(self, output):
            self.stdin = io.BytesIO()
            self.stdout = ControlledStdout(output)
            self.returncode = None

        def poll(self):
            return self.returncode

        def wait(self, timeout=None):
            self.returncode = 0
            return self.returncode

    reply = worker._OK_HEADER.pack(worker._STATUS_OK, 0, 0, 0)
    broken_worker = FakeWorker(b"")
    other_worker = FakeWorker(reply * 3 if survives else b"")
    workers = iter((broken_worker, other_worker))
    monkeypatch.setattr(worker.subprocess, "Popen", lambda *_args, **_kwargs: next(workers))

    completed = queue.Queue()
    points = np.zeros((3, 3))
    triangles = np.array([[0, 1, 2]])

    def request(pool):
        try:
            pool.simplify(points, triangles, 1, True)
        except (EOFError, RuntimeError) as exc:
            completed.put(exc)
        else:
            completed.put(None)

    with worker.SimplifyWorkerPool(2) as pool:
        for _ in range(2):
            threading.Thread(target=request, args=(pool,), daemon=True).start()
        assert broken_worker.stdout.reading.wait(5)
        assert other_worker.stdout.reading.wait(5)
        threading.Thread(target=request, args=(pool,), daemon=True).start()

        broken_worker.stdout.ready.set()
        assert isinstance(completed.get(timeout=5), EOFError)
        other_worker.stdout.ready.set()
        remaining = [completed.get(timeout=5) for _ in range(2)]

        threading.Thread(target=request, args=(pool,), daemon=True).start()
        later = completed.get(timeout=5)
        if survives:
            assert remaining == [None, None]
            assert later is None
        else:
            assert sum(isinstance(value, EOFError) for value in remaining) == 1
            assert sum(isinstance(value, RuntimeError) for value in remaining) == 1
            assert isinstance(later, RuntimeError)
            assert "no live workers" in str(later)

    assert all(process.poll() is not None for process in (broken_worker, other_worker))


def test_patch_pass_falls_back_to_lock_when_simplify_monkeypatched(monkeypatch):
    import fast_simplification

    import gs_tiled_depth.semantic_decimation as sd

    orig_simplify = fast_simplification.simplify
    calls = 0

    def wrapped_simplify(*args, **kwargs):
        nonlocal calls
        calls += 1
        return orig_simplify(*args, **kwargs)

    monkeypatch.setattr(fast_simplification, "simplify", wrapped_simplify)
    assert sd._can_use_simplify_pool() is False

    mesh = _bumpy_grid(32, 32, spacing=0.05, bump_amplitude=0.003)
    vertices = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    class_ids = np.full(len(faces), CLASS_TO_ID["wall"], dtype=np.int8)
    vertex_tol = np.full(len(vertices), 0.015, dtype=np.float64)
    hard_base = np.zeros(len(vertices), dtype=bool)
    class_tols = np.full(len(sd.CLASS_NAMES_DECIMATION), 0.015, dtype=np.float64)
    logs: list[str] = []

    res = sd._run_patch_pass(
        vertices,
        faces,
        class_ids,
        vertex_tol,
        hard_base,
        class_tols_units=class_tols,
        global_tol_units=0.030,
        scale_m=1.0,
        thin_thickness_units=0.0,
        feature_angle=60.0,
        cos_max_dev=float(np.cos(np.deg2rad(30.0))),
        preserve_border=True,
        patch_target_faces=400,
        validation_samples=512,
        check_si=False,
        voxel_size=0.03,
        global_floor=0,
        partition_shift=0,
        base_vertex_err=None,
        enable_intra_pass2=False,
        seed_offset=42,
        log=logs.append,
        max_workers=4,
    )
    assert res["patch_count"] > 1
    assert calls > 0
    assert any("simplify_pool=0" in line for line in logs)


def test_validate_patch_boundary_rejects_disappeared_boundary_without_error():
    from gs_tiled_depth.semantic_decimation.validation import _validate_patch_boundary

    # Closed tetrahedron (4 verts, 4 faces) has zero boundary edges after edit,
    # while before_boundary had all 4 vertices marked True.
    verts = np.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    faces = np.array([[0, 2, 1], [0, 1, 3], [1, 2, 3], [2, 0, 3]], dtype=np.int64)
    before_boundary = np.ones(4, dtype=bool)
    empty_e = np.empty(0, dtype=np.int32)
    reason = _validate_patch_boundary(
        before_boundary,
        empty_e,
        empty_e,
        before_keys_len=3,
        before_nm=0,
        before_v=verts,
        local_shared=np.zeros(4, dtype=bool),
        after_v=verts,
        after_f=faces,
        comp_order=np.arange(4, dtype=np.int32),
        preserve_border=True,
    )
    assert reason == "boundary_changed"


def test_decimate_single_patch_carries_face_centroid_error_in_vertex_err():
    import open3d as o3d

    from gs_tiled_depth.semantic_decimation import CLASS_NAMES_DECIMATION
    from gs_tiled_depth.semantic_decimation.patching import _decimate_single_patch

    # Create a small curved ridge where simplifying a center vertex leaves surviving
    # vertices on the original mesh while the new face centroid deviates from it.
    mesh = _bumpy_grid(12, 12, spacing=0.08, bump_amplitude=0.015)
    verts = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    class_ids = np.full(len(faces), CLASS_TO_ID["wall"], dtype=np.int8)
    vtol = np.full(len(verts), 0.05, dtype=np.float64)
    hard = np.zeros(len(verts), dtype=bool)
    class_tols = np.full(len(CLASS_NAMES_DECIMATION), 0.05, dtype=np.float64)

    res = _decimate_single_patch(
        verts,
        faces,
        class_ids,
        vtol,
        hard,
        local_shared=np.zeros(len(verts), dtype=bool),
        preserve_border=True,
        feature_angle=60.0,
        class_tols_units=class_tols,
        global_tol_units=0.05,
        scale_m=1.0,
        cos_max_dev=float(np.cos(np.deg2rad(45.0))),
        voxel_size=0.03,
        validation_samples=512,
        check_self_intersections=False,
        min_face_count=4,
        seed=42,
        local_base_err=None,
        enable_intra_pass2=False,
    )
    assert res["accepted"] is True
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(
        o3d.core.Tensor(verts.astype(np.float32), dtype=o3d.core.Dtype.Float32),
        o3d.core.Tensor(faces.astype(np.uint32), dtype=o3d.core.Dtype.UInt32),
    )
    centers = res["vertices"][res["faces"]].mean(axis=1).astype(np.float32)
    closest = scene.compute_closest_points(o3d.core.Tensor(centers, dtype=o3d.core.Dtype.Float32))
    face_err = np.linalg.norm(centers - closest["points"].numpy(), axis=1)
    assert float(face_err.max()) > 0.0
    for corner in range(3):
        assert np.all(res["vertex_err_units"][res["faces"][:, corner]] >= face_err - 1e-6)
