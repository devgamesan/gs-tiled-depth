from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import trimesh

from gs_tiled_depth import meshops
from gs_tiled_depth.cli import main
from gs_tiled_depth.config import load_config
from gs_tiled_depth.mesh_repair import repair_mesh_topology
from gs_tiled_depth.mesh_validation import (
    default_topology_validation_settings,
    validate_local_edit,
    validate_mesh_topology,
    validate_usd_readback,
)
from gs_tiled_depth.meshio import save_mesh_atomic
from gs_tiled_depth.meshops import apply_pipeline

PROJECT_ROOT = Path(__file__).parents[1]


def _base_config() -> dict:
    config = load_config(PROJECT_ROOT / "pipeline_config.outdoor.sample.yaml")
    post = config["pipelines"]["mesh_postprocess"]
    post["cleaning"] = {"enabled": False, "min_component_area": 0.0, "min_triangle_area": 0.0}
    post["hole_filling"] = {"enabled": False, "max_boundary_edges": 32, "max_diameter": 0.1}
    post["smoothing"] = {
        "enabled": False,
        "iterations": 1,
        "lambda": 0.5,
        "mu": -0.53,
        "preserve_boundary": True,
    }
    post["simplification"] = {
        "enabled": False,
        "target_face_ratio": 1.0,
        "target_face_count": None,
        "preserve_border": True,
        "partitioned": False,
    }
    pf = post["plane_flattening"]
    pf["floor"] = False
    pf["walls"] = False
    pf["ceiling"] = False
    pf["stairs"] = False
    pf["semantic"]["enabled"] = False
    return config


def _open_quad_mesh() -> trimesh.Trimesh:
    verts = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
        ],
        dtype=np.float64,
    )
    faces = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int64)
    return trimesh.Trimesh(vertices=verts, faces=faces, process=False)


def test_open_manifold_is_valid_and_boundary_preserved():
    mesh = _open_quad_mesh()
    report = validate_mesh_topology(mesh, voxel_size=0.03)
    assert report["is_valid_open_manifold"] is True
    assert report["counts"]["boundary_edges"] == 4
    assert report["counts"]["boundary_loops"] == 1
    assert report["counts"]["small_boundary_loop_candidates"] == 0
    assert report["counts"]["non_manifold_edges"] == 0
    assert report["counts"]["non_manifold_vertices"] == 0
    assert report["counts"]["winding_inconsistencies"] == 0
    assert report["counts"]["self_intersections"] == 0
    assert report["counts"]["t_junctions"] == 0

    settings = default_topology_validation_settings()
    settings["mode"] = "repair"
    metrics: dict = {}
    repaired = repair_mesh_topology(mesh, settings, voxel_size=0.03, metrics=metrics)
    assert repaired is mesh
    assert metrics["after"]["counts"]["boundary_edges"] == 4


def test_detect_and_repair_degenerate_duplicate_and_unused():
    verts = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [2.0, 0.0, 0.0],  # unused
        ],
        dtype=np.float64,
    )
    faces = np.array(
        [
            [0, 1, 2],
            [0, 1, 2],  # duplicate
            [0, 0, 1],  # degenerate (repeated vertex)
        ],
        dtype=np.int64,
    )
    mesh = trimesh.Trimesh(vertices=verts, faces=faces, process=False)
    report = validate_mesh_topology(mesh, voxel_size=0.03)
    assert report["is_valid_open_manifold"] is False
    assert report["counts"]["degenerate_faces"] == 1
    assert report["counts"]["duplicate_faces"] == 1
    assert report["counts"]["unused_vertices"] == 1

    settings = default_topology_validation_settings()
    settings["mode"] = "repair"
    metrics: dict = {}
    repaired = repair_mesh_topology(mesh, settings, voxel_size=0.03, metrics=metrics)
    assert len(repaired.faces) == 1
    assert len(repaired.vertices) == 3
    assert metrics["after"]["is_valid_open_manifold"] is True


def test_detect_non_manifold_edge_and_preserve_valid_sheets():
    verts = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, -1.0, 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    faces = np.array(
        [
            [0, 1, 2],
            [1, 0, 3],
            [1, 0, 4],
        ],
        dtype=np.int64,
    )
    mesh = trimesh.Trimesh(vertices=verts, faces=faces, process=False)
    report = validate_mesh_topology(mesh, voxel_size=0.03)
    assert report["counts"]["non_manifold_edges"] == 1

    settings = default_topology_validation_settings()
    settings["mode"] = "repair"
    metrics: dict = {}
    repaired = repair_mesh_topology(mesh, settings, voxel_size=0.03, metrics=metrics)
    # Three equal valid sheets must NOT be deleted; rejection must be explicit.
    assert len(repaired.faces) == 3
    assert any(
        r["reason"] == "ambiguous_non_manifold_edge_preserved" for r in metrics["rejected_regions"]
    )


def test_repair_removes_tiny_hanging_non_manifold_fin():
    verts = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, -1.0, 0.0],
            [0.5, 0.0, 0.02],  # tiny hanging fin vertex
        ],
        dtype=np.float64,
    )
    faces = np.array(
        [
            [0, 1, 2],  # area 0.5
            [1, 0, 3],  # area 0.5
            [0, 1, 4],  # area 0.01 (tiny hanging fin)
        ],
        dtype=np.int64,
    )
    mesh = trimesh.Trimesh(vertices=verts, faces=faces, process=False)
    settings = default_topology_validation_settings()
    settings["mode"] = "repair"
    metrics: dict = {}
    repaired = repair_mesh_topology(mesh, settings, voxel_size=0.03, metrics=metrics)
    assert len(repaired.faces) == 2
    assert metrics["after"]["counts"]["non_manifold_edges"] == 0


def test_detect_and_split_non_manifold_pinch_vertex():
    verts = np.array(
        [
            [0.0, 0.0, 0.0],  # pinch vertex shared by two triangles
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [-1.0, 0.0, 0.0],
            [0.0, -1.0, 0.0],
        ],
        dtype=np.float64,
    )
    faces = np.array([[0, 1, 2], [0, 3, 4]], dtype=np.int64)
    mesh = trimesh.Trimesh(vertices=verts, faces=faces, process=False)
    report = validate_mesh_topology(mesh, voxel_size=0.03)
    assert report["counts"]["non_manifold_vertices"] == 1

    settings = default_topology_validation_settings()
    settings["mode"] = "repair"
    settings["merge_coincident_vertices"] = False
    metrics: dict = {}
    repaired = repair_mesh_topology(mesh, settings, voxel_size=0.03, metrics=metrics)
    assert len(repaired.faces) == 2
    assert len(repaired.vertices) == 6
    assert metrics["after"]["counts"]["non_manifold_vertices"] == 0
    assert metrics["repairs_applied"]["pinch_vertices_split"] == 1


def test_pinch_split_preserves_safe_fans_when_another_exposes_a_t_junction():
    vertices = np.array([[1, 0.001, 0], [0, 0, 0], [2, 0, 0], [1, 1, 0], [1, 0, 1]], dtype=float)
    safe = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [-1, 0, 0], [0, -1, 0]])
    faces = np.array([[0, 1, 2], [0, 3, 4], [5, 6, 7], [5, 8, 9]])
    mesh = trimesh.Trimesh(
        vertices=np.vstack([vertices, safe + [10, 0, 0]]), faces=faces, process=False
    )
    metrics: dict = {}
    result = repair_mesh_topology(
        mesh,
        {"mode": "repair", "repair_t_junctions": False, "merge_coincident_vertices": False},
        metrics=metrics,
    )

    assert metrics["before"]["counts"]["non_manifold_vertices"] == 2
    assert metrics["after"]["counts"]["non_manifold_vertices"] == 1
    assert (
        metrics["before"]["counts"]["t_junctions"] == metrics["after"]["counts"]["t_junctions"] == 0
    )
    assert metrics["repairs_applied"]["pinch_vertices_split"] == 1
    assert metrics["rejected_regions"] == [
        {
            "defect": "non_manifold_vertices",
            "reason": "t_junction_proximity_exposed",
            "point": [1.0, 0.001, 0.0],
        }
    ]
    np.testing.assert_array_equal(result.vertices[result.faces], mesh.vertices[mesh.faces])


def test_detect_and_repair_winding_inconsistency():
    verts = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
        ],
        dtype=np.float64,
    )
    # Second face flipped so edge (0, 2) is traversed in same direction.
    faces = np.array([[0, 1, 2], [2, 0, 3]], dtype=np.int64)
    mesh = trimesh.Trimesh(vertices=verts, faces=faces, process=False)
    report = validate_mesh_topology(mesh, voxel_size=0.03)
    assert report["counts"]["winding_inconsistencies"] == 1

    settings = default_topology_validation_settings()
    settings["mode"] = "repair"
    metrics: dict = {}
    repaired = repair_mesh_topology(mesh, settings, voxel_size=0.03, metrics=metrics)
    assert metrics["after"]["counts"]["winding_inconsistencies"] == 0
    assert len(repaired.faces) == 2


def test_winding_retains_conflicted_component_and_repairs_orientable_patch():
    count = 8
    angles = np.linspace(0.0, 2.0 * np.pi, count, endpoint=False)
    strip_vertices = np.array(
        [
            [
                (2.0 + width * np.cos(angle / 2)) * np.cos(angle),
                (2.0 + width * np.cos(angle / 2)) * np.sin(angle),
                width * np.sin(angle / 2),
            ]
            for angle in angles
            for width in (-0.25, 0.25)
        ]
    )
    strip_faces = []
    for i in range(count):
        a, b = 2 * i, 2 * i + 1
        c, d = (b + 1, b + 2) if i < count - 1 else (1, 0)
        strip_faces.extend([[a, c, d], [a, d, b]])
    quad = _open_quad_mesh()
    faces = np.vstack([strip_faces, np.array([[0, 1, 2], [2, 0, 3]]) + len(strip_vertices)])
    mesh = trimesh.Trimesh(
        vertices=np.vstack([strip_vertices, quad.vertices + [10.0, 0.0, 0.0]]),
        faces=faces,
        process=False,
    )
    metrics: dict = {}
    repaired = repair_mesh_topology(mesh, {"mode": "repair"}, metrics=metrics)

    np.testing.assert_array_equal(repaired.faces[: len(strip_faces)], strip_faces)
    assert metrics["repairs_applied"]["faces_reoriented"] == 1
    assert metrics["after"]["counts"]["winding_inconsistencies"] == 1
    assert any(
        item["reason"] == "non_orientable_conflict_preserved"
        for item in metrics["rejected_regions"]
    )


def test_duplicate_vertices_vs_opposite_facing_thin_sheets():
    # Two adjacent triangles sharing duplicate vertices with matching normals.
    verts_dup = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1e-4],  # duplicate of v0
            [1.0, 0.0, 1e-4],  # duplicate of v1
            [0.0, -1.0, 0.0],
        ],
        dtype=np.float64,
    )
    faces_dup = np.array([[0, 1, 2], [4, 3, 5]], dtype=np.int64)
    mesh_dup = trimesh.Trimesh(vertices=verts_dup, faces=faces_dup, process=False)
    report_dup = validate_mesh_topology(mesh_dup, voxel_size=0.03)
    assert report_dup["counts"]["duplicate_vertices"] >= 2

    settings = default_topology_validation_settings()
    settings["mode"] = "repair"
    metrics_dup: dict = {}
    repaired_dup = repair_mesh_topology(mesh_dup, settings, voxel_size=0.03, metrics=metrics_dup)
    assert metrics_dup["repairs_applied"]["duplicate_vertices_merged"] >= 1
    assert len(repaired_dup.vertices) < len(mesh_dup.vertices)

    # Opposite-facing coincident thin sheets must be detected as thin sheets and NOT merged.
    verts_thin = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1e-4],
            [1.0, 0.0, 1e-4],
            [0.0, 1.0, 1e-4],
        ],
        dtype=np.float64,
    )
    faces_thin = np.array([[0, 1, 2], [3, 5, 4]], dtype=np.int64)  # opposite winding
    mesh_thin = trimesh.Trimesh(vertices=verts_thin, faces=faces_thin, process=False)
    report_thin = validate_mesh_topology(mesh_thin, voxel_size=0.03)
    assert report_thin["counts"]["coincident_thin_sheet_pairs"] >= 3
    assert report_thin["counts"]["duplicate_vertices"] == 0
    metrics_thin: dict = {}
    repaired_thin = repair_mesh_topology(mesh_thin, settings, voxel_size=0.03, metrics=metrics_thin)
    assert len(repaired_thin.vertices) == 6
    assert metrics_thin["repairs_applied"]["duplicate_vertices_merged"] == 0


def test_detect_and_repair_t_junction():
    verts = np.array(
        [
            [0.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [1.0, 0.0, 0.0],  # T-vertex at midpoint of edge (0, 1)
            [1.0, -1.0, 0.0],
        ],
        dtype=np.float64,
    )
    faces = np.array(
        [
            [0, 1, 2],
            [0, 4, 3],
            [3, 4, 1],
        ],
        dtype=np.int64,
    )
    mesh = trimesh.Trimesh(vertices=verts, faces=faces, process=False)
    report = validate_mesh_topology(mesh, voxel_size=0.03)
    assert report["counts"]["t_junctions"] == 1

    settings = default_topology_validation_settings()
    settings["mode"] = "repair"
    settings["max_t_junction_face_growth_ratio"] = 1.0
    metrics: dict = {}
    repaired = repair_mesh_topology(mesh, settings, voxel_size=0.03, metrics=metrics)
    assert metrics["repairs_applied"]["t_junctions_split"] == 1
    assert len(repaired.faces) == 4
    assert metrics["after"]["counts"]["t_junctions"] == 0


def test_detect_self_intersection_and_chunk_parity():
    verts = np.array(
        [
            # Crossing pair A
            [0.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [1.0, 2.0, 0.0],
            [1.0, 0.5, -1.0],
            [1.0, 0.5, 1.0],
            [1.0, 1.5, 0.0],
            # Separated clean triangle
            [10.0, 0.0, 0.0],
            [11.0, 0.0, 0.0],
            [10.0, 1.0, 0.0],
            # Second crossing pair B far away
            [5.0, 0.0, 0.0],
            [7.0, 0.0, 0.0],
            [6.0, 2.0, 0.0],
            [6.0, 0.5, -1.0],
            [6.0, 0.5, 1.0],
            [6.0, 1.5, 0.0],
        ],
        dtype=np.float64,
    )
    faces = np.array(
        [
            [0, 1, 2],
            [3, 4, 5],
            [6, 7, 8],
            [9, 10, 11],
            [12, 13, 14],
        ],
        dtype=np.int64,
    )
    mesh = trimesh.Trimesh(vertices=verts, faces=faces, process=False)

    small_chunk = default_topology_validation_settings()
    small_chunk["chunk_face_budget"] = 1
    large_chunk = default_topology_validation_settings()
    large_chunk["chunk_face_budget"] = 100_000

    r_small = validate_mesh_topology(mesh, voxel_size=0.03, settings=small_chunk)
    r_large = validate_mesh_topology(mesh, voxel_size=0.03, settings=large_chunk)
    assert r_small["counts"]["self_intersections"] == 2
    assert r_small["counts"] == r_large["counts"]
    assert r_small["locations"]["self_intersections"] == r_large["locations"]["self_intersections"]

    # Ambiguous equal-area self-intersection must be retained and explicitly rejected.
    repair_cfg = default_topology_validation_settings()
    repair_cfg["mode"] = "repair"
    metrics: dict = {}
    repaired = repair_mesh_topology(mesh, repair_cfg, voxel_size=0.03, metrics=metrics)
    assert len(repaired.faces) == len(mesh.faces)
    assert any(
        r["reason"] == "unsafe_self_intersection_retained" for r in metrics["rejected_regions"]
    )


def test_small_loop_and_small_component_candidates():
    # Large sheet with small triangular hole + tiny detached obstacle triangle.
    verts = np.array(
        [
            [0.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [2.0, 2.0, 0.0],
            [0.0, 2.0, 0.0],
            # Small hole boundary inside sheet
            [1.0, 1.0, 0.0],
            [1.04, 1.0, 0.0],
            [1.02, 1.04, 0.0],
            # Small detached component
            [5.0, 0.0, 0.0],
            [5.1, 0.0, 0.0],
            [5.0, 0.1, 0.0],
        ],
        dtype=np.float64,
    )
    faces = np.array(
        [
            [0, 1, 5],
            [0, 5, 4],
            [1, 2, 5],
            [2, 6, 5],
            [2, 3, 6],
            [3, 4, 6],
            [3, 0, 4],
            [7, 8, 9],
        ],
        dtype=np.int64,
    )
    mesh = trimesh.Trimesh(vertices=verts, faces=faces, process=False)
    report = validate_mesh_topology(mesh, voxel_size=0.03)
    assert report["counts"]["small_boundary_loop_candidates"] == 1
    assert report["counts"]["small_component_candidates"] == 1
    assert report["counts"]["connected_components"] == 2
    assert (
        report["candidates"]["small_boundary_loops"][0]["classification"] == "small_loop_candidate"
    )
    assert (
        report["candidates"]["small_components"][0]["classification"] == "small_component_candidate"
    )


def test_validate_local_edit_rejects_new_defects_and_surface_loss():
    clean = _open_quad_mesh()
    # Adding a 3rd face on edge (0, 2) introduces a non-manifold edge.
    extra_v = np.vstack((clean.vertices, [[0.5, 0.5, 0.5]]))
    extra_f = np.vstack((clean.faces, [[0, 2, 4]]))
    bad = trimesh.Trimesh(vertices=extra_v, faces=extra_f, process=False)
    verdict = validate_local_edit(clean, bad, voxel_size=0.03)
    assert verdict["accepted"] is False
    assert any(r.startswith("non_manifold_edges_increased") for r in verdict["reasons"])

    shifted = clean.copy()
    shifted.vertices = shifted.vertices + np.array([0.0, 0.0, 1.0])
    verdict_err = validate_local_edit(clean, shifted, voxel_size=0.03, max_surface_error=0.05)
    assert verdict_err["accepted"] is False
    assert any(r.startswith("surface_error_exceeded") for r in verdict_err["reasons"])


def test_pipeline_off_mode_and_checkpoint_parity(tmp_path):
    mesh = _open_quad_mesh()
    off_cfg = _base_config()
    assert off_cfg["pipelines"]["mesh_postprocess"]["topology_validation"]["enabled"] is False
    off_result = apply_pipeline(mesh.copy(), off_cfg)
    np.testing.assert_array_equal(off_result.vertices, mesh.vertices)
    np.testing.assert_array_equal(off_result.faces, mesh.faces)

    # Validate mode checkpoint parity.
    val_cfg = _base_config()
    val_cfg["pipelines"]["mesh_postprocess"]["topology_validation"]["enabled"] = True
    val_cfg["pipelines"]["mesh_postprocess"]["topology_validation"]["mode"] = "validate"
    ckpt = tmp_path / "ckpt_val"
    m1: dict = {}
    t1: dict = {}
    out1 = apply_pipeline(
        mesh.copy(),
        val_cfg,
        checkpoint_dir=ckpt,
        checkpoint_base_key="k1",
        stage_metrics=m1,
        stage_topology=t1,
    )
    reused: list[str] = []
    m2: dict = {}
    t2: dict = {}
    out2 = apply_pipeline(
        mesh.copy(),
        val_cfg,
        checkpoint_dir=ckpt,
        checkpoint_base_key="k1",
        reused_stages=reused,
        stage_metrics=m2,
        stage_topology=t2,
    )
    assert reused == ["topology_validation"]
    np.testing.assert_array_equal(out1.vertices, out2.vertices)
    np.testing.assert_array_equal(out1.faces, out2.faces)
    assert m1 == m2
    assert t1 == t2

    # Repair mode checkpoint parity.
    dirty_v = np.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [2.0, 2.0, 2.0]], dtype=np.float64
    )
    dirty_f = np.array([[0, 1, 2], [0, 1, 2]], dtype=np.int64)
    dirty = trimesh.Trimesh(vertices=dirty_v, faces=dirty_f, process=False)
    rep_cfg = _base_config()
    rep_cfg["pipelines"]["mesh_postprocess"]["topology_validation"]["enabled"] = True
    rep_cfg["pipelines"]["mesh_postprocess"]["topology_validation"]["mode"] = "repair"
    ckpt_rep = tmp_path / "ckpt_rep"
    mr1: dict = {}
    r1 = apply_pipeline(
        dirty.copy(),
        rep_cfg,
        checkpoint_dir=ckpt_rep,
        checkpoint_base_key="k2",
        stage_metrics=mr1,
    )
    reused_rep: list[str] = []
    mr2: dict = {}
    r2 = apply_pipeline(
        dirty.copy(),
        rep_cfg,
        checkpoint_dir=ckpt_rep,
        checkpoint_base_key="k2",
        reused_stages=reused_rep,
        stage_metrics=mr2,
    )
    assert reused_rep == ["topology_validation"]
    np.testing.assert_array_equal(r1.vertices, r2.vertices)
    np.testing.assert_array_equal(r1.faces, r2.faces)
    assert mr1 == mr2
    assert len(r1.faces) == 1


def test_repair_ignores_the_pre_localized_checkpoint(tmp_path, monkeypatch):
    mesh = _open_quad_mesh()
    config = _base_config()
    settings = config["pipelines"]["mesh_postprocess"]["topology_validation"]
    settings.update(enabled=True, mode="repair")
    stage_key = meshops._postprocess_stage_key

    def old_stage_key(previous_key, name, key_settings, *args, **kwargs):
        return stage_key(
            previous_key,
            name,
            {key: value for key, value in key_settings.items() if key != "_repair_version"},
            *args,
            **kwargs,
        )

    with monkeypatch.context() as old_version:
        old_version.setattr(meshops, "_postprocess_stage_key", old_stage_key)
        apply_pipeline(mesh, config, checkpoint_dir=tmp_path, checkpoint_base_key="test")

    reused: list[str] = []
    apply_pipeline(
        mesh, config, checkpoint_dir=tmp_path, checkpoint_base_key="test", reused_stages=reused
    )
    assert reused == []


def test_validate_mode_ignores_pre_versioned_checkpoint(tmp_path, monkeypatch):
    mesh = _open_quad_mesh()
    config = _base_config()
    settings = config["pipelines"]["mesh_postprocess"]["topology_validation"]
    settings.update(enabled=True, mode="validate")
    stage_key = meshops._postprocess_stage_key

    def old_stage_key(previous_key, name, key_settings, *args, **kwargs):
        return stage_key(
            previous_key,
            name,
            {
                key: value
                for key, value in key_settings.items()
                if key != "_topology_validation_version"
            },
            *args,
            **kwargs,
        )

    with monkeypatch.context() as old_version:
        old_version.setattr(meshops, "_postprocess_stage_key", old_stage_key)
        apply_pipeline(mesh, config, checkpoint_dir=tmp_path, checkpoint_base_key="test-val")

    reused: list[str] = []
    apply_pipeline(
        mesh, config, checkpoint_dir=tmp_path, checkpoint_base_key="test-val", reused_stages=reused
    )
    assert reused == []


def test_cli_validate_topology_and_usd_readback(tmp_path):
    mesh = _open_quad_mesh()
    cfg = _base_config()
    input_usd = tmp_path / "input.usdc"
    save_mesh_atomic(mesh, input_usd, cfg, overwrite=True)

    readback = validate_usd_readback(input_usd, mesh, voxel_size=0.03)
    assert readback["passed"] is True
    assert readback["topology_preserved"] is True
    assert readback["topology_regressions"] == {}
    assert readback["vertex_count_match"] is True
    assert readback["face_count_match"] is True

    report_path = tmp_path / "report.json"
    out_usd = tmp_path / "repaired.usdc"
    cfg_path = PROJECT_ROOT / "pipeline_config.outdoor.sample.yaml"
    code = main(
        [
            "validate-topology",
            str(input_usd),
            "--config",
            str(cfg_path),
            "--mode",
            "repair",
            "--output",
            str(out_usd),
            "--report",
            str(report_path),
            "--overwrite",
        ]
    )
    assert code == 0
    assert out_usd.exists()
    data = json.loads(report_path.read_text(encoding="utf-8"))
    assert data["mode"] == "repair"
    assert data["after"]["is_valid_open_manifold"] is True


def test_validate_usd_readback_fails_on_topology_regression(tmp_path):
    # Vertex 1 collapses onto vertex 0 under float32 quantization shifted by x=1000.
    mesh = trimesh.Trimesh(
        vertices=np.array(
            [
                [0.0, 0.0, 0.0],
                [1e-5, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [1000.0, 1.0, 0.0],
            ],
            dtype=np.float64,
        ),
        faces=np.array([[0, 1, 2], [1, 3, 2]], dtype=np.int64),
        process=False,
    )
    out_usd = tmp_path / "regress.usdc"
    save_mesh_atomic(mesh, out_usd, _base_config(), overwrite=True)

    readback = validate_usd_readback(out_usd, mesh, voxel_size=0.03)
    assert readback["topology_preserved"] is False
    assert readback["passed"] is False
    assert readback["topology_regressions"]["degenerate_faces"] == {"before": 0, "after": 1}


def test_repair_multiple_t_junctions_on_same_host_edge():
    from gs_tiled_depth.mesh_repair import repair_mesh_topology

    # One long host edge (0 -> 1) along y=0 with two T-junction vertices (3, 4) sitting on it.
    vertices = np.array(
        [
            [0.0, 0.0, 0.0],  # 0
            [3.0, 0.0, 0.0],  # 1
            [1.5, 2.0, 0.0],  # 2 (host triangle [0, 1, 2])
            [1.0, 0.0, 0.0],  # 3 (T-junction on edge 0-1)
            [2.0, 0.0, 0.0],  # 4 (second T-junction on edge 0-1)
            [1.5, -1.0, 0.0],  # 5
        ],
        dtype=np.float64,
    )
    faces = np.array(
        [
            [0, 1, 2],
            [0, 5, 3],
            [3, 5, 4],
            [4, 5, 1],
        ],
        dtype=np.int64,
    )
    mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
    metrics: dict = {}
    repaired = repair_mesh_topology(
        mesh,
        {"enabled": True, "mode": "repair", "max_t_junction_face_growth_ratio": 1.0},
        voxel_size=0.03,
        metrics=metrics,
    )
    after = validate_mesh_topology(repaired, voxel_size=0.03)
    assert after["counts"]["t_junctions"] == 0
    assert len(repaired.faces) == 6


def test_usd_empty_export_and_left_handed_readback(tmp_path):
    from pxr import Gf, Usd, UsdGeom

    empty_mesh = trimesh.Trimesh(
        vertices=np.empty((0, 3), dtype=np.float64),
        faces=np.empty((0, 3), dtype=np.int64),
        process=False,
    )
    empty_usd = tmp_path / "empty.usdc"
    save_mesh_atomic(empty_mesh, empty_usd, _base_config(), overwrite=True)
    assert empty_usd.is_file()

    lh_usd = tmp_path / "left_handed.usdc"
    stage = Usd.Stage.CreateNew(str(lh_usd))
    UsdGeom.SetStageUpAxis(stage, "Z")
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    m = UsdGeom.Mesh.Define(stage, "/Tri")
    m.CreatePointsAttr([Gf.Vec3f(0, 0, 0), Gf.Vec3f(1, 0, 0), Gf.Vec3f(0, 1, 0)])
    m.CreateFaceVertexCountsAttr([3])
    m.CreateFaceVertexIndicesAttr([0, 1, 2])
    m.CreateOrientationAttr(UsdGeom.Tokens.leftHanded)
    stage.GetRootLayer().Save()

    from gs_tiled_depth.meshio import load_mesh

    loaded = load_mesh(lh_usd)
    # Reversing [0, 1, 2] -> [2, 1, 0] flips the normal from +Z to -Z.
    np.testing.assert_array_equal(loaded.faces, [[2, 1, 0]])


def test_self_intersections_detects_folded_edge_and_shared_vertex_pierce():
    # Folded 180-degree pair sharing edge (0, 1) in z=0 plane with opposite vertices on same side.
    folded = trimesh.Trimesh(
        vertices=np.array(
            [
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.5, 1.0, 0.0],
                [0.4, 0.8, 0.0],
            ],
            dtype=np.float64,
        ),
        faces=np.array([[0, 1, 2], [0, 3, 1]], dtype=np.int64),
        process=False,
    )
    rep_folded = validate_mesh_topology(folded, voxel_size=0.03)
    assert rep_folded["counts"]["self_intersections"] == 1

    # Single shared vertex 0; opposite edge (3, 4) of triangle 1 pierces interior of triangle 0.
    piercing = trimesh.Trimesh(
        vertices=np.array(
            [
                [0.0, 0.0, 0.0],  # shared vertex 0
                [2.0, -1.0, 0.0],  # 1
                [2.0, 1.0, 0.0],  # 2
                [1.0, 0.0, -1.0],  # 3
                [1.0, 0.0, 1.0],  # 4
            ],
            dtype=np.float64,
        ),
        faces=np.array([[0, 1, 2], [0, 3, 4]], dtype=np.int64),
        process=False,
    )
    rep_pierce = validate_mesh_topology(piercing, voxel_size=0.03)
    assert rep_pierce["counts"]["self_intersections"] == 1

    # Clean open quad must remain 0 self-intersections.
    rep_quad = validate_mesh_topology(_open_quad_mesh(), voxel_size=0.03)
    assert rep_quad["counts"]["self_intersections"] == 0


def test_non_manifold_vertex_fans_fast_path_parity():
    from gs_tiled_depth.mesh_validation import _non_manifold_vertex_fans

    # Clean manifold quad: no pinch or branching vertices.
    quad = _open_quad_mesh()
    pinch_q, fans_q = _non_manifold_vertex_fans(
        quad.faces, np.ones(len(quad.faces), dtype=bool), [], len(quad.vertices)
    )
    assert pinch_q == []
    assert fans_q == {}

    # Pinch vertex (vertex 0 shared by two edge-disjoint triangles).
    verts_p = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [-1.0, 0.0, 0.0],
            [0.0, -1.0, 0.0],
        ],
        dtype=np.float64,
    )
    faces_p = np.array([[0, 1, 2], [0, 3, 4]], dtype=np.int64)
    pinch_p, fans_p = _non_manifold_vertex_fans(
        faces_p, np.ones(len(faces_p), dtype=bool), [], len(verts_p)
    )
    assert pinch_p == [0]
    assert len(fans_p[0]) == 2
    assert sorted(sorted(f) for f in fans_p[0]) == [[0], [1]]

    # Branching spoke (edge 0-1 shared by 3 faces): vertices 0 and 1 flagged.
    verts_b = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.5, 1.0, 0.0],
            [0.5, -1.0, 0.0],
            [0.5, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    faces_b = np.array([[0, 1, 2], [0, 1, 3], [0, 1, 4]], dtype=np.int64)
    pinch_b, fans_b = _non_manifold_vertex_fans(
        faces_b, np.ones(len(faces_b), dtype=bool), [(0, 1, [0, 1, 2])], len(verts_b)
    )
    assert pinch_b == [0, 1]
    assert sorted(fans_b[0][0]) == [0, 1, 2]
    assert sorted(fans_b[1][0]) == [0, 1, 2]


def test_detect_self_intersections_oversized_sweep_and_prune():
    from gs_tiled_depth.mesh_validation import _detect_self_intersections_chunked

    # Build 12 small (normal) triangles so p90 is ~0.05 (cell_size ~0.075, large_threshold ~0.15).
    verts: list[list[float]] = []
    faces: list[list[int]] = []

    def add_tri(p0, p1, p2) -> int:
        base = len(verts)
        verts.extend([p0, p1, p2])
        faces.append([base, base + 1, base + 2])
        return len(faces) - 1

    # 10 separated normal triangles along x.
    for i in range(10):
        x0 = 10.0 + i * 2.0
        add_tri([x0, 0.0, 0.0], [x0 + 0.04, 0.0, 0.0], [x0, 0.04, 0.0])

    # Small normal triangle at origin that will be crossed by large_0.
    normal_hit = add_tri([0.0, -0.02, -0.02], [0.0, 0.02, -0.02], [0.0, 0.0, 0.02])
    # Separated normal triangle near x=5.
    add_tri([5.0, 0.0, 0.0], [5.04, 0.0, 0.0], [5.0, 0.04, 0.0])

    # Two oversized triangles intersecting each other, and large_0 intersecting normal_hit.
    large_0 = add_tri([-2.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 2.0, 0.0])
    large_1 = add_tri([0.5, -1.0, -1.0], [0.5, -1.0, 1.0], [0.5, 1.5, 0.0])
    # Non-intersecting oversized triangle far away.
    add_tri([50.0, 0.0, 0.0], [54.0, 0.0, 0.0], [50.0, 4.0, 0.0])

    v_arr = np.asarray(verts, dtype=np.float64)
    f_arr = np.asarray(faces, dtype=np.int64)
    valid = np.ones(len(f_arr), dtype=bool)
    pairs = _detect_self_intersections_chunked(
        v_arr, f_arr, valid, voxel_size=0.03, chunk_face_budget=4
    )
    assert pairs == sorted([(normal_hit, large_0), (large_0, large_1)])


def test_validate_usd_readback_centered_tolerance_and_metadata(tmp_path):
    from pxr import Gf, Usd, UsdGeom

    cfg = _base_config()
    cfg["scene"]["up_axis"] = "Z"
    cfg["scene"]["meters_per_unit"] = 1.0

    # Valid large-origin round trip passes.
    origin = np.array([1_000_000.0, 0.0, 0.0], dtype=np.float64)
    base_tri = trimesh.Trimesh(
        vertices=np.array(
            [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            dtype=np.float64,
        )
        + origin,
        faces=np.array([[0, 1, 2]], dtype=np.int64),
        process=False,
    )
    large_usd = tmp_path / "large.usdc"
    save_mesh_atomic(base_tri, large_usd, cfg, overwrite=True)
    ok_res = validate_usd_readback(
        large_usd,
        base_tri,
        voxel_size=0.03,
        expected_up_axis="Z",
        expected_meters_per_unit=1.0,
    )
    assert ok_res["passed"] is True
    assert ok_res["failed_checks"] == []
    assert ok_res["metadata_match"] is True
    assert ok_res["coordinate_tolerance"] < 1e-4

    # +1 root X shift fails at BOTH small origin and large origin (1,000,000).
    for label, shift_origin in (("small", np.zeros(3)), ("large", origin)):
        tri = trimesh.Trimesh(
            vertices=np.array(
                [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
                dtype=np.float64,
            )
            + shift_origin,
            faces=np.array([[0, 1, 2]], dtype=np.int64),
            process=False,
        )
        shifted_usd = tmp_path / f"shifted_{label}.usdc"
        save_mesh_atomic(tri, shifted_usd, cfg, overwrite=True)
        stage = Usd.Stage.Open(str(shifted_usd))
        root = UsdGeom.Xform(stage.GetPrimAtPath("/MeshAsset"))
        for op in root.GetOrderedXformOps():
            if op.GetOpType() == UsdGeom.XformOp.TypeTranslate:
                val = op.Get()
                op.Set(Gf.Vec3d(val[0] + 1.0, val[1], val[2]))
        stage.GetRootLayer().Save()

        res = validate_usd_readback(
            shifted_usd,
            tri,
            voxel_size=0.03,
            expected_up_axis="Z",
            expected_meters_per_unit=1.0,
        )
        assert res["passed"] is False
        assert "coordinate_error_exceeded" in res["failed_checks"]

    # Metadata mismatch checks (upAxis and metersPerUnit).
    mismatch_res = validate_usd_readback(
        large_usd,
        base_tri,
        voxel_size=0.03,
        expected_up_axis="Y",
        expected_meters_per_unit=0.01,
    )
    assert mismatch_res["passed"] is False
    assert mismatch_res["metadata_match"] is False
    assert "up_axis_mismatch" in mismatch_res["failed_checks"]
    assert "meters_per_unit_mismatch" in mismatch_res["failed_checks"]

    # Missing metadata check.
    bare_usd = tmp_path / "bare.usdc"
    stage = Usd.Stage.CreateNew(str(bare_usd))
    m = UsdGeom.Mesh.Define(stage, "/Tri")
    m.CreatePointsAttr([Gf.Vec3f(0, 0, 0), Gf.Vec3f(1, 0, 0), Gf.Vec3f(0, 1, 0)])
    m.CreateFaceVertexCountsAttr([3])
    m.CreateFaceVertexIndicesAttr([0, 1, 2])
    stage.GetRootLayer().Save()
    bare_tri = trimesh.Trimesh(
        vertices=np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=np.float64),
        faces=np.array([[0, 1, 2]], dtype=np.int64),
        process=False,
    )
    missing_res = validate_usd_readback(
        bare_usd,
        bare_tri,
        voxel_size=0.03,
        expected_up_axis="Z",
        expected_meters_per_unit=1.0,
    )
    assert missing_res["passed"] is False
    assert "missing_up_axis" in missing_res["failed_checks"]
    assert "missing_meters_per_unit" in missing_res["failed_checks"]


def test_usd_polygon_and_left_handed_import_preserved(tmp_path):
    from pxr import Gf, Usd, UsdGeom

    from gs_tiled_depth.meshio import load_mesh

    poly_usd = tmp_path / "poly.usdc"
    stage = Usd.Stage.CreateNew(str(poly_usd))
    UsdGeom.SetStageUpAxis(stage, "Z")
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    m = UsdGeom.Mesh.Define(stage, "/Quad")
    m.CreatePointsAttr([Gf.Vec3f(0, 0, 0), Gf.Vec3f(1, 0, 0), Gf.Vec3f(1, 1, 0), Gf.Vec3f(0, 1, 0)])
    m.CreateFaceVertexCountsAttr([4])
    m.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
    m.CreateOrientationAttr(UsdGeom.Tokens.leftHanded)
    stage.GetRootLayer().Save()

    loaded = load_mesh(poly_usd)
    np.testing.assert_array_equal(loaded.faces, [[2, 1, 0], [3, 2, 0]])


def test_coplanar_single_shared_vertex_overlap_and_point_contact():
    # Two XY triangles sharing only vertex O=(0,0,0) with positive-area coplanar overlap.
    overlap = trimesh.Trimesh(
        vertices=np.array(
            [
                [0.0, 0.0, 0.0],
                [2.0, 0.0, 0.0],
                [0.0, 2.0, 0.0],
                [1.5, 0.5, 0.0],
                [0.5, 1.5, 0.0],
            ],
            dtype=np.float64,
        ),
        faces=np.array([[0, 1, 2], [0, 3, 4]], dtype=np.int64),
        process=False,
    )
    assert validate_mesh_topology(overlap, voxel_size=0.03)["counts"]["self_intersections"] == 1

    # Point-only contact at O=(0,0,0) in opposite quadrants must remain clean.
    contact = trimesh.Trimesh(
        vertices=np.array(
            [
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [-1.0, 0.0, 0.0],
                [0.0, -1.0, 0.0],
            ],
            dtype=np.float64,
        ),
        faces=np.array([[0, 1, 2], [0, 3, 4]], dtype=np.int64),
        process=False,
    )
    assert validate_mesh_topology(contact, voxel_size=0.03)["counts"]["self_intersections"] == 0

    # Two coplanar wedges touching along a shared ray on opposite sides must remain clean.
    adjacent_ray = trimesh.Trimesh(
        vertices=np.array(
            [
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 2.0, 0.0],
                [-1.0, 0.0, 0.0],
            ],
            dtype=np.float64,
        ),
        faces=np.array([[0, 1, 2], [0, 3, 4]], dtype=np.int64),
        process=False,
    )
    assert (
        validate_mesh_topology(adjacent_ray, voxel_size=0.03)["counts"]["self_intersections"] == 0
    )


def test_t_junction_distance_endpoint_exclusion():
    # Edge (0,1) has length 10.0; vertex 3 sits at x=0.05 (t=0.005 < 0.02, but > tol=0.003).
    mesh = trimesh.Trimesh(
        vertices=np.array(
            [
                [0.0, 0.0, 0.0],
                [10.0, 0.0, 0.0],
                [5.0, 2.0, 0.0],
                [0.05, 0.0, 0.0],
                [0.05, -0.5, 0.0],
                [0.2, -0.5, 0.0],
            ],
            dtype=np.float64,
        ),
        faces=np.array([[0, 1, 2], [3, 4, 5]], dtype=np.int64),
        process=False,
    )
    report = validate_mesh_topology(mesh, voxel_size=0.03)
    assert report["counts"]["t_junctions"] == 1


def test_repair_keeps_isolated_component_and_floors_growth_budget():
    from gs_tiled_depth.mesh_repair import repair_mesh_topology

    # Large host triangle crossed by a tiny isolated single-face component (3 boundary edges).
    isolated = trimesh.Trimesh(
        vertices=np.array(
            [
                [-1.0, -1.0, 0.0],
                [1.0, -1.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, -0.02, -0.05],
                [0.02, -0.02, -0.05],
                [0.0, 0.02, 0.05],
            ],
            dtype=np.float64,
        ),
        faces=np.array([[0, 1, 2], [3, 4, 5]], dtype=np.int64),
        process=False,
    )
    metrics_iso: dict = {}
    repaired_iso = repair_mesh_topology(
        isolated, {"enabled": True, "mode": "repair"}, voxel_size=0.03, metrics=metrics_iso
    )
    assert len(repaired_iso.faces) == 2
    assert metrics_iso["after"]["counts"]["connected_components"] == 2
    assert metrics_iso["repairs_applied"]["self_intersection_slivers_removed"] == 0

    # 3-face mesh with 1 T-junction: default 0.05 ratio => floor(3 * 0.05) = 0 rejects split;
    # ratio 1.0 allows it.
    tj_mesh = trimesh.Trimesh(
        vertices=np.array(
            [
                [0.0, 0.0, 0.0],
                [2.0, 0.0, 0.0],
                [1.0, 1.0, 0.0],
                [1.0, 0.0, 0.0],
                [1.0, -1.0, 0.0],
            ],
            dtype=np.float64,
        ),
        faces=np.array([[0, 1, 2], [0, 4, 3], [3, 4, 1]], dtype=np.int64),
        process=False,
    )
    m_default: dict = {}
    out_default = repair_mesh_topology(
        tj_mesh,
        {"enabled": True, "mode": "repair", "max_t_junction_face_growth_ratio": 0.05},
        voxel_size=0.03,
        metrics=m_default,
    )
    assert len(out_default.faces) == 3
    assert m_default["repairs_applied"]["t_junctions_split"] == 0
    assert any(r["reason"] == "face_growth_budget_exhausted" for r in m_default["rejected_regions"])

    m_full: dict = {}
    out_full = repair_mesh_topology(
        tj_mesh,
        {"enabled": True, "mode": "repair", "max_t_junction_face_growth_ratio": 1.0},
        voxel_size=0.03,
        metrics=m_full,
    )
    assert len(out_full.faces) == 4
    assert m_full["repairs_applied"]["t_junctions_split"] == 1

    # Validate mode preserves input geometry untouched.
    out_val = repair_mesh_topology(tj_mesh, {"enabled": True, "mode": "validate"}, voxel_size=0.03)
    np.testing.assert_array_equal(out_val.vertices, tj_mesh.vertices)
    np.testing.assert_array_equal(out_val.faces, tj_mesh.faces)


def test_self_intersection_single_cell_owner_and_chunk_worker_invariance():
    from gs_tiled_depth.mesh_validation.intersections import (
        _detect_self_intersections_chunked,
        _detect_self_intersections_summary,
    )

    # Two crossing triangles spanning all 8 cells around (cell_size, cell_size, cell_size).
    # Add 10 distant tiny faces so p90 keeps cell_size = 0.06 (voxel_size * 2).
    verts: list[list[float]] = [
        [0.01, 0.01, 0.01],
        [0.11, 0.11, 0.01],
        [0.01, 0.11, 0.11],
        [0.11, 0.01, 0.11],
        [0.01, 0.11, 0.01],
        [0.11, 0.01, 0.01],
    ]
    faces: list[list[int]] = [[0, 1, 2], [3, 4, 5]]
    for i in range(10):
        base = len(verts)
        x = 1.0 + i * 0.5
        verts.extend([[x, 0.0, 0.0], [x + 0.01, 0.0, 0.0], [x, 0.01, 0.0]])
        faces.append([base, base + 1, base + 2])
    v_arr = np.asarray(verts, dtype=np.float64)
    f_arr = np.asarray(faces, dtype=np.int64)
    valid = np.ones(len(f_arr), dtype=bool)
    stats: dict = {}
    pairs = _detect_self_intersections_chunked(
        v_arr, f_arr, valid, voxel_size=0.03, chunk_face_budget=2, workers_override=1, stats=stats
    )
    assert pairs == [(0, 1)]
    assert stats["tested_pairs"] == 1

    # Invariance across chunk sizes and worker counts on a dense crossing cluster.
    rng = np.random.default_rng(7)
    dense_v = []
    dense_f = []
    for _ in range(90):
        center = rng.uniform(-0.01, 0.01, size=3)
        offsets = rng.uniform(-0.03, 0.03, size=(3, 3))
        base = len(dense_v)
        dense_v.extend((center + offsets).tolist())
        dense_f.append([base, base + 1, base + 2])
    dv = np.asarray(dense_v, dtype=np.float64)
    df = np.asarray(dense_f, dtype=np.int64)
    dvalid = np.ones(len(df), dtype=bool)

    ref_pairs = _detect_self_intersections_chunked(
        dv, df, dvalid, voxel_size=0.03, chunk_face_budget=250_000, workers_override=1
    )
    assert len(ref_pairs) > 20
    for budget in (4, 16, 250_000):
        for workers in (1, 4):
            got_pairs = _detect_self_intersections_chunked(
                dv, df, dvalid, voxel_size=0.03, chunk_face_budget=budget, workers_override=workers
            )
            assert got_pairs == ref_pairs
            total, sample = _detect_self_intersections_summary(
                dv,
                df,
                dvalid,
                voxel_size=0.03,
                chunk_face_budget=budget,
                max_sample_pairs=10,
                workers_override=workers,
            )
            assert total == len(ref_pairs)
            assert sample == ref_pairs[:10]


def test_hash_fallback_cell_ownership_handles_collisions():
    from gs_tiled_depth.mesh_validation.intersections import (
        _cell_key,
        _scan_sorted_cell_pairs,
    )

    verts = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.2, 0.2, -0.5],
            [0.2, 0.2, 0.5],
            [0.8, 0.2, 0.0],
        ],
        dtype=np.float64,
    )
    faces = np.array([[0, 1, 2], [3, 4, 5]], dtype=np.int64)
    valid_ids = np.array([0, 1], dtype=np.int64)
    bmin = np.array([[0.0, 0.0, 0.0], [0.2, 0.2, -0.5]], dtype=np.float64)
    bmax = np.array([[1.0, 1.0, 0.0], [0.8, 0.2, 0.5]], dtype=np.float64)
    normal_local = np.array([0, 1], dtype=np.int64)
    lo_cells = np.array([[0, 0, 0], [0, 0, 0]], dtype=np.int64)
    hi_cells = np.array([[1, 1, 0], [1, 1, 1]], dtype=np.int64)
    owner_key = _cell_key(0, 0, 0, False)
    other_key = _cell_key(1, 0, 0, False)

    # Same pair appearing in both owner cell and a non-owner cell must test once.
    cell_keys = np.array([owner_key, owner_key, other_key, other_key], dtype=np.uint64)
    normal_pos = np.array([0, 1, 0, 1], dtype=np.int32)
    count, tested, pa, pb = _scan_sorted_cell_pairs(
        cell_keys,
        normal_pos,
        normal_local,
        lo_cells,
        hi_cells,
        False,
        valid_ids,
        faces,
        verts,
        bmin,
        bmax,
        0,
        4,
        True,
        0,
    )
    assert count == 1
    assert tested == 1
    assert list(zip(pa.tolist(), pb.tolist(), strict=True)) == [(0, 1)]
