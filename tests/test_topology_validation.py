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


def test_cli_validate_topology_and_usd_readback(tmp_path):
    mesh = _open_quad_mesh()
    cfg = _base_config()
    input_usd = tmp_path / "input.usdc"
    save_mesh_atomic(mesh, input_usd, cfg, overwrite=True)

    readback = validate_usd_readback(input_usd, mesh, voxel_size=0.03)
    assert readback["passed"] is True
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
