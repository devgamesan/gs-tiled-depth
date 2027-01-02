"""Unit tests for opt-in local shrinkwrap and sparse volumetric watertight reconstruction."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import trimesh
import yaml

from gs_tiled_depth.cli import main as cli_main
from gs_tiled_depth.config import load_config
from gs_tiled_depth.local_shrinkwrap import (
    default_local_shrinkwrap_settings,
    propose_shrinkwrap_candidates,
    shrinkwrap_mesh,
)
from gs_tiled_depth.meshops import _postprocess_stage_key, apply_pipeline

REPO_ROOT = Path(__file__).resolve().parents[1]
SAMPLE_CONFIG = REPO_ROOT / "pipeline_config.indoor.sample.yaml"


def _subdivided_box(extents: tuple[float, float, float], subdivisions: int = 3) -> trimesh.Trimesh:
    mesh = trimesh.creation.box(extents=extents)
    for _ in range(subdivisions):
        mesh = mesh.subdivide()
    return trimesh.Trimesh(vertices=mesh.vertices, faces=mesh.faces, process=False)


def _make_hole_box(hole_radius: float = 0.09) -> trimesh.Trimesh:
    box = _subdivided_box((0.8, 0.8, 0.8), subdivisions=3)
    centers = box.triangles_center
    remove = (centers[:, 2] > 0.39) & (np.linalg.norm(centers[:, :2], axis=1) < hole_radius)
    kept_faces = box.faces[~remove]
    used = np.zeros(len(box.vertices), dtype=bool)
    used[kept_faces.ravel()] = True
    remap = np.cumsum(used, dtype=np.int64) - 1
    return trimesh.Trimesh(vertices=box.vertices[used], faces=remap[kept_faces], process=False)


def _make_open_sheet() -> trimesh.Trimesh:
    xs = np.linspace(-0.3, 0.3, 7)
    ys = np.linspace(-0.3, 0.3, 7)
    gx, gy = np.meshgrid(xs, ys, indexing="ij")
    verts = np.stack((gx, gy, np.zeros_like(gx)), axis=-1).reshape(-1, 3)
    faces = []
    for i in range(6):
        for j in range(6):
            a = i * 7 + j
            b = a + 1
            c = a + 7
            d = c + 1
            faces.append([a, b, d])
            faces.append([a, d, c])
    return trimesh.Trimesh(vertices=verts, faces=np.asarray(faces, dtype=np.int64), process=False)


def _load_sample_config() -> dict:
    return load_config(SAMPLE_CONFIG)


def test_component_shrinkwrap_watertight_and_other_component_unchanged() -> None:
    holed = _make_hole_box(hole_radius=0.09)
    neighbor = trimesh.creation.box(extents=(0.25, 0.25, 0.25))
    neighbor.apply_translation([2.0, 0.0, 0.0])
    neighbor_verts = np.asarray(neighbor.vertices, dtype=np.float64).copy()

    combined = trimesh.Trimesh(
        vertices=np.vstack((holed.vertices, neighbor.vertices)),
        faces=np.vstack((holed.faces, neighbor.faces + len(holed.vertices))),
        process=False,
    )
    assert not combined.is_watertight

    cfg = default_local_shrinkwrap_settings()
    cfg.update(
        {
            "enabled": True,
            "method": "occupancy_closing",
            "auto_propose_candidates": False,
            "component_ids": [0],
            "closing_radius_voxels": 3,
            "max_displacement": 0.06,
            "max_surface_error": 0.08,
        }
    )
    metrics: dict = {}
    out = shrinkwrap_mesh(combined, cfg, voxel_size=0.04, metrics=metrics, log=lambda _: None)

    assert metrics["accepted_regions"] == 1
    assert metrics["regions"][0]["watertight"] is True
    assert metrics["regions"][0]["projection_max_displacement"] <= 0.06 + 1e-9
    assert out.is_watertight

    # Untouched component vertices must remain exact.
    out_neighbor = out.vertices[out.vertices[:, 0] > 1.5]
    assert len(out_neighbor) == len(neighbor_verts)
    for pt in neighbor_verts:
        assert float(np.min(np.linalg.norm(out_neighbor - pt, axis=1))) == pytest.approx(0.0)


@pytest.mark.parametrize("method", ["occupancy_closing", "local_sdf"])
def test_internal_and_duplicate_faces_removed(method: str) -> None:
    outer = _subdivided_box((0.8, 0.8, 0.8), subdivisions=2)
    # Add internal triangles sharing edges with the outer shell (non-manifold single component)
    # plus duplicate faces on the outer shell.
    e0, e1 = int(outer.faces[0, 0]), int(outer.faces[0, 1])
    e2, e3 = int(outer.faces[-1, 0]), int(outer.faces[-1, 1])
    internal_tris = np.array([[e0, e1, e2], [e2, e3, e0]], dtype=np.int64)
    dup = outer.faces[:3].copy()
    mesh = trimesh.Trimesh(
        vertices=outer.vertices.copy(),
        faces=np.vstack((outer.faces, internal_tris, dup)),
        process=False,
    )

    cfg = default_local_shrinkwrap_settings()
    cfg.update(
        {
            "enabled": True,
            "method": method,
            "auto_propose_candidates": False,
            "component_ids": [0],
            "closing_radius_voxels": 1,
            "max_surface_error": 0.08,
        }
    )
    metrics: dict = {}
    out = shrinkwrap_mesh(mesh, cfg, voxel_size=0.04, metrics=metrics, log=lambda _: None)

    assert metrics["accepted_regions"] == 1
    assert out.is_watertight
    # Internal diagonal septum near origin must be completely eliminated.
    assert np.all(np.max(np.abs(out.triangles_center), axis=1) > 0.25)


def test_ambiguous_sign_open_sheet_is_skipped() -> None:
    sheet = _make_open_sheet()
    cfg = default_local_shrinkwrap_settings()
    cfg.update(
        {
            "enabled": True,
            "sign_rule": "consensus",
            "auto_propose_candidates": False,
            "component_ids": [0],
        }
    )
    metrics: dict = {}
    out = shrinkwrap_mesh(sheet, cfg, voxel_size=0.04, metrics=metrics, log=lambda _: None)

    assert out is sheet
    assert metrics["accepted_regions"] == 0
    assert metrics["skipped_regions"] == 1
    assert "ambiguous_sign" in metrics["regions"][0]["reason"]


def test_budget_exhaustion_skips_safely() -> None:
    holed = _make_hole_box()
    cfg = default_local_shrinkwrap_settings()
    cfg.update(
        {
            "enabled": True,
            "auto_propose_candidates": False,
            "component_ids": [0],
            "max_active_voxels": 128,
        }
    )
    metrics: dict = {}
    out = shrinkwrap_mesh(holed, cfg, voxel_size=0.04, metrics=metrics, log=lambda _: None)
    assert out is holed
    assert metrics["skipped_regions"] == 1
    assert metrics["regions"][0]["reason"] == "budget_exhausted_voxels"

    cfg["max_active_voxels"] = 2_000_000
    cfg["max_region_extent"] = 0.2
    metrics2: dict = {}
    out2 = shrinkwrap_mesh(holed, cfg, voxel_size=0.04, metrics=metrics2, log=lambda _: None)
    assert out2 is holed
    assert metrics2["skipped_regions"] == 1
    assert metrics2["regions"][0]["reason"] == "budget_exhausted_extent"


def test_rollback_when_validation_fails() -> None:
    holed = _make_hole_box()
    cfg = default_local_shrinkwrap_settings()
    cfg.update(
        {
            "enabled": True,
            "auto_propose_candidates": False,
            "component_ids": [0],
            "closing_radius_voxels": 3,
            "max_surface_error": 1e-10,
        }
    )
    metrics: dict = {}
    out = shrinkwrap_mesh(holed, cfg, voxel_size=0.04, metrics=metrics, log=lambda _: None)
    assert out is holed
    assert metrics["rolled_back_regions"] == 1
    assert metrics["regions"][0]["status"] == "rolled_back"
    assert "surface_error_exceeded" in metrics["regions"][0]["reason"]


def test_free_space_point_and_ray_and_structural_vetos() -> None:
    holed = _make_hole_box(hole_radius=0.09)
    base_cfg = default_local_shrinkwrap_settings()
    base_cfg.update(
        {
            "enabled": True,
            "auto_propose_candidates": False,
            "component_ids": [0],
            "closing_radius_voxels": 3,
            "max_surface_error": 0.08,
            "free_space_clearance": 0.05,
        }
    )

    # Free-space point inside the hole.
    m_pt: dict = {}
    out_pt = shrinkwrap_mesh(
        holed,
        base_cfg,
        voxel_size=0.04,
        free_space_points=np.array([[0.0, 0.0, 0.40]], dtype=np.float64),
        metrics=m_pt,
        log=lambda _: None,
    )
    assert out_pt is holed
    assert m_pt["vetoed_regions"] == 1
    assert m_pt["regions"][0]["reason"].startswith("free_space_violation")

    # Free-space ray passing straight through the hole from outside to inside.
    m_ray: dict = {}
    ray = np.array([[[0.0, 0.0, 0.70], [0.0, 0.0, 0.0]]], dtype=np.float64)
    out_ray = shrinkwrap_mesh(
        holed,
        base_cfg,
        voxel_size=0.04,
        free_space_rays=ray,
        metrics=m_ray,
        log=lambda _: None,
    )
    assert out_ray is holed
    assert m_ray["vetoed_regions"] == 1
    assert m_ray["regions"][0]["reason"] == "free_space_ray_blocked"

    # Structural semantic stair mask veto.
    m_sem: dict = {}
    labels = np.zeros(len(holed.faces), dtype=np.int32)
    labels[0] = 3  # STAIRS_ID
    out_sem = shrinkwrap_mesh(
        holed,
        base_cfg,
        voxel_size=0.04,
        semantic_data={"labels": labels},
        metrics=m_sem,
        log=lambda _: None,
    )
    assert out_sem is holed
    assert m_sem["vetoed_regions"] == 1
    assert m_sem["regions"][0]["reason"] == "protected_stair_semantic"


def test_conservative_unverified_large_opening_veto() -> None:
    holed = _make_hole_box(hole_radius=0.22)
    cfg = default_local_shrinkwrap_settings()
    cfg.update(
        {
            "enabled": True,
            "auto_propose_candidates": False,
            "regions": [{"min": [-0.45, -0.45, 0.2], "max": [0.45, 0.45, 0.5]}],
            "closing_radius_voxels": 3,
            "sign_rule": "flood_fill",
            "conservative_without_evidence": True,
            "max_unverified_opening_diameter": 0.2,
            "max_surface_error": 0.15,
        }
    )
    metrics: dict = {}
    out = shrinkwrap_mesh(holed, cfg, voxel_size=0.04, metrics=metrics, log=lambda _: None)
    assert out is holed
    assert metrics["vetoed_regions"] == 1
    assert metrics["regions"][0]["reason"].startswith("unverified_large_opening")


def test_auto_candidate_proposal_detects_hole() -> None:
    holed = _make_hole_box(hole_radius=0.09)
    proposal = propose_shrinkwrap_candidates(
        holed, {"auto_propose_candidates": True}, voxel_size=0.04
    )
    assert proposal["proposed_total"] >= 1
    assert proposal["topology_report"] is not None
    assert proposal["candidates"][0]["kind"] == "auto_region"


def test_config_validation_and_pipeline_opt_in_parity(tmp_path: Path) -> None:
    cfg = _load_sample_config()
    sw = cfg["pipelines"]["mesh_postprocess"]["local_shrinkwrap"]
    assert sw["enabled"] is False
    assert sw["method"] == "occupancy_closing"
    assert sw["sign_rule"] == "consensus"

    # Invalid method rejected.
    bad_cfg = yaml.safe_load(SAMPLE_CONFIG.read_text(encoding="utf-8"))
    bad_cfg["pipelines"]["mesh_postprocess"]["local_shrinkwrap"]["method"] = "bogus"
    bad_path = tmp_path / "bad.yaml"
    bad_path.write_text(yaml.safe_dump(bad_cfg), encoding="utf-8")
    with pytest.raises(ValueError, match="local_shrinkwrap.method"):
        load_config(bad_path)

    # Disabled stage leaves mesh and checkpoint key completely unaffected.
    holed = _make_hole_box(hole_radius=0.09)
    for k in ("cleaning", "hole_filling", "smoothing", "simplification"):
        cfg["pipelines"]["mesh_postprocess"][k]["enabled"] = False
    cfg["pipelines"]["mesh_postprocess"]["plane_flattening"]["floor"] = False
    cfg["pipelines"]["mesh_postprocess"]["plane_flattening"]["stairs"] = False
    cfg["pipelines"]["mesh_postprocess"]["plane_flattening"]["semantic"]["enabled"] = False
    out_off = apply_pipeline(holed, cfg, log=lambda _: None)
    assert out_off is holed

    key1 = _postprocess_stage_key("base", "cleaning", {}, cfg, stairs_enabled=False)
    assert len(key1) == 64

    # Enabled stage runs in apply_pipeline and records metrics.
    cfg["pipelines"]["mesh_postprocess"]["local_shrinkwrap"].update(
        {
            "enabled": True,
            "auto_propose_candidates": False,
            "component_ids": [0],
            "closing_radius_voxels": 3,
            "max_surface_error": 0.08,
        }
    )
    cfg["pipelines"]["reconstruction"]["tsdf"]["voxel_size"] = 0.04
    stage_metrics: dict = {}
    out_on = apply_pipeline(holed, cfg, stage_metrics=stage_metrics, log=lambda _: None)
    assert "local_shrinkwrap" in stage_metrics
    assert stage_metrics["local_shrinkwrap"]["accepted_regions"] == 1
    assert out_on.is_watertight


def test_cli_shrinkwrap_subcommand(tmp_path: Path) -> None:
    holed = _make_hole_box(hole_radius=0.09)
    in_path = tmp_path / "input.ply"
    out_path = tmp_path / "wrapped.ply"
    report_path = tmp_path / "report.json"
    holed.export(in_path)

    cfg = yaml.safe_load(SAMPLE_CONFIG.read_text(encoding="utf-8"))
    cfg["pipelines"]["reconstruction"]["tsdf"]["voxel_size"] = 0.04
    cfg["pipelines"]["mesh_postprocess"]["local_shrinkwrap"]["closing_radius_voxels"] = 3
    cfg["pipelines"]["mesh_postprocess"]["local_shrinkwrap"]["max_surface_error"] = 0.08
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")

    rc = cli_main(
        [
            "shrinkwrap",
            str(in_path),
            "--config",
            str(cfg_path),
            "--component-id",
            "0",
            "--output",
            str(out_path),
            "--report",
            str(report_path),
            "--overwrite",
        ]
    )
    assert rc == 0
    assert out_path.is_file()
    assert report_path.is_file()
    loaded = trimesh.load_mesh(out_path, process=False)
    assert loaded.is_watertight


def test_parallel_workers_match_sequential_and_emit_phase_timings() -> None:
    box_a = _make_hole_box(hole_radius=0.09)
    box_b = _make_hole_box(hole_radius=0.09)
    box_b.apply_translation([2.0, 0.0, 0.0])
    combined = trimesh.Trimesh(
        vertices=np.vstack((box_a.vertices, box_b.vertices)),
        faces=np.vstack((box_a.faces, box_b.faces + len(box_a.vertices))),
        process=False,
    )

    cfg = default_local_shrinkwrap_settings()
    cfg.update(
        {
            "enabled": True,
            "method": "occupancy_closing",
            "auto_propose_candidates": False,
            "regions": [
                {"min": [-0.45, -0.45, 0.2], "max": [0.45, 0.45, 0.5]},
                {"min": [-0.25, -0.25, 0.25], "max": [0.25, 0.25, 0.5]},
                {"min": [1.55, -0.45, 0.2], "max": [2.45, 0.45, 0.5]},
            ],
            "component_ids": [0, 1],
            "closing_radius_voxels": 3,
            "max_surface_error": 0.08,
            "sign_rule": "flood_fill",
            "conservative_without_evidence": False,
        }
    )

    logs_seq: list[str] = []
    metrics_seq: dict = {}
    out_seq = shrinkwrap_mesh(
        combined, cfg, voxel_size=0.04, max_workers=1, metrics=metrics_seq, log=logs_seq.append
    )

    logs_par: list[str] = []
    metrics_par: dict = {}
    out_par = shrinkwrap_mesh(
        combined, cfg, voxel_size=0.04, max_workers=4, metrics=metrics_par, log=logs_par.append
    )

    # Open3D's VoxelBlockGrid.extract_triangle_mesh emits vertices/faces in hashmap order,
    # so compare canonicalized vertex and triangle geometry sets along with region statuses.
    np.testing.assert_array_equal(
        np.sort(out_par.vertices.view("f8,f8,f8").ravel()),
        np.sort(out_seq.vertices.view("f8,f8,f8").ravel()),
    )
    seq_tris = sorted(
        tuple(sorted(map(tuple, tri))) for tri in out_seq.vertices[out_seq.faces].tolist()
    )
    par_tris = sorted(
        tuple(sorted(map(tuple, tri))) for tri in out_par.vertices[out_par.faces].tolist()
    )
    assert par_tris == seq_tris
    assert [(r["id"], r["status"], r.get("reason")) for r in metrics_par["regions"]] == [
        (r["id"], r["status"], r.get("reason")) for r in metrics_seq["regions"]
    ]
    assert metrics_seq["workers"] == 1
    assert metrics_par["workers"] == 4
    for m in (metrics_seq, metrics_par):
        pt = m["phase_timings"]
        assert set(pt.keys()) == {
            "candidate_scan_seconds",
            "region_eval_seconds",
            "commit_seconds",
        }
        assert all(v >= 0.0 for v in pt.values())
    assert any("candidate scan completed" in line for line in logs_par)
    assert any("evaluating 5 regions (workers=4)" in line for line in logs_par)
    assert any("region 1/5" in line for line in logs_par)


def test_merge_boxes_transitive_and_deterministic_order() -> None:
    from gs_tiled_depth.local_shrinkwrap import _merge_boxes

    boxes = [
        (np.array([0.0, 0.0, 0.0]), np.array([1.0, 1.0, 1.0]), "boundary_loop"),
        (np.array([10.0, 0.0, 0.0]), np.array([11.0, 1.0, 1.0]), "t_junction"),
        (np.array([2.0, 0.0, 0.0]), np.array([3.0, 1.0, 1.0]), "boundary_loop"),
        # Bridges box 0 and box 2 transitively within merge_margin=0.1.
        (np.array([1.05, 0.0, 0.0]), np.array([1.95, 1.0, 1.0]), "non_manifold_edge"),
    ]
    merged = _merge_boxes(boxes, merge_margin=0.1)
    assert len(merged) == 2
    # Box 1 (t_junction) stays first because merged bridge box is appended at the end.
    np.testing.assert_array_equal(merged[0][0], [10.0, 0.0, 0.0])
    np.testing.assert_array_equal(merged[0][1], [11.0, 1.0, 1.0])
    assert merged[0][2] == "t_junction"
    np.testing.assert_array_equal(merged[1][0], [0.0, 0.0, 0.0])
    np.testing.assert_array_equal(merged[1][1], [3.0, 1.0, 1.0])
    assert merged[1][2] == "mixed_defects"


def test_shrinkwrap_reeval_tracks_protected_mask_and_semantic_labels(monkeypatch) -> None:
    from gs_tiled_depth import local_shrinkwrap as lsw

    # Two overlapping explicit regions: first edit changes face count,
    # second region triggers needs_reeval=True and must not raise IndexError
    # or silently drop semantic stair protection.
    mesh = trimesh.creation.box(extents=(2.0, 2.0, 2.0))
    n_faces = len(mesh.faces)
    protected_mask = np.zeros(n_faces, dtype=bool)
    semantic_labels = np.zeros(n_faces, dtype=np.int32)
    semantic_labels[-1] = lsw._STAIRS_SEMANTIC_ID
    seen_lengths: list[tuple[int, int, int]] = []
    calls = {"n": 0}

    def fake_eval(cand, work_v, work_f, **kwargs):
        calls["n"] += 1
        pm = kwargs["protected_face_mask"]
        sd = kwargs["semantic_data"]
        seen_lengths.append((len(work_f), len(pm), len(sd["labels"])))
        in_roi = np.zeros(len(work_f), dtype=bool)
        if cand["id"] == "region-0":
            in_roi[0] = True
            # Replace 1 face with 2 faces to force face count change.
            cand_v = work_v[work_f[0]].copy()
            mid = cand_v.mean(axis=0)
            cand_v = np.vstack((cand_v, mid))
            cand_f = np.array([[0, 1, 3], [1, 2, 3]], dtype=np.int64)
            return {
                "entry": {"id": cand["id"], "status": "accepted"},
                "status": "accepted",
                "cand_v": cand_v,
                "cand_f": cand_f,
                "in_roi_mask": in_roi,
                "box_min": np.array([-2.0, -2.0, -2.0]),
                "box_max": np.array([2.0, 2.0, 2.0]),
                "pad_world": 0.1,
                "shift_max": 0.0,
                "internal_faces_removed": 0,
                "elapsed": 0.0,
            }
        # Second region: check the original stair face (shifted from -1 to n_faces - 2
        # after region-0 replaced face 0 with 2 appended faces) is still marked as stairs.
        stair_idx = (n_faces - 1) if len(work_f) == n_faces else (n_faces - 2)
        in_roi[stair_idx] = True
        veto = lsw._check_vetos(
            cfg=lsw._resolve_settings({}),
            cand=cand,
            orig_local_vertices=work_v,
            orig_local_faces=work_f[in_roi],
            cand_vertices=work_v,
            cand_faces=work_f[in_roi],
            orig_scene=None,
            in_roi_mask=in_roi,
            protected_face_mask=pm,
            semantic_data=sd,
            evidence=None,
            free_space_points=None,
            free_space_rays=None,
            local_voxel=0.03,
        )
        return {
            "entry": {"id": cand["id"], "status": "vetoed", "reason": veto},
            "status": "vetoed",
            "box_min": np.array([-2.0, -2.0, -2.0]),
            "box_max": np.array([2.0, 2.0, 2.0]),
            "pad_world": 0.1,
            "elapsed": 0.0,
        }

    monkeypatch.setattr(lsw, "_evaluate_candidate_on_snapshot", fake_eval)
    monkeypatch.setattr(
        lsw,
        "propose_shrinkwrap_candidates",
        lambda *_a, **_kw: {
            "proposed_total": 2,
            "truncated": False,
            "topology_report": {},
            "candidates": [
                {"id": "region-0", "kind": "region"},
                {"id": "region-1", "kind": "region"},
            ],
        },
    )
    monkeypatch.setattr(
        lsw,
        "_clip_and_weld_roi_patch",
        lambda wv, outer_f, cv, cf, _bmin, _bmax, _wt: (
            np.vstack((wv, cv)),
            np.vstack((outer_f, cf + len(wv))),
            0,
        ),
    )

    metrics: dict = {}
    lsw.shrinkwrap_mesh(
        mesh,
        {"enabled": True},
        protected_face_mask=protected_mask,
        semantic_data={"labels": semantic_labels},
        max_workers=1,
        metrics=metrics,
    )
    # Re-evaluation of region-1 saw updated face count (n_faces - 1 + 2 = n_faces + 1).
    assert seen_lengths[-1] == (n_faces + 1, n_faces + 1, n_faces + 1)
    assert metrics["vetoed_regions"] == 1
    assert metrics["regions"][1]["reason"] == "protected_stair_semantic"


def test_propose_shrinkwrap_candidates_shifts_explicit_regions_by_source_origin():
    from gs_tiled_depth import local_shrinkwrap as lsw

    mesh = trimesh.creation.box(extents=(1.0, 1.0, 1.0))
    origin = np.array([100.0, 200.0, 300.0], dtype=np.float64)
    proposal = lsw.propose_shrinkwrap_candidates(
        mesh,
        {
            "enabled": True,
            "auto_propose_candidates": False,
            "regions": [{"min": [99.0, 199.0, 299.0], "max": [101.0, 201.0, 301.0]}],
        },
        voxel_size=0.05,
        source_origin=origin,
    )
    assert len(proposal["candidates"]) == 1
    np.testing.assert_allclose(proposal["candidates"][0]["min"], [-1.0, -1.0, -1.0])
    np.testing.assert_allclose(proposal["candidates"][0]["max"], [1.0, 1.0, 1.0])


def test_check_vetos_requires_local_evidence_for_large_opening():
    from gs_tiled_depth import local_shrinkwrap as lsw

    # Large open square loop (diagonal ~2.83m > default max_unverified_opening_diameter=0.8m).
    verts = np.array(
        [[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [2.0, 2.0, 0.0], [0.0, 2.0, 0.0]],
        dtype=np.float64,
    )
    faces = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int64)
    cfg = lsw._resolve_settings({})
    common = dict(
        cfg=cfg,
        cand={"kind": "explicit_region"},
        orig_local_vertices=verts,
        orig_local_faces=faces,
        cand_vertices=verts,
        cand_faces=faces,
        orig_scene=None,
        in_roi_mask=np.ones(2, dtype=bool),
        protected_face_mask=None,
        semantic_data=None,
        free_space_points=None,
        free_space_rays=None,
        local_voxel=0.03,
    )
    # Distant evidence must NOT disable unverified_large_opening veto.
    veto_far = lsw._check_vetos(
        evidence={
            "positions": np.array([[100.0, 100.0, 100.0]], dtype=np.float32),
            "tolerance": 0.1,
        },
        **common,
    )
    assert veto_far is not None and veto_far.startswith("unverified_large_opening:")

    # Evidence inside the opening allows proceeding.
    veto_near = lsw._check_vetos(
        evidence={"positions": np.array([[1.0, 1.0, 0.0]], dtype=np.float32), "tolerance": 0.1},
        **common,
    )
    assert veto_near is None


@pytest.mark.parametrize("method", ["occupancy_closing", "local_sdf"])
@pytest.mark.parametrize("sign_rule", ["consensus", "flood_fill", "normal", "raycast"])
def test_methods_and_sign_rules_on_closed_and_open_meshes(method: str, sign_rule: str) -> None:
    # Off-grid extents avoid placing cube faces at exact ud == 0.0 voxel planes
    # where local_sdf (normal/raycast) yields -0.0 corners in Marching Cubes.
    cube = _subdivided_box((0.77, 0.77, 0.77), subdivisions=2)
    cfg = default_local_shrinkwrap_settings()
    cfg.update(
        {
            "enabled": True,
            "method": method,
            "sign_rule": sign_rule,
            "auto_propose_candidates": False,
            "component_ids": [0],
            "closing_radius_voxels": 0,
            "max_surface_error": 0.08,
        }
    )
    m_closed: dict = {}
    out_closed = shrinkwrap_mesh(cube, cfg, voxel_size=0.04, metrics=m_closed, log=lambda _: None)
    assert m_closed["accepted_regions"] == 1
    assert out_closed.is_watertight
    assert "sign_comparison" in m_closed["regions"][0]

    sheet = _make_open_sheet()
    m_open: dict = {}
    out_open = shrinkwrap_mesh(sheet, cfg, voxel_size=0.04, metrics=m_open, log=lambda _: None)
    if sign_rule in {"consensus", "flood_fill"}:
        assert out_open is sheet
        assert m_open["skipped_regions"] == 1
        assert m_open["regions"][0]["reason"] == "ambiguous_sign_open_sheet"
    else:
        assert "sign_comparison" in m_open["regions"][0]


def test_local_sdf_zero_closing_cube_interior_has_no_positive_sign_flip(monkeypatch) -> None:
    from gs_tiled_depth import local_shrinkwrap as lsw

    cube = _subdivided_box((0.8, 0.8, 0.8), subdivisions=2)
    orig_extract = lsw._extract_vbg_mesh
    captured_interior_positive: list[int] = []

    def spy_extract(sdf, origin, local_voxel, trunc_voxels=3.0):
        # Points well inside the closed cube (|x|,|y|,|z| <= 0.30 < 0.40 - 2.5*0.04)
        # must never be positive inside the extraction band.
        nx, ny, nz = sdf.shape
        xs = origin[0] + np.arange(nx) * local_voxel
        ys = origin[1] + np.arange(ny) * local_voxel
        zs = origin[2] + np.arange(nz) * local_voxel
        gx, gy, gz = np.meshgrid(xs, ys, zs, indexing="ij")
        deep_inside = (np.abs(gx) <= 0.29) & (np.abs(gy) <= 0.29) & (np.abs(gz) <= 0.29)
        captured_interior_positive.append(int(np.count_nonzero(deep_inside & (sdf > 0.0))))
        return orig_extract(sdf, origin, local_voxel, trunc_voxels=trunc_voxels)

    monkeypatch.setattr(lsw, "_extract_vbg_mesh", spy_extract)
    for sign_rule in ("normal", "raycast", "flood_fill", "consensus"):
        captured_interior_positive.clear()
        res = lsw._evaluate_region_field(
            np.asarray(cube.vertices, dtype=np.float64),
            np.asarray(cube.faces, dtype=np.int64),
            np.array([-0.4, -0.4, -0.4]),
            np.array([0.4, 0.4, 0.4]),
            local_voxel=0.04,
            overlap_voxels=3,
            closing_radius_voxels=0,
            method="local_sdf",
            sign_rule=sign_rule,
            min_sign_agreement=0.7,
            max_active_voxels=2_000_000,
            max_region_extent=2.0,
            remove_internal_faces=True,
        )
        assert res["status"] == "extracted"
        assert captured_interior_positive == [0]


def test_propose_candidates_deduplicates_clusters_and_reports_omissions(monkeypatch) -> None:
    from gs_tiled_depth import local_shrinkwrap as lsw

    mesh = trimesh.creation.box(extents=(1.0, 1.0, 1.0))

    # 65 clustered duplicates at origin + 1 isolated far-away duplicate.
    centers_clustered = np.vstack((np.zeros((65, 3)), np.array([[50.0, 0.0, 0.0]])))
    monkeypatch.setattr(
        lsw,
        "validate_mesh_topology",
        lambda *_a, **_kw: {
            "is_valid_open_manifold": False,
            "counts": {"degenerate_faces": 0},
            "_details": {
                "boundary_loops": [],
                "face_centers": centers_clustered,
                "non_manifold_edges": [],
                "self_intersection_pairs": [],
                "duplicate_face_ids": np.arange(len(centers_clustered), dtype=np.int64),
                "t_junctions": [],
            },
        },
    )
    prop = lsw.propose_shrinkwrap_candidates(
        mesh, {"auto_propose_candidates": True}, voxel_size=0.05
    )
    assert prop["proposed_total"] == 2
    assert prop["truncated"] is False
    assert prop["incomplete"] is False
    assert prop["omitted_defect_count"] == 0

    # 70 distinct far-away duplicates -> 64 kept, 6 omitted, incomplete + truncated marked True.
    centers_distinct = np.column_stack(
        (np.arange(70, dtype=np.float64) * 5.0, np.zeros(70), np.zeros(70))
    )
    monkeypatch.setattr(
        lsw,
        "validate_mesh_topology",
        lambda *_a, **_kw: {
            "is_valid_open_manifold": False,
            "counts": {"degenerate_faces": 0},
            "_details": {
                "boundary_loops": [],
                "face_centers": centers_distinct,
                "non_manifold_edges": [],
                "self_intersection_pairs": [],
                "duplicate_face_ids": np.arange(len(centers_distinct), dtype=np.int64),
                "t_junctions": [],
            },
        },
    )
    prop2 = lsw.propose_shrinkwrap_candidates(
        mesh, {"auto_propose_candidates": True, "max_regions": 80}, voxel_size=0.05
    )
    assert prop2["proposed_total"] == 64
    assert prop2["omitted_defect_count"] == 6
    assert prop2["omitted_defects"] == {"duplicate_face": 6}
    assert prop2["incomplete"] is True
    assert prop2["truncated"] is True


def test_component_identity_persists_and_tainted_component_is_skipped(monkeypatch) -> None:
    from gs_tiled_depth import local_shrinkwrap as lsw

    comp0 = _subdivided_box((0.5, 0.5, 0.5), subdivisions=1)  # 48 faces (rank 0)
    comp1 = trimesh.creation.box(extents=(0.5, 0.5, 0.5))  # 12 faces (rank 1)
    comp1.apply_translation([5.0, 0.0, 0.0])
    combined = trimesh.Trimesh(
        vertices=np.vstack((comp0.vertices, comp1.vertices)),
        faces=np.vstack((comp0.faces, comp1.faces + len(comp0.vertices))),
        process=False,
    )

    seen_targets: list[tuple[str, float]] = []

    def fake_eval(cand, work_v, work_f, **kwargs):
        labels = kwargs["orig_comp_labels"]
        cid = int(cand["component_id"])
        in_roi = labels == cid
        mean_x = float(work_v[work_f[in_roi]].mean())
        seen_targets.append((cand["id"], mean_x))
        # Replace comp0 (48 faces) with a tiny 4-face tetrahedron so comp1 becomes larger.
        if cid == 0:
            small_v = np.array(
                [[0.0, 0.0, 0.0], [0.1, 0.0, 0.0], [0.0, 0.1, 0.0], [0.0, 0.0, 0.1]],
                dtype=np.float64,
            )
            small_f = np.array([[0, 1, 2], [0, 1, 3], [1, 2, 3], [2, 0, 3]], dtype=np.int64)
            return {
                "entry": {"id": cand["id"], "status": "accepted"},
                "status": "accepted",
                "cand_v": small_v,
                "cand_f": small_f,
                "in_roi_mask": in_roi,
                "box_min": cand["min"],
                "box_max": cand["max"],
                "pad_world": 0.1,
                "shift_max": 0.0,
                "internal_faces_removed": 0,
                "elapsed": 0.0,
            }
        return {
            "entry": {"id": cand["id"], "status": "skipped", "reason": "checked"},
            "status": "skipped",
            "box_min": cand["min"],
            "box_max": cand["max"],
            "pad_world": 0.1,
            "elapsed": 0.0,
        }

    monkeypatch.setattr(lsw, "_evaluate_candidate_on_snapshot", fake_eval)
    cfg = default_local_shrinkwrap_settings()
    cfg.update({"enabled": True, "auto_propose_candidates": False, "component_ids": [0, 1]})
    lsw.shrinkwrap_mesh(combined, cfg, max_workers=1, log=lambda _: None)
    # comp1 must still target its original geometry near x=5.0, NOT replaced comp0 near x=0.
    assert seen_targets[0][0] == "component_0"
    assert seen_targets[1][0] == "component_1"
    assert seen_targets[1][1] > 1.0

    # When an explicit region edit overlaps comp1, comp1 must be skipped as modified.
    def fake_eval_overlap(cand, work_v, work_f, **kwargs):
        if cand["kind"] == "explicit_region":
            in_roi = lsw._faces_in_aabb(work_v, work_f, cand["min"], cand["max"])
            return {
                "entry": {"id": cand["id"], "status": "accepted"},
                "status": "accepted",
                "cand_v": work_v[work_f[in_roi][0]].copy(),
                "cand_f": np.array([[0, 1, 2]], dtype=np.int64),
                "in_roi_mask": in_roi,
                "box_min": cand["min"],
                "box_max": cand["max"],
                "pad_world": 0.1,
                "shift_max": 0.0,
                "internal_faces_removed": 0,
                "elapsed": 0.0,
            }
        raise AssertionError("tainted component must not be evaluated")

    monkeypatch.setattr(lsw, "_evaluate_candidate_on_snapshot", fake_eval_overlap)
    monkeypatch.setattr(
        lsw,
        "_clip_and_weld_roi_patch",
        lambda wv, outer_f, cv, cf, _bmin, _bmax, _wt: (
            np.vstack((wv, cv)),
            np.vstack((outer_f, cf + len(wv))),
            0,
        ),
    )
    cfg2 = default_local_shrinkwrap_settings()
    cfg2.update(
        {
            "enabled": True,
            "auto_propose_candidates": False,
            "regions": [{"min": [4.5, -0.5, -0.5], "max": [5.5, 0.5, 0.5]}],
            "component_ids": [1],
        }
    )
    metrics2: dict = {}
    lsw.shrinkwrap_mesh(combined, cfg2, max_workers=1, metrics=metrics2, log=lambda _: None)
    assert metrics2["regions"][1]["status"] == "skipped"
    assert metrics2["regions"][1]["reason"] == "component_modified_by_earlier_edit"


def test_distant_or_zero_length_free_space_does_not_bypass_opening_guard() -> None:
    from gs_tiled_depth import local_shrinkwrap as lsw

    verts = np.array(
        [[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [2.0, 2.0, 0.0], [0.0, 2.0, 0.0]],
        dtype=np.float64,
    )
    faces = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int64)
    cfg = lsw._resolve_settings({})
    common = dict(
        cfg=cfg,
        cand={"kind": "explicit_region"},
        orig_local_vertices=verts,
        orig_local_faces=faces,
        cand_vertices=verts,
        cand_faces=faces,
        orig_scene=None,
        in_roi_mask=np.ones(2, dtype=bool),
        protected_face_mask=None,
        semantic_data=None,
        evidence=None,
        local_voxel=0.03,
    )
    # Distant free-space point must NOT bypass veto.
    veto_pt = lsw._check_vetos(
        free_space_points=np.array([[100.0, 100.0, 100.0]], dtype=np.float64),
        free_space_rays=None,
        **common,
    )
    assert veto_pt is not None and veto_pt.startswith("unverified_large_opening:")

    # Zero-length segment inside box must NOT bypass veto.
    veto_zero = lsw._check_vetos(
        free_space_points=None,
        free_space_rays=np.array([[[1.0, 1.0, 0.0], [1.0, 1.0, 0.0]]], dtype=np.float64),
        **common,
    )
    assert veto_zero is not None and veto_zero.startswith("unverified_large_opening:")

    # Distant ray must NOT bypass veto.
    veto_far_ray = lsw._check_vetos(
        free_space_points=None,
        free_space_rays=np.array([[[50.0, 50.0, 50.0], [51.0, 50.0, 50.0]]], dtype=np.float64),
        **common,
    )
    assert veto_far_ray is not None and veto_far_ray.startswith("unverified_large_opening:")

    # Local valid segment intersecting the box bypasses the unverified opening guard.
    # (No new closure triangles are added here, so clearance/ray block passes.)
    class _ZeroDistScene:
        def compute_distance(self, pts):
            import open3d as o3d

            return o3d.core.Tensor(np.zeros(len(pts), dtype=np.float32), o3d.core.Dtype.Float32)

    local_common = {**common, "orig_scene": _ZeroDistScene()}
    veto_local = lsw._check_vetos(
        free_space_points=None,
        free_space_rays=np.array([[[1.0, 1.0, -1.0], [1.0, 1.0, 1.0]]], dtype=np.float64),
        **local_common,
    )
    assert veto_local is None


def test_voxel_budget_int64_overflow_stops_before_meshgrid(monkeypatch) -> None:
    from gs_tiled_depth import local_shrinkwrap as lsw

    cube = trimesh.creation.box(extents=(1.0, 1.0, 1.0))

    def fail_meshgrid(*_a, **_kw):
        raise AssertionError("np.meshgrid must not be called on voxel budget overflow")

    monkeypatch.setattr(lsw.np, "meshgrid", fail_meshgrid)
    # 2,097,152^3 == 2^63, which wraps negative in signed int64!
    res = lsw._evaluate_region_field(
        np.asarray(cube.vertices, dtype=np.float64),
        np.asarray(cube.faces, dtype=np.int64),
        np.array([-1.0, -1.0, -1.0]),
        np.array([1.0, 1.0, 1.0]),
        local_voxel=2.0 / 2_097_152.0,
        overlap_voxels=3,
        closing_radius_voxels=1,
        method="occupancy_closing",
        sign_rule="consensus",
        min_sign_agreement=0.7,
        max_active_voxels=2_000_000,
        max_region_extent=10.0,
        remove_internal_faces=True,
    )
    assert res["status"] == "skipped"
    assert res["reason"] == "budget_exhausted_voxels"
    assert res["required_voxels"] is None or res["required_voxels"] > 2_000_000


def test_occupancy_closing_skips_full_grid_sign_buffers(monkeypatch) -> None:
    from gs_tiled_depth import local_shrinkwrap as lsw

    cube = _subdivided_box((0.8, 0.8, 0.8), subdivisions=2)
    orig_ones = lsw.np.ones
    orig_zeros = lsw.np.zeros
    large_sign_allocs: list[tuple[str, tuple[int, ...], str]] = []

    def spy_ones(shape, dtype=None, **kw):
        sz = int(np.prod(shape)) if isinstance(shape, tuple) else int(shape)
        dt = np.dtype(dtype) if dtype is not None else np.dtype(np.float64)
        if sz >= 10_000 and dt == np.float64 and (not isinstance(shape, tuple) or len(shape) == 1):
            large_sign_allocs.append(("ones", (sz,), str(dt)))
        return orig_ones(shape, dtype=dtype, **kw)

    def spy_zeros(shape, dtype=None, **kw):
        sz = int(np.prod(shape)) if isinstance(shape, tuple) else int(shape)
        dt = np.dtype(dtype) if dtype is not None else np.dtype(np.float64)
        if sz >= 10_000 and dt == np.bool_ and (not isinstance(shape, tuple) or len(shape) == 1):
            large_sign_allocs.append(("zeros", (sz,), str(dt)))
        return orig_zeros(shape, dtype=dtype, **kw)

    monkeypatch.setattr(lsw.np, "ones", spy_ones)
    monkeypatch.setattr(lsw.np, "zeros", spy_zeros)
    res = lsw._evaluate_region_field(
        np.asarray(cube.vertices, dtype=np.float64),
        np.asarray(cube.faces, dtype=np.int64),
        np.array([-0.4, -0.4, -0.4]),
        np.array([0.4, 0.4, 0.4]),
        local_voxel=0.04,
        overlap_voxels=3,
        closing_radius_voxels=1,
        method="occupancy_closing",
        sign_rule="consensus",
        min_sign_agreement=0.7,
        max_active_voxels=2_000_000,
        max_region_extent=2.0,
        remove_internal_faces=True,
    )
    assert res["status"] == "extracted"
    assert large_sign_allocs == []


def test_serial_16_candidates_evaluated_once_and_commit_timer_excludes_eval(monkeypatch) -> None:
    import time

    from gs_tiled_depth import local_shrinkwrap as lsw

    mesh = trimesh.creation.box(extents=(2.0, 2.0, 2.0))
    n_cands = 16
    candidates = [
        {
            "id": f"r_{i}",
            "kind": "explicit_region",
            "source": "explicit_region",
            "min": np.array([-1.0, -1.0, -1.0]),
            "max": np.array([1.0, 1.0, 1.0]),
        }
        for i in range(n_cands)
    ]
    monkeypatch.setattr(
        lsw,
        "propose_shrinkwrap_candidates",
        lambda *_a, **_kw: {
            "candidates": candidates,
            "proposed_total": n_cands,
            "truncated": False,
            "incomplete": False,
            "omitted_defects": {},
            "omitted_defect_count": 0,
            "topology_report": {},
        },
    )
    eval_calls = {"n": 0}

    def fake_eval(cand, work_v, work_f, **_kw):
        eval_calls["n"] += 1
        time.sleep(0.005)
        in_roi = np.zeros(len(work_f), dtype=bool)
        in_roi[0] = True
        return {
            "entry": {"id": cand["id"], "status": "accepted"},
            "status": "accepted",
            "cand_v": work_v[work_f[0]].copy(),
            "cand_f": np.array([[0, 1, 2]], dtype=np.int64),
            "in_roi_mask": in_roi,
            "box_min": cand["min"],
            "box_max": cand["max"],
            "pad_world": 0.1,
            "shift_max": 0.0,
            "internal_faces_removed": 0,
            "elapsed": 0.005,
        }

    monkeypatch.setattr(lsw, "_evaluate_candidate_on_snapshot", fake_eval)
    monkeypatch.setattr(
        lsw,
        "_clip_and_weld_roi_patch",
        lambda wv, outer_f, cv, cf, _bmin, _bmax, _wt: (
            np.vstack((wv, cv)),
            np.vstack((outer_f, cf + len(wv))),
            0,
        ),
    )

    metrics: dict = {}
    lsw.shrinkwrap_mesh(mesh, {"enabled": True}, max_workers=1, metrics=metrics, log=lambda _: None)
    assert eval_calls["n"] == 16
    assert metrics["accepted_regions"] == 16
    assert metrics["phase_timings"]["region_eval_seconds"] >= 0.05
    assert metrics["phase_timings"]["commit_seconds"] < 0.05


def test_prechecks_skip_field_eval_and_projection(monkeypatch) -> None:
    from gs_tiled_depth import local_shrinkwrap as lsw

    holed = _make_hole_box(hole_radius=0.22)

    def fail_field(*_a, **_kw):
        raise AssertionError("_evaluate_region_field must not be called when pre-check rejects")

    def fail_proj(*_a, **_kw):
        raise AssertionError("_project_vertices_bounded must not be called when pre-check rejects")

    monkeypatch.setattr(lsw, "_evaluate_region_field", fail_field)
    monkeypatch.setattr(lsw, "_project_vertices_bounded", fail_proj)

    # 1. budget_exhausted_extent
    cfg_extent = default_local_shrinkwrap_settings()
    cfg_extent.update(
        {
            "enabled": True,
            "auto_propose_candidates": False,
            "regions": [{"min": [-0.5, -0.5, -0.5], "max": [0.5, 0.5, 0.5]}],
            "max_region_extent": 0.2,
        }
    )
    m_extent: dict = {}
    lsw.shrinkwrap_mesh(holed, cfg_extent, voxel_size=0.04, metrics=m_extent, log=lambda _: None)
    assert m_extent["skipped_regions"] == 1
    assert m_extent["precheck_rejected_regions"] == 1
    assert m_extent["regions"][0]["reason"] == "budget_exhausted_extent"
    assert m_extent["regions"][0]["precheck_rejected"] is True

    # 2. budget_exhausted_voxels
    cfg_vox = default_local_shrinkwrap_settings()
    cfg_vox.update(
        {
            "enabled": True,
            "auto_propose_candidates": False,
            "regions": [{"min": [-0.45, -0.45, 0.2], "max": [0.45, 0.45, 0.5]}],
            "max_active_voxels": 128,
        }
    )
    m_vox: dict = {}
    lsw.shrinkwrap_mesh(holed, cfg_vox, voxel_size=0.04, metrics=m_vox, log=lambda _: None)
    assert m_vox["skipped_regions"] == 1
    assert m_vox["precheck_rejected_regions"] == 1
    assert m_vox["regions"][0]["reason"] == "budget_exhausted_voxels"

    # 3. protected_structure_mask
    cfg_prot = default_local_shrinkwrap_settings()
    cfg_prot.update(
        {
            "enabled": True,
            "auto_propose_candidates": False,
            "regions": [{"min": [-0.45, -0.45, 0.2], "max": [0.45, 0.45, 0.5]}],
        }
    )
    prot_mask = np.ones(len(holed.faces), dtype=bool)
    m_prot: dict = {}
    lsw.shrinkwrap_mesh(
        holed,
        cfg_prot,
        voxel_size=0.04,
        protected_face_mask=prot_mask,
        metrics=m_prot,
        log=lambda _: None,
    )
    assert m_prot["vetoed_regions"] == 1
    assert m_prot["precheck_rejected_regions"] == 1
    assert m_prot["regions"][0]["reason"] == "protected_structure_mask"

    # 4. protected_stair_semantic
    labels = np.full(len(holed.faces), lsw._STAIRS_SEMANTIC_ID, dtype=np.int32)
    m_stair: dict = {}
    lsw.shrinkwrap_mesh(
        holed,
        cfg_prot,
        voxel_size=0.04,
        semantic_data={"labels": labels},
        metrics=m_stair,
        log=lambda _: None,
    )
    assert m_stair["vetoed_regions"] == 1
    assert m_stair["precheck_rejected_regions"] == 1
    assert m_stair["regions"][0]["reason"] == "protected_stair_semantic"

    # 5. unverified_large_opening
    cfg_open = default_local_shrinkwrap_settings()
    cfg_open.update(
        {
            "enabled": True,
            "auto_propose_candidates": False,
            "regions": [{"min": [-0.45, -0.45, 0.2], "max": [0.45, 0.45, 0.5]}],
            "closing_radius_voxels": 3,
            "sign_rule": "flood_fill",
            "conservative_without_evidence": True,
            "max_unverified_opening_diameter": 0.2,
            "max_surface_error": 0.15,
        }
    )
    m_open: dict = {}
    lsw.shrinkwrap_mesh(holed, cfg_open, voxel_size=0.04, metrics=m_open, log=lambda _: None)
    assert m_open["vetoed_regions"] == 1
    assert m_open["precheck_rejected_regions"] == 1
    assert m_open["regions"][0]["reason"].startswith("unverified_large_opening:")


def test_unverified_large_opening_precheck_defers_when_free_space_intersects(monkeypatch) -> None:
    from gs_tiled_depth import local_shrinkwrap as lsw

    holed = _make_hole_box(hole_radius=0.22)
    calls = {"field": 0}
    orig_eval = lsw._evaluate_region_field

    def spy_eval(*args, **kwargs):
        calls["field"] += 1
        return orig_eval(*args, **kwargs)

    monkeypatch.setattr(lsw, "_evaluate_region_field", spy_eval)
    cfg = default_local_shrinkwrap_settings()
    cfg.update(
        {
            "enabled": True,
            "auto_propose_candidates": False,
            "regions": [{"min": [-0.45, -0.45, 0.2], "max": [0.45, 0.45, 0.5]}],
            "closing_radius_voxels": 3,
            "sign_rule": "flood_fill",
            "conservative_without_evidence": True,
            "max_unverified_opening_diameter": 0.2,
            "max_surface_error": 0.15,
            "free_space_clearance": 0.05,
        }
    )

    # Free-space point inside conservative box must bypass pre-check and reach full evaluation.
    m_pt: dict = {}
    lsw.shrinkwrap_mesh(
        holed,
        cfg,
        voxel_size=0.04,
        free_space_points=np.array([[0.0, 0.0, 0.40]], dtype=np.float64),
        metrics=m_pt,
        log=lambda _: None,
    )
    assert calls["field"] == 1
    assert m_pt["precheck_rejected_regions"] == 0

    # Free-space ray intersecting conservative box must also bypass pre-check.
    calls["field"] = 0
    m_ray: dict = {}
    ray = np.array([[[0.0, 0.0, 0.70], [0.0, 0.0, 0.0]]], dtype=np.float64)
    lsw.shrinkwrap_mesh(
        holed,
        cfg,
        voxel_size=0.04,
        free_space_rays=ray,
        metrics=m_ray,
        log=lambda _: None,
    )
    assert calls["field"] == 1
    assert m_ray["precheck_rejected_regions"] == 0


def test_batch_faces_in_aabbs_matches_faces_in_aabb_with_straddling_and_nan() -> None:
    from gs_tiled_depth import local_shrinkwrap as lsw

    box = _subdivided_box((1.0, 1.0, 1.0), subdivisions=1)
    verts = np.asarray(box.vertices, dtype=np.float64).copy()
    faces = np.asarray(box.faces, dtype=np.int64).copy()

    # Add a huge straddling triangle whose vertices lie strictly outside the query box.
    extra_v = np.array(
        [[-5.0, -5.0, 0.0], [5.0, -5.0, 0.0], [0.0, 5.0, 0.0]],
        dtype=np.float64,
    )
    # Add a triangle with one NaN vertex and one vertex inside box 0.
    nan_v = np.array(
        [[np.nan, 0.0, 0.0], [0.0, 0.0, 0.0], [10.0, 10.0, 10.0]],
        dtype=np.float64,
    )
    # Add a triangle with one NaN vertex and vertices outside all boxes.
    nan_out_v = np.array(
        [[np.nan, 5.0, 5.0], [5.0, 5.0, 5.0], [6.0, 6.0, 6.0]],
        dtype=np.float64,
    )
    base = len(verts)
    verts = np.vstack((verts, extra_v, nan_v, nan_out_v))
    faces = np.vstack(
        (
            faces,
            np.array(
                [
                    [base, base + 1, base + 2],
                    [base + 3, base + 4, base + 5],
                    [base + 6, base + 7, base + 8],
                ],
                dtype=np.int64,
            ),
        )
    )

    pad_world = 0.2
    candidates = [
        {
            "id": "r0",
            "kind": "explicit_region",
            "min": np.array([-0.2, -0.2, -0.2]),
            "max": np.array([0.2, 0.2, 0.2]),
        },
        {
            "id": "r1_overlap",
            "kind": "explicit_region",
            "min": np.array([0.1, 0.1, 0.1]),
            "max": np.array([0.6, 0.6, 0.6]),
        },
        {
            "id": "r2_disjoint_empty",
            "kind": "explicit_region",
            "min": np.array([20.0, 20.0, 20.0]),
            "max": np.array([20.5, 20.5, 20.5]),
        },
        {
            "id": "r3_budget_skip",
            "kind": "explicit_region",
            "min": np.array([-10.0, -10.0, -10.0]),
            "max": np.array([10.0, 10.0, 10.0]),
        },
        {
            "id": "c0",
            "kind": "component",
            "component_id": 0,
            "min": np.array([-0.5, -0.5, -0.5]),
            "max": np.array([0.5, 0.5, 0.5]),
        },
    ]

    batched = lsw._batch_faces_in_aabbs(
        verts,
        faces,
        candidates,
        pad_world,
        local_voxel=0.05,
        overlap_voxels=3,
        closing_radius_voxels=1,
        max_active_voxels=2_000_000,
        max_region_extent=2.0,
    )
    assert set(batched.keys()) == {0, 1, 2}
    for idx in (0, 1, 2):
        bmin = candidates[idx]["min"]
        bmax = candidates[idx]["max"]
        expected_roi = np.flatnonzero(lsw._faces_in_aabb(verts, faces, bmin, bmax))
        expected_pad = np.flatnonzero(
            lsw._faces_in_aabb(verts, faces, bmin - pad_world, bmax + pad_world)
        )
        got_roi, got_pad = batched[idx]
        np.testing.assert_array_equal(got_roi, expected_roi)
        np.testing.assert_array_equal(got_pad, expected_pad)


def test_open_sheet_skips_narrow_band_ray_and_closest_point_queries(monkeypatch) -> None:
    from gs_tiled_depth import local_shrinkwrap as lsw

    sheet = _make_open_sheet()
    orig_build_scene = lsw._build_raycasting_scene

    class _SpyScene:
        def __init__(self, inner):
            self._inner = inner

        def compute_distance(self, pts):
            return self._inner.compute_distance(pts)

        def compute_closest_points(self, _pts):
            raise AssertionError("compute_closest_points must be skipped for open sheet")

        def compute_occupancy(self, _pts):
            raise AssertionError("compute_occupancy must be skipped for open sheet")

    monkeypatch.setattr(
        lsw, "_build_raycasting_scene", lambda v, f: _SpyScene(orig_build_scene(v, f))
    )
    for sign_rule in ("consensus", "flood_fill"):
        res = lsw._evaluate_region_field(
            np.asarray(sheet.vertices, dtype=np.float64),
            np.asarray(sheet.faces, dtype=np.int64),
            np.array([-0.3, -0.3, -0.1]),
            np.array([0.3, 0.3, 0.1]),
            local_voxel=0.04,
            overlap_voxels=3,
            closing_radius_voxels=1,
            method="occupancy_closing",
            sign_rule=sign_rule,
            min_sign_agreement=0.7,
            max_active_voxels=2_000_000,
            max_region_extent=2.0,
            remove_internal_faces=True,
        )
        assert res["status"] == "skipped"
        assert res["reason"] == "ambiguous_sign_open_sheet"
        assert res["sign_comparison"]["interior_core_voxels"] == 0
        assert res["sign_comparison"]["normal_interior_voxels"] == 0
        assert res["sign_comparison"]["raycast_interior_voxels"] == 0


def test_mixed_regions_serial_parallel_parity_with_prechecks() -> None:
    box_a = _make_hole_box(hole_radius=0.09)
    box_b = _make_hole_box(hole_radius=0.22)
    box_b.apply_translation([2.5, 0.0, 0.0])
    combined = trimesh.Trimesh(
        vertices=np.vstack((box_a.vertices, box_b.vertices)),
        faces=np.vstack((box_a.faces, box_b.faces + len(box_a.vertices))),
        process=False,
    )
    cfg = default_local_shrinkwrap_settings()
    cfg.update(
        {
            "enabled": True,
            "method": "occupancy_closing",
            "sign_rule": "flood_fill",
            "auto_propose_candidates": False,
            "regions": [
                # Accepted on box_a
                {"min": [-0.45, -0.45, 0.2], "max": [0.45, 0.45, 0.5]},
                # Skipped empty_region
                {"min": [10.0, 10.0, 10.0], "max": [10.5, 10.5, 10.5]},
                # Vetoed unverified_large_opening on box_b
                {"min": [2.05, -0.45, 0.2], "max": [2.95, 0.45, 0.5]},
                # Skipped budget_exhausted_extent
                {"min": [-5.0, -5.0, -5.0], "max": [5.0, 5.0, 5.0]},
            ],
            "closing_radius_voxels": 3,
            "conservative_without_evidence": True,
            "max_unverified_opening_diameter": 0.2,
            "max_surface_error": 0.15,
            "max_region_extent": 2.0,
        }
    )
    evidence = {
        "positions": np.array([[0.0, 0.0, 0.4], [0.0, 0.0, 0.2]], dtype=np.float64),
        "tolerance": 1.0,
    }
    m_seq: dict = {}
    out_seq = shrinkwrap_mesh(
        combined,
        cfg,
        voxel_size=0.04,
        evidence=evidence,
        max_workers=1,
        metrics=m_seq,
        log=lambda _: None,
    )
    m_par: dict = {}
    out_par = shrinkwrap_mesh(
        combined,
        cfg,
        voxel_size=0.04,
        evidence=evidence,
        max_workers=4,
        metrics=m_par,
        log=lambda _: None,
    )

    assert [(r["id"], r["status"], r.get("reason")) for r in m_par["regions"]] == [
        (r["id"], r["status"], r.get("reason")) for r in m_seq["regions"]
    ]
    assert (
        m_seq["regions"][0]["status"] == "rolled_back"
        or m_seq["regions"][0]["status"] == "accepted"
    )
    assert m_seq["regions"][0].get("precheck_rejected") is not True
    assert m_seq["regions"][1]["reason"] == "empty_region"
    assert m_seq["regions"][2]["reason"].startswith("unverified_large_opening:")
    assert m_seq["regions"][3]["reason"] == "budget_exhausted_extent"
    assert m_seq["precheck_rejected_regions"] == 3
    assert m_par["precheck_rejected_regions"] == 3
    assert m_seq["skipped_regions"] == 2
    assert m_seq["vetoed_regions"] == 1
    np.testing.assert_array_equal(
        np.sort(out_par.vertices.view("f8,f8,f8").ravel()),
        np.sort(out_seq.vertices.view("f8,f8,f8").ravel()),
    )
