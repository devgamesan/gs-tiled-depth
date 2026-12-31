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
