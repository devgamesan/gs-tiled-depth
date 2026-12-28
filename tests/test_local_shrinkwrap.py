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
