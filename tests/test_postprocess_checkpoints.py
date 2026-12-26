from pathlib import Path

import numpy as np
import trimesh

from gs_tiled_depth.config import load_config
from gs_tiled_depth.meshops import apply_pipeline

PROJECT_ROOT = Path(__file__).parents[1]


def _base_config():
    config = load_config(PROJECT_ROOT / "pipeline_config.outdoor.sample.yaml")
    post = config["pipelines"]["mesh_postprocess"]
    post["cleaning"] = {"enabled": True, "min_component_area": 0.0, "min_triangle_area": 0.0}
    post["hole_filling"] = {"enabled": True, "max_boundary_edges": 32, "max_diameter": 2.0}
    post["smoothing"] = {
        "enabled": True,
        "iterations": 2,
        "lambda": 0.5,
        "mu": -0.53,
        "preserve_boundary": True,
    }
    post["simplification"] = {
        "enabled": False,
        "target_face_ratio": 0.5,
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


def _open_box():
    box = trimesh.creation.box(extents=(1.0, 1.0, 1.0))
    verts = np.asarray(box.vertices, dtype=np.float64)
    faces = np.asarray(box.faces, dtype=np.int64)
    keep = verts[faces].mean(axis=1)[:, 2] < 0.4
    return trimesh.Trimesh(vertices=verts, faces=faces[keep], process=False)


def test_postprocess_checkpoints_resume_from_last_completed_stage(tmp_path):
    config = _base_config()
    mesh = _open_box()
    ckpt_dir = tmp_path / "ckpt"

    baseline_metrics: dict = {}
    baseline_topology: dict = {}
    baseline = apply_pipeline(
        mesh.copy(),
        config,
        checkpoint_dir=ckpt_dir,
        checkpoint_base_key="base-key",
        stage_metrics=baseline_metrics,
        stage_topology=baseline_topology,
    )
    assert (ckpt_dir / "postprocess-cleaning.npz").exists()
    assert (ckpt_dir / "postprocess-hole_filling.npz").exists()
    assert (ckpt_dir / "postprocess-smoothing.npz").exists()

    # Simulate an interrupted run after hole_filling.
    (ckpt_dir / "postprocess-smoothing.npz").unlink()
    reused: list[str] = []
    started: list[str] = []
    resumed_metrics: dict = {}
    resumed_topology: dict = {}
    resumed = apply_pipeline(
        mesh.copy(),
        config,
        checkpoint_dir=ckpt_dir,
        checkpoint_base_key="base-key",
        reused_stages=reused,
        stage_changed=started.append,
        stage_metrics=resumed_metrics,
        stage_topology=resumed_topology,
    )

    assert reused == ["cleaning", "hole_filling"]
    assert started == ["smoothing"]
    np.testing.assert_array_equal(resumed.vertices, baseline.vertices)
    np.testing.assert_array_equal(resumed.faces, baseline.faces)
    assert resumed_metrics == baseline_metrics
    assert resumed_topology == baseline_topology


def test_postprocess_checkpoints_invalidate_changed_stage_and_downstream(tmp_path):
    config = _base_config()
    mesh = _open_box()
    ckpt_dir = tmp_path / "ckpt"

    apply_pipeline(
        mesh.copy(),
        config,
        checkpoint_dir=ckpt_dir,
        checkpoint_base_key="base-key",
    )

    # Change hole_filling; cleaning must still be reused while hole_filling and smoothing rerun.
    changed = _base_config()
    changed["pipelines"]["mesh_postprocess"]["hole_filling"]["max_boundary_edges"] = 16
    reused: list[str] = []
    started: list[str] = []
    apply_pipeline(
        mesh.copy(),
        changed,
        checkpoint_dir=ckpt_dir,
        checkpoint_base_key="base-key",
        reused_stages=reused,
        stage_changed=started.append,
    )
    assert reused == ["cleaning"]
    assert started == ["hole_filling", "smoothing"]


def test_postprocess_checkpoints_invalidate_on_base_key_change(tmp_path):
    config = _base_config()
    mesh = _open_box()
    ckpt_dir = tmp_path / "ckpt"

    apply_pipeline(
        mesh.copy(),
        config,
        checkpoint_dir=ckpt_dir,
        checkpoint_base_key="base-key-1",
    )

    reused: list[str] = []
    started: list[str] = []
    apply_pipeline(
        mesh.copy(),
        config,
        checkpoint_dir=ckpt_dir,
        checkpoint_base_key="base-key-2",
        reused_stages=reused,
        stage_changed=started.append,
    )
    assert reused == []
    assert started == ["cleaning", "hole_filling", "smoothing"]
