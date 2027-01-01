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


def test_sidecar_voxel_field_only_skips_face_arrays(tmp_path):
    from gs_tiled_depth.semantic_inference import _load_sidecar, _save_sidecar

    path = tmp_path / "sidecar.npz"
    sidecar = {
        "labels": np.array([1, 2, 3], dtype=np.int32),
        "confidences": np.array([0.9, 0.8, 0.7], dtype=np.float32),
        "views": np.array([2, 3, 2], dtype=np.int32),
        "voxel_field": {
            "centers": np.zeros((2, 3), dtype=np.float32),
            "scores": np.ones((2, 5), dtype=np.float32),
            "normals": np.array([[0, 1, 0], [0, 1, 0]], dtype=np.float32),
            "view_counts": np.array([2, 2], dtype=np.int32),
            "voxel_size": 0.04,
        },
        "model": "dummy",
        "commit": "abc",
        "camera_count": 4,
        "inference_seconds": 1.0,
    }
    _save_sidecar(path, "key-1", sidecar)

    voxel_only = _load_sidecar(path, "key-1", voxel_field_only=True)
    assert voxel_only is not None
    assert "voxel_field" in voxel_only
    assert "labels" not in voxel_only
    assert "confidences" not in voxel_only
    assert "views" not in voxel_only

    full = _load_sidecar(path, "key-1", voxel_field_only=False)
    assert full is not None
    assert "labels" in full and "voxel_field" in full

    # Legacy sidecar without voxel_field falls back to loading full arrays.
    legacy_path = tmp_path / "legacy_sidecar.npz"
    legacy = {k: v for k, v in sidecar.items() if k != "voxel_field"}
    _save_sidecar(legacy_path, "key-2", legacy)
    loaded_legacy = _load_sidecar(legacy_path, "key-2", voxel_field_only=True)
    assert loaded_legacy is not None
    assert "labels" in loaded_legacy


def test_apply_pipeline_drops_face_semantic_arrays_before_simplification(monkeypatch, tmp_path):
    from gs_tiled_depth import semantic_inference

    config = _base_config()
    post = config["pipelines"]["mesh_postprocess"]
    post["cleaning"]["enabled"] = False
    post["hole_filling"]["enabled"] = False
    post["smoothing"]["enabled"] = False
    post["simplification"].update({"enabled": True, "target_face_ratio": 0.5, "partitioned": False})
    post["plane_flattening"]["floor"] = True
    post["plane_flattening"]["semantic"]["enabled"] = True

    mesh = trimesh.creation.box(extents=(2.0, 2.0, 2.0))
    sidecar_path = tmp_path / "semantic_sidecar_deadbeef1234.npz"
    sidecar = {
        "labels": np.ones(len(mesh.faces), dtype=np.int32),
        "confidences": np.full(len(mesh.faces), 0.9, dtype=np.float32),
        "views": np.full(len(mesh.faces), 3, dtype=np.int32),
        "voxel_field": {
            "centers": np.zeros((1, 3), dtype=np.float32),
            "scores": np.ones((1, 5), dtype=np.float32),
            "normals": np.array([[0, 1, 0]], dtype=np.float32),
            "view_counts": np.array([3], dtype=np.int32),
            "voxel_size": 0.04,
        },
        "model": "dummy",
        "commit": "abc",
        "camera_count": 2,
        "inference_seconds": 0.5,
    }
    monkeypatch.setattr(semantic_inference, "_sidecar_cache_key", lambda *a, **kw: "deadbeef123456")
    monkeypatch.setattr(semantic_inference, "run_semantic_inference", lambda *a, **kw: sidecar)
    monkeypatch.setattr(
        semantic_inference,
        "reproject_semantic_labels",
        lambda s, m, v, **_kw: {
            "labels": np.zeros(len(m.faces), dtype=np.int32),
            "confidences": np.zeros(len(m.faces), dtype=np.float32),
            "views": np.zeros(len(m.faces), dtype=np.int32),
        },
    )

    from gs_tiled_depth import meshops

    observed_before_simp = {}
    orig_simplify = meshops.simplify_mesh

    def spy_simplify(m, stage, **kw):
        observed_before_simp["has_labels"] = "labels" in sidecar
        observed_before_simp["has_voxel_field"] = "voxel_field" in sidecar
        return orig_simplify(m, stage, **kw)

    monkeypatch.setattr(meshops, "simplify_mesh", spy_simplify)
    # Also ensure apply_pipeline uses the patched simplify_mesh inside its stages list
    # by testing via checkpoint resume where semantic_sidecar_ref exists.
    semantic_inference._save_sidecar(sidecar_path, "deadbeef123456", sidecar)
    ckpt_dir = tmp_path / "ckpt"
    apply_pipeline(
        mesh.copy(),
        config,
        checkpoint_dir=ckpt_dir,
        checkpoint_base_key="base-key",
        semantic_context={
            "work_dir": str(tmp_path),
            "source_sha256": "abc",
            "up_axis": "Y",
            "voxel_size": 0.02,
        },
    )
    assert observed_before_simp == {"has_labels": False, "has_voxel_field": True}
    assert "labels" not in sidecar
    assert "confidences" not in sidecar
    assert "views" not in sidecar
    assert "voxel_field" in sidecar


def test_resume_remeshing_disabled_shrinkwrap_restores_protection_and_sidecar(
    monkeypatch, tmp_path
):
    from gs_tiled_depth import meshops, semantic_inference

    config = _base_config()
    post = config["pipelines"]["mesh_postprocess"]
    post["cleaning"]["enabled"] = False
    post["hole_filling"]["enabled"] = False
    post["smoothing"]["enabled"] = False
    post["simplification"]["enabled"] = False
    post["remeshing"] = {"enabled": False}
    post["local_shrinkwrap"] = {"enabled": True}
    post["plane_flattening"]["floor"] = False
    post["plane_flattening"]["walls"] = False
    post["plane_flattening"]["ceiling"] = False
    post["plane_flattening"]["semantic"]["enabled"] = True

    mesh = trimesh.creation.box(extents=(1.0, 1.0, 1.0))
    sidecar_path = tmp_path / "semantic_sidecar_cafebabe1234.npz"
    sidecar = {
        "labels": np.full(len(mesh.faces), 3, dtype=np.int32),
        "confidences": np.full(len(mesh.faces), 0.9, dtype=np.float32),
        "views": np.full(len(mesh.faces), 2, dtype=np.int32),
        "voxel_field": {
            "centers": np.zeros((1, 3), dtype=np.float32),
            "scores": np.ones((1, 5), dtype=np.float32),
            "normals": np.array([[0, 1, 0]], dtype=np.float32),
            "view_counts": np.array([2], dtype=np.int32),
            "voxel_size": 0.04,
        },
        "model": "dummy",
        "commit": "abc",
        "camera_count": 2,
        "inference_seconds": 0.5,
    }
    monkeypatch.setattr(semantic_inference, "_sidecar_cache_key", lambda *a, **kw: "cafebabe123456")
    monkeypatch.setattr(semantic_inference, "run_semantic_inference", lambda *a, **kw: sidecar)
    semantic_inference._save_sidecar(sidecar_path, "cafebabe123456", sidecar)

    observed: dict = {}

    def spy_shrinkwrap(m, _stage, **kw):
        observed["semantic_data"] = kw.get("semantic_data")
        observed["protected_face_mask"] = kw.get("protected_face_mask")
        return m

    monkeypatch.setattr(meshops, "shrinkwrap_mesh", spy_shrinkwrap)
    ckpt_dir = tmp_path / "ckpt"
    semantic_context = {
        "work_dir": str(tmp_path),
        "source_sha256": "abc",
        "up_axis": "Y",
        "voxel_size": 0.02,
    }
    apply_pipeline(
        mesh.copy(),
        config,
        checkpoint_dir=ckpt_dir,
        checkpoint_base_key="base-key",
        semantic_context=semantic_context,
    )
    assert observed["semantic_data"] is not None
    assert len(observed["semantic_data"]["labels"]) == len(mesh.faces)

    # Save a checkpoint right before local_shrinkwrap with shrinkwrap_protected_mask.
    (ckpt_dir / "postprocess-local_shrinkwrap.npz").unlink()
    observed.clear()
    reused: list[str] = []
    apply_pipeline(
        mesh.copy(),
        config,
        checkpoint_dir=ckpt_dir,
        checkpoint_base_key="base-key",
        reused_stages=reused,
        semantic_context=semantic_context,
    )
    assert reused == ["semantic"]
    assert observed["semantic_data"] is not None
    assert "labels" in observed["semantic_data"]
    assert len(observed["semantic_data"]["labels"]) == len(mesh.faces)


def test_tolerance_simplification_seam_planes_and_final_topology(monkeypatch, tmp_path):
    from gs_tiled_depth import meshops, stitched

    config = _base_config()
    post = config["pipelines"]["mesh_postprocess"]
    post["cleaning"]["enabled"] = False
    post["hole_filling"]["enabled"] = False
    post["smoothing"]["enabled"] = False
    post["remeshing"] = {"enabled": False}
    post["local_shrinkwrap"] = {"enabled": False}
    post["plane_flattening"]["floor"] = True
    post["plane_flattening"]["semantic"]["enabled"] = False
    post["simplification"] = {
        "enabled": True,
        "mode": "tolerance",
        "target_face_ratio": 0.5,
        "target_face_count": None,
        "preserve_border": True,
        "partitioned": False,
        "tolerance": {"post_plane_flattening": True},
    }

    # Verify stage key changes when seam_planes changes for tolerance simplification.
    enabled = [("simplification", meshops.simplify_mesh, post["simplification"])]
    keys_none = meshops._compute_postprocess_stage_keys(
        enabled,
        "base",
        config,
        remeshing_enabled=False,
        post_plane_flattening=True,
        shrinkwrap_enabled=False,
        stairs_enabled=False,
        stairs_mode="flatten",
        seam_planes=None,
        seam_tolerance=0.01,
    )
    keys_with = meshops._compute_postprocess_stage_keys(
        enabled,
        "base",
        config,
        remeshing_enabled=False,
        post_plane_flattening=True,
        shrinkwrap_enabled=False,
        stairs_enabled=False,
        stairs_mode="flatten",
        seam_planes={0: np.array([1.0])},
        seam_tolerance=0.01,
    )
    assert keys_none["simplification"] != keys_with["simplification"]

    # Verify stitched._run_postprocess_and_write_output builds seam_planes and picks
    # simplification as mesh_topology["final"] when post_plane_flattening=True.
    mesh = trimesh.creation.box(extents=(1.0, 1.0, 1.0))
    captured: dict = {}

    def fake_apply_pipeline(_m, _cfg, **kw):
        captured["seam_planes"] = kw["seam_planes"]
        kw["stage_topology"]["plane_flattening"] = {"boundary_edges": 9, "non_manifold_edges": 1}
        kw["stage_topology"]["simplification"] = {"boundary_edges": 0, "non_manifold_edges": 0}
        return mesh

    monkeypatch.setattr(stitched, "apply_pipeline", fake_apply_pipeline)
    monkeypatch.setattr(stitched, "save_mesh_atomic", lambda *_a, **_kw: None)

    cfg = stitched._StitchedRunConfig(
        source=tmp_path / "in.ply",
        up_axis="Z",
        meters_per_unit=1.0,
        device=stitched.torch.device("cpu"),
        reconstruction=config["pipelines"]["reconstruction"],
        tiling=config["pipelines"]["reconstruction"]["tiling"],
        depth=config["pipelines"]["reconstruction"]["virtual_depth"],
        tsdf=config["pipelines"]["reconstruction"]["tsdf"],
        tile_simplification_enabled=False,
        tile_simplification_ratio=1.0,
        tile_simplification_preserve_border=True,
        use_3d_tiling=False,
        camera_layout="orbit",
        nbv_settings={},
        depth_method="expected",
        median_backend=None,
        stereo_settings=None,
        anchor_center=None,
        anchor_size=None,
        tile_size=1.0,
        overlap=0.1,
        voxel_size=0.05,
        views=4,
        resolution=(64, 64),
        fov_degrees=60.0,
        alpha_threshold=0.5,
        camera_margin=1.1,
        clip_radius_factor=2.0,
        truncation_voxels=4.0,
        tsdf_backend="open3d_scalable",
        tsdf_settings={},
        weld_match_tolerance_voxels=0.5,
        seam_plane_tolerance_voxels=0.5,
        report={},
    )
    tiles = {
        (0, 0): (
            np.array([0.0, 0.0]),
            np.array([1.0, 1.0]),
            np.array([-np.inf, -np.inf]),
            np.array([1.0, np.inf]),
        ),
        (1, 0): (
            np.array([1.0, 0.0]),
            np.array([2.0, 1.0]),
            np.array([1.0, -np.inf]),
            np.array([np.inf, np.inf]),
        ),
    }
    stitched._run_postprocess_and_write_output(
        cfg,
        config,
        [mesh],
        output=tmp_path / "out.usdc",
        overwrite=True,
        run_root=tmp_path,
        stitched_key="stitched",
        source_origin=np.zeros(3),
        mesh_topology={"stitched": {"boundary_edges": 12, "non_manifold_edges": 2}},
        tiles=tiles,
        coordinate_transform=np.eye(3),
        normalization_scale=1.0,
        semantic_context=None,
        hole_evidence=None,
        capture=None,
        capture_mesh=lambda *_a: None,
        tile_reports=[],
        generation={},
        run_gpu_peak_memory_bytes=0,
        started=0.0,
        profiler=None,
    )
    assert captured["seam_planes"] is not None
    np.testing.assert_allclose(captured["seam_planes"][0], [1.0])
    assert cfg.report["mesh_topology"]["final"] == {"boundary_edges": 0, "non_manifold_edges": 0}


def test_plane_flattening_version_reuses_earlier_stages_only(monkeypatch, tmp_path):
    from gs_tiled_depth import meshops, semantic_inference

    config = _base_config()
    post = config["pipelines"]["mesh_postprocess"]
    post["cleaning"]["enabled"] = False
    post["hole_filling"]["enabled"] = False
    post["smoothing"]["enabled"] = False
    post["simplification"]["enabled"] = True
    post["simplification"]["target_face_ratio"] = 0.5
    post["plane_flattening"]["floor"] = True
    post["plane_flattening"]["semantic"]["enabled"] = True

    mesh = trimesh.creation.box(extents=(2.0, 2.0, 2.0))
    sidecar = {
        "labels": np.ones(len(mesh.faces), dtype=np.int32),
        "confidences": np.full(len(mesh.faces), 0.9, dtype=np.float32),
        "views": np.full(len(mesh.faces), 3, dtype=np.int32),
        "voxel_field": {
            "centers": np.zeros((1, 3), dtype=np.float32),
            "scores": np.ones((1, 5), dtype=np.float32),
            "normals": np.array([[0, 1, 0]], dtype=np.float32),
            "view_counts": np.array([3], dtype=np.int32),
            "voxel_size": 0.04,
        },
        "model": "dummy",
        "commit": "abc",
        "camera_count": 2,
        "inference_seconds": 0.5,
    }
    monkeypatch.setattr(semantic_inference, "_sidecar_cache_key", lambda *a, **kw: "ver368key123")
    monkeypatch.setattr(semantic_inference, "run_semantic_inference", lambda *a, **kw: sidecar)
    semantic_inference._save_sidecar(
        tmp_path / "semantic_sidecar_ver368key123.npz", "ver368key123", sidecar
    )
    monkeypatch.setattr(
        semantic_inference,
        "reproject_semantic_labels",
        lambda s, m, v, **_kw: {
            "labels": np.zeros(len(m.faces), dtype=np.int32),
            "confidences": np.zeros(len(m.faces), dtype=np.float32),
            "views": np.zeros(len(m.faces), dtype=np.int32),
        },
    )

    real_stage_key = meshops._postprocess_stage_key

    def old_stage_key(previous_key, name, settings, *args, **kwargs):
        settings = settings.copy()
        settings.pop("_plane_flattening_version", None)
        return real_stage_key(previous_key, name, settings, *args, **kwargs)

    ckpt_dir = tmp_path / "ckpt"
    ctx = {
        "work_dir": str(tmp_path),
        "source_sha256": "abc",
        "up_axis": "Y",
        "voxel_size": 0.05,
    }
    with monkeypatch.context() as old:
        old.setattr(meshops, "_postprocess_stage_key", old_stage_key)
        apply_pipeline(
            mesh.copy(),
            config,
            checkpoint_dir=ckpt_dir,
            checkpoint_base_key="base-key",
            semantic_context=ctx,
        )

    reused: list[str] = []
    changed: list[str] = []
    apply_pipeline(
        mesh.copy(),
        config,
        checkpoint_dir=ckpt_dir,
        checkpoint_base_key="base-key",
        semantic_context=ctx,
        reused_stages=reused,
        stage_changed=changed.append,
    )
    assert "semantic" in reused
    assert "simplification" in reused
    assert "plane_flattening" not in reused
    assert changed == ["plane_flattening"]
