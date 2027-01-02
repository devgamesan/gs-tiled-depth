from pathlib import Path

import numpy as np
import pytest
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
        working_up_axis="Z",
        output_up_axis="Z",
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


def _dummy_sidecar(n_faces: int, label_value: int = 3) -> dict:
    return {
        "labels": np.full(n_faces, label_value, dtype=np.int32),
        "confidences": np.full(n_faces, 0.9, dtype=np.float32),
        "views": np.full(n_faces, 2, dtype=np.int32),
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


def _two_part_mesh() -> trimesh.Trimesh:
    a = trimesh.creation.box(extents=(1.0, 1.0, 1.0))
    a = a.subdivide()
    b = trimesh.creation.box(extents=(1.0, 1.0, 1.0))
    b.apply_translation([5.0, 0.0, 0.0])
    return trimesh.Trimesh(
        vertices=np.vstack((a.vertices, b.vertices)),
        faces=np.vstack((a.faces, b.faces + len(a.vertices))),
        process=False,
    )


@pytest.mark.parametrize("downstream", ["remeshing", "local_shrinkwrap"])
@pytest.mark.parametrize("fallback", [False, True])
def test_scratch_protected_ratio_simplification_handoff_and_fallback(
    monkeypatch, tmp_path, downstream: str, fallback: bool
):
    from gs_tiled_depth import adaptive_remeshing, meshops, semantic_inference, stair_flattening

    case_dir = tmp_path / f"{downstream}_{'fb' if fallback else 'ok'}"
    ckpt_dir = case_dir / "ckpt"
    case_dir.mkdir(parents=True)
    config = _base_config()
    post = config["pipelines"]["mesh_postprocess"]
    post["cleaning"]["enabled"] = False
    post["hole_filling"]["enabled"] = False
    post["smoothing"]["enabled"] = False
    post["simplification"] = {
        "enabled": True,
        "mode": "ratio",
        "target_face_ratio": 0.5,
        "target_face_count": None,
        "preserve_border": True,
        "partitioned": False,
    }
    post["plane_flattening"]["floor"] = False
    post["plane_flattening"]["stairs"] = True
    post["plane_flattening"]["stairs_mode"] = "flatten"
    post["plane_flattening"]["semantic"]["enabled"] = True
    post["remeshing"] = {"enabled": downstream == "remeshing"}
    post["local_shrinkwrap"] = {"enabled": downstream == "local_shrinkwrap"}

    mesh = _two_part_mesh()
    sidecar_key = f"s378{downstream[0]}{int(fallback)}123456"
    sidecar = _dummy_sidecar(len(mesh.faces), label_value=0)
    # Mark only the second separated component as stairs.
    sidecar["labels"][-12:] = 3
    sidecar["confidences"][-12:] = 0.9
    monkeypatch.setattr(semantic_inference, "_sidecar_cache_key", lambda *a, **kw: sidecar_key)
    monkeypatch.setattr(
        semantic_inference, "run_semantic_inference", lambda *a, **kw: dict(sidecar)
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
    semantic_inference._save_sidecar(
        case_dir / f"semantic_sidecar_{sidecar_key[:12]}.npz", sidecar_key, sidecar
    )

    orig_protected = meshops._simplify_with_protected_faces

    def fake_protected(m, stage, mask, **kw):
        if fallback:
            # Simulate scratch-backed fallback keeping input untouched.
            kw["metrics"].update(
                input_faces=len(m.faces),
                output_faces=len(m.faces),
                protected_faces=int(np.count_nonzero(mask)),
                kept_input=True,
                fallback_reason="forced_test_fallback",
            )
            return m
        out = orig_protected(m, stage, mask, **kw)
        # Ensure previous mesh arrays are cleared like consume_input=True.
        m.vertices = np.empty((0, 3), dtype=np.float64)
        m.faces = np.empty((0, 3), dtype=np.int64)
        return out

    monkeypatch.setattr(meshops, "_simplify_with_protected_faces", fake_protected)

    observed_cont: list[np.ndarray | None] = []
    observed_res: list[np.ndarray | None] = []

    def make_spy(bucket: list[np.ndarray | None]):
        def spy(m, _stage, **kw):
            pm = kw.get("protected_face_mask")
            bucket.append(None if pm is None else np.asarray(pm, dtype=bool).copy())
            return m

        return spy

    target_mod = adaptive_remeshing if downstream == "remeshing" else meshops
    target_attr = "adaptive_remesh" if downstream == "remeshing" else "shrinkwrap_mesh"
    monkeypatch.setattr(target_mod, target_attr, make_spy(observed_cont))
    monkeypatch.setattr(
        stair_flattening,
        "flatten_stairs",
        lambda m, *_a, **_kw: (m, np.asarray(sidecar["labels"] == 3, dtype=bool)),
    )

    ctx = {
        "work_dir": str(case_dir),
        "source_sha256": "abc",
        "up_axis": "Y",
        "voxel_size": 0.05,
    }
    apply_pipeline(
        None,
        config,
        mesh_source=lambda: mesh.copy(),
        scratch_dir=case_dir,
        checkpoint_dir=ckpt_dir,
        checkpoint_base_key="base-key",
        semantic_context=ctx,
    )

    assert len(observed_cont) == 1
    cont_mask = observed_cont[0]
    assert cont_mask is not None
    assert np.any(cont_mask)
    if fallback:
        np.testing.assert_array_equal(cont_mask, sidecar["labels"] == 3)
    else:
        expected_tail = np.zeros(len(cont_mask), dtype=bool)
        expected_tail[-12:] = True
        np.testing.assert_array_equal(cont_mask, expected_tail)

    # Remove downstream checkpoint and verify resumed mask matches exactly.
    (ckpt_dir / f"postprocess-{downstream}.npz").unlink()
    monkeypatch.setattr(target_mod, target_attr, make_spy(observed_res))
    reused: list[str] = []
    apply_pipeline(
        None,
        config,
        mesh_source=lambda: mesh.copy(),
        scratch_dir=case_dir,
        checkpoint_dir=ckpt_dir,
        checkpoint_base_key="base-key",
        semantic_context=ctx,
        reused_stages=reused,
    )
    assert "simplification" in reused
    assert len(observed_res) == 1
    assert observed_res[0] is not None
    np.testing.assert_array_equal(observed_res[0], cont_mask)
    assert int(np.count_nonzero(cont_mask)) == 12


def test_resume_after_planar_floor_preserves_semantic_veto(monkeypatch, tmp_path):
    from gs_tiled_depth import local_shrinkwrap as lsw
    from gs_tiled_depth import meshops, semantic_inference

    config = _base_config()
    post = config["pipelines"]["mesh_postprocess"]
    post["cleaning"]["enabled"] = False
    post["hole_filling"]["enabled"] = False
    post["smoothing"]["enabled"] = False
    post["simplification"]["enabled"] = False
    post["remeshing"] = {"enabled": False}
    post["plane_flattening"]["floor"] = True
    post["plane_flattening"]["floor_mode"] = "planar"
    post["plane_flattening"]["semantic"]["enabled"] = True
    post["local_shrinkwrap"] = {
        "enabled": True,
        "protect_structural": True,
        "auto_propose_candidates": False,
        "component_ids": [0],
    }

    mesh = trimesh.creation.box(extents=(1.0, 1.0, 1.0))
    sidecar = _dummy_sidecar(len(mesh.faces), label_value=3)
    monkeypatch.setattr(semantic_inference, "_sidecar_cache_key", lambda *a, **kw: "pfswveto12345")
    monkeypatch.setattr(semantic_inference, "run_semantic_inference", lambda *a, **kw: sidecar)
    semantic_inference._save_sidecar(
        tmp_path / "semantic_sidecar_pfswveto1234.npz", "pfswveto12345", sidecar
    )
    # Keep mesh face count/order identical in plane_flattening.
    monkeypatch.setattr(meshops, "flatten_mesh_planes", lambda m, *_a, **_kw: m)

    ctx = {
        "work_dir": str(tmp_path),
        "source_sha256": "abc",
        "up_axis": "Y",
        "voxel_size": 0.05,
    }
    ckpt_dir = tmp_path / "ckpt"
    cont_metrics: dict = {}
    apply_pipeline(
        mesh.copy(),
        config,
        checkpoint_dir=ckpt_dir,
        checkpoint_base_key="base-key",
        semantic_context=ctx,
        stage_metrics=cont_metrics,
    )
    assert cont_metrics["local_shrinkwrap"]["vetoed_regions"] == 1
    assert cont_metrics["local_shrinkwrap"]["regions"][0]["reason"] == "protected_stair_semantic"

    (ckpt_dir / "postprocess-local_shrinkwrap.npz").unlink()
    res_metrics: dict = {}
    reused: list[str] = []
    # Spy on shrinkwrap_mesh directly to confirm semantic labels are identical.
    seen_labels: list[np.ndarray | None] = []
    orig_sw = lsw.shrinkwrap_mesh

    def spy_sw(m, st, **kw):
        sd = kw.get("semantic_data")
        seen_labels.append(None if sd is None else np.asarray(sd["labels"]).copy())
        return orig_sw(m, st, **kw)

    monkeypatch.setattr(meshops, "shrinkwrap_mesh", spy_sw)
    apply_pipeline(
        mesh.copy(),
        config,
        checkpoint_dir=ckpt_dir,
        checkpoint_base_key="base-key",
        semantic_context=ctx,
        reused_stages=reused,
        stage_metrics=res_metrics,
    )
    assert reused == ["semantic", "plane_flattening"]
    assert seen_labels[0] is not None
    np.testing.assert_array_equal(seen_labels[0], sidecar["labels"])
    assert res_metrics["local_shrinkwrap"]["vetoed_regions"] == 1
    assert res_metrics["local_shrinkwrap"]["regions"][0]["reason"] == "protected_stair_semantic"


def test_enable_shrinkwrap_on_existing_workdir_reuses_prefix_and_invalidates_downstream(
    monkeypatch, tmp_path
):
    from gs_tiled_depth import semantic_inference

    config = _base_config()
    post = config["pipelines"]["mesh_postprocess"]
    post["cleaning"]["enabled"] = True
    post["hole_filling"]["enabled"] = False
    post["smoothing"]["enabled"] = False
    post["simplification"]["enabled"] = True
    post["simplification"]["mode"] = "ratio"
    post["simplification"]["target_face_ratio"] = 0.8
    post["plane_flattening"]["floor"] = True
    post["plane_flattening"]["semantic"]["enabled"] = True
    post["local_shrinkwrap"] = {"enabled": False}

    mesh = trimesh.creation.box(extents=(2.0, 2.0, 2.0))
    sidecar = _dummy_sidecar(len(mesh.faces), label_value=1)
    monkeypatch.setattr(semantic_inference, "_sidecar_cache_key", lambda *a, **kw: "swenable12345")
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
    semantic_inference._save_sidecar(
        tmp_path / "semantic_sidecar_swenable1234.npz", "swenable12345", sidecar
    )
    ctx = {
        "work_dir": str(tmp_path),
        "source_sha256": "abc",
        "up_axis": "Y",
        "voxel_size": 0.05,
    }
    ckpt_dir = tmp_path / "ckpt"
    apply_pipeline(
        mesh.copy(),
        config,
        checkpoint_dir=ckpt_dir,
        checkpoint_base_key="base-key",
        semantic_context=ctx,
    )

    # Enable shrinkwrap on the existing workdir.
    config2 = _base_config()
    post2 = config2["pipelines"]["mesh_postprocess"]
    post2["cleaning"]["enabled"] = True
    post2["hole_filling"]["enabled"] = False
    post2["smoothing"]["enabled"] = False
    post2["simplification"]["enabled"] = True
    post2["simplification"]["mode"] = "ratio"
    post2["simplification"]["target_face_ratio"] = 0.8
    post2["plane_flattening"]["floor"] = True
    post2["plane_flattening"]["semantic"]["enabled"] = True
    post2["local_shrinkwrap"] = {"enabled": True, "auto_propose_candidates": False}

    reused: list[str] = []
    started: list[str] = []
    apply_pipeline(
        mesh.copy(),
        config2,
        checkpoint_dir=ckpt_dir,
        checkpoint_base_key="base-key",
        semantic_context=ctx,
        reused_stages=reused,
        stage_changed=started.append,
    )
    assert reused == ["cleaning"]
    assert started == ["semantic", "simplification", "plane_flattening", "local_shrinkwrap"]


def test_missing_sidecar_on_resume_falls_back_to_usable_prefix(monkeypatch, tmp_path):
    from gs_tiled_depth import semantic_inference

    config = _base_config()
    post = config["pipelines"]["mesh_postprocess"]
    post["cleaning"]["enabled"] = True
    post["hole_filling"]["enabled"] = False
    post["smoothing"]["enabled"] = False
    post["simplification"]["enabled"] = False
    post["plane_flattening"]["floor"] = True
    post["plane_flattening"]["semantic"]["enabled"] = True

    mesh = trimesh.creation.box(extents=(1.0, 1.0, 1.0))
    sidecar_key = "misssidecar1234"
    sidecar_path = tmp_path / f"semantic_sidecar_{sidecar_key[:12]}.npz"
    sidecar = _dummy_sidecar(len(mesh.faces), label_value=1)
    monkeypatch.setattr(semantic_inference, "_sidecar_cache_key", lambda *a, **kw: sidecar_key)
    monkeypatch.setattr(semantic_inference, "run_semantic_inference", lambda *a, **kw: sidecar)
    semantic_inference._save_sidecar(sidecar_path, sidecar_key, sidecar)

    ctx = {
        "work_dir": str(tmp_path),
        "source_sha256": "abc",
        "up_axis": "Y",
        "voxel_size": 0.05,
    }
    ckpt_dir = tmp_path / "ckpt"
    apply_pipeline(
        mesh.copy(),
        config,
        checkpoint_dir=ckpt_dir,
        checkpoint_base_key="base-key",
        semantic_context=ctx,
    )

    # Simulate interrupted plane_flattening with missing sidecar cache.
    (ckpt_dir / "postprocess-plane_flattening.npz").unlink()
    sidecar_path.unlink()

    reused: list[str] = []
    started: list[str] = []
    apply_pipeline(
        mesh.copy(),
        config,
        checkpoint_dir=ckpt_dir,
        checkpoint_base_key="base-key",
        semantic_context=ctx,
        reused_stages=reused,
        stage_changed=started.append,
    )
    assert reused == ["cleaning"]
    assert started == ["semantic", "plane_flattening"]


def test_voxel_only_remeshing_resume_reprojects_once(monkeypatch, tmp_path):
    from gs_tiled_depth import adaptive_remeshing, meshops, semantic_inference

    config = _base_config()
    post = config["pipelines"]["mesh_postprocess"]
    post["cleaning"]["enabled"] = False
    post["hole_filling"]["enabled"] = False
    post["smoothing"]["enabled"] = False
    post["simplification"]["enabled"] = False
    post["plane_flattening"]["floor"] = False
    post["plane_flattening"]["semantic"]["enabled"] = True
    post["remeshing"] = {"enabled": True}
    post["local_shrinkwrap"] = {"enabled": True, "auto_propose_candidates": False}

    mesh = trimesh.creation.box(extents=(1.0, 1.0, 1.0))
    sidecar_key = "voxonlyremesh12"
    sidecar_path = tmp_path / f"semantic_sidecar_{sidecar_key[:12]}.npz"
    sidecar = _dummy_sidecar(len(mesh.faces), label_value=1)
    monkeypatch.setattr(semantic_inference, "_sidecar_cache_key", lambda *a, **kw: sidecar_key)
    monkeypatch.setattr(semantic_inference, "run_semantic_inference", lambda *a, **kw: sidecar)
    semantic_inference._save_sidecar(sidecar_path, sidecar_key, sidecar)

    # Make remeshing change connectivity so semantic_face_order_valid becomes False.
    monkeypatch.setattr(adaptive_remeshing, "adaptive_remesh", lambda m, *_a, **_kw: m.subdivide())
    monkeypatch.setattr(meshops, "shrinkwrap_mesh", lambda m, *_a, **_kw: m)

    reproj_calls = {"n": 0}

    def count_reproj(s, m, v, **_kw):
        reproj_calls["n"] += 1
        return {
            "labels": np.zeros(len(m.faces), dtype=np.int32),
            "confidences": np.zeros(len(m.faces), dtype=np.float32),
            "views": np.zeros(len(m.faces), dtype=np.int32),
        }

    monkeypatch.setattr(semantic_inference, "reproject_semantic_labels", count_reproj)

    ctx = {
        "work_dir": str(tmp_path),
        "source_sha256": "abc",
        "up_axis": "Y",
        "voxel_size": 0.05,
    }
    ckpt_dir = tmp_path / "ckpt"
    apply_pipeline(
        mesh.copy(),
        config,
        checkpoint_dir=ckpt_dir,
        checkpoint_base_key="base-key",
        semantic_context=ctx,
    )

    (ckpt_dir / "postprocess-local_shrinkwrap.npz").unlink()
    reproj_calls["n"] = 0
    reused: list[str] = []
    apply_pipeline(
        mesh.copy(),
        config,
        checkpoint_dir=ckpt_dir,
        checkpoint_base_key="base-key",
        semantic_context=ctx,
        reused_stages=reused,
    )
    assert reused == ["semantic", "remeshing"]
    assert reproj_calls["n"] == 1


def test_evidence_lazy_skip_on_full_reuse_and_released_after_last_consumer(monkeypatch, tmp_path):
    import gc
    import weakref

    from gs_tiled_depth import meshops

    class TrackableDict(dict):
        pass

    config = _base_config()
    mesh = _open_box()
    ckpt_dir = tmp_path / "ckpt"

    built = {"n": 0}
    ev_ref_holder: list[weakref.ReferenceType[TrackableDict]] = []
    alive_at_smoothing: list[bool] = []

    orig_smooth = meshops.smooth_mesh

    def spy_smooth(m, stage, **kw):
        gc.collect()
        alive_at_smoothing.append(ev_ref_holder[-1]() is not None)
        return orig_smooth(m, stage, **kw)

    monkeypatch.setattr(meshops, "smooth_mesh", spy_smooth)

    def make_evidence():
        built["n"] += 1
        d = TrackableDict(positions=np.zeros((10, 3), dtype=np.float32), tolerance=0.05)
        ev_ref_holder.append(weakref.ref(d))
        return d

    apply_pipeline(
        mesh.copy(),
        config,
        checkpoint_dir=ckpt_dir,
        checkpoint_base_key="base-key",
        evidence_source=make_evidence,
    )
    assert built["n"] == 1
    assert alive_at_smoothing == [False]

    # Full cache hit must skip building evidence entirely.
    built["n"] = 0
    reused: list[str] = []
    apply_pipeline(
        mesh.copy(),
        config,
        checkpoint_dir=ckpt_dir,
        checkpoint_base_key="base-key",
        evidence_source=make_evidence,
        reused_stages=reused,
    )
    assert reused == ["cleaning", "hole_filling", "smoothing"]
    assert built["n"] == 0


def test_tolerance_simplification_key_invalidates_previous_geometry():
    from gs_tiled_depth import meshops

    config = _base_config()
    simplification = config["pipelines"]["mesh_postprocess"]["simplification"]
    simplification.update(
        enabled=True,
        mode="tolerance",
        target_face_ratio=0.5,
        target_face_count=None,
        preserve_border=True,
        partitioned=False,
    )
    enabled = [("simplification", meshops.simplify_mesh, simplification)]
    current = meshops._compute_postprocess_stage_keys(
        enabled,
        "base",
        config,
        remeshing_enabled=False,
        post_plane_flattening=False,
        shrinkwrap_enabled=False,
        stairs_enabled=False,
        stairs_mode="flatten",
        seam_planes=None,
        seam_tolerance=0.0,
    )["simplification"]
    legacy_settings = {
        **simplification,
        "_meters_per_unit": float(config["scene"]["meters_per_unit"]),
        "_up_axis": config["scene"]["up_axis"],
    }
    legacy = meshops._postprocess_stage_key(
        "base", "simplification", legacy_settings, config, stairs_enabled=False
    )

    assert current != legacy


def test_smoothing_version_reuses_earlier_stages_only(monkeypatch, tmp_path):
    from gs_tiled_depth import meshops

    config = _base_config()
    post = config["pipelines"]["mesh_postprocess"]
    post["cleaning"]["enabled"] = True
    post["hole_filling"]["enabled"] = True
    post["smoothing"]["enabled"] = True
    post["smoothing"]["iterations"] = 1
    post["smoothing"]["backend"] = "cpu"
    post["simplification"]["enabled"] = True
    post["simplification"]["target_face_ratio"] = 0.5
    post["plane_flattening"]["floor"] = False
    post["plane_flattening"]["semantic"]["enabled"] = False

    mesh = trimesh.creation.icosphere(subdivisions=2)
    real_stage_key = meshops._postprocess_stage_key

    def old_stage_key(previous_key, name, settings, *args, **kwargs):
        settings = settings.copy()
        settings.pop("_smoothing_version", None)
        return real_stage_key(previous_key, name, settings, *args, **kwargs)

    ckpt_dir = tmp_path / "ckpt"
    with monkeypatch.context() as old:
        old.setattr(meshops, "_postprocess_stage_key", old_stage_key)
        apply_pipeline(
            mesh.copy(),
            config,
            checkpoint_dir=ckpt_dir,
            checkpoint_base_key="base-key",
        )

    reused: list[str] = []
    changed: list[str] = []
    apply_pipeline(
        mesh.copy(),
        config,
        checkpoint_dir=ckpt_dir,
        checkpoint_base_key="base-key",
        reused_stages=reused,
        stage_changed=changed.append,
    )
    assert "cleaning" in reused
    assert "hole_filling" in reused
    assert "smoothing" not in reused
    assert "simplification" not in reused
    assert changed == ["smoothing", "simplification"]
