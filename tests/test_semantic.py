"""Unit tests for opt-in semantic postprocessing, veto, and stair flattening."""

from __future__ import annotations

import copy
import sys
from pathlib import Path

import numpy as np
import pytest
import trimesh
import yaml

from gs_tiled_depth.config import load_config
from gs_tiled_depth.mesh_plane_flattening import flatten_mesh_planes
from gs_tiled_depth.meshops import apply_pipeline
from gs_tiled_depth.semantic_inference import (
    FLOOR_ID,
    OBSTACLE_ID,
    STAIRS_ID,
    UNKNOWN_ID,
    WALL_ID,
    _aggregate_multiview_voxel_field,
    _auto_surface_cameras,
    _import_semantic_dependencies,
    _indoor_freespace_cameras,
    _load_sidecar,
    _occupied_surface_cells,
    _save_sidecar,
    _sidecar_cache_key,
    _transfer_multiview,
    _VoxelFieldAccumulator,
    map_label_to_coarse,
    reproject_semantic_labels,
    run_semantic_inference,
)
from gs_tiled_depth.stair_flattening import flatten_stairs

REPO_ROOT = Path(__file__).resolve().parents[1]
SAMPLE_INDOOR = REPO_ROOT / "pipeline_config.indoor.sample.yaml"


def _make_grid_plane(
    nx: int = 20,
    nz: int = 20,
    step: float = 0.2,
    y_val: float = 0.0,
    *,
    up_normal: bool = True,
    noise_amp: float = 0.0,
) -> trimesh.Trimesh:
    rng = np.random.default_rng(7)
    xs = np.linspace(-0.5 * (nx - 1) * step, 0.5 * (nx - 1) * step, nx)
    zs = np.linspace(-0.5 * (nz - 1) * step, 0.5 * (nz - 1) * step, nz)
    gx, gz = np.meshgrid(xs, zs, indexing="ij")
    gy = np.full_like(gx, y_val)
    if noise_amp > 0:
        gy = gy + rng.uniform(-noise_amp, noise_amp, size=gy.shape)
    verts = np.column_stack((gx.ravel(), gy.ravel(), gz.ravel()))
    faces = []
    for i in range(nx - 1):
        for j in range(nz - 1):
            a = i * nz + j
            b = (i + 1) * nz + j
            c = (i + 1) * nz + (j + 1)
            d = i * nz + (j + 1)
            if up_normal:
                faces.append((a, d, c))
                faces.append((a, c, b))
            else:
                faces.append((a, c, d))
                faces.append((a, b, c))
    return trimesh.Trimesh(vertices=verts, faces=np.asarray(faces, dtype=np.int64), process=False)


def _make_staircase(
    steps: int = 4,
    rise: float = 0.18,
    run: float = 0.30,
    width: float = 1.0,
    nx_per_tread: int = 6,
    nz_width: int = 10,
    *,
    up_axis: str = "Y",
    noise_amp: float = 0.015,
) -> tuple[trimesh.Trimesh, np.ndarray]:
    """Build a watertight-ish connected stair mesh (treads + risers) in Y-up or Z-up."""
    rng = np.random.default_rng(42)
    profile_x = []
    profile_y = []
    tread_seg_flags = []
    for s in range(steps):
        y = s * rise
        x0 = s * run
        xs = np.linspace(x0, x0 + run, nx_per_tread + 1)
        for k, xv in enumerate(xs):
            profile_x.append(xv)
            yv = y + (rng.uniform(-noise_amp, noise_amp) if 0 < k < len(xs) - 1 else 0.0)
            profile_y.append(yv)
            if k < len(xs) - 1:
                tread_seg_flags.append(True)
        if s < steps - 1:
            # Riser segment up to next tread
            tread_seg_flags.append(False)

    px = np.asarray(profile_x, dtype=np.float64)
    py = np.asarray(profile_y, dtype=np.float64)
    zs = np.linspace(-0.5 * width, 0.5 * width, nz_width)
    n_p = len(px)
    verts = []
    for i in range(n_p):
        for j in range(nz_width):
            yv = py[i]
            if noise_amp > 0 and 0 < j < nz_width - 1:
                yv += float(rng.uniform(-noise_amp * 0.5, noise_amp * 0.5))
            verts.append((px[i], yv, zs[j]))
    verts_arr = np.asarray(verts, dtype=np.float64)
    faces = []
    is_tread = []
    for i in range(n_p - 1):
        for j in range(nz_width - 1):
            a = i * nz_width + j
            b = (i + 1) * nz_width + j
            c = (i + 1) * nz_width + (j + 1)
            d = i * nz_width + (j + 1)
            faces.append((a, d, c))
            faces.append((a, c, b))
            is_tread.append(tread_seg_flags[i])
            is_tread.append(tread_seg_flags[i])
    faces_arr = np.asarray(faces, dtype=np.int64)
    if up_axis == "Z":
        # Rotate Y-up to Z-up: (x, y, z) -> (z, x, y) matches [1, 2, 0] permutation
        verts_arr = verts_arr[:, [2, 0, 1]]
    return (
        trimesh.Trimesh(vertices=verts_arr, faces=faces_arr, process=False),
        np.asarray(is_tread, dtype=bool),
    )


def _sidecar_for_labels(
    mesh: trimesh.Trimesh, labels: np.ndarray, conf: float = 0.9, views: int = 3
):
    n = len(mesh.faces)
    probs = np.zeros((n, 5), dtype=np.float32)
    probs[np.arange(n), labels] = conf
    return {
        "labels": np.asarray(labels, dtype=np.int32),
        "confidences": np.full(n, conf, dtype=np.float32),
        "views": np.full(n, views, dtype=np.int32),
        "probs": probs,
        "face_centroids": np.asarray(mesh.triangles_center, dtype=np.float32),
        "model": "mock-model",
        "commit": "mock-sha",
        "camera_count": 4,
        "inference_seconds": 0.01,
        "cache_reused": False,
    }


def test_config_semantic_defaults_when_omitted(tmp_path: Path):
    cfg = yaml.safe_load(SAMPLE_INDOOR.read_text(encoding="utf-8"))
    pf = cfg["pipelines"]["mesh_postprocess"]["plane_flattening"]
    pf.pop("stairs", None)
    pf.pop("semantic", None)
    cfg_path = tmp_path / "no_semantic.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")

    loaded = load_config(cfg_path)
    loaded_pf = loaded["pipelines"]["mesh_postprocess"]["plane_flattening"]
    assert loaded_pf["stairs"] is False
    sem = loaded_pf["semantic"]
    assert sem["enabled"] is False
    assert sem["model"] == "tue-mps/coco_panoptic_eomt_small_640_2x"
    assert sem["camera_mode"] == "combined"
    assert sem["floor_veto"] is True
    assert sem["ceiling_veto"] is True
    assert sem["min_confidence"] == 0.5
    assert sem["min_views"] == 2


def test_sample_configs_enable_semantic_and_stairs():
    for name in ("pipeline_config.indoor.sample.yaml", "pipeline_config.outdoor.sample.yaml"):
        loaded = load_config(REPO_ROOT / name)
        pf = loaded["pipelines"]["mesh_postprocess"]["plane_flattening"]
        assert pf["floor"] is True
        assert pf["stairs"] is True
        assert pf["semantic"]["enabled"] is True


def test_config_stairs_requires_semantic_enabled(tmp_path: Path):
    cfg = yaml.safe_load(SAMPLE_INDOOR.read_text(encoding="utf-8"))
    pf = cfg["pipelines"]["mesh_postprocess"]["plane_flattening"]
    pf["stairs"] = True
    pf["semantic"]["enabled"] = False
    cfg_path = tmp_path / "bad_stairs.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")

    with pytest.raises(ValueError, match="plane_flattening.stairs requires"):
        load_config(cfg_path)


@pytest.mark.parametrize(
    ("mutator", "match"),
    [
        (lambda s: s.__setitem__("camera_mode", "invalid"), "camera_mode"),
        (lambda s: s.__setitem__("min_confidence", 1.5), "min_confidence"),
        (lambda s: s.__setitem__("min_views", 0), "min_views"),
        (lambda s: s.__setitem__("model", "  "), "semantic.model"),
        (lambda s: s.__setitem__("unknown_key", True), "unknown setting"),
    ],
)
def test_config_semantic_rejects_invalid_values(tmp_path: Path, mutator, match: str):
    cfg = yaml.safe_load(SAMPLE_INDOOR.read_text(encoding="utf-8"))
    mutator(cfg["pipelines"]["mesh_postprocess"]["plane_flattening"]["semantic"])
    cfg_path = tmp_path / "bad_semantic.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")

    with pytest.raises(ValueError, match=match):
        load_config(cfg_path)


def test_map_label_to_coarse():
    assert map_label_to_coarse("floor, flooring") == FLOOR_ID
    assert map_label_to_coarse("pavement-merged") == FLOOR_ID
    assert map_label_to_coarse("stairs") == STAIRS_ID
    assert map_label_to_coarse("stairway, staircase") == STAIRS_ID
    assert map_label_to_coarse("wall-brick") == WALL_ID
    assert map_label_to_coarse("ceiling") == WALL_ID
    assert map_label_to_coarse("car") == OBSTACLE_ID
    assert map_label_to_coarse("sky") == UNKNOWN_ID
    assert map_label_to_coarse("floor lamp") == OBSTACLE_ID


def test_missing_optional_dependencies_raises_clear_error(monkeypatch):
    monkeypatch.setitem(sys.modules, "transformers", None)
    with pytest.raises(RuntimeError, match="uv sync --locked"):
        _import_semantic_dependencies()


def test_disabled_semantic_matches_omitted_output():
    cfg_disabled = load_config(SAMPLE_INDOOR)
    cfg_disabled["pipelines"]["mesh_postprocess"]["hole_filling"]["enabled"] = False
    cfg_disabled["pipelines"]["mesh_postprocess"]["simplification"]["enabled"] = False
    cfg_disabled["pipelines"]["mesh_postprocess"]["plane_flattening"]["stairs"] = False
    cfg_disabled["pipelines"]["mesh_postprocess"]["plane_flattening"]["semantic"]["enabled"] = False

    cfg_omitted = copy.deepcopy(cfg_disabled)
    cfg_omitted["pipelines"]["mesh_postprocess"]["plane_flattening"].pop("stairs")
    cfg_omitted["pipelines"]["mesh_postprocess"]["plane_flattening"].pop("semantic")

    mesh = _make_grid_plane(nx=12, nz=12, step=0.25, noise_amp=0.01)
    out_disabled = apply_pipeline(mesh.copy(), cfg_disabled)
    out_omitted = apply_pipeline(mesh.copy(), cfg_omitted)
    np.testing.assert_array_equal(out_disabled.vertices, out_omitted.vertices)
    np.testing.assert_array_equal(out_disabled.faces, out_omitted.faces)


def test_floor_semantic_veto_rejects_obstacle_and_protects_stairs():
    mesh = _make_grid_plane(nx=24, nz=24, step=0.2, noise_amp=0.01)
    settings = {"floor": True, "walls": False, "ceiling": False}
    sem_settings = {
        "floor_veto": True,
        "ceiling_veto": True,
        "min_confidence": 0.5,
        "min_views": 2,
    }

    # Baseline (no semantic veto) replaces the plane.
    base_metrics: dict = {}
    flatten_mesh_planes(mesh.copy(), settings, "Y", 0.05, metrics=base_metrics)
    assert base_metrics["floor_replacement"]["replaced_area"] > 0

    # Candidate-level veto: obstacle-dominated plane is skipped completely.
    obs_labels = np.full(len(mesh.faces), OBSTACLE_ID, dtype=np.int32)
    veto_metrics: dict = {}
    flatten_mesh_planes(
        mesh.copy(),
        settings,
        "Y",
        0.05,
        metrics=veto_metrics,
        semantic_data=_sidecar_for_labels(mesh, obs_labels),
        semantic_settings=sem_settings,
    )
    assert veto_metrics["floor_replacement"]["replaced_area"] == 0.0
    assert veto_metrics["floor_replacement"]["vetoed_candidates"] >= 1

    # Face-level veto: stairs faces inside a floor candidate are excluded.
    mixed_labels = np.full(len(mesh.faces), FLOOR_ID, dtype=np.int32)
    mixed_labels[:40] = STAIRS_ID
    mixed_metrics: dict = {}
    flatten_mesh_planes(
        mesh.copy(),
        settings,
        "Y",
        0.05,
        metrics=mixed_metrics,
        semantic_data=_sidecar_for_labels(mesh, mixed_labels),
        semantic_settings=sem_settings,
    )
    assert mixed_metrics["floor_replacement"]["vetoed_faces"] == 40
    assert mixed_metrics["floor_replacement"]["replaced_area"] > 0

    # Unknown fallback: unknown faces still follow geometric floor replacement.
    unk_labels = np.full(len(mesh.faces), UNKNOWN_ID, dtype=np.int32)
    unk_metrics: dict = {}
    flatten_mesh_planes(
        mesh.copy(),
        settings,
        "Y",
        0.05,
        metrics=unk_metrics,
        semantic_data=_sidecar_for_labels(mesh, unk_labels, conf=0.1, views=0),
        semantic_settings=sem_settings,
    )
    assert unk_metrics["floor_replacement"]["replaced_area"] > 0
    assert unk_metrics["floor_replacement"]["vetoed_candidates"] == 0


def test_ceiling_semantic_veto_rejects_floor_grab():
    mesh = _make_grid_plane(nx=24, nz=24, step=0.2, y_val=2.0, up_normal=False, noise_amp=0.005)
    settings = {"floor": False, "walls": False, "ceiling": True}
    sem_settings = {
        "floor_veto": True,
        "ceiling_veto": True,
        "min_confidence": 0.5,
        "min_views": 2,
    }

    # Floor-labeled downward-facing horizontal plane is vetoed as ceiling.
    floor_labels = np.full(len(mesh.faces), FLOOR_ID, dtype=np.int32)
    veto_metrics: dict = {}
    flatten_mesh_planes(
        mesh.copy(),
        settings,
        "Y",
        0.05,
        metrics=veto_metrics,
        semantic_data=_sidecar_for_labels(mesh, floor_labels),
        semantic_settings=sem_settings,
    )
    assert veto_metrics["vetoed_ceilings"] >= 1
    assert veto_metrics["planes"]["ceiling"] == 0

    # Ceiling-labeled plane is kept.
    ceil_labels = np.full(len(mesh.faces), WALL_ID, dtype=np.int32)
    keep_metrics: dict = {}
    flatten_mesh_planes(
        mesh.copy(),
        settings,
        "Y",
        0.05,
        metrics=keep_metrics,
        semantic_data=_sidecar_for_labels(mesh, ceil_labels),
        semantic_settings=sem_settings,
    )
    assert keep_metrics["vetoed_ceilings"] == 0
    assert keep_metrics["planes"]["ceiling"] == 1


@pytest.mark.parametrize("up_axis", ["Y", "Z"])
def test_stair_flattening_and_protected_simplification(up_axis: str):
    mesh, is_tread = _make_staircase(steps=4, up_axis=up_axis, noise_amp=0.015)
    labels = np.where(is_tread, STAIRS_ID, WALL_ID).astype(np.int32)
    confs = np.full(len(mesh.faces), 0.9, dtype=np.float32)

    metrics: dict = {}
    flattened, tread_mask = flatten_stairs(mesh, labels, confs, up_axis, metrics=metrics)
    assert metrics["flights"] == 1
    assert metrics["step_counts"] == [4]
    assert metrics["flipped_faces"] == 0
    assert metrics["new_degenerate_faces"] == 0
    assert int(tread_mask.sum()) > 0
    assert metrics["moved_vertices"] > 0

    # Verify apply_pipeline protects tread + 1-ring faces during simplification.
    cfg = load_config(SAMPLE_INDOOR)
    cfg["scene"]["up_axis"] = up_axis
    post = cfg["pipelines"]["mesh_postprocess"]
    post["cleaning"]["enabled"] = False
    post["hole_filling"]["enabled"] = False
    post["smoothing"]["enabled"] = False
    post["plane_flattening"]["floor"] = False
    post["plane_flattening"]["stairs"] = True
    post["plane_flattening"]["walls"] = False
    post["plane_flattening"]["ceiling"] = False
    post["plane_flattening"]["semantic"]["enabled"] = True
    post["simplification"]["enabled"] = True
    post["simplification"]["target_face_ratio"] = 0.2

    stage_metrics: dict = {}
    out = apply_pipeline(
        mesh.copy(),
        cfg,
        stage_metrics=stage_metrics,
        semantic_context={"precomputed_sidecar": _sidecar_for_labels(mesh, labels)},
    )
    assert stage_metrics["semantic"]["stair_flattening"]["flights"] == 1
    assert stage_metrics["simplification"]["protected_faces"] >= int(tread_mask.sum())
    assert len(out.faces) >= stage_metrics["simplification"]["protected_faces"]


def test_sidecar_cache_key_and_reuse(tmp_path: Path):
    mesh = _make_grid_plane(nx=6, nz=6, step=0.2)
    ctx = {
        "source_sha256": "abc123",
        "up_axis": "Y",
        "voxel_size": 0.05,
        "resolution": [768, 768],
        "vertical_fov_degrees": 60.0,
        "min_alpha": 0.5,
        "work_dir": tmp_path,
    }
    sem = {
        "enabled": True,
        "model": "tue-mps/coco_panoptic_eomt_small_640_2x",
        "camera_mode": "combined",
        "floor_veto": True,
        "ceiling_veto": True,
        "min_confidence": 0.5,
        "min_views": 2,
    }
    key1 = _sidecar_cache_key(ctx, sem, mesh)
    assert key1 != _sidecar_cache_key({**ctx, "source_sha256": "def456"}, sem, mesh)
    assert key1 != _sidecar_cache_key(ctx, {**sem, "model": "other-model"}, mesh)
    assert key1 != _sidecar_cache_key(ctx, {**sem, "camera_mode": "auto_surface"}, mesh)

    sidecar = _sidecar_for_labels(mesh, np.full(len(mesh.faces), FLOOR_ID, dtype=np.int32))
    _save_sidecar(tmp_path / f"semantic_sidecar_{key1[:12]}.npz", key1, sidecar)

    # Cache hit returns saved labels without requiring optional deps.
    loaded = run_semantic_inference(mesh, sem, ctx)
    assert loaded["cache_reused"] is True
    np.testing.assert_array_equal(loaded["labels"], sidecar["labels"])


def test_semantic_inference_supports_opacity_linear():
    import gs_tiled_depth.semantic_inference as sem_mod
    from gs_tiled_depth.gaussian_geometry import _activated_opacity

    assert sem_mod._activated_opacity is _activated_opacity
    cols = {"opacity_linear": np.array([0.0, 0.25, 1.2], dtype=np.float32)}
    np.testing.assert_allclose(
        sem_mod._activated_opacity(cols, np.array([0, 1, 2])),
        np.array([0.0, 0.25, 1.0], dtype=np.float32),
    )


def test_transfer_multiview_chunking_matches_single_batch():
    mesh = _make_grid_plane(nx=10, nz=10, step=0.2, noise_amp=0.01)
    rng = np.random.default_rng(123)
    centers = mesh.triangles_center[::2].astype(np.float32)
    n_vox = len(centers)
    scores = rng.uniform(0.0, 1.0, size=(n_vox, 5)).astype(np.float32)
    normals = np.tile(np.array([[0.0, 1.0, 0.0]], dtype=np.float32), (n_vox, 1))
    view_counts = rng.integers(1, 5, size=n_vox, dtype=np.int32)
    field = {
        "centers": centers,
        "scores": scores,
        "normals": normals,
        "view_counts": view_counts,
    }

    full = _transfer_multiview(mesh, field, 0.1, batch_size=len(mesh.faces))
    chunked = _transfer_multiview(mesh, field, 0.1, batch_size=17)

    assert "probs" not in full
    assert "face_centroids" not in full
    np.testing.assert_array_equal(chunked["labels"], full["labels"])
    np.testing.assert_allclose(chunked["confidences"], full["confidences"], rtol=0, atol=1e-6)
    np.testing.assert_array_equal(chunked["views"], full["views"])


def test_voxel_field_accumulator_compaction_matches_batch_aggregation():
    context = {
        "voxel_size": 0.1,
        "coordinate_transform": np.eye(3, dtype=np.float64),
        "normalization_center": np.zeros(3, dtype=np.float64),
        "normalization_scale": 1.0,
    }
    intrinsic = np.array([[10.0, 0.0, 4.0], [0.0, 10.0, 4.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    rng = np.random.default_rng(99)
    views = []
    for v_idx in range(4):
        depth = rng.uniform(0.8, 1.6, size=(8, 8)).astype(np.float32)
        alpha = np.full((8, 8), 0.9, dtype=np.float32)
        valid = np.ones((8, 8), dtype=bool)
        edge_ok = np.ones((8, 8), dtype=bool)
        cam_normals = np.tile(np.array([[[0.0, 0.0, -1.0]]], dtype=np.float32), (8, 8, 1))
        coarse_probs = rng.uniform(0.0, 1.0, size=(5, 8, 8)).astype(np.float32)
        coarse_probs /= coarse_probs.sum(axis=0, keepdims=True)
        conf = coarse_probs[1:].max(axis=0).astype(np.float32)
        w2c = np.eye(4, dtype=np.float64)
        w2c[0, 3] = 0.05 * v_idx
        views.append(
            {
                "intrinsic": intrinsic,
                "w2c": w2c,
                "depth": depth,
                "alpha": alpha,
                "valid": valid,
                "edge_ok": edge_ok,
                "cam_normals": cam_normals,
                "coarse_probs": coarse_probs,
                "conf": conf,
            }
        )

    expected = _aggregate_multiview_voxel_field(views, context, voxel_multiplier=2.0)
    acc = _VoxelFieldAccumulator(context, voxel_multiplier=2.0, compact_threshold=5)
    for rec in views:
        acc.add_view(**rec)
    actual = acc.finalize(source_origin=None)

    np.testing.assert_allclose(actual["centers"], expected["centers"], atol=1e-6)
    np.testing.assert_allclose(actual["scores"], expected["scores"], atol=1e-5)
    np.testing.assert_allclose(actual["weights"], expected["weights"], atol=1e-5)
    np.testing.assert_allclose(actual["normals"], expected["normals"], atol=1e-5)
    np.testing.assert_array_equal(actual["view_counts"], expected["view_counts"])


def test_reproject_semantic_labels_voxel_field_and_legacy_fallback():
    src_mesh = _make_grid_plane(nx=8, nz=8, step=0.2)
    dst_mesh = _make_grid_plane(nx=6, nz=6, step=0.25)

    # Voxel-field path.
    voxel_field = {
        "centers": src_mesh.triangles_center.astype(np.float32),
        "scores": np.tile(
            np.array([[0.0, 2.0, 0.2, 0.0, 0.0]], dtype=np.float32), (len(src_mesh.faces), 1)
        ),
        "normals": np.tile(np.array([[0.0, 1.0, 0.0]], dtype=np.float32), (len(src_mesh.faces), 1)),
        "view_counts": np.full(len(src_mesh.faces), 3, dtype=np.int32),
        "voxel_size": 0.2,
    }
    vf_out = reproject_semantic_labels(
        {"voxel_field": voxel_field},
        dst_mesh,
        voxel_size=0.1,
        batch_size=13,
    )
    direct = _transfer_multiview(dst_mesh, voxel_field, 0.2, batch_size=13)
    np.testing.assert_array_equal(vf_out["labels"], direct["labels"])
    np.testing.assert_allclose(vf_out["confidences"], direct["confidences"], atol=1e-6)
    np.testing.assert_array_equal(vf_out["views"], direct["views"])
    assert np.all(vf_out["labels"] == FLOOR_ID)

    # Legacy face_centroids + probs fallback path (chunked).
    legacy_sidecar = _sidecar_for_labels(
        src_mesh, np.full(len(src_mesh.faces), WALL_ID, dtype=np.int32), conf=0.85, views=4
    )
    leg_out = reproject_semantic_labels(legacy_sidecar, dst_mesh, voxel_size=0.1, batch_size=13)
    assert "probs" not in leg_out
    assert "face_centroids" not in leg_out
    assert np.all(leg_out["labels"] == WALL_ID)
    assert np.all(leg_out["views"] == 4)


def test_sidecar_voxel_field_cache_round_trip(tmp_path: Path):
    mesh = _make_grid_plane(nx=6, nz=6, step=0.2)
    ctx = {
        "source_sha256": "abc123",
        "up_axis": "Y",
        "voxel_size": 0.05,
        "resolution": [768, 768],
        "vertical_fov_degrees": 60.0,
        "min_alpha": 0.5,
        "work_dir": tmp_path,
    }
    sem = {
        "enabled": True,
        "model": "tue-mps/coco_panoptic_eomt_small_640_2x",
        "camera_mode": "combined",
        "floor_veto": True,
        "ceiling_veto": True,
        "min_confidence": 0.5,
        "min_views": 2,
    }
    key = _sidecar_cache_key(ctx, sem, mesh)
    voxel_field = {
        "centers": mesh.triangles_center[:10].astype(np.float32),
        "scores": np.full((10, 5), 0.5, dtype=np.float32),
        "normals": np.tile(np.array([[0.0, 1.0, 0.0]], dtype=np.float32), (10, 1)),
        "view_counts": np.full(10, 2, dtype=np.int32),
        "voxel_size": 0.1,
    }
    sidecar = {
        "labels": np.full(len(mesh.faces), FLOOR_ID, dtype=np.int32),
        "confidences": np.full(len(mesh.faces), 0.8, dtype=np.float32),
        "views": np.full(len(mesh.faces), 2, dtype=np.int32),
        "voxel_field": voxel_field,
        "model": "mock-model",
        "commit": "mock-sha",
        "camera_count": 4,
        "inference_seconds": 0.02,
    }
    path = tmp_path / f"semantic_sidecar_{key[:12]}.npz"
    _save_sidecar(path, key, sidecar)

    loaded = _load_sidecar(path, key)
    assert loaded is not None
    assert loaded["cache_reused"] is True
    assert "probs" not in loaded
    assert "face_centroids" not in loaded
    assert "voxel_field" in loaded
    np.testing.assert_allclose(loaded["voxel_field"]["centers"], voxel_field["centers"])
    np.testing.assert_allclose(loaded["voxel_field"]["scores"], voxel_field["scores"])
    np.testing.assert_allclose(loaded["voxel_field"]["normals"], voxel_field["normals"])
    np.testing.assert_array_equal(loaded["voxel_field"]["view_counts"], voxel_field["view_counts"])
    assert loaded["voxel_field"]["voxel_size"] == pytest.approx(0.1)


def test_flatten_stairs_ignores_distant_non_stair_geometry():
    stairs, is_tread = _make_staircase(steps=4, up_axis="Y", noise_amp=0.015)
    distant = _make_grid_plane(nx=10, nz=10, step=0.5, y_val=20.0, noise_amp=0.0)
    distant.apply_translation([50.0, 0.0, 50.0])

    combined_verts = np.vstack([stairs.vertices, distant.vertices])
    combined_faces = np.vstack([stairs.faces, distant.faces + len(stairs.vertices)])
    combined = trimesh.Trimesh(vertices=combined_verts, faces=combined_faces, process=False)

    labels = np.concatenate(
        [
            np.where(is_tread, STAIRS_ID, WALL_ID).astype(np.int32),
            np.full(len(distant.faces), FLOOR_ID, dtype=np.int32),
        ]
    )
    confs = np.full(len(combined.faces), 0.9, dtype=np.float32)

    m_base: dict = {}
    out_base, mask_base = flatten_stairs(
        stairs, labels[: len(stairs.faces)], confs[: len(stairs.faces)], "Y", metrics=m_base
    )
    m_comb: dict = {}
    out_comb, mask_comb = flatten_stairs(combined, labels, confs, "Y", metrics=m_comb)

    assert m_comb == m_base
    assert not np.any(mask_comb[len(stairs.faces) :])
    np.testing.assert_array_equal(mask_comb[: len(stairs.faces)], mask_base)
    np.testing.assert_allclose(out_comb.vertices[: len(stairs.vertices)], out_base.vertices)
    np.testing.assert_array_equal(out_comb.vertices[len(stairs.vertices) :], distant.vertices)


@pytest.mark.parametrize("use_scratch", [False, True])
def test_protected_simplification_unsimplified_preserves_face_order(
    tmp_path: Path, use_scratch: bool
):
    from gs_tiled_depth.meshops import _simplify_with_protected_faces

    mesh, is_tread = _make_staircase(steps=4, up_axis="Y", noise_amp=0.01)
    # Protect faces near the start so any _merge() would reorder them to the end.
    protected_mask = np.zeros(len(mesh.faces), dtype=bool)
    protected_mask[:6] = True
    assert not np.all(is_tread)
    orig_faces = mesh.faces.copy()
    orig_verts = mesh.vertices.copy()

    metrics: dict = {}
    result = _simplify_with_protected_faces(
        mesh,
        {"target_face_count": len(mesh.faces) + 100},
        protected_mask,
        scratch_dir=tmp_path if use_scratch else None,
        metrics=metrics,
    )
    assert metrics["kept_input"] is True
    assert result is mesh
    np.testing.assert_array_equal(result.faces, orig_faces)
    np.testing.assert_array_equal(result.vertices, orig_verts)


def test_apply_pipeline_reprojects_semantic_labels_on_same_count_reorder(monkeypatch):
    import gs_tiled_depth.meshops as meshops_mod
    import gs_tiled_depth.semantic_inference as sem_mod

    mesh = _make_grid_plane(nx=24, nz=24, step=0.2, noise_amp=0.01)
    labels = np.full(len(mesh.faces), FLOOR_ID, dtype=np.int32)
    labels[:40] = STAIRS_ID
    sidecar = _sidecar_for_labels(mesh, labels)

    cfg = load_config(SAMPLE_INDOOR)
    post = cfg["pipelines"]["mesh_postprocess"]
    post["cleaning"]["enabled"] = False
    post["hole_filling"]["enabled"] = False
    post["smoothing"]["enabled"] = False
    post["simplification"]["enabled"] = True
    post["simplification"]["target_face_ratio"] = 0.5
    post["plane_flattening"]["floor"] = True
    post["plane_flattening"]["stairs"] = False
    post["plane_flattening"]["walls"] = False
    post["plane_flattening"]["ceiling"] = False
    post["plane_flattening"]["semantic"]["enabled"] = True

    def _reorder_same_count(m, *args, **kwargs):
        return trimesh.Trimesh(
            vertices=np.array(m.vertices, dtype=np.float64, copy=True),
            faces=np.array(m.faces[::-1], dtype=np.int64, copy=True),
            process=False,
        )

    reproject_calls: list[int] = []
    real_reproject = sem_mod.reproject_semantic_labels

    def _spy_reproject(sc, target_mesh, voxel_size, **kwargs):
        reproject_calls.append(len(target_mesh.faces))
        return real_reproject(sc, target_mesh, voxel_size, **kwargs)

    monkeypatch.setattr(meshops_mod, "simplify_mesh", _reorder_same_count)
    monkeypatch.setattr(sem_mod, "reproject_semantic_labels", _spy_reproject)

    # Patch the stage lookup in apply_pipeline by making _reorder_same_count run
    # directly inside the stages tuple (apply_pipeline binds simplify_mesh at call time).
    stage_metrics: dict = {}
    out = apply_pipeline(
        mesh.copy(),
        cfg,
        stage_metrics=stage_metrics,
        semantic_context={"precomputed_sidecar": sidecar},
    )
    assert len(out.faces) == len(mesh.faces)
    assert reproject_calls == [len(mesh.faces)]
    assert stage_metrics["plane_flattening"]["floor_replacement"]["vetoed_faces"] == 40


def test_flatten_stairs_rejected_cluster_does_not_mutate_mesh_or_mask():
    valid, valid_is_tread = _make_staircase(steps=4, up_axis="Y", noise_amp=0.015)

    # Second cluster has 3 stair-labeled height peaks (passes Pass 2 verification),
    # but the top peak has only 2 triangles surrounded by obstacle faces so Pass 3
    # drops it (< 3 faces) and the cluster falls below min_steps=3.
    bad, bad_is_tread = _make_staircase(steps=3, up_axis="Y", noise_amp=0.015)
    bad.apply_translation([20.0, 0.0, 0.0])
    bad_labels = np.where(bad_is_tread, STAIRS_ID, WALL_ID).astype(np.int32)
    tread_centers_y = bad.triangles_center[:, 1]
    top_y = float(tread_centers_y[bad_is_tread].max())
    top_tread = bad_is_tread & (tread_centers_y >= top_y - 0.05)
    top_ids = np.flatnonzero(top_tread)
    assert len(top_ids) > 2
    bad_labels[top_ids] = OBSTACLE_ID
    bad_labels[top_ids[:2]] = STAIRS_ID
    # Ensure those 2 seed triangles alone exceed min_peak_area=0.015.
    bad_verts = bad.vertices.copy()
    bad_faces = bad.faces.copy()
    extra_v = np.array(
        [
            [25.0, top_y, 0.0],
            [25.4, top_y, 0.0],
            [25.0, top_y, 0.4],
            [25.4, top_y, 0.4],
        ],
        dtype=np.float64,
    )
    base_vi = len(bad_verts)
    bad_verts = np.vstack([bad_verts, extra_v])
    bad_faces = np.vstack(
        [
            bad_faces,
            [[base_vi, base_vi + 2, base_vi + 3], [base_vi, base_vi + 3, base_vi + 1]],
        ]
    )
    bad_labels[top_ids[:2]] = OBSTACLE_ID
    bad_labels = np.concatenate([bad_labels, np.array([STAIRS_ID, STAIRS_ID], dtype=np.int32)])
    bad_mod = trimesh.Trimesh(vertices=bad_verts, faces=bad_faces, process=False)

    n_valid_v = len(valid.vertices)
    n_valid_f = len(valid.faces)
    combined = trimesh.Trimesh(
        vertices=np.vstack([valid.vertices, bad_mod.vertices]),
        faces=np.vstack([valid.faces, bad_mod.faces + n_valid_v]),
        process=False,
    )
    labels = np.concatenate(
        [np.where(valid_is_tread, STAIRS_ID, WALL_ID).astype(np.int32), bad_labels]
    )
    confs = np.full(len(combined.faces), 0.9, dtype=np.float32)

    metrics: dict = {}
    out, mask = flatten_stairs(combined, labels, confs, "Y", metrics=metrics)

    assert metrics["flights"] == 1
    assert metrics["step_counts"] == [4]
    assert np.any(mask[:n_valid_f])
    assert not np.any(mask[n_valid_f:])
    np.testing.assert_array_equal(out.vertices[n_valid_v:], bad_mod.vertices)


def test_flatten_stairs_forced_rollback_after_backoff_cap(monkeypatch):
    import gs_tiled_depth.stair_flattening as sf_mod

    # With BACKOFF_FACTORS = (1.0, 0.0), max_step_idx = 1 so the gradual loop caps at 4 iterations.
    monkeypatch.setattr(sf_mod, "BACKOFF_FACTORS", (1.0, 0.0))

    stairs, is_tread = _make_staircase(steps=4, up_axis="Y", noise_amp=0.015)
    labels = np.where(is_tread, STAIRS_ID, WALL_ID).astype(np.int32)
    tread_faces = np.flatnonzero(is_tread)
    step0_y = float(stairs.triangles_center[tread_faces, 1].min())
    step0_faces = tread_faces[np.abs(stairs.triangles_center[tread_faces, 1] - step0_y) < 0.05]
    step0_verts = np.unique(stairs.faces[step0_faces].ravel())
    step0_verts = step0_verts[np.argsort(stairs.vertices[step0_verts, 2])]
    assert len(step0_verts) >= 8

    verts_f = stairs.vertices.copy()
    faces_f = stairs.faces.copy()
    lbls_f = labels.copy()
    # Perturb 7 tread vertices down so they all have positive desired_delta (~+0.02),
    # creating a cascading flip chain of length > 4 that exceeds the gradual backoff cap.
    chain_vs = [int(v) for v in step0_verts[:7]]
    for vid in chain_vs:
        verts_f[vid, 1] = step0_y - 0.02

    anchor_x, anchor_y, anchor_z = verts_f[chain_vs[0]]
    p_fix1 = len(verts_f)
    verts_f = np.vstack(
        [
            verts_f,
            [anchor_x + 0.001, anchor_y + 0.001, anchor_z],
            [anchor_x + 0.001, anchor_y + 0.001, anchor_z + 0.05],
        ]
    )
    faces_f = np.vstack([faces_f, [chain_vs[0], p_fix1 + 1, p_fix1]])
    lbls_f = np.concatenate([lbls_f, [OBSTACLE_ID]])

    for k in range(1, len(chain_vs)):
        x0, y0, z0 = verts_f[chain_vs[k - 1]]
        x1, y1, z1 = verts_f[chain_vs[k]]
        hx = 0.5 * (x0 + x1) + 0.001
        hy = 0.5 * (y0 + y1) + 0.001
        hz = 0.5 * (z0 + z1)
        h_idx = len(verts_f)
        verts_f = np.vstack([verts_f, [hx, hy, hz]])
        tri = np.array([chain_vs[k - 1], chain_vs[k], h_idx], dtype=np.int64)
        p0, p1, p2 = verts_f[tri]
        if np.cross(p1 - p0, p2 - p0)[1] < 0:
            tri = tri[[0, 2, 1]]
        faces_f = np.vstack([faces_f, tri])
        lbls_f = np.concatenate([lbls_f, [OBSTACLE_ID]])

    mesh_chain = trimesh.Trimesh(vertices=verts_f, faces=faces_f, process=False)
    confs = np.full(len(mesh_chain.faces), 0.9, dtype=np.float32)

    metrics: dict = {}
    out, _ = flatten_stairs(mesh_chain, lbls_f, confs, "Y", metrics=metrics)
    assert metrics["flipped_faces"] == 0
    assert metrics["new_degenerate_faces"] == 0
    assert metrics["rolled_back_vertices"] > 0

    orig_cross = np.cross(
        mesh_chain.vertices[mesh_chain.faces[:, 1]] - mesh_chain.vertices[mesh_chain.faces[:, 0]],
        mesh_chain.vertices[mesh_chain.faces[:, 2]] - mesh_chain.vertices[mesh_chain.faces[:, 0]],
    )
    orig_area = 0.5 * np.linalg.norm(orig_cross, axis=1)
    new_cross = np.cross(
        out.vertices[out.faces[:, 1]] - out.vertices[out.faces[:, 0]],
        out.vertices[out.faces[:, 2]] - out.vertices[out.faces[:, 0]],
    )
    new_area = 0.5 * np.linalg.norm(new_cross, axis=1)
    valid = orig_area > 1e-12
    dots = np.sum(orig_cross[valid] * new_cross[valid], axis=1)
    assert not np.any(dots <= 0.0)
    assert not np.any(new_area[valid] <= 1e-12)


def test_flatten_stairs_float32_export_safety():
    stairs, is_tread = _make_staircase(steps=4, up_axis="Y", noise_amp=0.015)
    labels = np.where(is_tread, STAIRS_ID, WALL_ID).astype(np.int32)
    confs = np.full(len(stairs.faces), 0.9, dtype=np.float32)

    # First run without source_origin to find a moved tread vertex and its float64 target Y.
    base_metrics: dict = {}
    base_out, _ = flatten_stairs(stairs, labels, confs, "Y", metrics=base_metrics)
    deltas = base_out.vertices[:, 1] - stairs.vertices[:, 1]
    moved_idx = np.flatnonzero(np.abs(deltas) > 0.005)
    assert len(moved_idx) > 0
    v_id = int(moved_idx[0])
    vx, vy, vz = stairs.vertices[v_id]
    target_y = float(base_out.vertices[v_id, 1])

    # Place two fixed vertices at the exact float32-rounded target_y under a large source_origin
    # so moving v_id makes (v_id, p1, p2) non-degenerate in float64 (tiny offset) but strictly
    # collinear (zero area) after float32 rounding.
    source_origin = np.array([0.0, 2048.0, 0.0], dtype=np.float64)
    target_y_f32 = float(np.float32(target_y + source_origin[1]) - source_origin[1])
    p1 = np.array([vx + 0.1, target_y_f32, vz], dtype=np.float64)
    p2 = np.array([vx + 0.2, target_y_f32, vz], dtype=np.float64)

    verts = np.vstack([stairs.vertices, p1, p2])
    faces = np.vstack([stairs.faces, [v_id, len(stairs.vertices), len(stairs.vertices) + 1]])
    lbls = np.concatenate([labels, [OBSTACLE_ID]])
    confs_ext = np.concatenate([confs, [np.float32(0.9)]])
    mesh_ext = trimesh.Trimesh(vertices=verts, faces=faces, process=False)

    # Sanity check: the added triangle is non-degenerate originally in both float64 and float32.
    tri_orig_f32 = (verts[faces[-1]] + source_origin).astype(np.float32).astype(np.float64)
    orig_area_f32 = 0.5 * np.linalg.norm(
        np.cross(tri_orig_f32[1] - tri_orig_f32[0], tri_orig_f32[2] - tri_orig_f32[0])
    )
    assert orig_area_f32 > 1e-12

    # And moving v_id blindly to base_out target collapses the triangle in float32.
    moved_f32 = np.array([[vx, target_y, vz], p1, p2], dtype=np.float64)
    moved_f32 = (moved_f32 + source_origin).astype(np.float32).astype(np.float64)
    bad_area_f32 = 0.5 * np.linalg.norm(
        np.cross(moved_f32[1] - moved_f32[0], moved_f32[2] - moved_f32[0])
    )
    assert bad_area_f32 <= 1e-12

    metrics: dict = {}
    out, _ = flatten_stairs(
        mesh_ext, lbls, confs_ext, "Y", source_origin=source_origin, metrics=metrics
    )
    assert metrics["flipped_faces"] == 0
    assert metrics["new_degenerate_faces"] == 0
    assert metrics["backoff_vertices"] > 0

    tri_out_f32 = (
        (out.vertices[out.faces[-1]] + source_origin).astype(np.float32).astype(np.float64)
    )
    out_area_f32 = 0.5 * np.linalg.norm(
        np.cross(tri_out_f32[1] - tri_out_f32[0], tri_out_f32[2] - tri_out_f32[0])
    )
    assert out_area_f32 > 1e-12
    assert abs(out.vertices[v_id, 1] - target_y) > 1e-4
    # Confirm backoff moved v_id partway back toward vy (still strictly inside [min, max]).
    assert abs(out.vertices[v_id, 1] - vy) < abs(target_y - vy)


def _make_closed_room_mesh(width: float = 6.0, height: float = 3.0) -> trimesh.Trimesh:
    """Create an inward-facing hollow box mesh in Y-up coordinates centered at (0, height/2, 0)."""
    box = trimesh.creation.box(extents=(width, height, width))
    box.apply_translation((0.0, height / 2.0, 0.0))
    box.invert()
    return box.subdivide().subdivide().subdivide().subdivide()


def test_semantic_cameras_consistent_across_meter_and_cm_scales():
    # Multi-region horizontal scene (> 24 m span) to exercise _occupied_surface_cells
    # and the multi-region branch of _auto_surface_cameras.
    floor_m = _make_grid_plane(nx=35, nz=35, step=1.0, y_val=0.0, up_normal=True)
    origin_m = np.array([2.0, 0.0, -3.0], dtype=np.float64)
    ctx_m = {
        "up_axis": "Y",
        "meters_per_unit": 1.0,
        "normalization_center": np.zeros(3, dtype=np.float64),
        "normalization_scale": 0.05,
        "coordinate_transform": np.eye(3, dtype=np.float64),
    }
    floor_cm = floor_m.copy()
    floor_cm.vertices = floor_cm.vertices * 100.0
    origin_cm = origin_m * 100.0
    ctx_cm = {
        **ctx_m,
        "meters_per_unit": 0.01,
        "normalization_scale": ctx_m["normalization_scale"] / 100.0,
    }

    cells_m = _occupied_surface_cells(floor_m, origin_m, ctx_m)
    cells_cm = _occupied_surface_cells(floor_cm, origin_cm, ctx_cm)
    assert len(cells_m) > 1
    assert len(cells_cm) == len(cells_m)
    for cm, ccm in zip(cells_m, cells_cm, strict=True):
        np.testing.assert_array_equal(ccm["bin"], cm["bin"])
        np.testing.assert_allclose(ccm["center_xy"], cm["center_xy"], rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(ccm["target"], cm["target"], rtol=1e-5, atol=1e-5)
        assert ccm["z_max_cam"] == pytest.approx(cm["z_max_cam"], rel=1e-5, abs=1e-5)

    # Multi-region _auto_surface_cameras.
    pts_norm = (np.asarray(floor_m.vertices) + origin_m) * ctx_m["normalization_scale"]
    core_lo, core_hi = pts_norm.min(axis=0), pts_norm.max(axis=0)
    cams_m, focal_m, near_m, far_m = _auto_surface_cameras(
        pts_norm, core_lo, core_hi, ctx_m, 16, (512, 512), 60.0, occupied_cells=cells_m
    )
    cams_cm, focal_cm, near_cm, far_cm = _auto_surface_cameras(
        pts_norm, core_lo, core_hi, ctx_cm, 16, (512, 512), 60.0, occupied_cells=cells_cm
    )
    assert len(cams_cm) == len(cams_m) > 0
    assert focal_cm == pytest.approx(focal_m)
    assert near_cm == pytest.approx(near_m, rel=1e-5, abs=1e-5)
    assert far_cm == pytest.approx(far_m, rel=1e-5, abs=1e-5)
    for (c2w_m, _), (c2w_cm, _) in zip(cams_m, cams_cm, strict=True):
        np.testing.assert_allclose(c2w_cm, c2w_m, rtol=1e-5, atol=1e-5)

    # Single-region _auto_surface_cameras.
    scams_m, sfocal_m, snear_m, sfar_m = _auto_surface_cameras(
        pts_norm, core_lo, core_hi, ctx_m, 16, (512, 512), 60.0, occupied_cells=None
    )
    scams_cm, sfocal_cm, snear_cm, sfar_cm = _auto_surface_cameras(
        pts_norm, core_lo, core_hi, ctx_cm, 16, (512, 512), 60.0, occupied_cells=None
    )
    assert len(scams_cm) == len(scams_m) > 0
    assert sfocal_cm == pytest.approx(sfocal_m)
    assert snear_cm == pytest.approx(snear_m, rel=1e-5, abs=1e-5)
    assert sfar_cm == pytest.approx(sfar_m, rel=1e-5, abs=1e-5)
    for (c2w_m, _), (c2w_cm, _) in zip(scams_m, scams_cm, strict=True):
        np.testing.assert_allclose(c2w_cm, c2w_m, rtol=1e-5, atol=1e-5)

    # _indoor_freespace_cameras on a closed room mesh.
    room_m = _make_closed_room_mesh(width=6.0, height=3.0)
    room_cm = room_m.copy()
    room_cm.vertices = room_cm.vertices * 100.0
    room_origin_m = np.array([1.0, 0.0, 2.0], dtype=np.float64)
    room_origin_cm = room_origin_m * 100.0
    icams_m, ifocal_m, inear_m, ifar_m = _indoor_freespace_cameras(
        room_m, room_origin_m, ctx_m, 16, (512, 512), 60.0, n_occupied_cells=1
    )
    icams_cm, ifocal_cm, inear_cm, ifar_cm = _indoor_freespace_cameras(
        room_cm, room_origin_cm, ctx_cm, 16, (512, 512), 60.0, n_occupied_cells=1
    )
    assert len(icams_m) > 0
    assert len(icams_cm) == len(icams_m)
    assert ifocal_cm == pytest.approx(ifocal_m)
    assert inear_cm == pytest.approx(inear_m, rel=1e-4, abs=1e-4)
    assert ifar_cm == pytest.approx(ifar_m, rel=1e-4, abs=1e-4)
    for (c2w_m, _), (c2w_cm, _) in zip(icams_m, icams_cm, strict=True):
        np.testing.assert_allclose(c2w_cm, c2w_m, rtol=1e-4, atol=1e-4)


def test_sidecar_cache_key_isolates_non_meter_units():
    mesh = _make_grid_plane(nx=4, nz=4, step=0.5)
    ctx_base = {
        "source_sha256": "abc123",
        "up_axis": "Y",
        "voxel_size": 0.05,
        "vertical_fov_degrees": 60.0,
        "min_alpha": 0.5,
    }
    sem = {"model": "mock-model", "camera_mode": "combined"}

    key_omitted = _sidecar_cache_key(ctx_base, sem, mesh)
    key_meter = _sidecar_cache_key({**ctx_base, "meters_per_unit": 1.0}, sem, mesh)
    key_cm = _sidecar_cache_key({**ctx_base, "meters_per_unit": 0.01}, sem, mesh)

    assert key_omitted == key_meter
    assert key_cm != key_meter


def test_indoor_freespace_cameras_chunked_matches_full_mesh(monkeypatch):
    import gs_tiled_depth.semantic_inference.cameras as sem_cameras

    room = _make_closed_room_mesh(width=6.0, height=3.0)
    ctx = {
        "up_axis": "Y",
        "normalization_scale": 1.0,
        "normalization_center": np.zeros(3, dtype=np.float64),
        "coordinate_transform": np.eye(3, dtype=np.float64),
        "meters_per_unit": 1.0,
    }
    full_cams, full_focal, full_near, full_far = _indoor_freespace_cameras(
        room, np.zeros(3, dtype=np.float64), ctx, 16, (512, 512), 60.0, n_occupied_cells=1
    )
    monkeypatch.setattr(sem_cameras, "_FREESPACE_RAYCAST_CHUNK_FACES", max(1, len(room.faces) // 3))
    chunk_cams, chunk_focal, chunk_near, chunk_far = _indoor_freespace_cameras(
        room, np.zeros(3, dtype=np.float64), ctx, 16, (512, 512), 60.0, n_occupied_cells=1
    )
    assert len(full_cams) > 0
    assert len(chunk_cams) == len(full_cams)
    assert chunk_focal == pytest.approx(full_focal)
    assert chunk_near == pytest.approx(full_near)
    assert chunk_far == pytest.approx(full_far)
    for (c2w_c, w2c_c), (c2w_f, w2c_f) in zip(chunk_cams, full_cams, strict=True):
        np.testing.assert_allclose(c2w_c, c2w_f, rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(w2c_c, w2c_f, rtol=1e-6, atol=1e-6)


def test_voxel_field_distinct_station_bitmask_union():
    from gs_tiled_depth.semantic_inference import _VoxelFieldAccumulator

    ctx = {
        "voxel_size": 0.1,
        "coordinate_transform": np.eye(3, dtype=np.float64),
        "normalization_center": np.zeros(3, dtype=np.float64),
        "normalization_scale": 1.0,
    }
    intrinsic = np.asarray(((1.0, 0.0, 0.5), (0.0, 1.0, 0.5), (0.0, 0.0, 1.0)), dtype=np.float64)
    w2c = np.eye(4, dtype=np.float64)
    alpha = np.ones((1, 2), dtype=np.float32)
    valid = np.ones((1, 2), dtype=bool)
    edge_ok = np.ones((1, 2), dtype=bool)
    cam_normals = np.asarray([[[0.0, 0.0, -1.0], [0.0, 0.0, -1.0]]], dtype=np.float32)
    coarse_probs = np.zeros((5, 1, 2), dtype=np.float32)
    coarse_probs[1, :, :] = 1.0
    conf = np.ones((1, 2), dtype=np.float32)

    # Pixel 0 lands at x=-0.05 (voxel i=-1), pixel 1 lands at x=+0.05 (voxel i=0) at z=0.1.
    depth = np.asarray([[0.1, 0.1]], dtype=np.float32)
    intrinsic_pair = np.asarray(
        ((1.0, 0.0, 1.0), (0.0, 1.0, 0.5), (0.0, 0.0, 1.0)), dtype=np.float64
    )
    # Face sits right between the two adjacent voxels.
    face_mesh = trimesh.Trimesh(
        vertices=np.asarray(
            [[-0.02, -0.02, 0.1], [0.02, -0.02, 0.1], [0.0, 0.02, 0.1]], dtype=np.float64
        ),
        faces=np.asarray([[0, 1, 2]], dtype=np.int64),
        process=False,
    )

    # Same station hitting both adjacent voxels -> views must be 1.
    acc_same = _VoxelFieldAccumulator(ctx, voxel_multiplier=1.0)
    acc_same.add_view(
        intrinsic=intrinsic_pair,
        w2c=w2c,
        depth=depth,
        alpha=alpha[:, :1],
        valid=valid[:, :1],
        edge_ok=edge_ok[:, :1],
        cam_normals=cam_normals[:, :1],
        coarse_probs=coarse_probs[:, :, :1],
        conf=conf[:, :1],
        station_id=0,
    )
    acc_same.add_view(
        intrinsic=intrinsic,
        w2c=w2c,
        depth=np.asarray([[0.1]], dtype=np.float32),
        alpha=np.ones((1, 1), dtype=np.float32),
        valid=np.ones((1, 1), dtype=bool),
        edge_ok=np.ones((1, 1), dtype=bool),
        cam_normals=np.asarray([[[0.0, 0.0, -1.0]]], dtype=np.float32),
        coarse_probs=coarse_probs[:, :, :1],
        conf=np.ones((1, 1), dtype=np.float32),
        station_id=0,
    )
    field_same = acc_same.finalize()
    out_same = _transfer_multiview(
        face_mesh, field_same, 0.1, radius_voxels=2.0, transfer_backend="cpu"
    )
    assert int(out_same["views"][0]) == 1

    # Distinct stations (0 and 35, spanning two uint32 words) -> views must be 2.
    acc_diff = _VoxelFieldAccumulator(ctx, voxel_multiplier=1.0)
    acc_diff.add_view(
        intrinsic=intrinsic_pair,
        w2c=w2c,
        depth=depth,
        alpha=alpha[:, :1],
        valid=valid[:, :1],
        edge_ok=edge_ok[:, :1],
        cam_normals=cam_normals[:, :1],
        coarse_probs=coarse_probs[:, :, :1],
        conf=conf[:, :1],
        station_id=0,
    )
    acc_diff.add_view(
        intrinsic=intrinsic,
        w2c=w2c,
        depth=np.asarray([[0.1]], dtype=np.float32),
        alpha=np.ones((1, 1), dtype=np.float32),
        valid=np.ones((1, 1), dtype=bool),
        edge_ok=np.ones((1, 1), dtype=bool),
        cam_normals=np.asarray([[[0.0, 0.0, -1.0]]], dtype=np.float32),
        coarse_probs=coarse_probs[:, :, :1],
        conf=np.ones((1, 1), dtype=np.float32),
        station_id=35,
    )
    field_diff = acc_diff.finalize()
    assert field_diff["view_masks"].shape[1] == 2
    out_diff = _transfer_multiview(
        face_mesh, field_diff, 0.1, radius_voxels=2.0, transfer_backend="cpu"
    )
    assert int(out_diff["views"][0]) == 2


def test_sidecar_view_masks_round_trip_and_fov_key(tmp_path: Path, monkeypatch):
    import gs_tiled_depth.semantic_inference.cameras as sem_cameras
    from gs_tiled_depth.semantic_inference import _load_sidecar, _save_sidecar

    mesh = _make_grid_plane(nx=3, nz=3, step=0.5)
    ctx = {
        "source_sha256": "abc123",
        "up_axis": "Y",
        "voxel_size": 0.05,
        "vertical_fov_degrees": 60.0,
        "min_alpha": 0.5,
    }
    sem = {"model": "mock-model", "camera_mode": "combined"}
    key1 = _sidecar_cache_key(ctx, sem, mesh)
    monkeypatch.setattr(sem_cameras, "_SEMANTIC_FOV_DEGREES", 60.0)
    key2 = _sidecar_cache_key(ctx, sem, mesh)
    assert key1 != key2

    masks = np.asarray([[0x80000001, 0x00000004], [0x00000003, 0x00000000]], dtype=np.uint32)
    sidecar = {
        "labels": np.zeros(len(mesh.faces), dtype=np.int32),
        "confidences": np.zeros(len(mesh.faces), dtype=np.float32),
        "views": np.zeros(len(mesh.faces), dtype=np.int32),
        "voxel_field": {
            "centers": np.zeros((2, 3), dtype=np.float32),
            "scores": np.zeros((2, 5), dtype=np.float32),
            "normals": np.zeros((2, 3), dtype=np.float32),
            "view_counts": np.asarray([3, 2], dtype=np.int32),
            "view_masks": masks,
            "voxel_size": 0.1,
        },
        "model": "mock-model",
        "commit": "deadbeef",
        "camera_count": 4,
        "inference_seconds": 0.1,
    }
    path = tmp_path / "sidecar.npz"
    _save_sidecar(path, key1, sidecar)
    loaded = _load_sidecar(path, key1)
    assert loaded is not None
    np.testing.assert_array_equal(loaded["voxel_field"]["view_masks"], masks)


def test_plan_visibility_cameras_closed_room_and_backend_parity():
    import torch

    from gs_tiled_depth.semantic_inference import _plan_visibility_cameras

    room = _make_closed_room_mesh(width=6.0, height=3.0)
    ctx = {
        "up_axis": "Y",
        "voxel_size": 0.05,
        "normalization_scale": 1.0,
        "normalization_center": np.zeros(3, dtype=np.float64),
        "coordinate_transform": np.eye(3, dtype=np.float64),
        "meters_per_unit": 1.0,
    }
    origin = np.zeros(3, dtype=np.float64)
    cams_cpu, sids_cpu, focal_cpu, near_cpu, far_cpu = _plan_visibility_cameras(
        room, origin, ctx, "indoor_freespace", (512, 512), raycast_backend="cpu"
    )
    assert 0 < len(cams_cpu) <= 16
    assert len(sids_cpu) == len(cams_cpu)
    assert len(set(sids_cpu)) >= 2
    assert focal_cpu > 0.0 and near_cpu > 0.0 and far_cpu > near_cpu

    if torch.cuda.is_available():
        cams_gpu, sids_gpu, focal_gpu, near_gpu, far_gpu = _plan_visibility_cameras(
            room,
            origin,
            ctx,
            "indoor_freespace",
            (512, 512),
            device="cuda:0",
            raycast_backend="cuda",
        )
        assert len(cams_gpu) == len(cams_cpu)
        assert sids_gpu == sids_cpu
        assert focal_gpu == pytest.approx(focal_cpu)
        assert near_gpu == pytest.approx(near_cpu)
        assert far_gpu == pytest.approx(far_cpu)
        for (c2w_g, w2c_g), (c2w_c, w2c_c) in zip(cams_gpu, cams_cpu, strict=True):
            np.testing.assert_allclose(c2w_g, c2w_c, rtol=1e-5, atol=1e-5)
            np.testing.assert_allclose(w2c_g, w2c_c, rtol=1e-5, atol=1e-5)


def test_semantic_breakdown_sorted_unique_indices_match_boolean_mask():
    from gs_tiled_depth.semantic_inference import (
        FLOOR_ID,
        OBSTACLE_ID,
        STAIRS_ID,
        UNKNOWN_ID,
        WALL_ID,
        semantic_breakdown,
    )

    areas = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], dtype=np.float64)
    labels = np.array([FLOOR_ID, WALL_ID, STAIRS_ID, STAIRS_ID, OBSTACLE_ID, UNKNOWN_ID])
    confs = np.array([0.9, 0.9, 0.9, 0.9, 0.8, 0.9], dtype=np.float32)
    views = np.array([2, 2, 1, 3, 2, 3], dtype=np.int32)

    unsorted_repeated = np.array([4, 2, 0, 2, 3, 4, 1, 0], dtype=np.int64)
    mask = np.zeros(len(areas), dtype=bool)
    mask[unsorted_repeated] = True

    from_mask = semantic_breakdown(mask, areas, labels, confs, views, 0.5, 2, veto_stairs=True)
    from_unique = semantic_breakdown(
        np.unique(unsorted_repeated), areas, labels, confs, views, 0.5, 2, veto_stairs=True
    )
    assert from_unique == from_mask
    # Face 2 is STAIRS_ID with views=1 (< 2) so only face 3 (area 4.0) counts.
    assert from_unique["stairs_frac"] == pytest.approx(4.0 / 15.0)

    empty = semantic_breakdown(np.array([], dtype=np.int64), areas, labels, confs, views, 0.5, 2)
    assert empty["stairs_frac"] == 0.0
