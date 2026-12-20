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
    _import_semantic_dependencies,
    _save_sidecar,
    _sidecar_cache_key,
    map_label_to_coarse,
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
