"""Geometry and pipeline regressions for opt-in adaptive remeshing."""

from __future__ import annotations

import importlib
from pathlib import Path

import numpy as np
import pytest
import trimesh
import yaml

from gs_tiled_depth.adaptive_remeshing import adaptive_remesh
from gs_tiled_depth.config import load_config
from gs_tiled_depth.meshops import apply_pipeline

SAMPLE = Path(__file__).resolve().parents[1] / "pipeline_config.indoor.sample.yaml"
SETTINGS = {
    "enabled": True,
    "min_edge_length": 0.03,
    "max_edge_length": 0.15,
    "feature_angle_degrees": 45.0,
    "max_displacement": 0.025,
    "max_surface_error": 0.01,
    "max_triangle_growth_ratio": 1.20,
    "iterations": 2,
}


def _grid(*, opening: bool = False, profile: str = "flat") -> trimesh.Trimesh:
    """An open grid with alternating rows of long and skinny triangles."""
    xy = np.arange(11, dtype=float) * 0.1
    xy[1::2] -= 0.08
    x, y = np.meshgrid(xy, xy)
    z = np.zeros_like(x)
    if profile == "ramp":
        z = np.minimum(np.maximum(x - 0.3, 0.0), 0.4) / 2.0
    elif profile == "folded":
        z = 1.25 * np.maximum(y - 0.4, 0.0)
    elif profile == "stairs":
        z = np.maximum(0.0, np.minimum(0.2, (x - 0.4) * 10.0))
    vertices = np.column_stack((x.ravel(), y.ravel(), z.ravel()))
    faces = []
    for row in range(10):
        for col in range(10):
            if opening and 4 <= row < 6 and 4 <= col < 6:
                continue
            lo = row * 11 + col
            faces.extend(((lo, lo + 1, lo + 12), (lo, lo + 12, lo + 11)))
    mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
    mesh.remove_unreferenced_vertices()
    return mesh


def _edges(mesh: trimesh.Trimesh, *, boundary_only: bool = False) -> set:
    edges = mesh.edges_unique
    if boundary_only:
        counts = np.bincount(mesh.edges_unique_inverse, minlength=len(edges))
        edges = edges[counts == 1]
    return {tuple(sorted((tuple(mesh.vertices[a]), tuple(mesh.vertices[b])))) for a, b in edges}


def _faces(mesh: trimesh.Trimesh, mask: np.ndarray | None = None) -> set:
    triangles = mesh.triangles if mask is None else mesh.triangles[mask]
    return {tuple(sorted(map(tuple, tri))) for tri in triangles}


def test_irregular_open_sheet_improves_minimum_angles_and_keeps_opening() -> None:
    mesh = _grid(opening=True)
    original_vertices = mesh.vertices.copy()
    original_faces = mesh.faces.copy()
    metrics: dict = {}
    result = adaptive_remesh(mesh, SETTINGS, metrics=metrics, log=lambda _: None)

    assert metrics["accepted_patches"] > 0
    skinny_angle = np.deg2rad(10.0)
    before_skinny = np.count_nonzero(mesh.face_angles.min(axis=1) < skinny_angle)
    after_skinny = np.count_nonzero(result.face_angles.min(axis=1) < skinny_angle)
    assert after_skinny < before_skinny
    assert len(result.faces) <= int(len(mesh.faces) * SETTINGS["max_triangle_growth_ratio"])
    assert np.all(result.face_normals[:, 2] > 0)
    assert np.all(result.area_faces > 0)
    assert _edges(result, boundary_only=True) == _edges(mesh, boundary_only=True)
    np.testing.assert_array_equal(mesh.vertices, original_vertices)
    np.testing.assert_array_equal(mesh.faces, original_faces)


@pytest.mark.parametrize("profile", ["folded", "ramp", "stairs"])
def test_preserves_structural_faces_seams_and_sharp_edges(profile: str) -> None:
    mesh = _grid(profile=profile)
    protected = mesh.triangles_center[:, 0] < 0.17
    seam = mesh.vertices[np.isclose(mesh.vertices[:, 0], 0.6), 0][0]
    seam_edges = {edge for edge in _edges(mesh) if all(np.isclose(pt[0], seam) for pt in edge)}
    sharp_adjacencies = mesh.face_adjacency_angles >= np.deg2rad(45.0)
    sharp_edges = {
        tuple(sorted(map(tuple, mesh.vertices[edge])))
        for edge in mesh.face_adjacency_edges[sharp_adjacencies]
    }
    labels = (mesh.triangles_center[:, 0] >= 0.8).astype(int)
    semantic_edges = {
        tuple(sorted(map(tuple, mesh.vertices[edge])))
        for edge in mesh.face_adjacency_edges[
            labels[mesh.face_adjacency[:, 0]] != labels[mesh.face_adjacency[:, 1]]
        ]
    }
    metrics: dict = {}
    result = adaptive_remesh(
        mesh,
        SETTINGS,
        metrics=metrics,
        protected_face_mask=protected,
        semantic_labels=labels,
        seam_planes={0: np.array([seam])},
        log=lambda _: None,
    )

    assert metrics["accepted_patches"] > 0
    assert _faces(mesh, protected) <= _faces(result)
    assert seam_edges | sharp_edges | semantic_edges <= _edges(result)
    assert _edges(result, boundary_only=True) == _edges(mesh, boundary_only=True)


def test_thin_barrier_keeps_both_sides() -> None:
    first = _grid()
    second = _grid()
    second.apply_translation([0.0, 0.0, 0.003])
    second.invert()
    mesh = trimesh.util.concatenate((first, second))
    result = adaptive_remesh(mesh, SETTINGS, log=lambda _: None)

    assert _edges(result, boundary_only=True) == _edges(mesh, boundary_only=True)
    assert len(result.split(only_watertight=False)) == 2
    for z in (0.0, 0.003):
        assert np.any(np.isclose(result.vertices[:, 2], z, atol=1e-7))
    assert np.all(
        np.isclose(result.vertices[:, 2], 0.0, atol=1e-7)
        | np.isclose(result.vertices[:, 2], 0.003, atol=1e-7)
    )


def test_rejects_local_edit_without_changing_geometry(monkeypatch: pytest.MonkeyPatch) -> None:
    module = importlib.import_module("gs_tiled_depth.adaptive_remeshing")
    mesh = _grid()
    validate = module.validate_local_edit
    vetoes = []

    def reject(*args, **kwargs):
        validation = validate(*args, **kwargs)
        vetoes.append(True)
        return {
            **validation,
            "accepted": False,
            "reasons": [*validation["reasons"], "surface_error_exceeded"],
        }

    monkeypatch.setattr(module, "validate_local_edit", reject)
    metrics: dict = {}
    result = adaptive_remesh(mesh, SETTINGS, metrics=metrics, log=lambda _: None)
    assert vetoes
    assert metrics["rolled_back_patches"] > 0
    assert metrics["accepted_patches"] == 0
    np.testing.assert_array_equal(mesh.vertices, result.vertices)
    np.testing.assert_array_equal(mesh.faces, result.faces)


def _pipeline_config() -> dict:
    config = load_config(SAMPLE)
    post = config["pipelines"]["mesh_postprocess"]
    for stage in ("cleaning", "hole_filling", "smoothing", "simplification"):
        post[stage]["enabled"] = False
    for surface in ("floor", "walls", "ceiling", "stairs"):
        post["plane_flattening"][surface] = False
    post["plane_flattening"]["semantic"]["enabled"] = False
    return config


def test_remeshing_checkpoint_reuse_and_invalidation(tmp_path: Path) -> None:
    config = _pipeline_config()
    post = config["pipelines"]["mesh_postprocess"]
    mesh = _grid()
    opts = {"checkpoint_dir": tmp_path, "checkpoint_base_key": "base", "log": lambda _: None}
    disabled = apply_pipeline(mesh.copy(), config, **opts)
    np.testing.assert_array_equal(disabled.vertices, mesh.vertices)
    np.testing.assert_array_equal(disabled.faces, mesh.faces)

    post["remeshing"].update(SETTINGS)
    cold_metrics: dict = {}
    cold = apply_pipeline(mesh.copy(), config, stage_metrics=cold_metrics, **opts)
    assert cold_metrics["remeshing"]["accepted_patches"] > 0

    reused: list[str] = []
    resumed_metrics: dict = {}
    resumed = apply_pipeline(
        mesh.copy(), config, stage_metrics=resumed_metrics, reused_stages=reused, **opts
    )
    assert reused == ["remeshing"]
    assert resumed_metrics == cold_metrics
    np.testing.assert_array_equal(resumed.vertices, cold.vertices)
    np.testing.assert_array_equal(resumed.faces, cold.faces)

    reused.clear()
    post["remeshing"]["max_edge_length"] = 0.19
    apply_pipeline(mesh.copy(), config, reused_stages=reused, **opts)
    assert not reused

    for position, tolerance in ((0.4, 1e-6), (0.6, 1e-6), (0.6, 1e-4)):
        opts["seam_planes"] = {0: np.array([position])}
        opts["seam_tolerance"] = tolerance
        apply_pipeline(mesh.copy(), config, reused_stages=reused, **opts)
        assert not reused

    apply_pipeline(mesh.copy(), config, reused_stages=reused, **opts)
    assert reused == ["remeshing"]


@pytest.mark.parametrize(
    ("key", "bad"),
    [
        ("max_edge_length", 0.001),
        ("min_edge_length", 0.0),
        ("max_surface_error", float("nan")),
        ("max_displacement", -0.01),
        ("max_triangle_growth_ratio", 0.9),
        ("feature_angle_degrees", 181.0),
        ("iterations", True),
    ],
)
def test_rejects_invalid_remeshing_settings(tmp_path: Path, key: str, bad: object) -> None:
    config = yaml.safe_load(SAMPLE.read_text(encoding="utf-8"))
    config["pipelines"]["mesh_postprocess"]["remeshing"] = {**SETTINGS, key: bad}
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    with pytest.raises(ValueError, match="remeshing"):
        load_config(path)


def test_config_without_remeshing_is_disabled(tmp_path: Path) -> None:
    config = yaml.safe_load(SAMPLE.read_text(encoding="utf-8"))
    del config["pipelines"]["mesh_postprocess"]["remeshing"]
    path = tmp_path / "legacy.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    assert load_config(path)["pipelines"]["mesh_postprocess"]["remeshing"]["enabled"] is False


@pytest.mark.parametrize("replace_vertices", [False, True])
def test_corrected_face_protection_reaches_shrinkwrap_after_resume(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, replace_vertices: bool
) -> None:
    meshops = importlib.import_module("gs_tiled_depth.meshops")
    config = _pipeline_config()
    post = config["pipelines"]["mesh_postprocess"]
    post["plane_flattening"]["floor"] = True
    post["remeshing"].update(SETTINGS)
    mesh = _grid()
    capture = {}

    def correct(source, *_args, **_kwargs):
        vertices = source.vertices.copy()
        vertices[0, 2] = 0.01
        if replace_vertices:
            source.vertices = vertices
            return source
        return trimesh.Trimesh(vertices=vertices, faces=source.faces, process=False)

    def remesh(source, *_args, protected_face_mask, **_kwargs):
        capture["remeshing"] = True
        np.testing.assert_array_equal(protected_face_mask, np.any(source.faces == 0, axis=1))
        return trimesh.Trimesh(vertices=source.vertices, faces=source.faces[::-1], process=False)

    def shrinkwrap(source, *_args, protected_face_mask, **_kwargs):
        np.testing.assert_array_equal(protected_face_mask, np.any(source.faces == 0, axis=1))
        capture["shrinkwrap"] = True
        return source

    monkeypatch.setattr(meshops, "flatten_mesh_planes", correct)
    remeshing = importlib.import_module("gs_tiled_depth.adaptive_remeshing")
    monkeypatch.setattr(remeshing, "adaptive_remesh", remesh)
    monkeypatch.setattr(meshops, "shrinkwrap_mesh", shrinkwrap)
    opts = {"checkpoint_dir": tmp_path, "checkpoint_base_key": "base", "log": lambda _: None}
    standalone = apply_pipeline(mesh.copy(), config, **opts)
    assert capture == {"remeshing": True}

    capture.clear()
    post["local_shrinkwrap"]["enabled"] = True
    reused: list[str] = []
    cold = apply_pipeline(mesh.copy(), config, reused_stages=reused, **opts)
    assert capture == {"remeshing": True, "shrinkwrap": True}
    assert reused == ["plane_flattening"]
    np.testing.assert_array_equal(standalone.vertices, cold.vertices)
    np.testing.assert_array_equal(standalone.faces, cold.faces)

    capture.clear()
    (tmp_path / "postprocess-local_shrinkwrap.npz").unlink()
    reused.clear()
    resumed = apply_pipeline(mesh.copy(), config, reused_stages=reused, **opts)
    assert capture["shrinkwrap"]
    assert reused == ["plane_flattening", "remeshing"]
    np.testing.assert_array_equal(cold.vertices, resumed.vertices)
    np.testing.assert_array_equal(cold.faces, resumed.faces)


def test_empty_stair_mask_is_not_reused_after_simplification(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    meshops = importlib.import_module("gs_tiled_depth.meshops")
    semantic = importlib.import_module("gs_tiled_depth.semantic_inference")
    stairs = importlib.import_module("gs_tiled_depth.stair_flattening")
    config = _pipeline_config()
    post = config["pipelines"]["mesh_postprocess"]
    post["simplification"]["enabled"] = True
    post["plane_flattening"].update(stairs=True, stairs_mode="flatten")
    post["plane_flattening"]["semantic"]["enabled"] = True
    post["remeshing"].update(SETTINGS)

    def inference(source, *_args, **_kwargs):
        return {
            "labels": np.zeros(len(source.faces), dtype=np.uint8),
            "confidences": np.ones(len(source.faces), dtype=np.float32),
        }

    def empty_stairs(source, *_args, **_kwargs):
        return source, np.zeros(len(source.faces), dtype=bool)

    def simplify(source, *_args, **_kwargs):
        return trimesh.Trimesh(vertices=source.vertices, faces=source.faces[::2], process=False)

    seen = []

    def remesh(source, *_args, protected_face_mask, semantic_labels, **_kwargs):
        assert len(semantic_labels) == len(source.faces)
        assert protected_face_mask is None or not np.any(protected_face_mask)
        if protected_face_mask is not None:
            assert len(protected_face_mask) == len(source.faces)
        seen.append(len(source.faces))
        return source

    monkeypatch.setattr(semantic, "run_semantic_inference", inference)
    monkeypatch.setattr(
        semantic, "reproject_semantic_labels", lambda _data, mesh, _v, **_kw: inference(mesh)
    )
    monkeypatch.setattr(stairs, "flatten_stairs", empty_stairs)
    monkeypatch.setattr(meshops, "simplify_mesh", simplify)
    remeshing = importlib.import_module("gs_tiled_depth.adaptive_remeshing")
    monkeypatch.setattr(remeshing, "adaptive_remesh", remesh)
    mesh = _grid()
    apply_pipeline(mesh, config, semantic_context={}, log=lambda _: None)
    assert seen == [len(mesh.faces) // 2]


def test_guard_rejects_replacement_of_t_junction_at_reconstruction_tolerance() -> None:
    stage = importlib.import_module("gs_tiled_depth.adaptive_remeshing")
    from gs_tiled_depth.mesh_validation import validate_local_edit

    def seam_pair(origin: float, gap: float):
        vertices = np.array(
            [[0.0, 0.0, 0.0], [0.2, 0.0, 0.0], [0.1, 0.1, 0.0], [0.1, -gap, 0.0], [0.1, -0.1, 0.0]]
        )
        vertices[:, 0] += origin
        return trimesh.Trimesh(
            vertices=vertices, faces=[[0, 1, 2], [0, 4, 3], [3, 4, 1]], process=False
        )

    first = seam_pair(0.0, 0.0025)
    before = trimesh.util.concatenate((first, seam_pair(0.4, 0.0025), seam_pair(0.8, 0.0035)))
    after = trimesh.util.concatenate((first, seam_pair(0.4, 0.0035), seam_pair(0.8, 0.0025)))
    voxel = 0.03
    aggregate = validate_local_edit(before, after, voxel_size=voxel)
    assert aggregate["accepted"]
    assert aggregate["before"]["counts"]["t_junctions"] == 2
    assert aggregate["after"]["counts"]["t_junctions"] == 2

    edited = np.arange(len(before.faces)) >= len(first.faces)
    unchanged_reasons, _ = stage._patch_quality_gate(
        before, before, edited, edited, SETTINGS, voxel
    )
    assert not unchanged_reasons
    reasons, _ = stage._patch_quality_gate(before, after, edited, edited, SETTINGS, voxel)
    assert any("t_junction" in reason for reason in reasons)


def test_tolerance_post_plane_flattening_propagates_remesh_protection_mask(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    meshops = importlib.import_module("gs_tiled_depth.meshops")
    remeshing = importlib.import_module("gs_tiled_depth.adaptive_remeshing")
    config = _pipeline_config()
    post = config["pipelines"]["mesh_postprocess"]
    post["plane_flattening"]["floor"] = True
    post["simplification"].update(enabled=True, mode="tolerance")
    post["simplification"]["tolerance"]["post_plane_flattening"] = True
    post["remeshing"].update(SETTINGS)

    mesh = _grid()

    def correct(source, *_args, **_kwargs):
        # Replace face 0's vertex coordinate so face 0 is flagged protected for remeshing.
        vertices = source.vertices.copy()
        vertices[0, 2] = 0.02
        return trimesh.Trimesh(vertices=vertices, faces=source.faces.copy(), process=False)

    def simplify(source, *_args, **_kwargs):
        # Keep face 0 (protected) and drop half of the remaining faces (reindexing faces).
        keep_indices = np.concatenate(([0], np.arange(1, len(source.faces), 2)))
        return trimesh.Trimesh(
            vertices=source.vertices.copy(), faces=source.faces[keep_indices], process=False
        )

    seen_masks: list[np.ndarray | None] = []

    def remesh(source, *_args, protected_face_mask, **_kwargs):
        seen_masks.append(None if protected_face_mask is None else protected_face_mask.copy())
        return source

    monkeypatch.setattr(meshops, "flatten_mesh_planes", correct)
    monkeypatch.setattr(meshops, "simplify_mesh", simplify)
    monkeypatch.setattr(remeshing, "adaptive_remesh", remesh)

    opts = {"checkpoint_dir": tmp_path, "checkpoint_base_key": "base", "log": lambda _: None}
    out = apply_pipeline(mesh.copy(), config, **opts)

    expected_face_count = 1 + len(range(1, len(mesh.faces), 2))
    assert len(out.faces) == expected_face_count
    assert len(seen_masks) == 1
    mask = seen_masks[0]
    assert mask is not None
    assert len(mask) == expected_face_count
    expected_mask = np.any(out.faces == 0, axis=1)
    np.testing.assert_array_equal(mask, expected_mask)

    # Saved simplification checkpoint must also store the propagated mask.
    saved = np.load(tmp_path / "postprocess-simplification.npz", allow_pickle=False)
    np.testing.assert_array_equal(saved["extra_remesh_protected_mask"], expected_mask)

    # Resuming after simplification runs remeshing cleanly with the propagated mask.
    (tmp_path / "postprocess-remeshing.npz").unlink()
    seen_masks.clear()
    reused: list[str] = []
    apply_pipeline(mesh.copy(), config, reused_stages=reused, **opts)
    assert reused == ["plane_flattening", "simplification"]
    assert len(seen_masks) == 1
    np.testing.assert_array_equal(seen_masks[0], expected_mask)


def test_tolerance_pre_plane_flattening_propagates_tread_mask_without_inversion(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    meshops = importlib.import_module("gs_tiled_depth.meshops")
    semantic = importlib.import_module("gs_tiled_depth.semantic_inference")
    stairs = importlib.import_module("gs_tiled_depth.stair_flattening")
    remeshing = importlib.import_module("gs_tiled_depth.adaptive_remeshing")
    config = _pipeline_config()
    post = config["pipelines"]["mesh_postprocess"]
    post["simplification"].update(enabled=True, mode="tolerance")
    post["simplification"]["tolerance"]["post_plane_flattening"] = False
    post["plane_flattening"].update(stairs=True, stairs_mode="flatten")
    post["plane_flattening"]["semantic"]["enabled"] = True
    post["remeshing"].update(SETTINGS)

    mesh = _grid()

    def inference(source, *_args, **_kwargs):
        return {
            "labels": np.zeros(len(source.faces), dtype=np.uint8),
            "confidences": np.ones(len(source.faces), dtype=np.float32),
        }

    def flatten_stairs(source, *_args, **_kwargs):
        tread_mask = np.zeros(len(source.faces), dtype=bool)
        tread_mask[0] = True
        return source, tread_mask

    def simplify(source, *_args, **_kwargs):
        keep_indices = np.concatenate(([0], np.arange(1, len(source.faces), 2)))
        return trimesh.Trimesh(
            vertices=source.vertices.copy(), faces=source.faces[keep_indices], process=False
        )

    seen_masks: list[np.ndarray | None] = []

    def remesh(source, *_args, protected_face_mask, **_kwargs):
        seen_masks.append(None if protected_face_mask is None else protected_face_mask.copy())
        return source

    monkeypatch.setattr(semantic, "run_semantic_inference", inference)
    monkeypatch.setattr(
        semantic, "reproject_semantic_labels", lambda _data, m, _v, **_kw: inference(m)
    )
    monkeypatch.setattr(stairs, "flatten_stairs", flatten_stairs)
    monkeypatch.setattr(meshops, "simplify_mesh", simplify)
    monkeypatch.setattr(remeshing, "adaptive_remesh", remesh)

    out = apply_pipeline(mesh.copy(), config, semantic_context={}, log=lambda _: None)
    assert len(seen_masks) == 1
    mask = seen_masks[0]
    assert mask is not None
    expected = np.zeros(len(out.faces), dtype=bool)
    expected[0] = True
    np.testing.assert_array_equal(mask, expected)


def test_stale_remesh_protection_mask_from_checkpoint_drops_and_continues(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    meshops = importlib.import_module("gs_tiled_depth.meshops")
    remeshing = importlib.import_module("gs_tiled_depth.adaptive_remeshing")
    config = _pipeline_config()
    post = config["pipelines"]["mesh_postprocess"]
    post["plane_flattening"]["floor"] = True
    post["simplification"].update(enabled=True, mode="tolerance")
    post["simplification"]["tolerance"]["post_plane_flattening"] = True
    post["remeshing"].update(SETTINGS)

    mesh = _grid()

    def correct(source, *_args, **_kwargs):
        vertices = source.vertices.copy()
        vertices[0, 2] = 0.02
        return trimesh.Trimesh(vertices=vertices, faces=source.faces.copy(), process=False)

    def simplify(source, *_args, **_kwargs):
        return trimesh.Trimesh(
            vertices=source.vertices.copy(), faces=source.faces[::2], process=False
        )

    seen_masks: list[np.ndarray | None] = []

    def remesh(source, *_args, protected_face_mask, **_kwargs):
        seen_masks.append(protected_face_mask)
        return source

    monkeypatch.setattr(meshops, "flatten_mesh_planes", correct)
    monkeypatch.setattr(meshops, "simplify_mesh", simplify)
    monkeypatch.setattr(remeshing, "adaptive_remesh", remesh)

    opts = {"checkpoint_dir": tmp_path, "checkpoint_base_key": "base", "log": lambda _: None}
    apply_pipeline(mesh.copy(), config, **opts)

    # Corrupt the saved simplification checkpoint with a stale pre-decimation mask.
    simp_ckpt = tmp_path / "postprocess-simplification.npz"
    with np.load(simp_ckpt, allow_pickle=False) as data:
        arrays = {k: data[k] for k in data.files}
    arrays["extra_remesh_protected_mask"] = np.ones(len(mesh.faces) + 5, dtype=bool)
    np.savez(simp_ckpt, **arrays)
    (tmp_path / "postprocess-remeshing.npz").unlink()

    logs: list[str] = []
    seen_masks.clear()
    reused: list[str] = []
    apply_pipeline(
        mesh.copy(),
        config,
        checkpoint_dir=tmp_path,
        checkpoint_base_key="base",
        reused_stages=reused,
        log=logs.append,
    )
    assert reused == ["plane_flattening", "simplification"]
    assert seen_masks == [None]
    assert any("stale" in line and "dropping the mask" in line for line in logs)


def test_unchanged_faces_matches_remapped_and_perturbed_vertices() -> None:
    from gs_tiled_depth.meshops import _unchanged_faces

    verts = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.0, 0.0, 0.0],  # exact duplicate of vertex 0
        ],
        dtype=np.float64,
    )
    faces = np.array([[0, 1, 2], [4, 2, 1], [1, 3, 2]], dtype=np.int64)
    perm = np.array([3, 2, 1, 0], dtype=np.int64)
    inv = np.argsort(perm)
    cur_verts = verts[perm].copy()
    # Perturb vertex 3 within tolerance (32 * eps) and move vertex 2 outside tolerance.
    cur_verts[inv[3], 0] += 1e-15
    cur_faces = np.array([[inv[0], inv[1], inv[2]], [inv[1], inv[3], inv[2]]], dtype=np.int64)
    moved_verts = cur_verts.copy()
    moved_verts[inv[3], 0] += 1e-6

    unchanged = _unchanged_faces(
        verts, faces, trimesh.Trimesh(cur_verts, cur_faces, process=False), None
    )
    np.testing.assert_array_equal(unchanged, [True, True])

    with_excl = _unchanged_faces(
        verts,
        faces,
        trimesh.Trimesh(cur_verts, cur_faces, process=False),
        np.array([False, False, True], dtype=bool),
    )
    np.testing.assert_array_equal(with_excl, [True, False])

    after_move = _unchanged_faces(
        verts, faces, trimesh.Trimesh(moved_verts, cur_faces, process=False), None
    )
    np.testing.assert_array_equal(after_move, [True, False])
