"""Tests for signed input up axes (-Y, -Z) and configurable output.up_axis."""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import trimesh
import yaml
from scipy.spatial.transform import Rotation

from gs_tiled_depth import stitched
from gs_tiled_depth.cli import main
from gs_tiled_depth.config import load_config, output_up_axis
from gs_tiled_depth.gaussian_geometry import (
    INPUT_UP_AXES,
    _normalize_scene_bounds,
    _transformed_quaternions,
    axis_rotation_matrix,
    axis_rotation_x_degrees,
    positive_up_axis,
    up_axis_to_z_matrix,
)
from gs_tiled_depth.mesh_plane_flattening import flatten_mesh_planes
from gs_tiled_depth.meshio import load_mesh, rotate_mesh_in_place, save_mesh, usd_scene_settings
from gs_tiled_depth.meshops import _compute_postprocess_stage_keys, _select_enabled_stages
from gs_tiled_depth.semantic_inference.sidecar import _sidecar_cache_key

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _sample_config() -> dict:
    config = load_config(PROJECT_ROOT / "pipeline_config.outdoor.sample.yaml")
    pf = config["pipelines"]["mesh_postprocess"]["plane_flattening"]
    pf["stairs"] = False
    pf["semantic"]["enabled"] = False
    return config


def _write_ply(path: Path, positions: np.ndarray, quats: np.ndarray | None = None) -> Path:
    positions = np.asarray(positions, dtype=np.float64)
    count = len(positions)
    if quats is None:
        quats = np.tile(np.asarray([1.0, 0.0, 0.0, 0.0], dtype=np.float64), (count, 1))
    else:
        quats = np.asarray(quats, dtype=np.float64)
    values = np.column_stack(
        (
            positions,
            np.full(count, 4.0, dtype=np.float64),
            np.full((count, 3), -2.2, dtype=np.float64),
            quats,
        )
    ).astype("<f8")
    header = (
        "ply\nformat binary_little_endian 1.0\n"
        f"element vertex {count}\n"
        "property double x\nproperty double y\nproperty double z\n"
        "property double opacity\n"
        "property double scale_0\nproperty double scale_1\nproperty double scale_2\n"
        "property double rot_0\nproperty double rot_1\nproperty double rot_2\nproperty double rot_3\n"
        "end_header\n"
    )
    path.write_bytes(header.encode("ascii") + values.tobytes())
    return path


def _mock_cuda(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(torch.cuda, "set_device", lambda device: None)
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda device=None: None)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda device=None: 0)
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: False)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)


def _metadata_kwargs(**overrides):
    base = {
        "source_sha256": "abc123",
        "tile_size": 1.0,
        "overlap": 0.1,
        "voxel_size": 0.05,
        "views": 8,
        "resolution": (64, 64),
        "fov_degrees": 60.0,
        "alpha_threshold": 0.5,
        "camera_margin": 1.1,
        "clip_radius_factor": 2.0,
        "truncation_voxels": 4.0,
        "anchor_center": None,
        "anchor_size": None,
        "weld_match_tolerance_voxels": 0.5,
        "seam_plane_tolerance_voxels": 0.001,
        "normalization_scale": 1.0,
        "normalization_center": np.zeros(3, dtype=np.float64),
        "normalized_tile_size": 1.0,
        "normalized_overlap": 0.1,
        "normalized_voxel_size": 0.05,
        "depth_method": "expected",
        "camera_layout": "orbit",
        "nbv_settings": {},
        "meters_per_unit": 1.0,
        "tsdf_backend": "open3d_scalable",
        "tsdf_settings": {"backend": "open3d_scalable"},
        "use_3d_tiling": False,
        "vertical_tile_size": None,
        "vertical_overlap": 0.0,
        "vertical_grid_origin": 0.0,
        "normalized_vertical_origin": None,
        "floater_removal": {"enabled": False},
        "tile_simplification_enabled": False,
        "tile_simplification_ratio": 1.0,
        "tile_simplification_preserve_border": True,
        "up_axis": "Y",
        "selected_tiles": None,
    }
    base.update(overrides)
    return base


@pytest.mark.parametrize("up_axis", INPUT_UP_AXES)
def test_config_accepts_signed_input_and_defaults_output_to_z(tmp_path, up_axis):
    cfg = _sample_config()
    cfg["scene"]["up_axis"] = up_axis
    cfg.pop("output", None)
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")

    loaded = load_config(path)
    assert loaded["scene"]["up_axis"] == up_axis
    assert loaded["output"]["up_axis"] == "Z"
    assert output_up_axis(loaded) == "Z"


@pytest.mark.parametrize("bad_output", ["-Y", "-Z", "X", 1])
def test_config_rejects_invalid_output_up_axis(tmp_path, bad_output):
    cfg = _sample_config()
    cfg["output"] = {"up_axis": bad_output}
    path = tmp_path / "bad.yaml"
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    with pytest.raises(ValueError, match="output.up_axis must be Y or Z"):
        load_config(path)


def test_axis_rotations_are_exact_proper_and_compose():
    up_vectors = {
        "Y": np.array([0.0, 1.0, 0.0]),
        "Z": np.array([0.0, 0.0, 1.0]),
        "-Y": np.array([0.0, -1.0, 0.0]),
        "-Z": np.array([0.0, 0.0, -1.0]),
    }
    for src in INPUT_UP_AXES:
        assert positive_up_axis(src) == src.lstrip("-")
        for dst in INPUT_UP_AXES:
            mat = axis_rotation_matrix(src, dst)
            deg = axis_rotation_x_degrees(src, dst)
            np.testing.assert_allclose(mat @ mat.T, np.eye(3), atol=1e-12)
            assert np.isclose(np.linalg.det(mat), 1.0)
            np.testing.assert_allclose(mat @ up_vectors[src], up_vectors[dst], atol=1e-12)
            np.testing.assert_allclose(
                Rotation.from_euler("x", deg, degrees=True).as_matrix(), mat, atol=1e-12
            )
            for mid in INPUT_UP_AXES:
                np.testing.assert_allclose(
                    axis_rotation_matrix(mid, dst) @ axis_rotation_matrix(src, mid),
                    mat,
                    atol=1e-12,
                )


def test_normalize_scene_bounds_and_quaternions_for_all_input_axes():
    source_quat = np.asarray([0.5, -0.3, 0.6, 0.54], dtype=np.float64)
    source_quat /= np.linalg.norm(source_quat)
    source_rot = Rotation.from_quat(source_quat[[1, 2, 3, 0]]).as_matrix()
    data = SimpleNamespace(
        columns={f"rot_{axis}": np.asarray([source_quat[axis]]) for axis in range(4)}
    )
    minimum = np.asarray([-2.0, -3.0, -4.0], dtype=np.float64)
    maximum = np.asarray([5.0, 6.0, 7.0], dtype=np.float64)
    corners = np.asarray(
        [
            [x, y, z]
            for x in (minimum[0], maximum[0])
            for y in (minimum[1], maximum[1])
            for z in (minimum[2], maximum[2])
        ]
    )
    for up_axis in INPUT_UP_AXES:
        rot = up_axis_to_z_matrix(up_axis)
        transformed = _transformed_quaternions(data, np.asarray([0]), up_axis)[0]
        got_rot = Rotation.from_quat(transformed[[1, 2, 3, 0]]).as_matrix()
        np.testing.assert_allclose(got_rot, rot @ source_rot, atol=1e-6)

        center, scale, norm_min, norm_max = _normalize_scene_bounds(minimum, maximum, up_axis)
        rotated_corners = corners @ rot.T
        np.testing.assert_allclose(
            center, (rotated_corners.min(axis=0) + rotated_corners.max(axis=0)) / 2.0
        )
        np.testing.assert_allclose(
            norm_min, (rotated_corners.min(axis=0) - center) * scale, atol=1e-12
        )
        np.testing.assert_allclose(
            norm_max, (rotated_corners.max(axis=0) - center) * scale, atol=1e-12
        )


def test_checkpoint_hashes_depend_on_input_sign_not_output_up_axis():
    hashes = {
        axis: hashlib.sha256(
            json.dumps(
                stitched._build_generation_metadata(**_metadata_kwargs(up_axis=axis)),
                sort_keys=True,
            ).encode()
        ).hexdigest()
        for axis in INPUT_UP_AXES
    }
    assert len(set(hashes.values())) == 4

    cfg_z = _sample_config()
    cfg_z["scene"]["up_axis"] = "-Y"
    cfg_z["output"]["up_axis"] = "Z"
    cfg_y = copy.deepcopy(cfg_z)
    cfg_y["output"]["up_axis"] = "Y"
    cfg_pos_y = copy.deepcopy(cfg_z)
    cfg_pos_y["scene"]["up_axis"] = "Y"

    def _keys(cfg):
        post = cfg["pipelines"]["mesh_postprocess"]
        pf = post["plane_flattening"]
        stages = _select_enabled_stages(
            post, pf["semantic"], semantic_enabled=False, post_plane_flattening=False
        )
        return _compute_postprocess_stage_keys(
            stages,
            "base",
            cfg,
            remeshing_enabled=False,
            post_plane_flattening=False,
            shrinkwrap_enabled=False,
            stairs_enabled=False,
            stairs_mode="flatten",
            seam_planes=None,
            seam_tolerance=0.0,
        )

    assert _keys(cfg_z) == _keys(cfg_y)
    assert _keys(cfg_z) != _keys(cfg_pos_y)

    mesh = trimesh.creation.box()
    ctx_pos = {
        "source_sha256": "abc",
        "up_axis": "Y",
        "ply_up_axis": "Y",
        "voxel_size": 0.03,
    }
    ctx_neg = {**ctx_pos, "ply_up_axis": "-Y"}
    sem_settings = {"model": "test", "camera_mode": "combined"}
    assert _sidecar_cache_key(ctx_pos, sem_settings, mesh) != _sidecar_cache_key(
        ctx_neg, sem_settings, mesh
    )


def test_reconstruct_signed_inputs_match_reference_and_reuse_checkpoints_on_output_axis_change(
    tmp_path, monkeypatch
):
    _mock_cuda(monkeypatch)

    def fake_render(data, indices, *args, **kwargs):
        vertices = np.asarray(
            [[-0.5, -0.25, -0.75], [0.5, -0.25, 0.25], [-0.5, 0.5, 0.5]],
            dtype=np.float64,
        )
        return vertices, np.asarray([[0, 1, 2]], dtype=np.int64), 3

    monkeypatch.setattr(stitched, "_render_tile_mesh", fake_render)

    z_points = np.asarray([[0, 0, 0], [2, 0, 0], [0, 4, 0], [0, 0, 6]], dtype=np.float64)
    results_z = {}
    for axis in ("Z", "Y", "-Y", "-Z"):
        ply_path = tmp_path / f"scene_{axis}.ply"
        pts = z_points @ up_axis_to_z_matrix(axis)
        _write_ply(ply_path, pts)
        cfg = _sample_config()
        cfg["scene"].update({"up_axis": axis, "meters_per_unit": 1.0})
        cfg["output"] = {"up_axis": "Z"}
        cfg["pipelines"]["reconstruction"]["floater_removal"]["enabled"] = False
        cfg["pipelines"]["reconstruction"]["virtual_depth"]["median_backend"] = "torch"
        cfg["pipelines"]["reconstruction"]["tiling"].update({"tile_size": 100.0, "overlap": 0.0})
        for stage in cfg["pipelines"]["mesh_postprocess"].values():
            if isinstance(stage, dict) and "enabled" in stage:
                stage["enabled"] = False
        cfg["pipelines"]["mesh_postprocess"]["plane_flattening"]["floor"] = False
        cfg_path = tmp_path / f"cfg_{axis}.yaml"
        cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
        out_z = tmp_path / f"out_{axis}_z.usdc"
        work_dir = tmp_path / f"work_{axis}"
        report_z = tmp_path / f"report_{axis}_z.json"
        assert (
            main(
                [
                    "reconstruct",
                    str(ply_path),
                    "--config",
                    str(cfg_path),
                    "--output",
                    str(out_z),
                    "--work-dir",
                    str(work_dir),
                    "--report",
                    str(report_z),
                ]
            )
            == 0
        )
        assert usd_scene_settings(out_z) == {"up_axis": "Z", "meters_per_unit": 1.0}
        results_z[axis] = load_mesh(out_z).vertices

        if axis == "-Y":
            cfg["output"] = {"up_axis": "Y"}
            cfg_y_path = tmp_path / "cfg_negy_y.yaml"
            cfg_y_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
            out_y = tmp_path / "out_negy_y.usdc"
            report_y = tmp_path / "report_negy_y.json"
            assert (
                main(
                    [
                        "reconstruct",
                        str(ply_path),
                        "--config",
                        str(cfg_y_path),
                        "--output",
                        str(out_y),
                        "--work-dir",
                        str(work_dir),
                        "--report",
                        str(report_y),
                    ]
                )
                == 0
            )
            report = json.loads(report_y.read_text(encoding="utf-8"))
            assert report["checkpoint_reused_tiles"] == report["tile_count"]
            assert report["stitched_checkpoint_reused"] is True
            assert usd_scene_settings(out_y) == {"up_axis": "Y", "meters_per_unit": 1.0}
            rotated = load_mesh(out_y).vertices @ axis_rotation_matrix("Y", "Z").T
            np.testing.assert_allclose(rotated, results_z["-Y"], atol=1e-5)

    for axis in ("Y", "-Y", "-Z"):
        np.testing.assert_allclose(results_z[axis], results_z["Z"], atol=1e-5)


@pytest.mark.parametrize("ext", [".ply", ".obj", ".stl", ".glb", ".usdc"])
def test_rotate_mesh_updates_vertices_and_normals_across_formats(tmp_path, ext):
    cfg = _sample_config()
    cfg["output"]["up_axis"] = "Z"
    vertices = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    mesh = trimesh.Trimesh(vertices=vertices, faces=[[0, 2, 1]], process=False)
    # Prime trimesh normal cache pointing +Y.
    np.testing.assert_allclose(mesh.face_normals[0], [0.0, 1.0, 0.0], atol=1e-12)

    rotate_mesh_in_place(mesh, axis_rotation_matrix("Y", "Z"))
    np.testing.assert_allclose(mesh.face_normals[0], [0.0, 0.0, 1.0], atol=1e-12)

    out = tmp_path / f"rotated{ext}"
    save_mesh(mesh, out, cfg, up_axis="Z")
    loaded = load_mesh(out)
    # Loaded triangle should have face normal pointing +Z (or +/-Z for STL vertex merging check).
    np.testing.assert_allclose(np.abs(loaded.face_normals[0]), [0.0, 0.0, 1.0], atol=1e-5)
    np.testing.assert_allclose(loaded.bounds[:, 2], [0.0, 0.0], atol=1e-5)


def _bumpy_floor_and_ceiling_y_up() -> trimesh.Trimesh:
    x, z = np.meshgrid(np.linspace(-1.0, 1.0, 15), np.linspace(-1.0, 1.0, 15))
    y_floor = 0.03 * np.sin(x * np.pi) * np.sin(z * np.pi)
    y_ceil = 2.5 + 0.01 * np.cos(x * np.pi)
    faces = []
    for row in range(14):
        for col in range(14):
            a = row * 15 + col
            faces.extend(([a, a + 15, a + 1], [a + 1, a + 15, a + 16]))
    floor = trimesh.Trimesh(
        vertices=np.column_stack((x.ravel(), y_floor.ravel(), z.ravel())),
        faces=faces,
        process=False,
    )
    ceiling_faces = np.asarray(faces)[:, ::-1]
    ceiling = trimesh.Trimesh(
        vertices=np.column_stack((x.ravel(), y_ceil.ravel(), z.ravel())),
        faces=ceiling_faces,
        process=False,
    )
    return trimesh.util.concatenate([floor, ceiling])


@pytest.mark.parametrize("up_axis", ["-Y", "-Z"])
def test_plane_flattening_selects_physical_floor_for_negative_up(up_axis):
    base_y = _bumpy_floor_and_ceiling_y_up()
    rot_y_to_input = axis_rotation_matrix("Y", up_axis)
    rot_input_to_y = axis_rotation_matrix(up_axis, "Y")
    input_mesh = trimesh.Trimesh(
        vertices=base_y.vertices @ rot_y_to_input.T,
        faces=base_y.faces.copy(),
        process=False,
    )
    settings = {"floor": True, "walls": False, "ceiling": False}
    metrics: dict = {}
    result = flatten_mesh_planes(input_mesh, settings, up_axis, 0.05, metrics=metrics)
    assert metrics["floor_replacement"]["detected"] is True
    assert metrics["floor_replacement"]["replaced_patches"] >= 1

    restored = result.vertices @ rot_input_to_y.T
    floor_mask = restored[:, 1] < 1.0
    assert np.std(restored[floor_mask, 1]) < np.std(base_y.vertices[base_y.vertices[:, 1] < 1.0, 1])
    for plane in metrics["floor_replacement"]["planes"]:
        normal_in_y = rot_input_to_y @ np.asarray(plane["normal"])
        assert normal_in_y[1] > 0.9


@pytest.mark.parametrize("output_up_axis_flag", [None, "Y"])
def test_merge_aligns_negative_y_ply_with_z_up_mesh(tmp_path, output_up_axis_flag):
    pytest.importorskip("pxr")
    pytest.importorskip("usd_convert_gsplat")
    from pxr import Usd, UsdGeom

    cfg = _sample_config()
    cfg["output"]["up_axis"] = "Z"
    # A Z-up point cloud / mesh box centered at (1, 2, 3) in Z-up.
    box_z = trimesh.creation.box(extents=(2.0, 4.0, 6.0)).apply_translation([1.0, 2.0, 3.0])
    mesh_path = tmp_path / "mesh_z.usdc"
    save_mesh(box_z, mesh_path, cfg, up_axis="Z")

    # Equivalent PLY stored with -Y up.
    rot_z_to_negy = axis_rotation_matrix("Z", "-Y")
    ply_points = box_z.vertices @ rot_z_to_negy.T
    ply_path = tmp_path / "splats_negy.ply"
    _write_ply(ply_path, ply_points)

    output = tmp_path / f"merged_{output_up_axis_flag or 'default'}.usdc"
    argv = [
        "merge",
        str(ply_path),
        str(mesh_path),
        "--ply-up-axis=-Y",
        "--output",
        str(output),
    ]
    if output_up_axis_flag is not None:
        argv.extend(["--output-up-axis", output_up_axis_flag])
    assert main(argv) == 0

    expected_up = output_up_axis_flag or "Z"
    stage = Usd.Stage.Open(str(output))
    assert UsdGeom.GetStageUpAxis(stage) == expected_up

    cache = UsdGeom.XformCache()
    mesh_prim = stage.GetPrimAtPath("/World/Mesh/Mesh")
    mesh_pts = np.asarray(UsdGeom.Mesh(mesh_prim).GetPointsAttr().Get(), dtype=np.float64)
    mesh_xform = np.asarray(cache.GetLocalToWorldTransform(mesh_prim), dtype=np.float64).T
    mesh_world = (np.column_stack((mesh_pts, np.ones(len(mesh_pts)))) @ mesh_xform.T)[:, :3]

    splat_prim = stage.GetPrimAtPath("/World/GaussianSplats")
    splat_pts = np.asarray(splat_prim.GetAttribute("positions").Get(), dtype=np.float64)
    splat_xform = np.asarray(cache.GetLocalToWorldTransform(splat_prim), dtype=np.float64).T
    splat_world = (np.column_stack((splat_pts, np.ones(len(splat_pts)))) @ splat_xform.T)[:, :3]

    np.testing.assert_allclose(splat_world.min(axis=0), mesh_world.min(axis=0), atol=1e-4)
    np.testing.assert_allclose(splat_world.max(axis=0), mesh_world.max(axis=0), atol=1e-4)


def test_merge_cli_requires_ply_up_axis(tmp_path):
    ply_path = tmp_path / "scene.ply"
    _write_ply(ply_path, np.zeros((4, 3)))
    mesh_path = tmp_path / "mesh.usdc"
    with pytest.raises(SystemExit, match="2"):
        main(["merge", str(ply_path), str(mesh_path), "--output", str(tmp_path / "out.usdc")])


def test_standalone_flatten_planes_reads_usd_axis_and_aligns_source_ply(tmp_path):
    pytest.importorskip("pxr")
    cfg = _sample_config()
    cfg["scene"]["up_axis"] = "-Y"
    cfg["output"]["up_axis"] = "Z"
    pf = cfg["pipelines"]["mesh_postprocess"]["plane_flattening"]
    pf.update({"floor": True, "walls": False, "ceiling": False, "stairs": False})
    pf["semantic"]["enabled"] = False
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")

    base_y = _bumpy_floor_and_ceiling_y_up()
    z_mesh = trimesh.Trimesh(
        vertices=base_y.vertices @ axis_rotation_matrix("Y", "Z").T,
        faces=base_y.faces.copy(),
        process=False,
    )
    in_usd = tmp_path / "in_z.usdc"
    save_mesh(z_mesh, in_usd, cfg, up_axis="Z")

    ply_negy_pts = z_mesh.vertices @ axis_rotation_matrix("Z", "-Y").T
    source_ply = tmp_path / "source_negy.ply"
    _write_ply(source_ply, ply_negy_pts)

    out_usd = tmp_path / "flat_z.usdc"
    assert (
        main(
            [
                "flatten-planes",
                str(in_usd),
                "--source",
                str(source_ply),
                "--config",
                str(cfg_path),
                "--output",
                str(out_usd),
            ]
        )
        == 0
    )
    assert usd_scene_settings(out_usd) == {"up_axis": "Z", "meters_per_unit": 1.0}
    before = load_mesh(in_usd).vertices
    after = load_mesh(out_usd).vertices
    assert np.std(after[after[:, 2] < 1.0, 2]) < np.std(before[before[:, 2] < 1.0, 2])

    # Non-USD -Y PLY input uses scene.up_axis and preserves the -Y frame on PLY output.
    in_negy_ply = tmp_path / "in_negy.ply"
    negy_mesh = trimesh.Trimesh(
        vertices=base_y.vertices @ axis_rotation_matrix("Y", "-Y").T,
        faces=base_y.faces.copy(),
        process=False,
    )
    negy_mesh.export(in_negy_ply)
    out_negy_ply = tmp_path / "flat_negy.ply"
    assert (
        main(
            [
                "flatten-planes",
                str(in_negy_ply),
                "--config",
                str(cfg_path),
                "--output",
                str(out_negy_ply),
            ]
        )
        == 0
    )
    restored = load_mesh(out_negy_ply).vertices @ axis_rotation_matrix("-Y", "Y").T
    before_y = negy_mesh.vertices @ axis_rotation_matrix("-Y", "Y").T
    assert np.std(restored[restored[:, 1] < 1.0, 1]) < np.std(before_y[before_y[:, 1] < 1.0, 1])
    assert restored[:, 1].max() > 2.0
