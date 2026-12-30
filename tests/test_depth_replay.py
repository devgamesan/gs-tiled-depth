import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from gs_tiled_depth.stitched import _camera_matrices, _mask_depth_to_tile_core, _valid_depth

sys.path.insert(0, str(Path(__file__).parents[1]))
from tools.eval_confidence_tsdf import (  # noqa: E402
    _fuse_tile,
    _load_tile_artifacts,
    _project_and_classify_views,
    _ray_filter_mesh_faces,
    _to_input_coords,
)
from tools.replay_depth import replay  # noqa: E402


def _write_params(folder, *, actual_views=1, orbit_views=1, **overrides):
    params = dict(
        format_version=1,
        backend="open3d_scalable",
        views=24,
        actual_views=actual_views,
        orbit_views=orbit_views,
        voxel_size=0.025,
        truncation_voxels=4.0,
        normalization_center=[0, 0, 0],
        normalization_scale=1.0,
        coordinate_transform=np.eye(3),
        camera_layout="nbv",
        method="median",
        alpha_threshold=0.5,
    )
    params.update(overrides)
    np.savez(folder / "params.npz", **params)


def _write_frame(folder, index, depth, *, focal=64.0, pose=None, near=0.1, far=4.0):
    height, width = depth.shape
    k = np.array([[focal, 0, width / 2], [0, focal, height / 2], [0, 0, 1]])
    np.savez(
        folder / f"view_{index:03d}.npz",
        depth=depth,
        pose=np.eye(4) if pose is None else pose,
        intrinsic_matrix=k,
        near=near,
        far=far,
        valid=depth > 0,
        alpha=(depth > 0).astype(np.float32),
    )


def test_axial_projection_and_core():
    camera, pose = _camera_matrices(np.array([1.0, 2.0, 3.0]), np.array([1.0, 2.0, 4.0]))
    k = np.array([[2.0, 0, 1], [0, 2.0, 0], [0, 0, 1.0]])
    depth = np.array([[2.0, 2.0, 2.0, 0]], np.float32)
    # Pixel center (2.5, 0.5) corresponds to column=2, row=0 under gsplat's (j + 0.5, i + 0.5) rule.
    pixel = np.array([2.5, 0.5, 1.0])
    world = camera @ np.r_[np.linalg.solve(k, pixel) * 2, 1]
    np.testing.assert_allclose(k @ (pose @ world)[:3] / 2, pixel)
    # The camera looks along +Z with its right axis along -X and down axis along -Y.
    # column=0 center (0.5, 0.5) -> camera (-0.5, 0.5, 2) -> world (1.5, 1.5, 5).
    # column=1 center (1.5, 0.5) -> camera (+0.5, 0.5, 2) -> world (0.5, 1.5, 5).
    np.testing.assert_array_equal(
        _mask_depth_to_tile_core(depth, k, pose, [1, 1, 5], [2, 2, 6], 3), [[2, 0, 0, 0]]
    )
    np.testing.assert_array_equal(
        _mask_depth_to_tile_core(depth, k, pose, [0, 1, 5], [1, 2, 6], 3), [[0, 2, 0, 0]]
    )


def test_scalable_tsdf_subpixel_alignment_step_edge(tmp_path):
    width, height, focal = 64, 64, 64.0
    voxel_size = 0.005
    _write_params(tmp_path, views=1, camera_layout="orbit", voxel_size=voxel_size)
    depth = np.zeros((height, width), dtype=np.float32)
    depth[:, width // 2 :] = 2.0
    _write_frame(tmp_path, 0, depth, focal=focal)
    mesh = replay(tmp_path)
    assert len(mesh.faces) > 0
    # Boundary between pixel 31 (center 31.5) and pixel 32 (center 32.5) lies at u = 32.0 => X = 0.
    assert abs(float(mesh.vertices[:, 0].min())) <= voxel_size


def test_scalable_tsdf_subpixel_alignment_opposing_views():
    import open3d as o3d

    width, height, focal = 64, 64, 64.0
    cx, cy = width / 2.0, height / 2.0
    voxel_size = 0.005
    slab_half_width = 0.1
    slab_half_height = 0.2
    slab_half_depth = 0.05
    camera_distance = 2.0

    rows, cols = np.indices((height, width), dtype=np.float64)
    ray_x = (cols + 0.5 - cx) / focal
    ray_y = (rows + 0.5 - cy) / focal
    intrinsic = o3d.camera.PinholeCameraIntrinsic(width, height, focal, focal, cx - 0.5, cy - 0.5)
    color = o3d.geometry.Image(np.zeros((height, width, 3), dtype=np.uint8))

    def _integrate_view(eye):
        c2w, w2c = _camera_matrices(np.asarray(eye, dtype=np.float64), np.zeros(3))
        z = camera_distance - slab_half_depth
        cam_pts = np.stack((ray_x * z, ray_y * z, np.full_like(ray_x, z)), axis=-1)
        world_pts = cam_pts @ c2w[:3, :3].T + c2w[:3, 3]
        hit = (np.abs(world_pts[..., 0]) <= slab_half_width) & (
            np.abs(world_pts[..., 1]) <= slab_half_height
        )
        depth = np.where(hit, z, 0.0).astype(np.float32)
        volume = o3d.pipelines.integration.ScalableTSDFVolume(
            voxel_length=voxel_size,
            sdf_trunc=voxel_size * 4,
            color_type=o3d.pipelines.integration.TSDFVolumeColorType.NoColor,
        )
        rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
            color,
            o3d.geometry.Image(depth),
            depth_scale=1.0,
            depth_trunc=4.0,
            convert_rgb_to_intensity=False,
        )
        volume.integrate(rgbd, intrinsic, w2c)
        return np.asarray(volume.extract_triangle_mesh().vertices, dtype=np.float64)

    front_vertices = _integrate_view((0.0, 0.0, -camera_distance))
    back_vertices = _integrate_view((0.0, 0.0, camera_distance))
    assert len(front_vertices) > 0 and len(back_vertices) > 0
    # Opposing views must agree on the slab's X boundaries within one voxel (no 1-pixel shift).
    assert abs(float(front_vertices[:, 0].min()) - float(back_vertices[:, 0].min())) <= voxel_size
    assert abs(float(front_vertices[:, 0].max()) - float(back_vertices[:, 0].max())) <= voxel_size
    front_center = 0.5 * (float(front_vertices[:, 0].min()) + float(front_vertices[:, 0].max()))
    back_center = 0.5 * (float(back_vertices[:, 0].min()) + float(back_vertices[:, 0].max()))
    assert abs(front_center) <= voxel_size
    assert abs(back_center) <= voxel_size


def test_replay_plane_in_source_units(tmp_path):
    _write_params(tmp_path, views=1, normalization_center=[0, 0, 3], normalization_scale=2.0)
    pose = np.eye(4)
    pose[2, 3] = 0.5
    depth = np.full((64, 64), 2, np.float32)
    depth[:, :24] = 0
    _write_frame(tmp_path, 0, depth, pose=pose)
    mesh = replay(tmp_path)
    assert len(mesh.faces) > 0
    assert mesh.vertices[:, 0].min() > -0.15
    np.testing.assert_allclose(mesh.vertices[:, 2], 3.75, atol=0.001)
    np.testing.assert_allclose(replay(tmp_path, 4).vertices, mesh.vertices)
    with pytest.raises(ValueError, match="positive"):
        replay(tmp_path, 0)


def test_tensor_replay_plane_in_source_units(tmp_path):
    import open3d as o3d

    if not torch.cuda.is_available() or o3d.core.cuda.device_count() == 0:
        pytest.skip("CUDA Open3D is unavailable")
    _write_params(tmp_path, actual_views=2, normalization_center=[0, 0, 3], normalization_scale=2.0)
    pose = np.eye(4)
    pose[2, 3] = 0.5
    depth = np.full((64, 64), 2, np.float32)
    depth[:, :24] = 0
    _write_frame(tmp_path, 0, np.zeros_like(depth))
    _write_frame(tmp_path, 1, depth, pose=pose)
    options = {"backend": "open3d_tensor", "tensor_settings": {"block_count": 256}}
    mesh = replay(tmp_path, **options)
    assert len(mesh.faces) > 0
    assert mesh.vertices[:, 0].min() > -0.15
    np.testing.assert_allclose(mesh.vertices[:, 2], 3.75, atol=0.001)

    _write_frame(tmp_path, 1, np.zeros_like(depth))
    assert replay(tmp_path, **options).faces.shape == (0, 3)


def test_tensor_replay_applies_truncation_bounds(tmp_path):
    _write_params(tmp_path, actual_views=0, orbit_views=0)
    with pytest.raises(ValueError, match="between 2 and 24 voxels"):
        replay(tmp_path, 25, backend="open3d_tensor")


def test_valid_depth_includes_limits_and_rejects_transparent_samples():
    depth = torch.tensor([0.9, 1, 2, 2.1, float("nan"), float("inf"), 1.5])
    alpha = torch.tensor([0.5] * 6 + [0.49])
    assert _valid_depth(depth, alpha, 1, 2, 0.5).tolist() == [
        False,
        True,
        True,
        False,
        False,
        False,
        False,
    ]


@pytest.mark.parametrize("orbit_views", [0, 1])
def test_mixed_intrinsics_control_matches_live_fusion(tmp_path, orbit_views):
    import open3d as o3d

    _write_params(tmp_path, actual_views=2, orbit_views=orbit_views)
    width, height = 32, 32
    depth0 = np.full((height, width), 1.0, dtype=np.float32)
    depth1 = np.full((height, width), 2.0, dtype=np.float32)
    pose1 = np.eye(4)
    pose1[2, 3] = 1
    _write_frame(tmp_path, 0, depth0, focal=16 * np.sqrt(3), far=1.5)
    _write_frame(tmp_path, 1, depth1, focal=16, pose=pose1, near=0.5, far=3.0)
    params, frames = _load_tile_artifacts(tmp_path)
    assert len(frames) == 2
    assert int(params["views"]) == 24
    assert int(params["orbit_views"]) == orbit_views
    assert int(params["actual_views"]) == 2
    assert sum(np.count_nonzero(fr["valid"]) for fr in frames) == width * height * 2
    np.testing.assert_array_equal(frames[0]["pose"], np.eye(4))
    np.testing.assert_array_equal(frames[1]["pose"], pose1)

    api = o3d.pipelines.integration
    volume = api.ScalableTSDFVolume(
        voxel_length=0.025, sdf_trunc=0.1, color_type=api.TSDFVolumeColorType.NoColor
    )
    for fr in frames:
        k = fr["intrinsic_matrix"]
        intrinsic = o3d.camera.PinholeCameraIntrinsic(
            width, height, k[0, 0], k[1, 1], k[0, 2] - 0.5, k[1, 2] - 0.5
        )
        rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
            o3d.geometry.Image(np.zeros((height, width, 3), np.uint8)),
            o3d.geometry.Image(fr["depth"]),
            depth_scale=1.0,
            depth_trunc=float(fr["far"]),
            convert_rgb_to_intensity=False,
        )
        volume.integrate(rgbd, intrinsic, fr["pose"])
    live = volume.extract_triangle_mesh()
    assert len(live.triangles) > 0
    mesh = replay(tmp_path)
    vertices, faces = _fuse_tile(params, frames, keep_masks=None)
    np.testing.assert_allclose(mesh.vertices, np.asarray(live.vertices), rtol=0, atol=1e-12)
    np.testing.assert_array_equal(mesh.faces, np.asarray(live.triangles))
    np.testing.assert_allclose(
        _to_input_coords(vertices, params), mesh.vertices, rtol=0, atol=1e-12
    )
    np.testing.assert_array_equal(faces, mesh.faces)


@pytest.mark.parametrize("actual_views", [0, 1])
def test_empty_capture(tmp_path, actual_views):
    _write_params(tmp_path, actual_views=actual_views, orbit_views=0)
    if actual_views:
        _write_frame(tmp_path, 0, np.zeros((8, 8), np.float32))
    params, frames = _load_tile_artifacts(tmp_path)
    assert len(frames) == actual_views
    mesh = replay(tmp_path)
    vertices, faces = _fuse_tile(params, frames)
    assert mesh.vertices.shape == vertices.shape == (0, 3)
    assert mesh.faces.shape == faces.shape == (0, 3)


@pytest.mark.parametrize("problem", ["missing", "extra", "gap", "legacy", "partial", "bad_k"])
def test_incomplete_or_invalid_capture_rejected(tmp_path, problem):
    _write_params(tmp_path, actual_views=2)
    depth = np.ones((8, 8), np.float32)
    _write_frame(tmp_path, 0, depth)
    _write_frame(tmp_path, 1, depth)
    if problem == "missing":
        (tmp_path / "view_001.npz").unlink()
    elif problem == "extra":
        _write_frame(tmp_path, 2, depth)
    elif problem == "gap":
        (tmp_path / "view_001.npz").rename(tmp_path / "view_002.npz")
    elif problem == "legacy":
        with np.load(tmp_path / "params.npz") as archive:
            params = dict(archive)
        params.pop("format_version")
        np.savez(tmp_path / "params.npz", **params)
    elif problem == "partial":
        (tmp_path / "params.npz").unlink()
    else:
        _write_frame(tmp_path, 1, depth, focal=0)
    with pytest.raises(ValueError):
        replay(tmp_path)
    with pytest.raises(ValueError):
        _load_tile_artifacts(tmp_path)


def _classify(params, frames):
    return _project_and_classify_views(
        params,
        frames,
        trunc_voxels=4.0,
        free_margin_voxels=4.5,
        alpha_free_max=0.15,
        halo_voxels=6.0,
        min_conflict_views=1,
        conflict_ratio=2.0,
    )


def test_mixed_intrinsics_pixel_center_reprojection(tmp_path):
    _write_params(tmp_path, actual_views=3)
    depth0 = np.zeros((8, 8), np.float32)
    depth1 = np.zeros_like(depth0)
    depth0[3, 5] = 2
    depth1[3, 6] = 2
    # Source center (5.5, 3.5) projects to (6.25, 3.25)
    # in the second camera. Backprojection of its pixel center (6.5, 3.5)
    # returns to the first pixel at (5.666..., 3.666...).
    _write_frame(tmp_path, 0, depth0, focal=4)
    _write_frame(tmp_path, 1, depth1, focal=6)
    _write_frame(tmp_path, 2, np.zeros_like(depth0), focal=4, near=2.1)
    params, frames = _load_tile_artifacts(tmp_path)
    _, supporting, conflicting, _ = _classify(params, frames)
    assert supporting[0][3, 5] == 1
    assert supporting[1][3, 6] == 1
    # The third camera cannot observe z=2 and must not assert free space.
    assert conflicting[0][3, 5] == 0
    assert conflicting[1][3, 6] == 0

    center = np.array([0.75, -0.25, 2.0])
    vertices = center + np.array([[-0.01, 0, 0], [0.01, -0.01, 0], [0, 0.01, 0]])
    faces = np.array([[0, 1, 2]], dtype=np.int64)
    _, kept, stats = _ray_filter_mesh_faces(
        vertices,
        faces,
        [(params, frames[1:])],
        trunc_voxels=4.0,
        free_margin_voxels=4.5,
        alpha_free_max=0.15,
        min_conflict_views=1,
    )
    assert len(kept) == 1
    assert stats["supported_faces"] == 1

    _, kept, stats = _ray_filter_mesh_faces(
        vertices,
        faces,
        [(params, frames[2:])],
        trunc_voxels=4.0,
        free_margin_voxels=4.5,
        alpha_free_max=0.15,
        min_conflict_views=1,
    )
    assert len(kept) == 1
    assert stats["unknown_faces"] == 1
