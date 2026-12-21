import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from gs_tiled_depth.stitched import _camera_matrices, _mask_depth_to_tile_core, _valid_depth

sys.path.insert(0, str(Path(__file__).parents[1]))
from tools.replay_depth import replay  # noqa: E402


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
    np.savez(
        tmp_path / "params.npz",
        backend="open3d_scalable",
        views=1,
        voxel_size=voxel_size,
        truncation_voxels=4,
        far=4.0,
        normalization_center=[0, 0, 0],
        normalization_scale=1.0,
        coordinate_transform=np.eye(3),
        intrinsic_matrix=[[focal, 0.0, width / 2.0], [0.0, focal, height / 2.0], [0.0, 0.0, 1.0]],
    )
    depth = np.zeros((height, width), dtype=np.float32)
    depth[:, width // 2 :] = 2.0
    np.savez(tmp_path / "view_000.npz", depth=depth, pose=np.eye(4))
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
    np.savez(
        tmp_path / "params.npz",
        backend="open3d_scalable",
        views=1,
        voxel_size=0.025,
        truncation_voxels=4,
        far=4.0,
        normalization_center=[0, 0, 3],
        normalization_scale=2.0,
        coordinate_transform=np.eye(3),
        intrinsic_matrix=[[64, 0, 32], [0, 64, 32], [0, 0, 1]],
    )
    pose = np.eye(4)
    pose[2, 3] = 0.5
    depth = np.full((64, 64), 2, np.float32)
    depth[:, :24] = 0
    np.savez(tmp_path / "view_000.npz", depth=depth, pose=pose)
    mesh = replay(tmp_path)
    assert len(mesh.faces) > 0
    assert mesh.vertices[:, 0].min() > -0.15
    np.testing.assert_allclose(mesh.vertices[:, 2], 3.75, atol=0.001)
    np.testing.assert_allclose(replay(tmp_path, 4).vertices, mesh.vertices)
    with pytest.raises(ValueError, match="positive"):
        replay(tmp_path, 0)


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
