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
    pixel = np.array([2.0, 0, 1])
    world = camera @ np.r_[np.linalg.solve(k, pixel) * 2, 1]
    np.testing.assert_allclose(k @ (pose @ world)[:3] / 2, pixel)
    # The camera looks along +Z with its right axis along -X.
    np.testing.assert_array_equal(
        _mask_depth_to_tile_core(depth, k, pose, [1, 2, 5], [2, 3, 6], 3), [[0, 2, 0, 0]]
    )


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
