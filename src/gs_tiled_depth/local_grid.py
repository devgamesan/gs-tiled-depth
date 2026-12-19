"""Replay adjacent tiles' normalized depth frames into one local TSDF."""

from pathlib import Path

import numpy as np

STRIP_VOXELS = 20


def write_frame(folder: Path, index: int, depth, intrinsic_matrix, world_to_camera, far):
    """Save one normalized camera-Z map and the camera needed to integrate it."""
    folder.mkdir(parents=True, exist_ok=True)
    np.savez(
        folder / f"view_{index:08d}.npz",
        depth=depth,
        intrinsic_matrix=intrinsic_matrix,
        pose=world_to_camera,
        far=far,
    )


def _band_depth(depth, k, pose, axis, start, stop):
    # Only the coordinate perpendicular to the interface is needed. Keep the
    # same integer pixel convention as shared_grid without allocating XYZ.
    row = np.linalg.inv(pose)[axis]
    y = (np.arange(depth.shape[0]) - k[1, 2]) / k[1, 1]
    x = (np.arange(depth.shape[1]) - k[0, 2]) / k[0, 0]
    coordinate = (row[0] * x + row[1] * y[:, None] + row[2]) * depth + row[3]
    return np.where((coordinate >= start) & (coordinate < stop), depth, 0)


def fuse_pair(left_folder: Path, right_folder: Path, axis, plane, voxel_size, truncation_voxels):
    """Fuse each side's own samples along the interface normal."""
    import open3d as o3d

    integration = o3d.pipelines.integration
    volume = integration.ScalableTSDFVolume(
        voxel_length=voxel_size,
        sdf_trunc=truncation_voxels * voxel_size,
        color_type=integration.TSDFVolumeColorType.NoColor,
    )
    width = 2 * STRIP_VOXELS * voxel_size
    for folder, start, stop in (
        (left_folder, plane - width, plane),
        (right_folder, plane, plane + width),
    ):
        contributed = False
        for path in sorted(folder.glob("view_*.npz")):
            with np.load(path) as frame:
                k = frame["intrinsic_matrix"]
                pose = frame["pose"]
                far = float(frame["far"])
                depth = _band_depth(frame["depth"], k, pose, axis, start, stop)
            if not np.any((depth > 0) & (depth < far)):
                continue
            height, width_px = depth.shape
            camera = o3d.camera.PinholeCameraIntrinsic(
                width_px, height, k[0, 0], k[1, 1], k[0, 2], k[1, 2]
            )
            rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
                o3d.geometry.Image(np.zeros((height, width_px, 3), dtype=np.uint8)),
                o3d.geometry.Image(np.ascontiguousarray(depth)),
                depth_scale=1.0,
                depth_trunc=far,
                convert_rgb_to_intensity=False,
            )
            volume.integrate(rgbd, camera, pose)
            contributed = True
        if not contributed:
            return None

    mesh = volume.extract_triangle_mesh()
    vertices = np.asarray(mesh.vertices)
    faces = np.asarray(mesh.triangles, dtype=np.int64)
    return vertices.copy(), faces
