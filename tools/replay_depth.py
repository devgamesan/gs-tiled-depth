"""Fuse saved optical-Z maps without loading Gaussians or CUDA."""

import argparse
from pathlib import Path

import numpy as np
import open3d as o3d

from gs_tiled_depth.config import load_config
from gs_tiled_depth.meshio import mesh_from_arrays, save_mesh


def replay(folder, truncation=None):
    with np.load(folder / "params.npz") as data:
        p = dict(data)
    if str(p["backend"]) != "open3d_scalable":
        raise ValueError("Replay requires open3d_scalable maps")
    if truncation is None:
        truncation = float(p["truncation_voxels"])
    if not np.isfinite(truncation) or truncation <= 0:
        raise ValueError("Truncation must be finite and positive")
    k = p["intrinsic_matrix"]
    v = float(p["voxel_size"])
    api = o3d.pipelines.integration
    volume = api.ScalableTSDFVolume(
        voxel_length=v, sdf_trunc=v * truncation, color_type=api.TSDFVolumeColorType.NoColor
    )
    for i in range(int(p["views"])):
        with np.load(folder / f"view_{i:03}.npz") as frame:
            d = frame["depth"]
            h, w = d.shape
            intrinsic = o3d.camera.PinholeCameraIntrinsic(
                w, h, k[0, 0], k[1, 1], k[0, 2] - 0.5, k[1, 2] - 0.5
            )
            image = o3d.geometry.Image
            rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
                image(np.zeros((h, w, 3), np.uint8)),
                image(d),
                depth_scale=1.0,
                depth_trunc=float(p["far"]),
                convert_rgb_to_intensity=False,
            )
            volume.integrate(rgbd, intrinsic, frame["pose"])
    mesh = volume.extract_triangle_mesh()
    vertices = (
        np.asarray(mesh.vertices) / p["normalization_scale"] + p["normalization_center"]
    ) @ p["coordinate_transform"]
    return mesh_from_arrays(vertices, np.asarray(mesh.triangles))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("config", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--truncation", type=float)
    a = parser.parse_args()
    save_mesh(replay(a.folder, a.truncation), a.output, load_config(a.config))
