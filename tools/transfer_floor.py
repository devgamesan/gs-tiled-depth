"""Compare local floor fits on two aligned Y-up reconstructions."""

import argparse
from pathlib import Path

import numpy as np
import open3d as o3d

from gs_tiled_depth.config import load_config
from gs_tiled_depth.floor_detection import detect_floors
from gs_tiled_depth.floor_geometry import _unsafe_faces
from gs_tiled_depth.meshio import load_mesh, save_mesh_atomic, usd_scene_settings
from gs_tiled_depth.surface_geometry import correct_surface


def floor_scene(mesh, origin, voxel):
    points = mesh.vertices - origin
    mask = np.zeros(len(mesh.faces), bool)
    for region, _, _ in detect_floors(points, mesh.faces, voxel):
        mask |= region
    if not mask.any():
        raise ValueError("No floor detected")
    mask[mask] = ~_unsafe_faces(points, mesh.faces[mask])
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(np.asarray(points, np.float32), np.asarray(mesh.faces[mask], np.uint32))
    return scene, mask


def offsets(points, scenes, voxel):
    # Sample a complete neighborhood so a missing sheet cannot suggest a flat floor.
    axis = np.arange(-2, 3) * 9 * voxel
    x, z = np.meshgrid(axis, axis)
    design = np.column_stack((x.ravel(), z.ravel(), np.ones(x.size)))
    inverse = np.linalg.pinv(design)
    rays = np.zeros((len(points), len(design), 6), np.float32)
    rays[:, :, :3] = points[:, None, :]
    rays[:, :, [0, 2]] += design[:, :2]
    rays[:, :, 1] += 3 * voxel
    rays[:, :, 4] = -1
    heights = np.stack([3 * voxel - s.cast_rays(rays)["t_hit"].numpy() for s in scenes], axis=1)
    valid = (np.abs(heights) < 3 * voxel).all(axis=(1, 2))
    heights[~valid] = 0
    fits = heights @ inverse.T
    residual = heights - fits @ design.T
    rms = np.sqrt(np.mean(residual**2, axis=2))
    # Reject steps, unmatched levels and changes in grade.
    valid &= np.max(abs(residual), axis=(1, 2)) < voxel
    valid &= np.linalg.norm(fits[:, 0, :2] - fits[:, 1, :2], axis=1) < 0.04
    valid &= np.abs(fits[:, 1, 2]) < voxel
    valid &= np.abs(heights[:, :, 12]).max(axis=1) < voxel
    valid &= rms[:, 1] < 0.25 * voxel
    # Keep the mixed datum. Copying the other mesh's absolute height creates steps.
    return np.where(valid, fits[:, 0, 2], 0), valid


def transfer(mesh, reference, voxel):
    origin = mesh.bounds.mean(axis=0)
    target, mask = floor_scene(mesh, origin, voxel)
    source, _ = floor_scene(reference, origin, voxel)
    ids, inverse = np.unique(mesh.faces[mask], return_inverse=True)
    points = mesh.vertices[ids] - origin
    shared = np.zeros(len(mesh.vertices), bool)
    shared[mesh.faces[~mask]] = True
    delta, valid = offsets(points, [target, source], voxel)
    fixed = shared[ids] | ~valid
    result, _, failure = correct_surface(
        points, inverse.reshape(-1, 3), fixed, np.array([0.0, 1.0, 0.0]), delta, voxel, origin, {}
    )
    if failure:
        raise ValueError(f"Unsafe floor correction: {failure}")
    mesh.vertices[ids[~fixed], 1] = result[~fixed, 1] + origin[1]
    print("Adjusted vertices:", np.count_nonzero(result[~fixed, 1] != points[~fixed, 1]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("mixed", "orbit", "config", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    config = load_config(args.config)
    if config["scene"]["up_axis"] != "Y" or any(
        usd_scene_settings(p) != config["scene"] for p in (args.mixed, args.orbit)
    ):
        parser.error("Expected aligned Y-up USD inputs with matching scene settings")
    mesh = load_mesh(args.mixed)
    transfer(
        mesh, load_mesh(args.orbit), config["pipelines"]["reconstruction"]["tsdf"]["voxel_size"]
    )
    save_mesh_atomic(mesh, args.output, config)


if __name__ == "__main__":
    main()
