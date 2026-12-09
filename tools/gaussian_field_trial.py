"""Compare direct Gaussian scalar fields on fixed scene crops."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import open3d as o3d
from scipy.spatial import cKDTree

from gs_tiled_depth.plyio import read_gaussian_ply

VOXEL_SIZE = 0.1
BLOCK_RESOLUTION = 8
QUATERNION = ("rot_0", "rot_1", "rot_2", "rot_3")


def _quaternions(data, indices):
    values = np.column_stack([data.columns[key][indices] for key in QUATERNION]).astype(np.float32)
    values /= np.maximum(np.linalg.norm(values, axis=1, keepdims=True), 1e-8)
    return values


def evaluate_field(points, centers, scales, quaternions, opacity, mode, directions=6):
    """Evaluate a Gaussian mixture or six-axis ray effective-opacity field."""
    delta = points[:, None, :] - centers
    w, x, y, z = np.moveaxis(quaternions, -1, 0)
    rotation = np.empty((*quaternions.shape[:-1], 3, 3), dtype=np.float32)
    rotation[..., 0, 0] = 1 - 2 * (y * y + z * z)
    rotation[..., 0, 1] = 2 * (x * y - z * w)
    rotation[..., 0, 2] = 2 * (x * z + y * w)
    rotation[..., 1, 0] = 2 * (x * y + z * w)
    rotation[..., 1, 1] = 1 - 2 * (x * x + z * z)
    rotation[..., 1, 2] = 2 * (y * z - x * w)
    rotation[..., 2, 0] = 2 * (x * z - y * w)
    rotation[..., 2, 1] = 2 * (y * z + x * w)
    rotation[..., 2, 2] = 1 - 2 * (x * x + y * y)
    if centers.ndim == 2:
        rotation = np.broadcast_to(rotation[None], (*delta.shape[:2], 3, 3))
        scales = np.broadcast_to(scales[None], delta.shape)
        opacity = np.broadcast_to(opacity[None], delta.shape[:2])
    local = np.einsum("pgi,pgij->pgj", delta, rotation) / scales
    mahalanobis = np.einsum("pgi,pgi->pg", local, local)
    if mode == "mixture":
        return np.sum(opacity * np.exp(-0.5 * mahalanobis), axis=1)

    field = np.full(len(points), np.inf, dtype=np.float32)
    for axis in range(directions):
        direction = np.eye(3, dtype=np.float32)[axis // 2]
        if axis % 2:
            direction *= -1
        ray_direction = np.einsum("pgij,i->pgj", rotation, direction) / scales
        direction_length = np.einsum("pgi,pgi->pg", ray_direction, ray_direction)
        projection = np.einsum("pgi,pgi->pg", local, ray_direction) / direction_length
        peak_distance = np.maximum(mahalanobis - projection**2 * direction_length, 0)
        exponent = np.where(projection > 0, peak_distance, mahalanobis)
        contribution = opacity * np.exp(-0.5 * exponent)
        effective = 1.0 - np.prod(1.0 - np.clip(contribution, 0, 1), axis=1)
        field = np.minimum(field, effective)
    return field


def _largest_cell(data, cell_size=5.0):
    points = data.positions.astype(np.float64, copy=False)
    low = points.min(axis=0)
    cells = np.floor((points - low) / cell_size).astype(np.int32)
    keys, counts = np.unique(cells, axis=0, return_counts=True)
    key = keys[np.argmax(counts)]
    center = low + (key + 0.5) * cell_size
    return center, int(counts.max())


def extract_field_mesh(data, bounds, mode, level, voxel_size=VOXEL_SIZE):
    """Evaluate a bounded field on a sparse Open3D grid and extract its level set."""
    minimum, maximum = map(np.asarray, bounds)
    grid_min = np.floor(minimum / voxel_size).astype(np.int32)
    grid_max = np.ceil(maximum / voxel_size).astype(np.int32)
    block = BLOCK_RESOLUTION
    block_min = np.floor_divide(grid_min, block)
    block_max = np.floor_divide(grid_max, block)
    block_keys = np.array(
        [
            (x, y, z)
            for x in range(block_min[0], block_max[0] + 1)
            for y in range(block_min[1], block_max[1] + 1)
            for z in range(block_min[2], block_max[2] + 1)
        ],
        dtype=np.int32,
    )
    voxel_grid = o3d.t.geometry.VoxelBlockGrid(
        ("tsdf", "weight"),
        (o3d.core.float32,) * 2,
        ((1,), (1,)),
        voxel_size,
        block,
        len(block_keys) + 8,
        o3d.core.Device("CPU:0"),
    )
    active, _ = voxel_grid.hashmap().activate(o3d.core.Tensor(block_keys))
    xyz, flat = voxel_grid.voxel_coordinates_and_flattened_indices(active)
    xyz = xyz.numpy()
    flat = flat.numpy().reshape(-1)
    inside = np.all((xyz >= minimum) & (xyz <= maximum), axis=1)
    xyz = xyz[inside]
    flat = flat[inside]

    source = data.positions.astype(np.float32, copy=False)
    scale_names = [f"scale_{i}" for i in range(3)]
    raw_scales = np.column_stack([data.columns[name] for name in scale_names])
    scales = np.exp(np.clip(raw_scales, -12, 4)).astype(np.float32)
    opacity = 1.0 / (1.0 + np.exp(-np.clip(data.columns["opacity"], -20, 20)))
    # Candidate Gaussians are restricted to three maximum standard deviations
    # around the crop, with voxel padding for interpolation at its border.
    max_radius = np.max(scales, axis=1) * 3
    relevant = np.all(source + max_radius[:, None] >= minimum, axis=1) & np.all(
        source - max_radius[:, None] <= maximum, axis=1
    )
    centers = source[relevant]
    scales = scales[relevant]
    opacity = opacity[relevant].astype(np.float32)
    q = np.flatnonzero(relevant)
    quaternions = _quaternions(data, q)

    # Evaluate a fixed local neighbourhood to bound work on million-voxel crops.
    values = np.zeros(len(xyz), dtype=np.float32)
    tree = cKDTree(centers)
    nearest_count = min(24, len(centers))
    for start in range(0, len(xyz), 4096):
        stop = min(start + 4096, len(xyz))
        candidates = tree.query(xyz[start:stop], k=nearest_count)[1]
        if nearest_count == 1:
            candidates = candidates[:, None]
        values[start:stop] = evaluate_field(
            xyz[start:stop],
            centers[candidates],
            scales[candidates],
            quaternions[candidates],
            opacity[candidates],
            mode,
        )
    attributes = voxel_grid.attribute
    attributes("tsdf").numpy().reshape(-1)[flat] = values - level
    attributes("weight").numpy().reshape(-1)[flat] = 1.0
    mesh = voxel_grid.extract_triangle_mesh(weight_threshold=0).to_legacy()
    vertices = np.asarray(mesh.vertices)
    faces = np.asarray(mesh.triangles)
    return vertices, faces, len(centers)


def run(input_path, output_dir, name, box=None):
    output_dir.mkdir(parents=True, exist_ok=True)
    data = read_gaussian_ply(input_path)
    if box is None:
        center, cell_count = _largest_cell(data)
        lower, upper = center - (5.0, 5.0, 2.5), center + (5.0, 5.0, 2.5)
    else:
        lower, upper = np.asarray(box[:3]), np.asarray(box[3:])
        cell_count = None
    selected = np.all(data.positions >= lower, axis=1) & np.all(data.positions <= upper, axis=1)
    centers_count = int(selected.sum())
    if not centers_count:
        raise ValueError(f"crop contains no Gaussians: {input_path}")
    padding = np.maximum(np.abs(lower), np.abs(upper)) * 0.02
    bounds = (lower - padding, upper + padding)
    report = {
        "input": str(input_path),
        "input_sha256": data.source_sha256,
        "scene": name,
        "bounds": [lower.tolist(), upper.tolist()],
        "gaussians_in_crop": centers_count,
        "gaussians_in_selected_cell": cell_count,
        "voxel_size": VOXEL_SIZE,
        "gaussian_neighbours_per_voxel": 24,
        "gof_directions": "positive and negative world axes",
        "fields": {},
    }
    generation_settings = {
        "input_sha256": data.source_sha256,
        "bounds": report["bounds"],
        "voxel_size": VOXEL_SIZE,
        "block_resolution": BLOCK_RESOLUTION,
        "gaussian_neighbours_per_voxel": 24,
        "gof_directions": "positive and negative world axes",
        "modes_and_levels": {"mixture": [0.5, 1.0, 2.0], "gof": [0.3, 0.5, 0.7]},
        "algorithm": 1,
    }
    report["generation_hash"] = hashlib.sha256(
        json.dumps(generation_settings, sort_keys=True).encode()
    ).hexdigest()
    for mode, levels in (("mixture", (0.5, 1.0, 2.0)), ("gof", (0.3, 0.5, 0.7))):
        for level in levels:
            started = time.perf_counter()
            vertices, faces, candidates = extract_field_mesh(data, bounds, mode, level)
            mesh = o3d.geometry.TriangleMesh(
                o3d.utility.Vector3dVector(vertices), o3d.utility.Vector3iVector(faces)
            )
            mesh.compute_vertex_normals()
            path = output_dir / f"{name}-{mode}-{level:g}.ply"
            o3d.io.write_triangle_mesh(str(path), mesh, write_ascii=False)
            report["fields"][f"{mode}-{level:g}"] = {
                "vertices": len(vertices),
                "faces": len(faces),
                "candidate_gaussians": candidates,
                "elapsed_seconds": time.perf_counter() - started,
                "mesh": str(path),
            }
    (output_dir / f"{name}-report.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("name")
    parser.add_argument("--bounds", type=float, nargs=6)
    args = parser.parse_args()
    result = run(args.input, args.output_dir, args.name, args.bounds)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
