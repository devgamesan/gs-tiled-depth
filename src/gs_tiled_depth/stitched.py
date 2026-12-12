"""Reference-compatible per-tile direct-depth reconstruction for Y-up and Z-up PLYs."""

from __future__ import annotations

import fcntl
import hashlib
import importlib.metadata
import json
import math
import os
import resource
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch

from .console import log as log_message
from .meshio import MESH_EXTENSIONS, mesh_from_arrays, save_mesh_atomic
from .meshops import apply_pipeline, edge_topology_counts
from .plyio import read_gaussian_ply
from .profiling import RunProfiler
from .tile_mesh import _boundary_edges, clip_tile, join_tiles_from_loader, simplify_tile_mesh

_UP_Y_TO_Z = np.asarray(
    (
        (1.0, 0.0, 0.0),
        (0.0, 2.220446049250313e-16, -0.9999999999999998),
        (0.0, 0.9999999999999998, 2.220446049250313e-16),
    ),
    dtype=np.float64,
)
_UP_Y_TO_Z_QUATERNION = np.asarray((math.sqrt(0.5), math.sqrt(0.5), 0.0, 0.0))
_GAUSSIAN_SUPPORT_SIGMAS = 3.33
_GAUSSIAN_SUPPORT_BATCH = 250_000
_MAX_TILE_ASSIGNMENTS = 100_000_000
_MAX_CANDIDATE_TILES = 1_000_000
_TILE_ASSIGNMENT_BATCH = 500_000
_MAX_VIRTUAL_DEPTH_DIMENSION = 8192
_MAX_VIRTUAL_DEPTH_PIXELS = 16_777_216


def _gaussian_support_radii(data, indices, up_axis: str, sigma: float = _GAUSSIAN_SUPPORT_SIGMAS):
    """Return axis-aligned k-sigma bounds for each rotated Gaussian in internal Z-up space."""
    scale_logs = np.column_stack(
        [data.columns[f"scale_{axis}"][indices] for axis in range(3)]
    ).astype(np.float64)
    if not np.isfinite(scale_logs).all():
        raise ValueError("Gaussian log-scales contain non-finite values")
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        scales = np.exp(scale_logs)
    if not np.isfinite(scales).all():
        raise ValueError("Gaussian scales overflow during exponentiation")
    quaternions = _transformed_quaternions(data, indices, up_axis).astype(np.float64)
    w, x, y, z = quaternions.T
    rotation = np.empty((len(scales), 3, 3), dtype=np.float64)
    rotation[:, 0, 0] = 1 - 2 * (y * y + z * z)
    rotation[:, 0, 1] = 2 * (x * y - z * w)
    rotation[:, 0, 2] = 2 * (x * z + y * w)
    rotation[:, 1, 0] = 2 * (x * y + z * w)
    rotation[:, 1, 1] = 1 - 2 * (x * x + z * z)
    rotation[:, 1, 2] = 2 * (y * z - x * w)
    rotation[:, 2, 0] = 2 * (x * z - y * w)
    rotation[:, 2, 1] = 2 * (y * z + x * w)
    rotation[:, 2, 2] = 1 - 2 * (x * x + y * y)
    # diag(R S R^T) gives the squared extent along each world axis.
    with np.errstate(over="ignore", invalid="ignore"):
        np.square(rotation, out=rotation)
        np.square(scales, out=scales)
        variance = np.einsum("nij,nj->ni", rotation, scales)
    if not np.isfinite(variance).all():
        raise ValueError("Gaussian covariance exceeds the supported numeric range")
    return sigma * np.sqrt(variance)


def _sigmoid(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float32)
    return 1.0 / (1.0 + np.exp(-np.clip(values, -80, 80)))


def _fibonacci_directions(count: int) -> np.ndarray:
    indices = np.arange(count, dtype=np.float64) + 0.5
    z = 1.0 - 2.0 * indices / count
    azimuth = math.pi * (3.0 - math.sqrt(5.0)) * indices
    radius = np.sqrt(1.0 - z * z)
    return np.column_stack((radius * np.cos(azimuth), radius * np.sin(azimuth), z))


def _camera_distance_for_bounds(scene_radius, vertical_fov_degrees, aspect_ratio, margin):
    vertical_fov = math.radians(vertical_fov_degrees)
    horizontal_fov = 2.0 * math.atan(math.tan(vertical_fov / 2.0) * aspect_ratio)
    limiting_fov = min(vertical_fov, horizontal_fov)
    return scene_radius * margin / math.sin(limiting_fov / 2.0)


def _voxel_matched_resolution(base_resolution, camera_distance, fov_degrees, voxel_size):
    base_width, base_height = map(int, base_resolution)
    if base_width <= 0 or base_height <= 0 or camera_distance <= 0 or voxel_size <= 0:
        raise ValueError("camera resolution, distance, and voxel size must be positive")
    required_height = math.ceil(
        2.0 * camera_distance * math.tan(math.radians(fov_degrees) / 2.0) / voxel_size
    )
    height = max(base_height, required_height)
    width = math.ceil(base_width * height / base_height)
    if (
        max(width, height) > _MAX_VIRTUAL_DEPTH_DIMENSION
        or width * height > _MAX_VIRTUAL_DEPTH_PIXELS
    ):
        raise ValueError(
            "voxel-matched virtual depth resolution exceeds the safety limit "
            f"({width}x{height}); increase the TSDF voxel size or reduce the scene extent"
        )
    pixel_size = 2.0 * camera_distance * math.tan(math.radians(fov_degrees) / 2.0) / height
    return width, height, pixel_size


def _tile_camera_bounds(core_lower, core_upper, overlaps, tile_dimensions):
    camera_minimum = np.asarray(core_lower, dtype=np.float32) - overlaps
    camera_maximum = np.asarray(core_upper, dtype=np.float32) + overlaps
    if tile_dimensions == 2:
        camera_minimum[2] = core_lower[2]
        camera_maximum[2] = core_upper[2]
    return camera_minimum, camera_maximum


def _camera_matrices(position: np.ndarray, target: np.ndarray):
    forward = target - position
    forward /= np.linalg.norm(forward)
    up = np.asarray((0.0, 0.0, 1.0))
    if abs(float(np.dot(forward, up))) > 0.98:
        up = np.asarray((0.0, 1.0, 0.0))
    right = np.cross(forward, up)
    right /= np.linalg.norm(right)
    down = np.cross(forward, right)
    camera_to_world = np.eye(4, dtype=np.float64)
    camera_to_world[:3, :3] = np.column_stack((right, down, forward))
    camera_to_world[:3, 3] = position
    return camera_to_world, np.linalg.inv(camera_to_world)


def _open3d_depth_image(depth: torch.Tensor, device: torch.device):
    import open3d as o3d

    depth_tensor = depth.unsqueeze(-1).to(torch.float32).contiguous()
    torch.cuda.current_stream(device).synchronize()
    tensor = o3d.core.Tensor.from_dlpack(torch.utils.dlpack.to_dlpack(depth_tensor))
    return o3d.t.geometry.Image(tensor)


def _open3d_cuda_device(o3d, device_index: int):
    if o3d.core.cuda.device_count() <= device_index:
        raise RuntimeError("Open3D Tensor TSDF requires an Open3D build with CUDA support")
    return o3d.core.Device(f"CUDA:{device_index}")


def _check_tensor_vram_budget(estimated_bytes: int, budget_bytes: int, free_bytes: int) -> None:
    if estimated_bytes > budget_bytes:
        raise RuntimeError(
            "Open3D Tensor TSDF block capacity exceeds the configured VRAM budget "
            f"({estimated_bytes / 1024**2:.0f} MiB > {budget_bytes / 1024**2:.0f} MiB)"
        )
    if estimated_bytes > free_bytes:
        raise RuntimeError(
            "Open3D Tensor TSDF block capacity exceeds currently available GPU memory "
            f"({estimated_bytes / 1024**2:.0f} MiB > {free_bytes / 1024**2:.0f} MiB)"
        )


def _normalize_scene_bounds(minimum, maximum, up_axis: str):
    if up_axis == "Y":
        rotated_minimum = np.asarray((minimum[0], -maximum[2], minimum[1]), dtype=np.float64)
        rotated_maximum = np.asarray((maximum[0], -minimum[2], maximum[1]), dtype=np.float64)
    else:
        rotated_minimum = minimum
        rotated_maximum = maximum
    scene_center = (rotated_minimum + rotated_maximum) / 2.0
    scale = 2.0 / float(np.max(rotated_maximum - rotated_minimum))
    return (
        scene_center,
        scale,
        (rotated_minimum - scene_center) * scale,
        (rotated_maximum - scene_center) * scale,
    )


def _tile_grid(
    minimum,
    maximum,
    tile_size,
    voxel_size,
    anchor_center,
    anchor_size,
    grid_origin=None,
    tile_keys=None,
):
    horizontal_minimum = np.asarray((minimum[0], minimum[1]))
    horizontal_maximum = np.asarray((maximum[0], maximum[1]))
    if grid_origin is not None:
        origin = np.asarray(grid_origin, dtype=np.float64)
    elif anchor_center is None:
        origin = np.floor(horizontal_minimum / tile_size) * tile_size
    else:
        origin = (
            np.round((anchor_center[:2] - np.asarray((0.0, anchor_size[1] / 2.0))) / voxel_size)
            * voxel_size
        )
    low = np.floor((horizontal_minimum - origin) / tile_size).astype(int)
    high = np.floor((horizontal_maximum - origin) / tile_size).astype(int)
    if tile_keys is None:
        keys = (
            (first, second)
            for first in range(low[0], high[0] + 1)
            for second in range(low[1], high[1] + 1)
        )
    else:
        keys = sorted(
            key
            for key in set(tile_keys)
            if np.all(np.asarray(key) >= low) and np.all(np.asarray(key) <= high)
        )
    tiles = {}
    for key in keys:
        lower = origin + np.asarray(key, dtype=np.float64) * tile_size
        upper = origin + (np.asarray(key, dtype=np.float64) + 1.0) * tile_size
        key_array = np.asarray(key)
        clip_lower = np.where(key_array == low, -np.inf, lower)
        clip_upper = np.where(key_array == high, np.inf, upper)
        tiles[key] = (lower, upper, clip_lower, clip_upper)
    return tiles


def _tile_grid_3d(
    minimum,
    maximum,
    tile_size,
    vertical_tile_size,
    horizontal_origin,
    vertical_origin,
    tile_keys=None,
):
    origin = np.asarray((*horizontal_origin, vertical_origin), dtype=np.float64)
    sizes = np.asarray((tile_size, tile_size, vertical_tile_size), dtype=np.float64)
    low = np.floor((minimum - origin) / sizes).astype(int)
    high = np.floor((maximum - origin) / sizes).astype(int)
    if tile_keys is None:
        keys = (
            (first, second, third)
            for first in range(low[0], high[0] + 1)
            for second in range(low[1], high[1] + 1)
            for third in range(low[2], high[2] + 1)
        )
    else:
        keys = sorted(
            key
            for key in set(tile_keys)
            if np.all(np.asarray(key) >= low) and np.all(np.asarray(key) <= high)
        )
    tiles = {}
    for key in keys:
        key_array = np.asarray(key)
        lower = origin + key_array * sizes
        upper = origin + (key_array + 1) * sizes
        clip_lower = np.where(key_array == low, -np.inf, lower)
        clip_upper = np.where(key_array == high, np.inf, upper)
        tiles[key] = (lower, upper, clip_lower, clip_upper)
    return tiles


def _shared_grid_seam_metrics(vertices, faces, tiles, dimensions, epsilon):
    if not len(faces):
        return 0, 0.0
    boundary_edges = _boundary_edges(faces)
    endpoints = np.asarray(vertices)[boundary_edges]
    on_seam = np.zeros(len(endpoints), dtype=bool)
    for tile, (_, high, _, _) in tiles.items():
        for axis in range(dimensions):
            neighbor = tuple(value + (index == axis) for index, value in enumerate(tile))
            if neighbor not in tiles:
                continue
            plane = high[axis]
            other_axes = [index for index in range(dimensions) if index != axis]
            within_face = np.ones(len(endpoints), dtype=bool)
            for other_axis in other_axes:
                low = tiles[tile][0][other_axis]
                upper = high[other_axis]
                within_face &= (
                    (endpoints[..., other_axis] >= low - epsilon)
                    & (endpoints[..., other_axis] <= upper + epsilon)
                ).all(axis=1)
            on_seam |= (np.abs(endpoints[..., axis] - plane) <= epsilon).all(axis=1) & within_face
    lengths = np.linalg.norm(endpoints[:, 1] - endpoints[:, 0], axis=1)
    return int(on_seam.sum()), float(lengths[on_seam].sum())


def _mask_depth_to_tile_core(depth, intrinsic, world_to_camera, lower, upper, dimensions):
    rows, columns = np.nonzero(depth)
    if not len(rows):
        return depth
    values = depth[rows, columns]
    camera_points = np.column_stack(
        (
            (columns - intrinsic[0, 2]) * values / intrinsic[0, 0],
            (rows - intrinsic[1, 2]) * values / intrinsic[1, 1],
            values,
            np.ones(len(values)),
        )
    )
    world_points = camera_points @ np.linalg.inv(world_to_camera).T
    keep = np.ones(len(rows), dtype=bool)
    for axis in range(dimensions):
        keep &= (world_points[:, axis] >= lower[axis]) & (world_points[:, axis] < upper[axis])
    masked = np.zeros_like(depth)
    masked[rows[keep], columns[keep]] = values[keep]
    return masked


def _tile_core_count(x, y, lower, upper) -> int:
    return int(
        np.count_nonzero((x >= lower[0]) & (x < upper[0]) & (y >= lower[1]) & (y < upper[1]))
    )


def _tile_gaussian_indices(x, y, lower, upper, overlap) -> np.ndarray:
    keep = (
        (x >= lower[0] - overlap)
        & (x < upper[0] + overlap)
        & (y >= lower[1] - overlap)
        & (y < upper[1] + overlap)
    )
    return np.flatnonzero(keep)


def _tile_core_count_3d(positions, lower, upper) -> int:
    keep = np.all((positions >= lower) & (positions < upper), axis=1)
    return int(np.count_nonzero(keep))


def _tile_gaussian_indices_3d(positions, lower, upper, overlap) -> np.ndarray:
    keep = np.all(
        (positions >= lower - overlap) & (positions < upper + overlap),
        axis=1,
    )
    return np.flatnonzero(keep)


def _tile_gaussian_buckets_3d(
    positions, origin, sizes, overlap, source_indices=None, support_radii=None
):
    """Assign each Gaussian to its core tile and every overlapping tile."""
    return _tile_gaussian_buckets(
        positions,
        np.broadcast_to(np.asarray(origin, dtype=np.float64), (3,)),
        np.asarray(sizes, dtype=np.float64),
        np.broadcast_to(np.asarray(overlap, dtype=np.float64), (3,)),
        source_indices,
        support_radii,
    )


def _tile_gaussian_buckets_2d(
    x, y, origin, tile_size, overlap, source_indices=None, support_radii=None
):
    """Assign each Gaussian to its core tile and every overlapping tile."""
    positions = np.column_stack((x, y))
    sizes = np.asarray((tile_size, tile_size), dtype=np.float64)
    return _tile_gaussian_buckets(
        positions,
        np.asarray(origin, dtype=np.float64),
        sizes,
        np.full(2, overlap, dtype=np.float64),
        source_indices,
        support_radii,
    )


def _tile_gaussian_buckets(positions, origin, sizes, overlaps, source_indices, support_radii):
    positions = np.asarray(positions, dtype=np.float64)
    radii = np.zeros_like(positions) if support_radii is None else np.asarray(support_radii)
    if positions.ndim != 2 or positions.shape[1] != len(sizes):
        raise ValueError("Gaussian tile positions have an invalid shape")
    if radii.shape != positions.shape or not np.isfinite(positions).all():
        raise ValueError("Gaussian tile positions and support radii must be finite arrays")
    if not np.isfinite(radii).all() or np.any(radii < 0):
        raise ValueError("Gaussian support radii must be finite and non-negative")

    origin = np.asarray(origin, dtype=np.float64)
    sizes = np.asarray(sizes, dtype=np.float64)
    overlaps = np.asarray(overlaps, dtype=np.float64)
    if not np.isfinite(origin).all() or not np.isfinite(sizes).all() or np.any(sizes <= 0):
        raise ValueError("tile origins and sizes must be finite, with sizes greater than zero")
    if not np.isfinite(overlaps).all() or np.any(overlaps < 0):
        raise ValueError("tile overlaps must be finite and non-negative")

    dimensions = positions.shape[1]
    int64_limits = np.iinfo(np.int64)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        core_coordinates = (positions - origin) / sizes
        lower_coordinates = (positions - radii - overlaps - origin) / sizes
        upper_coordinates = (positions + radii + overlaps - origin) / sizes
    coordinate_arrays = (core_coordinates, lower_coordinates, upper_coordinates)
    if any(
        not np.isfinite(coordinates).all()
        or np.any(coordinates < int64_limits.min + 1)
        or np.any(coordinates > int64_limits.max - 1)
        for coordinates in coordinate_arrays
    ):
        raise ValueError("Gaussian tile coordinates exceed the supported integer key range")
    core_keys = np.floor(core_coordinates).astype(np.int64)
    core_keys_unique, core_counts_unique = np.unique(core_keys, axis=0, return_counts=True)
    core_counts = {
        tuple(map(int, key)): int(count)
        for key, count in zip(core_keys_unique, core_counts_unique, strict=True)
    }

    lower_keys = np.floor(lower_coordinates).astype(np.int64)
    upper_keys = np.floor(upper_coordinates).astype(np.int64)
    spans = upper_keys - lower_keys + 1
    if np.any(spans <= 0):
        raise ValueError("Gaussian support radii exceed the supported tile key range")
    counts = np.ones(len(spans), dtype=np.int64)
    for axis in range(dimensions):
        if np.any(counts > _MAX_TILE_ASSIGNMENTS // spans[:, axis]):
            raise ValueError("Gaussian support radii exceed the tile assignment safety limit")
        counts *= spans[:, axis]
    total_assignments = int(counts.sum(dtype=np.int64))
    if total_assignments > _MAX_TILE_ASSIGNMENTS:
        raise ValueError(
            "Gaussian tile assignment estimate exceeds the safety limit "
            f"({_MAX_TILE_ASSIGNMENTS:,} assignments required)"
        )

    buckets: dict[tuple[int, ...], list[np.ndarray]] = {}
    assignment_start = 0
    while assignment_start < len(positions):
        assignment_stop = assignment_start
        batch_count = 0
        while assignment_stop < len(positions):
            next_count = int(counts[assignment_stop])
            if batch_count and batch_count + next_count > _TILE_ASSIGNMENT_BATCH:
                break
            batch_count += next_count
            assignment_stop += 1
            if batch_count >= _TILE_ASSIGNMENT_BATCH:
                break

        if assignment_stop == assignment_start:
            raise RuntimeError("tile assignment batching made no progress")
        batch_counts = counts[assignment_start:assignment_stop]
        batch_prefix = np.cumsum(batch_counts, dtype=np.int64) - batch_counts
        for pair_start in range(0, int(batch_counts.sum()), _TILE_ASSIGNMENT_BATCH):
            pair_stop = min(pair_start + _TILE_ASSIGNMENT_BATCH, int(batch_counts.sum()))
            relative_pairs = np.arange(pair_start, pair_stop, dtype=np.int64)
            local_gaussian = np.searchsorted(
                batch_prefix + batch_counts, relative_pairs, side="right"
            )
            gaussian_indices = local_gaussian + assignment_start
            local_offsets = relative_pairs - batch_prefix[local_gaussian]
            tile_keys = lower_keys[gaussian_indices].copy()
            tile_keys[:, 0] += local_offsets % spans[gaussian_indices, 0]
            if dimensions >= 2:
                tile_keys[:, 1] += (local_offsets // spans[gaussian_indices, 0]) % spans[
                    gaussian_indices, 1
                ]
            if dimensions == 3:
                tile_keys[:, 2] += local_offsets // (
                    spans[gaussian_indices, 0] * spans[gaussian_indices, 1]
                )
            order = np.lexsort(
                tuple(
                    [
                        gaussian_indices,
                        *(tile_keys[:, axis] for axis in range(dimensions - 1, -1, -1)),
                    ]
                )
            )
            sorted_keys = tile_keys[order]
            sorted_indices = gaussian_indices[order]
            starts = np.flatnonzero(
                np.r_[True, np.any(sorted_keys[1:] != sorted_keys[:-1], axis=1)]
            )
            stops = np.r_[starts[1:], len(order)]
            for start, stop in zip(starts, stops, strict=True):
                key = tuple(map(int, sorted_keys[start]))
                buckets.setdefault(key, []).append(sorted_indices[start:stop])
                if len(buckets) > _MAX_CANDIDATE_TILES:
                    raise ValueError(
                        "candidate tile count exceeds the safety limit "
                        f"({_MAX_CANDIDATE_TILES:,} tiles required)"
                    )
        assignment_start = assignment_stop

    candidate_indices = {
        key: np.concatenate(chunks).astype(np.int64, copy=False) for key, chunks in buckets.items()
    }
    if source_indices is not None:
        candidate_indices = {
            tile: source_indices[indices] for tile, indices in candidate_indices.items()
        }
    return core_counts, candidate_indices


def _filter_floater_gaussians(data, settings, voxel_size):
    floater = settings["floater_removal"]
    input_minimum = data.minimum.copy()
    input_maximum = data.maximum.copy()
    invalid_opacity_indices = np.asarray(
        getattr(data, "invalid_opacity_indices", np.empty(0, dtype=np.int64)), dtype=np.int64
    )
    invalid_opacity_count = len(invalid_opacity_indices)
    if not floater["enabled"]:
        if not invalid_opacity_count:
            return None, input_minimum, input_maximum, 0, 0, 0
        keep = np.ones(data.count, dtype=bool)
        keep[invalid_opacity_indices] = False
        retained = np.flatnonzero(keep)
        if not len(retained):
            raise ValueError("no Gaussian has defined opacity")
        return retained, input_minimum, input_maximum, invalid_opacity_count, 0, 0

    low_opacity_enabled = floater.get("low_opacity_enabled", True)
    isolated_scale_enabled = floater.get("isolated_scale_enabled", True)
    if not low_opacity_enabled and not isolated_scale_enabled:
        if not np.any(input_maximum > input_minimum):
            raise ValueError("floater removal left Gaussians with no spatial extent")
        if not invalid_opacity_count:
            return None, input_minimum, input_maximum, 0, 0, 0
        keep = np.ones(data.count, dtype=bool)
        keep[invalid_opacity_indices] = False
        return (
            np.flatnonzero(keep),
            input_minimum,
            input_maximum,
            invalid_opacity_count,
            0,
            0,
        )

    low_opacity_chunks = []
    large_scale_chunks = []
    scale_threshold_log = (
        math.log(floater.get("isolated_scale_threshold_voxels", 4.0) * voxel_size)
        if isolated_scale_enabled
        else None
    )
    for start in range(0, data.count, 1_000_000):
        stop = min(start + 1_000_000, data.count)
        if low_opacity_enabled:
            opacity_logits = data.columns["opacity"][start:stop]
            valid_opacity = ~np.isnan(opacity_logits)
            opacity = _sigmoid(opacity_logits)
            low_opacity_chunks.append(
                np.flatnonzero(valid_opacity & (opacity <= floater["opacity_max"])) + start
            )
        if isolated_scale_enabled:
            largest_log_scale = np.maximum(
                np.maximum(
                    data.columns["scale_0"][start:stop], data.columns["scale_1"][start:stop]
                ),
                data.columns["scale_2"][start:stop],
            )
            large_scale_chunks.append(
                np.flatnonzero(
                    (largest_log_scale >= scale_threshold_log)
                    & ~np.isnan(data.columns["opacity"][start:stop])
                )
                + start
            )
    low_opacity_indices = (
        np.concatenate(low_opacity_chunks) if low_opacity_chunks else np.empty(0, dtype=np.int64)
    )
    large_scale_indices = (
        np.concatenate(large_scale_chunks) if large_scale_chunks else np.empty(0, dtype=np.int64)
    )
    if not len(low_opacity_indices) and not len(large_scale_indices) and not invalid_opacity_count:
        if not np.any(input_maximum > input_minimum):
            raise ValueError("floater removal left Gaussians with no spatial extent")
        return None, input_minimum, input_maximum, 0, 0, 0

    positions = np.empty((data.count, 3), dtype=np.float64)
    for axis_index, axis in enumerate(("x", "y", "z")):
        positions[:, axis_index] = data.columns[axis]
    from scipy.spatial import cKDTree

    radius = floater["neighbor_radius_voxels"] * voxel_size
    keep = np.ones(data.count, dtype=bool)
    min_neighbors = floater["min_neighbors"]
    valid_opacity = np.ones(data.count, dtype=bool)
    valid_opacity[invalid_opacity_indices] = False
    keep[invalid_opacity_indices] = False
    if len(low_opacity_indices):
        tree = cKDTree(positions[valid_opacity])
        for start in range(0, len(low_opacity_indices), 250_000):
            stop = min(start + 250_000, len(low_opacity_indices))
            neighbor_counts = (
                tree.query_ball_point(
                    positions[low_opacity_indices[start:stop]],
                    r=np.nextafter(radius, np.inf),
                    return_length=True,
                    workers=-1,
                )
                - 1
            )
            keep[low_opacity_indices[start:stop][neighbor_counts < min_neighbors]] = False
        del tree

    scale_radius = floater.get("isolated_scale_neighbor_radius_voxels", 12.0) * voxel_size
    scale_min_neighbors = floater.get("isolated_scale_min_neighbors", 1)
    if len(large_scale_indices):
        large_scale_mask = np.zeros(data.count, dtype=bool)
        large_scale_mask[large_scale_indices] = True
        support_positions = positions[~large_scale_mask & valid_opacity]
        if len(support_positions):
            scale_tree = cKDTree(support_positions)
            for start in range(0, len(large_scale_indices), 250_000):
                stop = min(start + 250_000, len(large_scale_indices))
                neighbor_counts = scale_tree.query_ball_point(
                    positions[large_scale_indices[start:stop]],
                    r=np.nextafter(scale_radius, np.inf),
                    return_length=True,
                    workers=-1,
                )
                keep[large_scale_indices[start:stop][neighbor_counts < scale_min_neighbors]] = False
    retained_indices = np.flatnonzero(keep)
    if not len(retained_indices):
        raise ValueError("floater removal removed every Gaussian")

    minimum = np.full(3, np.inf, dtype=np.float64)
    maximum = np.full(3, -np.inf, dtype=np.float64)
    for start in range(0, len(retained_indices), 250_000):
        retained_positions = positions[retained_indices[start : start + 250_000]]
        minimum = np.minimum(minimum, retained_positions.min(axis=0))
        maximum = np.maximum(maximum, retained_positions.max(axis=0))
    if not np.any(maximum > minimum):
        raise ValueError("floater removal left Gaussians with no spatial extent")

    removed_count = data.count - len(retained_indices)
    if not removed_count:
        return (
            None,
            input_minimum,
            input_maximum,
            0,
            len(low_opacity_indices),
            len(large_scale_indices),
        )
    return (
        retained_indices,
        minimum,
        maximum,
        removed_count,
        len(low_opacity_indices),
        len(large_scale_indices),
    )


def _transformed_quaternions(data, indices, up_axis: str) -> np.ndarray:
    source = np.column_stack([data.columns[f"rot_{axis}"][indices] for axis in range(4)]).astype(
        np.float64
    )
    norms = np.linalg.norm(source, axis=1, keepdims=True)
    if not np.isfinite(source).all() or np.any(norms <= 1e-8):
        raise ValueError("Gaussian rotations must be finite quaternions with non-zero length")
    source /= norms
    if up_axis == "Z":
        return source.astype(np.float32, copy=False)
    w, x, y, z = source.T
    scale = math.sqrt(0.5)
    transformed = np.column_stack(
        (scale * (w - x), scale * (w + x), scale * (y - z), scale * (y + z))
    )
    transformed /= np.maximum(np.linalg.norm(transformed, axis=1, keepdims=True), 1e-8)
    return transformed.astype(np.float32, copy=False)


@torch.inference_mode()
def _render_tile_mesh(
    data,
    indices,
    normalization_center,
    normalization_scale,
    voxel_size,
    truncation_voxels,
    views,
    resolution,
    fov_degrees,
    alpha_threshold,
    camera_margin,
    clip_radius_factor,
    support_sigmas,
    support_radii,
    core_lower,
    core_upper,
    tile_overlaps,
    device,
    up_axis,
    profiler=None,
    tsdf_settings=None,
    shared_volume=None,
    shared_core_lower=None,
    shared_core_upper=None,
    shared_dimensions=2,
    tile_dimensions=2,
    render_metrics=None,
):
    import open3d as o3d
    from gsplat import rasterization

    if profiler is not None:
        profiler.set_stage("tile_preprocessing")
    tile_preprocess_started = time.perf_counter()
    source_points = data.positions_at(indices).astype(np.float64, copy=False)
    coordinate_transform = _UP_Y_TO_Z if up_axis == "Y" else np.eye(3)
    rotated_points = source_points @ coordinate_transform.T
    points = ((rotated_points - normalization_center) * normalization_scale).astype(np.float32)
    del source_points, rotated_points
    width, height = map(int, resolution)
    scales_log = np.column_stack(
        [data.columns[f"scale_{axis}"][indices] for axis in range(3)]
    ).astype(np.float64)
    scales = (np.exp(scales_log) * normalization_scale).astype(np.float32)
    del scales_log
    quaternions = _transformed_quaternions(data, indices, up_axis)
    opacity_logits = np.asarray(data.columns["opacity"][indices], dtype=np.float64)
    if np.isnan(opacity_logits).any():
        raise ValueError("Gaussian opacity contains NaN")
    opacity = _sigmoid(opacity_logits).astype(np.float32)
    del opacity_logits
    if support_radii is None:
        support_radii = _gaussian_support_radii(data, indices, up_axis, support_sigmas).astype(
            np.float32
        )
        support_radii *= normalization_scale
    camera_minimum, camera_maximum = _tile_camera_bounds(
        core_lower, core_upper, tile_overlaps, tile_dimensions
    )
    target = (camera_minimum + camera_maximum) / 2.0
    extent = camera_maximum - camera_minimum
    scene_radius = max(float(np.linalg.norm(extent)) / 2.0, 1e-5)
    aspect_ratio = width / height
    camera_distance = _camera_distance_for_bounds(
        scene_radius, fov_degrees, aspect_ratio, camera_margin
    )
    base_width, base_height = width, height
    width, height, pixel_size = _voxel_matched_resolution(
        (base_width, base_height), camera_distance, fov_degrees, voxel_size
    )
    sampling_metrics = {
        "base_resolution": [base_width, base_height],
        "render_resolution": [width, height],
        "camera_distance": float(camera_distance / normalization_scale),
        "core_halo_extent": (extent / normalization_scale).tolist(),
        "pixel_size_meters": float(pixel_size / normalization_scale),
        "voxel_size_meters": float(voxel_size / normalization_scale),
        "pixel_to_voxel_ratio": float(pixel_size / voxel_size),
    }
    if render_metrics is not None:
        render_metrics.clear()
        render_metrics.update(sampling_metrics)
    log_message(
        f"[virtual_depth] resolution={width}x{height} "
        f"pixel_m={sampling_metrics['pixel_size_meters']:.6g} "
        f"voxel_m={sampling_metrics['voxel_size_meters']:.6g} "
        f"pixel_voxel_ratio={sampling_metrics['pixel_to_voxel_ratio']:.3f}"
    )
    default_far = camera_distance + scene_radius * clip_radius_factor
    focal = height / (2.0 * math.tan(math.radians(fov_degrees) / 2.0))
    intrinsic_matrix = np.asarray(
        ((focal, 0.0, width / 2.0), (0.0, focal, height / 2.0), (0.0, 0.0, 1.0)),
        dtype=np.float64,
    )
    intrinsic = o3d.camera.PinholeCameraIntrinsic(
        width, height, focal, focal, width / 2.0, height / 2.0
    )
    if profiler is not None:
        profiler.buffers(
            points=points.nbytes,
            scales=scales.nbytes,
            quaternions=quaternions.nbytes,
            opacity=opacity.nbytes,
        )
        profiler.set_stage("tsdf_volume_setup")
    settings = tsdf_settings or {}
    tensor_backend = settings.get("backend", "open3d_scalable") == "open3d_tensor"
    shared_grid_backend = settings.get("backend") == "shared_grid"
    if tensor_backend:
        tensor_settings = settings.get("open3d_tensor", {})
        backend_device = _open3d_cuda_device(o3d, torch.device(device).index or 0)
        block_count = int(tensor_settings.get("block_count", 16384))
        block_resolution = 16
        bytes_per_block = block_resolution**3 * 2 * np.dtype(np.float32).itemsize + 64
        estimated_volume_bytes = block_count * bytes_per_block
        if profiler is not None:
            profiler.buffers(tsdf_tensor_capacity_estimate=estimated_volume_bytes)
        budget_bytes = int(tensor_settings.get("vram_budget_mib", 4096)) * 1024**2
        free_bytes, _ = torch.cuda.mem_get_info(torch.device(device))
        _check_tensor_vram_budget(estimated_volume_bytes, budget_bytes, free_bytes)
        try:
            volume = o3d.t.geometry.VoxelBlockGrid(
                attr_names=("tsdf", "weight"),
                attr_dtypes=(o3d.core.float32, o3d.core.float32),
                attr_channels=((1,), (1,)),
                voxel_size=voxel_size,
                block_resolution=block_resolution,
                block_count=block_count,
                device=backend_device,
            )
        except RuntimeError as exc:
            raise RuntimeError(f"Open3D Tensor TSDF allocation failed: {exc}") from exc
        intrinsic_tensor = o3d.core.Tensor(intrinsic_matrix, o3d.core.float64)
        weight_threshold = float(tensor_settings.get("weight_threshold", 0.0))
        log_message(
            f"[tsdf] backend=open3d_tensor blocks={block_count} "
            f"estimated_vram_mib={estimated_volume_bytes / 1024**2:.1f}"
        )
    elif shared_grid_backend:
        volume = shared_volume
    else:
        volume = o3d.pipelines.integration.ScalableTSDFVolume(
            voxel_length=voxel_size,
            sdf_trunc=voxel_size * truncation_voxels,
            color_type=o3d.pipelines.integration.TSDFVolumeColorType.NoColor,
        )
    color = o3d.geometry.Image(np.zeros((height, width, 3), dtype=np.uint8))
    directions = _fibonacci_directions(views)
    cameras = [
        _camera_matrices(target + direction * camera_distance, target) for direction in directions
    ]
    target_device = torch.device(device)
    if profiler is not None:
        profiler.set_stage("gaussian_host_to_device_transfer")
    points_gpu = torch.as_tensor(points, device=target_device)
    scales_gpu = torch.as_tensor(scales, device=target_device)
    quaternions_gpu = torch.as_tensor(quaternions, device=target_device)
    opacity_gpu = torch.as_tensor(opacity, device=target_device)
    colors_gpu = torch.zeros((len(indices), 3), dtype=torch.float32, device=target_device)
    intrinsics_gpu = torch.as_tensor(
        intrinsic_matrix, dtype=torch.float32, device=target_device
    ).unsqueeze(0)
    if profiler is not None:
        profiler.record("tile_preprocessing", time.perf_counter() - tile_preprocess_started)
        profiler.buffers(
            gaussian_inputs_gpu=sum(
                tensor.numel() * tensor.element_size()
                for tensor in (points_gpu, scales_gpu, quaternions_gpu, opacity_gpu, colors_gpu)
            ),
            depth_image_estimate=width * height * np.dtype(np.float32).itemsize,
        )
    valid_depth_pixels = 0
    raster_cuda_events = []
    rasterization_host_seconds = 0.0
    first_rasterization_host_seconds = 0.0
    transfer_seconds = 0.0
    integration_seconds = 0.0
    for view_index, (_, world_to_camera) in enumerate(cameras):
        camera_points = points @ world_to_camera[:3, :3].T + world_to_camera[:3, 3]
        center_depths = camera_points[:, 2]
        depth_radii = support_radii @ np.abs(world_to_camera[:3, 2])
        near = max(1e-5, float(np.min(center_depths - depth_radii)))
        far = max(default_far, float(np.max(center_depths + depth_radii)), near + 1e-5)
        del camera_points, center_depths, depth_radii
        if profiler is not None:
            profiler.set_stage("rasterization_host_call")
        render_started = time.perf_counter()
        if profiler is not None:
            cuda_start = torch.cuda.Event(enable_timing=True)
            cuda_end = torch.cuda.Event(enable_timing=True)
            cuda_start.record()
        rendered, alpha, _ = rasterization(
            means=points_gpu,
            quats=quaternions_gpu,
            scales=scales_gpu,
            opacities=opacity_gpu,
            colors=colors_gpu,
            viewmats=torch.as_tensor(
                world_to_camera, dtype=torch.float32, device=target_device
            ).unsqueeze(0),
            Ks=intrinsics_gpu,
            width=width,
            height=height,
            near_plane=near,
            far_plane=far,
            render_mode="ED",
        )
        if profiler is not None:
            cuda_end.record()
            raster_cuda_events.append((cuda_start, cuda_end))
        render_call_seconds = time.perf_counter() - render_started
        rasterization_host_seconds += render_call_seconds
        if view_index == 0:
            first_rasterization_host_seconds = render_call_seconds
        if profiler is not None:
            profiler.set_stage("depth_masking")
        depth = rendered[0, ..., 0]
        valid = (
            torch.isfinite(depth)
            & (depth >= near)
            & (depth <= far)
            & (alpha[0, ..., 0] >= alpha_threshold)
        )
        if profiler is not None:
            profiler.set_stage("device_to_host_transfer_and_wait")
        transfer_started = time.perf_counter()
        masked_depth = torch.where(valid, depth, 0.0).to(torch.float32)
        if tensor_backend:
            if profiler is not None:
                profiler.set_stage("tsdf_integration")
            integration_started = time.perf_counter()
            integration_volume = volume
            backend_device = _open3d_cuda_device(o3d, target_device.index or 0)
            depth_image = _open3d_depth_image(masked_depth, target_device)
            depth_max = float(far)
            camera_tensor = o3d.core.Tensor(world_to_camera, o3d.core.float64)
            try:
                block_coordinates = integration_volume.compute_unique_block_coordinates(
                    depth_image,
                    intrinsic_tensor,
                    camera_tensor,
                    1.0,
                    depth_max,
                    truncation_voxels,
                )
                if block_coordinates.shape[0] > 0:
                    active_blocks = integration_volume.hashmap().size()
                    _, existing_mask = integration_volume.hashmap().find(block_coordinates)
                    new_blocks = int(existing_mask.logical_not().to(o3d.core.int32).sum().item())
                    if active_blocks + new_blocks > block_count:
                        raise RuntimeError(
                            "Open3D Tensor TSDF exceeded configured block capacity "
                            f"({active_blocks}+{new_blocks} > {block_count})"
                        )
                    integration_volume.integrate(
                        block_coordinates,
                        depth_image,
                        intrinsic_tensor,
                        camera_tensor,
                        1.0,
                        depth_max,
                        truncation_voxels,
                    )
                    if tensor_backend:
                        o3d.core.cuda.synchronize()
                    integration_seconds += time.perf_counter() - integration_started
            except RuntimeError as exc:
                if "No block is touched in TSDF volume" in str(exc):
                    pass
                else:
                    raise
            valid_count = int(torch.count_nonzero(masked_depth).item())
            del depth_image, camera_tensor
        else:
            depth_array = masked_depth.cpu().numpy()
            if shared_grid_backend:
                depth_array = _mask_depth_to_tile_core(
                    depth_array,
                    intrinsic_matrix,
                    world_to_camera,
                    shared_core_lower,
                    shared_core_upper,
                    shared_dimensions,
                )
            transfer_seconds += time.perf_counter() - transfer_started
            rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
                color,
                o3d.geometry.Image(np.ascontiguousarray(depth_array)),
                depth_scale=1.0,
                depth_trunc=far,
                convert_rgb_to_intensity=False,
            )
            if profiler is not None:
                profiler.set_stage("tsdf_integration")
            integration_started = time.perf_counter()
            volume.integrate(rgbd, intrinsic, world_to_camera)
            integration_seconds += time.perf_counter() - integration_started
            valid_count = int(np.count_nonzero(depth_array))
            del depth_array
        valid_depth_pixels += valid_count
        del rendered, alpha, depth, valid, masked_depth
    del points_gpu, scales_gpu, quaternions_gpu, opacity_gpu, colors_gpu, intrinsics_gpu
    if not valid_depth_pixels:
        if not shared_grid_backend:
            del volume
        if profiler is not None:
            profiler.set_stage("cuda_event_synchronization")
            sync_started = time.perf_counter()
            for _, event in raster_cuda_events:
                event.synchronize()
            profiler.record("cuda_event_synchronization", time.perf_counter() - sync_started)
            profiler.record("rasterization_host_calls", rasterization_host_seconds)
            profiler.record("first_rasterization_host_call", first_rasterization_host_seconds)
            profiler.record("device_to_host_transfer_and_wait", transfer_seconds)
            profiler.record("tsdf_integration", integration_seconds)
            profiler.record(
                "cuda_event_elapsed",
                sum(start.elapsed_time(end) for start, end in raster_cuda_events) / 1000.0,
            )
            if raster_cuda_events:
                profiler.record(
                    "first_rasterization_cuda_event",
                    raster_cuda_events[0][0].elapsed_time(raster_cuda_events[0][1]) / 1000.0,
                )
        return np.empty((0, 3)), np.empty((0, 3), dtype=np.int64), 0
    if shared_grid_backend:
        if profiler is not None:
            profiler.record("rasterization_host_calls", rasterization_host_seconds)
            profiler.record("device_to_host_transfer_and_wait", transfer_seconds)
            profiler.record("tsdf_integration", integration_seconds)
        return np.empty((0, 3)), np.empty((0, 3), dtype=np.int64), valid_depth_pixels
    if profiler is not None:
        profiler.set_stage("cuda_event_synchronization")
        sync_started = time.perf_counter()
        for _, event in raster_cuda_events:
            event.synchronize()
        profiler.record("cuda_event_synchronization", time.perf_counter() - sync_started)
        profiler.record("rasterization_host_calls", rasterization_host_seconds)
        profiler.record("first_rasterization_host_call", first_rasterization_host_seconds)
        profiler.record("device_to_host_transfer_and_wait", transfer_seconds)
        profiler.record("tsdf_integration", integration_seconds)
        profiler.record(
            "cuda_event_elapsed",
            sum(start.elapsed_time(end) for start, end in raster_cuda_events) / 1000.0,
        )
        if raster_cuda_events:
            profiler.record(
                "first_rasterization_cuda_event",
                raster_cuda_events[0][0].elapsed_time(raster_cuda_events[0][1]) / 1000.0,
            )
    if profiler is not None:
        profiler.set_stage("mesh_extraction")
    extraction_started = time.perf_counter()
    try:
        mesh = (
            volume.extract_triangle_mesh(weight_threshold=weight_threshold)
            if tensor_backend
            else volume.extract_triangle_mesh()
        )
    except RuntimeError as exc:
        if tensor_backend and "Tensor has shape {0}" in str(exc):
            if profiler is not None:
                profiler.record("mesh_extraction", time.perf_counter() - extraction_started)
            return np.empty((0, 3)), np.empty((0, 3), dtype=np.int64), valid_depth_pixels
        raise
    if tensor_backend:
        o3d.core.cuda.synchronize()
        vertices_tensor = mesh.vertex.positions.to(o3d.core.Device("CPU:0"))
        triangles_tensor = mesh.triangle.indices.to(o3d.core.Device("CPU:0"))
        vertices = np.asarray(vertices_tensor.numpy(), dtype=np.float64)
        triangles = np.asarray(triangles_tensor.numpy(), dtype=np.int64)
        del volume, mesh
        if profiler is not None:
            profiler.record("mesh_extraction", time.perf_counter() - extraction_started)
        if not len(triangles):
            return np.empty((0, 3)), np.empty((0, 3), dtype=np.int64), valid_depth_pixels
        return vertices, triangles, valid_depth_pixels
    del volume
    if profiler is not None:
        profiler.record("mesh_extraction", time.perf_counter() - extraction_started)
    if not mesh.has_triangles():
        return np.empty((0, 3)), np.empty((0, 3), dtype=np.int64), valid_depth_pixels
    return (
        np.asarray(mesh.vertices, dtype=np.float64),
        np.asarray(mesh.triangles, dtype=np.int64),
        valid_depth_pixels,
    )


def _save_tile(path: Path, key: str, vertices, faces, metrics):
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with temporary.open("wb") as stream:
            np.savez(
                stream,
                vertices=np.asarray(vertices, dtype=np.float64),
                faces=np.asarray(faces, dtype=np.int64),
                cache_key=np.asarray(key),
                metadata=np.asarray(json.dumps(metrics, ensure_ascii=False)),
            )
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _load_tile(path: Path, key: str):
    try:
        with np.load(path, allow_pickle=False) as archive:
            if str(archive["cache_key"].item()) != key:
                return None
            return (
                archive["vertices"],
                archive["faces"],
                json.loads(str(archive["metadata"].item())),
            )
    except (OSError, ValueError, KeyError, json.JSONDecodeError):
        return None


def reconstruct_stitched(
    input_path: str | Path,
    output_path: str | Path,
    config: dict,
    *,
    device_name: str = "cuda:0",
    work_dir: str | Path | None = None,
    report_path: str | Path | None = None,
    simplification_candidate_path: str | Path | None = None,
    overwrite: bool = False,
    profile: bool = False,
) -> dict:
    """Recreate the historical clipped-and-welded direct-depth mesh from PLY."""
    output = Path(output_path).resolve()
    context = RunProfiler(output) if profile else nullcontext()
    with context as profiler:
        report = _reconstruct_stitched(
            input_path,
            output,
            config,
            device_name,
            work_dir,
            report_path,
            simplification_candidate_path,
            overwrite,
            profiler,
        )

    if report_path is not None:
        report_target = Path(report_path)
        report_target.parent.mkdir(parents=True, exist_ok=True)
        report_target.write_text(
            json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
    log_message(
        f"[done] {output} vertices={report['output_vertices']:,} "
        f"faces={report['output_faces']:,} time={report['elapsed_seconds']:.1f}s"
    )
    return report


def _reconstruct_stitched(
    input_path: str | Path,
    output: Path,
    config: dict,
    device_name: str,
    work_dir: str | Path | None,
    report_path: str | Path | None,
    simplification_candidate_path: str | Path | None,
    overwrite: bool,
    profiler: RunProfiler | None,
) -> dict:
    source = Path(input_path).resolve()
    candidate_output = (
        Path(simplification_candidate_path).resolve()
        if simplification_candidate_path is not None
        else None
    )
    candidate_quality_path = (
        candidate_output.with_suffix(".quality.json") if candidate_output is not None else None
    )
    if source == output:
        raise ValueError("input and output paths must differ")
    if output.suffix.lower() not in MESH_EXTENSIONS:
        raise ValueError(f"unsupported output format: {output.suffix}")
    up_axis = config["scene"]["up_axis"]
    if output.exists() and not overwrite:
        raise FileExistsError(f"output exists (pass --overwrite): {output}")
    if candidate_output is not None:
        if not config["pipelines"]["mesh_postprocess"]["simplification"]["enabled"]:
            raise ValueError("simplification candidate output requires simplification.enabled")
        if candidate_output.suffix.lower() not in MESH_EXTENSIONS:
            raise ValueError(f"unsupported candidate output format: {candidate_output.suffix}")
        if candidate_output in {source, output} or candidate_quality_path in {source, output}:
            raise ValueError(
                "candidate output and its quality report must differ from input/output"
            )
        for path in (candidate_output, candidate_quality_path):
            if path.exists() and not overwrite:
                raise FileExistsError(f"output exists (pass --overwrite): {path}")
    if not source.is_file():
        raise FileNotFoundError(source)
    if not torch.cuda.is_available():
        raise RuntimeError("stitched direct-depth reconstruction requires CUDA")
    device = torch.device(device_name)
    if device.type != "cuda" or (
        device.index is not None and device.index >= torch.cuda.device_count()
    ):
        raise ValueError(f"CUDA device is unavailable: {device_name}")
    torch.cuda.set_device(device)
    if profiler is not None:
        profiler.set_device(device)

    reconstruction = config["pipelines"]["reconstruction"]
    tiling = reconstruction["tiling"]
    tile_simplification = reconstruction.get("tile_simplification", {})
    tile_simplification_enabled = tile_simplification.get("enabled", False)
    tile_simplification_ratio = float(tile_simplification.get("target_face_ratio", 1.0))
    tile_simplification_preserve_border = tile_simplification.get("preserve_border", True)
    use_3d_tiling = tiling.get("mode", "2d") == "3d"
    depth = reconstruction["virtual_depth"]
    tsdf = reconstruction["tsdf"]
    anchor_center = tiling.get("grid_anchor_center")
    anchor_size = tiling.get("grid_anchor_size")
    protected_paths = {source, output}
    if candidate_output is not None:
        protected_paths.update((candidate_output, candidate_quality_path))
    if report_path is not None and Path(report_path).resolve() in protected_paths:
        raise ValueError("report path must differ from input and output paths")
    if work_dir is not None:
        checkpoint_dir = Path(work_dir).resolve()
        if output.is_relative_to(checkpoint_dir) or (
            candidate_output is not None and candidate_output.is_relative_to(checkpoint_dir)
        ):
            raise ValueError("output file cannot be inside the tile checkpoint directory")

    tile_size = float(tiling["tile_size"])
    overlap = float(tiling["overlap"])
    voxel_size = float(tsdf["voxel_size"])
    views = int(depth["views"])
    resolution = tuple(map(int, depth["resolution"]))
    fov_degrees = float(depth["vertical_fov_degrees"])
    alpha_threshold = float(depth["min_alpha"])
    camera_margin = float(depth["camera_margin"])
    clip_radius_factor = float(depth["clip_radius_factor"])
    support_sigmas = float(depth.get("support_sigmas", _GAUSSIAN_SUPPORT_SIGMAS))
    truncation_voxels = float(tsdf["truncation_voxels"])
    tsdf_backend = tsdf.get("backend", "open3d_scalable")
    tsdf_settings = {"backend": tsdf_backend}
    if tsdf_backend == "open3d_tensor":
        open3d_tensor = tsdf.get("open3d_tensor", {})
        tsdf_settings["open3d_tensor"] = {
            "block_count": int(open3d_tensor.get("block_count", 16384)),
            "weight_threshold": float(open3d_tensor.get("weight_threshold", 0.0)),
            "vram_budget_mib": int(open3d_tensor.get("vram_budget_mib", 4096)),
        }
    weld_match_tolerance_voxels = float(tiling["weld_match_tolerance_voxels"])
    seam_plane_tolerance_voxels = float(tiling["seam_plane_tolerance_voxels"])

    report: dict = {
        "input": str(source),
        "output": str(output),
        "method": (
            "core-owned virtual depth integrated into one CPU TSDF volume and extracted once"
            if tsdf_backend == "shared_grid"
            else "direct virtual depth per overlapping tile, clipped and seam-welded"
        ),
        "status": "running",
        "tsdf_backend": tsdf_backend,
        "tsdf_settings": tsdf_settings,
        "scene_settings": config["scene"],
        "tile_simplification_settings": {
            "enabled": tile_simplification_enabled,
            "target_face_ratio": tile_simplification_ratio,
            "preserve_border": tile_simplification_preserve_border,
        },
        "mesh_postprocess_settings": config["pipelines"]["mesh_postprocess"],
    }
    started = time.perf_counter()
    if profiler is not None:
        profiler.set_stage("input_loading")
    input_read_started = time.perf_counter()
    data = read_gaussian_ply(source)
    input_read_seconds = time.perf_counter() - input_read_started
    if len(data.invalid_opacity_indices):
        log_message(
            f"[gaussian_validation] excluding {len(data.invalid_opacity_indices):,} "
            "Gaussians with NaN opacity"
        )
    if profiler is not None:
        profiler.record("input_loading", input_read_seconds)
        profiler.buffers(
            ply_columns_logical_bytes=sum(column.nbytes for column in data.columns.values())
        )
        profiler.set_stage("floater_filtering")
    report["input_sha256"] = data.source_sha256
    floater_started = time.perf_counter()
    (
        active_indices,
        scene_minimum,
        scene_maximum,
        removed_count,
        low_opacity_count,
        large_scale_count,
    ) = _filter_floater_gaussians(data, reconstruction, voxel_size)
    floater_filter_seconds = time.perf_counter() - floater_started
    if profiler is not None:
        profiler.record("floater_filtering", floater_filter_seconds)
        if active_indices is not None:
            profiler.buffers(active_gaussian_indices=active_indices.nbytes)
        profiler.set_stage("scene_normalization")
    report.update(
        {
            "input_gaussians": data.count,
            "low_opacity_gaussians": (
                low_opacity_count
                if reconstruction["floater_removal"]["enabled"]
                and reconstruction["floater_removal"].get("low_opacity_enabled", True)
                else None
            ),
            "large_scale_gaussians": (
                large_scale_count
                if reconstruction["floater_removal"]["enabled"]
                and reconstruction["floater_removal"].get("isolated_scale_enabled", True)
                else None
            ),
            "removed_gaussians": removed_count,
            "retained_gaussians": data.count - removed_count,
            "invalid_opacity_gaussians": int(len(data.invalid_opacity_indices)),
            "input_bounds": {
                "minimum": data.minimum.tolist(),
                "maximum": data.maximum.tolist(),
            },
            "retained_bounds": {
                "minimum": scene_minimum.tolist(),
                "maximum": scene_maximum.tolist(),
            },
        }
    )
    normalization_started = time.perf_counter()
    normalization_center, normalization_scale, normalized_minimum, normalized_maximum = (
        _normalize_scene_bounds(scene_minimum, scene_maximum, up_axis)
    )
    normalization_seconds = time.perf_counter() - normalization_started
    normalized_tile_size = tile_size * normalization_scale
    normalized_overlap = overlap * normalization_scale
    normalized_voxel_size = voxel_size * normalization_scale
    normalized_tile_minimum = normalized_minimum.copy()
    normalized_tile_maximum = normalized_maximum.copy()
    if anchor_center is not None:
        coordinate_transform = _UP_Y_TO_Z if up_axis == "Y" else np.eye(3)
        normalized_anchor_center = (
            coordinate_transform @ np.asarray(anchor_center, dtype=np.float64)
            - normalization_center
        ) * normalization_scale
        normalized_anchor_size = (
            np.abs(coordinate_transform) @ np.asarray(anchor_size, dtype=np.float64)
        ) * normalization_scale
    else:
        normalized_anchor_center = None
        normalized_anchor_size = None
    if use_3d_tiling:
        vertical_tile_size = float(tiling["vertical_tile_size"])
        vertical_overlap = float(tiling.get("vertical_overlap", 0.0))
        vertical_grid_origin = float(tiling.get("vertical_grid_origin", 0.0))
        normalized_vertical_origin = (
            vertical_grid_origin - normalization_center[2]
        ) * normalization_scale
        if normalized_anchor_center is None:
            horizontal_origin = (
                np.floor(normalized_minimum[:2] / normalized_tile_size) * normalized_tile_size
            )
        else:
            horizontal_origin = (
                np.round(
                    (
                        normalized_anchor_center[:2]
                        - np.asarray((0.0, normalized_anchor_size[1] / 2.0))
                    )
                    / normalized_voxel_size
                )
                * normalized_voxel_size
            )
        normalized_overlaps = np.asarray(
            (normalized_overlap, normalized_overlap, vertical_overlap * normalization_scale),
            dtype=np.float32,
        )
    else:
        vertical_tile_size = None
        vertical_overlap = float(tiling.get("vertical_overlap", 0.0))
        vertical_grid_origin = float(tiling.get("vertical_grid_origin", 0.0))
        normalized_overlaps = np.asarray(
            (normalized_overlap, normalized_overlap, vertical_overlap * normalization_scale),
            dtype=np.float32,
        )
    generation = {
        "algorithm": 3,
        "pipeline_revision": 5,
        "gaussian_tile_support_sigmas": support_sigmas,
        "input_sha256": data.source_sha256,
        "tile_size": tile_size,
        "overlap": overlap,
        "voxel_size": voxel_size,
        "views": views,
        "resolution": list(resolution),
        "fov_degrees": fov_degrees,
        "alpha_threshold": alpha_threshold,
        "camera_margin": camera_margin,
        "clip_radius_factor": clip_radius_factor,
        "truncation_voxels": truncation_voxels,
        "grid_anchor_center": list(anchor_center) if anchor_center is not None else None,
        "grid_anchor_size": list(anchor_size) if anchor_size is not None else None,
        "weld_match_tolerance_voxels": weld_match_tolerance_voxels,
        "seam_plane_tolerance_voxels": seam_plane_tolerance_voxels,
        "normalization_scale": normalization_scale,
        "normalization_center": normalization_center.tolist(),
        "normalized_tile_size": normalized_tile_size,
        "normalized_overlap": normalized_overlap,
        "normalized_voxel_size": normalized_voxel_size,
    }
    if tsdf_backend == "open3d_tensor":
        generation["tsdf_backend"] = tsdf_backend
        generation["tsdf_settings"] = tsdf_settings
        generation["open3d_version"] = importlib.metadata.version("open3d")
    elif tsdf_backend == "shared_grid":
        generation["algorithm"] = 7
        generation["tsdf_backend"] = tsdf_backend
        generation["tsdf_settings"] = tsdf_settings
        generation["open3d_version"] = importlib.metadata.version("open3d")
    if use_3d_tiling:
        generation.update(
            {
                "algorithm": 4,
                "tiling_mode": "3d",
                "vertical_tile_size": vertical_tile_size,
                "vertical_overlap": vertical_overlap,
                "vertical_grid_origin": vertical_grid_origin,
                "normalized_vertical_tile_size": vertical_tile_size * normalization_scale,
                "normalized_vertical_overlap": vertical_overlap * normalization_scale,
                "normalized_vertical_grid_origin": normalized_vertical_origin,
            }
        )
    if reconstruction["floater_removal"]["enabled"]:
        generation["algorithm"] = 6 if use_3d_tiling else 5
        generation["floater_removal"] = {
            "algorithm": 6,
            **reconstruction["floater_removal"],
        }
    if tile_simplification_enabled:
        generation["tile_simplification"] = {
            "algorithm": 1,
            "target_face_ratio": tile_simplification_ratio,
            "preserve_border": tile_simplification_preserve_border,
        }
    if up_axis == "Z":
        generation["up_axis"] = "Z"
    run_hash = hashlib.sha256(json.dumps(generation, sort_keys=True).encode()).hexdigest()
    cache_root = (
        Path(work_dir).resolve()
        if work_dir is not None
        else output.parent / f".{output.name}.stitched-work"
    )
    run_root = cache_root / run_hash
    run_root.mkdir(parents=True, exist_ok=True)
    if profiler is not None:
        profiler.checkpoint_dir = run_root
        profiler.record("scene_normalization", normalization_seconds)
        profiler.set_stage("checkpoint_setup")
    lock_path = run_root / ".lock"
    descriptor = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o600)
    try:
        fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as exc:
        os.close(descriptor)
        raise RuntimeError(f"tile checkpoint is already in use: {run_root}") from exc

    try:
        if profiler is not None:
            profiler.set_stage("tile_selection")
        active_count = data.count if active_indices is None else len(active_indices)
        tile_selection_started = time.perf_counter()
        if use_3d_tiling:
            normalized_positions = np.empty((active_count, 3), dtype=np.float32)
        else:
            x = np.empty(active_count, dtype=np.float32)
            y = np.empty(active_count, dtype=np.float32)
        normalized_support_radii = np.empty((active_count, 3), dtype=np.float32)
        for chunk_start in range(0, active_count, _GAUSSIAN_SUPPORT_BATCH):
            chunk_stop = min(chunk_start + _GAUSSIAN_SUPPORT_BATCH, active_count)
            if active_indices is None:
                source_indices = slice(chunk_start, chunk_stop)
                positions = np.column_stack(
                    (
                        data.columns["x"][source_indices],
                        data.columns["y"][source_indices],
                        data.columns["z"][source_indices],
                    )
                ).astype(np.float64)
            else:
                source_indices = active_indices[chunk_start:chunk_stop]
                positions = data.positions_at(source_indices).astype(np.float64)
            coordinate_transform = _UP_Y_TO_Z if up_axis == "Y" else np.eye(3)
            rotated = positions @ coordinate_transform.T
            normalized = (rotated - normalization_center) * normalization_scale
            support_radii = (
                _gaussian_support_radii(data, source_indices, up_axis, support_sigmas)
                * normalization_scale
            )
            if not np.isfinite(support_radii).all() or np.any(
                support_radii > np.finfo(np.float32).max
            ):
                raise ValueError("Gaussian support radii exceed the supported coordinate range")
            support_radii = support_radii.astype(np.float32)
            normalized_support_radii[chunk_start:chunk_stop] = support_radii
            normalized_tile_minimum = np.minimum(
                normalized_tile_minimum, (normalized - support_radii).min(axis=0)
            )
            normalized_tile_maximum = np.maximum(
                normalized_tile_maximum, (normalized + support_radii).max(axis=0)
            )
            if use_3d_tiling:
                normalized_positions[chunk_start:chunk_stop] = normalized
            else:
                x[chunk_start:chunk_stop] = normalized[:, 0]
                y[chunk_start:chunk_stop] = normalized[:, 1]
            del positions, rotated, normalized, support_radii
        if profiler is not None:
            profiler.buffers(
                normalized_coordinates=normalized_positions.nbytes
                if use_3d_tiling
                else x.nbytes + y.nbytes
            )
        if use_3d_tiling:
            tile_origin = np.asarray(
                (*horizontal_origin, normalized_vertical_origin), dtype=np.float64
            )
            tile_sizes = np.asarray(
                (
                    normalized_tile_size,
                    normalized_tile_size,
                    vertical_tile_size * normalization_scale,
                ),
                dtype=np.float64,
            )
            core_counts, candidate_indices = _tile_gaussian_buckets_3d(
                normalized_positions,
                tile_origin,
                tile_sizes,
                normalized_overlaps,
                active_indices,
                normalized_support_radii,
            )
            grid_low = np.floor((normalized_tile_minimum - tile_origin) / tile_sizes).astype(
                np.int64
            )
            grid_high = np.floor((normalized_tile_maximum - tile_origin) / tile_sizes).astype(
                np.int64
            )
            grid_tile_count = math.prod((grid_high - grid_low + 1).tolist())
            tiles = _tile_grid_3d(
                normalized_tile_minimum,
                normalized_tile_maximum,
                normalized_tile_size,
                vertical_tile_size * normalization_scale,
                horizontal_origin,
                normalized_vertical_origin,
                tile_keys=candidate_indices.keys(),
            )
            del normalized_positions
        else:
            if normalized_anchor_center is None:
                origin = (
                    np.floor(normalized_tile_minimum[:2] / normalized_tile_size)
                    * normalized_tile_size
                )
            else:
                origin = (
                    np.round(
                        (
                            normalized_anchor_center[:2]
                            - np.asarray((0.0, normalized_anchor_size[1] / 2.0))
                        )
                        / normalized_voxel_size
                    )
                    * normalized_voxel_size
                )
            core_counts, candidate_indices = _tile_gaussian_buckets_2d(
                x,
                y,
                origin,
                normalized_tile_size,
                normalized_overlap,
                active_indices,
                normalized_support_radii[:, :2],
            )
            grid_low = np.floor(
                (normalized_tile_minimum[:2] - origin) / normalized_tile_size
            ).astype(np.int64)
            grid_high = np.floor(
                (normalized_tile_maximum[:2] - origin) / normalized_tile_size
            ).astype(np.int64)
            grid_tile_count = math.prod((grid_high - grid_low + 1).tolist())
            tiles = _tile_grid(
                normalized_tile_minimum,
                normalized_tile_maximum,
                normalized_tile_size,
                normalized_voxel_size,
                normalized_anchor_center,
                normalized_anchor_size,
                grid_origin=origin,
                tile_keys=candidate_indices.keys(),
            )
            del x, y
        candidate_indices = {
            key: indices for key, indices in candidate_indices.items() if key in tiles
        }
        tile_keys = sorted(tiles)
        sample_ordinals = np.linspace(
            0, active_count - 1, min(active_count, 250_000), dtype=np.int64
        )
        sample_source_indices = (
            sample_ordinals if active_indices is None else active_indices[sample_ordinals]
        )
        sampled_log_scales = np.column_stack(
            [data.columns[f"scale_{axis}"][sample_source_indices] for axis in range(3)]
        ).astype(np.float64)
        sampled_scales = np.exp(sampled_log_scales).reshape(-1)
        sampled_support = (normalized_support_radii[sample_ordinals] / normalization_scale).reshape(
            -1
        )
        sampled_opacity = _sigmoid(data.columns["opacity"][sample_source_indices])
        tile_assignments = sum(len(indices) for indices in candidate_indices.values())
        report["gaussian_support_diagnostics"] = {
            "support_sigmas": support_sigmas,
            "sample_count": int(len(sample_ordinals)),
            "scale_meters": {
                "minimum": float(np.min(sampled_scales)),
                "median": float(np.percentile(sampled_scales, 50)),
                "p95": float(np.percentile(sampled_scales, 95)),
                "p99": float(np.percentile(sampled_scales, 99)),
                "maximum": float(np.max(sampled_scales)),
            },
            "support_radius_meters": {
                "minimum": float(np.min(sampled_support)),
                "median": float(np.percentile(sampled_support, 50)),
                "p95": float(np.percentile(sampled_support, 95)),
                "p99": float(np.percentile(sampled_support, 99)),
                "maximum": float(np.max(sampled_support)),
            },
            "opacity": {
                "minimum": float(np.min(sampled_opacity)),
                "median": float(np.percentile(sampled_opacity, 50)),
                "p95": float(np.percentile(sampled_opacity, 95)),
                "maximum": float(np.max(sampled_opacity)),
            },
            "candidate_tile_count": int(len(tiles)),
            "grid_tile_count": int(grid_tile_count),
            "core_tile_count": int(len(core_counts)),
            "gaussian_tile_assignments": int(tile_assignments),
            "mean_gaussians_per_candidate_tile": float(tile_assignments / max(len(tiles), 1)),
        }
        log_message(
            f"[tile selection] candidate_tiles={len(tiles):,}/{grid_tile_count:,} "
            f"assignments={tile_assignments:,} support_sigma={support_sigmas:g}"
        )
        del sampled_log_scales, sampled_scales, sampled_support, sampled_opacity
        if profiler is not None:
            profiler.record("tile_selection", time.perf_counter() - tile_selection_started)
            profiler.buffers(
                tile_candidate_indices=sum(indices.nbytes for indices in candidate_indices.values())
            )
        tile_reports = []
        tile_paths = {}
        run_gpu_peak_memory_bytes = 0
        shared_volume = None
        if tsdf_backend == "shared_grid":
            if profiler is not None:
                profiler.set_stage("tsdf_volume_setup")
            import open3d as o3d

            shared_volume = o3d.pipelines.integration.ScalableTSDFVolume(
                voxel_length=normalized_voxel_size,
                sdf_trunc=normalized_voxel_size * truncation_voxels,
                color_type=o3d.pipelines.integration.TSDFVolumeColorType.NoColor,
            )
            log_message("[tsdf] backend=shared_grid device=CPU")
        tile_started = time.perf_counter()
        if profiler is not None:
            profiler.set_stage("tile_depth_generation")
        for key in tile_keys:
            if profiler is not None:
                profiler.set_tile(key, "tile_checkpoint_lookup")
            lower, upper, clip_lower, clip_upper = tiles[key]
            tile_name = f"tile-{'-'.join(map(str, key))}.npz"
            tile_path = run_root / tile_name
            cache_key = hashlib.sha256(
                json.dumps({"run": run_hash, "tile": key}, sort_keys=True).encode()
            ).hexdigest()
            cached = (
                _load_tile(tile_path, cache_key)
                if tsdf_backend != "shared_grid" and tile_path.exists()
                else None
            )
            if cached is not None:
                vertices, faces, tile_report = cached
                if profiler is not None:
                    profiler.buffers(
                        checkpoint_vertices=vertices.nbytes, checkpoint_faces=faces.nbytes
                    )
                log_message(f"[tile {key}] checkpoint reused faces={len(faces):,}")
                tile_gpu_peak_memory_bytes = None
                historical_gpu_peak_memory_bytes = tile_report.get("gpu_peak_memory_bytes")
                historical_gpu_peak_memory_scope = tile_report.get(
                    "gpu_peak_memory_scope", "run-cumulative"
                )
            else:
                tile_started_at = time.perf_counter()
                depth_sampling_metrics = {}
                if profiler is not None:
                    profiler.set_stage("tile_preprocessing")
                else:
                    torch.cuda.reset_peak_memory_stats(device)
                if use_3d_tiling:
                    core_count = core_counts.get(key, 0)
                    indices = candidate_indices.get(key, np.empty(0, dtype=np.int64))
                    rendered_count = int(len(indices))
                    should_render = rendered_count > 0
                    valid_pixels = 0
                    status = "empty-candidates"
                else:
                    core_count = core_counts.get(key, 0)
                    indices = candidate_indices[key]
                    should_render = len(indices) > 0
                    rendered_count = int(len(indices)) if should_render else 0
                    valid_pixels = 0
                    status = "empty-core"
                if not should_render:
                    vertices = np.empty((0, 3), dtype=np.float64)
                    faces = np.empty((0, 3), dtype=np.int64)
                else:
                    log_message(f"[tile {key}] core={core_count:,} rendered={len(indices):,}")
                    radius_ordinals = (
                        indices
                        if active_indices is None
                        else np.searchsorted(active_indices, indices)
                    )
                    tile_support_radii = normalized_support_radii[radius_ordinals]
                    render_lower = (
                        lower
                        if use_3d_tiling
                        else np.asarray((*lower, normalized_minimum[2]), dtype=np.float64)
                    )
                    render_upper = (
                        upper
                        if use_3d_tiling
                        else np.asarray((*upper, normalized_maximum[2]), dtype=np.float64)
                    )
                    vertices, faces, valid_pixels = _render_tile_mesh(
                        data,
                        indices,
                        normalization_center,
                        normalization_scale,
                        normalized_voxel_size,
                        truncation_voxels,
                        views,
                        resolution,
                        fov_degrees,
                        alpha_threshold,
                        camera_margin,
                        clip_radius_factor,
                        support_sigmas,
                        tile_support_radii,
                        render_lower,
                        render_upper,
                        normalized_overlaps,
                        str(device),
                        up_axis,
                        profiler,
                        tsdf_settings,
                        render_metrics=depth_sampling_metrics,
                        tile_dimensions=len(key),
                        **(
                            {
                                "shared_volume": shared_volume,
                                "shared_core_lower": lower,
                                "shared_core_upper": upper,
                                "shared_dimensions": len(key),
                            }
                            if tsdf_backend == "shared_grid"
                            else {}
                        ),
                    )
                    if tsdf_backend != "shared_grid":
                        if profiler is not None:
                            profiler.set_stage("tile_clipping")
                        clip_started = time.perf_counter()
                        vertices, faces = clip_tile(vertices, faces, clip_lower, clip_upper)
                        if profiler is not None:
                            profiler.record("tile_clipping", time.perf_counter() - clip_started)
                    rendered_count = int(len(indices))
                    status = (
                        "integrated-into-shared-grid"
                        if tsdf_backend == "shared_grid"
                        else "completed"
                        if len(faces)
                        else "empty-after-clip"
                    )
                    del indices
                    torch.cuda.empty_cache()
                faces_before_tile_simplification = int(len(faces))
                tile_simplification_seconds = 0.0
                if tile_simplification_enabled:
                    if profiler is not None:
                        profiler.set_stage("tile_simplification")
                    simplify_started_at = time.perf_counter()
                    vertices, faces = simplify_tile_mesh(
                        vertices,
                        faces,
                        tile_simplification_ratio,
                        preserve_border=tile_simplification_preserve_border,
                    )
                    tile_simplification_seconds = time.perf_counter() - simplify_started_at
                    if profiler is not None:
                        profiler.record("tile_simplification", tile_simplification_seconds)
                    if faces_before_tile_simplification and not len(faces):
                        status = "empty-after-tile-simplification"
                tile_gpu_peak_memory_bytes = (
                    profiler.tile_peak_allocated()
                    if profiler is not None
                    else int(torch.cuda.max_memory_allocated(device))
                )
                run_gpu_peak_memory_bytes = max(
                    run_gpu_peak_memory_bytes, tile_gpu_peak_memory_bytes
                )
                historical_gpu_peak_memory_bytes = None
                historical_gpu_peak_memory_scope = None
                tile_report = {
                    "status": status,
                    "core_gaussians": core_count,
                    "rendered_gaussians": rendered_count,
                    "valid_depth_pixels": int(valid_pixels),
                    "virtual_depth_sampling": depth_sampling_metrics,
                    "faces": int(len(faces)),
                    "elapsed_seconds": time.perf_counter() - tile_started_at,
                    "gpu_peak_memory_bytes": tile_gpu_peak_memory_bytes,
                    "gpu_peak_memory_scope": "tile",
                }
                if tile_simplification_enabled:
                    tile_report.update(
                        {
                            "faces_before_tile_simplification": faces_before_tile_simplification,
                            "faces_after_tile_simplification": int(len(faces)),
                            "tile_simplification_seconds": tile_simplification_seconds,
                        }
                    )
                if tsdf_backend != "shared_grid":
                    if profiler is not None:
                        profiler.set_stage("tile_checkpoint_write")
                        profiler.buffers(vertices=vertices.nbytes, faces=faces.nbytes)
                    _save_tile(tile_path, cache_key, vertices, faces, tile_report)
                if tile_simplification_enabled:
                    log_message(
                        f"[tile {key}] {status} faces={faces_before_tile_simplification:,}"
                        f"->{len(faces):,} simplified"
                    )
                else:
                    log_message(f"[tile {key}] {status} faces={len(faces):,}")
            candidate_indices.pop(key, None)
            core_counts.pop(key, None)
            tile_paths[key] = tile_path
            tile_reports.append(
                {
                    "tile": list(key),
                    "checkpoint_reused": cached is not None,
                    **tile_report,
                    "gpu_peak_memory_bytes": tile_gpu_peak_memory_bytes,
                    "historical_gpu_peak_memory_bytes": historical_gpu_peak_memory_bytes,
                    "historical_gpu_peak_memory_scope": historical_gpu_peak_memory_scope,
                }
            )
            del cached, vertices, faces, tile_report
        if profiler is not None:
            profiler.set_tile(None, "tile_cleanup")
        if use_3d_tiling:
            del candidate_indices, core_counts
        report["tile_depth_generation_seconds"] = time.perf_counter() - tile_started
        if profiler is not None:
            profiler.record("tile_depth_generation", report["tile_depth_generation_seconds"])
        if tile_simplification_enabled:
            report["tile_simplification_elapsed_seconds"] = sum(
                tile.get("tile_simplification_seconds", 0.0) for tile in tile_reports
            )
            report["tile_simplification_input_faces"] = sum(
                tile.get("faces_before_tile_simplification", tile["faces"]) for tile in tile_reports
            )
            report["tile_simplification_output_faces"] = sum(
                tile.get("faces_after_tile_simplification", tile["faces"]) for tile in tile_reports
            )

        if tsdf_backend == "shared_grid":
            log_message("[tsdf] finalizing shared grid")
        else:
            log_message(f"[stitch] joining {len(tile_paths)} clipped tiles")
        if profiler is not None:
            profiler.set_stage("stitched_checkpoint_lookup")
        stitch_started = time.perf_counter()
        stitched_path = run_root / "stitched.npz"
        stitched_key = hashlib.sha256(
            json.dumps({"run": run_hash, "stitched_mesh": 1}, sort_keys=True).encode()
        ).hexdigest()
        stitched = _load_tile(stitched_path, stitched_key) if stitched_path.exists() else None
        report["stitched_checkpoint_reused"] = stitched is not None
        stitch_topology_elapsed: dict[str, float] = {}
        if stitched is not None:
            vertices, faces, seam_metrics = stitched
            del stitched
            log_message("[stitch] reusing stitched mesh checkpoint")
        elif tsdf_backend == "shared_grid":
            if profiler is not None:
                profiler.set_stage("mesh_extraction")
            extraction_started = time.perf_counter()
            log_message("[tsdf] extracting shared grid")
            shared_mesh = None
            try:
                shared_mesh = shared_volume.extract_triangle_mesh()
                vertices = np.asarray(shared_mesh.vertices, dtype=np.float64)
                faces = np.asarray(shared_mesh.triangles, dtype=np.int64)
            except RuntimeError as exc:
                if "Tensor has shape {0}" not in str(exc):
                    raise
                vertices = np.empty((0, 3), dtype=np.float64)
                faces = np.empty((0, 3), dtype=np.int64)
            report["mesh_extraction_seconds"] = time.perf_counter() - extraction_started
            if profiler is not None:
                profiler.record("mesh_extraction", report["mesh_extraction_seconds"])
                profiler.buffers(vertices=vertices.nbytes, faces=faces.nbytes)
                profiler.set_stage("topology_aggregation")
            shared_grid_topology = edge_topology_counts(faces, len(vertices))
            shared_seam_edges, shared_seam_length = _shared_grid_seam_metrics(
                vertices,
                faces,
                tiles,
                len(next(iter(tiles))) if tiles else 2,
                normalized_voxel_size * seam_plane_tolerance_voxels,
            )
            seam_metrics = {
                "welded_pairs": 0,
                "seam_boundary_edges": shared_seam_edges,
                "seam_boundary_length": shared_seam_length,
                "shared_grid": True,
                "mesh_topology": {"stitched": shared_grid_topology},
            }
            del shared_mesh, shared_volume
            if profiler is not None:
                profiler.set_stage("stitched_checkpoint_write")
            _save_tile(stitched_path, stitched_key, vertices, faces, seam_metrics)
        else:
            if profiler is not None:
                profiler.set_stage("tile_stitching")

            def load_stitch_part(key):
                tile_path = tile_paths[key]
                if profiler is not None:
                    profiler.set_tile(key, "tile_checkpoint_read")
                cached = _load_tile(
                    tile_path,
                    hashlib.sha256(
                        json.dumps({"run": run_hash, "tile": key}, sort_keys=True).encode()
                    ).hexdigest(),
                )
                if cached is None:
                    raise RuntimeError(f"invalid tile checkpoint: {tile_path}")
                _, _, clip_lower, clip_upper = tiles[key]
                if profiler is not None:
                    profiler.buffers(
                        checkpoint_vertices=cached[0].nbytes, checkpoint_faces=cached[1].nbytes
                    )
                    profiler.set_tile(None, "tile_stitching")
                return cached[0], cached[1], clip_lower, clip_upper

            vertices, faces, seam_metrics = join_tiles_from_loader(
                tile_paths,
                load_stitch_part,
                normalized_voxel_size,
                match_tolerance_voxels=weld_match_tolerance_voxels,
                plane_tolerance_voxels=seam_plane_tolerance_voxels,
                stage_elapsed_seconds=(stitch_topology_elapsed if profiler is not None else None),
                profiler=profiler,
            )
            seam_metrics["seam_boundary_length"] /= normalization_scale
            if profiler is not None:
                profiler.set_stage("stitched_checkpoint_write")
            _save_tile(stitched_path, stitched_key, vertices, faces, seam_metrics)
        mesh_topology = seam_metrics.get("mesh_topology")
        if mesh_topology is None or "stitched" not in mesh_topology:
            if profiler is not None:
                profiler.set_stage("topology_aggregation")
            mesh_topology = {"stitched": edge_topology_counts(faces, len(vertices))}
            seam_metrics["mesh_topology"] = mesh_topology
        if tsdf_backend == "shared_grid":
            report["mesh_extraction_and_topology_seconds"] = time.perf_counter() - stitch_started
        else:
            report["stitching_seconds"] = time.perf_counter() - stitch_started
        if profiler is not None:
            topology_seconds = stitch_topology_elapsed.get("topology_aggregation", 0.0)
            if tsdf_backend != "shared_grid":
                profiler.record(
                    "tile_stitching", max(0.0, report["stitching_seconds"] - topology_seconds)
                )
            if topology_seconds:
                profiler.record("topology_aggregation", topology_seconds)
        if profiler is not None:
            profiler.set_stage("scene_transform")
            profiler.buffers(vertices=vertices.nbytes, faces=faces.nbytes)
        # Match the reference import transform, then restore the source PLY frame.
        coordinate_transform = _UP_Y_TO_Z if up_axis == "Y" else np.eye(3)
        source_origin = normalization_center @ coordinate_transform
        source_vertices = (vertices / normalization_scale) @ coordinate_transform
        mesh = mesh_from_arrays(source_vertices, faces)
        report["raw_vertices"] = int(len(mesh.vertices))
        report["raw_faces"] = int(len(mesh.faces))
        report.update(seam_metrics)
        del vertices, faces, source_vertices, data

        stage_elapsed: dict[str, float] = {}
        stage_metrics: dict[str, dict] = {}
        stage_topology_elapsed: dict[str, float] = {}
        post_started = time.perf_counter()
        mesh_owner = [mesh]
        mesh = None
        if profiler is not None:
            profiler.set_stage("postprocessing")

        candidate_quality_report: dict = {}
        target_candidate_report: dict = {}

        def save_simplification_candidate(candidate, candidate_metrics):
            if candidate_output is None:
                return
            candidate_output.parent.mkdir(parents=True, exist_ok=True)
            candidate.vertices += source_origin
            try:
                save_mesh_atomic(candidate, candidate_output, config, overwrite=overwrite)
            finally:
                candidate.vertices -= source_origin
            target_candidate_report.update(candidate_metrics)
            log_message(f"[simplification] target candidate saved: {candidate_output}")

        mesh = apply_pipeline(
            None,
            config,
            log=log_message,
            scratch_dir=run_root,
            stage_elapsed_seconds=stage_elapsed,
            stage_metrics=stage_metrics,
            stage_topology=mesh_topology,
            topology_elapsed_seconds=(stage_topology_elapsed if profiler is not None else None),
            profiler=profiler,
            mesh_source=mesh_owner.pop,
            simplification_candidate_callback=(
                save_simplification_candidate if candidate_output is not None else None
            ),
            simplification_quality_report=(
                candidate_quality_report if candidate_output is not None else None
            ),
        )
        if profiler is not None:
            for stage_name, elapsed in stage_elapsed.items():
                profiler.record(f"postprocess_{stage_name}", elapsed)
            profiler.record("topology_aggregation", sum(stage_topology_elapsed.values()))
        last_stage = next(
            (
                name
                for name in (
                    "simplification",
                    "plane_flattening",
                    "smoothing",
                    "hole_filling",
                    "cleaning",
                )
                if name in mesh_topology
            ),
            "stitched",
        )
        mesh_topology["final"] = mesh_topology[last_stage].copy()
        report["mesh_topology"] = mesh_topology
        report["postprocess_elapsed_seconds"] = time.perf_counter() - post_started
        report["postprocess_stage_elapsed_seconds"] = stage_elapsed
        report["postprocess_stage_metrics"] = stage_metrics
        if candidate_output is not None:
            simplification_quality = stage_metrics.get("simplification", candidate_quality_report)
            report["simplification_quality"] = simplification_quality
            report["simplification_candidate"] = {
                "path": str(candidate_output),
                **target_candidate_report,
            }
            candidate_quality_path.parent.mkdir(parents=True, exist_ok=True)
            temporary_quality_path = candidate_quality_path.with_name(
                f".{candidate_quality_path.name}.tmp-{os.getpid()}"
            )
            temporary_quality_path.write_text(
                json.dumps(
                    {
                        "candidate": str(candidate_output),
                        "target_candidate": target_candidate_report,
                        "quality_decision": simplification_quality,
                    },
                    indent=2,
                    ensure_ascii=False,
                )
                + "\n",
                encoding="utf-8",
            )
            os.replace(temporary_quality_path, candidate_quality_path)
            report["simplification_candidate_quality_report"] = str(candidate_quality_path)
        report["output_vertices"] = int(len(mesh.vertices))
        report["output_faces"] = int(len(mesh.faces))
        output.parent.mkdir(parents=True, exist_ok=True)
        if profiler is not None:
            profiler.set_stage("output")
            profiler.buffers(vertices=mesh.vertices.nbytes, faces=mesh.faces.nbytes)
        output_started = time.perf_counter()
        mesh.vertices += source_origin
        save_mesh_atomic(mesh, output, config, overwrite=overwrite)
        if profiler is not None:
            profiler.record("output", time.perf_counter() - output_started)
        report.update(
            {
                "status": "completed",
                "tiling_mode": "3d" if use_3d_tiling else "2d",
                "tile_count": len(tile_reports),
                "grid_tile_count": int(grid_tile_count),
                "candidate_tile_count": len(tiles),
                "checkpoint_reused_tiles": sum(tile["checkpoint_reused"] for tile in tile_reports),
                "tiles": tile_reports,
                "tile_cache_directory": str(run_root),
                "elapsed_seconds": time.perf_counter() - started,
                "cpu_peak_rss_bytes": int(
                    resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
                ),
                "gpu_peak_memory_bytes": int(run_gpu_peak_memory_bytes),
                "gpu_peak_memory_scope": "current-run-maximum-of-new-tiles",
                "reconstruction_settings": generation,
                "stitch_tolerance": voxel_size * weld_match_tolerance_voxels,
                "seam_match_tolerance": voxel_size * seam_plane_tolerance_voxels,
            }
        )
        if profiler is not None:
            report["profile"] = profiler.finish(
                tile_peak=report["gpu_peak_memory_bytes"],
                checkpoint_reuse={
                    "tiles": report["checkpoint_reused_tiles"],
                    "stitched_mesh": report["stitched_checkpoint_reused"],
                },
            )
    finally:
        fcntl.flock(descriptor, fcntl.LOCK_UN)
        os.close(descriptor)
    return report
