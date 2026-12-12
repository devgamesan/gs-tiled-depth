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


def _sigmoid(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float32)
    return 1.0 / (1.0 + np.exp(-np.clip(values, -80, 80)))


def _render_opacity_median(meta, final_alpha):
    """Render the first depth reaching half of gsplat's final pixel opacity."""
    from gsplat.cuda._wrapper import rasterize_to_indices_in_range

    means2d = meta["means2d"]
    conics = meta["conics"]
    opacities = meta["opacities"]
    depths = meta["depths"]
    offsets = meta["isect_offsets"][0]
    flatten_ids = meta["flatten_ids"]
    width, height = meta["width"], meta["height"]
    tile_size = meta["tile_size"]
    all_offsets = torch.cat((offsets.reshape(-1), offsets.new_tensor([len(flatten_ids)])))
    max_intersections = int((all_offsets[1:] - all_offsets[:-1]).max().item())
    batches = (max_intersections + tile_size * tile_size - 1) // (tile_size * tile_size)
    transmittance = torch.ones((height, width), dtype=means2d.dtype, device=means2d.device)
    precise_transmittance = torch.ones((height, width), dtype=torch.float64, device=means2d.device)
    median = torch.full((height, width), torch.inf, dtype=means2d.dtype, device=means2d.device)
    final_opacity = final_alpha.reshape(-1).to(torch.float64)
    target_opacity = 0.5 * final_opacity

    for step in range(batches):
        gaussian_ids, pixel_ids, _ = rasterize_to_indices_in_range(
            step,
            step + 1,
            transmittance,
            means2d,
            conics,
            opacities,
            width,
            height,
            tile_size,
            offsets,
            flatten_ids,
        )
        if not len(gaussian_ids):
            continue

        x = pixel_ids.remainder(width).to(means2d.dtype) + 0.5
        y = torch.div(pixel_ids, width, rounding_mode="floor").to(means2d.dtype) + 0.5
        delta = means2d[gaussian_ids] - torch.stack((x, y), dim=-1)
        conic = conics[gaussian_ids]
        sigma = (
            0.5 * (conic[:, 0] * delta[:, 0].square() + conic[:, 2] * delta[:, 1].square())
            + conic[:, 1] * delta[:, 0] * delta[:, 1]
        )
        alpha = torch.clamp(opacities[gaussian_ids] * torch.exp(-sigma), max=0.999)
        alpha = torch.where((sigma >= 0) & (alpha >= 1.0 / 255.0), alpha, 0.0)

        counts = torch.bincount(pixel_ids, minlength=height * width)
        starts = counts.cumsum(0) - counts
        log_transmittance = torch.log1p(-alpha).to(torch.float64)
        prefixes = torch.cat((log_transmittance.new_zeros(1), log_transmittance.cumsum(0)))
        nonempty = counts > 0
        prior_log_transmittance = prefixes[starts[pixel_ids]]
        local_log_transmittance = prefixes[1:] - prior_log_transmittance
        local_before_transmittance = torch.exp(local_log_transmittance - log_transmittance)
        batch_start_transmittance = precise_transmittance.reshape(-1)[pixel_ids]
        before_transmittance = batch_start_transmittance * local_before_transmittance
        after_transmittance = before_transmittance * (1.0 - alpha.to(torch.float64))
        cumulative_opacity = 1.0 - after_transmittance
        crossed = cumulative_opacity >= target_opacity[pixel_ids]
        candidates = torch.where(crossed, depths[gaussian_ids], torch.inf)
        median.reshape(-1).scatter_reduce_(
            0, pixel_ids, candidates, reduce="amin", include_self=True
        )

        segment_log_transmittance = torch.zeros(
            height * width, dtype=torch.float64, device=pixel_ids.device
        )
        segment_log_transmittance[nonempty] = (
            prefixes[starts[nonempty] + counts[nonempty]] - prefixes[starts[nonempty]]
        )
        precise_transmittance.mul_(torch.exp(segment_log_transmittance).reshape(height, width))
        transmittance.copy_(precise_transmittance.to(transmittance.dtype))

    median[~torch.isfinite(median)] = 0
    return median


def _multiview_support_counts(
    depth_maps, alpha_maps, cameras, intrinsic, min_alpha, tolerance, support_views
):
    """Count nearby virtual views that observe the same camera-space surface depth."""
    height, width = depth_maps[0].shape
    focal_x, focal_y = intrinsic[0, 0], intrinsic[1, 1]
    center_x, center_y = intrinsic[0, 2], intrinsic[1, 2]
    camera_centers = np.asarray([camera_to_world[:3, 3] for camera_to_world, _ in cameras])
    support_counts = []
    for source_index, (camera_to_world, _) in enumerate(cameras):
        depth = depth_maps[source_index]
        valid = np.isfinite(depth) & (depth > 0) & (alpha_maps[source_index] >= min_alpha)
        source_y, source_x = np.nonzero(valid)
        support_count = np.zeros((height, width), dtype=np.uint16)
        if len(source_x):
            z = depth[source_y, source_x]
            points_camera = np.column_stack(
                (
                    (source_x + 0.5 - center_x) * z / focal_x,
                    (source_y + 0.5 - center_y) * z / focal_y,
                    z,
                )
            )
            points_world = points_camera @ camera_to_world[:3, :3].T + camera_to_world[:3, 3]
            source_direction = camera_centers[source_index] - np.mean(camera_centers, axis=0)
            source_direction /= max(np.linalg.norm(source_direction), 1e-8)
            candidate_indices = []
            for target_index, (_, world_to_camera) in enumerate(cameras):
                if target_index == source_index:
                    continue
                direction = camera_centers[target_index] - np.mean(camera_centers, axis=0)
                direction /= max(np.linalg.norm(direction), 1e-8)
                angle = math.degrees(
                    math.acos(float(np.clip(np.dot(source_direction, direction), -1, 1)))
                )
                if angle >= 15:
                    candidate_indices.append((angle, target_index, world_to_camera))
            candidate_indices.sort(key=lambda item: (item[0], item[1]))
            for _, target_index, world_to_camera in candidate_indices[:support_views]:
                target_points = points_world @ world_to_camera[:3, :3].T + world_to_camera[:3, 3]
                target_z = target_points[:, 2]
                target_x = np.rint(
                    focal_x * target_points[:, 0] / np.maximum(target_z, 1e-8) + center_x - 0.5
                ).astype(np.int64)
                target_y = np.rint(
                    focal_y * target_points[:, 1] / np.maximum(target_z, 1e-8) + center_y - 0.5
                ).astype(np.int64)
                in_frame = (
                    (target_z > 0)
                    & (target_x >= 0)
                    & (target_x < width)
                    & (target_y >= 0)
                    & (target_y < height)
                )
                locations = np.flatnonzero(in_frame)
                if not len(locations):
                    continue
                tx, ty = target_x[locations], target_y[locations]
                target_depth = depth_maps[target_index][ty, tx]
                target_valid = (
                    np.isfinite(target_depth)
                    & (target_depth > 0)
                    & (alpha_maps[target_index][ty, tx] >= min_alpha)
                    & (np.abs(target_z[locations] - target_depth) <= tolerance)
                )
                support_count[
                    source_y[locations[target_valid]], source_x[locations[target_valid]]
                ] += 1
        support_counts.append(support_count)
    return support_counts


def _render_depth_view(
    rasterization,
    points,
    quaternions,
    scales,
    opacity,
    colors,
    view_matrix,
    intrinsics,
    width,
    height,
    near,
    far,
    method,
):
    rendered, alpha, meta = rasterization(
        means=points,
        quats=quaternions,
        scales=scales,
        opacities=opacity,
        colors=colors,
        viewmats=view_matrix.unsqueeze(0),
        Ks=intrinsics,
        width=width,
        height=height,
        near_plane=near,
        far_plane=far,
        render_mode="ED",
        packed=True,
    )
    depth = rendered[0, ..., 0]
    if method in {"median", "median_multiview"}:
        depth = _render_opacity_median(meta, alpha)
    return depth, alpha[0, ..., 0]


def _fibonacci_directions(count: int) -> np.ndarray:
    indices = np.arange(count, dtype=np.float64) + 0.5
    z = 1.0 - 2.0 * indices / count
    azimuth = math.pi * (3.0 - math.sqrt(5.0)) * indices
    radius = np.sqrt(1.0 - z * z)
    return np.column_stack((radius * np.cos(azimuth), radius * np.sin(azimuth), z))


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


def _tile_grid(minimum, maximum, tile_size, voxel_size, anchor_center, anchor_size):
    horizontal_minimum = np.asarray((minimum[0], minimum[1]))
    horizontal_maximum = np.asarray((maximum[0], maximum[1]))
    if anchor_center is None:
        origin = np.floor(horizontal_minimum / tile_size) * tile_size
    else:
        origin = (
            np.round((anchor_center[:2] - np.asarray((0.0, anchor_size[1] / 2.0))) / voxel_size)
            * voxel_size
        )
    low = np.floor((horizontal_minimum - origin) / tile_size).astype(int)
    high = np.floor((horizontal_maximum - origin) / tile_size).astype(int)
    tiles = {}
    for first in range(low[0], high[0] + 1):
        for second in range(low[1], high[1] + 1):
            key = (first, second)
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
):
    origin = np.asarray((*horizontal_origin, vertical_origin), dtype=np.float64)
    sizes = np.asarray((tile_size, tile_size, vertical_tile_size), dtype=np.float64)
    low = np.floor((minimum - origin) / sizes).astype(int)
    high = np.floor((maximum - origin) / sizes).astype(int)
    tiles = {}
    for first in range(low[0], high[0] + 1):
        for second in range(low[1], high[1] + 1):
            for third in range(low[2], high[2] + 1):
                key = (first, second, third)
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


def _gaussian_support_half_extents(data, indices, normalization_scale, up_axis):
    """Return opacity-aware normalized-space support bounds for selected Gaussians."""
    count = data.count if indices is None else len(indices)
    half_extents = np.empty((count, 3), dtype=np.float32)
    eligible = np.empty(count, dtype=bool)
    for chunk_start in range(0, count, 1_000_000):
        chunk_stop = min(chunk_start + 1_000_000, count)
        source_indices = (
            slice(chunk_start, chunk_stop) if indices is None else indices[chunk_start:chunk_stop]
        )
        scales = np.column_stack(
            [data.columns[f"scale_{axis}"][source_indices] for axis in range(3)]
        ).astype(np.float64)
        scales = np.exp(scales) * normalization_scale
        quaternions = _transformed_quaternions(data, source_indices, up_axis).astype(np.float64)
        opacity = _sigmoid(data.columns["opacity"][source_indices]).astype(np.float64)
        extents, visible = _covariance_support_half_extents(scales, quaternions, opacity)
        half_extents[chunk_start:chunk_stop] = extents
        eligible[chunk_start:chunk_stop] = visible
    return half_extents, eligible


def _tile_gaussian_buckets_3d(
    positions,
    origin,
    sizes,
    overlap,
    source_indices=None,
    support_half_extents=None,
    eligible=None,
):
    """Assign each Gaussian support to every intersecting 3D tile."""
    core_keys = np.floor((positions - origin) / sizes).astype(np.int32)
    order = np.lexsort((core_keys[:, 2], core_keys[:, 1], core_keys[:, 0]))
    sorted_keys = core_keys[order]
    group_starts = np.flatnonzero(np.r_[True, np.any(sorted_keys[1:] != sorted_keys[:-1], axis=1)])
    group_stops = np.r_[group_starts[1:], len(order)]

    buckets: dict[tuple[int, int, int], list[np.ndarray]] = {}
    core_counts = {}
    for start, stop in zip(group_starts, group_stops, strict=True):
        key = sorted_keys[start]
        core_tile = tuple(map(int, key))
        core_counts[core_tile] = int(stop - start)
        indices = order[start:stop]
        points = positions[indices]
        extents = (
            np.zeros_like(points) if support_half_extents is None else support_half_extents[indices]
        )
        visible = np.ones(len(indices), dtype=bool) if eligible is None else eligible[indices]
        if not np.any(visible):
            continue
        maximum_extent = extents[visible].max(axis=0)
        reach = np.ceil((maximum_extent + overlap) / sizes).astype(np.int64)
        ranges = [range(-limit, limit + 1) for limit in reach]
        for x_offset in ranges[0]:
            for y_offset in ranges[1]:
                for z_offset in ranges[2]:
                    tile = (
                        core_tile[0] + x_offset,
                        core_tile[1] + y_offset,
                        core_tile[2] + z_offset,
                    )
                    lower = origin + np.asarray(tile) * sizes - overlap
                    upper = origin + (np.asarray(tile) + 1) * sizes + overlap
                    selected = visible & np.all(
                        (points + extents >= lower) & (points - extents < upper), axis=1
                    )
                    if np.any(selected):
                        buckets.setdefault(tile, []).append(indices[selected])
    candidate_indices = {tile: np.sort(np.concatenate(chunks)) for tile, chunks in buckets.items()}
    if source_indices is not None:
        candidate_indices = {
            tile: source_indices[indices] for tile, indices in candidate_indices.items()
        }
    return core_counts, candidate_indices


def _tile_gaussian_buckets_2d(
    x,
    y,
    origin,
    tile_size,
    overlap,
    source_indices=None,
    support_half_extents=None,
    eligible=None,
):
    """Assign each Gaussian support to every intersecting 2D tile."""
    positions = np.column_stack((x, y))
    sizes = np.asarray((tile_size, tile_size), dtype=np.float64)
    core_keys = np.floor((positions - origin) / sizes).astype(np.int32)
    order = np.lexsort((core_keys[:, 1], core_keys[:, 0]))
    sorted_keys = core_keys[order]
    group_starts = np.flatnonzero(np.r_[True, np.any(sorted_keys[1:] != sorted_keys[:-1], axis=1)])
    group_stops = np.r_[group_starts[1:], len(order)]

    buckets: dict[tuple[int, int], list[np.ndarray]] = {}
    core_counts = {}
    for start, stop in zip(group_starts, group_stops, strict=True):
        core_tile = tuple(map(int, sorted_keys[start]))
        core_counts[core_tile] = int(stop - start)
        indices = order[start:stop]
        points = positions[indices]
        extents = (
            np.zeros_like(points)
            if support_half_extents is None
            else support_half_extents[indices, :2]
        )
        visible = np.ones(len(indices), dtype=bool) if eligible is None else eligible[indices]
        if not np.any(visible):
            continue
        maximum_extent = extents[visible].max(axis=0)
        reach = np.ceil((maximum_extent + overlap) / sizes).astype(np.int64)
        ranges = [range(-limit, limit + 1) for limit in reach]
        for x_offset in ranges[0]:
            for y_offset in ranges[1]:
                tile = (core_tile[0] + x_offset, core_tile[1] + y_offset)
                lower = origin + np.asarray(tile) * sizes - overlap
                upper = origin + (np.asarray(tile) + 1) * sizes + overlap
                selected = visible & np.all(
                    (points + extents >= lower) & (points - extents < upper), axis=1
                )
                if np.any(selected):
                    buckets.setdefault(tile, []).append(indices[selected])
    candidate_indices = {tile: np.sort(np.concatenate(chunks)) for tile, chunks in buckets.items()}
    if source_indices is not None:
        candidate_indices = {
            tile: source_indices[indices] for tile, indices in candidate_indices.items()
        }
    return core_counts, candidate_indices


def _filter_floater_gaussians(data, settings, voxel_size):
    floater = settings["floater_removal"]
    input_minimum = data.minimum.copy()
    input_maximum = data.maximum.copy()
    if not floater["enabled"]:
        return None, input_minimum, input_maximum, 0, 0, 0

    low_opacity_enabled = floater.get("low_opacity_enabled", True)
    isolated_scale_enabled = floater.get("isolated_scale_enabled", True)
    if not low_opacity_enabled and not isolated_scale_enabled:
        if not np.any(input_maximum > input_minimum):
            raise ValueError("floater removal left Gaussians with no spatial extent")
        return None, input_minimum, input_maximum, 0, 0, 0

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
            opacity = _sigmoid(data.columns["opacity"][start:stop])
            low_opacity_chunks.append(np.flatnonzero(opacity <= floater["opacity_max"]) + start)
        if isolated_scale_enabled:
            largest_log_scale = np.maximum(
                np.maximum(
                    data.columns["scale_0"][start:stop], data.columns["scale_1"][start:stop]
                ),
                data.columns["scale_2"][start:stop],
            )
            large_scale_chunks.append(
                np.flatnonzero(largest_log_scale >= scale_threshold_log) + start
            )
    low_opacity_indices = (
        np.concatenate(low_opacity_chunks) if low_opacity_chunks else np.empty(0, dtype=np.int64)
    )
    large_scale_indices = (
        np.concatenate(large_scale_chunks) if large_scale_chunks else np.empty(0, dtype=np.int64)
    )
    if not len(low_opacity_indices) and not len(large_scale_indices):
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
    if len(low_opacity_indices):
        tree = cKDTree(positions)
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
        support_positions = positions[~large_scale_mask]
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
    source /= np.maximum(np.linalg.norm(source, axis=1, keepdims=True), 1e-8)
    if up_axis == "Z":
        return source.astype(np.float32, copy=False)
    w, x, y, z = source.T
    scale = math.sqrt(0.5)
    transformed = np.column_stack(
        (scale * (w - x), scale * (w + x), scale * (y - z), scale * (y + z))
    )
    transformed /= np.maximum(np.linalg.norm(transformed, axis=1, keepdims=True), 1e-8)
    return transformed.astype(np.float32, copy=False)


def _covariance_support_half_extents(scales, quaternions, opacity):
    alpha_threshold = 1.0 / 255.0
    w, x, y, z = quaternions.T
    rotation = np.empty((len(quaternions), 3, 3), dtype=np.float64)
    rotation[:, 0, 0] = 1.0 - 2.0 * (y * y + z * z)
    rotation[:, 0, 1] = 2.0 * (x * y - z * w)
    rotation[:, 0, 2] = 2.0 * (x * z + y * w)
    rotation[:, 1, 0] = 2.0 * (x * y + z * w)
    rotation[:, 1, 1] = 1.0 - 2.0 * (x * x + z * z)
    rotation[:, 1, 2] = 2.0 * (y * z - x * w)
    rotation[:, 2, 0] = 2.0 * (x * z - y * w)
    rotation[:, 2, 1] = 2.0 * (y * z + x * w)
    rotation[:, 2, 2] = 1.0 - 2.0 * (x * x + y * y)
    covariance_diagonal = np.sum(rotation**2 * scales[:, None, :] ** 2, axis=2)
    visible = opacity >= alpha_threshold
    sigma_extent = np.zeros(len(opacity), dtype=np.float64)
    sigma_extent[visible] = np.minimum(
        3.33,
        np.sqrt(2.0 * np.log(opacity[visible] / alpha_threshold)),
    )
    return np.sqrt(np.maximum(covariance_diagonal, 0.0)) * sigma_extent[:, None], visible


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
    device,
    up_axis,
    profiler=None,
    tsdf_settings=None,
    shared_volume=None,
    shared_core_lower=None,
    shared_core_upper=None,
    shared_dimensions=2,
    depth_method="expected",
    artifact_dir=None,
    tile_key=(),
    support_views=8,
    min_supporting_views=1,
    depth_tolerance_voxels=2.0,
    tile_lower=None,
    tile_upper=None,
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
    scales_log = np.column_stack(
        [data.columns[f"scale_{axis}"][indices] for axis in range(3)]
    ).astype(np.float64)
    scales = (np.exp(scales_log) * normalization_scale).astype(np.float32)
    del scales_log
    quaternions = _transformed_quaternions(data, indices, up_axis)
    opacity_logits = np.asarray(data.columns["opacity"][indices], dtype=np.float64)
    opacity = _sigmoid(opacity_logits).astype(np.float32)
    del opacity_logits
    bounds_minimum = points.min(axis=0)
    bounds_maximum = points.max(axis=0)
    if tile_lower is not None:
        dimensions = len(tile_lower)
        bounds_minimum[:dimensions] = np.minimum(bounds_minimum[:dimensions], tile_lower)
        bounds_maximum[:dimensions] = np.maximum(bounds_maximum[:dimensions], tile_upper)
    target = (bounds_minimum + bounds_maximum) / 2.0
    scene_radius = max(float(np.linalg.norm(bounds_maximum - bounds_minimum)) / 2.0, 1e-5)
    camera_distance = scene_radius * camera_margin / math.sin(math.radians(fov_degrees) / 2.0)
    near = max(camera_distance - scene_radius * clip_radius_factor, 1e-5)
    far = camera_distance + scene_radius * clip_radius_factor
    width, height = map(int, resolution)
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
    multiview_depth_maps = None
    multiview_alpha_maps = None
    multiview_masks = None
    multiview_support_counts = None
    if depth_method == "median_multiview":
        multiview_depth_maps = []
        multiview_alpha_maps = []
        for _, world_to_camera in cameras:
            if profiler is not None:
                profiler.set_stage("rasterization_host_call")
            render_started = time.perf_counter()
            if profiler is not None:
                cuda_start = torch.cuda.Event(enable_timing=True)
                cuda_end = torch.cuda.Event(enable_timing=True)
                cuda_start.record()
            camera_tensor = torch.as_tensor(
                world_to_camera, dtype=torch.float32, device=target_device
            )
            depth_image, alpha_image = _render_depth_view(
                rasterization,
                points_gpu,
                quaternions_gpu,
                scales_gpu,
                opacity_gpu,
                colors_gpu,
                camera_tensor,
                intrinsics_gpu,
                width,
                height,
                near,
                far,
                depth_method,
            )
            if profiler is not None:
                cuda_end.record()
                raster_cuda_events.append((cuda_start, cuda_end))
            render_call_seconds = time.perf_counter() - render_started
            rasterization_host_seconds += render_call_seconds
            if not first_rasterization_host_seconds:
                first_rasterization_host_seconds = render_call_seconds
            valid = (
                torch.isfinite(depth_image)
                & (depth_image >= near)
                & (depth_image <= far)
                & (alpha_image >= alpha_threshold)
            )
            multiview_depth_maps.append(torch.where(valid, depth_image, 0).cpu().numpy())
            multiview_alpha_maps.append(alpha_image.cpu().numpy())
        multiview_support_counts = _multiview_support_counts(
            multiview_depth_maps,
            multiview_alpha_maps,
            cameras,
            intrinsic_matrix,
            alpha_threshold,
            voxel_size * depth_tolerance_voxels,
            support_views,
        )
        multiview_masks = [counts >= min_supporting_views for counts in multiview_support_counts]
    for view_index, (_, world_to_camera) in enumerate(cameras):
        if profiler is not None:
            profiler.set_stage("rasterization_host_call")
        render_started = time.perf_counter()
        if profiler is not None and multiview_depth_maps is None:
            cuda_start = torch.cuda.Event(enable_timing=True)
            cuda_end = torch.cuda.Event(enable_timing=True)
            cuda_start.record()
        camera_tensor = torch.as_tensor(world_to_camera, dtype=torch.float32, device=target_device)
        if multiview_depth_maps is None:
            depth, alpha_image = _render_depth_view(
                rasterization,
                points_gpu,
                quaternions_gpu,
                scales_gpu,
                opacity_gpu,
                colors_gpu,
                camera_tensor,
                intrinsics_gpu,
                width,
                height,
                near,
                far,
                depth_method,
            )
        else:
            depth = torch.as_tensor(multiview_depth_maps[view_index], device=target_device)
            alpha_image = torch.as_tensor(multiview_alpha_maps[view_index], device=target_device)
        if profiler is not None and multiview_depth_maps is None:
            cuda_end.record()
            raster_cuda_events.append((cuda_start, cuda_end))
        render_call_seconds = time.perf_counter() - render_started
        if multiview_depth_maps is None:
            rasterization_host_seconds += render_call_seconds
        if view_index == 0 and multiview_depth_maps is None:
            first_rasterization_host_seconds = render_call_seconds
        if profiler is not None:
            profiler.set_stage("depth_masking")
        valid = (
            torch.isfinite(depth)
            & (depth >= near)
            & (depth <= far)
            & (alpha_image >= alpha_threshold)
        )
        if multiview_masks is not None:
            valid &= torch.as_tensor(multiview_masks[view_index], device=target_device)
        if profiler is not None:
            profiler.set_stage("device_to_host_transfer_and_wait")
        transfer_started = time.perf_counter()
        masked_depth = torch.where(valid, depth, 0.0).to(torch.float32)
        if artifact_dir is not None:
            tile_name = "_".join(str(value) for value in tile_key)
            tile_artifact_dir = Path(artifact_dir) / f"tile_{tile_name}"
            tile_artifact_dir.mkdir(parents=True, exist_ok=True)
            artifact_path = tile_artifact_dir / f"view_{view_index:03d}.npz"
            np.savez_compressed(
                artifact_path,
                depth=masked_depth.cpu().numpy(),
                alpha=alpha_image.cpu().numpy(),
                support_count=(
                    multiview_support_counts[view_index]
                    if multiview_support_counts is not None
                    else valid.cpu().numpy().astype(np.uint8)
                ),
                supported=(
                    multiview_masks[view_index]
                    if multiview_masks is not None
                    else valid.cpu().numpy()
                ),
            )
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
        del camera_tensor, depth, alpha_image, valid, masked_depth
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
    overwrite: bool = False,
    profile: bool = False,
) -> dict:
    """Recreate the historical clipped-and-welded direct-depth mesh from PLY."""
    output = Path(output_path).resolve()
    context = RunProfiler(output) if profile else nullcontext()
    with context as profiler:
        report = _reconstruct_stitched(
            input_path, output, config, device_name, work_dir, report_path, overwrite, profiler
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
    overwrite: bool,
    profiler: RunProfiler | None,
) -> dict:
    source = Path(input_path).resolve()
    if source == output:
        raise ValueError("input and output paths must differ")
    if output.suffix.lower() not in MESH_EXTENSIONS:
        raise ValueError(f"unsupported output format: {output.suffix}")
    up_axis = config["scene"]["up_axis"]
    if output.exists() and not overwrite:
        raise FileExistsError(f"output exists (pass --overwrite): {output}")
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
    depth_method = depth.get("method", "expected")
    support_views = int(depth.get("support_views", min(8, int(depth["views"]) - 1)))
    min_supporting_views = int(depth.get("min_supporting_views", 1))
    depth_tolerance_voxels = float(depth.get("depth_tolerance_voxels", 2.0))
    tsdf = reconstruction["tsdf"]
    anchor_center = tiling.get("grid_anchor_center")
    anchor_size = tiling.get("grid_anchor_size")
    if report_path is not None and Path(report_path).resolve() in {source, output}:
        raise ValueError("report path must differ from input and output paths")
    if work_dir is not None and output.is_relative_to(Path(work_dir).resolve()):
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
        "virtual_depth_method": depth_method,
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
        tiles = _tile_grid_3d(
            normalized_minimum,
            normalized_maximum,
            normalized_tile_size,
            vertical_tile_size * normalization_scale,
            horizontal_origin,
            normalized_vertical_origin,
        )
        normalized_overlaps = np.asarray(
            (normalized_overlap, normalized_overlap, vertical_overlap * normalization_scale),
            dtype=np.float32,
        )
    else:
        vertical_tile_size = None
        vertical_overlap = float(tiling.get("vertical_overlap", 0.0))
        vertical_grid_origin = float(tiling.get("vertical_grid_origin", 0.0))
        tiles = _tile_grid(
            normalized_minimum,
            normalized_maximum,
            normalized_tile_size,
            normalized_voxel_size,
            normalized_anchor_center,
            normalized_anchor_size,
        )
    generation = {
        "algorithm": 3,
        "tile_assignment": 1,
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
    if depth_method != "expected":
        generation["virtual_depth_method"] = depth_method
        generation["virtual_depth_algorithm"] = 2
    if depth_method == "median_multiview":
        generation["multiview_support"] = {
            "support_views": support_views,
            "min_supporting_views": min_supporting_views,
            "depth_tolerance_voxels": depth_tolerance_voxels,
        }
    artifact_dir = output.with_name(f"{output.stem}_artifacts") if depth.get("save_maps") else None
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
        for chunk_start in range(0, active_count, 1_000_000):
            chunk_stop = min(chunk_start + 1_000_000, active_count)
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
            if use_3d_tiling:
                normalized_positions[chunk_start:chunk_stop] = normalized
            else:
                x[chunk_start:chunk_stop] = normalized[:, 0]
                y[chunk_start:chunk_stop] = normalized[:, 1]
            del positions, rotated, normalized
        if profiler is not None:
            profiler.buffers(
                normalized_coordinates=normalized_positions.nbytes
                if use_3d_tiling
                else x.nbytes + y.nbytes
            )
        support_half_extents, eligible_gaussians = _gaussian_support_half_extents(
            data, active_indices, normalization_scale, up_axis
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
                support_half_extents,
                eligible_gaussians,
            )
            del normalized_positions
        else:
            first_key = next(iter(tiles))
            origin = tiles[first_key][0] - np.asarray(first_key) * normalized_tile_size
            core_counts, candidate_indices = _tile_gaussian_buckets_2d(
                x,
                y,
                origin,
                normalized_tile_size,
                normalized_overlap,
                active_indices,
                support_half_extents,
                eligible_gaussians,
            )
            del x, y
        tile_keys = sorted(tiles.keys() & candidate_indices.keys())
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
            render_lower = np.maximum(lower, normalized_minimum[: len(lower)])
            render_upper = np.minimum(upper, normalized_maximum[: len(upper)])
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
                    rendered_count = int(len(indices))
                    should_render = rendered_count > 0
                    valid_pixels = 0
                    status = "empty-core"
                if not should_render:
                    vertices = np.empty((0, 3), dtype=np.float64)
                    faces = np.empty((0, 3), dtype=np.int64)
                else:
                    log_message(f"[tile {key}] core={core_count:,} rendered={len(indices):,}")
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
                        str(device),
                        up_axis,
                        profiler,
                        tsdf_settings,
                        depth_method=depth_method,
                        artifact_dir=artifact_dir,
                        tile_key=key,
                        support_views=support_views,
                        min_supporting_views=min_supporting_views,
                        depth_tolerance_voxels=depth_tolerance_voxels,
                        tile_lower=render_lower,
                        tile_upper=render_upper,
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
                "grid_tile_count": len(tiles),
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
