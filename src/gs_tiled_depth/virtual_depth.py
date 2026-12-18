"""Virtual camera framing, depth rendering, and depth masking."""

from __future__ import annotations

import math

import numpy as np
import torch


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
        del x, y
        conic = conics[gaussian_ids]
        sigma = (
            0.5 * (conic[:, 0] * delta[:, 0].square() + conic[:, 2] * delta[:, 1].square())
            + conic[:, 1] * delta[:, 0] * delta[:, 1]
        )
        del delta, conic
        alpha = torch.clamp(opacities[gaussian_ids] * torch.exp(-sigma), max=0.999)
        alpha = torch.where((sigma >= 0) & (alpha >= 1.0 / 255.0), alpha, 0.0)

        del sigma
        counts = torch.bincount(pixel_ids, minlength=height * width)
        starts = counts.cumsum(0) - counts
        log_transmittance = torch.log1p(-alpha).to(torch.float64)
        prefixes = torch.cat((log_transmittance.new_zeros(1), log_transmittance.cumsum(0)))
        nonempty = counts > 0
        prior_log_transmittance = prefixes[starts[pixel_ids]]
        local_log_transmittance = prefixes[1:] - prior_log_transmittance
        local_before_transmittance = torch.exp(local_log_transmittance - log_transmittance)
        del local_log_transmittance, prior_log_transmittance, log_transmittance
        batch_start_transmittance = precise_transmittance.reshape(-1)[pixel_ids]
        before_transmittance = batch_start_transmittance * local_before_transmittance
        del batch_start_transmittance, local_before_transmittance
        after_transmittance = before_transmittance * (1.0 - alpha.to(torch.float64))
        del before_transmittance, alpha
        cumulative_opacity = 1.0 - after_transmittance
        crossed = cumulative_opacity >= target_opacity[pixel_ids]
        del cumulative_opacity, after_transmittance
        candidates = torch.where(crossed, depths[gaussian_ids], torch.inf)
        median.reshape(-1).scatter_reduce_(
            0, pixel_ids, candidates, reduce="amin", include_self=True
        )

        del candidates, crossed, pixel_ids, gaussian_ids
        segment_log_transmittance = torch.zeros(
            height * width, dtype=torch.float64, device=prefixes.device
        )
        segment_log_transmittance[nonempty] = (
            prefixes[starts[nonempty] + counts[nonempty]] - prefixes[starts[nonempty]]
        )
        precise_transmittance.mul_(torch.exp(segment_log_transmittance).reshape(height, width))
        transmittance.copy_(precise_transmittance.to(transmittance.dtype))
        del segment_log_transmittance, prefixes, starts, counts, nonempty

    median[~torch.isfinite(median)] = 0
    return median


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
    if method == "median":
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


def _valid_depth(depth, alpha, near, far, alpha_threshold):
    return torch.isfinite(depth) & (depth >= near) & (depth <= far) & (alpha >= alpha_threshold)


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


def _tile_cameras(
    points,
    tile_lower,
    tile_upper,
    views,
    resolution,
    fov_degrees,
    camera_margin,
    clip_radius_factor,
):
    """Share the renderer's framing and clip planes with coverage diagnostics."""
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
    height = int(resolution[1])
    focal = height / (2.0 * math.tan(math.radians(fov_degrees) / 2.0))
    directions = _fibonacci_directions(views)
    cameras = [
        _camera_matrices(target + direction * camera_distance, target) for direction in directions
    ]
    return cameras, focal, near, far
