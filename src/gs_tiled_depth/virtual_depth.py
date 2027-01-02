"""Virtual camera framing, depth rendering, and depth masking."""

from __future__ import annotations

import math
import sys
from collections.abc import Callable, Generator
from contextlib import contextmanager, nullcontext, redirect_stdout
from importlib.util import find_spec

import numpy as np
import torch
import torch.version
from scipy.spatial import cKDTree

from .console import Progress, log

DEFAULT_NBV_SETTINGS: dict[str, int | float] = {
    "orbit_views": 24,
    "max_positions": 12,
    "interior_fov_degrees": 90,  # Match the original samples in serialized checkpoint settings.
    "interior_near_units": 0.05,
    "target_coverage": 0.88,
    "min_gain": 0.008,
    "patience": 3,
    "preview_shortlist_size": 6,
    "preview_resolution": 96,
}
_AXIAL_6_DIRECTIONS = np.vstack((np.eye(3, dtype=np.float64), -np.eye(3, dtype=np.float64)))
_MEDIAN_CHUNK_INTERSECTIONS = 1_000_000
_MULTIBAND_ASPECT_TRIGGER = 1.25
_MULTIBAND_MAX_BANDS = 4
_MULTIBAND_MIN_VIEWS_PER_BAND = 8
_MULTIBAND_OVERLAP_FRACTION = 0.10


@contextmanager
def _gsplat_first_use(device: torch.device, emit: Callable[[str], None] = log) -> Generator[None]:
    if device.type != "cuda" or "gsplat.cuda._backend" in sys.modules:
        yield
        return
    emit("[gsplat] loading CUDA extension (first use may compile it and take several minutes)")
    output = sys.stdout
    progress = Progress("[gsplat]", emit=lambda message: log(message, stream=output))
    # gsplat 1.5.3 writes its own setup status using the default Rich console.
    with progress.waiting("waiting for CUDA extension"), redirect_stdout(sys.stderr):
        yield


def _render_opacity_median(meta, final_alpha, *, quartiles=None):
    """Render the first depth reaching half of gsplat's final pixel opacity.

    For diagnostics, pass a dict to also receive d25 and d75 from the same
    compositing pass. A zero depth denotes an unknown crossing.
    """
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
    targets = [(0.5 * final_opacity, median.reshape(-1))]
    if quartiles is not None:
        for key, fraction in (("d25", 0.25), ("d75", 0.75)):
            quartiles[key] = torch.full_like(median, torch.inf)
            target = torch.where(final_opacity > 0, fraction * final_opacity, torch.inf)
            targets.append((target, quartiles[key].reshape(-1)))
    flat_precise = precise_transmittance.reshape(-1)

    for step in range(batches):
        all_gaussian_ids, all_pixel_ids, _ = rasterize_to_indices_in_range(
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
        total = int(len(all_gaussian_ids))
        if not total:
            continue

        # Process pixel-aligned chunks to bound peak temporary VRAM on close interior views.
        start = 0
        while start < total:
            end = min(start + _MEDIAN_CHUNK_INTERSECTIONS, total)
            if end < total:
                boundary_pixel = all_pixel_ids[end - 1]
                while end < total:
                    window_end = min(end + 1024, total)
                    diff = torch.nonzero(
                        all_pixel_ids[end:window_end] != boundary_pixel, as_tuple=False
                    )
                    if diff.numel():
                        end += int(diff[0].item())
                        break
                    end = window_end
            gaussian_ids = all_gaussian_ids[start:end]
            pixel_ids = all_pixel_ids[start:end]
            start = end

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
            keep = (sigma >= 0) & (alpha >= 1.0 / 255.0)
            del sigma
            if not bool(keep.any().item()):
                del keep, alpha, pixel_ids, gaussian_ids
                continue
            gaussian_ids = gaussian_ids[keep]
            pixel_ids = pixel_ids[keep]
            alpha = alpha[keep]
            del keep

            counts = torch.bincount(pixel_ids, minlength=height * width)
            starts = counts.cumsum(0) - counts
            log_transmittance = torch.log1p(-alpha.to(torch.float64))
            prefixes = torch.cat((log_transmittance.new_zeros(1), log_transmittance.cumsum(0)))
            nonempty = counts > 0
            local_before_log = prefixes[1:] - prefixes[starts[pixel_ids]] - log_transmittance
            del log_transmittance
            before_transmittance = flat_precise[pixel_ids] * local_before_log.exp_()
            del local_before_log
            after_transmittance = before_transmittance * (1.0 - alpha.to(torch.float64))
            del before_transmittance, alpha
            accumulated = 1.0 - after_transmittance
            del after_transmittance
            for target_opacity, flat_depth in targets:
                crossed = accumulated >= target_opacity[pixel_ids]
                candidates = torch.where(crossed, depths[gaussian_ids], torch.inf)
                flat_depth.scatter_reduce_(
                    0, pixel_ids, candidates, reduce="amin", include_self=True
                )
                del candidates, crossed
            del accumulated, pixel_ids, gaussian_ids
            touched = torch.nonzero(nonempty, as_tuple=False).squeeze(-1)
            del nonempty
            if touched.numel():
                seg_log = prefixes[starts[touched] + counts[touched]] - prefixes[starts[touched]]
                flat_precise[touched] = flat_precise[touched] * seg_log.exp_()
                del seg_log
            del touched, prefixes, starts, counts

        del all_gaussian_ids, all_pixel_ids
        transmittance.copy_(precise_transmittance.to(transmittance.dtype))

    for _, flat_depth in targets:
        flat_depth[~torch.isfinite(flat_depth)] = 0
    return median


def _resolve_median_backend(requested: str, device: torch.device) -> str:
    if requested == "warp":
        if device.type != "cuda" or torch.version.hip is not None:
            log("[depth] Warp requires NVIDIA CUDA. Using the PyTorch median backend.")
        elif torch.cuda.get_device_capability(device) < (8, 6):
            log("[depth] Warp median requires CUDA compute capability 8.6 or newer. Using PyTorch.")
        elif find_spec("warp") is None:
            log("[depth] Warp is not installed. Using the PyTorch median backend.")
        else:
            return "warp"
    return "torch"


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
    *,
    diagnostics=None,
    median_backend="torch",
    profile_stage=None,
):
    stage = profile_stage if profile_stage is not None else nullcontext
    with stage("gsplat_output"), _gsplat_first_use(view_matrix.device):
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
        if diagnostics is not None:
            diagnostics["expected"] = depth
        with stage("opacity_median"):
            if median_backend == "warp" and diagnostics is None and alpha.is_cuda:
                from ._opacity_median_warp import render_opacity_median_warp

                depth = render_opacity_median_warp(meta, alpha)
            else:
                depth = _render_opacity_median(meta, alpha, quartiles=diagnostics)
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


def _mask_depth_to_tile_core(
    depth, intrinsic, world_to_camera, lower, upper, dimensions, upper_inclusive=None
):
    rows, columns = np.nonzero(depth)
    if not len(rows):
        return depth
    values = depth[rows, columns]
    camera_points = np.column_stack(
        (
            (columns + 0.5 - intrinsic[0, 2]) * values / intrinsic[0, 0],
            (rows + 0.5 - intrinsic[1, 2]) * values / intrinsic[1, 1],
            values,
            np.ones(len(values)),
        )
    )
    world_points = camera_points @ np.linalg.inv(world_to_camera).T
    keep = np.ones(len(rows), dtype=bool)
    for axis in range(dimensions):
        if upper_inclusive is not None and bool(upper_inclusive[axis]):
            keep &= (world_points[:, axis] >= lower[axis]) & (world_points[:, axis] <= upper[axis])
        else:
            keep &= (world_points[:, axis] >= lower[axis]) & (world_points[:, axis] < upper[axis])
    masked = np.zeros_like(depth)
    masked[rows[keep], columns[keep]] = values[keep]
    return masked


def _tile_core_bounds(
    points: np.ndarray,
    tile_lower,
    tile_upper,
) -> tuple[np.ndarray, np.ndarray]:
    """Return the 3D bounding box of the tile core for exterior camera framing."""
    pts = np.asarray(points, dtype=np.float64)
    if tile_lower is None or tile_upper is None:
        return pts.min(axis=0), pts.max(axis=0)
    if len(tile_lower) == 3:
        return np.asarray(tile_lower, dtype=np.float64), np.asarray(tile_upper, dtype=np.float64)
    lo2 = np.asarray(tile_lower, dtype=np.float64)
    hi2 = np.asarray(tile_upper, dtype=np.float64)
    in_core = (
        (pts[:, 0] >= lo2[0]) & (pts[:, 0] < hi2[0]) & (pts[:, 1] >= lo2[1]) & (pts[:, 1] < hi2[1])
    )
    z_pts = pts[in_core, 2] if np.any(in_core) else pts[:, 2]
    core_min = np.array((lo2[0], lo2[1], float(z_pts.min())), dtype=np.float64)
    core_max = np.array((hi2[0], hi2[1], float(z_pts.max())), dtype=np.float64)
    return core_min, core_max


def _band_directions(count: int, band_index: int) -> np.ndarray:
    """Return Fibonacci directions with a per-band azimuth stagger for multi-band tiles."""
    directions = _fibonacci_directions(count)
    if band_index > 0:
        angle = band_index * math.pi / count
        cos_a = math.cos(angle)
        sin_a = math.sin(angle)
        x = directions[:, 0].copy()
        y = directions[:, 1].copy()
        directions[:, 0] = cos_a * x - sin_a * y
        directions[:, 1] = sin_a * x + cos_a * y
    return directions


def _vertical_framing_bands(
    core_min: np.ndarray,
    core_max: np.ndarray,
    tile_dimensions: int | None,
    views: int,
) -> list[tuple[np.ndarray, np.ndarray, int]]:
    """Split tall 2D tile cores into overlapping vertical framing bands."""
    if tile_dimensions == 2 and views >= _MULTIBAND_MIN_VIEWS_PER_BAND:
        xy_span = float(max(core_max[0] - core_min[0], core_max[1] - core_min[1]))
        z_span = float(core_max[2] - core_min[2])
        if xy_span > 1e-5 and z_span > xy_span * _MULTIBAND_ASPECT_TRIGGER:
            n_bands = min(
                _MULTIBAND_MAX_BANDS,
                int(math.ceil(z_span / (xy_span * _MULTIBAND_ASPECT_TRIGGER))),
            )
            if n_bands > 1:
                total_views = max(views, n_bands * _MULTIBAND_MIN_VIEWS_PER_BAND)
                base_views, remainder = divmod(total_views, n_bands)
                edges = np.linspace(float(core_min[2]), float(core_max[2]), n_bands + 1)
                overlap = _MULTIBAND_OVERLAP_FRACTION * z_span / n_bands
                bands: list[tuple[np.ndarray, np.ndarray, int]] = []
                for band_index in range(n_bands):
                    band_views = base_views + (1 if band_index < remainder else 0)
                    z_lo = max(float(core_min[2]), float(edges[band_index]) - overlap)
                    z_hi = min(float(core_max[2]), float(edges[band_index + 1]) + overlap)
                    band_min = np.array((core_min[0], core_min[1], z_lo), dtype=np.float64)
                    band_max = np.array((core_max[0], core_max[1], z_hi), dtype=np.float64)
                    bands.append((band_min, band_max, band_views))
                return bands
    return [(core_min, core_max, views)]


def _tile_cameras_with_clips(
    points,
    tile_lower,
    tile_upper,
    views,
    resolution,
    fov_degrees,
    camera_margin,
    clip_radius_factor,
):
    """Fit per-direction exterior cameras to projected tile-core band(s) with occluder-safe clips."""
    pts = np.asarray(points, dtype=np.float64)
    core_min, core_max = _tile_core_bounds(pts, tile_lower, tile_upper)
    tile_dims = len(tile_lower) if tile_lower is not None and tile_upper is not None else None
    bands = _vertical_framing_bands(core_min, core_max, tile_dims, int(views))
    width, height = int(resolution[0]), int(resolution[1])
    tan_half_y = math.tan(math.radians(fov_degrees) / 2.0)
    tan_half_x = tan_half_y * (width / height)
    focal = height / (2.0 * tan_half_y)

    cameras = []
    view_clips: list[tuple[float, float]] = []
    for band_index, (band_min, band_max, band_views) in enumerate(bands):
        target = (band_min + band_max) / 2.0
        corners = (
            np.array(
                [
                    (x, y, z)
                    for x in (band_min[0], band_max[0])
                    for y in (band_min[1], band_max[1])
                    for z in (band_min[2], band_max[2])
                ],
                dtype=np.float64,
            )
            - target
        )
        band_radius = max(float(np.linalg.norm(band_max - band_min)) / 2.0, 1e-5)
        pad = band_radius * max(float(clip_radius_factor) - 1.0, 0.0)
        directions = _band_directions(band_views, band_index)
        for direction in directions:
            c2w, _ = _camera_matrices(target + direction, target)
            right = c2w[:3, 0]
            down = c2w[:3, 1]
            forward = c2w[:3, 2]
            rx = corners @ right
            ry = corners @ down
            rz = corners @ forward
            dist_x = float(np.max(np.abs(rx) * camera_margin / tan_half_x - rz))
            dist_y = float(np.max(np.abs(ry) * camera_margin / tan_half_y - rz))
            min_front = max(float(-rz.min()) + 1e-5, 1e-5)
            camera_distance = max(dist_x, dist_y, min_front)
            position = target + direction * camera_distance
            cameras.append(_camera_matrices(position, target))

            core_z = camera_distance + rz
            v_near = max(float(core_z.min()) - pad, 1e-5)
            v_far = float(core_z.max()) + pad
            if len(pts) > 0:
                rel = pts - position
                z_all = rel @ forward
                in_front = z_all > 1e-5
                if np.any(in_front):
                    rel_f = rel[in_front]
                    zf = z_all[in_front]
                    xf = rel_f @ right
                    yf = rel_f @ down
                    in_frustum = (np.abs(xf) <= zf * tan_half_x) & (np.abs(yf) <= zf * tan_half_y)
                    if np.any(in_frustum):
                        zv = zf[in_frustum]
                        v_near = max(min(v_near, float(zv.min()) * 0.99), 1e-5)
                        v_far = max(v_far, float(zv.max()) * 1.01)
            v_far = max(v_far, v_near + 1e-4)
            view_clips.append((v_near, v_far))

    near = min(clip[0] for clip in view_clips)
    far = max(clip[1] for clip in view_clips)
    return cameras, focal, near, far, view_clips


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
    cameras, focal, near, far, _ = _tile_cameras_with_clips(
        points,
        tile_lower,
        tile_upper,
        views,
        resolution,
        fov_degrees,
        camera_margin,
        clip_radius_factor,
    )
    return cameras, focal, near, far


def _focal_for_fov(height: int, fov_degrees: float) -> float:
    return height / (2.0 * math.tan(math.radians(fov_degrees) / 2.0))


def _tile_interior_box(
    points: np.ndarray,
    tile_lower,
    tile_upper,
    scale: float,
    *,
    meters_per_unit: float = 1.0,
):
    """Return a 3D bounding box for sampling interior cameras on 2D or 3D tiles."""
    if tile_lower is None:
        return points.min(axis=0).astype(np.float64), points.max(axis=0).astype(np.float64)
    if len(tile_lower) == 2:
        meter_scale = scale / meters_per_unit
        bottom, top = np.percentile(points[:, 2], [2, 98])
        lo = np.r_[tile_lower, bottom].astype(np.float64)
        hi = np.r_[tile_upper, max(float(top), float(bottom) + 3.0 * meter_scale)].astype(
            np.float64
        )
        return lo, hi
    return np.asarray(tile_lower, dtype=np.float64), np.asarray(tile_upper, dtype=np.float64)


def _build_occupancy_grid(
    points: np.ndarray,
    opacity: np.ndarray,
    lo: np.ndarray,
    hi: np.ndarray,
    cell_size: float,
    max_dim: int = 128,
):
    """Build a coarse binary occupancy grid over observed Gaussians inside [lo, hi]."""
    mask = opacity >= 0.25
    occ_pts = points[mask] if int(mask.sum()) >= 500 else points
    span = np.maximum(hi - lo, 1e-5)
    dims = np.maximum(np.ceil(span / cell_size).astype(np.int64), 1)
    if int(dims.max()) > max_dim:
        cell_size = float(np.max(span)) / max_dim
        dims = np.maximum(np.ceil(span / cell_size).astype(np.int64), 1)
    indices = np.floor((occ_pts - lo) / cell_size).astype(np.int64)
    valid = np.all((indices >= 0) & (indices < dims), axis=1)
    indices = indices[valid]
    grid = np.zeros(tuple(int(d) for d in dims), dtype=bool)
    if len(indices):
        grid[indices[:, 0], indices[:, 1], indices[:, 2]] = True
    return grid, cell_size, dims, occ_pts


def _enclosure_scores(
    candidates: np.ndarray,
    grid: np.ndarray,
    lo: np.ndarray,
    cell_size: float,
    dims: np.ndarray,
    directions: np.ndarray = _AXIAL_6_DIRECTIONS,
    max_steps: int = 64,
) -> np.ndarray:
    """Ray-march candidates through the occupancy grid to detect enclosed free space."""
    count = len(candidates)
    n_dirs = len(directions)
    hits = np.zeros((count, n_dirs), dtype=bool)
    step_size = cell_size * 0.9
    max_dist = float(np.linalg.norm(dims * cell_size))
    n_steps = min(max_steps, max(1, int(math.ceil(max_dist / step_size))))
    origins = (candidates - lo) / cell_size
    dir_grid = directions * (step_size / cell_size)
    chunk_size = 256
    for start in range(0, count, chunk_size):
        stop = min(start + chunk_size, count)
        org = origins[start:stop]
        c_hits = np.zeros((stop - start, n_dirs), dtype=bool)
        for step in range(1, n_steps + 1):
            active = ~c_hits
            if not active.any():
                break
            pos = org[:, None, :] + dir_grid[None, :, :] * step
            ijk = np.floor(pos).astype(np.int64)
            in_bounds = np.all((ijk >= 0) & (ijk < dims), axis=2)
            mask = in_bounds & active
            if not mask.any():
                if not in_bounds.any():
                    break
                continue
            ci, di = np.nonzero(mask)
            occupied = grid[ijk[ci, di, 0], ijk[ci, di, 1], ijk[ci, di, 2]]
            c_hits[ci[occupied], di[occupied]] = True
        hits[start:stop] = c_hits
    return hits


def _build_nbv_probes(
    points: np.ndarray,
    opacity: np.ndarray,
    tile_lower,
    tile_upper,
    voxel_size: float,
    max_probes: int = 200_000,
    seed: int = 156,
) -> np.ndarray:
    """Select one highest-opacity Gaussian center per voxel cell inside the tile core."""
    mask = opacity >= 0.5
    if tile_lower is not None:
        for axis in range(len(tile_lower)):
            mask &= (points[:, axis] >= tile_lower[axis]) & (points[:, axis] < tile_upper[axis])
    pts = points[mask]
    ops = opacity[mask]
    if len(pts) == 0:
        return np.empty((0, 3), dtype=np.float32)
    cells = np.floor(pts / voxel_size).astype(np.int64)
    order = np.argsort(-ops)
    _, unique = np.unique(cells[order], axis=0, return_index=True)
    probes = pts[order][unique].astype(np.float32)
    if len(probes) > max_probes:
        rng = np.random.default_rng(seed)
        probes = probes[rng.choice(len(probes), max_probes, replace=False)]
    return probes


def _build_nbv_candidate_pool(
    points: np.ndarray,
    opacity: np.ndarray,
    lo: np.ndarray,
    hi: np.ndarray,
    scale: float,
    voxel_size: float,
    seed: int = 156,
    max_candidates: int = 256,
    *,
    meters_per_unit: float = 1.0,
):
    """Build an enclosure-filtered interior free-space candidate pool for NBV scoring."""
    rng = np.random.default_rng(seed)
    meter_scale = scale / meters_per_unit
    span = np.maximum(hi - lo, 1e-5)
    min_clearance = 2.0 * voxel_size
    grid, cell_size, dims, occ_pts = _build_occupancy_grid(
        points, opacity, lo, hi, max(voxel_size * 4.0, 0.1 * meter_scale)
    )
    tree = cKDTree(occ_pts)
    in_tile = np.all((occ_pts >= lo) & (occ_pts <= hi), axis=1)
    local_pts = occ_pts[in_tile] if int(in_tile.sum()) >= 200 else occ_pts
    z_lo, z_hi = np.percentile(local_pts[:, 2], [2, 98])
    z_span = max(float(z_hi - z_lo), 0.5 * meter_scale)
    z_min = max(float(lo[2]), float(z_lo) + 0.10 * z_span)
    z_max = min(float(hi[2]), float(z_hi) - 0.10 * z_span)
    if z_max <= z_min:
        z_min = float(lo[2]) + 0.15 * float(span[2])
        z_max = float(hi[2]) - 0.15 * float(span[2])
    xy_lo = np.maximum(lo[:2], np.percentile(local_pts[:, :2], 2, axis=0))
    xy_hi = np.minimum(hi[:2], np.percentile(local_pts[:, :2], 98, axis=0))
    xy_span = np.maximum(xy_hi - xy_lo, 0.5 * meter_scale)

    n_pool = 3000
    cand_xy = xy_lo + rng.uniform(0.04, 0.96, (n_pool, 2)) * xy_span
    cand_z = rng.uniform(z_min, z_max, n_pool)
    candidates = np.column_stack((cand_xy, cand_z))
    distances, _ = tree.query(candidates)
    clear_mask = distances >= min_clearance
    candidates = candidates[clear_mask]
    distances = distances[clear_mask]
    if len(candidates) == 0:
        return np.empty((0, 3), dtype=np.float64), grid, cell_size, dims
    if len(candidates) > 1200:
        pick = rng.choice(len(candidates), 1200, replace=False)
        candidates = candidates[pick]
        distances = distances[pick]

    hits6 = _enclosure_scores(candidates, grid, lo, cell_size, dims, _AXIAL_6_DIRECTIONS)
    enc6 = hits6.sum(axis=1)
    # Horizontal cardinal rays: +x(0), +y(1), -x(3), -y(4).
    enc4h = hits6[:, [0, 1, 3, 4]].sum(axis=1)
    max_clearance = 3.5 * meter_scale

    for mask in (
        (enc4h >= 3) & (enc6 >= 5) & (distances <= max_clearance),
        (enc4h >= 3) & (enc6 >= 4) & (distances <= max_clearance),
        (enc6 >= 4) & (distances <= max_clearance),
        (enc4h >= 3) & (distances <= max_clearance),
        distances <= max_clearance,
    ):
        if int(mask.sum()) >= 16:
            chosen = np.nonzero(mask)[0]
            break
    else:
        chosen = np.arange(len(candidates))

    if len(chosen) > max_candidates:
        chosen = rng.choice(chosen, max_candidates, replace=False)
    return candidates[chosen], grid, cell_size, dims


def _los_visible_mask(
    origin: np.ndarray,
    vectors: np.ndarray,
    grid: np.ndarray,
    lo: np.ndarray,
    cell_size: float,
    dims: np.ndarray,
) -> np.ndarray:
    """Check coarse occupancy line-of-sight from origin(s) along vectors."""
    lo_f = np.asarray(lo, dtype=np.float32)
    inv_cell = np.float32(1.0 / cell_size)
    dims_i = np.asarray(dims, dtype=np.int64)
    blocked = np.zeros(len(vectors), dtype=bool)
    for frac in (0.15, 0.28, 0.42, 0.56, 0.70, 0.84):
        active = ~blocked
        if not active.any():
            break
        org = origin[active] if origin.ndim == 2 else origin
        pos = (org + np.float32(frac) * vectors[active] - lo_f) * inv_cell
        ijk = np.floor(pos).astype(np.int64)
        in_bounds = (
            (ijk[:, 0] >= 0)
            & (ijk[:, 0] < dims_i[0])
            & (ijk[:, 1] >= 0)
            & (ijk[:, 1] < dims_i[1])
            & (ijk[:, 2] >= 0)
            & (ijk[:, 2] < dims_i[2])
        )
        hit = np.zeros(len(ijk), dtype=bool)
        if in_bounds.any():
            ib = ijk[in_bounds]
            hit[in_bounds] = grid[ib[:, 0], ib[:, 1], ib[:, 2]]
        blocked[np.nonzero(active)[0][hit]] = True
    return ~blocked


def _score_nbv_candidates_los(
    candidates: np.ndarray,
    uncovered_points: np.ndarray,
    grid: np.ndarray,
    lo: np.ndarray,
    cell_size: float,
    dims: np.ndarray,
    scale: float,
    max_range: float = 6.0,
    *,
    meters_per_unit: float = 1.0,
    progress: Progress | None = None,
) -> np.ndarray:
    """Score each candidate by count of LOS-visible uncovered probes within range."""
    if len(candidates) == 0 or len(uncovered_points) == 0:
        return np.zeros(len(candidates), dtype=np.int32)
    meter_scale = scale / meters_per_unit
    min_dist = 0.20 * meter_scale
    max_dist = max_range * meter_scale
    scores = np.zeros(len(candidates), dtype=np.int32)
    cand_f = np.asarray(candidates, dtype=np.float32)
    uncov_f = np.asarray(uncovered_points, dtype=np.float32)
    chunk_size = 32
    for start in range(0, len(cand_f), chunk_size):
        if progress is not None:
            progress.update(start, len(cand_f), detail="scoring next-best-view candidates")
        stop = min(start + chunk_size, len(cand_f))
        cc = cand_f[start:stop]
        diff = uncov_f[None, :, :] - cc[:, None, :]
        dist = np.linalg.norm(diff, axis=2)
        in_range = (dist >= min_dist) & (dist <= max_dist)
        if not in_range.any():
            continue
        ci, ui = np.nonzero(in_range)
        visible = _los_visible_mask(cc[ci], diff[ci, ui], grid, lo, cell_size, dims)
        if visible.any():
            scores[start:stop] = np.bincount(ci[visible], minlength=stop - start)
    return scores


def _nbv_visible_directions(
    position: np.ndarray,
    uncovered_points: np.ndarray,
    directions: np.ndarray,
    fov_degrees: float,
    grid: np.ndarray,
    lo: np.ndarray,
    cell_size: float,
    dims: np.ndarray,
    scale: float,
    max_range: float = 6.0,
    *,
    meters_per_unit: float = 1.0,
    resolution: tuple[int, int] = (768, 768),
) -> np.ndarray:
    """Count LOS-visible uncovered probes inside each axial direction frustum."""
    if len(uncovered_points) == 0:
        return np.zeros(len(directions), dtype=np.int32)
    meter_scale = scale / meters_per_unit
    pos_f = np.asarray(position, dtype=np.float32)
    diff = np.asarray(uncovered_points, dtype=np.float32) - pos_f
    dist = np.linalg.norm(diff, axis=1)
    keep = (dist >= 0.15 * meter_scale) & (dist <= max_range * meter_scale)
    if not keep.any():
        return np.zeros(len(directions), dtype=np.int32)
    diff = diff[keep]
    visible = _los_visible_mask(pos_f, diff, grid, lo, cell_size, dims)
    vis_diff = diff[visible]
    if len(vis_diff) == 0:
        return np.zeros(len(directions), dtype=np.int32)
    counts = np.zeros(len(directions), dtype=np.int32)
    width, height = int(resolution[0]), int(resolution[1])
    focal = _focal_for_fov(height, fov_degrees)
    cx = width / 2.0
    cy = height / 2.0
    for index, direction in enumerate(directions):
        _, world_to_camera = _camera_matrices(position, position + direction)
        cam = vis_diff @ world_to_camera[:3, :3].T.astype(np.float32)
        z = cam[:, 2]
        in_z = z > 0.0
        z_safe = np.where(in_z, z, np.float32(1.0))
        u = np.floor(focal * cam[:, 0] / z_safe + cx)
        v = np.floor(focal * cam[:, 1] / z_safe + cy)
        in_frustum = in_z & (u >= 0.0) & (u < width) & (v >= 0.0) & (v < height)
        counts[index] = int(in_frustum.sum())
    return counts


def _preview_dimensions(width: int, height: int, target_resolution: int) -> tuple[int, int]:
    """Return aspect-preserving preview (width, height) bounded by target_resolution."""
    prev_h = min(int(target_resolution), int(height))
    prev_w = max(32, min(int(width), round(prev_h * width / height)))
    return prev_w, prev_h


def _preview_intrinsics(
    full_width: int,
    full_height: int,
    preview_width: int,
    preview_height: int,
    fov_degrees: float,
) -> np.ndarray:
    """Return preview intrinsics scaled independently from full-frame focal length."""
    full_focal = _focal_for_fov(full_height, fov_degrees)
    prev_fx = full_focal * (preview_width / full_width)
    prev_fy = full_focal * (preview_height / full_height)
    return np.asarray(
        (
            (prev_fx, 0.0, preview_width / 2.0),
            (0.0, prev_fy, preview_height / 2.0),
            (0.0, 0.0, 1.0),
        ),
        dtype=np.float64,
    )


def _probe_hit_mask_gpu(
    probes_gpu: torch.Tensor,
    depth: torch.Tensor,
    valid: torch.Tensor,
    intrinsic_matrix: np.ndarray,
    world_to_camera: np.ndarray,
    near: float,
    far: float,
    voxel_size: float,
    device: torch.device,
) -> torch.Tensor:
    """Return a boolean mask of probes matched within one voxel on GPU."""
    count = int(probes_gpu.shape[0])
    hit_mask = torch.zeros(count, dtype=torch.bool, device=device)
    if count == 0:
        return hit_mask
    height, width = depth.shape
    rotation = torch.as_tensor(world_to_camera[:3, :3], dtype=torch.float32, device=device)
    translation = torch.as_tensor(world_to_camera[:3, 3], dtype=torch.float32, device=device)
    cam = probes_gpu @ rotation.T + translation
    z = cam[:, 2]
    in_z = (z >= near) & (z <= far)
    z_safe = torch.where(in_z, z, torch.ones_like(z))
    u = torch.floor(intrinsic_matrix[0, 0] * cam[:, 0] / z_safe + intrinsic_matrix[0, 2]).to(
        torch.int64
    )
    v = torch.floor(intrinsic_matrix[1, 1] * cam[:, 1] / z_safe + intrinsic_matrix[1, 2]).to(
        torch.int64
    )
    inside = in_z & (u >= 0) & (u < width) & (v >= 0) & (v < height)
    idx = torch.nonzero(inside, as_tuple=False).squeeze(-1)
    if idx.numel() == 0:
        return hit_mask
    valid_mask = valid[v[idx], u[idx]]
    vidx = idx[valid_mask]
    if vidx.numel() == 0:
        return hit_mask
    matched = torch.abs(depth[v[vidx], u[vidx]] - z[vidx]) <= voxel_size
    hit_mask[vidx[matched]] = True
    return hit_mask


def _update_probe_coverage_gpu(
    agree: torch.Tensor,
    probes_gpu: torch.Tensor,
    depth: torch.Tensor,
    valid: torch.Tensor,
    intrinsic_matrix: np.ndarray,
    world_to_camera: np.ndarray,
    near: float,
    far: float,
    voxel_size: float,
    device: torch.device,
) -> None:
    """Increment agreeing view counts for probes matched within one voxel on GPU."""
    if probes_gpu.numel() == 0:
        return
    hit_mask = _probe_hit_mask_gpu(
        probes_gpu,
        depth,
        valid,
        intrinsic_matrix,
        world_to_camera,
        near,
        far,
        voxel_size,
        device,
    )
    agree[hit_mask] += 1


def _rerank_nbv_shortlist_preview(
    shortlist_cids: list[int],
    candidates: np.ndarray,
    shortlist_dirs: list[list[int]],
    uncov_probes_gpu: torch.Tensor,
    rasterization,
    points_gpu: torch.Tensor,
    quaternions_gpu: torch.Tensor,
    scales_gpu: torch.Tensor,
    opacity_gpu: torch.Tensor,
    colors_gpu: torch.Tensor,
    preview_width: int,
    preview_height: int,
    interior_fov: float,
    interior_near: float,
    far: float,
    alpha_threshold: float,
    voxel_size: float,
    device: torch.device,
    *,
    full_resolution: tuple[int, int] | None = None,
    progress: Progress | None = None,
) -> tuple[int, list[int], int, bool]:
    """Re-rank shortlisted NBV candidates using low-resolution expected depth previews.

    Counts each uncovered probe at most once per candidate origin and scores each
    (position, direction set) by new matches per rendered preview pixel. Falls back
    to the coarse top-1 candidate when no preview yields any valid probe match.
    """
    n_uncov = int(uncov_probes_gpu.shape[0])
    if n_uncov == 0 or not shortlist_cids:
        return shortlist_cids[0], shortlist_dirs[0], 0, True
    if full_resolution is None:
        full_width, full_height = preview_width, preview_height
    else:
        full_width, full_height = int(full_resolution[0]), int(full_resolution[1])
    prev_intr_np = _preview_intrinsics(
        full_width, full_height, preview_width, preview_height, interior_fov
    )
    prev_intr_gpu = torch.as_tensor(prev_intr_np, dtype=torch.float32, device=device).unsqueeze(0)
    pixels_per_view = float(preview_width * preview_height)
    best_key: tuple[float, int, int] | None = None
    best_cid = shortlist_cids[0]
    best_dirs = shortlist_dirs[0]
    best_new_total = 0
    preview_views = 0

    for cid, edirs in zip(shortlist_cids, shortlist_dirs, strict=True):
        if not edirs:
            continue
        pos = candidates[cid]
        any_hit = torch.zeros(n_uncov, dtype=torch.bool, device=device)
        for di in edirs:
            if progress is not None:
                progress.heartbeat(f"previewing next-best views ({preview_views:,} rendered)")
            _, w2c = _camera_matrices(pos, pos + _AXIAL_6_DIRECTIONS[di])
            cam_t = torch.as_tensor(w2c, dtype=torch.float32, device=device)
            depth_p, alpha_p = _render_depth_view(
                rasterization,
                points_gpu,
                quaternions_gpu,
                scales_gpu,
                opacity_gpu,
                colors_gpu,
                cam_t,
                prev_intr_gpu,
                preview_width,
                preview_height,
                interior_near,
                far,
                "expected",
            )
            valid_p = _valid_depth(depth_p, alpha_p, interior_near, far, alpha_threshold)
            hit_mask = _probe_hit_mask_gpu(
                uncov_probes_gpu,
                depth_p,
                valid_p,
                prev_intr_np,
                w2c,
                interior_near,
                far,
                voxel_size,
                device,
            )
            any_hit |= hit_mask
            preview_views += 1
            del depth_p, alpha_p, valid_p, hit_mask, cam_t

        new_total = int(any_hit.sum().item())
        score_val = new_total / (len(edirs) * pixels_per_view)
        tie_key = (score_val, -len(edirs), -cid)
        if best_key is None or tie_key > best_key:
            best_key = tie_key
            best_cid = cid
            best_dirs = edirs
            best_new_total = new_total
        del any_hit

    if best_new_total <= 0:
        return shortlist_cids[0], shortlist_dirs[0], preview_views, True
    return best_cid, best_dirs, preview_views, False
