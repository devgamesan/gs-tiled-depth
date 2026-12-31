"""Tile grids, Gaussian assignment, and grid seam metrics."""

from __future__ import annotations

import numpy as np

from .tile_mesh import _boundary_edges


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
    high = np.maximum(np.ceil((horizontal_maximum - origin) / tile_size).astype(int) - 1, low)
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
    high = np.maximum(np.ceil((maximum - origin) / sizes).astype(int) - 1, low)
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


def _tile_offset_ranges(core_tile, maximum_extent, overlap, sizes, grid_bounds):
    if not np.all(np.isfinite(maximum_extent)) or np.any(maximum_extent < 0):
        raise ValueError("Gaussian support half-extents must be finite and non-negative")
    reach_f = np.ceil((maximum_extent + overlap) / sizes)
    if not np.all(np.isfinite(reach_f)):
        raise ValueError("Tile reach overflowed due to extreme Gaussian support extents")
    if grid_bounds is None:
        return [range(-int(limit), int(limit) + 1) for limit in reach_f]
    grid_low, grid_high = grid_bounds
    ranges = []
    for d in range(len(sizes)):
        g_lo = int(grid_low[d])
        g_hi = int(grid_high[d])
        c_d = core_tile[d]
        span = max(g_hi - c_d, c_d - g_lo, 0)
        limit = int(min(float(reach_f[d]), float(span) + 1.0))
        lo = max(-limit, g_lo - c_d)
        hi = min(limit, g_hi - c_d)
        if c_d == g_hi + 1 and lo > hi:
            lo = hi = -1
        ranges.append(range(lo, hi + 1))
    return ranges


def _tile_gaussian_buckets_3d(
    positions,
    origin,
    sizes,
    overlap,
    source_indices=None,
    support_half_extents=None,
    eligible=None,
    grid_bounds=None,
):
    """Assign each Gaussian support to every intersecting 3D tile."""
    core_keys = np.floor((positions - origin) / sizes).astype(np.int32)
    order = np.lexsort((core_keys[:, 2], core_keys[:, 1], core_keys[:, 0]))
    sorted_keys = core_keys[order]
    group_starts = np.flatnonzero(np.r_[True, np.any(sorted_keys[1:] != sorted_keys[:-1], axis=1)])
    group_stops = np.r_[group_starts[1:], len(order)]

    buckets: dict[tuple[int, int, int], list[np.ndarray]] = {}
    core_counts = {}
    grid_high = None if grid_bounds is None else tuple(int(v) for v in grid_bounds[1])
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
        ranges = _tile_offset_ranges(core_tile, maximum_extent, overlap, sizes, grid_bounds)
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
                    if grid_high is not None and any(tile[d] == grid_high[d] for d in range(3)):
                        upper_inc = np.asarray([tile[d] == grid_high[d] for d in range(3)])
                        in_upper = np.where(
                            upper_inc, points - extents <= upper, points - extents < upper
                        )
                    else:
                        in_upper = points - extents < upper
                    selected = visible & np.all((points + extents >= lower) & in_upper, axis=1)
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
    grid_bounds=None,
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
    grid_high = None if grid_bounds is None else tuple(int(v) for v in grid_bounds[1])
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
        ranges = _tile_offset_ranges(core_tile, maximum_extent, overlap, sizes, grid_bounds)
        for x_offset in ranges[0]:
            for y_offset in ranges[1]:
                tile = (core_tile[0] + x_offset, core_tile[1] + y_offset)
                lower = origin + np.asarray(tile) * sizes - overlap
                upper = origin + (np.asarray(tile) + 1) * sizes + overlap
                if grid_high is not None and any(tile[d] == grid_high[d] for d in range(2)):
                    upper_inc = np.asarray([tile[d] == grid_high[d] for d in range(2)])
                    in_upper = np.where(
                        upper_inc, points - extents <= upper, points - extents < upper
                    )
                else:
                    in_upper = points - extents < upper
                selected = visible & np.all((points + extents >= lower) & in_upper, axis=1)
                if np.any(selected):
                    buckets.setdefault(tile, []).append(indices[selected])
    candidate_indices = {tile: np.sort(np.concatenate(chunks)) for tile, chunks in buckets.items()}
    if source_indices is not None:
        candidate_indices = {
            tile: source_indices[indices] for tile, indices in candidate_indices.items()
        }
    return core_counts, candidate_indices
