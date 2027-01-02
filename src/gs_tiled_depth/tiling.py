"""Tile grids, Gaussian assignment, and grid seam metrics."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .tile_mesh import _boundary_edges

# Safely within float64 exact integer precision (2**53) so key +/- 1 and span
# calculations stay exact and fit in signed int64.
_MAX_SAFE_TILE_KEY = 2**52
_KEY_CHUNK_SIZE = 262_144
_SPLIT_GROUP_MIN_POINTS = 16
_SPLIT_GROUP_MIN_TESTS = 2048


def _validate_tile_keys(values: np.ndarray, label: str = "tile keys") -> None:
    if values.size == 0:
        return
    if not np.all(np.isfinite(values)):
        raise ValueError(f"Derived {label} must be finite")
    if np.any(np.abs(values) > _MAX_SAFE_TILE_KEY):
        raise ValueError(
            f"Derived {label} exceed the representable integer range (+/-{_MAX_SAFE_TILE_KEY})"
        )


def _select_key_dtype(min_key: int, max_key: int) -> type[np.int32] | type[np.int64]:
    i32 = np.iinfo(np.int32)
    if min_key - 1 >= i32.min and max_key + 1 <= i32.max:
        return np.int32
    return np.int64


@dataclass(slots=True)
class _TileGridSpec:
    origin: np.ndarray
    sizes: np.ndarray
    low: np.ndarray
    high: np.ndarray

    @property
    def dimensions(self) -> int:
        return int(len(self.sizes))

    @property
    def total_tiles(self) -> int:
        total = 1
        for axis in range(self.dimensions):
            total *= int(self.high[axis]) - int(self.low[axis]) + 1
        return total

    def contains(self, key: tuple[int, ...]) -> bool:
        if len(key) != self.dimensions:
            return False
        return all(int(self.low[d]) <= key[d] <= int(self.high[d]) for d in range(self.dimensions))

    def bounds_for(
        self, key: tuple[int, ...]
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        key_array = np.asarray(key, dtype=np.int64)
        key_float = key_array.astype(np.float64)
        lower = self.origin + key_float * self.sizes
        upper = self.origin + (key_float + 1.0) * self.sizes
        clip_lower = np.where(key_array == self.low, -np.inf, lower)
        clip_upper = np.where(key_array == self.high, np.inf, upper)
        return lower, upper, clip_lower, clip_upper

    def materialize(
        self, keys: list[tuple[int, ...]] | None = None
    ) -> dict[tuple[int, ...], tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
        tiles: dict[tuple[int, ...], tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
        if keys is not None:
            for key in keys:
                tiles[key] = self.bounds_for(key)
            return tiles
        if self.dimensions == 2:
            for first in range(int(self.low[0]), int(self.high[0]) + 1):
                for second in range(int(self.low[1]), int(self.high[1]) + 1):
                    key = (first, second)
                    tiles[key] = self.bounds_for(key)
        elif self.dimensions == 3:
            for first in range(int(self.low[0]), int(self.high[0]) + 1):
                for second in range(int(self.low[1]), int(self.high[1]) + 1):
                    for third in range(int(self.low[2]), int(self.high[2]) + 1):
                        key = (first, second, third)
                        tiles[key] = self.bounds_for(key)
        else:
            raise ValueError(f"Unsupported tile grid dimensionality: {self.dimensions}")
        return tiles


def _build_grid_spec(
    minimum: np.ndarray, maximum: np.ndarray, origin: np.ndarray, sizes: np.ndarray
) -> _TileGridSpec:
    q_low = (minimum - origin) / sizes
    q_high = (maximum - origin) / sizes
    _validate_tile_keys(q_low, label="grid lower tile keys")
    _validate_tile_keys(q_high, label="grid upper tile keys")
    low = np.floor(q_low).astype(np.int64)
    high = np.maximum(np.ceil(q_high).astype(np.int64) - 1, low)
    return _TileGridSpec(
        origin=np.asarray(origin, dtype=np.float64),
        sizes=np.asarray(sizes, dtype=np.float64),
        low=low,
        high=high,
    )


def _tile_grid_spec(
    minimum, maximum, tile_size, voxel_size, anchor_center, anchor_size
) -> _TileGridSpec:
    horizontal_minimum = np.asarray((minimum[0], minimum[1]), dtype=np.float64)
    horizontal_maximum = np.asarray((maximum[0], maximum[1]), dtype=np.float64)
    if anchor_center is None:
        origin = np.floor(horizontal_minimum / tile_size) * tile_size
    else:
        origin = (
            np.round((anchor_center[:2] - np.asarray((0.0, anchor_size[1] / 2.0))) / voxel_size)
            * voxel_size
        )
    sizes = np.asarray((tile_size, tile_size), dtype=np.float64)
    return _build_grid_spec(horizontal_minimum, horizontal_maximum, origin, sizes)


def _tile_grid(minimum, maximum, tile_size, voxel_size, anchor_center, anchor_size):
    return _tile_grid_spec(
        minimum, maximum, tile_size, voxel_size, anchor_center, anchor_size
    ).materialize()


def _tile_grid_spec_3d(
    minimum,
    maximum,
    tile_size,
    vertical_tile_size,
    horizontal_origin,
    vertical_origin,
) -> _TileGridSpec:
    origin = np.asarray((*horizontal_origin, vertical_origin), dtype=np.float64)
    sizes = np.asarray((tile_size, tile_size, vertical_tile_size), dtype=np.float64)
    return _build_grid_spec(
        np.asarray(minimum, dtype=np.float64),
        np.asarray(maximum, dtype=np.float64),
        origin,
        sizes,
    )


def _tile_grid_3d(
    minimum,
    maximum,
    tile_size,
    vertical_tile_size,
    horizontal_origin,
    vertical_origin,
):
    return _tile_grid_spec_3d(
        minimum,
        maximum,
        tile_size,
        vertical_tile_size,
        horizontal_origin,
        vertical_origin,
    ).materialize()


def _shared_grid_seam_metrics(vertices, faces, tiles, dimensions, epsilon, *, grid_bounds=None):
    if not len(faces):
        return 0, 0.0
    boundary_edges = _boundary_edges(faces)
    endpoints = np.asarray(vertices)[boundary_edges]
    on_seam = np.zeros(len(endpoints), dtype=bool)
    grid_high = None if grid_bounds is None else tuple(int(v) for v in grid_bounds[1])
    for tile, (_, high, _, _) in tiles.items():
        for axis in range(dimensions):
            if grid_high is not None:
                if tile[axis] >= grid_high[axis]:
                    continue
            else:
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


def _compute_core_keys(
    positions: np.ndarray,
    origin: np.ndarray,
    sizes: np.ndarray,
    grid_bounds,
) -> np.ndarray:
    n_points, ndim = positions.shape
    i32 = np.iinfo(np.int32)
    grid_high_arr = None
    final_upper = None
    key_dtype: type[np.int32] | type[np.int64] = np.int32
    if grid_bounds is not None:
        g_low = np.asarray(grid_bounds[0], dtype=np.int64)
        grid_high_arr = np.asarray(grid_bounds[1], dtype=np.int64)
        key_dtype = _select_key_dtype(int(g_low.min()), int(grid_high_arr.max()))
        final_upper = origin + (grid_high_arr.astype(np.float64) + 1.0) * sizes

    core_keys = np.empty((n_points, ndim), dtype=key_dtype)
    for start in range(0, n_points, _KEY_CHUNK_SIZE):
        stop = min(start + _KEY_CHUNK_SIZE, n_points)
        pos_chunk = positions[start:stop]
        q = (pos_chunk - origin) / sizes
        _validate_tile_keys(q, label="Gaussian core tile keys")
        np.floor(q, out=q)
        if key_dtype is np.int32:
            if float(q.min()) - 1.0 < i32.min or float(q.max()) + 1.0 > i32.max:
                key_dtype = np.int64
                core_keys = core_keys.astype(np.int64)
        chunk_keys = q.astype(key_dtype, copy=False)

        # Correct float64 division/rounding across actual cell faces before grouping.
        for _ in range(4):
            lower_faces = origin + chunk_keys.astype(np.float64) * sizes
            below = pos_chunk < lower_faces
            if not np.any(below):
                break
            chunk_keys -= below.astype(key_dtype)
        for _ in range(4):
            upper_faces = origin + (chunk_keys.astype(np.float64) + 1.0) * sizes
            above = pos_chunk >= upper_faces
            if not np.any(above):
                break
            chunk_keys += above.astype(key_dtype)

        if grid_high_arr is not None and final_upper is not None:
            on_final_upper = (chunk_keys == grid_high_arr + 1) & (pos_chunk <= final_upper)
            if np.any(on_final_upper):
                chunk_keys = np.where(on_final_upper, grid_high_arr.astype(key_dtype), chunk_keys)

        core_keys[start:stop] = chunk_keys

    return core_keys


def _validate_extents(extents: np.ndarray) -> None:
    if not np.all(np.isfinite(extents)) or np.any(extents < 0):
        raise ValueError("Gaussian support half-extents must be finite and non-negative")


def _tile_offset_ranges(core_tile, maximum_extent, overlap, sizes, grid_bounds):
    _validate_extents(maximum_extent)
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


def _support_tile_bounds(
    min_lo: np.ndarray,
    max_hi: np.ndarray,
    origin: np.ndarray,
    sizes: np.ndarray,
    overlap: np.ndarray,
    grid_bounds,
) -> tuple[np.ndarray, np.ndarray]:
    q_lo = (min_lo - overlap - origin) / sizes
    q_hi = (max_hi + overlap - origin) / sizes
    if not (np.all(np.isfinite(q_lo)) and np.all(np.isfinite(q_hi))):
        if grid_bounds is None:
            raise ValueError("Tile reach overflowed due to extreme Gaussian support extents")
    if grid_bounds is not None:
        grid_low = np.asarray(grid_bounds[0], dtype=np.int64)
        grid_high = np.asarray(grid_bounds[1], dtype=np.int64)
        t_lo = np.maximum(np.floor(np.clip(q_lo, grid_low - 1, grid_high + 1)), grid_low).astype(
            np.int64
        )
        t_lo = np.maximum(t_lo - 1, grid_low)
        t_hi = np.minimum(np.floor(np.clip(q_hi, grid_low - 1, grid_high + 1)), grid_high).astype(
            np.int64
        )
        t_hi = np.minimum(t_hi + 1, grid_high)
    else:
        _validate_tile_keys(q_lo, label="tile support lower bounds")
        _validate_tile_keys(q_hi, label="tile support upper bounds")
        t_lo = np.floor(q_lo).astype(np.int64) - 1
        t_hi = np.floor(q_hi).astype(np.int64) + 1
        grid_high = None

    for d in range(len(sizes)):
        lo = int(t_lo[d])
        hi = int(t_hi[d])
        if lo > hi:
            continue
        s_d = float(sizes[d])
        o_d = float(origin[d])
        ov_d = float(overlap[d])
        min_d = float(min_lo[d])
        max_d = float(max_hi[d])
        while lo <= hi:
            upper_face = o_d + (lo + 1) * s_d + ov_d
            is_final = grid_high is not None and lo == int(grid_high[d])
            if (min_d <= upper_face) if is_final else (min_d < upper_face):
                break
            lo += 1
        while hi >= lo:
            lower_face = o_d + hi * s_d - ov_d
            if max_d >= lower_face:
                break
            hi -= 1
        t_lo[d] = lo
        t_hi[d] = hi
    return t_lo, t_hi


def _iter_support_subgroups(
    vis_indices: np.ndarray,
    vis_points: np.ndarray,
    vis_extents: np.ndarray,
    origin: np.ndarray,
    sizes: np.ndarray,
    overlap: np.ndarray,
    grid_bounds,
):
    min_lo = (vis_points - vis_extents).min(axis=0)
    max_hi = (vis_points + vis_extents).max(axis=0)
    t_lo, t_hi = _support_tile_bounds(min_lo, max_hi, origin, sizes, overlap, grid_bounds)
    if np.any(t_lo > t_hi):
        return
    combined_tiles = 1
    for d in range(len(sizes)):
        combined_tiles *= int(t_hi[d]) - int(t_lo[d]) + 1
    n_vis = len(vis_indices)
    combined_cost = n_vis * combined_tiles

    if n_vis >= _SPLIT_GROUP_MIN_POINTS and combined_cost > _SPLIT_GROUP_MIN_TESTS:
        # Estimate per-point tile span cheaply and separate wide supports if it reduces scans.
        span = np.ceil(2.0 * (vis_extents + overlap) / sizes) + 1.0
        if grid_bounds is not None:
            grid_span = (
                np.asarray(grid_bounds[1], dtype=np.float64)
                - np.asarray(grid_bounds[0], dtype=np.float64)
                + 1.0
            )
            span = np.minimum(span, grid_span)
        per_point_cost = np.prod(np.maximum(span, 1.0), axis=1)
        median_cost = float(np.median(per_point_cost))
        if float(per_point_cost.max()) > max(median_cost * 2.0, 2.0):
            threshold = max(median_cost * 2.0, 1.0)
            is_wide = per_point_cost > threshold
            n_wide = int(np.count_nonzero(is_wide))
            if 0 < n_wide < n_vis:
                ord_mask = ~is_wide
                ord_lo, ord_hi = _support_tile_bounds(
                    (vis_points[ord_mask] - vis_extents[ord_mask]).min(axis=0),
                    (vis_points[ord_mask] + vis_extents[ord_mask]).max(axis=0),
                    origin,
                    sizes,
                    overlap,
                    grid_bounds,
                )
                wide_lo, wide_hi = _support_tile_bounds(
                    (vis_points[is_wide] - vis_extents[is_wide]).min(axis=0),
                    (vis_points[is_wide] + vis_extents[is_wide]).max(axis=0),
                    origin,
                    sizes,
                    overlap,
                    grid_bounds,
                )
                ord_tiles = int(np.prod(np.maximum(ord_hi - ord_lo + 1, 0)))
                wide_tiles = int(np.prod(np.maximum(wide_hi - wide_lo + 1, 0)))
                if (n_vis - n_wide) * ord_tiles + n_wide * wide_tiles < combined_cost:
                    if ord_tiles > 0:
                        yield (
                            vis_indices[ord_mask],
                            vis_points[ord_mask],
                            vis_extents[ord_mask],
                            ord_lo,
                            ord_hi,
                        )
                    if wide_tiles > 0:
                        yield (
                            vis_indices[is_wide],
                            vis_points[is_wide],
                            vis_extents[is_wide],
                            wide_lo,
                            wide_hi,
                        )
                    return

    yield vis_indices, vis_points, vis_extents, t_lo, t_hi


def _iter_destination_tiles(
    t_lo: np.ndarray,
    t_hi: np.ndarray,
    ndim: int,
    selected_tiles: set[tuple[int, ...]] | None,
):
    if selected_tiles is not None:
        for tile in selected_tiles:
            if len(tile) == ndim and all(
                int(t_lo[d]) <= tile[d] <= int(t_hi[d]) for d in range(ndim)
            ):
                yield tile
        return
    if ndim == 2:
        for first in range(int(t_lo[0]), int(t_hi[0]) + 1):
            for second in range(int(t_lo[1]), int(t_hi[1]) + 1):
                yield (first, second)
    else:
        for first in range(int(t_lo[0]), int(t_hi[0]) + 1):
            for second in range(int(t_lo[1]), int(t_hi[1]) + 1):
                for third in range(int(t_lo[2]), int(t_hi[2]) + 1):
                    yield (first, second, third)


def _finalize_buckets(buckets: dict, source_indices: np.ndarray | None) -> dict:
    candidate_indices = {}
    while buckets:
        tile, chunks = buckets.popitem()
        merged = chunks[0].copy() if len(chunks) == 1 else np.concatenate(chunks)
        del chunks
        merged.sort()
        if source_indices is not None:
            merged = source_indices[merged]
        candidate_indices[tile] = merged
    return candidate_indices


def _bucket_gaussians(
    positions: np.ndarray,
    origin: np.ndarray,
    sizes: np.ndarray,
    overlap: np.ndarray,
    source_indices: np.ndarray | None,
    support_half_extents: np.ndarray | None,
    eligible: np.ndarray | None,
    grid_bounds,
    selected_tiles: set[tuple[int, ...]] | None,
) -> tuple[dict, dict]:
    ndim = len(sizes)
    if len(positions) == 0:
        return {}, {}
    origin_arr = np.asarray(origin, dtype=np.float64)
    sizes_arr = np.asarray(sizes, dtype=np.float64)
    overlap_arr = np.broadcast_to(np.asarray(overlap, dtype=np.float64), (ndim,))
    core_keys = _compute_core_keys(positions, origin_arr, sizes_arr, grid_bounds)
    order = np.lexsort(tuple(core_keys[:, axis] for axis in range(ndim - 1, -1, -1)))
    sorted_keys = core_keys[order]
    group_starts = np.flatnonzero(np.r_[True, np.any(sorted_keys[1:] != sorted_keys[:-1], axis=1)])
    group_stops = np.r_[group_starts[1:], len(order)]

    buckets: dict[tuple[int, ...], list[np.ndarray]] = {}
    core_counts: dict[tuple[int, ...], int] = {}
    grid_high = None if grid_bounds is None else tuple(int(v) for v in grid_bounds[1])

    for start, stop in zip(group_starts, group_stops, strict=True):
        core_tile = tuple(map(int, sorted_keys[start]))
        core_counts[core_tile] = core_counts.get(core_tile, 0) + int(stop - start)
        indices = order[start:stop]
        if eligible is not None:
            vis_mask = eligible[indices]
            if not np.any(vis_mask):
                continue
            vis_indices = indices[vis_mask]
        else:
            vis_indices = indices
        vis_points = positions[vis_indices]
        if support_half_extents is None:
            vis_extents = np.zeros_like(vis_points)
        else:
            vis_extents = support_half_extents[vis_indices, :ndim]
            _validate_extents(vis_extents)

        for sub_indices, sub_points, sub_extents, t_lo, t_hi in _iter_support_subgroups(
            vis_indices,
            vis_points,
            vis_extents,
            origin_arr,
            sizes_arr,
            overlap_arr,
            grid_bounds,
        ):
            sub_min = sub_points - sub_extents
            sub_max = sub_points + sub_extents
            for tile in _iter_destination_tiles(t_lo, t_hi, ndim, selected_tiles):
                tile_f = np.asarray(tile, dtype=np.float64)
                lower = origin_arr + tile_f * sizes_arr - overlap_arr
                upper = origin_arr + (tile_f + 1.0) * sizes_arr + overlap_arr
                if grid_high is not None and any(tile[d] == grid_high[d] for d in range(ndim)):
                    upper_inc = np.asarray([tile[d] == grid_high[d] for d in range(ndim)])
                    in_upper = np.where(upper_inc, sub_min <= upper, sub_min < upper)
                else:
                    in_upper = sub_min < upper
                selected = np.all((sub_max >= lower) & in_upper, axis=1)
                if np.any(selected):
                    buckets.setdefault(tile, []).append(sub_indices[selected])

    return core_counts, _finalize_buckets(buckets, source_indices)


def _tile_gaussian_buckets_3d(
    positions,
    origin,
    sizes,
    overlap,
    source_indices=None,
    support_half_extents=None,
    eligible=None,
    grid_bounds=None,
    selected_tiles=None,
):
    """Assign each Gaussian support to every intersecting 3D tile."""
    return _bucket_gaussians(
        np.asarray(positions),
        origin,
        sizes,
        overlap,
        source_indices,
        support_half_extents,
        eligible,
        grid_bounds,
        selected_tiles,
    )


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
    selected_tiles=None,
):
    """Assign each Gaussian support to every intersecting 2D tile."""
    positions = np.column_stack((x, y))
    sizes = np.asarray((tile_size, tile_size), dtype=np.float64)
    return _bucket_gaussians(
        positions,
        origin,
        sizes,
        np.asarray((overlap, overlap), dtype=np.float64),
        source_indices,
        support_half_extents,
        eligible,
        grid_bounds,
        selected_tiles,
    )
