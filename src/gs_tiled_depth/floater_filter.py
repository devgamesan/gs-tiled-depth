"""Opacity and scale based Gaussian floater filtering."""

from __future__ import annotations

import math

import numpy as np

from .gaussian_geometry import _activated_opacity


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
            opacity = _activated_opacity(data.columns, slice(start, stop))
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
    del low_opacity_chunks, large_scale_chunks
    low_opacity_count = len(low_opacity_indices)
    large_scale_count = len(large_scale_indices)
    if not low_opacity_count and not large_scale_count:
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
    if low_opacity_count:
        tree = cKDTree(positions)
        for start in range(0, low_opacity_count, 250_000):
            stop = min(start + 250_000, low_opacity_count)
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
    del low_opacity_indices

    scale_radius = floater.get("isolated_scale_neighbor_radius_voxels", 12.0) * voxel_size
    scale_min_neighbors = floater.get("isolated_scale_min_neighbors", 1)
    if large_scale_count:
        if large_scale_count == data.count:
            if scale_min_neighbors > 0:
                keep[large_scale_indices] = False
        else:
            large_scale_mask = np.zeros(data.count, dtype=bool)
            large_scale_mask[large_scale_indices] = True
            support_positions = positions[~large_scale_mask]
            del large_scale_mask
            scale_tree = cKDTree(support_positions)
            for start in range(0, large_scale_count, 250_000):
                stop = min(start + 250_000, large_scale_count)
                neighbor_counts = scale_tree.query_ball_point(
                    positions[large_scale_indices[start:stop]],
                    r=np.nextafter(scale_radius, np.inf),
                    return_length=True,
                    workers=-1,
                )
                keep[large_scale_indices[start:stop][neighbor_counts < scale_min_neighbors]] = False
            del scale_tree, support_positions
    del large_scale_indices
    if keep.all():
        if not np.any(input_maximum > input_minimum):
            raise ValueError("floater removal left Gaussians with no spatial extent")
        return (
            None,
            input_minimum,
            input_maximum,
            0,
            low_opacity_count,
            large_scale_count,
        )
    retained_indices = np.flatnonzero(keep)
    del keep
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
    return (
        retained_indices,
        minimum,
        maximum,
        removed_count,
        low_opacity_count,
        large_scale_count,
    )
