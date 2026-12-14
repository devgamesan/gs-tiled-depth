"""Shared surface correction in coordinates with local depth along Y."""

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

from .surface_geometry import correct_surface


def _upward(points, faces):
    a, b, c = points[faces].transpose(1, 0, 2)
    return np.cross(b - a, c - a)[:, 1]


def _remesh(points, faces, fixed, normal, offset):
    """Collapse planar interiors in XZ, retaining the original transition triangles."""
    from .meshops import _lossless_merge_patch

    interior = ~fixed[faces].any(axis=1)
    ids, inverse = np.unique(faces[interior], return_inverse=True)
    local = inverse.reshape(-1, 3)
    if len(local) < 4:
        return faces
    flat = points[ids].copy()
    flat[:, 1] = 0
    edges = np.concatenate([local[:, [i, (i + 1) % 3]] for i in range(3)])
    unique, counts = np.unique(np.sort(edges, axis=1), axis=0, return_counts=True)
    anchors = np.isin(ids, faces[~interior])
    anchors[unique[counts == 1]] = True
    merged = _lossless_merge_patch(flat, local, ids, anchors, unique, counts)
    if merged is None:
        return faces
    vertices, triangles = merged
    # Keep anchors by exact coordinates. Recycle removed interior IDs for new points.
    lookup = {tuple(p): i for i, p in zip(ids, flat, strict=True)}
    if len(lookup) != len(ids):
        return faces
    indices = np.array([lookup.get(tuple(p), -1) for p in vertices])
    missing = indices < 0
    if missing.any():
        available = np.setdiff1d(ids[~anchors], indices)
        if len(available) < missing.sum():
            return faces
        indices[missing] = available[: missing.sum()]
        new = vertices[missing].copy()
        new[:, 1] -= (new @ normal + offset) / normal[1]
        points[indices[missing]] = new
    return np.vstack((faces[~interior], indices[triangles]))


def _blocked_gap(vertices, faces, groups, voxel_size):
    """Index projected face bounds only if there is a gap to test."""
    from functools import cache

    @cache
    def index():
        xz = vertices[:, [0, 2]][faces]
        low, high = xz.min(axis=1), xz.max(axis=1)
        # Sort short X spans by left endpoint. Long spans are checked separately.
        wide = (high[:, 0] - low[:, 0]) > 4 * voxel_size
        short = np.flatnonzero(~wide)
        short = short[np.argsort(low[short, 0])]
        return low, high, short, low[short, 0], np.flatnonzero(wide)

    def blocked(xz, group):
        low, high, short, starts, wide = index()
        left, right = xz.min(axis=0), xz.max(axis=0)
        start = starts.searchsorted(left[0] - 4 * voxel_size)
        stop = starts.searchsorted(right[0], side="right")
        for candidates in (short[start:stop], wide):
            ids = candidates[groups[candidates] != group]
            if np.any(((high[ids] >= left) & (low[ids] <= right)).all(axis=1)):
                return True
        return False

    return blocked


def _small_gaps(points, faces, fixed, voxel_size, blocked, group):
    from .meshops import _boundary_loops, _triangulate_simple_loop

    for loop in _boundary_loops(faces):
        if len(loop) > 12 or fixed[loop].any():
            continue
        xz = points[loop][:, [0, 2]]
        if np.linalg.norm(np.ptp(xz, axis=0)) > voxel_size:
            continue
        # Only fill inward boundaries with no evidence of another layer.
        triangles = _triangulate_simple_loop(xz)
        if triangles:
            cap = np.asarray(triangles)[:, ::-1]
            ring = points[loop]
            if (
                np.all(_upward(ring, cap) > 2e-12)
                and np.all(_upward(ring.astype(np.float32), cap) > 2e-12)
                and not blocked(xz, group)
            ):
                yield np.asarray(loop)[cap]


def _unsafe_faces(vertices, selected):
    """Keep problematic triangles and their vertices untouched, not whole rooms."""
    from .meshops import _sorted_edge_keys_and_indices

    unsafe = (_upward(vertices, selected) <= 2e-12) | (
        _upward(vertices.astype(np.float32), selected) <= 2e-12
    )
    keys, order = _sorted_edge_keys_and_indices(selected)
    triples = np.flatnonzero(keys[2:] == keys[:-2])
    for i in range(3):
        unsafe[order[triples + i] % len(selected)] = True
    return unsafe


def _terrain_delta(points, faces, voxel_size):
    """Estimate local heights on a projected area-weighted grid for one sheet."""
    from scipy.ndimage import gaussian_filter, map_coordinates

    # Fit a local linear surface using smoothed moments. This retains grades
    # at open boundaries where an ordinary weighted mean would flatten them.
    xz = points[:, [0, 2]]
    grid = (xz - xz.min(axis=0)) / (4 * voxel_size)
    shape = np.ceil(grid.max(axis=0)).astype(int) + 1
    if np.prod(shape) > 2_000_000:
        return np.zeros(len(points)), np.zeros(len(points), dtype=bool)
    weights = np.bincount(faces.ravel(), weights=np.repeat(_upward(points, faces), 3))
    cells = np.ravel_multi_index(np.rint(grid).astype(int).T, shape)

    def smooth(values):
        sums = np.bincount(cells, weights=weights * values, minlength=np.prod(shape))
        image = gaussian_filter(sums.reshape(shape), 2.25, mode="constant")
        return map_coordinates(image, grid.T, order=1, mode="nearest")

    mass = smooth(1.0)
    x, z = grid.T
    y = points[:, 1] - points[:, 1].mean()
    mx, mz, my = [smooth(col) / mass for col in (x, z, y)]
    xx = smooth(x * x) / mass - mx * mx
    zz = smooth(z * z) / mass - mz * mz
    xz = smooth(x * z) / mass - mx * mz
    xy = smooth(x * y) / mass - mx * my
    zy = smooth(z * y) / mass - mz * my
    det = xx * zz - xz * xz
    dx = (zz * xy - xz * zy) / np.maximum(det, 1e-10)
    dz = (xx * zy - xz * xy) / np.maximum(det, 1e-10)
    delta = my + dx * (x - mx) + dz * (z - mz) - y
    valid = (det > 0.2) & (np.hypot(dx, dz) <= 4 * voxel_size * np.tan(np.deg2rad(15)))
    return np.where(valid, np.clip(delta, -voxel_size, voxel_size), 0.0), valid


def replace_patches(vertices, faces, mask, normal, offset, voxel_size, *, merge=False, origin=0):
    """Return vertices, selected replacement faces and diagnostics. The caller compacts unused vertices."""
    from .meshops import _boundary_edges

    metrics = dict(
        replaced_area=0.0,
        filled_area=0.0,
        rejected_patches=0,
        replaced_patches=0,
        moved_vertices=0,
        merged_faces=0,
        filled_faces=0,
    )
    original_mask = mask
    selected = faces[mask]
    if not len(selected):
        return vertices, selected, metrics
    unsafe = _unsafe_faces(vertices, selected)
    preserved = selected[unsafe]
    if unsafe.any():
        metrics["excluded_faces"] = len(preserved)
        mask = mask.copy()
        mask[mask] = ~unsafe
        selected = selected[~unsafe]
        if not len(selected):
            metrics["rejected_patches"] += 1
            return vertices, preserved, metrics
    shared = np.zeros(len(vertices), dtype=bool)
    shared[faces[~mask]] = True
    # Group by shared vertices so a rejected patch cannot be changed by a neighbor.
    graph = csr_matrix(
        (
            np.ones(2 * len(selected), dtype=bool),
            (selected[:, :2].ravel(), selected[:, 1:].ravel()),
        ),
        shape=(len(vertices), len(vertices)),
    )
    _, labels = connected_components(graph, directed=False)
    groups = labels[selected[:, 0]]
    # Include disconnected floor islands when checking support under an opening.
    face_groups = np.full(len(faces), -1, dtype=groups.dtype)
    face_groups[mask] = groups
    obstacles = _blocked_gap(vertices, faces, face_groups, voxel_size)
    del graph, labels
    order = np.argsort(groups, kind="stable")
    cuts = np.flatnonzero(np.diff(groups[order])) + 1
    updated = vertices.copy()
    output = [preserved]
    for indices in np.split(order, cuts):
        patch = selected[indices]
        ids, inverse = np.unique(patch, return_inverse=True)
        local = inverse.reshape(-1, 3)
        fixed = shared[ids]
        points = vertices[ids]
        # Vertical displacement preserves horizontal footprints even on a tilted plane.
        if normal is None and not fixed.all():
            delta, supported = _terrain_delta(points, local, voxel_size)
            fixed |= ~supported
        if fixed.all():
            metrics["rejected_patches"] += 1
            output.append(patch)
            continue

        if normal is not None:
            delta = -(points @ normal + offset) / normal[1]
        corrected, fixed, failure = correct_surface(
            points, local, fixed, np.array([0.0, 1.0, 0.0]), delta, voxel_size, origin, metrics
        )
        if failure:
            metrics["rejected_patches"] += 1
            output.append(patch)
            continue
        delta = corrected[:, 1] - points[:, 1]
        points = corrected
        if normal is None:
            # Preserve the footprint and connectivity on curved terrain.
            output.append(patch)
            updated[ids] = points
            metrics["replaced_patches"] += 1
            metrics["moved_vertices"] += int(np.count_nonzero(delta))
            metrics["replaced_area"] += float(_upward(points, local).sum() * 0.5)
            continue
        gaps = list(_small_gaps(points, local, fixed, voxel_size, obstacles, groups[indices[0]]))
        source = np.vstack([local, *gaps]) if gaps else local
        expected, before = _boundary_edges(source, return_topology=True)
        if before["non_manifold_edges"]:
            source = local
            expected = _boundary_edges(source)
        area = float(_upward(points, local).sum() * 0.5)
        filled_area = float(_upward(points, source[len(local) :]).sum() * 0.5)
        # The projected source is already valid. If a collapse creates a sliver
        # or changes the boundary, retain its original planar triangulation.
        candidate = points.copy()
        result = _remesh(candidate, source, fixed, normal, offset) if merge else source
        if result is not source:
            actual, after = _boundary_edges(result, return_topology=True)
            if (
                after["non_manifold_edges"]
                or not np.array_equal(expected, actual)
                or np.any(_upward(candidate, result) <= 2e-12)
                or np.any(_upward(candidate.astype(np.float32), result) <= 2e-12)
            ):
                result = source
            else:
                points = candidate
        output.append(ids[result])
        updated[ids] = points
        metrics["replaced_patches"] += 1
        metrics["moved_vertices"] += int(np.count_nonzero(delta))
        metrics["replaced_area"] += area
        metrics["filled_area"] += filled_area
        metrics["filled_faces"] += len(source) - len(local)
        metrics["merged_faces"] += len(source) - len(result)
    if not metrics["replaced_patches"]:
        return vertices, faces[original_mask], metrics
    return updated, np.vstack(output), metrics
