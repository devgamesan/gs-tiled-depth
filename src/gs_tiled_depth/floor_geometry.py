"""Shared surface correction in coordinates with local depth along Y."""

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

from .surface_geometry import correct_surface


def _upward(points, faces):
    a, b, c = points[faces].transpose(1, 0, 2)
    return np.cross(b - a, c - a)[:, 1]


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


def replace_patches(vertices, faces, mask, normal, offset, voxel_size, *, origin=0):
    """Return vertices, selected replacement faces and diagnostics. The caller compacts unused vertices."""

    metrics = dict(
        replaced_area=0.0,
        filled_area=0.0,
        rejected_patches=0,
        replaced_patches=0,
        moved_vertices=0,
        merged_faces=0,
        filled_faces=0,
    )
    original_mask = mask.copy()
    selected = faces[mask]
    if not len(selected):
        return vertices, selected, metrics
    unsafe = _unsafe_faces(vertices, selected)
    preserved = selected[unsafe]
    if unsafe.any():
        metrics["excluded_faces"] = len(preserved)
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
    del graph, labels
    order = np.argsort(groups, kind="stable")
    cuts = np.flatnonzero(np.diff(groups[order])) + 1
    updated = vertices.copy()
    selected_ids = np.flatnonzero(mask)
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
            mask[selected_ids[indices]] = False
            continue

        if normal is not None:
            delta = -(points @ normal + offset) / normal[1]
        corrected, fixed, failure = correct_surface(
            points, local, fixed, np.array([0.0, 1.0, 0.0]), delta, voxel_size, origin, metrics
        )
        if failure:
            metrics["rejected_patches"] += 1
            mask[selected_ids[indices]] = False
            continue
        delta = corrected[:, 1] - points[:, 1]
        points = corrected
        updated[ids] = points
        metrics["replaced_patches"] += 1
        metrics["moved_vertices"] += int(np.count_nonzero(delta))
        metrics["replaced_area"] += float(_upward(points, local).sum() * 0.5)
    return updated, faces[original_mask], metrics
