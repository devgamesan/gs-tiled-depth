"""Shared surface correction in coordinates with local depth along Y."""

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

from .surface_geometry import correct_surface, edge_height_limit

_TERRAIN_PLANE_TOLERANCE = 0.06  # Fraction of a voxel.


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


def replace_patches(
    vertices, faces, mask, normal, offset, voxel_size, *, origin=0, terrain_regions=None
):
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
        corrected, protected, failure = correct_surface(
            points, local, fixed, np.array([0.0, 1.0, 0.0]), delta, voxel_size, origin, metrics
        )
        if failure:
            metrics["rejected_patches"] += 1
            mask[selected_ids[indices]] = False
            continue
        if normal is None and terrain_regions is not None:
            near_limit = (
                abs(corrected[:, 1] - points[:, 1]) > (1 - _TERRAIN_PLANE_TOLERANCE) * voxel_size
            )
            corrected, fitted = fit_terrain_planes(
                corrected, local, protected | near_limit, voxel_size, origin, original=points
            )
            for rows, n, d in fitted:
                terrain_regions.append((selected_ids[indices[rows]], n, d))
        delta = corrected[:, 1] - points[:, 1]
        points = corrected
        updated[ids] = points
        metrics["replaced_patches"] += 1
        metrics["moved_vertices"] += int(np.count_nonzero(delta))
        metrics["replaced_area"] += float(_upward(points, local).sum() * 0.5)
    return updated, faces[original_mask], metrics


def fit_terrain_planes(points, faces, fixed, voxel_size, origin, *, original=None):
    """Fit the largest supported planar subsets of one corrected Y-up sheet."""
    from .floor_detection import _fit

    centers = points[faces].mean(axis=1)
    weights = _upward(points, faces)
    usage = np.bincount(faces.ravel(), minlength=len(points))
    target = np.zeros(len(points))
    regions = []
    pending = [np.arange(len(faces))]
    tolerance = _TERRAIN_PLANE_TOLERANCE * voxel_size
    while pending:
        ids = pending.pop()
        if len(ids) < 24 or weights[ids].sum() < 128 * voxel_size**2:
            continue
        samples = centers[ids]
        plane = _fit(samples, np.sqrt(weights[ids]))
        if plane is not None:
            normal, offset = plane
            vertices, inverse = np.unique(faces[ids], return_inverse=True)
            delta = -(points[vertices] @ normal + offset) / normal[1]
            inside = (abs(delta) <= tolerance)[inverse.reshape(-1, 3)].all(axis=1)
            if weights[ids[inside]].sum() >= 0.8 * weights[ids].sum():
                patch = ids[inside]
                # Preserve seams and outliers. No vertex can belong to two fits.
                counts = np.bincount(
                    inverse.reshape(-1, 3)[inside].ravel(), minlength=len(vertices)
                )
                free = (counts == usage[vertices]) & ~fixed[vertices]
                if free.any():
                    target[vertices[free]] = delta[free]
                    regions.append((patch, normal, offset))
                continue
        # Split only where a common plane fails, so large flat areas stay intact.
        axis = (0, 2)[np.argmax(np.ptp(samples[:, [0, 2]], axis=0))]
        mid = len(ids) // 2
        order = np.argpartition(samples[:, axis], mid)
        pending.extend((ids[order[:mid]], ids[order[mid:]]))
    if not regions:
        return points, []
    if original is not None:
        # Each endpoint can be pinned during geometry checks. Test the full
        # move and both one-sided moves against the original edge budget.
        for i in range(3):
            a, b = faces[:, i], faces[:, (i + 1) % 3]
            limit = edge_height_limit(original[a] - original[b], voxel_size)
            rise = points[a, 1] - points[b, 1]
            unsafe = (
                (abs(rise + target[a] - target[b]) > limit)
                | (abs(rise + target[a]) > limit)
                | (abs(rise - target[b]) > limit)
            )
            target[a[unsafe]] = 0
            target[b[unsafe]] = 0
    result, _, failure = correct_surface(
        points, faces, target == 0, np.array([0.0, 1.0, 0.0]), target, voxel_size, origin, {}
    )
    return (points, []) if failure else (result, regions)
