"""Shared surface correction in coordinates with local depth along Y."""

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

from .mesh_topology import _boundary_edges
from .surface_geometry import correct_surface, edge_height_limit

_TERRAIN_PLANE_TOLERANCE = 0.06  # Fraction of a voxel.


def _upward(points, faces):
    a, b, c = points[faces].transpose(1, 0, 2)
    return np.cross(b - a, c - a)[:, 1]


def _unsafe_faces(vertices, selected):
    """Keep problematic triangles and their vertices untouched, not whole rooms."""
    from .mesh_topology import _sorted_edge_keys_and_indices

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
    original_selected = faces[mask]
    if not len(original_selected):
        return vertices, original_selected, metrics
    unsafe = _unsafe_faces(vertices, original_selected)
    if unsafe.any():
        preserved = original_selected[unsafe]
        metrics["excluded_faces"] = len(preserved)
        mask[mask] = ~unsafe
        selected = original_selected[~unsafe]
        if not len(selected):
            metrics["rejected_patches"] += 1
            return vertices, preserved, metrics
    else:
        selected = original_selected
    shared = np.zeros(len(vertices), dtype=bool)
    shared[faces[~mask]] = True
    # Group by shared vertices using local vertex indices so graph stays O(|selected|).
    _, sel_inv = np.unique(selected, return_inverse=True)
    sel_local = sel_inv.reshape(-1, 3)
    n_sel_verts = int(sel_local.max()) + 1
    graph = csr_matrix(
        (
            np.ones(2 * len(sel_local), dtype=bool),
            (sel_local[:, :2].ravel(), sel_local[:, 1:].ravel()),
        ),
        shape=(n_sel_verts, n_sel_verts),
    )
    _, labels = connected_components(graph, directed=False)
    groups = labels[sel_local[:, 0]]
    del graph, labels, sel_inv, sel_local
    order = np.argsort(groups, kind="stable")
    cuts = np.flatnonzero(np.diff(groups[order])) + 1
    updated = vertices.copy()
    selected_ids = np.flatnonzero(mask)
    for indices in np.split(order, cuts):
        patch = selected[indices]
        ids, inverse = np.unique(patch, return_inverse=True)
        local = inverse.reshape(-1, 3)
        fixed = shared[ids]
        boundary = _boundary_edges(local)
        if len(boundary):
            fixed[boundary.ravel()] = True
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
                corrected,
                local,
                protected | near_limit,
                voxel_size,
                origin,
                original=points,
                metrics=metrics,
            )
            for rows, n, d in fitted:
                terrain_regions.append((selected_ids[indices[rows]], n, d))
        delta = corrected[:, 1] - points[:, 1]
        points = corrected
        updated[ids] = points
        metrics["replaced_patches"] += 1
        metrics["moved_vertices"] += int(np.count_nonzero(delta))
        metrics["replaced_area"] += float(_upward(points, local).sum() * 0.5)
    return updated, original_selected, metrics


def fit_terrain_planes(points, faces, fixed, voxel_size, origin, *, original=None, metrics=None):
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
                    regions.append((patch, normal, offset))
                continue
        # Split only where a common plane fails, so large flat areas stay intact.
        axis = (0, 2)[np.argmax(np.ptp(samples[:, [0, 2]], axis=0))]
        mid = len(ids) // 2
        order = np.argpartition(samples[:, axis], mid)
        pending.extend((ids[order[:mid]], ids[order[mid:]]))
    if not regions:
        return points, []
    count = len(regions)
    regions = merge_terrain_planes(points, faces, regions, voxel_size)
    if metrics is not None:
        metrics["merged_local_planes"] = (
            metrics.get("merged_local_planes", 0) + count - len(regions)
        )
    for patch, normal, offset in regions:
        vertices, counts = np.unique(faces[patch], return_counts=True)
        ids = vertices[(counts == usage[vertices]) & ~fixed[vertices]]
        target[ids] = -(points[ids] @ normal + offset) / normal[1]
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


def merge_terrain_planes(points, faces, regions, voxel_size):
    """Refit edge-connected patches, checking both sides of each seam."""
    import trimesh

    from .floor_detection import _fit

    if len(regions) < 2:
        return regions
    owner = np.full(len(faces), -1, dtype=int)
    for label, (ids, _, _) in enumerate(regions):
        owner[ids] = label
    pairs, edges = trimesh.graph.face_adjacency(faces=faces, return_edges=True)
    labels = np.sort(owner[pairs], axis=1)
    valid = (labels[:, 0] >= 0) & (labels[:, 0] != labels[:, 1])
    labels, edges, pairs = labels[valid], edges[valid], pairs[valid]
    if not len(edges):
        return regions
    keys = labels[:, 0] * len(regions) + labels[:, 1]
    order = np.argsort(keys)
    seams = np.split(order, np.flatnonzero(np.diff(keys[order])) + 1)
    joined = np.zeros(len(faces), dtype=bool)
    planes = list(regions)
    groups = np.arange(len(planes))
    usage = np.bincount(faces.ravel(), minlength=len(points))
    area = _upward(points, faces)
    centers = points[faces].mean(axis=1)
    tolerance = _TERRAIN_PLANE_TOLERANCE * voxel_size

    def interior_count(ids):
        vertices, counts = np.unique(faces[ids], return_counts=True)
        return np.count_nonzero(counts == usage[vertices])

    # Prefer longer contacts. Always test the current combined fits, so
    # successive merges cannot follow a bend without checking the full span.
    for seam in sorted(seams, key=len, reverse=True):
        i, j = groups[labels[seam[0]]]
        if i == j:
            continue
        left, a, da = planes[i]
        right, b, db = planes[j]
        if a @ b < np.cos(np.deg2rad(1)):
            continue
        # A previous union may have extended this contact onto another edge.
        first, second = groups[labels].T
        contact = ((first == i) & (second == j)) | ((first == j) & (second == i))
        if (owner[pairs[contact]] < 0).any():
            continue
        border = points[np.unique(edges[contact])]
        gap = (border @ a + da) / a[1] - (border @ b + db) / b[1]
        if np.max(abs(gap)) > tolerance:
            continue
        ids = np.concatenate((left, right))
        model = _fit(centers[ids], np.sqrt(area[ids]))
        if model is None:
            continue
        n, d = model
        error = abs(points[faces[ids]] @ n + d) / n[1]
        inside = error.max(axis=1) <= tolerance
        if not inside.all():
            # Leave outlying fringe triangles unchanged. Never trim a shared
            # seam or trade a large existing interior for smaller fragments.
            excluded = ids[~inside]
            if joined[excluded].any() or np.isin(excluded, pairs[contact]).any():
                continue
            if any(
                area[part[keep]].sum() < 0.9 * area[part].sum()
                for part, keep in ((left, inside[: len(left)]), (right, inside[len(left) :]))
            ):
                continue
            ids = ids[inside]
            if interior_count(ids) <= interior_count(left) + interior_count(right):
                continue
            owner[excluded] = -1
        joined[pairs[contact]] = True
        groups[groups == j] = i
        planes[i] = (ids, n, d)
    return [planes[i] for i in np.unique(groups)]
