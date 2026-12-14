"""Replace supported Y-up floor patches without moving obstacle vertices."""

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components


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


def _transition(points, faces, fixed, delta):
    """Blend height residuals near retained edges without smoothing the fitted grade."""
    if not fixed.any():
        return delta, fixed
    edges = np.concatenate([faces[:, [i, (i + 1) % 3]] for i in range(3)])
    a, b = edges.T
    length = np.linalg.norm(points[a] - points[b], axis=1)
    graph = csr_matrix((1.0 / length, (a, b)), shape=(len(points), len(points)))
    graph = graph + graph.T
    weight = np.asarray(graph.sum(axis=1)).ravel()
    # Extend the boundary's signed error over a few rings. The interior
    # stays exactly planar, so only those faces are eligible for collapse.
    residual = np.where(fixed, delta, 0.0)
    for _ in range(5):
        residual = np.where(fixed, delta, (graph @ residual) / weight)
    return delta - residual, fixed | (residual != 0)


def replace_patches(vertices, faces, mask, normal, offset, voxel_size):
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
        delta = -(points @ normal + offset) / normal[1]
        if fixed.all():
            metrics["rejected_patches"] += 1
            output.append(patch)
            continue

        delta, fixed = _transition(points, local, fixed, delta)
        points[:, 1] += delta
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
        result = _remesh(candidate, source, fixed, normal, offset)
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
