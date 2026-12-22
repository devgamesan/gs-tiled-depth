"""Surface fitting utilities shared by floors, walls and ceilings."""

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components, dijkstra


def join_fragments(faces, vertices, labels, voxel_size, *, normal=None):
    """Group nearby coplanar islands for support tests without filling gaps."""
    from scipy.spatial import cKDTree

    count = labels.max() + 1
    if count == 1:
        return labels
    ids, first = np.unique(faces.ravel(), return_index=True)
    components = labels[first // 3]
    # Limit density before querying adjacent vertices on fine triangulations.
    points = vertices[ids]
    _, keep = np.unique(np.floor(points / (0.5 * voxel_size)), axis=0, return_index=True)
    pairs = cKDTree(points[keep]).query_pairs(1.5 * voxel_size, output_type="ndarray")
    a, b = components[keep][pairs].T
    cross = a != b
    if normal is not None:
        # Nearby parallel walls can be opposite sides of a thin partition.
        depth = points[keep] @ normal
        cross &= np.abs(depth[pairs[:, 0]] - depth[pairs[:, 1]]) <= 0.5 * voxel_size
    graph = csr_matrix((np.ones(cross.sum(), bool), (a[cross], b[cross])), shape=(count, count))
    return connected_components(graph, directed=False)[1][labels]


def _transition(points, faces, fixed, delta):
    """Blend height residuals near retained edges without smoothing the fitted grade."""
    if not fixed.any():
        return delta, fixed
    edges = np.concatenate([faces[:, [i, (i + 1) % 3]] for i in range(3)])
    a, b = edges.T
    length = np.maximum(np.linalg.norm(points[a] - points[b], axis=1), 1e-15)
    graph = csr_matrix((1.0 / length, (a, b)), shape=(len(points), len(points)))
    graph = graph + graph.T
    weight = np.asarray(graph.sum(axis=1)).ravel()
    safe_weight = np.where(weight > 0, weight, 1.0)
    # Extend the boundary's signed error over a few rings. The interior
    # stays exactly planar, so only those faces are eligible for collapse.
    residual = np.where(fixed, delta, 0.0)
    for _ in range(5):
        averaged = np.where(weight > 0, (graph @ residual) / safe_weight, 0.0)
        residual = np.where(fixed, delta, averaged)
    return delta - residual, fixed | (residual != 0)


def edge_height_limit(diff, voxel_size):
    """Maximum rise along an original edge in local Y-up coordinates."""
    run = np.hypot(diff[:, 0], diff[:, 2])
    return np.maximum(np.abs(diff[:, 1]), 0.15 * run) + np.minimum(0.08 * run, 0.1 * voxel_size)


def _limit_steps(points, faces, delta, voxel_size):
    """Reduce excessive new height differences while leaving existing steps intact."""
    edges = np.concatenate([faces[:, [i, (i + 1) % 3]] for i in range(3)])
    a, b = edges.T
    diff = points[a] - points[b]
    rise = diff[:, 1]
    limit = edge_height_limit(diff, voxel_size)
    if np.all(np.abs(rise + delta[a] - delta[b]) <= limit):
        return delta

    # A shortest path from a virtual source gives min_j(target[j] + path_cost).
    # Negating heights gives the opposite bound. Both envelopes and the
    # original surface obey every edge limit, so clamping cannot push a
    # violation onto the next ring. Fixed vertices stay at their target.
    unique, first = np.unique(np.sort(edges, axis=1), axis=0, return_index=True)
    size = len(points)
    rows = np.r_[unique[:, 0], np.full(size, size)]
    cols = np.r_[unique[:, 1], np.arange(size)]

    def envelope(target):
        low = target.min()
        weights = np.r_[limit[first], target - low]
        graph = csr_matrix((weights, (rows, cols)), shape=(size + 1, size + 1))
        return dijkstra(graph, directed=False, indices=size)[:size] + low

    height = points[:, 1]
    target = height + delta
    bounded = np.clip(height, envelope(target), -envelope(-target))
    change = bounded - height
    return np.where(np.abs(change - delta) < 1e-10 * voxel_size, delta, change)


def correct_surface(points, faces, fixed, direction, target, voxel_size, origin, metrics):
    """Correct along a unit direction, checking the result in mesh coordinates."""
    from .mesh_geometry import _face_geometry_arrays, _unsafe_plane_faces

    # Work in a local frame so edge limits apply equally to any orientation.
    tangent = np.cross(direction, np.eye(3)[np.argmin(abs(direction))])
    tangent /= np.linalg.norm(tangent)
    frame = np.column_stack((tangent, direction, np.cross(tangent, direction)))
    local = points @ frame
    change, protected = _transition(local, faces, fixed, target)
    # Snap small blending residuals back to the fitted target before edge limiting.
    snap = ~fixed & (np.abs(change - target) <= 0.04 * voxel_size)
    change[snap] = target[snap]
    protected[snap] = False
    limited = _limit_steps(
        local, faces, np.clip(change, -2 * voxel_size, 2 * voxel_size), voxel_size
    )
    reduced = limited != change
    metrics["limited_vertices"] = metrics.get("limited_vertices", 0) + int(reduced.sum())
    protected |= reduced
    source = _face_geometry_arrays(points, faces)
    rounded = (points + origin).astype(np.float32).astype(np.float64)
    rounded_source = _face_geometry_arrays(rounded, faces)
    for attempt in range(16):
        corrected = points + limited[:, None] * direction
        unsafe = _unsafe_plane_faces(*source, corrected, faces)
        if unsafe.any():
            if attempt == 15:
                return None, protected, "geometry"
            ids = np.unique(faces[unsafe])
            limited[ids] *= 0.5
        else:
            candidate = (corrected + origin).astype(np.float32).astype(np.float64)
            unsafe = _unsafe_plane_faces(*rounded_source, candidate, faces)
            if not unsafe.any():
                return corrected, protected, None
            # Pin only affected triangles and recheck the entire patch. An
            # unchanged triangle can already be degenerate at export precision.
            if attempt == 15 or unsafe.all():
                return None, protected, "float32"
            ids = np.unique(faces[unsafe])
            if not limited[ids].any():
                return corrected, protected, None
            limited[ids] = 0
        protected[ids] = True
        revised = _limit_steps(local, faces, limited, voxel_size)
        protected |= revised != limited
        limited = revised
