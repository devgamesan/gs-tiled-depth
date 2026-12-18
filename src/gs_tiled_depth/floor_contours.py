"""Join facing open floor contours in their common tangent plane."""

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree


def _chains(vertices, ends, labels):
    """Trace directed boundary runs, stopping at branches and sharp turns."""
    start, stop = ends.T
    incoming = np.bincount(stop, minlength=len(vertices))
    outgoing = np.bincount(start, minlength=len(vertices))
    lookup = {v: i for i, v in enumerate(start)}
    steps = vertices[stop] - vertices[start]
    lengths = np.linalg.norm(steps, axis=1)
    directions = steps / np.maximum(lengths[:, None], 1e-15)
    successor = {}
    for i, v in enumerate(stop):
        if incoming[v] == outgoing[v] == 1:
            j = lookup[v]
            if labels[i] == labels[j] and directions[i] @ directions[j] >= 0.85:
                successor[i] = j
    # Closed contours without a corner do not define a strip direction.
    for first in sorted(set(range(len(ends))) - set(successor.values())):
        run = [start[first], stop[first]]
        edge = first
        while edge in successor:
            edge = successor[edge]
            run.append(stop[edge])
        if run[0] != run[-1]:
            yield first, np.asarray(run)


def _strip(vertices, left, right, normal, voxel, origin):
    """Walk two monotone projected polylines without discarding any seam vertices."""
    base = vertices[left[0]]
    tangent = vertices[left[-1]] - base
    tangent -= normal * (normal @ tangent)
    length = np.linalg.norm(tangent)
    if length < 0.1 * voxel:
        return
    tangent /= length
    frame = np.column_stack((tangent, np.cross(normal, tangent)))
    a = (vertices[left] - base) @ frame
    b = (vertices[right] - base) @ frame
    if np.any(np.diff(a[:, 0]) <= 0) or np.any(np.diff(b[:, 0]) <= 0):
        return
    # Check widths at every breakpoint and sample long edges at half-voxel intervals.
    knots = np.unique(
        np.r_[a[:, 0], b[:, 0], np.linspace(0, length, 1 + int(np.ceil(2 * length / voxel)))]
    )

    def interpolate(line):
        return np.column_stack([np.interp(knots, line[:, 0], col) for col in line.T])

    baseline = interpolate(a)
    width = interpolate(b) - baseline
    if (width[:, 1] < 0.1 * voxel).any() or (np.linalg.norm(width, axis=1) > 2 * voxel).any():
        return
    if (abs(width[:, 0]) > 0.4 * width[:, 1]).any():
        return
    # Order triangles by projected distance along the contour.
    i = j = 0
    triangles = []
    for advance in np.argsort(np.r_[a[1:, 0], b[1:, 0]], kind="stable"):
        if advance < len(a) - 1:
            triangles.append((left[i], left[i + 1], right[j]))
            i += 1
        else:
            triangles.append((left[i], right[j + 1], right[j]))
            j += 1
    cap = np.asarray(triangles)
    for coords in (vertices[cap], (vertices[cap] + origin).astype(np.float32)):
        p, q, s = coords.transpose(1, 0, 2)
        cross = np.cross(q - p, s - p)
        if np.any(cross @ normal <= 0.99 * np.linalg.norm(cross, axis=1)):
            return
    # Interior sections only. Reject missing evidence anywhere along the run.
    t = np.array([0.25, 0.5, 0.75])[:, None]
    margin = 0.1 * min(length, voxel)
    interior = (knots > margin) & (knots < length - margin)
    sections = baseline[interior, None] + t * width[interior, None]
    if not len(sections):
        sections = (baseline.mean(0) + t * width.mean(0))[None]
    samples = base + sections.reshape(-1, 2) @ frame.T
    return cap, samples


def bridges(vertices, faces, regions, voxel, origin, metrics):
    from .mesh_topology import _boundary_edges

    if not regions:
        return
    patch = np.concatenate([faces[ids] for ids, _, _ in regions])
    if not len(patch):
        return
    ids, local = np.unique(patch, return_inverse=True)
    local = local.reshape(-1, 3)
    edges = np.vstack([local[:, [i, (i + 1) % 3]] for i in range(3)])
    lo, hi = np.sort(edges, axis=1).T
    _, first, counts = np.unique(lo * len(ids) + hi, return_index=True, return_counts=True)
    boundary = first[counts == 1]
    # A region boundary can lie inside the mesh. Only use actual open edges.
    rim = np.zeros(len(vertices), bool)
    rim[ids[edges[boundary]]] = True
    incident = faces[rim[faces].sum(axis=1) >= 2]
    open_edges = _boundary_edges(incident)
    keys = open_edges[:, 0] * len(vertices) + open_edges[:, 1]
    boundary = boundary[np.isin(ids[lo[boundary]] * len(vertices) + ids[hi[boundary]], keys)]
    metrics["open_edges"] = len(boundary)
    if not len(boundary):
        return
    graph = csr_matrix((np.ones(len(edges), bool), (lo, hi)), shape=(len(ids), len(ids)))
    _, component = connected_components(graph, directed=False)
    ends = edges[boundary]
    labels = np.repeat(np.arange(len(regions)), [len(r[0]) for r in regions])[boundary % len(patch)]
    runs = list(_chains(vertices[ids], ends, labels))
    metrics["contours"] = len(runs)
    if not runs:
        return
    starts = vertices[ids[[run[0] for _, run in runs]]]
    stops = vertices[ids[[run[-1] for _, run in runs]]]
    neighbors = cKDTree(stops).query_ball_point(starts, 2 * voxel)
    for i, (first, run) in enumerate(runs):
        for j in neighbors[i]:
            if j <= i or np.linalg.norm(stops[i] - starts[j]) > 2 * voxel:
                continue
            second, other = runs[j]
            if component[run[0]] == component[other[0]]:
                continue
            metrics["nearby_contours"] += 1
            _, n, d = regions[labels[first]]
            _, m, e = regions[labels[second]]
            if n @ m < np.cos(np.deg2rad(1)):
                continue
            left, right = ids[run[::-1]], ids[other]
            ring = vertices[np.r_[left, right[::-1]]]
            if max(abs(ring @ n + d).max(), abs(ring @ m + e).max()) > 0.06 * voxel:
                continue
            metrics["coplanar_contours"] += 1
            normal = (n + m) / np.linalg.norm(n + m)
            result = _strip(vertices, left, right, normal, voxel, origin)
            if result is not None:
                cap, samples = result
                yield cap, normal, ring, samples, (i, j)
