"""Triangulate connected planar interiors while preserving shared contour edges."""

from typing import Any

import mapbox_earcut
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

from .mesh_topology import _face_adjacency_pairs, _FaceProtection


def _cross(a, b):
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def _triangulate(points, faces, normal, shared, origin):
    from .mesh_topology import _boundary_edges, _boundary_loops

    boundary, topology = _boundary_edges(faces, return_topology=True)
    if not len(boundary) or topology["non_manifold_edges"]:
        return None
    rings = [np.asarray(r) for r in _boundary_loops(faces)]
    if not rings or sum(map(len, rings)) != len(boundary):
        return None
    # Interior vertices cannot be removed if a different patch also uses them.
    on_border = np.zeros(len(points), bool)
    on_border[boundary] = True
    if (shared & ~on_border).any():
        return None
    u = np.cross(normal, np.eye(3)[np.argmin(abs(normal))])
    u /= np.linalg.norm(u)
    frame = np.column_stack((u, np.cross(normal, u)))
    xy = (points - points[0]) @ frame
    a, b, c = xy[faces].transpose(1, 0, 2)
    area = _cross(b - a, c - a)
    sign = np.sign(area[0])
    if np.any(area * sign <= 2e-12):
        return None
    rings.sort(key=lambda r: -abs(_cross(xy[r], np.roll(xy[r], -1, axis=0)).sum()))
    reduced = []
    for index, ring in enumerate(rings):
        q = xy[ring]
        nxt = np.roll(q, -1, axis=0)
        if (_cross(q, nxt).sum() * sign > 0) != (index == 0):
            return None
        # Only simplify collinear contour edges with no incident external surface.
        left = q - np.roll(q, 1, axis=0)
        right = nxt - q
        straight = (
            np.abs(_cross(left, right))
            <= 1e-10 * np.linalg.norm(left, axis=1) * np.linalg.norm(right, axis=1)
        ) & ((left * right).sum(1) > 0)
        ring = ring[~straight | shared[ring]]
        if len(ring) < 3:
            return None
        reduced.append(ring)
    ids = np.concatenate(reduced)
    ends = np.cumsum([len(r) for r in reduced], dtype=np.uint32)
    try:
        result = ids[mapbox_earcut.triangulate_float64(xy[ids], ends)].reshape(-1, 3)
    except (ValueError, RuntimeError):
        return None
    if len(result) >= len(faces) or len(result) != len(ids) + 2 * len(reduced) - 4:
        return None
    if sign < 0:
        result = result[:, ::-1]
    # Area and directed boundary must agree, including every hole and seam.
    a, b, c = xy[result].transpose(1, 0, 2)
    signed = _cross(b - a, c - a)
    if np.any(signed * sign <= 2e-12) or not np.isclose(
        signed.sum(), area.sum(), rtol=1e-8, atol=1e-12
    ):
        return None
    rounded = (points + origin).astype(np.float32).astype(float) @ frame
    a, b, c = rounded[result].transpose(1, 0, 2)
    if np.any(_cross(b - a, c - a) * sign <= 2e-12):
        return None
    edges = np.concatenate([result[:, [i, (i + 1) % 3]] for i in range(3)])
    keys = edges[:, 0] * len(points) + edges[:, 1]
    if len(np.unique(keys)) != len(keys):
        return None
    external = ~np.isin(edges[:, 1] * len(points) + edges[:, 0], keys)
    expected = np.concatenate([r * len(points) + np.roll(r, -1) for r in reduced])
    if not np.array_equal(np.sort(keys[external]), np.sort(expected)):
        return None
    return result


def rebuild_planes(
    vertices,
    faces,
    regions,
    voxel_size,
    origin,
    *,
    bridge_faces=0,
    face_labels: np.ndarray | None = None,
    face_protection: _FaceProtection | None = None,
):
    """Combine adjacent coplanar faces, then rebuild each safe component separately."""
    metrics: dict[str, Any] = dict(rebuilt=0, skipped=0, removed_faces=0)
    active = np.zeros(len(faces), bool)
    # Only use the strictly planar interior. Blended margins and curved
    # terrain stay in the original mesh and constrain the new triangulation.
    for ids, normal, offset in regions:
        residual = vertices[faces[ids]] @ normal + offset
        active[ids[np.max(np.abs(residual), axis=1) <= 1e-5 * voxel_size]] = True
    if bridge_faces:
        # Include appended links in the same coplanarity and contour checks.
        active[-bridge_faces:] = True
    ids = np.flatnonzero(active)
    if not len(ids):
        return faces, metrics
    selected = faces[ids]
    a, b, c = vertices[selected].transpose(1, 0, 2)
    normals = np.cross(b - a, c - a)
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-30)
    pairs = _face_adjacency_pairs(selected, len(vertices))
    i, j = pairs.T
    same = np.sum(normals[i] * normals[j], axis=1) > 1 - 1e-10
    graph = csr_matrix((np.ones(same.sum(), bool), (i[same], j[same])), shape=(len(ids), len(ids)))
    _, labels = connected_components(graph, directed=False)
    order = np.argsort(labels)
    counts = np.bincount(labels)
    bounds = np.r_[0, np.cumsum(counts)]
    usage = np.bincount(faces.ravel(), minlength=len(vertices))
    keep = np.ones(len(faces), bool)
    additions = []
    addition_labels: list[np.ndarray] = []
    areas = []
    for group in np.flatnonzero(counts >= 4):
        rows = order[bounds[group] : bounds[group + 1]]
        patch = selected[rows]
        used, inv, local_counts = np.unique(patch, return_inverse=True, return_counts=True)
        local = inv.reshape(-1, 3)
        normal = normals[rows[0]]
        points = vertices[used]
        result = None
        if np.ptp((points - points[0]) @ normal) <= 1e-4 * voxel_size:
            result = _triangulate(points, local, normal, usage[used] != local_counts, origin)
        if result is None:
            metrics["skipped"] += 1
            continue
        additions.append(used[result])
        if face_labels is not None:
            src_labels = face_labels[ids[rows]]
            pos = src_labels[src_labels >= 0]
            if len(pos):
                uniq, cnts = np.unique(pos, return_counts=True)
                lbl = uniq[int(np.argmax(cnts))]
            else:
                lbl = -1
            addition_labels.append(np.full(len(result), lbl, dtype=face_labels.dtype))
        a, b, c = points[result].transpose(1, 0, 2)
        areas.append(float(np.linalg.norm(np.cross(b - a, c - a), axis=1).sum() / 2))
        keep[ids[rows]] = False
    if not additions:
        return faces, metrics
    rebuilt = np.vstack([faces[keep], *additions])
    from .mesh_topology import edge_topology_counts

    before = edge_topology_counts(faces, len(vertices))
    after = edge_topology_counts(rebuilt, len(vertices))
    if any(after[k] > before[k] for k in before):
        metrics["skipped"] += len(additions)
        return faces, metrics
    metrics.update(
        rebuilt_area=sum(areas),
        largest_area=max(areas),
        rebuilt=len(additions),
        removed_faces=len(faces) - len(rebuilt),
    )
    if face_labels is not None:
        metrics["_remapped_face_labels"] = np.concatenate([face_labels[keep], *addition_labels])
    if face_protection is not None:
        face_protection.add_faces(sum(map(len, additions)), keep=keep)
    return rebuilt, metrics
