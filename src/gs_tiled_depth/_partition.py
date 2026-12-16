"""Reduce peak QEM memory by simplifying two spatial partitions sequentially."""

import numpy as np

from ._replay import protected_face_count
from ._simplification import topology_with_boundary


def _split(vertices, faces):
    # Sample centroids to avoid sorting or gathering the full mesh.
    centers = vertices[faces[::101] if len(faces) >= 1010 else faces].mean(axis=1)
    axis = np.ptp(centers, axis=0).argmax()
    cut = np.median(centers[:, axis])
    side = np.empty(len(faces), dtype=bool)
    for start in range(0, len(faces), 250_000):
        batch = faces[start : start + 250_000]
        side[start : start + len(batch)] = vertices[batch, axis].mean(axis=1) > cut
    return side


def _validate(vertices, before, points, triangles):
    boundary, edges, non_manifold, _ = before
    after, keys, count, duplicate = topology_with_boundary(triangles, len(points))
    if duplicate or count > non_manifold or not np.array_equal(edges, keys):
        return None
    if not np.array_equal(vertices[boundary], points[after]):
        return None
    return after


def _part(vertices, selected, ratio, conservative, offset, shared, log):
    from .meshops import _simplify_attempt

    used = np.zeros(len(vertices), dtype=bool)
    used[selected] = True
    ids = np.flatnonzero(used)
    mapping = np.cumsum(used, dtype=np.int32)
    faces = mapping[selected]
    faces -= 1
    del selected, mapping, used
    local = vertices[ids]
    before = topology_with_boundary(faces, len(local))
    boundary, edges, non_manifold, _ = before
    # A vertex-only connection can belong to both halves without lying on
    # an open edge. QEM cannot protect that connection with border pins.
    if np.any(shared[ids] & ~boundary):
        log("[simplification] shared vertex outside the protected boundary")
        return None
    minimum = protected_face_count(faces, boundary)
    target = max(4, int(len(faces) * ratio))
    agg = 7
    if conservative or minimum > target:
        target = max(target, round(len(faces) * 0.54), minimum)
        agg = 4
    if target >= len(faces):
        return vertices[:0], ids[faces], len(faces), 0

    points, triangles, restored, reason = _simplify_attempt(
        local,
        faces,
        target,
        True,
        {"boundary_edges": len(edges), "non_manifold_edges": non_manifold},
        boundary,
        local[boundary],
        agg,
    )
    if reason is not None:
        log(f"[simplification] rejected partition: {reason}")
        return None
    after = _validate(local, before, points, triangles)
    if after is None:
        return None
    # Both halves share the original IDs on the cut. Never weld by proximity.
    remap = np.empty(len(points), dtype=np.int64)
    remap[after] = ids[boundary]
    inner = points[~after]
    remap[~after] = np.arange(offset, offset + len(inner))
    return inner, remap[triangles], target, restored


def simplify_partitioned(vertices, faces, requested, metrics, log):
    """Try two boundary-preserving QEM passes, returning None for a full-mesh retry."""
    from .tile_mesh import _compact_vertices_in_place

    if len(faces) < 4 or max(len(vertices), len(faces)) > np.iinfo(np.int32).max:
        return None
    side = _split(vertices, faces)
    if not side.any() or side.all():
        return None
    before = topology_with_boundary(faces, len(vertices))
    boundary, edges, non_manifold, _ = before
    minimum = protected_face_count(faces, boundary)
    if minimum == len(faces):
        return None
    ratio = requested / len(faces)
    shared = np.zeros(len(vertices), dtype=bool)
    other = np.zeros_like(shared)
    for start in range(0, len(faces), 250_000):
        batch = slice(start, start + 250_000)
        shared[faces[batch][side[batch]]] = True
        other[faces[batch][~side[batch]]] = True
    shared &= other
    del other
    parts = []
    offset = len(vertices)
    for half in (False, True):
        part = _part(vertices, faces[side == half], ratio, minimum > requested, offset, shared, log)
        if part is None:
            return None
        parts.append(part)
        offset += len(part[0])
    left, right = parts
    triangles = np.concatenate((left[1], right[1]))
    if len(triangles) >= len(faces):
        return None
    target = left[2] + right[2]
    restored = left[3] + right[3]
    points = np.concatenate((vertices, left[0], right[0]))
    del left, right, part, parts, side, shared
    points = _compact_vertices_in_place(points, triangles)
    if _validate(vertices, before, points, triangles) is None:
        return None
    if metrics is not None:
        metrics.update(
            input_faces=len(faces),
            input_boundary_edges=len(edges),
            input_non_manifold_edges=non_manifold,
            preserve_border=True,
            requested_target_face_count=requested,
            applied_target_face_count=target,
            output_faces=len(triangles),
            retention=len(triangles) / len(faces),
            kept_input=False,
            attempts=[
                dict(
                    target_face_count=target,
                    result_faces=len(triangles),
                    restored_vertices=restored,
                    rejected=None,
                )
            ],
        )
    return points, triangles
