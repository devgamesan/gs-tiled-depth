"""Reduce peak QEM memory by simplifying spatial partitions sequentially."""

import gc

import numpy as np

from ._replay import _used_indices, protected_face_count
from ._simplification import topology_with_boundary

_MAX_PART_FACES = 25_000_000
_MAX_PARTITION_DEPTH = 2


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


def _validate(vertices, before, points, triangles, *, boundary_points=None):
    boundary, edges, non_manifold, _ = before
    after, keys, count, duplicate = topology_with_boundary(triangles, len(points))
    if duplicate or count > non_manifold or not np.array_equal(edges, keys):
        return None
    expected = vertices[boundary] if boundary_points is None else boundary_points
    if not np.array_equal(expected, points[after]):
        return None
    return after


def _part(vertices, source, mask, used, ratio, conservative, offset, shared, log, depth=0):
    from .mesh_simplification import _simplify_attempt

    ids = _used_indices(used, np.int32)
    mapping = np.cumsum(used, dtype=np.int32)
    mapping -= 1
    faces = np.empty((np.count_nonzero(mask), 3), dtype=np.int32)
    cursor = 0
    for start in range(0, len(source), 250_000):
        batch = slice(start, start + 250_000)
        selected = source[batch][mask[batch]]
        faces[cursor : cursor + len(selected)] = mapping[selected]
        cursor += len(selected)
    del selected, mapping, mask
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

    if len(faces) > _MAX_PART_FACES and depth < _MAX_PARTITION_DEPTH:
        sub = simplify_partitioned(local, faces, target, None, log, before, depth=depth + 1)
        if sub is not None:
            sub_points, sub_triangles = sub
            after = _validate(local, before, sub_points, sub_triangles)
            if after is not None:
                inner, remapped = _remap_boundary(
                    sub_points, sub_triangles, after, ids[boundary], offset
                )
                return inner, remapped, target, 0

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
    if reason is not None or points is None:
        log(f"[simplification] rejected partition: {reason}")
        return None
    after = _validate(local, before, points, triangles)
    if after is None:
        return None
    inner, remapped = _remap_boundary(points, triangles, after, ids[boundary], offset)
    return inner, remapped, target, restored


def _remap_boundary(points, triangles, after, boundary_ids, offset):
    # Both halves share the original IDs on the cut. Never weld by proximity.
    inner = points[~after]
    # Temporary IDs include unused originals until the two halves are merged.
    dtype = np.int32 if offset + len(inner) <= np.iinfo(np.int32).max else np.int64
    remap = np.empty(len(points), dtype=dtype)
    remap[after] = boundary_ids
    remap[~after] = np.arange(offset, offset + len(inner), dtype=dtype)
    return inner, remap[triangles]


def _merge(vertices, left, right):
    """Gather only referenced points in original, left, right order."""
    sources = (vertices, left[0], right[0])
    used = np.zeros(sum(map(len, sources)), dtype=bool)
    used[left[1]] = True
    used[right[1]] = True
    count = np.count_nonzero(used)
    if count > np.iinfo(np.int32).max:
        return None
    points = np.empty((count, 3), dtype=np.result_type(*sources))
    start = cursor = 0
    for source in sources:
        for i in range(0, len(source), 250_000):
            batch = source[i : i + 250_000]
            mask = used[start : start + len(batch)]
            stop = cursor + np.count_nonzero(mask)
            points[cursor:stop] = batch[mask]
            start += len(batch)
            cursor = stop
    # Only store the IDs that survive compaction, in the same order as points.
    dtype = np.int32 if len(used) <= np.iinfo(np.int32).max else np.int64
    retained = _used_indices(used, dtype)
    del used
    triangles = np.empty((len(left[1]) + len(right[1]), 3), dtype=np.int32)
    cursor = 0
    for faces in (left[1], right[1]):
        for i in range(0, len(faces), 250_000):
            batch = faces[i : i + 250_000]
            triangles[cursor : cursor + len(batch)] = np.searchsorted(retained, batch)
            cursor += len(batch)
    return points, triangles


def simplify_partitioned(vertices, faces, requested, metrics, log, before, depth=0):
    """Try boundary-preserving QEM passes, returning None for a full-mesh retry."""
    from .mesh_simplification import _trim_free_heap_pages

    if len(faces) < 4 or max(len(vertices), len(faces)) > np.iinfo(np.int32).max:
        return None
    side = _split(vertices, faces)
    if not side.any() or side.all():
        return None
    boundary, edges, non_manifold, _ = before
    minimum = protected_face_count(faces, boundary)
    if minimum == len(faces):
        return None
    ratio = requested / len(faces)
    left_used = np.zeros(len(vertices), dtype=bool)
    right_used = np.zeros_like(left_used)
    for start in range(0, len(faces), 250_000):
        batch = slice(start, start + 250_000)
        right_used[faces[batch][side[batch]]] = True
        left_used[faces[batch][~side[batch]]] = True
    shared = left_used & right_used
    parts = []
    offset = len(vertices)
    for half, used in enumerate((left_used, right_used)):
        part = _part(
            vertices,
            faces,
            side if half else ~side,
            used,
            ratio,
            minimum > requested,
            offset,
            shared,
            log,
            depth=depth,
        )
        gc.collect()
        _trim_free_heap_pages()
        if part is None:
            return None
        parts.append(part)
        offset += len(part[0])
    left, right = parts
    del side, shared, used, left_used, right_used
    if len(left[1]) + len(right[1]) >= len(faces):
        return None
    target = left[2] + right[2]
    restored = left[3] + right[3]
    merged = _merge(vertices, left, right)
    if merged is None:
        return None
    points, triangles = merged
    del left, right, part, parts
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
