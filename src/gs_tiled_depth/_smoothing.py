"""Parallel geometry checks for Taubin smoothing. Keep IEEE arithmetic for thin faces."""

import numpy as np
from numba import njit, prange

_MIN_AREA2 = (2e-12) ** 2


@njit(cache=True)
def usd_origin(vertices, origin, referenced):
    low = np.full(3, np.inf)
    high = np.full(3, -np.inf)
    for i in range(len(vertices)):
        if referenced is None or referenced[i]:
            for j in range(3):
                low[j] = min(low[j], vertices[i, j])
                high[j] = max(high[j], vertices[i, j])
    return ((low + origin) + (high + origin)) * 0.5


@njit(inline="always")
def _coordinate(value, origin, center, space):
    if space == 0:
        return value
    if space == 1:
        return np.float64(np.float32(value + origin))
    return np.float64(np.float32((value + origin) - center)) + center


@njit(inline="always")
def _edges(points, a, b, c, origin, center, space, j):
    base = _coordinate(points[a, j], origin[j], center[j], space)
    return (
        _coordinate(points[b, j], origin[j], center[j], space) - base,
        _coordinate(points[c, j], origin[j], center[j], space) - base,
    )


@njit
def _cross(points, a, b, c, origin, center, space):
    ux, vx = _edges(points, a, b, c, origin, center, space, 0)
    uy, vy = _edges(points, a, b, c, origin, center, space, 1)
    uz, vz = _edges(points, a, b, c, origin, center, space, 2)
    return (uy * vz - uz * vy, uz * vx - ux * vz, ux * vy - uy * vx)


@njit(inline="always")
def _dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


@njit(inline="always")
def _unsafe(new, prev, src):
    area = _dot(new, new)
    old = _dot(prev, prev)
    initial = _dot(src, src)
    valid = np.isfinite(initial) and initial > _MIN_AREA2
    was_valid = np.isfinite(old) and old > _MIN_AREA2
    return (
        not np.isfinite(area)
        or ((valid or was_valid) and area <= _MIN_AREA2)
        or (valid and (area < 0.15**2 * initial or _dot(new, src) <= 0))
        or (was_valid and _dot(new, prev) <= 0)
    )


@njit(cache=True, parallel=True)
def check_faces(faces, candidate, previous, source, origin, centers, changed, retry, recentered):
    # One byte per face avoids races between faces sharing a vertex.
    failures = np.empty(len(faces), np.uint8)
    for i in prange(len(faces)):
        a, b, c = faces[i]
        affected = not retry or changed[a] or changed[b] or changed[c]
        failure = 0
        # Local, float32 world, and recentered float32 USD respectively.
        # Even stationary faces need the USD check if its midpoint moved.
        if not affected and not recentered:
            failures[i] = 0
            continue
        for space in range(0 if affected else 2, 3):
            new = _cross(candidate, a, b, c, origin, centers[0], space)
            prev = _cross(previous, a, b, c, origin, centers[1], space)
            src = _cross(source, a, b, c, origin, centers[2], space)
            if _unsafe(new, prev, src):
                failure = 2 if space == 2 else 1
        failures[i] = failure
    return failures


@njit(cache=True, parallel=True)
def propose(vertices, indptr, indices, fixed, coefficient, scale, expand):
    """Accumulate neighbors in CSR order and apply the step without temporary arrays."""
    updated = np.empty_like(vertices)
    for i in prange(len(vertices)):
        if fixed[i]:
            for axis in range(3):
                updated[i, axis] = vertices[i, axis]
            continue
        start, end = indptr[i], indptr[i + 1]
        x = y = z = 0.0
        for k in range(start, end):
            j = indices[k]
            x += vertices[j, 0]
            y += vertices[j, 1]
            z += vertices[j, 2]
        total = (x, y, z)
        for axis in range(3):
            delta = coefficient * (total[axis] / (end - start) - vertices[i, axis])
            if expand:
                delta *= scale[i]
            updated[i, axis] = vertices[i, axis] + delta
    return updated


@njit(cache=True)
def packed_neighbors(keys, vertex_count, fixed, preserve_boundary):
    """Build sorted CSR rows directly from sorted, packed undirected edges."""
    offsets = np.zeros(vertex_count + 1, dtype=np.int64)
    for i in range(len(keys)):
        key = keys[i]
        if i and key == keys[i - 1]:
            continue
        a = np.int64(key >> 32)
        b = np.int64(key & 0xFFFFFFFF)
        if a >= vertex_count or b >= vertex_count:
            raise IndexError("Face vertex index out of range")
        offsets[a + 1] += 1
        if a != b:
            offsets[b + 1] += 1
        if preserve_boundary and (i + 1 == len(keys) or keys[i + 1] != key):
            fixed[a] = fixed[b] = True
    for i in range(vertex_count):
        offsets[i + 1] += offsets[i]
    neighbors = np.empty(offsets[-1], dtype=np.uint32)
    # Walk backwards using row ends as cursors. Smaller neighbors precede
    # larger ones in each row, preserving the previous CSR summation order.
    for i in range(len(keys) - 1, -1, -1):
        key = keys[i]
        if i and key == keys[i - 1]:
            continue
        a = np.int64(key >> 32)
        b = np.int64(key & 0xFFFFFFFF)
        offsets[a + 1] -= 1
        neighbors[offsets[a + 1]] = b
        if a != b:
            offsets[b + 1] -= 1
            neighbors[offsets[b + 1]] = a
    for i in range(vertex_count):
        offsets[i] = offsets[i + 1]
    offsets[-1] = len(neighbors)
    return offsets, neighbors
