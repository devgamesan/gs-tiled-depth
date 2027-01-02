"""Parallel geometry checks for Taubin smoothing. Keep IEEE arithmetic for thin faces."""

import numpy as np
from numba import njit, prange

_MIN_AREA2 = (2e-12) ** 2
_COS_45 = float(np.sqrt(0.5))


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
def _vertex_digest(vertices):
    """Compute a fast order-sensitive 128-bit digest matching float equality (+0.0 == -0.0)."""
    bits = vertices.view(np.uint64).ravel()
    h1 = np.uint64(0x9E3779B97F4A7C15)
    h2 = np.uint64(0xBF58476D1CE4E5B9)
    for i in range(len(bits)):
        v = bits[i]
        # Canonicalize -0.0 to +0.0 to match numpy array_equal.
        if v == np.uint64(0x8000000000000000):
            v = np.uint64(0)
        z = v + np.uint64(i) * np.uint64(0x9E3779B97F4A7C15)
        z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        z = z ^ (z >> np.uint64(31))
        h1 ^= z
        h2 = h2 * np.uint64(0x100000001B3) + z
    return h1, h2


@njit(cache=True, parallel=True)
def propose_into(vertices, out, indptr, indices, fixed, coefficient, scale, expand):
    """Accumulate neighbors in CSR order into a pre-allocated output buffer."""
    for i in prange(len(vertices)):
        if fixed[i]:
            for axis in range(3):
                out[i, axis] = vertices[i, axis]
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
            out[i, axis] = vertices[i, axis] + delta
    return out


@njit(inline="always")
def _is_sharp_pair(vertices, faces, f0, f1):
    a0, b0, c0 = faces[f0, 0], faces[f0, 1], faces[f0, 2]
    u0x = vertices[b0, 0] - vertices[a0, 0]
    u0y = vertices[b0, 1] - vertices[a0, 1]
    u0z = vertices[b0, 2] - vertices[a0, 2]
    v0x = vertices[c0, 0] - vertices[a0, 0]
    v0y = vertices[c0, 1] - vertices[a0, 1]
    v0z = vertices[c0, 2] - vertices[a0, 2]
    n0x = u0y * v0z - u0z * v0y
    n0y = u0z * v0x - u0x * v0z
    n0z = u0x * v0y - u0y * v0x
    d0 = np.sqrt(n0x * n0x + n0y * n0y + n0z * n0z)
    if d0 * 0.5 <= 0.0:
        return False

    a1, b1, c1 = faces[f1, 0], faces[f1, 1], faces[f1, 2]
    u1x = vertices[b1, 0] - vertices[a1, 0]
    u1y = vertices[b1, 1] - vertices[a1, 1]
    u1z = vertices[b1, 2] - vertices[a1, 2]
    v1x = vertices[c1, 0] - vertices[a1, 0]
    v1y = vertices[c1, 1] - vertices[a1, 1]
    v1z = vertices[c1, 2] - vertices[a1, 2]
    n1x = u1y * v1z - u1z * v1y
    n1y = u1z * v1x - u1x * v1z
    n1z = u1x * v1y - u1y * v1x
    d1 = np.sqrt(n1x * n1x + n1y * n1y + n1z * n1z)
    if d1 * 0.5 <= 0.0:
        return False

    inv0 = 1.0 / max(d0, 1e-30)
    inv1 = 1.0 / max(d1, 1e-30)
    dot = (n0x * n1x + n0y * n1y + n0z * n1z) * inv0 * inv1
    return dot <= _COS_45


@njit(cache=True, nogil=True)
def _smoothing_build_buckets_and_degrees(vertices, faces, vertex_count, fixed, preserve_boundary):
    face_count = len(faces)
    first = np.full(vertex_count, -1, dtype=np.int32)
    second = np.full(vertex_count, -1, dtype=np.int32)
    records = np.empty((face_count, 4), dtype=np.int32)
    for i in range(face_count):
        a = np.int32(faces[i, 0])
        b = np.int32(faces[i, 1])
        c = np.int32(faces[i, 2])
        if a > b:
            a, b = b, a
        if b > c:
            b, c = c, b
        if a > b:
            a, b = b, a
        records[i, 0] = b
        records[i, 1] = c
        records[i, 2] = first[a]
        records[i, 3] = second[b]
        first[a] = np.int32(i)
        second[b] = np.int32(i)

    # Pass 1: count unique edges per vertex, mark boundary edges and sharp creases.
    state = np.zeros(vertex_count, dtype=np.int8)
    first_face = np.full(vertex_count, -1, dtype=np.int32)
    second_face = np.full(vertex_count, -1, dtype=np.int32)
    deg = np.zeros(vertex_count, dtype=np.int32)
    for low in range(vertex_count):
        if first[low] < 0 and second[low] < 0:
            continue
        i = second[low]
        while i >= 0:
            h = records[i, 1]
            s = state[h]
            if s == 0:
                state[h] = 1
                first_face[h] = i
                deg[low] += 1
                deg[h] += 1
            elif s == 1:
                state[h] = 2
                second_face[h] = i
            elif s == 2:
                state[h] = 3
            i = records[i, 3]
        i = first[low]
        while i >= 0:
            b = records[i, 0]
            s = state[b]
            if s == 0:
                state[b] = 1
                first_face[b] = i
                deg[low] += 1
                deg[b] += 1
            elif s == 1:
                state[b] = 2
                second_face[b] = i
            elif s == 2:
                state[b] = 3
            c = records[i, 1]
            s = state[c]
            if s == 0:
                state[c] = 1
                first_face[c] = i
                deg[low] += 1
                deg[c] += 1
            elif s == 1:
                state[c] = 2
                second_face[c] = i
            elif s == 2:
                state[c] = 3
            i = records[i, 2]
        # Process each unique edge once and reset scratch state.
        i = second[low]
        while i >= 0:
            h = records[i, 1]
            s = state[h]
            if s != 0:
                if s == 1 and preserve_boundary:
                    fixed[low] = True
                    fixed[h] = True
                elif s == 2:
                    f0 = first_face[h]
                    f1 = second_face[h]
                    if f0 != f1 and _is_sharp_pair(vertices, faces, f0, f1):
                        fixed[low] = True
                        fixed[h] = True
                state[h] = 0
                first_face[h] = -1
                second_face[h] = -1
            i = records[i, 3]
        i = first[low]
        while i >= 0:
            b = records[i, 0]
            s = state[b]
            if s != 0:
                if s == 1 and preserve_boundary:
                    fixed[low] = True
                    fixed[b] = True
                elif s == 2:
                    f0 = first_face[b]
                    f1 = second_face[b]
                    if f0 != f1 and _is_sharp_pair(vertices, faces, f0, f1):
                        fixed[low] = True
                        fixed[b] = True
                state[b] = 0
                first_face[b] = -1
                second_face[b] = -1
            c = records[i, 1]
            s = state[c]
            if s != 0:
                if s == 1 and preserve_boundary:
                    fixed[low] = True
                    fixed[c] = True
                elif s == 2:
                    f0 = first_face[c]
                    f1 = second_face[c]
                    if f0 != f1 and _is_sharp_pair(vertices, faces, f0, f1):
                        fixed[low] = True
                        fixed[c] = True
                state[c] = 0
                first_face[c] = -1
                second_face[c] = -1
            i = records[i, 2]
    return first, second, records, state, deg


@njit(cache=True, nogil=True)
def _smoothing_fill_csr(first, second, records, state, deg, offsets, vertex_count):
    for i in range(vertex_count):
        offsets[i + 1] = offsets[i] + deg[i]
    cursor = offsets[:-1].copy()
    neighbors = np.empty(np.int64(offsets[-1]), dtype=np.uint32)

    # Pass 2: fill CSR rows in strictly ascending order.
    highs = np.empty(64, dtype=np.int32)
    for low in range(vertex_count):
        if first[low] < 0 and second[low] < 0:
            continue
        count = 0
        i = second[low]
        while i >= 0:
            h = records[i, 1]
            if state[h] == 0:
                state[h] = 1
                if count == len(highs):
                    new_highs = np.empty(len(highs) * 2, dtype=np.int32)
                    new_highs[:count] = highs
                    highs = new_highs
                highs[count] = h
                count += 1
            i = records[i, 3]
        i = first[low]
        while i >= 0:
            b = records[i, 0]
            if state[b] == 0:
                state[b] = 1
                if count == len(highs):
                    new_highs = np.empty(len(highs) * 2, dtype=np.int32)
                    new_highs[:count] = highs
                    highs = new_highs
                highs[count] = b
                count += 1
            c = records[i, 1]
            if state[c] == 0:
                state[c] = 1
                if count == len(highs):
                    new_highs = np.empty(len(highs) * 2, dtype=np.int32)
                    new_highs[:count] = highs
                    highs = new_highs
                highs[count] = c
                count += 1
            i = records[i, 2]
        # Insertion sort is fast for small vertex degrees and avoids allocations;
        # use sort() for long rows to avoid quadratic behavior on high-degree fans.
        if count <= 32:
            for idx in range(1, count):
                key = highs[idx]
                pos = idx - 1
                while pos >= 0 and highs[pos] > key:
                    highs[pos + 1] = highs[pos]
                    pos -= 1
                highs[pos + 1] = key
        else:
            highs[:count].sort()
        write_low = cursor[low]
        for idx in range(count):
            h = highs[idx]
            state[h] = 0
            neighbors[write_low] = np.uint32(h)
            write_low += 1
            neighbors[cursor[h]] = np.uint32(low)
            cursor[h] += 1
        cursor[low] = write_low

    return offsets, neighbors


def build_smoothing_graph_linear(vertices, faces, vertex_count, fixed, preserve_boundary):
    """Build sorted CSR neighbors and pin boundary/crease vertices in O(F + V + sum(d log d))."""
    first, second, records, state, deg = _smoothing_build_buckets_and_degrees(
        vertices, faces, vertex_count, fixed, preserve_boundary
    )
    total = int(deg.sum(dtype=np.int64))
    offset_dtype = np.int32 if total <= np.iinfo(np.int32).max else np.int64
    offsets = np.zeros(vertex_count + 1, dtype=offset_dtype)
    return _smoothing_fill_csr(first, second, records, state, deg, offsets, vertex_count)


@njit(cache=True)
def pin_packed_boundaries(keys, order, face_count, fixed):
    """Pin endpoints of non-self edges incident to a single distinct face."""
    n = len(keys)
    i = 0
    while i < n:
        key = keys[i]
        first_face = order[i] % face_count
        distinct_faces = 1
        j = i + 1
        while j < n and keys[j] == key:
            if distinct_faces == 1 and order[j] % face_count != first_face:
                distinct_faces = 2
            j += 1
        if distinct_faces == 1:
            a = np.int64(key >> 32)
            b = np.int64(key & 0xFFFFFFFF)
            if a >= len(fixed) or b >= len(fixed):
                raise IndexError("Face vertex index out of range")
            if a != b:
                fixed[a] = True
                fixed[b] = True
        i = j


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
