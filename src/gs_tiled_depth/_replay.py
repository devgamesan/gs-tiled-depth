"""Replay QEM contractions that satisfy the local mesh link condition."""

import numpy as np
from numba import njit


@njit(cache=True, nogil=True)
def _neighbors(faces, head, links, vertex, other, marks, stamp):
    """Mark one vertex link and find the triangles shared by the endpoints."""
    first = second = -1
    slot = head[vertex]
    while slot >= 0:
        i, j = divmod(slot, 3)
        a, b = faces[i, (j + 1) % 3], faces[i, (j + 2) % 3]
        if a != b and a != vertex and b != vertex:
            marks[a] = marks[b] = stamp
            if a == other or b == other:
                opposite = b if a == other else a
                if first == -1:
                    first = opposite
                elif second == -1 and opposite != first:
                    second = opposite
                else:
                    return -1, -1
        slot = links[slot]
    return first, second


@njit(cache=True, nogil=True)
def _safe(faces, head, links, keep, drop, marks, stamp):
    first, second = _neighbors(faces, head, links, keep, drop, marks, stamp)
    if first == -1:
        return False
    # Only the opposite vertices of disappearing triangles may be common
    # neighbors. A common edge in both links would duplicate a triangle.
    slot = head[drop]
    opposite_edge = False
    while slot >= 0:
        i, j = divmod(slot, 3)
        a, b = faces[i, (j + 1) % 3], faces[i, (j + 2) % 3]
        if a != b and a != drop and b != drop and a != keep and b != keep:
            if marks[a] == stamp and a != first and a != second:
                return False
            if marks[b] == stamp and b != first and b != second:
                return False
            if (a == first and b == second) or (b == first and a == second):
                opposite_edge = True
        slot = links[slot]
    if opposite_edge:
        slot = head[keep]
        while slot >= 0:
            i, j = divmod(slot, 3)
            a, b = faces[i, (j + 1) % 3], faces[i, (j + 2) % 3]
            if (a == first and b == second) or (b == first and a == second):
                return False
            slot = links[slot]
    return True


@njit(cache=True, nogil=True)
def _preserves_surface(faces, head, links, positions, vertex, other, point):
    """Reject inverted surviving triangles."""
    slot = head[vertex]
    while slot >= 0:
        i, j = divmod(slot, 3)
        slot = links[slot]
        a, b = faces[i, (j + 1) % 3], faces[i, (j + 2) % 3]
        if a == b or vertex == a or vertex == b:
            continue
        ux = positions[a, 0] - positions[vertex, 0]
        uy = positions[a, 1] - positions[vertex, 1]
        uz = positions[a, 2] - positions[vertex, 2]
        vx = positions[b, 0] - positions[vertex, 0]
        vy = positions[b, 1] - positions[vertex, 1]
        vz = positions[b, 2] - positions[vertex, 2]
        nx, ny, nz = uy * vz - uz * vy, uz * vx - ux * vz, ux * vy - uy * vx
        dx, dy, dz = (
            point[0] - positions[vertex, 0],
            point[1] - positions[vertex, 1],
            point[2] - positions[vertex, 2],
        )
        norm2 = nx * nx + ny * ny + nz * nz
        if a != other and b != other and norm2 > 0:
            ux, uy, uz = ux - dx, uy - dy, uz - dz
            vx, vy, vz = vx - dx, vy - dy, vz - dz
            if nx * (uy * vz - uz * vy) + ny * (uz * vx - ux * vz) + nz * (ux * vy - uy * vx) <= 0:
                return False
    return True


def _index_dtype(vertex_count, slot_count, collapse_count, order_count=0):
    """Adjacency slots, vertex IDs, native indices and replay stamps share -1 as a sentinel."""
    largest = max(vertex_count, slot_count, collapse_count, order_count)
    return np.int32 if largest <= np.iinfo(np.int32).max else np.int64


def replay(original, positions, collapses, protected, order, points):
    """Keep independent contractions, freezing endpoints of skipped operations."""
    dtype = _index_dtype(len(positions), original.size, len(collapses), len(order))
    return _replay(original, positions, collapses, protected, order, points, dtype)


@njit(cache=True)
def _replay(original, positions, collapses, protected, order, points, dtype):
    vertex_count = len(positions)
    last = np.full(vertex_count, -1, dtype)
    for i in range(len(collapses)):
        last[collapses[i, 0]] = i
    native = np.full(vertex_count, -1, dtype)
    for i, v in enumerate(order):
        native[v] = i
    faces = original.copy()
    head = np.full(vertex_count, -1, dtype)
    links = np.empty(faces.size, dtype)
    for slot in range(faces.size):
        vertex = faces[slot // 3, slot % 3]
        links[slot] = head[vertex]
        head[vertex] = slot
    frozen = protected.copy()
    marks = np.full(vertex_count, -1, dtype)
    restored = 0
    for stamp in range(len(collapses)):
        keep, drop = collapses[stamp]
        # QEM reports only final positions. Intermediate steps use a midpoint
        # so a partially restored group retains a checked position.
        if last[keep] == stamp and native[keep] >= 0:
            point = points[native[keep]]
        else:
            point = (positions[keep] + positions[drop]) * 0.5
        if (
            frozen[keep]
            or frozen[drop]
            or not _safe(faces, head, links, keep, drop, marks, stamp)
            or not _preserves_surface(faces, head, links, positions, keep, drop, point)
            or not _preserves_surface(faces, head, links, positions, drop, keep, point)
        ):
            frozen[keep] = frozen[drop] = True
            restored += 1
            continue
        positions[keep] = point
        slot = head[drop]
        while slot >= 0:
            following = links[slot]
            i, j = divmod(slot, 3)
            faces[i, j] = keep
            links[slot] = head[keep]
            head[keep] = slot
            slot = following
        head[drop] = -1
    return faces, restored


@njit(cache=True, nogil=True)
def _used_indices(used, dtype):
    # Avoid allocating a full intp flatnonzero result before narrowing.
    order = np.empty(np.count_nonzero(used), dtype)
    index = 0
    for vertex in range(len(used)):
        if used[vertex]:
            order[index] = vertex
            index += 1
    return order


def native_roots(faces, vertex_count, triangles, collapses):
    """Verify native compact ordering before using the QEM positions."""
    dtype = _index_dtype(vertex_count, faces.size, len(collapses))
    return _native_roots(faces, vertex_count, triangles, collapses, dtype)


@njit(cache=True, nogil=True)
def _native_roots(faces, vertex_count, triangles, collapses, dtype):
    roots = np.arange(vertex_count, dtype=dtype)
    for i in range(len(collapses) - 1, -1, -1):
        keep, drop = collapses[i]
        if not (0 <= keep < vertex_count and 0 <= drop < vertex_count):
            return None
        roots[drop] = roots[keep]
    used = np.zeros(vertex_count, np.bool_)
    for face in faces:
        a, b, c = roots[face[0]], roots[face[1]], roots[face[2]]
        if a != b and b != c and c != a:
            used[a] = used[b] = used[c] = True
    order = _used_indices(used, dtype)
    count = 0
    for face in faces:
        a, b, c = roots[face[0]], roots[face[1]], roots[face[2]]
        if a != b and b != c and c != a:
            if count >= len(triangles):
                return None
            for j in range(3):
                index = triangles[count, j]
                if index < 0 or index >= len(order) or order[index] != roots[face[j]]:
                    return None
            count += 1
    if count != len(triangles):
        return None
    return order


def compact(faces, vertex_count):
    """Remove collapsed triangles and renumber referenced vertices in place."""
    return _compact(faces, vertex_count, _index_dtype(vertex_count, faces.size, 0))


@njit(cache=True)
def _compact(faces, vertex_count, dtype):
    used = np.zeros(vertex_count, np.bool_)
    count = 0
    for i in range(len(faces)):
        a, b, c = faces[i]
        if a != b and b != c and c != a:
            used[a] = used[b] = used[c] = True
            faces[count, 0], faces[count, 1], faces[count, 2] = a, b, c
            count += 1
    order = _used_indices(used, dtype)
    index = np.empty(vertex_count, dtype)
    for i, v in enumerate(order):
        index[v] = i
    for i in range(count):
        for j in range(3):
            faces[i, j] = index[faces[i, j]]
    return order, faces[:count].copy()


@njit(cache=True)
def protected_face_count(faces, boundary):
    """A triangle needs two movable endpoints to disappear via a collapse."""
    count = 0
    for a, b, c in faces:
        if int(boundary[a]) + int(boundary[b]) + int(boundary[c]) >= 2:
            count += 1
    return count
