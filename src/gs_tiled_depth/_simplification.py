"""Linear topology checks for simplification candidates."""

import numpy as np
from numba import njit


@njit(cache=True)
def topology(faces, vertex_count):
    """Return the boundary mask, boundary and non-manifold counts, and duplicate flag."""
    if max(len(faces), vertex_count) <= 2**31 - 1:
        return _topology(faces, vertex_count, np.int32)
    return _topology(faces, vertex_count, np.int64)


@njit(cache=True)
def topology_with_boundary(faces, vertex_count):
    """Also return undirected boundary edges indexed by boundary vertex rank."""
    edges = [(np.int32(0), np.int32(0)) for _ in range(0)]
    mask, _, non_manifold, duplicate = _topology(faces, vertex_count, np.int32, edges)
    rank = np.empty(vertex_count, np.int32)
    count = 0
    for i in range(vertex_count):
        if mask[i]:
            rank[i] = count
            count += 1
    keys = np.empty(len(edges), np.int64)
    for i, (low, high) in enumerate(edges):
        keys[i] = (rank[low] << 32) | rank[high]
    keys.sort()
    return mask, keys, non_manifold, duplicate


@njit
def _topology(faces, n, dtype, edges=None):
    # For each canonical triangle a <= b <= c, bucket (a,b) and (a,c)
    # together under a, and (b,c) under b. Each face links into both lists.
    first = np.full(n, -1, dtype=dtype)
    second = np.full(n, -1, dtype=dtype)
    records = np.empty((len(faces), 4), dtype=dtype)
    for i in range(len(faces)):
        a, b, c = faces[i]
        if a > b:
            a, b = b, a
        if b > c:
            b, c = c, b
        if a > b:
            a, b = b, a
        if a < 0 or c >= n:
            raise IndexError("Face vertex index out of range")
        records[i, 0] = b
        records[i, 1] = c
        records[i, 2] = first[a]
        records[i, 3] = second[b]
        first[a] = second[b] = i

    boundary = np.zeros(n, dtype=np.bool_)
    boundary_count = non_manifold = 0
    duplicate = False
    # Only 0, 1, 2 and 3+ are distinct for topology. Saturate even on
    # pathological inputs with hundreds of faces incident on one edge.
    counts = np.zeros(n, dtype=np.uint8)
    neighbors = np.empty(n, dtype=dtype)
    groups = np.full(n, -1, dtype=dtype)
    seen = np.full(n, -1, dtype=dtype)
    for low in range(n):
        size = 0
        i = second[low]
        while i >= 0:
            c = records[i, 1]
            if counts[c] == 0:
                neighbors[size] = c
                size += 1
            if counts[c] < 3:
                counts[c] += 1
            i = records[i, 3]
        i = first[low]
        while i >= 0:
            b, c = records[i, 0], records[i, 1]
            for high in (b, c):
                if counts[high] == 0:
                    neighbors[size] = high
                    size += 1
                if counts[high] < 3:
                    counts[high] += 1
            # Reuse the first link to group faces sharing their two smallest IDs.
            following = records[i, 2]
            records[i, 2] = groups[b]
            groups[b] = i
            i = following

        for j in range(size):
            high = neighbors[j]
            if counts[high] == 1:
                boundary[low] = boundary[high] = True
                boundary_count += 1
                if edges is not None:
                    edges.append((np.int32(low), np.int32(high)))
            elif counts[high] >= 3:
                non_manifold += 1
            counts[high] = 0

            # The head face is a unique stamp for this (low, high) group.
            head = groups[high]
            i = head
            while i >= 0:
                c = records[i, 1]
                if seen[c] == head:
                    duplicate = True
                seen[c] = head
                i = records[i, 2]
            groups[high] = -1
    return boundary, boundary_count, non_manifold, duplicate
