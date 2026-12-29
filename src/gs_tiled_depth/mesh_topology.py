"""Mesh topology counts, adjacency and boundary queries."""

from __future__ import annotations

import numpy as np
from numba import njit

_FACE_BATCH_SIZE = 250_000
_UINT32_MAX = np.iinfo(np.uint32).max


class _FaceProtection:
    """Carry a protection mask in face order through topology edits."""

    def __init__(self, face_count: int, initial_mask: np.ndarray | None):
        self.mask = (
            np.asarray(initial_mask, dtype=bool).copy()
            if initial_mask is not None and len(initial_mask) == face_count
            else np.zeros(face_count, dtype=bool)
        )

    def add_faces(self, added_count: int, *, keep: np.ndarray | None = None) -> None:
        retained = self.mask if keep is None else self.mask[keep]
        self.mask = np.concatenate((retained, np.ones(added_count, dtype=bool)))

    def protect_moved_faces(self, faces: np.ndarray, before: np.ndarray, after: np.ndarray) -> None:
        """Protect faces incident to moved vertices, in the same coordinate frame."""
        scale = max(1.0, float(before.max()), -float(before.min()))
        tolerance = 32 * np.finfo(np.float64).eps * scale
        moved = np.zeros(len(before), dtype=bool)
        for axis in range(3):
            moved |= np.abs(after[:, axis] - before[:, axis]) > tolerance
        for start in range(0, len(faces), _FACE_BATCH_SIZE):
            batch = faces[start : start + _FACE_BATCH_SIZE]
            self.mask[start : start + len(batch)] |= moved[batch].any(axis=1)


def _edge_records(faces: np.ndarray, vertex_count: int) -> np.ndarray:
    """Sort packed undirected edges by key, face, and edge position."""
    face_count = len(faces)
    edge_id_dtype = np.uint32 if face_count * 3 <= _UINT32_MAX else np.uint64
    record_dtype = np.dtype([("key", np.uint64), ("edge_id", edge_id_dtype)])
    records = np.empty(face_count * 3, dtype=record_dtype)
    pairs = ((0, 1), (1, 2), (2, 0))
    for edge_index, (first, second) in enumerate(pairs):
        edge_start = edge_index * face_count
        for start in range(0, face_count, _FACE_BATCH_SIZE):
            stop = min(start + _FACE_BATCH_SIZE, face_count)
            first_vertices = faces[start:stop, first].astype(np.uint64, copy=False)
            second_vertices = faces[start:stop, second].astype(np.uint64, copy=False)
            low = np.minimum(first_vertices, second_vertices)
            high = np.maximum(first_vertices, second_vertices)
            # Structured-dtype field access is invisible to ty's numpy stubs.
            records["key"][edge_start + start : edge_start + stop] = (low << 32) | high  # ty: ignore[invalid-argument-type]
            records["edge_id"][edge_start + start : edge_start + stop] = (  # ty: ignore[invalid-argument-type]
                np.arange(start, stop, dtype=edge_id_dtype) * 3 + edge_index
            )
    records.sort(order=("key", "edge_id"), kind="quicksort")
    return records


def _has_degenerate_faces(faces: np.ndarray) -> bool:
    for start in range(0, len(faces), _FACE_BATCH_SIZE):
        batch = faces[start : start + _FACE_BATCH_SIZE]
        if np.any(
            (batch[:, 0] == batch[:, 1])
            | (batch[:, 1] == batch[:, 2])
            | (batch[:, 2] == batch[:, 0])
        ):
            return True
    return False


def edge_topology_counts(faces: np.ndarray, vertex_count: int) -> dict[str, int]:
    """Count boundary and non-manifold edges by their distinct incident faces."""
    if len(faces) == 0:
        return {"boundary_edges": 0, "non_manifold_edges": 0}

    has_degenerate = _has_degenerate_faces(faces)
    if not has_degenerate and max(len(faces), vertex_count) <= np.iinfo(np.int32).max:
        from ._simplification import edge_topology_counts_linear

        bucket_faces = (
            faces
            if faces.dtype in (np.dtype(np.int32), np.dtype(np.int64))
            else np.asarray(faces, dtype=np.int64)
        )
        boundary_count, non_manifold = edge_topology_counts_linear(bucket_faces, vertex_count)
        return {
            "boundary_edges": int(boundary_count),
            "non_manifold_edges": int(non_manifold),
        }

    if not has_degenerate and vertex_count <= _UINT32_MAX:
        keys = _sorted_edge_keys(faces)
        singleton = _singleton_edges_from_keys(keys)
        group_ends = np.empty(len(keys), dtype=bool)
        group_ends[:-1] = keys[:-1] != keys[1:]
        group_ends[-1] = True
        non_manifold = group_ends[2:] & (keys[2:] == keys[1:-1]) & (keys[1:-1] == keys[:-2])
        return {
            "boundary_edges": int(np.count_nonzero(singleton)),
            "non_manifold_edges": int(np.count_nonzero(non_manifold)),
        }

    if vertex_count > _UINT32_MAX or len(faces) * 3 > _UINT32_MAX:
        edges = np.concatenate((faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]))
        edges.sort(axis=1)
        nondegenerate = edges[:, 0] != edges[:, 1]
        edges = edges[nondegenerate]
        unique_edges, inverse = np.unique(edges, axis=0, return_inverse=True)
        edge_faces = np.concatenate(
            (np.arange(len(faces)), np.arange(len(faces)), np.arange(len(faces)))
        )[nondegenerate]
        face_pairs = np.column_stack((inverse, edge_faces))
        unique_face_pairs = np.unique(face_pairs, axis=0)
        incident_faces = np.bincount(unique_face_pairs[:, 0], minlength=len(unique_edges))
        nondegenerate = np.ones(len(unique_edges), dtype=bool)
    else:
        records = _edge_records(faces, vertex_count)
        keys = records["key"]
        face_ids = records["edge_id"] // 3
        edge_starts = np.flatnonzero(np.r_[True, keys[1:] != keys[:-1]])
        face_starts = np.r_[True, (keys[1:] != keys[:-1]) | (face_ids[1:] != face_ids[:-1])]
        edge_keys = keys[edge_starts]
        incident_faces = np.add.reduceat(face_starts, edge_starts)
        nondegenerate = (edge_keys >> 32) != (edge_keys & _UINT32_MAX)

    return {
        "boundary_edges": int(np.count_nonzero((incident_faces == 1) & nondegenerate)),
        "non_manifold_edges": int(np.count_nonzero((incident_faces >= 3) & nondegenerate)),
    }


def _singleton_edges_from_keys(keys: np.ndarray) -> np.ndarray:
    singleton = np.ones(len(keys), dtype=bool)
    singleton[1:] &= keys[1:] != keys[:-1]
    singleton[:-1] &= keys[:-1] != keys[1:]
    return singleton


def _sorted_edge_keys(faces: np.ndarray) -> np.ndarray:
    """Return sorted packed undirected edges without carrying edge indices."""
    face_count = len(faces)
    keys = np.empty(face_count * 3, dtype=np.uint64)
    for edge_index, (first, second) in enumerate(((0, 1), (1, 2), (2, 0))):
        edge_start = edge_index * face_count
        for start in range(0, face_count, _FACE_BATCH_SIZE):
            stop = min(start + _FACE_BATCH_SIZE, face_count)
            first_vertices = faces[start:stop, first].astype(np.uint64, copy=False)
            second_vertices = faces[start:stop, second].astype(np.uint64, copy=False)
            low = np.minimum(first_vertices, second_vertices)
            high = np.maximum(first_vertices, second_vertices)
            keys[edge_start + start : edge_start + stop] = (low << 32) | high
    keys.sort(kind="quicksort")
    return keys


def _sorted_edge_keys_and_indices(faces: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Sort edge keys and return their source positions for face lookup."""
    face_count = len(faces)
    keys = np.empty(face_count * 3, dtype=np.uint64)
    for edge_index, (first, second) in enumerate(((0, 1), (1, 2), (2, 0))):
        edge_start = edge_index * face_count
        for start in range(0, face_count, _FACE_BATCH_SIZE):
            stop = min(start + _FACE_BATCH_SIZE, face_count)
            first_vertices = faces[start:stop, first].astype(np.uint64, copy=False)
            second_vertices = faces[start:stop, second].astype(np.uint64, copy=False)
            low = np.minimum(first_vertices, second_vertices)
            high = np.maximum(first_vertices, second_vertices)
            keys[edge_start + start : edge_start + stop] = (low << 32) | high
    order = np.argsort(keys, kind="quicksort")
    # Sort the key buffer in place instead of making a second 64-bit array via
    # fancy indexing. The index permutation still maps sorted positions back
    # to the original face-edge positions, including groups of equal keys.
    keys.sort(kind="quicksort")
    return keys, order


def _singleton_edges(records: np.ndarray) -> np.ndarray:
    keys = records["key"]
    singleton = np.ones(len(records), dtype=bool)
    singleton[1:] &= keys[1:] != keys[:-1]
    singleton[:-1] &= keys[:-1] != keys[1:]
    return singleton


def _unique_edge_mask(records: np.ndarray) -> np.ndarray:
    keys = records["key"]
    first = np.ones(len(records), dtype=bool)
    first[1:] = keys[1:] != keys[:-1]
    return first


def _face_adjacency_pairs(
    faces: np.ndarray, vertex_count: int, *, include_nonmanifold: bool = False
) -> np.ndarray:
    """Link two-face edges by default, optionally chaining all incident faces."""
    face_count = len(faces)
    if not face_count:
        return np.empty((0, 2), dtype=np.int32)
    if vertex_count > _UINT32_MAX:
        edges = np.concatenate((faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]))
        edges.sort(axis=1)
        edge_order = np.lexsort((edges[:, 1], edges[:, 0]))
        ordered = edges[edge_order]
        matching_next = (ordered[1:] == ordered[:-1]).all(axis=1)
    else:
        sorted_keys, edge_order = _sorted_edge_keys_and_indices(faces)
        matching_next = sorted_keys[1:] == sorted_keys[:-1]

    # A chain of k - 1 links connects k incident faces without building a clique.
    if include_nonmanifold:
        starts = np.flatnonzero(matching_next)
    else:
        pair_start = matching_next.copy()
        pair_start[1:] &= ~matching_next[:-1]
        pair_start[:-1] &= ~matching_next[1:]
        starts = np.flatnonzero(pair_start)
    dtype = np.int32 if face_count <= np.iinfo(np.int32).max else np.int64
    pairs = np.empty((len(starts), 2), dtype=dtype)
    pairs[:, 0] = edge_order[starts] % face_count
    pairs[:, 1] = edge_order[starts + 1] % face_count
    pairs.sort(axis=1)
    return pairs


@njit(cache=True, nogil=True)
def _unique_face_keep_mask_linear(faces: np.ndarray, vertex_count: int) -> np.ndarray:
    """Mark first occurrences of canonical undirected triangles in O(F + V) without sorting."""
    face_count = len(faces)
    keep = np.ones(face_count, dtype=np.bool_)
    if face_count <= 1:
        return keep

    first = np.full(vertex_count, -1, dtype=np.int32)
    next_face = np.empty(face_count, dtype=np.int32)
    # Insert backwards so each bucket list is ordered by ascending face index.
    for i in range(face_count - 1, -1, -1):
        a = np.int32(faces[i, 0])
        b = np.int32(faces[i, 1])
        c = np.int32(faces[i, 2])
        if b < a:
            a = b
        if c < a:
            a = c
        next_face[i] = first[a]
        first[a] = np.int32(i)

    cap = 64
    bs = np.empty(cap, dtype=np.int32)
    cs = np.empty(cap, dtype=np.int32)
    ids = np.empty(cap, dtype=np.int32)
    for low in range(vertex_count):
        head = first[low]
        if head < 0 or next_face[head] < 0:
            continue
        count = 0
        i = head
        while i >= 0:
            a = np.int32(faces[i, 0])
            b = np.int32(faces[i, 1])
            c = np.int32(faces[i, 2])
            if a > b:
                a, b = b, a
            if b > c:
                b, c = c, b
            if a > b:
                a, b = b, a
            if count == cap:
                new_cap = cap * 2
                new_bs = np.empty(new_cap, dtype=np.int32)
                new_cs = np.empty(new_cap, dtype=np.int32)
                new_ids = np.empty(new_cap, dtype=np.int32)
                new_bs[:count] = bs
                new_cs[:count] = cs
                new_ids[:count] = ids
                bs = new_bs
                cs = new_cs
                ids = new_ids
                cap = new_cap
            bs[count] = b
            cs[count] = c
            ids[count] = i
            count += 1
            i = next_face[i]
        if count <= 32:
            for p in range(count - 1):
                if not keep[ids[p]]:
                    continue
                bp = bs[p]
                cp = cs[p]
                for q in range(p + 1, count):
                    if bs[q] == bp and cs[q] == cp:
                        keep[ids[q]] = False
        else:
            # In-place Shellsort by (b, c, face_id) ascending so first occurrence wins.
            gap = count // 2
            while gap > 0:
                for idx in range(gap, count):
                    kb = bs[idx]
                    kc = cs[idx]
                    ki = ids[idx]
                    j = idx
                    while j >= gap:
                        pb = bs[j - gap]
                        pc = cs[j - gap]
                        pi = ids[j - gap]
                        if (pb > kb) or (pb == kb and (pc > kc or (pc == kc and pi > ki))):
                            bs[j] = pb
                            cs[j] = pc
                            ids[j] = pi
                            j -= gap
                        else:
                            break
                    bs[j] = kb
                    cs[j] = kc
                    ids[j] = ki
                gap //= 2
            for q in range(1, count):
                if bs[q] == bs[q - 1] and cs[q] == cs[q - 1]:
                    keep[ids[q]] = False
    return keep


def _unique_face_keep_mask(faces: np.ndarray, vertex_count: int) -> np.ndarray:
    if max(len(faces), vertex_count) <= np.iinfo(np.int32).max:
        bucket_faces = (
            faces
            if faces.dtype in (np.dtype(np.int32), np.dtype(np.uint32), np.dtype(np.int64))
            else np.asarray(faces, dtype=np.int64)
        )
        return _unique_face_keep_mask_linear(bucket_faces, vertex_count)
    if vertex_count > _UINT32_MAX or len(faces) > _UINT32_MAX:
        ordered = np.sort(faces, axis=1)
        _, unique_indices = np.unique(ordered, axis=0, return_index=True)
        keep = np.zeros(len(faces), dtype=bool)
        keep[unique_indices] = True
        return keep

    dtype = np.dtype([("a", np.uint32), ("b", np.uint32), ("c", np.uint32), ("face", np.uint32)])
    records = np.empty(len(faces), dtype=dtype)
    for start in range(0, len(faces), _FACE_BATCH_SIZE):
        stop = min(start + _FACE_BATCH_SIZE, len(faces))
        canonical = np.sort(faces[start:stop], axis=1)
        # Structured-dtype field access is invisible to ty's numpy stubs.
        records["a"][start:stop] = canonical[:, 0]  # ty: ignore[invalid-argument-type]
        records["b"][start:stop] = canonical[:, 1]  # ty: ignore[invalid-argument-type]
        records["c"][start:stop] = canonical[:, 2]  # ty: ignore[invalid-argument-type]
        records["face"][start:stop] = np.arange(start, stop, dtype=np.uint32)  # ty: ignore[invalid-argument-type]
    records.sort(order=("a", "b", "c", "face"), kind="quicksort")
    first = np.ones(len(records), dtype=bool)
    first[1:] = (
        (records["a"][1:] != records["a"][:-1])  # ty: ignore[invalid-argument-type]
        | (records["b"][1:] != records["b"][:-1])  # ty: ignore[invalid-argument-type]
        | (records["c"][1:] != records["c"][:-1])  # ty: ignore[invalid-argument-type]
    )
    keep = np.zeros(len(faces), dtype=bool)
    keep[records["face"][first]] = True  # ty: ignore[invalid-argument-type]
    return keep


@njit(cache=True, nogil=True)
def _boundary_directed_edges_linear(
    faces: np.ndarray, vertex_count: int
) -> tuple[np.ndarray, np.ndarray]:
    """Extract directed boundary edges and incident face IDs in O(F + V) without sorting."""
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

    # Pass 1: count singleton undirected edges.
    # owner[h]: -1 = unseen, >= 0 = seen once (face_id), -2 = seen 2+ times.
    owner = np.full(vertex_count, -1, dtype=np.int32)
    n_boundary = 0
    for low in range(vertex_count):
        if first[low] < 0 and second[low] < 0:
            continue
        i = second[low]
        while i >= 0:
            h = records[i, 1]
            prev = owner[h]
            if prev == -1:
                owner[h] = i
                n_boundary += 1
            elif prev >= 0:
                owner[h] = -2
                n_boundary -= 1
            i = records[i, 3]
        i = first[low]
        while i >= 0:
            b = records[i, 0]
            prev = owner[b]
            if prev == -1:
                owner[b] = i
                n_boundary += 1
            elif prev >= 0:
                owner[b] = -2
                n_boundary -= 1
            c = records[i, 1]
            prev = owner[c]
            if prev == -1:
                owner[c] = i
                n_boundary += 1
            elif prev >= 0:
                owner[c] = -2
                n_boundary -= 1
            i = records[i, 2]
        i = second[low]
        while i >= 0:
            owner[records[i, 1]] = -1
            i = records[i, 3]
        i = first[low]
        while i >= 0:
            owner[records[i, 0]] = -1
            owner[records[i, 1]] = -1
            i = records[i, 2]

    edges = np.empty((n_boundary, 2), dtype=np.int64)
    face_ids = np.empty(n_boundary, dtype=np.int64)
    out = 0
    # Pass 2: emit directed boundary edges matching face winding.
    for low in range(vertex_count):
        if first[low] < 0 and second[low] < 0:
            continue
        i = second[low]
        while i >= 0:
            h = records[i, 1]
            prev = owner[h]
            if prev == -1:
                owner[h] = i
            elif prev >= 0:
                owner[h] = -2
            i = records[i, 3]
        i = first[low]
        while i >= 0:
            b = records[i, 0]
            prev = owner[b]
            if prev == -1:
                owner[b] = i
            elif prev >= 0:
                owner[b] = -2
            c = records[i, 1]
            prev = owner[c]
            if prev == -1:
                owner[c] = i
            elif prev >= 0:
                owner[c] = -2
            i = records[i, 2]
        i = second[low]
        while i >= 0:
            h = records[i, 1]
            f = owner[h]
            if f >= 0:
                v0, v1, v2 = faces[f, 0], faces[f, 1], faces[f, 2]
                if (v0 == low and v1 == h) or (v1 == low and v2 == h) or (v2 == low and v0 == h):
                    edges[out, 0] = low
                    edges[out, 1] = h
                else:
                    edges[out, 0] = h
                    edges[out, 1] = low
                face_ids[out] = f
                out += 1
            owner[h] = -1
            i = records[i, 3]
        i = first[low]
        while i >= 0:
            b = records[i, 0]
            f = owner[b]
            if f >= 0:
                v0, v1, v2 = faces[f, 0], faces[f, 1], faces[f, 2]
                if (v0 == low and v1 == b) or (v1 == low and v2 == b) or (v2 == low and v0 == b):
                    edges[out, 0] = low
                    edges[out, 1] = b
                else:
                    edges[out, 0] = b
                    edges[out, 1] = low
                face_ids[out] = f
                out += 1
            owner[b] = -1
            c = records[i, 1]
            f = owner[c]
            if f >= 0:
                v0, v1, v2 = faces[f, 0], faces[f, 1], faces[f, 2]
                if (v0 == low and v1 == c) or (v1 == low and v2 == c) or (v2 == low and v0 == c):
                    edges[out, 0] = low
                    edges[out, 1] = c
                else:
                    edges[out, 0] = c
                    edges[out, 1] = low
                face_ids[out] = f
                out += 1
            owner[c] = -1
            i = records[i, 2]
    return edges, face_ids


def _boundary_loops(faces: np.ndarray, boundary_faces: np.ndarray | None = None) -> list[list[int]]:
    if len(faces) == 0:
        return []
    vertex_count = len(boundary_faces) if boundary_faces is not None else int(faces.max()) + 1
    if not _has_degenerate_faces(faces) and max(len(faces), vertex_count) <= np.iinfo(np.int32).max:
        bucket_faces = (
            faces
            if faces.dtype in (np.dtype(np.int32), np.dtype(np.int64))
            else np.asarray(faces, dtype=np.int64)
        )
        boundary_edges, face_ids = _boundary_directed_edges_linear(bucket_faces, vertex_count)
        if len(face_ids) > 1:
            # Sort by incident face order so loop start vertices match the packed-key path.
            order = np.argsort(face_ids, kind="mergesort")
            boundary_edges = boundary_edges[order]
            face_ids = face_ids[order]
        from .mesh_simplification import _trim_free_heap_pages

        _trim_free_heap_pages()
    elif len(faces) * 3 > _UINT32_MAX or int(faces.max(initial=0)) > _UINT32_MAX:
        directed = np.concatenate((faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]))
        undirected = np.sort(directed, axis=1)
        _, inverse, counts = np.unique(undirected, axis=0, return_inverse=True, return_counts=True)
        boundary_ids = np.flatnonzero(counts[inverse] == 1)
        boundary_edges = directed[boundary_ids]
        face_ids = boundary_ids % len(faces)
    else:
        sorted_keys, edge_order = _sorted_edge_keys_and_indices(faces)
        singleton = np.ones(len(sorted_keys), dtype=bool)
        singleton[1:] &= sorted_keys[1:] != sorted_keys[:-1]
        singleton[:-1] &= sorted_keys[:-1] != sorted_keys[1:]
        boundary_ids = np.sort(edge_order[singleton])
        del sorted_keys, edge_order, singleton
        face_count = len(faces)
        face_ids = boundary_ids % face_count
        edge_kinds = boundary_ids // face_count
        boundary_edges = np.empty((len(boundary_ids), 2), dtype=faces.dtype)
        for edge_kind, pair in enumerate(((0, 1), (1, 2), (2, 0))):
            selected = edge_kinds == edge_kind
            boundary_edges[selected] = faces[face_ids[selected]][:, pair]
    if boundary_faces is not None:
        # Each valid loop vertex has exactly one outgoing boundary edge.
        boundary_faces[boundary_edges[:, 0]] = face_ids
    outgoing: dict[int, int] = {}
    incoming: dict[int, int] = {}
    invalid_vertices: set[int] = set()
    for start, end in boundary_edges:
        start, end = int(start), int(end)
        if start in outgoing or end in incoming:
            invalid_vertices.update((start, end))
        outgoing[start] = end
        incoming[end] = start
    invalid_vertices.update(set(outgoing) ^ set(incoming))
    loops = []
    visited: set[int] = set()
    for first in outgoing:
        if first in visited or first in invalid_vertices:
            continue
        loop = []
        current = first
        while current not in visited and current not in invalid_vertices:
            visited.add(current)
            loop.append(current)
            current = outgoing.get(current, -1)
            if current == first:
                if len(loop) >= 3:
                    loops.append(loop)
                break
            if current < 0 or len(loop) > len(boundary_edges):
                break
    return loops


def _boundary_edges(faces: np.ndarray, *, return_topology: bool = False):
    """Return boundary edge vertex pairs and, optionally, topology counts."""
    if len(faces) * 3 > _UINT32_MAX or int(faces.max(initial=0)) > _UINT32_MAX:
        edges = np.concatenate((faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]))
        edges.sort(axis=1)
        unique, counts = np.unique(edges, axis=0, return_counts=True)
        boundary = unique[counts == 1]
        if not return_topology:
            return boundary
        return boundary, {
            "boundary_edges": int(np.count_nonzero(counts == 1)),
            "non_manifold_edges": int(np.count_nonzero(counts >= 3)),
        }
    sorted_keys = _sorted_edge_keys(faces)
    singleton = _singleton_edges_from_keys(sorted_keys)
    boundary_keys = sorted_keys[singleton]
    boundary = np.column_stack(
        (
            (boundary_keys >> 32).astype(np.int64),
            (boundary_keys & _UINT32_MAX).astype(np.int64),
        )
    )
    if not return_topology:
        return boundary
    group_ends = np.empty(len(sorted_keys), dtype=bool)
    group_ends[:-1] = sorted_keys[:-1] != sorted_keys[1:]
    group_ends[-1:] = True
    non_manifold = (
        group_ends[2:]
        & (sorted_keys[2:] == sorted_keys[1:-1])
        & (sorted_keys[1:-1] == sorted_keys[:-2])
    )
    return boundary, {
        "boundary_edges": int(np.count_nonzero(singleton)),
        "non_manifold_edges": int(np.count_nonzero(non_manifold)),
    }
