"""Manifoldness, vertex-face CSR, non-manifold fans, and duplicate-vertex analysis."""

from __future__ import annotations

import os
from typing import Any

import numpy as np
from numba import njit
from scipy.spatial import cKDTree

from ..mesh_topology import _FACE_BATCH_SIZE, _UINT32_MAX

_OPPOSITE_NORMAL_DOT = -0.5


def _default_validation_workers() -> int:
    """Return bounded worker count for concurrent topology validation scans."""
    return min(6, max(1, os.cpu_count() or 1))


def _pack_locations(
    points: np.ndarray | list[np.ndarray] | list[list[float]],
    max_locations: int,
    origin: np.ndarray | None = None,
) -> dict[str, Any]:
    if isinstance(points, np.ndarray):
        total = int(len(points))
        sample = points[:max_locations].astype(np.float64, copy=True) if total else np.empty((0, 3))
    else:
        total = len(points)
        sample = (
            np.asarray(points[:max_locations], dtype=np.float64).reshape(-1, 3)
            if total
            else np.empty((0, 3), dtype=np.float64)
        )
    if origin is not None and len(sample):
        sample = sample + origin.reshape(1, 3)
    return {
        "total": total,
        "truncated": total > max_locations,
        "points": [[float(x), float(y), float(z)] for x, y, z in sample],
    }


def _vertex_normals_safe(
    vertices: np.ndarray,
    faces: np.ndarray,
    face_normals: np.ndarray,
    face_areas: np.ndarray,
    valid_face_mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute area-weighted vertex normals and validity flags without mutating mesh."""
    vcount = len(vertices)
    accum = np.zeros((vcount, 3), dtype=np.float64)
    valid_ids = np.flatnonzero(valid_face_mask)
    if len(valid_ids):
        for start in range(0, len(valid_ids), _FACE_BATCH_SIZE):
            stop = min(start + _FACE_BATCH_SIZE, len(valid_ids))
            fids = valid_ids[start:stop]
            weighted = face_normals[fids] * face_areas[fids, None]
            tri = faces[fids]
            for corner in range(3):
                np.add.at(accum, tri[:, corner], weighted)
    norms = np.linalg.norm(accum, axis=1)
    has_normal = norms > 1e-30
    out = np.zeros_like(accum)
    out[has_normal] = accum[has_normal] / norms[has_normal, None]
    return out, has_normal


def _edge_incidence_analysis(
    faces: np.ndarray,
    valid_face_mask: np.ndarray,
    vertex_count: int,
) -> tuple[list[tuple[int, int, list[int]]], list[tuple[int, int, int, int]]]:
    """Find non-manifold edges (>=3 distinct faces) and winding-inconsistent 2-manifold edges."""
    valid_ids = np.flatnonzero(valid_face_mask)
    if not len(valid_ids):
        return [], []

    valid_faces = faces[valid_ids]
    n_valid = len(valid_faces)
    u_arr = np.empty(n_valid * 3, dtype=np.int64)
    v_arr = np.empty(n_valid * 3, dtype=np.int64)
    f_arr = np.empty(n_valid * 3, dtype=np.int64)
    d_arr = np.empty(n_valid * 3, dtype=np.int8)

    for edge_idx, (c0, c1) in enumerate(((0, 1), (1, 2), (2, 0))):
        sl = slice(edge_idx * n_valid, (edge_idx + 1) * n_valid)
        a = valid_faces[:, c0].astype(np.int64, copy=False)
        b = valid_faces[:, c1].astype(np.int64, copy=False)
        forward = a < b
        u_arr[sl] = np.where(forward, a, b)
        v_arr[sl] = np.where(forward, b, a)
        f_arr[sl] = valid_ids
        d_arr[sl] = np.where(forward, 1, -1).astype(np.int8)

    if vertex_count <= _UINT32_MAX:
        keys = (u_arr.astype(np.uint64) << np.uint64(32)) | v_arr.astype(np.uint64)
        order = np.argsort(keys, kind="quicksort")
        keys_s = keys[order]
        f_s = f_arr[order]
        d_s = d_arr[order]
        u_s = u_arr[order]
        v_s = v_arr[order]
        starts = np.flatnonzero(np.r_[True, keys_s[1:] != keys_s[:-1]])
    else:
        order = np.lexsort((v_arr, u_arr))
        u_s = u_arr[order]
        v_s = v_arr[order]
        f_s = f_arr[order]
        d_s = d_arr[order]
        diff = (u_s[1:] != u_s[:-1]) | (v_s[1:] != v_s[:-1])
        starts = np.flatnonzero(np.r_[True, diff])

    counts = np.diff(np.r_[starts, len(u_s)])
    non_manifold_edges: list[tuple[int, int, list[int]]] = []
    winding_inconsistencies: list[tuple[int, int, int, int]] = []

    nm_groups = np.flatnonzero(counts >= 3)
    for gi in nm_groups:
        s = int(starts[gi])
        e = s + int(counts[gi])
        incident = list(dict.fromkeys(int(x) for x in f_s[s:e]))
        if len(incident) >= 3:
            non_manifold_edges.append((int(u_s[s]), int(v_s[s]), incident))

    pair_groups = np.flatnonzero(counts == 2)
    if len(pair_groups):
        s_idx = starts[pair_groups]
        same_dir = (d_s[s_idx] == d_s[s_idx + 1]) & (f_s[s_idx] != f_s[s_idx + 1])
        bad = np.flatnonzero(same_dir)
        for bi in bad:
            s = int(s_idx[bi])
            winding_inconsistencies.append((int(u_s[s]), int(v_s[s]), int(f_s[s]), int(f_s[s + 1])))

    return non_manifold_edges, winding_inconsistencies


@njit(cache=True, nogil=True)
def _build_vertex_face_csr(
    faces: np.ndarray,
    valid_ids: np.ndarray,
    vertex_count: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Build CSR vertex -> incident valid face IDs arrays."""
    counts = np.zeros(vertex_count, dtype=np.int64)
    n_valid = len(valid_ids)
    for i in range(n_valid):
        fid = valid_ids[i]
        counts[faces[fid, 0]] += 1
        counts[faces[fid, 1]] += 1
        counts[faces[fid, 2]] += 1

    indptr = np.empty(vertex_count + 1, dtype=np.int64)
    indptr[0] = 0
    for v in range(vertex_count):
        indptr[v + 1] = indptr[v] + counts[v]

    cursor = indptr[:-1].copy()
    indices = np.empty(indptr[vertex_count], dtype=np.int64)
    for i in range(n_valid):
        fid = valid_ids[i]
        a = faces[fid, 0]
        b = faces[fid, 1]
        c = faces[fid, 2]
        indices[cursor[a]] = fid
        cursor[a] += 1
        indices[cursor[b]] = fid
        cursor[b] += 1
        indices[cursor[c]] = fid
        cursor[c] += 1
    return indptr, indices


@njit(cache=True, nogil=True)
def _flag_non_manifold_vertices(
    faces: np.ndarray,
    indptr: np.ndarray,
    incident_faces: np.ndarray,
    vertex_count: int,
) -> np.ndarray:
    """Flag vertices with >1 edge-connected incident fan or a branching spoke (>=3 faces)."""
    flagged = np.zeros(vertex_count, dtype=np.bool_)
    for vid in range(vertex_count):
        start = indptr[vid]
        end = indptr[vid + 1]
        deg = end - start
        if deg <= 1:
            continue

        nb0 = np.empty(deg, dtype=np.int64)
        nb1 = np.empty(deg, dtype=np.int64)
        for i in range(deg):
            fid = incident_faces[start + i]
            a = faces[fid, 0]
            b = faces[fid, 1]
            c = faces[fid, 2]
            if a == vid:
                nb0[i] = b
                nb1[i] = c
            elif b == vid:
                nb0[i] = a
                nb1[i] = c
            else:
                nb0[i] = a
                nb1[i] = b

        has_branch = False
        for i in range(deg):
            u = nb0[i]
            v = nb1[i]
            cu = 0
            cv = 0
            for j in range(deg):
                if nb0[j] == u or nb1[j] == u:
                    cu += 1
                if nb0[j] == v or nb1[j] == v:
                    cv += 1
            if cu >= 3 or cv >= 3:
                has_branch = True
                break
        if has_branch:
            flagged[vid] = True
            continue

        # Check whether all incident faces form a single edge-connected fan via DFS.
        visited = np.zeros(deg, dtype=np.bool_)
        stack = np.empty(deg, dtype=np.int64)
        visited[0] = True
        stack[0] = 0
        sp = 1
        reached = 1
        while sp > 0:
            sp -= 1
            cur = stack[sp]
            u = nb0[cur]
            v = nb1[cur]
            for j in range(deg):
                if not visited[j]:
                    if nb0[j] == u or nb1[j] == u or nb0[j] == v or nb1[j] == v:
                        visited[j] = True
                        stack[sp] = j
                        sp += 1
                        reached += 1
        if reached < deg:
            flagged[vid] = True

    return flagged


def _non_manifold_vertex_fans(
    faces: np.ndarray,
    valid_face_mask: np.ndarray,
    non_manifold_edges: list[tuple[int, int, list[int]]],
    vertex_count: int,
) -> tuple[list[int], dict[int, list[list[int]]]]:
    """Detect vertices with >1 edge-connected incident fan or branching non-manifold fans."""
    valid_ids = np.flatnonzero(valid_face_mask)
    if not len(valid_ids):
        return [], {}

    indptr, incident_faces = _build_vertex_face_csr(faces, valid_ids, vertex_count)
    flagged = _flag_non_manifold_vertices(faces, indptr, incident_faces, vertex_count)
    candidate_vids = np.flatnonzero(flagged)
    if not len(candidate_vids):
        return [], {}

    pinch_vertices: list[int] = []
    vertex_fans: dict[int, list[list[int]]] = {}
    for vid_raw in candidate_vids:
        vid = int(vid_raw)
        fids = [int(x) for x in incident_faces[indptr[vid] : indptr[vid + 1]]]
        if len(fids) <= 1:
            continue
        neighbor_to_faces: dict[int, list[int]] = {}
        for fid in fids:
            tri = faces[fid]
            for j in range(3):
                nb = int(tri[j])
                if nb != vid:
                    neighbor_to_faces.setdefault(nb, []).append(fid)

        local_adj: dict[int, list[int]] = {fid: [] for fid in fids}
        has_branch = False
        for spoke_faces in neighbor_to_faces.values():
            if len(spoke_faces) >= 3:
                has_branch = True
            if len(spoke_faces) >= 2:
                first_f = spoke_faces[0]
                for other_f in spoke_faces[1:]:
                    local_adj[first_f].append(other_f)
                    local_adj[other_f].append(first_f)

        visited: set[int] = set()
        fans: list[list[int]] = []
        for fid in fids:
            if fid in visited:
                continue
            stack = [fid]
            visited.add(fid)
            fan: list[int] = []
            while stack:
                cur = stack.pop()
                fan.append(cur)
                for nxt in local_adj[cur]:
                    if nxt not in visited:
                        visited.add(nxt)
                        stack.append(nxt)
            fans.append(fan)

        if len(fans) > 1 or has_branch:
            pinch_vertices.append(vid)
            vertex_fans[vid] = fans

    return pinch_vertices, vertex_fans


def _detect_duplicate_vertices(
    vertices: np.ndarray,
    vertex_normals: np.ndarray,
    has_normal: np.ndarray,
    referenced: np.ndarray,
    tolerance: float,
    chunk_size: int = 250_000,
) -> tuple[list[tuple[int, int]], int]:
    """Detect coincident duplicate vertices while distinguishing opposite-facing thin sheets."""
    if len(vertices) < 2 or tolerance <= 0.0:
        return [], 0

    ref_ids = np.flatnonzero(referenced)
    if len(ref_ids) < 2:
        return [], 0

    finite_mask = np.isfinite(vertices[ref_ids]).all(axis=1)
    ref_ids = ref_ids[finite_mask]
    if len(ref_ids) < 2:
        return [], 0

    points = vertices[ref_ids]
    tree = cKDTree(points)
    duplicate_pairs: list[tuple[int, int]] = []
    thin_sheet_pairs = 0

    workers = _default_validation_workers()
    for start in range(0, len(ref_ids), chunk_size):
        stop = min(start + chunk_size, len(ref_ids))
        neighbors_list = tree.query_ball_point(points[start:stop], r=tolerance, workers=workers)
        for offset, nbs in enumerate(neighbors_list):
            local_i = start + offset
            vi = int(ref_ids[local_i])
            for local_j in nbs:
                if local_j <= local_i:
                    continue
                vj = int(ref_ids[local_j])
                if has_normal[vi] and has_normal[vj]:
                    dot = float(np.dot(vertex_normals[vi], vertex_normals[vj]))
                    if dot < _OPPOSITE_NORMAL_DOT:
                        thin_sheet_pairs += 1
                        continue
                duplicate_pairs.append((vi, vj))

    return duplicate_pairs, thin_sheet_pairs
