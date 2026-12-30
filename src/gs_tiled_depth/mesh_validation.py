"""General mesh topology validation, chunked defect detection, and USD readback checks."""

from __future__ import annotations

import gc
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import trimesh
from numba import njit
from scipy.spatial import cKDTree

from .mesh_cleaning import _packed_edge_component_labels
from .mesh_geometry import _face_centers_and_geometry
from .mesh_topology import (
    _FACE_BATCH_SIZE,
    _UINT32_MAX,
    _boundary_loops,
    _face_adjacency_pairs,
    _unique_face_keep_mask,
    edge_topology_counts,
)

_DEGENERATE_AREA_EPS = 1e-12
_T_JUNCTION_PARAM_EPS = 0.02
_OPPOSITE_NORMAL_DOT = -0.5
_TRACKED_DEFECT_KEYS = (
    "non_manifold_edges",
    "non_manifold_vertices",
    "self_intersections",
    "t_junctions",
    "degenerate_faces",
    "duplicate_faces",
    "winding_inconsistencies",
)


def _default_validation_workers() -> int:
    """Return bounded worker count for concurrent topology validation scans."""
    return min(6, max(1, os.cpu_count() or 1))


def default_topology_validation_settings() -> dict[str, Any]:
    """Return default settings for mesh topology validation and optional repair."""
    return {
        "enabled": False,
        "mode": "validate",
        "check_self_intersections": True,
        "check_t_junctions": True,
        "repair_non_manifold": True,
        "repair_t_junctions": True,
        "repair_self_intersections": True,
        "repair_winding": True,
        "merge_coincident_vertices": True,
        "vertex_merge_tolerance_voxels": 0.05,
        "t_junction_tolerance_voxels": 0.1,
        "max_t_junction_face_growth_ratio": 0.05,
        "small_loop_max_edges": 32,
        "small_loop_max_diameter": 0.1,
        "small_component_max_area": 0.5,
        "chunk_face_budget": 250_000,
        "max_reported_locations": 256,
        "validate_usd_readback": False,
    }


def _resolve_settings(settings: dict[str, Any] | None) -> dict[str, Any]:
    resolved = default_topology_validation_settings()
    if settings:
        resolved.update(settings)
    return resolved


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


@njit(cache=True, nogil=True)
def _cross3(a0: float, a1: float, a2: float, b0: float, b1: float, b2: float):
    return (a1 * b2 - a2 * b1, a2 * b0 - a0 * b2, a0 * b1 - a1 * b0)


@njit(cache=True, nogil=True)
def _segment_intersects_triangle(
    p0x: float,
    p0y: float,
    p0z: float,
    p1x: float,
    p1y: float,
    p1z: float,
    v0x: float,
    v0y: float,
    v0z: float,
    v1x: float,
    v1y: float,
    v1z: float,
    v2x: float,
    v2y: float,
    v2z: float,
) -> bool:
    """Moller-Trumbore strict interior segment-triangle intersection test."""
    eps = 1e-12
    e1x, e1y, e1z = v1x - v0x, v1y - v0y, v1z - v0z
    e2x, e2y, e2z = v2x - v0x, v2y - v0y, v2z - v0z
    dx, dy, dz = p1x - p0x, p1y - p0y, p1z - p0z
    hx, hy, hz = _cross3(dx, dy, dz, e2x, e2y, e2z)
    det = e1x * hx + e1y * hy + e1z * hz
    if abs(det) < eps:
        return False
    inv_det = 1.0 / det
    sx, sy, sz = p0x - v0x, p0y - v0y, p0z - v0z
    u = (sx * hx + sy * hy + sz * hz) * inv_det
    if u < -1e-9 or u > 1.0 + 1e-9:
        return False
    qx, qy, qz = _cross3(sx, sy, sz, e1x, e1y, e1z)
    v = (dx * qx + dy * qy + dz * qz) * inv_det
    if v < -1e-9 or u + v > 1.0 + 1e-9:
        return False
    t = (e2x * qx + e2y * qy + e2z * qz) * inv_det
    return t > 1e-7 and t < 1.0 - 1e-7


@njit(cache=True, nogil=True)
def _point_in_triangle_2d(
    px: float,
    py: float,
    ax: float,
    ay: float,
    bx: float,
    by: float,
    cx: float,
    cy: float,
) -> bool:
    d1 = (px - bx) * (ay - by) - (ax - bx) * (py - by)
    d2 = (px - cx) * (by - cy) - (bx - cx) * (py - cy)
    d3 = (px - ax) * (cy - ay) - (cx - ax) * (py - ay)
    has_neg = (d1 < -1e-11) or (d2 < -1e-11) or (d3 < -1e-11)
    has_pos = (d1 > 1e-11) or (d2 > 1e-11) or (d3 > 1e-11)
    return not (has_neg and has_pos)


@njit(cache=True, nogil=True)
def _segments_intersect_2d(
    ax: float,
    ay: float,
    bx: float,
    by: float,
    cx: float,
    cy: float,
    dx: float,
    dy: float,
) -> bool:
    def orient(px, py, qx, qy, rx, ry):
        return (qx - px) * (ry - py) - (qy - py) * (rx - px)

    o1 = orient(ax, ay, bx, by, cx, cy)
    o2 = orient(ax, ay, bx, by, dx, dy)
    o3 = orient(cx, cy, dx, dy, ax, ay)
    o4 = orient(cx, cy, dx, dy, bx, by)
    return ((o1 > 1e-11 and o2 < -1e-11) or (o1 < -1e-11 and o2 > 1e-11)) and (
        (o3 > 1e-11 and o4 < -1e-11) or (o3 < -1e-11 and o4 > 1e-11)
    )


@njit(cache=True, nogil=True)
def _triangles_intersect(t1: np.ndarray, t2: np.ndarray) -> bool:
    """Return True if two non-vertex-sharing 3D triangles properly intersect."""
    # Quick AABB reject.
    for axis in range(3):
        min1 = min(t1[0, axis], t1[1, axis], t1[2, axis])
        max1 = max(t1[0, axis], t1[1, axis], t1[2, axis])
        min2 = min(t2[0, axis], t2[1, axis], t2[2, axis])
        max2 = max(t2[0, axis], t2[1, axis], t2[2, axis])
        if max1 < min2 - 1e-12 or max2 < min1 - 1e-12:
            return False

    # Plane of t1 vs vertices of t2.
    n1x, n1y, n1z = _cross3(
        t1[1, 0] - t1[0, 0],
        t1[1, 1] - t1[0, 1],
        t1[1, 2] - t1[0, 2],
        t1[2, 0] - t1[0, 0],
        t1[2, 1] - t1[0, 1],
        t1[2, 2] - t1[0, 2],
    )
    n1_len = (n1x * n1x + n1y * n1y + n1z * n1z) ** 0.5
    if n1_len < 1e-15:
        return False
    d0 = (
        (t2[0, 0] - t1[0, 0]) * n1x + (t2[0, 1] - t1[0, 1]) * n1y + (t2[0, 2] - t1[0, 2]) * n1z
    ) / n1_len
    d1 = (
        (t2[1, 0] - t1[0, 0]) * n1x + (t2[1, 1] - t1[0, 1]) * n1y + (t2[1, 2] - t1[0, 2]) * n1z
    ) / n1_len
    d2 = (
        (t2[2, 0] - t1[0, 0]) * n1x + (t2[2, 1] - t1[0, 1]) * n1y + (t2[2, 2] - t1[0, 2]) * n1z
    ) / n1_len

    tol = 1e-9
    if (d0 > tol and d1 > tol and d2 > tol) or (d0 < -tol and d1 < -tol and d2 < -tol):
        return False

    # Coplanar overlap test.
    if abs(d0) <= tol and abs(d1) <= tol and abs(d2) <= tol:
        ax = abs(n1x)
        ay = abs(n1y)
        az = abs(n1z)
        if ax >= ay and ax >= az:
            c0, c1 = 1, 2
        elif ay >= az:
            c0, c1 = 0, 2
        else:
            c0, c1 = 0, 1
        # Check edge crossings in dominant 2D projection.
        for i in range(3):
            ni = (i + 1) % 3
            for j in range(3):
                nj = (j + 1) % 3
                if _segments_intersect_2d(
                    t1[i, c0],
                    t1[i, c1],
                    t1[ni, c0],
                    t1[ni, c1],
                    t2[j, c0],
                    t2[j, c1],
                    t2[nj, c0],
                    t2[nj, c1],
                ):
                    return True
        # Check centroid containment.
        m1x = (t1[0, c0] + t1[1, c0] + t1[2, c0]) / 3.0
        m1y = (t1[0, c1] + t1[1, c1] + t1[2, c1]) / 3.0
        if _point_in_triangle_2d(
            m1x, m1y, t2[0, c0], t2[0, c1], t2[1, c0], t2[1, c1], t2[2, c0], t2[2, c1]
        ):
            return True
        m2x = (t2[0, c0] + t2[1, c0] + t2[2, c0]) / 3.0
        m2y = (t2[0, c1] + t2[1, c1] + t2[2, c1]) / 3.0
        if _point_in_triangle_2d(
            m2x, m2y, t1[0, c0], t1[0, c1], t1[1, c0], t1[1, c1], t1[2, c0], t1[2, c1]
        ):
            return True
        return False

    # Test edges of t2 against t1 and edges of t1 against t2.
    for i in range(3):
        j = (i + 1) % 3
        if _segment_intersects_triangle(
            t2[i, 0],
            t2[i, 1],
            t2[i, 2],
            t2[j, 0],
            t2[j, 1],
            t2[j, 2],
            t1[0, 0],
            t1[0, 1],
            t1[0, 2],
            t1[1, 0],
            t1[1, 1],
            t1[1, 2],
            t1[2, 0],
            t1[2, 1],
            t1[2, 2],
        ):
            return True
        if _segment_intersects_triangle(
            t1[i, 0],
            t1[i, 1],
            t1[i, 2],
            t1[j, 0],
            t1[j, 1],
            t1[j, 2],
            t2[0, 0],
            t2[0, 1],
            t2[0, 2],
            t2[1, 0],
            t2[1, 1],
            t2[1, 2],
            t2[2, 0],
            t2[2, 1],
            t2[2, 2],
        ):
            return True
    return False


@njit(cache=True)
def _pack_cell_entries(
    normal_local: np.ndarray,
    lo_cells: np.ndarray,
    hi_cells: np.ndarray,
    use_bitpack: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """Emit (cell_key, local_face_index) arrays for all occupied AABB cells."""
    n = len(normal_local)
    total = 0
    for idx in range(n):
        dx = hi_cells[idx, 0] - lo_cells[idx, 0] + 1
        dy = hi_cells[idx, 1] - lo_cells[idx, 1] + 1
        dz = hi_cells[idx, 2] - lo_cells[idx, 2] + 1
        total += dx * dy * dz

    keys = np.empty(total, dtype=np.uint64)
    lids = np.empty(total, dtype=np.int32)
    out = 0
    for idx in range(n):
        la = np.int32(normal_local[idx])
        x0 = lo_cells[idx, 0]
        y0 = lo_cells[idx, 1]
        z0 = lo_cells[idx, 2]
        x1 = hi_cells[idx, 0]
        y1 = hi_cells[idx, 1]
        z1 = hi_cells[idx, 2]
        for cx in range(x0, x1 + 1):
            for cy in range(y0, y1 + 1):
                for cz in range(z0, z1 + 1):
                    if use_bitpack:
                        key = (
                            (np.uint64(cx) << np.uint64(42))
                            | (np.uint64(cy) << np.uint64(21))
                            | np.uint64(cz)
                        )
                    else:
                        key = (
                            (np.uint64(cx) * np.uint64(73856093))
                            ^ (np.uint64(cy) * np.uint64(19349663))
                            ^ (np.uint64(cz) * np.uint64(83492791))
                        )
                    keys[out] = key
                    lids[out] = la
                    out += 1
    return keys, lids


@njit(cache=True, nogil=True)
def _load_triangle(vertices: np.ndarray, v0: int, v1: int, v2: int, out: np.ndarray) -> None:
    out[0, 0] = vertices[v0, 0]
    out[0, 1] = vertices[v0, 1]
    out[0, 2] = vertices[v0, 2]
    out[1, 0] = vertices[v1, 0]
    out[1, 1] = vertices[v1, 1]
    out[1, 2] = vertices[v1, 2]
    out[2, 0] = vertices[v2, 0]
    out[2, 1] = vertices[v2, 1]
    out[2, 2] = vertices[v2, 2]


@njit(cache=True, nogil=True)
def _scan_sorted_cell_pairs(
    cell_keys: np.ndarray,
    local_ids: np.ndarray,
    valid_ids: np.ndarray,
    faces: np.ndarray,
    vertices: np.ndarray,
    bmin: np.ndarray,
    bmax: np.ndarray,
    start_idx: int,
    stop_idx: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Test triangle pairs inside contiguous equal-cell runs with canonical fa < fb order."""
    eps = 1e-12
    cap = 1024
    out_a = np.empty(cap, dtype=np.int64)
    out_b = np.empty(cap, dtype=np.int64)
    ta = np.empty((3, 3), dtype=np.float64)
    tb = np.empty((3, 3), dtype=np.float64)
    count = 0

    run_start = start_idx
    while run_start < stop_idx:
        key = cell_keys[run_start]
        run_end = run_start + 1
        while run_end < stop_idx and cell_keys[run_end] == key:
            run_end += 1
        if run_end - run_start >= 2:
            for i in range(run_start, run_end - 1):
                la = local_ids[i]
                fa = valid_ids[la]
                min_a0, min_a1, min_a2 = bmin[la, 0], bmin[la, 1], bmin[la, 2]
                max_a0, max_a1, max_a2 = bmax[la, 0], bmax[la, 1], bmax[la, 2]
                f0, f1, f2 = faces[fa, 0], faces[fa, 1], faces[fa, 2]
                loaded_a = False
                for j in range(i + 1, run_end):
                    lb = local_ids[j]
                    if la == lb:
                        continue
                    if (
                        max_a0 < bmin[lb, 0] - eps
                        or bmax[lb, 0] < min_a0 - eps
                        or max_a1 < bmin[lb, 1] - eps
                        or bmax[lb, 1] < min_a1 - eps
                        or max_a2 < bmin[lb, 2] - eps
                        or bmax[lb, 2] < min_a2 - eps
                    ):
                        continue
                    fb = valid_ids[lb]
                    g0, g1, g2 = faces[fb, 0], faces[fb, 1], faces[fb, 2]
                    if (
                        g0 == f0
                        or g0 == f1
                        or g0 == f2
                        or g1 == f0
                        or g1 == f1
                        or g1 == f2
                        or g2 == f0
                        or g2 == f1
                        or g2 == f2
                    ):
                        continue
                    if not loaded_a:
                        _load_triangle(vertices, f0, f1, f2, ta)
                        loaded_a = True
                    _load_triangle(vertices, g0, g1, g2, tb)
                    if _triangles_intersect(ta, tb):
                        if count == cap:
                            new_cap = cap * 2
                            new_a = np.empty(new_cap, dtype=np.int64)
                            new_b = np.empty(new_cap, dtype=np.int64)
                            new_a[:count] = out_a
                            new_b[:count] = out_b
                            out_a = new_a
                            out_b = new_b
                            cap = new_cap
                        if fa < fb:
                            out_a[count] = fa
                            out_b[count] = fb
                        else:
                            out_a[count] = fb
                            out_b[count] = fa
                        count += 1
        run_start = run_end
    return out_a[:count], out_b[:count]


@njit(cache=True, nogil=True)
def _lower_bound(arr: np.ndarray, target: float) -> int:
    lo = 0
    hi = len(arr)
    while lo < hi:
        mid = (lo + hi) // 2
        if arr[mid] < target:
            lo = mid + 1
        else:
            hi = mid
    return lo


@njit(cache=True, nogil=True)
def _upper_bound(arr: np.ndarray, target: float) -> int:
    lo = 0
    hi = len(arr)
    while lo < hi:
        mid = (lo + hi) // 2
        if arr[mid] <= target:
            lo = mid + 1
        else:
            hi = mid
    return lo


@njit(cache=True, nogil=True)
def _scan_large_vs_normal_pairs(
    large_local: np.ndarray,
    normal_sorted: np.ndarray,
    normal_bmin_axis: np.ndarray,
    axis: int,
    large_threshold: float,
    valid_ids: np.ndarray,
    faces: np.ndarray,
    vertices: np.ndarray,
    bmin: np.ndarray,
    bmax: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Test oversized faces against normal-sized faces via exact axis sweep-and-prune."""
    eps = 1e-12
    cap = 256
    out_a = np.empty(cap, dtype=np.int64)
    out_b = np.empty(cap, dtype=np.int64)
    ta = np.empty((3, 3), dtype=np.float64)
    tb = np.empty((3, 3), dtype=np.float64)
    count = 0

    for idx in range(len(large_local)):
        la = large_local[idx]
        fa = valid_ids[la]
        min_a0, min_a1, min_a2 = bmin[la, 0], bmin[la, 1], bmin[la, 2]
        max_a0, max_a1, max_a2 = bmax[la, 0], bmax[la, 1], bmax[la, 2]
        f0, f1, f2 = faces[fa, 0], faces[fa, 1], faces[fa, 2]
        loaded_a = False

        # Every normal face has extent <= large_threshold along all axes, so any
        # overlapping face has bmin[axis] in [bmin[la, axis] - large_threshold - eps,
        # bmax[la, axis] + eps].
        lo = _lower_bound(normal_bmin_axis, bmin[la, axis] - large_threshold - eps)
        hi = _upper_bound(normal_bmin_axis, bmax[la, axis] + eps)
        for k in range(lo, hi):
            lb = normal_sorted[k]
            if (
                max_a0 < bmin[lb, 0] - eps
                or bmax[lb, 0] < min_a0 - eps
                or max_a1 < bmin[lb, 1] - eps
                or bmax[lb, 1] < min_a1 - eps
                or max_a2 < bmin[lb, 2] - eps
                or bmax[lb, 2] < min_a2 - eps
            ):
                continue
            fb = valid_ids[lb]
            g0, g1, g2 = faces[fb, 0], faces[fb, 1], faces[fb, 2]
            if (
                g0 == f0
                or g0 == f1
                or g0 == f2
                or g1 == f0
                or g1 == f1
                or g1 == f2
                or g2 == f0
                or g2 == f1
                or g2 == f2
            ):
                continue
            if not loaded_a:
                _load_triangle(vertices, f0, f1, f2, ta)
                loaded_a = True
            _load_triangle(vertices, g0, g1, g2, tb)
            if _triangles_intersect(ta, tb):
                if count == cap:
                    new_cap = cap * 2
                    new_a = np.empty(new_cap, dtype=np.int64)
                    new_b = np.empty(new_cap, dtype=np.int64)
                    new_a[:count] = out_a
                    new_b[:count] = out_b
                    out_a = new_a
                    out_b = new_b
                    cap = new_cap
                if fa < fb:
                    out_a[count] = fa
                    out_b[count] = fb
                else:
                    out_a[count] = fb
                    out_b[count] = fa
                count += 1
    return out_a[:count], out_b[:count]


@njit(cache=True, nogil=True)
def _scan_large_vs_large_pairs(
    large_sorted: np.ndarray,
    large_bmin_axis: np.ndarray,
    axis: int,
    valid_ids: np.ndarray,
    faces: np.ndarray,
    vertices: np.ndarray,
    bmin: np.ndarray,
    bmax: np.ndarray,
    start_idx: int,
    stop_idx: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Test oversized face pairs via exact sorted-axis sweep-and-prune."""
    eps = 1e-12
    n_large = len(large_sorted)
    cap = 256
    out_a = np.empty(cap, dtype=np.int64)
    out_b = np.empty(cap, dtype=np.int64)
    ta = np.empty((3, 3), dtype=np.float64)
    tb = np.empty((3, 3), dtype=np.float64)
    count = 0

    for i in range(start_idx, stop_idx):
        la = large_sorted[i]
        fa = valid_ids[la]
        min_a0, min_a1, min_a2 = bmin[la, 0], bmin[la, 1], bmin[la, 2]
        max_a0, max_a1, max_a2 = bmax[la, 0], bmax[la, 1], bmax[la, 2]
        limit = bmax[la, axis] + eps
        f0, f1, f2 = faces[fa, 0], faces[fa, 1], faces[fa, 2]
        loaded_a = False
        for j in range(i + 1, n_large):
            if large_bmin_axis[j] > limit:
                break
            lb = large_sorted[j]
            if (
                max_a0 < bmin[lb, 0] - eps
                or bmax[lb, 0] < min_a0 - eps
                or max_a1 < bmin[lb, 1] - eps
                or bmax[lb, 1] < min_a1 - eps
                or max_a2 < bmin[lb, 2] - eps
                or bmax[lb, 2] < min_a2 - eps
            ):
                continue
            fb = valid_ids[lb]
            g0, g1, g2 = faces[fb, 0], faces[fb, 1], faces[fb, 2]
            if (
                g0 == f0
                or g0 == f1
                or g0 == f2
                or g1 == f0
                or g1 == f1
                or g1 == f2
                or g2 == f0
                or g2 == f1
                or g2 == f2
            ):
                continue
            if not loaded_a:
                _load_triangle(vertices, f0, f1, f2, ta)
                loaded_a = True
            _load_triangle(vertices, g0, g1, g2, tb)
            if _triangles_intersect(ta, tb):
                if count == cap:
                    new_cap = cap * 2
                    new_a = np.empty(new_cap, dtype=np.int64)
                    new_b = np.empty(new_cap, dtype=np.int64)
                    new_a[:count] = out_a
                    new_b[:count] = out_b
                    out_a = new_a
                    out_b = new_b
                    cap = new_cap
                if fa < fb:
                    out_a[count] = fa
                    out_b[count] = fb
                else:
                    out_a[count] = fb
                    out_b[count] = fa
                count += 1
    return out_a[:count], out_b[:count]


def _detect_self_intersections_chunked(
    vertices: np.ndarray,
    faces: np.ndarray,
    valid_face_mask: np.ndarray,
    *,
    voxel_size: float,
    chunk_face_budget: int,
) -> list[tuple[int, int]]:
    """Detect triangle self-intersections using spatial broad phase and chunk ownership."""
    valid_ids = np.flatnonzero(valid_face_mask)
    n_valid = len(valid_ids)
    if n_valid < 2:
        return []

    verts_c = np.ascontiguousarray(vertices, dtype=np.float64)
    faces_c = np.ascontiguousarray(faces)
    bmin = np.empty((n_valid, 3), dtype=np.float64)
    bmax = np.empty((n_valid, 3), dtype=np.float64)
    for start in range(0, n_valid, _FACE_BATCH_SIZE):
        stop = min(start + _FACE_BATCH_SIZE, n_valid)
        tri_b = verts_c[faces_c[valid_ids[start:stop]]]
        bmin[start:stop] = tri_b.min(axis=1)
        bmax[start:stop] = tri_b.max(axis=1)
    max_dims = (bmax - bmin).max(axis=1)
    p90 = float(np.percentile(max_dims, 90)) if n_valid > 10 else float(np.max(max_dims))
    cell_size = max(float(voxel_size) * 2.0, p90 * 1.5, 1e-6)

    large_threshold = 2.0 * cell_size
    is_large = max_dims > large_threshold
    del max_dims
    normal_local = np.ascontiguousarray(np.flatnonzero(~is_large), dtype=np.int64)
    large_local = np.ascontiguousarray(np.flatnonzero(is_large), dtype=np.int64)
    del is_large

    found: set[tuple[int, int]] = set()
    budget = max(1, int(chunk_face_budget))
    eps = 1e-12
    workers = _default_validation_workers()

    # 1. Normal faces via Numba-packed sorted spatial cell-key table in bounded chunks.
    if len(normal_local) >= 2 and n_valid <= np.iinfo(np.int32).max:
        origin = bmin[normal_local].min(axis=0)
        inv_cell = 1.0 / cell_size
        lo_cells = np.maximum(
            0, np.floor((bmin[normal_local] - eps - origin) * inv_cell).astype(np.int64)
        )
        hi_cells = np.maximum(
            lo_cells, np.floor((bmax[normal_local] + eps - origin) * inv_cell).astype(np.int64)
        )
        use_bitpack = bool(int(hi_cells.max()) <= 0x1FFFFF)
        cell_keys, local_ids = _pack_cell_entries(normal_local, lo_cells, hi_cells, use_bitpack)
        del lo_cells, hi_cells
        order = np.argsort(cell_keys, kind="quicksort")
        cell_keys = np.ascontiguousarray(cell_keys[order])
        local_ids = np.ascontiguousarray(local_ids[order])
        del order

        total_entries = len(cell_keys)
        chunks: list[tuple[int, int]] = []
        start = 0
        while start < total_entries:
            stop = min(start + budget, total_entries)
            # Align chunk boundary to the end of the current cell run so pairs in one cell
            # are never split across chunks.
            if stop < total_entries:
                last_key = cell_keys[stop - 1]
                while stop < total_entries and cell_keys[stop] == last_key:
                    stop += 1
            chunks.append((start, stop))
            start = stop

        if workers > 1 and len(chunks) > 1:
            with ThreadPoolExecutor(max_workers=min(workers, len(chunks))) as executor:
                futures = [
                    executor.submit(
                        _scan_sorted_cell_pairs,
                        cell_keys,
                        local_ids,
                        valid_ids,
                        faces_c,
                        verts_c,
                        bmin,
                        bmax,
                        s,
                        e,
                    )
                    for s, e in chunks
                ]
                for fut in futures:
                    pa, pb = fut.result()
                    for fa, fb in zip(pa.tolist(), pb.tolist(), strict=True):
                        found.add((fa, fb))
        else:
            for s, e in chunks:
                pa, pb = _scan_sorted_cell_pairs(
                    cell_keys, local_ids, valid_ids, faces_c, verts_c, bmin, bmax, s, e
                )
                for fa, fb in zip(pa.tolist(), pb.tolist(), strict=True):
                    found.add((fa, fb))
        del cell_keys, local_ids

    # 2. Oversized faces via exact sorted-axis sweep-and-prune across balanced workers.
    if len(large_local):
        scene_span = bmax.max(axis=0) - bmin.min(axis=0)
        axis = int(np.argmax(scene_span))
        chunk_size = max(1, min(budget, (len(large_local) + workers - 1) // workers))

        if len(normal_local):
            norm_order = np.argsort(bmin[normal_local, axis], kind="quicksort")
            normal_sorted = np.ascontiguousarray(normal_local[norm_order], dtype=np.int64)
            normal_bmin_axis = np.ascontiguousarray(bmin[normal_sorted, axis], dtype=np.float64)
            del norm_order
            large_chunks = [
                (s, min(s + chunk_size, len(large_local)))
                for s in range(0, len(large_local), chunk_size)
            ]
            if workers > 1 and len(large_chunks) > 1:
                with ThreadPoolExecutor(max_workers=min(workers, len(large_chunks))) as executor:
                    futures = [
                        executor.submit(
                            _scan_large_vs_normal_pairs,
                            large_local[s:e],
                            normal_sorted,
                            normal_bmin_axis,
                            axis,
                            large_threshold,
                            valid_ids,
                            faces_c,
                            verts_c,
                            bmin,
                            bmax,
                        )
                        for s, e in large_chunks
                    ]
                    for fut in futures:
                        pa, pb = fut.result()
                        for fa, fb in zip(pa.tolist(), pb.tolist(), strict=True):
                            found.add((fa, fb))
            else:
                for s, e in large_chunks:
                    pa, pb = _scan_large_vs_normal_pairs(
                        large_local[s:e],
                        normal_sorted,
                        normal_bmin_axis,
                        axis,
                        large_threshold,
                        valid_ids,
                        faces_c,
                        verts_c,
                        bmin,
                        bmax,
                    )
                    for fa, fb in zip(pa.tolist(), pb.tolist(), strict=True):
                        found.add((fa, fb))
            del normal_sorted, normal_bmin_axis

        if len(large_local) >= 2:
            large_order = np.argsort(bmin[large_local, axis], kind="quicksort")
            large_sorted = np.ascontiguousarray(large_local[large_order], dtype=np.int64)
            large_bmin_axis = np.ascontiguousarray(bmin[large_sorted, axis], dtype=np.float64)
            del large_order
            pair_chunks = [
                (s, min(s + chunk_size, len(large_sorted)))
                for s in range(0, len(large_sorted), chunk_size)
            ]
            if workers > 1 and len(pair_chunks) > 1:
                with ThreadPoolExecutor(max_workers=min(workers, len(pair_chunks))) as executor:
                    futures = [
                        executor.submit(
                            _scan_large_vs_large_pairs,
                            large_sorted,
                            large_bmin_axis,
                            axis,
                            valid_ids,
                            faces_c,
                            verts_c,
                            bmin,
                            bmax,
                            s,
                            e,
                        )
                        for s, e in pair_chunks
                    ]
                    for fut in futures:
                        pa, pb = fut.result()
                        for fa, fb in zip(pa.tolist(), pb.tolist(), strict=True):
                            found.add((fa, fb))
            else:
                for s, e in pair_chunks:
                    pa, pb = _scan_large_vs_large_pairs(
                        large_sorted,
                        large_bmin_axis,
                        axis,
                        valid_ids,
                        faces_c,
                        verts_c,
                        bmin,
                        bmax,
                        s,
                        e,
                    )
                    for fa, fb in zip(pa.tolist(), pb.tolist(), strict=True):
                        found.add((fa, fb))
            del large_sorted, large_bmin_axis

    del bmin, bmax, normal_local, large_local
    if n_valid >= _FACE_BATCH_SIZE:
        from .mesh_simplification import _trim_free_heap_pages

        gc.collect()
        _trim_free_heap_pages()
    return sorted(found)


def _detect_t_junctions_chunked(
    vertices: np.ndarray,
    faces: np.ndarray,
    valid_face_mask: np.ndarray,
    *,
    tolerance: float,
    chunk_face_budget: int,
) -> list[dict[str, Any]]:
    """Detect T-junctions where a vertex lies strictly inside a non-incident edge."""
    valid_ids = np.flatnonzero(valid_face_mask)
    if not len(valid_ids) or tolerance <= 0.0:
        return []

    vcount = len(vertices)
    valid_faces = faces[valid_ids]
    n_valid = len(valid_faces)
    idx_dtype = np.int32 if max(vcount, len(faces)) <= np.iinfo(np.int32).max else np.int64
    u_arr = np.empty(n_valid * 3, dtype=idx_dtype)
    v_arr = np.empty(n_valid * 3, dtype=idx_dtype)
    f_arr = np.empty(n_valid * 3, dtype=idx_dtype)
    for edge_idx, (c0, c1) in enumerate(((0, 1), (1, 2), (2, 0))):
        sl = slice(edge_idx * n_valid, (edge_idx + 1) * n_valid)
        a = valid_faces[:, c0].astype(idx_dtype, copy=False)
        b = valid_faces[:, c1].astype(idx_dtype, copy=False)
        forward = a < b
        u_arr[sl] = np.where(forward, a, b)
        v_arr[sl] = np.where(forward, b, a)
        f_arr[sl] = valid_ids
    del valid_faces, valid_ids

    if vcount <= _UINT32_MAX:
        keys = (u_arr.astype(np.uint64) << np.uint64(32)) | v_arr.astype(np.uint64)
        order = np.argsort(keys, kind="quicksort")
        keys_s = keys[order]
        del keys
        starts = np.flatnonzero(np.r_[True, keys_s[1:] != keys_s[:-1]])
        del keys_s
    else:
        order = np.lexsort((v_arr, u_arr))
        u_s = u_arr[order]
        v_s = v_arr[order]
        diff = (u_s[1:] != u_s[:-1]) | (v_s[1:] != v_s[:-1])
        starts = np.flatnonzero(np.r_[True, diff])
        del u_s, v_s, diff

    n_half = len(u_arr)
    start_order = order[starts]
    edges_u = u_arr[start_order]
    edges_v = v_arr[start_order]
    del start_order, u_arr, v_arr
    f_s = f_arr[order]
    del f_arr, order

    counts = np.diff(np.r_[starts, n_half])

    boundary_edge_idx = np.flatnonzero(counts == 1)
    if not len(boundary_edge_idx):
        return []
    cand_verts = np.unique(np.concatenate((edges_u[boundary_edge_idx], edges_v[boundary_edge_idx])))
    del boundary_edge_idx
    cand_pts = np.ascontiguousarray(vertices[cand_verts], dtype=np.float64)
    vertex_tree = cKDTree(cand_pts)

    budget = max(1, int(chunk_face_budget))
    found: dict[tuple[int, int, int], dict[str, Any]] = {}
    workers = _default_validation_workers()

    for start in range(0, len(edges_u), budget):
        stop = min(start + budget, len(edges_u))
        sub_u = edges_u[start:stop]
        sub_v = edges_v[start:stop]
        sub_a = vertices[sub_u]
        sub_b = vertices[sub_v]
        sub_vec = sub_b - sub_a
        sub_len_sq = np.sum(sub_vec * sub_vec, axis=1)
        sub_len = np.sqrt(np.maximum(sub_len_sq, 0.0))
        eligible = np.flatnonzero(sub_len > 2.0 * tolerance)
        if not len(eligible):
            continue
        sub_mid = 0.5 * (sub_a[eligible] + sub_b[eligible])
        sub_radii = 0.5 * sub_len[eligible] + tolerance
        hits_list = vertex_tree.query_ball_point(sub_mid, r=sub_radii, workers=workers)
        for rel_i, hits in enumerate(hits_list):
            if not hits:
                continue
            local_ei = int(eligible[rel_i])
            ei = start + local_ei
            a = int(sub_u[local_ei])
            b = int(sub_v[local_ei])
            rs = int(starts[ei])
            rc = int(counts[ei])
            # Incident face vertices of this edge (typically 1–2 faces).
            inc_fids = f_s[rs : rs + rc]
            pa = sub_a[local_ei]
            ab = sub_vec[local_ei]
            len_sq = float(sub_len_sq[local_ei])
            for hi in hits:
                vid = int(cand_verts[hi])
                if vid == a or vid == b:
                    continue
                shares_face = False
                for fid in inc_fids:
                    if (
                        int(faces[fid, 0]) == vid
                        or int(faces[fid, 1]) == vid
                        or int(faces[fid, 2]) == vid
                    ):
                        shares_face = True
                        break
                if shares_face:
                    continue
                pv = cand_pts[hi]
                t = float(np.dot(pv - pa, ab) / len_sq)
                if t <= _T_JUNCTION_PARAM_EPS or t >= 1.0 - _T_JUNCTION_PARAM_EPS:
                    continue
                closest = pa + t * ab
                dist = float(np.linalg.norm(pv - closest))
                if dist <= tolerance:
                    key = (vid, a, b)
                    if key not in found or dist < found[key]["distance"]:
                        found[key] = {
                            "vertex": vid,
                            "edge": (a, b),
                            "faces": [int(x) for x in inc_fids],
                            "t": t,
                            "distance": dist,
                            "point": [float(pv[0]), float(pv[1]), float(pv[2])],
                        }

    del edges_u, edges_v, starts, counts, f_s, cand_verts, cand_pts, vertex_tree
    if n_valid >= _FACE_BATCH_SIZE:
        from .mesh_simplification import _trim_free_heap_pages

        gc.collect()
        _trim_free_heap_pages()
    return [found[k] for k in sorted(found)]


def validate_mesh_topology(
    mesh: trimesh.Trimesh,
    *,
    voxel_size: float = 0.03,
    settings: dict[str, Any] | None = None,
    source_origin: np.ndarray | None = None,
    return_details: bool = False,
) -> dict[str, Any]:
    """Validate mesh topology and return defect counts, locations, and candidate classifications."""
    cfg = _resolve_settings(settings)
    max_locs = int(cfg["max_reported_locations"])
    chunk_budget = int(cfg["chunk_face_budget"])
    origin = np.asarray(source_origin, dtype=np.float64) if source_origin is not None else None

    vertices = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    vcount = len(vertices)
    fcount = len(faces)

    if fcount == 0:
        unused_count = vcount
        counts = {
            "vertices": vcount,
            "faces": 0,
            "degenerate_faces": 0,
            "duplicate_faces": 0,
            "unused_vertices": unused_count,
            "duplicate_vertices": 0,
            "coincident_thin_sheet_pairs": 0,
            "non_manifold_edges": 0,
            "non_manifold_vertices": 0,
            "winding_inconsistencies": 0,
            "boundary_edges": 0,
            "boundary_loops": 0,
            "small_boundary_loop_candidates": 0,
            "connected_components": 0,
            "small_component_candidates": 0,
            "self_intersections": 0,
            "t_junctions": 0,
        }
        empty_loc = _pack_locations([], max_locs, origin)
        report: dict[str, Any] = {
            "is_valid_open_manifold": True,
            "counts": counts,
            "locations": {
                name: dict(empty_loc)
                for name in (
                    "degenerate_faces",
                    "duplicate_faces",
                    "unused_vertices",
                    "duplicate_vertices",
                    "non_manifold_edges",
                    "non_manifold_vertices",
                    "winding_inconsistencies",
                    "self_intersections",
                    "t_junctions",
                )
            },
            "candidates": {"small_boundary_loops": [], "small_components": []},
        }
        if return_details:
            report["_details"] = {
                "degenerate_face_ids": np.empty(0, dtype=np.int64),
                "duplicate_face_ids": np.empty(0, dtype=np.int64),
                "unused_vertex_ids": np.arange(vcount, dtype=np.int64),
                "duplicate_vertex_pairs": [],
                "non_manifold_edges": [],
                "non_manifold_vertex_ids": [],
                "non_manifold_vertex_fans": {},
                "winding_inconsistencies": [],
                "self_intersection_pairs": [],
                "t_junctions": [],
                "boundary_loops": [],
            }
        return report

    # 1. Degenerate faces & face geometry.
    repeated = (
        (faces[:, 0] == faces[:, 1]) | (faces[:, 1] == faces[:, 2]) | (faces[:, 2] == faces[:, 0])
    )
    finite_verts = np.isfinite(vertices).all(axis=1).astype(bool, copy=False)
    finite_face = (
        np.take(finite_verts, faces[:, 0])
        & np.take(finite_verts, faces[:, 1])
        & np.take(finite_verts, faces[:, 2])
    )
    centers, areas, normals = _face_centers_and_geometry(vertices, faces)
    degenerate_mask = (
        repeated | ~finite_face | ~np.isfinite(areas) | (areas <= _DEGENERATE_AREA_EPS)
    )
    degenerate_ids = np.flatnonzero(degenerate_mask)
    valid_face_mask = ~degenerate_mask

    # 2. Duplicate faces.
    unique_keep = _unique_face_keep_mask(faces, vcount)
    duplicate_mask = ~unique_keep & valid_face_mask
    duplicate_ids = np.flatnonzero(duplicate_mask)

    # 3. Unused vertices.
    referenced = np.zeros(vcount, dtype=bool)
    for start in range(0, fcount, _FACE_BATCH_SIZE):
        stop = min(start + _FACE_BATCH_SIZE, fcount)
        referenced[faces[start:stop]] = True
    unused_ids = np.flatnonzero(~referenced)

    # 4. Coincident duplicate vertices vs opposite-facing thin sheets.
    vertex_normals, has_normal = _vertex_normals_safe(
        vertices, faces, normals, areas, valid_face_mask
    )
    merge_tol = float(cfg["vertex_merge_tolerance_voxels"]) * float(voxel_size)
    dup_vertex_pairs, thin_sheet_pairs = _detect_duplicate_vertices(
        vertices, vertex_normals, has_normal, referenced, merge_tol
    )

    # 5 & 7. Non-manifold edges and winding inconsistencies.
    nm_edges, winding_bad = _edge_incidence_analysis(faces, valid_face_mask, vcount)

    # 6. Non-manifold vertex fans.
    nm_vertex_ids, nm_vertex_fans = _non_manifold_vertex_fans(
        faces, valid_face_mask, nm_edges, vcount
    )

    # 8. Boundary edges & small boundary loop candidates.
    clean_valid_faces = faces[valid_face_mask]
    topo_counts = (
        edge_topology_counts(clean_valid_faces, vcount)
        if len(clean_valid_faces)
        else {
            "boundary_edges": 0,
            "non_manifold_edges": 0,
        }
    )
    loops = _boundary_loops(clean_valid_faces) if len(clean_valid_faces) else []
    small_loop_max_edges = int(cfg["small_loop_max_edges"])
    small_loop_max_diam = float(cfg["small_loop_max_diameter"])
    small_loops: list[dict[str, Any]] = []
    small_loop_total = 0
    for loop in loops:
        pts = vertices[np.asarray(loop, dtype=np.int64)]
        if not np.isfinite(pts).all():
            continue
        bmin = pts.min(axis=0)
        bmax = pts.max(axis=0)
        diameter = float(np.linalg.norm(bmax - bmin))
        if len(loop) <= small_loop_max_edges and diameter <= small_loop_max_diam:
            small_loop_total += 1
            if len(small_loops) < max_locs:
                centroid = pts.mean(axis=0)
                if origin is not None:
                    centroid = centroid + origin
                small_loops.append(
                    {
                        "edge_count": int(len(loop)),
                        "diameter": diameter,
                        "centroid": [float(c) for c in centroid],
                        "classification": "small_loop_candidate",
                    }
                )

    # 9. Connected components & small component candidates.
    comp_count = 0
    small_components: list[dict[str, Any]] = []
    small_comp_total = 0
    small_comp_max_area = float(cfg["small_component_max_area"])
    if len(clean_valid_faces):
        valid_ids = np.flatnonzero(valid_face_mask)
        if max(len(clean_valid_faces), vcount) <= np.iinfo(np.int32).max and vcount <= _UINT32_MAX:
            comp_count, comp_labels = _packed_edge_component_labels(
                clean_valid_faces.astype(np.int32, copy=False), vcount
            )
        else:
            from scipy.sparse import coo_matrix
            from scipy.sparse.csgraph import connected_components

            adj = _face_adjacency_pairs(clean_valid_faces, vcount, include_nonmanifold=True)
            rows = np.concatenate((adj[:, 0], adj[:, 1]))
            cols = np.concatenate((adj[:, 1], adj[:, 0]))
            graph = coo_matrix(
                (np.ones(len(rows), dtype=np.uint8), (rows, cols)),
                shape=(len(clean_valid_faces), len(clean_valid_faces)),
            ).tocsr()
            comp_count, comp_labels = connected_components(graph, directed=False)
        valid_areas = areas[valid_ids]
        comp_areas = np.bincount(comp_labels, weights=valid_areas, minlength=comp_count)
        comp_face_counts = np.bincount(comp_labels, minlength=comp_count)
        small_comp_ids = np.flatnonzero(comp_areas < small_comp_max_area)
        small_comp_total = int(len(small_comp_ids))
        valid_centers = centers[valid_ids]
        for cid in small_comp_ids[:max_locs]:
            mask = comp_labels == cid
            c_pts = valid_centers[mask]
            centroid = c_pts.mean(axis=0)
            if origin is not None:
                centroid = centroid + origin
            small_components.append(
                {
                    "component_id": int(cid),
                    "face_count": int(comp_face_counts[cid]),
                    "area": float(comp_areas[cid]),
                    "centroid": [float(c) for c in centroid],
                    "classification": "small_component_candidate",
                }
            )

    # 10. Triangle self-intersections.
    self_intersections: list[tuple[int, int]] = []
    if cfg["check_self_intersections"]:
        self_intersections = _detect_self_intersections_chunked(
            vertices,
            faces,
            valid_face_mask & ~duplicate_mask,
            voxel_size=float(voxel_size),
            chunk_face_budget=chunk_budget,
        )

    # 11. T-junctions.
    t_junctions: list[dict[str, Any]] = []
    if cfg["check_t_junctions"]:
        t_tol = float(cfg["t_junction_tolerance_voxels"]) * float(voxel_size)
        t_junctions = _detect_t_junctions_chunked(
            vertices,
            faces,
            valid_face_mask & ~duplicate_mask,
            tolerance=t_tol,
            chunk_face_budget=chunk_budget,
        )

    # Pack sample locations.
    deg_points = centers[degenerate_ids[:max_locs]] if len(degenerate_ids) else np.empty((0, 3))
    dup_f_points = centers[duplicate_ids[:max_locs]] if len(duplicate_ids) else np.empty((0, 3))
    unused_points = vertices[unused_ids[:max_locs]] if len(unused_ids) else np.empty((0, 3))
    dup_v_points = [
        (0.5 * (vertices[a] + vertices[b])).tolist() for a, b in dup_vertex_pairs[:max_locs]
    ]
    nm_edge_points = [
        (0.5 * (vertices[u] + vertices[v])).tolist() for u, v, _ in nm_edges[:max_locs]
    ]
    nm_vert_points = (
        vertices[np.asarray(nm_vertex_ids[:max_locs], dtype=np.int64)]
        if nm_vertex_ids
        else np.empty((0, 3))
    )
    winding_points = [
        (0.5 * (vertices[u] + vertices[v])).tolist() for u, v, _, _ in winding_bad[:max_locs]
    ]
    si_points = [
        (0.5 * (centers[fa] + centers[fb])).tolist() for fa, fb in self_intersections[:max_locs]
    ]
    tj_points = [item["point"] for item in t_junctions[:max_locs]]

    counts = {
        "vertices": int(vcount),
        "faces": int(fcount),
        "degenerate_faces": int(len(degenerate_ids)),
        "duplicate_faces": int(len(duplicate_ids)),
        "unused_vertices": int(len(unused_ids)),
        "duplicate_vertices": int(len(dup_vertex_pairs)),
        "coincident_thin_sheet_pairs": int(thin_sheet_pairs),
        "non_manifold_edges": int(len(nm_edges)),
        "non_manifold_vertices": int(len(nm_vertex_ids)),
        "winding_inconsistencies": int(len(winding_bad)),
        "boundary_edges": int(topo_counts["boundary_edges"]),
        "boundary_loops": int(len(loops)),
        "small_boundary_loop_candidates": int(small_loop_total),
        "connected_components": int(comp_count),
        "small_component_candidates": int(small_comp_total),
        "self_intersections": int(len(self_intersections)),
        "t_junctions": int(len(t_junctions)),
    }
    is_valid_open_manifold = all(counts[k] == 0 for k in _TRACKED_DEFECT_KEYS)

    def _loc_from_sample(sample_pts: Any, total: int) -> dict[str, Any]:
        loc = _pack_locations(sample_pts, max_locs, origin)
        loc["total"] = int(total)
        loc["truncated"] = int(total) > max_locs
        return loc

    report = {
        "is_valid_open_manifold": bool(is_valid_open_manifold),
        "counts": counts,
        "locations": {
            "degenerate_faces": _loc_from_sample(deg_points, len(degenerate_ids)),
            "duplicate_faces": _loc_from_sample(dup_f_points, len(duplicate_ids)),
            "unused_vertices": _loc_from_sample(unused_points, len(unused_ids)),
            "duplicate_vertices": _loc_from_sample(dup_v_points, len(dup_vertex_pairs)),
            "non_manifold_edges": _loc_from_sample(nm_edge_points, len(nm_edges)),
            "non_manifold_vertices": _loc_from_sample(nm_vert_points, len(nm_vertex_ids)),
            "winding_inconsistencies": _loc_from_sample(winding_points, len(winding_bad)),
            "self_intersections": _loc_from_sample(si_points, len(self_intersections)),
            "t_junctions": _loc_from_sample(tj_points, len(t_junctions)),
        },
        "candidates": {
            "small_boundary_loops": small_loops,
            "small_components": small_components,
        },
    }
    if return_details:
        report["_details"] = {
            "degenerate_face_ids": degenerate_ids,
            "duplicate_face_ids": duplicate_ids,
            "unused_vertex_ids": unused_ids,
            "duplicate_vertex_pairs": dup_vertex_pairs,
            "non_manifold_edges": nm_edges,
            "non_manifold_vertex_ids": nm_vertex_ids,
            "non_manifold_vertex_fans": nm_vertex_fans,
            "winding_inconsistencies": winding_bad,
            "self_intersection_pairs": self_intersections,
            "t_junctions": t_junctions,
            "face_areas": areas,
            "face_normals": normals,
            "face_centers": centers,
            "boundary_loops": loops,
        }
    return report


def bidirectional_surface_error(
    mesh_a: trimesh.Trimesh,
    mesh_b: trimesh.Trimesh,
    *,
    sample_count: int = 20_000,
    seed: int = 42,
) -> dict[str, float]:
    """Compute bidirectional point-to-surface distance metrics between two meshes."""
    if len(mesh_a.faces) == 0 and len(mesh_b.faces) == 0:
        return {
            "a_to_b_mean": 0.0,
            "a_to_b_p95": 0.0,
            "a_to_b_max": 0.0,
            "b_to_a_mean": 0.0,
            "b_to_a_p95": 0.0,
            "b_to_a_max": 0.0,
            "symmetric_p95": 0.0,
            "symmetric_max": 0.0,
        }
    if len(mesh_a.faces) == 0 or len(mesh_b.faces) == 0:
        inf = float("inf")
        return {
            "a_to_b_mean": inf,
            "a_to_b_p95": inf,
            "a_to_b_max": inf,
            "b_to_a_mean": inf,
            "b_to_a_p95": inf,
            "b_to_a_max": inf,
            "symmetric_p95": inf,
            "symmetric_max": inf,
        }

    import open3d as o3d

    def _build_scene(mesh: trimesh.Trimesh) -> o3d.t.geometry.RaycastingScene:
        scene = o3d.t.geometry.RaycastingScene()
        scene.add_triangles(
            o3d.core.Tensor(
                np.ascontiguousarray(mesh.vertices, dtype=np.float32),
                dtype=o3d.core.Dtype.Float32,
            ),
            o3d.core.Tensor(
                np.ascontiguousarray(mesh.faces, dtype=np.uint32),
                dtype=o3d.core.Dtype.UInt32,
            ),
        )
        return scene

    def _query_distances(scene: o3d.t.geometry.RaycastingScene, points: np.ndarray) -> np.ndarray:
        batch_size = 20_000
        chunks: list[np.ndarray] = []
        pts32 = np.ascontiguousarray(points, dtype=np.float32)
        for start in range(0, len(pts32), batch_size):
            stop = min(start + batch_size, len(pts32))
            closest = scene.compute_closest_points(
                o3d.core.Tensor(pts32[start:stop], dtype=o3d.core.Dtype.Float32)
            )
            diff = pts32[start:stop] - closest["points"].numpy()
            chunks.append(np.linalg.norm(diff, axis=1).astype(np.float64))
        return np.concatenate(chunks)

    n = max(1, int(sample_count))
    samples_a, _ = trimesh.sample.sample_surface(mesh_a, n, seed=seed)
    samples_b, _ = trimesh.sample.sample_surface(mesh_b, n, seed=seed + 1)
    scene_a = _build_scene(mesh_a)
    scene_b = _build_scene(mesh_b)
    d_ab = _query_distances(scene_b, np.asarray(samples_a))
    d_ba = _query_distances(scene_a, np.asarray(samples_b))
    sym = np.concatenate((d_ab, d_ba))
    return {
        "a_to_b_mean": float(np.mean(d_ab)),
        "a_to_b_p95": float(np.percentile(d_ab, 95)),
        "a_to_b_max": float(np.max(d_ab)),
        "b_to_a_mean": float(np.mean(d_ba)),
        "b_to_a_p95": float(np.percentile(d_ba, 95)),
        "b_to_a_max": float(np.max(d_ba)),
        "symmetric_p95": float(np.percentile(sym, 95)),
        "symmetric_max": float(np.max(sym)),
    }


def validate_local_edit(
    before_mesh: trimesh.Trimesh,
    after_mesh: trimesh.Trimesh,
    *,
    voxel_size: float = 0.03,
    max_surface_error: float | None = None,
    protected_points: np.ndarray | None = None,
    protected_tolerance: float | None = None,
    settings: dict[str, Any] | None = None,
    sample_count: int = 20_000,
) -> dict[str, Any]:
    """Shared pre/post validation guard for local edits across pipeline stages."""
    before = validate_mesh_topology(before_mesh, voxel_size=voxel_size, settings=settings)
    after = validate_mesh_topology(after_mesh, voxel_size=voxel_size, settings=settings)
    reasons: list[str] = []

    for key in _TRACKED_DEFECT_KEYS:
        if after["counts"][key] > before["counts"][key]:
            reasons.append(f"{key}_increased:{before['counts'][key]}->{after['counts'][key]}")

    surface_error: dict[str, float] | None = None
    if max_surface_error is not None:
        surface_error = bidirectional_surface_error(
            before_mesh, after_mesh, sample_count=sample_count
        )
        if surface_error["symmetric_p95"] > float(max_surface_error):
            reasons.append(
                f"surface_error_exceeded:{surface_error['symmetric_p95']:.6f}>{float(max_surface_error):.6f}"
            )

    protected_coverage: float | None = None
    if protected_points is not None and len(protected_points):
        tol = float(protected_tolerance if protected_tolerance is not None else voxel_size)
        if len(after_mesh.faces) == 0:
            protected_coverage = 0.0
            reasons.append("protected_region_lost")
        else:
            samples, _ = trimesh.sample.sample_surface(after_mesh, max(sample_count, 5000), seed=42)
            tree = cKDTree(np.asarray(samples, dtype=np.float64))
            dists, _ = tree.query(np.asarray(protected_points, dtype=np.float64))
            protected_coverage = float(np.mean(dists <= tol))
            if protected_coverage < 0.99:
                reasons.append(f"protected_coverage_low:{protected_coverage:.4f}<0.9900")

    return {
        "accepted": len(reasons) == 0,
        "reasons": reasons,
        "before": before,
        "after": after,
        "surface_error": surface_error,
        "protected_coverage": protected_coverage,
    }


def validate_usd_readback(
    usd_path: str | Path,
    expected_mesh: trimesh.Trimesh,
    *,
    voxel_size: float = 0.03,
    settings: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Read back an exported USD mesh and verify topology and coordinate fidelity."""
    from .meshio import load_mesh

    path = Path(usd_path)
    loaded = load_mesh(path)
    expected_v = np.asarray(expected_mesh.vertices, dtype=np.float64)
    expected_f = np.asarray(expected_mesh.faces, dtype=np.int64)
    loaded_v = np.asarray(loaded.vertices, dtype=np.float64)
    loaded_f = np.asarray(loaded.faces, dtype=np.int64)

    vertex_match = len(expected_v) == len(loaded_v)
    face_match = len(expected_f) == len(loaded_f)
    max_coord_error: float | None = None
    if vertex_match and len(expected_v):
        max_coord_error = float(np.max(np.abs(expected_v - loaded_v)))
    face_exact_match = bool(face_match and np.array_equal(expected_f, loaded_f))

    # USD stores local float32 coordinates shifted by bounding-box center.
    bounds_scale = float(np.max(np.abs(expected_v))) if len(expected_v) else 1.0
    float32_tol = max(1e-5, bounds_scale * 2e-6)
    readback_report = validate_mesh_topology(loaded, voxel_size=voxel_size, settings=settings)

    passed = (
        vertex_match
        and face_match
        and face_exact_match
        and (max_coord_error is None or max_coord_error <= float32_tol)
    )
    return {
        "passed": bool(passed),
        "path": str(path),
        "vertex_count_match": bool(vertex_match),
        "face_count_match": bool(face_match),
        "face_indices_exact_match": bool(face_exact_match),
        "max_coordinate_error": max_coord_error,
        "coordinate_tolerance": float32_tol,
        "topology": readback_report,
    }
