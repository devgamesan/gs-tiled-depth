"""Spatial-hash self-intersection detection and segment/triangle intersection kernels."""

from __future__ import annotations

import gc
import math
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from numba import njit

from ..mesh_topology import _FACE_BATCH_SIZE
from .manifold import _default_validation_workers

_DEGENERATE_AREA_EPS = 1e-12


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
def _segment_pierces_triangle_interior(
    p00: float,
    p01: float,
    p02: float,
    p10: float,
    p11: float,
    p12: float,
    v00: float,
    v01: float,
    v02: float,
    v10: float,
    v11: float,
    v12: float,
    v20: float,
    v21: float,
    v22: float,
) -> bool:
    """Return True if segment (p0, p1) crosses the strict interior of triangle (v0, v1, v2)."""
    e10 = v10 - v00
    e11 = v11 - v01
    e12 = v12 - v02
    e20 = v20 - v00
    e21 = v21 - v01
    e22 = v22 - v02
    d0 = p10 - p00
    d1 = p11 - p01
    d2 = p12 - p02

    h0 = d1 * e22 - d2 * e21
    h1 = d2 * e20 - d0 * e22
    h2 = d0 * e21 - d1 * e20
    det = e10 * h0 + e11 * h1 + e12 * h2
    if abs(det) <= 1e-12:
        return False
    inv_det = 1.0 / det

    s0 = p00 - v00
    s1 = p01 - v01
    s2 = p02 - v02
    u = inv_det * (s0 * h0 + s1 * h1 + s2 * h2)
    if u <= 1e-9 or u >= 1.0 - 1e-9:
        return False

    q0 = s1 * e12 - s2 * e11
    q1 = s2 * e10 - s0 * e12
    q2 = s0 * e11 - s1 * e10
    v = inv_det * (d0 * q0 + d1 * q1 + d2 * q2)
    if v <= 1e-9 or u + v >= 1.0 - 1e-9:
        return False

    t = inv_det * (e20 * q0 + e21 * q1 + e22 * q2)
    return 1e-9 < t < 1.0 - 1e-9


@njit(cache=True, nogil=True)
def _shared_triangles_intersect(
    vertices: np.ndarray,
    f0: int,
    f1: int,
    f2: int,
    g0: int,
    g1: int,
    g2: int,
) -> bool:
    """Check intersection between triangles sharing 1 vertex or 1 edge without false positives."""
    a0_s = f0 == g0 or f0 == g1 or f0 == g2
    a1_s = f1 == g0 or f1 == g1 or f1 == g2
    a2_s = f2 == g0 or f2 == g1 or f2 == g2
    shared_count = int(a0_s) + int(a1_s) + int(a2_s)
    if shared_count == 3:
        return False  # Duplicate face handled separately.
    if shared_count == 2:
        if not a0_s:
            p, u, v = f0, f1, f2
        elif not a1_s:
            p, u, v = f1, f2, f0
        else:
            p, u, v = f2, f0, f1
        if g0 != u and g0 != v:
            q = g0
        elif g1 != u and g1 != v:
            q = g1
        else:
            q = g2
        ex = vertices[v, 0] - vertices[u, 0]
        ey = vertices[v, 1] - vertices[u, 1]
        ez = vertices[v, 2] - vertices[u, 2]
        px = vertices[p, 0] - vertices[u, 0]
        py = vertices[p, 1] - vertices[u, 1]
        pz = vertices[p, 2] - vertices[u, 2]
        qx = vertices[q, 0] - vertices[u, 0]
        qy = vertices[q, 1] - vertices[u, 1]
        qz = vertices[q, 2] - vertices[u, 2]
        nax = ey * pz - ez * py
        nay = ez * px - ex * pz
        naz = ex * py - ey * px
        nbx = ey * qz - ez * qy
        nby = ez * qx - ex * qz
        nbz = ex * qy - ey * qx
        la2 = nax * nax + nay * nay + naz * naz
        lb2 = nbx * nbx + nby * nby + nbz * nbz
        if la2 <= 1e-24 or lb2 <= 1e-24:
            return False
        dot_nn = nax * nbx + nay * nby + naz * nbz
        return dot_nn > (1.0 - 1e-6) * math.sqrt(la2 * lb2)

    if a0_s:
        su, a1, a2 = f0, f1, f2
    elif a1_s:
        su, a1, a2 = f1, f2, f0
    else:
        su, a1, a2 = f2, f0, f1
    if g0 == su:
        b1, b2 = g1, g2
    elif g1 == su:
        b1, b2 = g2, g0
    else:
        b1, b2 = g0, g1
    return _segment_pierces_triangle_interior(
        vertices[a1, 0],
        vertices[a1, 1],
        vertices[a1, 2],
        vertices[a2, 0],
        vertices[a2, 1],
        vertices[a2, 2],
        vertices[su, 0],
        vertices[su, 1],
        vertices[su, 2],
        vertices[b1, 0],
        vertices[b1, 1],
        vertices[b1, 2],
        vertices[b2, 0],
        vertices[b2, 1],
        vertices[b2, 2],
    ) or _segment_pierces_triangle_interior(
        vertices[b1, 0],
        vertices[b1, 1],
        vertices[b1, 2],
        vertices[b2, 0],
        vertices[b2, 1],
        vertices[b2, 2],
        vertices[su, 0],
        vertices[su, 1],
        vertices[su, 2],
        vertices[a1, 0],
        vertices[a1, 1],
        vertices[a1, 2],
        vertices[a2, 0],
        vertices[a2, 1],
        vertices[a2, 2],
    )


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
                        hit = _shared_triangles_intersect(vertices, f0, f1, f2, g0, g1, g2)
                    else:
                        if not loaded_a:
                            _load_triangle(vertices, f0, f1, f2, ta)
                            loaded_a = True
                        _load_triangle(vertices, g0, g1, g2, tb)
                        hit = _triangles_intersect(ta, tb)
                    if hit:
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
                hit = _shared_triangles_intersect(vertices, f0, f1, f2, g0, g1, g2)
            else:
                if not loaded_a:
                    _load_triangle(vertices, f0, f1, f2, ta)
                    loaded_a = True
                _load_triangle(vertices, g0, g1, g2, tb)
                hit = _triangles_intersect(ta, tb)
            if hit:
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
                hit = _shared_triangles_intersect(vertices, f0, f1, f2, g0, g1, g2)
            else:
                if not loaded_a:
                    _load_triangle(vertices, f0, f1, f2, ta)
                    loaded_a = True
                _load_triangle(vertices, g0, g1, g2, tb)
                hit = _triangles_intersect(ta, tb)
            if hit:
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
        from ..mesh_simplification import _trim_free_heap_pages

        gc.collect()
        _trim_free_heap_pages()
    return sorted(found)
