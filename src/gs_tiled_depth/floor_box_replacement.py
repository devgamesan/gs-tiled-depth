"""Automatic flat-floor replacement with bounded box geometry (Issue #246)."""

from __future__ import annotations

import gc
from collections.abc import Callable
from typing import Any

import mapbox_earcut
import numpy as np
import trimesh
from numba import njit
from scipy.ndimage import binary_closing, binary_fill_holes, distance_transform_edt, gaussian_filter
from scipy.ndimage import label as nd_label
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import ConvexHull

from .console import log as log_message
from .floor_detection import _fit, detect_floors
from .mesh_topology import (
    _FACE_BATCH_SIZE,
    _face_adjacency_pairs,
    _FaceProtection,
    edge_topology_counts,
)

DEFAULT_FLOOR_BOX_SETTINGS: dict[str, float | int] = {
    "max_slope_degrees": 2.0,
    "min_region_area": 0.5,
    "max_residual_p95_voxels": 3.0,
    "grid_cell_voxels": 4.0,
    "closing_iterations": 2,
    "min_box_area": 0.25,
    "min_box_width_voxels": 16.0,
    "max_boxes_per_region": 128,
    "min_coverage_ratio": 0.15,
    "box_thickness_voxels": 3.5,
    "obstacle_clearance_min_voxels": 1.5,
    "obstacle_clearance_max_voxels": 100.0,
    "removal_tolerance_voxels": 3.5,
    "smooth_slab_cell_voxels": 20.0,
    "smooth_slab_sigma_voxels": 80.0,
    "perimeter_blend_width_voxels": 16.0,
    "perimeter_blend_max_delta_voxels": 1.5,
}

# CCW outward-facing triangulation for vertices ordered:
# 0..3: bottom loop (u0,v0), (u1,v0), (u1,v1), (u0,v1)
# 4..7: top loop    (u0,v0), (u1,v0), (u1,v1), (u0,v1)
# In right-handed (u, y, v) where (u, v) has det(basis_u, basis_v) = +1 in (x, z),
# note that x × z = -y, so a CCW loop in (u, v) has downward normal in Y.
# Winding is explicitly oriented at build time using computed triangle normals.
_BOX_FACES_TEMPLATE = np.array(
    [
        # Bottom (-Y)
        [0, 1, 2],
        [0, 2, 3],
        # Top (+Y)
        [4, 6, 5],
        [4, 7, 6],
        # Side v0
        [0, 4, 5],
        [0, 5, 1],
        # Side u1
        [1, 5, 6],
        [1, 6, 2],
        # Side v1
        [2, 6, 7],
        [2, 7, 3],
        # Side u0
        [3, 7, 4],
        [3, 4, 0],
    ],
    dtype=np.int64,
)


def _merge_settings(settings: dict[str, Any] | None) -> dict[str, float | int]:
    merged = dict(DEFAULT_FLOOR_BOX_SETTINGS)
    if settings:
        for key, value in settings.items():
            if key in merged:
                merged[key] = value
    return merged


def _face_areas_and_normals_y_up(
    vertices: np.ndarray, faces: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute upward projected areas, total areas, and centers in batches."""
    n_faces = len(faces)
    upward_areas = np.empty(n_faces, dtype=np.float32)
    total_areas = np.empty(n_faces, dtype=np.float32)
    centers = np.empty((n_faces, 3), dtype=np.float32)
    for start in range(0, n_faces, _FACE_BATCH_SIZE):
        stop = min(start + _FACE_BATCH_SIZE, n_faces)
        tris = vertices[faces[start:stop]]
        cross = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
        upward_areas[start:stop] = cross[:, 1] * 0.5
        total_areas[start:stop] = np.linalg.norm(cross, axis=1) * 0.5
        centers[start:stop] = tris.mean(axis=1)
    return upward_areas, total_areas, centers


def _minimum_area_yaw(points_xz: np.ndarray) -> float:
    """Return yaw angle (radians) of the minimum-area bounding rectangle in XZ."""
    if len(points_xz) < 3:
        return 0.0
    centered = points_xz - points_xz.mean(axis=0)
    if np.ptp(centered[:, 0]) < 1e-6 or np.ptp(centered[:, 1]) < 1e-6:
        return 0.0
    try:
        hull = ConvexHull(centered)
    except Exception:
        return 0.0
    hull_pts = centered[hull.vertices]
    if len(hull_pts) < 3:
        return 0.0
    edges = np.roll(hull_pts, -1, axis=0) - hull_pts
    lengths = np.hypot(edges[:, 0], edges[:, 1])
    best_area = float("inf")
    best_angle = 0.0
    for edge, length in zip(edges, lengths, strict=True):
        if length <= 1e-12:
            continue
        angle = float(np.arctan2(edge[1], edge[0]))
        c = float(np.cos(angle))
        s = float(np.sin(angle))
        u = hull_pts[:, 0] * c + hull_pts[:, 1] * s
        v = -hull_pts[:, 0] * s + hull_pts[:, 1] * c
        area = float((u.max() - u.min()) * (v.max() - v.min()))
        if area < best_area:
            best_area = area
            best_angle = angle
    return best_angle


def _project_xz(points_xz: np.ndarray, origin_xz: np.ndarray, cos_a: float, sin_a: float):
    d = points_xz - origin_xz
    u = d[..., 0] * cos_a + d[..., 1] * sin_a
    v = -d[..., 0] * sin_a + d[..., 1] * cos_a
    return u, v


def _unproject_xz(
    u: np.ndarray, v: np.ndarray, origin_xz: np.ndarray, cos_a: float, sin_a: float
) -> np.ndarray:
    x = origin_xz[0] + u * cos_a - v * sin_a
    z = origin_xz[1] + u * sin_a + v * cos_a
    return np.column_stack((x, z))


@njit(cache=True)
def _rasterize_overlap_numba(
    u0: np.ndarray,
    u1: np.ndarray,
    v0: np.ndarray,
    v1: np.ndarray,
    multi: np.ndarray,
    target: np.ndarray,
) -> None:
    for idx in range(len(multi)):
        i = multi[idx]
        for iu in range(u0[i], u1[i] + 1):
            for iv in range(v0[i], v1[i] + 1):
                target[iu, iv] = True


@njit(cache=True)
def _rasterize_barycentric_numba(
    tri_u: np.ndarray,
    tri_v: np.ndarray,
    u0: np.ndarray,
    u1: np.ndarray,
    v0: np.ndarray,
    v1: np.ndarray,
    multi: np.ndarray,
    u_min: float,
    v_min: float,
    cell_size: float,
    target: np.ndarray,
) -> None:
    for idx in range(len(multi)):
        i = multi[idx]
        ax = tri_u[i, 0]
        bx = tri_u[i, 1]
        cx = tri_u[i, 2]
        ay = tri_v[i, 0]
        by = tri_v[i, 1]
        cy = tri_v[i, 2]
        denom = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy)
        if abs(denom) <= 1e-18:
            continue
        inv_denom = 1.0 / denom
        c_bc = by - cy
        c_cb = cx - bx
        c_ca = cy - ay
        c_ac = ax - cx
        for iu in range(u0[i], u1[i] + 1):
            pu = u_min + (iu + 0.5) * cell_size - cx
            w1_u = c_bc * pu
            w2_u = c_ca * pu
            for iv in range(v0[i], v1[i] + 1):
                pv = v_min + (iv + 0.5) * cell_size - cy
                w1 = (w1_u + c_cb * pv) * inv_denom
                if w1 < -1e-6:
                    continue
                w2 = (w2_u + c_ac * pv) * inv_denom
                if w2 < -1e-6:
                    continue
                if 1.0 - w1 - w2 >= -1e-6:
                    target[iu, iv] = True


def _rasterize_triangles_uv(
    tri_u: np.ndarray,
    tri_v: np.ndarray,
    u_min: float,
    v_min: float,
    cell_size: float,
    nu: int,
    nv: int,
    target: np.ndarray,
    *,
    mark_all_overlap: bool = False,
) -> None:
    """Rasterize 2D triangles onto a (nu, nv) boolean grid.

    When mark_all_overlap is False, only cells whose center lies inside a
    triangle (or containing a triangle vertex) are marked, avoiding bridging
    small openings. When True, any cell overlapping the triangle AABB is marked
    for conservative obstacle protection.
    """
    if not len(tri_u):
        return
    u0 = np.clip(np.floor((tri_u.min(axis=1) - u_min) / cell_size).astype(np.int64), 0, nu - 1)
    u1 = np.clip(np.floor((tri_u.max(axis=1) - u_min) / cell_size).astype(np.int64), 0, nu - 1)
    v0 = np.clip(np.floor((tri_v.min(axis=1) - v_min) / cell_size).astype(np.int64), 0, nv - 1)
    v1 = np.clip(np.floor((tri_v.max(axis=1) - v_min) / cell_size).astype(np.int64), 0, nv - 1)

    if not mark_all_overlap:
        # Always mark cells containing triangle vertices and centroids first
        # so very thin/small supported triangles still register.
        vu = np.clip(np.floor((tri_u - u_min) / cell_size).astype(np.int64), 0, nu - 1)
        vv = np.clip(np.floor((tri_v - v_min) / cell_size).astype(np.int64), 0, nv - 1)
        target[vu.ravel(), vv.ravel()] = True
        cu = np.clip(np.floor((tri_u.mean(axis=1) - u_min) / cell_size).astype(np.int64), 0, nu - 1)
        cv = np.clip(np.floor((tri_v.mean(axis=1) - v_min) / cell_size).astype(np.int64), 0, nv - 1)
        target[cu, cv] = True

    span_u = u1 - u0
    span_v = v1 - v0
    # Fast path for single-cell triangles
    single = (span_u == 0) & (span_v == 0)
    if np.any(single):
        target[u0[single], v0[single]] = True

    multi = np.flatnonzero(~single)
    if not len(multi):
        return

    if mark_all_overlap:
        _rasterize_overlap_numba(u0, u1, v0, v1, multi, target)
        return

    _rasterize_barycentric_numba(
        np.ascontiguousarray(tri_u, dtype=np.float64),
        np.ascontiguousarray(tri_v, dtype=np.float64),
        u0,
        u1,
        v0,
        v1,
        multi,
        float(u_min),
        float(v_min),
        float(cell_size),
        target,
    )


def _largest_rectangle(
    grid: np.ndarray, *, min_width_cells: int = 1
) -> tuple[int, int, int, int, int]:
    """Return (area_cells, r0, c0, r1, c1) for the largest all-True rectangle."""
    rows, cols = grid.shape
    heights = np.zeros(cols, dtype=np.int64)
    best_area = 0
    best_rect = (0, 0, 0, 0)
    min_w = max(1, int(min_width_cells))
    for r in range(rows):
        row = grid[r]
        heights = np.where(row, heights + 1, 0)
        stack: list[tuple[int, int]] = []
        for c in range(cols + 1):
            h = int(heights[c]) if c < cols else 0
            start = c
            while stack and stack[-1][1] > h:
                sc, sh = stack.pop()
                width = c - sc
                if sh >= min_w and width >= min_w:
                    area = sh * width
                    if area > best_area:
                        best_area = area
                        best_rect = (r - sh + 1, sc, r + 1, c)
                start = sc
            if h > 0 and (not stack or stack[-1][1] < h):
                stack.append((start, h))
    return best_area, best_rect[0], best_rect[1], best_rect[2], best_rect[3]


def _extract_maximal_rectangles(
    mask: np.ndarray,
    cell_size: float,
    min_box_area: float,
    max_boxes: int,
    *,
    min_box_width: float = 0.0,
) -> list[tuple[int, int, int, int]]:
    """Greedily partition a boolean grid into disjoint rectangles inside mask."""
    remaining = mask.copy()
    min_cells = max(1, int(np.ceil(min_box_area / (cell_size * cell_size))))
    min_width_cells = (
        max(1, int(np.ceil((min_box_width - 1e-9) / cell_size))) if min_box_width > 0 else 1
    )
    rects: list[tuple[int, int, int, int]] = []
    for _ in range(max_boxes):
        area_cells, r0, c0, r1, c1 = _largest_rectangle(remaining, min_width_cells=min_width_cells)
        if area_cells < min_cells:
            break
        rects.append((r0, c0, r1, c1))
        remaining[r0:r1, c0:c1] = False
    return rects


def _triangles_fully_inside_mask(
    tri_u: np.ndarray,
    tri_v: np.ndarray,
    rect_mask: np.ndarray,
    u_min: float,
    v_min: float,
    cell_size: float,
    nu: int,
    nv: int,
) -> np.ndarray:
    """Return True for triangles whose vertices, edge midpoints, and centroid lie in rect_mask."""
    if not len(tri_u):
        return np.zeros(0, dtype=bool)
    u_upper = u_min + nu * cell_size
    v_upper = v_min + nv * cell_size
    mid_u = 0.5 * (tri_u + tri_u[:, [1, 2, 0]])
    mid_v = 0.5 * (tri_v + tri_v[:, [1, 2, 0]])
    cent_u = tri_u.mean(axis=1, keepdims=True)
    cent_v = tri_v.mean(axis=1, keepdims=True)
    pu = np.concatenate((tri_u, mid_u, cent_u), axis=1)
    pv = np.concatenate((tri_v, mid_v, cent_v), axis=1)
    iu = np.floor((pu - u_min) / cell_size).astype(np.int64)
    iv = np.floor((pv - v_min) / cell_size).astype(np.int64)
    iu = np.where((pu >= u_upper - 1e-6) & (pu <= u_upper + 1e-6), nu - 1, iu)
    iv = np.where((pv >= v_upper - 1e-6) & (pv <= v_upper + 1e-6), nv - 1, iv)
    in_b = (iu >= 0) & (iu < nu) & (iv >= 0) & (iv < nv)
    return in_b.all(axis=1) & rect_mask[np.clip(iu, 0, nu - 1), np.clip(iv, 0, nv - 1)].all(axis=1)


def _merge_adjacent_rectangles(
    rects: list[tuple[int, int, int, int]],
) -> list[tuple[int, int, int, int]]:
    """Merge pairs of disjoint rectangles that share an exact full edge."""
    merged = list(rects)
    changed = True
    while changed:
        changed = False
        n = len(merged)
        for i in range(n):
            r0a, c0a, r1a, c1a = merged[i]
            for j in range(i + 1, n):
                r0b, c0b, r1b, c1b = merged[j]
                if r0a == r0b and r1a == r1b and (c1a == c0b or c1b == c0a):
                    merged[i] = (r0a, min(c0a, c0b), r1a, max(c1a, c1b))
                    merged.pop(j)
                    changed = True
                    break
                if c0a == c0b and c1a == c1b and (r1a == r0b or r1b == r0a):
                    merged[i] = (min(r0a, r0b), c0a, max(r1a, r1b), c1a)
                    merged.pop(j)
                    changed = True
                    break
            if changed:
                break
    return merged


def _trace_grid_loops(comp_mask: np.ndarray) -> list[list[tuple[int, int]]]:
    """Trace simple directed boundary loops around a 4-connected boolean mask."""
    mask = np.asarray(comp_mask, dtype=bool)
    if not mask.size or not np.any(mask):
        return []
    padded = np.pad(mask, 1, mode="constant", constant_values=False)
    outgoing: dict[tuple[int, int], list[tuple[int, int]]] = {}

    def _add_edges(rs: np.ndarray, cs: np.ndarray, dr0: int, dc0: int, dr1: int, dc1: int) -> None:
        if not len(rs):
            return
        for r_val, c_val in zip(rs.tolist(), cs.tolist(), strict=True):
            a = (r_val + dr0, c_val + dc0)
            b = (r_val + dr1, c_val + dc1)
            outgoing.setdefault(a, []).append(b)

    # Vectorized boundary-edge extraction (only O(perimeter) entries touch Python).
    lr, lc = np.nonzero(mask & ~padded[1:-1, :-2])
    _add_edges(lr, lc, 0, 0, 1, 0)
    br, bc = np.nonzero(mask & ~padded[2:, 1:-1])
    _add_edges(br, bc, 1, 0, 1, 1)
    rr, rc = np.nonzero(mask & ~padded[1:-1, 2:])
    _add_edges(rr, rc, 1, 1, 0, 1)
    tr, tc = np.nonzero(mask & ~padded[:-2, 1:-1])
    _add_edges(tr, tc, 0, 1, 0, 0)

    loops: list[list[tuple[int, int]]] = []
    while outgoing:
        start = next(iter(outgoing))
        nxt_list = outgoing[start]
        curr = nxt_list.pop(0)
        if not nxt_list:
            del outgoing[start]
        loop = [start]
        prev = start
        while curr != start:
            loop.append(curr)
            candidates = outgoing.get(curr)
            if not candidates:
                return []
            if len(candidates) == 1:
                nxt = candidates.pop(0)
                del outgoing[curr]
            else:
                dr = curr[0] - prev[0]
                dc = curr[1] - prev[1]
                # Prefer sharpest left turn so the interior stays on the left.
                prefs = [(-dc, dr), (dr, dc), (dc, -dr)]
                chosen_idx = 0
                for pdr, pdc in prefs:
                    target = (curr[0] + pdr, curr[1] + pdc)
                    if target in candidates:
                        chosen_idx = candidates.index(target)
                        break
                nxt = candidates.pop(chosen_idx)
                if not candidates:
                    del outgoing[curr]
            prev = curr
            curr = nxt
        # Remove collinear intermediate grid vertices.
        simplified: list[tuple[int, int]] = []
        n = len(loop)
        for i in range(n):
            p_prev = loop[(i - 1) % n]
            p_curr = loop[i]
            p_next = loop[(i + 1) % n]
            d1r, d1c = p_curr[0] - p_prev[0], p_curr[1] - p_prev[1]
            d2r, d2c = p_next[0] - p_curr[0], p_next[1] - p_curr[1]
            if d1r * d2c - d1c * d2r != 0:
                simplified.append(p_curr)
        if len(simplified) >= 3:
            loops.append(simplified)
    return loops


def _loop_signed_area(loop: list[tuple[int, int]]) -> float:
    n = len(loop)
    total = 0.0
    for i in range(n):
        x0, y0 = loop[i]
        x1, y1 = loop[(i + 1) % n]
        total += x0 * y1 - x1 * y0
    return 0.5 * total


def _point_in_orthogonal_loop(pt: tuple[float, float], loop: list[tuple[int, int]]) -> bool:
    """Return True if point pt lies strictly inside an orthogonal loop."""
    px, py = pt
    inside = False
    n = len(loop)
    for i in range(n):
        x0, y0 = loop[i]
        x1, y1 = loop[(i + 1) % n]
        if (y0 > py) != (y1 > py):
            ix = x0 + (py - y0) * (x1 - x0) / (y1 - y0)
            if px < ix:
                inside = not inside
    return inside


def _hole_interior_probe(hole: list[tuple[int, int]]) -> tuple[float, float]:
    """Return a point strictly inside a clockwise orthogonal hole loop (never on a pinch corner)."""
    x0, y0 = hole[0]
    x1, y1 = hole[1]
    dx = x1 - x0
    dy = y1 - y0
    sx = 1.0 if dx > 0 else (-1.0 if dx < 0 else 0.0)
    sy = 1.0 if dy > 0 else (-1.0 if dy < 0 else 0.0)
    return (0.5 * (x0 + x1) + 0.25 * sy, 0.5 * (y0 + y1) - 0.25 * sx)


def _build_slab_from_component(
    comp_mask: np.ndarray,
    r_offset: int,
    c_offset: int,
    u_min: float,
    v_min: float,
    cell_size: float,
    origin_xz: np.ndarray,
    cos_a: float,
    sin_a: float,
    normal: np.ndarray,
    offset: float,
    thickness: float,
) -> list[tuple[np.ndarray, np.ndarray]] | None:
    """Build watertight closed earcut slab(s) for a 4-connected grid component."""
    loops = _trace_grid_loops(comp_mask)
    if not loops:
        return None
    outers: list[tuple[float, list[tuple[int, int]]]] = []
    holes: list[list[tuple[int, int]]] = []
    for lp in loops:
        area = _loop_signed_area(lp)
        if area > 0:
            outers.append((area, lp))
        elif area < 0:
            holes.append(lp)
    if not outers:
        return None
    outers.sort(key=lambda item: item[0])
    groups: list[tuple[list[tuple[int, int]], list[list[tuple[int, int]]]]] = [
        (lp, []) for _, lp in outers
    ]
    for hole in holes:
        probe = _hole_interior_probe(hole)
        assigned = False
        for idx, (_, outer_lp) in enumerate(outers):
            if _point_in_orthogonal_loop(probe, outer_lp):
                groups[idx][1].append(hole)
                assigned = True
                break
        if not assigned:
            return None

    meshes: list[tuple[np.ndarray, np.ndarray]] = []
    for outer_lp, hole_lps in groups:
        all_rings = [outer_lp, *hole_lps]
        coords_uv_list: list[tuple[float, float]] = []
        ring_ends_list: list[int] = []
        ring_ranges: list[tuple[int, int]] = []
        cursor = 0
        for ring in all_rings:
            for r_pt, c_pt in ring:
                coords_uv_list.append(
                    (
                        u_min + (r_offset + r_pt) * cell_size,
                        v_min + (c_offset + c_pt) * cell_size,
                    )
                )
            ring_ranges.append((cursor, len(ring)))
            cursor += len(ring)
            ring_ends_list.append(cursor)

        coords_uv = np.asarray(coords_uv_list, dtype=np.float64)
        ring_ends = np.asarray(ring_ends_list, dtype=np.uint32)
        try:
            tri_raw = mapbox_earcut.triangulate_float64(coords_uv, ring_ends)
        except (ValueError, RuntimeError):
            return None
        if len(tri_raw) == 0 or len(tri_raw) % 3 != 0:
            return None
        top_faces = np.asarray(tri_raw, dtype=np.int64).reshape(-1, 3)

        m = len(coords_uv)
        xz = _unproject_xz(coords_uv[:, 0], coords_uv[:, 1], origin_xz, cos_a, sin_a)
        y_top = -(normal[0] * xz[:, 0] + normal[2] * xz[:, 1] + offset) / normal[1]
        y_bot = y_top - thickness
        top_verts = np.column_stack((xz[:, 0], y_top, xz[:, 1]))
        bot_verts = np.column_stack((xz[:, 0], y_bot, xz[:, 1]))
        verts = np.vstack((top_verts, bot_verts))

        # Ensure top faces point upward (+Y).
        t_tris = verts[top_faces]
        t_norm = np.cross(t_tris[:, 1] - t_tris[:, 0], t_tris[:, 2] - t_tris[:, 0])
        flip_top = t_norm[:, 1] < 0
        if np.any(flip_top):
            top_faces[flip_top] = top_faces[flip_top][:, ::-1]
        bot_faces = top_faces[:, ::-1] + m

        side_faces_list: list[list[int]] = []
        side_out_xz_list: list[tuple[float, float]] = []
        for start_idx, ring_len in ring_ranges:
            for k in range(ring_len):
                a = start_idx + k
                b = start_idx + (k + 1) % ring_len
                du = coords_uv[b, 0] - coords_uv[a, 0]
                dv = coords_uv[b, 1] - coords_uv[a, 1]
                # Right-hand outward normal in (u, v) is (dv, -du).
                out_u, out_v = dv, -du
                out_x = out_u * cos_a - out_v * sin_a
                out_z = out_u * sin_a + out_v * cos_a
                side_faces_list.append([a, b, b + m])
                side_faces_list.append([a, b + m, a + m])
                side_out_xz_list.append((float(out_x), float(out_z)))
                side_out_xz_list.append((float(out_x), float(out_z)))

        side_faces = np.asarray(side_faces_list, dtype=np.int64)
        side_out_xz = np.asarray(side_out_xz_list, dtype=np.float64)
        s_tris = verts[side_faces]
        s_norm = np.cross(s_tris[:, 1] - s_tris[:, 0], s_tris[:, 2] - s_tris[:, 0])
        s_dot = s_norm[:, 0] * side_out_xz[:, 0] + s_norm[:, 2] * side_out_xz[:, 1]
        flip_side = s_dot < 0
        if np.any(flip_side):
            side_faces[flip_side] = side_faces[flip_side][:, ::-1]

        faces = np.vstack((top_faces, bot_faces, side_faces))
        if not np.isfinite(verts).all():
            return None
        tris = verts[faces]
        areas = np.linalg.norm(np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0]), axis=1)
        if np.any(areas <= 2e-12):
            return None
        topo = edge_topology_counts(faces, len(verts))
        if topo["non_manifold_edges"] != 0 or topo["boundary_edges"] != 0:
            return None
        meshes.append((verts, faces))
    return meshes


def _build_slab_meshes_from_mask(
    rect_mask: np.ndarray,
    accepted_rects: list[tuple[int, int, int, int]],
    u_min: float,
    v_min: float,
    cell_size: float,
    origin_xz: np.ndarray,
    cos_a: float,
    sin_a: float,
    normal: np.ndarray,
    offset: float,
    thickness: float,
) -> list[tuple[np.ndarray, np.ndarray]] | None:
    """Build closed watertight slabs for each 4-connected component of rect_mask."""
    labeled, n_comp = nd_label(rect_mask)
    if n_comp == 0:
        return None
    meshes: list[tuple[np.ndarray, np.ndarray]] = []
    for comp_id in range(1, n_comp + 1):
        comp_full = labeled == comp_id
        rs, cs = np.nonzero(comp_full)
        r0, r1 = int(rs.min()), int(rs.max()) + 1
        c0, c1 = int(cs.min()), int(cs.max()) + 1
        comp_crop = comp_full[r0:r1, c0:c1]
        if bool(comp_crop.all()):
            # Single filled rectangle fast path (exact 8-vertex, 12-triangle box).
            bv, bf = _build_box_mesh(
                u_min + r0 * cell_size,
                u_min + r1 * cell_size,
                v_min + c0 * cell_size,
                v_min + c1 * cell_size,
                origin_xz,
                cos_a,
                sin_a,
                normal,
                offset,
                thickness,
            )
            tris_b = bv[bf]
            areas_b = (
                np.linalg.norm(
                    np.cross(tris_b[:, 1] - tris_b[:, 0], tris_b[:, 2] - tris_b[:, 0]), axis=1
                )
                * 0.5
            )
            if not np.isfinite(bv).all() or np.any(areas_b <= 1e-12):
                return None
            meshes.append((bv, bf))
            continue

        slab_list = _build_slab_from_component(
            comp_crop,
            r0,
            c0,
            u_min,
            v_min,
            cell_size,
            origin_xz,
            cos_a,
            sin_a,
            normal,
            offset,
            thickness,
        )
        if slab_list is not None:
            meshes.extend(slab_list)
            continue

        # Fallback: build individual boxes for rectangles in this component.
        comp_rects = [
            rect for rect in accepted_rects if comp_full[rect[0] : rect[2], rect[1] : rect[3]].any()
        ]
        if not comp_rects:
            return None
        for br0, bc0, br1, bc1 in comp_rects:
            bv, bf = _build_box_mesh(
                u_min + br0 * cell_size,
                u_min + br1 * cell_size,
                v_min + bc0 * cell_size,
                v_min + bc1 * cell_size,
                origin_xz,
                cos_a,
                sin_a,
                normal,
                offset,
                thickness,
            )
            tris_b = bv[bf]
            areas_b = (
                np.linalg.norm(
                    np.cross(tris_b[:, 1] - tris_b[:, 0], tris_b[:, 2] - tris_b[:, 0]), axis=1
                )
                * 0.5
            )
            if not np.isfinite(bv).all() or np.any(areas_b <= 1e-12):
                return None
            meshes.append((bv, bf))
    return meshes


def _blend_box_perimeters(
    vertices: np.ndarray,
    kept_faces: np.ndarray,
    kept_upward_areas: np.ndarray,
    kept_total_areas: np.ndarray,
    non_floor_kept_mask: np.ndarray | None,
    region_records: list[dict[str, Any]],
    blend_width: float,
    max_delta: float,
    *,
    in_place: bool = False,
    moved_vertices_out: list[np.ndarray] | None = None,
) -> tuple[np.ndarray, int, int]:
    """Smoothly blend unanchored retained floor vertices near slab perimeters."""
    if not len(kept_faces) or not region_records or blend_width <= 0 or max_delta <= 0:
        return vertices, 0, 0

    n_verts = len(vertices)
    union_wx0 = min(float(rec["world_x_min"]) for rec in region_records) - blend_width
    union_wx1 = max(float(rec["world_x_max"]) for rec in region_records) + blend_width
    union_wz0 = min(float(rec["world_z_min"]) for rec in region_records) - blend_width
    union_wz1 = max(float(rec["world_z_max"]) for rec in region_records) + blend_width

    # Restrict all blend state to vertices inside the union XZ AABB of accepted regions.
    cand_mask = np.zeros(n_verts, dtype=bool)
    any_cand = False
    for start in range(0, n_verts, _FACE_BATCH_SIZE):
        stop = min(start + _FACE_BATCH_SIZE, n_verts)
        vx = vertices[start:stop, 0]
        vz = vertices[start:stop, 2]
        m = (vx >= union_wx0) & (vx <= union_wx1) & (vz >= union_wz0) & (vz <= union_wz1)
        if np.any(m):
            cand_mask[start:stop] = m
            any_cand = True
    if not any_cand:
        return vertices, 0, 0

    cand_vids = np.flatnonzero(cand_mask)
    n_cand = len(cand_vids)
    # Collect kept faces touching any candidate vertex (chunked to avoid (F, 3) bool spike).
    cand_face_chunks: list[np.ndarray] = []
    for start in range(0, len(kept_faces), _FACE_BATCH_SIZE):
        stop = min(start + _FACE_BATCH_SIZE, len(kept_faces))
        hit = np.flatnonzero(cand_mask[kept_faces[start:stop]].any(axis=1))
        if len(hit):
            cand_face_chunks.append(hit + start)
    del cand_mask
    if not cand_face_chunks:
        return vertices, 0, 0
    cand_face_ids = np.concatenate(cand_face_chunks)
    del cand_face_chunks
    cand_faces = kept_faces[cand_face_ids]

    # Anchor candidate vertices touching steep/vertical/downward or semantic non-floor faces.
    cos_limit = float(np.cos(np.deg2rad(45.0)))
    c_up = kept_upward_areas[cand_face_ids]
    c_tot = kept_total_areas[cand_face_ids]
    steep_or_down = (c_up / np.maximum(c_tot, 1e-18)) < cos_limit
    anchor_faces = steep_or_down
    if non_floor_kept_mask is not None:
        anchor_faces = anchor_faces | non_floor_kept_mask[cand_face_ids]
    del cand_face_ids, c_up, c_tot

    referenced_local = np.zeros(n_cand, dtype=bool)
    flat_cf = cand_faces.ravel()
    pos_all = np.searchsorted(cand_vids, flat_cf)
    in_cand = pos_all < n_cand
    in_cand[in_cand] &= cand_vids[pos_all[in_cand]] == flat_cf[in_cand]
    referenced_local[pos_all[in_cand]] = True
    del flat_cf, pos_all, in_cand

    anchored_local = np.zeros(n_cand, dtype=bool)
    if np.any(anchor_faces):
        flat_af = cand_faces[anchor_faces].ravel()
        pos_af = np.searchsorted(cand_vids, flat_af)
        in_af = pos_af < n_cand
        in_af[in_af] &= cand_vids[pos_af[in_af]] == flat_af[in_af]
        anchored_local[pos_af[in_af]] = True
        del flat_af, pos_af, in_af
    del anchor_faces, steep_or_down

    movable_local_mask = referenced_local & ~anchored_local
    del referenced_local, anchored_local
    if not np.any(movable_local_mask):
        return vertices, 0, 0

    movable_ids = cand_vids[movable_local_mask]
    del cand_vids, movable_local_mask
    n_mov = len(movable_ids)
    best_weight = np.zeros(n_mov, dtype=np.float64)
    best_delta = np.zeros(n_mov, dtype=np.float64)
    mv_x = vertices[movable_ids, 0]
    mv_y = vertices[movable_ids, 1]
    mv_z = vertices[movable_ids, 2]

    for rec in region_records:
        rect_mask: np.ndarray = rec["rect_mask"]
        cell_size: float = rec["cell_size"]
        u_min: float = rec["u_min"]
        v_min: float = rec["v_min"]
        origin_xz: np.ndarray = rec["origin_xz"]
        cos_a: float = rec["cos_a"]
        sin_a: float = rec["sin_a"]
        normal_vec: np.ndarray = rec["normal_vec"]
        offset_val: float = rec["offset_val"]
        rec_max_delta = float(rec.get("blend_max_delta", max_delta))
        wx0: float = rec["world_x_min"] - blend_width
        wx1: float = rec["world_x_max"] + blend_width
        wz0: float = rec["world_z_min"] - blend_width
        wz1: float = rec["world_z_max"] + blend_width

        in_aabb = (mv_x >= wx0) & (mv_x <= wx1) & (mv_z >= wz0) & (mv_z <= wz1)
        if not np.any(in_aabb):
            continue
        cand_pos = np.flatnonzero(in_aabb)
        pts_xz = np.column_stack((mv_x[cand_pos], mv_z[cand_pos]))
        cu, cv = _project_xz(pts_xz, origin_xz, cos_a, sin_a)

        pad = max(1, int(np.ceil(blend_width / cell_size)) + 1)
        padded = np.pad(rect_mask, pad, mode="constant", constant_values=False)
        dist_cells = distance_transform_edt(~padded)
        pnu, pnv = padded.shape

        iu = np.floor((cu - u_min) / cell_size).astype(np.int64) + pad
        iv = np.floor((cv - v_min) / cell_size).astype(np.int64) + pad
        in_grid = (iu >= 0) & (iu < pnu) & (iv >= 0) & (iv < pnv)
        if not np.any(in_grid):
            continue
        cand_pos = cand_pos[in_grid]
        cu_in = cu[in_grid]
        cv_in = cv[in_grid]
        iu = iu[in_grid]
        iv = iv[in_grid]

        # Vertices inside the slab footprint tuck 2 mm beneath the slab top to avoid
        # Z-fighting/poke-through on straddling retained triangles; vertices outside
        # blend smoothly toward plane_y over blend_width.
        is_inside = padded[iu, iv]
        dist_m = np.where(is_inside, 0.0, np.maximum(0.0, (dist_cells[iu, iv] - 0.5) * cell_size))
        in_band = dist_m <= blend_width
        if not np.any(in_band):
            continue
        cand_pos = cand_pos[in_band]
        dist_m = dist_m[in_band]
        is_inside = is_inside[in_band]

        y_grid = rec.get("y_grid")
        if y_grid is not None:
            plane_y = _eval_y_grid(cu_in[in_band], cv_in[in_band], y_grid, u_min, v_min, cell_size)
        else:
            plane_y = (
                -(mv_x[cand_pos] * normal_vec[0] + mv_z[cand_pos] * normal_vec[2] + offset_val)
                / normal_vec[1]
            )
        target_y = np.where(is_inside, plane_y - 0.002, plane_y)
        delta = target_y - mv_y[cand_pos]
        safe_delta = np.abs(delta) <= rec_max_delta
        if not np.any(safe_delta):
            continue
        cand_pos = cand_pos[safe_delta]
        dist_m = dist_m[safe_delta]
        delta = delta[safe_delta]
        is_inside = is_inside[safe_delta]

        weight = np.where(
            is_inside,
            1.0,
            0.5 * (1.0 + np.cos(np.pi * np.clip(dist_m / blend_width, 0.0, 1.0))),
        )
        better = weight > best_weight[cand_pos]
        if np.any(better):
            upd_pos = cand_pos[better]
            best_weight[upd_pos] = weight[better]
            best_delta[upd_pos] = delta[better]

    del mv_x, mv_y, mv_z
    proposed_local = best_weight > 0.0
    if not np.any(proposed_local):
        return vertices, 0, 0

    prop_ids = movable_ids[proposed_local]
    prop_orig_y = vertices[prop_ids, 1].copy()
    prop_shift = best_weight[proposed_local] * best_delta[proposed_local]
    del movable_ids, best_weight, best_delta, proposed_local

    # Find only candidate faces touching any proposed vertex.
    prop_len = len(prop_ids)
    flat_cf = cand_faces.ravel()
    cf_pos = np.searchsorted(prop_ids, flat_cf)
    cf_hit = cf_pos < prop_len
    cf_hit[cf_hit] &= prop_ids[cf_pos[cf_hit]] == flat_cf[cf_hit]
    touches_moved = cf_hit.reshape(cand_faces.shape).any(axis=1)
    affected_faces = cand_faces[touches_moved]
    del cand_faces, flat_cf, cf_pos, cf_hit, touches_moved

    b_tris = vertices[affected_faces].copy() if len(affected_faces) else None
    blended_verts = vertices if in_place else vertices.copy()
    blended_verts[prop_ids, 1] += prop_shift
    prop_active = np.ones(prop_len, dtype=bool)

    rolled_back = 0
    if len(affected_faces) and b_tris is not None:
        b_n = np.cross(b_tris[:, 1] - b_tris[:, 0], b_tris[:, 2] - b_tris[:, 0])
        b_area = np.linalg.norm(b_n, axis=1) * 0.5
        del b_tris
        for _ in range(3):
            a_tris = blended_verts[affected_faces]
            a_n = np.cross(a_tris[:, 1] - a_tris[:, 0], a_tris[:, 2] - a_tris[:, 0])
            a_area = np.linalg.norm(a_n, axis=1) * 0.5
            bad = ((b_area > 1e-12) & (a_area <= 1e-12)) | (np.sum(b_n * a_n, axis=1) <= 0.0)
            if not np.any(bad):
                break
            bad_verts = np.unique(affected_faces[bad].ravel())
            bpos = np.searchsorted(prop_ids, bad_verts)
            in_p = bpos < prop_len
            in_p[in_p] &= prop_ids[bpos[in_p]] == bad_verts[in_p]
            valid_pos = bpos[in_p]
            valid_pos = valid_pos[prop_active[valid_pos]]
            if not len(valid_pos):
                break
            blended_verts[prop_ids[valid_pos], 1] = prop_orig_y[valid_pos]
            prop_active[valid_pos] = False
            rolled_back += int(len(valid_pos))

    final_moved_ids = prop_ids[prop_active]
    if moved_vertices_out is not None and len(final_moved_ids):
        moved_vertices_out.append(final_moved_ids)
    return blended_verts, int(len(final_moved_ids)), rolled_back


def _build_box_mesh(
    u0: float,
    u1: float,
    v0: float,
    v1: float,
    origin_xz: np.ndarray,
    cos_a: float,
    sin_a: float,
    normal: np.ndarray,
    offset: float,
    thickness: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Build a closed 8-vertex, 12-triangle box with top aligned to the fitted plane."""
    corners_u = np.array([u0, u1, u1, u0], dtype=np.float64)
    corners_v = np.array([v0, v0, v1, v1], dtype=np.float64)
    corners_xz = _unproject_xz(corners_u, corners_v, origin_xz, cos_a, sin_a)
    y_top = -(normal[0] * corners_xz[:, 0] + normal[2] * corners_xz[:, 1] + offset) / normal[1]
    y_bot = y_top - thickness
    bottom = np.column_stack((corners_xz[:, 0], y_bot, corners_xz[:, 1]))
    top = np.column_stack((corners_xz[:, 0], y_top, corners_xz[:, 1]))
    verts = np.vstack((bottom, top))
    faces = _BOX_FACES_TEMPLATE.copy()
    # Ensure every face normal points away from box centroid (guaranteed outward).
    center = verts.mean(axis=0)
    tris = verts[faces]
    tri_normals = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    out_dirs = tris.mean(axis=1) - center
    flip = np.sum(tri_normals * out_dirs, axis=1) < 0
    if np.any(flip):
        faces[flip] = faces[flip][:, ::-1]
    return verts, faces


def _region_connected_components(
    vertices: np.ndarray, faces: np.ndarray, face_ids: np.ndarray
) -> list[np.ndarray]:
    if not len(face_ids):
        return []
    pairs = _face_adjacency_pairs(faces[face_ids], len(vertices))
    if not len(pairs):
        return [face_ids]
    graph = csr_matrix(
        (np.ones(len(pairs), dtype=bool), (pairs[:, 0], pairs[:, 1])),
        shape=(len(face_ids), len(face_ids)),
    )
    _, labels = connected_components(graph, directed=False)
    order = np.argsort(labels, kind="stable")
    counts = np.bincount(labels)
    bounds = np.r_[0, np.cumsum(counts)]
    return [face_ids[order[bounds[i] : bounds[i + 1]]] for i in range(len(counts))]


def _eval_y_grid(
    u: np.ndarray,
    v: np.ndarray,
    y_grid: np.ndarray,
    u_min: float,
    v_min: float,
    cell_size: float,
) -> np.ndarray:
    """Bilinearly interpolate heights from a (nu + 1, nv + 1) grid in (u, v)."""
    nu = y_grid.shape[0] - 1
    nv = y_grid.shape[1] - 1
    fu = np.clip((u - u_min) / cell_size, 0.0, float(nu))
    fv = np.clip((v - v_min) / cell_size, 0.0, float(nv))
    iu = np.minimum(np.floor(fu).astype(np.int64), nu - 1)
    iv = np.minimum(np.floor(fv).astype(np.int64), nv - 1)
    tu = fu - iu
    tv = fv - iv
    return (
        (1.0 - tu) * (1.0 - tv) * y_grid[iu, iv]
        + tu * (1.0 - tv) * y_grid[iu + 1, iv]
        + (1.0 - tu) * tv * y_grid[iu, iv + 1]
        + tu * tv * y_grid[iu + 1, iv + 1]
    )


def _remove_checkerboard_pinches(occupied: np.ndarray, support: np.ndarray) -> np.ndarray:
    """Clear the lower-support cell in any 2x2 checkerboard pinch so vertices stay manifold."""
    nu, nv = occupied.shape
    if nu < 2 or nv < 2:
        return occupied
    out = occupied.copy()
    for _ in range(16):
        a = out[:-1, :-1]
        b = out[1:, :-1]
        c = out[:-1, 1:]
        d = out[1:, 1:]
        diag1 = a & d & ~b & ~c
        diag2 = b & c & ~a & ~d
        if not (np.any(diag1) or np.any(diag2)):
            break
        rs1, cs1 = np.nonzero(diag1)
        for r, k in zip(rs1.tolist(), cs1.tolist(), strict=True):
            if out[r, k] and out[r + 1, k + 1]:
                if support[r, k] <= support[r + 1, k + 1]:
                    out[r, k] = False
                else:
                    out[r + 1, k + 1] = False
        rs2, cs2 = np.nonzero(diag2)
        for r, k in zip(rs2.tolist(), cs2.tolist(), strict=True):
            if out[r + 1, k] and out[r, k + 1]:
                if support[r + 1, k] <= support[r, k + 1]:
                    out[r + 1, k] = False
                else:
                    out[r, k + 1] = False
    return out


def _build_smooth_terrain_slab(
    vertices: np.ndarray,
    faces: np.ndarray,
    centers: np.ndarray,
    upward_areas: np.ndarray,
    comp_ids: np.ndarray,
    voxel_size: float,
    *,
    cell_voxels: float,
    sigma_voxels: float,
    thickness: float,
    removal_tol: float,
    blend_max_delta: float,
    non_floor_face_mask: np.ndarray | None,
    max_slope_deg: float = 8.0,
) -> tuple[dict[str, Any] | None, str | None]:
    """Build a watertight smooth heightfield slab for a gentle non-planar terrain component."""
    comp_centers = centers[comp_ids].astype(np.float64)
    comp_w = np.maximum(upward_areas[comp_ids].astype(np.float64), 0.0)
    w_sum = float(comp_w.sum())
    if w_sum <= 1e-12:
        return None, "insufficient_area"

    cell_size = cell_voxels * voxel_size
    pts_xz = comp_centers[:, [0, 2]]
    angle = _minimum_area_yaw(pts_xz)
    cos_a = float(np.cos(angle))
    sin_a = float(np.sin(angle))
    origin_xz = pts_xz.mean(axis=0)

    comp_tris = vertices[faces[comp_ids]]
    tri_u, tri_v = _project_xz(comp_tris[:, :, [0, 2]], origin_xz, cos_a, sin_a)
    u_min = float(tri_u.min())
    v_min = float(tri_v.min())
    u_max = float(tri_u.max())
    v_max = float(tri_v.max())
    nu = max(1, int(np.ceil((u_max - u_min) / cell_size)))
    nv = max(1, int(np.ceil((v_max - v_min) / cell_size)))
    if nu * nv > 2_000_000:
        return None, "footprint_unreliable"

    occupied = np.zeros((nu, nv), dtype=bool)
    _rasterize_triangles_uv(tri_u, tri_v, u_min, v_min, cell_size, nu, nv, occupied)
    if nu > 2 and nv > 2:
        padded = np.pad(occupied, 1, mode="constant", constant_values=False)
        occupied = binary_closing(padded, iterations=1)[1:-1, 1:-1]

    filled_occ = binary_fill_holes(occupied)
    occ_holes = filled_occ & ~occupied
    if np.any(occ_holes):
        h_lab, h_n = nd_label(occ_holes)
        max_hole_cells = max(1, int(np.floor(0.5 / (cell_size * cell_size))))
        h_counts = np.bincount(h_lab.ravel())
        for hid in range(1, h_n + 1):
            if h_counts[hid] <= max_hole_cells:
                occupied[h_lab == hid] = True

    cent_u, cent_v = _project_xz(pts_xz, origin_xz, cos_a, sin_a)
    support = np.zeros((nu, nv), dtype=np.float64)
    cu_idx = np.clip(np.floor((cent_u - u_min) / cell_size).astype(np.int64), 0, nu - 1)
    cv_idx = np.clip(np.floor((cent_v - v_min) / cell_size).astype(np.int64), 0, nv - 1)
    np.add.at(support, (cu_idx, cv_idx), comp_w)
    occupied = _remove_checkerboard_pinches(occupied, support)
    if not np.any(occupied):
        return None, "no_valid_boxes"

    # Normalized Gaussian convolution of area-weighted heights onto grid corners.
    sum_ay = np.zeros((nu + 1, nv + 1), dtype=np.float64)
    sum_a = np.zeros((nu + 1, nv + 1), dtype=np.float64)
    vu = np.clip(np.round((cent_u - u_min) / cell_size).astype(np.int64), 0, nu)
    vv = np.clip(np.round((cent_v - v_min) / cell_size).astype(np.int64), 0, nv)
    np.add.at(sum_ay, (vu, vv), comp_w * comp_centers[:, 1])
    np.add.at(sum_a, (vu, vv), comp_w)
    sigma_cells = max(0.5, sigma_voxels / max(cell_voxels, 1e-6))
    smooth_ay = gaussian_filter(sum_ay, sigma=sigma_cells, mode="constant", cval=0.0)
    smooth_a = gaussian_filter(sum_a, sigma=sigma_cells, mode="constant", cval=0.0)
    mean_y = float(np.sum(comp_w * comp_centers[:, 1]) / w_sum)
    y_top_grid = np.where(smooth_a > 1e-12, smooth_ay / np.maximum(smooth_a, 1e-12), mean_y)

    # Verify local cell slope is gentle so stairs/steep ramps are left untouched.
    cr, ck = np.nonzero(occupied)
    du_slope = (
        0.5
        * (
            (y_top_grid[cr + 1, ck] - y_top_grid[cr, ck])
            + (y_top_grid[cr + 1, ck + 1] - y_top_grid[cr, ck + 1])
        )
        / cell_size
    )
    dv_slope = (
        0.5
        * (
            (y_top_grid[cr, ck + 1] - y_top_grid[cr, ck])
            + (y_top_grid[cr + 1, ck + 1] - y_top_grid[cr + 1, ck])
        )
        / cell_size
    )
    cell_slopes_deg = np.degrees(np.arctan(np.hypot(du_slope, dv_slope)))
    slope_p95 = float(np.percentile(cell_slopes_deg, 95))
    if slope_p95 > max_slope_deg:
        return None, "slope_exceeds_smooth_limit"

    # Build watertight closed mesh over occupied cells (only referenced corners).
    used_corner = np.zeros((nu + 1, nv + 1), dtype=bool)
    used_corner[:-1, :-1] |= occupied
    used_corner[1:, :-1] |= occupied
    used_corner[:-1, 1:] |= occupied
    used_corner[1:, 1:] |= occupied
    ur, uk = np.nonzero(used_corner)
    m = len(ur)
    corner_idx = np.full((nu + 1, nv + 1), -1, dtype=np.int64)
    corner_idx[ur, uk] = np.arange(m, dtype=np.int64)
    cu_pts = u_min + ur * cell_size
    cv_pts = v_min + uk * cell_size
    xz = _unproject_xz(cu_pts, cv_pts, origin_xz, cos_a, sin_a)
    y_top = y_top_grid[ur, uk]
    y_bot = y_top - thickness
    verts = np.vstack(
        (np.column_stack((xz[:, 0], y_top, xz[:, 1])), np.column_stack((xz[:, 0], y_bot, xz[:, 1])))
    )

    i00 = corner_idx[cr, ck]
    i10 = corner_idx[cr + 1, ck]
    i11 = corner_idx[cr + 1, ck + 1]
    i01 = corner_idx[cr, ck + 1]
    top_faces = np.vstack((np.column_stack((i00, i01, i11)), np.column_stack((i00, i11, i10))))
    t_tris = verts[top_faces]
    t_norm = np.cross(t_tris[:, 1] - t_tris[:, 0], t_tris[:, 2] - t_tris[:, 0])
    flip_top = t_norm[:, 1] < 0
    if np.any(flip_top):
        top_faces[flip_top] = top_faces[flip_top][:, ::-1]
    bot_faces = top_faces[:, ::-1] + m

    # Collect outward side quads for every boundary edge.
    side_a: list[np.ndarray] = []
    side_b: list[np.ndarray] = []
    side_out_u: list[np.ndarray] = []
    side_out_v: list[np.ndarray] = []

    b_neg_u = (cr == 0) | ~occupied[np.maximum(cr - 1, 0), ck]
    if np.any(b_neg_u):
        side_a.append(i00[b_neg_u])
        side_b.append(i01[b_neg_u])
        side_out_u.append(np.full(int(b_neg_u.sum()), -1.0))
        side_out_v.append(np.zeros(int(b_neg_u.sum())))

    b_pos_u = (cr == nu - 1) | ~occupied[np.minimum(cr + 1, nu - 1), ck]
    if np.any(b_pos_u):
        side_a.append(i11[b_pos_u])
        side_b.append(i10[b_pos_u])
        side_out_u.append(np.full(int(b_pos_u.sum()), 1.0))
        side_out_v.append(np.zeros(int(b_pos_u.sum())))

    b_neg_v = (ck == 0) | ~occupied[cr, np.maximum(ck - 1, 0)]
    if np.any(b_neg_v):
        side_a.append(i10[b_neg_v])
        side_b.append(i00[b_neg_v])
        side_out_u.append(np.zeros(int(b_neg_v.sum())))
        side_out_v.append(np.full(int(b_neg_v.sum()), -1.0))

    b_pos_v = (ck == nv - 1) | ~occupied[cr, np.minimum(ck + 1, nv - 1)]
    if np.any(b_pos_v):
        side_a.append(i01[b_pos_v])
        side_b.append(i11[b_pos_v])
        side_out_u.append(np.zeros(int(b_pos_v.sum())))
        side_out_v.append(np.full(int(b_pos_v.sum()), 1.0))

    ea = np.concatenate(side_a)
    eb = np.concatenate(side_b)
    eu = np.concatenate(side_out_u)
    ev = np.concatenate(side_out_v)
    out_x = eu * cos_a - ev * sin_a
    out_z = eu * sin_a + ev * cos_a
    sf1 = np.column_stack((ea, eb, eb + m))
    sf2 = np.column_stack((ea, eb + m, ea + m))
    side_faces = np.vstack((sf1, sf2))
    side_ox = np.concatenate((out_x, out_x))
    side_oz = np.concatenate((out_z, out_z))
    s_tris = verts[side_faces]
    s_norm = np.cross(s_tris[:, 1] - s_tris[:, 0], s_tris[:, 2] - s_tris[:, 0])
    flip_side = (s_norm[:, 0] * side_ox + s_norm[:, 2] * side_oz) < 0
    if np.any(flip_side):
        side_faces[flip_side] = side_faces[flip_side][:, ::-1]

    slab_faces = np.vstack((top_faces, bot_faces, side_faces))
    if not np.isfinite(verts).all():
        return None, "invalid_box_geometry"
    tris = verts[slab_faces]
    areas = np.linalg.norm(np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0]), axis=1)
    if np.any(areas <= 2e-12):
        return None, "invalid_box_geometry"
    topo = edge_topology_counts(slab_faces, len(verts))
    if topo["non_manifold_edges"] != 0 or topo["boundary_edges"] != 0:
        return None, "invalid_box_geometry"

    # Compute residuals against smooth surface and remove covered original faces.
    y_smooth_comp = _eval_y_grid(cent_u, cent_v, y_top_grid, u_min, v_min, cell_size)
    res_p95 = float(np.percentile(np.abs(comp_centers[:, 1] - y_smooth_comp), 95))
    bump_clear_above = min(removal_tol, max(2.0 * voxel_size, 2.5 * res_p95))

    verts_in_slab = _triangles_fully_inside_mask(
        tri_u, tri_v, occupied, u_min, v_min, cell_size, nu, nv
    )
    comp_removable = (
        verts_in_slab
        & (np.abs(comp_centers[:, 1] - y_smooth_comp) <= removal_tol)
        & (upward_areas[comp_ids] > 0.0)
    )
    removed_comp_ids = comp_ids[comp_removable]

    world_x_min = float(comp_tris[:, :, 0].min())
    world_x_max = float(comp_tris[:, :, 0].max())
    world_z_min = float(comp_tris[:, :, 2].min())
    world_z_max = float(comp_tris[:, :, 2].max())
    del comp_tris, tri_u, tri_v
    xz_chunks: list[np.ndarray] = []
    for start in range(0, len(centers), _FACE_BATCH_SIZE):
        stop = min(start + _FACE_BATCH_SIZE, len(centers))
        c_b = centers[start:stop]
        m_b = (
            (c_b[:, 0] >= world_x_min)
            & (c_b[:, 0] <= world_x_max)
            & (c_b[:, 2] >= world_z_min)
            & (c_b[:, 2] <= world_z_max)
        )
        if non_floor_face_mask is not None:
            m_b &= ~non_floor_face_mask[start:stop]
        if np.any(m_b):
            xz_chunks.append(np.flatnonzero(m_b) + start)
    xz_ids = np.concatenate(xz_chunks) if xz_chunks else np.empty(0, dtype=np.int64)
    slab_removable_ids = np.empty(0, dtype=np.int64)
    if len(xz_ids):
        band_chunks: list[np.ndarray] = []
        for start in range(0, len(xz_ids), _FACE_BATCH_SIZE):
            stop = min(start + _FACE_BATCH_SIZE, len(xz_ids))
            ids_b = xz_ids[start:stop]
            c_b = centers[ids_b].astype(np.float64)
            xz_u, xz_v = _project_xz(c_b[:, [0, 2]], origin_xz, cos_a, sin_a)
            y_smooth_xz = _eval_y_grid(xz_u, xz_v, y_top_grid, u_min, v_min, cell_size)
            ys_xz = vertices[faces[ids_b], 1]
            in_band = (ys_xz.min(axis=1) >= y_smooth_xz - removal_tol) & (
                ys_xz.max(axis=1) <= y_smooth_xz + bump_clear_above
            )
            if np.any(in_band):
                band_ids = ids_b[in_band]
                band_tris = vertices[faces[band_ids]]
                bu, bv = _project_xz(band_tris[:, :, [0, 2]], origin_xz, cos_a, sin_a)
                b_hit = _triangles_fully_inside_mask(
                    bu, bv, occupied, u_min, v_min, cell_size, nu, nv
                )
                if np.any(b_hit):
                    band_chunks.append(band_ids[b_hit])
        if band_chunks:
            slab_removable_ids = np.concatenate(band_chunks)
    del xz_ids

    covered_area = float(occupied.sum() * cell_size * cell_size)
    return (
        {
            "verts": verts,
            "faces": slab_faces,
            "removed_comp_ids": removed_comp_ids,
            "slab_removable_ids": slab_removable_ids,
            "covered_area": covered_area,
            "width_u": float(nu * cell_size),
            "length_v": float(nv * cell_size),
            "yaw_degrees": float(np.degrees(angle)),
            "center_local": np.array(
                [
                    float(xz[:, 0].mean()),
                    float(y_top.mean() - 0.5 * thickness),
                    float(xz[:, 1].mean()),
                ]
            ),
            "slope_p95": slope_p95,
            "res_p95": res_p95,
            "bump_clear_above": bump_clear_above,
            "record": {
                "rect_mask": occupied,
                "y_grid": y_top_grid,
                "cell_size": cell_size,
                "u_min": u_min,
                "v_min": v_min,
                "origin_xz": origin_xz,
                "cos_a": cos_a,
                "sin_a": sin_a,
                "normal_vec": np.array([0.0, 1.0, 0.0], dtype=np.float64),
                "offset_val": -mean_y,
                "world_x_min": world_x_min,
                "world_x_max": world_x_max,
                "world_z_min": world_z_min,
                "world_z_max": world_z_max,
                "blend_max_delta": float(min(removal_tol, max(blend_max_delta, 1.5 * res_p95))),
            },
        },
        None,
    )


def _record_rejection(metrics: dict[str, Any], reason: str, details: dict[str, Any]) -> None:
    reasons: dict[str, int] = metrics.setdefault("rejection_reasons", {})
    reasons[reason] = reasons.get(reason, 0) + 1
    rejected: list[dict[str, Any]] = metrics.setdefault("rejected_regions", [])
    rejected.append({"reason": reason, **details})


def replace_floor_with_boxes(
    mesh: trimesh.Trimesh,
    up_axis: str,
    voxel_size: float,
    *,
    settings: dict[str, Any] | None = None,
    semantic_data: dict[str, Any] | None = None,
    semantic_settings: dict[str, Any] | None = None,
    source_origin: np.ndarray | None = None,
    predetected_floors: list[tuple[np.ndarray, np.ndarray | None, float | None]] | None = None,
    predetected_face_cand_ids: np.ndarray | None = None,
    predetected_planes: list[tuple[np.ndarray | None, float | None]] | None = None,
    predetected_vetoed: bool = False,
    metrics: dict[str, Any] | None = None,
    log: Callable[[str], None] | None = None,
    face_protection: _FaceProtection | None = None,
) -> trimesh.Trimesh:
    """Detect flat floor regions automatically and replace them with box/slab geometry.

    Regions that fail reliability, flatness, footprint, or clearance gates are
    left unchanged with the rejection reason recorded in logs and metrics.
    """
    if up_axis not in ("Y", "Z"):
        raise ValueError("scene.up_axis must be Y or Z")
    if not np.isfinite(voxel_size) or voxel_size <= 0:
        raise ValueError("voxel_size must be finite and > 0")
    emit = log if log is not None else log_message
    cfg = _merge_settings(settings)

    summary: dict[str, Any] = {
        "detected": False,
        "reused_stage1_detection": False,
        "accepted_regions": 0,
        "rejected_regions": [],
        "rejection_reasons": {},
        "boxes": [],
        "box_count": 0,
        "slab_count": 0,
        "replaced_area": 0.0,
        "removed_faces": 0,
        "added_faces": 0,
        "net_face_delta": 0,
        "blended_vertices": 0,
        "blend_rollbacks": 0,
        "vetoed_candidates": 0,
        "vetoed_faces": 0,
        "settings": cfg,
    }
    if metrics is None:
        metrics = summary
    else:
        metrics.update(summary)
        summary = metrics

    if not len(mesh.faces):
        return mesh

    # Centered right-handed Y-up frame (matches _correct_floor in mesh_plane_flattening.py).
    order = [1, 2, 0] if up_axis == "Z" else [0, 1, 2]
    restore = np.argsort(order)
    bounds = np.asarray(mesh.bounds, dtype=np.float64)
    origin = bounds.mean(axis=0)
    world_origin = origin + (
        np.zeros(3, dtype=np.float64)
        if source_origin is None
        else np.asarray(source_origin, dtype=np.float64)
    )
    vertices = np.asarray(mesh.vertices, dtype=np.float64)[:, order] - origin[order]
    faces = np.asarray(mesh.faces, dtype=np.int64)

    upward_areas, total_areas, centers = _face_areas_and_normals_y_up(vertices, faces)

    use_floor_veto = (
        semantic_data is not None
        and semantic_settings is not None
        and bool(semantic_settings.get("floor_veto", True))
    )
    non_floor_face_mask = None
    min_conf = 0.5
    min_views = 2
    if use_floor_veto and semantic_data is not None and semantic_settings is not None:
        from .semantic_inference import OBSTACLE_ID, STAIRS_ID, WALL_ID, semantic_breakdown

        min_conf = float(semantic_settings["min_confidence"])
        min_views = int(semantic_settings["min_views"])
        non_floor_face_mask = (
            np.isin(semantic_data["labels"], (OBSTACLE_ID, WALL_ID, STAIRS_ID))
            & (semantic_data["confidences"] >= min_conf)
            & (semantic_data["views"] >= min_views)
        )

    max_slope_deg = float(cfg["max_slope_degrees"])
    min_region_area = float(cfg["min_region_area"])
    max_res_p95 = float(cfg["max_residual_p95_voxels"]) * voxel_size
    cell_size = float(cfg["grid_cell_voxels"]) * voxel_size
    closing_iterations = int(cfg["closing_iterations"])
    min_box_area = float(cfg["min_box_area"])
    min_box_width = float(cfg["min_box_width_voxels"]) * voxel_size
    max_boxes = int(cfg["max_boxes_per_region"])
    min_coverage_ratio = float(cfg["min_coverage_ratio"])
    thickness = float(cfg["box_thickness_voxels"]) * voxel_size
    removal_tol = float(cfg["removal_tolerance_voxels"]) * voxel_size
    smooth_slab_cell_voxels = float(cfg["smooth_slab_cell_voxels"])
    smooth_slab_sigma_voxels = float(cfg["smooth_slab_sigma_voxels"])
    blend_width = float(cfg["perimeter_blend_width_voxels"]) * voxel_size
    blend_max_delta = float(cfg["perimeter_blend_max_delta_voxels"]) * voxel_size

    remove_mask = np.zeros(len(faces), dtype=bool)
    box_vertices_list: list[np.ndarray] = []
    box_faces_list: list[np.ndarray] = []
    accepted_region_records: list[dict[str, Any]] = []
    next_vertex_offset = len(vertices)

    use_compact_predetected = (
        predetected_face_cand_ids is not None
        and predetected_planes is not None
        and len(predetected_face_cand_ids) == len(faces)
    )
    used_predetected = use_compact_predetected or (
        predetected_floors is not None
        and all(len(mask) == len(faces) for mask, _, _ in predetected_floors)
    )
    summary["reused_stage1_detection"] = used_predetected
    if (
        use_compact_predetected
        and predetected_face_cand_ids is not None
        and predetected_planes is not None
    ):
        emit(
            f"[floor_box] reusing {len(predetected_planes)} predetected floor candidates "
            f"across {len(faces):,} faces"
        )
        raw_iter = []
        for idx, (n_world, d_world) in enumerate(predetected_planes):
            mask = predetected_face_cand_ids == idx
            if not np.any(mask):
                del mask
                continue
            if n_world is None or d_world is None:
                raw_iter.append((mask, None, None))
            else:
                nw = np.asarray(n_world, dtype=np.float64)
                raw_iter.append((mask, nw[order], float(d_world + origin @ nw)))
    elif used_predetected and predetected_floors is not None:
        emit(
            f"[floor_box] reusing {len(predetected_floors)} predetected floor candidates "
            f"across {len(faces):,} faces"
        )
        raw_iter = []
        for mask, n_world, d_world in predetected_floors:
            if not np.any(mask):
                continue
            if n_world is None or d_world is None:
                raw_iter.append((mask, None, None))
            else:
                nw = np.asarray(n_world, dtype=np.float64)
                raw_iter.append((mask, nw[order], float(d_world + origin @ nw)))
    else:
        emit(f"[floor_box] detecting flat floors across {len(faces):,} faces")
        raw_iter = detect_floors(vertices, faces, voxel_size)

    cos25 = float(np.cos(np.deg2rad(25.0)))
    raw_candidates: list[tuple[int, str, np.ndarray, np.ndarray, float]] = []
    smooth_terrain_comps: list[tuple[int, str, np.ndarray, float]] = []
    for raw_idx, (mask, normal, offset) in enumerate(raw_iter, start=1):
        summary["detected"] = True
        if normal is None or offset is None:
            flat_mask = mask & (upward_areas > cos25 * total_areas)
            if (
                use_floor_veto
                and not (used_predetected and predetected_vetoed)
                and non_floor_face_mask is not None
            ):
                veto_faces = flat_mask & non_floor_face_mask
                summary["vetoed_faces"] += int(veto_faces.sum())
                flat_mask = flat_mask & ~veto_faces
            terrain_comps = _region_connected_components(vertices, faces, np.flatnonzero(flat_mask))
            for t_idx, t_comp_ids in enumerate(terrain_comps, start=1):
                t_area = float(np.maximum(upward_areas[t_comp_ids], 0.0).sum())
                if t_area < min_region_area:
                    _record_rejection(
                        summary,
                        "insufficient_area",
                        {
                            "candidate": raw_idx,
                            "component": t_idx,
                            "faces": int(len(t_comp_ids)),
                            "area": t_area,
                        },
                    )
                    continue
                t_mask = np.zeros(len(faces), dtype=bool)
                t_mask[t_comp_ids] = True
                if (
                    use_floor_veto
                    and not (used_predetected and predetected_vetoed)
                    and semantic_data is not None
                    and semantic_settings is not None
                ):
                    from .semantic_inference import semantic_breakdown

                    sem = semantic_breakdown(
                        t_mask,
                        np.maximum(upward_areas, 0.0),
                        semantic_data["labels"],
                        semantic_data["confidences"],
                        semantic_data["views"],
                        min_conf,
                        min_views,
                        veto_stairs=True,
                    )
                    if (
                        sem["known_frac"] >= 0.15
                        and sem["non_floor_frac_of_known"] >= 0.5
                        and sem["floor_frac_of_known"] < 0.2
                    ):
                        summary["vetoed_candidates"] += 1
                        _record_rejection(
                            summary,
                            "semantic_veto",
                            {"candidate": f"{raw_idx}.{t_idx}", "faces": int(len(t_comp_ids))},
                        )
                        emit(f"[floor_box] candidate {raw_idx}.{t_idx} rejected: semantic_veto")
                        continue
                weights = np.sqrt(np.maximum(upward_areas[t_comp_ids].astype(np.float64), 0.0))
                t_centers = centers[t_comp_ids].astype(np.float64)
                fitted = _fit(t_centers, weights)
                if fitted is not None:
                    fn, fd = fitted
                    if fn[1] < 0:
                        fn, fd = -fn, -fd
                    f_slope = float(np.degrees(np.arccos(np.clip(fn[1], -1.0, 1.0))))
                    f_res_p95 = float(np.percentile(np.abs(t_centers @ fn + fd), 95))
                    if f_slope <= max_slope_deg and f_res_p95 <= max_res_p95:
                        raw_candidates.append(
                            (raw_idx, f"{raw_idx}.t{t_idx}", t_mask, fn, float(fd))
                        )
                        continue
                smooth_terrain_comps.append((raw_idx, f"{raw_idx}.s{t_idx}", t_comp_ids, t_area))
            continue
        raw_candidates.append(
            (raw_idx, str(raw_idx), mask, np.asarray(normal, dtype=np.float64), float(offset))
        )

    for cand_idx, cand_label, mask, normal, offset in raw_candidates:
        use_mask = mask
        if (
            use_floor_veto
            and not (used_predetected and predetected_vetoed)
            and non_floor_face_mask is not None
            and semantic_data is not None
            and semantic_settings is not None
        ):
            sem = semantic_breakdown(
                mask,
                np.maximum(upward_areas, 0.0),
                semantic_data["labels"],
                semantic_data["confidences"],
                semantic_data["views"],
                min_conf,
                min_views,
                veto_stairs=True,
            )
            if (
                sem["known_frac"] >= 0.15
                and sem["non_floor_frac_of_known"] >= 0.5
                and sem["floor_frac_of_known"] < 0.2
            ):
                summary["vetoed_candidates"] += 1
                _record_rejection(
                    summary,
                    "semantic_veto",
                    {"candidate": cand_label, "faces": int(mask.sum())},
                )
                emit(f"[floor_box] candidate {cand_label} rejected: semantic_veto")
                continue
            veto_faces = mask & non_floor_face_mask
            summary["vetoed_faces"] += int(veto_faces.sum())
            use_mask = mask & ~veto_faces
            if not np.any(use_mask):
                summary["vetoed_candidates"] += 1
                _record_rejection(
                    summary,
                    "semantic_veto",
                    {"candidate": cand_label, "faces": int(mask.sum())},
                )
                emit(f"[floor_box] candidate {cand_label} rejected: semantic_veto (all faces)")
                continue

        # Normalize orientation so normal points upward (+Y).
        normal_vec = np.asarray(normal, dtype=np.float64)
        offset_val = float(offset)
        if normal_vec[1] < 0:
            normal_vec = -normal_vec
            offset_val = -offset_val
        slope_deg = float(np.degrees(np.arccos(np.clip(normal_vec[1], -1.0, 1.0))))
        if slope_deg > max_slope_deg:
            cand_area = float(np.maximum(upward_areas[use_mask], 0.0).sum())
            _record_rejection(
                summary,
                "slope_exceeds_flat_limit",
                {
                    "candidate": cand_label,
                    "slope_degrees": slope_deg,
                    "faces": int(use_mask.sum()),
                    "area": cand_area,
                },
            )
            emit(
                f"[floor_box] candidate {cand_label} rejected: slope_exceeds_flat_limit "
                f"(slope={slope_deg:.2f} deg > {max_slope_deg:.2f} deg)"
            )
            continue

        cand_ids = np.flatnonzero(use_mask)
        components = _region_connected_components(vertices, faces, cand_ids)

        for comp_idx, comp_ids in enumerate(components, start=1):
            comp_area = float(np.maximum(upward_areas[comp_ids].astype(np.float64), 0.0).sum())
            if comp_area < min_region_area:
                _record_rejection(
                    summary,
                    "insufficient_area",
                    {
                        "candidate": cand_label,
                        "component": comp_idx,
                        "faces": int(len(comp_ids)),
                        "area": comp_area,
                    },
                )
                continue

            comp_centers = centers[comp_ids].astype(np.float64)
            residuals = np.abs(comp_centers @ normal_vec + offset_val)
            res_p95 = float(np.percentile(residuals, 95))
            del residuals
            if res_p95 > max_res_p95:
                _record_rejection(
                    summary,
                    "high_plane_residual",
                    {
                        "candidate": cand_label,
                        "component": comp_idx,
                        "area": comp_area,
                        "residual_p95": res_p95,
                    },
                )
                emit(
                    f"[floor_box] candidate {cand_label}.{comp_idx} rejected: "
                    f"high_plane_residual (p95={res_p95:.4f} > {max_res_p95:.4f})"
                )
                continue

            # Compute OBB frame in XZ.
            pts_xz = comp_centers[:, [0, 2]]
            angle = _minimum_area_yaw(pts_xz)
            cos_a = float(np.cos(angle))
            sin_a = float(np.sin(angle))
            origin_xz = pts_xz.mean(axis=0)

            comp_tris = vertices[faces[comp_ids]]
            tri_u, tri_v = _project_xz(comp_tris[:, :, [0, 2]], origin_xz, cos_a, sin_a)
            u_min = float(tri_u.min())
            v_min = float(tri_v.min())
            u_max = float(tri_u.max())
            v_max = float(tri_v.max())
            nu = max(1, int(np.ceil((u_max - u_min) / cell_size)))
            nv = max(1, int(np.ceil((v_max - v_min) / cell_size)))
            if nu * nv > 2_000_000:
                _record_rejection(
                    summary,
                    "footprint_unreliable",
                    {
                        "candidate": cand_idx,
                        "component": comp_idx,
                        "area": comp_area,
                        "grid_cells": int(nu * nv),
                    },
                )
                emit(
                    f"[floor_box] candidate {cand_idx}.{comp_idx} rejected: "
                    f"footprint_unreliable (grid={nu}x{nv})"
                )
                continue

            supported = np.zeros((nu, nv), dtype=bool)
            _rasterize_triangles_uv(tri_u, tri_v, u_min, v_min, cell_size, nu, nv, supported)

            # Close small pinholes / furniture-leg footprints while keeping real openings
            # and outer footprint borders intact (pad False so closing never erodes edges).
            if closing_iterations > 0 and nu > 2 and nv > 2:
                pad = closing_iterations
                padded = np.pad(supported, pad, mode="constant", constant_values=False)
                closed = binary_closing(padded, iterations=closing_iterations)
                supported = closed[pad:-pad, pad:-pad]

            world_x_min = float(comp_tris[:, :, 0].min())
            world_x_max = float(comp_tris[:, :, 0].max())
            world_z_min = float(comp_tris[:, :, 2].min())
            world_z_max = float(comp_tris[:, :, 2].max())
            del comp_tris

            # Floor boxes sit at the floor plane and extend downward; overhead
            # furniture, walls, pillars, thresholds, and stairs are preserved
            # intact because only faces belonging to comp_ids are removed.
            rects = _extract_maximal_rectangles(
                supported,
                cell_size,
                min_box_area,
                max_boxes,
                min_box_width=min_box_width,
            )
            del supported
            if not rects:
                _record_rejection(
                    summary,
                    "no_valid_boxes",
                    {"candidate": cand_label, "component": comp_idx, "area": comp_area},
                )
                emit(f"[floor_box] candidate {cand_label}.{comp_idx} rejected: no_valid_boxes")
                continue

            # Collect face IDs inside the component XZ bounds in chunks (no full-mesh mask).
            xz_chunks: list[np.ndarray] = []
            for start in range(0, len(centers), _FACE_BATCH_SIZE):
                stop = min(start + _FACE_BATCH_SIZE, len(centers))
                cb = centers[start:stop]
                mb = (
                    (cb[:, 0] >= world_x_min)
                    & (cb[:, 0] <= world_x_max)
                    & (cb[:, 2] >= world_z_min)
                    & (cb[:, 2] <= world_z_max)
                )
                if np.any(mb):
                    xz_chunks.append(np.flatnonzero(mb) + start)
            xz_ids = np.concatenate(xz_chunks) if xz_chunks else np.empty(0, dtype=np.int64)
            del xz_chunks

            # Under-floor clearance check per box against substantial non-component
            # geometry strictly inside the box body (below removal_tol).
            sorted_comp_ids = np.sort(comp_ids)
            if len(xz_ids):
                pos_c = np.searchsorted(sorted_comp_ids, xz_ids)
                in_comp = pos_c < len(sorted_comp_ids)
                in_comp[in_comp] &= sorted_comp_ids[pos_c[in_comp]] == xz_ids[in_comp]
                cand_clearance_ids = xz_ids[~in_comp]
                del pos_c, in_comp
            else:
                cand_clearance_ids = np.empty(0, dtype=np.int64)
            del sorted_comp_ids
            if len(cand_clearance_ids):
                clr_c = centers[cand_clearance_ids].astype(np.float64)
                clr_u, clr_v = _project_xz(clr_c[:, [0, 2]], origin_xz, cos_a, sin_a)
                clr_signed = clr_c @ normal_vec + offset_val
                del clr_c
            else:
                clr_u = clr_v = clr_signed = np.empty(0, dtype=np.float64)
            del cand_clearance_ids

            accepted_rects: list[tuple[int, int, int, int]] = []
            for r0, c0, r1, c1 in rects:
                bu0 = u_min + r0 * cell_size
                bu1 = u_min + r1 * cell_size
                bv0 = v_min + c0 * cell_size
                bv1 = v_min + c1 * cell_size
                if len(clr_u):
                    inside_box = (
                        (clr_u > bu0 + 0.5 * cell_size)
                        & (clr_u < bu1 - 0.5 * cell_size)
                        & (clr_v > bv0 + 0.5 * cell_size)
                        & (clr_v < bv1 - 0.5 * cell_size)
                        & (clr_signed > -thickness + 1e-4)
                        & (clr_signed < -removal_tol)
                    )
                    if int(inside_box.sum()) >= 10:
                        _record_rejection(
                            summary,
                            "clearance_violation",
                            {
                                "candidate": cand_label,
                                "component": comp_idx,
                                "collisions": int(inside_box.sum()),
                                "box_area": float((bu1 - bu0) * (bv1 - bv0)),
                            },
                        )
                        continue
                accepted_rects.append((r0, c0, r1, c1))
            del clr_u, clr_v, clr_signed

            if not accepted_rects:
                del xz_ids
                emit(
                    f"[floor_box] candidate {cand_label}.{comp_idx} rejected: "
                    "clearance_violation (all boxes)"
                )
                continue

            accepted_rects = _merge_adjacent_rectangles(accepted_rects)

            covered_cells = sum((r1 - r0) * (c1 - c0) for r0, c0, r1, c1 in accepted_rects)
            covered_area = float(covered_cells * cell_size * cell_size)
            if covered_area / max(comp_area, 1e-12) < min_coverage_ratio:
                del xz_ids
                _record_rejection(
                    summary,
                    "footprint_unreliable",
                    {
                        "candidate": cand_label,
                        "component": comp_idx,
                        "area": comp_area,
                        "covered_area": covered_area,
                        "coverage_ratio": covered_area / max(comp_area, 1e-12),
                    },
                )
                emit(
                    f"[floor_box] candidate {cand_label}.{comp_idx} rejected: "
                    f"footprint_unreliable (coverage={covered_area / max(comp_area, 1e-12):.2f})"
                )
                continue

            # Build union mask of accepted rectangles and remove covered floor faces.
            rect_mask = np.zeros((nu, nv), dtype=bool)
            for r0, c0, r1, c1 in accepted_rects:
                rect_mask[r0:r1, c0:c1] = True

            # Close tiny interior gaps left by greedy rectangle packing (< min_box_area,
            # e.g. < 0.25 m^2) while keeping genuine openings intact.
            filled_rect = binary_fill_holes(rect_mask)
            interior_gaps = filled_rect & ~rect_mask
            if np.any(interior_gaps):
                gap_labels, gap_count = nd_label(interior_gaps)
                small_gap_max_cells = max(1, int(np.floor(min_box_area / (cell_size * cell_size))))
                gap_counts = np.bincount(gap_labels.ravel())
                for gap_id in range(1, gap_count + 1):
                    if gap_counts[gap_id] < small_gap_max_cells:
                        rect_mask[gap_labels == gap_id] = True
                covered_area = float(rect_mask.sum() * cell_size * cell_size)

            # Remove original upward-facing floor faces whose vertices, edge midpoints,
            # and centroid all lie inside accepted boxes and within removal_tol of the
            # fitted plane so straddling/concave-corner border triangles are retained
            # (eliminating perimeter slits/holes) and interior bumps are cleared.
            verts_in_box = _triangles_fully_inside_mask(
                tri_u, tri_v, rect_mask, u_min, v_min, cell_size, nu, nv
            )
            cent_dist = np.abs(comp_centers @ normal_vec + offset_val)
            face_removable = (
                verts_in_box & (cent_dist <= removal_tol) & (upward_areas[comp_ids] > 0.0)
            )

            # Also clear bumpy floor remnants & side triangles inside the box slab
            # [plane_y - removal_tol, plane_y + bump_clear_above]. On clean synthetic
            # floors (small res_p95), bump_clear_above stays at 1.5*voxel (3 cm) so
            # real 4 cm thresholds survive; on undulating real TSDF floors it expands
            # up to removal_tol (7 cm) to remove bumps poking above the box top.
            # Compute y bounds and plane_y only on faces inside xz_ids in chunks.
            bump_clear_above = min(removal_tol, max(2.0 * voxel_size, 2.5 * res_p95))
            slab_chunks: list[np.ndarray] = []
            for start in range(0, len(xz_ids), _FACE_BATCH_SIZE):
                stop = min(start + _FACE_BATCH_SIZE, len(xz_ids))
                ids_b = xz_ids[start:stop]
                if use_floor_veto and non_floor_face_mask is not None:
                    ids_b = ids_b[~non_floor_face_mask[ids_b]]
                    if not len(ids_b):
                        continue
                cb = centers[ids_b].astype(np.float64)
                plane_y_b = (
                    -(cb[:, 0] * normal_vec[0] + cb[:, 2] * normal_vec[2] + offset_val)
                    / normal_vec[1]
                )
                ys_b = vertices[faces[ids_b], 1]
                in_slab = (ys_b.min(axis=1) >= plane_y_b - removal_tol) & (
                    ys_b.max(axis=1) <= plane_y_b + bump_clear_above
                )
                if np.any(in_slab):
                    s_ids = ids_b[in_slab]
                    slab_tris = vertices[faces[s_ids]]
                    su, sv = _project_xz(slab_tris[:, :, [0, 2]], origin_xz, cos_a, sin_a)
                    s_hit = _triangles_fully_inside_mask(
                        su, sv, rect_mask, u_min, v_min, cell_size, nu, nv
                    )
                    if np.any(s_hit):
                        slab_chunks.append(s_ids[s_hit])
            del xz_ids
            slab_removable_ids = (
                np.concatenate(slab_chunks) if slab_chunks else np.empty(0, dtype=np.int64)
            )
            del slab_chunks, tri_u, tri_v, comp_centers

            # Generate watertight slab meshes (4-connected orthogonal components via
            # earcut, with single-rectangle fast path and per-box fallback).
            slab_meshes = _build_slab_meshes_from_mask(
                rect_mask,
                accepted_rects,
                u_min,
                v_min,
                cell_size,
                origin_xz,
                cos_a,
                sin_a,
                normal_vec,
                offset_val,
                thickness,
            )
            if slab_meshes is None:
                _record_rejection(
                    summary,
                    "invalid_box_geometry",
                    {"candidate": cand_label, "component": comp_idx, "area": comp_area},
                )
                emit(
                    f"[floor_box] candidate {cand_label}.{comp_idx} rejected: invalid_box_geometry"
                )
                continue

            region_verts: list[np.ndarray] = []
            region_faces: list[np.ndarray] = []
            region_added_faces = 0
            v_cursor = next_vertex_offset
            for sv, sf in slab_meshes:
                region_verts.append(sv)
                region_faces.append(sf + v_cursor)
                region_added_faces += len(sf)
                v_cursor += len(sv)

            region_box_meta: list[dict[str, Any]] = []
            world_normal = normal_vec[restore]
            world_offset = float(offset_val - world_origin @ world_normal)
            for r0, c0, r1, c1 in accepted_rects:
                bu0 = u_min + r0 * cell_size
                bu1 = u_min + r1 * cell_size
                bv0 = v_min + c0 * cell_size
                bv1 = v_min + c1 * cell_size
                cu_mid = 0.5 * (bu0 + bu1)
                cv_mid = 0.5 * (bv0 + bv1)
                c_xz = _unproject_xz(
                    np.array([cu_mid]), np.array([cv_mid]), origin_xz, cos_a, sin_a
                )[0]
                y_top_mid = (
                    -(normal_vec[0] * c_xz[0] + normal_vec[2] * c_xz[1] + offset_val)
                    / normal_vec[1]
                )
                box_center_local = np.array([c_xz[0], y_top_mid - 0.5 * thickness, c_xz[1]])
                box_center_world = (box_center_local[restore] + world_origin).tolist()
                region_box_meta.append(
                    {
                        "candidate": cand_label,
                        "component": comp_idx,
                        "width_u": float(bu1 - bu0),
                        "length_v": float(bv1 - bv0),
                        "thickness": float(thickness),
                        "area": float((bu1 - bu0) * (bv1 - bv0)),
                        "yaw_degrees": float(np.degrees(angle)),
                        "center": box_center_world,
                        "plane_normal": world_normal.tolist(),
                        "plane_offset": world_offset,
                    }
                )

            removed_comp_ids = comp_ids[face_removable]
            remove_mask[removed_comp_ids] = True
            if len(slab_removable_ids):
                remove_mask[slab_removable_ids] = True
            box_vertices_list.extend(region_verts)
            box_faces_list.extend(region_faces)
            next_vertex_offset = v_cursor
            summary["accepted_regions"] += 1
            summary["slab_count"] += len(slab_meshes)
            summary["boxes"].extend(region_box_meta)
            summary["replaced_area"] += covered_area
            accepted_region_records.append(
                {
                    "rect_mask": rect_mask,
                    "cell_size": cell_size,
                    "u_min": u_min,
                    "v_min": v_min,
                    "origin_xz": origin_xz,
                    "cos_a": cos_a,
                    "sin_a": sin_a,
                    "normal_vec": normal_vec,
                    "offset_val": offset_val,
                    "world_x_min": world_x_min,
                    "world_x_max": world_x_max,
                    "world_z_min": world_z_min,
                    "world_z_max": world_z_max,
                    "blend_max_delta": float(min(removal_tol, max(blend_max_delta, 1.5 * res_p95))),
                }
            )
            emit(
                f"[floor_box] accepted candidate {cand_label}.{comp_idx}: "
                f"slabs={len(slab_meshes)} boxes={len(region_box_meta)} area={covered_area:.3f} "
                f"removed_comp={len(removed_comp_ids):,} removed_slab={len(slab_removable_ids):,} "
                f"added={region_added_faces:,} "
                f"slope={slope_deg:.2f} deg res_p95={res_p95:.4f} clear_above={bump_clear_above:.4f}"
            )

    for _raw_idx, cand_label, t_comp_ids, t_area in smooth_terrain_comps:
        slab_res, rej_reason = _build_smooth_terrain_slab(
            vertices,
            faces,
            centers,
            upward_areas,
            t_comp_ids,
            voxel_size,
            cell_voxels=smooth_slab_cell_voxels,
            sigma_voxels=smooth_slab_sigma_voxels,
            thickness=thickness,
            removal_tol=removal_tol,
            blend_max_delta=blend_max_delta,
            non_floor_face_mask=non_floor_face_mask if use_floor_veto else None,
        )
        if slab_res is None:
            reason = rej_reason or "terrain_non_planar"
            _record_rejection(
                summary,
                reason,
                {"candidate": cand_label, "faces": int(len(t_comp_ids)), "area": t_area},
            )
            emit(
                f"[floor_box] candidate {cand_label} rejected: {reason} "
                f"(area={t_area:.3f}, faces={len(t_comp_ids):,})"
            )
            continue

        sv = slab_res["verts"]
        sf = slab_res["faces"]
        removed_comp_ids = slab_res["removed_comp_ids"]
        slab_removable_ids = slab_res["slab_removable_ids"]
        covered_area = slab_res["covered_area"]
        remove_mask[removed_comp_ids] = True
        if len(slab_removable_ids):
            remove_mask[slab_removable_ids] = True
        box_vertices_list.append(sv)
        box_faces_list.append(sf + next_vertex_offset)
        next_vertex_offset += len(sv)
        center_world = (slab_res["center_local"][restore] + world_origin).tolist()
        summary["accepted_regions"] += 1
        summary["slab_count"] += 1
        summary["boxes"].append(
            {
                "candidate": cand_label,
                "component": 1,
                "kind": "smooth_slab",
                "width_u": slab_res["width_u"],
                "length_v": slab_res["length_v"],
                "thickness": float(thickness),
                "area": covered_area,
                "yaw_degrees": slab_res["yaw_degrees"],
                "center": center_world,
                "slope_p95_degrees": slab_res["slope_p95"],
                "residual_p95": slab_res["res_p95"],
            }
        )
        summary["replaced_area"] += covered_area
        accepted_region_records.append(slab_res["record"])
        emit(
            f"[floor_box] accepted smooth terrain {cand_label}: "
            f"area={covered_area:.3f} removed_comp={len(removed_comp_ids):,} "
            f"removed_slab={len(slab_removable_ids):,} added={len(sf):,} "
            f"slope_p95={slab_res['slope_p95']:.2f} deg res_p95={slab_res['res_p95']:.4f} "
            f"clear_above={slab_res['bump_clear_above']:.4f}"
        )

    if not box_faces_list:
        emit(f"[floor_box] no regions replaced (rejected={len(summary['rejected_regions'])})")
        return mesh

    del centers, raw_candidates, smooth_terrain_comps
    kept_mask = ~remove_mask
    removed_count = int(remove_mask.sum())
    del remove_mask
    kept_faces = faces[kept_mask]
    del faces
    kept_upward = upward_areas[kept_mask]
    del upward_areas
    kept_total = total_areas[kept_mask]
    del total_areas
    kept_non_floor = non_floor_face_mask[kept_mask] if non_floor_face_mask is not None else None
    del non_floor_face_mask
    moved_vertices_out: list[np.ndarray] = []
    blended_vertices, blended_count, blend_rollbacks = _blend_box_perimeters(
        vertices,
        kept_faces,
        kept_upward,
        kept_total,
        kept_non_floor,
        accepted_region_records,
        blend_width,
        blend_max_delta,
        in_place=True,
        moved_vertices_out=moved_vertices_out,
    )
    del kept_upward, kept_total, kept_non_floor, accepted_region_records
    summary["blended_vertices"] = blended_count
    summary["blend_rollbacks"] = blend_rollbacks

    all_vertices = np.vstack([blended_vertices, *box_vertices_list])
    del blended_vertices, vertices, box_vertices_list
    all_faces = np.vstack([kept_faces, *box_faces_list])
    added_count = int(sum(len(bf) for bf in box_faces_list))
    del box_faces_list
    summary["box_count"] = len(summary["boxes"])
    summary["removed_faces"] = removed_count
    summary["added_faces"] = added_count
    summary["net_face_delta"] = added_count - removed_count

    # Restore coordinate order and add origin in-place to avoid doubling the vertex array.
    if not np.array_equal(restore, np.arange(3)):
        for start in range(0, len(all_vertices), _FACE_BATCH_SIZE):
            stop = min(start + _FACE_BATCH_SIZE, len(all_vertices))
            all_vertices[start:stop] = all_vertices[start:stop, restore] + origin
    else:
        all_vertices += origin
    result = trimesh.Trimesh(vertices=all_vertices, faces=all_faces, process=False)
    del all_vertices, all_faces
    result.remove_unreferenced_vertices()
    if face_protection is not None:
        face_protection.add_faces(added_count, keep=kept_mask)
        if moved_vertices_out:
            moved_ids = np.concatenate(moved_vertices_out)
            moved_mask = np.zeros(int(moved_ids.max()) + 1, dtype=bool)
            moved_mask[moved_ids] = True
            for start in range(0, len(kept_faces), _FACE_BATCH_SIZE):
                stop = min(start + _FACE_BATCH_SIZE, len(kept_faces))
                batch = kept_faces[start:stop]
                in_rng = batch < len(moved_mask)
                hit = np.zeros(batch.shape, dtype=bool)
                hit[in_rng] = moved_mask[batch[in_rng]]
                face_protection.mask[start:stop] |= hit.any(axis=1)
    del kept_faces, kept_mask
    from .mesh_simplification import _trim_free_heap_pages

    gc.collect()
    _trim_free_heap_pages()
    emit(
        f"[floor_box] replaced_regions={summary['accepted_regions']} "
        f"slabs={summary['slab_count']} boxes={summary['box_count']} "
        f"area={summary['replaced_area']:.3f} blended_vertices={blended_count:,} "
        f"faces={len(mesh.faces):,}->{len(result.faces):,}"
    )
    return result
