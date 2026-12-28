"""Automatic flat-floor replacement with bounded box geometry (Issue #246)."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import mapbox_earcut
import numpy as np
import trimesh
from scipy.ndimage import binary_closing, distance_transform_edt
from scipy.ndimage import label as nd_label
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import ConvexHull

from .console import log as log_message
from .floor_detection import _fit, detect_floors
from .mesh_topology import _FACE_BATCH_SIZE, _face_adjacency_pairs, edge_topology_counts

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
    "terrain_band_voxels": 3.0,
    "terrain_max_levels": 16,
    "terrain_max_terrace_border_ratio": 2.0,
    "terrain_max_terrace_step_voxels": 1.75,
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
    upward_areas = np.empty(n_faces, dtype=np.float64)
    total_areas = np.empty(n_faces, dtype=np.float64)
    centers = np.empty((n_faces, 3), dtype=np.float64)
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
        for i in multi:
            target[u0[i] : u1[i] + 1, v0[i] : v1[i] + 1] = True
        return

    # For multi-cell triangles, test cell centers with exact barycentric sign test.
    # For small triangles (common in 2 cm meshes), loop is fast and exact.
    for i in multi:
        iu0, iu1, iv0, iv1 = int(u0[i]), int(u1[i]), int(v0[i]), int(v1[i])
        ax, bx, cx = float(tri_u[i, 0]), float(tri_u[i, 1]), float(tri_u[i, 2])
        ay, by, cy = float(tri_v[i, 0]), float(tri_v[i, 1]), float(tri_v[i, 2])
        denom = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy)
        if abs(denom) <= 1e-18:
            continue
        inv_denom = 1.0 / denom
        pu = u_min + (np.arange(iu0, iu1 + 1, dtype=np.float64) + 0.5) * cell_size
        pv = v_min + (np.arange(iv0, iv1 + 1, dtype=np.float64) + 0.5) * cell_size
        gu = pu[:, None]
        gv = pv[None, :]
        w1 = ((by - cy) * (gu - cx) + (cx - bx) * (gv - cy)) * inv_denom
        w2 = ((cy - ay) * (gu - cx) + (ax - cx) * (gv - cy)) * inv_denom
        w3 = 1.0 - w1 - w2
        inside = (w1 >= -1e-6) & (w2 >= -1e-6) & (w3 >= -1e-6)
        target[iu0 : iu1 + 1, iv0 : iv1 + 1] |= inside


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
    rows, cols = comp_mask.shape
    outgoing: dict[tuple[int, int], list[tuple[int, int]]] = {}

    def _add_edge(a: tuple[int, int], b: tuple[int, int]) -> None:
        outgoing.setdefault(a, []).append(b)

    rs, cs = np.nonzero(comp_mask)
    for r_val, c_val in zip(rs.tolist(), cs.tolist(), strict=True):
        if c_val == 0 or not comp_mask[r_val, c_val - 1]:
            _add_edge((r_val, c_val), (r_val + 1, c_val))
        if r_val == rows - 1 or not comp_mask[r_val + 1, c_val]:
            _add_edge((r_val + 1, c_val), (r_val + 1, c_val + 1))
        if c_val == cols - 1 or not comp_mask[r_val, c_val + 1]:
            _add_edge((r_val + 1, c_val + 1), (r_val, c_val + 1))
        if r_val == 0 or not comp_mask[r_val - 1, c_val]:
            _add_edge((r_val, c_val + 1), (r_val, c_val))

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
) -> tuple[np.ndarray, int, int]:
    """Smoothly blend unanchored retained floor vertices near slab perimeters."""
    if not len(kept_faces) or not region_records or blend_width <= 0 or max_delta <= 0:
        return vertices, 0, 0

    n_verts = len(vertices)
    referenced = np.zeros(n_verts, dtype=bool)
    referenced[kept_faces.ravel()] = True

    # Anchor vertices touching steep/vertical/downward faces or semantic non-floor faces.
    cos_limit = float(np.cos(np.deg2rad(45.0)))
    steep_or_down = (kept_upward_areas / np.maximum(kept_total_areas, 1e-18)) < cos_limit
    anchor_faces = steep_or_down
    if non_floor_kept_mask is not None:
        anchor_faces = anchor_faces | non_floor_kept_mask
    anchored = np.zeros(n_verts, dtype=bool)
    if np.any(anchor_faces):
        anchored[kept_faces[anchor_faces].ravel()] = True
    movable_mask = referenced & ~anchored
    if not np.any(movable_mask):
        return vertices, 0, 0

    best_weight = np.zeros(n_verts, dtype=np.float64)
    best_delta = np.zeros(n_verts, dtype=np.float64)
    movable_ids = np.flatnonzero(movable_mask)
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
        cand_vids = movable_ids[cand_pos]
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
        cand_vids = cand_vids[in_grid]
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
        cand_vids = cand_vids[in_band]
        dist_m = dist_m[in_band]
        is_inside = is_inside[in_band]

        plane_y = (
            -(mv_x[cand_pos] * normal_vec[0] + mv_z[cand_pos] * normal_vec[2] + offset_val)
            / normal_vec[1]
        )
        target_y = np.where(is_inside, plane_y - 0.002, plane_y)
        delta = target_y - mv_y[cand_pos]
        safe_delta = np.abs(delta) <= rec_max_delta
        if not np.any(safe_delta):
            continue
        cand_vids = cand_vids[safe_delta]
        dist_m = dist_m[safe_delta]
        delta = delta[safe_delta]
        is_inside = is_inside[safe_delta]

        weight = np.where(
            is_inside,
            1.0,
            0.5 * (1.0 + np.cos(np.pi * np.clip(dist_m / blend_width, 0.0, 1.0))),
        )
        better = weight > best_weight[cand_vids]
        if np.any(better):
            upd_ids = cand_vids[better]
            best_weight[upd_ids] = weight[better]
            best_delta[upd_ids] = delta[better]

    proposed = best_weight > 0.0
    if not np.any(proposed):
        return vertices, 0, 0

    blended_verts = vertices.copy()
    blended_verts[proposed, 1] += best_weight[proposed] * best_delta[proposed]

    # Check kept faces touching any moved vertex for flipped normals or degeneracies.
    touches_moved = proposed[kept_faces].any(axis=1)
    affected_faces = kept_faces[touches_moved]
    rolled_back = 0
    if len(affected_faces):
        for _ in range(3):
            b_tris = vertices[affected_faces]
            a_tris = blended_verts[affected_faces]
            b_n = np.cross(b_tris[:, 1] - b_tris[:, 0], b_tris[:, 2] - b_tris[:, 0])
            a_n = np.cross(a_tris[:, 1] - a_tris[:, 0], a_tris[:, 2] - a_tris[:, 0])
            b_area = np.linalg.norm(b_n, axis=1) * 0.5
            a_area = np.linalg.norm(a_n, axis=1) * 0.5
            bad = ((b_area > 1e-12) & (a_area <= 1e-12)) | (np.sum(b_n * a_n, axis=1) <= 0.0)
            if not np.any(bad):
                break
            bad_verts = np.unique(affected_faces[bad].ravel())
            bad_moved = bad_verts[proposed[bad_verts]]
            if not len(bad_moved):
                break
            blended_verts[bad_moved, 1] = vertices[bad_moved, 1]
            proposed[bad_moved] = False
            rolled_back += int(len(bad_moved))

    return blended_verts, int(proposed.sum()), rolled_back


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


def _absorb_small_terrain_islands(
    vertices: np.ndarray,
    faces: np.ndarray,
    centers: np.ndarray,
    upward_areas: np.ndarray,
    models: list[tuple[np.ndarray, float]],
    owner: np.ndarray,
    elig_ids: np.ndarray,
    band_half: float,
    min_region_area: float,
) -> np.ndarray:
    """Reassign tiny (< min_region_area) terrain islands to an adjacent larger plane."""
    owned_pos = np.flatnonzero(owner >= 0)
    if len(owned_pos) < 2 or len(models) < 2:
        return owner
    pairs = _face_adjacency_pairs(faces[elig_ids[owned_pos]], len(vertices))
    if not len(pairs):
        return owner
    o_left = owner[owned_pos[pairs[:, 0]]]
    o_right = owner[owned_pos[pairs[:, 1]]]
    same = o_left == o_right
    same_pairs = pairs[same]
    graph = csr_matrix(
        (np.ones(len(same_pairs), dtype=bool), (same_pairs[:, 0], same_pairs[:, 1])),
        shape=(len(owned_pos), len(owned_pos)),
    )
    n_comp, labels = connected_components(graph, directed=False)
    weights = np.maximum(upward_areas[elig_ids[owned_pos]], 0.0)
    comp_areas = np.bincount(labels, weights=weights, minlength=n_comp)
    is_small = comp_areas < min_region_area
    if not np.any(is_small):
        return owner

    cross = pairs[~same]
    if not len(cross):
        return owner
    l_comp = labels[cross[:, 0]]
    r_comp = labels[cross[:, 1]]
    l_small = is_small[l_comp]
    r_small = is_small[r_comp]
    # Collect adjacency votes: (small_comp, target_plane) -> count
    votes: dict[int, dict[int, int]] = {}
    for idx in np.flatnonzero(l_small & ~r_small).tolist():
        sc = int(l_comp[idx])
        tk = int(o_right[~same][idx])
        d = votes.setdefault(sc, {})
        d[tk] = d.get(tk, 0) + 1
    for idx in np.flatnonzero(r_small & ~l_small).tolist():
        sc = int(r_comp[idx])
        tk = int(o_left[~same][idx])
        d = votes.setdefault(sc, {})
        d[tk] = d.get(tk, 0) + 1
    if not votes:
        return owner

    # Precompute small component centroids for only voted small components.
    order = np.argsort(labels, kind="stable")
    counts = np.bincount(labels, minlength=n_comp)
    bounds = np.r_[0, np.cumsum(counts)]
    tol = 1.5 * band_half
    updated = owner.copy()
    for sc, target_counts in votes.items():
        comp_pos = order[bounds[sc] : bounds[sc + 1]]
        comp_fids = elig_ids[owned_pos[comp_pos]]
        cent = centers[comp_fids].mean(axis=0)
        for tk, _ in sorted(target_counts.items(), key=lambda kv: kv[1], reverse=True):
            n_vec, d_val = models[tk]
            if abs(float(cent @ n_vec + d_val)) <= tol:
                updated[owned_pos[comp_pos]] = tk
                break
    return updated


def _assign_nearest_planes(
    vertices: np.ndarray,
    faces: np.ndarray,
    centers: np.ndarray,
    upward_areas: np.ndarray,
    flat_eligible: np.ndarray,
    models: list[tuple[np.ndarray, float]],
    band_half: float,
    min_region_area: float,
) -> list[tuple[np.ndarray, np.ndarray, float]]:
    """Assign each eligible face to its nearest plane within band_half, sorted by area desc."""
    if not models:
        return []
    elig_ids = np.flatnonzero(flat_eligible)
    if not len(elig_ids):
        return []
    elig_pts = centers[elig_ids]
    best_dist = np.full(len(elig_ids), np.inf, dtype=np.float64)
    owner = np.full(len(elig_ids), -1, dtype=np.int32)
    for k, (n_vec, d_val) in enumerate(models):
        dist = np.abs(elig_pts @ n_vec + d_val)
        better = (dist <= band_half) & (dist < best_dist)
        best_dist[better] = dist[better]
        owner[better] = k
    owner = _absorb_small_terrain_islands(
        vertices, faces, centers, upward_areas, models, owner, elig_ids, band_half, min_region_area
    )
    extracted: list[tuple[float, np.ndarray, np.ndarray, float]] = []
    for k, (n_vec, d_val) in enumerate(models):
        inliers = np.zeros(len(flat_eligible), dtype=bool)
        inliers[elig_ids[owner == k]] = True
        area = float(np.maximum(upward_areas[inliers], 0.0).sum())
        if area >= min_region_area:
            extracted.append((area, inliers, n_vec, float(d_val)))
    extracted.sort(key=lambda item: item[0], reverse=True)
    return [(inliers, n_vec, d_val) for _, inliers, n_vec, d_val in extracted]


def _extract_flat_planes_from_terrain(
    vertices: np.ndarray,
    faces: np.ndarray,
    centers: np.ndarray,
    upward_areas: np.ndarray,
    total_areas: np.ndarray,
    mask: np.ndarray,
    voxel_size: float,
    *,
    min_region_area: float,
    max_slope_degrees: float,
    band_voxels: float = 2.0,
    max_levels: int = 8,
) -> list[tuple[np.ndarray, np.ndarray, float]]:
    """Extract tilted flat sub-planes (<= max_slope_degrees) via RANSAC + nearest-plane hinge."""
    flat_eligible = mask & (upward_areas > 0.5 * total_areas)
    remaining = flat_eligible.copy()
    claimed = np.zeros(len(mask), dtype=bool)
    band_half = band_voxels * voxel_size
    cos_max = float(np.cos(np.deg2rad(max_slope_degrees)))
    rng = np.random.default_rng(73)
    models: list[tuple[np.ndarray, float]] = []

    for _ in range(max_levels):
        rem_ids = np.flatnonzero(remaining)
        if not len(rem_ids):
            break
        rem_w = np.maximum(upward_areas[rem_ids], 0.0)
        w_sum = float(rem_w.sum())
        if w_sum < min_region_area:
            break
        rem_pts = centers[rem_ids]
        n_samp = min(8192, len(rem_ids))
        samp_idx = rng.choice(
            len(rem_ids), size=n_samp, replace=(len(rem_ids) < n_samp), p=rem_w / w_sum
        )
        sp = rem_pts[samp_idx]
        sw = rem_w[samp_idx]

        # Combine horizontal quantile hypotheses with 3-point tilted hypotheses.
        candidates: list[tuple[np.ndarray, float]] = [
            (np.array([0.0, 1.0, 0.0], dtype=np.float64), -float(np.quantile(sp[:, 1], q)))
            for q in np.linspace(0.05, 0.95, 19)
        ]
        i0 = rng.integers(0, n_samp, size=512)
        i1 = rng.integers(0, n_samp, size=512)
        i2 = rng.integers(0, n_samp, size=512)
        a, b, c = sp[i0], sp[i1], sp[i2]
        ns = np.cross(b - a, c - a)
        lengths = np.linalg.norm(ns, axis=1)
        valid = lengths > 1e-4
        if np.any(valid):
            ns = ns[valid] / lengths[valid, None]
            a_v = a[valid]
            flip = ns[:, 1] < 0
            ns[flip] = -ns[flip]
            ok_slope = ns[:, 1] >= cos_max
            for n_vec, pt in zip(ns[ok_slope], a_v[ok_slope], strict=True):
                candidates.append((n_vec, -float(n_vec @ pt)))

        best_score = -1.0
        best_model: tuple[np.ndarray, float] | None = None
        for n_vec, d_val in candidates:
            res = np.abs(sp @ n_vec + d_val)
            score = float(np.sum(sw[res <= band_half]))
            if score > best_score:
                best_score = score
                best_model = (n_vec, d_val)
        if best_model is None:
            break
        n_vec, d_val = best_model
        for _ in range(3):
            inl = remaining & (np.abs(centers @ n_vec + d_val) <= band_half)
            if float(np.maximum(upward_areas[inl], 0.0).sum()) < min_region_area:
                break
            fitted = _fit(centers[inl], np.sqrt(np.maximum(upward_areas[inl], 0.0)))
            if fitted is None:
                break
            fn, fd = fitted
            if fn[1] < 0:
                fn, fd = -fn, -fd
            if fn[1] < cos_max:
                break
            n_vec, d_val = fn, float(fd)
        inliers = flat_eligible & ~claimed & (np.abs(centers @ n_vec + d_val) <= band_half)
        if float(np.maximum(upward_areas[inliers], 0.0).sum()) < min_region_area:
            remaining &= ~inliers
            continue
        claimed |= inliers
        remaining &= ~inliers
        models.append((n_vec, float(d_val)))

    return _assign_nearest_planes(
        vertices, faces, centers, upward_areas, flat_eligible, models, band_half, min_region_area
    )


def _filter_artificial_terraces(
    vertices: np.ndarray,
    faces: np.ndarray,
    centers: np.ndarray,
    upward_areas: np.ndarray,
    total_areas: np.ndarray,
    terrain_mask: np.ndarray,
    sub_planes: list[tuple[np.ndarray, np.ndarray, float]],
    max_border_ratio: float,
    max_step_p50: float,
    band_half: float,
    min_region_area: float,
) -> tuple[
    list[tuple[np.ndarray, np.ndarray, float]],
    list[tuple[np.ndarray, float, float]],
]:
    """Greedily keep dominant terrain planes and reject smaller stepping neighbor planes.

    When two planes share a long flat (< 15 deg) border AND exhibit a noticeable
    vertical step along that border, the smaller plane is rejected and eligible
    faces are reassigned to the nearest kept plane so no strips or holes remain.
    """
    if len(sub_planes) < 2 or max_border_ratio <= 0:
        return sub_planes, []

    cos15 = float(np.cos(np.deg2rad(15.0)))
    flat15 = upward_areas > cos15 * total_areas
    sub_id = np.full(len(faces), -1, dtype=np.int32)
    areas = np.zeros(len(sub_planes), dtype=np.float64)
    for i, (sub_mask, _, _) in enumerate(sub_planes):
        sub_id[sub_mask & flat15] = i
        areas[i] = float(np.maximum(upward_areas[sub_mask], 0.0).sum())

    owned = np.flatnonzero(sub_id >= 0)
    if not len(owned):
        return sub_planes, []

    tri = faces[owned]
    edges = np.vstack(
        (
            np.sort(tri[:, [0, 1]], axis=1),
            np.sort(tri[:, [1, 2]], axis=1),
            np.sort(tri[:, [2, 0]], axis=1),
        )
    )
    edge_sub = np.tile(sub_id[owned], 3)
    n_verts = np.uint64(len(vertices))
    keys = edges[:, 0].astype(np.uint64) * n_verts + edges[:, 1].astype(np.uint64)
    order = np.argsort(keys, kind="mergesort")
    ks, es, ev = keys[order], edge_sub[order], edges[order]
    hit = np.flatnonzero((ks[:-1] == ks[1:]) & (es[:-1] != es[1:]))
    if not len(hit):
        return sub_planes, []

    pair_len: dict[tuple[int, int], float] = {}
    pair_steps: dict[tuple[int, int], list[float]] = {}
    mids = 0.5 * (vertices[ev[hit, 0]] + vertices[ev[hit, 1]])
    lengths = np.linalg.norm(vertices[ev[hit, 1]] - vertices[ev[hit, 0]], axis=1)
    for idx, length, mp in zip(hit.tolist(), lengths.tolist(), mids, strict=True):
        a, b = int(es[idx]), int(es[idx + 1])
        key = (a, b) if a < b else (b, a)
        na, da = sub_planes[key[0]][1], sub_planes[key[0]][2]
        nb, db = sub_planes[key[1]][1], sub_planes[key[1]][2]
        ya = -(na[0] * mp[0] + na[2] * mp[2] + da) / na[1]
        yb = -(nb[0] * mp[0] + nb[2] * mp[2] + db) / nb[1]
        pair_len[key] = pair_len.get(key, 0.0) + length
        pair_steps.setdefault(key, []).append(abs(float(ya - yb)))

    # Greedy dominant-first acceptance (sub_planes is sorted by area descending).
    accepted: list[int] = []
    rejected_info: list[tuple[np.ndarray, float, float]] = []
    for i in range(len(sub_planes)):
        conflict = False
        worst_ratio = 0.0
        for j in accepted:
            key = (j, i) if j < i else (i, j)
            plen = pair_len.get(key, 0.0)
            if plen <= 0.0:
                continue
            pair_ratio = plen / np.sqrt(max(min(areas[i], areas[j]), 1e-12))
            if pair_ratio < max_border_ratio:
                continue
            steps = np.asarray(pair_steps[key], dtype=np.float64)
            step_p50 = float(np.percentile(steps, 50))
            if step_p50 > max_step_p50:
                conflict = True
                worst_ratio = max(worst_ratio, pair_ratio)
                break
        if conflict:
            rejected_info.append((sub_planes[i][0], float(areas[i]), float(worst_ratio)))
        else:
            accepted.append(i)

    if not rejected_info:
        return sub_planes, []

    kept_models = [(sub_planes[i][1], sub_planes[i][2]) for i in accepted]
    flat_eligible = terrain_mask & (upward_areas > 0.5 * total_areas)
    reassigned = _assign_nearest_planes(
        vertices,
        faces,
        centers,
        upward_areas,
        flat_eligible,
        kept_models,
        band_half,
        min_region_area,
    )
    return reassigned, rejected_info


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
    predetected_vetoed: bool = False,
    metrics: dict[str, Any] | None = None,
    log: Callable[[str], None] | None = None,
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
    terrain_band_voxels = float(cfg["terrain_band_voxels"])
    terrain_max_levels = int(cfg["terrain_max_levels"])
    terrain_max_border_ratio = float(cfg["terrain_max_terrace_border_ratio"])
    terrain_max_step_p50 = float(cfg["terrain_max_terrace_step_voxels"]) * voxel_size
    blend_width = float(cfg["perimeter_blend_width_voxels"]) * voxel_size
    blend_max_delta = float(cfg["perimeter_blend_max_delta_voxels"]) * voxel_size

    remove_mask = np.zeros(len(faces), dtype=bool)
    box_vertices_list: list[np.ndarray] = []
    box_faces_list: list[np.ndarray] = []
    accepted_region_records: list[dict[str, Any]] = []
    next_vertex_offset = len(vertices)

    # Precompute per-face vertical bounds lazily only when a flat candidate is accepted.
    face_y_min: np.ndarray | None = None
    face_y_max: np.ndarray | None = None

    used_predetected = predetected_floors is not None and all(
        len(mask) == len(faces) for mask, _, _ in predetected_floors
    )
    summary["reused_stage1_detection"] = used_predetected
    if used_predetected and predetected_floors is not None:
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

    raw_candidates: list[tuple[int, str, np.ndarray, np.ndarray, float]] = []
    for raw_idx, (mask, normal, offset) in enumerate(raw_iter, start=1):
        summary["detected"] = True
        if normal is None or offset is None:
            sub_planes = _extract_flat_planes_from_terrain(
                vertices,
                faces,
                centers,
                upward_areas,
                total_areas,
                mask,
                voxel_size,
                min_region_area=min_region_area,
                max_slope_degrees=max_slope_deg,
                band_voxels=terrain_band_voxels,
                max_levels=terrain_max_levels,
            )
            kept_sub_planes, rejected_terraces = _filter_artificial_terraces(
                vertices,
                faces,
                centers,
                upward_areas,
                total_areas,
                mask,
                sub_planes,
                terrain_max_border_ratio,
                terrain_max_step_p50,
                terrain_band_voxels * voxel_size,
                min_region_area,
            )
            if rejected_terraces:
                rej_area = sum(a for _, a, _ in rejected_terraces)
                for rej_mask, rej_a, rej_r in rejected_terraces:
                    _record_rejection(
                        summary,
                        "artificial_terrace",
                        {
                            "candidate": raw_idx,
                            "faces": int(rej_mask.sum()),
                            "area": rej_a,
                            "border_ratio": rej_r,
                        },
                    )
                emit(
                    f"[floor_box] candidate {raw_idx} rejected {len(rejected_terraces)} "
                    f"artificial_terrace sub-levels (area={rej_area:.3f})"
                )
            claimed_terrain = np.zeros(len(faces), dtype=bool)
            for sub_idx, (sub_mask, sub_n, sub_d) in enumerate(kept_sub_planes, start=1):
                claimed_terrain |= sub_mask
                raw_candidates.append((raw_idx, f"{raw_idx}.t{sub_idx}", sub_mask, sub_n, sub_d))
            unclaimed = mask & ~claimed_terrain
            unclaimed_area = float(np.maximum(upward_areas[unclaimed], 0.0).sum())
            if not kept_sub_planes or unclaimed_area >= min_region_area:
                _record_rejection(
                    summary,
                    "terrain_non_planar",
                    {
                        "candidate": raw_idx,
                        "faces": int(unclaimed.sum()),
                        "area": unclaimed_area,
                        "extracted_levels": len(kept_sub_planes),
                    },
                )
                emit(
                    f"[floor_box] candidate {raw_idx} terrain unclaimed: "
                    f"extracted_levels={len(kept_sub_planes)} "
                    f"unclaimed_faces={int(unclaimed.sum()):,} unclaimed_area={unclaimed_area:.3f}"
                )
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
        if face_y_min is None or face_y_max is None:
            face_y_min = np.empty(len(faces), dtype=np.float64)
            face_y_max = np.empty(len(faces), dtype=np.float64)
            for start in range(0, len(faces), _FACE_BATCH_SIZE):
                stop = min(start + _FACE_BATCH_SIZE, len(faces))
                ys = vertices[faces[start:stop], 1]
                face_y_min[start:stop] = ys.min(axis=1)
                face_y_max[start:stop] = ys.max(axis=1)

        for comp_idx, comp_ids in enumerate(components, start=1):
            comp_area = float(np.maximum(upward_areas[comp_ids], 0.0).sum())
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

            comp_centers = centers[comp_ids]
            residuals = np.abs(comp_centers @ normal_vec + offset_val)
            res_p95 = float(np.percentile(residuals, 95))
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

            comp_mask_local = np.zeros(len(faces), dtype=bool)
            comp_mask_local[comp_ids] = True
            world_x_min = float(comp_tris[:, :, 0].min())
            world_x_max = float(comp_tris[:, :, 0].max())
            world_z_min = float(comp_tris[:, :, 2].min())
            world_z_max = float(comp_tris[:, :, 2].max())
            in_xz = (
                (centers[:, 0] >= world_x_min)
                & (centers[:, 0] <= world_x_max)
                & (centers[:, 2] >= world_z_min)
                & (centers[:, 2] <= world_z_max)
            )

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
            if not rects:
                _record_rejection(
                    summary,
                    "no_valid_boxes",
                    {"candidate": cand_label, "component": comp_idx, "area": comp_area},
                )
                emit(f"[floor_box] candidate {cand_label}.{comp_idx} rejected: no_valid_boxes")
                continue

            # Under-floor clearance check per box against substantial non-component
            # geometry strictly inside the box body (below removal_tol).
            cand_clearance_mask = in_xz & ~comp_mask_local
            cand_clearance_ids = np.flatnonzero(cand_clearance_mask)
            if len(cand_clearance_ids):
                clr_u, clr_v = _project_xz(
                    centers[cand_clearance_ids][:, [0, 2]], origin_xz, cos_a, sin_a
                )
                clr_signed = centers[cand_clearance_ids] @ normal_vec + offset_val
            else:
                clr_u = clr_v = clr_signed = np.empty(0, dtype=np.float64)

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

            if not accepted_rects:
                emit(
                    f"[floor_box] candidate {cand_label}.{comp_idx} rejected: "
                    "clearance_violation (all boxes)"
                )
                continue

            accepted_rects = _merge_adjacent_rectangles(accepted_rects)

            covered_cells = sum((r1 - r0) * (c1 - c0) for r0, c0, r1, c1 in accepted_rects)
            covered_area = float(covered_cells * cell_size * cell_size)
            if covered_area / max(comp_area, 1e-12) < min_coverage_ratio:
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
            bump_clear_above = min(removal_tol, max(1.5 * voxel_size, 1.5 * res_p95))
            plane_y_all = (
                -(centers[:, 0] * normal_vec[0] + centers[:, 2] * normal_vec[2] + offset_val)
                / normal_vec[1]
            )
            slab_mask = (
                in_xz
                & (face_y_min >= plane_y_all - removal_tol)
                & (face_y_max <= plane_y_all + bump_clear_above)
            )
            if use_floor_veto and non_floor_face_mask is not None:
                slab_mask &= ~non_floor_face_mask
            slab_ids = np.flatnonzero(slab_mask)
            slab_removable_ids = np.empty(0, dtype=np.int64)
            if len(slab_ids):
                slab_tris = vertices[faces[slab_ids]]
                su, sv = _project_xz(slab_tris[:, :, [0, 2]], origin_xz, cos_a, sin_a)
                s_hit = _triangles_fully_inside_mask(
                    su, sv, rect_mask, u_min, v_min, cell_size, nu, nv
                )
                slab_removable_ids = slab_ids[s_hit]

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

    if not box_faces_list:
        emit(f"[floor_box] no regions replaced (rejected={len(summary['rejected_regions'])})")
        return mesh

    kept_mask = ~remove_mask
    kept_faces = faces[kept_mask]
    kept_non_floor = non_floor_face_mask[kept_mask] if non_floor_face_mask is not None else None
    blended_vertices, blended_count, blend_rollbacks = _blend_box_perimeters(
        vertices,
        kept_faces,
        upward_areas[kept_mask],
        total_areas[kept_mask],
        kept_non_floor,
        accepted_region_records,
        blend_width,
        blend_max_delta,
    )
    summary["blended_vertices"] = blended_count
    summary["blend_rollbacks"] = blend_rollbacks

    all_vertices = np.vstack([blended_vertices, *box_vertices_list])
    all_faces = np.vstack([kept_faces, *box_faces_list])
    removed_count = int(remove_mask.sum())
    added_count = int(sum(len(bf) for bf in box_faces_list))
    summary["box_count"] = len(summary["boxes"])
    summary["removed_faces"] = removed_count
    summary["added_faces"] = added_count
    summary["net_face_delta"] = added_count - removed_count

    restored_vertices = all_vertices[:, restore] + origin
    result = trimesh.Trimesh(vertices=restored_vertices, faces=all_faces, process=False)
    result.remove_unreferenced_vertices()
    emit(
        f"[floor_box] replaced_regions={summary['accepted_regions']} "
        f"slabs={summary['slab_count']} boxes={summary['box_count']} "
        f"area={summary['replaced_area']:.3f} blended_vertices={blended_count:,} "
        f"faces={len(faces):,}->{len(result.faces):,}"
    )
    return result
