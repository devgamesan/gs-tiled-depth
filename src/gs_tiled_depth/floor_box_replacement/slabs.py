"""Slab and box mesh construction and perimeter blending for floor box replacement."""

from __future__ import annotations

from typing import Any

import mapbox_earcut
import numpy as np
from scipy.ndimage import (
    binary_closing,
    binary_fill_holes,
    distance_transform_edt,
    gaussian_filter,
)
from scipy.ndimage import label as nd_label

from ..mesh_topology import _FACE_BATCH_SIZE, edge_topology_counts
from .projection import _minimum_area_yaw, _project_xz, _rasterize_triangles_uv, _unproject_xz
from .rectangles import _triangles_fully_inside_mask
from .topology import (
    _hole_interior_probe,
    _loop_signed_area,
    _point_in_orthogonal_loop,
    _remove_checkerboard_pinches,
    _trace_grid_loops,
)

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
