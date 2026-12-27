"""Automatic flat-floor replacement with bounded box geometry (Issue #246)."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import trimesh
from scipy.ndimage import binary_closing
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import ConvexHull

from .console import log as log_message
from .floor_detection import _fit, detect_floors
from .mesh_topology import _FACE_BATCH_SIZE, _face_adjacency_pairs

DEFAULT_FLOOR_BOX_SETTINGS: dict[str, float | int] = {
    "max_slope_degrees": 2.0,
    "min_region_area": 0.5,
    "max_residual_p95_voxels": 3.0,
    "grid_cell_voxels": 4.0,
    "closing_iterations": 2,
    "min_box_area": 0.25,
    "max_boxes_per_region": 32,
    "min_coverage_ratio": 0.15,
    "box_thickness_voxels": 2.0,
    "obstacle_clearance_min_voxels": 1.5,
    "obstacle_clearance_max_voxels": 100.0,
    "removal_tolerance_voxels": 3.5,
    "terrain_band_voxels": 3.0,
    "terrain_max_levels": 8,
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


def _largest_rectangle(grid: np.ndarray) -> tuple[int, int, int, int, int]:
    """Return (area_cells, r0, c0, r1, c1) for the largest all-True rectangle."""
    rows, cols = grid.shape
    heights = np.zeros(cols, dtype=np.int64)
    best_area = 0
    best_rect = (0, 0, 0, 0)
    for r in range(rows):
        row = grid[r]
        heights = np.where(row, heights + 1, 0)
        stack: list[tuple[int, int]] = []
        for c in range(cols + 1):
            h = int(heights[c]) if c < cols else 0
            start = c
            while stack and stack[-1][1] > h:
                sc, sh = stack.pop()
                area = sh * (c - sc)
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
) -> list[tuple[int, int, int, int]]:
    """Greedily partition a boolean grid into disjoint rectangles inside mask."""
    remaining = mask.copy()
    min_cells = max(1, int(np.ceil(min_box_area / (cell_size * cell_size))))
    rects: list[tuple[int, int, int, int]] = []
    for _ in range(max_boxes):
        area_cells, r0, c0, r1, c1 = _largest_rectangle(remaining)
        if area_cells < min_cells:
            break
        rects.append((r0, c0, r1, c1))
        remaining[r0:r1, c0:c1] = False
    return rects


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


def _extract_flat_planes_from_terrain(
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
    """Extract horizontal flat sub-levels from a multi-level or undulating terrain sheet."""
    flat_eligible = mask & (upward_areas > 0.5 * total_areas)
    remaining = flat_eligible.copy()
    claimed = np.zeros(len(mask), dtype=bool)
    band_half = band_voxels * voxel_size
    extracted: list[tuple[np.ndarray, np.ndarray, float]] = []

    for _ in range(max_levels):
        if float(upward_areas[remaining].sum()) < min_region_area:
            break
        rem_y = centers[remaining, 1]
        y_lo = float(np.floor(rem_y.min() / voxel_size) * voxel_size)
        y_hi = float(np.ceil(rem_y.max() / voxel_size) * voxel_size)
        if y_hi <= y_lo:
            bins = np.array([y_lo - voxel_size, y_lo + voxel_size])
        else:
            bins = np.arange(y_lo, y_hi + voxel_size, voxel_size)
        if len(bins) < 2:
            break
        hist, edges = np.histogram(rem_y, bins=bins, weights=upward_areas[remaining])
        if len(hist) >= 3:
            scores = np.convolve(hist, np.ones(3), mode="same")
        else:
            scores = hist
        peak_idx = int(np.argmax(scores))
        y_peak = 0.5 * (edges[peak_idx] + edges[peak_idx + 1])
        band = remaining & (np.abs(centers[:, 1] - y_peak) <= band_half)
        if float(upward_areas[band].sum()) < min_region_area:
            remaining &= ~band
            continue
        fitted = _fit(centers[band], np.sqrt(upward_areas[band]))
        remaining &= ~band
        if fitted is None:
            continue
        normal_vec, offset_val = fitted
        if normal_vec[1] < 0:
            normal_vec = -normal_vec
            offset_val = -offset_val
        slope_deg = float(np.degrees(np.arccos(np.clip(normal_vec[1], -1.0, 1.0))))
        if slope_deg > max_slope_degrees:
            continue
        inliers = (
            flat_eligible & ~claimed & (np.abs(centers @ normal_vec + offset_val) <= band_half)
        )
        if float(upward_areas[inliers].sum()) >= min_region_area:
            claimed |= inliers
            remaining &= ~inliers
            extracted.append((inliers, normal_vec, float(offset_val)))
    return extracted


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
    metrics: dict[str, Any] | None = None,
    log: Callable[[str], None] | None = None,
) -> trimesh.Trimesh:
    """Detect flat floor regions automatically and replace them with box geometry.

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
        "accepted_regions": 0,
        "rejected_regions": [],
        "rejection_reasons": {},
        "boxes": [],
        "box_count": 0,
        "replaced_area": 0.0,
        "removed_faces": 0,
        "added_faces": 0,
        "net_face_delta": 0,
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
    max_boxes = int(cfg["max_boxes_per_region"])
    min_coverage_ratio = float(cfg["min_coverage_ratio"])
    thickness = float(cfg["box_thickness_voxels"]) * voxel_size
    removal_tol = float(cfg["removal_tolerance_voxels"]) * voxel_size
    terrain_band_voxels = float(cfg["terrain_band_voxels"])
    terrain_max_levels = int(cfg["terrain_max_levels"])

    emit(f"[floor_box] detecting flat floors across {len(faces):,} faces")
    remove_mask = np.zeros(len(faces), dtype=bool)
    box_vertices_list: list[np.ndarray] = []
    box_faces_list: list[np.ndarray] = []
    next_vertex_offset = len(vertices)

    # Precompute per-face vertical bounds lazily only when a flat candidate is accepted.
    face_y_min: np.ndarray | None = None
    face_y_max: np.ndarray | None = None

    raw_candidates: list[tuple[int, str, np.ndarray, np.ndarray, float]] = []
    for raw_idx, (mask, normal, offset) in enumerate(
        detect_floors(vertices, faces, voxel_size), start=1
    ):
        summary["detected"] = True
        if normal is None or offset is None:
            sub_planes = _extract_flat_planes_from_terrain(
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
            claimed_terrain = np.zeros(len(faces), dtype=bool)
            for sub_idx, (sub_mask, sub_n, sub_d) in enumerate(sub_planes, start=1):
                claimed_terrain |= sub_mask
                raw_candidates.append((raw_idx, f"{raw_idx}.t{sub_idx}", sub_mask, sub_n, sub_d))
            unclaimed = mask & ~claimed_terrain
            unclaimed_area = float(np.maximum(upward_areas[unclaimed], 0.0).sum())
            if not sub_planes or unclaimed_area >= min_region_area:
                _record_rejection(
                    summary,
                    "terrain_non_planar",
                    {
                        "candidate": raw_idx,
                        "faces": int(unclaimed.sum()),
                        "area": unclaimed_area,
                        "extracted_levels": len(sub_planes),
                    },
                )
                emit(
                    f"[floor_box] candidate {raw_idx} terrain unclaimed: "
                    f"extracted_levels={len(sub_planes)} "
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
            rects = _extract_maximal_rectangles(supported, cell_size, min_box_area, max_boxes)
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

            # Remove original upward-facing floor faces whose centroid falls inside
            # accepted boxes and within removal_tol of the fitted plane so noisy
            # floor bumps do not poke through the flat box top surface.
            cu_idx = np.floor((tri_u.mean(axis=1) - u_min) / cell_size).astype(np.int64)
            cv_idx = np.floor((tri_v.mean(axis=1) - v_min) / cell_size).astype(np.int64)
            in_bounds = (cu_idx >= 0) & (cu_idx < nu) & (cv_idx >= 0) & (cv_idx < nv)
            cu_safe = np.clip(cu_idx, 0, nu - 1)
            cv_safe = np.clip(cv_idx, 0, nv - 1)
            cent_in_box = in_bounds & rect_mask[cu_safe, cv_safe]
            cent_dist = np.abs(comp_centers @ normal_vec + offset_val)
            face_removable = (
                cent_in_box & (cent_dist <= removal_tol) & (upward_areas[comp_ids] > 0.0)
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
                su, sv = _project_xz(centers[slab_ids][:, [0, 2]], origin_xz, cos_a, sin_a)
                su_idx = np.floor((su - u_min) / cell_size).astype(np.int64)
                sv_idx = np.floor((sv - v_min) / cell_size).astype(np.int64)
                s_in = (su_idx >= 0) & (su_idx < nu) & (sv_idx >= 0) & (sv_idx < nv)
                s_hit = s_in & rect_mask[np.clip(su_idx, 0, nu - 1), np.clip(sv_idx, 0, nv - 1)]
                slab_removable_ids = slab_ids[s_hit]

            # Generate box triangles and verify finite geometry + non-degenerate area.
            region_verts: list[np.ndarray] = []
            region_faces: list[np.ndarray] = []
            region_box_meta: list[dict[str, Any]] = []
            v_cursor = next_vertex_offset
            valid_region = True
            for r0, c0, r1, c1 in accepted_rects:
                bu0 = u_min + r0 * cell_size
                bu1 = u_min + r1 * cell_size
                bv0 = v_min + c0 * cell_size
                bv1 = v_min + c1 * cell_size
                bv, bf = _build_box_mesh(
                    bu0,
                    bu1,
                    bv0,
                    bv1,
                    origin_xz,
                    cos_a,
                    sin_a,
                    normal_vec,
                    offset_val,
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
                    valid_region = False
                    break
                region_verts.append(bv)
                region_faces.append(bf + v_cursor)
                v_cursor += len(bv)
                world_normal = normal_vec[restore]
                world_offset = float(offset_val - world_origin @ world_normal)
                box_center_local = bv.mean(axis=0)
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

            if not valid_region:
                _record_rejection(
                    summary,
                    "invalid_box_geometry",
                    {"candidate": cand_label, "component": comp_idx, "area": comp_area},
                )
                emit(
                    f"[floor_box] candidate {cand_label}.{comp_idx} rejected: invalid_box_geometry"
                )
                continue

            removed_comp_ids = comp_ids[face_removable]
            remove_mask[removed_comp_ids] = True
            if len(slab_removable_ids):
                remove_mask[slab_removable_ids] = True
            box_vertices_list.extend(region_verts)
            box_faces_list.extend(region_faces)
            next_vertex_offset = v_cursor
            summary["accepted_regions"] += 1
            summary["boxes"].extend(region_box_meta)
            summary["replaced_area"] += covered_area
            emit(
                f"[floor_box] accepted candidate {cand_label}.{comp_idx}: "
                f"boxes={len(region_box_meta)} area={covered_area:.3f} "
                f"removed_comp={len(removed_comp_ids):,} removed_slab={len(slab_removable_ids):,} "
                f"added={12 * len(region_box_meta):,} "
                f"slope={slope_deg:.2f} deg res_p95={res_p95:.4f} clear_above={bump_clear_above:.4f}"
            )

    if not box_faces_list:
        emit(f"[floor_box] no regions replaced (rejected={len(summary['rejected_regions'])})")
        return mesh

    kept_faces = faces[~remove_mask]
    all_vertices = np.vstack([vertices, *box_vertices_list])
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
        f"boxes={summary['box_count']} area={summary['replaced_area']:.3f} "
        f"faces={len(faces):,}->{len(result.faces):,}"
    )
    return result
