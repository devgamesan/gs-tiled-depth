"""Automatic flat-floor replacement with bounded box geometry (Issue #246)."""

from __future__ import annotations

import gc
from collections.abc import Callable
from typing import Any

import numpy as np
import trimesh
from scipy.ndimage import binary_closing, binary_fill_holes
from scipy.ndimage import label as nd_label

from ..console import log as log_message
from ..floor_detection import _fit, detect_floors
from ..mesh_topology import (
    _FACE_BATCH_SIZE,
    _FaceProtection,
)
from .projection import (
    _face_areas_and_normals_y_up,
    _minimum_area_yaw,
    _project_xz,
    _rasterize_barycentric_numba,
    _rasterize_overlap_numba,
    _rasterize_triangles_uv,
    _unproject_xz,
)
from .rectangles import (
    _extract_maximal_rectangles,
    _largest_rectangle,
    _merge_adjacent_rectangles,
    _triangles_fully_inside_mask,
)
from .slabs import (
    _BOX_FACES_TEMPLATE,
    _blend_box_perimeters,
    _build_box_mesh,
    _build_slab_from_component,
    _build_slab_meshes_from_mask,
    _build_smooth_terrain_slab,
    _eval_y_grid,
)
from .topology import (
    _hole_interior_probe,
    _loop_signed_area,
    _point_in_orthogonal_loop,
    _region_connected_components,
    _remove_checkerboard_pinches,
    _trace_grid_loops,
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


def _merge_settings(settings: dict[str, Any] | None) -> dict[str, float | int]:
    merged = dict(DEFAULT_FLOOR_BOX_SETTINGS)
    if settings:
        for key, value in settings.items():
            if key in merged:
                merged[key] = value
    return merged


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
        from ..semantic_inference import OBSTACLE_ID, STAIRS_ID, WALL_ID, semantic_breakdown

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
                raw_iter.append((mask, None, None, None))
            else:
                nw = np.asarray(n_world, dtype=np.float64)
                raw_iter.append((mask, nw[order], float(d_world + origin @ nw), None))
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
                raw_iter.append((mask, None, None, None))
            else:
                nw = np.asarray(n_world, dtype=np.float64)
                raw_iter.append((mask, nw[order], float(d_world + origin @ nw), None))
    else:
        emit(f"[floor_box] detecting flat floors across {len(faces):,} faces")
        raw_iter = detect_floors(vertices, faces, voxel_size, include_groups=True)

    cos25 = float(np.cos(np.deg2rad(25.0)))
    raw_candidates: list[
        tuple[int, str, np.ndarray, np.ndarray, float, list[np.ndarray] | None]
    ] = []
    smooth_terrain_comps: list[tuple[int, str, np.ndarray, float]] = []
    pos_upward_areas = np.maximum(upward_areas, 0.0) if use_floor_veto else None
    for raw_idx, (mask, normal, offset, groups) in enumerate(raw_iter, start=1):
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
                if (
                    use_floor_veto
                    and not (used_predetected and predetected_vetoed)
                    and semantic_data is not None
                    and semantic_settings is not None
                    and pos_upward_areas is not None
                ):
                    sem = semantic_breakdown(
                        np.unique(t_comp_ids),
                        pos_upward_areas,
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
                        t_mask = np.zeros(len(faces), dtype=bool)
                        t_mask[t_comp_ids] = True
                        raw_candidates.append(
                            (raw_idx, f"{raw_idx}.t{t_idx}", t_mask, fn, float(fd), [t_comp_ids])
                        )
                        continue
                smooth_terrain_comps.append((raw_idx, f"{raw_idx}.s{t_idx}", t_comp_ids, t_area))
            continue
        raw_candidates.append(
            (
                raw_idx,
                str(raw_idx),
                mask,
                np.asarray(normal, dtype=np.float64),
                float(offset),
                groups,
            )
        )

    for cand_idx, cand_label, mask, normal, offset, groups in raw_candidates:
        use_mask = mask
        if (
            use_floor_veto
            and not (used_predetected and predetected_vetoed)
            and non_floor_face_mask is not None
            and semantic_data is not None
            and semantic_settings is not None
            and pos_upward_areas is not None
        ):
            cand_groups = (
                groups
                if groups is not None
                else _region_connected_components(vertices, faces, np.flatnonzero(mask))
            )
            surviving_groups: list[np.ndarray] = []
            for g_idx, group_ids in enumerate(cand_groups, start=1):
                sem = semantic_breakdown(
                    np.unique(group_ids),
                    pos_upward_areas,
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
                    group_label = f"{cand_label}.{g_idx}" if len(cand_groups) > 1 else cand_label
                    summary["vetoed_candidates"] += 1
                    _record_rejection(
                        summary,
                        "semantic_veto",
                        {"candidate": group_label, "faces": int(len(group_ids))},
                    )
                    emit(f"[floor_box] candidate {group_label} rejected: semantic_veto")
                    continue
                surviving_groups.append(group_ids)
            if not surviving_groups:
                continue
            if len(surviving_groups) == len(cand_groups):
                surviving_mask = mask
            else:
                surviving_mask = np.zeros(len(faces), dtype=bool)
                for group_ids in surviving_groups:
                    surviving_mask[group_ids] = True
            veto_faces = surviving_mask & non_floor_face_mask
            summary["vetoed_faces"] += int(veto_faces.sum())
            use_mask = surviving_mask & ~veto_faces
            if not np.any(use_mask):
                summary["vetoed_candidates"] += 1
                _record_rejection(
                    summary,
                    "semantic_veto",
                    {"candidate": cand_label, "faces": int(surviving_mask.sum())},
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
    from ..mesh_simplification import _trim_free_heap_pages

    gc.collect()
    _trim_free_heap_pages()
    emit(
        f"[floor_box] replaced_regions={summary['accepted_regions']} "
        f"slabs={summary['slab_count']} boxes={summary['box_count']} "
        f"area={summary['replaced_area']:.3f} blended_vertices={blended_count:,} "
        f"faces={len(mesh.faces):,}->{len(result.faces):,}"
    )
    return result


__all__ = [
    "DEFAULT_FLOOR_BOX_SETTINGS",
    "_BOX_FACES_TEMPLATE",
    "_blend_box_perimeters",
    "_build_box_mesh",
    "_build_slab_from_component",
    "_build_slab_meshes_from_mask",
    "_build_smooth_terrain_slab",
    "_eval_y_grid",
    "_extract_maximal_rectangles",
    "_face_areas_and_normals_y_up",
    "_hole_interior_probe",
    "_largest_rectangle",
    "_loop_signed_area",
    "_merge_adjacent_rectangles",
    "_merge_settings",
    "_minimum_area_yaw",
    "_point_in_orthogonal_loop",
    "_project_xz",
    "_rasterize_barycentric_numba",
    "_rasterize_overlap_numba",
    "_rasterize_triangles_uv",
    "_record_rejection",
    "_region_connected_components",
    "_remove_checkerboard_pinches",
    "_trace_grid_loops",
    "_triangles_fully_inside_mask",
    "_unproject_xz",
    "replace_floor_with_boxes",
]
