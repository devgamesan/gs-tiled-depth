"""Semantic-aware, tolerance-controlled mesh decimation with patch validation."""

from __future__ import annotations

import time
from collections import Counter
from typing import Any

import numpy as np
import trimesh

from ..console import log as log_message
from ..mesh_validation import validate_mesh_topology
from .classes import (
    _EDGE_KIND_BOUNDARY,
    _EDGE_KIND_FEATURE,
    _EDGE_KIND_SEMANTIC,
    _FACE_CLASS_BATCH,
    _THIN_RAY_BATCH,
    CLASS_NAMES_DECIMATION,
    CLASS_TO_ID,
    DEFAULT_CLASS_TOLERANCES_M,
    UNKNOWN_CLASS_ID,
    _build_1d_constraints,
    _build_1d_vertex_constraints_numba,
    _detect_feature_and_class_boundary_edges,
    _detect_feature_and_class_boundary_vertices,
    _detect_thin_obstacle_vertices,
    _face_normals_and_centers,
    _seam_locked_vertices,
    _unpack_boundary_edges,
    resolve_face_classes,
)
from .kernels import (
    _MAX_EXACT_MERGED_VERTICES,
    _checks_normal_deviation,
    _count_degenerate_faces_numba,
    _evaluate_candidate,
    _is_collinear_drop,
    _min_dist_to_new_ring,
    _min_dist_to_old_ring,
    _point_triangle_distance,
    _preserves_surface_xyz,
    _replay_tolerance_numba,
)
from .patching import (
    _COLLINEAR_MAX_DIST_M,
    _FAST_SIMPLIFY_LOCK,
    _SIMPLIFY_BYTES_PER_FACE,
    _SIMPLIFY_POOL_BUDGET_BYTES,
    _SIMPLIFY_WORKER_BASE_BYTES,
    _can_use_simplify_pool,
    _decimate_single_patch,
    _default_patch_workers,
    _effective_simplify_pool_workers,
    _propose_collapses,
    _run_patch_pass,
)
from .validation import (
    _COS_COLLINEAR_ANGLE,
    _FLOAT32_QUANT_EPS,
    _QUERY_BATCH,
    _build_raycasting_scene,
    _distance_stats,
    _edge_keys_from_pairs,
    _query_closest_distances,
    _run_patch_replay_and_validate,
    _validate_patch_boundary,
    compute_bidirectional_surface_distances,
)

_BOUNDARY_POLYLINE_TOL_M = 0.001


def default_tolerance_decimation_settings() -> dict[str, Any]:
    """Return default settings for semantic-aware tolerance-based decimation."""
    return {
        "global_max_error_m": 0.030,
        "class_tolerances_m": dict(DEFAULT_CLASS_TOLERANCES_M),
        "feature_angle_degrees": 60.0,
        "max_normal_deviation_degrees": 30.0,
        "thin_obstacle_thickness_m": 0.04,
        "min_confidence": 0.5,
        "min_views": 2,
        "patch_target_faces": 150_000,
        "validation_samples_per_patch": 4096,
        "check_self_intersections": False,
        "post_plane_flattening": True,
    }


def _resolve_settings(settings: dict[str, Any] | None) -> dict[str, Any]:
    defaults = default_tolerance_decimation_settings()
    if not settings:
        return defaults
    merged = dict(defaults)
    for key, value in settings.items():
        if key == "class_tolerances_m" and isinstance(value, dict):
            cls_tol = dict(DEFAULT_CLASS_TOLERANCES_M)
            cls_tol.update({str(k): float(v) for k, v in value.items()})
            merged["class_tolerances_m"] = cls_tol
        else:
            merged[key] = value
    return merged


def _validate_meters_per_unit(meters_per_unit: float | None) -> float:
    if (
        meters_per_unit is None
        or isinstance(meters_per_unit, bool)
        or not isinstance(meters_per_unit, (int, float))
    ):
        raise ValueError("scene.meters_per_unit must be confirmed (finite positive number)")
    value = float(meters_per_unit)
    if not (np.isfinite(value) and value > 0.0):
        raise ValueError(f"scene.meters_per_unit must be a finite positive number, got {value}")
    return value


def decimate_mesh_tolerance(
    mesh: trimesh.Trimesh,
    tolerance_settings: dict[str, Any] | None = None,
    *,
    meters_per_unit: float | None = None,
    up_axis: str = "Z",
    voxel_size: float = 0.03,
    preserve_border: bool = True,
    target_face_count: int | None = None,
    semantic_data: dict[str, Any] | None = None,
    protected_face_mask: np.ndarray | None = None,
    seam_planes: dict[int, np.ndarray] | None = None,
    seam_tolerance: float = 1e-6,
    log=log_message,
    metrics: dict[str, Any] | None = None,
) -> trimesh.Trimesh:
    """Simplify a mesh using local semantic-aware geometric error tolerances."""
    started = time.perf_counter()
    scale_m = _validate_meters_per_unit(meters_per_unit)
    cfg = _resolve_settings(tolerance_settings)

    vertices = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    n_verts = len(vertices)
    n_faces = len(faces)

    if protected_face_mask is not None and len(protected_face_mask) != n_faces:
        raise ValueError("protected_face_mask length must match the mesh face count")

    global_tol_m = float(cfg["global_max_error_m"])
    global_tol_units = global_tol_m / scale_m
    class_tols_m = {
        name: min(float(cfg["class_tolerances_m"][name]), global_tol_m)
        for name in CLASS_NAMES_DECIMATION
    }
    class_tols_units = np.array(
        [class_tols_m[name] / scale_m for name in CLASS_NAMES_DECIMATION], dtype=np.float64
    )
    thin_thickness_m = float(cfg["thin_obstacle_thickness_m"])
    thin_thickness_units = thin_thickness_m / scale_m
    feature_angle = float(cfg["feature_angle_degrees"])
    max_normal_dev = float(cfg["max_normal_deviation_degrees"])
    cos_max_dev = float(np.cos(np.deg2rad(max_normal_dev)))
    patch_target_faces = int(cfg["patch_target_faces"])
    validation_samples = int(cfg["validation_samples_per_patch"])
    check_si = bool(cfg["check_self_intersections"])

    if n_faces < 4:
        if metrics is not None:
            metrics.update(
                mode="tolerance",
                meters_per_unit=scale_m,
                input_faces=n_faces,
                output_faces=n_faces,
                achieved_reduction=0.0,
                retention=1.0,
                kept_input=True,
                semantics_available=False,
                unknown_face_ratio=1.0 if n_faces else 0.0,
                conservative_error_bound_m=0.0,
                measured_surface_error_m={},
                per_class={},
                accepted_patches=0,
                rolled_back_patches=0,
                rollback_reasons={},
                skipped_reasons={"too_few_faces": 1},
                runtime_seconds=time.perf_counter() - started,
            )
        return mesh

    class_ids, class_info = resolve_face_classes(
        vertices,
        faces,
        up_axis=up_axis,
        semantic_data=semantic_data,
        min_confidence=float(cfg["min_confidence"]),
        min_views=int(cfg["min_views"]),
    )

    def _compute_vertex_tol(f_arr: np.ndarray, c_arr: np.ndarray, vcount: int) -> np.ndarray:
        vtol = np.full(vcount, global_tol_units, dtype=np.float64)
        for start in range(0, len(f_arr), _FACE_CLASS_BATCH):
            stop = min(start + _FACE_CLASS_BATCH, len(f_arr))
            tol_b = class_tols_units[c_arr[start:stop]]
            f_b = f_arr[start:stop]
            for corner in range(3):
                np.minimum.at(vtol, f_b[:, corner], tol_b)
        return vtol

    vertex_tol = _compute_vertex_tol(faces, class_ids, n_verts)

    # Build global hard-lock mask only for corrected faces and seam planes;
    # boundary, feature, semantic-boundary, and thin-obstacle checks run per patch.
    hard_protected = np.zeros(n_verts, dtype=bool)
    protected_face_count = 0
    prot_face_mask_bool: np.ndarray | None = None
    if protected_face_mask is not None and np.any(protected_face_mask):
        prot_face_mask_bool = np.asarray(protected_face_mask, dtype=bool)
        protected_face_count = int(np.count_nonzero(prot_face_mask_bool))
        hard_protected[faces[prot_face_mask_bool].ravel()] = True

    seam_verts = _seam_locked_vertices(vertices, seam_planes, seam_tolerance)
    hard_protected |= seam_verts

    global_floor = int(target_face_count) if target_face_count is not None else 0

    log(
        f"[simplification] tolerance mode: faces={n_faces:,}, scale={scale_m} m/unit, "
        f"patch_target={patch_target_faces:,}, semantics={class_info['semantics_available']}, "
        f"unknown={class_info['unknown_face_ratio']:.1%}"
    )

    pass1 = _run_patch_pass(
        vertices,
        faces,
        class_ids,
        vertex_tol,
        hard_protected,
        class_tols_units=class_tols_units,
        global_tol_units=global_tol_units,
        scale_m=scale_m,
        thin_thickness_units=thin_thickness_units,
        feature_angle=feature_angle,
        cos_max_dev=cos_max_dev,
        preserve_border=preserve_border,
        patch_target_faces=patch_target_faces,
        validation_samples=validation_samples,
        check_si=check_si,
        voxel_size=voxel_size,
        global_floor=global_floor,
        partition_shift=0,
        base_vertex_err=None,
        enable_intra_pass2=True,
        seed_offset=42,
        log=log,
        label="pass1",
    )

    del hard_protected, vertex_tol, class_ids

    final_v = pass1["vertices"]
    final_f = pass1["faces"]
    final_classes = pass1["class_ids"]
    final_class_out_counts = pass1["class_out_counts"]
    accepted_patches = pass1["accepted_patches"]
    rolled_back_patches = pass1["rolled_back_patches"]
    rollback_reasons = Counter(pass1["rollback_reasons"])
    skipped_reasons = Counter(pass1["skipped_reasons"])
    collapse_totals = Counter(pass1["collapse_stats"])
    overall_bound_units = pass1["overall_bound_units"]
    class_bound_units = pass1["class_bound_units"].copy()
    all_d_ab = list(pass1["d_ab"])
    all_c_ab = list(pass1["c_ab"])
    all_d_ba = list(pass1["d_ba"])
    all_c_ba = list(pass1["c_ba"])

    pass2_summary: dict[str, Any] | None = None
    if (
        pass1["patch_count"] > 1
        and pass1["accepted_patches"] > 0
        and len(final_f) > max(4, global_floor)
    ):
        p2_verts = final_v
        p2_faces = final_f
        p2_classes = final_classes
        p2_base_err = pass1["vertex_err_units"]
        p2_base_vtol = _compute_vertex_tol(p2_faces, p2_classes, len(p2_verts))
        # _decimate_single_patch already initializes fwd/bwd/base bounds from p2_base_err,
        # so apply only a 5% safety margin here to avoid double-subtracting base error.
        p2_vtol = p2_base_vtol * 0.95
        p2_hard = _seam_locked_vertices(p2_verts, seam_planes, seam_tolerance)
        p2_hard |= pass1["merged_thin_verts"]
        if prot_face_mask_bool is not None:
            p2_prot_faces = prot_face_mask_bool[pass1["surv_global_fids"]]
            if np.any(p2_prot_faces):
                p2_hard[p2_faces[p2_prot_faces].ravel()] = True

        pass2 = _run_patch_pass(
            p2_verts,
            p2_faces,
            p2_classes,
            p2_vtol,
            p2_hard,
            class_tols_units=class_tols_units,
            global_tol_units=global_tol_units,
            scale_m=scale_m,
            thin_thickness_units=0.0,
            feature_angle=feature_angle,
            cos_max_dev=cos_max_dev,
            preserve_border=preserve_border,
            patch_target_faces=patch_target_faces,
            validation_samples=validation_samples,
            check_si=check_si,
            voxel_size=voxel_size,
            global_floor=global_floor,
            partition_shift=1,
            base_vertex_err=p2_base_err,
            enable_intra_pass2=False,
            seed_offset=10_000,
            log=log,
            label="pass2_shifted",
        )
        del p2_vtol, p2_base_vtol, p2_hard

        for k, v in pass2["collapse_stats"].items():
            collapse_totals[k] += v
        pass2_summary = {
            "patch_count": pass2["patch_count"],
            "accepted_patches": pass2["accepted_patches"],
            "rolled_back_patches": pass2["rolled_back_patches"],
            "rollback_reasons": dict(pass2["rollback_reasons"]),
            "skipped_reasons": dict(pass2["skipped_reasons"]),
            "input_faces": int(len(p2_faces)),
            "output_faces": int(len(pass2["faces"])),
        }
        if pass2["accepted_patches"] > 0 and len(pass2["faces"]) < len(final_f):
            final_v = pass2["vertices"]
            final_f = pass2["faces"]
            final_classes = pass2["class_ids"]
            final_class_out_counts = pass2["class_out_counts"]
            accepted_patches += pass2["accepted_patches"]
            rolled_back_patches += pass2["rolled_back_patches"]
            rollback_reasons.update(pass2["rollback_reasons"])
            skipped_reasons.update(pass2["skipped_reasons"])
            overall_bound_units = max(overall_bound_units, pass2["overall_bound_units"])
            np.maximum(class_bound_units, pass2["class_bound_units"], out=class_bound_units)
            all_d_ab.extend(pass2["d_ab"])
            all_c_ab.extend(pass2["c_ab"])
            all_d_ba.extend(pass2["d_ba"])
            all_c_ba.extend(pass2["c_ba"])

    del prot_face_mask_bool
    if accepted_patches == 0:
        result_mesh = mesh
    else:
        result_mesh = trimesh.Trimesh(vertices=final_v, faces=final_f, process=False)

    out_faces = len(result_mesh.faces)
    achieved_reduction = 1.0 - (float(out_faces) / n_faces) if n_faces else 0.0

    d_ab_all = np.concatenate(all_d_ab) if all_d_ab else np.empty(0, dtype=np.float64)
    c_ab_all = np.concatenate(all_c_ab) if all_c_ab else np.empty(0, dtype=np.int8)
    d_ba_all = np.concatenate(all_d_ba) if all_d_ba else np.empty(0, dtype=np.float64)
    c_ba_all = np.concatenate(all_c_ba) if all_c_ba else np.empty(0, dtype=np.int8)
    sym_all = np.concatenate((d_ab_all, d_ba_all)) if len(d_ab_all) or len(d_ba_all) else d_ab_all

    measured_surface_error_m = {
        "before_to_after": _distance_stats(d_ab_all, scale_m),
        "after_to_before": _distance_stats(d_ba_all, scale_m),
        "symmetric": _distance_stats(sym_all, scale_m),
        "sample_count_per_direction": int(len(d_ab_all)),
    }

    per_class: dict[str, dict[str, Any]] = {}
    for cid, name in enumerate(CLASS_NAMES_DECIMATION):
        in_c = int(class_info["class_face_counts"][name])
        out_c = int(final_class_out_counts[cid])
        ab_c = d_ab_all[c_ab_all == cid]
        ba_c = d_ba_all[c_ba_all == cid]
        sym_c = np.concatenate((ab_c, ba_c)) if len(ab_c) or len(ba_c) else ab_c
        per_class[name] = {
            "tolerance_m": float(class_tols_m[name]),
            "input_faces": in_c,
            "output_faces": out_c,
            "reduction": 1.0 - (float(out_c) / in_c) if in_c else 0.0,
            "conservative_error_bound_m": float(class_bound_units[cid] * scale_m),
            "measured_before_to_after_m": _distance_stats(ab_c, scale_m),
            "measured_after_to_before_m": _distance_stats(ba_c, scale_m),
            "measured_symmetric_m": _distance_stats(sym_c, scale_m),
        }

    runtime_seconds = time.perf_counter() - started
    log(
        f"[simplification] tolerance completed: faces {n_faces:,} -> {out_faces:,} "
        f"({achieved_reduction:.1%} reduction), "
        f"patches accepted={accepted_patches} rolled_back={rolled_back_patches}, "
        f"bound={overall_bound_units * scale_m * 1000:.2f} mm, "
        f"sym_p95={measured_surface_error_m['symmetric']['p95'] * 1000:.2f} mm, "
        f"sym_max={measured_surface_error_m['symmetric']['max'] * 1000:.2f} mm "
        f"({runtime_seconds:.2f}s)"
    )

    if metrics is not None:
        metrics.update(
            mode="tolerance",
            meters_per_unit=scale_m,
            global_max_error_m=global_tol_m,
            class_tolerances_m=class_tols_m,
            input_faces=int(n_faces),
            output_faces=int(out_faces),
            achieved_reduction=float(achieved_reduction),
            retention=float(out_faces) / n_faces if n_faces else 1.0,
            kept_input=(accepted_patches == 0),
            semantics_available=bool(class_info["semantics_available"]),
            unknown_face_ratio=float(class_info["unknown_face_ratio"]),
            uncertain_face_count=int(class_info["uncertain_face_count"]),
            ceiling_classification={
                "candidates": class_info["ceiling_candidates"],
                "accepted": class_info["ceiling_accepted"],
                "rejected_as_wall": class_info["ceiling_rejected_as_wall"],
            },
            ramp_faces=int(class_info["ramp_faces"]),
            protection_counts={
                "boundary_vertices": int(np.count_nonzero(pass1["boundary_verts"])),
                "feature_vertices": int(np.count_nonzero(pass1["feature_verts"])),
                "semantic_boundary_vertices": int(
                    np.count_nonzero(pass1["semantic_boundary_verts"])
                ),
                "thin_obstacle_faces": int(pass1["thin_face_count"]),
                "thin_obstacle_vertices": int(np.count_nonzero(pass1["thin_verts"])),
                "protected_corrected_faces": int(protected_face_count),
                "seam_vertices": int(np.count_nonzero(seam_verts)),
                "total_protected_vertices": int(np.count_nonzero(pass1["all_protected_verts"])),
            },
            conservative_error_bound_m=float(overall_bound_units * scale_m),
            measured_surface_error_m=measured_surface_error_m,
            per_class=per_class,
            patch_count=int(pass1["patch_count"]),
            accepted_patches=int(accepted_patches),
            intra_pass2_patches=int(pass1["intra_pass2_patches"]),
            rolled_back_patches=int(rolled_back_patches),
            rollback_reasons=dict(rollback_reasons),
            skipped_reasons=dict(skipped_reasons),
            collapse_stats=dict(collapse_totals),
            pass1_output_faces=int(len(pass1["faces"])),
            pass2_shifted=pass2_summary,
            runtime_seconds=float(runtime_seconds),
        )
    return result_mesh


__all__ = [
    "CLASS_NAMES_DECIMATION",
    "CLASS_TO_ID",
    "DEFAULT_CLASS_TOLERANCES_M",
    "UNKNOWN_CLASS_ID",
    "_BOUNDARY_POLYLINE_TOL_M",
    "_COLLINEAR_MAX_DIST_M",
    "_COS_COLLINEAR_ANGLE",
    "_EDGE_KIND_BOUNDARY",
    "_EDGE_KIND_FEATURE",
    "_EDGE_KIND_SEMANTIC",
    "_FACE_CLASS_BATCH",
    "_FAST_SIMPLIFY_LOCK",
    "_FLOAT32_QUANT_EPS",
    "_MAX_EXACT_MERGED_VERTICES",
    "_QUERY_BATCH",
    "_SIMPLIFY_BYTES_PER_FACE",
    "_SIMPLIFY_POOL_BUDGET_BYTES",
    "_SIMPLIFY_WORKER_BASE_BYTES",
    "_THIN_RAY_BATCH",
    "_build_1d_constraints",
    "_build_1d_vertex_constraints_numba",
    "_build_raycasting_scene",
    "_can_use_simplify_pool",
    "_checks_normal_deviation",
    "_count_degenerate_faces_numba",
    "_decimate_single_patch",
    "_default_patch_workers",
    "_detect_feature_and_class_boundary_edges",
    "_detect_feature_and_class_boundary_vertices",
    "_detect_thin_obstacle_vertices",
    "_distance_stats",
    "_edge_keys_from_pairs",
    "_effective_simplify_pool_workers",
    "_evaluate_candidate",
    "_face_normals_and_centers",
    "_is_collinear_drop",
    "_min_dist_to_new_ring",
    "_min_dist_to_old_ring",
    "_point_triangle_distance",
    "_preserves_surface_xyz",
    "_propose_collapses",
    "_query_closest_distances",
    "_replay_tolerance_numba",
    "_resolve_settings",
    "_run_patch_pass",
    "_run_patch_replay_and_validate",
    "_seam_locked_vertices",
    "_unpack_boundary_edges",
    "_validate_meters_per_unit",
    "_validate_patch_boundary",
    "compute_bidirectional_surface_distances",
    "decimate_mesh_tolerance",
    "default_tolerance_decimation_settings",
    "resolve_face_classes",
    "validate_mesh_topology",
]
