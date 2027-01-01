"""Patch partitioning, subprocess-pool collapse proposals, and patch-pass orchestration."""

from __future__ import annotations

import gc
import os
import threading
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from typing import Any

import numpy as np
import trimesh

from .._partition import _assign_partitions, _shared_vertices
from .._simplification import topology_with_boundary
from .._simplify_worker import SimplifyWorkerPool
from ..console import log as log_message
from ..mesh_validation import validate_mesh_topology
from .classes import (
    CLASS_NAMES_DECIMATION,
    _detect_feature_and_class_boundary_edges,
    _detect_thin_obstacle_vertices,
    _face_normals_and_centers,
    _unpack_boundary_edges,
)
from .kernels import _count_degenerate_faces_numba
from .validation import (
    _build_raycasting_scene,
    _query_closest_distances,
    _run_patch_replay_and_validate,
)

_COLLINEAR_MAX_DIST_M = 0.0005
_FAST_SIMPLIFY_LOCK = threading.Lock()
_SIMPLIFY_POOL_BUDGET_BYTES = 768 * 1024 * 1024
_SIMPLIFY_WORKER_BASE_BYTES = 48 * 1024 * 1024
_SIMPLIFY_BYTES_PER_FACE = 450


def _default_patch_workers() -> int:
    """Return bounded worker count for concurrent patch decimation."""
    return min(6, max(1, os.cpu_count() or 1))


def _can_use_simplify_pool() -> bool:
    """Return True when fast_simplification.simplify is unpatched and safe to call in workers."""
    import fast_simplification
    from fast_simplification.simplify import simplify as original_simplify

    return getattr(fast_simplification, "simplify", None) is original_simplify


def _effective_simplify_pool_workers(
    max_patch_faces: int,
    requested_workers: int,
    budget_bytes: int = _SIMPLIFY_POOL_BUDGET_BYTES,
) -> int:
    """Bound subprocess worker count by estimated per-worker RSS; 0 falls back to lock."""
    if requested_workers < 2:
        return 0
    per_worker_bytes = _SIMPLIFY_WORKER_BASE_BYTES + max(0, int(max_patch_faces)) * (
        _SIMPLIFY_BYTES_PER_FACE
    )
    allowed = max(0, int(budget_bytes) // per_worker_bytes)
    capped = min(int(requested_workers), allowed)
    return capped if capped >= 2 else 0


def _propose_collapses(
    local_v: np.ndarray,
    local_f: np.ndarray,
    scale_m: float,
    target_count: int,
    preserve_border: bool,
    simplify_executor: SimplifyWorkerPool | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Prepare contiguous arrays and compute fast_simplification collapse proposals."""
    scaled_pts = np.ascontiguousarray(local_v * scale_m, dtype=np.float64)
    tris_i32 = np.ascontiguousarray(local_f, dtype=np.int32)
    if simplify_executor is not None:
        return simplify_executor.simplify(
            scaled_pts,
            tris_i32,
            target_count,
            preserve_border,
            7.0,
        )

    import fast_simplification

    # fast_simplification stores mesh buffers in global C++ namespace Simplify vectors.
    with _FAST_SIMPLIFY_LOCK:
        return fast_simplification.simplify(
            scaled_pts,
            tris_i32,
            target_count=target_count,
            preserve_border=preserve_border,
            return_collapses=True,
            agg=7,
        )


def _decimate_single_patch(
    vertices: np.ndarray,
    faces: np.ndarray,
    class_ids: np.ndarray,
    vertex_tol: np.ndarray,
    hard_locked_in: np.ndarray,
    local_shared: np.ndarray,
    preserve_border: bool,
    feature_angle: float,
    class_tols_units: np.ndarray,
    global_tol_units: float,
    scale_m: float,
    cos_max_dev: float,
    voxel_size: float,
    validation_samples: int,
    check_self_intersections: bool,
    min_face_count: int,
    seed: int,
    local_base_err: np.ndarray | None = None,
    enable_intra_pass2: bool = True,
    *,
    precomputed_origin: np.ndarray | None = None,
    precomputed_local_v: np.ndarray | None = None,
    precomputed_normals: np.ndarray | None = None,
    precomputed_feat_u: np.ndarray | None = None,
    precomputed_feat_v: np.ndarray | None = None,
    precomputed_sem_u: np.ndarray | None = None,
    precomputed_sem_v: np.ndarray | None = None,
    precomputed_before_boundary: np.ndarray | None = None,
    precomputed_before_keys: np.ndarray | None = None,
    precomputed_before_nm: int | None = None,
    precomputed_before_dup: int | None = None,
    precomputed_scene_orig=None,
    simplify_executor: SimplifyWorkerPool | None = None,
) -> dict[str, Any]:
    """Run error-limited QEM replay (plus optional intra-patch Pass 2) and validation on one patch."""
    n_faces = len(faces)
    n_verts = len(vertices)
    base_err = (
        np.zeros(n_verts, dtype=np.float64)
        if local_base_err is None
        else np.ascontiguousarray(local_base_err, dtype=np.float64)
    )
    result: dict[str, Any] = {
        "accepted": False,
        "reason": None,
        "vertices": vertices,
        "faces": faces,
        "surv_orig_ids": np.arange(n_faces, dtype=np.int32),
        "comp_order": np.arange(n_verts, dtype=np.int32),
        "vertex_err_units": base_err,
        "conservative_bound_units": 0.0,
        "class_bounds_units": {},
        "d_ab": np.empty(0, dtype=np.float64),
        "c_ab": np.empty(0, dtype=np.int8),
        "d_ba": np.empty(0, dtype=np.float64),
        "c_ba": np.empty(0, dtype=np.int8),
        "intra_pass2_accepted": False,
        "collapse_stats": {
            "accepted": 0,
            "accepted_collinear_1d": 0,
            "accepted_one_sided": 0,
            "rejected_protected": 0,
            "rejected_topology": 0,
            "rejected_error": 0,
        },
    }
    if n_faces < 4 or np.all(hard_locked_in):
        result["reason"] = "fully_protected"
        return result

    if precomputed_origin is None or precomputed_local_v is None:
        origin = np.mean(vertices, axis=0)
        # Work in meter-scaled local coordinates inside each patch for exact unit invariance
        # across mm/cm/m/km input coordinate frames (including RaycastingScene float32 queries).
        local_v = np.ascontiguousarray((vertices - origin) * scale_m, dtype=np.float64)
    else:
        origin = precomputed_origin
        local_v = precomputed_local_v
    local_f = np.ascontiguousarray(faces, dtype=np.int32)
    patch_vtol = vertex_tol * scale_m
    patch_class_tols = class_tols_units * scale_m
    patch_global_tol = global_tol_units * scale_m
    patch_voxel_size = voxel_size * scale_m
    patch_base_err = base_err * scale_m
    if (
        precomputed_before_boundary is None
        or precomputed_before_keys is None
        or precomputed_before_nm is None
        or precomputed_before_dup is None
    ):
        before_boundary, before_keys, before_nm, before_dup = topology_with_boundary(
            local_f, n_verts
        )
    else:
        before_boundary = precomputed_before_boundary
        before_keys = precomputed_before_keys
        before_nm = precomputed_before_nm
        before_dup = precomputed_before_dup
    before_bu, before_bv = _unpack_boundary_edges(before_boundary, before_keys)
    if check_self_intersections:
        topo_opts = {
            "check_self_intersections": True,
            "check_t_junctions": False,
            "max_reported_locations": 8,
        }
        before_mesh = trimesh.Trimesh(vertices=local_v, faces=local_f, process=False)
        before_topo_counts = validate_mesh_topology(
            before_mesh, voxel_size=patch_voxel_size, settings=topo_opts
        )["counts"]
    else:
        before_topo_counts = {
            "non_manifold_edges": int(before_nm),
            "duplicate_faces": int(before_dup),
            "degenerate_faces": int(_count_degenerate_faces_numba(local_v, local_f)),
        }
    if precomputed_scene_orig is None:
        scene_orig = _build_raycasting_scene(local_v.astype(np.float32), local_f)
    else:
        scene_orig = precomputed_scene_orig
    collinear_max_dist_m = _COLLINEAR_MAX_DIST_M
    has_base_err = local_base_err is not None

    pass1 = _run_patch_replay_and_validate(
        local_v=local_v,
        local_f=local_f,
        orig_v=local_v,
        orig_f=local_f,
        orig_class_ids=class_ids,
        cur_class_ids=class_ids,
        vertex_tol=patch_vtol,
        hard_locked_in=hard_locked_in,
        local_shared=local_shared,
        orig_shared_mask=local_shared,
        feature_angle=feature_angle,
        preserve_border=preserve_border,
        class_tols_units=patch_class_tols,
        global_tol_units=patch_global_tol,
        scale_m=1.0,
        cos_max_dev=cos_max_dev,
        collinear_max_dist_units=collinear_max_dist_m,
        voxel_size=patch_voxel_size,
        validation_samples=validation_samples,
        check_self_intersections=check_self_intersections,
        min_face_count=min_face_count,
        seed=seed,
        scene_orig=scene_orig,
        before_boundary=before_boundary,
        before_bound_u=before_bu,
        before_bound_v=before_bv,
        before_keys_len=len(before_keys),
        before_nm=before_nm,
        before_topo_counts=before_topo_counts,
        init_fwd_bound=patch_base_err,
        init_bwd_bound=patch_base_err,
        init_base_err=patch_base_err,
        has_base_err=has_base_err,
        cur_normals=precomputed_normals,
        feat_u=precomputed_feat_u,
        feat_v=precomputed_feat_v,
        sem_u=precomputed_sem_u,
        sem_v=precomputed_sem_v,
        cur_bound_u=before_bu,
        cur_bound_v=before_bv,
        simplify_executor=simplify_executor,
    )
    stats = dict(pass1["collapse_stats"])
    if not pass1["accepted"]:
        result["reason"] = pass1["reason"]
        result["collapse_stats"] = stats
        return result

    chosen = pass1
    intra_pass2_accepted = False

    # Intra-patch Pass 2: reset vertex error bounds to exact measured distances to M0
    # when Pass 1 still has substantial headroom.
    if (
        enable_intra_pass2
        and not has_base_err
        and len(pass1["faces"]) > max(4, min_face_count)
        and len(pass1["faces"]) > 0.15 * n_faces
        and pass1["sym_p95"] < 0.65 * patch_global_tol
    ):
        cand1_v = pass1["vertices"]
        cand1_f = pass1["faces"]
        cand1_comp = pass1["comp_order"]
        cand1_surv = pass1["surv_orig_ids"]
        cand1_classes = pass1["cand_classes"]
        v_err_1 = _query_closest_distances(scene_orig, cand1_v)

        cand1_vtol = np.full(len(cand1_v), patch_global_tol, dtype=np.float64)
        cls_tol_f = patch_class_tols[cand1_classes]
        for corner in range(3):
            np.minimum.at(cand1_vtol, cand1_f[:, corner], cls_tol_f)
        np.minimum(cand1_vtol, patch_vtol[cand1_comp], out=cand1_vtol)

        pass2 = _run_patch_replay_and_validate(
            local_v=cand1_v,
            local_f=cand1_f,
            orig_v=local_v,
            orig_f=local_f,
            orig_class_ids=class_ids,
            cur_class_ids=cand1_classes,
            vertex_tol=cand1_vtol,
            hard_locked_in=hard_locked_in[cand1_comp],
            local_shared=local_shared[cand1_comp],
            orig_shared_mask=local_shared,
            feature_angle=feature_angle,
            preserve_border=preserve_border,
            class_tols_units=patch_class_tols,
            global_tol_units=patch_global_tol,
            scale_m=1.0,
            cos_max_dev=cos_max_dev,
            collinear_max_dist_units=collinear_max_dist_m,
            voxel_size=patch_voxel_size,
            validation_samples=validation_samples,
            check_self_intersections=check_self_intersections,
            min_face_count=min_face_count,
            seed=seed + 1009,
            scene_orig=scene_orig,
            before_boundary=before_boundary,
            before_bound_u=before_bu,
            before_bound_v=before_bv,
            before_keys_len=len(before_keys),
            before_nm=before_nm,
            before_topo_counts=before_topo_counts,
            init_fwd_bound=v_err_1,
            init_bwd_bound=v_err_1,
            init_base_err=v_err_1,
            has_base_err=False,
            orig_map_v=cand1_comp,
            orig_map_f=cand1_surv,
            simplify_executor=simplify_executor,
        )
        for k, v in pass2["collapse_stats"].items():
            stats[k] = stats.get(k, 0) + v
        if pass2["accepted"] and len(pass2["faces"]) < len(cand1_f):
            chosen = pass2
            intra_pass2_accepted = True

    final_v_err_m = _query_closest_distances(scene_orig, chosen["vertices"])
    if len(chosen["faces"]):
        chosen_face_centers = chosen["vertices"][chosen["faces"]].mean(axis=1)
        face_err_m = _query_closest_distances(scene_orig, chosen_face_centers)
        for corner in range(3):
            np.maximum.at(final_v_err_m, chosen["faces"][:, corner], face_err_m)
    if has_base_err:
        final_v_err_m = final_v_err_m + chosen["cand_max_init_err"]

    inv_scale = 1.0 / scale_m
    result.update(
        accepted=True,
        reason=None,
        vertices=chosen["vertices"] * inv_scale + origin,
        faces=chosen["faces"],
        surv_orig_ids=chosen["surv_orig_ids"],
        comp_order=chosen["comp_order"],
        vertex_err_units=final_v_err_m * inv_scale,
        conservative_bound_units=chosen["conservative_bound_units"] * inv_scale,
        class_bounds_units={
            cid: val * inv_scale for cid, val in chosen["class_bounds_units"].items()
        },
        d_ab=chosen["d_ab"] * inv_scale,
        c_ab=chosen["c_ab"],
        d_ba=chosen["d_ba"] * inv_scale,
        c_ba=chosen["c_ba"],
        intra_pass2_accepted=intra_pass2_accepted,
        collapse_stats=stats,
    )
    return result


def _run_patch_pass(
    vertices: np.ndarray,
    faces: np.ndarray,
    class_ids: np.ndarray,
    vertex_tol: np.ndarray,
    hard_protected_base: np.ndarray,
    *,
    class_tols_units: np.ndarray,
    global_tol_units: float,
    scale_m: float,
    thin_thickness_units: float,
    feature_angle: float,
    cos_max_dev: float,
    preserve_border: bool,
    patch_target_faces: int,
    validation_samples: int,
    check_si: bool,
    voxel_size: float,
    global_floor: int,
    partition_shift: int,
    base_vertex_err: np.ndarray | None,
    enable_intra_pass2: bool,
    seed_offset: int,
    log=log_message,
    label: str = "pass1",
    max_workers: int | None = None,
    simplify_executor: SimplifyWorkerPool | None = None,
) -> dict[str, Any]:
    """Run one multi-patch tolerance decimation pass with direct O(V) shared-vertex merge."""
    from ..mesh_simplification import _trim_free_heap_pages

    n_verts = len(vertices)
    n_faces = len(faces)
    boundary_verts = np.zeros(n_verts, dtype=bool)
    feature_verts = np.zeros(n_verts, dtype=bool)
    semantic_boundary_verts = np.zeros(n_verts, dtype=bool)
    thin_verts = np.zeros(n_verts, dtype=bool)
    all_protected_verts = hard_protected_base.copy()
    thin_face_count = 0

    if n_faces <= patch_target_faces:
        part_id = np.zeros(n_faces, dtype=np.uint8)
        shared_mask = np.zeros(n_verts, dtype=bool)
    else:
        desired = max(2, int(np.ceil(n_faces / patch_target_faces)))
        n_parts = 1
        while n_parts < desired and n_parts < 256:
            n_parts *= 2
        if n_parts > 255:
            n_parts = 254
        part_id = _assign_partitions(vertices, faces, min(n_parts, 250), shift=partition_shift)
        shared_mask = _shared_vertices(faces, part_id, n_verts)

    counts = np.bincount(part_id, minlength=int(part_id.max()) + 1)
    unique_parts = np.flatnonzero(counts > 0)
    part_bounds = np.r_[0, np.cumsum(counts)]
    part_order = np.argsort(part_id, kind="stable")
    del part_id
    gc.collect()
    _trim_free_heap_pages()

    use_direct_merge = len(unique_parts) > 1
    track_thin = thin_thickness_units > 0.0
    shared_thin: np.ndarray | None = None
    if use_direct_merge:
        shared_global_ids = np.flatnonzero(shared_mask)
        n_shared = len(shared_global_ids)
        shared_remap = np.full(n_verts, -1, dtype=np.int64)
        shared_remap[shared_global_ids] = np.arange(n_shared, dtype=np.int64)
        part_vertices_list: list[np.ndarray | None] = [vertices[shared_global_ids]]
        part_verr_list: list[np.ndarray | None] = [
            np.zeros(n_shared, dtype=np.float64)
            if base_vertex_err is None
            else base_vertex_err[shared_global_ids].copy()
        ]
        if track_thin:
            shared_thin = np.zeros(n_shared, dtype=bool)
            part_thin_list: list[np.ndarray | None] = [shared_thin]
        else:
            part_thin_list = []
        global_vertex_offset = n_shared
        del shared_global_ids
    else:
        shared_remap = np.empty(0, dtype=np.int64)
        part_vertices_list = []
        part_verr_list = []
        part_thin_list = []
        global_vertex_offset = 0

    part_faces_list: list[np.ndarray | None] = []
    part_classes_list: list[np.ndarray | None] = []
    part_surv_global_fids_list: list[np.ndarray | None] = []
    accepted_patches = 0
    intra_pass2_patches = 0
    rolled_back_patches = 0
    rollback_reasons: Counter[str] = Counter()
    skipped_reasons: Counter[str] = Counter()
    collapse_totals: Counter[str] = Counter()
    overall_bound_units = 0.0
    class_bound_units = np.zeros(len(CLASS_NAMES_DECIMATION), dtype=np.float64)
    all_d_ab: list[np.ndarray] = []
    all_c_ab: list[np.ndarray] = []
    all_d_ba: list[np.ndarray] = []
    all_c_ba: list[np.ndarray] = []
    class_out_counts = np.zeros(len(CLASS_NAMES_DECIMATION), dtype=np.int64)
    zero_origin = np.zeros(3, dtype=np.float64)
    thin_thickness_m = thin_thickness_units * scale_m

    def _process_patch(
        pid: int,
        _part_order: np.ndarray = part_order,
        _shared_mask: np.ndarray = shared_mask,
    ) -> dict[str, Any] | None:
        f_idx = _part_order[part_bounds[pid] : part_bounds[pid + 1]]
        if not len(f_idx):
            return None
        p_faces_global = faces[f_idx]
        p_classes = class_ids[f_idx]
        orig_v_ids, inverse = np.unique(p_faces_global.ravel(), return_inverse=True)
        local_f = inverse.reshape(-1, 3)
        local_f_i32 = np.ascontiguousarray(local_f, dtype=np.int32)
        local_v = vertices[orig_v_ids]
        local_vtol = vertex_tol[orig_v_ids]
        local_shared = _shared_mask[orig_v_ids]
        local_hard = hard_protected_base[orig_v_ids] | local_shared
        local_base_err = None if base_vertex_err is None else base_vertex_err[orig_v_ids]

        p_normals, _, p_centers = _face_normals_and_centers(local_v, local_f)
        p_bound, p_keys, p_nm, p_dup = topology_with_boundary(local_f_i32, len(local_v))
        p_real_bound = (
            (p_bound & ~local_shared if use_direct_merge else p_bound) if preserve_border else None
        )

        feat_u, feat_v, sem_u, sem_v, p_feat, p_sem_bound = (
            _detect_feature_and_class_boundary_edges(
                local_f_i32, p_normals, p_classes, len(local_v), feature_angle
            )
        )

        need_thin = track_thin and len(local_f_i32) >= 2
        need_decimate = len(local_f_i32) >= 4 and not np.all(local_hard)
        origin = None
        local_v_m = None
        scene_orig = None
        if need_thin or need_decimate:
            origin = np.mean(local_v, axis=0)
            local_v_m = np.ascontiguousarray((local_v - origin) * scale_m, dtype=np.float64)
            scene_orig = _build_raycasting_scene(local_v_m.astype(np.float32), local_f_i32)

        p_thin_v: np.ndarray | None = None
        p_thin_f = 0
        if need_thin and origin is not None and local_v_m is not None and scene_orig is not None:
            p_centers_m = (p_centers - origin) * scale_m
            p_thin_v, p_thin_f = _detect_thin_obstacle_vertices(
                local_v_m,
                local_f_i32,
                p_normals,
                p_centers_m,
                thin_thickness_m,
                scene=scene_orig,
                origin=zero_origin,
            )
            if p_thin_f:
                local_hard |= p_thin_v
            del p_centers_m
        del p_centers

        patch_floor = (
            max(4, int(round(global_floor * len(f_idx) / n_faces))) if global_floor > 0 else 4
        )

        outcome = _decimate_single_patch(
            local_v,
            local_f_i32,
            p_classes,
            local_vtol,
            local_hard,
            local_shared,
            preserve_border,
            feature_angle,
            class_tols_units,
            global_tol_units,
            scale_m,
            cos_max_dev,
            voxel_size,
            validation_samples,
            check_si,
            patch_floor,
            seed=seed_offset + int(pid) * 17,
            local_base_err=local_base_err,
            enable_intra_pass2=enable_intra_pass2,
            precomputed_origin=origin,
            precomputed_local_v=local_v_m,
            precomputed_normals=p_normals,
            precomputed_feat_u=feat_u,
            precomputed_feat_v=feat_v,
            precomputed_sem_u=sem_u,
            precomputed_sem_v=sem_v,
            precomputed_before_boundary=p_bound,
            precomputed_before_keys=p_keys,
            precomputed_before_nm=p_nm,
            precomputed_before_dup=int(p_dup),
            precomputed_scene_orig=scene_orig,
            simplify_executor=active_simplify_executor,
        )
        del scene_orig, local_v_m, p_normals, feat_u, feat_v, sem_u, sem_v, p_bound, p_keys

        if outcome["accepted"]:
            return {
                "accepted": True,
                "outcome": outcome,
                "orig_v_ids": orig_v_ids,
                "f_idx": f_idx,
                "p_classes": p_classes,
                "p_real_bound": p_real_bound,
                "p_feat": p_feat,
                "p_sem_bound": p_sem_bound,
                "p_thin_v": p_thin_v,
                "p_thin_f": p_thin_f,
                "local_hard": local_hard,
            }
        return {
            "accepted": False,
            "reason": outcome["reason"],
            "collapse_stats": outcome["collapse_stats"],
            "out_v": local_v,
            "out_f": local_f.astype(np.int64),
            "out_verr": (
                np.zeros(len(local_v), dtype=np.float64)
                if local_base_err is None
                else local_base_err
            ),
            "orig_v_ids": orig_v_ids,
            "f_idx": f_idx,
            "p_classes": p_classes,
            "p_real_bound": p_real_bound,
            "p_feat": p_feat,
            "p_sem_bound": p_sem_bound,
            "p_thin_v": p_thin_v,
            "p_thin_f": p_thin_f,
            "local_hard": local_hard,
        }

    def _merge_patch_result(
        res: dict[str, Any] | None,
        _shared_remap: np.ndarray = shared_remap,
    ) -> None:
        nonlocal accepted_patches, intra_pass2_patches, rolled_back_patches
        nonlocal overall_bound_units, thin_face_count, global_vertex_offset, class_out_counts
        if res is None:
            return
        orig_v_ids = res["orig_v_ids"]
        f_idx = res["f_idx"]
        p_classes = res["p_classes"]
        p_real_bound = res["p_real_bound"]
        p_feat = res["p_feat"]
        p_sem_bound = res["p_sem_bound"]
        p_thin_v = res["p_thin_v"]
        p_thin_f = res["p_thin_f"]
        local_hard = res["local_hard"]

        if p_real_bound is not None and np.any(p_real_bound):
            boundary_verts[orig_v_ids[p_real_bound]] = True
            all_protected_verts[orig_v_ids[p_real_bound]] = True
        if np.any(p_feat):
            feature_verts[orig_v_ids[p_feat]] = True
            all_protected_verts[orig_v_ids[p_feat]] = True
        if np.any(p_sem_bound):
            semantic_boundary_verts[orig_v_ids[p_sem_bound]] = True
            all_protected_verts[orig_v_ids[p_sem_bound]] = True
        if p_thin_f and p_thin_v is not None:
            thin_face_count += p_thin_f
            thin_verts[orig_v_ids[p_thin_v]] = True
        if np.any(local_hard):
            all_protected_verts[orig_v_ids[local_hard]] = True

        if res["accepted"]:
            outcome = res["outcome"]
            for k, v in outcome["collapse_stats"].items():
                collapse_totals[k] += v
            accepted_patches += 1
            if outcome["intra_pass2_accepted"]:
                intra_pass2_patches += 1
            overall_bound_units = max(overall_bound_units, outcome["conservative_bound_units"])
            for cid, bval in outcome["class_bounds_units"].items():
                class_bound_units[cid] = max(class_bound_units[cid], bval)
            all_d_ab.append(outcome["d_ab"])
            all_c_ab.append(outcome["c_ab"])
            all_d_ba.append(outcome["d_ba"])
            all_c_ba.append(outcome["c_ba"])
            surv_orig_local = outcome["surv_orig_ids"]
            surv_classes = p_classes[surv_orig_local]
            class_out_counts += np.bincount(
                surv_classes.astype(np.int64), minlength=len(CLASS_NAMES_DECIMATION)
            )
            out_v = outcome["vertices"]
            out_f = outcome["faces"].astype(np.int64)
            out_verr = outcome["vertex_err_units"]
            surv_local = outcome["comp_order"]
            part_classes_list.append(surv_classes)
            part_surv_global_fids_list.append(f_idx[surv_orig_local])
        else:
            for k, v in res["collapse_stats"].items():
                collapse_totals[k] += v
            reason = str(res["reason"] or "unknown")
            if reason in {"fully_protected", "min_face_count_reached", "no_collapses_proposed"}:
                skipped_reasons[reason] += 1
            else:
                rolled_back_patches += 1
                rollback_reasons[reason] += 1
            class_out_counts += np.bincount(
                p_classes.astype(np.int64), minlength=len(CLASS_NAMES_DECIMATION)
            )
            out_v = res["out_v"]
            out_f = res["out_f"]
            out_verr = res["out_verr"]
            surv_local = np.arange(len(out_v), dtype=np.int32)
            part_classes_list.append(p_classes)
            part_surv_global_fids_list.append(f_idx)

        if use_direct_merge:
            local_global = orig_v_ids[surv_local]
            mapped_shared = _shared_remap[local_global]
            is_priv = mapped_shared < 0
            shared_errors = part_verr_list[0]
            assert shared_errors is not None
            np.maximum.at(shared_errors, mapped_shared[~is_priv], out_verr[~is_priv])
            n_priv = int(np.count_nonzero(is_priv))
            out_map = np.empty(len(surv_local), dtype=np.int64)
            out_map[~is_priv] = mapped_shared[~is_priv]
            out_map[is_priv] = np.arange(
                global_vertex_offset, global_vertex_offset + n_priv, dtype=np.int64
            )
            if track_thin and p_thin_v is not None and shared_thin is not None:
                surv_thin = p_thin_v[surv_local]
                if np.any(~is_priv):
                    shared_thin[mapped_shared[~is_priv]] |= surv_thin[~is_priv]
                if n_priv:
                    part_thin_list.append(surv_thin[is_priv])
            elif track_thin and n_priv:
                part_thin_list.append(np.zeros(n_priv, dtype=bool))
            if n_priv:
                part_vertices_list.append(out_v[is_priv])
                part_verr_list.append(out_verr[is_priv])
                global_vertex_offset += n_priv
            part_faces_list.append(out_map[out_f])
        else:
            part_vertices_list.append(out_v)
            part_verr_list.append(out_verr)
            if track_thin:
                surv_thin = (
                    p_thin_v[surv_local]
                    if p_thin_v is not None
                    else np.zeros(len(surv_local), dtype=bool)
                )
                part_thin_list.append(surv_thin)
            part_faces_list.append(out_f + global_vertex_offset)
            global_vertex_offset += len(out_v)

    workers = _default_patch_workers() if max_workers is None else max(1, int(max_workers))
    active_simplify_executor: SimplifyWorkerPool | None = simplify_executor
    simplify_pool_workers = 0
    if workers <= 1 or len(unique_parts) <= 1:
        for pid in unique_parts:
            _merge_patch_result(_process_patch(int(pid)))
    else:
        with ExitStack() as stack:
            if active_simplify_executor is None and _can_use_simplify_pool():
                max_patch_faces = int(counts[unique_parts].max())
                pool_workers = _effective_simplify_pool_workers(max_patch_faces, workers)
                if pool_workers >= 2:
                    active_simplify_executor = stack.enter_context(SimplifyWorkerPool(pool_workers))
                    simplify_pool_workers = pool_workers
            elif active_simplify_executor is not None:
                simplify_pool_workers = active_simplify_executor.max_workers

            # Warm up Numba nogil kernels and disk cache on the main thread before fan-out.
            _merge_patch_result(_process_patch(int(unique_parts[0])))
            remaining = [int(pid) for pid in unique_parts[1:]]
            executor = stack.enter_context(ThreadPoolExecutor(max_workers=workers))
            pending = deque()
            next_idx = 0
            while next_idx < len(remaining) and len(pending) < workers:
                pending.append(executor.submit(_process_patch, remaining[next_idx]))
                next_idx += 1
            while pending:
                res = pending.popleft().result()
                if next_idx < len(remaining):
                    pending.append(executor.submit(_process_patch, remaining[next_idx]))
                    next_idx += 1
                _merge_patch_result(res)
                del res

    del _process_patch, _merge_patch_result, part_order, shared_remap, shared_mask
    gc.collect()
    _trim_free_heap_pages()

    log(
        f"[simplification] tolerance {label}: patches={len(unique_parts)} "
        f"accepted={accepted_patches} (intra_pass2={intra_pass2_patches}) "
        f"rolled_back={rolled_back_patches} workers={workers if len(unique_parts) > 1 else 1} "
        f"simplify_pool={simplify_pool_workers}"
    )

    if accepted_patches == 0:
        part_vertices_list.clear()
        part_verr_list.clear()
        part_thin_list.clear()
        part_faces_list.clear()
        part_classes_list.clear()
        part_surv_global_fids_list.clear()
        merged_v = vertices
        merged_f = faces
        merged_verr = (
            np.zeros(n_verts, dtype=np.float64) if base_vertex_err is None else base_vertex_err
        )
        merged_thin_verts = thin_verts
        merged_classes = class_ids
        merged_surv_global_fids = np.arange(n_faces, dtype=np.int64)
    else:
        total_v = sum(len(a) for a in part_vertices_list if a is not None)
        merged_v = np.empty((total_v, 3), dtype=np.float64)
        merged_verr = np.empty(total_v, dtype=np.float64)
        cursor_v = 0
        for i in range(len(part_vertices_list)):
            chunk = part_vertices_list[i]
            echunk = part_verr_list[i]
            if chunk is not None and echunk is not None:
                merged_v[cursor_v : cursor_v + len(chunk)] = chunk
                merged_verr[cursor_v : cursor_v + len(chunk)] = echunk
                cursor_v += len(chunk)
                part_vertices_list[i] = None
                part_verr_list[i] = None
        del part_vertices_list, part_verr_list

        if track_thin:
            merged_thin_verts = np.empty(total_v, dtype=bool)
            cursor_t = 0
            for i in range(len(part_thin_list)):
                tchunk = part_thin_list[i]
                if tchunk is not None:
                    merged_thin_verts[cursor_t : cursor_t + len(tchunk)] = tchunk
                    cursor_t += len(tchunk)
                    part_thin_list[i] = None
            del part_thin_list
        else:
            part_thin_list.clear()
            merged_thin_verts = np.zeros(total_v, dtype=bool)

        total_f = sum(len(a) for a in part_faces_list if a is not None)
        merged_f = np.empty((total_f, 3), dtype=np.int64)
        merged_classes = np.empty(total_f, dtype=np.int8)
        merged_surv_global_fids = np.empty(total_f, dtype=np.int64)
        cursor_f = 0
        for i in range(len(part_faces_list)):
            chunk = part_faces_list[i]
            cchunk = part_classes_list[i]
            schunk = part_surv_global_fids_list[i]
            if chunk is not None and cchunk is not None and schunk is not None:
                merged_f[cursor_f : cursor_f + len(chunk)] = chunk
                merged_classes[cursor_f : cursor_f + len(chunk)] = cchunk
                merged_surv_global_fids[cursor_f : cursor_f + len(chunk)] = schunk
                cursor_f += len(chunk)
                part_faces_list[i] = None
                part_classes_list[i] = None
                part_surv_global_fids_list[i] = None
        del part_faces_list, part_classes_list, part_surv_global_fids_list
        gc.collect()
        _trim_free_heap_pages()

    return {
        "vertices": merged_v,
        "faces": merged_f,
        "vertex_err_units": merged_verr,
        "merged_thin_verts": merged_thin_verts,
        "class_ids": merged_classes,
        "surv_global_fids": merged_surv_global_fids,
        "patch_count": int(len(unique_parts)),
        "accepted_patches": accepted_patches,
        "intra_pass2_patches": intra_pass2_patches,
        "rolled_back_patches": rolled_back_patches,
        "rollback_reasons": rollback_reasons,
        "skipped_reasons": skipped_reasons,
        "collapse_stats": collapse_totals,
        "overall_bound_units": overall_bound_units,
        "class_bound_units": class_bound_units,
        "d_ab": all_d_ab,
        "c_ab": all_c_ab,
        "d_ba": all_d_ba,
        "c_ba": all_c_ba,
        "class_out_counts": class_out_counts,
        "boundary_verts": boundary_verts,
        "feature_verts": feature_verts,
        "semantic_boundary_verts": semantic_boundary_verts,
        "thin_verts": thin_verts,
        "thin_face_count": thin_face_count,
        "all_protected_verts": all_protected_verts,
    }
