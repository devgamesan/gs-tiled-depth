"""Surface-distance metrics, raycasting scenes, and patch replay validation."""

from __future__ import annotations

from typing import Any

import numpy as np
import trimesh
from scipy.spatial import cKDTree

from .._replay import native_roots
from .._simplification import topology_with_boundary
from .._simplify_worker import SimplifyWorkerPool
from ..mesh_validation import validate_mesh_topology
from .classes import (
    CLASS_NAMES_DECIMATION,
    _build_1d_constraints,
    _detect_feature_and_class_boundary_edges,
    _face_normals_and_centers,
    _unpack_boundary_edges,
)
from .kernels import _count_degenerate_faces_numba, _replay_tolerance_numba

_QUERY_BATCH = 20_000
_FLOAT32_QUANT_EPS = 1e-6
_COS_COLLINEAR_ANGLE = float(np.cos(np.deg2rad(5.0)))


def _distance_stats(values: np.ndarray, scale: float) -> dict[str, float]:
    if not len(values):
        return {"mae": 0.0, "rmse": 0.0, "p95": 0.0, "max": 0.0}
    scaled = values * scale
    return {
        "mae": float(np.mean(scaled)),
        "rmse": float(np.sqrt(np.mean(scaled * scaled))),
        "p95": float(np.percentile(scaled, 95)),
        "max": float(np.max(scaled)),
    }


def _build_raycasting_scene(vertices_f32: np.ndarray, faces: np.ndarray):
    import open3d as o3d

    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(
        o3d.core.Tensor(
            np.ascontiguousarray(vertices_f32, dtype=np.float32), dtype=o3d.core.Dtype.Float32
        ),
        o3d.core.Tensor(np.ascontiguousarray(faces, dtype=np.uint32), dtype=o3d.core.Dtype.UInt32),
    )
    return scene


def _query_closest_distances(scene, points: np.ndarray) -> np.ndarray:
    import open3d as o3d

    pts32 = np.ascontiguousarray(points, dtype=np.float32)
    if not len(pts32):
        return np.empty(0, dtype=np.float64)
    chunks = []
    for start in range(0, len(pts32), _QUERY_BATCH):
        stop = min(start + _QUERY_BATCH, len(pts32))
        closest = scene.compute_closest_points(
            o3d.core.Tensor(pts32[start:stop], dtype=o3d.core.Dtype.Float32)
        )
        diff = pts32[start:stop] - closest["points"].numpy()
        chunks.append(np.linalg.norm(diff, axis=1).astype(np.float64))
    return np.concatenate(chunks)


def compute_bidirectional_surface_distances(
    vertices_a: np.ndarray,
    faces_a: np.ndarray,
    vertices_b: np.ndarray,
    faces_b: np.ndarray,
    *,
    sample_count: int = 20_000,
    seed: int = 42,
    scene_a=None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return (d_ab, face_ids_a, d_ba, face_ids_b) using Open3D RaycastingScene."""
    if len(faces_a) == 0 or len(faces_b) == 0:
        empty_f = np.empty(0, dtype=np.float64)
        empty_i = np.empty(0, dtype=np.int64)
        return empty_f, empty_i, empty_f, empty_i

    origin = np.mean(vertices_a, axis=0)
    va = np.ascontiguousarray(vertices_a - origin, dtype=np.float32)
    vb = np.ascontiguousarray(vertices_b - origin, dtype=np.float32)

    mesh_a = trimesh.Trimesh(vertices=va, faces=faces_a, process=False)
    mesh_b = trimesh.Trimesh(vertices=vb, faces=faces_b, process=False)
    n = max(1, int(sample_count))
    samples_a, fids_a = trimesh.sample.sample_surface(mesh_a, n, seed=seed)
    samples_b, fids_b = trimesh.sample.sample_surface(mesh_b, n, seed=seed + 1)

    if scene_a is None:
        scene_a = _build_raycasting_scene(va, faces_a)
    scene_b = _build_raycasting_scene(vb, faces_b)
    d_ab = _query_closest_distances(scene_b, np.asarray(samples_a))
    d_ba = _query_closest_distances(scene_a, np.asarray(samples_b))
    return (
        d_ab,
        np.asarray(fids_a, dtype=np.int64),
        d_ba,
        np.asarray(fids_b, dtype=np.int64),
    )


def _edge_keys_from_pairs(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    if not len(u):
        return np.empty(0, dtype=np.uint64)
    u64 = u.astype(np.uint64)
    v64 = v.astype(np.uint64)
    lo = np.minimum(u64, v64)
    hi = np.maximum(u64, v64)
    keys = (lo << np.uint64(32)) | hi
    keys.sort()
    return keys


def _validate_patch_boundary(
    before_boundary: np.ndarray,
    before_bound_u: np.ndarray,
    before_bound_v: np.ndarray,
    before_keys_len: int,
    before_nm: int,
    before_v: np.ndarray,
    local_shared: np.ndarray,
    after_v: np.ndarray,
    after_f: np.ndarray,
    comp_order: np.ndarray,
    preserve_border: bool,
) -> str | None:
    after_boundary, after_keys, after_nm, after_dup = topology_with_boundary(after_f, len(after_v))
    if after_dup:
        return "duplicate_faces"
    if after_nm > before_nm:
        return "non_manifold_edges"

    has_shared = bool(np.any(local_shared))
    if has_shared:
        # All shared patch vertices must survive at exact original positions.
        shared_in_after = local_shared[comp_order]
        if int(np.count_nonzero(shared_in_after)) != int(np.count_nonzero(local_shared)):
            return "shared_vertex_dropped"
        after_shared_ids = comp_order[shared_in_after]
        if not np.array_equal(after_v[shared_in_after], before_v[after_shared_ids]):
            return "shared_vertex_displaced"

        # Every original boundary edge touching a shared vertex must remain intact.
        touches_shared_before = local_shared[before_bound_u] | local_shared[before_bound_v]
        if np.any(touches_shared_before):
            after_bu, after_bv = _unpack_boundary_edges(after_boundary, after_keys)
            after_bu_orig = comp_order[after_bu]
            after_bv_orig = comp_order[after_bv]
            touches_shared_after = local_shared[after_bu_orig] | local_shared[after_bv_orig]
            req_keys = _edge_keys_from_pairs(
                before_bound_u[touches_shared_before], before_bound_v[touches_shared_before]
            )
            got_keys = _edge_keys_from_pairs(
                after_bu_orig[touches_shared_after], after_bv_orig[touches_shared_after]
            )
            if len(req_keys) != len(got_keys) or not np.array_equal(req_keys, got_keys):
                return "shared_boundary_changed"

    if preserve_border:
        if len(after_keys) > before_keys_len:
            return "boundary_changed"
        if np.any(before_boundary):
            if not np.any(after_boundary):
                return "boundary_changed"
            before_bpts = before_v[before_boundary]
            after_bpts = after_v[after_boundary]
            if not np.array_equal(after_bpts, before_bpts):
                dist_b, _ = cKDTree(before_bpts).query(after_bpts)
                if float(dist_b.max()) > 1e-10:
                    return "boundary_displaced"
    return None


def _run_patch_replay_and_validate(
    local_v: np.ndarray,
    local_f: np.ndarray,
    orig_v: np.ndarray,
    orig_f: np.ndarray,
    orig_class_ids: np.ndarray,
    cur_class_ids: np.ndarray,
    vertex_tol: np.ndarray,
    hard_locked_in: np.ndarray,
    local_shared: np.ndarray,
    orig_shared_mask: np.ndarray,
    feature_angle: float,
    preserve_border: bool,
    class_tols_units: np.ndarray,
    global_tol_units: float,
    scale_m: float,
    cos_max_dev: float,
    collinear_max_dist_units: float,
    voxel_size: float,
    validation_samples: int,
    check_self_intersections: bool,
    min_face_count: int,
    seed: int,
    scene_orig,
    before_boundary: np.ndarray,
    before_bound_u: np.ndarray,
    before_bound_v: np.ndarray,
    before_keys_len: int,
    before_nm: int,
    before_topo_counts: dict[str, int],
    init_fwd_bound: np.ndarray,
    init_bwd_bound: np.ndarray,
    init_base_err: np.ndarray,
    has_base_err: bool,
    orig_map_v: np.ndarray | None = None,
    orig_map_f: np.ndarray | None = None,
    *,
    cur_normals: np.ndarray | None = None,
    feat_u: np.ndarray | None = None,
    feat_v: np.ndarray | None = None,
    sem_u: np.ndarray | None = None,
    sem_v: np.ndarray | None = None,
    cur_bound_u: np.ndarray | None = None,
    cur_bound_v: np.ndarray | None = None,
    simplify_executor: SimplifyWorkerPool | None = None,
) -> dict[str, Any]:
    """Run one QEM replay pass and validate against the reference patch."""
    n_faces = len(local_f)
    n_verts = len(local_v)
    out: dict[str, Any] = {
        "accepted": False,
        "reason": None,
        "collapse_stats": {
            "accepted": 0,
            "accepted_collinear_1d": 0,
            "accepted_one_sided": 0,
            "rejected_protected": 0,
            "rejected_topology": 0,
            "rejected_error": 0,
        },
    }
    target_count = max(4, min(n_faces - 1, max(int(min_face_count), 4)))
    if target_count >= n_faces or n_faces < 4:
        out["reason"] = "min_face_count_reached"
        return out

    try:
        from .patching import _propose_collapses

        native_pts, native_tris, collapses = _propose_collapses(
            local_v,
            local_f,
            scale_m,
            target_count,
            preserve_border,
            simplify_executor=simplify_executor,
        )
    except Exception as exc:
        out["reason"] = f"simplifier_error:{type(exc).__name__}"
        return out

    collapses_arr = np.asarray(collapses, dtype=np.int32).reshape(-1, 2)
    if not len(collapses_arr):
        out["reason"] = "no_collapses_proposed"
        return out

    native_pts_arr = np.asarray(native_pts, dtype=np.float64).reshape(-1, 3) / scale_m
    native_tris_arr = np.asarray(native_tris).reshape(-1, 3)
    order = native_roots(local_f, n_verts, native_tris_arr, collapses_arr)
    has_native = order is not None and len(order) == len(native_pts_arr)
    order_arr = np.asarray(order, dtype=np.int32) if has_native else np.empty(0, dtype=np.int32)
    del native_tris, native_tris_arr, collapses

    if cur_normals is None:
        cur_normals, _, _ = _face_normals_and_centers(local_v, local_f)
    if feat_u is None or feat_v is None or sem_u is None or sem_v is None:
        feat_u, feat_v, sem_u, sem_v, _, _ = _detect_feature_and_class_boundary_edges(
            local_f, cur_normals, cur_class_ids, n_verts, feature_angle
        )
    if preserve_border:
        if cur_bound_u is None or cur_bound_v is None:
            cur_bound_mask, cur_bound_keys, _, _ = topology_with_boundary(local_f, n_verts)
            cur_bu, cur_bv = _unpack_boundary_edges(cur_bound_mask, cur_bound_keys)
        else:
            cur_bu, cur_bv = cur_bound_u, cur_bound_v
    elif np.any(local_shared):
        if cur_bound_u is None or cur_bound_v is None:
            cur_bound_mask, cur_bound_keys, _, _ = topology_with_boundary(local_f, n_verts)
            all_bu, all_bv = _unpack_boundary_edges(cur_bound_mask, cur_bound_keys)
        else:
            all_bu, all_bv = cur_bound_u, cur_bound_v
        touches = local_shared[all_bu] | local_shared[all_bv]
        cur_bu = all_bu[touches]
        cur_bv = all_bv[touches]
    else:
        cur_bu = np.empty(0, dtype=np.int32)
        cur_bv = np.empty(0, dtype=np.int32)

    hard_locked, collinear_1d, col_n0, col_n1, v_kind, v_kind_union = _build_1d_constraints(
        n_verts, hard_locked_in, feat_u, feat_v, sem_u, sem_v, cur_bu, cur_bv, local_shared
    )
    del feat_u, feat_v, sem_u, sem_v, cur_bu, cur_bv

    (
        cand_v,
        cand_f,
        surv_local_ids,
        comp_local,
        cand_vertex_bounds,
        cand_max_init_err,
        max_bound,
        n_acc,
        n_acc_col,
        n_acc_one,
        n_rej_prot,
        n_rej_topo,
        n_rej_err,
    ) = _replay_tolerance_numba(
        local_f,
        local_v,
        cur_normals,
        np.ascontiguousarray(vertex_tol, dtype=np.float64),
        np.ascontiguousarray(hard_locked, dtype=np.bool_),
        np.ascontiguousarray(collinear_1d, dtype=np.bool_),
        col_n0,
        col_n1,
        v_kind,
        v_kind_union,
        collapses_arr,
        order_arr,
        native_pts_arr,
        bool(has_native),
        float(cos_max_dev),
        int(max(4, min_face_count)),
        float(collinear_max_dist_units),
        float(_COS_COLLINEAR_ANGLE),
        np.ascontiguousarray(init_fwd_bound, dtype=np.float64),
        np.ascontiguousarray(init_bwd_bound, dtype=np.float64),
        np.ascontiguousarray(init_base_err, dtype=np.float64),
    )
    out["collapse_stats"] = {
        "accepted": int(n_acc),
        "accepted_collinear_1d": int(n_acc_col),
        "accepted_one_sided": int(n_acc_one),
        "rejected_protected": int(n_rej_prot),
        "rejected_topology": int(n_rej_topo),
        "rejected_error": int(n_rej_err),
    }
    if n_acc == 0 or len(cand_f) >= n_faces:
        out["reason"] = "no_valid_collapses"
        return out
    if len(cand_f) < 4:
        out["reason"] = "empty_result"
        return out

    comp_orig = comp_local if orig_map_v is None else orig_map_v[comp_local]
    surv_orig_ids = surv_local_ids if orig_map_f is None else orig_map_f[surv_local_ids]

    b_reason = _validate_patch_boundary(
        before_boundary,
        before_bound_u,
        before_bound_v,
        before_keys_len,
        before_nm,
        orig_v,
        orig_shared_mask,
        cand_v,
        cand_f,
        comp_orig,
        preserve_border,
    )
    if b_reason is not None:
        out["reason"] = b_reason
        return out

    if check_self_intersections:
        topo_opts = {
            "check_self_intersections": True,
            "check_t_junctions": False,
            "max_reported_locations": 8,
        }
        after_mesh = trimesh.Trimesh(vertices=cand_v, faces=cand_f, process=False)
        after_topo = validate_mesh_topology(after_mesh, voxel_size=voxel_size, settings=topo_opts)
        for key in (
            "non_manifold_edges",
            "duplicate_faces",
            "degenerate_faces",
            "self_intersections",
        ):
            if after_topo["counts"][key] > before_topo_counts[key]:
                out["reason"] = f"topology_{key}_increased"
                return out
    else:
        # _validate_patch_boundary already verified duplicate_faces == 0 and non_manifold_edges <= before.
        if _count_degenerate_faces_numba(cand_v, cand_f) > before_topo_counts["degenerate_faces"]:
            out["reason"] = "topology_degenerate_faces_increased"
            return out

    # Bidirectional surface distance validation against orig_v / orig_f.
    n_samples = max(64, min(int(validation_samples), max(64, len(orig_f) * 4)))
    d_ab, fids_a, d_ba, fids_b = compute_bidirectional_surface_distances(
        orig_v, orig_f, cand_v, cand_f, sample_count=n_samples, seed=seed, scene_a=scene_orig
    )
    c_ab = orig_class_ids[fids_a]
    cand_classes = orig_class_ids[surv_orig_ids]
    c_ba = cand_classes[fids_b]

    if has_base_err:
        orig_face_base = init_base_err[orig_f].max(axis=1)
        cand_face_base = cand_max_init_err[cand_f].max(axis=1)
        d_ab_chk = d_ab + orig_face_base[fids_a]
        d_ba_chk = d_ba + cand_face_base[fids_b]
    else:
        d_ab_chk = d_ab
        d_ba_chk = d_ba

    sym = np.concatenate((d_ab_chk, d_ba_chk))
    eps = _FLOAT32_QUANT_EPS
    sym_p95 = float(np.percentile(sym, 95))
    if sym_p95 > global_tol_units + eps:
        out["reason"] = "global_tolerance_p95_exceeded"
        return out
    if float(np.max(sym)) > global_tol_units * 1.1 + eps:
        out["reason"] = "global_tolerance_max_exceeded"
        return out

    for cid in range(len(CLASS_NAMES_DECIMATION)):
        cls_d = np.concatenate((d_ab_chk[c_ab == cid], d_ba_chk[c_ba == cid]))
        if not len(cls_d):
            continue
        cls_tol = float(class_tols_units[cid])
        if float(np.percentile(cls_d, 95)) > cls_tol + eps:
            out["reason"] = f"class_tolerance_p95_exceeded:{CLASS_NAMES_DECIMATION[cid]}"
            return out
        if float(np.max(cls_d)) > cls_tol * 1.1 + eps:
            out["reason"] = f"class_tolerance_max_exceeded:{CLASS_NAMES_DECIMATION[cid]}"
            return out

    class_bounds: dict[int, float] = {}
    face_bounds = cand_vertex_bounds[cand_f].max(axis=1)
    for cid in range(len(CLASS_NAMES_DECIMATION)):
        mask = cand_classes == cid
        if np.any(mask):
            class_bounds[cid] = float(np.max(face_bounds[mask]))

    out.update(
        accepted=True,
        reason=None,
        vertices=cand_v,
        faces=cand_f,
        surv_orig_ids=surv_orig_ids,
        comp_order=comp_orig,
        cand_classes=cand_classes,
        cand_max_init_err=cand_max_init_err,
        sym_p95=sym_p95,
        conservative_bound_units=float(max_bound),
        class_bounds_units=class_bounds,
        d_ab=d_ab_chk,
        c_ab=c_ab,
        d_ba=d_ba_chk,
        c_ba=c_ba,
    )
    return out
