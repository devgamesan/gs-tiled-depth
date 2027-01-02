"""Standalone mesh stages and the postprocessing pipeline."""

from __future__ import annotations

import gc
import hashlib
import json
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import trimesh

from .checkpoints import _load_postprocess_stage, _save_postprocess_stage
from .console import log as log_message
from .gaussian_geometry import positive_up_axis
from .local_shrinkwrap import shrinkwrap_mesh as shrinkwrap_mesh
from .mesh_cleaning import clean_mesh as clean_mesh
from .mesh_hole_filling import HOLE_EVIDENCE_TOLERANCE_VOXELS as HOLE_EVIDENCE_TOLERANCE_VOXELS
from .mesh_hole_filling import _shift_hole_fill_locations
from .mesh_hole_filling import fill_holes as fill_holes
from .mesh_plane_flattening import flatten_mesh_planes as flatten_mesh_planes
from .mesh_plane_flattening import replace_floor as replace_floor
from .mesh_repair import repair_mesh_topology as repair_mesh_topology
from .mesh_simplification import simplify_mesh as simplify_mesh
from .mesh_smoothing import smooth_mesh as smooth_mesh
from .mesh_topology import _FaceProtection
from .mesh_topology import edge_topology_counts as edge_topology_counts
from .mesh_validation import validate_local_edit as validate_local_edit
from .mesh_validation import validate_mesh_topology as validate_mesh_topology
from .mesh_validation import validate_usd_readback as validate_usd_readback

if TYPE_CHECKING:
    from .profiling import RunProfiler


def _simplify_with_protected_faces(
    mesh: trimesh.Trimesh,
    stage: dict,
    protected_face_mask: np.ndarray,
    *,
    scratch_dir: str | Path | None = None,
    consume_input: bool = False,
    log=log_message,
    metrics: dict | None = None,
) -> trimesh.Trimesh:
    """Simplify mesh while holding out protected faces and their 1-ring neighbors."""
    import tempfile

    from .mesh_simplification import (
        _PARTITION_MIN_FACES,
        _copy_array_to_memmap,
        _scratch_face_dtype,
        _trim_free_heap_pages,
        simplify_arrays,
    )

    faces = np.asarray(mesh.faces)
    n_faces = len(faces)
    n_verts = len(mesh.vertices)
    if not n_faces or not np.any(protected_face_mask):
        if scratch_dir is not None:
            return simplify_mesh(mesh, stage, scratch_dir=scratch_dir, log=log, metrics=metrics)
        return simplify_mesh(mesh, stage, log=log, metrics=metrics)

    prot_verts = np.zeros(n_verts, dtype=bool)
    prot_verts[faces[protected_face_mask].ravel()] = True
    prot_1ring = np.array(protected_face_mask, dtype=bool, copy=True)
    for start in range(0, n_faces, 500_000):
        stop = min(start + 500_000, n_faces)
        prot_1ring[start:stop] |= prot_verts[faces[start:stop]].any(axis=1)
    if np.all(prot_1ring):
        if metrics is not None:
            metrics.update(
                input_faces=int(n_faces),
                output_faces=int(n_faces),
                protected_faces=int(n_faces),
                kept_input=True,
            )
        return mesh

    from ._partition import _merge, _remap_boundary, _validate
    from ._simplification import topology_with_boundary

    vertices = np.asarray(mesh.vertices)
    protected = np.asarray(faces[prot_1ring], dtype=np.int64)
    n_protected = len(protected)

    mapped_v: np.memmap | None = None
    mapped_f: np.memmap | None = None

    def keep_input(reason: str) -> trimesh.Trimesh:
        log(f"[simplification] {reason}; keeping unsimplified protected mesh")
        if len(mesh.vertices) == 0 and mapped_v is not None and mapped_f is not None:
            mesh.vertices = np.array(mapped_v, dtype=np.float64)
            mesh.faces = np.array(mapped_f, dtype=np.int64)
        if metrics is not None:
            metrics.update(
                input_faces=n_faces,
                output_faces=n_faces,
                protected_faces=n_protected,
                kept_input=True,
                fallback_reason=reason,
            )
        return mesh

    # Boundary ranks and the compacted mesh use signed 32-bit indices.
    if max(n_verts, n_faces) > np.iinfo(np.int32).max:
        return keep_input("protected mesh exceeds the index limit")

    temp_ctx = (
        tempfile.TemporaryDirectory(prefix=".protected-input-", dir=scratch_dir)
        if scratch_dir is not None and consume_input
        else None
    )
    try:
        if temp_ctx is not None:
            scratch = Path(temp_ctx.name)
            mapped_v = _copy_array_to_memmap(
                vertices, scratch / "vertices.npy", np.dtype(np.float64)
            )
            mapped_f = _copy_array_to_memmap(
                faces, scratch / "faces.npy", _scratch_face_dtype(faces)
            )
            mesh.vertices = None
            mesh.faces = None
            del vertices, faces
            gc.collect()
            _trim_free_heap_pages()
            active_vertices = mapped_v
            active_faces = mapped_f
        else:
            active_vertices = vertices
            active_faces = faces

        before_nm = edge_topology_counts(active_faces, n_verts)["non_manifold_edges"]
        other_mask = ~prot_1ring
        other_count = int(np.count_nonzero(other_mask))
        used = np.zeros(n_verts, dtype=bool)
        for start in range(0, n_faces, 250_000):
            stop = min(start + 250_000, n_faces)
            sel = other_mask[start:stop]
            if np.any(sel):
                used[active_faces[start:stop][sel]] = True
        ids = np.flatnonzero(used)
        mapping = np.cumsum(used, dtype=np.int32)
        mapping -= 1
        local_faces = np.empty((other_count, 3), dtype=np.int32)
        cursor = 0
        for start in range(0, n_faces, 250_000):
            stop = min(start + 250_000, n_faces)
            sel = active_faces[start:stop][other_mask[start:stop]]
            if len(sel):
                local_faces[cursor : cursor + len(sel)] = mapping[sel]
                cursor += len(sel)
        del mapping, other_mask, used, prot_1ring

        before = topology_with_boundary(local_faces, len(ids))
        # Border pins cannot preserve a vertex-only connection outside the boundary.
        prot_verts[protected] = True
        if np.any(prot_verts[ids] & ~before[0]):
            return keep_input("shared vertex outside the protected boundary")
        del prot_verts
        boundary_ids = ids[before[0]]
        before_boundary_points = np.asarray(active_vertices[boundary_ids], dtype=np.float64).copy()

        # Keep only boundary and protected vertices for the final merge instead of the full mesh.
        kept_mask = np.zeros(n_verts, dtype=bool)
        kept_mask[boundary_ids] = True
        kept_mask[protected] = True
        kept_vertices = np.asarray(active_vertices[kept_mask], dtype=np.float64).copy()
        kept_map = np.cumsum(kept_mask, dtype=np.int32) - 1
        boundary_local = kept_map[boundary_ids]
        protected_local = kept_map[protected]
        del kept_mask, kept_map, boundary_ids, protected

        other_stage = {**stage, "preserve_border": True}
        target_count = stage.get("target_face_count")
        if target_count is not None:
            other_stage["target_face_count"] = max(4, int(target_count) - n_protected)

        other_metrics: dict = {}
        if temp_ctx is not None:
            other_mapped_v = np.lib.format.open_memmap(
                scratch / "other_vertices.npy", mode="w+", dtype=np.float64, shape=(len(ids), 3)
            )
            for start in range(0, len(ids), 250_000):
                stop = min(start + 250_000, len(ids))
                other_mapped_v[start:stop] = active_vertices[ids[start:stop]]
            other_mapped_v.flush()
            other_mapped_f = _copy_array_to_memmap(
                local_faces, scratch / "other_faces.npy", np.dtype(np.int32)
            )
            del local_faces, ids
            gc.collect()
            _trim_free_heap_pages()
            outcome = simplify_arrays(
                other_mapped_v,
                other_mapped_f,
                other_stage,
                partitioned=bool(
                    other_stage.get("partitioned", True)
                    and len(other_mapped_f) >= _PARTITION_MIN_FACES
                ),
                scratch_dir=scratch,
                log=log,
                metrics=other_metrics,
            )
            del other_mapped_v, other_mapped_f
            gc.collect()
            _trim_free_heap_pages()
            if outcome is None or other_metrics.get("kept_input") or len(outcome[1]) == other_count:
                return keep_input("unprotected region was not simplified")
            points, triangles = outcome
        else:
            other_sub = trimesh.Trimesh(
                vertices=np.asarray(active_vertices[ids], dtype=np.float64),
                faces=local_faces,
                process=False,
            )
            del local_faces, ids
            if scratch_dir is not None:
                other_simp = simplify_mesh(
                    other_sub, other_stage, scratch_dir=scratch_dir, log=log, metrics=other_metrics
                )
            else:
                other_simp = simplify_mesh(other_sub, other_stage, log=log, metrics=other_metrics)
            if (
                other_simp is other_sub
                or other_metrics.get("kept_input")
                or len(other_simp.faces) == other_count
            ):
                del other_sub, other_simp
                return keep_input("unprotected region was not simplified")
            del other_sub
            points = np.asarray(other_simp.vertices)
            triangles = np.asarray(other_simp.faces)
            del other_simp
        after = _validate(None, before, points, triangles, boundary_points=before_boundary_points)
        if after is None:
            return keep_input("invalid protected boundary")
        del before, before_boundary_points

        # Only boundary vertices retain original IDs. Coincident vertices can
        # represent distinct surfaces even within the protected region itself.
        part = _remap_boundary(points, triangles, after, boundary_local, len(kept_vertices))
        del points, triangles, after, boundary_local
        result = _merge(kept_vertices, part, (kept_vertices[:0], protected_local))
        del part, kept_vertices, protected_local
        if result is None:
            return keep_input("protected merge exceeds the index limit")
        merged = trimesh.Trimesh(vertices=result[0], faces=result[1], process=False)
        del result
        after_nm = edge_topology_counts(merged.faces, len(merged.vertices))["non_manifold_edges"]
        if after_nm > before_nm:
            return keep_input("non-manifold edges after protected merge")

        if metrics is not None:
            metrics.update(other_metrics)
            metrics.update(
                input_faces=n_faces, output_faces=len(merged.faces), protected_faces=n_protected
            )
        return merged
    finally:
        mapped_v = None
        mapped_f = None
        if temp_ctx is not None:
            temp_ctx.cleanup()


def _canonical_exact_sorted(verts: np.ndarray, ord_idx: np.ndarray) -> np.ndarray:
    """Assign each sorted vertex its canonical representative ID among exact duplicates."""
    n = len(ord_idx)
    canon = np.empty(n, dtype=np.int64)
    for i in range(n):
        idx = ord_idx[i]
        x = verts[idx, 0]
        y = verts[idx, 1]
        z = verts[idx, 2]
        rep = idx
        j = i - 1
        while j >= 0:
            pidx = ord_idx[j]
            if verts[pidx, 0] != x:
                break
            if verts[pidx, 1] == y and verts[pidx, 2] == z:
                rep = canon[j]
                break
            j -= 1
        canon[i] = rep
    return canon


def _query_sorted_x(
    verts_old: np.ndarray,
    ord_idx: np.ndarray,
    sx: np.ndarray,
    old_canon: np.ndarray,
    verts_new: np.ndarray,
    tol: float,
) -> np.ndarray:
    """Query nearest old canonical vertex ID within Euclidean tolerance using sorted X."""
    n_old = len(ord_idx)
    n_new = len(verts_new)
    tol_sq = tol * tol
    out = np.full(n_new, -1, dtype=np.int64)
    for i in range(n_new):
        qx = verts_new[i, 0]
        qy = verts_new[i, 1]
        qz = verts_new[i, 2]
        target_lo = qx - tol
        lo = 0
        hi = n_old
        while lo < hi:
            mid = (lo + hi) // 2
            if sx[mid] < target_lo:
                lo = mid + 1
            else:
                hi = mid
        best_d2 = tol_sq + 1.0
        best_rep = -1
        limit_hi = qx + tol
        j = lo
        while j < n_old and sx[j] <= limit_hi:
            oidx = ord_idx[j]
            dy = qy - verts_old[oidx, 1]
            if -tol <= dy <= tol:
                dz = qz - verts_old[oidx, 2]
                if -tol <= dz <= tol:
                    dx = qx - sx[j]
                    d2 = dx * dx + dy * dy + dz * dz
                    if d2 <= tol_sq and (
                        d2 < best_d2 or (d2 == best_d2 and old_canon[j] < best_rep)
                    ):
                        best_d2 = d2
                        best_rep = old_canon[j]
            j += 1
        out[i] = best_rep
    return out


def _get_sorted_x_kernels():
    """Return lazily compiled Numba kernels for sorted-X vertex matching."""
    global _SORTED_X_KERNELS
    if _SORTED_X_KERNELS is None:
        from numba import njit

        _SORTED_X_KERNELS = (
            njit(cache=True)(_canonical_exact_sorted),
            njit(cache=True)(_query_sorted_x),
        )
    return _SORTED_X_KERNELS


_SORTED_X_KERNELS = None


def _match_vertices_sorted_x(
    old_verts: np.ndarray,
    new_verts: np.ndarray,
    tolerance: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Match vertices by sorted-X sweep within tolerance without building a full cKDTree."""
    canon_fn, query_fn = _get_sorted_x_kernels()
    order = np.ascontiguousarray(np.argsort(old_verts[:, 0], kind="mergesort"), dtype=np.int64)
    sorted_x = np.ascontiguousarray(old_verts[order, 0], dtype=np.float64)
    canon = canon_fn(old_verts, order)
    old_ids = np.empty(len(old_verts), dtype=np.int64)
    old_ids[order] = canon
    new_ids = query_fn(old_verts, order, sorted_x, canon, new_verts, float(tolerance))
    return old_ids, new_ids


def _unchanged_faces(
    vertices: np.ndarray,
    faces: np.ndarray,
    current: trimesh.Trimesh,
    excluded: np.ndarray | None,
) -> np.ndarray:
    """Match triangle geometry across index remapping and coordinate roundoff."""
    from .mesh_topology import _FACE_BATCH_SIZE

    if not len(faces) or not len(current.faces):
        return np.zeros(len(current.faces), dtype=bool)

    old_verts = np.ascontiguousarray(vertices, dtype=np.float64)
    new_verts = np.ascontiguousarray(current.vertices, dtype=np.float64)
    tolerance = float(32 * np.finfo(np.float64).eps * max(1.0, float(np.abs(old_verts).max())))
    old_ids, new_ids = _match_vertices_sorted_x(old_verts, new_verts, tolerance)
    old_faces = faces if excluded is None else faces[~excluded]

    def face_rows(ids: np.ndarray) -> np.ndarray:
        rows = np.sort(np.asarray(ids, dtype=np.int64), axis=1)
        return np.ascontiguousarray(rows).view(np.dtype("V24")).ravel()

    old_keys = np.sort(face_rows(old_ids[old_faces]))
    del old_ids
    cur_faces = np.asarray(current.faces)
    result = np.zeros(len(cur_faces), dtype=bool)
    n_old_keys = len(old_keys)
    if n_old_keys == 0:
        return result
    for start in range(0, len(cur_faces), _FACE_BATCH_SIZE):
        stop = min(start + _FACE_BATCH_SIZE, len(cur_faces))
        mapped = new_ids[cur_faces[start:stop]]
        valid_row = (mapped >= 0).all(axis=1)
        if not np.any(valid_row):
            continue
        keys = face_rows(mapped[valid_row])
        pos = np.searchsorted(old_keys, keys)
        hit = pos < n_old_keys
        hit[hit] &= old_keys[pos[hit]] == keys[hit]
        result_slice = result[start:stop]
        result_slice[valid_row] = hit
    del old_keys, new_ids
    return result


def _postprocess_stage_key(
    previous_key: str,
    stage_name: str,
    stage_settings: dict,
    config: dict,
    *,
    stairs_enabled: bool,
    stairs_mode: str = "flatten",
) -> str:
    payload = {
        "schema_version": 1,
        "previous_key": previous_key,
        "stage": stage_name,
        "settings": stage_settings,
        "up_axis": config["scene"]["up_axis"],
        "voxel_size": float(config["pipelines"]["reconstruction"]["tsdf"]["voxel_size"]),
    }
    if stage_name == "semantic":
        from .semantic_inference.sidecar import _SIDECAR_SCHEMA_VERSION

        payload["semantic_schema_version"] = _SIDECAR_SCHEMA_VERSION
        payload["stairs_enabled"] = bool(stairs_enabled)
        if stairs_mode != "flatten":
            payload["stairs_mode"] = stairs_mode
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()


@dataclass
class _PipelineState:
    result: trimesh.Trimesh
    config: dict
    settings: dict
    pf_settings: dict
    semantic_settings: dict
    stairs_enabled: bool
    stairs_mode: str
    stair_replace_enabled: bool
    remeshing_enabled: bool
    shrinkwrap_enabled: bool
    tolerance_simplification: bool
    post_plane_flattening: bool
    use_checkpoints: bool
    consume_input: bool
    log: Callable[..., Any]
    scratch_dir: str | Path | None
    source_origin: np.ndarray | None
    evidence: dict | None
    semantic_context: dict | None
    seam_planes: dict[int, np.ndarray] | None
    seam_tolerance: float
    device: str | None
    semantic_sidecar: dict[str, Any] | None = None
    semantic_sidecar_ref: dict[str, str] | None = None
    semantic_face_order_valid: bool = False
    tread_face_mask: np.ndarray | None = None
    remesh_protected_mask: np.ndarray | None = None
    shrinkwrap_semantic: dict[str, Any] | None = None
    shrinkwrap_protected_mask: np.ndarray | None = None
    simp_protected_mask: np.ndarray | None = None


def _select_enabled_stages(
    settings: dict,
    semantic_settings: dict,
    *,
    semantic_enabled: bool,
    post_plane_flattening: bool,
) -> list[tuple[str, Callable[..., Any], dict]]:
    from .adaptive_remeshing import adaptive_remesh

    # シグネチャはステージごとに異なるため、呼び出し側で選択される。
    stages: list[tuple[str, Callable[..., Any]]]
    if post_plane_flattening:
        stages = [
            ("cleaning", clean_mesh),
            ("hole_filling", fill_holes),
            ("smoothing", smooth_mesh),
            ("plane_flattening", flatten_mesh_planes),
            ("simplification", simplify_mesh),
            ("remeshing", adaptive_remesh),
            ("local_shrinkwrap", shrinkwrap_mesh),
            ("topology_validation", repair_mesh_topology),
        ]
    else:
        stages = [
            ("cleaning", clean_mesh),
            ("hole_filling", fill_holes),
            ("smoothing", smooth_mesh),
            ("simplification", simplify_mesh),
            ("plane_flattening", flatten_mesh_planes),
            ("remeshing", adaptive_remesh),
            ("local_shrinkwrap", shrinkwrap_mesh),
            ("topology_validation", repair_mesh_topology),
        ]
    if semantic_enabled:
        stages.insert(3, ("semantic", lambda m, *a, **kw: m))
    enabled_stages: list[tuple[str, Callable[..., Any], dict]] = []
    for name, operation in stages:
        stage = semantic_settings if name == "semantic" else settings.get(name, {})
        if name == "plane_flattening":
            enabled = bool(
                stage["floor"]
                or stage["walls"]
                or stage["ceiling"]
                or (stage.get("stairs") and stage.get("stairs_mode", "flatten") == "replace")
            )
        elif name in {"remeshing", "local_shrinkwrap", "topology_validation"}:
            enabled = bool(stage.get("enabled", False))
        else:
            enabled = bool(stage["enabled"])
        if enabled:
            enabled_stages.append((name, operation, stage))
    return enabled_stages


def _compute_postprocess_stage_keys(
    enabled_stages: list[tuple[str, Callable[..., Any], dict]],
    checkpoint_base_key: str,
    config: dict,
    *,
    remeshing_enabled: bool,
    post_plane_flattening: bool,
    shrinkwrap_enabled: bool,
    semantic_enabled: bool = False,
    stairs_enabled: bool,
    stairs_mode: str,
    seam_planes: dict[int, np.ndarray] | None,
    seam_tolerance: float,
) -> dict[str, str]:
    stage_keys: dict[str, str] = {}
    previous_key = checkpoint_base_key
    for name, _, stage in enabled_stages:
        key_settings = stage
        if remeshing_enabled and name in {"semantic", "simplification", "plane_flattening"}:
            key_settings = {**stage, "_remeshing_context": 1}
        elif post_plane_flattening and name in {"semantic", "plane_flattening"}:
            key_settings = {**stage, "_post_plane_flattening_context": 1}
        elif name == "remeshing":
            key_settings = {
                **stage,
                "_seam_planes": {
                    axis: planes.tolist() for axis, planes in (seam_planes or {}).items()
                },
                "_seam_tolerance": seam_tolerance,
                "_keep_shrinkwrap_context": shrinkwrap_enabled,
                "_validation_version": 3,
            }
        if (
            shrinkwrap_enabled
            and semantic_enabled
            and name in {"semantic", "simplification", "plane_flattening"}
        ):
            key_settings = {**key_settings, "_shrinkwrap_context": 1}
        if (
            name == "simplification"
            and (remeshing_enabled or shrinkwrap_enabled)
            and stairs_enabled
            and str(stage.get("mode", "ratio")) != "tolerance"
        ):
            key_settings = {**key_settings, "_protected_simplification_version": 1}
        if name == "smoothing":
            key_settings = {**key_settings, "_smoothing_version": 1}
        if name == "local_shrinkwrap":
            key_settings = {**key_settings, "_local_shrinkwrap_version": 2}
        if name == "plane_flattening":
            key_settings = {**key_settings, "_plane_flattening_version": 2}
        if post_plane_flattening and name == "plane_flattening":
            key_settings = {**key_settings, "_tolerance_face_protection_version": 1}
        if name == "topology_validation":
            key_settings = {**key_settings, "_topology_validation_version": 2}
            if stage.get("mode") == "repair":
                key_settings = {**key_settings, "_repair_version": 2}
        if name == "simplification" and str(stage.get("mode", "ratio")) == "tolerance":
            key_settings = {
                **key_settings,
                "_tolerance_simplification_version": 2,
                "_meters_per_unit": float(config["scene"]["meters_per_unit"]),
                "_up_axis": config["scene"]["up_axis"],
                **(
                    {
                        "_seam_planes": {
                            axis: planes.tolist() for axis, planes in seam_planes.items()
                        },
                        "_seam_tolerance": seam_tolerance,
                    }
                    if seam_planes
                    else {}
                ),
            }
        stage_key = _postprocess_stage_key(
            previous_key,
            name,
            key_settings,
            config,
            stairs_enabled=stairs_enabled,
            stairs_mode=stairs_mode,
        )
        stage_keys[name] = stage_key
        previous_key = stage_key
    return stage_keys


def _stage_consumes_evidence(name: str, pf_settings: dict) -> bool:
    return name in {"hole_filling", "local_shrinkwrap"} or (
        name == "plane_flattening"
        and any(pf_settings.get(k, False) for k in ("floor", "walls", "ceiling"))
    )


def _try_resume_postprocess_checkpoint(
    enabled_stages: list[tuple[str, Callable[..., Any], dict]],
    checkpoint_root: Path,
    stage_keys: dict[str, str],
    *,
    mesh_source: Callable[[], trimesh.Trimesh] | None,
    reused_stages: list[str] | None,
    stage_metrics: dict[str, dict] | None,
    stage_topology: dict[str, dict[str, int]] | None,
    tolerance_simplification: bool = False,
    semantic_enabled: bool = False,
    expect_sidecar_ref: bool = False,
    log: Callable[..., Any],
) -> tuple[
    int,
    trimesh.Trimesh | None,
    dict[str, dict],
    dict[str, dict[str, int]],
    bool,
    dict[str, str] | None,
    dict[str, Any] | None,
    np.ndarray | None,
    np.ndarray | None,
    np.ndarray | None,
    np.ndarray | None,
]:
    for index in range(len(enabled_stages) - 1, -1, -1):
        name = enabled_stages[index][0]
        checkpoint_path = checkpoint_root / f"postprocess-{name}.npz"
        if not checkpoint_path.exists():
            continue
        loaded = _load_postprocess_stage(checkpoint_path, stage_keys[name])
        if loaded is None:
            continue
        vertices, faces, meta, extras = loaded
        saved_metrics = dict(meta.get("stage_metrics", {}))
        saved_topology = dict(meta.get("stage_topology", {}))
        semantic_face_order_valid = bool(meta.get("semantic_face_order_valid", False))
        semantic_sidecar_ref: dict[str, str] | None = None
        raw_ref = meta.get("semantic_sidecar_ref")
        if isinstance(raw_ref, dict) and "path" in raw_ref and "key" in raw_ref:
            semantic_sidecar_ref = {"path": str(raw_ref["path"]), "key": str(raw_ref["key"])}
        remaining_stages = [stage_name for stage_name, _, _ in enabled_stages[index + 1 :]]
        needs_semantic = (
            semantic_enabled
            and any(stage_name == "semantic" for stage_name, _, _ in enabled_stages[: index + 1])
            and any(
                stage_name in {"plane_flattening", "remeshing", "local_shrinkwrap"}
                or (tolerance_simplification and stage_name == "simplification")
                for stage_name in remaining_stages
            )
        )
        semantic_sidecar: dict[str, Any] | None = None
        if needs_semantic:
            if semantic_sidecar_ref is None:
                if expect_sidecar_ref:
                    log(
                        f"[{name}] semantic sidecar reference missing; "
                        "falling back to earlier checkpoint"
                    )
                    del loaded, vertices, faces, meta, extras
                    continue
            else:
                from .semantic_inference import _load_sidecar

                semantic_sidecar = _load_sidecar(
                    Path(semantic_sidecar_ref["path"]),
                    semantic_sidecar_ref["key"],
                    voxel_field_only=(
                        not semantic_face_order_valid
                        or ("simplification" in remaining_stages and not tolerance_simplification)
                    ),
                )
                if semantic_sidecar is None:
                    log(
                        f"[{name}] semantic sidecar missing "
                        f"({semantic_sidecar_ref['path']}); falling back to earlier checkpoint"
                    )
                    del loaded, vertices, faces, meta, extras
                    continue
        tread_face_mask = (
            np.asarray(extras["tread_face_mask"], dtype=bool)
            if "tread_face_mask" in extras
            else None
        )
        simp_protected_mask = (
            np.asarray(extras["simp_protected_mask"], dtype=bool)
            if "simp_protected_mask" in extras
            else None
        )
        remesh_protected_mask = extras.get("remesh_protected_mask")
        shrinkwrap_protected_mask = (
            np.asarray(extras["shrinkwrap_protected_mask"], dtype=bool)
            if "shrinkwrap_protected_mask" in extras
            else None
        )
        if stage_metrics is not None:
            stage_metrics.update(saved_metrics)
        if stage_topology is not None:
            stage_topology.update(saved_topology)
        result = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
        # Release checkpoint loader references so resuming past a large stage
        # does not pin its arrays for the remainder of the pipeline.
        del loaded, vertices, faces, meta, extras
        gc.collect()
        from .mesh_simplification import _trim_free_heap_pages

        _trim_free_heap_pages()
        if mesh_source is not None:
            # Release the caller's stitched mesh reference when resuming past stitching.
            mesh_source()
        if reused_stages is not None:
            reused_stages.extend(stage_name for stage_name, _, _ in enabled_stages[: index + 1])
        log(f"[{name}] checkpoint reused vertices={len(result.vertices)} faces={len(result.faces)}")
        return (
            index + 1,
            result,
            saved_metrics,
            saved_topology,
            semantic_face_order_valid,
            semantic_sidecar_ref,
            semantic_sidecar,
            tread_face_mask,
            simp_protected_mask,
            remesh_protected_mask,
            shrinkwrap_protected_mask,
        )
    return 0, None, {}, {}, False, None, None, None, None, None, None


def _reproject_device(state: _PipelineState) -> str | None:
    return state.device or (
        str(state.semantic_context["device"])
        if state.semantic_context is not None and state.semantic_context.get("device") is not None
        else None
    )


def _record_stage_metrics(
    name: str,
    metrics: dict,
    saved_metrics: dict[str, dict],
    stage_metrics: dict[str, dict] | None,
) -> None:
    saved_metrics[name] = metrics
    if stage_metrics is not None:
        stage_metrics[name] = metrics


def _run_semantic_stage(state: _PipelineState) -> dict:
    from .semantic_inference import _sidecar_cache_key, run_semantic_inference
    from .stair_flattening import flatten_stairs

    if state.semantic_context is None:
        raise RuntimeError("Semantic postprocessing requires semantic_context with input metadata")
    sidecar_work_dir = state.semantic_context.get("work_dir")
    sidecar_key = (
        _sidecar_cache_key(state.semantic_context, state.semantic_settings, state.result)
        if state.use_checkpoints
        and sidecar_work_dir is not None
        and "source_sha256" in state.semantic_context
        and "up_axis" in state.semantic_context
        and "voxel_size" in state.semantic_context
        else None
    )
    state.semantic_sidecar = run_semantic_inference(
        state.result, state.semantic_settings, state.semantic_context, log=state.log
    )
    if sidecar_work_dir is not None and sidecar_key is not None:
        state.semantic_sidecar_ref = {
            "path": str(Path(sidecar_work_dir) / f"semantic_sidecar_{sidecar_key[:12]}.npz"),
            "key": sidecar_key,
        }
    state.semantic_face_order_valid = True
    metrics = {
        "model": state.semantic_sidecar.get("model"),
        "commit": state.semantic_sidecar.get("commit"),
        "camera_count": state.semantic_sidecar.get("camera_count"),
        "inference_seconds": state.semantic_sidecar.get("inference_seconds"),
        "cache_reused": bool(state.semantic_sidecar.get("cache_reused", False)),
    }
    if state.stairs_enabled and state.stairs_mode == "flatten":
        stair_metrics: dict[str, Any] = {}
        state.result, state.tread_face_mask = flatten_stairs(
            state.result,
            state.semantic_sidecar["labels"],
            state.semantic_sidecar["confidences"],
            positive_up_axis(state.config["scene"]["up_axis"]),
            source_origin=state.source_origin,
            in_place=state.consume_input,
            log=state.log,
            metrics=stair_metrics,
        )
        metrics["stair_flattening"] = stair_metrics
    elif state.stair_replace_enabled:
        from .semantic_inference import STAIRS_ID

        cand_mask = (state.semantic_sidecar["labels"] == STAIRS_ID) & (
            state.semantic_sidecar["confidences"] >= 0.35
        )
        if np.any(cand_mask):
            state.tread_face_mask = np.asarray(cand_mask, dtype=bool)
    if not (
        state.remeshing_enabled
        or state.shrinkwrap_enabled
        or state.tolerance_simplification
        or state.pf_settings["floor"]
        or state.pf_settings["walls"]
        or state.pf_settings["ceiling"]
        or state.stair_replace_enabled
    ):
        state.semantic_sidecar = None
        state.semantic_sidecar_ref = None
        state.semantic_face_order_valid = False
    return metrics


def _run_plane_flattening_stage(
    state: _PipelineState, operation: Callable[..., Any], stage: dict
) -> tuple[dict, bool]:
    metrics: dict = {}
    previous_faces = state.result.faces
    previous_vertex_count = len(state.result.vertices)
    pre_correction_vertices = state.result.vertices if state.remeshing_enabled else None
    face_protection = (
        _FaceProtection(len(previous_faces), state.tread_face_mask)
        if state.post_plane_flattening
        else None
    )
    needs_downstream_semantic = (
        state.remeshing_enabled or state.shrinkwrap_enabled or state.post_plane_flattening
    )
    plane_semantic = None
    if state.semantic_sidecar is not None:
        if (
            state.semantic_face_order_valid
            and "labels" not in state.semantic_sidecar
            and state.semantic_sidecar_ref is not None
        ):
            from .semantic_inference import _load_sidecar

            reloaded = _load_sidecar(
                Path(state.semantic_sidecar_ref["path"]), state.semantic_sidecar_ref["key"]
            )
            if reloaded is not None:
                state.semantic_sidecar = reloaded
        if (
            state.semantic_face_order_valid
            and "labels" in state.semantic_sidecar
            and len(state.result.faces) == len(state.semantic_sidecar["labels"])
        ):
            plane_semantic = state.semantic_sidecar
        else:
            from .semantic_inference import reproject_semantic_labels

            plane_semantic = reproject_semantic_labels(
                state.semantic_sidecar,
                state.result,
                state.config["pipelines"]["reconstruction"]["tsdf"]["voxel_size"],
                device=_reproject_device(state),
                transfer_backend=str(state.semantic_settings.get("transfer_backend", "auto")),
                log=state.log,
            )
            if not needs_downstream_semantic:
                state.semantic_sidecar = None
                gc.collect()
    previous_vertices = state.result.vertices
    state.result = operation(
        state.result,
        stage,
        positive_up_axis(state.config["scene"]["up_axis"]),
        state.config["pipelines"]["reconstruction"]["tsdf"]["voxel_size"],
        log=state.log,
        metrics=metrics,
        evidence=state.evidence,
        source_origin=state.source_origin,
        semantic_data=plane_semantic,
        semantic_settings=state.semantic_settings if plane_semantic is not None else None,
        face_protection=face_protection,
        device=_reproject_device(state),
    )
    plane_semantic = None
    faces_replaced = state.result.faces is not previous_faces
    if face_protection is not None and (
        faces_replaced or state.result.vertices is not previous_vertices
    ):
        state.simp_protected_mask = face_protection.mask
    if face_protection is not None and faces_replaced:
        state.tread_face_mask = None
        state.semantic_face_order_valid = False
    if (
        state.remeshing_enabled
        and pre_correction_vertices is not None
        and (state.result.vertices is not pre_correction_vertices or faces_replaced)
    ):
        old_mask = (
            state.remesh_protected_mask
            if state.remesh_protected_mask is not None
            else state.tread_face_mask
        )
        state.remesh_protected_mask = ~_unchanged_faces(
            pre_correction_vertices, previous_faces, state.result, old_mask
        )
        if not state.post_plane_flattening:
            state.tread_face_mask = None
        state.semantic_face_order_valid = False
    if not needs_downstream_semantic:
        state.semantic_sidecar = None
        state.semantic_sidecar_ref = None
        state.semantic_face_order_valid = False
    if state.source_origin is not None and "floor_replacement" in metrics:
        for plane in metrics["floor_replacement"]["planes"]:
            plane["offset"] -= float(np.dot(state.source_origin, plane["normal"]))
    connectivity_changed = faces_replaced or len(state.result.vertices) != previous_vertex_count
    del previous_faces, pre_correction_vertices, face_protection
    return metrics, connectivity_changed


def _run_simplification_stage(
    state: _PipelineState, operation: Callable[..., Any], stage: dict
) -> dict:
    previous = state.result
    is_tolerance = str(stage.get("mode", "ratio")) == "tolerance"
    # Drop pre-simplification face-level semantic arrays before QEM when
    # voxel_field is available for reprojection (ratio mode only).
    if (
        not is_tolerance
        and state.semantic_sidecar is not None
        and state.semantic_sidecar_ref is not None
        and "voxel_field" in state.semantic_sidecar
        and any(key in state.semantic_sidecar for key in ("labels", "confidences", "views"))
    ):
        for key in ("labels", "confidences", "views"):
            state.semantic_sidecar.pop(key, None)
        gc.collect()
        from .mesh_simplification import _trim_free_heap_pages

        _trim_free_heap_pages()
    metrics: dict = {}
    if is_tolerance:
        simp_semantic = None
        if state.semantic_sidecar is not None:
            if (
                state.semantic_face_order_valid
                and "labels" not in state.semantic_sidecar
                and state.semantic_sidecar_ref is not None
            ):
                from .semantic_inference import _load_sidecar

                reloaded = _load_sidecar(
                    Path(state.semantic_sidecar_ref["path"]), state.semantic_sidecar_ref["key"]
                )
                if reloaded is not None:
                    state.semantic_sidecar = reloaded
            if (
                state.semantic_face_order_valid
                and "labels" in state.semantic_sidecar
                and len(state.result.faces) == len(state.semantic_sidecar["labels"])
            ):
                simp_semantic = state.semantic_sidecar
            elif not state.semantic_face_order_valid:
                from .semantic_inference import _load_sidecar, reproject_semantic_labels

                source_sidecar = state.semantic_sidecar
                if "voxel_field" not in source_sidecar and state.semantic_sidecar_ref is not None:
                    reloaded = _load_sidecar(
                        Path(state.semantic_sidecar_ref["path"]),
                        state.semantic_sidecar_ref["key"],
                        voxel_field_only=True,
                    )
                    if reloaded is not None:
                        source_sidecar = reloaded
                if "voxel_field" in source_sidecar:
                    simp_semantic = reproject_semantic_labels(
                        source_sidecar,
                        state.result,
                        state.config["pipelines"]["reconstruction"]["tsdf"]["voxel_size"],
                        device=_reproject_device(state),
                        transfer_backend=str(
                            state.semantic_settings.get("transfer_backend", "auto")
                        ),
                        log=state.log,
                    )
        active_protected_mask = (
            state.simp_protected_mask
            if state.simp_protected_mask is not None
            else state.tread_face_mask
        )
        if active_protected_mask is not None and len(active_protected_mask) != len(
            state.result.faces
        ):
            active_protected_mask = None
        state.result = operation(
            state.result,
            stage,
            scratch_dir=state.scratch_dir,
            log=state.log,
            metrics=metrics,
            meters_per_unit=float(state.config["scene"]["meters_per_unit"]),
            up_axis=positive_up_axis(state.config["scene"]["up_axis"]),
            voxel_size=float(state.config["pipelines"]["reconstruction"]["tsdf"]["voxel_size"]),
            semantic_data=simp_semantic,
            protected_face_mask=active_protected_mask,
            seam_planes=state.seam_planes,
            seam_tolerance=state.seam_tolerance,
        )
        simp_semantic = None
        state.simp_protected_mask = None
        if (
            state.post_plane_flattening
            and not state.remeshing_enabled
            and not state.shrinkwrap_enabled
        ):
            state.semantic_sidecar = None
            state.semantic_sidecar_ref = None
            state.semantic_face_order_valid = False
    elif state.tread_face_mask is not None and np.any(state.tread_face_mask):
        state.result = _simplify_with_protected_faces(
            state.result,
            stage,
            state.tread_face_mask,
            scratch_dir=state.scratch_dir,
            consume_input=state.scratch_dir is not None,
            log=state.log,
            metrics=metrics,
        )
    elif state.scratch_dir is not None:
        state.result = operation(
            state.result, stage, scratch_dir=state.scratch_dir, log=state.log, metrics=metrics
        )
    else:
        state.result = operation(state.result, stage, log=state.log, metrics=metrics)
    if state.result is not previous:
        state.semantic_face_order_valid = False
        if state.semantic_sidecar is not None and "voxel_field" in state.semantic_sidecar:
            for key in ("labels", "confidences", "views"):
                state.semantic_sidecar.pop(key, None)
    protected_merge_tail = (
        not is_tolerance
        and state.result is not previous
        and not metrics.get("kept_input")
        and int(metrics.get("protected_faces", 0)) > 0
        and state.remesh_protected_mask is None
    )
    if protected_merge_tail:
        # _merge appends the held-out part after the simplified part.
        # Handle this before inspecting previous.faces, which consume_input clears.
        tail_mask = np.zeros(len(state.result.faces), dtype=bool)
        tail_count = min(int(metrics["protected_faces"]), len(state.result.faces))
        if tail_count > 0:
            tail_mask[-tail_count:] = True
        if state.remeshing_enabled:
            state.remesh_protected_mask = tail_mask
        elif state.shrinkwrap_enabled:
            state.shrinkwrap_protected_mask = tail_mask
    else:
        if (
            state.shrinkwrap_enabled
            and state.tread_face_mask is not None
            and len(state.tread_face_mask) == len(state.result.faces)
        ):
            state.shrinkwrap_protected_mask = state.tread_face_mask
        source_remesh_mask = (
            state.remesh_protected_mask
            if state.remesh_protected_mask is not None
            and len(state.remesh_protected_mask) == len(previous.faces)
            else None
        )
        if state.tread_face_mask is not None and len(state.tread_face_mask) == len(previous.faces):
            source_remesh_mask = (
                state.tread_face_mask
                if source_remesh_mask is None
                else (source_remesh_mask | state.tread_face_mask)
            )
        if state.shrinkwrap_enabled and not state.remeshing_enabled:
            sw_source_mask = source_remesh_mask
            if sw_source_mask is None and state.shrinkwrap_protected_mask is not None:
                if len(state.shrinkwrap_protected_mask) == len(previous.faces):
                    sw_source_mask = state.shrinkwrap_protected_mask
            if sw_source_mask is not None:
                if not np.any(sw_source_mask):
                    state.shrinkwrap_protected_mask = np.zeros(len(state.result.faces), dtype=bool)
                elif state.result is previous:
                    state.shrinkwrap_protected_mask = sw_source_mask
                else:
                    state.shrinkwrap_protected_mask = _unchanged_faces(
                        previous.vertices, previous.faces, state.result, ~sw_source_mask
                    )
            elif state.shrinkwrap_protected_mask is not None and len(
                state.shrinkwrap_protected_mask
            ) != len(state.result.faces):
                state.log(
                    "local shrinkwrap protection mask face count is stale after simplification; "
                    f"dropping the mask ({len(state.shrinkwrap_protected_mask)} != {len(state.result.faces)})"
                )
                state.shrinkwrap_protected_mask = None
        if state.remeshing_enabled and source_remesh_mask is not None:
            if not np.any(source_remesh_mask):
                state.remesh_protected_mask = np.zeros(len(state.result.faces), dtype=bool)
            elif state.result is previous:
                state.remesh_protected_mask = source_remesh_mask
            else:
                state.remesh_protected_mask = _unchanged_faces(
                    previous.vertices, previous.faces, state.result, ~source_remesh_mask
                )
        elif (
            state.remeshing_enabled
            and state.remesh_protected_mask is not None
            and len(state.remesh_protected_mask) != len(state.result.faces)
        ):
            state.log(
                "remeshing protection mask face count is stale after simplification; "
                f"dropping the mask ({len(state.remesh_protected_mask)} != {len(state.result.faces)})"
            )
            state.remesh_protected_mask = None
    state.tread_face_mask = None
    return metrics


def _run_remeshing_stage(
    state: _PipelineState, operation: Callable[..., Any], stage: dict
) -> tuple[dict, bool]:
    previous = state.result
    metrics: dict = {}
    labels = None
    if state.semantic_sidecar is not None:
        if state.semantic_face_order_valid and "labels" in state.semantic_sidecar:
            labels = state.semantic_sidecar["labels"]
        else:
            from .semantic_inference import reproject_semantic_labels

            labels = reproject_semantic_labels(
                state.semantic_sidecar,
                state.result,
                state.config["pipelines"]["reconstruction"]["tsdf"]["voxel_size"],
                device=_reproject_device(state),
                transfer_backend=str(state.semantic_settings.get("transfer_backend", "auto")),
                log=state.log,
            )["labels"]
    if state.remesh_protected_mask is None:
        state.remesh_protected_mask = state.tread_face_mask
    if state.remesh_protected_mask is not None and len(state.remesh_protected_mask) != len(
        state.result.faces
    ):
        state.log(
            "remeshing protection mask face count is stale; dropping the mask "
            f"({len(state.remesh_protected_mask)} != {len(state.result.faces)})"
        )
        state.remesh_protected_mask = None
    state.result = operation(
        state.result,
        stage,
        protected_face_mask=state.remesh_protected_mask,
        semantic_labels=labels,
        seam_planes=state.seam_planes,
        seam_tolerance=state.seam_tolerance,
        validation_voxel_size=state.config["pipelines"]["reconstruction"]["tsdf"]["voxel_size"],
        log=state.log,
        metrics=metrics,
    )
    connectivity_changed = state.result is not previous
    if state.shrinkwrap_enabled:
        if connectivity_changed and state.remesh_protected_mask is not None:
            state.remesh_protected_mask = _unchanged_faces(
                previous.vertices, previous.faces, state.result, ~state.remesh_protected_mask
            )
        if connectivity_changed:
            state.semantic_face_order_valid = False
    else:
        state.semantic_sidecar = None
        state.semantic_sidecar_ref = None
        state.semantic_face_order_valid = False
        state.remesh_protected_mask = None
    state.tread_face_mask = None
    return metrics, connectivity_changed


def _run_local_shrinkwrap_stage(
    state: _PipelineState, operation: Callable[..., Any], stage: dict
) -> tuple[dict, bool]:
    previous = state.result
    metrics: dict = {}
    sw_semantic = None
    if state.semantic_sidecar is not None:
        if (
            state.semantic_face_order_valid
            and "labels" in state.semantic_sidecar
            and len(state.semantic_sidecar["labels"]) == len(state.result.faces)
        ):
            sw_semantic = state.semantic_sidecar
        else:
            from .semantic_inference import _load_sidecar, reproject_semantic_labels

            source_sidecar = state.semantic_sidecar
            if "voxel_field" not in source_sidecar and state.semantic_sidecar_ref is not None:
                reloaded = _load_sidecar(
                    Path(state.semantic_sidecar_ref["path"]),
                    state.semantic_sidecar_ref["key"],
                    voxel_field_only=True,
                )
                if reloaded is not None:
                    source_sidecar = reloaded
            if "voxel_field" in source_sidecar or "face_centroids" in source_sidecar:
                sw_semantic = reproject_semantic_labels(
                    source_sidecar,
                    state.result,
                    state.config["pipelines"]["reconstruction"]["tsdf"]["voxel_size"],
                    device=_reproject_device(state),
                    transfer_backend=str(state.semantic_settings.get("transfer_backend", "auto")),
                    log=state.log,
                )
    if state.remeshing_enabled:
        sw_protected = state.remesh_protected_mask
        if sw_protected is not None and len(sw_protected) != len(state.result.faces):
            state.log(
                "local shrinkwrap protection mask face count is stale; dropping the mask "
                f"({len(sw_protected)} != {len(state.result.faces)})"
            )
            sw_protected = None
    else:
        sw_protected = state.shrinkwrap_protected_mask
        if sw_protected is not None and len(sw_protected) != len(state.result.faces):
            state.log(
                "local shrinkwrap protection mask face count is stale; dropping the mask "
                f"({len(sw_protected)} != {len(state.result.faces)})"
            )
            sw_protected = None
        if sw_protected is None:
            for candidate_mask in (state.remesh_protected_mask, state.tread_face_mask):
                if candidate_mask is not None and len(candidate_mask) == len(state.result.faces):
                    sw_protected = candidate_mask
                    break
    state.result = operation(
        state.result,
        stage,
        voxel_size=state.config["pipelines"]["reconstruction"]["tsdf"]["voxel_size"],
        source_origin=state.source_origin,
        evidence=state.evidence,
        semantic_data=sw_semantic,
        protected_face_mask=sw_protected,
        log=state.log,
        metrics=metrics,
    )
    state.semantic_sidecar = None
    state.semantic_sidecar_ref = None
    state.semantic_face_order_valid = False
    state.remesh_protected_mask = None
    state.shrinkwrap_semantic = None
    state.shrinkwrap_protected_mask = None
    state.evidence = None
    return metrics, state.result is not previous


def _save_stage_checkpoint(
    checkpoint_root: Path,
    name: str,
    stage_key: str,
    state: _PipelineState,
    saved_metrics: dict[str, dict],
    saved_topology: dict[str, dict[str, int]],
) -> None:
    checkpoint_root.mkdir(parents=True, exist_ok=True)
    extra_arrays = {}
    if state.tread_face_mask is not None:
        extra_arrays["tread_face_mask"] = state.tread_face_mask
    if state.simp_protected_mask is not None:
        extra_arrays["simp_protected_mask"] = state.simp_protected_mask
    if state.remesh_protected_mask is not None:
        extra_arrays["remesh_protected_mask"] = state.remesh_protected_mask
    if state.shrinkwrap_protected_mask is not None:
        extra_arrays["shrinkwrap_protected_mask"] = state.shrinkwrap_protected_mask
    checkpoint_meta = {
        "stage_metrics": saved_metrics,
        "stage_topology": saved_topology,
        "semantic_face_order_valid": state.semantic_face_order_valid,
        "semantic_sidecar_ref": state.semantic_sidecar_ref,
    }
    _save_postprocess_stage(
        checkpoint_root / f"postprocess-{name}.npz",
        stage_key,
        state.result.vertices,
        state.result.faces,
        checkpoint_meta,
        extra_arrays=extra_arrays or None,
    )


def apply_pipeline(
    mesh: trimesh.Trimesh | None,
    config: dict,
    *,
    log=log_message,
    stage_changed: Callable[[str], None] | None = None,
    stage_completed: Callable[[str, trimesh.Trimesh], None] | None = None,
    scratch_dir: str | Path | None = None,
    checkpoint_dir: str | Path | None = None,
    checkpoint_base_key: str | None = None,
    reused_stages: list[str] | None = None,
    stage_elapsed_seconds: dict[str, float] | None = None,
    stage_metrics: dict[str, dict] | None = None,
    stage_topology: dict[str, dict[str, int]] | None = None,
    topology_elapsed_seconds: dict[str, float] | None = None,
    mesh_source: Callable[[], trimesh.Trimesh] | None = None,
    source_origin: np.ndarray | None = None,
    evidence: dict | None = None,
    evidence_source: Callable[[], dict | None] | None = None,
    profiler: RunProfiler | None = None,
    semantic_context: dict | None = None,
    seam_planes: dict[int, np.ndarray] | None = None,
    seam_tolerance: float = 1e-6,
    device: str | None = None,
) -> trimesh.Trimesh:
    settings = config["pipelines"]["mesh_postprocess"]
    pf_settings = settings["plane_flattening"]
    semantic_settings = pf_settings.get("semantic", {"enabled": False})
    semantic_enabled = bool(semantic_settings.get("enabled", False))
    stairs_enabled = bool(pf_settings.get("stairs", False))
    stairs_mode = str(pf_settings.get("stairs_mode", "flatten"))
    stair_replace_enabled = stairs_enabled and stairs_mode == "replace"
    remeshing_enabled = bool(settings.get("remeshing", {}).get("enabled", False))
    shrinkwrap_enabled = bool(settings.get("local_shrinkwrap", {}).get("enabled", False))
    simplification_settings = settings.get("simplification", {})
    tolerance_simplification = bool(
        simplification_settings.get("enabled", False)
        and str(simplification_settings.get("mode", "ratio")) == "tolerance"
    )
    pf_enabled = bool(
        pf_settings["floor"]
        or pf_settings["walls"]
        or pf_settings["ceiling"]
        or stair_replace_enabled
    )
    post_plane_flattening = bool(
        tolerance_simplification
        and pf_enabled
        and simplification_settings.get("tolerance", {}).get("post_plane_flattening", True)
    )
    if mesh_source is None and mesh is None:
        raise ValueError("mesh is required when mesh_source is not provided")
    if mesh_source is not None and mesh is not None:
        raise ValueError("mesh and mesh_source cannot both be provided")
    if evidence is not None and evidence_source is not None:
        raise ValueError("evidence and evidence_source cannot both be provided")

    enabled_stages = _select_enabled_stages(
        settings,
        semantic_settings,
        semantic_enabled=semantic_enabled,
        post_plane_flattening=post_plane_flattening,
    )
    use_checkpoints = checkpoint_dir is not None and checkpoint_base_key is not None
    checkpoint_root = (
        Path(checkpoint_dir) if use_checkpoints and checkpoint_dir is not None else None
    )
    stage_keys = (
        _compute_postprocess_stage_keys(
            enabled_stages,
            checkpoint_base_key,
            config,
            remeshing_enabled=remeshing_enabled,
            post_plane_flattening=post_plane_flattening,
            shrinkwrap_enabled=shrinkwrap_enabled,
            semantic_enabled=semantic_enabled,
            stairs_enabled=stairs_enabled,
            stairs_mode=stairs_mode,
            seam_planes=seam_planes,
            seam_tolerance=seam_tolerance,
        )
        if use_checkpoints and checkpoint_base_key is not None
        else {}
    )

    start_index = 0
    result: trimesh.Trimesh | None = None
    saved_metrics: dict[str, dict] = {}
    saved_topology: dict[str, dict[str, int]] = {}
    semantic_face_order_valid = False
    semantic_sidecar_ref: dict[str, str] | None = None
    semantic_sidecar: dict[str, Any] | None = None
    tread_face_mask: np.ndarray | None = None
    simp_protected_mask: np.ndarray | None = None
    remesh_protected_mask: np.ndarray | None = None
    shrinkwrap_protected_mask: np.ndarray | None = None
    if use_checkpoints and checkpoint_root is not None and stage_completed is None:
        (
            start_index,
            result,
            saved_metrics,
            saved_topology,
            semantic_face_order_valid,
            semantic_sidecar_ref,
            semantic_sidecar,
            tread_face_mask,
            simp_protected_mask,
            remesh_protected_mask,
            shrinkwrap_protected_mask,
        ) = _try_resume_postprocess_checkpoint(
            enabled_stages,
            checkpoint_root,
            stage_keys,
            mesh_source=mesh_source,
            reused_stages=reused_stages,
            stage_metrics=stage_metrics,
            stage_topology=stage_topology,
            tolerance_simplification=tolerance_simplification,
            semantic_enabled=semantic_enabled,
            expect_sidecar_ref=(
                semantic_context is not None
                and semantic_context.get("work_dir") is not None
                and "source_sha256" in semantic_context
                and "up_axis" in semantic_context
                and "voxel_size" in semantic_context
            ),
            log=log,
        )

    if result is None:
        result = mesh_source() if mesh_source is not None else mesh
    assert result is not None

    needs_evidence = any(
        _stage_consumes_evidence(stage_name, pf_settings)
        for stage_name, _, _ in enabled_stages[start_index:]
    )
    active_evidence = (
        (evidence_source() if evidence_source is not None else evidence) if needs_evidence else None
    )
    evidence = None
    evidence_source = None

    state = _PipelineState(
        result=result,
        config=config,
        settings=settings,
        pf_settings=pf_settings,
        semantic_settings=semantic_settings,
        stairs_enabled=stairs_enabled,
        stairs_mode=stairs_mode,
        stair_replace_enabled=stair_replace_enabled,
        remeshing_enabled=remeshing_enabled,
        shrinkwrap_enabled=shrinkwrap_enabled,
        tolerance_simplification=tolerance_simplification,
        post_plane_flattening=post_plane_flattening,
        use_checkpoints=use_checkpoints,
        consume_input=mesh_source is not None,
        log=log,
        scratch_dir=scratch_dir,
        source_origin=source_origin,
        evidence=active_evidence,
        semantic_context=semantic_context,
        seam_planes=seam_planes,
        seam_tolerance=seam_tolerance,
        device=device,
        semantic_sidecar=semantic_sidecar,
        semantic_sidecar_ref=semantic_sidecar_ref,
        semantic_face_order_valid=semantic_face_order_valid,
        tread_face_mask=tread_face_mask,
        remesh_protected_mask=remesh_protected_mask,
        simp_protected_mask=simp_protected_mask,
        shrinkwrap_protected_mask=shrinkwrap_protected_mask,
    )
    del result, active_evidence, semantic_sidecar

    topology = (
        stage_topology.get(enabled_stages[start_index - 1][0])
        if stage_topology is not None and start_index > 0
        else (stage_topology.get("stitched") if stage_topology is not None else None)
    )
    for offset, (name, operation, stage) in enumerate(
        enabled_stages[start_index:], start=start_index
    ):
        if stage_changed is not None:
            stage_changed(name)
        if profiler is not None:
            profiler.set_stage(f"postprocess_{name}")
            profiler.buffers(
                input_vertices=state.result.vertices.nbytes,
                input_faces=state.result.faces.nbytes,
            )
        log(f"[{name}] started")
        stage_started = time.perf_counter()
        previous = state.result
        connectivity_changed = False
        try:
            if name == "semantic":
                metrics = _run_semantic_stage(state)
                _record_stage_metrics(name, metrics, saved_metrics, stage_metrics)
            elif name == "hole_filling":
                metrics = {}
                state.result = operation(
                    state.result, stage, log=log, evidence=state.evidence, metrics=metrics
                )
                shifted_metrics = _shift_hole_fill_locations(metrics, source_origin)
                _record_stage_metrics(name, shifted_metrics, saved_metrics, stage_metrics)
            elif name == "smoothing":
                state.result = operation(
                    state.result,
                    stage,
                    source_origin=source_origin,
                    consume_input=state.consume_input,
                    device=_reproject_device(state),
                    log=log,
                )
            elif name == "plane_flattening":
                metrics, connectivity_changed = _run_plane_flattening_stage(state, operation, stage)
                _record_stage_metrics(name, metrics, saved_metrics, stage_metrics)
            elif name == "simplification":
                metrics = _run_simplification_stage(state, operation, stage)
                _record_stage_metrics(name, metrics, saved_metrics, stage_metrics)
            elif name == "cleaning":
                state.result = operation(
                    state.result, stage, consume_input=state.consume_input, log=log
                )
            elif name == "remeshing":
                metrics, connectivity_changed = _run_remeshing_stage(state, operation, stage)
                _record_stage_metrics(name, metrics, saved_metrics, stage_metrics)
            elif name == "local_shrinkwrap":
                metrics, connectivity_changed = _run_local_shrinkwrap_stage(state, operation, stage)
                _record_stage_metrics(name, metrics, saved_metrics, stage_metrics)
            elif name == "topology_validation":
                metrics = {}
                state.result = operation(
                    state.result,
                    stage,
                    voxel_size=config["pipelines"]["reconstruction"]["tsdf"]["voxel_size"],
                    source_origin=source_origin,
                    log=log,
                    metrics=metrics,
                )
                _record_stage_metrics(name, metrics, saved_metrics, stage_metrics)
                connectivity_changed = state.result is not previous
            else:
                state.result = operation(state.result, stage)
        finally:
            if stage_elapsed_seconds is not None:
                stage_elapsed_seconds[name] = time.perf_counter() - stage_started
        if stage_completed is not None:
            stage_completed(name, state.result)
        replaced = state.result is not previous
        if profiler is not None and replaced:
            profiler.buffers(
                retained_input_vertices=previous.vertices.nbytes,
                retained_input_faces=previous.faces.nbytes,
                output_vertices=state.result.vertices.nbytes,
                output_faces=state.result.faces.nbytes,
            )
        if replaced:
            if profiler is not None:
                profiler.set_stage(f"postprocess_{name}_cleanup")
            from .mesh_simplification import _trim_free_heap_pages

            del previous
            gc.collect()
            _trim_free_heap_pages()
        if state.evidence is not None and not any(
            _stage_consumes_evidence(stage_name, pf_settings)
            for stage_name, _, _ in enabled_stages[offset + 1 :]
        ):
            state.evidence = None
        if stage_topology is not None:
            if profiler is not None:
                profiler.set_stage(f"postprocess_{name}_topology")
            topology_started = time.perf_counter() if topology_elapsed_seconds is not None else 0.0
            if (
                topology is None
                or connectivity_changed
                or (replaced and name not in {"smoothing", "semantic"})
            ):
                topology = edge_topology_counts(state.result.faces, len(state.result.vertices))
            saved_topology[name] = topology
            stage_topology[name] = topology
            if topology_elapsed_seconds is not None:
                topology_elapsed_seconds[name] = (
                    topology_elapsed_seconds.get(name, 0.0) + time.perf_counter() - topology_started
                )
        if use_checkpoints and checkpoint_root is not None:
            _save_stage_checkpoint(
                checkpoint_root, name, stage_keys[name], state, saved_metrics, saved_topology
            )
        log(
            f"[{name}] completed vertices={len(state.result.vertices)} "
            f"faces={len(state.result.faces)}"
        )
    return state.result
