"""Standalone mesh stages and the postprocessing pipeline."""

from __future__ import annotations

import gc
import hashlib
import json
import time
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import trimesh

from .checkpoints import _load_postprocess_stage, _save_postprocess_stage
from .console import log as log_message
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
        payload["stairs_enabled"] = bool(stairs_enabled)
        if stairs_mode != "flatten":
            payload["stairs_mode"] = stairs_mode
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()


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
    semantic_sidecar: dict[str, Any] | None = None
    semantic_sidecar_ref: dict[str, str] | None = None
    semantic_face_order_valid = False
    tread_face_mask: np.ndarray | None = None
    remeshing_enabled = bool(settings.get("remeshing", {}).get("enabled", False))
    remesh_protected_mask: np.ndarray | None = None
    shrinkwrap_enabled = bool(settings.get("local_shrinkwrap", {}).get("enabled", False))
    shrinkwrap_semantic: dict[str, Any] | None = None
    shrinkwrap_protected_mask: np.ndarray | None = None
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
    simp_protected_mask: np.ndarray | None = None
    if mesh_source is None and mesh is None:
        raise ValueError("mesh is required when mesh_source is not provided")
    if mesh_source is not None and mesh is not None:
        raise ValueError("mesh and mesh_source cannot both be provided")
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

    use_checkpoints = checkpoint_dir is not None and checkpoint_base_key is not None
    checkpoint_root = (
        Path(checkpoint_dir) if use_checkpoints and checkpoint_dir is not None else None
    )
    stage_keys: dict[str, str] = {}
    if use_checkpoints and checkpoint_base_key is not None:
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
                    "_validation_version": 1,
                }
            if post_plane_flattening and name == "plane_flattening":
                key_settings = {**key_settings, "_tolerance_face_protection_version": 1}
            if name == "topology_validation" and stage.get("mode") == "repair":
                key_settings = {**key_settings, "_repair_version": 1}
            if name == "simplification" and str(stage.get("mode", "ratio")) == "tolerance":
                key_settings = {
                    **key_settings,
                    "_meters_per_unit": float(config["scene"]["meters_per_unit"]),
                    "_up_axis": config["scene"]["up_axis"],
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

    start_index = 0
    result: trimesh.Trimesh | None = None
    saved_metrics: dict[str, dict] = {}
    saved_topology: dict[str, dict[str, int]] = {}
    if use_checkpoints and checkpoint_root is not None and stage_completed is None:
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
            raw_ref = meta.get("semantic_sidecar_ref")
            if isinstance(raw_ref, dict) and "path" in raw_ref and "key" in raw_ref:
                semantic_sidecar_ref = {"path": str(raw_ref["path"]), "key": str(raw_ref["key"])}
            if "tread_face_mask" in extras:
                tread_face_mask = np.asarray(extras["tread_face_mask"], dtype=bool)
            if "simp_protected_mask" in extras:
                simp_protected_mask = np.asarray(extras["simp_protected_mask"], dtype=bool)
            remesh_protected_mask = extras.get("remesh_protected_mask")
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
            log(
                f"[{name}] checkpoint reused vertices={len(result.vertices)} faces={len(result.faces)}"
            )
            start_index = index + 1
            break

    if result is None:
        result = mesh_source() if mesh_source is not None else mesh
    assert result is not None

    # Restore cached semantic evidence for the next geometry stage that needs it.
    if (
        start_index > 0
        and semantic_sidecar_ref is not None
        and any(
            name in {"plane_flattening", "remeshing"}
            or (tolerance_simplification and name == "simplification")
            or (remeshing_enabled and name == "local_shrinkwrap")
            for name, _, _ in enabled_stages[start_index:]
        )
    ):
        from .semantic_inference import _load_sidecar

        remaining_stages = [name for name, _, _ in enabled_stages[start_index:]]
        semantic_sidecar = _load_sidecar(
            Path(semantic_sidecar_ref["path"]),
            semantic_sidecar_ref["key"],
            voxel_field_only=(
                not semantic_face_order_valid
                or ("simplification" in remaining_stages and not tolerance_simplification)
            ),
        )
        if semantic_sidecar is None:
            raise RuntimeError(
                "Semantic sidecar cache missing for resumed postprocessing checkpoint: "
                f"{semantic_sidecar_ref['path']}"
            )

    topology = (
        stage_topology.get(enabled_stages[start_index - 1][0])
        if stage_topology is not None and start_index > 0
        else (stage_topology.get("stitched") if stage_topology is not None else None)
    )
    for name, operation, stage in enabled_stages[start_index:]:
        if stage_changed is not None:
            stage_changed(name)
        if profiler is not None:
            profiler.set_stage(f"postprocess_{name}")
            profiler.buffers(input_vertices=result.vertices.nbytes, input_faces=result.faces.nbytes)
        log(f"[{name}] started")
        stage_started = time.perf_counter()
        previous = result
        connectivity_changed = False
        try:
            if name == "semantic":
                from .semantic_inference import _sidecar_cache_key, run_semantic_inference
                from .stair_flattening import flatten_stairs

                if semantic_context is None:
                    raise RuntimeError(
                        "Semantic postprocessing requires semantic_context with input metadata"
                    )
                sidecar_work_dir = semantic_context.get("work_dir")
                sidecar_key = (
                    _sidecar_cache_key(semantic_context, semantic_settings, result)
                    if use_checkpoints
                    and sidecar_work_dir is not None
                    and "source_sha256" in semantic_context
                    and "up_axis" in semantic_context
                    and "voxel_size" in semantic_context
                    else None
                )
                semantic_sidecar = run_semantic_inference(
                    result, semantic_settings, semantic_context, log=log
                )
                if sidecar_work_dir is not None and sidecar_key is not None:
                    semantic_sidecar_ref = {
                        "path": str(
                            Path(sidecar_work_dir) / f"semantic_sidecar_{sidecar_key[:12]}.npz"
                        ),
                        "key": sidecar_key,
                    }
                semantic_face_order_valid = True
                metrics = {
                    "model": semantic_sidecar.get("model"),
                    "commit": semantic_sidecar.get("commit"),
                    "camera_count": semantic_sidecar.get("camera_count"),
                    "inference_seconds": semantic_sidecar.get("inference_seconds"),
                    "cache_reused": bool(semantic_sidecar.get("cache_reused", False)),
                }
                if stairs_enabled and stairs_mode == "flatten":
                    stair_metrics: dict[str, Any] = {}
                    result, tread_face_mask = flatten_stairs(
                        result,
                        semantic_sidecar["labels"],
                        semantic_sidecar["confidences"],
                        config["scene"]["up_axis"],
                        source_origin=source_origin,
                        in_place=mesh_source is not None,
                        log=log,
                        metrics=stair_metrics,
                    )
                    metrics["stair_flattening"] = stair_metrics
                elif stair_replace_enabled:
                    from .semantic_inference import STAIRS_ID

                    cand_mask = (semantic_sidecar["labels"] == STAIRS_ID) & (
                        semantic_sidecar["confidences"] >= 0.35
                    )
                    if np.any(cand_mask):
                        tread_face_mask = np.asarray(cand_mask, dtype=bool)
                saved_metrics[name] = metrics
                if stage_metrics is not None:
                    stage_metrics[name] = metrics
                if not (
                    remeshing_enabled
                    or tolerance_simplification
                    or pf_settings["floor"]
                    or pf_settings["walls"]
                    or pf_settings["ceiling"]
                    or stair_replace_enabled
                ):
                    semantic_sidecar = None
                    semantic_sidecar_ref = None
                    semantic_face_order_valid = False
            elif name == "hole_filling":
                metrics = {}
                result = operation(result, stage, log=log, evidence=evidence, metrics=metrics)
                shifted_metrics = _shift_hole_fill_locations(metrics, source_origin)
                saved_metrics[name] = shifted_metrics
                if stage_metrics is not None:
                    stage_metrics[name] = shifted_metrics
            elif name == "smoothing":
                smoothing_device = device or (
                    str(semantic_context["device"])
                    if semantic_context is not None and semantic_context.get("device") is not None
                    else None
                )
                result = operation(
                    result,
                    stage,
                    source_origin=source_origin,
                    consume_input=mesh_source is not None,
                    device=smoothing_device,
                    log=log,
                )
            elif name == "plane_flattening":
                metrics = {}
                previous_faces = result.faces
                previous_vertex_count = len(result.vertices)
                pre_correction_vertices = result.vertices if remeshing_enabled else None
                face_protection = (
                    _FaceProtection(len(previous_faces), tread_face_mask)
                    if post_plane_flattening
                    else None
                )
                plane_semantic = None
                if semantic_sidecar is not None:
                    if (
                        semantic_face_order_valid
                        and "labels" not in semantic_sidecar
                        and semantic_sidecar_ref is not None
                    ):
                        from .semantic_inference import _load_sidecar

                        reloaded = _load_sidecar(
                            Path(semantic_sidecar_ref["path"]), semantic_sidecar_ref["key"]
                        )
                        if reloaded is not None:
                            semantic_sidecar = reloaded
                    if (
                        semantic_face_order_valid
                        and "labels" in semantic_sidecar
                        and len(result.faces) == len(semantic_sidecar["labels"])
                    ):
                        plane_semantic = semantic_sidecar
                    else:
                        from .semantic_inference import reproject_semantic_labels

                        reproject_device = device or (
                            str(semantic_context["device"])
                            if semantic_context is not None
                            and semantic_context.get("device") is not None
                            else None
                        )
                        plane_semantic = reproject_semantic_labels(
                            semantic_sidecar,
                            result,
                            config["pipelines"]["reconstruction"]["tsdf"]["voxel_size"],
                            device=reproject_device,
                            transfer_backend=str(semantic_settings.get("transfer_backend", "auto")),
                            log=log,
                        )
                        if not remeshing_enabled and not post_plane_flattening:
                            semantic_sidecar = None
                            gc.collect()
                result = operation(
                    result,
                    stage,
                    config["scene"]["up_axis"],
                    config["pipelines"]["reconstruction"]["tsdf"]["voxel_size"],
                    log=log,
                    metrics=metrics,
                    evidence=evidence,
                    source_origin=source_origin,
                    semantic_data=plane_semantic,
                    semantic_settings=semantic_settings if plane_semantic is not None else None,
                    face_protection=face_protection,
                )
                plane_semantic = None
                if shrinkwrap_enabled and semantic_sidecar is not None:
                    shrinkwrap_semantic = semantic_sidecar
                faces_replaced = result.faces is not previous_faces
                if face_protection is not None and faces_replaced:
                    simp_protected_mask = face_protection.mask
                    tread_face_mask = None
                    semantic_face_order_valid = False
                if (
                    remeshing_enabled
                    and pre_correction_vertices is not None
                    and (result.vertices is not pre_correction_vertices or faces_replaced)
                ):
                    old_mask = remesh_protected_mask
                    if old_mask is None:
                        old_mask = tread_face_mask
                    remesh_protected_mask = ~_unchanged_faces(
                        pre_correction_vertices, previous_faces, result, old_mask
                    )
                    if not post_plane_flattening:
                        tread_face_mask = None
                    semantic_face_order_valid = False
                if not remeshing_enabled and not post_plane_flattening:
                    semantic_sidecar = None
                    semantic_sidecar_ref = None
                    semantic_face_order_valid = False
                if source_origin is not None and "floor_replacement" in metrics:
                    for plane in metrics["floor_replacement"]["planes"]:
                        plane["offset"] -= float(np.dot(source_origin, plane["normal"]))
                saved_metrics[name] = metrics
                if stage_metrics is not None:
                    stage_metrics[name] = metrics
                connectivity_changed = (
                    faces_replaced or len(result.vertices) != previous_vertex_count
                )
                del previous_faces, pre_correction_vertices, face_protection
            elif name == "simplification":
                is_tolerance = str(stage.get("mode", "ratio")) == "tolerance"
                # Drop pre-simplification face-level semantic arrays before QEM when
                # voxel_field is available for reprojection (ratio mode only).
                if (
                    not is_tolerance
                    and semantic_sidecar is not None
                    and semantic_sidecar_ref is not None
                    and "voxel_field" in semantic_sidecar
                    and any(key in semantic_sidecar for key in ("labels", "confidences", "views"))
                ):
                    for key in ("labels", "confidences", "views"):
                        semantic_sidecar.pop(key, None)
                    gc.collect()
                    from .mesh_simplification import _trim_free_heap_pages

                    _trim_free_heap_pages()
                metrics = {}
                if is_tolerance:
                    simp_semantic = None
                    if semantic_sidecar is not None:
                        if (
                            semantic_face_order_valid
                            and "labels" not in semantic_sidecar
                            and semantic_sidecar_ref is not None
                        ):
                            from .semantic_inference import _load_sidecar

                            reloaded = _load_sidecar(
                                Path(semantic_sidecar_ref["path"]), semantic_sidecar_ref["key"]
                            )
                            if reloaded is not None:
                                semantic_sidecar = reloaded
                        if (
                            semantic_face_order_valid
                            and "labels" in semantic_sidecar
                            and len(result.faces) == len(semantic_sidecar["labels"])
                        ):
                            simp_semantic = semantic_sidecar
                        elif not semantic_face_order_valid:
                            from .semantic_inference import _load_sidecar, reproject_semantic_labels

                            source_sidecar = semantic_sidecar
                            if (
                                "voxel_field" not in source_sidecar
                                and semantic_sidecar_ref is not None
                            ):
                                reloaded = _load_sidecar(
                                    Path(semantic_sidecar_ref["path"]),
                                    semantic_sidecar_ref["key"],
                                    voxel_field_only=True,
                                )
                                if reloaded is not None:
                                    source_sidecar = reloaded
                            if "voxel_field" in source_sidecar:
                                reproject_device = device or (
                                    str(semantic_context["device"])
                                    if semantic_context is not None
                                    and semantic_context.get("device") is not None
                                    else None
                                )
                                simp_semantic = reproject_semantic_labels(
                                    source_sidecar,
                                    result,
                                    config["pipelines"]["reconstruction"]["tsdf"]["voxel_size"],
                                    device=reproject_device,
                                    transfer_backend=str(
                                        semantic_settings.get("transfer_backend", "auto")
                                    ),
                                    log=log,
                                )
                    active_protected_mask = (
                        simp_protected_mask if simp_protected_mask is not None else tread_face_mask
                    )
                    if active_protected_mask is not None and len(active_protected_mask) != len(
                        result.faces
                    ):
                        active_protected_mask = None
                    result = operation(
                        result,
                        stage,
                        scratch_dir=scratch_dir,
                        log=log,
                        metrics=metrics,
                        meters_per_unit=float(config["scene"]["meters_per_unit"]),
                        up_axis=config["scene"]["up_axis"],
                        voxel_size=float(
                            config["pipelines"]["reconstruction"]["tsdf"]["voxel_size"]
                        ),
                        semantic_data=simp_semantic,
                        protected_face_mask=active_protected_mask,
                        seam_planes=seam_planes,
                        seam_tolerance=seam_tolerance,
                    )
                    simp_semantic = None
                    simp_protected_mask = None
                    if post_plane_flattening and not remeshing_enabled and not shrinkwrap_enabled:
                        semantic_sidecar = None
                        semantic_sidecar_ref = None
                        semantic_face_order_valid = False
                elif tread_face_mask is not None and np.any(tread_face_mask):
                    result = _simplify_with_protected_faces(
                        result,
                        stage,
                        tread_face_mask,
                        scratch_dir=scratch_dir,
                        consume_input=scratch_dir is not None,
                        log=log,
                        metrics=metrics,
                    )
                elif scratch_dir is not None:
                    result = operation(
                        result, stage, scratch_dir=scratch_dir, log=log, metrics=metrics
                    )
                else:
                    result = operation(result, stage, log=log, metrics=metrics)
                if result is not previous:
                    semantic_face_order_valid = False
                    if semantic_sidecar is not None and "voxel_field" in semantic_sidecar:
                        for key in ("labels", "confidences", "views"):
                            semantic_sidecar.pop(key, None)
                saved_metrics[name] = metrics
                if stage_metrics is not None:
                    stage_metrics[name] = metrics
                if (
                    shrinkwrap_enabled
                    and tread_face_mask is not None
                    and len(tread_face_mask) == len(result.faces)
                ):
                    shrinkwrap_protected_mask = tread_face_mask
                source_remesh_mask = (
                    remesh_protected_mask
                    if remesh_protected_mask is not None
                    and len(remesh_protected_mask) == len(previous.faces)
                    else None
                )
                if tread_face_mask is not None and len(tread_face_mask) == len(previous.faces):
                    source_remesh_mask = (
                        tread_face_mask
                        if source_remesh_mask is None
                        else (source_remesh_mask | tread_face_mask)
                    )
                if remeshing_enabled and source_remesh_mask is not None:
                    if not np.any(source_remesh_mask):
                        remesh_protected_mask = np.zeros(len(result.faces), dtype=bool)
                    elif result is previous:
                        remesh_protected_mask = source_remesh_mask
                    elif is_tolerance:
                        remesh_protected_mask = _unchanged_faces(
                            previous.vertices, previous.faces, result, ~source_remesh_mask
                        )
                    elif metrics.get("protected_faces", 0) and remesh_protected_mask is None:
                        # _merge appends the held-out part after the simplified part.
                        remesh_protected_mask = np.zeros(len(result.faces), dtype=bool)
                        remesh_protected_mask[-metrics["protected_faces"] :] = True
                    else:
                        remesh_protected_mask = _unchanged_faces(
                            previous.vertices, previous.faces, result, ~source_remesh_mask
                        )
                elif (
                    remeshing_enabled
                    and remesh_protected_mask is not None
                    and len(remesh_protected_mask) != len(result.faces)
                ):
                    log(
                        "remeshing protection mask face count is stale after simplification; "
                        f"dropping the mask ({len(remesh_protected_mask)} != {len(result.faces)})"
                    )
                    remesh_protected_mask = None
                tread_face_mask = None
            elif name == "cleaning":
                result = operation(result, stage, consume_input=mesh_source is not None, log=log)
            elif name == "remeshing":
                metrics = {}
                labels = None
                if semantic_sidecar is not None:
                    if semantic_face_order_valid and "labels" in semantic_sidecar:
                        labels = semantic_sidecar["labels"]
                    else:
                        from .semantic_inference import reproject_semantic_labels

                        reproject_device = device or (
                            str(semantic_context["device"])
                            if semantic_context is not None
                            and semantic_context.get("device") is not None
                            else None
                        )
                        labels = reproject_semantic_labels(
                            semantic_sidecar,
                            result,
                            config["pipelines"]["reconstruction"]["tsdf"]["voxel_size"],
                            device=reproject_device,
                            transfer_backend=str(semantic_settings.get("transfer_backend", "auto")),
                            log=log,
                        )["labels"]
                if remesh_protected_mask is None:
                    remesh_protected_mask = tread_face_mask
                if remesh_protected_mask is not None and len(remesh_protected_mask) != len(
                    result.faces
                ):
                    log(
                        "remeshing protection mask face count is stale; dropping the mask "
                        f"({len(remesh_protected_mask)} != {len(result.faces)})"
                    )
                    remesh_protected_mask = None
                result = operation(
                    result,
                    stage,
                    protected_face_mask=remesh_protected_mask,
                    semantic_labels=labels,
                    seam_planes=seam_planes,
                    seam_tolerance=seam_tolerance,
                    validation_voxel_size=config["pipelines"]["reconstruction"]["tsdf"][
                        "voxel_size"
                    ],
                    log=log,
                    metrics=metrics,
                )
                connectivity_changed = result is not previous
                if shrinkwrap_enabled:
                    if connectivity_changed and remesh_protected_mask is not None:
                        remesh_protected_mask = _unchanged_faces(
                            previous.vertices, previous.faces, result, ~remesh_protected_mask
                        )
                    if connectivity_changed:
                        semantic_face_order_valid = False
                else:
                    semantic_sidecar = None
                    semantic_sidecar_ref = None
                    semantic_face_order_valid = False
                    remesh_protected_mask = None
                tread_face_mask = None
                saved_metrics[name] = metrics
                if stage_metrics is not None:
                    stage_metrics[name] = metrics
            elif name == "local_shrinkwrap":
                metrics = {}
                sw_semantic = None
                if shrinkwrap_semantic is not None and "labels" in shrinkwrap_semantic:
                    if len(shrinkwrap_semantic["labels"]) == len(result.faces):
                        sw_semantic = shrinkwrap_semantic
                sw_protected = (
                    shrinkwrap_protected_mask
                    if shrinkwrap_protected_mask is not None
                    and len(shrinkwrap_protected_mask) == len(result.faces)
                    else None
                )
                if remeshing_enabled:
                    sw_protected = remesh_protected_mask
                    if sw_protected is not None and len(sw_protected) != len(result.faces):
                        log(
                            "local shrinkwrap protection mask face count is stale; dropping the mask "
                            f"({len(sw_protected)} != {len(result.faces)})"
                        )
                        sw_protected = None
                    sw_semantic = semantic_sidecar
                    if sw_semantic is not None and (
                        not semantic_face_order_valid or "labels" not in sw_semantic
                    ):
                        from .semantic_inference import reproject_semantic_labels

                        reproject_device = device or (
                            str(semantic_context["device"])
                            if semantic_context is not None
                            and semantic_context.get("device") is not None
                            else None
                        )
                        sw_semantic = reproject_semantic_labels(
                            sw_semantic,
                            result,
                            config["pipelines"]["reconstruction"]["tsdf"]["voxel_size"],
                            device=reproject_device,
                            transfer_backend=str(semantic_settings.get("transfer_backend", "auto")),
                            log=log,
                        )
                    semantic_sidecar = None
                    semantic_sidecar_ref = None
                    semantic_face_order_valid = False
                    remesh_protected_mask = None
                result = operation(
                    result,
                    stage,
                    voxel_size=config["pipelines"]["reconstruction"]["tsdf"]["voxel_size"],
                    source_origin=source_origin,
                    evidence=evidence,
                    semantic_data=sw_semantic,
                    protected_face_mask=sw_protected,
                    log=log,
                    metrics=metrics,
                )
                shrinkwrap_semantic = None
                shrinkwrap_protected_mask = None
                evidence = None
                saved_metrics[name] = metrics
                if stage_metrics is not None:
                    stage_metrics[name] = metrics
                connectivity_changed = result is not previous
            elif name == "topology_validation":
                metrics = {}
                result = operation(
                    result,
                    stage,
                    voxel_size=config["pipelines"]["reconstruction"]["tsdf"]["voxel_size"],
                    source_origin=source_origin,
                    log=log,
                    metrics=metrics,
                )
                saved_metrics[name] = metrics
                if stage_metrics is not None:
                    stage_metrics[name] = metrics
                connectivity_changed = result is not previous
            else:
                result = operation(result, stage)
        finally:
            if stage_elapsed_seconds is not None:
                stage_elapsed_seconds[name] = time.perf_counter() - stage_started
        if stage_completed is not None:
            stage_completed(name, result)
        if profiler is not None and result is not previous:
            profiler.buffers(
                retained_input_vertices=previous.vertices.nbytes,
                retained_input_faces=previous.faces.nbytes,
                output_vertices=result.vertices.nbytes,
                output_faces=result.faces.nbytes,
            )
        replaced = result is not previous
        if replaced:
            if profiler is not None:
                profiler.set_stage(f"postprocess_{name}_cleanup")
            from .mesh_simplification import _trim_free_heap_pages

            del previous
            gc.collect()
            _trim_free_heap_pages()
        if (
            name == "hole_filling"
            and not shrinkwrap_enabled
            and not (pf_settings["floor"] or pf_settings["walls"] or pf_settings["ceiling"])
        ):
            evidence = None
        if stage_topology is not None:
            if profiler is not None:
                profiler.set_stage(f"postprocess_{name}_topology")
            topology_started = time.perf_counter() if topology_elapsed_seconds is not None else 0.0
            if (
                topology is None
                or connectivity_changed
                or (replaced and name not in {"smoothing", "semantic"})
            ):
                topology = edge_topology_counts(result.faces, len(result.vertices))
            saved_topology[name] = topology
            stage_topology[name] = topology
            if topology_elapsed_seconds is not None:
                topology_elapsed_seconds[name] = (
                    topology_elapsed_seconds.get(name, 0.0) + time.perf_counter() - topology_started
                )
        if use_checkpoints and checkpoint_root is not None:
            checkpoint_root.mkdir(parents=True, exist_ok=True)
            extra_arrays = {}
            if tread_face_mask is not None:
                extra_arrays["tread_face_mask"] = tread_face_mask
            if simp_protected_mask is not None:
                extra_arrays["simp_protected_mask"] = simp_protected_mask
            if remesh_protected_mask is not None:
                extra_arrays["remesh_protected_mask"] = remesh_protected_mask
            checkpoint_meta = {
                "stage_metrics": saved_metrics,
                "stage_topology": saved_topology,
                "semantic_face_order_valid": semantic_face_order_valid,
                "semantic_sidecar_ref": semantic_sidecar_ref,
            }
            _save_postprocess_stage(
                checkpoint_root / f"postprocess-{name}.npz",
                stage_keys[name],
                result.vertices,
                result.faces,
                checkpoint_meta,
                extra_arrays=extra_arrays or None,
            )
        log(f"[{name}] completed vertices={len(result.vertices)} faces={len(result.faces)}")
    return result
