"""Mesh smoothing and geometry safeguards."""

from __future__ import annotations

import gc

import numpy as np
import trimesh
from scipy.sparse import coo_matrix

from .console import Progress
from .console import log as log_message
from .mesh_geometry import _face_geometry_arrays
from .mesh_simplification import _trim_free_heap_pages
from .mesh_topology import (
    _FACE_BATCH_SIZE,
    _UINT32_MAX,
    _boundary_edges,
    _has_degenerate_faces,
    _sorted_edge_keys_and_indices,
)

_SMOOTH_MAX_RETRIES = 8


def _sharp_face_pairs(vertices: np.ndarray, faces: np.ndarray, pairs: np.ndarray) -> np.ndarray:
    """Return sharp creases formed by two distinct, non-degenerate faces."""
    left_area, left_normal = _face_geometry_arrays(vertices, faces[pairs[:, 0]])
    right_area, right_normal = _face_geometry_arrays(vertices, faces[pairs[:, 1]])
    dot = np.einsum("ij,ij->i", left_normal, right_normal)
    return (pairs[:, 0] != pairs[:, 1]) & (left_area > 0) & (right_area > 0) & (dot <= np.sqrt(0.5))


def _pin_packed_creases(
    vertices: np.ndarray, faces: np.ndarray, keys: np.ndarray, order: np.ndarray, fixed: np.ndarray
) -> None:
    for start in range(0, len(keys) - 1, _FACE_BATCH_SIZE):
        stop = min(start + _FACE_BATCH_SIZE, len(keys) - 1)
        pairs = np.flatnonzero(keys[start:stop] == keys[start + 1 : stop + 1]) + start
        # An edge is a crease only when exactly two faces share it.
        pairs = pairs[(pairs == 0) | (keys[pairs] != keys[pairs - 1])]
        pairs = pairs[
            (pairs == len(keys) - 2) | (keys[pairs] != keys[np.minimum(pairs + 2, len(keys) - 1)])
        ]
        face_pairs = np.column_stack((order[pairs], order[pairs + 1]))
        # Each edge column occupies a consecutive block of len(faces) entries.
        face_pairs %= len(faces)
        sharp_keys = keys[pairs[_sharp_face_pairs(vertices, faces, face_pairs)]]
        fixed[sharp_keys >> 32] = True
        fixed[sharp_keys & _UINT32_MAX] = True


def _limit_smoothing_step(
    candidate: np.ndarray,
    previous: np.ndarray,
    source: np.ndarray,
    faces: np.ndarray,
    source_origin: np.ndarray,
    referenced: np.ndarray | None,
    step_scale: np.ndarray | None = None,
) -> np.ndarray:
    from ._smoothing import check_faces, usd_origin

    source_usd = usd_origin(source, source_origin, referenced)
    previous_usd = usd_origin(previous, source_origin, referenced)
    rejected = np.empty(len(source), dtype=bool)
    changed = np.empty(len(source), dtype=bool)
    if step_scale is None:
        step_scale = np.empty(len(source), dtype=np.float32)
    step_scale.fill(1.0)
    last_candidate_usd = None
    for attempt in range(_SMOOTH_MAX_RETRIES + 1):
        rejected.fill(False)
        candidate_usd = usd_origin(candidate, source_origin, referenced)
        recentered = last_candidate_usd is None or not np.array_equal(
            candidate_usd, last_candidate_usd
        )
        restore_bounds = False
        failures = check_faces(
            faces,
            candidate,
            previous,
            source,
            source_origin,
            (candidate_usd, previous_usd, source_usd),
            changed,
            attempt > 0,
            recentered,
        )
        for start in range(0, len(faces), _FACE_BATCH_SIZE):
            batch = slice(start, start + _FACE_BATCH_SIZE)
            flags = failures[batch]
            if not flags.any():
                continue
            rejected[faces[batch][flags != 0]] = True
            if not restore_bounds:
                failed = faces[batch][flags == 2]
                restore_bounds = np.all(candidate[failed] == previous[failed], axis=(1, 2)).any()
        if not rejected.any():
            return candidate
        if attempt == _SMOOTH_MAX_RETRIES:
            break
        # Persistently unsafe moves are rejected locally. This lets ordinary
        # smoothing continue around very thin or precision-sensitive faces.
        # Even stationary faces can collapse after USD recenters float32 points.
        # Restore only the bounds on axes that changed the USD origin.
        if restore_bounds:
            for axis in np.flatnonzero(candidate_usd != previous_usd):
                old = previous[:, axis]
                new = candidate[:, axis]
                used = old if referenced is None else old[referenced]
                low, high = used.min(), used.max()
                restore = ((old == low) | (old == high) | (new < low) | (new > high)) & (new != old)
                rejected |= restore
                step_scale[restore] = 0.0
        reset = rejected & ((step_scale <= 0.25) | (attempt == _SMOOTH_MAX_RETRIES - 1))
        soften = rejected & ~reset
        step_scale[reset] = 0.0
        step_scale[soften] *= 0.5
        candidate[reset] = previous[reset]
        offsets = candidate[soften] - previous[soften]
        candidate[soften] = previous[soften] + 0.5 * offsets
        rejected, changed = changed, rejected
        last_candidate_usd = candidate_usd
    step_scale.fill(0.0)
    return previous


def smooth_mesh(
    mesh: trimesh.Trimesh,
    settings: dict,
    *,
    source_origin: np.ndarray | None = None,
    consume_input: bool = False,
    device: str | None = None,
    memory_budget_bytes: int | None = None,
    log=log_message,
) -> trimesh.Trimesh:
    iterations = int(settings["iterations"])
    if iterations <= 0 or len(mesh.vertices) == 0:
        return mesh
    source = np.asarray(mesh.vertices)
    faces = np.asarray(mesh.faces)
    vertex_count = len(source)
    fixed = np.zeros(vertex_count, dtype=bool)
    if len(faces) == 0:
        return mesh.copy()
    log(f"[smoothing] building adjacency for {len(faces):,} faces")
    consumed_faces = False
    if (
        consume_input
        and vertex_count <= np.iinfo(np.int32).max
        and faces.dtype != np.dtype(np.int32)
    ):
        work_faces = np.empty(faces.shape, dtype=np.int32)
        for start in range(0, len(faces), _FACE_BATCH_SIZE):
            stop = min(start + _FACE_BATCH_SIZE, len(faces))
            work_faces[start:stop] = faces[start:stop]
        mesh.faces = None
        del faces
        gc.collect()
        _trim_free_heap_pages()
        faces = work_faces
        consumed_faces = True
    if vertex_count > _UINT32_MAX or len(faces) * 3 > _UINT32_MAX:
        edge_dtype = np.int32 if vertex_count <= np.iinfo(np.int32).max else np.int64
        face_count = len(faces)
        directed = np.empty((face_count * 6, 2), dtype=edge_dtype)
        for edge_index, (start, end) in enumerate(((0, 1), (1, 2), (2, 0))):
            forward = slice(edge_index * face_count, (edge_index + 1) * face_count)
            reverse = slice((edge_index + 3) * face_count, (edge_index + 4) * face_count)
            directed[forward] = faces[:, [start, end]]
            directed[reverse] = faces[:, [end, start]]
        adjacency = coo_matrix(
            (np.ones(len(directed), dtype=np.uint8), (directed[:, 0], directed[:, 1])),
            shape=(vertex_count, vertex_count),
        ).tocsr()
        del directed
        adjacency.data[:] = 1
        if settings["preserve_boundary"]:
            fixed[_boundary_edges(faces)] = True
        pairs, edges = trimesh.graph.face_adjacency(faces=faces, return_edges=True)
        for start in range(0, len(pairs), _FACE_BATCH_SIZE):
            batch = slice(start, start + _FACE_BATCH_SIZE)
            fixed[edges[batch][_sharp_face_pairs(source, faces, pairs[batch])]] = True
        del pairs, edges
        indptr, indices = adjacency.indptr, adjacency.indices
    elif (
        not _has_degenerate_faces(faces) and max(len(faces), vertex_count) <= np.iinfo(np.int32).max
    ):
        from ._smoothing import build_smoothing_graph_linear

        bucket_faces = (
            faces
            if faces.dtype in (np.dtype(np.int32), np.dtype(np.int64))
            else np.asarray(faces, dtype=np.int64)
        )
        indptr, indices = build_smoothing_graph_linear(
            source, bucket_faces, vertex_count, fixed, bool(settings["preserve_boundary"])
        )
        _trim_free_heap_pages()
    else:
        keys, order = _sorted_edge_keys_and_indices(faces)
        _pin_packed_creases(source, faces, keys, order, fixed)
        from ._smoothing import packed_neighbors, pin_packed_boundaries

        if settings["preserve_boundary"]:
            pin_packed_boundaries(keys, order, len(faces), fixed)
        del order
        indptr, indices = packed_neighbors(keys, vertex_count, fixed, False)
        del keys
        _trim_free_heap_pages()
    isolated = indptr[1:] == indptr[:-1]
    fixed |= isolated
    if fixed.all():
        if consumed_faces:
            return trimesh.Trimesh(vertices=source.copy(), faces=faces, process=False)
        return mesh.copy()
    referenced = ~isolated if isolated.any() else None
    vertices = source
    if source_origin is None:
        source_origin = np.zeros(3)
    from ._smoothing import _vertex_digest, propose_into

    lam = float(settings["lambda"])
    mu = float(settings["mu"])
    backend = str(settings.get("backend", "auto"))
    if backend not in {"auto", "cpu", "cuda"}:
        raise ValueError(f"unsupported smoothing backend: {backend}")
    warp_result: np.ndarray | None = None
    if backend in {"auto", "cuda"}:
        import torch

        target_device = device if device is not None else "cuda:0"
        torch_device = torch.device(target_device)
        if torch_device.type != "cuda" or not torch.cuda.is_available():
            if backend == "cuda":
                raise RuntimeError(
                    f"smoothing.backend 'cuda' requires an available CUDA device (got {target_device})"
                )
        else:
            from ._smoothing_warp import smooth_mesh_warp

            warp_result = smooth_mesh_warp(
                source,
                faces,
                indptr,
                indices,
                fixed,
                referenced,
                source_origin,
                iterations,
                lam,
                mu,
                device=torch_device,
                memory_budget_bytes=memory_budget_bytes,
                log=log,
            )
    if warp_result is not None:
        vertices = warp_result
        del indptr, indices
        if consume_input and vertices is not source:
            mesh.vertices = None
            del source
            gc.collect()
        _trim_free_heap_pages()
        return trimesh.Trimesh(vertices=vertices, faces=faces, process=False)

    step_scale = np.empty(vertex_count, dtype=np.float32)
    buf_a = np.empty_like(source)
    buf_b: np.ndarray | None = None
    buf_c: np.ndarray | None = None
    last_digest: tuple[np.uint64, np.uint64] | None = None
    log(f"[smoothing] running up to {iterations:,} iterations")
    progress = Progress("[smoothing] iterations completed", emit=log)
    for completed in range(iterations):
        progress.update(completed, iterations)
        prev_vertices = vertices
        before_is_source = prev_vertices is source
        if before_is_source:
            before_digest = None
        elif last_digest is not None:
            before_digest = last_digest
        else:
            before_digest = _vertex_digest(prev_vertices)
        # Pick writable candidate buffers distinct from source and prev_vertices.
        if before_is_source:
            lam_buf = buf_a
        elif prev_vertices is buf_a:
            if buf_b is None:
                buf_b = np.empty_like(source)
            lam_buf = buf_b
        else:
            lam_buf = buf_a
        propose_into(prev_vertices, lam_buf, indptr, indices, fixed, lam, step_scale, False)
        lam_out = _limit_smoothing_step(
            lam_buf, prev_vertices, source, faces, source_origin, referenced, step_scale
        )
        if lam_out is not lam_buf:
            # A globally rejected forward pass would repeat from the same vertices.
            break

        # Pick mu_buf distinct from both prev_vertices and lam_out so a full mu
        # rollback can restore prev_vertices without copying or aliasing.
        if buf_a is not prev_vertices and buf_a is not lam_out:
            mu_buf = buf_a
        elif buf_b is not None and buf_b is not prev_vertices and buf_b is not lam_out:
            mu_buf = buf_b
        elif buf_b is None:
            buf_b = np.empty_like(source)
            mu_buf = buf_b
        else:
            if buf_c is None:
                buf_c = np.empty_like(source)
            mu_buf = buf_c
        propose_into(lam_out, mu_buf, indptr, indices, fixed, mu, step_scale, True)
        mu_out = _limit_smoothing_step(
            mu_buf, lam_out, source, faces, source_origin, referenced, step_scale
        )
        if mu_out is not mu_buf:
            vertices = prev_vertices
            break
        vertices = mu_out
        if before_is_source:
            if np.array_equal(source, vertices):
                break
            last_digest = None
        else:
            after_digest = _vertex_digest(vertices)
            if after_digest == before_digest:
                break
            last_digest = after_digest
    del indptr, indices, buf_a, buf_b, buf_c
    if consume_input and vertices is not source:
        mesh.vertices = None
        del source
        gc.collect()
    _trim_free_heap_pages()
    return trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
