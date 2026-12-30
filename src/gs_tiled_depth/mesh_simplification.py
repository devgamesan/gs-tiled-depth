"""Mesh simplification, scratch storage and collapse guards."""

from __future__ import annotations

import ctypes
import gc
import sys
import tempfile
from pathlib import Path

import numpy as np
import trimesh
from scipy.spatial import cKDTree

from .console import log as log_message
from .mesh_topology import _FACE_BATCH_SIZE

_PARTITION_MIN_FACES = 5_000_000


def _restore_collapses(
    vertices: np.ndarray,
    faces: np.ndarray,
    points: np.ndarray,
    triangles: np.ndarray,
    collapses: np.ndarray,
    protected: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Replay safe contractions while retaining verified native positions."""
    from ._replay import compact, native_roots, replay

    if not len(collapses):
        return points, triangles, 0
    order = native_roots(faces, len(vertices), triangles, collapses)
    if order is None or len(order) != len(points):
        return points, triangles, 0
    if protected is None:
        protected = np.zeros(len(vertices), dtype=bool)
    positions = vertices.copy()
    mapped, restored = replay(faces, positions, collapses, protected, order, points)
    if not restored:
        return points, triangles, 0
    referenced, result = compact(mapped, len(vertices))
    return positions[referenced], result, restored


def _copy_array_to_memmap(source: np.ndarray, path: Path, dtype: np.dtype) -> np.memmap:
    mapped = np.lib.format.open_memmap(path, mode="w+", dtype=dtype, shape=source.shape)
    for start in range(0, len(source), _FACE_BATCH_SIZE):
        stop = min(start + _FACE_BATCH_SIZE, len(source))
        np.copyto(mapped[start:stop], source[start:stop], casting="unsafe")
    mapped.flush()
    return mapped


def _scratch_face_dtype(faces: np.ndarray) -> np.dtype:
    limit = np.iinfo(np.int32)
    if faces.min(initial=0) >= limit.min and faces.max(initial=0) <= limit.max:
        return np.dtype(np.int32)
    return np.dtype(np.int64)


def _trim_free_heap_pages() -> None:
    """Return freed mesh buffers to the kernel when the Linux allocator supports it."""
    if sys.platform == "linux":
        malloc_trim = getattr(ctypes.CDLL(None), "malloc_trim", None)
        if malloc_trim is not None:
            malloc_trim(ctypes.c_size_t(0))


def _simplify_attempt(
    vertices: np.ndarray,
    faces: np.ndarray,
    target_count: int,
    preserve_border: bool,
    before_counts: dict[str, int],
    before_boundary: np.ndarray,
    before_points: np.ndarray | None,
    aggressiveness: int,
) -> tuple[np.ndarray | None, np.ndarray, int, str | None]:
    """Run one simplification candidate and validate it against the input topology.

    Returns candidate points (None when rejected), candidate triangles, the
    number of restored vertices, and the rejection reason when applicable.
    """
    import fast_simplification

    from ._simplification import topology

    points, triangles, collapses = fast_simplification.simplify(
        vertices,
        faces,
        target_count=target_count,
        preserve_border=preserve_border,
        return_collapses=True,
        agg=aggressiveness,
    )
    points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    # Keep the native signed index width through validation and replay.
    triangles = np.asarray(triangles).reshape(-1, 3)
    _trim_free_heap_pages()
    restored = 0

    boundary, edges, non_manifold, duplicate = topology(triangles, len(points))
    if (
        non_manifold > before_counts["non_manifold_edges"]
        or duplicate
        or (preserve_border and edges != before_counts["boundary_edges"])
    ):
        points, triangles, restored = _restore_collapses(
            vertices,
            faces,
            points,
            triangles,
            collapses,
            before_boundary if preserve_border else None,
        )
        if restored:
            boundary, edges, non_manifold, duplicate = topology(triangles, len(points))
    del collapses
    _trim_free_heap_pages()
    if duplicate:
        return None, triangles, restored, "duplicate faces"
    if not len(triangles):
        return None, triangles, restored, "empty result"
    if non_manifold > before_counts["non_manifold_edges"]:
        return None, triangles, restored, "non-manifold edges"
    if restored and len(triangles) >= len(faces):
        return None, triangles, restored, "no reduction after restoration"
    if preserve_border and edges != before_counts["boundary_edges"]:
        return None, triangles, restored, "boundary edge count"
    if preserve_border and edges and before_points is not None:
        after_points = points[boundary]
        if not np.array_equal(after_points, before_points):
            distance, _ = cKDTree(after_points).query(before_points)
            if float(distance.max()) > 1e-10:
                return None, triangles, restored, "boundary vertex positions"
    return points, triangles, restored, None


def _guarded_simplify(
    vertices: np.ndarray,
    faces: np.ndarray,
    candidates: tuple[int, ...],
    preserve_border: bool,
    requested: int,
    face_count: int,
    metrics: dict | None,
    log=log_message,
    *,
    partitioned: bool = False,
    scratch_dir: str | Path | None = None,
):
    """Try each candidate target; returns (points, triangles) or None to keep the input."""
    from ._simplification import topology

    if partitioned and max(len(vertices), face_count) <= np.iinfo(np.int32).max:
        from ._partition import simplify_partitioned
        from ._simplification import topology_with_boundary

        log("[simplification] simplifying spatial partitions")
        original = topology_with_boundary(faces, len(vertices))
        outcome = simplify_partitioned(
            vertices, faces, requested, metrics, log, original, scratch_dir=scratch_dir
        )
        if outcome is not None:
            return outcome
        # Reuse the full input analysis on fallback, discarding the edge keys.
        before, before_boundary, non_manifold = original[0], len(original[1]), original[2]
        del original
        log("[simplification] retrying with the full mesh")
        _trim_free_heap_pages()
    else:
        log(f"[simplification] analyzing topology of {face_count:,} faces")
        before, before_boundary, non_manifold, _ = topology(faces, len(vertices))
    before_counts = {"boundary_edges": before_boundary, "non_manifold_edges": non_manifold}
    before_points = vertices[before] if preserve_border else None
    aggressiveness = 7
    if preserve_border and before_boundary:
        from ._replay import protected_face_count

        minimum = protected_face_count(faces, before)
        if minimum == face_count:
            candidates = ()
        elif minimum > requested:
            # An unreachable target drives QEM through its full iteration budget.
            # Use smaller error increments and a conservative first pass near
            # the usual half-reduction fallback to retain surface detail.
            primary = max(minimum, round(face_count * 0.54))
            candidates = (primary,) + tuple(t for t in candidates[1:] if t > primary)
            aggressiveness = 4
    attempts: list[dict] = []
    accepted = None
    for index, target_count in enumerate(candidates, start=1):
        log(
            f"[simplification] attempt {index}/{len(candidates)} "
            f"targeting {target_count:,} of {face_count:,} faces"
        )
        points, triangles, restored, reason = _simplify_attempt(
            vertices,
            faces,
            int(target_count),
            preserve_border,
            before_counts,
            before,
            before_points,
            aggressiveness,
        )
        attempts.append(
            {
                "target_face_count": int(target_count),
                "result_faces": int(len(triangles)),
                "restored_vertices": int(restored),
                "rejected": reason,
            }
        )
        if reason is None:
            accepted = (points, triangles, int(target_count))
            break
        log(f"[simplification] rejected {target_count:,}-face target: {reason}")
        del points, triangles
        _trim_free_heap_pages()
    if metrics is not None:
        kept_input = accepted is None
        output_faces = face_count if kept_input else len(accepted[1])
        metrics.update(
            input_faces=int(face_count),
            input_boundary_edges=int(before_boundary),
            input_non_manifold_edges=int(before_counts["non_manifold_edges"]),
            preserve_border=bool(preserve_border),
            requested_target_face_count=int(requested),
            applied_target_face_count=None if accepted is None else accepted[2],
            output_faces=int(output_faces),
            retention=float(output_faces) / face_count,
            kept_input=kept_input,
            attempts=attempts,
        )
    if accepted is None:
        return None
    return accepted[0], accepted[1]


def _simplification_targets(face_count: int, settings: dict) -> tuple[int, tuple[int, ...]] | None:
    if face_count < 4:
        return None
    target = settings.get("target_face_count")
    primary = (
        int(target)
        if target is not None
        else max(4, int(face_count * float(settings["target_face_ratio"])))
    )
    primary = max(4, primary)
    if primary >= face_count:
        return None
    if target is not None:
        fallback = (primary + face_count + 1) // 2
    else:
        ratio = float(settings["target_face_ratio"])
        fallback = max(4, int(face_count * (1.0 + ratio) / 2.0))
    fallback = min(max(fallback, primary), face_count - 1)
    candidates = (primary,) if fallback <= primary else (primary, fallback)
    return primary, candidates


def simplify_arrays(
    vertices: np.ndarray,
    faces: np.ndarray,
    settings: dict,
    *,
    partitioned: bool = False,
    scratch_dir: str | Path | None = None,
    log=log_message,
    metrics: dict | None = None,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Simplify array/memmap geometry without wrapping it in an in-memory Trimesh."""
    face_count = len(faces)
    plan = _simplification_targets(face_count, settings)
    if plan is None:
        return None
    primary, candidates = plan
    preserve_border = settings.get("preserve_border", True)
    return _guarded_simplify(
        vertices,
        faces,
        candidates,
        preserve_border,
        primary,
        face_count,
        metrics,
        log=log,
        partitioned=partitioned,
        scratch_dir=scratch_dir,
    )


def simplify_mesh(
    mesh: trimesh.Trimesh,
    settings: dict,
    *,
    scratch_dir: str | Path | None = None,
    log=log_message,
    metrics: dict | None = None,
    meters_per_unit: float | None = None,
    up_axis: str = "Z",
    voxel_size: float = 0.03,
    semantic_data: dict | None = None,
    protected_face_mask: np.ndarray | None = None,
    seam_planes: dict[int, np.ndarray] | None = None,
    seam_tolerance: float = 1e-6,
) -> trimesh.Trimesh:
    """Simplify a mesh; ``scratch_dir`` enables file-backed, consuming input mode.

    When ``settings["mode"] == "tolerance"``, dispatches to semantic-aware
    tolerance-based decimation. Otherwise uses guarded QEM targeting a face
    count or ratio. Candidates with duplicate faces, more non-manifold edges,
    or displaced protected border vertices are rejected. A milder target is
    retried once, and the input mesh is kept when no candidate preserves topology.
    """
    if settings.get("mode", "ratio") == "tolerance":
        from .semantic_decimation import decimate_mesh_tolerance

        return decimate_mesh_tolerance(
            mesh,
            settings.get("tolerance"),
            meters_per_unit=meters_per_unit,
            up_axis=up_axis,
            voxel_size=voxel_size,
            preserve_border=bool(settings.get("preserve_border", True)),
            target_face_count=settings.get("target_face_count"),
            semantic_data=semantic_data,
            protected_face_mask=protected_face_mask,
            seam_planes=seam_planes,
            seam_tolerance=seam_tolerance,
            log=log,
            metrics=metrics,
        )
    face_count = len(mesh.faces)
    if face_count < 4:
        return mesh.copy()
    plan = _simplification_targets(face_count, settings)
    if plan is None:
        return mesh
    primary, candidates = plan
    preserve_border = settings.get("preserve_border", True)

    if scratch_dir is None:
        vertices = np.asarray(mesh.vertices, dtype=np.float64)
        # Keep Trimesh's int64 face indices; converting to int32 creates a
        # second face array that remains alive for the native call.
        faces = np.asarray(mesh.faces, dtype=np.int64)
        outcome = _guarded_simplify(
            vertices,
            faces,
            candidates,
            preserve_border,
            primary,
            face_count,
            metrics,
            log=log,
        )
        if outcome is None:
            log("[simplification] kept the input mesh: no candidate preserved topology")
            return mesh
        points, triangles = outcome
        return trimesh.Trimesh(vertices=points, faces=triangles, process=False)

    # File-backed inputs let the kernel reclaim pages while the native
    # simplifier allocates its mesh. Narrow only the scratch face array.
    scratch_root = Path(scratch_dir)
    scratch_root.mkdir(parents=True, exist_ok=True)
    source_vertices = np.asarray(mesh.vertices, dtype=np.float64)
    source_faces = np.asarray(mesh.faces, dtype=np.int64)
    log("[simplification] copying input arrays to temporary files")
    with tempfile.TemporaryDirectory(
        prefix=".simplification-input-", dir=scratch_root
    ) as temporary_directory:
        scratch = Path(temporary_directory)
        mapped_vertices = _copy_array_to_memmap(
            source_vertices,
            scratch / "vertices.npy",
            np.dtype(np.float64),
        )
        mapped_faces = _copy_array_to_memmap(
            source_faces,
            scratch / "faces.npy",
            _scratch_face_dtype(source_faces),
        )
        # The reconstruction pipeline consumes its intermediate mesh.
        # Detach the in-memory arrays before entering the native call.
        mesh.vertices = None
        mesh.faces = None
        del source_vertices, source_faces
        gc.collect()
        _trim_free_heap_pages()
        log("[simplification] released source arrays; checking input topology")
        outcome = _guarded_simplify(
            mapped_vertices,
            mapped_faces,
            candidates,
            preserve_border,
            primary,
            face_count,
            metrics,
            log=log,
            partitioned=(
                settings.get("partitioned", True)
                and preserve_border
                and face_count >= _PARTITION_MIN_FACES
            ),
            scratch_dir=scratch,
        )
        if outcome is None:
            # The input was consumed, so rebuild it from the temporary files
            # before they vanish. A mesh over deleted memmaps would break the
            # caller's in-place coordinate updates.
            points = np.array(mapped_vertices, dtype=np.float64)
            triangles = np.array(mapped_faces, dtype=np.int64)
        else:
            points, triangles = outcome
        del mapped_vertices, mapped_faces
    gc.collect()
    _trim_free_heap_pages()
    if outcome is None:
        log("[simplification] kept the input mesh: no candidate preserved topology")
    return trimesh.Trimesh(vertices=points, faces=triangles, process=False)
