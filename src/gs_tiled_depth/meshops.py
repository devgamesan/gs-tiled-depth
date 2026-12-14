"""Standalone mesh cleanup, hole filling, smoothing and simplification."""

from __future__ import annotations

import ctypes
import gc
import sys
import tempfile
import time
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import trimesh
from scipy.sparse import coo_matrix, csr_matrix
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.spatial import cKDTree

from .console import log as log_message

if TYPE_CHECKING:
    from .profiling import RunProfiler

_FACE_BATCH_SIZE = 250_000
_UINT32_MAX = np.iinfo(np.uint32).max
_SMOOTH_MIN_DOUBLE_AREA_SQUARED = (2e-12) ** 2
_SMOOTH_MAX_RETRIES = 8
HOLE_EVIDENCE_TOLERANCE_VOXELS = 2.0


def _edge_records(faces: np.ndarray, vertex_count: int) -> np.ndarray:
    """Sort packed undirected edges by key, face, and edge position."""
    face_count = len(faces)
    edge_id_dtype = np.uint32 if face_count * 3 <= _UINT32_MAX else np.uint64
    record_dtype = np.dtype([("key", np.uint64), ("edge_id", edge_id_dtype)])
    records = np.empty(face_count * 3, dtype=record_dtype)
    pairs = ((0, 1), (1, 2), (2, 0))
    for edge_index, (first, second) in enumerate(pairs):
        edge_start = edge_index * face_count
        for start in range(0, face_count, _FACE_BATCH_SIZE):
            stop = min(start + _FACE_BATCH_SIZE, face_count)
            first_vertices = faces[start:stop, first].astype(np.uint64, copy=False)
            second_vertices = faces[start:stop, second].astype(np.uint64, copy=False)
            low = np.minimum(first_vertices, second_vertices)
            high = np.maximum(first_vertices, second_vertices)
            records["key"][edge_start + start : edge_start + stop] = (low << 32) | high
            records["edge_id"][edge_start + start : edge_start + stop] = (
                np.arange(start, stop, dtype=edge_id_dtype) * 3 + edge_index
            )
    records.sort(order=("key", "edge_id"), kind="quicksort")
    return records


def edge_topology_counts(faces: np.ndarray, vertex_count: int) -> dict[str, int]:
    """Count boundary and non-manifold edges by their distinct incident faces."""
    if len(faces) == 0:
        return {"boundary_edges": 0, "non_manifold_edges": 0}

    degenerate_faces = (
        (faces[:, 0] == faces[:, 1]) | (faces[:, 1] == faces[:, 2]) | (faces[:, 2] == faces[:, 0])
    )
    if not np.any(degenerate_faces) and vertex_count <= _UINT32_MAX:
        keys = _sorted_edge_keys(faces)
        singleton = _singleton_edges_from_keys(keys)
        group_ends = np.empty(len(keys), dtype=bool)
        group_ends[:-1] = keys[:-1] != keys[1:]
        group_ends[-1] = True
        non_manifold = group_ends[2:] & (keys[2:] == keys[1:-1]) & (keys[1:-1] == keys[:-2])
        return {
            "boundary_edges": int(np.count_nonzero(singleton)),
            "non_manifold_edges": int(np.count_nonzero(non_manifold)),
        }

    if vertex_count > _UINT32_MAX or len(faces) * 3 > _UINT32_MAX:
        edges = np.concatenate((faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]))
        edges.sort(axis=1)
        nondegenerate = edges[:, 0] != edges[:, 1]
        edges = edges[nondegenerate]
        unique_edges, inverse = np.unique(edges, axis=0, return_inverse=True)
        edge_faces = np.concatenate(
            (np.arange(len(faces)), np.arange(len(faces)), np.arange(len(faces)))
        )[nondegenerate]
        face_pairs = np.column_stack((inverse, edge_faces))
        unique_face_pairs = np.unique(face_pairs, axis=0)
        incident_faces = np.bincount(unique_face_pairs[:, 0], minlength=len(unique_edges))
        nondegenerate = np.ones(len(unique_edges), dtype=bool)
    else:
        records = _edge_records(faces, vertex_count)
        keys = records["key"]
        face_ids = records["edge_id"] // 3
        edge_starts = np.flatnonzero(np.r_[True, keys[1:] != keys[:-1]])
        face_starts = np.r_[True, (keys[1:] != keys[:-1]) | (face_ids[1:] != face_ids[:-1])]
        edge_keys = keys[edge_starts]
        incident_faces = np.add.reduceat(face_starts, edge_starts)
        nondegenerate = (edge_keys >> 32) != (edge_keys & _UINT32_MAX)

    return {
        "boundary_edges": int(np.count_nonzero((incident_faces == 1) & nondegenerate)),
        "non_manifold_edges": int(np.count_nonzero((incident_faces >= 3) & nondegenerate)),
    }


def _singleton_edges_from_keys(keys: np.ndarray) -> np.ndarray:
    singleton = np.ones(len(keys), dtype=bool)
    singleton[1:] &= keys[1:] != keys[:-1]
    singleton[:-1] &= keys[:-1] != keys[1:]
    return singleton


def _sorted_edge_keys(faces: np.ndarray) -> np.ndarray:
    """Return sorted packed undirected edges without carrying edge indices."""
    face_count = len(faces)
    keys = np.empty(face_count * 3, dtype=np.uint64)
    for edge_index, (first, second) in enumerate(((0, 1), (1, 2), (2, 0))):
        edge_start = edge_index * face_count
        for start in range(0, face_count, _FACE_BATCH_SIZE):
            stop = min(start + _FACE_BATCH_SIZE, face_count)
            first_vertices = faces[start:stop, first].astype(np.uint64, copy=False)
            second_vertices = faces[start:stop, second].astype(np.uint64, copy=False)
            low = np.minimum(first_vertices, second_vertices)
            high = np.maximum(first_vertices, second_vertices)
            keys[edge_start + start : edge_start + stop] = (low << 32) | high
    keys.sort(kind="quicksort")
    return keys


def _sorted_edge_keys_and_indices(faces: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Sort edge keys and return their source positions for face lookup."""
    face_count = len(faces)
    keys = np.empty(face_count * 3, dtype=np.uint64)
    for edge_index, (first, second) in enumerate(((0, 1), (1, 2), (2, 0))):
        edge_start = edge_index * face_count
        for start in range(0, face_count, _FACE_BATCH_SIZE):
            stop = min(start + _FACE_BATCH_SIZE, face_count)
            first_vertices = faces[start:stop, first].astype(np.uint64, copy=False)
            second_vertices = faces[start:stop, second].astype(np.uint64, copy=False)
            low = np.minimum(first_vertices, second_vertices)
            high = np.maximum(first_vertices, second_vertices)
            keys[edge_start + start : edge_start + stop] = (low << 32) | high
    order = np.argsort(keys, kind="quicksort")
    # Sort the key buffer in place instead of making a second 64-bit array via
    # fancy indexing. The index permutation still maps sorted positions back
    # to the original face-edge positions, including groups of equal keys.
    keys.sort(kind="quicksort")
    return keys, order


def _singleton_edges(records: np.ndarray) -> np.ndarray:
    keys = records["key"]
    singleton = np.ones(len(records), dtype=bool)
    singleton[1:] &= keys[1:] != keys[:-1]
    singleton[:-1] &= keys[:-1] != keys[1:]
    return singleton


def _unique_edge_mask(records: np.ndarray) -> np.ndarray:
    keys = records["key"]
    first = np.ones(len(records), dtype=bool)
    first[1:] = keys[1:] != keys[:-1]
    return first


def _face_adjacency_pairs(faces: np.ndarray, vertex_count: int) -> np.ndarray:
    """Return face pairs sharing edges, matching Trimesh's exactly-two-edge rule."""
    if len(faces) == 0:
        return np.empty((0, 2), dtype=np.int32)
    if vertex_count > _UINT32_MAX or len(faces) * 3 > _UINT32_MAX:
        return trimesh.graph.face_adjacency(faces=faces)

    sorted_keys, edge_order = _sorted_edge_keys_and_indices(faces)
    matching_next = sorted_keys[1:] == sorted_keys[:-1]
    pair_start = matching_next.copy()
    pair_start[1:] &= ~matching_next[:-1]
    pair_start[:-1] &= ~matching_next[1:]
    starts = np.flatnonzero(pair_start)
    face_count = len(faces)
    pairs = np.empty((len(starts), 2), dtype=np.int32)
    pairs[:, 0] = edge_order[starts] % face_count
    pairs[:, 1] = edge_order[starts + 1] % face_count
    pairs.sort(axis=1)
    return pairs


def _unique_face_keep_mask(faces: np.ndarray, vertex_count: int) -> np.ndarray:
    if vertex_count > _UINT32_MAX or len(faces) > _UINT32_MAX:
        ordered = np.sort(faces, axis=1)
        _, unique_indices = np.unique(ordered, axis=0, return_index=True)
        keep = np.zeros(len(faces), dtype=bool)
        keep[unique_indices] = True
        return keep

    dtype = np.dtype([("a", np.uint32), ("b", np.uint32), ("c", np.uint32), ("face", np.uint32)])
    records = np.empty(len(faces), dtype=dtype)
    for start in range(0, len(faces), _FACE_BATCH_SIZE):
        stop = min(start + _FACE_BATCH_SIZE, len(faces))
        canonical = np.sort(faces[start:stop], axis=1)
        records["a"][start:stop] = canonical[:, 0]
        records["b"][start:stop] = canonical[:, 1]
        records["c"][start:stop] = canonical[:, 2]
        records["face"][start:stop] = np.arange(start, stop, dtype=np.uint32)
    records.sort(order=("a", "b", "c", "face"), kind="quicksort")
    first = np.ones(len(records), dtype=bool)
    first[1:] = (
        (records["a"][1:] != records["a"][:-1])
        | (records["b"][1:] != records["b"][:-1])
        | (records["c"][1:] != records["c"][:-1])
    )
    keep = np.zeros(len(faces), dtype=bool)
    keep[records["face"][first]] = True
    return keep


def _face_geometry(vertices: np.ndarray, faces: np.ndarray):
    """Yield face areas and validity flags without materializing all face coordinates."""
    for start in range(0, len(faces), _FACE_BATCH_SIZE):
        stop = min(start + _FACE_BATCH_SIZE, len(faces))
        triangles = vertices[faces[start:stop]]
        areas = trimesh.triangles.area(triangles)
        nondegenerate = trimesh.triangles.nondegenerate(triangles, areas=areas)
        yield start, stop, areas, nondegenerate


def clean_mesh(mesh: trimesh.Trimesh, settings: dict) -> trimesh.Trimesh:
    if not len(mesh.faces):
        if not len(mesh.vertices):
            return mesh
        result = mesh.copy()
        result.remove_unreferenced_vertices()
        return result

    faces = np.asarray(mesh.faces)
    keep_faces = _unique_face_keep_mask(faces, len(mesh.vertices))
    minimum_area = float(settings["min_triangle_area"])
    for start, stop, areas, nondegenerate in _face_geometry(mesh.vertices, faces):
        keep_faces[start:stop] &= nondegenerate
        if minimum_area > 0:
            keep_faces[start:stop] &= areas >= minimum_area
        del areas, nondegenerate

    minimum_component_area = float(settings["min_component_area"])
    needs_component_filter = minimum_component_area > 0 and np.any(keep_faces)
    if keep_faces.all() and not needs_component_filter:
        referenced_vertices = np.zeros(len(mesh.vertices), dtype=bool)
        referenced_vertices[faces] = True
        if referenced_vertices.all():
            return mesh

    filtered_faces = faces[keep_faces]
    if needs_component_filter and len(filtered_faces):
        adjacency = _face_adjacency_pairs(filtered_faces, len(mesh.vertices))
        edge_count = len(adjacency)
        index_dtype = np.int32 if len(filtered_faces) <= np.iinfo(np.int32).max else np.int64
        rows = np.empty(edge_count * 2, dtype=index_dtype)
        columns = np.empty(edge_count * 2, dtype=index_dtype)
        rows[:edge_count] = adjacency[:, 0]
        rows[edge_count:] = adjacency[:, 1]
        columns[:edge_count] = adjacency[:, 1]
        columns[edge_count:] = adjacency[:, 0]
        graph = coo_matrix(
            (
                np.ones(edge_count * 2, dtype=np.uint8),
                (rows, columns),
            ),
            shape=(len(filtered_faces), len(filtered_faces)),
        ).tocsr()
        del adjacency, rows, columns
        component_count, component_ids = connected_components(graph, directed=False)
        del graph
        component_areas = np.zeros(component_count, dtype=np.float64)
        for start, stop, areas, _ in _face_geometry(mesh.vertices, filtered_faces):
            component_areas += np.bincount(
                component_ids[start:stop], weights=areas, minlength=component_count
            )
            del areas
        filtered_faces = filtered_faces[component_areas[component_ids] >= minimum_component_area]
        del component_ids, component_areas

    referenced = np.zeros(len(mesh.vertices), dtype=bool)
    referenced[filtered_faces] = True
    remap = np.full(len(mesh.vertices), -1, dtype=np.int64)
    remap[referenced] = np.arange(np.count_nonzero(referenced), dtype=np.int64)
    compact_vertices = np.asarray(mesh.vertices)[referenced]
    compact_faces = remap[filtered_faces]
    return trimesh.Trimesh(vertices=compact_vertices, faces=compact_faces, process=False)


def _boundary_loops(faces: np.ndarray) -> list[list[int]]:
    if len(faces) == 0:
        return []
    if len(faces) * 3 > _UINT32_MAX or int(faces.max(initial=0)) > _UINT32_MAX:
        directed = np.concatenate((faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]))
        undirected = np.sort(directed, axis=1)
        _, inverse, counts = np.unique(undirected, axis=0, return_inverse=True, return_counts=True)
        boundary_edges = directed[counts[inverse] == 1]
    else:
        sorted_keys, edge_order = _sorted_edge_keys_and_indices(faces)
        singleton = np.ones(len(sorted_keys), dtype=bool)
        singleton[1:] &= sorted_keys[1:] != sorted_keys[:-1]
        singleton[:-1] &= sorted_keys[:-1] != sorted_keys[1:]
        boundary_ids = np.sort(edge_order[singleton])
        del sorted_keys, edge_order, singleton
        face_count = len(faces)
        face_ids = boundary_ids % face_count
        edge_kinds = boundary_ids // face_count
        boundary_edges = np.empty((len(boundary_ids), 2), dtype=faces.dtype)
        for edge_kind, pair in enumerate(((0, 1), (1, 2), (2, 0))):
            selected = edge_kinds == edge_kind
            boundary_edges[selected] = faces[face_ids[selected]][:, pair]
    outgoing: dict[int, int] = {}
    incoming: dict[int, int] = {}
    invalid_vertices: set[int] = set()
    for start, end in boundary_edges:
        start, end = int(start), int(end)
        if start in outgoing or end in incoming:
            invalid_vertices.update((start, end))
        outgoing[start] = end
        incoming[end] = start
    invalid_vertices.update(set(outgoing) ^ set(incoming))
    loops = []
    visited: set[int] = set()
    for first in outgoing:
        if first in visited or first in invalid_vertices:
            continue
        loop = []
        current = first
        while current not in visited and current not in invalid_vertices:
            visited.add(current)
            loop.append(current)
            current = outgoing.get(current, -1)
            if current == first:
                if len(loop) >= 3:
                    loops.append(loop)
                break
            if current < 0 or len(loop) > len(boundary_edges):
                break
    return loops


def _project_loop(points: np.ndarray) -> np.ndarray:
    centered = points - points.mean(axis=0)
    _, _, axes = np.linalg.svd(centered, full_matrices=False)
    return centered @ axes[:2].T


def _triangulate_simple_loop(points_2d: np.ndarray) -> list[tuple[int, int, int]] | None:
    area = 0.5 * np.sum(
        points_2d[:, 0] * np.roll(points_2d[:, 1], -1)
        - points_2d[:, 1] * np.roll(points_2d[:, 0], -1)
    )
    if abs(area) < 1e-12:
        return None
    vertices = list(range(len(points_2d)))
    orientation = 1 if area > 0 else -1
    triangles = []

    def cross(a, b, c):
        return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])

    while len(vertices) > 3:
        clipped = False
        for position, current in enumerate(vertices):
            previous = vertices[position - 1]
            following = vertices[(position + 1) % len(vertices)]
            a, b, c = points_2d[[previous, current, following]]
            if cross(a, b, c) * orientation <= 1e-12:
                continue
            inside = False
            for candidate in vertices:
                if candidate in {previous, current, following}:
                    continue
                p = points_2d[candidate]
                crosses = (
                    cross(a, b, p) * orientation >= -1e-10,
                    cross(b, c, p) * orientation >= -1e-10,
                    cross(c, a, p) * orientation >= -1e-10,
                )
                if all(crosses):
                    inside = True
                    break
            if inside:
                continue
            triangles.append((previous, current, following))
            del vertices[position]
            clipped = True
            break
        if not clipped:
            return None
    triangles.append(tuple(vertices))
    return triangles


def _hole_edge_count_table(faces: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return sorted unique packed edge keys and their distinct incident face counts.

    Matches the per-edge counting inside edge_topology_counts, including its
    deduplication of repeated (edge, face) pairs from degenerate faces.
    """
    records = _edge_records(faces, len(faces))
    keys = records["key"]
    face_ids = records["edge_id"] // 3
    edge_starts = np.flatnonzero(np.r_[True, keys[1:] != keys[:-1]])
    face_starts = np.r_[True, (keys[1:] != keys[:-1]) | (face_ids[1:] != face_ids[:-1])]
    edge_keys = keys[edge_starts]
    return edge_keys, np.add.reduceat(face_starts, edge_starts)


def _hole_edge_count_table_large(faces: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Edge counts for vertex ids beyond the packed-key range, as in edge_topology_counts."""
    edges = np.concatenate((faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]])).astype(np.int64)
    edges.sort(axis=1)
    kept = edges[:, 0] != edges[:, 1]
    edges = edges[kept]
    face_ids = np.tile(np.arange(len(faces), dtype=np.int64), 3)[kept]
    unique_edges, inverse = np.unique(edges, axis=0, return_inverse=True)
    pairs = np.unique(np.column_stack((inverse, face_ids)), axis=0)
    return unique_edges, np.bincount(pairs[:, 0], minlength=len(unique_edges))


def _hole_face_key_table(faces: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (lows, highs) sorted by (low, high) for undirected face-triple lookup.

    A face (a, b, c) with a <= b <= c and vertex ids below 2**32 maps to
    low = (a << 32) | b and high = c.
    """
    sorted_faces = np.sort(np.asarray(faces, dtype=np.uint64), axis=1)
    lows = (sorted_faces[:, 0] << 32) | sorted_faces[:, 1]
    highs = sorted_faces[:, 2]
    order = np.lexsort((highs, lows))
    return lows[order], highs[order]


def _hole_duplicate_in_table(rows: np.ndarray, triangle: np.ndarray) -> bool:
    """Check whether a sorted vertex triple exists among sorted face rows."""
    return bool(np.any(np.all(rows == triangle, axis=1)))


def _hole_edge_over_limit_large(
    unique_edges: np.ndarray,
    edge_counts: np.ndarray,
    extra_edge_counts: dict,
    key: tuple[int, int],
    multiplicity: int,
) -> bool:
    """Non-manifold check for a single edge beyond the packed-key range."""
    edge = np.asarray(key, dtype=unique_edges.dtype)
    existing = int(edge_counts[np.flatnonzero(np.all(unique_edges == edge, axis=1))].sum())
    return existing + extra_edge_counts.get(key, 0) + multiplicity > 2


def _hole_reject(summary: dict, reason: str) -> None:
    rejected = summary["rejected"]
    rejected[reason] = rejected.get(reason, 0) + 1


def _shift_hole_fill_locations(metrics: dict, source_origin: np.ndarray | None) -> dict:
    """Move recorded fill locations from the centered frame into the source frame."""
    if source_origin is None or not metrics.get("fills"):
        return metrics
    shifted = dict(metrics)
    fills = []
    for record in metrics["fills"]:
        record = dict(record)
        record["center"] = [
            float(value + origin)
            for value, origin in zip(record["center"], source_origin, strict=True)
        ]
        record["bounds"] = [
            [float(value + origin) for value, origin in zip(corner, source_origin, strict=True)]
            for corner in record["bounds"]
        ]
        fills.append(record)
    shifted["fills"] = fills
    return shifted


def fill_holes(
    mesh: trimesh.Trimesh,
    settings: dict,
    log=lambda message: None,
    evidence: dict | None = None,
    metrics: dict | None = None,
) -> trimesh.Trimesh:
    """Fill small boundary loops whose patches keep the mesh manifold.

    Each boundary loop is accepted or rejected atomically. A patch is rejected
    when it would create a non-manifold edge, duplicate an existing face, or,
    when evidence positions are provided, when any fill-triangle centroid has
    no Gaussian surface within the evidence tolerance. Every loop is recorded
    in the metrics with its location and rejection reason.
    """
    result = mesh
    faces_to_add = []
    vertices = np.asarray(mesh.vertices)
    maximum_edges = int(settings["max_boundary_edges"])
    maximum_diameter = float(settings["max_diameter"])
    loops = _boundary_loops(mesh.faces)
    summary: dict = {
        "boundary_loops": len(loops),
        "accepted": {"loops": 0, "triangles": 0, "area": 0.0},
        "rejected": {},
        "fills": [],
    }
    if not loops:
        if metrics is not None:
            metrics.update(summary)
        return result

    fits_packing = len(mesh.vertices) <= _UINT32_MAX
    if fits_packing:
        edge_keys, edge_counts = _hole_edge_count_table(mesh.faces)
        face_lows, face_highs = _hole_face_key_table(mesh.faces)
    else:
        edge_keys, edge_counts = _hole_edge_count_table_large(mesh.faces)
        face_rows = np.unique(np.sort(np.asarray(mesh.faces, dtype=np.int64), axis=1), axis=0)
        face_lows = None
    extra_edge_counts: dict[int, int] = {}
    accepted_face_triples: set[tuple[int, int, int]] = set()
    evidence_tree = None
    evidence_tolerance = 0.0
    if evidence is not None:
        evidence_tree = cKDTree(np.asarray(evidence["positions"], dtype=np.float32))
        evidence_tolerance = float(evidence["tolerance"])
    for loop in loops:
        loop_points = vertices[loop]
        record: dict = {
            "accepted": False,
            "reason": None,
            "edges": len(loop),
            "triangles": None,
            "area": None,
            "center": [float(value) for value in loop_points.mean(axis=0)],
            "bounds": [
                [float(value) for value in loop_points.min(axis=0)],
                [float(value) for value in loop_points.max(axis=0)],
            ],
            "evidence_distance_min": None,
            "evidence_distance_median": None,
        }
        summary["fills"].append(record)
        if evidence_tree is not None:
            distances, _ = evidence_tree.query(loop_points, workers=-1)
            record["evidence_distance_min"] = float(distances.min())
            record["evidence_distance_median"] = float(np.median(distances))
        if len(loop) > maximum_edges:
            log(
                f"Hole filling skipped: boundary edge count {len(loop)} "
                f"exceeds limit {maximum_edges}"
            )
            record["reason"] = "max_boundary_edges"
            _hole_reject(summary, record["reason"])
            continue
        diameter = float(np.linalg.norm(loop_points.max(axis=0) - loop_points.min(axis=0)))
        if diameter > maximum_diameter:
            log(
                f"Hole filling skipped: diameter {diameter:.6g} "
                f"exceeds limit {maximum_diameter:.6g}"
            )
            record["reason"] = "max_diameter"
            _hole_reject(summary, record["reason"])
            continue
        fill_loop = loop[::-1]
        points = vertices[fill_loop]
        triangles = _triangulate_simple_loop(_project_loop(points))
        if triangles is None:
            log("Hole filling skipped: boundary is self-intersecting or degenerate")
            record["reason"] = "self_intersecting"
            _hole_reject(summary, record["reason"])
            continue
        patch_faces = np.asarray(
            [tuple(fill_loop[index] for index in face) for face in triangles], dtype=np.int64
        )
        if any(len(set(face)) != 3 for face in patch_faces):
            log("Hole filling skipped: triangulation produced degenerate triangles")
            record["reason"] = "degenerate_triangulation"
            _hole_reject(summary, record["reason"])
            continue
        patch_points = vertices[patch_faces]
        record["triangles"] = int(len(patch_faces))
        record["area"] = float(
            np.linalg.norm(
                np.cross(
                    patch_points[:, 1] - patch_points[:, 0],
                    patch_points[:, 2] - patch_points[:, 0],
                ),
                axis=1,
            ).sum()
            / 2.0
        )
        edges = np.concatenate(
            (patch_faces[:, [0, 1]], patch_faces[:, [1, 2]], patch_faces[:, [2, 0]])
        )
        edges.sort(axis=1)
        if fits_packing:
            patch_keys = (edges[:, 0].astype(np.uint64) << 32) | edges[:, 1].astype(np.uint64)
            patch_keys, patch_multiplicity = np.unique(patch_keys, return_counts=True)
            positions = np.searchsorted(edge_keys, patch_keys)
            positions = np.minimum(positions, len(edge_keys) - 1)
            hits = edge_keys[positions] == patch_keys
            existing = np.where(hits, edge_counts[positions], 0)
            extra = np.fromiter(
                (extra_edge_counts.get(int(key), 0) for key in patch_keys),
                dtype=np.int64,
                count=len(patch_keys),
            )
            unsafe = existing + extra + patch_multiplicity > 2
        else:
            multiplicities: dict[tuple[int, int], int] = {}
            for edge in edges:
                key = (int(edge[0]), int(edge[1]))
                multiplicities[key] = multiplicities.get(key, 0) + 1
            patch_keys = list(multiplicities)
            patch_multiplicity = list(multiplicities.values())
            unsafe = np.array(
                [
                    _hole_edge_over_limit_large(
                        edge_keys, edge_counts, extra_edge_counts, key, multiplicity
                    )
                    for key, multiplicity in zip(patch_keys, patch_multiplicity, strict=True)
                ],
                dtype=bool,
            )
        if np.any(unsafe):
            log(
                f"Hole filling rejected: a {len(loop)}-edge boundary loop patch "
                "would create non-manifold edges"
            )
            record["reason"] = "non_manifold_edges"
            _hole_reject(summary, record["reason"])
            continue
        if fits_packing:
            sorted_patches = np.sort(patch_faces.astype(np.uint64), axis=1)
            patch_lows = (sorted_patches[:, 0] << 32) | sorted_patches[:, 1]
            patch_highs = sorted_patches[:, 2]
        else:
            patch_lows = None
            patch_highs = None
        duplicate = False
        for position, patch_face in enumerate(patch_faces):
            triple = tuple(sorted(int(value) for value in patch_face))
            if triple in accepted_face_triples:
                duplicate = True
                break
            if fits_packing:
                low = int(patch_lows[position])
                start = int(np.searchsorted(face_lows, low, side="left"))
                stop = int(np.searchsorted(face_lows, low, side="right"))
                if stop > start and np.any(face_highs[start:stop] == int(patch_highs[position])):
                    duplicate = True
                    break
            elif _hole_duplicate_in_table(face_rows, sorted(patch_face)):
                duplicate = True
                break
        if duplicate:
            log(
                f"Hole filling rejected: a {len(loop)}-edge boundary loop patch "
                "would duplicate existing faces"
            )
            record["reason"] = "duplicate_faces"
            _hole_reject(summary, record["reason"])
            continue
        if evidence_tree is not None:
            centroids = patch_points.mean(axis=1)
            distances, _ = evidence_tree.query(centroids, workers=-1)
            if np.any(distances > evidence_tolerance):
                log(
                    f"Hole filling rejected: a {len(loop)}-edge boundary loop patch "
                    "lacks surface evidence"
                )
                record["reason"] = "no_surface_evidence"
                _hole_reject(summary, record["reason"])
                continue
        for key, multiplicity in zip(patch_keys, patch_multiplicity, strict=True):
            extra_edge_counts[int(key) if fits_packing else key] = extra_edge_counts.get(
                int(key) if fits_packing else key, 0
            ) + int(multiplicity)
        accepted_face_triples.update(
            tuple(int(value) for value in face) for face in np.sort(patch_faces, axis=1)
        )
        faces_to_add.extend(tuple(fill_loop[index] for index in face) for face in triangles)
        record["accepted"] = True
        summary["accepted"]["loops"] += 1
        summary["accepted"]["triangles"] += int(len(patch_faces))
        summary["accepted"]["area"] += float(record["area"])
    if faces_to_add:
        result = mesh.copy()
        result.faces = np.vstack((result.faces, np.asarray(faces_to_add, dtype=np.int64)))
    accepted = summary["accepted"]
    if accepted["loops"]:
        log(
            f"Hole filling accepted {accepted['loops']} of {summary['boundary_loops']} "
            f"boundary loops: {accepted['triangles']} triangles, area {accepted['area']:.6g}"
        )
    if metrics is not None:
        metrics.update(summary)
    return result


def _sharp_face_pairs(vertices: np.ndarray, faces: np.ndarray, pairs: np.ndarray) -> np.ndarray:
    """Return sharp creases formed by two distinct, non-degenerate faces."""
    left_area, left_normal = _face_geometry_arrays(vertices, faces[pairs[:, 0]])
    right_area, right_normal = _face_geometry_arrays(vertices, faces[pairs[:, 1]])
    dot = np.einsum("ij,ij->i", left_normal, right_normal)
    return (pairs[:, 0] != pairs[:, 1]) & (left_area > 0) & (right_area > 0) & (dot <= np.sqrt(0.5))


def _pin_packed_creases(
    vertices: np.ndarray, faces: np.ndarray, records: np.ndarray, fixed: np.ndarray
) -> None:
    keys = records["key"]
    for start in range(0, len(keys) - 1, _FACE_BATCH_SIZE):
        stop = min(start + _FACE_BATCH_SIZE, len(keys) - 1)
        pairs = np.flatnonzero(keys[start:stop] == keys[start + 1 : stop + 1]) + start
        # An edge is a crease only when exactly two faces share it.
        pairs = pairs[(pairs == 0) | (keys[pairs] != keys[pairs - 1])]
        pairs = pairs[
            (pairs == len(keys) - 2) | (keys[pairs] != keys[np.minimum(pairs + 2, len(keys) - 1)])
        ]
        face_pairs = np.column_stack((records["edge_id"][pairs], records["edge_id"][pairs + 1]))
        face_pairs //= 3
        sharp_keys = keys[pairs[_sharp_face_pairs(vertices, faces, face_pairs)]]
        fixed[sharp_keys >> 32] = True
        fixed[sharp_keys & _UINT32_MAX] = True


def _smoothing_usd_origin(
    vertices: np.ndarray, source_origin: np.ndarray, referenced: np.ndarray | None
) -> np.ndarray:
    # Trimesh bounds exclude unreferenced vertices. Find the same extrema
    # without materializing a second world-space copy of every vertex.
    if referenced is None:
        low, high = vertices.min(axis=0), vertices.max(axis=0)
    else:
        low = vertices.min(axis=0, where=referenced[:, None], initial=np.inf)
        high = vertices.max(axis=0, where=referenced[:, None], initial=-np.inf)
    return ((low + source_origin) + (high + source_origin)) * 0.5


def _smoothing_crosses(
    vertices: np.ndarray,
    faces: np.ndarray,
    world_origin: np.ndarray | None = None,
    usd_origin: np.ndarray | None = None,
) -> np.ndarray:
    triangles = vertices[faces]
    if world_origin is not None:
        triangles += world_origin
        if usd_origin is not None:
            triangles -= usd_origin
        triangles = triangles.astype(np.float32).astype(np.float64)
        if usd_origin is not None:
            triangles += usd_origin
    return _triangle_crosses(triangles)


def _smoothing_rejections(
    candidate_cross: np.ndarray, previous_cross: np.ndarray, source_cross: np.ndarray
) -> np.ndarray:
    candidate_area = np.einsum("ij,ij->i", candidate_cross, candidate_cross)
    previous_area = np.einsum("ij,ij->i", previous_cross, previous_cross)
    source_area = np.einsum("ij,ij->i", source_cross, source_cross)
    source_valid = np.isfinite(source_area) & (source_area > _SMOOTH_MIN_DOUBLE_AREA_SQUARED)
    previous_valid = np.isfinite(previous_area) & (previous_area > _SMOOTH_MIN_DOUBLE_AREA_SQUARED)
    source_dot = np.einsum("ij,ij->i", candidate_cross, source_cross)
    previous_dot = np.einsum("ij,ij->i", candidate_cross, previous_cross)
    return (
        ~np.isfinite(candidate_area)
        | ((source_valid | previous_valid) & (candidate_area <= _SMOOTH_MIN_DOUBLE_AREA_SQUARED))
        | (source_valid & ((candidate_area < 0.15**2 * source_area) | (source_dot <= 0)))
        | (previous_valid & (previous_dot <= 0))
    )


def _limit_smoothing_step(
    candidate: np.ndarray,
    previous: np.ndarray,
    source: np.ndarray,
    faces: np.ndarray,
    source_origin: np.ndarray,
    referenced: np.ndarray | None,
) -> np.ndarray:
    source_usd = _smoothing_usd_origin(source, source_origin, referenced)
    previous_usd = _smoothing_usd_origin(previous, source_origin, referenced)
    rejected = np.empty(len(source), dtype=bool)
    changed = np.empty(len(source), dtype=bool)
    damped = np.zeros(len(source), dtype=np.uint8)
    last_candidate_usd = None
    for attempt in range(_SMOOTH_MAX_RETRIES + 1):
        rejected.fill(False)
        candidate_usd = _smoothing_usd_origin(candidate, source_origin, referenced)
        recentered = not np.array_equal(candidate_usd, last_candidate_usd)
        representations = (
            (None, None, None, None),
            (source_origin, None, None, None),
            (source_origin, candidate_usd, previous_usd, source_usd),
        )
        for start in range(0, len(faces), _FACE_BATCH_SIZE):
            batch = faces[start : start + _FACE_BATCH_SIZE]
            # Every rejected face touched a marked vertex. On retry this
            # includes the old failures as well as any newly affected faces.
            affected = batch[np.any(changed[batch], axis=1)] if attempt else batch
            for world, candidate_center, previous_center, source_center in representations:
                inspected = batch if candidate_center is not None and recentered else affected
                if not len(inspected):
                    continue
                with np.errstate(over="ignore", invalid="ignore"):
                    source_cross = _smoothing_crosses(source, inspected, world, source_center)
                    previous_cross = (
                        source_cross
                        if previous is source
                        else _smoothing_crosses(previous, inspected, world, previous_center)
                    )
                    candidate_cross = _smoothing_crosses(
                        candidate, inspected, world, candidate_center
                    )
                    unsafe = _smoothing_rejections(candidate_cross, previous_cross, source_cross)
                rejected[inspected[unsafe]] = True
        if not rejected.any():
            return candidate
        if attempt == _SMOOTH_MAX_RETRIES:
            break
        # Persistently unsafe moves are rejected locally. This lets ordinary
        # smoothing continue around very thin or precision-sensitive faces.
        damped[rejected] += 1
        reset = rejected & ((damped > 2) | (attempt == _SMOOTH_MAX_RETRIES - 1))
        soften = rejected & ~reset
        candidate[reset] = previous[reset]
        offsets = candidate[soften] - previous[soften]
        candidate[soften] = previous[soften] + 0.5 * offsets
        rejected, changed = changed, rejected
        last_candidate_usd = candidate_usd
    return previous


def smooth_mesh(
    mesh: trimesh.Trimesh, settings: dict, *, source_origin: np.ndarray | None = None
) -> trimesh.Trimesh:
    if int(settings["iterations"]) <= 0 or len(mesh.vertices) == 0:
        return mesh
    result = mesh.copy()
    source = np.asarray(mesh.vertices)
    faces = np.asarray(mesh.faces)
    vertex_count = len(source)
    fixed = np.zeros(vertex_count, dtype=bool)
    if len(faces) == 0:
        return result
    if vertex_count > _UINT32_MAX or len(faces) * 3 > _UINT32_MAX:
        edge_dtype = np.int32 if vertex_count <= np.iinfo(np.int32).max else np.int64
        face_count = len(result.faces)
        directed = np.empty((face_count * 6, 2), dtype=edge_dtype)
        for edge_index, (start, end) in enumerate(((0, 1), (1, 2), (2, 0))):
            forward = slice(edge_index * face_count, (edge_index + 1) * face_count)
            reverse = slice((edge_index + 3) * face_count, (edge_index + 4) * face_count)
            directed[forward] = result.faces[:, [start, end]]
            directed[reverse] = result.faces[:, [end, start]]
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
    else:
        records = _edge_records(faces, vertex_count)
        _pin_packed_creases(source, faces, records, fixed)
        unique_keys = records["key"][_unique_edge_mask(records)]
        if settings["preserve_boundary"]:
            boundary_keys = records["key"][_singleton_edges(records)]
            fixed[boundary_keys >> 32] = True
            fixed[boundary_keys & _UINT32_MAX] = True
            del boundary_keys
        del records
        edge_count = len(unique_keys)
        edge_dtype = np.int32 if vertex_count <= np.iinfo(np.int32).max else np.int64
        left = (unique_keys >> 32).astype(edge_dtype)
        right = (unique_keys & _UINT32_MAX).astype(edge_dtype)
        rows = np.empty(edge_count * 2, dtype=edge_dtype)
        columns = np.empty(edge_count * 2, dtype=edge_dtype)
        rows[:edge_count] = left
        rows[edge_count:] = right
        columns[:edge_count] = right
        columns[edge_count:] = left
        adjacency = coo_matrix(
            (np.ones(edge_count * 2, dtype=np.uint8), (rows, columns)),
            shape=(vertex_count, vertex_count),
        ).tocsr()
        del unique_keys, left, right, rows, columns
    degrees = np.asarray(adjacency.sum(axis=1)).ravel()
    isolated = degrees == 0
    fixed |= isolated
    if fixed.all():
        return result
    referenced = ~isolated if isolated.any() else None
    vertices = source
    if source_origin is None:
        source_origin = np.zeros(3)
    degree_divisors = np.maximum(degrees[:, None], 1.0)
    lam = float(settings["lambda"])
    mu = float(settings["mu"])
    for _ in range(int(settings["iterations"])):
        for coefficient in (lam, mu):
            updated = adjacency @ vertices
            np.divide(updated, degree_divisors, out=updated)
            np.subtract(updated, vertices, out=updated)
            np.multiply(coefficient, updated, out=updated)
            np.add(vertices, updated, out=updated)
            np.copyto(updated, vertices, where=fixed[:, None])
            vertices = _limit_smoothing_step(
                updated, vertices, source, faces, source_origin, referenced
            )
    result.vertices = vertices
    return result


def _boundary_edges(faces: np.ndarray, *, return_topology: bool = False):
    """Return boundary edge vertex pairs and, optionally, topology counts."""
    if len(faces) * 3 > _UINT32_MAX or int(faces.max(initial=0)) > _UINT32_MAX:
        edges = np.concatenate((faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]))
        edges.sort(axis=1)
        unique, counts = np.unique(edges, axis=0, return_counts=True)
        boundary = unique[counts == 1]
        if not return_topology:
            return boundary
        return boundary, {
            "boundary_edges": int(np.count_nonzero(counts == 1)),
            "non_manifold_edges": int(np.count_nonzero(counts >= 3)),
        }
    sorted_keys = _sorted_edge_keys(faces)
    singleton = _singleton_edges_from_keys(sorted_keys)
    boundary_keys = sorted_keys[singleton]
    boundary = np.column_stack(
        (
            (boundary_keys >> 32).astype(np.int64),
            (boundary_keys & _UINT32_MAX).astype(np.int64),
        )
    )
    if not return_topology:
        return boundary
    group_ends = np.empty(len(sorted_keys), dtype=bool)
    group_ends[:-1] = sorted_keys[:-1] != sorted_keys[1:]
    group_ends[-1] = True
    non_manifold = (
        group_ends[2:]
        & (sorted_keys[2:] == sorted_keys[1:-1])
        & (sorted_keys[1:-1] == sorted_keys[:-2])
    )
    return boundary, {
        "boundary_edges": int(np.count_nonzero(singleton)),
        "non_manifold_edges": int(np.count_nonzero(non_manifold)),
    }


def _compact_faces(faces: np.ndarray, referenced: np.ndarray) -> np.ndarray:
    compact = np.empty(faces.shape, dtype=np.int64)
    for start in range(0, len(faces), _FACE_BATCH_SIZE):
        stop = min(start + _FACE_BATCH_SIZE, len(faces))
        compact[start:stop] = np.searchsorted(referenced, faces[start:stop])
    return compact


def _restore_collapses(
    vertices: np.ndarray,
    faces: np.ndarray,
    points: np.ndarray,
    triangles: np.ndarray,
    collapses: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Undo contraction groups incident to newly pinched edges.

    Returns the restored points, triangles, and the number of vertices whose
    original coordinates were reinstated. The candidate passes through
    unchanged when its compact vertex order cannot be verified.
    """
    if not len(collapses):
        return points, triangles, 0
    ids = np.arange(len(vertices))
    roots = ids.copy()
    roots[collapses[:, 1]] = collapses[:, 0]
    while not np.array_equal(roots, roots[roots]):
        roots = roots[roots]

    def remap():
        mapped = roots[faces]
        a, b, c = mapped.T
        return mapped[(a != b) & (b != c) & (c != a)]

    mapped = remap()
    # Verify compact vertex order before associating output positions with roots.
    referenced = np.unique(mapped)
    if len(referenced) != len(points) or not np.array_equal(referenced[triangles], mapped):
        return points, triangles, 0
    positions = vertices.copy()
    positions[referenced] = points
    restored = 0
    for _ in range(5):
        keys = _sorted_edge_keys(mapped)
        bad = keys[2:][keys[2:] == keys[:-2]]
        if not len(bad):
            break
        restore = np.isin(roots, np.r_[bad >> 32, bad & _UINT32_MAX].astype(np.int64))
        affected = restore & (roots != ids)
        if not np.any(affected):
            break
        restored += int(np.count_nonzero(affected))
        roots[restore] = ids[restore]
        positions[restore] = vertices[restore]
        mapped = remap()
    referenced = np.unique(mapped)
    return positions[referenced], _compact_faces(mapped, referenced), restored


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
    before_boundary: int,
    before_points: np.ndarray | None,
) -> tuple[np.ndarray | None, np.ndarray, int, str | None]:
    """Run one simplification candidate and validate it against the input topology.

    Returns candidate points (None when rejected), candidate triangles, the
    number of restored vertices, and the rejection reason when applicable.
    """
    import fast_simplification

    points, triangles, collapses = fast_simplification.simplify(
        vertices,
        faces,
        target_count=target_count,
        preserve_border=preserve_border,
        return_collapses=True,
    )
    points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    triangles = np.asarray(triangles, dtype=np.int64).reshape(-1, 3)
    restored = 0
    pairs, counts = _boundary_edges(triangles, return_topology=True)
    if counts["non_manifold_edges"] > before_counts["non_manifold_edges"]:
        points, triangles, restored = _restore_collapses(
            vertices, faces, points, triangles, collapses
        )
        pairs, counts = _boundary_edges(triangles, return_topology=True)
    del collapses
    if not len(triangles):
        return None, triangles, restored, "empty result"
    if counts["non_manifold_edges"] > before_counts["non_manifold_edges"]:
        return None, triangles, restored, "non-manifold edges"
    if preserve_border and len(pairs) != before_boundary:
        return None, triangles, restored, "boundary edge count"
    if preserve_border and len(pairs):
        distance, _ = cKDTree(points[np.unique(pairs)]).query(before_points)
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
):
    """Try each candidate target; returns (points, triangles) or None to keep the input."""
    before, before_counts = _boundary_edges(faces, return_topology=True)
    before_boundary = len(before)
    before_points = vertices[np.unique(before)] if preserve_border else None
    del before
    attempts: list[dict] = []
    accepted = None
    for target_count in candidates:
        points, triangles, restored, reason = _simplify_attempt(
            vertices,
            faces,
            int(target_count),
            preserve_border,
            before_counts,
            before_boundary,
            before_points,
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


def simplify_mesh(
    mesh: trimesh.Trimesh,
    settings: dict,
    *,
    scratch_dir: str | Path | None = None,
    log=log_message,
    metrics: dict | None = None,
) -> trimesh.Trimesh:
    """Simplify a mesh; ``scratch_dir`` enables file-backed, consuming input mode.

    Candidates that add non-manifold edges or move protected border vertices
    are rejected. A milder target is retried once, and the input mesh is kept
    when no candidate preserves topology.
    """
    face_count = len(mesh.faces)
    if face_count < 4:
        return mesh.copy()
    target = settings.get("target_face_count")
    primary = (
        int(target)
        if target is not None
        else max(4, int(face_count * float(settings["target_face_ratio"])))
    )
    primary = max(4, primary)
    if primary >= face_count:
        return mesh
    preserve_border = settings.get("preserve_border", True)
    if target is not None:
        fallback = (primary + face_count + 1) // 2
    else:
        ratio = float(settings["target_face_ratio"])
        fallback = max(4, int(face_count * (1.0 + ratio) / 2.0))
    fallback = min(max(fallback, primary), face_count - 1)
    candidates = (primary,) if fallback <= primary else (primary, fallback)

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
    if outcome is None:
        log("[simplification] kept the input mesh: no candidate preserved topology")
    return trimesh.Trimesh(vertices=points, faces=triangles, process=False)


def _triangle_crosses(triangles: np.ndarray) -> np.ndarray:
    return np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])


def _face_geometry_arrays(vertices: np.ndarray, faces: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    cross = _triangle_crosses(vertices[faces])
    double_area = np.linalg.norm(cross, axis=1)
    normals = cross / np.maximum(double_area[:, None], 1e-30)
    return double_area * 0.5, normals


def _plane_hypotheses(
    centers: np.ndarray,
    normals: np.ndarray,
    areas: np.ndarray,
    up: np.ndarray,
    enabled: list[str],
    voxel_size: float,
) -> list[tuple[str, np.ndarray, float]]:
    heights = centers @ up
    hypotheses: list[tuple[str, np.ndarray, float]] = []
    if "floor" in enabled or "ceiling" in enabled:
        horizontal = np.abs(normals @ up) >= np.cos(np.deg2rad(30))
        lower, upper = np.quantile(heights, [0.005, 0.995])
        bins = np.arange(lower, max(upper, lower + 3 * voxel_size) + voxel_size, voxel_size)
        if len(bins) >= 4:
            candidate_heights: list[tuple[float, set[str]]] = []
            quantiles = {"floor": 0.85, "ceiling": 0.15}
            for kind in ("floor", "ceiling"):
                cutoff = float(np.quantile(heights, quantiles[kind]))
                side = heights <= cutoff if kind == "floor" else heights >= cutoff
                side_mask = horizontal & side & (areas > 0)
                if not np.any(side_mask):
                    continue
                side_histogram, _ = np.histogram(
                    heights[side_mask], bins=bins, weights=areas[side_mask]
                )
                scores = np.convolve(side_histogram.astype(np.float64), np.ones(3), mode="same")
                if len(scores) != len(side_histogram):
                    continue
                padded = np.pad(scores, (1, 1))
                peaks = np.flatnonzero(
                    (padded[1:-1] >= padded[:-2])
                    & (padded[1:-1] >= padded[2:])
                    & (scores >= scores.max(initial=0.0) * 0.02)
                )
                if not len(peaks):
                    continue
                selected: list[tuple[float, float]] = []
                for index in peaks[np.argsort(scores[peaks])[::-1]]:
                    if len(selected) >= 6:
                        break
                    first_bin = max(0, int(index) - 1)
                    last_boundary = min(len(side_histogram), int(index) + 2)
                    supported = (
                        side_mask & (heights >= bins[first_bin]) & (heights < bins[last_boundary])
                    )
                    if not np.any(supported):
                        continue
                    height = float(np.average(heights[supported], weights=areas[supported]))
                    if any(abs(height - previous) <= 3 * voxel_size for previous, _ in selected):
                        continue
                    selected.append((height, float(scores[index])))
                for height, _ in selected:
                    match = next(
                        (
                            record
                            for record in candidate_heights
                            if abs(record[0] - height) <= 3 * voxel_size
                        ),
                        None,
                    )
                    if match is None:
                        candidate_heights.append((height, {kind}))
                    else:
                        match[1].add(kind)

            for height, _ in candidate_heights:
                hypotheses.append(("horizontal", up.copy(), -height))
    if "walls" in enabled:
        vertical_indices = np.flatnonzero(
            (np.abs(normals @ up) < np.sin(np.deg2rad(25))) & (areas > 0)
        )
        if len(vertical_indices):
            generator = np.random.default_rng(73)
            sampled_indices = generator.choice(
                vertical_indices,
                size=min(80_000, len(vertical_indices)),
                replace=False,
                p=areas[vertical_indices] / areas[vertical_indices].sum(),
            )
            origin = centers.mean(axis=0)
            points = centers[sampled_indices] - origin
            try:
                import open3d as o3d
            except ImportError as error:
                raise RuntimeError("Open3D is required for wall plane detection") from error
            o3d.utility.random.seed(73)
            for _ in range(12):
                if len(points) < 500:
                    break
                cloud = o3d.geometry.PointCloud()
                cloud.points = o3d.utility.Vector3dVector(points)
                equation, inliers = cloud.segment_plane(
                    distance_threshold=0.9 * voxel_size,
                    ransac_n=3,
                    num_iterations=1600,
                    probability=1.0,
                )
                if len(inliers) < 250:
                    break
                normal = np.asarray(equation[:3], dtype=np.float64)
                if abs(normal @ up) < np.sin(np.deg2rad(15)):
                    hypotheses.append(("walls", normal, float(equation[3] - origin @ normal)))
                keep = np.ones(len(points), dtype=bool)
                keep[np.asarray(inliers, dtype=np.int64)] = False
                points = points[keep]
    return hypotheses


def _plane_components(
    centers: np.ndarray,
    normals: np.ndarray,
    areas: np.ndarray,
    adjacency: np.ndarray,
    normal: np.ndarray,
    offset: float,
    kind: str,
    voxel_size: float,
) -> list[np.ndarray]:
    alignment = np.abs(normals @ normal)
    eligible = (
        (alignment >= np.cos(np.deg2rad(48)))
        & (np.abs(centers @ normal + offset) <= 2.4 * voxel_size)
        & (areas > 0)
    )
    faces = np.flatnonzero(eligible)
    if not len(faces):
        return []
    local_index = np.full(len(areas), -1, dtype=np.int32)
    local_index[faces] = np.arange(len(faces), dtype=np.int32)
    linked_faces = local_index[adjacency]
    linked_faces = linked_faces[np.all(linked_faces >= 0, axis=1)]
    graph = csr_matrix(
        (
            np.ones(len(linked_faces), dtype=np.uint8),
            (linked_faces[:, 0], linked_faces[:, 1]),
        ),
        shape=(len(faces), len(faces)),
    )
    _, labels = connected_components(graph, directed=False)
    component_areas = np.bincount(labels, weights=areas[faces])
    component_counts = np.bincount(labels)
    minimum_area = max(4.0 * voxel_size * voxel_size, float(component_areas.max()) * 0.20)
    ordered_components = np.argsort(component_areas)[::-1]
    regions = []
    for component in ordered_components:
        if component_counts[component] < 50 or component_areas[component] < minimum_area:
            continue
        regions.append(faces[labels == component])
        if len(regions) == 2:
            break
    return regions


def _refit_plane(
    centers: np.ndarray,
    areas: np.ndarray,
    normal: np.ndarray,
    kind: str,
    up: np.ndarray,
    voxel_size: float,
) -> tuple[np.ndarray, float]:
    fitted_normal = normal.copy()
    offset = -float(np.average(centers @ fitted_normal, weights=areas))
    for _ in range(5):
        residual = np.abs(centers @ fitted_normal + offset)
        weights = areas * np.minimum(1.0, voxel_size / np.maximum(residual, 1e-30))
        center = np.average(centers, axis=0, weights=weights)
        local = centers - center
        _, vectors = np.linalg.eigh((local * weights[:, None]).T @ local)
        candidate = vectors[:, 0]
        if candidate @ normal < 0:
            candidate = -candidate
        is_horizontal = abs(candidate @ up) >= np.cos(np.deg2rad(10))
        is_vertical = abs(candidate @ up) <= np.sin(np.deg2rad(15))
        if (kind in {"floor", "ceiling", "horizontal"} and is_horizontal) or (
            kind == "walls" and is_vertical
        ):
            fitted_normal = candidate
        offset = -float(center @ fitted_normal)
    if kind == "floor" and fitted_normal @ up < 0:
        fitted_normal = -fitted_normal
        offset = -offset
    return fitted_normal, offset


def _plane_quality_metrics(
    vertices: np.ndarray,
    faces: np.ndarray,
    patch: np.ndarray,
    normal: np.ndarray,
    offset: float,
    sample_faces: np.ndarray,
) -> dict[str, float]:
    triangles = vertices[faces[patch[sample_faces]]]
    _, face_normals = _face_geometry_arrays(
        triangles.reshape(-1, 3),
        np.arange(len(triangles) * 3, dtype=np.int64).reshape(-1, 3),
    )
    centers = triangles.mean(axis=1)
    distances = np.abs(centers @ normal + offset)
    angles = np.degrees(np.arccos(np.clip(np.abs(face_normals @ normal), 0.0, 1.0)))
    return {
        "distance_p50": float(np.percentile(distances, 50)),
        "distance_p95": float(np.percentile(distances, 95)),
        "normal_angle_p95_degrees": float(np.percentile(angles, 95)),
    }


def _lossless_merge_patch(
    points: np.ndarray,
    faces: np.ndarray,
    vertex_ids: np.ndarray,
    anchors: np.ndarray,
    unique_edges: np.ndarray,
    edge_multiplicity: np.ndarray,
) -> tuple[np.ndarray, np.ndarray] | None:
    if np.any(edge_multiplicity > 2) or not np.any(edge_multiplicity == 1):
        return None
    anchor_indices = np.flatnonzero(anchors)
    anchor_keys = {tuple(points[index]) for index in anchor_indices}
    if len(anchor_keys) != len(anchor_indices):
        return None

    import fast_simplification

    try:
        merged_points, merged_faces = fast_simplification.simplify(
            points,
            faces,
            lossless=True,
            preserve_border=True,
        )
    except (RuntimeError, TypeError, ValueError):
        return None
    merged_points = np.asarray(merged_points, dtype=np.float64)
    merged_faces = np.asarray(merged_faces, dtype=np.int64)
    if len(merged_faces) >= len(faces) or not len(merged_faces):
        return None
    if not anchor_keys.issubset({tuple(point) for point in merged_points}):
        return None
    merged_areas, _ = _face_geometry_arrays(merged_points, merged_faces)
    if np.any(merged_areas <= 1e-12):
        return None

    input_boundary = unique_edges[edge_multiplicity == 1]
    expected_boundary = {
        tuple(sorted((tuple(points[first]), tuple(points[second]))))
        for first, second in input_boundary
    }
    output_edges = np.concatenate(
        (merged_faces[:, [0, 1]], merged_faces[:, [1, 2]], merged_faces[:, [2, 0]])
    )
    output_edges.sort(axis=1)
    output_unique_edges, output_counts = np.unique(output_edges, axis=0, return_counts=True)
    output_boundary = output_unique_edges[output_counts == 1]
    actual_boundary = {
        tuple(sorted((tuple(merged_points[first]), tuple(merged_points[second]))))
        for first, second in output_boundary
    }
    if actual_boundary != expected_boundary:
        return None
    return merged_points, merged_faces


def _detect_plane_regions(
    vertices: np.ndarray,
    faces: np.ndarray,
    up: np.ndarray,
    enabled: list[str],
    voxel_size: float,
    orientation_sign: float,
) -> list[tuple[str, np.ndarray, np.ndarray, float, np.ndarray]]:
    centers = vertices[faces].mean(axis=1)
    areas, normals = _face_geometry_arrays(vertices, faces)
    adjacency = _face_adjacency_pairs(faces, len(vertices))
    regions = []
    accepted_faces = np.zeros(len(faces), dtype=bool)
    for kind, candidate_normal, candidate_offset in _plane_hypotheses(
        centers, normals, areas, up, enabled, voxel_size
    ):
        patches = _plane_components(
            centers,
            normals,
            areas,
            adjacency,
            candidate_normal,
            candidate_offset,
            kind,
            voxel_size,
        )
        for patch in patches:
            if np.count_nonzero(accepted_faces[patch]) >= 0.8 * len(patch):
                continue
            normal, offset = _refit_plane(
                centers[patch], areas[patch], candidate_normal, kind, up, voxel_size
            )
            overlap_mask = np.zeros(len(faces), dtype=bool)
            overlap_mask[patch] = True
            for _ in range(2):
                refined_patches = _plane_components(
                    centers,
                    normals,
                    areas,
                    adjacency,
                    normal,
                    offset,
                    kind,
                    voxel_size,
                )
                if not refined_patches:
                    break
                refined_patch = max(
                    refined_patches,
                    key=lambda candidate: np.count_nonzero(overlap_mask[candidate]),
                )
                if not np.any(overlap_mask[refined_patch]):
                    break
                overlap_mask[patch] = False
                patch = refined_patch
                overlap_mask[patch] = True
                normal, offset = _refit_plane(
                    centers[patch], areas[patch], normal, kind, up, voxel_size
                )

            surface = kind
            if kind == "horizontal":
                vertical_normal = orientation_sign * (normals[patch] @ up)
                horizontal_faces = np.abs(vertical_normal) >= np.cos(np.deg2rad(30))
                upward_area = areas[patch][horizontal_faces & (vertical_normal > 0)].sum()
                downward_area = areas[patch][horizontal_faces & (vertical_normal < 0)].sum()
                directional_area = upward_area + downward_area
                if directional_area <= 0:
                    continue
                if upward_area >= 0.8 * directional_area:
                    surface = "floor"
                elif downward_area >= 0.8 * directional_area:
                    surface = "ceiling"
                else:
                    continue
                if surface not in enabled:
                    continue
            normal, offset = _refit_plane(
                centers[patch], areas[patch], normal, surface, up, voxel_size
            )
            if np.count_nonzero(accepted_faces[patch]) >= 0.8 * len(patch):
                continue
            accepted_faces[patch] = True
            regions.append((surface, patch, normal, offset, areas[patch]))
    return regions


def _unsafe_plane_faces(source_area, source_normals, points, faces):
    area, normals = _face_geometry_arrays(points, faces)
    dot = np.sum(source_normals * normals, axis=1)
    return (
        ~np.isfinite(area)
        | ~np.isfinite(dot)
        | (area < 0.15 * source_area)
        | ((area <= 1e-12) & (source_area > 1e-12))
        | (dot < np.cos(np.deg2rad(65)))
    )


def replace_floor(
    mesh: trimesh.Trimesh, up_axis: str, voxel_size: float, metrics: dict | None = None
) -> trimesh.Trimesh:
    """Replace supported floor planes in a centered, right-handed Y-up frame."""
    from .floor_detection import detect_floors
    from .floor_geometry import replace_patches

    if up_axis not in ("Y", "Z"):
        raise ValueError("scene.up_axis must be Y or Z")
    if not np.isfinite(voxel_size) or voxel_size <= 0:
        raise ValueError("voxel_size must be finite and > 0")
    if metrics is None:
        metrics = {}
    metrics.update(
        detected=False, planes=[], replaced_area=0.0, filled_area=0.0, replaced_patches=0
    )
    if not len(mesh.faces):
        return mesh
    order = [1, 2, 0] if up_axis == "Z" else [0, 1, 2]
    origin = np.asarray(mesh.bounds).mean(axis=0)
    vertices = (np.asarray(mesh.vertices) - origin)[:, order]
    faces = np.asarray(mesh.faces)
    restore = np.argsort(order)
    retained = np.ones(len(faces), dtype=bool)
    replacements = []
    points = vertices
    for mask, normal, offset in detect_floors(vertices, faces, voxel_size):
        axis_normal = normal[restore]
        points, triangles, summary = replace_patches(
            points, faces, mask, normal, offset, voxel_size
        )
        metrics["detected"] = True
        metrics["planes"].append(
            dict(
                normal=axis_normal.tolist(),
                offset=float(offset - origin @ axis_normal),
                candidate_faces=int(mask.sum()),
                **summary,
            )
        )
        for key, value in summary.items():
            metrics[key] = metrics.get(key, 0) + value
        if summary["replaced_patches"]:
            replacements.append(triangles)
            retained[mask] = False
    if not replacements:
        return mesh
    result = trimesh.Trimesh(
        vertices=points[:, restore] + origin,
        faces=np.vstack([faces[retained], *replacements]),
        process=False,
    )
    result.remove_unreferenced_vertices()
    return result


def flatten_mesh_planes(
    mesh: trimesh.Trimesh,
    settings: dict,
    up_axis: str,
    voxel_size: float,
    *,
    log=log_message,
    metrics: dict | None = None,
) -> trimesh.Trimesh:
    """Flatten detected plane regions and optionally merge coplanar triangles."""
    if settings["floor"] and settings.get("floor_mode") == "replace":
        mesh = flatten_mesh_planes(
            mesh, dict(settings, floor=False), up_axis, voxel_size, log=log, metrics=metrics
        )
        replacement = {}
        mesh = replace_floor(mesh, up_axis, voxel_size, replacement)
        if metrics is not None:
            metrics["floor_replacement"] = replacement
        return mesh
    enabled = [name for name in ("floor", "walls", "ceiling") if settings[name]]
    merge_enabled = bool(settings.get("merge", False))
    summary = {
        "planes": {"floor": 0, "walls": 0, "ceiling": 0},
        "moved_vertices": 0,
        "new_degenerate_faces": 0,
        "flipped_faces": 0,
        "rejected_patches": {"geometry": 0, "float32": 0},
        "merge_enabled": merge_enabled,
        "faces_before_merge": len(mesh.faces),
        "faces_after_merge": len(mesh.faces),
        "merged_faces": 0,
    }
    if not enabled or not len(mesh.faces):
        if metrics is not None:
            metrics.update(summary)
        return mesh
    if up_axis not in {"Y", "Z"}:
        raise ValueError("scene.up_axis must be Y or Z")
    if not np.isfinite(voxel_size) or voxel_size <= 0:
        raise ValueError("voxel_size must be finite and > 0")
    permutation = [0, 2, 1] if up_axis == "Z" else [0, 1, 2]
    restore = np.argsort(permutation)
    vertices = np.asarray(mesh.vertices, dtype=np.float64)[:, permutation].copy()
    faces = np.asarray(mesh.faces, dtype=np.int64)
    origin = (vertices.max(axis=0) + vertices.min(axis=0)) * 0.5
    vertices -= origin
    up = np.eye(3)[1]
    orientation_sign = -1.0 if up_axis == "Z" else 1.0
    regions = _detect_plane_regions(vertices, faces, up, enabled, voxel_size, orientation_sign)
    updated = vertices.copy()
    replacement_indices: list[np.ndarray] = []
    replacement_faces: list[np.ndarray] = []
    extra_vertex_chunks: list[np.ndarray] = []
    merge_replaced_mask = np.zeros(len(faces), dtype=bool)
    for region_index, (kind, patch, normal, offset, areas) in enumerate(regions):
        summary["planes"][kind] += 1
        patch_faces = faces[patch]
        vertex_ids, inverse = np.unique(patch_faces, return_inverse=True)
        local_faces = inverse.reshape(-1, 3)
        edges = np.concatenate(
            (local_faces[:, [0, 1]], local_faces[:, [1, 2]], local_faces[:, [2, 0]])
        )
        unique_edges, multiplicity = np.unique(np.sort(edges, axis=1), axis=0, return_counts=True)
        anchors = np.zeros(len(vertex_ids), dtype=bool)
        anchors[unique_edges[multiplicity != 2].ravel()] = True
        outside = np.ones(len(faces), dtype=bool)
        outside[patch] = False
        other_vertex_mask = np.zeros(len(vertices), dtype=bool)
        other_vertex_mask[faces[outside].ravel()] = True
        anchors |= other_vertex_mask[vertex_ids]
        edge_lengths = np.linalg.norm(
            vertices[vertex_ids[unique_edges[:, 0]]] - vertices[vertex_ids[unique_edges[:, 1]]],
            axis=1,
        )
        graph = csr_matrix(
            (
                edge_lengths,
                (unique_edges[:, 0], unique_edges[:, 1]),
            ),
            shape=(len(vertex_ids), len(vertex_ids)),
        )
        anchor_indices = np.flatnonzero(anchors)
        if not len(anchor_indices):
            log(f"[plane_flattening] {kind}: selected region has no safe boundary")
            continue
        fade_distance = 4.0 * voxel_size
        boundary_distance = dijkstra(
            graph,
            directed=False,
            indices=anchor_indices,
            min_only=True,
            limit=fade_distance,
        )
        strength = np.clip(boundary_distance / fade_distance, 0.0, 1.0)
        strength = strength * strength * (3.0 - 2.0 * strength)
        points = updated[vertex_ids]
        displacement = np.clip(points @ normal + offset, -2 * voxel_size, 2 * voxel_size)
        delta = (-displacement * strength)[:, None] * normal
        source_area, source_normals = _face_geometry_arrays(points, local_faces)
        sample_count = min(50_000, len(patch))
        sample_faces = np.random.default_rng(73 + region_index).choice(
            len(patch),
            size=sample_count,
            replace=False,
            p=areas / areas.sum(),
        )
        quality_before = _plane_quality_metrics(
            vertices, faces, patch, normal, offset, sample_faces
        )
        # Inspect the final halved displacement too, before committing any vertices.
        for attempt in range(16):
            corrected = points + delta
            unstable = _unsafe_plane_faces(source_area, source_normals, corrected, local_faces)
            if not unstable.any() or attempt == 15:
                break
            delta[np.unique(local_faces[unstable])] *= 0.5
        if unstable.any():
            summary["rejected_patches"]["geometry"] += 1
            continue
        rounded = (points + origin).astype(np.float32).astype(np.float64)
        rounded_candidate = (corrected + origin).astype(np.float32).astype(np.float64)
        if _unsafe_plane_faces(
            *_face_geometry_arrays(rounded, local_faces), rounded_candidate, local_faces
        ).any():
            summary["rejected_patches"]["float32"] += 1
            continue
        updated[vertex_ids] = corrected
        after_area, after_normals = _face_geometry_arrays(corrected, local_faces)
        summary["new_degenerate_faces"] += int(
            np.count_nonzero((after_area <= 1e-12) & (source_area > 1e-12))
        )
        summary["flipped_faces"] += int(
            np.count_nonzero(np.sum(after_normals * source_normals, axis=1) < 0)
        )
        summary["moved_vertices"] += int(np.count_nonzero(np.linalg.norm(delta, axis=1) > 1e-9))
        quality_after = _plane_quality_metrics(updated, faces, patch, normal, offset, sample_faces)
        merge_applied = False
        merged_face_count = len(patch)
        if merge_enabled:
            merged = _lossless_merge_patch(
                corrected, local_faces, vertex_ids, anchors, unique_edges, multiplicity
            )
            if merged is not None:
                merged_points, merged_local_faces = merged
                point_lookup: dict[tuple[float, float, float], int] = {}
                duplicate_point = False
                for local_index, global_index in enumerate(vertex_ids):
                    key = tuple(corrected[local_index])
                    existing = point_lookup.get(key)
                    if existing is not None and existing != int(global_index):
                        duplicate_point = True
                        break
                    point_lookup[key] = int(global_index)
                pending_vertices = []
                if not duplicate_point:
                    first_extra_index = len(vertices) + sum(
                        len(chunk) for chunk in extra_vertex_chunks
                    )
                    output_vertex_ids = np.empty(len(merged_points), dtype=np.int64)
                    for output_index, point in enumerate(merged_points):
                        key = tuple(point)
                        global_index = point_lookup.get(key)
                        if global_index is None:
                            global_index = first_extra_index + len(pending_vertices)
                            pending_vertices.append(point)
                        output_vertex_ids[output_index] = global_index
                    replacement = output_vertex_ids[merged_local_faces]
                    if not np.any(merge_replaced_mask[patch]):
                        merge_replaced_mask[patch] = True
                        replacement_indices.append(patch)
                        replacement_faces.append(replacement)
                        if pending_vertices:
                            extra_vertex_chunks.append(
                                np.asarray(pending_vertices, dtype=np.float64).reshape((-1, 3))
                            )
                        merged_face_count = len(replacement)
                        summary["merged_faces"] += len(patch) - merged_face_count
                        merge_applied = True
        summary.setdefault("regions", []).append(
            {
                "surface": kind,
                "faces": int(len(patch)),
                "area": float(areas.sum()),
                "maximum_displacement": float(np.linalg.norm(delta, axis=1).max(initial=0)),
                "quality_before": quality_before,
                "quality_after": quality_after,
                "merge_applied": merge_applied,
                "faces_after_merge": int(merged_face_count),
            }
        )
    if replacement_indices:
        replace_mask = np.zeros(len(faces), dtype=bool)
        for patch in replacement_indices:
            replace_mask[patch] = True
        final_faces = np.concatenate((faces[~replace_mask], *replacement_faces), axis=0)
        final_vertices = np.concatenate((updated, *extra_vertex_chunks), axis=0)
        referenced = np.zeros(len(final_vertices), dtype=bool)
        referenced[final_faces] = True
        remap = np.full(len(final_vertices), -1, dtype=np.int64)
        remap[referenced] = np.arange(np.count_nonzero(referenced), dtype=np.int64)
        mesh.vertices = (final_vertices[referenced] + origin)[:, restore]
        mesh.faces = remap[final_faces]
        summary["faces_after_merge"] = int(len(final_faces))
    elif summary["moved_vertices"]:
        mesh.vertices = (updated + origin)[:, restore]
    summary["outside_faces_changed"] = 0
    if metrics is not None:
        metrics.update(summary)
    log(
        "[plane_flattening] "
        f"planes={summary['planes']} moved_vertices={summary['moved_vertices']:,} "
        f"merged_faces={summary['merged_faces']:,} "
        f"faces={summary['faces_before_merge']:,}->{summary['faces_after_merge']:,}"
    )
    return mesh


def apply_pipeline(
    mesh: trimesh.Trimesh | None,
    config: dict,
    *,
    log=log_message,
    stage_changed: Callable[[str], None] | None = None,
    stage_completed: Callable[[str, trimesh.Trimesh], None] | None = None,
    scratch_dir: str | Path | None = None,
    stage_elapsed_seconds: dict[str, float] | None = None,
    stage_metrics: dict[str, dict] | None = None,
    stage_topology: dict[str, dict[str, int]] | None = None,
    topology_elapsed_seconds: dict[str, float] | None = None,
    mesh_source: Callable[[], trimesh.Trimesh] | None = None,
    source_origin: np.ndarray | None = None,
    evidence: dict | None = None,
    profiler: RunProfiler | None = None,
) -> trimesh.Trimesh:
    settings = config["pipelines"]["mesh_postprocess"]
    if mesh_source is None:
        if mesh is None:
            raise ValueError("mesh is required when mesh_source is not provided")
        result = mesh
    else:
        if mesh is not None:
            raise ValueError("mesh and mesh_source cannot both be provided")
        result = mesh_source()
    stages = (
        ("cleaning", clean_mesh),
        ("hole_filling", fill_holes),
        ("smoothing", smooth_mesh),
        ("plane_flattening", flatten_mesh_planes),
        ("simplification", simplify_mesh),
    )
    planes = settings["plane_flattening"]
    if planes["floor"] and planes.get("floor_mode") == "replace":
        planes = dict(planes, floor=False)
        stages += (("floor_replacement", replace_floor),)
    topology = stage_topology.get("stitched") if stage_topology is not None else None
    for name, operation in stages:
        if name == "plane_flattening":
            stage = planes
            enabled = any(stage[key] for key in ("floor", "walls", "ceiling"))
        elif name == "floor_replacement":
            enabled = True
        else:
            stage = settings[name]
            enabled = stage["enabled"]
        if enabled:
            if stage_changed is not None:
                stage_changed(name)
            if profiler is not None:
                profiler.set_stage(f"postprocess_{name}")
                profiler.buffers(
                    input_vertices=result.vertices.nbytes, input_faces=result.faces.nbytes
                )
            log(f"[{name}] started")
            stage_started = time.perf_counter()
            previous = result
            connectivity_changed = False
            try:
                if name == "hole_filling":
                    metrics = {}
                    result = operation(result, stage, log=log, evidence=evidence, metrics=metrics)
                    if stage_metrics is not None:
                        stage_metrics[name] = _shift_hole_fill_locations(metrics, source_origin)
                elif name == "smoothing":
                    result = operation(result, stage, source_origin=source_origin)
                elif name == "floor_replacement":
                    metrics = {}
                    result = operation(
                        result,
                        config["scene"]["up_axis"],
                        config["pipelines"]["reconstruction"]["tsdf"]["voxel_size"],
                        metrics,
                    )
                    if source_origin is not None:
                        for plane in metrics["planes"]:
                            plane["offset"] -= float(np.dot(source_origin, plane["normal"]))
                    if stage_metrics is not None:
                        stage_metrics[name] = metrics
                    log(
                        f"[floor_replacement] detected={metrics['detected']} replaced_area={metrics['replaced_area']:.6g}"
                    )
                elif name == "plane_flattening":
                    metrics = {}
                    previous_faces = result.faces
                    previous_vertex_count = len(result.vertices)
                    result = operation(
                        result,
                        stage,
                        config["scene"]["up_axis"],
                        config["pipelines"]["reconstruction"]["tsdf"]["voxel_size"],
                        log=log,
                        metrics=metrics,
                    )
                    if stage_metrics is not None:
                        stage_metrics[name] = metrics
                    connectivity_changed = (
                        result.faces is not previous_faces
                        or len(result.vertices) != previous_vertex_count
                    )
                    del previous_faces
                elif name == "simplification":
                    metrics = {}
                    if scratch_dir is not None:
                        result = operation(
                            result, stage, scratch_dir=scratch_dir, log=log, metrics=metrics
                        )
                    else:
                        result = operation(result, stage, metrics=metrics)
                    if stage_metrics is not None:
                        stage_metrics[name] = metrics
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
            if stage_topology is not None:
                if profiler is not None:
                    profiler.set_stage(f"postprocess_{name}_topology")
                topology_started = (
                    time.perf_counter() if topology_elapsed_seconds is not None else 0.0
                )
                if (
                    topology is None
                    or connectivity_changed
                    or (result is not previous and name != "smoothing")
                ):
                    topology = edge_topology_counts(result.faces, len(result.vertices))
                stage_topology[name] = topology
                if topology_elapsed_seconds is not None:
                    topology_elapsed_seconds[name] = (
                        topology_elapsed_seconds.get(name, 0.0)
                        + time.perf_counter()
                        - topology_started
                    )
            if result is not previous:
                if profiler is not None:
                    profiler.set_stage(f"postprocess_{name}_cleanup")
                del previous
                gc.collect()
            log(f"[{name}] completed vertices={len(result.vertices)} faces={len(result.faces)}")
    return result
