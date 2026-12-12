"""Standalone mesh cleanup, hole filling, smoothing and simplification."""

from __future__ import annotations

import gc
import time
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import trimesh
from scipy.sparse import coo_matrix, csr_matrix
from scipy.sparse.csgraph import connected_components, dijkstra

from .console import log as log_message

if TYPE_CHECKING:
    from .profiling import RunProfiler

_FACE_BATCH_SIZE = 250_000
_UINT32_MAX = np.iinfo(np.uint32).max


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


def fill_holes(mesh: trimesh.Trimesh, settings: dict, log=lambda message: None) -> trimesh.Trimesh:
    result = mesh
    faces_to_add = []
    maximum_edges = int(settings["max_boundary_edges"])
    maximum_diameter = float(settings["max_diameter"])
    for loop in _boundary_loops(result.faces):
        if len(loop) > maximum_edges:
            log(
                f"Hole filling skipped: boundary edge count {len(loop)} "
                f"exceeds limit {maximum_edges}"
            )
            continue
        fill_loop = loop[::-1]
        points = np.asarray(result.vertices)[fill_loop]
        diameter = float(np.linalg.norm(points.max(axis=0) - points.min(axis=0)))
        if diameter > maximum_diameter:
            log(
                f"Hole filling skipped: diameter {diameter:.6g} "
                f"exceeds limit {maximum_diameter:.6g}"
            )
            continue
        triangles = _triangulate_simple_loop(_project_loop(points))
        if triangles is None:
            log("Hole filling skipped: boundary is self-intersecting or degenerate")
            continue
        faces_to_add.extend(tuple(fill_loop[index] for index in face) for face in triangles)
    if faces_to_add:
        result = mesh.copy()
        result.faces = np.vstack((result.faces, np.asarray(faces_to_add, dtype=np.int64)))
    return result


def smooth_mesh(mesh: trimesh.Trimesh, settings: dict) -> trimesh.Trimesh:
    if int(settings["iterations"]) <= 0 or len(mesh.vertices) == 0:
        return mesh
    result = mesh.copy()
    vertex_count = len(result.vertices)
    boundary_vertices = np.empty(0, dtype=np.int64)
    if vertex_count > _UINT32_MAX or len(result.faces) * 3 > _UINT32_MAX:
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
    else:
        edge_keys = _sorted_edge_keys(result.faces)
        unique_mask = np.ones(len(edge_keys), dtype=bool)
        unique_mask[1:] = edge_keys[1:] != edge_keys[:-1]
        unique_keys = edge_keys[unique_mask]
        if settings["preserve_boundary"]:
            singleton_mask = np.ones(len(edge_keys), dtype=bool)
            singleton_mask[1:] &= edge_keys[1:] != edge_keys[:-1]
            singleton_mask[:-1] &= edge_keys[:-1] != edge_keys[1:]
            boundary_keys = edge_keys[singleton_mask]
            boundary_vertices = np.unique(
                np.concatenate(
                    (
                        (boundary_keys >> 32).astype(np.int64),
                        (boundary_keys & _UINT32_MAX).astype(np.int64),
                    )
                )
            )
        else:
            boundary_vertices = np.empty(0, dtype=np.int64)
        del edge_keys, unique_mask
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
    if settings["preserve_boundary"] and (
        vertex_count > _UINT32_MAX or len(result.faces) * 3 > _UINT32_MAX
    ):
        boundary_vertices = np.unique(np.concatenate(_boundary_edges(result.faces)))
    fixed = np.zeros(vertex_count, dtype=bool)
    fixed[boundary_vertices] = True
    vertices = np.asarray(result.vertices)
    degree_divisors = np.maximum(degrees[:, None], 1.0)
    movable = ~fixed[:, None]
    lam = float(settings["lambda"])
    mu = float(settings["mu"])
    for _ in range(int(settings["iterations"])):
        for coefficient in (lam, mu):
            updated = adjacency @ vertices
            np.divide(updated, degree_divisors, out=updated)
            np.subtract(updated, vertices, out=updated)
            np.multiply(coefficient, updated, out=updated)
            np.add(vertices, updated, out=updated)
            np.copyto(vertices, updated, where=movable)
    result.vertices = vertices
    return result


def _boundary_edges(faces: np.ndarray) -> list[np.ndarray]:
    if len(faces) * 3 > _UINT32_MAX or int(faces.max(initial=0)) > _UINT32_MAX:
        edges = np.concatenate((faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]))
        edges.sort(axis=1)
        unique, counts = np.unique(edges, axis=0, return_counts=True)
        return [unique[counts == 1]]
    sorted_keys = _sorted_edge_keys(faces)
    singleton = _singleton_edges_from_keys(sorted_keys)
    boundary_keys = sorted_keys[singleton]
    left = (boundary_keys >> 32).astype(np.int64)
    right = (boundary_keys & _UINT32_MAX).astype(np.int64)
    return [np.column_stack((left, right))]


_SIMPLIFICATION_SURFACE_SAMPLES = 20_000
_SIMPLIFICATION_MAX_COMPONENT_FACES = 40_000_000


def _mesh_topology_quality(vertices: np.ndarray, faces: np.ndarray) -> dict:
    """Collect topology metrics used to accept or reject simplification."""
    if len(faces):
        keys = _sorted_edge_keys(faces)
        singleton = _singleton_edges_from_keys(keys)
        group_end = np.empty(len(keys), dtype=bool)
        group_end[:-1] = keys[:-1] != keys[1:]
        group_end[-1] = True
        non_manifold_mask = np.zeros(len(keys), dtype=bool)
        non_manifold_mask[2:] = group_end[2:] & (keys[2:] == keys[1:-1]) & (keys[1:-1] == keys[:-2])
        nondegenerate = (keys >> 32) != (keys & _UINT32_MAX)
        boundary_keys = keys[singleton & nondegenerate]
        non_manifold_keys = keys[non_manifold_mask & nondegenerate]
        boundary_vertices = np.column_stack(
            (boundary_keys >> 32, boundary_keys & _UINT32_MAX)
        ).astype(np.int64, copy=False)
        boundary_length = float(
            np.linalg.norm(
                vertices[boundary_vertices[:, 0]] - vertices[boundary_vertices[:, 1]], axis=1
            ).sum(dtype=np.float64)
        )
        non_manifold_vertices = np.unique(
            np.column_stack((non_manifold_keys >> 32, non_manifold_keys & _UINT32_MAX))
        ).size
    else:
        boundary_keys = np.empty(0, dtype=np.uint64)
        non_manifold_keys = np.empty(0, dtype=np.uint64)
        non_manifold_vertices = 0
        boundary_length = 0.0

    degenerate_faces = 0
    for start in range(0, len(faces), _FACE_BATCH_SIZE):
        stop = min(start + _FACE_BATCH_SIZE, len(faces))
        batch = faces[start:stop]
        repeated = (
            (batch[:, 0] == batch[:, 1])
            | (batch[:, 1] == batch[:, 2])
            | (batch[:, 2] == batch[:, 0])
        )
        triangles = vertices[batch]
        cross = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
        double_area = np.linalg.norm(cross, axis=1)
        degenerate_faces += int(np.count_nonzero(repeated | (double_area <= 1e-12)))

    component_count = None
    if len(faces) <= _SIMPLIFICATION_MAX_COMPONENT_FACES:
        adjacency = _face_adjacency_pairs(faces, len(vertices))
        if len(adjacency):
            graph = coo_matrix(
                (
                    np.ones(len(adjacency) * 2, dtype=np.uint8),
                    (
                        np.r_[adjacency[:, 0], adjacency[:, 1]],
                        np.r_[adjacency[:, 1], adjacency[:, 0]],
                    ),
                ),
                shape=(len(faces), len(faces)),
            ).tocsr()
            component_count = int(connected_components(graph, directed=False, return_labels=False))
        else:
            component_count = int(len(faces))

    return {
        "boundary_edges": int(len(boundary_keys)),
        "boundary_edge_length": boundary_length,
        "non_manifold_edges": int(len(non_manifold_keys)),
        "non_manifold_vertices": int(non_manifold_vertices),
        "degenerate_faces": int(degenerate_faces),
        "connected_components": component_count,
    }


def _surface_quality_metrics(
    source_vertices: np.ndarray,
    source_faces: np.ndarray,
    candidate_vertices: np.ndarray,
    candidate_faces: np.ndarray,
) -> dict[str, float]:
    """Measure symmetric sampled point-to-surface and normal deviation."""
    import open3d as o3d

    def sample(vertices, faces, seed):
        mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
        points, face_indices = trimesh.sample.sample_surface(
            mesh, _SIMPLIFICATION_SURFACE_SAMPLES, seed=seed
        )
        triangles = vertices[faces[face_indices]]
        normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
        normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-30)
        return np.asarray(points, dtype=np.float32), normals.astype(np.float32, copy=False)

    def scene(vertices, faces):
        result = o3d.t.geometry.RaycastingScene()
        result.add_triangles(
            o3d.core.Tensor(np.ascontiguousarray(vertices, dtype=np.float32)),
            o3d.core.Tensor(np.ascontiguousarray(faces, dtype=np.uint32)),
        )
        return result

    def measure(target_scene, points, normals):
        distances = np.empty(len(points), dtype=np.float32)
        normal_errors = np.empty(len(points), dtype=np.float32)
        for start in range(0, len(points), 20_000):
            stop = min(start + 20_000, len(points))
            closest = target_scene.compute_closest_points(
                o3d.core.Tensor(np.ascontiguousarray(points[start:stop]))
            )
            closest_points = closest["points"].numpy()
            closest_normals = closest["primitive_normals"].numpy()
            distances[start:stop] = np.linalg.norm(points[start:stop] - closest_points, axis=1)
            dots = np.abs(np.sum(normals[start:stop] * closest_normals, axis=1))
            normal_errors[start:stop] = np.degrees(np.arccos(np.clip(dots, 0.0, 1.0)))
        return distances, normal_errors

    source_points, source_normals = sample(source_vertices, source_faces, 42)
    candidate_points, candidate_normals = sample(candidate_vertices, candidate_faces, 43)
    source_scene = scene(source_vertices, source_faces)
    candidate_scene = scene(candidate_vertices, candidate_faces)
    source_to_candidate, source_normal_errors = measure(
        candidate_scene, source_points, source_normals
    )
    candidate_to_source, candidate_normal_errors = measure(
        source_scene, candidate_points, candidate_normals
    )
    distances = np.concatenate((source_to_candidate, candidate_to_source))
    normal_errors = np.concatenate((source_normal_errors, candidate_normal_errors))
    return {
        "surface_deviation_p95": float(np.percentile(distances, 95)),
        "surface_deviation_sampled_max": float(np.max(distances)),
        "normal_deviation_p95_degrees": float(np.percentile(normal_errors, 95)),
    }


def simplify_mesh(
    mesh: trimesh.Trimesh,
    settings: dict,
    *,
    scratch_dir: str | Path | None = None,
    voxel_size: float = 0.05,
    candidate_callback: Callable[[trimesh.Trimesh, dict], None] | None = None,
    quality_report: dict | None = None,
    log=log_message,
) -> trimesh.Trimesh:
    """Honor the configured target and report quality for progressively gentler attempts."""
    del scratch_dir  # The original arrays remain the zero-copy fallback on rejection.
    if len(mesh.faces) < 4:
        skipped = {
            "source_faces": int(len(mesh.faces)),
            "target_faces": int(len(mesh.faces)),
            "attempts": [],
            "accepted": False,
            "fallback": "original_mesh",
            "skip_reason": "mesh_has_fewer_than_four_faces",
        }
        if quality_report is not None:
            quality_report.clear()
            quality_report.update(skipped)
        if candidate_callback is not None:
            candidate_callback(mesh, skipped)
        return mesh.copy()
    target = settings.get("target_face_count")
    target_count = (
        int(target)
        if target is not None
        else max(4, int(len(mesh.faces) * float(settings["target_face_ratio"])))
    )
    target_count = max(4, target_count)
    if target_count >= len(mesh.faces):
        skipped = {
            "source_faces": int(len(mesh.faces)),
            "target_faces": int(target_count),
            "attempts": [],
            "accepted": False,
            "fallback": "original_mesh",
            "skip_reason": "target_is_not_below_source_face_count",
        }
        if quality_report is not None:
            quality_report.clear()
            quality_report.update(skipped)
        if candidate_callback is not None:
            candidate_callback(mesh, skipped)
        return mesh
    import fast_simplification

    source_vertices = np.asarray(mesh.vertices)
    source_faces = np.asarray(mesh.faces)
    source_quality = _mesh_topology_quality(source_vertices, source_faces)
    targets = [target_count]
    for ratio in (0.25, 0.5, 0.75):
        retry_target = max(4, int(len(source_faces) * ratio))
        if retry_target > targets[-1] and retry_target < len(source_faces):
            targets.append(retry_target)

    report = {
        "source_faces": int(len(source_faces)),
        "target_faces": int(target_count),
        "voxel_size": float(voxel_size),
        "thresholds": {
            "surface_deviation_p95_voxels": 0.5,
            "surface_deviation_sampled_max_voxels": 2.0,
            "normal_deviation_p95_degrees": 30.0,
            "boundary_edge_length_increase_ratio": 0.01,
        },
        "source_topology": source_quality,
        "attempts": [],
        "accepted": False,
        "selected_target_faces": None,
        "selected_faces": int(len(source_faces)),
    }
    if quality_report is not None:
        quality_report.clear()
        quality_report.update(report)

    requested_candidate = None
    for attempt_index, current_target in enumerate(targets):
        log(
            f"[simplification] attempt={attempt_index + 1}/{len(targets)} "
            f"target_faces={current_target:,}"
        )
        vertices, faces = fast_simplification.simplify(
            source_vertices,
            source_faces,
            target_count=current_target,
            preserve_border=settings.get("preserve_border", False),
        )
        candidate = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
        if attempt_index == 0:
            requested_candidate = candidate
        candidate_quality = _mesh_topology_quality(vertices, faces)
        if attempt_index == 0 and candidate_callback is not None:
            candidate_callback(
                candidate,
                {
                    "target_faces": int(current_target),
                    "actual_faces": int(len(faces)),
                    "topology": candidate_quality,
                },
            )

        checks = {
            "non_manifold_edges": candidate_quality["non_manifold_edges"]
            <= source_quality["non_manifold_edges"],
            "non_manifold_vertices": candidate_quality["non_manifold_vertices"]
            <= source_quality["non_manifold_vertices"],
            "degenerate_faces": candidate_quality["degenerate_faces"]
            <= source_quality["degenerate_faces"],
            "boundary_edge_length": candidate_quality["boundary_edge_length"]
            <= source_quality["boundary_edge_length"] * 1.01 + 1e-9,
            "connected_components": (
                candidate_quality["connected_components"] == source_quality["connected_components"]
                if candidate_quality["connected_components"] is not None
                and source_quality["connected_components"] is not None
                else None
            ),
        }
        reasons = [key for key, passed in checks.items() if passed is False]
        geometry = None
        if not reasons:
            geometry = _surface_quality_metrics(source_vertices, source_faces, vertices, faces)
            checks.update(
                {
                    "surface_deviation_p95": geometry["surface_deviation_p95"] <= 0.5 * voxel_size,
                    "surface_deviation_sampled_max": geometry["surface_deviation_sampled_max"]
                    <= 2.0 * voxel_size,
                    "normal_deviation_p95": geometry["normal_deviation_p95_degrees"] <= 30.0,
                }
            )
            reasons = [key for key, passed in checks.items() if passed is False]
        attempt = {
            "target_faces": int(current_target),
            "actual_faces": int(len(faces)),
            "topology": candidate_quality,
            "geometry": geometry,
            "checks": checks,
            "accepted": not reasons,
            "rejection_reasons": reasons,
        }
        report["attempts"].append(attempt)
        if quality_report is not None:
            quality_report.clear()
            quality_report.update(report)
        if not reasons and attempt_index == 0:
            report["accepted"] = True
            report["output_quality_accepted"] = True
            report["selected_target_faces"] = int(current_target)
            report["selected_faces"] = int(len(faces))
            if quality_report is not None:
                quality_report.clear()
                quality_report.update(report)
            log(
                f"[simplification] accepted faces={len(source_faces):,}->{len(faces):,} "
                f"target={current_target:,}"
            )
            return candidate
        if not reasons:
            log(
                f"[simplification] quality-passing retry target={current_target:,}; "
                f"configured target remains {target_count:,}"
            )
        else:
            log(f"[simplification] rejected target={current_target:,} reasons={','.join(reasons)}")
        if candidate is not requested_candidate:
            del candidate
        del vertices, faces
        gc.collect()

    report["selected_target_faces"] = int(target_count)
    report["selected_faces"] = int(len(requested_candidate.faces))
    report["selection_policy"] = "configured_target"
    report["output_quality_accepted"] = bool(report["attempts"][0]["accepted"])
    report["retry_quality_passed"] = any(attempt["accepted"] for attempt in report["attempts"][1:])
    report["accepted"] = report["output_quality_accepted"]
    if quality_report is not None:
        quality_report.clear()
        quality_report.update(report)
    log(
        f"[simplification] exporting configured target with "
        f"{len(requested_candidate.faces):,} faces; quality accepted="
        f"{report['output_quality_accepted']}"
    )
    return requested_candidate


def _face_geometry_arrays(vertices: np.ndarray, faces: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    triangles = vertices[faces]
    cross = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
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
    enabled = [name for name in ("floor", "walls", "ceiling") if settings[name]]
    merge_enabled = bool(settings.get("merge", False))
    summary = {
        "planes": {"floor": 0, "walls": 0, "ceiling": 0},
        "moved_vertices": 0,
        "new_degenerate_faces": 0,
        "flipped_faces": 0,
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
        for _ in range(15):
            candidate_points = points + delta
            candidate_area, candidate_normals = _face_geometry_arrays(candidate_points, local_faces)
            dot = np.sum(source_normals * candidate_normals, axis=1)
            unstable = (candidate_area < 0.15 * source_area) | (dot < np.cos(np.deg2rad(65)))
            if not np.any(unstable):
                break
            delta[np.unique(local_faces[unstable])] *= 0.5
        corrected = points + delta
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
    scratch_dir: str | Path | None = None,
    stage_elapsed_seconds: dict[str, float] | None = None,
    stage_metrics: dict[str, dict] | None = None,
    stage_topology: dict[str, dict[str, int]] | None = None,
    topology_elapsed_seconds: dict[str, float] | None = None,
    mesh_source: Callable[[], trimesh.Trimesh] | None = None,
    profiler: RunProfiler | None = None,
    simplification_candidate_callback: Callable[[trimesh.Trimesh, dict], None] | None = None,
    simplification_quality_report: dict | None = None,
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
    topology = stage_topology.get("stitched") if stage_topology is not None else None
    for name, operation in stages:
        stage = settings[name]
        enabled = any(stage.values()) if name == "plane_flattening" else stage["enabled"]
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
                    result = operation(result, stage, log=log)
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
                    quality = (
                        simplification_quality_report
                        if simplification_quality_report is not None
                        else {}
                    )
                    result = operation(
                        result,
                        stage,
                        scratch_dir=scratch_dir,
                        voxel_size=config["pipelines"]["reconstruction"]["tsdf"]["voxel_size"],
                        candidate_callback=simplification_candidate_callback,
                        quality_report=quality,
                        log=log,
                    )
                    if stage_metrics is not None:
                        stage_metrics[name] = quality
                else:
                    result = operation(result, stage)
            finally:
                if stage_elapsed_seconds is not None:
                    stage_elapsed_seconds[name] = time.perf_counter() - stage_started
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
