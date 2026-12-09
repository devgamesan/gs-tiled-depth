"""Standalone mesh cleanup, hole filling, smoothing and simplification."""

from __future__ import annotations

import gc
import shutil
import tempfile
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
import trimesh
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from .console import log as log_message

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
    vertices = np.asarray(result.vertices).copy()
    lam = float(settings["lambda"])
    mu = float(settings["mu"])
    for _ in range(int(settings["iterations"])):
        for coefficient in (lam, mu):
            average = adjacency @ vertices / np.maximum(degrees[:, None], 1.0)
            updated = vertices + coefficient * (average - vertices)
            vertices[~fixed] = updated[~fixed]
    result.vertices = vertices
    return result


def _plane_candidates(
    points: np.ndarray,
    up_axis: int,
    *,
    horizontal: bool,
    threshold: float,
    minimum_fraction: float = 0.05,
):
    import open3d as o3d

    o3d.utility.random.seed(0)
    remaining = np.arange(len(points))
    planes = []
    minimum_support = max(3, int(np.ceil(len(points) * minimum_fraction)))
    up = np.eye(3)[up_axis]
    attempts = 32
    for _ in range(attempts):
        if len(planes) == 8:
            break
        if len(remaining) < minimum_support:
            break
        cloud = o3d.geometry.PointCloud()
        cloud.points = o3d.utility.Vector3dVector(points[remaining])
        equation, inliers = cloud.segment_plane(
            distance_threshold=threshold,
            ransac_n=3,
            num_iterations=200,
            probability=1.0,
        )
        if len(inliers) < minimum_support:
            break
        normal = np.asarray(equation[:3], dtype=np.float64)
        normal_length = np.linalg.norm(normal)
        if normal_length == 0:
            break
        normal /= normal_length
        alignment = abs(np.dot(normal, up))
        if (horizontal and alignment >= np.cos(np.deg2rad(10))) or (
            not horizontal and alignment <= np.sin(np.deg2rad(10))
        ):
            offset = float(equation[3] / normal_length)
            if horizontal and np.dot(normal, up) < 0:
                normal = -normal
                offset = -offset
            planes.append((normal, offset, len(inliers)))
        remaining = np.delete(remaining, np.asarray(inliers, dtype=np.int64))
    return planes


def flatten_mesh_planes(
    mesh: trimesh.Trimesh,
    settings: dict,
    up_axis: str,
    *,
    log=log_message,
    metrics: dict | None = None,
) -> trimesh.Trimesh:
    """Flatten nearby vertices toward detected floor, wall, and ceiling planes."""
    enabled = [name for name in ("floor", "walls", "ceiling") if settings[name]]
    if not enabled or len(mesh.faces) == 0:
        if metrics is not None:
            metrics.update(
                {
                    "planes": {name: 0 for name in ("floor", "walls", "ceiling")},
                    "moved_vertices": 0,
                    "vertex_displacement": {
                        f"{percentile}_input_units": 0.0
                        for percentile in ("p50", "p95", "p99", "max")
                    },
                }
            )
        return mesh

    vertices = np.asarray(mesh.vertices)
    faces = np.asarray(mesh.faces)
    generator = np.random.default_rng(0)
    face_indices = generator.choice(len(faces), min(50_000, len(faces)), replace=False)
    sampled_faces = faces[face_indices]
    triangles = vertices[sampled_faces]
    face_normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    lengths = np.linalg.norm(face_normals, axis=1)
    valid = lengths > 0
    face_normals[valid] /= lengths[valid, None]
    points = triangles.mean(axis=1)
    axis = "XYZ".index(up_axis)
    up = np.eye(3)[axis]
    threshold = float(settings["distance_threshold"])
    horizontal = valid & (np.abs(face_normals @ up) >= np.cos(np.deg2rad(30)))
    vertical = valid & (np.abs(face_normals @ up) <= np.sin(np.deg2rad(30)))
    fitted = {}
    if settings["floor"] or settings["ceiling"]:
        candidates = _plane_candidates(
            points[horizontal], axis, horizontal=True, threshold=threshold
        )
        candidates.sort(key=lambda plane: -plane[1])
        if candidates and settings["floor"]:
            fitted["floor"] = candidates[0]
        if candidates and settings["ceiling"]:
            fitted["ceiling"] = candidates[-1]
    if settings["walls"]:
        fitted["walls"] = _plane_candidates(
            points[vertical],
            axis,
            horizontal=False,
            threshold=threshold,
            minimum_fraction=0.01,
        )

    named_planes = [
        (name, plane)
        for name, value in fitted.items()
        for plane in (value if isinstance(value, list) else [value])
    ]
    planes = [plane for _, plane in named_planes]
    if not planes:
        if metrics is not None:
            metrics.update(
                {
                    "planes": {name: 0 for name in ("floor", "walls", "ceiling")},
                    "moved_vertices": 0,
                    "vertex_displacement": {
                        f"{percentile}_input_units": 0.0
                        for percentile in ("p50", "p95", "p99", "max")
                    },
                }
            )
        log("[plane_flattening] no eligible planes detected")
        return mesh

    counts = {
        "floor": int("floor" in fitted),
        "walls": len(fitted.get("walls", [])),
        "ceiling": int("ceiling" in fitted),
    }
    updated = vertices.copy()
    maximum_shift = np.zeros(len(vertices), dtype=np.float64)
    vertex_normals = np.asarray(mesh.vertex_normals).copy()
    normal_lengths = np.linalg.norm(vertex_normals, axis=1)
    valid_normals = normal_lengths > 0
    vertex_normals[valid_normals] /= normal_lengths[valid_normals, None]
    sample_indices = generator.choice(len(vertices), min(200_000, len(vertices)), replace=False)
    quality_vertices = vertices[sample_indices]
    chunk_size = 500_000
    for start in range(0, len(vertices), chunk_size):
        stop = min(start + chunk_size, len(vertices))
        source = vertices[start:stop]
        best_weight = np.zeros(len(source), dtype=np.float64)
        best_projection = np.zeros_like(source)
        source_normals = vertex_normals[start:stop]
        for plane_index, (normal, offset, _) in enumerate(planes):
            signed_distance = source @ normal + offset
            distance = np.abs(signed_distance)
            progress = np.clip((threshold - distance) / threshold, 0.0, 1.0)
            weight = progress * progress * (3.0 - 2.0 * progress)
            normal_alignment = np.abs(source_normals @ normal)
            normal_progress = np.clip(
                (normal_alignment - np.cos(np.deg2rad(20)))
                / (np.cos(np.deg2rad(10)) - np.cos(np.deg2rad(20))),
                0.0,
                1.0,
            )
            weight *= normal_progress * normal_progress * (3.0 - 2.0 * normal_progress)
            for other_index, (other_normal, other_offset, _) in enumerate(planes):
                if other_index == plane_index or abs(np.dot(normal, other_normal)) >= 0.95:
                    continue
                intersection_distance = np.abs(source @ other_normal + other_offset)
                weight *= np.clip(intersection_distance / threshold, 0.0, 1.0)
            selected = weight > best_weight
            best_weight[selected] = weight[selected]
            best_projection[selected] = source[selected] - signed_distance[selected, None] * normal
        updated[start:stop] = source + (best_projection - source) * best_weight[:, None]
        maximum_shift[start:stop] = np.linalg.norm(updated[start:stop] - source, axis=1)
    mesh.vertices = updated
    moved = int(np.count_nonzero(maximum_shift > 0))
    if metrics is not None:
        quality = {}
        updated_sample = updated[sample_indices]
        updated_triangles = updated[sampled_faces]
        updated_face_normals = np.cross(
            updated_triangles[:, 1] - updated_triangles[:, 0],
            updated_triangles[:, 2] - updated_triangles[:, 0],
        )
        updated_normal_lengths = np.linalg.norm(updated_face_normals, axis=1)
        valid_updated_normals = updated_normal_lengths > 0
        updated_face_normals[valid_updated_normals] /= updated_normal_lengths[
            valid_updated_normals, None
        ]
        for name, (normal, offset, support) in named_planes:
            before_distance = np.abs(quality_vertices @ normal + offset)
            inliers = before_distance <= threshold
            if not np.any(inliers):
                continue
            after_distance = np.abs(updated_sample[inliers] @ normal + offset)
            face_inliers = (np.abs(points @ normal + offset) <= threshold) & (
                np.abs(face_normals @ normal) >= np.cos(np.deg2rad(20))
            )
            if not np.any(face_inliers):
                continue
            before_angles = np.degrees(
                np.arccos(np.clip(np.abs(face_normals[face_inliers] @ normal), 0.0, 1.0))
            )
            after_angles = np.degrees(
                np.arccos(np.clip(np.abs(updated_face_normals[face_inliers] @ normal), 0.0, 1.0))
            )
            quality.setdefault(name, []).append(
                {
                    "supporting_sample_faces": int(support),
                    "measured_vertices": int(np.count_nonzero(inliers)),
                    "measured_faces": int(np.count_nonzero(face_inliers)),
                    "distance_p50_before": float(np.percentile(before_distance[inliers], 50)),
                    "distance_p50_after": float(np.percentile(after_distance, 50)),
                    "distance_p95_before": float(np.percentile(before_distance[inliers], 95)),
                    "distance_p95_after": float(np.percentile(after_distance, 95)),
                    "normal_angle_p50_before_degrees": float(np.percentile(before_angles, 50)),
                    "normal_angle_p50_after_degrees": float(np.percentile(after_angles, 50)),
                    "normal_angle_p95_before_degrees": float(np.percentile(before_angles, 95)),
                    "normal_angle_p95_after_degrees": float(np.percentile(after_angles, 95)),
                }
            )
        metrics.update(
            {
                "planes": counts,
                "moved_vertices": moved,
                "vertex_displacement": {
                    f"{percentile}_input_units": float(np.percentile(maximum_shift, quantile))
                    for percentile, quantile in (
                        ("p50", 50),
                        ("p95", 95),
                        ("p99", 99),
                        ("max", 100),
                    )
                },
                "plane_quality": quality,
            }
        )
    log(f"[plane_flattening] planes={counts} moved_vertices={moved:,}")
    return mesh


def _boundary_edges(faces: np.ndarray) -> list[np.ndarray]:
    if len(faces) * 3 > _UINT32_MAX or int(faces.max(initial=0)) > _UINT32_MAX:
        edges = np.concatenate((faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]))
        edges.sort(axis=1)
        unique, counts = np.unique(edges, axis=0, return_counts=True)
        return [unique[counts == 1]]
    sorted_keys, _ = _sorted_edge_keys_and_indices(faces)
    singleton = np.ones(len(sorted_keys), dtype=bool)
    singleton[1:] &= sorted_keys[1:] != sorted_keys[:-1]
    singleton[:-1] &= sorted_keys[:-1] != sorted_keys[1:]
    boundary_keys = sorted_keys[singleton]
    left = (boundary_keys >> 32).astype(np.int64)
    right = (boundary_keys & _UINT32_MAX).astype(np.int64)
    return [np.column_stack((left, right))]


def _copy_array_to_memmap(source: np.ndarray, path: Path, dtype: np.dtype) -> np.memmap:
    mapped = np.lib.format.open_memmap(path, mode="w+", dtype=dtype, shape=source.shape)
    for start in range(0, len(source), _FACE_BATCH_SIZE):
        stop = min(start + _FACE_BATCH_SIZE, len(source))
        np.copyto(mapped[start:stop], source[start:stop], casting="unsafe")
    mapped.flush()
    return mapped


def simplify_mesh(
    mesh: trimesh.Trimesh,
    settings: dict,
    *,
    scratch_dir: str | Path | None = None,
    log=log_message,
) -> trimesh.Trimesh:
    """Simplify a mesh; ``scratch_dir`` enables file-backed, consuming input mode."""
    if len(mesh.faces) < 4:
        return mesh.copy()
    target = settings.get("target_face_count")
    target_count = (
        int(target)
        if target is not None
        else max(4, int(len(mesh.faces) * float(settings["target_face_ratio"])))
    )
    target_count = max(4, target_count)
    if target_count >= len(mesh.faces):
        return mesh
    import fast_simplification

    # Trimesh and fast_simplification keep their input arrays alive for the
    # whole native call. On large meshes, use file-backed arrays so the kernel
    # can reclaim their pages while the native simplifier allocates its mesh.
    if scratch_dir is None:
        vertices, faces = fast_simplification.simplify(
            np.asarray(mesh.vertices, dtype=np.float64),
            # Keep Trimesh's int64 face indices; converting to int32 creates a
            # second face array that remains alive for the native call.
            np.asarray(mesh.faces, dtype=np.int64),
            target_count=target_count,
            preserve_border=settings.get("preserve_border", False),
        )
    else:
        scratch_root = Path(scratch_dir)
        scratch_root.mkdir(parents=True, exist_ok=True)
        for stale in scratch_root.glob(".simplification-input-*"):
            if stale.is_dir():
                shutil.rmtree(stale, ignore_errors=True)
        source_vertices = np.asarray(mesh.vertices, dtype=np.float64)
        source_faces = np.asarray(mesh.faces, dtype=np.int64)
        log("[simplification] copying input arrays to temporary files")
        with tempfile.TemporaryDirectory(
            prefix=".simplification-input-", dir=scratch_root
        ) as temporary_directory:
            mapped_vertices = _copy_array_to_memmap(
                source_vertices,
                Path(temporary_directory) / "vertices.npy",
                np.dtype(np.float64),
            )
            mapped_faces = _copy_array_to_memmap(
                source_faces,
                Path(temporary_directory) / "faces.npy",
                np.dtype(np.int64),
            )
            # The reconstruction pipeline consumes its intermediate mesh.
            # Detach the in-memory arrays before entering the native call.
            mesh.vertices = None
            mesh.faces = None
            del source_vertices, source_faces
            gc.collect()
            log("[simplification] released source arrays; starting simplification")
            vertices, faces = fast_simplification.simplify(
                mapped_vertices,
                mapped_faces,
                target_count=target_count,
                preserve_border=settings.get("preserve_border", False),
            )
            del mapped_vertices, mapped_faces
    result = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
    return result


def apply_pipeline(
    mesh: trimesh.Trimesh | None,
    config: dict,
    *,
    log=log_message,
    stage_changed: Callable[[str], None] | None = None,
    scratch_dir: str | Path | None = None,
    stage_elapsed_seconds: dict[str, float] | None = None,
    stage_topology: dict[str, dict[str, int]] | None = None,
    topology_elapsed_seconds: dict[str, float] | None = None,
    stage_metrics: dict[str, dict] | None = None,
    mesh_source: Callable[[], trimesh.Trimesh] | None = None,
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
        enabled = (
            any(stage[key] for key in ("floor", "walls", "ceiling"))
            if name == "plane_flattening"
            else stage["enabled"]
        )
        if enabled:
            if stage_changed is not None:
                stage_changed(name)
            log(f"[{name}] started")
            stage_started = time.perf_counter()
            previous = result
            try:
                if name == "hole_filling":
                    result = operation(result, stage, log=log)
                elif name == "plane_flattening":
                    result = operation(
                        result,
                        stage,
                        config["scene"]["up_axis"],
                        log=log,
                        metrics=(
                            stage_metrics.setdefault(name, {})
                            if stage_metrics is not None
                            else None
                        ),
                    )
                elif name == "simplification" and scratch_dir is not None:
                    result = operation(result, stage, scratch_dir=scratch_dir, log=log)
                else:
                    result = operation(result, stage)
            finally:
                if stage_elapsed_seconds is not None:
                    stage_elapsed_seconds[name] = time.perf_counter() - stage_started
            if stage_topology is not None:
                topology_started = (
                    time.perf_counter() if topology_elapsed_seconds is not None else 0.0
                )
                if result is not previous or topology is None:
                    topology = edge_topology_counts(result.faces, len(result.vertices))
                stage_topology[name] = topology
                if topology_elapsed_seconds is not None:
                    topology_elapsed_seconds[name] = (
                        topology_elapsed_seconds.get(name, 0.0)
                        + time.perf_counter()
                        - topology_started
                    )
            if result is not previous:
                del previous
                gc.collect()
            log(f"[{name}] completed vertices={len(result.vertices)} faces={len(result.faces)}")
    return result
