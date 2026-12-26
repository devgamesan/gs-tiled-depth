"""Mesh cleaning and component filtering."""

from __future__ import annotations

import numpy as np
import trimesh
from numba import njit
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from .mesh_simplification import _trim_free_heap_pages
from .mesh_topology import (
    _FACE_BATCH_SIZE,
    _UINT32_MAX,
    _face_adjacency_pairs,
    _unique_face_keep_mask,
)


def _face_areas(vertices: np.ndarray, faces: np.ndarray):
    """Yield face areas without materializing all face coordinates."""
    for start in range(0, len(faces), _FACE_BATCH_SIZE):
        stop = min(start + _FACE_BATCH_SIZE, len(faces))
        triangles = vertices[faces[start:stop]]
        areas = trimesh.triangles.area(triangles)
        yield start, stop, areas


@njit(cache=True)
def _find_root(parent: np.ndarray, node: np.int32) -> np.int32:
    root = node
    while parent[root] != root:
        root = parent[root]
    while parent[node] != root:
        next_node = parent[node]
        parent[node] = root
        node = next_node
    return root


@njit(cache=True)
def _components_from_sorted_edge_records(
    keys: np.ndarray, face_ids: np.ndarray, face_count: int
) -> tuple[int, np.ndarray]:
    """Label edge-connected face components in one pass over sorted packed edge records."""
    parent = np.arange(face_count, dtype=np.int32)
    record_count = len(keys)
    if record_count > 1:
        prev_key = keys[0]
        prev_face = np.int32(face_ids[0])
        for index in range(1, record_count):
            key = keys[index]
            face = np.int32(face_ids[index])
            if key == prev_key:
                root_a = _find_root(parent, prev_face)
                root_b = _find_root(parent, face)
                if root_a != root_b:
                    if root_a < root_b:
                        parent[root_b] = root_a
                    else:
                        parent[root_a] = root_b
            else:
                prev_key = key
                prev_face = face
    # Because unions always attach the larger root to the smaller root,
    # parent[i] <= i holds for every face, allowing in-place relabeling.
    next_id = np.int32(0)
    for index in range(face_count):
        if parent[index] == index:
            parent[index] = next_id
            next_id += 1
        else:
            parent[index] = parent[parent[index]]
    return int(next_id), parent


def _packed_edge_component_labels(faces: np.ndarray) -> tuple[int, np.ndarray]:
    """Compute edge-connected component IDs using 12-byte in-place sorted edge records."""
    face_count = len(faces)
    record_dtype = np.dtype([("key", np.uint64), ("face", np.uint32)])
    records = np.empty(face_count * 3, dtype=record_dtype)
    for edge_index, (first, second) in enumerate(((0, 1), (1, 2), (2, 0))):
        edge_start = edge_index * face_count
        for start in range(0, face_count, _FACE_BATCH_SIZE):
            stop = min(start + _FACE_BATCH_SIZE, face_count)
            first_vertices = faces[start:stop, first].astype(np.uint64, copy=False)
            second_vertices = faces[start:stop, second].astype(np.uint64, copy=False)
            low = np.minimum(first_vertices, second_vertices)
            high = np.maximum(first_vertices, second_vertices)
            # Structured-dtype field access is invisible to ty's numpy stubs.
            records["key"][edge_start + start : edge_start + stop] = (low << 32) | high  # ty: ignore[invalid-argument-type]
            records["face"][edge_start + start : edge_start + stop] = np.arange(  # ty: ignore[invalid-argument-type]
                start, stop, dtype=np.uint32
            )
    records.sort(order="key", kind="quicksort")
    component_count, component_ids = _components_from_sorted_edge_records(
        records["key"],  # ty: ignore[invalid-argument-type]
        records["face"],  # ty: ignore[invalid-argument-type]
        face_count,
    )
    del records
    _trim_free_heap_pages()
    return component_count, component_ids


def _filter_faces_by_mask(faces: np.ndarray, keep_mask: np.ndarray, dtype: np.dtype) -> np.ndarray:
    """Gather kept faces in batches into a compact buffer of the target dtype."""
    kept_count = int(np.count_nonzero(keep_mask))
    filtered = np.empty((kept_count, 3), dtype=dtype)
    write = 0
    for start in range(0, len(faces), _FACE_BATCH_SIZE):
        stop = min(start + _FACE_BATCH_SIZE, len(faces))
        batch_mask = keep_mask[start:stop]
        if not np.any(batch_mask):
            continue
        selected = faces[start:stop][batch_mask]
        next_write = write + len(selected)
        filtered[write:next_write] = selected
        write = next_write
    return filtered


def clean_mesh(mesh: trimesh.Trimesh, settings: dict) -> trimesh.Trimesh:
    if not len(mesh.faces):
        if not len(mesh.vertices):
            return mesh
        result = mesh.copy()
        result.remove_unreferenced_vertices()
        return result

    vertices = np.asarray(mesh.vertices)
    faces = np.asarray(mesh.faces)
    vertex_count = len(vertices)
    keep_faces = _unique_face_keep_mask(faces, vertex_count)
    minimum_area = float(settings["min_triangle_area"])
    for start, stop, areas in _face_areas(vertices, faces):
        keep_faces[start:stop] &= areas > 0
        if minimum_area > 0:
            keep_faces[start:stop] &= areas >= minimum_area
        del areas

    minimum_component_area = float(settings["min_component_area"])
    needs_component_filter = minimum_component_area > 0 and np.any(keep_faces)
    if keep_faces.all() and not needs_component_filter:
        referenced_vertices = np.zeros(vertex_count, dtype=bool)
        for start in range(0, len(faces), _FACE_BATCH_SIZE):
            referenced_vertices[faces[start : start + _FACE_BATCH_SIZE]] = True
        if referenced_vertices.all():
            return mesh

    kept_count = int(np.count_nonzero(keep_faces))
    if not kept_count:
        raise ValueError(
            "cleaning removed all faces. Check the input geometry, min_triangle_area and min_component_area."
        )

    int32_max = np.iinfo(np.int32).max
    fits_int32 = vertex_count <= int32_max and kept_count <= int32_max
    filtered_faces = _filter_faces_by_mask(
        faces, keep_faces, np.dtype(np.int32 if fits_int32 else np.int64)
    )
    del keep_faces
    _trim_free_heap_pages()

    if needs_component_filter and len(filtered_faces):
        if fits_int32 and vertex_count <= _UINT32_MAX:
            component_count, component_ids = _packed_edge_component_labels(filtered_faces)
        else:
            adjacency = _face_adjacency_pairs(
                filtered_faces, vertex_count, include_nonmanifold=True
            )
            edge_count = len(adjacency)
            index_dtype = np.int32 if len(filtered_faces) <= int32_max else np.int64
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
        for start, stop, areas in _face_areas(vertices, filtered_faces):
            component_areas += np.bincount(
                component_ids[start:stop], weights=areas, minlength=component_count
            )
            del areas
        keep_component = component_areas >= minimum_component_area
        del component_areas
        write = 0
        for start in range(0, len(filtered_faces), _FACE_BATCH_SIZE):
            stop = min(start + _FACE_BATCH_SIZE, len(filtered_faces))
            batch_keep = keep_component[component_ids[start:stop]]
            if not np.any(batch_keep):
                continue
            retained = filtered_faces[start:stop][batch_keep]
            next_write = write + len(retained)
            filtered_faces[write:next_write] = retained
            write = next_write
        filtered_faces = filtered_faces[:write]
        del component_ids, keep_component
        _trim_free_heap_pages()

    if not len(filtered_faces):
        raise ValueError(
            "cleaning removed all faces. Check the input geometry, min_triangle_area and min_component_area."
        )

    referenced = np.zeros(vertex_count, dtype=bool)
    for start in range(0, len(filtered_faces), _FACE_BATCH_SIZE):
        referenced[filtered_faces[start : start + _FACE_BATCH_SIZE]] = True
    remap_dtype = np.int32 if vertex_count <= int32_max else np.int64
    remap = np.cumsum(referenced, dtype=remap_dtype)
    remap -= 1
    compact_faces = np.empty(filtered_faces.shape, dtype=np.int64)
    for start in range(0, len(filtered_faces), _FACE_BATCH_SIZE):
        stop = min(start + _FACE_BATCH_SIZE, len(filtered_faces))
        compact_faces[start:stop] = remap[filtered_faces[start:stop]]
    del filtered_faces, remap
    compact_vertices = vertices[referenced]
    del referenced
    _trim_free_heap_pages()
    return trimesh.Trimesh(vertices=compact_vertices, faces=compact_faces, process=False)
