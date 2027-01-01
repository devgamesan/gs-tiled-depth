"""Mesh cleaning and component filtering."""

from __future__ import annotations

import gc

import numpy as np
import trimesh
from numba import njit
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from .console import Progress
from .console import log as log_message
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
def _union_faces(parent: np.ndarray, face_a: np.int32, face_b: np.int32) -> None:
    root_a = _find_root(parent, face_a)
    root_b = _find_root(parent, face_b)
    if root_a != root_b:
        if root_a < root_b:
            parent[root_b] = root_a
        else:
            parent[root_a] = root_b


@njit(cache=True, nogil=True)
def _components_from_faces(faces: np.ndarray, vertex_count: int) -> tuple[int, np.ndarray]:
    """Label edge-connected face components in O(F + V) without sorting edge keys."""
    face_count = len(faces)
    first = np.full(vertex_count, -1, dtype=np.int32)
    second = np.full(vertex_count, -1, dtype=np.int32)
    # Canonical triangle a <= b <= c: bucket (a, b) and (a, c) under a, and (b, c) under b.
    records = np.empty((face_count, 4), dtype=np.int32)
    for i in range(face_count):
        a = np.int32(faces[i, 0])
        b = np.int32(faces[i, 1])
        c = np.int32(faces[i, 2])
        if a > b:
            a, b = b, a
        if b > c:
            b, c = c, b
        if a > b:
            a, b = b, a
        records[i, 0] = b
        records[i, 1] = c
        records[i, 2] = first[a]
        records[i, 3] = second[b]
        first[a] = np.int32(i)
        second[b] = np.int32(i)

    parent = np.arange(face_count, dtype=np.int32)
    owner = np.full(vertex_count, -1, dtype=np.int32)
    for low in range(vertex_count):
        if first[low] < 0 and second[low] < 0:
            continue
        i = second[low]
        while i >= 0:
            c = records[i, 1]
            prev = owner[c]
            if prev < 0:
                owner[c] = i
            else:
                _union_faces(parent, prev, i)
            i = records[i, 3]
        i = first[low]
        while i >= 0:
            b = records[i, 0]
            prev = owner[b]
            if prev < 0:
                owner[b] = i
            else:
                _union_faces(parent, prev, i)
            c = records[i, 1]
            prev = owner[c]
            if prev < 0:
                owner[c] = i
            else:
                _union_faces(parent, prev, i)
            i = records[i, 2]
        # Clear only touched entries so we never allocate an extra neighbors buffer.
        i = second[low]
        while i >= 0:
            owner[records[i, 1]] = -1
            i = records[i, 3]
        i = first[low]
        while i >= 0:
            owner[records[i, 0]] = -1
            owner[records[i, 1]] = -1
            i = records[i, 2]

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


def _packed_edge_component_labels(faces: np.ndarray, vertex_count: int) -> tuple[int, np.ndarray]:
    """Compute edge-connected component IDs with O(F + V) vertex buckets and union-find."""
    component_count, component_ids = _components_from_faces(faces, vertex_count)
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


def clean_mesh(
    mesh: trimesh.Trimesh, settings: dict, *, consume_input: bool = False, log=log_message
) -> trimesh.Trimesh:
    if not len(mesh.faces):
        if not len(mesh.vertices):
            return mesh
        result = mesh.copy()
        result.remove_unreferenced_vertices()
        return result

    vertices = np.asarray(mesh.vertices)
    faces = np.asarray(mesh.faces)
    vertex_count = len(vertices)
    log(f"[cleaning] checking {len(faces):,} faces for duplicates")
    keep_faces = _unique_face_keep_mask(faces, vertex_count)
    _trim_free_heap_pages()
    minimum_area = float(settings["min_triangle_area"])
    log(f"[cleaning] checking triangle areas across {len(faces):,} faces")
    progress = Progress("[cleaning] triangle areas checked", emit=log)
    for start, stop, areas in _face_areas(vertices, faces):
        keep_faces[start:stop] &= areas > 0
        if minimum_area > 0:
            keep_faces[start:stop] &= areas >= minimum_area
        del areas
        progress.update(stop, len(faces))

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
    log(f"[cleaning] gathering {kept_count:,} retained faces")
    filtered_faces = _filter_faces_by_mask(
        faces, keep_faces, np.dtype(np.int32 if fits_int32 else np.int64)
    )
    del keep_faces
    if consume_input:
        mesh.faces = None
        del faces
        gc.collect()
    _trim_free_heap_pages()

    if needs_component_filter and len(filtered_faces):
        log(f"[cleaning] finding connected components across {len(filtered_faces):,} faces")
        if fits_int32 and vertex_count <= _UINT32_MAX:
            component_count, component_ids = _packed_edge_component_labels(
                filtered_faces, vertex_count
            )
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
        log(f"[cleaning] measuring areas of {component_count:,} components")
        progress = Progress("[cleaning] component face areas measured", emit=log)
        component_areas = np.zeros(component_count, dtype=np.float64)
        use_compact_area_batches = component_count >= 40 * _FACE_BATCH_SIZE
        for start, stop, areas in _face_areas(vertices, filtered_faces):
            batch_component_ids = component_ids[start:stop]
            if use_compact_area_batches:
                active_components, compact_ids = np.unique(batch_component_ids, return_inverse=True)
                partial_areas = np.bincount(
                    compact_ids, weights=areas, minlength=len(active_components)
                )
                component_areas[active_components] += partial_areas
            else:
                component_areas += np.bincount(
                    batch_component_ids, weights=areas, minlength=component_count
                )
            del areas
            progress.update(stop, len(filtered_faces))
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

    log(f"[cleaning] compacting vertices for {len(filtered_faces):,} retained faces")
    referenced = np.zeros(vertex_count, dtype=bool)
    for start in range(0, len(filtered_faces), _FACE_BATCH_SIZE):
        referenced[filtered_faces[start : start + _FACE_BATCH_SIZE]] = True
    remap_dtype = np.int32 if vertex_count <= int32_max else np.int64
    remap = np.cumsum(referenced, dtype=remap_dtype)
    remap -= 1
    for start in range(0, len(filtered_faces), _FACE_BATCH_SIZE):
        stop = min(start + _FACE_BATCH_SIZE, len(filtered_faces))
        filtered_faces[start:stop] = remap[filtered_faces[start:stop]]
    del remap
    compact_vertices = vertices[referenced]
    del referenced
    if consume_input:
        mesh.vertices = None
        del vertices
        gc.collect()
    _trim_free_heap_pages()
    return trimesh.Trimesh(vertices=compact_vertices, faces=filtered_faces, process=False)
