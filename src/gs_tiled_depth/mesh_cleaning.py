"""Mesh cleaning and component filtering."""

from __future__ import annotations

import numpy as np
import trimesh
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from .mesh_topology import _FACE_BATCH_SIZE, _face_adjacency_pairs, _unique_face_keep_mask


def _face_areas(vertices: np.ndarray, faces: np.ndarray):
    """Yield face areas without materializing all face coordinates."""
    for start in range(0, len(faces), _FACE_BATCH_SIZE):
        stop = min(start + _FACE_BATCH_SIZE, len(faces))
        triangles = vertices[faces[start:stop]]
        areas = trimesh.triangles.area(triangles)
        yield start, stop, areas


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
    for start, stop, areas in _face_areas(mesh.vertices, faces):
        keep_faces[start:stop] &= areas > 0
        if minimum_area > 0:
            keep_faces[start:stop] &= areas >= minimum_area
        del areas

    minimum_component_area = float(settings["min_component_area"])
    needs_component_filter = minimum_component_area > 0 and np.any(keep_faces)
    if keep_faces.all() and not needs_component_filter:
        referenced_vertices = np.zeros(len(mesh.vertices), dtype=bool)
        referenced_vertices[faces] = True
        if referenced_vertices.all():
            return mesh

    filtered_faces = faces[keep_faces]
    if needs_component_filter and len(filtered_faces):
        adjacency = _face_adjacency_pairs(
            filtered_faces, len(mesh.vertices), include_nonmanifold=True
        )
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
        for start, stop, areas in _face_areas(mesh.vertices, filtered_faces):
            component_areas += np.bincount(
                component_ids[start:stop], weights=areas, minlength=component_count
            )
            del areas
        filtered_faces = filtered_faces[component_areas[component_ids] >= minimum_component_area]
        del component_ids, component_areas

    if not len(filtered_faces):
        raise ValueError(
            "cleaning removed all faces. Check the input geometry, min_triangle_area and min_component_area."
        )

    referenced = np.zeros(len(mesh.vertices), dtype=bool)
    referenced[filtered_faces] = True
    remap = np.full(len(mesh.vertices), -1, dtype=np.int64)
    remap[referenced] = np.arange(np.count_nonzero(referenced), dtype=np.int64)
    compact_vertices = np.asarray(mesh.vertices)[referenced]
    compact_faces = remap[filtered_faces]
    return trimesh.Trimesh(vertices=compact_vertices, faces=compact_faces, process=False)
