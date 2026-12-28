"""Shared triangle geometry and face validation."""

from __future__ import annotations

import numpy as np

_GEOMETRY_BATCH_SIZE = 500_000


def _triangle_crosses(triangles: np.ndarray) -> np.ndarray:
    return np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])


def _face_geometry_arrays(
    vertices: np.ndarray, faces: np.ndarray, *, batch_size: int = _GEOMETRY_BATCH_SIZE
) -> tuple[np.ndarray, np.ndarray]:
    n_faces = len(faces)
    if n_faces <= batch_size:
        cross = _triangle_crosses(vertices[faces])
        double_area = np.linalg.norm(cross, axis=1)
        normals = cross / np.maximum(double_area[:, None], 1e-30)
        return double_area * 0.5, normals
    areas = np.empty(n_faces, dtype=np.float64)
    normals = np.empty((n_faces, 3), dtype=np.float64)
    for start in range(0, n_faces, batch_size):
        stop = min(start + batch_size, n_faces)
        cross = _triangle_crosses(vertices[faces[start:stop]])
        double_area = np.linalg.norm(cross, axis=1)
        areas[start:stop] = double_area * 0.5
        normals[start:stop] = cross / np.maximum(double_area[:, None], 1e-30)
    return areas, normals


def _face_centers_and_geometry(
    vertices: np.ndarray, faces: np.ndarray, *, batch_size: int = _GEOMETRY_BATCH_SIZE
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n_faces = len(faces)
    centers = np.empty((n_faces, 3), dtype=np.float64)
    areas = np.empty(n_faces, dtype=np.float64)
    normals = np.empty((n_faces, 3), dtype=np.float64)
    for start in range(0, n_faces, batch_size):
        stop = min(start + batch_size, n_faces)
        triangles = vertices[faces[start:stop]]
        centers[start:stop] = triangles.mean(axis=1)
        cross = _triangle_crosses(triangles)
        double_area = np.linalg.norm(cross, axis=1)
        areas[start:stop] = double_area * 0.5
        normals[start:stop] = cross / np.maximum(double_area[:, None], 1e-30)
    return centers, areas, normals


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
