"""Shared triangle geometry and face validation."""

from __future__ import annotations

import numpy as np


def _triangle_crosses(triangles: np.ndarray) -> np.ndarray:
    return np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])


def _face_geometry_arrays(vertices: np.ndarray, faces: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    cross = _triangle_crosses(vertices[faces])
    double_area = np.linalg.norm(cross, axis=1)
    normals = cross / np.maximum(double_area[:, None], 1e-30)
    return double_area * 0.5, normals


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
