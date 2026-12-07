from __future__ import annotations

import numpy as np
import pytest
import trimesh
from scipy.spatial import cKDTree

from gs_tiled_depth.config import _validate
from gs_tiled_depth.tile_mesh import simplify_tile_mesh_constrained


def _grid_mesh(*, step=False, size=12):
    x, y = np.meshgrid(np.linspace(0, 1, size), np.linspace(0, 1, size))
    z = (x >= 0.5).astype(np.float64) * 0.4 if step else np.zeros_like(x)
    vertices = np.column_stack((x.ravel(), y.ravel(), z.ravel()))
    faces = []
    for row in range(size - 1):
        for column in range(size - 1):
            first = row * size + column
            right = first + 1
            below = first + size
            diagonal = below + 1
            faces.extend(((first, right, diagonal), (first, diagonal, below)))
    return vertices, np.asarray(faces, dtype=np.int64)


def test_constrained_tile_simplification_reduces_planar_faces():
    vertices, faces = _grid_mesh()

    simplified_vertices, simplified_faces, metrics = simplify_tile_mesh_constrained(
        vertices,
        faces,
        0.5,
        0.02,
        max_surface_error_voxels=0.5,
    )

    assert len(simplified_faces) < len(faces)
    assert metrics["reason"] == "target-reached"
    assert metrics["surface_error_within_limit"]
    assert metrics["normal_change_within_limit"]
    assert metrics["features_within_limit"]
    assert metrics["topology_within_limit"]
    assert simplified_vertices.shape[1] == 3
    boundary_vertices = vertices[
        np.isclose(vertices[:, 0], 0)
        | np.isclose(vertices[:, 0], 1)
        | np.isclose(vertices[:, 1], 0)
        | np.isclose(vertices[:, 1], 1)
    ]
    boundary_distances = cKDTree(simplified_vertices).query(boundary_vertices)[0]
    assert np.max(boundary_distances) == 0


def test_constrained_tile_simplification_keeps_step_when_limits_fail():
    vertices, faces = _grid_mesh(step=True)

    simplified_vertices, simplified_faces, metrics = simplify_tile_mesh_constrained(
        vertices,
        faces,
        0.5,
        0.02,
        max_surface_error_voxels=0.5,
        max_normal_change_degrees=15,
    )

    np.testing.assert_array_equal(simplified_vertices, vertices)
    np.testing.assert_array_equal(simplified_faces, faces)
    assert metrics["reason"] == "constraints-prevented-target"
    assert not metrics["normal_change_within_limit"]


def test_constrained_tile_simplification_keeps_thin_column_features():
    mesh = trimesh.creation.box(extents=[0.04, 0.04, 0.4])
    vertices, faces = trimesh.remesh.subdivide_to_size(mesh.vertices, mesh.faces, 0.1)

    simplified_vertices, simplified_faces, metrics = simplify_tile_mesh_constrained(
        vertices,
        faces,
        0.5,
        0.02,
        max_surface_error_voxels=0.5,
        max_normal_change_degrees=15,
    )

    np.testing.assert_array_equal(simplified_vertices, vertices)
    np.testing.assert_array_equal(simplified_faces, faces)
    assert not metrics["normal_change_within_limit"]


def test_tile_simplification_normal_constraint_requires_surface_limit():
    from gs_tiled_depth.config import load_config, sample_config_path

    config = load_config(sample_config_path())
    config["pipelines"]["reconstruction"]["tile_simplification"] = {
        "enabled": True,
        "target_face_ratio": 0.25,
        "max_normal_change_degrees": 15,
    }

    with pytest.raises(ValueError, match="requires"):
        _validate(config)
