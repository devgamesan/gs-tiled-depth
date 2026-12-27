from __future__ import annotations

import numpy as np
from trimesh import Trimesh
from trimesh.intersections import slice_faces_plane

from gs_tiled_depth import tile_mesh


def _reference_clip_tile(
    vertices: np.ndarray,
    faces: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    vertices = np.asarray(vertices, dtype=np.float64)
    faces = np.asarray(faces, dtype=np.int64)
    for axis in range(len(lower)):
        normal = np.eye(3)[axis]
        for bound, keep_direction in ((lower[axis], 1), (upper[axis], -1)):
            if np.isfinite(bound) and len(faces):
                vertices, faces, _ = slice_faces_plane(
                    vertices,
                    faces,
                    normal * keep_direction,
                    normal * bound,
                )
    mesh = Trimesh(vertices=vertices, faces=faces, process=False)
    mesh.merge_vertices(digits_vertex=10)
    return (
        np.asarray(mesh.vertices, dtype=np.float64).reshape(-1, 3),
        np.asarray(mesh.faces, dtype=np.int64).reshape(-1, 3),
    )


def _canonical_triangles(
    vertices: np.ndarray, faces: np.ndarray
) -> set[tuple[tuple[float, float, float], ...]]:
    tris = set()
    for face in faces:
        pts = [tuple(np.round(vertices[idx], 9).tolist()) for idx in face]
        # Canonicalize cyclic rotation while preserving orientation.
        rotations = [tuple(pts[k:] + pts[:k]) for k in range(3)]
        tris.add(min(rotations))
    return tris


def test_clip_tile_matches_reference_slice_faces_plane() -> None:
    vertices = np.array(
        [
            # Strictly inside box [0, 1] x [0, 1]
            [0.2, 0.2, 0.0],
            [0.5, 0.2, 0.0],
            [0.3, 0.5, 0.1],
            # Strictly outside (x < 0)
            [-2.0, 0.2, 0.0],
            [-1.5, 0.2, 0.0],
            [-1.7, 0.6, 0.0],
            # Straddling x=0 with 1 vertex inside
            [0.4, 0.3, 0.2],
            [-0.4, 0.2, 0.2],
            [-0.4, 0.6, 0.2],
            # Straddling x=0 with 2 vertices inside
            [0.3, 0.7, 0.3],
            [0.3, 0.9, 0.3],
            [-0.3, 0.8, 0.3],
            # Straddling x=1 and y=1 corner
            [0.7, 0.7, 0.4],
            [1.4, 0.7, 0.4],
            [0.8, 1.4, 0.4],
            # Coplanar on x=0, normal pointing -X (dot with +X normal < 0 -> kept)
            [0.0, 0.1, 0.0],
            [0.0, 0.4, 0.0],
            [0.0, 0.2, 0.4],
            # Coplanar on x=0, normal pointing +X (dot with +X normal > 0 -> dropped)
            [0.0, 0.5, 0.0],
            [0.0, 0.8, 0.0],
            [0.0, 0.6, 0.4],
            # Degenerate coplanar on x=0
            [0.0, 0.2, 0.9],
            [0.0, 0.4, 0.9],
            [0.0, 0.6, 0.9],
        ],
        dtype=np.float64,
    )
    faces = np.array(
        [
            [0, 1, 2],
            [3, 4, 5],
            [6, 7, 8],
            [9, 10, 11],
            [12, 13, 14],
            [15, 17, 16],  # normal (-1, 0, 0)
            [18, 19, 20],  # normal (+1, 0, 0)
            [21, 22, 23],  # degenerate
        ],
        dtype=np.int64,
    )
    lower = np.array([0.0, 0.0], dtype=np.float64)
    upper = np.array([1.0, 1.0], dtype=np.float64)

    ref_v, ref_f = _reference_clip_tile(vertices, faces, lower, upper)
    got_v, got_f = tile_mesh.clip_tile(vertices, faces, lower, upper)

    assert len(got_f) == len(ref_f)
    assert _canonical_triangles(got_v, got_f) == _canonical_triangles(ref_v, ref_f)


def test_clip_tile_trims_free_heap_pages(monkeypatch) -> None:
    calls = 0

    def fake_trim() -> None:
        nonlocal calls
        calls += 1

    monkeypatch.setattr(tile_mesh, "_trim_free_heap_pages", fake_trim)
    vertices = np.array(
        [
            [-0.5, 0.2, 0.0],
            [0.5, 0.2, 0.0],
            [0.2, 0.7, 0.0],
        ],
        dtype=np.float64,
    )
    faces = np.array([[0, 1, 2]], dtype=np.int64)
    lower = np.array([0.0, 0.0], dtype=np.float64)
    upper = np.array([1.0, 1.0], dtype=np.float64)

    out_v, out_f = tile_mesh.clip_tile(vertices, faces, lower, upper)
    assert len(out_f) == 2
    assert len(out_v) == 4
    assert calls >= 2
