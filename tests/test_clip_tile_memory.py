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


def test_clip_tile_preserves_shared_interior_edges_and_vertex_ids() -> None:
    # Two wholly retained triangles and two straddling triangles sharing edges/vertices
    # well inside the clip region (x = 0.25, far beyond the 1e-5 band merge tolerance).
    vertices = np.array(
        [
            # Interior shared edge for quad-split straddling face (x=0.25)
            [0.25, 0.2, 0.0],  # 0
            [0.25, 0.6, 0.0],  # 1
            [0.6, 0.4, 0.0],  # 2 (wholly retained)
            [-0.25, 0.4, 0.0],  # 3 (outside x=0, creates quad split)
            # Tri-split straddling face sharing retained vertex 0 with a retained face
            [0.25, 0.0, 0.0],  # 4 (inside, shared with retained face below)
            [-0.2, 0.0, 0.0],  # 5 (outside x=0)
            [-0.2, 0.2, 0.0],  # 6 (outside x=0)
            [0.6, 0.0, 0.0],  # 7 (inside)
            # Upper-plane straddling face sharing interior edge (1, 2)
            [0.25, 1.2, 0.0],  # 8 (outside y=1)
        ],
        dtype=np.float64,
    )
    faces = np.array(
        [
            [0, 2, 1],  # wholly retained
            [0, 1, 3],  # straddles x=0 (2 inside -> quad split), shares edge (0, 1)
            [4, 0, 7],  # wholly retained, shares vertex 0 with [0, 2, 1]
            [4, 5, 6],  # straddles x=0 (1 inside -> tri split), shares vertex 4
            [1, 2, 8],  # straddles y=1 (2 inside -> quad split), shares edge (1, 2)
        ],
        dtype=np.int64,
    )
    lower = np.array([0.0, 0.0], dtype=np.float64)
    upper = np.array([1.0, 1.0], dtype=np.float64)

    ref_v, ref_f = _reference_clip_tile(vertices, faces, lower, upper)
    got_v, got_f = tile_mesh.clip_tile(vertices, faces, lower, upper)

    assert len(got_f) == len(ref_f)
    assert len(got_v) == len(ref_v)
    assert _canonical_triangles(got_v, got_f) == _canonical_triangles(ref_v, ref_f)

    # Check undirected edge multiplicities directly on vertex IDs.
    edge_counts: dict[tuple[int, int], int] = {}
    for a, b, c in got_f:
        for u, v in ((int(a), int(b)), (int(b), int(c)), (int(c), int(a))):
            edge = (u, v) if u < v else (v, u)
            edge_counts[edge] = edge_counts.get(edge, 0) + 1

    # Find the exact interior shared edges by coordinate and verify each is shared by 2 faces.
    def _find_edge_count(p0: list[float], p1: list[float]) -> int:
        id0 = next(i for i, p in enumerate(got_v) if np.allclose(p, p0, atol=1e-9))
        id1 = next(i for i, p in enumerate(got_v) if np.allclose(p, p1, atol=1e-9))
        edge = (id0, id1) if id0 < id1 else (id1, id0)
        return edge_counts.get(edge, 0)

    assert _find_edge_count([0.25, 0.2, 0.0], [0.25, 0.6, 0.0]) == 2
    assert _find_edge_count([0.25, 0.6, 0.0], [0.6, 0.4, 0.0]) == 2

    # Ensure total boundary edge count matches the fully merged reference.
    ref_boundary = tile_mesh._boundary_edges(ref_f, vertex_count=len(ref_v))
    got_boundary = tile_mesh._boundary_edges(got_f, vertex_count=len(got_v))
    assert len(got_boundary) == len(ref_boundary)
    # Neither interior shared edge may appear on the boundary.
    boundary_coords = {
        tuple(sorted((tuple(np.round(got_v[u], 9)), tuple(np.round(got_v[v], 9)))))
        for u, v in got_boundary
    }
    assert tuple(sorted(((0.25, 0.2, 0.0), (0.25, 0.6, 0.0)))) not in boundary_coords
    assert tuple(sorted(((0.25, 0.6, 0.0), (0.6, 0.4, 0.0)))) not in boundary_coords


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


def test_core_margin_depth_masking_preserves_inside_and_zeroes_outside() -> None:
    from gs_tiled_depth.virtual_depth import _mask_depth_to_tile_core

    depth = np.array(
        [
            [2.0, 2.0, 2.0, 2.0],
            [2.0, 2.0, 2.0, 2.0],
            [2.0, 2.0, 2.0, 2.0],
            [2.0, 2.0, 2.0, 2.0],
        ],
        dtype=np.float32,
    )
    # Identity camera at origin looking along +Z with focal=2, center=(2, 2).
    # At z=2, pixel (col, row) projects to x = col + 0.5 - 2.0, y = row + 0.5 - 2.0.
    intrinsic = np.array([[2.0, 0.0, 2.0], [0.0, 2.0, 2.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    world_to_camera = np.eye(4, dtype=np.float64)
    voxel_size = 0.02
    truncation_voxels = 4.0
    margin = (truncation_voxels + 2.0) * voxel_size
    clip_lower = np.array([-0.5, -0.5], dtype=np.float64)
    clip_upper = np.array([0.5, 0.5], dtype=np.float64)

    masked = _mask_depth_to_tile_core(
        depth,
        intrinsic,
        world_to_camera,
        clip_lower - margin,
        clip_upper + margin,
        2,
    )
    # Center 2x2 pixels map to (+/-0.5, +/-0.5), inside [clip_lower - margin, clip_upper + margin].
    assert np.all(masked[1:3, 1:3] == 2.0)
    # Outer ring maps to +/-1.5, strictly outside the padded core bounds.
    assert np.all(masked[0, :] == 0.0)
    assert np.all(masked[3, :] == 0.0)
    assert np.all(masked[:, 0] == 0.0)
    assert np.all(masked[:, 3] == 0.0)


def test_clip_tile_zero_band_vertex_no_extrapolation_and_shared_vertex() -> None:
    # Triangle spans x >= 0 with one vertex kept (1.01e-8), one inside the
    # zero-band tolerance (0.99e-8 <= trimesh_tol.merge=1e-8), and one dropped (-1.0).
    # Adjacent retained triangle shares the zero-band vertex id 1.
    vertices = np.array(
        [
            [1.01e-8, 0.0, 0.0],  # 0: kept (-1)
            [0.99e-8, 1.0, 0.0],  # 1: zero band (0)
            [-1.0, 0.0, 1.0],  # 2: dropped (+1)
            [0.5, 0.5, 0.0],  # 3: kept (-1)
        ],
        dtype=np.float64,
    )
    faces = np.array(
        [
            [0, 1, 2],  # (-1, 0, +1)
            [0, 3, 1],  # (-1, -1, 0) sharing vertex 1 and edge (0, 1)
        ],
        dtype=np.int64,
    )
    lower = np.array([0.0], dtype=np.float64)
    upper = np.array([np.inf], dtype=np.float64)

    out_v, out_f = tile_mesh.clip_tile(vertices, faces, lower, upper)
    assert len(out_f) == 2
    assert out_v[:, 1].max() <= 1.0 + 1e-12
    assert out_v[:, 1].min() >= -1e-12
    assert out_v[:, 2].max() <= 1.0 + 1e-12
    assert out_v[:, 2].min() >= -1e-12
    # The clipped edge must remain strictly interior to the original triangle.
    assert np.all(out_v[:, 0] >= -1e-12)
    # Adjacent triangles must share the exact edge (0, 1) without a slit.
    _, topo = tile_mesh._boundary_edges(out_f, return_topology=True, vertex_count=len(out_v))
    assert topo["non_manifold_edges"] == 0
    assert topo["boundary_edges"] == 4


def test_clip_tile_removes_degenerate_faces_after_merge() -> None:
    vertices = np.array(
        [
            [0.0, 0.0, 0.0],
            [0.0, 1e-11, 0.0],  # merges with vertex 0 at digits=10
            [0.5, 0.5, 0.0],
            [0.5, 0.0, 0.0],
        ],
        dtype=np.float64,
    )
    faces = np.array([[0, 1, 2], [0, 3, 2]], dtype=np.int64)
    lower = np.array([0.0, 0.0], dtype=np.float64)
    upper = np.array([1.0, 1.0], dtype=np.float64)

    _, out_f = tile_mesh.clip_tile(vertices, faces, lower, upper)
    assert len(out_f) == 1
    assert np.all(out_f[:, 0] != out_f[:, 1])
    assert np.all(out_f[:, 1] != out_f[:, 2])
    assert np.all(out_f[:, 2] != out_f[:, 0])


def test_join_tiles_ignores_degenerate_faces_before_boundary_detection() -> None:
    # Degenerate face [0, 0, 1] would otherwise double-count boundary edge (0, 1).
    v0 = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.5, 0.5, 0.0]], dtype=np.float64)
    f0 = np.array([[0, 1, 2], [0, 0, 1]], dtype=np.int64)
    v1 = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.5, -0.5, 0.0]], dtype=np.float64)
    f1 = np.array([[0, 2, 1]], dtype=np.int64)
    tiles = {
        (0, 0): (v0, f0, np.array([0.0, 0.0]), np.array([1.0, 1.0])),
        (0, 1): (v1, f1, np.array([0.0, -1.0]), np.array([1.0, 0.0])),
    }
    points, faces, _ = tile_mesh.join_tiles_from_loader(
        list(tiles.keys()),
        lambda key: tiles[key],
        0.1,
        match_tolerance_voxels=0.5,
        plane_tolerance_voxels=0.5,
    )
    assert len(faces) == 2
    assert np.all(faces[:, 0] != faces[:, 1])
    assert np.all(faces[:, 1] != faces[:, 2])
    assert np.all(faces[:, 2] != faces[:, 0])
    _, topo = tile_mesh._boundary_edges(faces, return_topology=True, vertex_count=len(points))
    assert topo["non_manifold_edges"] == 0
