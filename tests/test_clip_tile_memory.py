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


def _mesh_min_angle(vertices: np.ndarray, faces: np.ndarray) -> float:
    p = vertices[faces]
    return float(tile_mesh._min_triangle_angle(p[:, 0], p[:, 1], p[:, 2]).min())


def _mesh_area(vertices: np.ndarray, faces: np.ndarray) -> float:
    p = vertices[faces]
    return float(0.5 * np.linalg.norm(np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), axis=1).sum())


def _boundary_edge_coords(
    vertices: np.ndarray, faces: np.ndarray
) -> set[tuple[tuple[float, float, float], tuple[float, float, float]]]:
    boundary = tile_mesh._boundary_edges(faces, vertex_count=len(vertices))
    return {
        tuple(sorted((tuple(np.round(vertices[u], 9)), tuple(np.round(vertices[v], 9)))))
        for u, v in boundary
    }


def _vertex_set(vertices: np.ndarray) -> set[tuple[float, float, float]]:
    return {tuple(np.round(v, 9).tolist()) for v in vertices}


def _assert_clipped_geometry_equivalent(
    got_v: np.ndarray,
    got_f: np.ndarray,
    ref_v: np.ndarray,
    ref_f: np.ndarray,
    *,
    require_same_vertices: bool = True,
) -> None:
    assert len(got_f) == len(ref_f)
    if require_same_vertices:
        assert _vertex_set(got_v) == _vertex_set(ref_v)
    assert np.isclose(_mesh_area(got_v, got_f), _mesh_area(ref_v, ref_f), rtol=0.0, atol=1e-12)
    assert _boundary_edge_coords(got_v, got_f) == _boundary_edge_coords(ref_v, ref_f)
    # Every clipped quad may flip diagonal only when it improves the minimum angle.
    assert _mesh_min_angle(got_v, got_f) >= _mesh_min_angle(ref_v, ref_f) - 1e-12
    assert np.all(got_f[:, 0] != got_f[:, 1])
    assert np.all(got_f[:, 1] != got_f[:, 2])
    assert np.all(got_f[:, 2] != got_f[:, 0])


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

    # Check every triangle's exact geometry: area, face count, and improved min angle.
    assert len(got_f) == len(ref_f)
    assert np.isclose(_mesh_area(got_v, got_f), _mesh_area(ref_v, ref_f), rtol=0.0, atol=1e-12)
    assert _mesh_min_angle(got_v, got_f) >= _mesh_min_angle(ref_v, ref_f) - 1e-12
    assert np.all(got_f[:, 0] != got_f[:, 1])
    assert np.all(got_f[:, 1] != got_f[:, 2])
    assert np.all(got_f[:, 2] != got_f[:, 0])
    # All outer boundary edges match except the collinear y=1 top segment of the
    # corner-straddling quad, whose split vertex shifts with the improved diagonal.
    got_boundary = _boundary_edge_coords(got_v, got_f)
    ref_boundary = _boundary_edge_coords(ref_v, ref_f)
    got_diff = got_boundary - ref_boundary
    ref_diff = ref_boundary - got_boundary
    assert len(got_diff) == 2 and len(ref_diff) == 2
    for edge in got_diff | ref_diff:
        assert edge[0][1] == 1.0 and edge[1][1] == 1.0
        assert edge[0][2] == 0.4 and edge[1][2] == 0.4
    assert np.isclose(
        sum(np.linalg.norm(np.subtract(b, a)) for a, b in got_diff),
        sum(np.linalg.norm(np.subtract(b, a)) for a, b in ref_diff),
        rtol=0.0,
        atol=1e-12,
    )
    # Non-quad faces (wholly inside, tri-split, and coplanar) must match identically.
    ref_tris = _canonical_triangles(ref_v, ref_f)
    for expected in (
        ((0.2, 0.2, 0.0), (0.5, 0.2, 0.0), (0.3, 0.5, 0.1)),
        ((0.0, 0.1, 0.0), (0.0, 0.2, 0.4), (0.0, 0.4, 0.0)),
    ):
        assert expected in ref_tris
        assert expected in _canonical_triangles(got_v, got_f)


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

    assert len(got_v) == len(ref_v)
    _assert_clipped_geometry_equivalent(got_v, got_f, ref_v, ref_f)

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


def test_clip_tile_corner_thin_face_single_ownership() -> None:
    # Issue #360 worked example: thin triangle straddling x=0 with all y inside 1e-8 merge tol.
    for reverse_winding in (False, True):
        verts = np.array([[-1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 5e-9, 0.0]], dtype=np.float64)
        faces = np.array([[0, 2, 1]] if reverse_winding else [[0, 1, 2]], dtype=np.int64)
        xv, xf = tile_mesh.clip_tile(verts, faces, np.array([0.0]), np.array([np.inf]))
        assert len(xf) == 1
        assert np.isclose(_mesh_area(xv, xf), 2.5e-9, rtol=1e-9)

        yv_pos, yf_pos = tile_mesh.clip_tile(
            xv, xf, np.array([-np.inf, 0.0]), np.array([np.inf, np.inf])
        )
        yv_neg, yf_neg = tile_mesh.clip_tile(
            xv, xf, np.array([-np.inf, -np.inf]), np.array([np.inf, 0.0])
        )
        assert len(yf_pos) + len(yf_neg) == 1
        assert len(yf_pos) == 1
        assert np.isclose(_mesh_area(yv_pos, yf_pos), 2.5e-9, rtol=1e-9)
        assert np.all(yf_pos[:, 0] != yf_pos[:, 1])
        assert np.all(yf_pos[:, 1] != yf_pos[:, 2])
        assert np.all(yf_pos[:, 2] != yf_pos[:, 0])

    # Genuine crossings inside the tolerance band (asymmetric and symmetric).
    for ys in ((-2e-9, 5e-9, 0.0), (-3e-9, 3e-9, 0.0)):
        verts = np.array(
            [[1.0, ys[0], 0.0], [0.0, ys[1], 0.0], [0.0, ys[2], 0.0]], dtype=np.float64
        )
        faces = np.array([[0, 1, 2]], dtype=np.int64)
        _, yf_pos = tile_mesh.clip_tile(
            verts, faces, np.array([-np.inf, 0.0]), np.array([np.inf, np.inf])
        )
        _, yf_neg = tile_mesh.clip_tile(
            verts, faces, np.array([-np.inf, -np.inf]), np.array([np.inf, 0.0])
        )
        assert len(yf_pos) + len(yf_neg) == 1
        assert len(yf_pos) == 1

    # Exactly coplanar valid faces keep the existing winding rule (dot_check < 0.0).
    coplanar_v = np.array([[0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    _, keep_f = tile_mesh.clip_tile(
        coplanar_v, np.array([[0, 2, 1]], dtype=np.int64), np.array([0.0]), np.array([np.inf])
    )
    _, drop_f = tile_mesh.clip_tile(
        coplanar_v, np.array([[0, 1, 2]], dtype=np.int64), np.array([0.0]), np.array([np.inf])
    )
    assert len(keep_f) == 1
    assert len(drop_f) == 0


def test_clip_tile_quad_diagonal_improves_minimum_angle_and_keeps_tie() -> None:
    # Issue #360 worked example: A=(1,0), B=(0.001,0.1), C=(0,0.1/1.001), E=(0,0).
    verts = np.array(
        [[-1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.001, 0.1, 0.0], [0.5, 0.0, 0.0]],
        dtype=np.float64,
    )
    # Include an extra triangle sharing retained edge (A, B) to confirm ID preservation.
    faces = np.array([[0, 1, 2]], dtype=np.int64)
    out_v, out_f = tile_mesh.clip_tile(verts[:3], faces, np.array([0.0]), np.array([np.inf]))
    assert len(out_f) == 2

    # Compute the fixed A-C split baseline for comparison.
    quad_pts = np.array(
        [[1.0, 0.0, 0.0], [0.001, 0.1, 0.0], [0.0, 0.1 / 1.001, 0.0], [0.0, 0.0, 0.0]],
        dtype=np.float64,
    )
    ac_faces = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int64)
    ac_min_deg = np.degrees(_mesh_min_angle(quad_pts, ac_faces))
    got_min_deg = np.degrees(_mesh_min_angle(out_v, out_f))
    assert ac_min_deg < 0.02
    assert got_min_deg > 0.5
    assert np.isclose(
        _mesh_area(out_v, out_f), _mesh_area(quad_pts, ac_faces), rtol=0.0, atol=1e-12
    )
    assert _boundary_edge_coords(out_v, out_f) == _boundary_edge_coords(quad_pts, ac_faces)
    # Consistent +Z winding on both output faces.
    p = out_v[out_f]
    assert np.all(np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])[:, 2] > 0.0)
    # Shared retained vertex IDs remain connected along the interior diagonal (2 edges shared).
    _, topo = tile_mesh._boundary_edges(out_f, return_topology=True, vertex_count=len(out_v))
    assert topo["boundary_edges"] == 4
    assert topo["non_manifold_edges"] == 0

    # On an exact tie (symmetric rectangle), keep the original A-C diagonal ([0,1,2], [0,2,3]).
    sym_quad = np.array([[0, 1, 2, 3]], dtype=np.int64)
    sym_coords = np.array(
        [[[1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 0.0]]],
        dtype=np.float64,
    )
    np.testing.assert_array_equal(
        tile_mesh._triangulate_clipped_quads(sym_quad, sym_coords),
        np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int64),
    )


def test_clip_tile_strictly_interior_plane_skips_face_copies(monkeypatch) -> None:
    real_concat = np.concatenate
    concat_calls = 0

    def counting_concat(*args, **kwargs):
        nonlocal concat_calls
        concat_calls += 1
        return real_concat(*args, **kwargs)

    # Case 1: all vertices referenced and strictly inside x >= 0.
    verts_all = np.array([[1.0, 0.2, 0.0], [2.0, 0.2, 0.0], [1.5, 0.8, 0.0]], dtype=np.float64)
    faces_all = np.array([[0, 1, 2]], dtype=np.int64)
    verts_copy = verts_all.copy()
    faces_copy = faces_all.copy()

    monkeypatch.setattr(np, "concatenate", counting_concat)
    out_v, out_f = tile_mesh.clip_tile(verts_all, faces_all, np.array([0.0]), np.array([np.inf]))
    monkeypatch.setattr(np, "concatenate", real_concat)

    assert concat_calls == 0
    np.testing.assert_array_equal(out_v, verts_copy)
    np.testing.assert_array_equal(out_f, faces_copy)
    np.testing.assert_array_equal(verts_all, verts_copy)
    np.testing.assert_array_equal(faces_all, faces_copy)

    # Case 2: unused vertices strictly inside, followed by a subsequent cutting plane.
    verts_unused = np.array(
        [
            [0.5, 0.2, 0.0],  # 0: unused
            [0.8, 0.2, 0.0],  # 1: used
            [1.6, 0.2, 0.0],  # 2: used, cut by x <= 1.0
            [1.2, 0.8, 0.0],  # 3: used, cut by x <= 1.0
        ],
        dtype=np.float64,
    )
    faces_unused = np.array([[1, 2, 3]], dtype=np.int64)
    vu_orig = verts_unused.copy()
    fu_orig = faces_unused.copy()

    concat_calls = 0
    monkeypatch.setattr(np, "concatenate", counting_concat)
    int_v, int_f = tile_mesh._clip_axis_plane(verts_unused, faces_unused, 0, 0.0, 1.0)
    monkeypatch.setattr(np, "concatenate", real_concat)
    assert concat_calls == 0
    assert len(int_v) == 3
    np.testing.assert_array_equal(int_f, [[0, 1, 2]])
    # Caller buffers must remain completely unmodified.
    np.testing.assert_array_equal(verts_unused, vu_orig)
    np.testing.assert_array_equal(faces_unused, fu_orig)

    # Full clip with both strictly interior lower plane and cutting upper plane.
    cut_v, cut_f = tile_mesh.clip_tile(verts_unused, faces_unused, np.array([0.0]), np.array([1.0]))
    assert len(cut_f) == 1
    assert np.max(cut_v[:, 0]) <= 1.0 + 1e-12
    np.testing.assert_array_equal(verts_unused, vu_orig)
    np.testing.assert_array_equal(faces_unused, fu_orig)


def test_join_tiles_splits_two_edges_on_one_face() -> None:
    # Issue #361 worked three-quadrant example: splitting both AC and AB yields 7 faces.
    sw_v = np.array([[0.0, 0.0, 0.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]], dtype=np.float64)
    sw_f = np.array([[0, 1, 2]], dtype=np.int64)  # (A, C, B), +Z normal
    se_v = np.array(
        [[0.0, 0.0, 0.0], [0.0, -0.5, 0.0], [0.0, -1.0, 0.0], [1.0, -0.5, 0.0]],
        dtype=np.float64,
    )
    se_f = np.array([[0, 1, 3], [1, 2, 3]], dtype=np.int64)  # (A,M,D), (M,B,D), +Z normal
    nw_v = np.array(
        [[-0.5, 0.0, 0.0], [0.0, 0.0, 0.0], [-1.0, 0.0, 0.0], [-0.5, 1.0, 0.0]],
        dtype=np.float64,
    )
    nw_f = np.array([[0, 1, 3], [2, 0, 3]], dtype=np.int64)  # (N,A,E), (C,N,E), +Z normal
    parts = {
        (0, 0): (sw_v, sw_f, np.array([-np.inf, -np.inf]), np.array([0.0, 0.0])),
        (1, 0): (se_v, se_f, np.array([0.0, -np.inf]), np.array([np.inf, 0.0])),
        (0, 1): (nw_v, nw_f, np.array([-np.inf, 0.0]), np.array([0.0, np.inf])),
    }
    points, faces, stats = tile_mesh.join_tiles(
        parts, 1.0, match_tolerance_voxels=0.25, plane_tolerance_voxels=0.0001
    )
    assert len(faces) == 7
    assert stats["seam_boundary_edges"] == 0
    assert stats["seam_boundary_length"] == 0.0
    assert stats["mesh_topology"]["stitched"]["non_manifold_edges"] == 0
    p = points[faces]
    assert np.all(np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])[:, 2] > 0.0)


def test_join_tiles_prevents_transitive_corner_weld() -> None:
    # Issue #361 worked four-quadrant example: heights 0, 0.125, 0.250, 0.375.
    # Pairwise unions pass at 0.125, but collapsing NW (0.375) to SW (0) moves it 0.375 > 0.25.
    heights = {(0, 0): 0.0, (1, 0): 0.125, (1, 1): 0.250, (0, 1): 0.375}
    signs = {(0, 0): (-1, -1), (1, 0): (1, -1), (1, 1): (1, 1), (0, 1): (-1, 1)}
    parts = {}
    for tile, z in heights.items():
        sx, sy = signs[tile]
        p0 = [0.0, 0.0, z]
        p1 = [sx * 1.0, sy * 0.5, z]
        p2 = [sx * 0.5, sy * 1.0, z]
        verts = np.array([p0, p1, p2], dtype=np.float64)
        cross_z = (p1[0] - p0[0]) * (p2[1] - p0[1]) - (p1[1] - p0[1]) * (p2[0] - p0[0])
        faces = np.array([[0, 1, 2]] if cross_z > 0 else [[0, 2, 1]], dtype=np.int64)
        low = np.array([-np.inf if tile[0] == 0 else 0.0, -np.inf if tile[1] == 0 else 0.0])
        high = np.array([0.0 if tile[0] == 0 else np.inf, 0.0 if tile[1] == 0 else np.inf])
        parts[tile] = (verts, faces, low, high)

    points, faces, stats = tile_mesh.join_tiles(
        parts, 1.0, match_tolerance_voxels=0.25, plane_tolerance_voxels=0.0001
    )
    # Corners must NOT collapse into a single point; max distance between original NW corner
    # and its welded vertex in the output must stay <= 0.25.
    nw_corner = np.array([0.0, 0.0, 0.375])
    corner_points = points[np.all(np.abs(points[:, :2]) < 1e-9, axis=1)]
    assert len(corner_points) >= 2
    assert np.min(np.linalg.norm(corner_points - nw_corner, axis=1)) <= 0.25 + 1e-12
    assert stats["welded_pairs"] < 3


def _exhaustive_seam_metrics(
    points: np.ndarray,
    faces: np.ndarray,
    interfaces: list[tuple[int, float, list[tuple[int, float, float]]]],
    epsilon: float,
) -> tuple[int, float]:
    boundary_edges = tile_mesh._boundary_edges(faces, vertex_count=len(points))
    edges = points[boundary_edges]
    on_seam = np.zeros(len(edges), dtype=bool)
    interface_bounds: dict[int, dict[float, list]] = {}
    for axis, plane, face_bounds in interfaces:
        interface_bounds.setdefault(axis, {}).setdefault(plane, []).append(face_bounds)
    for axis, planes_map in interface_bounds.items():
        planes = np.asarray(sorted(planes_map), dtype=np.float64)
        midpoint = edges[:, 0, axis] + (edges[:, 1, axis] - edges[:, 0, axis]) * 0.5
        plane_indices = np.searchsorted(planes, midpoint).clip(max=len(planes) - 1)
        prev = np.maximum(plane_indices - 1, 0)
        closer = np.abs(midpoint - planes[prev]) < np.abs(midpoint - planes[plane_indices])
        plane_indices[closer] = prev[closer]
        on_plane = np.all(
            np.abs(edges[:, :, axis] - planes[plane_indices, None]) <= epsilon, axis=1
        )
        for pi in np.unique(plane_indices[on_plane]):
            selected = np.flatnonzero(on_plane & (plane_indices == pi))
            within_face = np.zeros(len(selected), dtype=bool)
            for face_bounds in planes_map[planes[pi]]:
                within = np.ones(len(selected), dtype=bool)
                for other_axis, low, high in face_bounds:
                    within &= (
                        (edges[selected, :, other_axis] >= low - epsilon)
                        & (edges[selected, :, other_axis] <= high + epsilon)
                    ).all(axis=1)
                within_face |= within
            on_seam[selected] |= within_face
    return int(on_seam.sum()), float(
        np.linalg.norm(edges[on_seam, 1] - edges[on_seam, 0], axis=1).sum()
    )


def _collect_interfaces(parts: dict) -> list[tuple[int, float, list[tuple[int, float, float]]]]:
    interfaces = []
    dimensions = len(next(iter(parts))) if parts else 2
    for tile, (_, _, low, high) in parts.items():
        for axis in range(dimensions):
            neighbor = tuple(v + (i == axis) for i, v in enumerate(tile))
            if neighbor not in parts:
                continue
            other_axes = [i for i in range(dimensions) if i != axis]
            face_bounds = [(i, float(low[i]), float(high[i])) for i in other_axes]
            interfaces.append((axis, float(high[axis]), face_bounds))
    return interfaces


def test_seam_measurement_matches_exhaustive_xy_and_xyz() -> None:
    eps = 1e-4
    # Sparse XY grid with epsilon-boundary endpoints and a gap between rows.
    xy_parts = {}
    for r in (0, 1, 3):
        y0, y1 = float(r), float(r + 1)
        lv = np.array(
            [
                [1.0, y0 - 0.5 * eps, 0.0],
                [1.0, y1 + 0.5 * eps, 0.0],
                [0.5, y0 + 0.5, 0.0],
            ]
        )
        rv = np.array(
            [
                [1.0, y0 + 0.2, 5.0],
                [1.0, y0 + 0.8, 5.0],
                [1.5, y0 + 0.5, 5.0],
            ]
        )
        lf = np.array([[0, 1, 2]], dtype=np.int64)
        rf = np.array([[0, 2, 1]], dtype=np.int64)
        xy_parts[(0, r)] = (lv, lf, np.array([0.0, y0]), np.array([1.0, y1]))
        xy_parts[(1, r)] = (rv, rf, np.array([1.0, y0]), np.array([2.0, y1]))
    pts, fcs, stats = tile_mesh.join_tiles(
        xy_parts, 1.0, match_tolerance_voxels=0.25, plane_tolerance_voxels=eps
    )
    exp_edges, exp_len = _exhaustive_seam_metrics(pts, fcs, _collect_interfaces(xy_parts), eps)
    assert stats["seam_boundary_edges"] == exp_edges
    assert np.isclose(stats["seam_boundary_length"], exp_len, rtol=0.0, atol=1e-12)

    # XYZ 3D grid fallback check.
    xyz_parts = {}
    for z in (0, 1):
        lv = np.array([[1.0, 0.1, z + 0.2], [1.0, 0.9, z + 0.2], [0.5, 0.5, z + 0.5]])
        rv = np.array([[1.0, 0.1, z + 5.2], [1.0, 0.9, z + 5.2], [1.5, 0.5, z + 5.5]])
        lf = np.array([[0, 1, 2]], dtype=np.int64)
        rf = np.array([[0, 2, 1]], dtype=np.int64)
        xyz_parts[(0, 0, z)] = (
            lv,
            lf,
            np.array([0.0, 0.0, float(z)]),
            np.array([1.0, 1.0, float(z + 1)]),
        )
        xyz_parts[(1, 0, z)] = (
            rv,
            rf,
            np.array([1.0, 0.0, float(z)]),
            np.array([2.0, 1.0, float(z + 1)]),
        )
    pts3, fcs3, stats3 = tile_mesh.join_tiles(
        xyz_parts, 1.0, match_tolerance_voxels=0.25, plane_tolerance_voxels=eps
    )
    exp_e3, exp_l3 = _exhaustive_seam_metrics(pts3, fcs3, _collect_interfaces(xyz_parts), eps)
    assert stats3["seam_boundary_edges"] == exp_e3
    assert np.isclose(stats3["seam_boundary_length"], exp_l3, rtol=0.0, atol=1e-12)


def test_split_seams_spare_capacity_matches_fallback() -> None:
    points = np.array(
        [[0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.5, 0.0], [1.0, 0.0, 0.0]],
        dtype=np.float64,
    )
    base_faces = np.array([[0, 1, 2], [3, 0, 4], [1, 3, 4]], dtype=np.int64)
    owners = {0: {(0, 0), (1, 0)}, 1: {(0, 0), (1, 0)}}

    # Spare-capacity buffer (4 rows available for 3 active faces -> 1 extra face fits in place).
    buf = np.zeros((4, 3), dtype=np.int64)
    buf[:3] = base_faces
    reused = tile_mesh._split_seams(points, buf[:3], owners, 1e-4, 0.25, face_buffer=buf)
    assert np.shares_memory(reused, buf)
    assert len(reused) == 4

    # Fallback path (no spare capacity).
    fallback = tile_mesh._split_seams(points, base_faces.copy(), owners, 1e-4, 0.25)
    assert len(fallback) == 4
    np.testing.assert_array_equal(reused, fallback)
