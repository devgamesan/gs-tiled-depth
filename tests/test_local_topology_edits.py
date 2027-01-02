import numpy as np
import trimesh

from gs_tiled_depth._topology_edits import LocalTopologyEdits
from gs_tiled_depth.mesh_repair import repair_mesh_topology
from gs_tiled_depth.mesh_validation import default_topology_validation_settings


def _repair(vertices, faces, **overrides):
    settings = default_topology_validation_settings()
    settings.update(mode="repair", **overrides)
    mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
    metrics = {}
    repaired = repair_mesh_topology(mesh, settings, voxel_size=0.03, metrics=metrics)
    return repaired, metrics


def test_vertex_merge_keeps_seam_and_rejects_disconnected_fans():
    vertices = [
        [0, 0, 0],
        [1, 0, 0],
        [0, 1, 0],
        [0, 0, 0.0001],
        [1, 0, 0.0001],
        [0, -1, 0],
        [10, 0, 0],
        [11, 0, 0],
        [10, 1, 0],
        [10, 0, 0.0001],
        [9, 0, 0],
        [10, -1, 0],
    ]
    faces = [[0, 1, 2], [4, 3, 5], [6, 7, 8], [9, 10, 11]]

    repaired, metrics = _repair(vertices, faces)

    assert len(repaired.vertices) == len(vertices) - 2
    assert metrics["repairs_applied"]["duplicate_vertices_merged"] == 2
    assert metrics["after"]["counts"]["non_manifold_vertices"] == 0
    assert any(
        region["reason"] == "merge_would_create_non_manifold_vertex"
        for region in metrics["rejected_regions"]
    )


def test_invalid_geometry_cleanup_survives_duplicate_cleanup_rejection():
    vertices = [
        [0, 0, 0],
        [1, 0, 0],
        [0, 1, 0],
        [0, -1, 0],
        [10, 0, 0],
        [11, 0, 0],
        [10, 1, 0],
        [10, 0, 0.0001],
        [11, 0, 0.0001],
        [10, -1, 0],
        [100, np.nan, 0],
    ]
    faces = [[0, 1, 2], [0, 2, 1], [0, 1, 3], [4, 5, 6], [8, 7, 9]]
    repaired, metrics = _repair(vertices, faces, repair_non_manifold=False)

    assert np.isfinite(repaired.vertices).all()
    assert metrics["repairs_applied"]["unused_vertices_removed"] == 1
    assert metrics["repairs_applied"]["duplicate_faces_removed"] == 0
    assert metrics["repairs_applied"]["duplicate_vertices_merged"] == 2


def test_pinch_splits_do_not_exceed_duplicate_budget_earned_by_safe_welds():
    seam_vertices = np.array(
        [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 0.0001], [1, 0, 0.0001], [0, -1, 0]]
    )
    pinch_vertices = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [-1, 0, 0], [0, -1, 0]])
    pinch_faces = np.array([[0, 1, 2], [0, 3, 4]])
    vertices = np.vstack(
        [seam_vertices, *(pinch_vertices + [offset, 0, 0] for offset in (10, 20, 30))]
    )
    faces = np.vstack([[[0, 1, 2], [4, 3, 5]], *(pinch_faces + start for start in (6, 11, 16))])

    _, metrics = _repair(vertices, faces)

    assert metrics["repairs_applied"]["duplicate_vertices_merged"] == 2
    assert metrics["repairs_applied"]["pinch_vertices_split"] == 2
    assert metrics["before"]["counts"]["duplicate_vertices"] == 2
    assert metrics["after"]["counts"]["duplicate_vertices"] == 2
    assert metrics["after"]["counts"]["non_manifold_vertices"] == 1
    assert any(
        item["reason"] == "coincident_duplicate_budget_exceeded"
        for item in metrics["rejected_regions"]
    )


def test_t_junction_keeps_safe_split_and_rejects_disconnected_surface():
    vertices = [
        [0, 0, 0],
        [2, 0, 0],
        [1, 1, 0],
        [1, 0, 0],
        [1, -1, 0],
        [10, 0, 0],
        [12, 0, 0],
        [11, 1, 0],
        [11, 0, 0],
        [10.5, -1, 0],
        [11.5, -1, 0],
    ]
    faces = [[0, 1, 2], [0, 4, 3], [3, 4, 1], [5, 6, 7], [8, 9, 10]]

    repaired, metrics = _repair(vertices, faces, max_t_junction_face_growth_ratio=1.0)

    assert len(repaired.faces) == len(faces) + 1
    assert metrics["repairs_applied"]["t_junctions_split"] == 1
    assert metrics["before"]["counts"]["t_junctions"] == 2
    assert metrics["after"]["counts"]["t_junctions"] == 1
    assert metrics["after"]["counts"]["non_manifold_vertices"] == 0
    assert any(
        region["reason"] == "split_would_create_non_manifold_vertex"
        for region in metrics["rejected_regions"]
    )


def test_local_edit_rejects_crossing_with_spatial_neighbor():
    vertices = np.array(
        [
            [0, 0, 0],
            [1, 0, 0],
            [0, 1, 0],
            [0, 0, 0.1],
            [-0.02, 0.02, 0.06],
            [0.3, 0.02, 0.06],
            [0.1, 0.02, 0.11],
        ]
    )
    faces = np.array([[0, 1, 2], [4, 5, 6]])
    edits = LocalTopologyEdits(
        vertices, faces, displacement=0.1, check_intersections=True, junction_tolerance=0
    )

    assert edits.rejection({0: (3, 1, 2)}, {}) == "would_create_self_intersection"
    np.testing.assert_array_equal(edits.result(), faces)


def test_t_junction_rejects_a_new_junction_on_the_split_interior_edge():
    vertices = [
        [0, 0, 0],
        [2, 0, 0],
        [1, 1, 0],
        [1, 0, 0],
        [1, -1, 0],
        [1, 0.5, 0.001],
        [1.1, 0.5, 1],
        [1, 0.6, 1],
    ]
    faces = [[0, 1, 2], [0, 4, 3], [3, 4, 1], [5, 6, 7]]
    repaired, metrics = _repair(
        vertices, faces, repair_non_manifold=False, max_t_junction_face_growth_ratio=1.0
    )

    np.testing.assert_array_equal(repaired.faces, faces)
    assert metrics["before"]["counts"]["t_junctions"] == 1
    assert metrics["repairs_applied"]["t_junctions_split"] == 0
    assert any(
        item["reason"] == "split_would_create_t_junction" for item in metrics["rejected_regions"]
    )


def test_local_edit_rejects_shared_edge_fold_and_shared_vertex_pierce():
    # Merging vertex 3 onto vertex 0 creates a folded 180-degree pair sharing edge (0, 1).
    fold_verts = np.array(
        [
            [0.0, 0.0, 0.0],  # 0
            [1.0, 0.0, 0.0],  # 1
            [0.5, 1.0, 0.0],  # 2
            [0.0, 0.0, 1e-6],  # 3 (near 0)
            [0.4, 0.8, 0.0],  # 4
        ],
        dtype=np.float64,
    )
    fold_faces = np.array([[0, 1, 2], [3, 4, 1]], dtype=np.int64)
    fold_edits = LocalTopologyEdits(
        fold_verts,
        fold_faces,
        displacement=1e-4,
        check_intersections=True,
        junction_tolerance=0.0,
    )
    assert fold_edits.rejection({1: (0, 4, 1)}, {}) == "would_create_self_intersection"

    # Merging vertex 3 (z=+1e-5) onto vertex 4 (z=-1e-5) keeps 1 shared vertex (0)
    # while making opposite edge (4, 5) pierce the interior of face 0.
    pierce_verts = np.array(
        [
            [0.0, 0.0, 0.0],  # 0 (shared vertex)
            [2.0, -1.0, 0.0],  # 1
            [2.0, 1.0, 0.0],  # 2
            [1.0, 0.0, 1e-5],  # 3 (face 1 strictly above z=0 except at 0)
            [1.0, 0.0, -1e-5],  # 4 (below z=0)
            [1.0, 0.0, 1.0],  # 5
        ],
        dtype=np.float64,
    )
    pierce_faces = np.array([[0, 1, 2], [0, 3, 5]], dtype=np.int64)
    pierce_edits = LocalTopologyEdits(
        pierce_verts,
        pierce_faces,
        displacement=1e-4,
        check_intersections=True,
        junction_tolerance=0.0,
    )
    assert pierce_edits._intersection_regresses({1: (0, 4, 5)}, {}) is True


def test_local_edit_coplanar_single_vertex_and_distance_t_junction():
    # 1-shared-vertex coplanar positive-area overlap must be caught.
    verts = np.array(
        [
            [0.0, 0.0, 0.0],  # 0 shared
            [2.0, 0.0, 0.0],  # 1
            [0.0, 2.0, 0.0],  # 2
            [1.5, 0.5, 0.0],  # 3
            [0.5, 1.5, 0.0],  # 4
            [-1.0, 0.0, 0.0],  # 5
            [0.0, -1.0, 0.0],  # 6
        ],
        dtype=np.float64,
    )
    faces = np.array([[0, 1, 2], [0, 5, 6]], dtype=np.int64)
    edits = LocalTopologyEdits(
        verts, faces, displacement=3.0, check_intersections=True, junction_tolerance=0.0
    )
    assert edits._intersection_regresses({1: (0, 3, 4)}, {}) is True

    # Distance-based T-junction endpoint exclusion in LocalTopologyEdits.
    tj_verts = np.array(
        [
            [0.0, 0.0, 0.0],
            [10.0, 0.0, 0.0],
            [5.0, 2.0, 0.0],
            [0.05, 0.0, 0.0],
            [0.05, -0.5, 0.0],
            [0.2, -0.5, 0.0],
            [0.05, 0.0, 0.1],
        ],
        dtype=np.float64,
    )
    tj_faces = np.array([[0, 1, 2], [6, 4, 5]], dtype=np.int64)
    tj_edits = LocalTopologyEdits(
        tj_verts, tj_faces, displacement=0.2, check_intersections=False, junction_tolerance=0.003
    )
    assert tj_edits.rejection({1: (3, 4, 5)}, {}) == "would_create_t_junction"
