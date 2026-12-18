import numpy as np
import pytest
import trimesh

from gs_tiled_depth.meshops import edge_topology_counts
from gs_tiled_depth.surface_gaps import fill_observed_gaps

VOXEL = 0.05
ROWS = 12


def _panels(step=0.0):
    x, y = np.meshgrid(np.arange(9), np.arange(ROWS + 1))
    left = np.column_stack((x.ravel() - 8, y.ravel(), np.zeros(x.size))) * VOXEL
    right = left + [9 * VOXEL, 0, step]
    cells = np.arange(x.size).reshape(x.shape)[:-1, :-1]
    panel = (cells.reshape(-1, 1, 1) + [[0, 1, 9], [1, 10, 9]]).reshape(-1, 3)
    ids = np.arange(len(panel))
    up = np.array([0.0, 0.0, 1.0])
    regions = [(ids, up, 0.0), (ids + len(panel), up, -step)]
    return np.vstack((left, right)), np.vstack((panel, panel + len(left))), regions


def _observations(rim_only=False):
    x, y = np.meshgrid(np.linspace(0, 1, 2 if rim_only else 9), np.linspace(0, ROWS, 8 * ROWS + 1))
    positions = np.column_stack((x.ravel(), y.ravel(), np.zeros(x.size))) * VOXEL
    return dict(positions=positions, tolerance=2 * VOXEL)


def test_bridge_observed_slit_connects_panels_with_consistent_winding():
    vertices, faces, regions = _panels()
    result, metrics = fill_observed_gaps(
        vertices, faces, regions, VOXEL, _observations(), bridge_regions=regions
    )
    assert metrics["bridged_contours"] == 1
    assert metrics["bridge_faces"] == 2 * ROWS
    np.testing.assert_array_equal(result[: len(faces)], faces)
    added = result[len(faces) :]
    assert len(added) == 2 * ROWS
    a, b, c = vertices[added].transpose(1, 0, 2)
    signed_area = np.cross(b - a, c - a)[:, 2] / 2
    assert np.all(signed_area > 0)
    assert signed_area.sum() == pytest.approx(ROWS * VOXEL**2)
    mesh = trimesh.Trimesh(vertices=vertices, faces=result, process=False)
    assert mesh.body_count == 1
    assert mesh.is_winding_consistent
    assert edge_topology_counts(result, len(vertices)) == dict(
        boundary_edges=2 * (17 + ROWS), non_manifold_edges=0
    )


@pytest.mark.parametrize("case", ["no_evidence", "rim_only", "step", "obstacle"])
def test_bridge_requires_interior_evidence_same_grade_and_clearance(case):
    step = 0.1 * VOXEL if case == "step" else 0.0
    vertices, faces, regions = _panels(step)
    evidence = None if case == "no_evidence" else _observations(rim_only=case == "rim_only")
    if case == "step":
        positions = evidence["positions"]
        positions[:, 2] = positions[:, 0] * step / VOXEL
    if case == "obstacle":
        obstacle = trimesh.creation.box(extents=(0.2 * VOXEL, ROWS * VOXEL, 0.1))
        obstacle.apply_translation((0.5 * VOXEL, ROWS * VOXEL / 2, 0))
        faces = np.vstack((faces, obstacle.faces + len(vertices)))
        vertices = np.vstack((vertices, obstacle.vertices))
    result, metrics = fill_observed_gaps(
        vertices, faces, regions, VOXEL, evidence, bridge_regions=regions
    )
    assert metrics["bridged_contours"] == 0
    assert metrics["bridge_faces"] == 0
    np.testing.assert_array_equal(result, faces)


def test_crossing_bridges_do_not_overlap():
    xy = np.array([[-0.75, -0.4], [-0.75, 0.4], [-3, 0]]) * VOXEL
    rotation = np.array([[0, -1], [1, 0]])
    points = np.vstack([xy @ np.linalg.matrix_power(rotation, i) for i in range(4)])
    vertices = np.column_stack((points, np.zeros(len(points))))
    faces = np.arange(12).reshape(-1, 3)
    regions = [(np.arange(4), np.array([0.0, 0.0, 1.0]), 0.0)]
    x, y = np.meshgrid(np.linspace(-0.05, 0.05, 101), np.linspace(-0.05, 0.05, 101))
    evidence = dict(
        positions=np.column_stack((x.ravel(), y.ravel(), np.zeros(x.size))), tolerance=0.1
    )
    result, metrics = fill_observed_gaps(
        vertices, faces, regions, VOXEL, evidence, bridge_regions=regions
    )
    assert metrics["bridged_contours"] == 1
    assert metrics["bridge_faces"] == 2
    assert len(result) == 6


def test_connected_floor_retriangulates_as_one_plane():
    from gs_tiled_depth.meshops import replace_floor

    vertices, faces, _ = _panels()
    metrics = {}
    result = replace_floor(
        trimesh.Trimesh(vertices, faces, process=False),
        "Z",
        VOXEL,
        metrics,
        evidence=_observations(),
    )
    assert metrics["bridged_contours"] == 1
    assert metrics["bridge_faces"] == 2 * ROWS
    assert len(result.faces) == 2


def _sampled_panel(rows, right, wobble):
    # Keep the outer edge straight and vary only the facing contour.
    y = np.asarray(rows)
    x = np.array([1.0, 9.0] if right else [-8.0, 0.0])
    xy = np.stack(np.meshgrid(x, y), axis=-1)
    xy[:, 0 if right else 1, 0] += wobble * np.sin(2 * np.pi * y / y[-1])
    points = np.column_stack((xy.reshape(-1, 2), np.zeros(xy.size // 2))) * VOXEL
    cells = 2 * np.arange(len(y) - 1)
    faces = cells[:, None, None] + [[0, 1, 2], [1, 3, 2]]
    return points, faces.reshape(-1, 3)


@pytest.mark.parametrize(
    ("left", "right", "wobble"),
    [
        ([0, 4], [0, 1, 2, 3, 4], 0.0),
        ([0, 0.8, 2.5, 4], [0, 0.6, 1.6, 2.9, 3.5, 4], 0.0),
        ([0, 1, 2, 3, 4], [0, 0.7, 1.5, 2.5, 3.3, 4], 0.04),
    ],
)
def test_bridge_entire_contours_with_different_sampling(left, right, wobble):
    a, fa = _sampled_panel(left, False, wobble)
    b, fb = _sampled_panel(right, True, wobble)
    vertices = np.vstack((a, b))
    faces = np.vstack((fa, fb + len(a)))
    normal = np.array([0.0, 0.0, 1.0])
    regions = [(np.arange(len(fa)), normal, 0.0), (np.arange(len(fa), len(faces)), normal, 0.0)]
    result, metrics = fill_observed_gaps(
        vertices, faces, regions, VOXEL, _observations(), bridge_regions=regions
    )
    expected = len(left) + len(right) - 2
    assert metrics["bridged_contours"] == 1
    assert metrics["bridge_faces"] == expected
    assert len(result) == len(faces) + expected
    np.testing.assert_array_equal(result[: len(faces)], faces)
    mesh = trimesh.Trimesh(vertices=vertices, faces=result, process=False)
    assert mesh.body_count == 1
    assert mesh.is_winding_consistent
    assert (mesh.face_normals[:, 2] > 0).all()
    assert mesh.area == pytest.approx(17 * 4 * VOXEL**2)
    assert edge_topology_counts(result, len(vertices)) == dict(
        boundary_edges=expected + 6, non_manifold_edges=0
    )


def test_missing_interior_observations_reject_whole_contour():
    vertices, faces, regions = _panels()
    evidence = _observations()
    positions = evidence["positions"]
    evidence["positions"] = positions[abs(positions[:, 1] - ROWS * VOXEL / 2) > 2 * VOXEL]
    result, metrics = fill_observed_gaps(
        vertices, faces, regions, VOXEL, evidence, bridge_regions=regions
    )
    assert metrics["bridged_contours"] == 0
    assert metrics["bridge_faces"] == 0
    np.testing.assert_array_equal(result, faces)


def test_obstacle_sharing_one_rim_vertex_blocks_contour():
    vertices, faces, regions = _panels()
    start = len(vertices)
    vertices = np.vstack((vertices, [[0.01, 0.298, 0], [0.01, 0.302, 0]]))
    faces = np.vstack((faces, [6 * 9 + 8, start, start + 1]))
    result, metrics = fill_observed_gaps(
        vertices, faces, regions, VOXEL, _observations(), bridge_regions=regions
    )
    assert metrics["supported_contours"] == 1
    assert metrics["bridged_contours"] == 0
    np.testing.assert_array_equal(result, faces)
