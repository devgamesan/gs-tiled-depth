"""Local TSDF ownership, strip clipping and partial checkpoint resumption."""

import numpy as np
import pytest

from gs_tiled_depth import local_strips
from gs_tiled_depth.local_grid import fuse_pair, write_frame
from gs_tiled_depth.local_strips import LocalStrips
from gs_tiled_depth.tile_mesh import clip_tile


@pytest.mark.parametrize("axis", [0, 1])
def test_fuse_pair_requires_both_sides_and_a_crossing(tmp_path, axis):
    left = tmp_path / "left"
    right = tmp_path / "right"
    intrinsic = np.array([[60.0, 0, 32], [0, 60.0, 32], [0, 0, 1.0]])
    depth = np.ones((64, 64), dtype=np.float32)
    write_frame(left, 0, depth, intrinsic, np.eye(4), 2.0)
    assert fuse_pair(left, right, axis, 0.0, 0.025, 4.0) is None
    write_frame(right, 0, depth, intrinsic, np.eye(4), 2.0)
    vertices, faces = fuse_pair(left, right, axis, 0.0, 0.025, 4.0)
    coordinates = vertices[faces, axis]
    assert np.any((coordinates.min(axis=1) < 0) & (coordinates.max(axis=1) > 0))

    # Both tiles still contribute but the gap prevents a crossing triangle.
    depth[abs(np.indices(depth.shape)[1 - axis] - 32) < 12] = 0
    for folder in (left, right):
        write_frame(folder, 0, depth, intrinsic, np.eye(4), 2.0)
    disconnected = fuse_pair(left, right, axis, 0.0, 0.025, 4.0)
    assert disconnected is not None
    assert not local_strips._crosses_face(disconnected, axis, 0.0, [-1, -1], [1, 1])


def test_crossing_outside_shared_face_does_not_replace_strip(tmp_path, monkeypatch):
    keys = [(0, 0), (1, 0)]
    points, faces = sheet(1)
    points[:, 1] += 5
    monkeypatch.setattr(local_strips, "fuse_pair", lambda *args: (points, faces))
    grid = strips(tmp_path, keys)
    for key in keys:
        result = grid.build(key, lambda key, folder: (*sheet(0), 2))
        np.testing.assert_array_equal(result[0], sheet(0)[0])


def sheet(height):
    points = np.array([[-1, -1, height], [3, -1, height], [3, 3, height], [-1, 3, height]], float)
    return points, np.array([[0, 1, 2], [0, 2, 3]])


def strips(root, keys):
    tiles = {key: (np.array(key), np.array(key) + 1) for key in keys}
    return LocalStrips(root, keys, tiles, 0.01, 4.0)


def core_centers(mesh, key):
    points, faces = clip_tile(*mesh[:2], np.array(key), np.array(key) + 1)
    return points[faces].mean(axis=1)


@pytest.mark.parametrize("resume", [False, True])
def test_shared_strip_both_sides_and_partial_resume(tmp_path, monkeypatch, resume):
    left, right = (0, 0), (1, 0)
    rendered = []
    fused = []

    def render(key, folder):
        rendered.append(key)
        return *sheet(0), 7

    def fuse(a, b, axis, plane, voxel, truncation):
        fused.append((axis, plane))
        return sheet(1)

    monkeypatch.setattr(local_strips, "fuse_pair", fuse)
    grid = strips(tmp_path, [left, right])
    for key in [right] if resume else [left, right]:
        result = grid.build(key, render)
        assert result[2] == 7
        centers = core_centers(result, key)
        patch = abs(centers[:, 0] - 1) < 0.2
        assert patch.any() and not patch.all()
        np.testing.assert_allclose(centers[:, 2], patch.astype(float))
    assert sorted(rendered) == [left, right]
    assert fused == [(0, 1)]


def test_first_axis_owns_corner(tmp_path, monkeypatch):
    monkeypatch.setattr(local_strips, "fuse_pair", lambda a, b, axis, *args: sheet(axis + 1))
    key = (0, 0)
    grid = strips(tmp_path, [key, (1, 0), (0, 1)])
    result = grid.build(key, lambda key, folder: (*sheet(0), 1))
    centers = core_centers(result, key)
    assert set(centers[:, 2]) == {0, 1, 2}
    expected = np.where(centers[:, 0] > 0.8, 1, np.where(centers[:, 1] > 0.8, 2, 0))
    np.testing.assert_allclose(centers[:, 2], expected)


def test_empty_strip_reuses_fallback(tmp_path, monkeypatch):
    keys = [(0, 0, 0), (0, 0, 1)]
    attempts = []

    def missing(a, b, axis, *args):
        attempts.append(axis)
        return None

    monkeypatch.setattr(local_strips, "fuse_pair", missing)
    grid = strips(tmp_path, keys)
    for key in keys:
        result = grid.build(key, lambda key, folder: (*sheet(0), 2))
        for actual, original in zip(result[:2], sheet(0), strict=True):
            np.testing.assert_array_equal(actual, original)
    assert attempts == [2]


def test_prefetched_checkpoint_hit_releases_temporary_files(tmp_path, monkeypatch):
    keys = [(0, 0), (1, 0)]
    grid = strips(tmp_path, keys)
    monkeypatch.setattr(local_strips, "fuse_pair", lambda *args: sheet(0))
    grid.build(keys[0], lambda *args: (*sheet(0), 1))
    grid.discard(keys[1])
    assert not list(tmp_path.iterdir())


def test_usd_precision_removes_only_collapsed_faces(tmp_path):
    from gs_tiled_depth.meshio import (
        discard_collapsed_usd_faces,
        load_mesh,
        mesh_from_arrays,
        save_mesh,
    )

    vertices = np.array([[-100, 0, 0], [100, 0, 0], [100, 1, 0], [100 - 1e-7, 0, 0]], float)
    mesh = mesh_from_arrays(vertices, np.array([[0, 1, 2], [1, 3, 2]]))
    assert discard_collapsed_usd_faces(mesh) == 1
    assert discard_collapsed_usd_faces(mesh) == 0
    target = tmp_path / "precision.usdc"
    config = {
        "scene": {"up_axis": "Y", "meters_per_unit": 1.0},
        "pipelines": {"mesh_postprocess": {"appearance": {"color_srgb": [0.5, 0.5, 0.5]}}},
    }
    save_mesh(mesh, target, config)
    reopened = load_mesh(target)
    np.testing.assert_array_equal(reopened.faces, mesh.faces)
    assert reopened.area_faces.tolist() == [100.0]


@pytest.mark.parametrize("last_y", [0.5, -3.0])
def test_face_intersection_is_independent_of_winding(last_y):
    vertices = np.array([[-1, 0.5, 0], [1, 3, 0], [1, last_y, 0]], dtype=float)
    for faces in (np.array([[0, 1, 2]]), np.array([[0, 2, 1]])):
        assert local_strips._crosses_face((vertices, faces), 0, 0, [-1, 0], [0, 1])


def test_grid_edges_excludes_ambiguous_and_clipped_points():
    points = np.array(
        [
            [-0.25, 0.5, 0.5],
            [-0.2, 0.5, 0.5],  # second intersection on the same grid edge
            [0.5, 0.5, 0.5],  # grid corner
            [0.0, 0.0, 0.5],  # clipped point, only one fixed coordinate
            [0.5, -1.0, 0.5],
            [8.5, 0.0, 0.5],  # outside transition
        ]
    )
    ids, keys = local_strips._grid_edges(points, 0, 0, 1, 1.0)
    np.testing.assert_array_equal(ids, [4])
    np.testing.assert_array_equal(keys, [[0, -3, 0]])


@pytest.mark.parametrize("side", [-1, 1])
def test_blend_matches_at_cut_and_tapers_to_shared_surface(side):
    points = np.array([[0.5 * side, 0.5, 0], [2.5 * side, 1.5, 0], [4.5 * side, 0.5, 0]])
    faces = np.array([[0, 1, 2]])
    original = points.copy()
    original[:, 2] = [0.2, 0.1, 0.2]
    result, patch = local_strips._blend_strip((original, faces), (points, faces), 0, 0, side, 1.0)
    np.testing.assert_allclose(result[:, 2], [0.2, 0.05, 0])
    np.testing.assert_array_equal(result[:, :2], points[:, :2])
    np.testing.assert_array_equal(points[:, 2], 0)
    np.testing.assert_array_equal(patch, faces)


@pytest.mark.parametrize("opposed", [False, True])
def test_blend_rejects_parallel_sheets_and_opposed_normals(opposed):
    points = np.array([[0.5, 0.5, 0], [0.5, 1.5, 0], [-0.5, 0.5, 0]])
    faces = np.array([[0, 1, 2]])
    original = points.copy()
    original[:, 2] = [0.1, 0.2, 0.1] if opposed else 0.1
    reference = (original, faces[:, ::-1] if opposed else faces)
    result, _ = local_strips._blend_strip(reference, (points, faces), 0, 0, 1, 1.0)
    np.testing.assert_array_equal(result, points)


def test_blend_rejects_face_reversal():
    # Only vertex zero is grid-aligned. Matching it across the opposite edge
    # would reverse this face even though both input normals agree.
    points = np.array([[0, 0.5, 0.5], [0.1, 0.4, 0.5], [0.1, 0.6, 0.5]])
    faces = np.array([[0, 1, 2]])
    original = points + [0.2, 0, 0]
    result, _ = local_strips._blend_strip((original, faces), (points, faces), 0, 0, 1, 1.0)
    np.testing.assert_array_equal(result, points)


@pytest.mark.parametrize("empty", [False, True])
def test_blend_keeps_shared_surface_without_matching_edges(empty):
    points = np.array([[0.5, 0.5, 0], [0.5, 1.5, 0], [-0.5, 0.5, 0]])
    faces = np.array([[0, 1, 2]])
    reference = (points[:0], faces[:0]) if empty else (points + [0, 8, 0], faces)
    result, _ = local_strips._blend_strip(reference, (points, faces), 0, 0, 1, 1.0)
    np.testing.assert_array_equal(result, points)
