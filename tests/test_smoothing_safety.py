from unittest.mock import Mock

import numpy as np
import pytest
import trimesh

from gs_tiled_depth.mesh_smoothing import _limit_smoothing_step
from gs_tiled_depth.meshops import smooth_mesh

_SETTINGS = {"iterations": 1, "lambda": 0.5, "mu": -0.53, "preserve_boundary": True}


def _fan(boundary, center):
    vertices = np.column_stack((np.array([*boundary, center]), np.zeros(len(boundary) + 1)))
    faces = [(len(boundary), index, (index + 1) % len(boundary)) for index in range(len(boundary))]
    return trimesh.Trimesh(vertices=vertices, faces=faces, process=False)


def _one_unguarded_fan_iteration(mesh):
    vertices = mesh.vertices.copy()
    average = vertices[:-1].mean(axis=0)
    for coefficient in (_SETTINGS["lambda"], _SETTINGS["mu"]):
        vertices[-1] += coefficient * (average - vertices[-1])
    return vertices


def _cross(vertices, faces):
    a, b, c = np.asarray(vertices, dtype=np.float64)[faces].transpose(1, 0, 2)
    return np.cross(b - a, c - a)


def _assert_safe_faces(before, after, faces):
    start = _cross(before, faces)
    end = _cross(after, faces)
    start_area = np.linalg.norm(start, axis=1) / 2
    end_area = np.linalg.norm(end, axis=1) / 2
    assert np.all(start_area > 1e-12)
    assert np.all(end_area > 1e-12)
    assert np.all(end_area >= 0.15 * start_area)
    assert np.all(np.einsum("ij,ij->i", start, end) > 0)


@pytest.mark.parametrize("failure", ["flip", "collapse"])
def test_smoothing_protects_skinny_faces_at_a_concave_boundary(failure):
    boundary = [(-3, -2), (3, -2), (3, 4), (0, 0), (-3, 4)]
    net = _SETTINGS["lambda"] + _SETTINGS["mu"] * (1 - _SETTINGS["lambda"])
    height = -0.01 if failure == "flip" else -0.8 * net / (1 - net)
    mesh = _fan(boundary, (0, height))
    unguarded = _cross(_one_unguarded_fan_iteration(mesh), mesh.faces)
    if failure == "flip":
        assert np.any(unguarded[:, 2] < 0)
    else:
        assert np.any(np.linalg.norm(unguarded, axis=1) / 2 <= 1e-12)

    smoothed = smooth_mesh(mesh, _SETTINGS)

    np.testing.assert_array_equal(smoothed.faces, mesh.faces)
    np.testing.assert_array_equal(smoothed.vertices[:-1], mesh.vertices[:-1])
    _assert_safe_faces(mesh.vertices, smoothed.vertices, mesh.faces)


def test_smoothing_stops_when_a_complete_taubin_pair_restores_the_vertices(monkeypatch):
    mesh = _fan([(-1, -1), (1, -1), (1, 1), (-1, 1)], (0.75, 0))
    # The center contracts to 0.5, then expands back to exactly 0.75.
    settings = {**_SETTINGS, "backend": "cpu", "iterations": 8, "lambda": 1 / 3, "mu": -0.5}
    limit = Mock(wraps=_limit_smoothing_step)
    monkeypatch.setattr("gs_tiled_depth.mesh_smoothing._limit_smoothing_step", limit)

    smoothed = smooth_mesh(mesh, settings)

    np.testing.assert_array_equal(smoothed.vertices, mesh.vertices)
    assert limit.call_count == 2


def test_smoothing_continues_for_small_nonzero_displacements():
    mesh = _fan([(-1, -1), (1, -1), (1, 1), (-1, 1)], (1e-9, 0))
    iterations = 4
    smoothed = smooth_mesh(mesh, {**_SETTINGS, "iterations": iterations})

    factor = (1 - _SETTINGS["lambda"]) * (1 - _SETTINGS["mu"])
    assert smoothed.vertices[-1, 0] == pytest.approx(1e-9 * factor**iterations, abs=1e-20)


def test_smoothing_scales_expansion_by_each_vertex_accepted_contraction():
    boundary = [(-3, -2), (3, -2), (3, 4), (0, 0), (-3, 4)]
    # The concave tip limits the first three centers to zero, quarter and
    # half steps. The fourth center can take the full contraction.
    heights = np.array([-0.01, -0.2, -0.4, -1.2])
    scales = np.array([0.0, 0.25, 0.5, 1.0])
    fans = [_fan(boundary, (0, height)) for height in heights]
    for index, fan in enumerate(fans):
        fan.apply_translation([10 * index, 0, 0])
    mesh = trimesh.util.concatenate(fans)

    smoothed = smooth_mesh(mesh, _SETTINGS)

    average = np.mean(np.asarray(boundary)[:, 1])
    contracted = heights + scales * _SETTINGS["lambda"] * (average - heights)
    expected = contracted + scales * _SETTINGS["mu"] * (average - contracted)
    centers = np.arange(len(boundary), len(mesh.vertices), len(boundary) + 1)
    np.testing.assert_allclose(smoothed.vertices[centers, 1], expected)
    _assert_safe_faces(mesh.vertices, smoothed.vertices, mesh.faces)


def test_smoothing_checks_float32_world_coordinates_with_source_origin():
    mesh = _fan([(0, 0), (4, 2), (0, 4), (0, 3), (0, 2), (0, 1)], (1.01, 2.1))
    origin = np.array([2**24, 0, 0], dtype=np.float64)
    unguarded = _one_unguarded_fan_iteration(mesh)
    _assert_safe_faces(mesh.vertices, unguarded, mesh.faces)
    rounded = (unguarded + origin).astype(np.float32)
    assert np.any(np.linalg.norm(_cross(rounded, mesh.faces), axis=1) == 0)

    smoothed = smooth_mesh(mesh, _SETTINGS, source_origin=origin)

    _assert_safe_faces(
        (mesh.vertices + origin).astype(np.float32),
        (smoothed.vertices + origin).astype(np.float32),
        mesh.faces,
    )


def _usd_points(points):
    midpoint = (points.min(axis=0) + points.max(axis=0)) / 2
    return (points - midpoint).astype(np.float32)


def test_smoothing_checks_float32_usd_coordinates_at_the_mesh_midpoint():
    fan = _fan([(0, 0), (2, 2), (0, 4), (0, 3), (0, 1)], (0.51, 2.1))
    far_face = [[2**25, 0, 0], [2**25, 4, 0], [2**25, 4, 2]]
    vertices = np.vstack((fan.vertices, far_face))
    faces = np.vstack((fan.faces, [len(vertices) - 3, len(vertices) - 2, len(vertices) - 1]))
    mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)

    unguarded = np.vstack((_one_unguarded_fan_iteration(fan), far_face))
    _assert_safe_faces(mesh.vertices, unguarded, mesh.faces)
    assert np.any(np.linalg.norm(_cross(_usd_points(unguarded), mesh.faces), axis=1) == 0)

    smoothed = smooth_mesh(mesh, _SETTINGS)

    _assert_safe_faces(_usd_points(mesh.vertices), _usd_points(smoothed.vertices), mesh.faces)


def test_usd_recentering_keeps_unrelated_safe_moves():
    far = 2**25 + 8
    vertices = np.array(
        [
            [0, 0, 0],
            [1.25, 0, 0],
            [0, 8, 0],
            [far, 0, 0],
            [far - 16, 0, 0],
            [far - 16, 8, 0],
            [100, 0, 0],
            [120, 0, 0],
            [100, 6, 0],
        ],
        dtype=float,
    )
    faces = np.arange(9).reshape(3, 3)
    candidate = vertices.copy()
    candidate[3, 0] += 1
    candidate[8, 1] += 1

    # Moving the farthest vertex rounds two stationary USD points together.
    np.testing.assert_array_equal(_usd_points(candidate)[0], _usd_points(candidate)[1])
    accepted = _limit_smoothing_step(candidate, vertices, vertices, faces, np.zeros(3), None)

    assert accepted[8, 1] == 7
    np.testing.assert_array_equal(accepted[:3], vertices[:3])
    _assert_safe_faces(_usd_points(vertices), _usd_points(accepted), faces)


def test_limiting_a_vertex_rescans_other_faces_that_share_it():
    vertices = np.array([[0, 0, 0], [1, 0, 0], [0.5, 1, 0], [0.5, 2, 0]], dtype=float)
    faces = np.array([[0, 1, 2], [0, 2, 3]])
    candidate = vertices.copy()
    candidate[2:, 1] = [-0.4, 0.1]
    assert np.all((_cross(candidate, faces)[:, 2] < 0) == [True, False])
    once = candidate.copy()
    once[faces[0]] = (once[faces[0]] + vertices[faces[0]]) / 2
    assert np.all((_cross(once, faces)[:, 2] < 0) == [False, True])

    accepted = _limit_smoothing_step(candidate, vertices, vertices, faces, np.zeros(3), None)

    _assert_safe_faces(vertices, accepted, faces)
    assert np.any(accepted != vertices)


@pytest.mark.parametrize(("previous_angle", "candidate_angle"), [(70, 140), (80, -80)])
def test_limiting_checks_orientation_against_input_and_previous(previous_angle, candidate_angle):
    def rotated_triangle(angle):
        radians = np.deg2rad(angle)
        return np.array([[0, 0, 0], [1, 0, 0], [0, np.cos(radians), np.sin(radians)]])

    source = rotated_triangle(0)
    previous = rotated_triangle(previous_angle)
    candidate = rotated_triangle(candidate_angle)
    faces = np.array([[0, 1, 2]])

    accepted = _limit_smoothing_step(candidate, previous, source, faces, np.zeros(3), None)

    _assert_safe_faces(source, accepted, faces)
    _assert_safe_faces(previous, accepted, faces)
    assert np.any(accepted != previous)


def _profile_mesh(profile):
    profile = np.asarray(profile, dtype=float)
    width = len(profile)
    vertices = [(x, y, z) for z in range(5) for x, y in profile]
    faces = []
    for row in range(4):
        for column in range(width - 1):
            a = row * width + column
            b, c, d = a + 1, a + width + 1, a + width
            faces.extend([(a, b, c), (a, c, d)])
    return trimesh.Trimesh(vertices=vertices, faces=faces, process=False)


@pytest.mark.parametrize(
    ("profile", "creases"),
    [
        ([(-1, 0), (0, 0), (0, 0.3), (1, 0.3)], [1, 2]),
        ([(-1, 0), (-0.025, 0), (0, 0.08), (0.025, 0), (1, 0)], [1, 2, 3]),
        ([(-1, 0), (-0.015, 0), (0, -0.035), (0.015, 0), (1, 0)], [1, 2, 3]),
        ([(-1, 0), (0, 0), (0, 1)], [1]),
    ],
    ids=["step", "narrow-ridge", "narrow-groove", "wall-base"],
)
def test_smoothing_holds_sharp_feature_edges(profile, creases):
    mesh = _profile_mesh(profile)
    feature = len(profile) * np.arange(1, 4)[:, None] + creases
    smoothed = smooth_mesh(mesh, {**_SETTINGS, "iterations": 3})

    np.testing.assert_array_equal(smoothed.vertices[feature], mesh.vertices[feature])
    np.testing.assert_array_equal(smoothed.faces, mesh.faces)


def test_smoothing_reduces_roughness_and_preserves_boundary_and_isolate():
    mesh = _profile_mesh([(x, 0) for x in range(5)])
    x, _, z = mesh.vertices.T
    interior = (x > 0) & (x < 4) & (z > 0) & (z < 4)
    mesh.vertices[interior, 1] = np.where((x[interior] + z[interior]) % 2 == 0, 0.06, -0.06)
    mesh.vertices = np.vstack((mesh.vertices, [10, 10, 10]))
    original = mesh.vertices.copy()
    moved = np.flatnonzero(interior)
    fixed = np.r_[np.flatnonzero(~interior), len(original) - 1]

    smoothed = smooth_mesh(mesh, {**_SETTINGS, "iterations": 5})

    before_rms = np.sqrt(np.mean(original[moved, 1] ** 2))
    after_rms = np.sqrt(np.mean(smoothed.vertices[moved, 1] ** 2))
    assert after_rms < 0.75 * before_rms
    assert np.linalg.norm(smoothed.vertices - original, axis=1).max() > 0
    np.testing.assert_array_equal(mesh.vertices, original)
    np.testing.assert_array_equal(smoothed.vertices[fixed], original[fixed])
    np.testing.assert_array_equal(smoothed.faces, mesh.faces)
    _assert_safe_faces(original, smoothed.vertices, mesh.faces)


def test_packed_neighbors_preserves_sorted_rows_and_boundary():
    from gs_tiled_depth._smoothing import packed_neighbors

    edges = np.array(
        [[0, 1], [0, 2], [0, 2], [1, 2], [1, 2], [2, 2], [2, 3], [2, 3]], dtype=np.uint64
    )
    fixed = np.zeros(5, dtype=bool)
    offsets, neighbors = packed_neighbors((edges[:, 0] << 32) | edges[:, 1], 5, fixed, True)
    np.testing.assert_array_equal(offsets, [0, 2, 4, 8, 9, 9])
    np.testing.assert_array_equal(neighbors, [1, 2, 0, 2, 0, 1, 2, 3, 2])
    np.testing.assert_array_equal(fixed, [True, True, True, False, False])


def test_packed_neighbors_checks_both_endpoints():
    from gs_tiled_depth._smoothing import packed_neighbors

    with pytest.raises(IndexError):
        packed_neighbors(np.array([5 << 32], dtype=np.uint64), 3, np.zeros(3, dtype=bool), True)


def test_taubin_mu_global_rollback_reverts_lambda_shrink(monkeypatch):
    from gs_tiled_depth import mesh_smoothing

    mesh = trimesh.creation.icosphere(subdivisions=1)
    original = np.asarray(mesh.vertices, dtype=np.float64).copy()
    calls = {"n": 0}
    orig_limit = mesh_smoothing._limit_smoothing_step

    def limit_reject_mu(candidate, previous, *args, **kwargs):
        calls["n"] += 1
        # Accept lambda (call 1), globally reject mu (call 2).
        if calls["n"] == 2:
            return previous
        return orig_limit(candidate, previous, *args, **kwargs)

    monkeypatch.setattr(mesh_smoothing, "_limit_smoothing_step", limit_reject_mu)
    result = mesh_smoothing.smooth_mesh(
        mesh.copy(),
        {
            "enabled": True,
            "backend": "cpu",
            "iterations": 3,
            "lambda": 0.5,
            "mu": -0.53,
            "preserve_boundary": True,
        },
    )
    assert calls["n"] == 2
    np.testing.assert_array_equal(result.vertices, original)


def test_smoothing_pins_boundary_vertices_on_degenerate_repeated_index_face():
    vertices = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=np.float64)
    faces = np.array([[0, 1, 1]], dtype=np.int32)
    mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)

    smoothed = smooth_mesh(mesh, {**_SETTINGS, "backend": "cpu"})

    np.testing.assert_array_equal(smoothed.faces, faces)
    np.testing.assert_array_equal(smoothed.vertices, vertices)

    # Mixed mesh: non-degenerate triangle + degenerate repeated-index face + self-edge face.
    mixed_vertices = np.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [2.0, 0.0, 0.0]],
        dtype=np.float64,
    )
    mixed_faces = np.array([[0, 1, 2], [0, 3, 3], [2, 2, 2]], dtype=np.int32)
    mixed = trimesh.Trimesh(vertices=mixed_vertices, faces=mixed_faces, process=False)
    mixed_smoothed = smooth_mesh(mixed, {**_SETTINGS, "backend": "cpu"})
    np.testing.assert_array_equal(mixed_smoothed.faces, mixed_faces)
    np.testing.assert_array_equal(mixed_smoothed.vertices, mixed_vertices)


def test_build_smoothing_graph_linear_sorts_high_degree_open_fan():
    from gs_tiled_depth._smoothing import build_smoothing_graph_linear

    degree = 10_000
    angles = np.linspace(0.0, np.pi, degree, endpoint=True)
    ring = np.column_stack((np.cos(angles), np.sin(angles), np.zeros(degree)))
    vertices = np.vstack(([0.0, 0.0, 0.0], ring))
    faces = np.column_stack(
        (
            np.zeros(degree - 1, dtype=np.int32),
            np.arange(1, degree, dtype=np.int32),
            np.arange(2, degree + 1, dtype=np.int32),
        )
    )
    fixed = np.zeros(len(vertices), dtype=bool)
    offsets, neighbors = build_smoothing_graph_linear(vertices, faces, len(vertices), fixed, True)

    np.testing.assert_array_equal(
        neighbors[offsets[0] : offsets[1]], np.arange(1, degree + 1, dtype=np.uint32)
    )
    assert fixed.all()


def test_smoothing_reuses_vertex_digest_across_fifteen_pairs(monkeypatch):
    from gs_tiled_depth import _smoothing, mesh_smoothing

    mesh = _profile_mesh([(x, 0) for x in range(5)])
    x, _, z = mesh.vertices.T
    interior = (x > 0) & (x < 4) & (z > 0) & (z < 4)
    mesh.vertices[interior, 1] = np.where((x[interior] + z[interior]) % 2 == 0, 0.06, -0.06)

    digest_calls = 0
    orig_digest = _smoothing._vertex_digest

    def counted_digest(vertices):
        nonlocal digest_calls
        digest_calls += 1
        return orig_digest(vertices)

    limit_calls = 0
    orig_limit = mesh_smoothing._limit_smoothing_step

    def counted_limit(*args, **kwargs):
        nonlocal limit_calls
        limit_calls += 1
        return orig_limit(*args, **kwargs)

    monkeypatch.setattr(_smoothing, "_vertex_digest", counted_digest)
    monkeypatch.setattr(mesh_smoothing, "_limit_smoothing_step", counted_limit)

    smooth_mesh(mesh, {**_SETTINGS, "backend": "cpu", "iterations": 15})

    assert limit_calls == 30
    assert digest_calls == 15
