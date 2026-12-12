"""Analytic fields and camera depths, without synthetic Gaussian input."""

import sys
from pathlib import Path

import numpy as np
import torch
import trimesh

sys.path.insert(0, str(Path(__file__).parents[1]))
from tools import adaptive_trial as trial


def test_mixed_grid_is_closed_across_faces_edges_and_corners():
    coords = np.indices((5, 5, 5)).reshape(3, -1).T - 2
    blocks = trial._pack(coords)
    np.testing.assert_array_equal(trial._unpack(blocks), coords)
    steps = np.where((coords >= 0).sum(axis=1) >= 2, 2, 1)
    samples = [p * 8 + trial._layout(s)[0] for p, s in zip(coords, steps, strict=True)]
    starts = np.r_[0, np.cumsum(list(map(len, samples)))]
    field = torch.tensor(
        np.linalg.norm(np.concatenate(samples), axis=1) - 10.2, dtype=torch.float32
    )
    vertices, faces = trial.contour(blocks, steps, field, starts, torch.isfinite(field))
    mesh = trimesh.Trimesh(vertices, faces, process=False)
    assert mesh.is_volume
    assert mesh.euler_number == 2
    assert np.max(np.abs(np.linalg.norm(vertices, axis=1) - 0.51)) < 0.02
    assert len(field) < 512 * len(blocks)


def test_floor_selection_is_order_independent_and_protects_features():
    c = trial.Classifier()
    points = np.indices((9, 9)).reshape(2, -1).T
    directions = np.eye(3)
    for x, y in points:
        key = int(trial._pack([x, y, 0]))
        center = np.array([x + 0.5, y + 0.5, 0.5]) * 0.4
        c.planes[key] = [(center, directions[2], d, 0.0) for d in directions]
    c.features[int(trial._pack([18, 18, 2]))] = list(directions)
    first, _ = c.select()
    assert trial._pack([4, 4, 0]) not in first
    assert trial._pack([0, 0, 0]) not in first
    assert trial._pack([2, 2, 0]) in first
    for records in c.planes.values():
        records.reverse()
    np.testing.assert_array_equal(first, c.select()[0])


def test_projective_fusion_uses_pixel_centers_and_ignores_empty_depth(tmp_path):
    k = np.array([[40.0, 0, 16], [0, 40.0, 16], [0, 0, 1.0]])
    depth = np.full((32, 32), 1.02)
    depth[:, 0] = 0
    xyz = np.indices((2, 2, 2)).reshape(3, -1).T + [-1, -1, 2]
    blocks = trial._pack(xyz)
    path = tmp_path / "depth.npz"
    np.savez(path, depth=depth, t=np.eye(4), k=k, keys=blocks)
    steps = np.where(xyz[:, 0] == 0, 1, 2)
    values, strong, starts, occupied = trial.fuse([path], blocks, steps, "cpu")
    assert 0 < occupied < len(values)
    v, f = trial.contour(blocks, steps, values, starts, strong)
    assert len(f) > 0
    np.testing.assert_allclose(v[:, 2], 1.02, atol=1e-6)
    points, _ = trial._world_points(np.array([15]), np.array([16]), np.array([1.0]), k, np.eye(4))
    np.testing.assert_allclose(points, [[0.0125, -0.0125, 1.0]])


def test_analytic_depth_preserves_opening_step_and_thin_bar(tmp_path):
    import open3d as o

    from gs_tiled_depth.stitched import _camera_matrices, _fibonacci_directions

    world = o.t.geometry.RaycastingScene()
    for size, origin in (
        ((4.8, 3.6, 0.34), (-2.4, -1.8, -0.34)),
        ((1.0, 0.95, 0.28), (0.36, -1.04, 0)),
        ((1.67, 0.22, 1.55), (-2.25, 1.15, 0)),
        ((1.67, 0.22, 1.55), (0.58, 1.15, 0)),
        ((1.16, 0.22, 0.37), (-0.58, 1.15, 1.18)),
        ((0.072, 0.16, 0.78), (-0.49, -0.51, 0)),
    ):
        part = o.geometry.TriangleMesh.create_box(*size).translate(origin)
        world.add_triangles(o.t.geometry.TriangleMesh.from_legacy(part))

    def scene_for(vertices, faces):
        scene = o.t.geometry.RaycastingScene()
        scene.add_triangles(
            o.core.Tensor(vertices.astype(np.float32)), o.core.Tensor(faces.astype(np.uint32))
        )
        return scene

    def cast(scene, rays):
        return scene.cast_rays(o.core.Tensor(rays.astype(np.float32)))["t_hit"].numpy()

    side = 320
    focal = 285.0
    intrinsic = np.array(((focal, 0, side / 2), (0, focal, side / 2), (0, 0, 1)))
    row, col = np.indices((side, side))
    camera_rays = np.stack(
        ((col + 0.5 - side / 2) / focal, (row + 0.5 - side / 2) / focal, np.ones_like(row)), axis=2
    )
    views = []
    for direction in _fibonacci_directions(30):
        camera, transform = _camera_matrices(
            np.array((0, 0, 0.35)) + 6.0 * direction, np.array((0, 0, 0.35))
        )
        rays = np.concatenate(
            (np.broadcast_to(camera[:3, 3], camera_rays.shape), camera_rays @ camera[:3, :3].T),
            axis=2,
        )
        depth = cast(world, rays)
        depth[~np.isfinite(depth)] = 0
        views.append((depth, transform))
    # Probe the opening, lintel, bar, empty space beside the bar and step.
    rays = np.array(
        [
            [0, -0.5, 0.62, 0, 1, 0],
            [0, -0.5, 1.33, 0, 1, 0],
            [-0.455, -1.3, 0.53, 0, 1, 0],
            [-0.354, -1.3, 0.53, 0, 1, 0],
            [0.70, -0.65, 0.80, 0, 0, -1],
        ]
    )
    references = cast(world, rays)

    paths = []
    for i, (depth, t) in enumerate(views):
        path = tmp_path / f"view_{i:03d}.npz"
        np.savez(
            path,
            depth=depth,
            intrinsic=intrinsic,
            world_to_camera=t,
            normalization_scale=1.0,
            core_lower=np.full(3, -10.0),
            core_upper=np.full(3, 10.0),
        )
        paths.append(path)
    trial.prepare(tmp_path, paths)
    with np.load(tmp_path / "selection.npz") as data:
        coarse = data["coarse"]
    assert len(coarse) > 0
    training = sorted((tmp_path / "replay").glob("*.npz"))
    touched = []
    for path in training:
        with np.load(path) as data:
            touched.append(data["keys"])
    blocks = np.unique(np.concatenate(touched))
    counts = []
    for step in (1, 2):
        steps = np.where(np.isin(blocks, coarse), step, 1)
        values, strong, starts, count = trial.fuse(training, blocks, steps, "cpu")
        counts.append(count)
        vertices, faces = trial.contour(blocks, steps, values, starts, strong)
        hits = cast(scene_for(vertices, faces), rays)
        np.testing.assert_allclose(hits, references, atol=0.025)
        assert trial.transition_open_length(vertices, trial._boundary_edges(faces), coarse) == 0
    assert counts[1] < counts[0]


def test_floor_correction_follows_a_ramp_and_preserves_a_step():
    from tools.trial_floor import flatten, floor_grid

    y, x = np.mgrid[0:101, 0:161]
    base = 0.003 * x + 0.2 * (x >= 80)
    z = base + 0.016 * np.sin(x) * np.cos(y)
    v = np.column_stack((x.ravel() * 0.05, y.ravel() * 0.05, z.ravel())).astype(np.float32)
    index = np.arange(x.size).reshape(x.shape)[:-1, :-1].ravel()
    faces = np.vstack((index[:, None] + [0, 1, 162], index[:, None] + [0, 162, 161]))
    before = v.copy()
    metrics = flatten(v, faces, floor_grid(v, faces))
    assert metrics["after_p95"] < 0.5 * metrics["before_p95"]
    assert metrics["probes"] > 1000
    np.testing.assert_array_equal(v[:, :2], before[:, :2])
    h = v[:, 2].reshape(x.shape)
    assert np.min(h[:, 80] - h[:, 79]) > 0.15
    for region in (np.s_[20:-20, 20:60], np.s_[20:-20, 100:140]):
        assert np.std((h - base)[region]) < 0.005


def test_detail_grid_matches_fixed_spacing_away_from_features():
    coords = np.indices((3, 3, 3)).reshape(3, -1).T - 1
    blocks = trial._pack(coords)
    meshes = []
    for size, step in ((8, 1), (16, 2)):
        steps = np.full(len(blocks), step)
        local = trial._layout(step, size)[0]
        xyz = (coords[:, None] * size + local).reshape(-1, 3) * (trial.WIDTH / size)
        field = torch.tensor(np.linalg.norm(xyz, axis=1) - 0.28, dtype=torch.float32)
        starts = np.arange(len(blocks) + 1) * len(local)
        v, f = trial.contour(blocks, steps, field, starts, torch.isfinite(field), size)
        meshes.append(trimesh.Trimesh(v, f, process=False))
    assert meshes[0].is_volume and meshes[1].is_volume
    np.testing.assert_allclose(meshes[0].vertices, meshes[1].vertices, atol=0.00005)
    np.testing.assert_array_equal(meshes[0].faces, meshes[1].faces)
