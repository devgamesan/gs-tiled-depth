import numpy as np
import pytest
import trimesh

from gs_tiled_depth.meshops import replace_floor

LEVEL = 1.25


def _floor(up_axis="Z", opening=False):
    axis = np.linspace(-3, 3, 121)
    x, y = np.meshgrid(axis, axis)
    height = LEVEL + 0.025 * np.sin(np.pi * x) * np.cos(np.pi * y)
    vertices = np.column_stack((x.ravel(), y.ravel(), height.ravel()))
    width = len(axis)
    cells = np.arange(x.size).reshape(x.shape)[:-1, :-1]
    if opening:
        cells = cells[~((np.abs(x[:-1, :-1] + 0.025) < 0.6) & (np.abs(y[:-1, :-1] + 0.025) < 0.6))]
    faces = cells.reshape(-1, 1, 1) + np.array([[0, 1, width], [1, width + 1, width]])
    if up_axis == "Y":
        vertices = vertices[:, [0, 2, 1]]
        faces = faces[..., ::-1]
    mesh = trimesh.Trimesh(vertices=vertices, faces=faces.reshape(-1, 3), process=False)
    mesh.remove_unreferenced_vertices()
    return mesh


def _heights(mesh, xy, up_axis="Z"):
    import open3d as o3d

    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(
        o3d.core.Tensor(mesh.vertices.astype(np.float32)),
        o3d.core.Tensor(mesh.faces.astype(np.uint32)),
    )
    rays = np.zeros((len(xy), 6), dtype=np.float32)
    rays[:, :2] = xy
    rays[:, 2] = LEVEL + 1
    rays[:, 5] = -1
    if up_axis == "Y":
        rays = rays[:, [0, 2, 1, 3, 5, 4]]
    return LEVEL + 1 - scene.cast_rays(o3d.core.Tensor(rays))["t_hit"].numpy()


@pytest.mark.parametrize("up_axis", ["Y", "Z"])
def test_replace_noisy_floor_keeps_height_and_coverage(up_axis):
    mesh = _floor(up_axis)
    xy = np.indices((40, 40)).reshape(2, -1).T * 0.1 - 1.975
    before = _heights(mesh, xy, up_axis)
    metrics = {}
    result = replace_floor(mesh, up_axis, 0.05, metrics=metrics)
    assert metrics["detected"]
    assert metrics["replaced_area"] == pytest.approx(36.0)
    assert metrics["planes"][0]["offset"] == pytest.approx(-LEVEL, abs=0.005)
    after = _heights(result, xy, up_axis)
    assert np.isfinite(after).all()
    assert np.percentile(abs(after - LEVEL), 95) < 0.25 * np.percentile(abs(before - LEVEL), 95)
    assert np.all(result.face_normals[:, "XYZ".index(up_axis)] > 0)
    assert np.all(result.area_faces > 1e-12)


def test_replace_floor_preserves_opening_and_obstacle():
    box = trimesh.creation.box(extents=(0.6, 0.6, 0.4))
    box.apply_translation((1.5, 0, LEVEL + 0.2))
    mesh = trimesh.util.concatenate((_floor(opening=True), box))
    result = replace_floor(mesh, "Z", 0.05)
    gap, obstacle, floor = _heights(result, [(0.02, 0.01), (1.52, 0.01), (-1.52, 0.01)])
    assert np.isneginf(gap)
    assert obstacle == pytest.approx(LEVEL + 0.4)
    assert floor == pytest.approx(LEVEL, abs=0.005)


def test_replace_floor_ignores_downward_ceiling():
    mesh = _floor()
    mesh.invert()
    original = mesh.copy()
    metrics = {}
    result = replace_floor(mesh, "Z", 0.05, metrics=metrics)
    assert not metrics["detected"]
    np.testing.assert_array_equal(result.vertices, original.vertices)
    np.testing.assert_array_equal(result.faces, original.faces)


def test_replace_floor_preserves_step_between_two_noisy_levels():
    lower = _floor()
    upper = _floor()
    upper.apply_translation((6, 0, 0.2))
    mesh = trimesh.util.concatenate((lower, upper))
    left = np.flatnonzero(lower.vertices[:, 0] == 3)
    right = np.flatnonzero(upper.vertices[:, 0] == 3) + len(lower.vertices)
    riser = np.vstack(
        (
            np.column_stack((left[:-1], right[:-1], left[1:])),
            np.column_stack((left[1:], right[:-1], right[1:])),
        )
    )
    mesh.faces = np.vstack((mesh.faces, riser))
    result = replace_floor(mesh, "Z", 0.05)
    xy = np.indices((40, 40)).reshape(2, -1).T * 0.1 - 1.975
    low = _heights(result, xy)
    high = _heights(result, xy + [6, 0])
    for heights, target in ((low, LEVEL), (high, LEVEL + 0.2)):
        assert np.isfinite(heights).all()
        assert np.percentile(abs(heights - target), 95) < 0.005
    np.testing.assert_allclose(
        _heights(result, [(2.99, 0.01), (3.01, 0.01)]), [LEVEL, LEVEL + 0.2], atol=0.005
    )


def test_replace_floor_preserves_ramp_grade():
    mesh = _floor()
    mesh.vertices[:, 2] += 0.06 * mesh.vertices[:, 0]
    result = replace_floor(mesh, "Z", 0.05)
    xy = np.indices((40, 40)).reshape(2, -1).T * 0.1 - 1.975
    heights = _heights(result, xy)
    assert np.isfinite(heights).all()
    assert np.percentile(abs(heights - (LEVEL + 0.06 * xy[:, 0])), 95) < 0.005


def test_pipeline_replaces_after_simplification_and_reports_world_plane(tmp_path):
    import json
    from pathlib import Path

    import yaml

    from gs_tiled_depth.config import load_config
    from gs_tiled_depth.meshops import apply_pipeline

    config = load_config(Path(__file__).parents[1] / "pipeline_config.indoor.sample.yaml")
    stages = config["pipelines"]["mesh_postprocess"]
    for name in ("cleaning", "hole_filling", "smoothing"):
        stages[name]["enabled"] = False
    stages["plane_flattening"]["floor"] = True
    stages["plane_flattening"]["stairs"] = False
    stages["plane_flattening"]["semantic"]["enabled"] = False
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config))
    metrics = {}
    order = []
    result = apply_pipeline(
        _floor("Y"),
        load_config(path),
        stage_changed=order.append,
        stage_metrics=metrics,
        source_origin=np.array([0.0, 10.0, 0.0]),
    )
    assert order == ["simplification", "plane_flattening"]
    report = json.loads(json.dumps(metrics))["plane_flattening"]["floor_replacement"]
    assert report["replaced_area"] > 30
    assert report["planes"][0]["offset"] == pytest.approx(-10 - LEVEL, abs=0.005)
    xy = np.indices((20, 20)).reshape(2, -1).T * 0.2 - 1.9
    heights = _heights(result, xy, "Y")
    assert np.isfinite(heights).all()
    assert np.ptp(heights) < 0.01
    stages["plane_flattening"]["floor"] = False
    order.clear()
    apply_pipeline(_floor("Y"), config, stage_changed=order.append)
    assert order == ["simplification"]


@pytest.mark.parametrize("mode", ["replace", "flatten"])
def test_floor_mode_is_not_a_supported_option(tmp_path, mode):
    from pathlib import Path

    import yaml

    from gs_tiled_depth.config import load_config

    config = load_config(Path(__file__).parents[1] / "pipeline_config.indoor.sample.yaml")
    config["pipelines"]["mesh_postprocess"]["plane_flattening"]["floor_mode"] = mode
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config))
    with pytest.raises(ValueError, match="floor_mode"):
        load_config(path)


def test_replace_connected_landings_and_ramp():
    mesh = _floor()
    x = mesh.vertices[:, 0]
    mesh.vertices[:, 2] = LEVEL + (mesh.vertices[:, 2] - LEVEL) * 0.24 + 0.10 * np.clip(x, -1, 1)
    result = replace_floor(mesh, "Z", 0.05)
    xy = np.indices((100, 100)).reshape(2, -1).T * 0.05 - 2.475
    heights = _heights(result, xy)
    target = LEVEL + 0.10 * np.clip(xy[:, 0], -1, 1)
    assert np.isfinite(heights).all()
    assert np.percentile(abs(heights - target), 95) < 0.005


def test_replace_small_gap_requires_evidence_and_clearance():
    mesh = _floor()
    mesh.vertices[:, :2] *= 0.5
    mesh.vertices[:, 2] = LEVEL
    centers = mesh.triangles_center
    mesh.update_faces(~np.all((centers[:, :2] > 0) & (centers[:, :2] < 0.025), axis=1))
    metrics = {}
    unsupported = replace_floor(mesh, "Z", 0.05, metrics)
    assert metrics["filled_area"] == 0
    assert np.isneginf(_heights(unsupported, [(0.01, 0.01)])[0])
    evidence = dict(positions=np.array([[0.0125, 0.0125, LEVEL]]), tolerance=0.1)
    closed = replace_floor(mesh, "Z", 0.05, metrics, evidence=evidence)
    assert metrics["filled_area"] == pytest.approx(0.025**2)
    assert _heights(closed, [(0.01, 0.01)])[0] == pytest.approx(LEVEL)
    lower = trimesh.creation.box(extents=(0.2, 0.2, 0.1))
    lower.apply_translation((0, 0, LEVEL - 0.3))
    result = replace_floor(trimesh.util.concatenate((mesh, lower)), "Z", 0.05, evidence=evidence)
    assert _heights(result, [(0.01, 0.01)])[0] == pytest.approx(LEVEL - 0.25)


def test_noisy_floor_does_not_swallow_low_obstacle():
    obstacle = trimesh.creation.box(extents=(0.9, 0.9, 0.03))
    for _ in range(4):
        obstacle = obstacle.subdivide()
    obstacle.apply_translation((0, 0, LEVEL + 0.015))
    result = replace_floor(trimesh.util.concatenate((_floor(), obstacle)), "Z", 0.05)
    assert _heights(result, [(0.01, 0.01)])[0] == pytest.approx(LEVEL + 0.03)


def test_ambiguous_noisy_ramp_does_not_create_terraces():
    mesh = _floor()
    mesh.vertices[:, 2] += 0.06 * np.clip(mesh.vertices[:, 0], -1, 1)
    xy = np.indices((100, 100)).reshape(2, -1).T * 0.05 - 2.475
    target = LEVEL + 0.06 * np.clip(xy[:, 0], -1, 1)
    before = _heights(mesh, xy)
    result = replace_floor(mesh, "Z", 0.05)
    after = _heights(result, xy)
    assert np.isfinite(after).all()
    assert np.max(abs(after - target)) <= np.max(abs(before - target)) + 1e-6
    assert np.percentile(abs(after - target), 95) < 0.6 * np.percentile(abs(before - target), 95)
    for axis in (0, 1):
        # A 6% grade plus the original ripple rises at most 7 mm per 5 cm.
        assert np.max(abs(np.diff(after.reshape(100, 100), axis=axis))) < 0.007


def test_replace_undulating_floor_reduces_ripple_and_preserves_grade():
    mesh = _floor()
    mesh.vertices[:, 2] += 0.07 * mesh.vertices[:, 0] ** 2 / 9
    xy = np.indices((100, 100)).reshape(2, -1).T * 0.05 - 2.475
    target = LEVEL + 0.07 * xy[:, 0] ** 2 / 9
    before = _heights(mesh, xy)
    metrics = {}
    result = replace_floor(mesh, "Z", 0.05, metrics)
    assert metrics["terrain"]["moved_vertices"] > 0
    assert not metrics["planes"]
    assert metrics["terrain"]["local_planes"] > 0
    assert len(result.faces) < len(mesh.faces)
    after = _heights(result, xy)
    assert np.isfinite(after).all()
    # Average across the width to isolate the long grade from the short ripple.
    residual = (after - target).reshape(100, 100)
    assert np.max(abs(residual.mean(axis=1))) < 0.015
    assert residual.std(axis=1).mean() < (before - target).reshape(100, 100).std(axis=1).mean()


def test_replace_floor_leaves_high_overlapping_roof_unchanged():
    roof = _floor()
    roof.apply_translation((0, 0, 6))
    mesh = trimesh.util.concatenate((_floor(), roof))
    result = replace_floor(mesh, "Z", 0.05)
    roof_vertices = result.vertices[result.vertices[:, 2] > LEVEL + 5]
    np.testing.assert_allclose(roof_vertices, roof.vertices, atol=1e-12, rtol=0)
    floor_vertices = result.vertices[result.vertices[:, 2] < LEVEL + 1]
    interior_floor = floor_vertices[
        (np.abs(floor_vertices[:, 0]) < 2) & (np.abs(floor_vertices[:, 1]) < 2)
    ]
    assert len(interior_floor)
    assert np.max(abs(interior_floor[:, 2] - LEVEL)) < 0.005


def test_replace_fragmented_floor_uses_shared_coplanar_support():
    mesh = _floor()
    # Leave 35 cm squares separated by 5 cm gaps, each below 64 voxel areas.
    centers = mesh.triangles_center[:, :2]
    cells = np.floor((centers + 3) / 0.05).astype(int)
    mesh.update_faces(np.all(cells % 8 != 7, axis=1))
    mesh.remove_unreferenced_vertices()
    mesh.vertices[:, 2] = LEVEL + 0.4 * (mesh.vertices[:, 2] - LEVEL)
    result = replace_floor(mesh, "Z", 0.05)
    xy = np.indices((15, 15)).reshape(2, -1).T * 0.4 - 2.825
    heights = _heights(result, xy)
    assert np.isfinite(heights).all()
    assert np.percentile(abs(heights - LEVEL), 95) < 0.003
    assert np.isneginf(_heights(result, xy + (0.2, 0))).all()


def test_boundary_blends_without_moving_shared_vertices():
    from gs_tiled_depth.surface_geometry import _transition

    mesh = _floor("Y")
    fixed = mesh.vertices[:, 0] == -3
    delta = np.full(len(mesh.vertices), 0.04)
    change, protected = _transition(mesh.vertices, mesh.faces, fixed, delta)
    np.testing.assert_array_equal(change[fixed], 0)
    near = (mesh.vertices[:, 0] > -3) & (mesh.vertices[:, 0] < -2.94)
    assert (change[near] > 0).all()
    assert (change[near] < 0.04).all()
    assert protected[near].all()
    interior = mesh.vertices[:, 0] > -2
    np.testing.assert_array_equal(change[interior], 0.04)
    assert not protected[interior].any()


def test_bad_triangle_does_not_cancel_floor_replacement():
    from gs_tiled_depth.floor_geometry import replace_patches

    mesh = _floor("Y")
    faces = np.vstack([mesh.faces, mesh.faces[0]])
    points, _, metrics = replace_patches(
        np.asarray(mesh.vertices),
        faces,
        np.ones(len(faces), bool),
        np.array([0.0, 1.0, 0.0]),
        -LEVEL,
        0.05,
    )
    assert metrics["excluded_faces"] >= 3
    np.testing.assert_array_equal(points[faces[0]], mesh.vertices[faces[0]])
    assert metrics["replaced_area"] > 35


def test_limit_steps_preserves_fixed_edges_and_reduces_artificial_jump():
    from gs_tiled_depth.surface_geometry import _limit_steps

    points = np.array([[0, 0, 0], [0.05, 0, 0], [0, 0, 0.05]])
    faces = np.array([[0, 2, 1]])
    limited = _limit_steps(points, faces, np.array([0.0, 0.04, 0.0]), 0.05)
    assert limited[0] == limited[2] == 0
    assert 0 <= limited[1] < 0.012


def test_step_limit_propagates_across_long_dense_strip():
    from gs_tiled_depth.surface_geometry import _limit_steps, _transition

    x, z = np.meshgrid(np.arange(30) * 0.01, [0.0, 0.01])
    points = np.column_stack((x.ravel(), np.zeros(x.size), z.ravel()))
    faces = (np.arange(29)[:, None, None] + [[0, 30, 1], [1, 30, 31]]).reshape(-1, 3)
    fixed = points[:, 0] == 0
    delta, _ = _transition(points, faces, fixed, np.full(len(points), 0.04))
    limited = _limit_steps(points, faces, delta, 0.05)
    assert np.max(np.abs(np.diff(limited.reshape(2, 30), axis=1))) <= 0.0023 + 1e-10
    np.testing.assert_array_equal(limited[fixed], 0.0)
    assert limited[-1] == pytest.approx(0.04)


def test_replace_floor_preserves_open_boundaries_without_t_junctions():
    from gs_tiled_depth.mesh_topology import _boundary_edges

    def _sheet(x_vals, y_vals, z_offset):
        x, y = np.meshgrid(x_vals, y_vals)
        z = LEVEL + z_offset + 0.015 * np.cos(np.pi * x) * np.cos(np.pi * y)
        vertices = np.column_stack((x.ravel(), y.ravel(), z.ravel()))
        width = len(x_vals)
        cells = np.arange(x.size).reshape(x.shape)[:-1, :-1]
        faces = cells.reshape(-1, 1, 1) + np.array([[0, 1, width], [1, width + 1, width]])
        return trimesh.Trimesh(vertices=vertices, faces=faces.reshape(-1, 3), process=False)

    # Stagger the two sheets along x=0 with opposite vertical offsets so each
    # sheet's seam vertex aligns horizontally with an opposite open seam edge.
    left = _sheet(np.linspace(-3.0, 0.0, 61), np.linspace(-3.0, 3.0, 121), 0.005)
    right = _sheet(np.linspace(0.0, 3.0, 61), np.linspace(-3.025, 2.975, 121), -0.005)
    mesh = trimesh.util.concatenate((left, right))
    original_vertices = mesh.vertices.copy()
    boundary_vertices = np.unique(_boundary_edges(mesh.faces))

    result = replace_floor(mesh, "Z", 0.05)

    # Note: planar remeshing compacts interior vertices, so compare open-boundary
    # vertex sets sorted by original (x, y) coordinates.
    assert np.all(result.face_normals[:, 2] > 0)
    assert np.all(result.area_faces > 1e-12)
    result_boundary = np.unique(_boundary_edges(result.faces))
    orig_bpts = original_vertices[boundary_vertices]
    res_bpts = result.vertices[result_boundary]
    assert len(res_bpts) == len(orig_bpts)
    orig_order = np.lexsort((orig_bpts[:, 1], orig_bpts[:, 0]))
    res_order = np.lexsort((res_bpts[:, 1], res_bpts[:, 0]))
    np.testing.assert_allclose(res_bpts[res_order], orig_bpts[orig_order], atol=1e-12, rtol=0)

    # Confirm no seam vertex approaches the interior of an opposite seam edge.
    def _min_point_to_segment_distance(points, seg_a, seg_b):
        ab = seg_b - seg_a
        l2 = np.sum(ab * ab, axis=1)
        rel = points[:, None, :] - seg_a[None, :, :]
        t = np.clip(np.sum(rel * ab[None, :, :], axis=2) / l2[None, :], 0.0, 1.0)
        proj = seg_a[None, :, :] + t[:, :, None] * ab[None, :, :]
        return float(np.linalg.norm(points[:, None, :] - proj, axis=2).min())

    seam_pts = res_bpts[np.isclose(res_bpts[:, 0], 0.0)]
    on_left_grid = np.isclose((seam_pts[:, 1] + 3.0) / 0.05, np.rint((seam_pts[:, 1] + 3.0) / 0.05))
    pts_l = seam_pts[on_left_grid]
    pts_r = seam_pts[~on_left_grid]
    pts_l = pts_l[np.argsort(pts_l[:, 1])]
    pts_r = pts_r[np.argsort(pts_r[:, 1])]
    assert len(pts_l) == 121 and len(pts_r) == 121
    assert _min_point_to_segment_distance(pts_l, pts_r[:-1], pts_r[1:]) > 0.005
    assert _min_point_to_segment_distance(pts_r, pts_l[:-1], pts_l[1:]) > 0.005

    # Interior floor regions must still flatten close to LEVEL.
    xy = np.indices((20, 20)).reshape(2, -1).T * 0.1 - 1.975
    heights_l = _heights(result, xy - [0.5, 0.0])
    heights_r = _heights(result, xy + [2.5, 0.0])
    assert np.isfinite(heights_l).all() and np.isfinite(heights_r).all()
    assert np.percentile(abs(heights_l - LEVEL), 95) < 0.008
    assert np.percentile(abs(heights_r - LEVEL), 95) < 0.008


def test_batched_face_geometry_matches_unbatched():
    from gs_tiled_depth.mesh_geometry import _face_centers_and_geometry, _face_geometry_arrays

    mesh = trimesh.creation.icosphere(subdivisions=2)
    verts = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    expected_areas, expected_normals = _face_geometry_arrays(verts, faces, batch_size=len(faces))
    batched_areas, batched_normals = _face_geometry_arrays(verts, faces, batch_size=17)
    centers, c_areas, c_normals = _face_centers_and_geometry(verts, faces, batch_size=17)

    np.testing.assert_allclose(batched_areas, expected_areas)
    np.testing.assert_allclose(batched_normals, expected_normals)
    np.testing.assert_allclose(c_areas, expected_areas)
    np.testing.assert_allclose(c_normals, expected_normals)
    np.testing.assert_allclose(centers, verts[faces].mean(axis=1))


def test_reproject_semantic_safe_reprojects_when_faces_replaced_with_same_count(monkeypatch):
    from gs_tiled_depth import mesh_plane_flattening, semantic_inference

    src_mesh = trimesh.creation.box(extents=(1.0, 1.0, 1.0))
    dst_mesh = trimesh.Trimesh(
        vertices=src_mesh.vertices.copy(),
        faces=src_mesh.faces.copy(),  # distinct array, same face count
        process=False,
    )
    sem = {
        "labels": np.ones(len(src_mesh.faces), dtype=np.int32),
        "confidences": np.ones(len(src_mesh.faces), dtype=np.float32),
        "views": np.ones(len(src_mesh.faces), dtype=np.int32),
        "voxel_field": {"centers": np.zeros((1, 3), dtype=np.float32)},
    }
    captured: dict = {}

    def fake_reproject(data, _dst, _voxel, *, device=None, transfer_backend="auto"):
        captured["device"] = device
        captured["transfer_backend"] = transfer_backend
        return {"labels": np.full(len(dst_mesh.faces), 2, dtype=np.int32)}

    monkeypatch.setattr(semantic_inference, "reproject_semantic_labels", fake_reproject)
    out = mesh_plane_flattening._reproject_semantic_safe(
        sem, src_mesh, dst_mesh, 0.05, device="cpu", transfer_backend="cpu"
    )
    assert out is not sem
    assert captured == {"device": "cpu", "transfer_backend": "cpu"}
    assert np.all(out["labels"] == 2)


def _horizontal_grid(center_h, side, cells_x, cells_y, *, up_axis="Y", downward=False):
    xs = np.linspace(-side / 2, side / 2, cells_x + 1)
    ys = np.linspace(-side / 2, side / 2, cells_y + 1)
    gx, gy = np.meshgrid(xs, ys, indexing="xy")
    gz = np.full_like(gx, center_h)
    verts = np.column_stack((gx.ravel(), gy.ravel(), gz.ravel()))
    nx = cells_x + 1
    cells = np.arange(gx.size).reshape(gx.shape)[:-1, :-1]
    faces = cells.reshape(-1, 1, 1) + np.array([[0, 1, nx], [1, nx + 1, nx]])
    faces = faces.reshape(-1, 3)
    if downward:
        faces = faces[:, ::-1]
    if up_axis == "Y":
        verts = verts[:, [0, 2, 1]]
        faces = faces[:, ::-1]
    return trimesh.Trimesh(vertices=verts, faces=faces, process=False)


@pytest.mark.parametrize("up_axis", ["Y", "Z"])
def test_ceiling_detection_includes_final_histogram_edge(up_axis):
    from gs_tiled_depth.mesh_plane_flattening import flatten_mesh_planes

    lower = _horizontal_grid(-0.5, 2.0, 10, 10, up_axis=up_axis, downward=False)
    upper = _horizontal_grid(0.5, 2.0, 10, 10, up_axis=up_axis, downward=True)
    mesh = trimesh.util.concatenate((lower, upper))
    assert len(lower.faces) == 200 and len(upper.faces) == 200

    metrics = {}
    flatten_mesh_planes(
        mesh,
        {"floor": False, "walls": False, "ceiling": True, "stairs": False},
        up_axis,
        0.125,
        metrics=metrics,
        log=lambda _: None,
    )
    assert metrics["planes"]["ceiling"] == 1

    # Negative control: upward-facing upper grid must not be accepted as a ceiling.
    upper_up = _horizontal_grid(0.5, 2.0, 10, 10, up_axis=up_axis, downward=False)
    neg_metrics = {}
    flatten_mesh_planes(
        trimesh.util.concatenate((lower, upper_up)),
        {"floor": False, "walls": False, "ceiling": True, "stairs": False},
        up_axis,
        0.125,
        metrics=neg_metrics,
        log=lambda _: None,
    )
    assert neg_metrics["planes"]["ceiling"] == 0


def test_ceiling_hypothesis_keeps_interior_bin_upper_bound_strict():
    from gs_tiled_depth.mesh_plane_flattening import _plane_hypotheses

    # Histogram spans [-0.5, 0.5] in 8 bins of width 0.125:
    # bins = [-0.5, -0.375, -0.25, -0.125, 0.0, 0.125, 0.25, 0.375, 0.5].
    # Keep 8 tiny-area anchors at +0.5 so q85 >= 0.0 and the first band includes
    # both -0.125 and 0.0. Peak at bin 2 has score 2+20+2=24 (strict max over 22.1
    # and 23.0) and support window [bins[1], bins[4]) = [-0.375, 0.0). The face at
    # interior edge 0.0 must be excluded (mean = -0.25, not -0.24).
    centers = np.array(
        [[0.0, -0.5, 0.0]] * 2
        + [[0.0, -0.375, 0.0]] * 2
        + [[0.0, -0.25, 0.0]] * 20
        + [[0.0, -0.125, 0.0]] * 2
        + [[0.0, 0.0, 0.0]] * 1
        + [[0.0, 0.5, 0.0]] * 8,
        dtype=np.float64,
    )
    normals = np.tile([0.0, -1.0, 0.0], (len(centers), 1))
    areas = np.array([0.05] * 2 + [1.0] * 25 + [0.01] * 8, dtype=np.float64)
    hyps = _plane_hypotheses(centers, normals, areas, np.array([0.0, 1.0, 0.0]), ["ceiling"], 0.125)
    heights = sorted(-offset for kind, _, offset in hyps if kind == "ceiling")
    assert any(np.isclose(h, -0.25, atol=1e-9) for h in heights)
    assert not any(np.isclose(h, -0.24, atol=1e-6) for h in heights)


@pytest.mark.parametrize("obstacle_side_voxels", [30, 20])
def test_floor_veto_keeps_isolated_floor_group_across_obstacle_sizes(obstacle_side_voxels):
    from gs_tiled_depth.mesh_plane_flattening import flatten_mesh_planes
    from gs_tiled_depth.semantic_inference import FLOOR_ID, OBSTACLE_ID

    voxel = 0.05
    floor_patch = _horizontal_grid(0.0, 10 * voxel, 10, 10, up_axis="Y", downward=False)
    floor_patch.apply_translation((-3.0, 0.0, 0.0))
    obs_patch = _horizontal_grid(
        0.0,
        obstacle_side_voxels * voxel,
        obstacle_side_voxels,
        obstacle_side_voxels,
        up_axis="Y",
        downward=False,
    )
    obs_patch.apply_translation((3.0, 0.0, 0.0))
    mesh = trimesh.util.concatenate((floor_patch, obs_patch))

    n_floor = len(floor_patch.faces)
    labels = np.full(len(mesh.faces), OBSTACLE_ID, dtype=np.int32)
    labels[:n_floor] = FLOOR_ID
    sem_data = {
        "labels": labels,
        "confidences": np.full(len(mesh.faces), 0.9, dtype=np.float32),
        "views": np.full(len(mesh.faces), 3, dtype=np.int32),
    }
    sem_settings = {"enabled": True, "floor_veto": True, "min_confidence": 0.5, "min_views": 2}
    metrics = {}
    flatten_mesh_planes(
        mesh,
        {"floor": True, "floor_mode": "planar", "walls": False, "ceiling": False, "stairs": False},
        "Y",
        voxel,
        metrics=metrics,
        semantic_data=sem_data,
        semantic_settings=sem_settings,
        log=lambda _: None,
    )
    fr = metrics["floor_replacement"]
    assert fr["vetoed_candidates"] == 1
    assert fr["replaced_area"] == pytest.approx((10 * voxel) ** 2, abs=1e-4)


def test_terrain_veto_votes_disconnected_components_separately(monkeypatch):
    from gs_tiled_depth import floor_detection
    from gs_tiled_depth.mesh_plane_flattening import flatten_mesh_planes
    from gs_tiled_depth.semantic_inference import FLOOR_ID, OBSTACLE_ID

    voxel = 0.05
    floor_comp = _horizontal_grid(0.0, 1.0, 10, 10, up_axis="Y", downward=False)
    floor_comp.apply_translation((-3.0, 0.0, 0.0))
    obs_comp = _horizontal_grid(0.0, 2.0, 20, 20, up_axis="Y", downward=False)
    obs_comp.apply_translation((3.0, 0.0, 0.0))
    mesh = trimesh.util.concatenate((floor_comp, obs_comp))
    n_floor = len(floor_comp.faces)

    def fake_detect(_verts, faces, _voxel, *, include_groups=False):
        mask = np.ones(len(faces), dtype=bool)
        groups = [np.arange(n_floor), np.arange(n_floor, len(faces))]
        yield (mask, None, None, groups) if include_groups else (mask, None, None)

    monkeypatch.setattr(floor_detection, "detect_floors", fake_detect)
    labels = np.full(len(mesh.faces), OBSTACLE_ID, dtype=np.int32)
    labels[:n_floor] = FLOOR_ID
    sem_data = {
        "labels": labels,
        "confidences": np.full(len(mesh.faces), 0.9, dtype=np.float32),
        "views": np.full(len(mesh.faces), 3, dtype=np.int32),
    }
    sem_settings = {"enabled": True, "floor_veto": True, "min_confidence": 0.5, "min_views": 2}
    metrics = {}
    flatten_mesh_planes(
        mesh,
        {"floor": True, "floor_mode": "planar", "walls": False, "ceiling": False, "stairs": False},
        "Y",
        voxel,
        metrics=metrics,
        semantic_data=sem_data,
        semantic_settings=sem_settings,
        log=lambda _: None,
    )
    fr = metrics["floor_replacement"]
    assert fr["vetoed_candidates"] == 1
    assert fr["terrain"]["candidate_faces"] == n_floor


def test_replace_patches_returns_original_selection_for_safe_and_excluded():
    from gs_tiled_depth.floor_geometry import replace_patches

    mesh = _floor("Y")
    # All-safe selection
    verts = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    mask_safe = np.ones(len(faces), dtype=bool)
    _, returned_safe, metrics_safe = replace_patches(
        verts, faces, mask_safe, np.array([0.0, 1.0, 0.0]), -LEVEL, 0.05
    )
    np.testing.assert_array_equal(returned_safe, faces)
    assert "excluded_faces" not in metrics_safe

    # Partially excluded selection
    faces_dup = np.vstack([faces, faces[0]])
    mask_dup = np.ones(len(faces_dup), dtype=bool)
    _, returned_dup, metrics_dup = replace_patches(
        verts, faces_dup, mask_dup, np.array([0.0, 1.0, 0.0]), -LEVEL, 0.05
    )
    np.testing.assert_array_equal(returned_dup, faces_dup)
    assert metrics_dup["excluded_faces"] >= 3
