from pathlib import Path

import numpy as np
import pytest
import trimesh

from gs_tiled_depth.config import load_config
from gs_tiled_depth.floor_box_replacement import replace_floor_with_boxes
from gs_tiled_depth.mesh_topology import _FaceProtection
from gs_tiled_depth.meshio import load_mesh, save_mesh_atomic, usd_scene_settings
from gs_tiled_depth.meshops import edge_topology_counts, flatten_mesh_planes

LEVEL = 1.25
VOXEL = 0.02


def _make_grid_floor(
    size_x: float = 4.0,
    size_y: float = 4.0,
    step: float = 0.05,
    *,
    up_axis: str = "Y",
    height_fn=None,
    opening_box: tuple[float, float, float, float] | None = None,
    yaw_deg: float = 0.0,
) -> trimesh.Trimesh:
    nx = int(round(size_x / step)) + 1
    ny = int(round(size_y / step)) + 1
    xs = np.linspace(-size_x / 2, size_x / 2, nx)
    ys = np.linspace(-size_y / 2, size_y / 2, ny)
    gx, gy = np.meshgrid(xs, ys, indexing="xy")
    if height_fn is None:
        gz = LEVEL + 0.004 * np.sin(np.pi * gx) * np.cos(np.pi * gy)
    else:
        gz = height_fn(gx, gy)
    pts_x, pts_y = gx, gy
    if yaw_deg != 0.0:
        rad = np.deg2rad(yaw_deg)
        c, s = np.cos(rad), np.sin(rad)
        pts_x = gx * c - gy * s
        pts_y = gx * s + gy * c
    vertices = np.column_stack((pts_x.ravel(), pts_y.ravel(), gz.ravel()))
    cells = np.arange(gx.size).reshape(gx.shape)[:-1, :-1]
    if opening_box is not None:
        ox0, oy0, ox1, oy1 = opening_box
        cx = 0.5 * (gx[:-1, :-1] + gx[1:, 1:])
        cy = 0.5 * (gy[:-1, :-1] + gy[1:, 1:])
        keep = ~((cx > ox0) & (cx < ox1) & (cy > oy0) & (cy < oy1))
        cells = cells[keep]
    faces = cells.reshape(-1, 1, 1) + np.array([[0, 1, nx], [1, nx + 1, nx]])
    faces = faces.reshape(-1, 3)
    if up_axis == "Y":
        vertices = vertices[:, [0, 2, 1]]
        faces = faces[:, ::-1]
    mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
    mesh.remove_unreferenced_vertices()
    return mesh


def _ray_heights(mesh: trimesh.Trimesh, xy: np.ndarray, up_axis: str = "Y") -> np.ndarray:
    import open3d as o3d

    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(
        o3d.core.Tensor(np.asarray(mesh.vertices, dtype=np.float32)),
        o3d.core.Tensor(np.asarray(mesh.faces, dtype=np.uint32)),
    )
    rays = np.zeros((len(xy), 6), dtype=np.float32)
    rays[:, :2] = xy
    rays[:, 2] = LEVEL + 2.0
    rays[:, 5] = -1.0
    if up_axis == "Y":
        rays = rays[:, [0, 2, 1, 3, 5, 4]]
    t_hit = scene.cast_rays(o3d.core.Tensor(rays))["t_hit"].numpy()
    return LEVEL + 2.0 - t_hit


@pytest.mark.parametrize("up_axis", ["Y", "Z"])
def test_flat_floor_replaced_with_single_box(up_axis: str) -> None:
    mesh = _make_grid_floor(size_x=4.0, size_y=4.0, step=0.05, up_axis=up_axis)
    metrics: dict = {}
    result = replace_floor_with_boxes(mesh, up_axis, VOXEL, metrics=metrics)

    assert metrics["detected"]
    assert metrics["accepted_regions"] == 1
    assert metrics["box_count"] == 1
    assert metrics["added_faces"] == 12
    assert len(result.faces) < 0.05 * len(mesh.faces)

    xy = np.indices((20, 20)).reshape(2, -1).T * 0.15 - 1.425
    heights = _ray_heights(result, xy, up_axis)
    assert np.isfinite(heights).all()
    assert np.percentile(np.abs(heights - LEVEL), 95) < 0.005

    topo = edge_topology_counts(np.asarray(result.faces), len(result.vertices))
    assert topo["non_manifold_edges"] == 0
    assert np.all(result.area_faces > 1e-12)


def test_yawed_rectangular_floor_produces_single_obb_box() -> None:
    mesh = _make_grid_floor(size_x=4.0, size_y=2.5, step=0.05, up_axis="Y", yaw_deg=30.0)
    metrics: dict = {}
    result = replace_floor_with_boxes(mesh, "Y", VOXEL, metrics=metrics)

    assert metrics["accepted_regions"] == 1
    assert metrics["box_count"] == 1
    assert len(result.faces) < 0.1 * len(mesh.faces)


def test_floor_with_opening_does_not_bridge_opening() -> None:
    mesh = _make_grid_floor(
        size_x=4.0,
        size_y=4.0,
        step=0.05,
        up_axis="Y",
        opening_box=(-0.5, -0.5, 0.5, 0.5),
    )
    metrics: dict = {}
    result = replace_floor_with_boxes(mesh, "Y", VOXEL, metrics=metrics)

    assert metrics["accepted_regions"] == 1
    assert metrics["box_count"] >= 2
    gap, left_floor, right_floor = _ray_heights(
        result, np.array([[0.0, 0.0], [-1.2, 0.0], [1.2, 0.0]]), "Y"
    )
    assert np.isneginf(gap)
    assert left_floor == pytest.approx(LEVEL, abs=0.005)
    assert right_floor == pytest.approx(LEVEL, abs=0.005)


def test_floor_preserves_threshold_and_obstacle() -> None:
    floor = _make_grid_floor(
        size_x=4.0,
        size_y=4.0,
        step=0.05,
        up_axis="Y",
        height_fn=lambda x, y: LEVEL + 0.04 * (np.abs(x) < 0.1),
    )
    box = trimesh.creation.box(extents=(0.5, 0.4, 0.5))
    box.apply_translation((1.1, LEVEL + 0.2, 0.0))
    mesh = trimesh.util.concatenate([floor, box])

    metrics: dict = {}
    protection = _FaceProtection(len(mesh.faces), None)
    result = replace_floor_with_boxes(mesh, "Y", VOXEL, metrics=metrics, face_protection=protection)

    assert metrics["accepted_regions"] >= 1
    assert len(protection.mask) == len(result.faces)
    kept = len(result.faces) - metrics["added_faces"]
    assert protection.mask[kept:].all()
    assert not protection.mask[:kept].all()
    thresh, obs, left_floor = _ray_heights(
        result, np.array([[0.0, 0.0], [1.1, 0.0], [-1.1, 0.0]]), "Y"
    )
    assert thresh == pytest.approx(LEVEL + 0.04, abs=0.008)
    assert obs == pytest.approx(LEVEL + 0.4, abs=0.008)
    assert left_floor == pytest.approx(LEVEL, abs=0.005)


def test_ramp_is_rejected_and_preserved() -> None:
    mesh = _make_grid_floor(
        size_x=4.0,
        size_y=4.0,
        step=0.05,
        up_axis="Y",
        height_fn=lambda x, y: LEVEL + 0.06 * x,
    )
    original = mesh.copy()
    metrics: dict = {}
    result = replace_floor_with_boxes(mesh, "Y", VOXEL, metrics=metrics)

    assert metrics["accepted_regions"] == 0
    assert metrics["box_count"] == 0
    assert metrics["rejection_reasons"].get("slope_exceeds_flat_limit", 0) >= 1
    np.testing.assert_array_equal(result.vertices, original.vertices)
    np.testing.assert_array_equal(result.faces, original.faces)


def test_multi_elevation_levels_stay_separate() -> None:
    lower = _make_grid_floor(size_x=3.0, size_y=3.0, step=0.05, up_axis="Y")
    upper = _make_grid_floor(
        size_x=3.0,
        size_y=3.0,
        step=0.05,
        up_axis="Y",
        height_fn=lambda x, y: LEVEL + 0.35 + 0.003 * np.sin(np.pi * x),
    )
    upper.apply_translation((3.5, 0.0, 0.0))
    mesh = trimesh.util.concatenate([lower, upper])

    metrics: dict = {}
    result = replace_floor_with_boxes(mesh, "Y", VOXEL, metrics=metrics)

    assert metrics["accepted_regions"] == 2
    assert metrics["box_count"] == 2
    h_low, h_gap, h_high = _ray_heights(
        result, np.array([[0.0, 0.0], [1.75, 0.0], [3.5, 0.0]]), "Y"
    )
    assert h_low == pytest.approx(LEVEL, abs=0.005)
    assert np.isneginf(h_gap)
    assert h_high == pytest.approx(LEVEL + 0.35, abs=0.005)


def test_config_floor_mode_validation_and_default(tmp_path: Path) -> None:
    sample = Path(__file__).resolve().parents[1] / "pipeline_config.indoor.sample.yaml"
    cfg = load_config(sample)
    assert (
        cfg["pipelines"]["mesh_postprocess"]["plane_flattening"].get("floor_mode", "planar")
        == "planar"
    )

    text = sample.read_text(encoding="utf-8")
    valid_path = tmp_path / "box.yaml"
    valid_path.write_text(text.replace("floor_mode: planar", "floor_mode: box"))
    assert (
        load_config(valid_path)["pipelines"]["mesh_postprocess"]["plane_flattening"]["floor_mode"]
        == "box"
    )

    bad_path = tmp_path / "bad.yaml"
    bad_path.write_text(text.replace("floor_mode: planar", "floor_mode: sphere"))
    with pytest.raises(ValueError, match="floor_mode"):
        load_config(bad_path)


def test_flatten_mesh_planes_box_mode_and_usd_roundtrip(tmp_path: Path) -> None:
    sample = Path(__file__).resolve().parents[1] / "pipeline_config.indoor.sample.yaml"
    cfg = load_config(sample)
    cfg["scene"]["up_axis"] = "Y"
    cfg["scene"]["meters_per_unit"] = 1.0
    pf = cfg["pipelines"]["mesh_postprocess"]["plane_flattening"]
    pf["floor"] = True
    pf["floor_mode"] = "box"
    pf["walls"] = False
    pf["ceiling"] = False

    mesh = _make_grid_floor(size_x=4.0, size_y=4.0, step=0.05, up_axis="Y")
    metrics: dict = {}
    result = flatten_mesh_planes(mesh, pf, "Y", VOXEL, metrics=metrics, log=lambda _: None)

    assert "floor_box_replacement" in metrics
    assert metrics["floor_box_replacement"]["box_count"] == 1

    out_usd = tmp_path / "floor_box.usdc"
    save_mesh_atomic(result, out_usd, cfg, overwrite=True, up_axis="Y")
    assert usd_scene_settings(out_usd) == {"up_axis": "Y", "meters_per_unit": 1.0}
    reloaded = load_mesh(out_usd)
    assert len(reloaded.faces) == len(result.faces)
    assert len(reloaded.vertices) == len(result.vertices)
    np.testing.assert_allclose(reloaded.vertices, result.vertices, atol=1e-5)


def test_terrain_decomposition_extracts_flat_sublevels() -> None:
    """Two undulating flat levels joined by a step should yield separate flat boxes."""

    def height_fn(x: np.ndarray, y: np.ndarray) -> np.ndarray:
        step = np.where(x > 0.0, 0.25, 0.0)
        undulation = 0.025 * np.sin(0.8 * np.pi * x) * np.cos(0.8 * np.pi * y)
        return LEVEL + step + undulation

    mesh = _make_grid_floor(size_x=6.0, size_y=3.0, step=0.05, up_axis="Y", height_fn=height_fn)
    metrics: dict = {}
    result = replace_floor_with_boxes(mesh, "Y", VOXEL, metrics=metrics)

    assert metrics["detected"]
    assert metrics["accepted_regions"] >= 2
    assert metrics["box_count"] >= 2
    h_low, h_high = _ray_heights(result, np.array([[-1.5, 0.0], [1.5, 0.0]]), "Y")
    assert h_low == pytest.approx(LEVEL, abs=0.02)
    assert h_high == pytest.approx(LEVEL + 0.25, abs=0.02)
    assert h_high - h_low == pytest.approx(0.25, abs=0.02)


def test_stage1_floor_detection_reused_in_box_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    """Two-stage floor_mode='box' must call detect_floors() only once."""
    from gs_tiled_depth import floor_detection

    calls = 0
    orig_detect = floor_detection.detect_floors

    def _counting_detect(*args, **kwargs):
        nonlocal calls
        calls += 1
        return orig_detect(*args, **kwargs)

    monkeypatch.setattr(floor_detection, "detect_floors", _counting_detect)

    mesh = _make_grid_floor(size_x=4.0, size_y=4.0, step=0.05, up_axis="Y")
    pf = {
        "floor": True,
        "floor_mode": "box",
        "walls": False,
        "ceiling": False,
        "stairs": False,
        "semantic": {"enabled": False},
    }
    metrics: dict = {}
    result = flatten_mesh_planes(mesh, pf, "Y", VOXEL, metrics=metrics, log=lambda _: None)

    assert calls == 1
    fb = metrics["floor_box_replacement"]
    assert fb["reused_stage1_detection"] is True
    assert fb["slab_count"] == 1
    assert len(result.faces) < 0.05 * len(mesh.faces)


def test_opening_floor_merges_into_single_watertight_slab() -> None:
    """A 4-connected floor with an opening should emit one watertight slab with no internal seams."""
    mesh = _make_grid_floor(
        size_x=4.0,
        size_y=4.0,
        step=0.05,
        up_axis="Y",
        opening_box=(-0.5, -0.5, 0.5, 0.5),
    )
    metrics: dict = {}
    result = replace_floor_with_boxes(mesh, "Y", VOXEL, metrics=metrics)

    assert metrics["accepted_regions"] == 1
    assert metrics["box_count"] >= 2
    assert metrics["slab_count"] == 1
    # Single closed slab with one hole: 4 outer + 4 inner corners = 8 top + 8 bot = 16 verts,
    # 8 top tris + 8 bot tris + 16 side tris = 32 faces (vs >= 48 for 4 separate boxes).
    assert metrics["added_faces"] < 12 * metrics["box_count"]
    topo = edge_topology_counts(np.asarray(result.faces), len(result.vertices))
    assert topo["non_manifold_edges"] == 0
    assert topo["boundary_edges"] == 0
    gap, left_floor, right_floor = _ray_heights(
        result, np.array([[0.0, 0.0], [-1.2, 0.0], [1.2, 0.0]]), "Y"
    )
    assert np.isneginf(gap)
    assert left_floor == pytest.approx(LEVEL, abs=0.005)
    assert right_floor == pytest.approx(LEVEL, abs=0.005)


def test_narrow_strip_is_filtered_by_min_box_width() -> None:
    """An isolated narrow floor strip below min_box_width must not generate a strip box."""
    # Main 3m x 3m room plus a thin 4.0m x 0.16m strip (area 0.64 m^2 >= min_region_area 0.5,
    # width <= 3 cells = 0.24m < min_box_width 0.32m) separated by a gap.
    main = _make_grid_floor(size_x=3.0, size_y=3.0, step=0.04, up_axis="Y")
    strip = _make_grid_floor(size_x=4.0, size_y=0.16, step=0.04, up_axis="Y")
    strip.apply_translation((0.0, 0.0, 2.0))
    mesh = trimesh.util.concatenate([main, strip])

    metrics: dict = {}
    replace_floor_with_boxes(mesh, "Y", VOXEL, metrics=metrics)

    assert metrics["accepted_regions"] == 1
    assert metrics["slab_count"] == 1
    assert metrics["box_count"] == 1
    for b in metrics["boxes"]:
        assert min(b["width_u"], b["length_v"]) >= 16.0 * VOXEL - 1e-6


def test_perimeter_blending_smooths_floor_skirt_and_protects_wall_and_threshold() -> None:
    """Blending should pull unanchored close floor vertices toward the slab while protecting walls and 4 cm thresholds."""
    from gs_tiled_depth.floor_box_replacement import _blend_box_perimeters

    # Retained floor skirt along u in [0.96, 1.24] at offset +0.015 m (within 0.03 m cap);
    # its inner edge x=0.96 lies inside the slab footprint and must tuck 2 mm beneath LEVEL.
    skirt = _make_grid_floor(
        size_x=0.28,
        size_y=2.0,
        step=0.04,
        up_axis="Y",
        height_fn=lambda x, y: np.full_like(x, LEVEL + 0.015),
    )
    skirt.apply_translation((1.10, 0.0, 0.0))

    # Retained 4 cm threshold strip along u in [0, 0.24] at +0.04 m (exceeds 0.03 m cap).
    thresh = _make_grid_floor(
        size_x=0.24,
        size_y=2.0,
        step=0.04,
        up_axis="Y",
        height_fn=lambda x, y: np.full_like(x, LEVEL + 0.04),
    )
    thresh.apply_translation((-1.12, 0.0, 0.0))

    # Vertical wall adjacent to slab border (must stay anchored).
    wall = trimesh.creation.box(extents=(0.1, 1.0, 2.0))
    wall.apply_translation((0.0, LEVEL + 0.5, 1.08))

    combined = trimesh.util.concatenate([skirt, thresh, wall])
    verts = np.asarray(combined.vertices, dtype=np.float64)
    faces = np.asarray(combined.faces, dtype=np.int64)
    tris = verts[faces]
    cross = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    up_areas = cross[:, 1] * 0.5
    tot_areas = np.linalg.norm(cross, axis=1) * 0.5

    # Synthetic accepted slab mask covering [-1.0, 1.0] x [-1.0, 1.0] at cell_size=0.08.
    cell_size = 0.08
    rect_mask = np.ones((25, 25), dtype=bool)
    record = {
        "rect_mask": rect_mask,
        "cell_size": cell_size,
        "u_min": -1.0,
        "v_min": -1.0,
        "origin_xz": np.zeros(2, dtype=np.float64),
        "cos_a": 1.0,
        "sin_a": 0.0,
        "normal_vec": np.array([0.0, 1.0, 0.0], dtype=np.float64),
        "offset_val": -LEVEL,
        "world_x_min": -1.0,
        "world_x_max": 1.0,
        "world_z_min": -1.0,
        "world_z_max": 1.0,
    }

    blended, moved_count, _ = _blend_box_perimeters(
        verts,
        faces,
        up_areas,
        tot_areas,
        None,
        [record],
        blend_width=0.12,
        max_delta=0.03,
    )
    assert moved_count > 0
    protection = _FaceProtection(len(faces), None)
    protection.protect_moved_faces(faces, verts, blended)
    moved = np.any(blended != verts, axis=1)
    np.testing.assert_array_equal(protection.mask, moved[faces].any(axis=1))

    # Inner vertices of straddling skirt strictly inside slab (x = 0.96, |z| < 0.98)
    # must tuck 2 mm beneath LEVEL.
    skirt_tucked = (
        (verts[:, 0] > 0.95)
        & (verts[:, 0] < 0.97)
        & (np.abs(verts[:, 2]) < 0.98)
        & (np.abs(verts[:, 1] - (LEVEL + 0.015)) < 1e-6)
    )
    assert np.any(skirt_tucked)
    np.testing.assert_allclose(blended[skirt_tucked, 1], LEVEL - 0.002, atol=1e-6)

    # Border edge of skirt (x = 1.00) should move down significantly toward LEVEL.
    skirt_inner = (
        (verts[:, 0] > 0.99) & (verts[:, 0] < 1.02) & (np.abs(verts[:, 1] - (LEVEL + 0.015)) < 1e-6)
    )
    assert np.any(skirt_inner)
    assert np.mean(np.abs(blended[skirt_inner, 1] - LEVEL)) < 0.005

    # 4 cm threshold must remain completely unchanged.
    thresh_mask = verts[:, 0] < -0.99
    np.testing.assert_array_equal(blended[thresh_mask], verts[thresh_mask])

    # Wall vertices must remain completely unchanged.
    wall_mask = verts[:, 2] > 1.02
    np.testing.assert_array_equal(blended[wall_mask], verts[wall_mask])


def test_continuous_undulating_terrain_does_not_create_artificial_terraces() -> None:
    """Smoothly undulating terrain must not be sliced into stepped adjacent boxes."""
    mesh = _make_grid_floor(
        size_x=12.0,
        size_y=6.0,
        step=0.05,
        up_axis="Y",
        height_fn=lambda x, y: LEVEL + 0.14 * np.sin(1.2 * x),
    )
    metrics: dict = {}
    result = replace_floor_with_boxes(mesh, "Y", VOXEL, metrics=metrics)

    assert (
        metrics["rejection_reasons"].get("artificial_terrace", 0) >= 1
        or metrics["accepted_regions"] <= 1
    )
    topo = edge_topology_counts(np.asarray(result.faces), len(result.vertices))
    assert topo["non_manifold_edges"] == 0


def test_rasterize_and_trace_loops_helpers() -> None:
    from gs_tiled_depth.floor_box_replacement import (
        _loop_signed_area,
        _rasterize_triangles_uv,
        _trace_grid_loops,
    )

    tri_u = np.array([[0.05, 0.95, 0.05]], dtype=np.float64)
    tri_v = np.array([[0.05, 0.05, 0.95]], dtype=np.float64)
    bary = np.zeros((10, 10), dtype=bool)
    _rasterize_triangles_uv(tri_u, tri_v, 0.0, 0.0, 0.1, 10, 10, bary, mark_all_overlap=False)
    assert bary[0, 0] and bary[8, 0] and bary[0, 8]
    assert not bary[9, 9]

    overlap = np.zeros((10, 10), dtype=bool)
    _rasterize_triangles_uv(tri_u, tri_v, 0.0, 0.0, 0.1, 10, 10, overlap, mark_all_overlap=True)
    assert overlap[:10, :10].sum() == 100
    assert overlap[9, 9]

    # 5x5 square with a 1x1 hole in the center -> 1 CCW outer loop + 1 CW hole loop.
    mask = np.ones((5, 5), dtype=bool)
    mask[2, 2] = False
    loops = _trace_grid_loops(mask)
    areas = sorted(_loop_signed_area(lp) for lp in loops)
    assert len(loops) == 2
    assert areas == pytest.approx([-1.0, 25.0])


def test_blend_box_perimeters_in_place_matches_copy() -> None:
    from gs_tiled_depth.floor_box_replacement import _blend_box_perimeters

    skirt = _make_grid_floor(
        size_x=0.28,
        size_y=1.6,
        step=0.04,
        up_axis="Y",
        height_fn=lambda x, y: np.full_like(x, LEVEL + 0.015),
    )
    skirt.apply_translation((1.10, 0.0, 0.0))
    verts = np.asarray(skirt.vertices, dtype=np.float64)
    faces = np.asarray(skirt.faces, dtype=np.int64)
    tris = verts[faces]
    cross = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    up_areas = (cross[:, 1] * 0.5).astype(np.float32)
    tot_areas = (np.linalg.norm(cross, axis=1) * 0.5).astype(np.float32)
    record = {
        "rect_mask": np.ones((25, 25), dtype=bool),
        "cell_size": 0.08,
        "u_min": -1.0,
        "v_min": -1.0,
        "origin_xz": np.zeros(2, dtype=np.float64),
        "cos_a": 1.0,
        "sin_a": 0.0,
        "normal_vec": np.array([0.0, 1.0, 0.0], dtype=np.float64),
        "offset_val": -LEVEL,
        "world_x_min": -1.0,
        "world_x_max": 1.0,
        "world_z_min": -1.0,
        "world_z_max": 1.0,
    }
    copied, count_copy, rb_copy = _blend_box_perimeters(
        verts, faces, up_areas, tot_areas, None, [record], 0.12, 0.03, in_place=False
    )
    inplace_verts = verts.copy()
    moved_out: list[np.ndarray] = []
    inplace, count_ip, rb_ip = _blend_box_perimeters(
        inplace_verts,
        faces,
        up_areas,
        tot_areas,
        None,
        [record],
        0.12,
        0.03,
        in_place=True,
        moved_vertices_out=moved_out,
    )
    assert inplace is inplace_verts
    assert count_ip == count_copy > 0
    assert rb_ip == rb_copy
    np.testing.assert_array_equal(inplace, copied)
    expected_moved = np.flatnonzero(np.any(copied != verts, axis=1))
    np.testing.assert_array_equal(np.sort(np.concatenate(moved_out)), expected_moved)


@pytest.mark.parametrize("obstacle_side_voxels", [60, 40])
@pytest.mark.parametrize("reuse_stage1", [True, False])
def test_floor_box_veto_keeps_isolated_floor_group(
    obstacle_side_voxels: int, reuse_stage1: bool
) -> None:
    from gs_tiled_depth.floor_box_replacement import replace_floor_with_boxes
    from gs_tiled_depth.semantic_inference import FLOOR_ID, OBSTACLE_ID

    # 20x20 voxel floor (1.0 m^2, width 20 voxels >= default min_box_width_voxels=16)
    # paired with 60x60 (10% floor share) and 40x40 (20% floor share) obstacle patches.
    voxel = 0.05
    floor_patch = _make_grid_floor(size_x=20 * voxel, size_y=20 * voxel, step=voxel, up_axis="Y")
    floor_patch.apply_translation((-4.0, 0.0, 0.0))
    obs_patch = _make_grid_floor(
        size_x=obstacle_side_voxels * voxel,
        size_y=obstacle_side_voxels * voxel,
        step=voxel,
        up_axis="Y",
    )
    obs_patch.apply_translation((4.0, 0.0, 0.0))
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
    if reuse_stage1:
        metrics: dict = {}
        flatten_mesh_planes(
            mesh,
            {
                "floor": True,
                "floor_mode": "box",
                "walls": False,
                "ceiling": False,
                "stairs": False,
            },
            "Y",
            voxel,
            semantic_data=sem_data,
            semantic_settings=sem_settings,
            metrics=metrics,
            log=lambda _: None,
        )
        assert metrics["floor_replacement"]["vetoed_candidates"] == 1
        assert metrics["floor_box_replacement"]["reused_stage1_detection"] is True
        assert metrics["floor_box_replacement"]["slab_count"] == 1
    else:
        fb_metrics: dict = {}
        replace_floor_with_boxes(
            mesh,
            "Y",
            voxel,
            semantic_data=sem_data,
            semantic_settings=sem_settings,
            metrics=fb_metrics,
            log=lambda _: None,
        )
        assert fb_metrics["vetoed_candidates"] == 1
        assert fb_metrics["slab_count"] == 1
