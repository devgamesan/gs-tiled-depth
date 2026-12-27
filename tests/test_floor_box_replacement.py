from pathlib import Path

import numpy as np
import pytest
import trimesh

from gs_tiled_depth.config import load_config
from gs_tiled_depth.floor_box_replacement import replace_floor_with_boxes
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
    result = replace_floor_with_boxes(mesh, "Y", VOXEL, metrics=metrics)

    assert metrics["accepted_regions"] >= 1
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
    valid_path.write_text(text.replace("floor: true", "floor: true\n      floor_mode: box"))
    assert (
        load_config(valid_path)["pipelines"]["mesh_postprocess"]["plane_flattening"]["floor_mode"]
        == "box"
    )

    bad_path = tmp_path / "bad.yaml"
    bad_path.write_text(text.replace("floor: true", "floor: true\n      floor_mode: sphere"))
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
    save_mesh_atomic(result, out_usd, cfg, overwrite=True)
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
