import numpy as np
import pytest
import trimesh

from gs_tiled_depth.meshops import flatten_mesh_planes


def _panel(offset):
    """A noisy panel with a central opening and a perpendicular flange sharing its left edge."""
    u, v = np.meshgrid(np.linspace(-1, 1, 41), np.linspace(-1, 1, 41))
    depth = 2.5 + 0.025 * np.cos(np.pi * u) * np.sin(np.pi * v)
    vertices = np.column_stack((u.ravel() + offset, v.ravel(), depth.ravel()))
    indices = np.arange(u.size).reshape(u.shape)
    cells = indices[:-1, :-1]
    opening = (abs(u[:-1, :-1] + 0.025) < 0.2) & (abs(v[:-1, :-1] + 0.025) < 0.2)
    faces = cells[~opening, None, None] + np.array([[0, 41, 1], [1, 41, 42]])
    anchors = indices[:, 0]
    outer = np.arange(len(anchors)) + len(vertices)
    vertices = np.vstack((vertices, vertices[anchors] - [0, 0, 0.3]))
    flange = np.vstack(
        (
            np.column_stack((anchors[1:], anchors[:-1], outer[:-1])),
            np.column_stack((anchors[1:], outer[:-1], outer[1:])),
        )
    )
    mesh = trimesh.Trimesh(
        vertices=vertices, faces=np.vstack((faces.reshape(-1, 3), flange)), process=False
    )
    mesh.remove_unreferenced_vertices()
    return mesh


@pytest.mark.parametrize("surface", ["walls", "ceiling"])
@pytest.mark.parametrize("up_axis", ["Y", "Z"])
def test_correct_all_coplanar_panels_preserving_openings_and_shared_edges(surface, up_axis):
    import open3d as o3d

    offsets = [-2.2, 0.0, 2.2]
    mesh = trimesh.util.concatenate([_panel(offset) for offset in offsets])
    # Cyclic permutations preserve the downward winding of the ceiling.
    order = [2, 0, 1] if surface == "walls" else [1, 2, 0] if up_axis == "Y" else [0, 1, 2]
    original = mesh.vertices.copy()
    mesh.vertices = original[:, order]
    result = flatten_mesh_planes(
        mesh,
        dict(floor=False, walls=surface == "walls", ceiling=surface == "ceiling"),
        up_axis,
        0.05,
    )
    points = result.vertices[:, np.argsort(order)]
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(
        o3d.core.Tensor(points.astype(np.float32)), o3d.core.Tensor(result.faces.astype(np.uint32))
    )
    for offset in offsets:
        anchor = np.isclose(original[:, 0], offset - 1)
        retained = np.isclose(points[:, 0], offset - 1)
        np.testing.assert_allclose(points[retained], original[anchor], atol=1e-10)
        uv = np.indices((24, 24)).reshape(2, -1).T * 0.05 - 0.575
        rays = np.zeros((len(uv), 6), np.float32)
        rays[:, :2] = uv + [offset, 0]
        rays[:, 5] = 1
        depth = scene.cast_rays(o3d.core.Tensor(rays))["t_hit"].numpy()
        opening = (abs(uv) < 0.2).all(axis=1)
        assert np.isinf(depth[opening]).all()
        assert np.isfinite(depth[~opening]).all()
        # The rim is an anchor. Measure flatness outside its transition band.
        interior = np.max(abs(uv), axis=1) > 0.3
        assert np.percentile(abs(depth[interior] - 2.5), 95) < 0.005
        rim = np.isclose(np.max(abs(original[:, :2] - [offset, 0]), axis=1), 0.2)
        np.testing.assert_allclose(points[rim], original[rim], atol=1e-10, rtol=0)


@pytest.mark.parametrize("surface", ["floor", "walls", "ceiling"])
def test_merge_switch_controls_all_planar_interiors(surface):
    panel = _panel(0)
    panel.update_faces(panel.triangles[:, :, 2].min(axis=1) > 2.4)
    panel.remove_unreferenced_vertices()
    panel.vertices[:, 2] = 2.5
    if surface == "walls":
        panel.vertices = panel.vertices[:, [2, 0, 1]]
    elif surface == "floor":
        panel.invert()
    settings = dict(floor=False, walls=False, ceiling=False)
    settings[surface] = True
    intact = flatten_mesh_planes(panel.copy(), dict(settings, merge=False), "Z", 0.05)
    merged = flatten_mesh_planes(panel.copy(), dict(settings, merge=True), "Z", 0.05)
    assert len(intact.faces) == len(panel.faces)
    assert len(merged.faces) < len(panel.faces)
    assert merged.area == pytest.approx(panel.area)
    assert merged.euler_number == panel.euler_number


def test_surface_stage_order_after_simplification():
    from pathlib import Path

    from gs_tiled_depth.config import load_config
    from gs_tiled_depth.meshops import apply_pipeline

    cfg = load_config(Path(__file__).parents[1] / "pipeline_config.indoor.sample.yaml")
    post = cfg["pipelines"]["mesh_postprocess"]
    for key in ("cleaning", "smoothing", "hole_filling"):
        post[key]["enabled"] = False
    post["plane_flattening"].update(floor=True, walls=True, ceiling=True)
    stages = []
    apply_pipeline(_panel(0), cfg, stage_changed=stages.append)
    assert stages == ["simplification", "plane_flattening"]


def test_local_float32_failure_pins_only_unsafe_triangle(monkeypatch):
    from gs_tiled_depth import meshops
    from gs_tiled_depth.surface_geometry import correct_surface

    points = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [1.0, 0.0, 1.0]])
    faces = np.array([[0, 1, 2], [2, 1, 3]])
    unsafe = meshops._unsafe_plane_faces
    calls = []

    def check(area, normals, candidate, triangles):
        calls.append(candidate.copy())
        failed = unsafe(area, normals, candidate, triangles)
        if len(calls) == 2:
            failed[0] = True
        return failed

    monkeypatch.setattr(meshops, "_unsafe_plane_faces", check)
    corrected, protected, failure = correct_surface(
        points,
        faces,
        np.zeros(4, bool),
        np.array([0.0, 1.0, 0.0]),
        np.full(4, 0.02),
        0.05,
        np.zeros(3),
        {},
    )
    assert failure is None
    assert len(calls) == 4
    np.testing.assert_array_equal(corrected[:3], points[:3])
    assert protected[:3].all()
    assert corrected[3, 1] == pytest.approx(0.02)
