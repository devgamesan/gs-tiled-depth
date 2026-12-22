import numpy as np
import pytest
import trimesh

from gs_tiled_depth.mesh_topology import _boundary_loops
from gs_tiled_depth.meshops import flatten_mesh_planes
from gs_tiled_depth.planar_remesh import rebuild_planes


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
    metrics = {}
    result = flatten_mesh_planes(
        mesh,
        dict(floor=False, walls=surface == "walls", ceiling=surface == "ceiling"),
        up_axis,
        0.05,
        metrics=metrics,
    )
    # Only Z-up wall detection also owns the perpendicular flange.
    shared = surface == "walls" and up_axis == "Z"
    assert bool(metrics["intersections"]["moved_vertices"]) == shared
    points = result.vertices[:, np.argsort(order)]
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(
        o3d.core.Tensor(points.astype(np.float32)), o3d.core.Tensor(result.faces.astype(np.uint32))
    )
    for offset in offsets:
        anchor = np.isclose(original[:, 0], offset - 1)
        retained = np.isclose(points[:, 0], offset - 1)
        before = original[anchor]
        after = points[retained]
        if shared:
            seam = before[:, 2] > 2.4
            displacement = np.linalg.norm(after[seam] - before[seam], axis=1)
            assert 0 < displacement.max() <= 0.5 * 0.05
            np.testing.assert_allclose(after[seam, 2], 2.5, atol=0.001)
            np.testing.assert_allclose(after[~seam], before[~seam], atol=1e-10)
        else:
            np.testing.assert_allclose(after, before, atol=1e-10)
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
def test_automatic_remesh_reduces_all_planar_interiors(surface):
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
    merged = flatten_mesh_planes(panel.copy(), settings, "Z", 0.05)
    assert len(merged.faces) < len(panel.faces)
    assert merged.area == pytest.approx(panel.area)
    assert merged.euler_number == panel.euler_number


def test_remesh_combines_coplanar_region_ids_across_an_opening():
    panel = _panel(0)
    panel.update_faces(panel.triangles[:, :, 2].min(axis=1) > 2.4)
    panel.remove_unreferenced_vertices()
    panel.vertices[:, 2] = 2.5
    left = panel.triangles_center[:, 0] < 0
    regions = [(np.flatnonzero(side), np.array([0.0, 0.0, 1.0]), -2.5) for side in (left, ~left)]
    faces, metrics = rebuild_planes(panel.vertices, panel.faces, regions, 0.05, np.zeros(3))
    assert metrics["rebuilt"] == 1
    # A square with a square opening takes eight triangles and no interior seam.
    assert len(faces) == 8
    loops = _boundary_loops(faces)
    assert len(loops) == 2
    for ring, radius in zip(
        sorted(loops, key=lambda r: panel.vertices[r, 0].max()), (0.2, 1.0), strict=True
    ):
        np.testing.assert_allclose(abs(panel.vertices[ring, :2]), radius)
    rebuilt = trimesh.Trimesh(panel.vertices, faces, process=False)
    assert rebuilt.area == pytest.approx(panel.area)
    assert np.all(rebuilt.face_normals[:, 2] < 0)


def test_remesh_preserves_collinear_seam_vertices_and_external_faces():
    # The middle point on the bottom edge also belongs to a vertical flange.
    vertices = np.array(
        [[0, 0, 0], [1, 0, 0], [2, 0, 0], [2, 2, 0], [0, 2, 0], [1, 1, 0], [1, 0, 1]], float
    )
    faces = np.array([[0, 1, 5], [1, 2, 5], [2, 3, 5], [3, 4, 5], [4, 0, 5], [1, 0, 6], [2, 1, 6]])
    regions = [(np.arange(5), np.array([0.0, 0.0, 1.0]), 0.0)]
    triangles, metrics = rebuild_planes(vertices, faces, regions, 0.05, np.zeros(3))
    assert metrics["removed_faces"] == 2
    assert 5 not in triangles
    np.testing.assert_array_equal(triangles[(triangles == 6).any(axis=1)], faces[-2:])
    edges = np.concatenate([triangles[:, [i, (i + 1) % 3]] for i in range(3)])
    for edge in ([0, 1], [1, 2], [1, 0], [2, 1]):
        assert np.count_nonzero((edges == edge).all(axis=1)) == 1


def test_surface_stage_order_after_simplification():
    from pathlib import Path

    from gs_tiled_depth.config import load_config
    from gs_tiled_depth.meshops import apply_pipeline

    cfg = load_config(Path(__file__).parents[1] / "pipeline_config.indoor.sample.yaml")
    post = cfg["pipelines"]["mesh_postprocess"]
    for key in ("cleaning", "smoothing", "hole_filling"):
        post[key]["enabled"] = False
    post["plane_flattening"].update(floor=True, walls=True, ceiling=True, stairs=False)
    post["plane_flattening"]["semantic"]["enabled"] = False
    stages = []
    apply_pipeline(_panel(0), cfg, stage_changed=stages.append)
    assert stages == ["simplification", "plane_flattening"]


def test_local_float32_failure_pins_only_unsafe_triangle(monkeypatch):
    from gs_tiled_depth import mesh_geometry
    from gs_tiled_depth.surface_geometry import correct_surface

    points = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [1.0, 0.0, 1.0]])
    faces = np.array([[0, 1, 2], [2, 1, 3]])
    unsafe = mesh_geometry._unsafe_plane_faces
    calls = []

    def check(area, normals, candidate, triangles):
        calls.append(candidate.copy())
        failed = unsafe(area, normals, candidate, triangles)
        if len(calls) == 2:
            failed[0] = True
        return failed

    monkeypatch.setattr(mesh_geometry, "_unsafe_plane_faces", check)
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


def test_zero_length_edge_does_not_produce_nan_in_transition():
    from gs_tiled_depth.surface_geometry import _limit_steps, _transition

    # Vertical wall strip with a coincident vertex pair forming a zero-length edge.
    y, z = np.meshgrid([0.0, 0.2], np.arange(8) * 0.2)
    points = np.column_stack((np.zeros(y.size), y.ravel(), z.ravel()))
    faces = (np.arange(7)[:, None, None] * 2 + [[0, 1, 2], [1, 3, 2]]).reshape(-1, 3)
    # Collapse vertex 1 onto vertex 0 to introduce a zero-length edge in the wall patch.
    points[1] = points[0]
    fixed = points[:, 2] == 0.0
    delta = np.full(len(points), 0.02)

    change, protected = _transition(points, faces, fixed, delta)
    assert np.isfinite(change).all()
    np.testing.assert_array_equal(change[fixed], 0.0)
    interior = points[:, 2] >= 1.2
    np.testing.assert_array_equal(change[interior], 0.02)
    assert not protected[interior].any()

    limited = _limit_steps(points, faces, change, 0.05)
    assert np.isfinite(limited).all()
