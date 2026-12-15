import numpy as np
import pytest
import trimesh

from gs_tiled_depth.meshops import simplify_mesh, smooth_mesh


def _step(riser_run=0):
    """Extrude two flat treads and their shared riser across the stair width."""
    profile = [(x, 0) for x in range(13)]
    profile += [(12 + riser_run * z / 6, z) for z in range(1, 7)]
    profile += [(12 + riser_run + x, 6) for x in range(1, 13)]
    width = 25
    vertices = [(x, y, z) for x, z in profile for y in range(width)]
    faces = []
    for row in range(len(profile) - 1):
        for y in range(width - 1):
            i = row * width + y
            j = i + width
            faces.extend(((i, j, j + 1), (i, j + 1, i + 1)))
    creases = np.arange(len(vertices)).reshape(-1, width)[[12, 18]].ravel()
    return trimesh.Trimesh(vertices, faces, process=False), creases


@pytest.mark.parametrize("preserve_border", [True, False])
@pytest.mark.parametrize("scratch", [True, False])
def test_simplify_keeps_step_edges_and_reduces_planes(tmp_path, preserve_border, scratch):
    mesh, creases = _step()
    expected = mesh.vertices[creases].copy()
    original_faces = len(mesh.faces)
    result = simplify_mesh(
        mesh,
        dict(target_face_ratio=0.1, preserve_border=preserve_border, preserve_features=True),
        scratch_dir=tmp_path if scratch else None,
    )
    assert len(result.faces) < original_faces / 2
    assert set(map(tuple, expected)) <= set(map(tuple, result.vertices))
    # A triangle spanning a tread and the riser would create a ramp.
    assert np.all(np.max(np.abs(result.face_normals), axis=1) > 0.999999)


def test_smoothing_protects_partially_resolved_step():
    # A blurred riser has a shallower crease than a right angle.
    mesh, creases = _step(riser_run=8)
    settings = {"iterations": 3, "lambda": 0.5, "mu": -0.53, "preserve_boundary": True}
    baseline = smooth_mesh(mesh, settings)
    protected = smooth_mesh(mesh, {**settings, "preserve_features": True})
    assert not np.allclose(baseline.vertices[creases], mesh.vertices[creases])
    np.testing.assert_array_equal(protected.vertices[creases], mesh.vertices[creases])


def test_simplify_rejects_unverifiable_feature_positions(monkeypatch):
    import fast_simplification

    mesh, creases = _step()
    displaced = mesh.vertices.copy()
    displaced[creases, 2] += 0.1

    def unverified(*args, **kwargs):
        return displaced.copy(), mesh.faces.copy(), np.empty((0, 2), dtype=np.int64)

    monkeypatch.setattr(fast_simplification, "simplify", unverified)
    result = simplify_mesh(
        mesh, dict(target_face_ratio=0.25, preserve_features=True, preserve_border=False)
    )
    np.testing.assert_array_equal(result.vertices, mesh.vertices)
