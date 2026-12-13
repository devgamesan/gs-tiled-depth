import numpy as np
import pytest
import trimesh

from gs_tiled_depth.meshops import clean_mesh


@pytest.mark.parametrize("offset", [0.0, 1_000_000.0])
def test_cleaning_keeps_supported_feature_and_removes_noise(offset):
    feature = np.array([[0, 0, 0], [0.25, 0, 0], [0, 0.15, 0]]) + offset
    noise = feature + [2, 0, 0]
    speck = (feature - offset) * 0.1 + offset + [4, 0, 0]
    mesh = trimesh.Trimesh(
        vertices=np.vstack((feature, noise, speck)),
        faces=np.arange(9).reshape(-1, 3),
        process=False,
    )
    settings = {"min_triangle_area": 0, "min_component_area": 0.5}
    evidence = {
        "positions": np.vstack((feature.mean(axis=0), speck.mean(axis=0))),
        "voxel_size": 0.05,
    }

    assert len(clean_mesh(mesh, settings).faces) == 0
    cleaned = clean_mesh(mesh, settings, evidence=evidence)
    assert len(cleaned.faces) == 1
    np.testing.assert_array_equal(cleaned.triangles[0], feature)
