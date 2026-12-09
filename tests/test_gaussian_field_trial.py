import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parents[1]))

import numpy as np

from tools.gaussian_field_trial import evaluate_field


def test_gaussian_mixture_uses_opacity_and_anisotropic_scale():
    points = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=np.float32)
    centers = np.zeros((1, 3), dtype=np.float32)
    scales = np.array([[1.0, 1.0, 1.0]], dtype=np.float32)
    quaternions = np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32)

    values = evaluate_field(
        points, centers, scales, quaternions, np.array([0.5], dtype=np.float32), "mixture"
    )

    np.testing.assert_allclose(values, [0.5, 0.5 * np.exp(-0.5)], rtol=1e-6)


def test_effective_opacity_reaches_peak_and_is_view_independent_at_center():
    points = np.array([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]], dtype=np.float32)
    centers = np.zeros((1, 3), dtype=np.float32)
    scales = np.ones((1, 3), dtype=np.float32)
    quaternions = np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32)

    values = evaluate_field(
        points, centers, scales, quaternions, np.array([0.5], dtype=np.float32), "gof"
    )

    assert values[0] == np.float32(0.5)
    assert values[1] < np.float32(0.5)


def test_sparse_grid_extracts_a_surface_across_voxel_blocks():
    from types import SimpleNamespace

    from tools.gaussian_field_trial import extract_field_mesh

    columns = {f"scale_{axis}": np.array([np.log(0.3)], dtype=np.float32) for axis in range(3)}
    columns.update(
        {
            f"rot_{axis}": np.array([1.0 if axis == 0 else 0.0], dtype=np.float32)
            for axis in range(4)
        }
    )
    columns["opacity"] = np.array([4.0], dtype=np.float32)
    data = SimpleNamespace(positions=np.zeros((1, 3), dtype=np.float32), columns=columns)

    vertices, faces, candidate_count = extract_field_mesh(
        data, ([-1, -1, -1], [1, 1, 1]), "gof", 0.5, voxel_size=0.1
    )

    assert candidate_count == 1
    assert len(vertices) > 0
    assert len(faces) > 0
    assert np.isfinite(vertices).all()
    assert vertices.min(axis=0) == pytest.approx([-0.3, -0.3, -0.3], abs=0.1)
