import numpy as np
import pytest

from gs_tiled_depth.adaptive import AdaptiveGrid, _offsets, _pack
from gs_tiled_depth.config import ADAPTIVE_DEFAULTS
from gs_tiled_depth.tile_mesh import _boundary_edges


def test_observed_connected_plane_is_coarse_and_discontinuity_is_fine(tmp_path):
    grid = AdaptiveGrid(0.05, 0.20, {**ADAPTIVE_DEFAULTS, "enabled": True}, "cpu", tmp_path)
    grid.input_voxel = 0.05
    coords = np.array([(x, y, 0) for x in range(8) for y in range(8)])
    keys = _pack(coords)
    directions = np.eye(3)
    for coord, key in zip(coords, keys, strict=True):
        center = (coord + (0.5, 0.5, 0.1)) * grid.block_width
        normal = np.array((0.0, 0.0, 1.0))
        grid.planes[int(key)] = [(center, normal, direction, 0.0) for direction in directions]
    feature = int(_pack((2, 2, 0)))
    layered = int(_pack((1, 6, 0)))
    missing = int(_pack((0, 4, 0)))
    grid.features[feature] = list(directions[:2])
    grid.planes[layered].extend(
        (center + np.array((0, 0, 0.04)), normal, direction, error)
        for center, normal, direction, error in grid.planes[layered][:2]
    )
    grid.planes.pop(missing)
    selected = grid._assign_levels(keys)
    assert selected[feature] == 0
    assert selected[layered] == 0
    assert selected[int(_pack((2, 3, 0)))] == selected[missing] == 1
    assert selected[int(_pack((5, 5, 0)))] == 2


@pytest.mark.parametrize("adaptive", [False, True])
def test_cross_chunk_grid_has_no_interior_plane_boundary(tmp_path, adaptive):
    grid = AdaptiveGrid(0.05, 0.20, {**ADAPTIVE_DEFAULTS, "enabled": adaptive}, "cpu", tmp_path)
    values, weights, indices = [[], [], []], [[], [], []], {}
    for x in range(-3, 9):
        for y in range(-2, 3):
            for z in range(-1, 2):
                level = (0 if x >= 6 else 2 if x < 0 else 1) if adaptive else 1
                coord = np.array([x, y, z])
                key = int(_pack(coord))
                grid.resolution[key] = level
                indices[key] = level, len(values[level])
                size = grid._native_size(level) + 1
                positions = (coord + _offsets(size) / (size - 1)) * grid.block_width
                distance = positions[:, 2] - 0.067 - 0.18 * positions[:, 1]
                values[level].append((2 * distance).reshape((size,) * 3).astype(np.float32))
                weights[level].append(np.full_like(values[level][-1], 2.0))
    vertices, faces = grid._extract(
        [np.asarray(data) for data in values],
        [np.asarray(data) for data in weights],
        indices,
    )
    assert len(faces) > 100
    distance = vertices[:, 2] - 0.067 - 0.18 * vertices[:, 1]
    assert np.max(np.abs(distance)) < 1e-5
    edges = vertices[_boundary_edges(faces)]
    assert len(edges) > 0
    interior = np.all(
        (edges[:, :, 0] > -1.15)
        & (edges[:, :, 0] < 3.45)
        & (edges[:, :, 1] > -0.75)
        & (edges[:, :, 1] < 1.05),
        axis=1,
    )
    assert not np.any(interior)
