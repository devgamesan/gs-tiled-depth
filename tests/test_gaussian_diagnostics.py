from types import SimpleNamespace

import numpy as np

from gs_tiled_depth import stitched as s


def test_trogir_support_crosses_vertical_halo():
    # Measured center, scale and support for vertex 116635 of the Trogir crop.
    xyz = np.array([[8.408457756, -1.065299749, -29.742486954]], dtype=np.float32)
    center = np.array([1.0408973693847656, 18.697575569152832, 20.627551555633545])
    scale = 0.01684575369010134
    extents = np.array([[0.000697543203036, 0.002238099555541, 0.001100047318605]])
    origin = np.array([-60, -60, -center[2]]) * scale
    sizes = np.array([10, 10, 5]) * scale
    data = SimpleNamespace(count=1, positions_at=xyz.__getitem__)
    points = s._selection_positions(data, None, s._UP_Y_TO_Z, center, scale, 3)
    # A float32 endpoint falls below the halo despite the source support crossing it.
    assert xyz[0, 1] + extents[0, 2] / scale > -1
    assert (points.astype("f") + extents.astype("f"))[0, 2] < origin[2] - scale
    _, candidates = s._tile_gaussian_buckets_3d(
        points, origin, sizes, np.full(3, scale), support_half_extents=extents
    )
    np.testing.assert_array_equal(candidates[(6, 7, 0)], [0])


def test_opacity_infinities_are_valid_and_nan_is_distinct():
    alpha = s._sigmoid(np.array([-np.inf, np.inf, np.nan]))
    assert alpha[0] < 1 / 255
    assert alpha[1] == 1
    assert np.isnan(alpha[2])
