import sys
from pathlib import Path

import numpy as np
import trimesh

sys.path.insert(0, str(Path(__file__).parents[1]))
from tools.measure_surfaces import STEP, contrast, panel, sample, support  # noqa: E402


def test_observed_cells_and_bounded_rays():
    # A single pixel observes one of four cells. Its neighbor is not a hole.
    views = dict(depth=[np.ones((1, 1))], view=[np.eye(4)], intrinsics=np.eye(3))
    lo = np.array([0.49, 0.4, 0.99])
    hi = lo + [2.1 * STEP, 0.2, 2.1 * STEP]
    x, z, mask = support(views, lo, hi)
    assert mask.tolist() == [[True, False], [False, False]]
    mesh = trimesh.creation.box(extents=[STEP, 0.1, STEP]).apply_translation(
        [x[0, 0], 0.45, z[0, 0]]
    )
    y, _ = sample(mesh, x, z, 0.41, 0.6)
    assert np.isfinite(y).tolist() == mask.tolist()
    mesh.apply_translation([STEP, 0, 0])
    y, _ = sample(mesh, x, z, 0.41, 0.6)
    assert (mask & ~np.isfinite(y)).sum() == 1
    assert np.isnan(sample(mesh, x, z, 0.51, 0.6)[0]).all()


def test_control_band():
    def compare(values):
        runs = {i: {"baseline/m": {"v": i}, "production/m": {"v": v}} for i, v in enumerate(values)}
        return contrast(runs, "m", "v", 1)

    assert compare([2, 3, 4])["verdict"] == "within band"
    assert compare([3, 4, 5])["verdict"] == "higher"
    assert compare([3, 4, 3])["verdict"] == "mixed"
    assert compare([None, 4, 3]) is None


def test_empty_common_panel(tmp_path):
    x, z = np.meshgrid([0, STEP], [0, STEP])
    mask = np.zeros_like(x, bool)
    fields = {"empty": (np.full_like(x, np.nan), None)}
    target = tmp_path / "panel.png"
    panel(target, x, z, ~mask, mask, fields, [0, 0, 0], [1, 1, 1], None)
    assert target.is_file()
