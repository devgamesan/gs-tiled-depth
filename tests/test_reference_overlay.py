import json
import sys
from pathlib import Path

import numpy as np
import pytest
import trimesh
from pxr import Usd, UsdGeom

from gs_tiled_depth.config import load_config
from gs_tiled_depth.meshio import load_mesh, save_mesh

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT))
from tools.reference_overlay import annotations, overlay  # noqa: E402


def test_overlay_preserves_world_frame(tmp_path):
    source, target = tmp_path / "mesh.usdc", tmp_path / "overlay.usda"
    config = load_config(ROOT / "pipeline_config.indoor.sample.yaml")
    config["output"]["up_axis"] = "Y"
    mesh = trimesh.creation.box().apply_translation([13, 7, -9])
    save_mesh(mesh, source, config)
    data = {
        "bounds": mesh.bounds,
        "regions": [{"id": "base", "bounds": mesh.bounds, "label": "unknown"}],
        "paths": [{"id": "cross", "points": [[13, 7, -9], [13, 7, -8.5]]}],
    }
    overlay(data, source, target)
    np.testing.assert_allclose(load_mesh(target).bounds, mesh.bounds)
    stage = Usd.Stage.Open(str(target))
    box = UsdGeom.BasisCurves.Get(stage, "/Probes/Item_0")
    assert list(box.GetCurveVertexCountsAttr().Get()) == [2] * 12
    assert target.with_suffix(".png").exists()
    config["scene"]["up_axis"] = "Z"
    config["output"]["up_axis"] = "Z"
    save_mesh(mesh, tmp_path / "z.usdc", config)
    with pytest.raises(ValueError, match="Y-up"):
        overlay(data, tmp_path / "z.usdc", target)


@pytest.mark.parametrize(
    "bad",
    [
        {"id": "a", "label": "free", "bounds": [[1, 1, 1], [0, 0, 0]]},
        {"id": "a", "label": "maybe", "bounds": [[0, 0, 0], [1, 1, 1]]},
    ],
)
def test_bad_region(bad):
    with pytest.raises(ValueError):
        list(annotations({"regions": [bad], "paths": []}))


def test_bad_path():
    with pytest.raises(ValueError, match="finite"):
        list(
            annotations(
                {"regions": [], "paths": [{"id": "a", "points": [[1, 2, 3], [1, np.nan, 0]]}]}
            )
        )


@pytest.mark.parametrize("scene", ["tucson", "trogir", "muggia"])
def test_frozen_reference(scene):
    data = json.loads((ROOT / "tools" / "references" / f"{scene}.json").read_text())
    assert len(bytes.fromhex(data["input_sha256"])) == 32
    assert data["up_axis"] == "Y" and data["meters_per_unit"] == 1
    assert data["regions"] and data["paths"]
    assert all(r["evidence"] and r["uncertainty"] for r in data["regions"])
    assert all(p["expected"] for p in data["paths"])
    low, high = np.array(data["bounds"])
    lines = list(annotations(data))
    assert len(set(name for name, _, _ in lines)) == len(lines)
    for _, _, points in lines:
        assert (low <= points).all() and (points <= high).all()
