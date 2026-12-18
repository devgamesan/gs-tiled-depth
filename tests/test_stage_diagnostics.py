import sys
from pathlib import Path

import numpy as np
import pytest
import trimesh

from gs_tiled_depth.config import load_config
from gs_tiled_depth.meshops import apply_pipeline

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT))
from tools import capture_stages, compare_stages  # noqa: E402


def test_diagnostic_matrix():
    sample = load_config(ROOT / "pipeline_config.indoor.sample.yaml")
    sample["pipelines"]["reconstruction"]["tile_simplification"] = {
        "enabled": True,
        "target_face_ratio": 0.25,
        "preserve_border": True,
    }
    for case in capture_stages.CASES:
        config = capture_stages.settings(sample, case)
        pipeline = config["pipelines"]
        tile = pipeline["reconstruction"]["tile_simplification"]
        post = pipeline["mesh_postprocess"]
        assert tile["enabled"] == (case in {"tile", "both", "production"})
        assert post["simplification"]["enabled"] == (case in {"final", "both", "production"})
        for stage in ("cleaning", "hole_filling", "smoothing"):
            assert post[stage]["enabled"] == (case in {stage, "production"})
        assert any(post["plane_flattening"].values()) == (
            case in {"plane_flattening", "production"}
        )
        assert "merge" not in post["plane_flattening"]
    assert config == sample


def test_capture_completed_stages_only():
    sample = load_config(ROOT / "pipeline_config.indoor.sample.yaml")
    sample["pipelines"]["reconstruction"]["tile_simplification"] = {
        "enabled": False,
        "target_face_ratio": 0.25,
        "preserve_border": True,
    }
    config = capture_stages.settings(sample, "hole_filling")
    config["pipelines"]["mesh_postprocess"]["cleaning"]["enabled"] = True
    mesh = trimesh.creation.box()
    mesh.update_faces(np.arange(11))
    config["pipelines"]["mesh_postprocess"]["hole_filling"]["max_diameter"] = 2.0
    completed = []
    result = apply_pipeline(
        mesh, config, stage_completed=lambda name, m: completed.append((name, len(m.faces)))
    )
    assert completed == [("cleaning", 11), ("hole_filling", 12)]
    assert len(result.faces) == 12


def test_depth_coverage_and_empty_views():
    reference = np.array([1.0, 2.0, np.inf, np.inf])
    candidate = np.array([1.01, 2.3, 3.0, np.inf])
    metrics = compare_stages.view_metrics(reference, candidate, 0.05)
    assert metrics["coverage"] == 0.5
    assert metrics["iou"] == pytest.approx(2 / 3)
    empty = np.full(4, np.inf)
    assert compare_stages.view_metrics(empty, empty, 0.05) == dict(
        iou=None, coverage=None, depth_p95=None
    )


def test_open_seam_and_distance():
    mesh = trimesh.Trimesh(
        vertices=[[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 0, 0], [1, 1, 0], [0, 1, 0]],
        faces=[[0, 1, 2], [3, 4, 5]],
        process=False,
    )
    center = np.array([0.5, 0.5, 0])
    views = list(compare_stages.cameras(center, 1.0))
    stats, before = compare_stages.geometry(mesh, center, 1.0, views)
    assert stats["components"] == 2
    assert stats["feature_open_length"] == pytest.approx(4 + 2 * np.sqrt(2))
    mesh.merge_vertices()
    mesh.apply_translation([0, 0, 0.1])
    stats, after = compare_stages.geometry(mesh, center, 1.0, views)
    assert stats["components"] == 1
    assert stats["open_length"] == pytest.approx(4.0)
    metrics = compare_stages.compare(before, after, 0.05)
    for key in ("forward", "reverse"):
        assert metrics[key] == pytest.approx([0.1] * 3, abs=1e-5)


def test_stage_report_round_trip(tmp_path, monkeypatch):
    import json
    import shutil

    baseline = tmp_path / "baseline"
    baseline.mkdir()
    shutil.copyfile(ROOT / "pipeline_config.indoor.sample.yaml", baseline / "config.yaml")
    mesh = trimesh.creation.box()
    mesh.apply_translation([4, 2, -3])
    mesh.export(baseline / "stitched.ply")
    mesh.update_faces(np.arange(6))
    mesh.export(baseline / "reduced.ply")
    report = dict(
        input_sha256="test",
        scene_settings={},
        virtual_depth_method="expected",
        tsdf_settings={},
        reconstruction_settings={},
        stages={
            "empty": [{"file": None}],
            "stitched": [{"file": "stitched.ply"}],
            "simplification": [{"file": "reduced.ply"}],
        },
    )
    (baseline / "report.json").write_text(json.dumps(report))
    monkeypatch.setattr(compare_stages, "held_out", lambda *_: np.full((3, 256, 256), np.inf))
    compare_stages.analyze(tmp_path, np.array([4, 2, -3]), 1.0)
    metrics = json.loads((baseline / "metrics.json").read_text())
    assert metrics["empty"] == {"faces": 0}
    assert metrics["stitched"]["baseline"]["iou"] == 1
    assert metrics["simplification"]["retention"] == 0.5
    assert metrics["simplification"]["previous"]["forward"][1] > 0
    assert metrics["simplification"]["previous"]["reverse"][1] < 1e-5


def test_postprocess_change_audit():
    box = trimesh.creation.box()
    shifted = box.copy().apply_translation([3, 0, 0])
    before = trimesh.util.concatenate([box, shifted])
    removed = compare_stages.postprocess_changes("cleaning", before, box)["removed_components"]
    assert removed == [{"area": 6.0, "bounds": shifted.bounds.tolist()}]
    reflected = box.copy()
    reflected.vertices *= -1
    reflected.vertices[:, 0] *= -1
    stats = compare_stages.postprocess_changes("smoothing", box, reflected)
    assert stats["flips"] == 8
    assert stats["new_degenerate"] == 0


def test_source_seam_band():
    from tools.measure_seams import measure

    mesh = trimesh.Trimesh(
        vertices=[[0, 0, 0], [0, 1, 0], [1, 0, 0]], faces=[[0, 1, 2]], process=False
    )
    stats, previous = measure(mesh, 0, 0.05)
    assert stats["band_edges"] == 1
    assert stats["band_length"] == 1
    mesh.apply_translation([0.01, 0, 0])
    stats, _ = measure(mesh, 0, 0.05, previous)
    assert stats["vertex_distance_p95"] == pytest.approx(0.01)
