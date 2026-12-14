from pathlib import Path

import numpy as np
import pytest
import trimesh

from gs_tiled_depth.cli import main
from gs_tiled_depth.meshops import clean_mesh


def test_cleaning_connects_all_faces_sharing_a_nonmanifold_edge():
    mesh = trimesh.Trimesh(
        vertices=[[0, 0, 0], [1, 0, 0], [0, 0.5, 0], [0, -0.5, 0], [0, 0, 0.5]],
        faces=[[0, 1, 2], [1, 0, 3], [0, 1, 4]],
        process=False,
    )

    # All three faces must contribute to reach the threshold exactly.
    cleaned = clean_mesh(mesh, {"min_triangle_area": 0.0, "min_component_area": 0.75})

    np.testing.assert_array_equal(cleaned.triangles, mesh.triangles)


def test_cleaning_keeps_vertex_only_contacts_separate():
    mesh = trimesh.Trimesh(
        vertices=[[0, 0, 0], [1, 0, 0], [0, 1, 0], [-1, 0, 0], [0, -0.5, 0]],
        faces=[[0, 1, 2], [0, 3, 4]],
        process=False,
    )

    cleaned = clean_mesh(mesh, {"min_triangle_area": 0.0, "min_component_area": 0.5})

    np.testing.assert_array_equal(cleaned.triangles, mesh.triangles[:1])


def test_cleaning_zero_threshold_preserves_thin_faces_and_removes_collinear_faces():
    mesh = trimesh.Trimesh(
        vertices=[[0, 0, 0], [1, 0, 0], [0, 1e-9, 0], [2, 0, 0]],
        faces=[[0, 1, 2], [0, 1, 3]],
        process=False,
    )

    cleaned = clean_mesh(mesh, {"min_triangle_area": 0.0, "min_component_area": 0.0})

    np.testing.assert_array_equal(cleaned.triangles, mesh.triangles[:1])


@pytest.mark.parametrize("threshold", ["min_triangle_area", "min_component_area"])
def test_cleaning_reports_when_threshold_removes_all_faces(threshold):
    mesh = trimesh.Trimesh(
        vertices=[[0, 0, 0], [1, 0, 0], [0, 1, 0]], faces=[[0, 1, 2]], process=False
    )
    settings = {"min_triangle_area": 0.0, "min_component_area": 0.0}
    settings[threshold] = 1.0

    with pytest.raises(ValueError, match="removed all faces"):
        clean_mesh(mesh, settings)


@pytest.mark.parametrize("extension", ["ply", "obj", "usdc"])
def test_clean_cli_preserves_existing_output_when_all_faces_are_removed(
    tmp_path, extension, capsys
):
    source = tmp_path / "small.ply"
    trimesh.creation.box(extents=[0.1] * 3).export(source)
    config = Path(__file__).parents[1] / "pipeline_config.indoor.sample.yaml"
    output = tmp_path / f"existing.{extension}"
    output.write_bytes(b"original")
    result = main(
        ["clean", str(source), "--config", str(config), "--output", str(output), "--overwrite"]
    )

    assert result == 2
    assert "removed all faces" in capsys.readouterr().err
    assert output.read_bytes() == b"original"
