from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest
import torch
import trimesh
import yaml

from gs_tiled_depth.cli import main
from gs_tiled_depth.config import load_config
from gs_tiled_depth.meshio import load_mesh, save_mesh, save_mesh_atomic, usd_scene_settings
from gs_tiled_depth.meshops import (
    _boundary_edges,
    _boundary_loops,
    _edge_records,
    _face_adjacency_pairs,
    _singleton_edges,
    _sorted_edge_keys,
    _sorted_edge_keys_and_indices,
    _unique_edge_mask,
    _unique_face_keep_mask,
    clean_mesh,
    fill_holes,
    simplify_mesh,
    smooth_mesh,
)
from gs_tiled_depth.plyio import read_gaussian_ply
from gs_tiled_depth.reconstruct import (
    _assemble_chunk_meshes,
    _checkpoint_run_directory,
    _depth_within_chunk,
    _load_tile,
    _save_tile,
    reconstruct,
)

PROJECT_ROOT = Path(__file__).parents[1]


def sample_config():
    return load_config(PROJECT_ROOT / "pipeline_config.sample.outdoor.ja.yaml")


def write_gaussian_ply(path: Path, *, binary: bool = True):
    header = (
        "ply\n"
        + ("format binary_little_endian 1.0\n" if binary else "format ascii 1.0\n")
        + "element vertex 4\n"
        + "property float x\nproperty float y\nproperty float z\n"
        + "property float opacity\nproperty float scale_0\nproperty float scale_1\nproperty float scale_2\n"
        + "property float rot_0\nproperty float rot_1\nproperty float rot_2\nproperty float rot_3\n"
        + "end_header\n"
    )
    values = np.asarray(
        [
            [1, 2, 3, 0, -2, -2, -2, 1, 0, 0, 0],
            [2, 3, 4, 1, -2, -2, -2, 1, 0, 0, 0],
            [3, 4, 5, 2, -2, -2, -2, 1, 0, 0, 0],
            [4, 5, 6, 3, -2, -2, -2, 1, 0, 0, 0],
        ],
        dtype=np.float32,
    )
    with path.open("wb") as stream:
        stream.write(header.encode("ascii"))
        if binary:
            stream.write(values.astype("<f4").tobytes())
        else:
            stream.write("\n".join(" ".join(map(str, row)) for row in values).encode("ascii"))
    return values


def test_sample_config_and_range_validation(tmp_path):
    config = sample_config()
    assert config["scene"]["up_axis"] == "Y"
    invalid = tmp_path / "invalid.yaml"
    text = (PROJECT_ROOT / "pipeline_config.sample.outdoor.ja.yaml").read_text(encoding="utf-8")
    invalid.write_text(text.replace("priority: opacity", "priority: random"), encoding="utf-8")
    with pytest.raises(ValueError, match="opacity_scale_volume"):
        load_config(invalid)


def test_english_sample_config_matches_japanese_values():
    japanese = load_config(PROJECT_ROOT / "pipeline_config.sample.outdoor.ja.yaml")
    english = load_config(PROJECT_ROOT / "pipeline_config.sample.outdoor.en.yaml")
    assert english == japanese


def test_checkpoint_runs_are_isolated_and_preserve_other_workdir_files(tmp_path):
    work_dir = tmp_path / "work"
    work_dir.mkdir()
    sentinel = work_dir / "input.ply"
    sentinel.write_bytes(b"keep me")
    first = _checkpoint_run_directory(work_dir, {"input": "a", "config": "1"})
    second = _checkpoint_run_directory(work_dir, {"input": "b", "config": "2"})
    first.mkdir(parents=True)
    (first / "run.json").write_text('{"input":"a"}', encoding="utf-8")
    second.mkdir(parents=True)
    assert first != second
    assert sentinel.read_bytes() == b"keep me"
    assert (first / "run.json").is_file()


def test_depth_checkpoint_roundtrip_and_checksum_rejection(tmp_path):
    checkpoint = tmp_path / "tile"
    frames = {
        "depths": np.ones((1, 3, 4), dtype=np.float32),
        "world_to_camera": np.eye(4, dtype=np.float64)[None, ...],
        "fars": np.asarray([10], dtype=np.float32),
    }
    _save_tile(checkpoint, "expected", frames)
    restored = _load_tile(checkpoint, "expected")
    assert restored is not None
    np.testing.assert_array_equal(restored["depths"], frames["depths"])
    assert _load_tile(checkpoint, "different") is None


@pytest.mark.parametrize("binary", [True, False])
def test_read_gaussian_ply_keeps_world_coordinates(tmp_path, binary):
    path = tmp_path / "scene.ply"
    expected = write_gaussian_ply(path, binary=binary)
    cloud = read_gaussian_ply(path)
    np.testing.assert_allclose(cloud.positions[0], expected[0, :3])
    np.testing.assert_allclose(cloud.minimum, expected[:, :3].min(axis=0))
    np.testing.assert_allclose(cloud.maximum, expected[:, :3].max(axis=0))
    assert cloud.count == 4
    assert len(cloud.source_sha256) == 64


def test_duplicate_triangle_cleanup_and_hole_fill():
    vertices = np.array([[10, 20, 30], [11, 20, 30], [10, 21, 30], [10, 20, 31]], dtype=float)
    mesh = trimesh.Trimesh(
        vertices=vertices, faces=[[0, 1, 2], [0, 3, 1], [1, 3, 2], [0, 1, 2]], process=False
    )
    cleaned = clean_mesh(mesh, {"min_triangle_area": 0.0, "min_component_area": 0.0})
    assert len(cleaned.faces) == 3
    filled = fill_holes(cleaned, {"max_boundary_edges": 8, "max_diameter": 2.0})
    assert len(filled.faces) == 4
    assert filled.is_watertight
    assert filled.is_winding_consistent


def test_cleaning_filters_components_without_filling_their_holes():
    vertices = np.array(
        [
            [0, 0, 0],
            [1, 0, 0],
            [0, 1, 0],
            [0, 0, 1],
            [4, 0, 0],
            [4.1, 0, 0],
            [4, 0.1, 0],
            [4, 0, 0.1],
        ],
        dtype=float,
    )
    faces = np.array(
        [
            [0, 2, 1],
            [0, 1, 3],
            [1, 2, 3],
            [2, 0, 3],
            [4, 6, 5],
            [4, 5, 7],
            [5, 6, 7],
            [6, 4, 7],
        ]
    )
    mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)

    cleaned = clean_mesh(mesh, {"min_triangle_area": 0.0, "min_component_area": 0.5})

    assert len(cleaned.faces) == 4
    assert len(cleaned.vertices) == 4
    assert cleaned.is_watertight


def test_packed_edge_groups_match_trimesh_adjacency_and_boundary_edges():
    faces = np.array(
        [
            [0, 1, 2],
            [1, 0, 3],
            [0, 1, 4],
            [5, 6, 7],
            [8, 9, 10],
            [9, 8, 11],
        ],
        dtype=np.int64,
    )
    expected = trimesh.graph.face_adjacency(faces=faces)
    actual = _face_adjacency_pairs(faces, 12)
    np.testing.assert_array_equal(actual, expected)

    directed = np.concatenate((faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]))
    undirected = np.sort(directed, axis=1)
    unique, counts = np.unique(undirected, axis=0, return_counts=True)
    expected_boundary = unique[counts == 1]
    np.testing.assert_array_equal(_boundary_edges(faces)[0], expected_boundary)

    square_faces = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int64)
    assert _boundary_loops(square_faces) == [[0, 1, 2, 3]]


def test_packed_face_deduplication_keeps_first_occurrence():
    faces = np.array([[2, 0, 1], [3, 4, 5], [1, 2, 0], [0, 1, 2]], dtype=np.int64)
    keep = _unique_face_keep_mask(faces, 6)
    np.testing.assert_array_equal(np.flatnonzero(keep), [0, 1])


def test_chunk_depth_mask_and_seam_assembly(tmp_path):
    depth = np.ones((2, 2), dtype=np.float32)
    intrinsic = np.array([[1.0, 0.0, 1.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    masked = _depth_within_chunk(
        depth,
        np.eye(4),
        intrinsic,
        (0, 2),
        (-0.5, 0.5, 0.0, 2.0),
        0.0,
    )
    np.testing.assert_array_equal(masked, [[0.0, 1.0], [0.0, 1.0]])

    chunks = [tmp_path / "left", tmp_path / "right"]
    left_vertices = np.array([[-1, 0, 0], [0, 0, 0], [0, 0, 1]], dtype=float)
    right_vertices = np.array([[0, 0, 0], [1, 0, 0], [0, 0, 1]], dtype=float)
    for path, vertices in zip(chunks, (left_vertices, right_vertices), strict=True):
        path.mkdir()
        np.save(path / "vertices.npy", vertices)
        np.save(path / "faces.npy", [[0, 1, 2]])

    merged = _assemble_chunk_meshes(
        chunks,
        [(-1, 0, 0, 1), (0, 1, 0, 1)],
        (0, 2),
        0.1,
        tmp_path / "assembly",
    )

    assert len(merged.vertices) == 4
    assert len(merged.face_adjacency) == 1


def test_noop_mesh_stages_return_original_mesh():
    mesh = trimesh.creation.box()
    cleaned = clean_mesh(mesh, {"min_triangle_area": 0.0, "min_component_area": 0.0})
    unfilled = fill_holes(mesh, {"max_boundary_edges": 8, "max_diameter": 2.0})
    unsmoothed = smooth_mesh(
        mesh, {"iterations": 0, "lambda": 0.5, "mu": -0.53, "preserve_boundary": True}
    )
    assert cleaned is mesh
    assert unfilled is mesh
    assert unsmoothed is mesh

    vertices_only = trimesh.Trimesh(vertices=[[0, 0, 0]], faces=[], process=False)
    cleaned_vertices_only = clean_mesh(
        vertices_only, {"min_triangle_area": 0.0, "min_component_area": 0.0}
    )
    assert len(cleaned_vertices_only.vertices) == 0


def test_non_usd_export_restores_original_visual(tmp_path):
    mesh = trimesh.creation.box()
    original_colors = np.tile([10, 20, 30, 255], (len(mesh.vertices), 1))
    mesh.visual.vertex_colors = original_colors
    original_visual = mesh.visual.copy()
    save_mesh(mesh, tmp_path / "colored.ply", sample_config())
    assert np.array_equal(mesh.visual.vertex_colors, original_visual.vertex_colors)


def test_smoothing_preserves_open_boundary_and_simplification_reduces_faces():
    mesh = trimesh.creation.icosphere(subdivisions=2)
    open_mesh = trimesh.Trimesh(
        vertices=[[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]],
        faces=[[0, 1, 2], [0, 2, 3]],
        process=False,
    )
    settings = {"iterations": 1, "lambda": 0.5, "mu": -0.53, "preserve_boundary": True}
    smoothed = smooth_mesh(open_mesh, settings)
    np.testing.assert_allclose(smoothed.vertices, open_mesh.vertices)
    result = simplify_mesh(mesh, {"target_face_ratio": 0.5, "target_face_count": None})
    assert len(result.faces) < len(mesh.faces)


def test_disk_backed_simplification_matches_in_memory_output(tmp_path):
    mesh = trimesh.creation.icosphere(subdivisions=2)
    settings = {"target_face_ratio": 0.5, "target_face_count": None}
    expected = simplify_mesh(mesh.copy(), settings)
    actual = simplify_mesh(mesh.copy(), settings, scratch_dir=tmp_path, log=lambda _: None)

    np.testing.assert_array_equal(actual.vertices, expected.vertices)
    np.testing.assert_array_equal(actual.faces, expected.faces)
    assert not list(tmp_path.glob(".simplification-input-*"))


def test_simplify_cli_uses_and_cleans_file_backed_scratch(tmp_path):
    source = tmp_path / "input.ply"
    output = tmp_path / "simplified.ply"
    config_path = tmp_path / "config.yaml"
    config = sample_config()
    config["pipelines"]["mesh_postprocess"]["simplification"]["target_face_ratio"] = 0.5
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    save_mesh(trimesh.creation.icosphere(subdivisions=2), source, config)

    assert (
        main(["simplify", str(source), "--config", str(config_path), "--output", str(output)]) == 0
    )
    assert output.is_file()
    assert not (tmp_path / ".simplified.ply.scratch").exists()


def test_smoothing_keeps_duplicate_neighbor_edges_with_compact_sparse_values():
    from scipy.sparse import coo_matrix

    faces = np.tile([[0, 1, 2]], (256, 1))
    mesh = trimesh.Trimesh(vertices=[[0, 0, 0], [2, 0, 0], [0, 1, 0]], faces=faces, process=False)
    vertex_count = len(mesh.vertices)
    directed = np.empty((len(mesh.faces) * 6, 2), dtype=np.int32)
    face_count = len(mesh.faces)
    for edge_index, (start, end) in enumerate(((0, 1), (1, 2), (2, 0))):
        forward = slice(edge_index * face_count, (edge_index + 1) * face_count)
        reverse = slice((edge_index + 3) * face_count, (edge_index + 4) * face_count)
        directed[forward] = mesh.faces[:, [start, end]]
        directed[reverse] = mesh.faces[:, [end, start]]
    reference_adjacency = coo_matrix(
        (np.ones(len(directed)), (directed[:, 0], directed[:, 1])),
        shape=(vertex_count, vertex_count),
    ).tocsr()
    reference_adjacency.data[:] = 1.0
    degrees = np.asarray(reference_adjacency.sum(axis=1)).ravel()
    reference_vertices = mesh.vertices.copy()
    for coefficient in (0.5, -0.53):
        average = reference_adjacency @ reference_vertices / np.maximum(degrees[:, None], 1.0)
        reference_vertices += coefficient * (average - reference_vertices)

    result = smooth_mesh(
        mesh,
        {"iterations": 1, "lambda": 0.5, "mu": -0.53, "preserve_boundary": False},
    )

    np.testing.assert_allclose(result.vertices, reference_vertices)


def test_sorted_edge_keys_match_compact_edge_records():
    mesh = trimesh.creation.icosphere(subdivisions=2)
    records = _edge_records(mesh.faces, len(mesh.vertices))
    keys = _sorted_edge_keys(mesh.faces)
    sorted_keys_with_indices, edge_order = _sorted_edge_keys_and_indices(mesh.faces)

    np.testing.assert_array_equal(keys, records["key"])
    np.testing.assert_array_equal(sorted_keys_with_indices, records["key"])
    face_count = len(mesh.faces)
    original_keys = np.empty(face_count * 3, dtype=np.uint64)
    for edge_index, (first, second) in enumerate(((0, 1), (1, 2), (2, 0))):
        low = np.minimum(mesh.faces[:, first], mesh.faces[:, second]).astype(np.uint64)
        high = np.maximum(mesh.faces[:, first], mesh.faces[:, second]).astype(np.uint64)
        original_keys[edge_index * face_count : (edge_index + 1) * face_count] = (low << 32) | high
    np.testing.assert_array_equal(original_keys[edge_order], sorted_keys_with_indices)
    unique = np.ones(len(keys), dtype=bool)
    unique[1:] = keys[1:] != keys[:-1]
    singletons = np.ones(len(keys), dtype=bool)
    singletons[1:] &= keys[1:] != keys[:-1]
    singletons[:-1] &= keys[:-1] != keys[1:]
    np.testing.assert_array_equal(keys[unique], records["key"][_unique_edge_mask(records)])
    np.testing.assert_array_equal(keys[singletons], records["key"][_singleton_edges(records)])


def test_stl_import_merges_triangle_soup_vertices(tmp_path):
    source = tmp_path / "box.stl"
    trimesh.creation.box().export(source)
    restored = load_mesh(source)
    assert len(restored.vertices) == 8
    assert restored.is_watertight


def test_mesh_publish_refuses_racing_overwrite_without_flag(tmp_path):
    config = sample_config()
    output = tmp_path / "result.ply"
    first = trimesh.creation.box()
    save_mesh_atomic(first, output, config)
    original = output.read_bytes()
    second = trimesh.creation.box(extents=[2, 2, 2])
    with pytest.raises(FileExistsError):
        save_mesh_atomic(second, output, config)
    assert output.read_bytes() == original
    save_mesh_atomic(second, output, config, overwrite=True)
    assert np.allclose(load_mesh(output).extents, [2, 2, 2])


def test_usdc_roundtrip_preserves_position_scale_and_stage_units(tmp_path):
    pytest.importorskip("pxr")
    config = sample_config()
    vertices = np.array(
        [[1_000_000, 200_000, 30], [1_000_000.25, 200_000, 30], [1_000_000, 200_000.5, 30]],
        dtype=float,
    )
    mesh = trimesh.Trimesh(vertices=vertices, faces=[[0, 1, 2]], process=False)
    path = tmp_path / "triangle.usdc"
    save_mesh(mesh, path, config)
    restored = load_mesh(path)
    np.testing.assert_allclose(restored.vertices.min(axis=0), vertices.min(axis=0), atol=1e-5)
    np.testing.assert_allclose(restored.vertices.max(axis=0), vertices.max(axis=0), atol=1e-5)


def test_usd_postprocess_preserves_input_stage_axis_and_units(tmp_path):
    pytest.importorskip("pxr")
    config = sample_config()
    config["scene"].update({"up_axis": "Z", "meters_per_unit": 0.01})
    source = tmp_path / "input.usdc"
    save_mesh(trimesh.creation.box(), source, config)
    output = tmp_path / "cleaned.usdc"
    assert (
        main(
            [
                "clean",
                str(source),
                "--config",
                str(PROJECT_ROOT / "pipeline_config.sample.outdoor.ja.yaml"),
                "--output",
                str(output),
            ]
        )
        == 0
    )
    assert usd_scene_settings(output) == {"up_axis": "Z", "meters_per_unit": 0.01}


def test_cli_postprocess_requires_separate_output_and_refuses_overwrite(tmp_path):
    config = PROJECT_ROOT / "pipeline_config.sample.outdoor.ja.yaml"
    source = tmp_path / "input.ply"
    mesh = trimesh.creation.box()
    mesh.export(source)
    output = tmp_path / "output.ply"
    assert main(["clean", str(source), "--config", str(config), "--output", str(output)]) == 0
    assert output.exists()
    assert main(["clean", str(source), "--config", str(config), "--output", str(output)]) == 2


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA is required for virtual-depth rendering"
)
def test_small_cuda_reconstruction_preserves_source_coordinate_frame(tmp_path):
    count = 256
    index = np.arange(count)
    z = 1 - 2 * (index + 0.5) / count
    azimuth = np.pi * (3 - np.sqrt(5)) * index
    radius = np.sqrt(1 - z * z)
    positions = np.column_stack((radius * np.cos(azimuth), radius * np.sin(azimuth), z))
    values = np.column_stack(
        (
            positions,
            np.full(count, 4.0),
            np.full((count, 3), -2.2),
            np.tile([1.0, 0.0, 0.0, 0.0], (count, 1)),
        )
    ).astype(np.float32)
    source = tmp_path / "synthetic.ply"
    header = (
        "ply\nformat binary_little_endian 1.0\n"
        f"element vertex {count}\n"
        "property float x\nproperty float y\nproperty float z\nproperty float opacity\n"
        "property float scale_0\nproperty float scale_1\nproperty float scale_2\n"
        "property float rot_0\nproperty float rot_1\nproperty float rot_2\nproperty float rot_3\n"
        "end_header\n"
    )
    with source.open("wb") as stream:
        stream.write(header.encode())
        stream.write(values.astype("<f4").tobytes())
    config = yaml.safe_load((PROJECT_ROOT / "pipeline_config.sample.outdoor.ja.yaml").read_text())
    config["scene"]["up_axis"] = "Z"
    reconstruction_config = config["pipelines"]["reconstruction"]
    reconstruction_config["tiling"].update({"tile_size": 4.0, "overlap": 0.5})
    reconstruction_config["virtual_depth"].update(
        {
            "views": 4,
            "resolution": [32, 32],
            "elevation_degrees": [30, 60],
        }
    )
    reconstruction_config["tsdf"].update(
        {
            "voxel_size": 0.15,
            "truncation_voxels": 4.0,
            "min_observations": 2,
        }
    )
    reconstruction_config["voxel_filter"]["enabled"] = True
    config_path = tmp_path / "test.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    output = tmp_path / "synthetic-output.ply"
    test_device = os.environ.get("GS_TILED_DEPTH_TEST_DEVICE", "cuda:0")
    device_index = int(test_device.partition(":")[2] or "0")
    properties = torch.cuda.get_device_properties(device_index)
    if "TORCH_CUDA_ARCH_LIST" not in os.environ:
        architecture = (
            "9.0+PTX" if properties.major >= 10 else f"{properties.major}.{properties.minor}"
        )
        os.environ["TORCH_CUDA_ARCH_LIST"] = architecture
    result = reconstruct(
        source,
        output,
        load_config(config_path),
        device_name=test_device,
        work_dir=tmp_path / "checkpoints",
        report_path=tmp_path / "report.json",
    )
    assert result["face_count"] > 0
    assert (tmp_path / "report.json").exists()
    assert result["tsdf_volume_count"] >= 1
    produced = load_mesh(output)
    assert produced.bounds.min() >= -1.5
    assert produced.bounds.max() <= 1.5
    edge_counts = np.bincount(produced.edges_unique_inverse)
    boundary_edges = produced.edges_unique[edge_counts == 1]
    boundary_vertices = produced.vertices[boundary_edges]
    for axis in (0, 1):
        on_tile_plane = np.all(np.abs(boundary_vertices[:, :, axis]) < 1e-5, axis=1)
        assert not on_tile_plane.any()
