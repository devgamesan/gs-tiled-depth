from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path
from threading import Event
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import trimesh
import yaml

from gs_tiled_depth import console, stitched, tile_render, virtual_depth
from gs_tiled_depth.cli import main
from gs_tiled_depth.config import load_config
from gs_tiled_depth.mesh_topology import (
    _boundary_edges,
    _boundary_loops,
    _edge_records,
    _face_adjacency_pairs,
    _singleton_edges,
    _sorted_edge_keys,
    _sorted_edge_keys_and_indices,
    _unique_edge_mask,
    _unique_face_keep_mask,
)
from gs_tiled_depth.meshio import load_mesh, save_mesh, save_mesh_atomic, usd_scene_settings
from gs_tiled_depth.meshops import (
    apply_pipeline,
    clean_mesh,
    edge_topology_counts,
    fill_holes,
    simplify_mesh,
    smooth_mesh,
)
from gs_tiled_depth.plyio import read_gaussian_ply
from gs_tiled_depth.usdmerge import merge_splat_mesh

PROJECT_ROOT = Path(__file__).parents[1]


def sample_config():
    config = load_config(PROJECT_ROOT / "pipeline_config.outdoor.sample.yaml")
    pf = config["pipelines"]["mesh_postprocess"]["plane_flattening"]
    pf["stairs"] = False
    pf["semantic"]["enabled"] = False
    return config


def write_gaussian_ply(
    path: Path,
    *,
    binary: bool = True,
    values=None,
    value_dtype=np.float32,
    opacity_property: str = "opacity",
):
    value_dtype = np.dtype(value_dtype)
    ply_type = "double" if value_dtype == np.dtype(np.float64) else "float"
    header = (
        "ply\n"
        + ("format binary_little_endian 1.0\n" if binary else "format ascii 1.0\n")
        + f"element vertex {len(values) if values is not None else 4}\n"
        + f"property {ply_type} x\nproperty {ply_type} y\nproperty {ply_type} z\n"
        + f"property {ply_type} {opacity_property}\nproperty {ply_type} scale_0\nproperty {ply_type} scale_1\nproperty {ply_type} scale_2\n"
        + f"property {ply_type} rot_0\nproperty {ply_type} rot_1\nproperty {ply_type} rot_2\nproperty {ply_type} rot_3\n"
        + "end_header\n"
    )
    if values is None:
        values = np.asarray(
            [
                [1, 2, 3, 0, -2, -2, -2, 1, 0, 0, 0],
                [2, 3, 4, 1, -2, -2, -2, 1, 0, 0, 0],
                [3, 4, 5, 2, -2, -2, -2, 1, 0, 0, 0],
                [4, 5, 6, 3, -2, -2, -2, 1, 0, 0, 0],
            ],
            dtype=np.float32,
        )
    values = np.asarray(values, dtype=value_dtype)
    with path.open("wb") as stream:
        stream.write(header.encode("ascii"))
        if binary:
            byte_order_dtype = "<f8" if value_dtype == np.dtype(np.float64) else "<f4"
            stream.write(values.astype(byte_order_dtype).tobytes())
        else:
            stream.write("\n".join(" ".join(map(str, row)) for row in values).encode("ascii"))
    return values


def test_sample_config_and_range_validation(tmp_path):
    config = sample_config()
    assert config["scene"]["up_axis"] == "Y"
    assert config["pipelines"]["reconstruction"]["virtual_depth"]["method"] == "median"
    assert config["pipelines"]["reconstruction"]["virtual_depth"]["camera_layout"] == "nbv"
    invalid = tmp_path / "invalid.yaml"
    config["pipelines"]["reconstruction"]["virtual_depth"]["min_alpha"] = 1.1
    invalid.write_text(yaml.safe_dump(config), encoding="utf-8")
    with pytest.raises(ValueError, match=r"virtual_depth\.min_alpha must be ≥ 0 and ≤ 1"):
        load_config(invalid)


@pytest.mark.parametrize("method", ["expected", "median"])
def test_virtual_depth_method_is_validated(tmp_path, method):
    config = sample_config()
    config["pipelines"]["reconstruction"]["virtual_depth"]["method"] = method
    path = tmp_path / f"{method}.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    assert load_config(path)["pipelines"]["reconstruction"]["virtual_depth"]["method"] == method


@pytest.mark.parametrize("method", ["median_multiview", ["median"]])
def test_invalid_virtual_depth_method_is_rejected(tmp_path, method):
    config = sample_config()
    config["pipelines"]["reconstruction"]["virtual_depth"]["method"] = method
    path = tmp_path / "invalid-method.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    with pytest.raises(
        ValueError, match="virtual_depth.method must be expected, median, stereo, or hybrid"
    ):
        load_config(path)


@pytest.mark.parametrize("backend", ["torch", "warp", "unknown", ["warp"]])
def test_virtual_depth_median_backend_validation(tmp_path, backend):
    config = sample_config()
    config["pipelines"]["reconstruction"]["virtual_depth"]["median_backend"] = backend
    path = tmp_path / "median-backend.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    if backend in ("torch", "warp"):
        loaded = load_config(path)
        assert loaded["pipelines"]["reconstruction"]["virtual_depth"]["median_backend"] == backend
    else:
        with pytest.raises(
            ValueError, match=r"virtual_depth\.median_backend must be torch or warp"
        ):
            load_config(path)


def test_virtual_depth_median_backend_defaults_to_warp():
    config = sample_config()
    assert config["pipelines"]["reconstruction"]["virtual_depth"]["median_backend"] == "warp"


@pytest.mark.parametrize(
    ("device", "capability", "installed", "effective"),
    [
        ("cpu", (8, 6), True, "torch"),
        ("cuda:0", (8, 5), True, "torch"),
        ("cuda:0", (8, 6), False, "torch"),
        ("cuda:0", (8, 6), True, "warp"),
        ("cuda:0", (8, 9), True, "warp"),
        ("cuda:0", (12, 0), True, "warp"),
    ],
)
def test_virtual_depth_median_backend_falls_back(
    monkeypatch, device, capability, installed, effective
):
    monkeypatch.setattr(torch.version, "hip", None)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _: capability)
    monkeypatch.setattr(virtual_depth, "find_spec", lambda _: object() if installed else None)
    assert virtual_depth._resolve_median_backend("warp", torch.device(device)) == effective


@pytest.mark.parametrize("quartiles", [False, True])
def test_warp_median_routes_quartile_diagnostics_to_torch(monkeypatch, quartiles):
    class FakeCudaAlpha:
        is_cuda = True

        def __getitem__(self, _index):
            return torch.ones((1, 1))

    def rasterization(**_kwargs):
        return torch.full((1, 1, 1, 1), 5.0), FakeCudaAlpha(), {}

    def reference(_meta, _alpha, *, quartiles):
        assert quartiles is not None
        quartiles["d25"] = torch.full((1, 1), 2.0)
        quartiles["d75"] = torch.full((1, 1), 4.0)
        return torch.full((1, 1), 3.0)

    def warp(_meta, _alpha):
        return torch.full((1, 1), 7.0)

    monkeypatch.setattr(virtual_depth, "_render_opacity_median", reference)
    monkeypatch.setitem(
        sys.modules,
        "gs_tiled_depth._opacity_median_warp",
        SimpleNamespace(render_opacity_median_warp=warp),
    )
    diagnostics = {} if quartiles else None
    depth, _ = virtual_depth._render_depth_view(
        rasterization,
        None,
        None,
        None,
        None,
        None,
        torch.eye(4),
        None,
        1,
        1,
        0.1,
        10.0,
        "median",
        diagnostics=diagnostics,
        median_backend="warp",
    )
    assert depth.item() == (3.0 if quartiles else 7.0)
    if diagnostics is not None:
        assert diagnostics["expected"].item() == 5.0
        assert diagnostics["d25"].item() == 2.0
        assert diagnostics["d75"].item() == 4.0


def test_removed_multiview_settings_are_rejected(tmp_path):
    config = sample_config()
    config["pipelines"]["reconstruction"]["virtual_depth"]["support_views"] = 4
    path = tmp_path / "removed-multiview-setting.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")

    with pytest.raises(ValueError, match="unknown setting virtual_depth.support_views"):
        load_config(path)


def _median_meta(opacities, depths, tile_size):
    count = len(opacities)
    return {
        "means2d": torch.full((count, 2), 0.5),
        "conics": torch.zeros((count, 3)),
        "opacities": torch.tensor(opacities),
        "depths": torch.tensor(depths),
        "isect_offsets": torch.tensor([[0]], dtype=torch.int64),
        "flatten_ids": torch.arange(count, dtype=torch.int64),
        "width": 1,
        "height": 1,
        "tile_size": tile_size,
    }


def _patch_median_rasterizer(monkeypatch, ids_by_batch, pixels_by_batch=None):
    from gsplat.cuda import _wrapper

    def fake_rasterize_to_indices(
        range_start,
        range_end,
        transmittance,
        means2d,
        conics,
        opacities,
        width,
        height,
        tile_size,
        offsets,
        flatten_ids,
    ):
        gaussian_ids = torch.tensor(ids_by_batch[range_start], dtype=torch.int64)
        if pixels_by_batch is None:
            pixel_ids = torch.zeros_like(gaussian_ids)
        else:
            pixel_ids = torch.tensor(pixels_by_batch[range_start], dtype=torch.int64)
        return gaussian_ids, pixel_ids, None

    monkeypatch.setattr(_wrapper, "rasterize_to_indices_in_range", fake_rasterize_to_indices)


@pytest.mark.parametrize("tile_size", [1, 2])
def test_median_depth_carries_cumulative_opacity_across_batches(monkeypatch, tile_size):
    batches = [[0], [1]] if tile_size == 1 else [[0, 1]]
    _patch_median_rasterizer(monkeypatch, batches)
    meta = _median_meta([0.2, 0.4], [2.0, 8.0], tile_size)
    final_alpha = torch.tensor([[[[0.52]]]])

    result = stitched._render_opacity_median(meta, final_alpha)

    torch.testing.assert_close(result, torch.tensor([[8.0]]))


def test_median_depth_selects_single_high_opacity_gaussian(monkeypatch):
    _patch_median_rasterizer(monkeypatch, [[0]])
    meta = _median_meta([0.8], [3.0], tile_size=1)

    result = stitched._render_opacity_median(meta, torch.tensor([[[[0.8]]]]))

    torch.testing.assert_close(result, torch.tensor([[3.0]]))


def test_median_depth_matches_sequential_reference_across_pixels_and_batches(monkeypatch):
    batches = [[0, 1, 2, 3], [4, 5]]
    pixel_batches = [[0, 0, 0, 1], [1, 1]]
    _patch_median_rasterizer(monkeypatch, batches, pixel_batches)
    meta = _median_meta([0.25, 0.6, 0.3, 0.4, 0.2, 0.6], [1, 2, 3, 4, 5, 6], 2)
    meta.update(width=2, height=1)

    result = stitched._render_opacity_median(
        meta, torch.tensor([[[[0.79], [0.808]]]], dtype=torch.float64)
    )

    # Sequential alpha compositing crosses 50% at depths 2 and 5.
    torch.testing.assert_close(result, torch.tensor([[2.0, 5.0]]))


@pytest.mark.parametrize("chunk_size", [1, 1_000_000])
def test_opacity_quartiles_share_median_compositing_across_batches(monkeypatch, chunk_size):
    monkeypatch.setattr(virtual_depth, "_MEDIAN_CHUNK_INTERSECTIONS", chunk_size)
    _patch_median_rasterizer(monkeypatch, [[0, 1, 2, 3], [4, 5]], [[0, 0, 0, 1], [1, 1]])
    meta = _median_meta([0.25, 0.6, 0.3, 0.4, 0.2, 0.6], [1, 2, 3, 4, 5, 6], 2)
    meta.update(width=3)
    alpha = torch.tensor([[[[0.79], [0.808], [0.0]]]])
    baseline = virtual_depth._render_opacity_median(meta, alpha)
    quartiles = {}
    median = virtual_depth._render_opacity_median(meta, alpha, quartiles=quartiles)

    assert torch.equal(median, baseline)
    torch.testing.assert_close(quartiles["d25"], torch.tensor([[1.0, 4.0, 0.0]]))
    torch.testing.assert_close(median, torch.tensor([[2.0, 5.0, 0.0]]))
    torch.testing.assert_close(quartiles["d75"], torch.tensor([[2.0, 6.0, 0.0]]))


def test_opacity_quartiles_include_exact_crossings_and_leave_missing_depths_unknown(monkeypatch):
    _patch_median_rasterizer(monkeypatch, [[0, 1, 2]], [[0, 1, 2]])
    meta = _median_meta([0.125, 0.375, 0.5], [1.0, 2.0, 3.0], 2)
    meta.update(width=3)
    alpha = torch.tensor([[[[0.5], [0.5], [0.0]]]])
    quartiles = {}
    virtual_depth._render_opacity_median(meta, alpha, quartiles=quartiles)

    torch.testing.assert_close(quartiles["d25"], torch.tensor([[1.0, 2.0, 0.0]]))
    torch.testing.assert_close(quartiles["d75"], torch.tensor([[0.0, 2.0, 0.0]]))


def test_median_depth_includes_contributor_at_exactly_half_opacity(monkeypatch):
    _patch_median_rasterizer(monkeypatch, [[0]])
    meta = _median_meta([0.5], [7.0], tile_size=1)

    result = stitched._render_opacity_median(meta, torch.tensor([[[[0.5]]]]))

    torch.testing.assert_close(result, torch.tensor([[7.0]]))


def test_median_depth_uses_final_opacity_for_low_alpha_and_empty_pixels(monkeypatch):
    _patch_median_rasterizer(monkeypatch, [[0]])
    meta = _median_meta([0.1], [5.0], tile_size=1)

    result = stitched._render_opacity_median(meta, torch.tensor([[[[0.1]]]]))

    torch.testing.assert_close(result, torch.tensor([[5.0]]))

    _patch_median_rasterizer(monkeypatch, [])
    empty_meta = _median_meta([], [], tile_size=1)
    empty_meta["flatten_ids"] = torch.empty(0, dtype=torch.int64)
    empty = stitched._render_opacity_median(empty_meta, torch.zeros((1, 1, 1, 1)))
    torch.testing.assert_close(empty, torch.zeros((1, 1)))


@pytest.mark.parametrize(
    ("setting", "value", "message"),
    [
        (
            "backend",
            "unknown",
            "tsdf.backend must be open3d_scalable, open3d_tensor, shared_grid, or fvdb_sparse",
        ),
        (
            "open3d_tensor.block_count",
            0,
            "tsdf.open3d_tensor.block_count must be an integer ≥ 1",
        ),
        (
            "open3d_tensor.weight_threshold",
            -1.0,
            r"tsdf\.open3d_tensor\.weight_threshold must be ≥ 0",
        ),
        (
            "open3d_tensor.vram_budget_mib",
            0,
            "tsdf.open3d_tensor.vram_budget_mib must be an integer ≥ 1",
        ),
    ],
)
def test_tensor_tsdf_settings_are_validated(tmp_path, setting, value, message):
    config = sample_config()
    tsdf = config["pipelines"]["reconstruction"]["tsdf"]
    target = tsdf
    parts = setting.split(".")
    for part in parts[:-1]:
        target = target.setdefault(part, {})
    target[parts[-1]] = value
    path = tmp_path / "invalid-tensor-tsdf.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        load_config(path)


def test_tensor_tsdf_backend_settings_are_loaded(tmp_path):
    config = sample_config()
    config["pipelines"]["reconstruction"]["tsdf"].update(
        {
            "backend": "open3d_tensor",
            "open3d_tensor": {
                "block_count": 512,
                "weight_threshold": 1.0,
                "vram_budget_mib": 256,
            },
        }
    )
    path = tmp_path / "tensor-tsdf.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    tsdf = load_config(path)["pipelines"]["reconstruction"]["tsdf"]
    assert tsdf["backend"] == "open3d_tensor"
    assert tsdf["open3d_tensor"] == {
        "block_count": 512,
        "weight_threshold": 1.0,
        "vram_budget_mib": 256,
    }


def test_partitioned_simplification_is_optional_and_boolean(tmp_path):
    config = sample_config()
    settings = config["pipelines"]["mesh_postprocess"]["simplification"]
    assert settings.pop("partitioned") is True
    path = tmp_path / "partition.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    assert (
        load_config(path)["pipelines"]["mesh_postprocess"]["simplification"]["partitioned"] is True
    )
    settings["partitioned"] = False
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    assert (
        load_config(path)["pipelines"]["mesh_postprocess"]["simplification"]["partitioned"] is False
    )
    settings["partitioned"] = True
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    assert (
        load_config(path)["pipelines"]["mesh_postprocess"]["simplification"]["partitioned"] is True
    )
    settings["partitioned"] = "false"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    with pytest.raises(ValueError, match="simplification.partitioned"):
        load_config(path)


def test_shared_grid_backend_requires_open_boundaries(tmp_path):
    config = sample_config()
    reconstruction = config["pipelines"]["reconstruction"]
    reconstruction["tsdf"]["backend"] = "shared_grid"
    config["pipelines"]["mesh_postprocess"]["hole_filling"]["enabled"] = False
    path = tmp_path / "shared-grid.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    loaded = load_config(path)
    assert loaded["pipelines"]["reconstruction"]["tsdf"]["backend"] == "shared_grid"
    assert loaded["pipelines"]["mesh_postprocess"]["simplification"]["preserve_border"]

    loaded["pipelines"]["mesh_postprocess"]["hole_filling"]["enabled"] = True
    path.write_text(yaml.safe_dump(loaded), encoding="utf-8")
    with pytest.raises(ValueError, match="shared_grid does not support hole_filling"):
        load_config(path)


def test_tensor_depth_image_shares_cuda_storage_and_synchronizes_stream():
    import open3d as o3d

    if not torch.cuda.is_available() or o3d.core.cuda.device_count() == 0:
        pytest.skip("CUDA-enabled PyTorch and Open3D are required")
    device_index = min(torch.cuda.device_count(), o3d.core.cuda.device_count()) - 1
    device = torch.device(f"cuda:{device_index}")
    stream = torch.cuda.Stream(device=device)
    with torch.cuda.stream(stream):
        depth = torch.empty((4, 5), dtype=torch.float32, device=device)
        depth.fill_(3.5)
        depth_image = stitched._open3d_depth_image(depth, device)
        depth[0, 0] = 7.0

    tensor = depth_image.as_tensor()
    assert tuple(tensor.shape) == (4, 5, 1)
    assert tensor.dtype == o3d.core.float32
    assert str(tensor.device) == f"CUDA:{device.index}"
    stream.synchronize()
    del depth
    o3d.core.cuda.synchronize()
    expected = np.full((4, 5, 1), 3.5, dtype=np.float32)
    expected[0, 0, 0] = 7.0
    np.testing.assert_array_equal(tensor.to(o3d.core.Device("CPU:0")).numpy(), expected)


def test_tensor_tsdf_rejects_unsupported_open3d_cuda_device():
    open3d_stub = SimpleNamespace(
        core=SimpleNamespace(
            cuda=SimpleNamespace(device_count=lambda: 0),
            Device=lambda name: name,
        )
    )
    with pytest.raises(RuntimeError, match="Open3D build with CUDA support"):
        stitched._open3d_cuda_device(open3d_stub, 0)


def test_tensor_tsdf_rejects_block_capacity_over_vram_budget():
    with pytest.raises(RuntimeError, match="configured VRAM budget"):
        stitched._check_tensor_vram_budget(512 * 1024**2, 256 * 1024**2, 1024 * 1024**2)
    with pytest.raises(RuntimeError, match="available GPU memory"):
        stitched._check_tensor_vram_budget(512 * 1024**2, 1024 * 1024**2, 256 * 1024**2)
    stitched._check_tensor_vram_budget(128 * 1024**2, 256 * 1024**2, 1024 * 1024**2)


def test_tensor_tsdf_renders_multiple_views(monkeypatch):
    import sys

    class FakeTensor:
        def __init__(self, value, dtype=None):
            self.value = np.asarray(value)

        def to(self, device):
            return self

        def numpy(self):
            return self.value

    class FakeVolume:
        def __init__(self, **kwargs):
            self.integrated_views = 0

        def compute_unique_block_coordinates(self, *args):
            return SimpleNamespace(shape=(0,))

        def extract_triangle_mesh(self, weight_threshold):
            return SimpleNamespace(
                vertex=SimpleNamespace(positions=FakeTensor(np.empty((0, 3)))),
                triangle=SimpleNamespace(indices=FakeTensor(np.empty((0, 3), dtype=np.int32))),
            )

    class FakeTensorVolumeGrid:
        def __new__(cls, **kwargs):
            nonlocal volume
            volume = FakeVolume(**kwargs)
            return volume

    volume = None
    fake_open3d = SimpleNamespace(
        core=SimpleNamespace(
            float32=object(),
            float64=object(),
            int32=object(),
            Tensor=FakeTensor,
            Device=lambda name: name,
            cuda=SimpleNamespace(synchronize=lambda: None),
        ),
        camera=SimpleNamespace(
            PinholeCameraIntrinsic=lambda *args: object(),
        ),
        geometry=SimpleNamespace(Image=lambda value: object()),
        t=SimpleNamespace(
            geometry=SimpleNamespace(
                VoxelBlockGrid=FakeTensorVolumeGrid,
                TriangleMesh=object,
            )
        ),
    )
    monkeypatch.setitem(sys.modules, "open3d", fake_open3d)
    monkeypatch.setitem(sys.modules, "gsplat", SimpleNamespace(rasterization=object()))
    monkeypatch.setattr(tile_render, "_open3d_cuda_device", lambda *args: "CPU:0")
    monkeypatch.setattr(tile_render, "_open3d_depth_image", lambda depth, device: object())
    monkeypatch.setattr(tile_render, "_check_tensor_vram_budget", lambda *args: None)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (2**30, 2**30))
    monkeypatch.setattr(virtual_depth, "_fibonacci_directions", lambda count: np.zeros((count, 3)))
    monkeypatch.setattr(
        virtual_depth,
        "_camera_matrices",
        lambda eye, target: (np.eye(4), np.eye(4)),
    )
    monkeypatch.setattr(tile_render, "_transformed_quaternions", lambda *args: np.ones((1, 4)))
    monkeypatch.setattr(
        tile_render,
        "_render_depth_view",
        lambda *args: (torch.full((2, 2), 2e-5), torch.ones((2, 2))),
    )

    class GaussianData:
        columns = {
            "scale_0": np.zeros(1),
            "scale_1": np.zeros(1),
            "scale_2": np.zeros(1),
            "opacity": np.ones(1),
        }

        @staticmethod
        def positions_at(indices):
            return np.zeros((1, 3))

    result = stitched._render_tile_mesh(
        GaussianData(),
        np.array([0]),
        np.zeros(3),
        1.0,
        0.1,
        3.0,
        2,
        (2, 2),
        60.0,
        0.0,
        1.2,
        3.0,
        "cpu",
        "Z",
        tsdf_settings={"backend": "open3d_tensor", "open3d_tensor": {"block_count": 1}},
    )

    assert result[2] == 8


@pytest.mark.parametrize("mode", ["2d", "3d"])
def test_tiling_mode_configuration_and_vertical_ranges(tmp_path, mode):
    config = sample_config()
    tiling = config["pipelines"]["reconstruction"]["tiling"]
    tiling["mode"] = mode
    if mode == "3d":
        tiling["vertical_tile_size"] = 5.0
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    assert load_config(path)["pipelines"]["reconstruction"]["tiling"]["mode"] == mode

    for setting, value in (
        ("mode", "4d"),
        ("vertical_overlap", -0.1),
        ("vertical_grid_origin", float("inf")),
    ):
        invalid = yaml.safe_load(yaml.safe_dump(config))
        invalid["pipelines"]["reconstruction"]["tiling"][setting] = value
        path.write_text(yaml.safe_dump(invalid), encoding="utf-8")
        with pytest.raises(ValueError):
            load_config(path)

    if mode == "3d":
        invalid = yaml.safe_load(yaml.safe_dump(config))
        invalid["pipelines"]["reconstruction"]["tiling"]["vertical_tile_size"] = 0
        path.write_text(yaml.safe_dump(invalid), encoding="utf-8")
        with pytest.raises(ValueError, match="vertical_tile_size"):
            load_config(path)


def test_3d_tile_grid_selection_and_vertical_clipping():
    from gs_tiled_depth.stitched import (
        _tile_core_count_3d,
        _tile_gaussian_buckets_3d,
        _tile_gaussian_indices_3d,
        _tile_grid_3d,
    )
    from gs_tiled_depth.tile_mesh import clip_tile

    tiles = _tile_grid_3d(
        np.asarray((0.0, 0.0, -0.5)),
        np.asarray((1.0, 1.0, 2.5)),
        2.0,
        1.0,
        np.asarray((0.0, 0.0)),
        0.0,
    )
    assert set(tiles) == {(0, 0, -1), (0, 0, 0), (0, 0, 1), (0, 0, 2)}
    assert np.isneginf(tiles[(0, 0, -1)][2][0])
    assert np.isposinf(tiles[(0, 0, 2)][3][2])

    positions = np.asarray([[0.5, 0.5, 0.2], [0.5, 0.5, 1.2], [0.5, 0.5, 2.2]])
    lower, upper = tiles[(0, 0, 1)][:2]
    assert _tile_core_count_3d(positions, lower, upper) == 1
    np.testing.assert_array_equal(
        _tile_gaussian_indices_3d(positions, lower, upper, np.asarray((0, 0, 0.3))),
        [1, 2],
    )
    core_counts, buckets = _tile_gaussian_buckets_3d(
        positions,
        np.asarray((0.0, 0.0, 0.0)),
        np.asarray((2.0, 2.0, 1.0)),
        np.asarray((0.0, 0.0, 0.3)),
    )
    assert core_counts[(0, 0, 1)] == 1
    np.testing.assert_array_equal(buckets[(0, 0, 1)], [1, 2])

    vertices = np.asarray([[0.2, 0.2, 0.5], [0.8, 0.2, 1.5], [0.2, 0.8, 1.5]], dtype=float)
    clipped_vertices, clipped_faces = clip_tile(
        vertices,
        np.asarray([[0, 1, 2]]),
        np.asarray((-np.inf, -np.inf, -np.inf)),
        np.asarray((np.inf, np.inf, 1.0)),
    )
    assert len(clipped_faces) == 1
    assert np.max(clipped_vertices[:, 2]) <= 1.0


def test_3d_tile_join_welds_vertical_seam_and_corner():
    from gs_tiled_depth.tile_mesh import join_tiles

    lower_points = np.asarray([[0, 0, 1], [1, 0, 1], [0, 1, 0]], dtype=float)
    upper_points = np.asarray([[0, 0, 1.0001], [1, 0, 1.0001], [0, 1, 2]], dtype=float)
    infinite = np.asarray((-np.inf, -np.inf, -np.inf))
    upper = np.asarray((np.inf, np.inf, 1.0))
    lower = np.asarray((0.0, 0.0, 1.0))
    top = np.asarray((np.inf, np.inf, np.inf))
    vertices, faces, metrics = join_tiles(
        {
            (0, 0, 0): (lower_points, np.asarray([[0, 1, 2]]), infinite, upper),
            (0, 0, 1): (upper_points, np.asarray([[0, 1, 2]]), lower, top),
        },
        1.0,
        match_tolerance_voxels=0.25,
        plane_tolerance_voxels=0.001,
    )
    assert len(vertices) == 4
    assert len(faces) == 2
    assert metrics["welded_pairs"] == 2
    assert metrics["seam_boundary_edges"] == 0
    assert metrics["mesh_topology"]["stitched"] == {
        "boundary_edges": 4,
        "non_manifold_edges": 0,
    }

    corner = np.asarray((1.0, 1.0, 1.0))
    parts = {}
    for tile in np.ndindex((2, 2, 2)):
        points = np.asarray([corner, corner + (0.2, 0, 0), corner + (0, 0.2, 0)], dtype=float)
        tile_lower = np.asarray(tile, dtype=float)
        tile_upper = tile_lower + 1
        clip_lower = np.where(tile_lower == 0, -np.inf, tile_lower)
        clip_upper = np.where(tile_upper == 2, np.inf, tile_upper)
        parts[tile] = (points, np.asarray([[0, 1, 2]]), clip_lower, clip_upper)
    vertices, faces, metrics = join_tiles(parts, 1.0)
    assert len(vertices) < 24
    assert len(faces) > 0
    assert metrics["welded_pairs"] > 0


def test_sparse_weld_remapping_and_face_compaction_are_chunked(monkeypatch):
    from gs_tiled_depth import tile_mesh

    monkeypatch.setattr(tile_mesh, "_FACE_REMAP_BATCH_SIZE", 2)
    monkeypatch.setattr(tile_mesh, "_FACE_VALIDATION_BATCH_SIZE", 2)
    points = np.asarray(
        [[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0], [2, 0, 0], [0, 0, 1]], dtype=float
    )
    faces = np.asarray([[0, 1, 2], [1, 3, 4], [0, 2, 3], [1, 4, 5]], dtype=np.int64)
    parent = {0: 0, 2: 0, 3: 1, 1: 1}

    tile_mesh._remap_faces_in_place(faces, parent)
    np.testing.assert_array_equal(faces, [[0, 1, 0], [1, 1, 4], [0, 0, 1], [1, 4, 5]])

    faces = tile_mesh._remove_degenerate_faces_in_place(points, faces)
    np.testing.assert_array_equal(faces, [[1, 4, 5]])

    compact = tile_mesh._compact_vertices_in_place(points, faces)
    np.testing.assert_array_equal(compact, points[[1, 4, 5]])
    np.testing.assert_array_equal(faces, [[0, 1, 2]])


def test_vertex_compaction_preserves_order_across_batches(monkeypatch):
    from gs_tiled_depth import tile_mesh

    monkeypatch.setattr(tile_mesh, "_FACE_REMAP_BATCH_SIZE", 1)
    points = np.arange(24).reshape(8, 3)
    faces = np.array([[6, 3, 0], [3, 4, 6], [0, 6, 4]], dtype=np.int64)
    original = points[faces]
    compact = tile_mesh._compact_vertices_in_place(points, faces)
    np.testing.assert_array_equal(compact, points[[0, 3, 4, 6]])
    np.testing.assert_array_equal(compact[faces], original)
    assert tile_mesh._compact_vertices_in_place(compact, faces) is compact
    assert tile_mesh._compact_vertices_in_place(points, faces[:0]).shape == (0, 3)


def test_tile_join_welds_on_tolerance_endpoint_and_rejects_just_outside():
    from gs_tiled_depth.tile_mesh import join_tiles

    left_lower = np.asarray((-np.inf, -np.inf))
    left_upper = np.asarray((1.0, np.inf))
    right_lower = np.asarray((1.0, -np.inf))
    right_upper = np.asarray((np.inf, np.inf))
    left_vertices = np.asarray([[1, 0, 0], [0.5, -1, 0], [0.5, 0, 1]], dtype=float)
    right_vertices = np.asarray([[1, 0, 0], [1.5, 1, 0], [1.5, 0, 1]], dtype=float)
    faces = np.asarray([[0, 1, 2]], dtype=np.int64)

    def join_with_offset(offset):
        moved_right = right_vertices.copy()
        moved_right[0, 1] = offset
        return join_tiles(
            {
                (0, 0): (left_vertices, faces, left_lower, left_upper),
                (1, 0): (moved_right, faces, right_lower, right_upper),
            },
            1.0,
            match_tolerance_voxels=0.25,
        )

    _, _, endpoint_metrics = join_with_offset(0.25)
    _, _, outside_metrics = join_with_offset(0.250001)
    assert endpoint_metrics["welded_pairs"] == 1
    assert outside_metrics["welded_pairs"] == 0


def test_tile_join_removes_duplicate_and_degenerate_source_faces():
    from gs_tiled_depth.tile_mesh import join_tiles

    vertices = np.asarray([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=float)
    faces = np.asarray([[0, 1, 2], [2, 1, 0], [0, 1, 1]], dtype=np.int64)
    lower = np.asarray((-np.inf, -np.inf))
    upper = np.asarray((np.inf, np.inf))

    joined_vertices, joined_faces, _ = join_tiles({(0, 0): (vertices, faces, lower, upper)}, 1.0)

    np.testing.assert_array_equal(joined_vertices, vertices)
    np.testing.assert_array_equal(joined_faces, [[0, 1, 2]])


def test_shared_grid_reports_open_edges_on_tile_planes():
    from gs_tiled_depth.stitched import _mask_depth_to_tile_core, _shared_grid_seam_metrics

    vertices = np.asarray([[1, 0, 0], [1, 1, 0], [1, 0, 1]], dtype=np.float64)
    faces = np.asarray([[0, 1, 2]], dtype=np.int64)
    tiles = {
        (0, 0): (np.asarray([0, 0, 0]), np.asarray([1, 1, 1]), None, None),
        (1, 0): (np.asarray([1, 0, 0]), np.asarray([2, 1, 1]), None, None),
    }
    edge_count, edge_length = _shared_grid_seam_metrics(vertices, faces, tiles, 2, 1e-6)
    assert edge_count == 3
    assert edge_length == pytest.approx(2 + np.sqrt(2))

    depth = np.ones((3, 3), dtype=np.float32)
    intrinsic = np.asarray([[1, 0, 1], [0, 1, 1], [0, 0, 1]], dtype=np.float64)
    masked = _mask_depth_to_tile_core(
        depth,
        intrinsic,
        np.eye(4),
        np.asarray([0, -np.inf, -np.inf]),
        np.asarray([2, np.inf, np.inf]),
        2,
    )
    np.testing.assert_array_equal(masked, [[0, 1, 1], [0, 1, 1], [0, 1, 1]])


def test_shared_grid_seam_length_uses_source_units_and_bumps_cache_key(tmp_path, monkeypatch):
    import hashlib
    import json
    import struct
    import sys
    from types import SimpleNamespace
    from unittest.mock import patch

    from gs_tiled_depth import stitched

    ply = tmp_path / "scene.ply"
    header = (
        "ply\nformat binary_little_endian 1.0\nelement vertex 4\n"
        + "\n".join(
            f"property float {name}"
            for name in (
                "x",
                "y",
                "z",
                "scale_0",
                "scale_1",
                "scale_2",
                "rot_0",
                "rot_1",
                "rot_2",
                "rot_3",
                "opacity",
            )
        )
        + "\nend_header\n"
    ).encode("ascii")
    rows = b"".join(
        struct.pack("<11f", x, y, z, -3.0, -3.0, -3.0, 1.0, 0.0, 0.0, 0.0, 2.0)
        for x, y, z in ((0, 0, 0), (10, 0, 0), (0, 10, 0), (10, 10, 10))
    )
    ply.write_bytes(header + rows)

    cfg = sample_config()
    cfg["pipelines"]["reconstruction"]["virtual_depth"]["median_backend"] = "torch"
    cfg["pipelines"]["reconstruction"]["tiling"]["tile_size"] = 5.0
    cfg["pipelines"]["reconstruction"]["tiling"]["overlap"] = 1.0
    cfg["pipelines"]["reconstruction"]["tsdf"]["backend"] = "shared_grid"
    cfg["pipelines"]["mesh_postprocess"]["cleaning"]["enabled"] = False
    cfg["pipelines"]["mesh_postprocess"]["hole_filling"]["enabled"] = False
    cfg["pipelines"]["mesh_postprocess"]["smoothing"]["enabled"] = False
    cfg["pipelines"]["mesh_postprocess"]["plane_flattening"]["floor"] = False
    cfg["pipelines"]["mesh_postprocess"]["plane_flattening"]["stairs"] = False
    cfg["pipelines"]["mesh_postprocess"]["plane_flattening"]["semantic"]["enabled"] = False
    cfg["pipelines"]["mesh_postprocess"]["simplification"]["enabled"] = False

    captured_bounds: dict[tuple[int, ...], tuple[np.ndarray, np.ndarray]] = {}

    class FakeSharedVolume:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

        def extract_triangle_mesh(self):
            pair_key = next(
                key for key in sorted(captured_bounds) if (key[0] + 1, key[1]) in captured_bounds
            )
            lower, upper = captured_bounds[pair_key]
            plane_x = float(upper[0])
            y0 = float(lower[1])
            y1 = float(upper[1])
            # Right triangle lying on the x = plane_x seam between pair_key and its +X neighbor.
            side = (y1 - y0) * 0.5
            verts = np.array(
                [
                    [plane_x, y0, 0.0],
                    [plane_x, y0 + side, 0.0],
                    [plane_x, y0, side],
                ],
                dtype=np.float64,
            )
            tris = np.array([[0, 1, 2]], dtype=np.int64)
            return SimpleNamespace(vertices=verts, triangles=tris)

    fake_open3d = SimpleNamespace(
        pipelines=SimpleNamespace(
            integration=SimpleNamespace(
                ScalableTSDFVolume=FakeSharedVolume,
                TSDFVolumeColorType=SimpleNamespace(NoColor=0),
            )
        )
    )
    monkeypatch.setitem(sys.modules, "open3d", fake_open3d)

    def fake_render(*args, **kwargs):
        key = kwargs["tile_key"]
        captured_bounds[key] = (kwargs["shared_core_lower"], kwargs["shared_core_upper"])
        return np.empty((0, 3), dtype=np.float64), np.empty((0, 3), dtype=np.int64), 10

    work_dir = tmp_path / "work"
    output = tmp_path / "shared.usdc"
    with (
        patch.object(torch.cuda, "is_available", return_value=True),
        patch.object(torch.cuda, "device_count", return_value=1),
        patch.object(torch.cuda, "set_device", return_value=None),
        patch.object(torch.cuda, "reset_peak_memory_stats", return_value=None),
        patch.object(torch.cuda, "max_memory_allocated", return_value=0),
        patch.object(torch.cuda, "empty_cache", return_value=None),
        patch.object(stitched, "_render_tile_mesh", fake_render),
    ):
        first = stitched._reconstruct_stitched(
            ply, output, cfg, "cuda:0", work_dir, None, True, None
        )

    scale = first["reconstruction_settings"]["normalization_scale"]
    assert scale != pytest.approx(1.0)
    assert first["seam_boundary_edges"] == 3
    pair_key = next(
        key for key in sorted(captured_bounds) if (key[0] + 1, key[1]) in captured_bounds
    )
    lower0, upper0 = captured_bounds[pair_key]
    norm_side = float(upper0[1] - lower0[1]) * 0.5
    norm_length = norm_side * (2.0 + np.sqrt(2.0))
    assert first["seam_boundary_length"] == pytest.approx(norm_length / scale)

    # An older stitched_mesh=1 checkpoint must not be reused for shared_grid.
    run_root = Path(first["tile_cache_directory"])
    run_hash = run_root.name
    stitched_path = run_root / "stitched.npz"
    old_key = hashlib.sha256(
        json.dumps({"run": run_hash, "stitched_mesh": 1}, sort_keys=True).encode()
    ).hexdigest()
    stitched._save_tile(
        stitched_path,
        old_key,
        np.empty((0, 3), dtype=np.float64),
        np.empty((0, 3), dtype=np.int64),
        {
            "welded_pairs": 0,
            "seam_boundary_edges": 999,
            "seam_boundary_length": 999.0,
            "shared_grid": True,
        },
    )
    with (
        patch.object(torch.cuda, "is_available", return_value=True),
        patch.object(torch.cuda, "device_count", return_value=1),
        patch.object(torch.cuda, "set_device", return_value=None),
        patch.object(torch.cuda, "reset_peak_memory_stats", return_value=None),
        patch.object(torch.cuda, "max_memory_allocated", return_value=0),
        patch.object(torch.cuda, "empty_cache", return_value=None),
        patch.object(stitched, "_render_tile_mesh", fake_render),
    ):
        second = stitched._reconstruct_stitched(
            ply, output, cfg, "cuda:0", work_dir, None, True, None
        )
    assert second["stitched_checkpoint_reused"] is False
    assert second["seam_boundary_edges"] == 3
    assert second["seam_boundary_length"] == pytest.approx(norm_length / scale)

    # A subsequent run with the same config reuses the stitched_mesh=3 checkpoint.
    with (
        patch.object(torch.cuda, "is_available", return_value=True),
        patch.object(torch.cuda, "device_count", return_value=1),
        patch.object(torch.cuda, "set_device", return_value=None),
        patch.object(torch.cuda, "reset_peak_memory_stats", return_value=None),
        patch.object(torch.cuda, "max_memory_allocated", return_value=0),
        patch.object(torch.cuda, "empty_cache", return_value=None),
        patch.object(stitched, "_render_tile_mesh", fake_render),
    ):
        third = stitched._reconstruct_stitched(
            ply, output, cfg, "cuda:0", work_dir, None, True, None
        )
    assert third["stitched_checkpoint_reused"] is True
    assert third["seam_boundary_length"] == pytest.approx(norm_length / scale)


def test_shared_grid_final_simplification_preserves_intentional_openings():
    import trimesh

    from gs_tiled_depth.meshops import edge_topology_counts, simplify_mesh

    side = 8
    vertices = np.asarray(
        [(x, y, 0) for y in range(side + 1) for x in range(side + 1)],
        dtype=np.float64,
    )
    faces = []
    for y in range(side):
        for x in range(side):
            if 3 <= x < 5 and 3 <= y < 5:
                continue
            lower_left = y * (side + 1) + x
            lower_right = lower_left + 1
            upper_left = lower_left + side + 1
            upper_right = upper_left + 1
            faces.extend(
                ((lower_left, lower_right, upper_right), (lower_left, upper_right, upper_left))
            )
    mesh = trimesh.Trimesh(vertices=vertices, faces=np.asarray(faces), process=False)
    before = edge_topology_counts(mesh.faces, len(mesh.vertices))
    simplified = simplify_mesh(
        mesh,
        {"target_face_ratio": 0.5, "preserve_border": True},
    )
    after = edge_topology_counts(simplified.faces, len(simplified.vertices))
    assert len(simplified.faces) < len(mesh.faces)
    assert after["boundary_edges"] == before["boundary_edges"]


def test_t_junction_and_off_seam_gaps_keep_distinct_topology_metrics():
    from gs_tiled_depth.tile_mesh import join_tiles

    lower_unbounded = np.asarray((-np.inf, -np.inf))
    upper_unbounded = np.asarray((np.inf, np.inf))
    t_junction_parts = {
        (0, 0): (
            np.asarray([[1, 0, 0], [0, 0.5, 0], [1, 1, 0]], dtype=float),
            np.asarray([[0, 1, 2]], dtype=np.int64),
            lower_unbounded,
            np.asarray((1, np.inf)),
        ),
        (1, 0): (
            np.asarray([[1, 0, 0], [1, 0.5, 0], [2, 0, 0], [2, 1, 0], [1, 1, 0]], dtype=float),
            np.asarray([[0, 1, 2], [1, 4, 3]], dtype=np.int64),
            np.asarray((1, -np.inf)),
            upper_unbounded,
        ),
    }
    _, _, t_junction_metrics = join_tiles(t_junction_parts, 1.0)
    assert t_junction_metrics["seam_boundary_edges"] == 0
    assert t_junction_metrics["seam_boundary_length"] == 0.0
    assert t_junction_metrics["mesh_topology"]["stitched"]["boundary_edges"] == 6

    gap_parts = {
        (0, 0): (
            np.asarray([[0.5, 0, 0], [0.99, 0, 0], [0.5, 1, 0]], dtype=float),
            np.asarray([[0, 1, 2]], dtype=np.int64),
            lower_unbounded,
            np.asarray((1, np.inf)),
        ),
        (1, 0): (
            np.asarray([[1.01, 0, 0], [1.5, 0, 0], [1.5, 1, 0]], dtype=float),
            np.asarray([[0, 1, 2]], dtype=np.int64),
            np.asarray((1, -np.inf)),
            upper_unbounded,
        ),
    }
    _, _, gap_metrics = join_tiles(gap_parts, 1.0)
    assert gap_metrics["seam_boundary_edges"] == 0
    assert gap_metrics["seam_boundary_length"] == 0.0
    assert gap_metrics["mesh_topology"]["stitched"]["boundary_edges"] == 6


def test_streamed_tile_join_loads_sorted_tiles_twice_and_matches_join_tiles():
    from gs_tiled_depth.tile_mesh import join_tiles, join_tiles_from_loader

    parts = {
        (1, 0): (
            np.asarray([[1, 0, 0], [2, 0, 0], [1, 1, 0]], dtype=float),
            np.asarray([[0, 1, 2]], dtype=np.int64),
            np.asarray((1.0, -np.inf)),
            np.asarray((np.inf, np.inf)),
        ),
        (0, 0): (
            np.asarray([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=float),
            np.asarray([[0, 1, 2], [2, 1, 0]], dtype=np.int64),
            np.asarray((-np.inf, -np.inf)),
            np.asarray((1.0, np.inf)),
        ),
    }
    expected = join_tiles(parts, 1.0)
    calls = []

    def load_part(tile):
        calls.append(tile)
        return parts[tile]

    actual = join_tiles_from_loader(reversed(tuple(parts)), load_part, 1.0)

    assert calls == [(0, 0), (1, 0), (0, 0), (1, 0)]
    np.testing.assert_array_equal(actual[0], expected[0])
    np.testing.assert_array_equal(actual[1], expected[1])
    assert actual[2] == expected[2]


def test_nondegenerate_face_mask_is_identical_across_batch_boundary():
    from gs_tiled_depth.tile_mesh import _nondegenerate_face_mask

    points = np.asarray([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=np.float64)
    faces = np.tile(np.asarray([[0, 1, 2]], dtype=np.int64), (250_002, 1))
    faces[249_999] = (0, 1, 1)
    faces[250_000] = (0, 0, 1)

    valid = _nondegenerate_face_mask(points, faces)

    expected = np.ones(len(faces), dtype=bool)
    expected[249_999:250_001] = False
    np.testing.assert_array_equal(valid, expected)


def _check_square_boundaries(mesh, up_axis, half_widths):
    edges = mesh.vertices[_boundary_edges(mesh.faces)]
    height = "XYZ".index(up_axis)
    np.testing.assert_allclose(edges[:, :, height], 0, atol=1e-12)
    edges = np.delete(edges, height, axis=2)
    lengths = np.linalg.norm(edges[:, 1] - edges[:, 0], axis=1)
    # Vertex counts can change when collinear edges collapse. Each side must
    # still lie on the original segment and span its entire length.
    covered = np.zeros(len(edges), dtype=bool)
    for radius in half_widths:
        for axis in (0, 1):
            for sign in (-1, 1):
                on_side = np.isclose(edges[:, :, axis], sign * radius, atol=1e-12, rtol=0).all(1)
                assert (abs(edges[on_side, :, 1 - axis]) <= radius + 1e-12).all()
                assert lengths[on_side].sum() == pytest.approx(2 * radius)
                covered |= on_side
    assert covered.all()


@pytest.mark.parametrize("up_axis", ["Y", "Z"])
def test_plane_flattening_flattens_connected_ceiling_and_preserves_boundary(up_axis):
    from gs_tiled_depth.meshops import flatten_mesh_planes

    axis = np.linspace(-1.0, 1.0, 31)
    x, z = np.meshgrid(axis, axis)
    y = 0.04 * np.sin(x * np.pi) * np.sin(z * np.pi)
    vertices = np.column_stack((x.ravel(), y.ravel(), z.ravel()))
    faces = []
    width = len(axis)
    for row in range(width - 1):
        for column in range(width - 1):
            first = row * width + column
            faces.extend(
                ([first, first + width, first + 1], [first + 1, first + width, first + width + 1])
            )
    if up_axis == "Z":
        vertices = vertices[:, [0, 2, 1]]
        faces = [triangle[::-1] for triangle in faces]
    mesh = trimesh.Trimesh(vertices=vertices, faces=np.asarray(faces)[:, ::-1], process=False)
    original = np.asarray(mesh.vertices).copy()
    metrics = {}
    result = flatten_mesh_planes(
        mesh,
        {"floor": False, "walls": False, "ceiling": True},
        up_axis,
        0.05,
        metrics=metrics,
        log=lambda _: None,
    )
    up_index = "XYZ".index(up_axis)
    before = np.abs(original[:, up_index])
    after = np.abs(np.asarray(result.vertices)[:, up_index])
    assert metrics["planes"]["ceiling"] == 1
    assert (
        metrics["regions"][0]["quality_after"]["distance_p95"]
        < metrics["regions"][0]["quality_before"]["distance_p95"]
    )
    assert metrics["moved_vertices"] > 0
    assert metrics["flipped_faces"] == 0
    assert np.percentile(after, 95) < np.percentile(before, 95)
    _check_square_boundaries(result, up_axis, [1.0])


def test_plane_flattening_processes_floor_and_ceiling_separately():
    from gs_tiled_depth.meshops import flatten_mesh_planes

    axis = np.linspace(-1.0, 1.0, 21)
    x, z = np.meshgrid(axis, axis)
    faces = []
    vertices = []
    for height in (0.0, 2.0):
        y = height + 0.03 * np.sin(x * np.pi) * np.sin(z * np.pi)
        plane = np.column_stack((x.ravel(), y.ravel(), z.ravel()))
        offset = len(vertices)
        vertices.extend(plane)
        for row in range(len(axis) - 1):
            for column in range(len(axis) - 1):
                first = offset + row * len(axis) + column
                triangles = (
                    [first, first + len(axis), first + 1],
                    [first + 1, first + len(axis), first + len(axis) + 1],
                )
                faces.extend(
                    [triangle[::-1] for triangle in triangles] if height == 2.0 else triangles
                )
    mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
    metrics = {}
    flatten_mesh_planes(
        mesh,
        {"floor": True, "walls": False, "ceiling": True},
        "Y",
        0.05,
        metrics=metrics,
        log=lambda _: None,
    )
    assert metrics["floor_replacement"]["replaced_patches"] == 1
    assert metrics["planes"]["ceiling"] == 1


@pytest.mark.parametrize("up_axis", ["Y", "Z"])
def test_floor_only_does_not_flatten_downward_ceiling(up_axis):
    from gs_tiled_depth.meshops import flatten_mesh_planes

    axis = np.linspace(-1.0, 1.0, 21)
    x, z = np.meshgrid(axis, axis)
    vertices = []
    faces = []
    for height in (0.0, 2.0):
        y = height + 0.03 * np.sin(x * np.pi) * np.sin(z * np.pi)
        offset = len(vertices)
        vertices.extend(np.column_stack((x.ravel(), y.ravel(), z.ravel())))
        for row in range(len(axis) - 1):
            for column in range(len(axis) - 1):
                first = offset + row * len(axis) + column
                triangles = (
                    [first, first + len(axis), first + 1],
                    [first + 1, first + len(axis), first + len(axis) + 1],
                )
                faces.extend(
                    [triangle[::-1] for triangle in triangles] if height == 2.0 else triangles
                )
    if up_axis == "Z":
        vertices = np.asarray(vertices)[:, [0, 2, 1]]
        faces = [triangle[::-1] for triangle in faces]
    original = np.asarray(vertices)
    mesh = trimesh.Trimesh(vertices=original.copy(), faces=faces, process=False)
    metrics = {}
    result = flatten_mesh_planes(
        mesh,
        {"floor": True, "walls": False, "ceiling": False},
        up_axis,
        0.05,
        metrics=metrics,
        log=lambda _: None,
    )
    height = result.vertices[:, "XYZ".index(up_axis)]
    np.testing.assert_allclose(result.vertices[height > 1], original[441:], atol=1e-12)
    assert metrics["floor_replacement"]["replaced_patches"] == 1
    assert np.max(abs(height[height < 1])) < 0.005


def test_plane_flattening_skips_horizontal_region_with_mixed_winding():
    from gs_tiled_depth.meshops import flatten_mesh_planes

    axis = np.linspace(-1.0, 1.0, 21)
    x, z = np.meshgrid(axis, axis)
    y = 0.03 * np.sin(x * np.pi) * np.sin(z * np.pi)
    vertices = np.column_stack((x.ravel(), y.ravel(), z.ravel()))
    faces = []
    width = len(axis)
    for row in range(width - 1):
        for column in range(width - 1):
            first = row * width + column
            triangles = (
                [first, first + width, first + 1],
                [first + 1, first + width, first + width + 1],
            )
            faces.extend(
                [triangle[::-1] for triangle in triangles]
                if column >= (width - 1) // 2
                else triangles
            )
    mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
    original = np.asarray(mesh.vertices).copy()
    metrics = {}
    result = flatten_mesh_planes(
        mesh,
        {"floor": False, "walls": False, "ceiling": True},
        "Y",
        0.05,
        metrics=metrics,
        log=lambda _: None,
    )
    np.testing.assert_allclose(result.vertices, original, atol=1e-12)
    assert metrics["planes"] == {"walls": 0, "ceiling": 0}


def test_plane_flattening_processes_multiple_floor_levels():
    from gs_tiled_depth.meshops import flatten_mesh_planes

    axis = np.linspace(-1.0, 1.0, 21)
    x, z = np.meshgrid(axis, axis)
    vertices = []
    faces = []
    for height in (0.0, 2.0, 4.0):
        y = height + 0.02 * np.sin(x * np.pi) * np.sin(z * np.pi)
        offset = len(vertices)
        vertices.extend(np.column_stack((x.ravel() + 3 * height, y.ravel(), z.ravel())))
        for row in range(len(axis) - 1):
            for column in range(len(axis) - 1):
                first = offset + row * len(axis) + column
                triangles = (
                    [first, first + len(axis), first + 1],
                    [first + 1, first + len(axis), first + len(axis) + 1],
                )
                faces.extend(triangles)
    mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
    metrics = {}
    flatten_mesh_planes(
        mesh,
        {"floor": True, "walls": False, "ceiling": False},
        "Y",
        0.05,
        metrics=metrics,
        log=lambda _: None,
    )
    assert metrics["floor_replacement"]["replaced_patches"] == 3


def test_plane_flattening_processes_multiple_ceiling_levels():
    from gs_tiled_depth.meshops import flatten_mesh_planes

    axis = np.linspace(-1.0, 1.0, 21)
    x, z = np.meshgrid(axis, axis)
    vertices = []
    faces = []
    for height in (0.0, 2.0, 4.0, 6.0):
        y = height + 0.02 * np.sin(x * np.pi) * np.sin(z * np.pi)
        offset = len(vertices)
        vertices.extend(np.column_stack((x.ravel(), y.ravel(), z.ravel())))
        for row in range(len(axis) - 1):
            for column in range(len(axis) - 1):
                first = offset + row * len(axis) + column
                triangles = (
                    [first, first + len(axis), first + 1],
                    [first + 1, first + len(axis), first + len(axis) + 1],
                )
                faces.extend(
                    [triangle[::-1] for triangle in triangles] if height >= 4.0 else triangles
                )
    mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
    metrics = {}
    flatten_mesh_planes(
        mesh,
        {"floor": False, "walls": False, "ceiling": True},
        "Y",
        0.05,
        metrics=metrics,
        log=lambda _: None,
    )
    assert "floor_replacement" not in metrics
    assert metrics["planes"]["ceiling"] == 2


def test_plane_flattening_processes_disconnected_regions_at_same_height():
    from gs_tiled_depth.meshops import flatten_mesh_planes

    surfaces = []
    for size, extent, offset in ((31, 4.0, 0.0), (21, 2.0, 40.0), (6, 0.2, 80.0)):
        axis = np.linspace(0.0, extent, size)
        x, z = np.meshgrid(axis, axis)
        y = 0.03 * np.sin(x * np.pi) * np.sin(z * np.pi)
        vertices = np.column_stack((x.ravel() + offset, y.ravel(), z.ravel()))
        faces = []
        for row in range(size - 1):
            for column in range(size - 1):
                first = row * size + column
                faces.extend(
                    (
                        [first, first + size, first + 1],
                        [first + 1, first + size, first + size + 1],
                    )
                )
        surfaces.append(
            trimesh.Trimesh(vertices=vertices, faces=np.asarray(faces)[:, ::-1], process=False)
        )
    mesh = trimesh.util.concatenate(surfaces)
    original = np.asarray(mesh.vertices).copy()
    metrics = {}
    result = flatten_mesh_planes(
        mesh,
        {"floor": False, "walls": False, "ceiling": True},
        "Y",
        0.05,
        metrics=metrics,
        log=lambda _: None,
    )
    assert metrics["planes"]["ceiling"] == 2
    assert metrics["moved_vertices"] > 0
    np.testing.assert_allclose(
        result.vertices[result.vertices[:, 0] >= 79],
        original[original[:, 0] >= 79],
        atol=1e-12,
    )


def test_plane_flattening_processes_multiple_wall_planes():
    from gs_tiled_depth.meshops import flatten_mesh_planes

    axis = np.linspace(-1.0, 1.0, 21)
    y, z = np.meshgrid(axis, axis)
    vertices = []
    faces = []
    for x_value in (-1.0, 1.0):
        offset = len(vertices)
        vertices.extend(np.column_stack((np.full(y.size, x_value), y.ravel(), z.ravel())))
        for row in range(len(axis) - 1):
            for column in range(len(axis) - 1):
                first = offset + row * len(axis) + column
                faces.extend(
                    (
                        [first, first + 1, first + len(axis)],
                        [first + 1, first + len(axis) + 1, first + len(axis)],
                    )
                )
    mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
    metrics = {}
    flatten_mesh_planes(
        mesh,
        {"floor": False, "walls": True, "ceiling": False},
        "Y",
        0.05,
        metrics=metrics,
        log=lambda _: None,
    )
    assert metrics["planes"]["walls"] == 2


def test_plane_flattening_rebuilds_outer_and_inner_contours():
    from gs_tiled_depth.meshops import edge_topology_counts, flatten_mesh_planes

    axis = np.linspace(-1.0, 1.0, 31)
    x, z = np.meshgrid(axis, axis)
    vertices = np.column_stack((x.ravel(), np.zeros(x.size), z.ravel()))
    faces = []
    for row in range(len(axis) - 1):
        for column in range(len(axis) - 1):
            if 13 <= row <= 16 and 13 <= column <= 16:
                continue
            first = row * len(axis) + column
            faces.extend(
                (
                    [first, first + len(axis), first + 1],
                    [first + 1, first + len(axis), first + len(axis) + 1],
                )
            )
    mesh = trimesh.Trimesh(vertices=vertices, faces=np.asarray(faces)[:, ::-1], process=False)
    original_faces = len(mesh.faces)
    metrics = {}
    result = flatten_mesh_planes(
        mesh,
        {"floor": False, "walls": False, "ceiling": True},
        "Y",
        0.05,
        metrics=metrics,
        log=lambda _: None,
    )
    assert metrics["merged_faces"] == original_faces - 8
    assert len(result.faces) == 8
    assert edge_topology_counts(result.faces, len(result.vertices)) == {
        "boundary_edges": 8,
        "non_manifold_edges": 0,
    }
    _check_square_boundaries(result, "Y", [1.0, 2 / 15])
    assert result.area == pytest.approx(4 - (4 / 15) ** 2)


def test_plane_flattening_rebuild_uses_only_original_corners():
    from gs_tiled_depth.meshops import flatten_mesh_planes

    axis = np.linspace(-1.0, 1.0, 21)
    x, z = np.meshgrid(axis, axis)
    vertices = np.column_stack((x.ravel(), np.zeros(x.size), z.ravel()))
    faces = []
    for row in range(len(axis) - 1):
        for column in range(len(axis) - 1):
            first = row * len(axis) + column
            faces.extend(
                (
                    [first, first + len(axis), first + 1],
                    [first + 1, first + len(axis), first + len(axis) + 1],
                )
            )
    mesh = trimesh.Trimesh(vertices=vertices, faces=np.asarray(faces)[:, ::-1], process=False)
    result = flatten_mesh_planes(
        mesh,
        {"floor": False, "walls": False, "ceiling": True},
        "Y",
        0.05,
        log=lambda _: None,
    )
    assert len(result.faces) == 2
    assert len(result.vertices) == 4
    _check_square_boundaries(result, "Y", [1.0])


@pytest.mark.parametrize("value", [True, False])
def test_plane_flattening_rejects_obsolete_merge(tmp_path, value):
    config = sample_config()
    config["pipelines"]["mesh_postprocess"]["plane_flattening"]["merge"] = value
    path = tmp_path / "obsolete-merge.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    with pytest.raises(ValueError, match="merge"):
        load_config(path)


def test_old_config_enables_floor_flattening_by_default(tmp_path):
    config = sample_config()
    config["pipelines"]["mesh_postprocess"].pop("plane_flattening", None)
    path = tmp_path / "old-config.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    loaded = load_config(path)
    assert loaded["pipelines"]["mesh_postprocess"]["plane_flattening"] == {
        "floor": True,
        "stairs": False,
        "walls": False,
        "ceiling": False,
        "semantic": {
            "enabled": False,
            "model": "tue-mps/coco_panoptic_eomt_small_640_2x",
            "camera_mode": "combined",
            "transfer_backend": "auto",
            "raycast_backend": "auto",
            "floor_veto": True,
            "ceiling_veto": True,
            "min_confidence": 0.5,
            "min_views": 2,
        },
    }


@pytest.mark.parametrize(
    ("filename", "mode", "semantic_model"),
    [
        ("pipeline_config.indoor.sample.yaml", "2d", "tue-mps/ade20k_semantic_eomt_large_512"),
        ("pipeline_config.outdoor.sample.yaml", "2d", "tue-mps/coco_panoptic_eomt_small_640_2x"),
    ],
)
def test_environment_sample_configs(filename, mode, semantic_model):
    config = load_config(PROJECT_ROOT / filename)
    reconstruction = config["pipelines"]["reconstruction"]
    assert config["scene"]["up_axis"] == "Y"
    assert reconstruction["floater_removal"]["enabled"] is True
    assert reconstruction["tiling"]["mode"] == mode
    assert reconstruction["virtual_depth"]["camera_layout"] == "nbv"
    assert reconstruction["virtual_depth"]["method"] == "median"
    assert reconstruction["virtual_depth"]["views"] == 24
    assert reconstruction["tsdf"]["voxel_size"] == 0.03
    assert (
        config["pipelines"]["mesh_postprocess"]["hole_filling"]["geometric_fill_max_diameter"]
        == 0.04
    )
    assert config["pipelines"]["mesh_postprocess"]["smoothing"]["iterations"] == 15
    assert config["pipelines"]["mesh_postprocess"]["plane_flattening"] == {
        "floor": True,
        "floor_mode": "planar",
        "stairs": True,
        "stairs_mode": "flatten",
        "walls": False,
        "ceiling": False,
        "semantic": {
            "enabled": True,
            "model": semantic_model,
            "camera_mode": "combined",
            "transfer_backend": "auto",
            "raycast_backend": "auto",
            "floor_veto": True,
            "ceiling_veto": True,
            "min_confidence": 0.5,
            "min_views": 2,
        },
    }
    assert not reconstruction.get("tile_simplification", {}).get("enabled", False)


def test_indoor_sample_matches_full_template_postprocess_settings():
    sample = load_config(PROJECT_ROOT / "pipeline_config.indoor.sample.yaml")
    full = load_config(PROJECT_ROOT / "docs/templates/pipeline_config.full.yaml")

    assert sample["scene"] == full["scene"]
    assert (
        sample["pipelines"]["reconstruction"].keys() == full["pipelines"]["reconstruction"].keys()
    )
    # Checkpoint keys include serialized stage settings, which distinguish ints from floats.
    assert json.dumps(sample["pipelines"]["mesh_postprocess"], sort_keys=True) == json.dumps(
        full["pipelines"]["mesh_postprocess"], sort_keys=True
    )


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


@pytest.mark.parametrize("binary", [True, False])
def test_read_gaussian_ply_accepts_opacity_linear(tmp_path, binary):
    values = np.asarray(
        [
            [1.0, 2.0, 3.0, 0.25, -2.0, -2.0, -2.0, 1.0, 0.0, 0.0, 0.0],
            [2.0, 3.0, 4.0, 0.5, -2.0, -2.0, -2.0, 1.0, 0.0, 0.0, 0.0],
            [3.0, 4.0, 5.0, 0.75, -2.0, -2.0, -2.0, 1.0, 0.0, 0.0, 0.0],
            [4.0, 5.0, 6.0, 1.0, -2.0, -2.0, -2.0, 1.0, 0.0, 0.0, 0.0],
        ],
        dtype=np.float32,
    )
    path = tmp_path / "linear.ply"
    write_gaussian_ply(path, binary=binary, values=values, opacity_property="opacity_linear")
    cloud = read_gaussian_ply(path)
    assert "opacity" not in cloud.columns
    np.testing.assert_allclose(cloud.columns["opacity_linear"], values[:, 3])
    np.testing.assert_allclose(cloud.activated_opacity(), values[:, 3])
    if binary:
        assert isinstance(cloud.columns["opacity_linear"], np.memmap)


def test_read_gaussian_ply_rejects_ply_without_opacity_property(tmp_path):
    path = tmp_path / "no-opacity.ply"
    header = (
        "ply\nformat ascii 1.0\nelement vertex 1\n"
        "property float x\nproperty float y\nproperty float z\n"
        "property float scale_0\nproperty float scale_1\nproperty float scale_2\n"
        "property float rot_0\nproperty float rot_1\nproperty float rot_2\nproperty float rot_3\n"
        "end_header\n"
    )
    path.write_bytes(header.encode("ascii") + b"0 0 0 -2 -2 -2 1 0 0 0\n")
    with pytest.raises(ValueError, match="expected 'opacity' or 'opacity_linear'"):
        read_gaussian_ply(path)


def test_support_half_extents_match_for_logit_and_linear_opacity(tmp_path):
    base = np.asarray(
        [
            [1.0, 2.0, 3.0, -8.0, -2.0, -2.0, -2.0, 1.0, 0.0, 0.0, 0.0],
            [2.0, 3.0, 4.0, 0.0, -2.0, -2.0, -2.0, 1.0, 0.0, 0.0, 0.0],
            [3.0, 4.0, 5.0, 4.0, -2.0, -2.0, -2.0, 1.0, 0.0, 0.0, 0.0],
        ],
        dtype=np.float32,
    )
    linear = base.copy()
    linear[:, 3] = stitched._sigmoid(base[:, 3])
    logit_path = tmp_path / "logit.ply"
    linear_path = tmp_path / "linear.ply"
    write_gaussian_ply(logit_path, values=base)
    write_gaussian_ply(linear_path, values=linear, opacity_property="opacity_linear")
    extents_logit, visible_logit = stitched._gaussian_support_half_extents(
        read_gaussian_ply(logit_path), None, 1.0, "Z"
    )
    extents_linear, visible_linear = stitched._gaussian_support_half_extents(
        read_gaussian_ply(linear_path), None, 1.0, "Z"
    )
    np.testing.assert_array_equal(extents_logit, extents_linear)
    np.testing.assert_array_equal(visible_logit, visible_linear)
    assert visible_logit.tolist() == [False, True, True]


def test_floater_removal_uses_scene_neighbors_and_recomputes_bounds(tmp_path):
    positions = np.asarray(
        [[0, 0, 0], [0.1, 0, 0], [0, 0.1, 0], [0.1, 0.1, 0], [5, 5, 5]],
        dtype=np.float32,
    )
    opacity_logits = np.asarray([4, 4, 4, -4, -4], dtype=np.float32)
    values = np.column_stack(
        (
            positions,
            opacity_logits,
            np.full((5, 3), -2.2),
            np.tile([1.0, 0.0, 0.0, 0.0], (5, 1)),
        )
    )
    source = tmp_path / "scene.ply"
    write_gaussian_ply(source, values=values)
    data = read_gaussian_ply(source)
    settings = sample_config()["pipelines"]["reconstruction"]
    settings["floater_removal"].update(
        {"enabled": True, "opacity_max": 0.1, "neighbor_radius_voxels": 3, "min_neighbors": 3}
    )
    settings["tsdf"]["voxel_size"] = 0.1

    retained, minimum, maximum, removed, low_opacity_count, large_scale_count = (
        stitched._filter_floater_gaussians(data, settings, 0.1)
    )

    np.testing.assert_array_equal(retained, [0, 1, 2, 3])
    np.testing.assert_array_equal(minimum, [0, 0, 0])
    np.testing.assert_allclose(maximum, [0.1, 0.1, 0])
    assert removed == 1
    assert low_opacity_count == 2
    assert large_scale_count == 0

    retained_positions = data.positions_at(retained)
    _, buckets_2d = stitched._tile_gaussian_buckets_2d(
        retained_positions[:, 0],
        retained_positions[:, 1],
        np.asarray([0.0, 0.0]),
        0.1,
        0.1,
        retained,
    )
    _, buckets_3d = stitched._tile_gaussian_buckets_3d(
        retained_positions,
        np.asarray([0.0, 0.0, 0.0]),
        np.asarray([0.1, 0.1, 0.1]),
        np.asarray([0.1, 0.1, 0.1]),
        retained,
    )
    assert all(4 not in indices for indices in (*buckets_2d.values(), *buckets_3d.values()))
    assert sum(np.count_nonzero(indices == 1) for indices in buckets_2d.values()) > 1
    assert sum(np.count_nonzero(indices == 1) for indices in buckets_3d.values()) > 1


def test_floater_removal_catches_isolated_large_gaussians_even_at_high_opacity(tmp_path):
    positions = np.asarray(
        [
            [0, 0, 0],
            [0.1, 0, 0],
            [0, 0.1, 0],
            [0.1, 0.1, 0],
            [0.2, 0, 0],
            [0.2, 0.1, 0],
            [5, 5, 5],
            [5.05, 5, 5],
        ],
        dtype=np.float32,
    )
    scales = np.full((8, 3), -2.2, dtype=np.float32)
    scales[5] = np.log(0.5)  # A broad surface splat with nearby structural support.
    scales[6:] = 1.0  # exp(1) is larger than the 4-voxel threshold for this test.
    values = np.column_stack(
        (
            positions,
            np.full(8, 4.0, dtype=np.float32),
            scales,
            np.tile([1.0, 0.0, 0.0, 0.0], (8, 1)),
        )
    )
    source = tmp_path / "scene.ply"
    write_gaussian_ply(source, values=values)
    data = read_gaussian_ply(source)
    settings = sample_config()["pipelines"]["reconstruction"]
    settings["floater_removal"]["enabled"] = True
    settings["tsdf"]["voxel_size"] = 0.1

    retained, minimum, maximum, removed, low_opacity_count, large_scale_count = (
        stitched._filter_floater_gaussians(data, settings, 0.1)
    )

    np.testing.assert_array_equal(retained, [0, 1, 2, 3, 4, 5])
    np.testing.assert_array_equal(minimum, [0, 0, 0])
    np.testing.assert_allclose(maximum, [0.2, 0.1, 0])
    assert removed == 2
    assert low_opacity_count == 0
    assert large_scale_count == 3


@pytest.mark.parametrize(
    ("support_positions", "expected_retained"),
    [
        ([[1.2000001, 0, 0], [1.21, 0, 0]], [1, 2]),
        ([[1.2, 0, 0]], None),
        ([[0.1, 0, 0], [0.2, 0, 0]], None),
    ],
)
def test_large_gaussian_support_count_includes_every_small_neighbor(
    tmp_path, support_positions, expected_retained
):
    positions = np.asarray([[0, 0, 0], *support_positions], dtype=np.float64)
    scales = np.full((len(positions), 3), -2.2, dtype=np.float64)
    scales[0] = 1.0
    values = np.column_stack(
        (
            positions,
            np.full(len(positions), 4.0),
            scales,
            np.tile([1.0, 0.0, 0.0, 0.0], (len(positions), 1)),
        )
    )
    source = tmp_path / "large-gaussian.ply"
    write_gaussian_ply(source, values=values, value_dtype=np.float64)
    data = read_gaussian_ply(source)
    settings = sample_config()["pipelines"]["reconstruction"]
    settings["floater_removal"].update(
        {
            "enabled": True,
            "low_opacity_enabled": False,
            "isolated_scale_enabled": True,
            "isolated_scale_min_neighbors": 1,
            "isolated_scale_neighbor_radius_voxels": 12.0,
        }
    )

    retained, _, _, _, _, _ = stitched._filter_floater_gaussians(data, settings, 0.1)

    if expected_retained is None:
        assert retained is None
    else:
        np.testing.assert_array_equal(retained, expected_retained)


@pytest.mark.parametrize(
    ("low_enabled", "scale_enabled", "expected_retained"),
    [
        (True, False, [0, 1, 2, 3, 5]),
        (False, True, [0, 1, 2, 3, 4]),
        (False, False, None),
    ],
)
def test_floater_removal_checks_can_be_enabled_independently(
    tmp_path, low_enabled, scale_enabled, expected_retained
):
    positions = np.asarray(
        [[0, 0, 0], [0.1, 0, 0], [0, 0.1, 0], [0.1, 0.1, 0], [5, 5, 5], [8, 8, 8]],
        dtype=np.float32,
    )
    scales = np.full((6, 3), -2.2, dtype=np.float32)
    scales[5] = 1.0
    opacity = np.asarray([4, 4, 4, 4, -4, 4], dtype=np.float32)
    values = np.column_stack(
        (
            positions,
            opacity,
            scales,
            np.tile([1.0, 0.0, 0.0, 0.0], (6, 1)),
        )
    )
    source = tmp_path / "scene.ply"
    write_gaussian_ply(source, values=values)
    data = read_gaussian_ply(source)
    settings = sample_config()["pipelines"]["reconstruction"]
    settings["floater_removal"].update(
        {
            "enabled": True,
            "low_opacity_enabled": low_enabled,
            "isolated_scale_enabled": scale_enabled,
        }
    )
    settings["tsdf"]["voxel_size"] = 0.1

    retained, _, _, removed, low_count, scale_count = stitched._filter_floater_gaussians(
        data, settings, 0.1
    )

    if expected_retained is None:
        assert retained is None
        assert removed == 0
    else:
        np.testing.assert_array_equal(retained, expected_retained)
        assert removed == 1
    assert low_count == (1 if low_enabled else 0)
    assert scale_count == (1 if scale_enabled else 0)


@pytest.mark.parametrize(
    ("positions", "opacity_logits", "message"),
    [
        ([[0, 0, 0], [5, 5, 5]], [-4, -4], "removed every Gaussian"),
        ([[1, 1, 1], [1, 1, 1]], [4, 4], "no spatial extent"),
    ],
)
def test_floater_removal_rejects_empty_or_degenerate_results(
    tmp_path, positions, opacity_logits, message
):
    positions = np.asarray(positions, dtype=np.float32)
    count = len(positions)
    values = np.column_stack(
        (
            positions,
            opacity_logits,
            np.full((count, 3), -2.2),
            np.tile([1.0, 0.0, 0.0, 0.0], (count, 1)),
        )
    )
    source = tmp_path / "scene.ply"
    write_gaussian_ply(source, values=values)
    settings = sample_config()["pipelines"]["reconstruction"]
    settings["floater_removal"]["enabled"] = True
    settings["tsdf"]["voxel_size"] = 0.1

    with pytest.raises(ValueError, match=message):
        stitched._filter_floater_gaussians(read_gaussian_ply(source), settings, 0.1)


def test_two_dimensional_buckets_match_per_tile_selection():
    x = np.asarray([-1.0, -0.6, 0.0, 0.4, 0.9, 1.2, 2.5], dtype=np.float32)
    y = np.asarray([0.0, 0.2, -0.3, 1.1, 0.8, 0.0, 2.0], dtype=np.float32)
    origin = np.asarray([-1.0, -1.0])
    size = 1.0
    overlap = 0.2
    core_counts, candidates = stitched._tile_gaussian_buckets_2d(x, y, origin, size, overlap)

    for first in range(-1, 5):
        for second in range(-1, 4):
            lower = origin + np.asarray((first, second)) * size
            upper = lower + size
            key = (first, second)
            expected_core = stitched._tile_core_count(x, y, lower, upper)
            expected_candidates = stitched._tile_gaussian_indices(x, y, lower, upper, overlap)
            assert core_counts.get(key, 0) == expected_core
            np.testing.assert_array_equal(
                candidates.get(key, np.empty(0, dtype=np.int64)), expected_candidates
            )


def test_gaussian_support_assigns_boundary_crossing_and_empty_core_tiles():
    positions = np.asarray([[0.95, 0.5, 0.5], [2.1, 0.5, 0.5]], dtype=np.float32)
    support = np.asarray([[0.1, 0.1, 0.1], [0.0, 0.0, 0.0]], dtype=np.float32)
    core_counts, candidates = stitched._tile_gaussian_buckets_2d(
        positions[:, 0],
        positions[:, 1],
        np.asarray([0.0, 0.0]),
        1.0,
        0.0,
        support_half_extents=support,
    )

    assert core_counts[(0, 0)] == 1
    assert (1, 0) not in core_counts
    np.testing.assert_array_equal(candidates[(1, 0)], [0])
    tiles = stitched._tile_grid(
        np.asarray([0.95, 0.5, 0.5]),
        np.asarray([2.1, 0.5, 0.5]),
        1.0,
        0.1,
        None,
        None,
    )
    assert (1, 0) in tiles.keys() & candidates.keys()

    core_counts, candidates = stitched._tile_gaussian_buckets_3d(
        positions,
        np.asarray([0.0, 0.0, 0.0]),
        np.asarray([1.0, 1.0, 1.0]),
        np.zeros(3),
        support_half_extents=support,
    )
    assert (1, 0, 0) not in core_counts
    np.testing.assert_array_equal(candidates[(1, 0, 0)], [0])


def test_rotated_anisotropic_support_and_opacity_culling():
    quaternion = np.asarray([[np.sqrt(0.5), 0.0, 0.0, np.sqrt(0.5)]])
    extents, eligible = stitched._covariance_support_half_extents(
        np.asarray([[2.0, 1.0, 0.5]]), quaternion, np.asarray([1.0])
    )

    np.testing.assert_allclose(extents[0], [3.33, 6.66, 1.665], atol=0.002, rtol=1e-6)
    assert eligible.tolist() == [True]
    culled_extents, eligible = stitched._covariance_support_half_extents(
        np.asarray([[2.0, 1.0, 0.5]]), quaternion, np.asarray([1.0 / 510.0])
    )
    np.testing.assert_array_equal(culled_extents, np.zeros((1, 3)))
    assert eligible.tolist() == [False]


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
    np.testing.assert_array_equal(_boundary_edges(faces), expected_boundary)

    square_faces = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int64)
    assert _boundary_loops(square_faces) == [[0, 1, 2, 3]]


def test_tile_boundary_edges_match_reference_for_packed_and_fallback_indices():
    from gs_tiled_depth.tile_mesh import _boundary_edges as tile_boundary_edges

    uint32_max = np.iinfo(np.uint32).max
    for faces in (
        np.asarray([[0, 1, 2], [2, 1, 3], [1, 2, 4], [5, 5, 6]], dtype=np.int64),
        np.asarray(
            [
                [uint32_max + 1, uint32_max + 2, uint32_max + 3],
                [uint32_max + 3, uint32_max + 2, uint32_max + 4],
            ],
            dtype=np.int64,
        ),
    ):
        edges = np.sort(
            np.concatenate((faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]])),
            axis=1,
        )
        unique, counts = np.unique(edges, return_counts=True, axis=0)
        expected_boundary = unique[counts == 1]
        expected_topology = {
            "boundary_edges": int(np.count_nonzero(counts == 1)),
            "non_manifold_edges": int(np.count_nonzero(counts >= 3)),
        }

        boundary, topology = tile_boundary_edges(faces, return_topology=True)

        np.testing.assert_array_equal(boundary, expected_boundary)
        assert topology == expected_topology


def test_unique_face_indices_keep_first_occurrence_in_original_order(monkeypatch):
    from gs_tiled_depth import tile_mesh
    from gs_tiled_depth.tile_mesh import _unique_face_indices, _unique_faces

    monkeypatch.setattr(tile_mesh, "_FACE_VALIDATION_BATCH_SIZE", 2)
    faces = np.asarray([[2, 0, 1], [4, 3, 5], [1, 2, 0], [6, 7, 8]], dtype=np.int32)

    indices = _unique_face_indices(faces)

    np.testing.assert_array_equal(indices, [0, 1, 3])
    unique = _unique_faces(faces.copy())
    np.testing.assert_array_equal(unique, faces[indices])
    assert unique.dtype == np.int32


def test_mesh_topology_counts_open_closed_and_non_manifold_edges():
    open_square = np.asarray([[0, 1, 2], [0, 2, 3]], dtype=np.int64)
    assert edge_topology_counts(open_square, 4) == {
        "boundary_edges": 4,
        "non_manifold_edges": 0,
    }
    assert edge_topology_counts(trimesh.creation.box().faces, 8) == {
        "boundary_edges": 0,
        "non_manifold_edges": 0,
    }

    three_faces_on_edge = np.asarray([[0, 1, 2], [1, 0, 3], [0, 1, 4], [5, 6, 7]], dtype=np.int64)
    assert edge_topology_counts(three_faces_on_edge, 8) == {
        "boundary_edges": 9,
        "non_manifold_edges": 1,
    }


def test_pipeline_records_topology_after_stages_and_reuses_noop_counts():
    mesh = trimesh.creation.box()
    mesh.update_faces(np.arange(len(mesh.faces) - 1))
    config = sample_config()
    stages = config["pipelines"]["mesh_postprocess"]
    stages["cleaning"].update(
        {"enabled": True, "min_component_area": 0.0, "min_triangle_area": 0.0}
    )
    stages["hole_filling"].update({"enabled": True, "max_boundary_edges": 8, "max_diameter": 2.0})
    stages["smoothing"]["enabled"] = False
    stages["simplification"]["enabled"] = False
    topology = {"stitched": edge_topology_counts(mesh.faces, len(mesh.vertices))}

    result = apply_pipeline(mesh, config, stage_topology=topology)

    assert topology["stitched"]["boundary_edges"] == 3
    assert topology["cleaning"] == topology["stitched"]
    assert topology["hole_filling"]["boundary_edges"] == 0
    assert edge_topology_counts(result.faces, len(result.vertices)) == topology["hole_filling"]


@pytest.mark.parametrize("replace_faces", [False, True])
def test_pipeline_reuses_topology_until_flattening_changes_connectivity(monkeypatch, replace_faces):
    from gs_tiled_depth import meshops

    mesh = trimesh.creation.icosphere(subdivisions=1)
    config = sample_config()
    stages = config["pipelines"]["mesh_postprocess"]
    for name in ("cleaning", "hole_filling", "simplification"):
        stages[name]["enabled"] = False
    stages["smoothing"].update(enabled=True, iterations=1)
    stages["plane_flattening"]["ceiling"] = True
    topology = {"stitched": edge_topology_counts(mesh.faces, len(mesh.vertices))}
    counted = []

    def flatten(result, *_args, **_kwargs):
        result.vertices = result.vertices + [0, 1, 0]
        if replace_faces:
            faces = result.faces.copy()
            faces[0] = faces[1]
            result.faces = faces
        return result

    def count(faces, vertex_count):
        counted.append(len(faces))
        return edge_topology_counts(faces, vertex_count)

    monkeypatch.setattr(meshops, "flatten_mesh_planes", flatten)
    monkeypatch.setattr(meshops, "edge_topology_counts", count)
    result = apply_pipeline(mesh, config, stage_topology=topology, log=lambda _: None)

    assert topology["smoothing"] is topology["stitched"]
    assert topology["plane_flattening"] == edge_topology_counts(result.faces, len(result.vertices))
    assert counted == ([len(result.faces)] if replace_faces else [])


def test_packed_face_deduplication_keeps_first_occurrence():
    faces = np.array([[2, 0, 1], [3, 4, 5], [1, 2, 0], [0, 1, 2]], dtype=np.int64)
    keep = _unique_face_keep_mask(faces, 6)
    np.testing.assert_array_equal(np.flatnonzero(keep), [0, 1])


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


@pytest.mark.parametrize("target", [None, "same", "larger"])
@pytest.mark.parametrize("file_backed", [False, True])
def test_simplification_keeps_mesh_when_target_reaches_input_face_count(
    tmp_path, target, file_backed
):
    mesh = trimesh.creation.icosphere(subdivisions=2)
    original_vertices = mesh.vertices.copy()
    original_faces = mesh.faces.copy()
    settings = {"target_face_ratio": 1.0, "target_face_count": None}
    if target == "same":
        settings["target_face_ratio"] = 0.5
        settings["target_face_count"] = len(mesh.faces)
    elif target == "larger":
        settings["target_face_ratio"] = 0.5
        settings["target_face_count"] = len(mesh.faces) + 1
    scratch_dir = tmp_path / "scratch" if file_backed else None

    result = simplify_mesh(mesh, settings, scratch_dir=scratch_dir, log=lambda _: None)

    assert result is mesh
    np.testing.assert_array_equal(result.vertices, original_vertices)
    np.testing.assert_array_equal(result.faces, original_faces)
    if scratch_dir is not None:
        assert not scratch_dir.exists()


def test_disk_backed_simplification_matches_in_memory_output(tmp_path):
    mesh = trimesh.creation.icosphere(subdivisions=2)
    settings = {"target_face_ratio": 0.5, "target_face_count": None}
    expected = simplify_mesh(mesh.copy(), settings)
    actual = simplify_mesh(mesh.copy(), settings, scratch_dir=tmp_path, log=lambda _: None)

    np.testing.assert_array_equal(actual.vertices, expected.vertices)
    np.testing.assert_array_equal(actual.faces, expected.faces)
    assert not list(tmp_path.glob(".simplification-input-*"))


def test_disk_backed_simplification_cleans_up_partial_scratch(tmp_path, monkeypatch):
    from gs_tiled_depth import mesh_simplification

    mesh = trimesh.creation.icosphere(subdivisions=2)
    settings = {"target_face_ratio": 0.5, "target_face_count": None}
    copy_array = mesh_simplification._copy_array_to_memmap

    def write_array(source, path, dtype):
        if path.name == "faces.npy":
            raise OSError("scratch write failed")
        return copy_array(source, path, dtype)

    monkeypatch.setattr(mesh_simplification, "_copy_array_to_memmap", write_array)
    with pytest.raises(OSError, match="scratch write failed"):
        simplify_mesh(mesh, settings, scratch_dir=tmp_path, log=lambda _: None)

    assert len(mesh.faces) > 0
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize(
    ("indices", "dtype"),
    [
        ([-(2**31), 2**31 - 1], np.int32),
        ([-(2**31) - 1, 0], np.int64),
        ([0, 2**31], np.int64),
    ],
)
def test_simplification_scratch_face_dtype_guards_narrowing(indices, dtype):
    from gs_tiled_depth.mesh_simplification import _scratch_face_dtype

    assert _scratch_face_dtype(np.array(indices, dtype=np.int64)) == np.dtype(dtype)


def test_apply_pipeline_releases_owned_mesh_after_stage_replaces_it(monkeypatch):
    import weakref

    from gs_tiled_depth import meshops

    config = sample_config()
    stages = config["pipelines"]["mesh_postprocess"]
    for name, stage in stages.items():
        if isinstance(stage, dict) and "enabled" in stage:
            stage["enabled"] = name == "cleaning"

    mesh = trimesh.creation.icosphere(subdivisions=1)
    original_mesh = weakref.ref(mesh)
    owner = [mesh]
    del mesh

    def replace_mesh(source, settings, *, consume_input=False, log=None):
        assert len(source.faces) > 0
        return trimesh.creation.box()

    monkeypatch.setattr(meshops, "clean_mesh", replace_mesh)
    result = meshops.apply_pipeline(
        None,
        config,
        log=lambda _: None,
        mesh_source=owner.pop,
    )

    assert len(result.faces) == 12
    assert owner == []
    assert original_mesh() is None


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
    assert not list(tmp_path.glob(".simplified.ply.scratch-*"))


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
    # Keep both Taubin steps above the smoothing guard's minimum area.
    settings = {"iterations": 1, "lambda": 0.35, "mu": -0.53, "preserve_boundary": False}
    for coefficient in (settings["lambda"], settings["mu"]):
        average = reference_adjacency @ reference_vertices / np.maximum(degrees[:, None], 1.0)
        reference_vertices += coefficient * (average - reference_vertices)

    result = smooth_mesh(mesh, settings)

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


@pytest.mark.parametrize("command", ["reconstruct", "clean"])
def test_cli_requires_explicit_config(command):
    with pytest.raises(SystemExit, match="2"):
        main([command, "input.ply", "--output", "output.usdc"])


def test_cli_progress_is_rate_limited_and_stays_on_one_line(monkeypatch, capsys):
    ticks = iter([0.0, 5.0, 15.0, 16.0, 30.0])
    monkeypatch.setattr(console, "monotonic", lambda: next(ticks))
    progress = console.Progress("[semantic]")
    for index in range(1, 5):
        progress.update(index, 4, detail="views")
    console.log("scene\nname\r\x1b.usdc")

    lines = capsys.readouterr().out.splitlines()
    assert [line.split("] ", 1)[1] for line in lines] == [
        "[semantic] views 2/4 elapsed=15.0s",
        "[semantic] views 4/4 elapsed=30.0s",
        r"scene\nname\r\x1b.usdc",
    ]


def test_cli_progress_reports_during_blocking_work(monkeypatch):
    monkeypatch.setattr(console, "_PROGRESS_INTERVAL_SECONDS", 0.01)
    reported = Event()
    messages = []

    def emit(message):
        messages.append(message)
        reported.set()

    progress = console.Progress("[gsplat]", emit=emit)
    with progress.waiting("waiting for CUDA extension"):
        assert reported.wait(2)
    assert messages[0].startswith("[gsplat] waiting for CUDA extension elapsed=")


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
                str(PROJECT_ROOT / "pipeline_config.outdoor.sample.yaml"),
                "--output",
                str(output),
            ]
        )
        == 0
    )
    assert usd_scene_settings(output) == {"up_axis": "Z", "meters_per_unit": 0.01}


def test_cli_flattens_existing_usd_mesh_and_records_surface_metrics(tmp_path):
    pytest.importorskip("pxr")

    config = sample_config()
    config["pipelines"]["mesh_postprocess"]["plane_flattening"] = {
        "floor": True,
        "walls": False,
        "ceiling": False,
    }
    config_path = tmp_path / "flatten.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    source = tmp_path / "bumpy-floor.usdc"
    x, z = np.meshgrid(np.linspace(-1, 1, 15), np.linspace(-1, 1, 15))
    y = 0.03 * np.sin(x * np.pi) * np.sin(z * np.pi)
    vertices = np.column_stack((x.ravel(), y.ravel(), z.ravel()))
    faces = []
    for row in range(14):
        for column in range(14):
            first = row * 15 + column
            faces.extend(([first, first + 15, first + 1], [first + 1, first + 15, first + 16]))
    save_mesh(
        trimesh.Trimesh(vertices=vertices, faces=faces, process=False), source, config, up_axis="Y"
    )
    output = tmp_path / "flat.usdc"
    assert (
        main(["flatten-planes", str(source), "--config", str(config_path), "--output", str(output)])
        == 0
    )
    assert output.is_file()
    before = load_mesh(source)
    after = load_mesh(output)
    assert not np.array_equal(before.vertices, after.vertices)


def test_cli_postprocess_requires_separate_output_and_refuses_overwrite(tmp_path):
    config = PROJECT_ROOT / "pipeline_config.outdoor.sample.yaml"
    source = tmp_path / "input.ply"
    mesh = trimesh.creation.box()
    mesh.export(source)
    output = tmp_path / "output.ply"
    assert main(["clean", str(source), "--config", str(config), "--output", str(output)]) == 0
    assert output.exists()
    assert main(["clean", str(source), "--config", str(config), "--output", str(output)]) == 2


def test_gaussian_rotation_is_converted_with_the_input_up_axis():
    from scipy.spatial.transform import Rotation

    from gs_tiled_depth.stitched import _UP_Y_TO_Z, _transformed_quaternions

    source_quaternion = np.asarray([0.5, 0.5, 0.5, 0.5])
    data = SimpleNamespace(
        columns={f"rot_{axis}": np.asarray([source_quaternion[axis]]) for axis in range(4)}
    )
    indices = np.asarray([0])
    y_up_quaternion = _transformed_quaternions(data, indices, "Y")[0]
    z_up_quaternion = _transformed_quaternions(data, indices, "Z")[0]

    source_rotation = Rotation.from_quat(source_quaternion[[1, 2, 3, 0]]).as_matrix()
    y_up_rotation = Rotation.from_quat(y_up_quaternion[[1, 2, 3, 0]]).as_matrix()
    z_up_rotation = Rotation.from_quat(z_up_quaternion[[1, 2, 3, 0]]).as_matrix()
    assert np.allclose(y_up_rotation, _UP_Y_TO_Z @ source_rotation)
    assert np.allclose(z_up_rotation, source_rotation)


@pytest.mark.parametrize(
    ("up_axis", "tiling_mode"),
    [("Y", "2d"), ("Z", "2d"), ("Y", "3d"), ("Z", "3d")],
)
def test_stitched_cli_restores_input_up_axis_and_separates_checkpoints(
    tmp_path, monkeypatch, capsys, up_axis, tiling_mode
):
    from gs_tiled_depth import stitched

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(torch.cuda, "set_device", lambda device: None)
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda device=None: None)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda device=None: 0)
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: False)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    render_calls = []

    def fake_render(data, indices, *args, **kwargs):
        render_calls.append(args[-3])
        vertices = np.asarray(
            [[-0.5, -0.5, -0.5], [0.5, -0.5, 0.5], [-0.5, 0.5, 0.5]],
            dtype=np.float64,
        )
        return vertices, np.asarray([[0, 1, 2]], dtype=np.int64), 3

    monkeypatch.setattr(stitched, "_render_tile_mesh", fake_render)

    source = tmp_path / "scene.ply"
    source_origin = np.asarray([1_000_000.125, -2_000_000.25, 3_000_000.5], dtype=np.float64)
    z_up_positions = source_origin + np.asarray(
        [[10, 20, 30], [12, 20, 30], [10, 24, 30], [10, 20, 35]], dtype=np.float64
    )
    if up_axis == "Y":
        positions = z_up_positions @ stitched._UP_Y_TO_Z
    else:
        positions = z_up_positions
    count = len(positions)
    values = np.column_stack(
        (
            positions,
            np.full(count, 4.0),
            np.full((count, 3), -2.2),
            np.tile([1.0, 0.0, 0.0, 0.0], (count, 1)),
        )
    ).astype("<f8")
    header = (
        "ply\nformat binary_little_endian 1.0\n"
        f"element vertex {count}\n"
        "property double x\nproperty double y\nproperty double z\nproperty double opacity\n"
        "property double scale_0\nproperty double scale_1\nproperty double scale_2\n"
        "property double rot_0\nproperty double rot_1\nproperty double rot_2\nproperty double rot_3\n"
        "end_header\n"
    )
    source.write_bytes(header.encode() + values.tobytes())

    config = sample_config()
    config["pipelines"]["reconstruction"]["virtual_depth"]["median_backend"] = "torch"
    config["scene"].update({"up_axis": up_axis, "meters_per_unit": 0.01})
    config["output"]["up_axis"] = up_axis
    reconstruction = config["pipelines"]["reconstruction"]
    reconstruction["floater_removal"]["enabled"] = False
    reconstruction["tiling"].update({"tile_size": 100.0, "overlap": 0.0})
    reconstruction["tiling"]["mode"] = tiling_mode
    if tiling_mode == "3d":
        reconstruction["tiling"]["vertical_tile_size"] = 100.0
    for stage in config["pipelines"]["mesh_postprocess"].values():
        if "enabled" in stage:
            stage["enabled"] = False
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    output = tmp_path / "mesh.usdc"
    report_path = tmp_path / "report.json"
    checkpoint_dir = tmp_path / "checkpoints"

    assert (
        main(
            [
                "reconstruct",
                str(source),
                "--config",
                str(config_path),
                "--output",
                str(output),
                "--device",
                "cuda:0",
                "--work-dir",
                str(checkpoint_dir),
                "--report",
                str(report_path),
                "--profile",
            ]
        )
        == 0
    )

    mesh = load_mesh(output)
    expected_center = (z_up_positions.min(axis=0) + z_up_positions.max(axis=0)) / 2
    if up_axis == "Y":
        expected_center = expected_center @ stitched._UP_Y_TO_Z
    np.testing.assert_allclose(mesh.bounds.mean(axis=0), expected_center, rtol=0.0, atol=1e-5)
    np.testing.assert_allclose(mesh.extents, np.full(3, 2.5), rtol=0.0, atol=1e-6)
    assert usd_scene_settings(output) == {"up_axis": up_axis, "meters_per_unit": 0.01}
    assert render_calls and set(render_calls) == {up_axis}
    first_render_count = len(render_calls)
    report = yaml.safe_load(report_path.read_text(encoding="utf-8"))
    stdout = capsys.readouterr().out.splitlines()
    assert any(f"[tile 1/{report['tile_count']} " in line and "elapsed=" in line for line in stdout)
    assert any("[input] loaded 4 Gaussians" in line for line in stdout)
    assert report["tiling_mode"] == tiling_mode
    assert report["input_gaussians"] == count
    assert report["low_opacity_gaussians"] is None
    assert report["mesh_postprocess_settings"] == config["pipelines"]["mesh_postprocess"]
    assert set(report["mesh_topology"]) == {"stitched", "plane_flattening", "final"}
    assert report["mesh_topology"]["stitched"] == report["mesh_topology"]["final"]
    assert len(report["tiles"][0]["tile"]) == (3 if tiling_mode == "3d" else 2)
    assert report["gpu_peak_memory_bytes"] == 0
    assert report["tiles"][0]["gpu_peak_memory_scope"] == "tile"
    assert report["tiles"][0]["gpu_peak_memory_bytes"] == 0
    assert report["tiles"][0]["historical_gpu_peak_memory_bytes"] is None
    assert report["profile"]["enabled"] is True
    assert "tile_depth_generation" in report["profile"]["stage_metrics"]
    assert report["profile"]["checkpoint_reuse"] == {"tiles": 0, "stitched_mesh": False}
    assert Path(report["profile"]["timeline_path"]).is_file()

    stitched_checkpoint = next(checkpoint_dir.rglob("stitched.npz"))
    with np.load(stitched_checkpoint, allow_pickle=False) as archive:
        cached_vertices = archive["vertices"].copy()
        cached_faces = archive["faces"].copy()
        cache_key = archive["cache_key"].copy()
        metadata = json.loads(str(archive["metadata"].item()))
    metadata.pop("mesh_topology")
    np.savez(
        stitched_checkpoint,
        vertices=cached_vertices,
        faces=cached_faces,
        cache_key=cache_key,
        metadata=np.asarray(json.dumps(metadata, ensure_ascii=False)),
    )

    cached_report_path = tmp_path / "cached-report.json"
    assert (
        main(
            [
                "reconstruct",
                str(source),
                "--config",
                str(config_path),
                "--output",
                str(tmp_path / "cached.usdc"),
                "--device",
                "cuda:0",
                "--work-dir",
                str(checkpoint_dir),
                "--report",
                str(cached_report_path),
                "--profile",
            ]
        )
        == 0
    )
    cached_report = yaml.safe_load(cached_report_path.read_text(encoding="utf-8"))
    assert cached_report["checkpoint_reused_tiles"] == cached_report["tile_count"]
    assert cached_report["stitched_checkpoint_reused"] is True
    assert cached_report["profile"]["checkpoint_reuse"] == {
        "tiles": cached_report["tile_count"],
        "stitched_mesh": True,
    }
    assert cached_report["mesh_topology"] == report["mesh_topology"]
    assert cached_report["gpu_peak_memory_bytes"] == 0
    assert cached_report["tiles"][0]["gpu_peak_memory_bytes"] is None
    assert cached_report["tiles"][0]["historical_gpu_peak_memory_bytes"] == 0
    assert cached_report["tiles"][0]["historical_gpu_peak_memory_scope"] == "tile"
    assert len(render_calls) == first_render_count
    stdout = capsys.readouterr().out
    assert f"[tile 1/{cached_report['tile_count']} " in stdout
    assert "checkpoint reused" in stdout

    if up_axis == "Y" and tiling_mode == "2d":
        virtual_depth = reconstruction["virtual_depth"]
        virtual_depth["save_maps"] = True
        with pytest.raises(ValueError, match="fresh work directory"):
            stitched._reconstruct_stitched(
                source,
                tmp_path / "capture.usdc",
                config,
                "cuda:0",
                checkpoint_dir,
                None,
                False,
                None,
            )
        artifact_dir = tmp_path / "capture_artifacts"
        artifact_dir.mkdir()
        with pytest.raises(ValueError, match="artifact directory already exists"):
            stitched._reconstruct_stitched(
                source,
                tmp_path / "capture.usdc",
                config,
                "cuda:0",
                tmp_path / "fresh-checkpoints",
                None,
                False,
                None,
            )
        assert len(render_calls) == first_render_count
        virtual_depth.pop("save_maps")

    floater = config["pipelines"]["reconstruction"]["floater_removal"]
    floater["enabled"] = True
    floater_call_count = len(render_calls)
    for radius in (3.0, 4.0):
        floater["neighbor_radius_voxels"] = radius
        config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
        output_path = tmp_path / f"floater-{radius}.usdc"
        report_path = tmp_path / f"floater-{radius}.json"
        assert (
            main(
                [
                    "reconstruct",
                    str(source),
                    "--config",
                    str(config_path),
                    "--output",
                    str(output_path),
                    "--device",
                    "cuda:0",
                    "--work-dir",
                    str(checkpoint_dir),
                    "--report",
                    str(report_path),
                ]
            )
            == 0
        )
        report = yaml.safe_load(report_path.read_text(encoding="utf-8"))
        assert report["removed_gaussians"] == 0
        assert report["low_opacity_gaussians"] == 0
        assert report["retained_gaussians"] == count
        assert report["reconstruction_settings"]["floater_removal"]["algorithm"] == 6
        assert report["reconstruction_settings"]["tsdf_projection_algorithm"] == 2
        assert report["reconstruction_settings"]["seam_algorithm"] == 7
        settings = json.dumps(report["reconstruction_settings"], sort_keys=True).encode()
        assert (checkpoint_dir / hashlib.sha256(settings).hexdigest() / "stitched.npz").is_file()
    assert len(render_calls) > floater_call_count
    assert len(render_calls) > floater_call_count + 1

    other_axis = "Z" if up_axis == "Y" else "Y"
    first_render_count = len(render_calls)
    config["scene"]["up_axis"] = other_axis
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    assert (
        main(
            [
                "reconstruct",
                str(source),
                "--config",
                str(config_path),
                "--output",
                str(tmp_path / "other-axis.usdc"),
                "--device",
                "cuda:0",
                "--work-dir",
                str(checkpoint_dir),
            ]
        )
        == 0
    )
    assert len(render_calls) > first_render_count
    assert set(render_calls[first_render_count:]) == {other_axis}


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA is required for virtual-depth rendering"
)
@pytest.mark.parametrize("depth_method", ["expected", "median"])
def test_small_cuda_stitched_reconstruction_preserves_source_coordinate_frame(
    tmp_path, depth_method
):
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
    config = yaml.safe_load((PROJECT_ROOT / "pipeline_config.outdoor.sample.yaml").read_text())
    config["scene"]["up_axis"] = "Z"
    config["pipelines"]["mesh_postprocess"]["plane_flattening"]["stairs"] = False
    config["pipelines"]["mesh_postprocess"]["plane_flattening"]["semantic"]["enabled"] = False
    reconstruction_config = config["pipelines"]["reconstruction"]
    reconstruction_config["tiling"].update({"tile_size": 4.0, "overlap": 0.5})
    reconstruction_config["virtual_depth"].update(
        {
            "method": depth_method,
            "views": 4,
            "resolution": [32, 32],
        }
    )
    reconstruction_config["tsdf"].update(
        {
            "voxel_size": 0.15,
            "truncation_voxels": 4.0,
        }
    )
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
    result = stitched.reconstruct_stitched(
        source,
        output,
        load_config(config_path),
        device_name=test_device,
        work_dir=tmp_path / "checkpoints",
        report_path=tmp_path / "report.json",
    )
    assert result["output_faces"] > 0
    assert (tmp_path / "report.json").exists()
    produced = load_mesh(output)
    assert produced.bounds.min() >= -1.5
    assert produced.bounds.max() <= 1.5
    edge_counts = np.bincount(produced.edges_unique_inverse)
    boundary_edges = produced.edges_unique[edge_counts == 1]
    boundary_vertices = produced.vertices[boundary_edges]
    for axis in (0, 1):
        on_tile_plane = np.all(np.abs(boundary_vertices[:, :, axis]) < 1e-5, axis=1)
        assert not on_tile_plane.any()


def test_merge_cli_combines_splats_and_mesh_into_self_contained_usdc(tmp_path):
    pytest.importorskip("pxr")
    pytest.importorskip("usd_convert_gsplat")
    from pxr import Usd, UsdGeom

    config = sample_config()
    ply_path = tmp_path / "scene.ply"
    write_gaussian_ply(ply_path)
    mesh_path = tmp_path / "scene.usdc"
    save_mesh(trimesh.creation.box(), mesh_path, config, up_axis="Y")

    argv = [
        "merge",
        str(ply_path),
        str(mesh_path),
        "--ply-up-axis=Y",
        "--output",
        str(tmp_path / "merged"),
    ]
    assert main(argv) == 0
    output = tmp_path / "merged.usdc"
    assert output.is_file()

    stage = Usd.Stage.Open(str(output))
    assert stage.GetDefaultPrim().GetPath() == "/World"
    assert UsdGeom.GetStageUpAxis(stage) == "Z"
    assert UsdGeom.GetStageMetersPerUnit(stage) == config["scene"]["meters_per_unit"]
    ops = UsdGeom.Xform(stage.GetPrimAtPath("/World")).GetOrderedXformOps()
    assert [op.Get() for op in ops if op.GetOpName().endswith("rotateX")] == [90.0]
    splat_prim = stage.GetPrimAtPath("/World/GaussianSplats")
    assert splat_prim.GetTypeName() == "ParticleField3DGaussianSplat"
    assert len(splat_prim.GetAttribute("positions").Get()) == 4
    assert stage.GetPrimAtPath("/World/Mesh/Mesh").IsA(UsdGeom.Mesh)

    ply_path.unlink()
    mesh_path.unlink()
    reopened = Usd.Stage.Open(str(output))
    assert reopened.GetPrimAtPath("/World/GaussianSplats").IsValid()


def test_merge_cli_preserves_up_axis_and_skips_rotation_when_axes_match(tmp_path):
    pytest.importorskip("pxr")
    pytest.importorskip("usd_convert_gsplat")
    from pxr import Usd, UsdGeom

    config = sample_config()
    ply_path = tmp_path / "scene.ply"
    write_gaussian_ply(ply_path)
    mesh_path = tmp_path / "scene.usdc"
    save_mesh(trimesh.creation.box(), mesh_path, config, up_axis="Y")
    output = tmp_path / "merged.usdc"

    argv = [
        "merge",
        str(ply_path),
        str(mesh_path),
        "--ply-up-axis=Y",
        "--output",
        str(output),
        "--output-up-axis",
        "Y",
    ]
    assert main(argv) == 0

    stage = Usd.Stage.Open(str(output))
    assert UsdGeom.GetStageUpAxis(stage) == "Y"
    ops = UsdGeom.Xform(stage.GetPrimAtPath("/World")).GetOrderedXformOps()
    assert not ops
    assert stage.GetPrimAtPath("/World/GaussianSplats").IsValid()


@pytest.mark.parametrize(
    "case",
    ["output-usdz", "output-equals-mesh", "missing-ply", "mesh-ply-extension"],
)
def test_merge_cli_rejects_invalid_arguments(tmp_path, case):
    pytest.importorskip("pxr")
    pytest.importorskip("usd_convert_gsplat")
    config = sample_config()
    ply_path = tmp_path / "scene.ply"
    write_gaussian_ply(ply_path)
    mesh_path = tmp_path / "scene.usdc"
    save_mesh(trimesh.creation.box(), mesh_path, config, up_axis="Y")
    output = tmp_path / "merged.usdc"

    argv = [
        "merge",
        str(ply_path),
        str(mesh_path),
        "--ply-up-axis=Y",
        "--output",
        str(output),
    ]
    if case == "output-usdz":
        argv[-1] = str(tmp_path / "merged.usdz")
    elif case == "output-equals-mesh":
        argv[-1] = str(mesh_path)
    elif case == "missing-ply":
        argv[1] = str(tmp_path / "missing.ply")
    elif case == "mesh-ply-extension":
        argv[2] = str(ply_path)

    assert main(argv) == 2
    assert not output.exists()
    if case == "output-usdz":
        assert not (tmp_path / "merged.usdz").exists()


def test_merge_cli_refuses_existing_output_and_overwrites_with_flag(tmp_path):
    pytest.importorskip("pxr")
    pytest.importorskip("usd_convert_gsplat")
    config = sample_config()
    ply_path = tmp_path / "scene.ply"
    write_gaussian_ply(ply_path)
    mesh_path = tmp_path / "scene.usdc"
    save_mesh(trimesh.creation.box(), mesh_path, config, up_axis="Y")
    output = tmp_path / "merged.usdc"
    argv = [
        "merge",
        str(ply_path),
        str(mesh_path),
        "--ply-up-axis=Y",
        "--output",
        str(output),
    ]

    assert main(argv) == 0
    original = output.read_bytes()
    assert main(argv) == 2
    assert output.read_bytes() == original
    assert main([*argv, "--overwrite"]) == 0


def test_merge_rejects_mesh_usd_without_stage_metadata(tmp_path):
    pytest.importorskip("pxr")
    from pxr import Usd, UsdGeom

    ply_path = tmp_path / "scene.ply"
    write_gaussian_ply(ply_path)
    mesh_path = tmp_path / "bare.usdc"
    stage = Usd.Stage.CreateNew(str(mesh_path))
    UsdGeom.Xform.Define(stage, "/Root")
    stage.SetDefaultPrim(stage.GetPrimAtPath("/Root"))
    stage.GetRootLayer().Save()

    with pytest.raises(ValueError, match="metadata is missing upAxis"):
        merge_splat_mesh(ply_path, mesh_path, tmp_path / "merged.usdc", ply_up_axis="Y")


@pytest.mark.parametrize("layout", ["sibling_only", "empty_xform"])
def test_merge_cli_rejects_meshless_selected_prim_before_conversion(
    tmp_path, monkeypatch, capsys, layout
):
    pytest.importorskip("pxr")
    import usd_convert_gsplat
    from pxr import Gf, Usd, UsdGeom

    ply_path = tmp_path / "scene.ply"
    write_gaussian_ply(ply_path)
    mesh_path = tmp_path / f"{layout}.usdc"
    stage = Usd.Stage.CreateNew(str(mesh_path))
    UsdGeom.SetStageUpAxis(stage, "Y")
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    root = UsdGeom.Xform.Define(stage, "/Root")
    stage.SetDefaultPrim(root.GetPrim())
    if layout == "sibling_only":
        sib = UsdGeom.Mesh.Define(stage, "/Geometry")
        sib.CreatePointsAttr([Gf.Vec3f(0, 0, 0), Gf.Vec3f(1, 0, 0), Gf.Vec3f(0, 1, 0)])
        sib.CreateFaceVertexCountsAttr([3])
        sib.CreateFaceVertexIndicesAttr([0, 1, 2])
    stage.GetRootLayer().Save()

    called = False

    def fail_if_called(*_args, **_kwargs):
        nonlocal called
        called = True
        raise AssertionError("convertPlyUSD must not be called")

    monkeypatch.setattr(usd_convert_gsplat, "convertPlyUSD", fail_if_called)

    output = tmp_path / "merged.usdc"
    argv = [
        "merge",
        str(ply_path),
        str(mesh_path),
        "--ply-up-axis=Y",
        "--output",
        str(output),
    ]
    assert main(argv) == 2
    err = capsys.readouterr().err
    assert str(mesh_path) in err
    assert "/Root" in err
    assert "UsdGeom.Mesh" in err
    assert not called
    assert not output.exists()

    sentinel = b"preserve-existing-output"
    output.write_bytes(sentinel)
    assert main([*argv, "--overwrite"]) == 2
    assert not called
    assert output.read_bytes() == sentinel


def test_merge_cli_accepts_mesh_as_default_prim(tmp_path):
    pytest.importorskip("pxr")
    pytest.importorskip("usd_convert_gsplat")
    from pxr import Gf, Usd, UsdGeom

    ply_path = tmp_path / "scene.ply"
    write_gaussian_ply(ply_path)
    mesh_path = tmp_path / "direct_mesh.usdc"
    stage = Usd.Stage.CreateNew(str(mesh_path))
    UsdGeom.SetStageUpAxis(stage, "Y")
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    m = UsdGeom.Mesh.Define(stage, "/DirectMesh")
    m.CreatePointsAttr([Gf.Vec3f(0, 0, 0), Gf.Vec3f(1, 0, 0), Gf.Vec3f(0, 1, 0)])
    m.CreateFaceVertexCountsAttr([3])
    m.CreateFaceVertexIndicesAttr([0, 1, 2])
    stage.SetDefaultPrim(m.GetPrim())
    stage.GetRootLayer().Save()

    output = tmp_path / "merged.usdc"
    assert (
        main(
            [
                "merge",
                str(ply_path),
                str(mesh_path),
                "--ply-up-axis=Y",
                "--output",
                str(output),
            ]
        )
        == 0
    )
    reopened = Usd.Stage.Open(str(output))
    assert reopened.GetPrimAtPath("/World/Mesh").IsA(UsdGeom.Mesh)
    assert reopened.GetPrimAtPath("/World/GaussianSplats").IsValid()


@pytest.mark.parametrize("alias_kind", ["direct", "symlink", "hardlink"])
def test_report_path_collision_protects_files(tmp_path, monkeypatch, alias_kind):
    from gs_tiled_depth import local_shrinkwrap, meshio

    cfg_path = PROJECT_ROOT / "pipeline_config.outdoor.sample.yaml"
    cfg = sample_config()
    input_usd = tmp_path / "input.usdc"
    save_mesh(trimesh.creation.box(), input_usd, cfg)
    input_bytes = input_usd.read_bytes()
    output_usd = tmp_path / "output.usdc"
    save_mesh(trimesh.creation.box(), output_usd, cfg)
    output_bytes = output_usd.read_bytes()
    source_ply = tmp_path / "source.ply"
    write_gaussian_ply(source_ply)
    source_bytes = source_ply.read_bytes()

    def make_alias(target: Path, name: str) -> Path:
        if alias_kind == "direct":
            return target
        alias = tmp_path / name
        if alias_kind == "symlink":
            alias.symlink_to(target)
        else:
            os.link(target, alias)
        return alias

    # validate-topology: input alias & output alias
    assert (
        main(
            [
                "validate-topology",
                str(input_usd),
                "--config",
                str(cfg_path),
                "--report",
                str(make_alias(input_usd, "vt_in.json")),
            ]
        )
        == 2
    )
    assert input_usd.read_bytes() == input_bytes
    assert (
        main(
            [
                "validate-topology",
                str(input_usd),
                "--config",
                str(cfg_path),
                "--output",
                str(output_usd),
                "--overwrite",
                "--report",
                str(make_alias(output_usd, "vt_out.json")),
            ]
        )
        == 2
    )
    assert output_usd.read_bytes() == output_bytes

    # shrinkwrap: input, output, and --source alias
    monkeypatch.setattr(local_shrinkwrap, "shrinkwrap_mesh", lambda m, *_a, **_kw: m)
    for target, label in (
        (input_usd, "sw_in.json"),
        (output_usd, "sw_out.json"),
        (source_ply, "sw_src.json"),
    ):
        assert (
            main(
                [
                    "shrinkwrap",
                    str(input_usd),
                    "--source",
                    str(source_ply),
                    "--config",
                    str(cfg_path),
                    "--output",
                    str(output_usd),
                    "--overwrite",
                    "--report",
                    str(make_alias(target, label)),
                ]
            )
            == 2
        )
    assert input_usd.read_bytes() == input_bytes
    assert output_usd.read_bytes() == output_bytes
    assert source_ply.read_bytes() == source_bytes

    # reconstruct: input and output alias rejected before processing
    with pytest.raises(ValueError, match="report path must differ"):
        stitched._prepare_stitched_run(
            source_ply,
            output_usd,
            cfg,
            "cuda:0",
            None,
            make_alias(source_ply, "rec_in.json"),
            True,
            None,
        )
    with pytest.raises(ValueError, match="report path must differ"):
        stitched._prepare_stitched_run(
            source_ply,
            output_usd,
            cfg,
            "cuda:0",
            None,
            make_alias(output_usd, "rec_out.json"),
            True,
            None,
        )
    assert source_ply.read_bytes() == source_bytes
    assert output_usd.read_bytes() == output_bytes

    # Atomic JSON write failure leaves existing report untouched
    report_path = tmp_path / "good_report.json"
    report_path.write_text('{"ok": true}\n', encoding="utf-8")
    with (
        monkeypatch.context() as mp,
        pytest.raises(TypeError),
    ):
        mp.setattr(
            meshio.json,
            "dumps",
            lambda *_a, **_kw: (_ for _ in ()).throw(TypeError("boom")),
        )
        meshio.write_json_atomic(report_path, {"ok": False})
    assert report_path.read_text(encoding="utf-8") == '{"ok": true}\n'

    # Distinct report path succeeds
    assert (
        main(
            [
                "validate-topology",
                str(input_usd),
                "--config",
                str(cfg_path),
                "--report",
                str(report_path),
            ]
        )
        == 0
    )
    assert json.loads(report_path.read_text(encoding="utf-8"))["mode"] == "validate"


@pytest.mark.parametrize("reason", ["geometry", "float32"])
def test_plane_rejection_is_atomic(monkeypatch, reason):
    from gs_tiled_depth import mesh_geometry, meshops

    axis = np.linspace(-1, 1, 21)
    x, z = np.meshgrid(axis, axis)
    vertices = np.column_stack((x.ravel(), 0.02 * np.sin(x.ravel() * 3), z.ravel()))
    ids = np.arange(x.size).reshape(x.shape)[:-1, :-1].ravel()
    faces = np.vstack([ids[:, None] + [0, 21, 1], ids[:, None] + [1, 21, 22]])
    faces = faces[:, ::-1]
    mesh = trimesh.Trimesh(vertices.copy(), faces.copy(), process=False)
    checks = []

    def unsafe(area, normals, candidate, triangles):
        checks.append(len(candidate))
        return np.full(len(area), reason == "geometry" or len(checks) > 1)

    monkeypatch.setattr(mesh_geometry, "_unsafe_plane_faces", unsafe)
    metrics = {}
    meshops.flatten_mesh_planes(
        mesh, dict(floor=False, walls=False, ceiling=True), "Y", 0.05, metrics=metrics
    )
    assert len(checks) == (16 if reason == "geometry" else 2)
    assert metrics["rejected_patches"][reason] == 1
    assert metrics["moved_vertices"] == metrics["merged_faces"] == 0
    np.testing.assert_array_equal(mesh.vertices, vertices)
    np.testing.assert_array_equal(mesh.faces, faces)


@pytest.mark.parametrize("height", [-1, 0, 0.1, np.nan])
def test_plane_rejects_unsafe_faces(height):
    from gs_tiled_depth.mesh_geometry import _unsafe_plane_faces

    points = np.array([[0.0, 0, 0], [1, 0, 0], [0, height, 0]])
    assert _unsafe_plane_faces(
        np.array([0.5]), np.array([[0.0, 0, 1]]), points, np.array([[0, 1, 2]])
    ).all()


@pytest.mark.parametrize("dimension", [2, 3])
@pytest.mark.parametrize("reverse", [True, False])
def test_offset_parallel_sheets_stay_separate(dimension, reverse):
    from gs_tiled_depth.tile_mesh import join_tiles

    left = np.array([[1, 0, 0], [1, 1, 0], [0, 0, 0]], float)
    right = np.array([[1, 0, 0.2], [1, 1, 0.2], [2, 0, 0.2]], float)
    faces = np.array([[0, 1, 2]])
    low = np.full(dimension, -np.inf)
    high = np.full(dimension, np.inf)
    parts = {
        (0,) * dimension: (left, faces, low, np.r_[1, high[1:]]),
        (1,) + (0,) * (dimension - 1): (
            right,
            faces[:, ::-1] if reverse else faces,
            np.r_[1, low[1:]],
            high,
        ),
    }
    points, _, stats = join_tiles(parts, 1.0)
    assert len(points) == 6
    assert stats["welded_pairs"] == 0


@pytest.mark.parametrize("dimension", [2, 3])
def test_flat_planar_seam_with_small_height_offset_welds(dimension):
    from gs_tiled_depth.tile_mesh import join_tiles

    left = np.array([[1, 0, 0], [1, 1, 0], [0, 0, 0]], float)
    right = np.array([[1, 0, 0.02], [1, 1, 0.02], [2, 0, 0.02]], float)
    faces = np.array([[0, 1, 2]])
    low = np.full(dimension, -np.inf)
    high = np.full(dimension, np.inf)
    parts = {
        (0,) * dimension: (left, faces, low, np.r_[1, high[1:]]),
        (1,) + (0,) * (dimension - 1): (
            right,
            faces[:, ::-1],  # Match left's +Z normal across the x=1 seam.
            np.r_[1, low[1:]],
            high,
        ),
    }
    points, _, stats = join_tiles(parts, 1.0)
    assert len(points) == 4
    assert stats["welded_pairs"] == 2
    assert stats["seam_boundary_edges"] == 0
    assert stats["mesh_topology"]["stitched"]["non_manifold_edges"] == 0


@pytest.mark.parametrize("dimension", [2, 3])
def test_opposing_sheets_with_small_offset_stay_separate(dimension):
    from gs_tiled_depth.tile_mesh import join_tiles

    left = np.array([[1, 0, 0], [1, 1, 0], [0, 0, 0]], float)
    right = np.array([[1, 0, 0.02], [1, 1, 0.02], [2, 0, 0.02]], float)
    faces = np.array([[0, 1, 2]])
    low = np.full(dimension, -np.inf)
    high = np.full(dimension, np.inf)
    parts = {
        (0,) * dimension: (left, faces, low, np.r_[1, high[1:]]),
        (1,) + (0,) * (dimension - 1): (
            right,
            faces,  # Opposite -Z normal relative to left across the x=1 seam.
            np.r_[1, low[1:]],
            high,
        ),
    }
    points, _, stats = join_tiles(parts, 1.0)
    assert len(points) == 6
    assert stats["welded_pairs"] == 0


@pytest.mark.parametrize("dimension", [2, 3])
def test_weld_handles_multiple_subdivisions_without_flipping_faces(dimension):
    from gs_tiled_depth.tile_mesh import join_tiles

    lower = np.full(dimension, -np.inf)
    upper = np.full(dimension, np.inf)
    left = np.array([[0, 0, 0], [0, 1, 0], [-1, 0, 0]], float)
    right = np.array([[0, 0, 0], [0, 0.3, 0.01], [0, 0.7, 0], [0, 1, 0], [1, 0, 0]], float)
    parts = {
        (0,) * dimension: (left, np.array([[0, 1, 2]]), lower, np.r_[0, upper[1:]]),
        (1,) + (0,) * (dimension - 1): (
            right,
            np.array([[1, 0, 4], [2, 1, 4], [3, 2, 4]]),
            np.r_[0, lower[1:]],
            upper,
        ),
    }
    points, faces, stats = join_tiles(parts, 1.0)
    assert stats["seam_boundary_edges"] == 0
    assert stats["mesh_topology"]["stitched"]["non_manifold_edges"] == 0
    assert len(faces) == 6
    a, b, c = points[faces].transpose(1, 0, 2)
    assert np.all(np.cross(b - a, c - a)[:, 2] > 0)


def test_ambiguous_boundary_paths_keep_coarse_edge():
    from gs_tiled_depth.tile_mesh import _split_seams

    # Two monotone paths connect 0 to 1. Neither can safely replace the coarse edge.
    points = np.array(
        [[0, 0, 0], [0, 1, 0], [-1, 0, 0], [0, 0.5, 0.01], [0, 0.5, -0.01], [1, 0, 0], [1, 1, 0]],
        float,
    )
    faces = np.array([[0, 1, 2], [3, 0, 5], [1, 3, 5], [4, 0, 6], [1, 4, 6]])
    owners = {i: {(0, 0), (1, 0)} for i in (0, 1)}
    result = _split_seams(points, faces.copy(), owners, 1e-4, 0.1)
    np.testing.assert_array_equal(result, faces)


def test_split_rejects_duplicate_face_and_non_manifold_edge():
    from gs_tiled_depth.tile_mesh import _split_seams

    points = np.array([[0, 0, 0], [0, 1, 0], [-1, 0, 0], [0, 0.5, 0.01], [-1, 1, 0]], float)
    faces = np.array([[0, 1, 2], [3, 0, 2], [1, 3, 4]])
    owners = {i: {(0, 0), (1, 0)} for i in (0, 1)}
    result = _split_seams(points, faces.copy(), owners, 1e-4, 0.1)
    np.testing.assert_array_equal(result, faces)


@pytest.mark.parametrize("interrupt", [False, True])
def test_render_tile_mesh_aligns_open3d_scalable_principal_point(monkeypatch, tmp_path, interrupt):
    import sys

    from gs_tiled_depth import stitched, tile_render, virtual_depth

    captured_o3d_intrinsics = []
    captured_gsplat_ks = []
    tile_dir = tmp_path / "tile_0_0"

    class FakeVolume:
        def integrate(self, rgbd, intrinsic, extrinsic):
            pass

        def extract_triangle_mesh(self):
            return SimpleNamespace(
                has_triangles=lambda: False,
                vertices=np.empty((0, 3)),
                triangles=np.empty((0, 3), dtype=np.int64),
            )

    def fake_pinhole(width, height, fx, fy, cx, cy):
        captured_o3d_intrinsics.append((width, height, fx, fy, cx, cy))
        return object()

    def fake_render_depth_view(rasterization, *args):
        assert not (tile_dir / "params.npz").exists()
        if interrupt and captured_gsplat_ks:
            raise RuntimeError("Interrupted rendering")
        intrinsics_gpu = args[6]
        captured_gsplat_ks.append(intrinsics_gpu[0].cpu().numpy().copy())
        return torch.full((6, 8), 2e-5), torch.ones((6, 8))

    fake_open3d = SimpleNamespace(
        camera=SimpleNamespace(PinholeCameraIntrinsic=fake_pinhole),
        geometry=SimpleNamespace(
            Image=lambda value: object(),
            RGBDImage=SimpleNamespace(create_from_color_and_depth=lambda *a, **kw: object()),
        ),
        pipelines=SimpleNamespace(
            integration=SimpleNamespace(
                ScalableTSDFVolume=lambda **kwargs: FakeVolume(),
                TSDFVolumeColorType=SimpleNamespace(NoColor=0),
            )
        ),
    )
    monkeypatch.setitem(sys.modules, "open3d", fake_open3d)
    monkeypatch.setitem(sys.modules, "gsplat", SimpleNamespace(rasterization=object()))
    monkeypatch.setattr(virtual_depth, "_fibonacci_directions", lambda count: np.zeros((count, 3)))
    monkeypatch.setattr(
        virtual_depth, "_camera_matrices", lambda eye, target: (np.eye(4), np.eye(4))
    )
    monkeypatch.setattr(tile_render, "_transformed_quaternions", lambda *args: np.ones((1, 4)))
    monkeypatch.setattr(tile_render, "_render_depth_view", fake_render_depth_view)

    class GaussianData:
        columns = {
            "scale_0": np.zeros(1),
            "scale_1": np.zeros(1),
            "scale_2": np.zeros(1),
            "opacity": np.ones(1),
        }

        @staticmethod
        def positions_at(indices):
            return np.zeros((1, 3))

    def render():
        stitched._render_tile_mesh(
            GaussianData(),
            np.array([0]),
            np.zeros(3),
            1.0,
            0.1,
            3.0,
            2 if interrupt else 1,
            (8, 6),
            60.0,
            0.0,
            1.2,
            3.0,
            "cpu",
            "Z",
            tsdf_settings={"backend": "open3d_scalable"},
            artifact_dir=tmp_path,
            tile_key=(0, 0),
        )

    if interrupt:
        with pytest.raises(RuntimeError, match="Interrupted rendering"):
            render()
        assert (tile_dir / "view_000.npz").is_file()
        assert not (tile_dir / "params.npz").exists()
        return

    render()
    with np.load(tile_dir / "params.npz") as params:
        assert int(params["format_version"]) == 1
        assert int(params["views"]) == 1
        assert int(params["orbit_views"]) == 1
        assert int(params["actual_views"]) == 1
    with np.load(tile_dir / "view_000.npz") as frame:
        np.testing.assert_allclose(frame["intrinsic_matrix"], captured_gsplat_ks[0])

    assert len(captured_o3d_intrinsics) == 1
    w, h, fx, fy, cx, cy = captured_o3d_intrinsics[0]
    assert (w, h) == (8, 6)
    assert cx == pytest.approx(w / 2.0 - 0.5)
    assert cy == pytest.approx(h / 2.0 - 0.5)
    assert len(captured_gsplat_ks) == 1
    assert captured_gsplat_ks[0][0, 2] == pytest.approx(w / 2.0)
    assert captured_gsplat_ks[0][1, 2] == pytest.approx(h / 2.0)
    assert captured_gsplat_ks[0][0, 0] == pytest.approx(fx)
    assert captured_gsplat_ks[0][1, 1] == pytest.approx(fy)


def test_tsdf_projection_algorithm_set_for_open3d_tensor(tmp_path, monkeypatch):
    import struct
    from unittest.mock import patch

    from gs_tiled_depth import stitched

    ply = tmp_path / "scene.ply"
    header = (
        "ply\nformat binary_little_endian 1.0\nelement vertex 4\n"
        + "\n".join(
            f"property float {name}"
            for name in (
                "x",
                "y",
                "z",
                "scale_0",
                "scale_1",
                "scale_2",
                "rot_0",
                "rot_1",
                "rot_2",
                "rot_3",
                "opacity",
            )
        )
        + "\nend_header\n"
    ).encode("ascii")
    rows = b"".join(
        struct.pack("<11f", x, y, z, -3.0, -3.0, -3.0, 1.0, 0.0, 0.0, 0.0, 2.0)
        for x, y, z in ((0, 0, 0), (1, 0, 0), (0, 1, 0), (1, 1, 1))
    )
    ply.write_bytes(header + rows)

    def run_for_backend(backend: str) -> dict:
        cfg = sample_config()
        cfg["pipelines"]["reconstruction"]["virtual_depth"]["median_backend"] = "torch"
        cfg["pipelines"]["reconstruction"]["tsdf"]["backend"] = backend
        cfg["pipelines"]["mesh_postprocess"]["cleaning"]["enabled"] = False
        cfg["pipelines"]["mesh_postprocess"]["hole_filling"]["enabled"] = False
        cfg["pipelines"]["mesh_postprocess"]["smoothing"]["enabled"] = False
        cfg["pipelines"]["mesh_postprocess"]["plane_flattening"]["floor"] = False
        cfg["pipelines"]["mesh_postprocess"]["plane_flattening"]["stairs"] = False
        cfg["pipelines"]["mesh_postprocess"]["plane_flattening"]["semantic"]["enabled"] = False
        cfg["pipelines"]["mesh_postprocess"]["simplification"]["enabled"] = False

        def fake_render(*args, **kwargs):
            verts = np.array([[0.0, 0.0, 0.0], [0.5, 0.0, 0.0], [0.0, 0.5, 0.0]])
            faces = np.array([[0, 1, 2]], dtype=np.int64)
            return verts, faces, 100

        with (
            patch.object(torch.cuda, "is_available", return_value=True),
            patch.object(torch.cuda, "device_count", return_value=1),
            patch.object(torch.cuda, "set_device", return_value=None),
            patch.object(torch.cuda, "reset_peak_memory_stats", return_value=None),
            patch.object(torch.cuda, "max_memory_allocated", return_value=0),
            patch.object(torch.cuda, "empty_cache", return_value=None),
            patch.object(stitched, "_render_tile_mesh", fake_render),
        ):
            report = stitched._reconstruct_stitched(
                ply,
                tmp_path / f"{backend}.usdc",
                cfg,
                "cuda:0",
                tmp_path / f"work-{backend}",
                None,
                True,
                None,
            )
        return report["reconstruction_settings"]

    scalable_settings = run_for_backend("open3d_scalable")
    tensor_settings = run_for_backend("open3d_tensor")
    assert scalable_settings["tsdf_projection_algorithm"] == 2
    assert tensor_settings["tsdf_projection_algorithm"] == 2


def test_open3d_depth_image_pads_right_and_bottom_with_zero(monkeypatch):
    import sys
    from types import SimpleNamespace

    from gs_tiled_depth import tile_render

    captured: list[torch.Tensor] = []

    def fake_from_dlpack(capsule):
        tensor = torch.utils.dlpack.from_dlpack(capsule)
        captured.append(tensor.clone())
        return tensor

    fake_open3d = SimpleNamespace(
        core=SimpleNamespace(Tensor=SimpleNamespace(from_dlpack=fake_from_dlpack)),
        t=SimpleNamespace(geometry=SimpleNamespace(Image=lambda tensor: tensor)),
    )
    monkeypatch.setitem(sys.modules, "open3d", fake_open3d)
    monkeypatch.setattr(
        torch.cuda,
        "current_stream",
        lambda device: SimpleNamespace(synchronize=lambda: None),
    )

    depth = torch.tensor(
        [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]],
        dtype=torch.float64,
    )
    tile_render._open3d_depth_image(tile_render._pad_tensor_depth(depth), torch.device("cpu"))

    assert len(captured) == 1
    padded = captured[0]
    assert padded.shape == (3, 4, 1)
    assert padded.dtype == torch.float32
    torch.testing.assert_close(padded[:2, :3, 0], depth.to(torch.float32))
    assert torch.all(padded[:, 3, 0] == 0.0)
    assert torch.all(padded[2, :, 0] == 0.0)


def test_open3d_tensor_preserves_final_row_and_column_cuda():
    import open3d as o3d

    from gs_tiled_depth import tile_render

    if not torch.cuda.is_available() or o3d.core.cuda.device_count() == 0:
        pytest.skip("Requires CUDA and Open3D CUDA support")

    device = torch.device("cuda:0")
    o3d_dev = o3d.core.Device("CUDA:0")
    height = width = 64
    voxel_size = 0.005
    trunc_voxels = 4.0
    depth_max = 2.0
    intrinsic = o3d.core.Tensor(
        np.array([[50.0, 0.0, 32.0], [0.0, 50.0, 32.0], [0.0, 0.0, 1.0]], dtype=np.float64),
        o3d.core.float64,
    )
    extrinsic = o3d.core.Tensor(np.eye(4, dtype=np.float64), o3d.core.float64)

    def make_volume():
        return o3d.t.geometry.VoxelBlockGrid(
            attr_names=("tsdf", "weight"),
            attr_dtypes=(o3d.core.float32, o3d.core.float32),
            attr_channels=((1,), (1,)),
            voxel_size=voxel_size,
            block_resolution=16,
            block_count=16384,
            device=o3d_dev,
        )

    def unpadded_image(depth: torch.Tensor):
        tensor = depth.to(torch.float32).unsqueeze(-1).contiguous()
        torch.cuda.current_stream(device).synchronize()
        return o3d.t.geometry.Image(
            o3d.core.Tensor.from_dlpack(torch.utils.dlpack.to_dlpack(tensor))
        )

    def blocks_set(coords) -> set[tuple[int, int, int]]:
        arr = np.asarray(coords.to(o3d.core.Device("CPU:0")).numpy())
        return {tuple(int(v) for v in row) for row in arr}

    def extract_arrays(volume):
        mesh = volume.extract_triangle_mesh(weight_threshold=0.0)
        o3d.core.cuda.synchronize()
        verts = np.asarray(mesh.vertex.positions.to(o3d.core.Device("CPU:0")).numpy())
        tris = np.asarray(mesh.triangle.indices.to(o3d.core.Device("CPU:0")).numpy())
        return verts, tris

    # Dense reference block list and block-discovery parity
    dense = torch.full((height, width), 1.0, dtype=torch.float32, device=device)
    ref_vol = make_volume()
    dense_blocks_unpad = ref_vol.compute_unique_block_coordinates(
        unpadded_image(dense), intrinsic, extrinsic, 1.0, depth_max, trunc_voxels
    )
    dense_blocks_pad = ref_vol.compute_unique_block_coordinates(
        tile_render._open3d_depth_image(tile_render._pad_tensor_depth(dense), device),
        intrinsic,
        extrinsic,
        1.0,
        depth_max,
        trunc_voxels,
    )
    assert blocks_set(dense_blocks_unpad) == blocks_set(dense_blocks_pad)

    # Isolated integration with fixed dense block list on both axes and outer edges
    def stripe_faces(col: int | None = None, row: int | None = None) -> int:
        depth = torch.zeros((height, width), dtype=torch.float32, device=device)
        if col is not None:
            depth[:, col] = 1.0
        if row is not None:
            depth[row, :] = 1.0
        vol = make_volume()
        vol.integrate(
            dense_blocks_unpad,
            tile_render._open3d_depth_image(tile_render._pad_tensor_depth(depth), device),
            intrinsic,
            extrinsic,
            1.0,
            depth_max,
            trunc_voxels,
        )
        _, tris = extract_arrays(vol)
        return len(tris)

    assert stripe_faces(col=0) > 0
    assert stripe_faces(row=0) > 0
    col_62_faces = stripe_faces(col=width - 2)
    col_63_faces = stripe_faces(col=width - 1)
    row_62_faces = stripe_faces(row=height - 2)
    row_63_faces = stripe_faces(row=height - 1)
    assert col_63_faces > 0
    assert row_63_faces > 0
    assert col_63_faces == col_62_faces
    assert row_63_faces == row_62_faces

    # Interior parity (0..62, 0..62)
    interior = torch.zeros((height, width), dtype=torch.float32, device=device)
    interior[: height - 1, : width - 1] = 1.0
    sorted_verts = {}
    face_counts = {}
    discovered_blocks = {}
    for padded in (False, True):
        vol = make_volume()
        img = (
            tile_render._open3d_depth_image(tile_render._pad_tensor_depth(interior), device)
            if padded
            else unpadded_image(interior)
        )
        blocks = vol.compute_unique_block_coordinates(
            img, intrinsic, extrinsic, 1.0, depth_max, trunc_voxels
        )
        discovered_blocks[padded] = blocks_set(blocks)
        vol.integrate(blocks, img, intrinsic, extrinsic, 1.0, depth_max, trunc_voxels)
        verts, tris = extract_arrays(vol)
        order = np.lexsort((verts[:, 2], verts[:, 1], verts[:, 0]))
        sorted_verts[padded] = verts[order]
        face_counts[padded] = len(tris)

    assert discovered_blocks[False] == discovered_blocks[True]
    assert face_counts[False] == face_counts[True]
    assert np.array_equal(sorted_verts[False], sorted_verts[True])


def _write_minimal_usd_mesh(
    path: Path,
    vertices: np.ndarray,
    faces: np.ndarray,
    *,
    up_axis: str | None = None,
    meters_per_unit: float | None = None,
) -> None:
    from pxr import Usd, UsdGeom, Vt

    stage = Usd.Stage.CreateNew(str(path))
    if up_axis is not None:
        UsdGeom.SetStageUpAxis(stage, up_axis)
    if meters_per_unit is not None:
        UsdGeom.SetStageMetersPerUnit(stage, meters_per_unit)
    mesh = UsdGeom.Mesh.Define(stage, "/Mesh")
    mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(vertices, dtype=np.float32)))
    mesh.CreateFaceVertexCountsAttr(Vt.IntArray(len(faces), 3))
    mesh.CreateFaceVertexIndicesAttr(
        Vt.IntArray.FromNumpy(np.ascontiguousarray(faces.reshape(-1), dtype=np.int32))
    )
    mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    stage.GetRootLayer().Save()


def _write_minimal_gaussian_ply(path: Path) -> None:
    import struct

    header = (
        "ply\nformat binary_little_endian 1.0\nelement vertex 4\n"
        + "\n".join(
            f"property float {name}"
            for name in (
                "x",
                "y",
                "z",
                "scale_0",
                "scale_1",
                "scale_2",
                "rot_0",
                "rot_1",
                "rot_2",
                "rot_3",
                "opacity",
            )
        )
        + "\nend_header\n"
    ).encode("ascii")
    rows = b"".join(
        struct.pack("<11f", x, y, z, -3.0, -3.0, -3.0, 1.0, 0.0, 0.0, 0.0, 2.0)
        for x, y, z in ((0, 0, 0), (1, 0, 0), (0, 1, 0), (1, 1, 1))
    )
    path.write_bytes(header + rows)


@pytest.mark.parametrize(
    ("up_axis", "meters_per_unit", "expected"),
    [
        (None, None, {}),
        ("Z", None, {"up_axis": "Z"}),
        (None, 0.5, {"meters_per_unit": 0.5}),
        ("Y", 0.01, {"up_axis": "Y", "meters_per_unit": 0.01}),
    ],
)
def test_usd_scene_settings_returns_only_authored_metadata(
    tmp_path, up_axis, meters_per_unit, expected
):
    pytest.importorskip("pxr")
    box = trimesh.creation.box()
    usd_path = tmp_path / "scene.usdc"
    _write_minimal_usd_mesh(
        usd_path, box.vertices, box.faces, up_axis=up_axis, meters_per_unit=meters_per_unit
    )
    assert usd_scene_settings(usd_path) == expected


def test_cli_unauthored_usd_preserves_config_scene_metadata(tmp_path, monkeypatch):
    pytest.importorskip("pxr")
    from gs_tiled_depth import cli

    x, y = np.meshgrid(np.linspace(-1, 1, 15), np.linspace(-1, 1, 15))
    z = 0.03 * np.sin(x * np.pi) * np.sin(y * np.pi)
    vertices = np.column_stack((x.ravel(), y.ravel(), z.ravel()))
    faces = []
    for row in range(14):
        for column in range(14):
            first = row * 15 + column
            faces.extend(([first, first + 1, first + 15], [first + 1, first + 16, first + 15]))
    source = tmp_path / "z_up_unauthored.usdc"
    _write_minimal_usd_mesh(source, vertices, np.asarray(faces, dtype=np.int64))
    assert usd_scene_settings(source) == {}

    config = sample_config()
    config["scene"].update({"up_axis": "Z", "meters_per_unit": 1.0})
    config["pipelines"]["mesh_postprocess"]["plane_flattening"] = {
        "floor": True,
        "stairs": False,
        "walls": False,
        "ceiling": False,
        "semantic": {"enabled": False},
    }
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")

    cleaned = tmp_path / "cleaned.usdc"
    assert main(["clean", str(source), "--config", str(config_path), "--output", str(cleaned)]) == 0
    assert usd_scene_settings(cleaned) == {"up_axis": "Z", "meters_per_unit": 1.0}

    seen_up_axes = []
    real_flatten = cli.STAGE_OPERATIONS["flatten-planes"][1]

    def spy_flatten(mesh, settings, up_axis, voxel_size, **kwargs):
        seen_up_axes.append(up_axis)
        return real_flatten(mesh, settings, up_axis, voxel_size, **kwargs)

    monkeypatch.setitem(cli.STAGE_OPERATIONS, "flatten-planes", ("plane_flattening", spy_flatten))
    flattened = tmp_path / "flattened.usdc"
    assert (
        main(
            [
                "flatten-planes",
                str(source),
                "--config",
                str(config_path),
                "--output",
                str(flattened),
            ]
        )
        == 0
    )
    assert seen_up_axes == ["Z"]
    assert usd_scene_settings(flattened) == {"up_axis": "Z", "meters_per_unit": 1.0}


@pytest.mark.parametrize("stairs", [False, True])
def test_cli_flatten_planes_errors_without_source_when_semantic_or_stairs_enabled(
    tmp_path, monkeypatch, capsys, stairs
):
    from gs_tiled_depth import cli

    called = False

    def fail_flatten(*args, **kwargs):
        nonlocal called
        called = True
        raise AssertionError("flatten_mesh_planes should not be called")

    monkeypatch.setitem(cli.STAGE_OPERATIONS, "flatten-planes", ("plane_flattening", fail_flatten))
    source = tmp_path / "mesh.ply"
    trimesh.creation.box().export(source)
    config = sample_config()
    config["pipelines"]["mesh_postprocess"]["plane_flattening"].update(
        {
            "floor": True,
            "stairs": stairs,
            "walls": False,
            "ceiling": False,
            "semantic": {"enabled": True},
        }
    )
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    output = tmp_path / "out.ply"

    code = main(
        ["flatten-planes", str(source), "--config", str(config_path), "--output", str(output)]
    )

    assert code == 2
    assert not called
    assert "--source" in capsys.readouterr().err


def test_cli_flatten_planes_runs_semantic_and_stairs_with_source(tmp_path, monkeypatch):
    from gs_tiled_depth import cli, semantic_inference, stair_flattening

    source_mesh = tmp_path / "mesh.usdc"
    box = trimesh.creation.box()
    _write_minimal_usd_mesh(source_mesh, box.vertices, box.faces, up_axis="Z", meters_per_unit=0.5)
    source_ply = tmp_path / "scene.ply"
    _write_minimal_gaussian_ply(source_ply)

    config = sample_config()
    config["scene"].update({"up_axis": "Y", "meters_per_unit": 1.0})
    config["pipelines"]["mesh_postprocess"]["plane_flattening"] = {
        "floor": True,
        "stairs": True,
        "walls": False,
        "ceiling": False,
        "semantic": {"enabled": True, "floor_veto": True, "ceiling_veto": True},
    }
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")

    order: list[str] = []
    captured_context: dict = {}
    captured_flatten_kwargs: dict = {}
    fake_sidecar = {
        "labels": np.zeros(len(box.faces), dtype=np.uint8),
        "confidences": np.ones(len(box.faces), dtype=np.float32),
        "model": "fake-model",
        "commit": "abc123",
        "camera_count": 4,
        "inference_seconds": 0.1,
        "cache_reused": False,
    }

    def fake_semantic(mesh, settings, context, *, log=None):
        order.append("semantic")
        captured_context.update(context)
        return fake_sidecar

    def fake_stairs(mesh, labels, confidences, up_axis, *, log=None, metrics=None):
        order.append("stairs")
        assert up_axis == "Z"
        assert np.array_equal(labels, fake_sidecar["labels"])
        if metrics is not None:
            metrics["flights_detected"] = 0
        return mesh, np.zeros(len(mesh.faces), dtype=bool)

    def fake_flatten(mesh, settings, up_axis, voxel_size, **kwargs):
        order.append("flatten")
        assert up_axis == "Z"
        captured_flatten_kwargs.update(kwargs)
        return mesh

    monkeypatch.setattr(semantic_inference, "run_semantic_inference", fake_semantic)
    monkeypatch.setattr(stair_flattening, "flatten_stairs", fake_stairs)
    monkeypatch.setitem(cli.STAGE_OPERATIONS, "flatten-planes", ("plane_flattening", fake_flatten))

    output = tmp_path / "out.usdc"
    assert (
        main(
            [
                "flatten-planes",
                str(source_mesh),
                "--source",
                str(source_ply),
                "--device",
                "cuda:1",
                "--config",
                str(config_path),
                "--output",
                str(output),
            ]
        )
        == 0
    )

    assert order == ["semantic", "stairs", "flatten"]
    assert captured_context["ply_path"] == source_ply.resolve()
    assert captured_context["up_axis"] == "Z"
    assert captured_context["meters_per_unit"] == 0.5
    assert captured_context["device"] == "cuda:1"
    assert captured_flatten_kwargs["semantic_data"] is fake_sidecar
    assert captured_flatten_kwargs["semantic_settings"]["enabled"] is True


def test_cli_flatten_planes_stairs_only_skips_plane_flattening(tmp_path, monkeypatch):
    from gs_tiled_depth import cli, semantic_inference, stair_flattening

    source_mesh = tmp_path / "mesh.ply"
    box = trimesh.creation.box()
    box.export(source_mesh)
    source_ply = tmp_path / "scene.ply"
    _write_minimal_gaussian_ply(source_ply)

    config = sample_config()
    config["pipelines"]["mesh_postprocess"]["plane_flattening"] = {
        "floor": False,
        "stairs": True,
        "walls": False,
        "ceiling": False,
        "semantic": {"enabled": True},
    }
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")

    order: list[str] = []
    fake_sidecar = {
        "labels": np.zeros(len(box.faces), dtype=np.uint8),
        "confidences": np.ones(len(box.faces), dtype=np.float32),
        "model": "fake-model",
        "commit": "abc123",
        "camera_count": 2,
        "inference_seconds": 0.05,
        "cache_reused": False,
    }

    def fake_semantic(mesh, settings, context, *, log=None):
        order.append("semantic")
        return fake_sidecar

    def fake_stairs(mesh, labels, confidences, up_axis, *, log=None, metrics=None):
        order.append("stairs")
        return mesh, np.zeros(len(mesh.faces), dtype=bool)

    def fail_flatten(*args, **kwargs):
        raise AssertionError("flatten_mesh_planes should not be called")

    monkeypatch.setattr(semantic_inference, "run_semantic_inference", fake_semantic)
    monkeypatch.setattr(stair_flattening, "flatten_stairs", fake_stairs)
    monkeypatch.setitem(cli.STAGE_OPERATIONS, "flatten-planes", ("plane_flattening", fail_flatten))

    output = tmp_path / "out.ply"
    assert (
        main(
            [
                "flatten-planes",
                str(source_mesh),
                "--source",
                str(source_ply),
                "--config",
                str(config_path),
                "--output",
                str(output),
            ]
        )
        == 0
    )
    assert order == ["semantic", "stairs"]
    assert output.is_file()


def test_read_gaussian_ply_rejects_non_finite_attributes(tmp_path):
    ply_path = tmp_path / "bad_attr.ply"
    dtype = np.dtype(
        [
            ("x", "<f4"),
            ("y", "<f4"),
            ("z", "<f4"),
            ("scale_0", "<f4"),
            ("scale_1", "<f4"),
            ("scale_2", "<f4"),
            ("rot_0", "<f4"),
            ("rot_1", "<f4"),
            ("rot_2", "<f4"),
            ("rot_3", "<f4"),
            ("opacity", "<f4"),
        ]
    )
    header = (
        "ply\n"
        "format binary_little_endian 1.0\n"
        "element vertex 1\n"
        + "".join(f"property float {name}\n" for name in dtype.names or ())
        + "end_header\n"
    ).encode("ascii")
    record = np.zeros(1, dtype=dtype)
    record["scale_0"] = np.nan
    ply_path.write_bytes(header + record.tobytes())
    with pytest.raises(ValueError, match="non-finite"):
        read_gaussian_ply(ply_path)

    record["scale_0"] = 0.0
    record["rot_0"] = np.inf
    ply_path.write_bytes(header + record.tobytes())
    with pytest.raises(ValueError, match="non-finite"):
        read_gaussian_ply(ply_path)


def test_gaussian_support_half_extents_rejects_overflow_scales():
    class _DummyData:
        count = 1
        columns = {
            "scale_0": np.array([400.0], dtype=np.float32),
            "scale_1": np.array([0.0], dtype=np.float32),
            "scale_2": np.array([0.0], dtype=np.float32),
            "rot_0": np.array([1.0], dtype=np.float32),
            "rot_1": np.array([0.0], dtype=np.float32),
            "rot_2": np.array([0.0], dtype=np.float32),
            "rot_3": np.array([0.0], dtype=np.float32),
            "opacity": np.array([10.0], dtype=np.float32),
        }

    with pytest.raises(ValueError, match="non-finite support extents"):
        stitched._gaussian_support_half_extents(_DummyData(), None, 1.0, "Z")


def test_tile_buckets_clamp_to_grid_bounds_and_no_zero_width_tiles():
    from gs_tiled_depth.tiling import _tile_grid, _tile_grid_3d

    tiles_2d = _tile_grid(
        np.array([0.0, 0.0, 0.0]),
        np.array([2.0, 2.0, 1.0]),
        1.0,
        0.1,
        None,
        None,
    )
    assert set(tiles_2d.keys()) == {(0, 0), (0, 1), (1, 0), (1, 1)}

    tiles_3d = _tile_grid_3d(
        np.array([0.0, 0.0, 0.0]),
        np.array([2.0, 2.0, 2.0]),
        1.0,
        1.0,
        np.array([0.0, 0.0]),
        0.0,
    )
    assert (2, 0, 0) not in tiles_3d
    assert (1, 1, 1) in tiles_3d

    # Point strictly on maximum boundary plus a huge-support Gaussian must stay in grid_bounds.
    positions = np.array([[0.5, 0.5, 0.5], [2.0, 2.0, 2.0]], dtype=np.float64)
    support = np.array([[1000.0, 1000.0, 1000.0], [0.0, 0.0, 0.0]], dtype=np.float64)
    grid_bounds_2d = (np.array([0, 0]), np.array([1, 1]))
    core_2d, buckets_2d = stitched._tile_gaussian_buckets_2d(
        positions[:, 0],
        positions[:, 1],
        np.array([0.0, 0.0]),
        1.0,
        0.0,
        None,
        support,
        None,
        grid_bounds_2d,
    )
    assert sum(core_2d.values()) == len(positions)
    assert core_2d[(1, 1)] == 1
    assert set(buckets_2d.keys()) == {(0, 0), (0, 1), (1, 0), (1, 1)}
    assert 1 in buckets_2d[(1, 1)]

    grid_bounds_3d = (np.array([0, 0, 0]), np.array([1, 1, 1]))
    core_3d, buckets_3d = stitched._tile_gaussian_buckets_3d(
        positions,
        np.array([0.0, 0.0, 0.0]),
        np.array([1.0, 1.0, 1.0]),
        np.zeros(3),
        None,
        support,
        None,
        grid_bounds_3d,
    )
    assert sum(core_3d.values()) == len(positions)
    assert core_3d[(1, 1, 1)] == 1
    assert set(buckets_3d.keys()).issubset(set(tiles_3d.keys()))
    assert 1 in buckets_3d[(1, 1, 1)]


def test_generation_metadata_distinguishes_hybrid_median_backend():
    common = {
        "source_sha256": "abc",
        "tile_size": 1.0,
        "overlap": 0.1,
        "voxel_size": 0.05,
        "views": 8,
        "resolution": (64, 64),
        "fov_degrees": 60.0,
        "alpha_threshold": 0.5,
        "camera_margin": 1.1,
        "clip_radius_factor": 2.0,
        "truncation_voxels": 4.0,
        "anchor_center": None,
        "anchor_size": None,
        "weld_match_tolerance_voxels": 0.5,
        "seam_plane_tolerance_voxels": 0.5,
        "normalization_scale": 1.0,
        "normalization_center": np.zeros(3),
        "normalized_tile_size": 1.0,
        "normalized_overlap": 0.1,
        "normalized_voxel_size": 0.05,
        "depth_method": "hybrid",
        "camera_layout": "orbit",
        "nbv_settings": {},
        "meters_per_unit": 1.0,
        "tsdf_backend": "open3d_scalable",
        "tsdf_settings": {},
        "use_3d_tiling": False,
        "vertical_tile_size": None,
        "vertical_overlap": 0.0,
        "vertical_grid_origin": 0.0,
        "normalized_vertical_origin": None,
        "floater_removal": {"enabled": False},
        "tile_simplification_enabled": False,
        "tile_simplification_ratio": 1.0,
        "tile_simplification_preserve_border": True,
        "up_axis": "Z",
        "selected_tiles": None,
        "stereo_settings": {"model": "dummy"},
    }
    meta_torch = stitched._build_generation_metadata(**common, median_backend="torch")
    meta_warp = stitched._build_generation_metadata(**common, median_backend="warp")
    assert meta_torch != meta_warp
    assert meta_warp["virtual_depth_median_backend"] == "warp"
