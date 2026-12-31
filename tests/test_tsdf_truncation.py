"""Validation, analytic regression, and diagnostics tests for TSDF truncation width."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import yaml

from gs_tiled_depth import config as config_module
from gs_tiled_depth import stitched, tile_render, virtual_depth

PROJECT_ROOT = Path(__file__).parents[1]


def _sample_config(backend: str = "open3d_scalable") -> dict:
    data = yaml.safe_load((PROJECT_ROOT / "pipeline_config.indoor.sample.yaml").read_text())
    reconstruction = data["pipelines"]["reconstruction"]
    reconstruction["tsdf"]["backend"] = backend
    if backend == "shared_grid":
        data["pipelines"]["mesh_postprocess"]["hole_filling"]["enabled"] = False
    return data


def _write_config(tmp_path: Path, data: dict) -> Path:
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    return path


def _write_minimal_ply(path: Path) -> None:
    positions = np.asarray(
        [[1.0, 1.0, 1.0], [1.2, 1.0, 1.0], [1.0, 1.2, 1.0], [1.0, 1.0, 1.2]],
        dtype="<f4",
    )
    count = len(positions)
    values = np.column_stack(
        (
            positions,
            np.full(count, 4.0, dtype="<f4"),
            np.full((count, 3), -2.2, dtype="<f4"),
            np.tile(np.asarray([1.0, 0.0, 0.0, 0.0], dtype="<f4"), (count, 1)),
        )
    )
    header = (
        "ply\nformat binary_little_endian 1.0\n"
        f"element vertex {count}\n"
        "property float x\nproperty float y\nproperty float z\nproperty float opacity\n"
        "property float scale_0\nproperty float scale_1\nproperty float scale_2\n"
        "property float rot_0\nproperty float rot_1\nproperty float rot_2\nproperty float rot_3\n"
        "end_header\n"
    )
    path.write_bytes(header.encode() + values.tobytes())


def _has_open3d_cuda() -> bool:
    o3d = pytest.importorskip("open3d")
    return o3d.core.cuda.device_count() > 0


def _rotation_pose(rx_deg: float, ry_deg: float) -> np.ndarray:
    ax, ay = np.deg2rad(rx_deg), np.deg2rad(ry_deg)
    rx = np.array([[1.0, 0.0, 0.0], [0.0, np.cos(ax), -np.sin(ax)], [0.0, np.sin(ax), np.cos(ax)]])
    ry = np.array([[np.cos(ay), 0.0, np.sin(ay)], [0.0, 1.0, 0.0], [-np.sin(ay), 0.0, np.cos(ay)]])
    pose = np.eye(4, dtype=np.float64)
    pose[:3, :3] = rx @ ry
    return pose


def _extract_scalable_faces(
    depth: np.ndarray,
    truncation_voxels: float,
    *,
    voxel_size: float = 0.05,
    focal: float = 50.0,
    pose: np.ndarray | None = None,
    depth_max: float = 10.0,
) -> int:
    import open3d as o3d

    height, width = depth.shape
    cx, cy = width / 2.0, height / 2.0
    intr = o3d.camera.PinholeCameraIntrinsic(width, height, focal, focal, cx - 0.5, cy - 0.5)
    color = o3d.geometry.Image(np.zeros((height, width, 3), dtype=np.uint8))
    volume = o3d.pipelines.integration.ScalableTSDFVolume(
        voxel_length=voxel_size,
        sdf_trunc=voxel_size * truncation_voxels,
        color_type=o3d.pipelines.integration.TSDFVolumeColorType.NoColor,
    )
    rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
        color,
        o3d.geometry.Image(np.ascontiguousarray(depth.astype(np.float32))),
        depth_scale=1.0,
        depth_trunc=depth_max,
        convert_rgb_to_intensity=False,
    )
    volume.integrate(rgbd, intr, np.eye(4, dtype=np.float64) if pose is None else pose)
    return len(volume.extract_triangle_mesh().triangles)


def _extract_tensor_faces(
    depth: np.ndarray,
    truncation_voxels: float,
    *,
    voxel_size: float = 0.05,
    focal: float = 50.0,
    pose: np.ndarray | None = None,
    depth_max: float = 10.0,
) -> int:
    import open3d as o3d

    height, width = depth.shape
    cx, cy = width / 2.0, height / 2.0
    device = o3d.core.Device("CUDA:0")
    k = o3d.core.Tensor(
        np.array([[focal, 0.0, cx], [0.0, focal, cy], [0.0, 0.0, 1.0]], dtype=np.float64),
        o3d.core.float64,
    )
    pose_t = o3d.core.Tensor(
        np.eye(4, dtype=np.float64) if pose is None else pose, o3d.core.float64
    )
    volume = o3d.t.geometry.VoxelBlockGrid(
        attr_names=("tsdf", "weight"),
        attr_dtypes=(o3d.core.float32, o3d.core.float32),
        attr_channels=((1,), (1,)),
        voxel_size=voxel_size,
        block_resolution=16,
        block_count=4096,
        device=device,
    )
    depth_img = o3d.t.geometry.Image(
        o3d.core.Tensor(np.ascontiguousarray(depth.astype(np.float32))[:, :, None], device=device)
    )
    try:
        blocks = volume.compute_unique_block_coordinates(
            depth_img, k, pose_t, 1.0, depth_max, float(truncation_voxels)
        )
        if blocks.shape[0] > 0:
            volume.integrate(blocks, depth_img, k, pose_t, 1.0, depth_max, float(truncation_voxels))
        mesh = volume.extract_triangle_mesh(weight_threshold=0.0)
        return int(mesh.triangle.indices.shape[0])
    except RuntimeError as exc:
        if "No block is touched in TSDF volume" in str(exc) or "Tensor has shape {0}" in str(exc):
            return 0
        raise


def _slanted_plane_depth(
    height: int,
    width: int,
    focal: float,
    angle_deg: float,
    z0: float,
) -> np.ndarray:
    cx = width / 2.0
    _, xx = np.mgrid[0:height, 0:width]
    rx = (xx + 0.5 - cx) / focal
    denom = 1.0 - np.tan(np.deg2rad(angle_deg)) * rx
    depth = np.where(denom > 0.1, z0 / np.maximum(denom, 0.1), 0.0).astype(np.float32)
    return np.where((depth > 0.1) & (depth < 8.0), depth, 0.0)


@pytest.mark.parametrize(
    "backend", ["open3d_scalable", "open3d_tensor", "shared_grid", "fvdb_sparse"]
)
@pytest.mark.parametrize("value", [0.25, 0.5, 1.0, 1.99])
def test_truncation_voxels_rejects_below_minimum(tmp_path, backend, value):
    cfg = _sample_config(backend)
    cfg["pipelines"]["reconstruction"]["tsdf"]["truncation_voxels"] = value
    with pytest.raises(ValueError, match="tsdf.truncation_voxels must be ≥ 2.0"):
        config_module.load_config(_write_config(tmp_path, cfg))


@pytest.mark.parametrize(
    "backend", ["open3d_scalable", "open3d_tensor", "shared_grid", "fvdb_sparse"]
)
@pytest.mark.parametrize("value", [2.0, 4.0])
def test_truncation_voxels_accepts_supported_values(tmp_path, backend, value):
    cfg = _sample_config(backend)
    cfg["pipelines"]["reconstruction"]["tsdf"]["truncation_voxels"] = value
    loaded = config_module.load_config(_write_config(tmp_path, cfg))
    assert loaded["pipelines"]["reconstruction"]["tsdf"]["truncation_voxels"] == value


def test_truncation_voxels_tensor_upper_bound(tmp_path):
    cfg = _sample_config("open3d_tensor")
    cfg["pipelines"]["reconstruction"]["tsdf"]["truncation_voxels"] = 24.0
    loaded = config_module.load_config(_write_config(tmp_path, cfg))
    assert loaded["pipelines"]["reconstruction"]["tsdf"]["truncation_voxels"] == 24.0

    for bad in (24.01, 32.0):
        cfg["pipelines"]["reconstruction"]["tsdf"]["truncation_voxels"] = bad
        with pytest.raises(ValueError, match="tsdf.truncation_voxels must be ≥ 2.0 and ≤ 24.0"):
            config_module.load_config(_write_config(tmp_path, cfg))


def test_truncation_voxels_fvdb_upper_bound(tmp_path):
    cfg = _sample_config("fvdb_sparse")
    cfg["pipelines"]["reconstruction"]["tsdf"]["truncation_voxels"] = 15.0
    loaded = config_module.load_config(_write_config(tmp_path, cfg))
    assert loaded["pipelines"]["reconstruction"]["tsdf"]["truncation_voxels"] == 15.0

    for bad in (15.01, 24.0):
        cfg["pipelines"]["reconstruction"]["tsdf"]["truncation_voxels"] = bad
        with pytest.raises(ValueError, match="tsdf.truncation_voxels must be ≥ 2.0 and ≤ 15.0"):
            config_module.load_config(_write_config(tmp_path, cfg))


@pytest.mark.parametrize("backend", ["open3d_scalable", "shared_grid"])
def test_truncation_voxels_allows_wide_band_on_cpu_backends(tmp_path, backend):
    cfg = _sample_config(backend)
    cfg["pipelines"]["reconstruction"]["tsdf"]["truncation_voxels"] = 32.0
    loaded = config_module.load_config(_write_config(tmp_path, cfg))
    assert loaded["pipelines"]["reconstruction"]["tsdf"]["truncation_voxels"] == 32.0


@pytest.mark.parametrize("truncation_voxels", [2.0, 4.0])
@pytest.mark.parametrize("offset", [0.0, 0.25, 0.5, 0.75])
def test_scalable_planar_subvoxel_offsets_preserve_surface(truncation_voxels, offset):
    depth = np.full((64, 64), 1.0 + offset * 0.05, dtype=np.float32)
    assert _extract_scalable_faces(depth, truncation_voxels) > 0


@pytest.mark.parametrize("truncation_voxels", [2.0, 4.0])
@pytest.mark.parametrize("offset", [0.0, 0.25, 0.5, 0.75])
def test_scalable_slanted_and_rotated_preserve_surface(truncation_voxels, offset):
    slanted = _slanted_plane_depth(64, 64, 50.0, 45.0, 1.5 + offset * 0.05)
    assert _extract_scalable_faces(slanted, truncation_voxels) > 0
    planar = np.full((64, 64), 1.0 + offset * 0.05, dtype=np.float32)
    assert _extract_scalable_faces(planar, truncation_voxels, pose=_rotation_pose(35.0, 35.0)) > 0


@pytest.mark.parametrize("truncation_voxels", [2.0, 4.0])
@pytest.mark.parametrize("offset", [0.0, 0.25, 0.5, 0.75])
def test_tensor_planar_subvoxel_offsets_preserve_surface(truncation_voxels, offset):
    if not _has_open3d_cuda():
        pytest.skip("Open3D CUDA device required")
    depth = np.full((64, 64), 1.0 + offset * 0.05, dtype=np.float32)
    assert _extract_tensor_faces(depth, truncation_voxels) > 0


@pytest.mark.parametrize("truncation_voxels", [2.0, 4.0])
@pytest.mark.parametrize("offset", [0.0, 0.25, 0.5, 0.75])
def test_tensor_slanted_and_rotated_preserve_surface(truncation_voxels, offset):
    if not _has_open3d_cuda():
        pytest.skip("Open3D CUDA device required")
    slanted = _slanted_plane_depth(64, 64, 50.0, 45.0, 1.5 + offset * 0.05)
    assert _extract_tensor_faces(slanted, truncation_voxels) > 0
    planar = np.full((64, 64), 1.0 + offset * 0.05, dtype=np.float32)
    assert _extract_tensor_faces(planar, truncation_voxels, pose=_rotation_pose(35.0, 35.0)) > 0


@pytest.mark.parametrize("depth_value", [2.1, 3.7])
@pytest.mark.parametrize("truncation_voxels", [4.0, 24.0])
def test_tensor_wide_band_within_bound_preserves_surface(depth_value, truncation_voxels):
    if not _has_open3d_cuda():
        pytest.skip("Open3D CUDA device required")
    depth = np.full((64, 64), depth_value, dtype=np.float32)
    assert _extract_tensor_faces(depth, truncation_voxels, depth_max=10.0) > 0


@pytest.mark.parametrize("case", ["tensor_exception", "tensor_empty", "scalable_empty"])
def test_render_tile_mesh_logs_warning_on_empty_extraction_with_valid_depth(monkeypatch, case):
    tensor_backend = case.startswith("tensor_")
    messages: list[str] = []

    class FakeTensor:
        def __init__(self, value, dtype=None):
            self.value = np.asarray(value)

        def to(self, device):
            return self

        def numpy(self):
            return self.value

    class FakeTensorVolume:
        def __init__(self, **kwargs):
            pass

        def compute_unique_block_coordinates(self, *args):
            return SimpleNamespace(shape=(0,))

        def extract_triangle_mesh(self, weight_threshold):
            if case == "tensor_exception":
                raise RuntimeError("Tensor has shape {0}")
            return SimpleNamespace(
                vertex=SimpleNamespace(positions=FakeTensor(np.empty((0, 3)))),
                triangle=SimpleNamespace(indices=FakeTensor(np.empty((0, 3), dtype=np.int32))),
            )

    class FakeScalableVolume:
        def __init__(self, **kwargs):
            pass

        def integrate(self, *args):
            pass

        def extract_triangle_mesh(self):
            return SimpleNamespace(has_triangles=lambda: False)

    fake_open3d = SimpleNamespace(
        core=SimpleNamespace(
            float32=object(),
            float64=object(),
            int32=object(),
            Tensor=FakeTensor,
            Device=lambda name: name,
            cuda=SimpleNamespace(synchronize=lambda: None),
        ),
        camera=SimpleNamespace(PinholeCameraIntrinsic=lambda *args: object()),
        geometry=SimpleNamespace(
            Image=lambda value: object(),
            RGBDImage=SimpleNamespace(create_from_color_and_depth=lambda *args, **kwargs: object()),
        ),
        pipelines=SimpleNamespace(
            integration=SimpleNamespace(
                ScalableTSDFVolume=FakeScalableVolume,
                TSDFVolumeColorType=SimpleNamespace(NoColor=object()),
            )
        ),
        t=SimpleNamespace(
            geometry=SimpleNamespace(VoxelBlockGrid=FakeTensorVolume, TriangleMesh=object)
        ),
    )

    monkeypatch.setitem(sys.modules, "open3d", fake_open3d)
    monkeypatch.setitem(sys.modules, "gsplat", SimpleNamespace(rasterization=object()))
    monkeypatch.setattr(tile_render, "log_message", messages.append)
    monkeypatch.setattr(tile_render, "_open3d_cuda_device", lambda *args: "CPU:0")
    monkeypatch.setattr(tile_render, "_open3d_depth_image", lambda depth, device: object())
    monkeypatch.setattr(tile_render, "_check_tensor_vram_budget", lambda *args: None)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (2**30, 2**30))
    monkeypatch.setattr(virtual_depth, "_fibonacci_directions", lambda count: np.zeros((count, 3)))
    monkeypatch.setattr(
        virtual_depth, "_camera_matrices", lambda eye, target: (np.eye(4), np.eye(4))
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

    vertices, faces, valid_pixels = tile_render._render_tile_mesh(
        GaussianData(),
        np.array([0]),
        np.zeros(3),
        1.0,
        0.1,
        2.0,
        1,
        (2, 2),
        60.0,
        0.0,
        1.2,
        3.0,
        "cpu",
        "Z",
        tsdf_settings={
            "backend": "open3d_tensor" if tensor_backend else "open3d_scalable",
            "open3d_tensor": {"block_count": 1},
        },
        tile_key=(0, 0),
    )

    assert len(vertices) == 0
    assert len(faces) == 0
    assert valid_pixels == 4
    expected_backend = "open3d_tensor" if tensor_backend else "open3d_scalable"
    assert any(
        "warning: TSDF extraction produced 0 faces despite 4 valid depth pixels" in msg
        and f"backend={expected_backend}" in msg
        and "truncation_voxels=2" in msg
        for msg in messages
    )


@pytest.mark.parametrize(
    ("valid_pixels", "raw_faces", "clipped_faces", "expected_status"),
    [
        (0, 0, 0, "empty-depth"),
        (12, 0, 0, "empty-after-extraction"),
        (12, 1, 0, "empty-after-clip"),
    ],
)
def test_reconstruct_stitched_distinguishes_empty_tile_statuses(
    tmp_path, monkeypatch, valid_pixels, raw_faces, clipped_faces, expected_status
):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(torch.cuda, "set_device", lambda device: None)
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda device=None: None)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda device=None: 0)
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: False)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)

    call_index = 0

    def fake_render(*args, **kwargs):
        nonlocal call_index
        is_target = call_index == 0
        call_index += 1
        verts = np.asarray([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
        faces = np.asarray([[0, 1, 2]], dtype=np.int64)
        if not is_target:
            return verts, faces, 10
        if raw_faces:
            return verts, faces, valid_pixels
        return np.empty((0, 3)), np.empty((0, 3), dtype=np.int64), valid_pixels

    clip_call_index = 0

    def fake_clip(vertices, faces, clip_lower, clip_upper):
        nonlocal clip_call_index
        is_target = clip_call_index == 0
        clip_call_index += 1
        if not is_target or clipped_faces:
            return vertices, faces
        return np.empty((0, 3)), np.empty((0, 3), dtype=np.int64)

    monkeypatch.setattr(stitched, "_render_tile_mesh", fake_render)
    monkeypatch.setattr(stitched, "clip_tile", fake_clip)

    source = tmp_path / "scene.ply"
    _write_minimal_ply(source)
    cfg = _sample_config("open3d_scalable")
    cfg["pipelines"]["reconstruction"]["virtual_depth"]["median_backend"] = "torch"
    cfg["pipelines"]["reconstruction"]["tiling"].update({"tile_size": 10.0, "overlap": 0.0})
    for stage in cfg["pipelines"]["mesh_postprocess"].values():
        if "enabled" in stage:
            stage["enabled"] = False
    plane_flattening = cfg["pipelines"]["mesh_postprocess"]["plane_flattening"]
    for key in ("floor", "stairs", "walls", "ceiling"):
        plane_flattening[key] = False
    plane_flattening["semantic"]["enabled"] = False
    cfg_path = _write_config(tmp_path, cfg)

    stitched.reconstruct_stitched(
        source,
        tmp_path / "out.usdc",
        config_module.load_config(cfg_path),
        device_name="cuda:0",
        work_dir=tmp_path / "work",
        report_path=tmp_path / "report.json",
    )

    import json

    report = json.loads((tmp_path / "report.json").read_text(encoding="utf-8"))
    assert report["tiles"][0]["status"] == expected_status
