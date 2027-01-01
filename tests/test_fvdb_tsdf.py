"""Unit and CUDA integration tests for the fvdb_sparse TSDF backend."""

from __future__ import annotations

import importlib
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import yaml

from gs_tiled_depth import fvdb_tsdf, stitched
from gs_tiled_depth.config import load_config

PROJECT_ROOT = Path(__file__).parents[1]


def sample_config() -> dict:
    return yaml.safe_load((PROJECT_ROOT / "pipeline_config.indoor.sample.yaml").read_text())


def _has_fvdb_cuda() -> bool:
    return torch.cuda.is_available() and importlib.util.find_spec("fvdb") is not None


@pytest.mark.parametrize(
    ("setting", "value", "message"),
    [
        (
            "fvdb_sparse.weight_threshold",
            -0.1,
            r"tsdf\.fvdb_sparse\.weight_threshold must be ≥ 0",
        ),
        (
            "fvdb_sparse.vram_budget_mib",
            0,
            "tsdf.fvdb_sparse.vram_budget_mib must be an integer ≥ 1",
        ),
        (
            "fvdb_sparse.unknown_option",
            1,
            r"unknown setting tsdf\.fvdb_sparse\.unknown_option",
        ),
    ],
)
def test_fvdb_tsdf_settings_are_validated(tmp_path, setting, value, message):
    config = sample_config()
    tsdf = config["pipelines"]["reconstruction"]["tsdf"]
    tsdf["backend"] = "fvdb_sparse"
    parts = setting.split(".")
    target = tsdf
    for part in parts[:-1]:
        target = target.setdefault(part, {})
    target[parts[-1]] = value
    path = tmp_path / "invalid-fvdb-tsdf.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        load_config(path)


def test_fvdb_tsdf_backend_settings_are_loaded(tmp_path):
    config = sample_config()
    config["pipelines"]["reconstruction"]["tsdf"].update(
        {
            "backend": "fvdb_sparse",
            "truncation_voxels": 4.0,
            "fvdb_sparse": {
                "weight_threshold": 0.5,
                "vram_budget_mib": 2048,
            },
        }
    )
    path = tmp_path / "fvdb-tsdf.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    tsdf = load_config(path)["pipelines"]["reconstruction"]["tsdf"]
    assert tsdf["backend"] == "fvdb_sparse"
    assert tsdf["fvdb_sparse"] == {
        "weight_threshold": 0.5,
        "vram_budget_mib": 2048,
    }


def test_import_fvdb_raises_clear_error_when_missing(monkeypatch):
    def _missing(name):
        raise ImportError(f"No module named '{name}'")

    monkeypatch.setattr(importlib, "import_module", _missing)
    with pytest.raises(RuntimeError, match="fvdb_sparse.*fvdb-core"):
        fvdb_tsdf.import_fvdb()


def test_fvdb_volume_constructor_validation():
    with pytest.raises(ValueError, match="voxel_size"):
        fvdb_tsdf.FvdbSparseTsdfVolume(voxel_size=0.0, truncation_voxels=4.0, device="cpu")
    with pytest.raises(ValueError, match="truncation_voxels"):
        fvdb_tsdf.FvdbSparseTsdfVolume(voxel_size=0.03, truncation_voxels=16.0, device="cpu")
    with pytest.raises(ValueError, match="vram_budget_mib"):
        fvdb_tsdf.FvdbSparseTsdfVolume(
            voxel_size=0.03, truncation_voxels=4.0, device="cpu", vram_budget_mib=0
        )
    with pytest.raises(ValueError, match="weight_threshold"):
        fvdb_tsdf.FvdbSparseTsdfVolume(
            voxel_size=0.03, truncation_voxels=4.0, device="cpu", weight_threshold=-1.0
        )


def _make_fake_fvdb(calls: list[dict], *, weights: torch.Tensor | None = None):
    class FakeGrid:
        def __init__(
            self, ijk: torch.Tensor, voxel_size: float, origin: tuple[float, float, float]
        ):
            self.ijk = ijk
            self.voxel_size = voxel_size
            self.origin = origin

        @property
        def num_voxels(self) -> int:
            return int(self.ijk.shape[0])

        @classmethod
        def from_zero_voxels(cls, device, voxel_size, origin):
            return cls(torch.empty((0, 3), dtype=torch.int32, device=device), voxel_size, origin)

        @classmethod
        def from_ijk(cls, ijk, voxel_size, origin):
            calls.append({"op": "from_ijk", "count": int(ijk.shape[0])})
            return cls(ijk, voxel_size, origin)

        def ijk_to_index(self, ijk):
            return torch.arange(ijk.shape[0], dtype=torch.int64, device=ijk.device)

        def integrate_tsdf(
            self,
            trunc_dist,
            proj,
            c2w,
            tsdf,
            cur_weights,
            depth,
            weight_image,
        ):
            calls.append(
                {
                    "op": "integrate_tsdf",
                    "trunc_dist": trunc_dist,
                    "proj": proj.clone(),
                    "c2w": c2w.clone(),
                    "depth": depth.clone(),
                    "weight_image": weight_image.clone(),
                }
            )
            w = (
                weights.clone()
                if weights is not None
                else torch.tensor([0.0, 1.0, 2.0], dtype=torch.float32)
            )
            ijk = torch.arange(len(w) * 3, dtype=torch.int32).reshape(-1, 3)
            t = torch.linspace(-0.5, 0.5, steps=len(w), dtype=torch.float32)
            return FakeGrid(ijk, self.voxel_size, self.origin), t, w

        def marching_cubes(self, field, level=0.0):
            calls.append({"op": "marching_cubes", "field_len": int(field.shape[0]), "level": level})
            verts = torch.tensor(
                [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=torch.float32
            )
            faces = torch.tensor([[0, 1, 2]], dtype=torch.int64)
            return verts, faces, torch.zeros((3, 3), dtype=torch.int64)

    return SimpleNamespace(Grid=FakeGrid)


def test_fvdb_volume_masks_invalid_depth_and_filters_weights(monkeypatch):
    calls: list[dict] = []
    fake_fvdb = _make_fake_fvdb(calls, weights=torch.tensor([0.0, 0.5, 2.0]))
    monkeypatch.setattr(fvdb_tsdf, "import_fvdb", lambda: fake_fvdb)

    vol = fvdb_tsdf.FvdbSparseTsdfVolume(
        voxel_size=0.05,
        truncation_voxels=4.0,
        device="cpu",
        weight_threshold=0.5,
    )
    # All-zero depth skips integration entirely.
    assert vol.integrate(torch.zeros((4, 4)), np.eye(3), np.eye(4)) == 0
    assert calls == []

    # Mixed valid/invalid depth passes explicit zero weight for depth == 0
    # and offsets cx/cy by -0.5.
    depth = torch.zeros((4, 4), dtype=torch.float32)
    depth[1:3, 1:3] = 2.0
    intr = np.array([[10.0, 0.0, 2.0], [0.0, 10.0, 2.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    assert vol.integrate(depth, intr, np.eye(4)) == 4
    integrate_call = calls[0]
    assert integrate_call["op"] == "integrate_tsdf"
    assert integrate_call["trunc_dist"] == pytest.approx(0.2)
    assert integrate_call["proj"][0, 2].item() == pytest.approx(1.5)
    assert integrate_call["proj"][1, 2].item() == pytest.approx(1.5)
    torch.testing.assert_close(integrate_call["weight_image"], (depth > 0).to(torch.float32))

    # Only the voxel with weight 2.0 (> 0.5) should survive filtering.
    verts, faces = vol.extract_triangle_mesh()
    assert {"op": "from_ijk", "count": 1} in calls
    assert {"op": "marching_cubes", "field_len": 1, "level": 0.0} in calls
    assert verts.dtype == np.float64
    assert faces.dtype == np.int64
    assert faces.flags["C_CONTIGUOUS"]
    # Winding is flipped from [0, 1, 2] to [0, 2, 1].
    np.testing.assert_array_equal(faces, np.array([[0, 2, 1]], dtype=np.int64))
    vol.release()
    assert vol.active_voxel_count == 0


def test_fvdb_volume_reports_oom(monkeypatch):
    class OomGrid:
        num_voxels = 0

        @classmethod
        def from_zero_voxels(cls, device, voxel_size, origin):
            return cls()

        def integrate_tsdf(self, *args, **kwargs):
            raise RuntimeError("CUDA out of memory while allocating sparse grid")

    monkeypatch.setattr(fvdb_tsdf, "import_fvdb", lambda: SimpleNamespace(Grid=OomGrid))
    vol = fvdb_tsdf.FvdbSparseTsdfVolume(
        voxel_size=0.05, truncation_voxels=4.0, device="cpu", vram_budget_mib=128
    )
    depth = torch.full((4, 4), 2.0, dtype=torch.float32)
    with pytest.raises(RuntimeError, match="out of GPU memory.*vram_budget_mib=128"):
        vol.integrate(depth, np.eye(3), np.eye(4))


def test_reclaim_excess_cuda_cache_threshold(monkeypatch):
    calls: list[str] = []
    monkeypatch.setattr(fvdb_tsdf, "import_fvdb", lambda: _make_fake_fvdb([]))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (8 * 1024**3, 12 * 1024**3))
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: calls.append("empty_cache"))

    vol = fvdb_tsdf.FvdbSparseTsdfVolume(
        voxel_size=0.05,
        truncation_voxels=4.0,
        device="cpu",
    )
    vol._device = torch.device("cuda:0")
    threshold = fvdb_tsdf.FVDB_EXCESS_CACHE_RECLAIM_BYTES
    # Below threshold: should not flush cache.
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda device: 100 * 1024**2)
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda device: 100 * 1024**2 + threshold - 1)
    vol._reclaim_excess_cuda_cache()
    assert calls == []

    # At threshold: should flush cache.
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda device: 100 * 1024**2 + threshold)
    vol._reclaim_excess_cuda_cache()
    assert calls == ["empty_cache"]


def test_checkpoint_generation_includes_fvdb_settings(monkeypatch):
    monkeypatch.setattr(fvdb_tsdf, "fvdb_core_version", lambda: "0.3.0+pt28.cu128")
    common = dict(
        source_sha256="abc",
        tile_size=10.0,
        overlap=1.0,
        voxel_size=0.03,
        views=24,
        resolution=(768, 768),
        fov_degrees=60.0,
        alpha_threshold=0.5,
        camera_margin=1.35,
        clip_radius_factor=1.15,
        truncation_voxels=4.0,
        anchor_center=None,
        anchor_size=None,
        weld_match_tolerance_voxels=0.25,
        seam_plane_tolerance_voxels=0.0001,
        normalization_scale=1.0,
        normalization_center=np.zeros(3),
        normalized_tile_size=10.0,
        normalized_overlap=1.0,
        normalized_voxel_size=0.03,
        depth_method="expected",
        camera_layout="orbit",
        nbv_settings={},
        meters_per_unit=1.0,
        use_3d_tiling=False,
        vertical_tile_size=None,
        vertical_overlap=0.0,
        vertical_grid_origin=0.0,
        normalized_vertical_origin=None,
        floater_removal={"enabled": False},
        tile_simplification_enabled=False,
        tile_simplification_ratio=1.0,
        tile_simplification_preserve_border=True,
        up_axis="Y",
        selected_tiles=None,
    )
    gen_scalable = stitched._build_generation_metadata(
        tsdf_backend="open3d_scalable",
        tsdf_settings={"backend": "open3d_scalable"},
        **common,
    )
    gen_fvdb = stitched._build_generation_metadata(
        tsdf_backend="fvdb_sparse",
        tsdf_settings={
            "backend": "fvdb_sparse",
            "fvdb_sparse": {"weight_threshold": 0.5, "vram_budget_mib": 2048},
        },
        **common,
    )
    assert "tsdf_backend" not in gen_scalable
    assert gen_fvdb["tsdf_backend"] == "fvdb_sparse"
    assert gen_fvdb["tsdf_core_depth_masking"] == 1
    assert gen_fvdb["fvdb_core_version"] == "0.3.0+pt28.cu128"
    assert gen_fvdb["tsdf_settings"]["fvdb_sparse"] == {
        "weight_threshold": 0.5,
        "vram_budget_mib": 2048,
    }


@pytest.mark.skipif(not _has_fvdb_cuda(), reason="requires CUDA and fvdb-core")
def test_fvdb_synthetic_plane_matches_open3d_cuda():
    import open3d as o3d

    device = torch.device("cuda:0")
    voxel_size = 0.05
    trunc_voxels = 4.0
    width, height = 128, 128
    focal = 100.0
    intr = np.array(
        [[focal, 0.0, width / 2.0], [0.0, focal, height / 2.0], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    w2c = np.eye(4, dtype=np.float64)
    depth_np = np.full((height, width), 2.0, dtype=np.float32)
    depth_np[:16, :] = 0.0
    depth_np[-16:, :] = 0.0
    depth_np[:, :16] = 0.0
    depth_np[:, -16:] = 0.0

    # Open3D reference
    o3d_vol = o3d.pipelines.integration.ScalableTSDFVolume(
        voxel_length=voxel_size,
        sdf_trunc=voxel_size * trunc_voxels,
        color_type=o3d.pipelines.integration.TSDFVolumeColorType.NoColor,
    )
    color = o3d.geometry.Image(np.zeros((height, width, 3), dtype=np.uint8))
    rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
        color,
        o3d.geometry.Image(depth_np),
        depth_scale=1.0,
        depth_trunc=5.0,
        convert_rgb_to_intensity=False,
    )
    o3d_intr = o3d.camera.PinholeCameraIntrinsic(
        width, height, focal, focal, width / 2.0 - 0.5, height / 2.0 - 0.5
    )
    o3d_vol.integrate(rgbd, o3d_intr, w2c)
    o3d_mesh = o3d_vol.extract_triangle_mesh()
    o3d_v = np.asarray(o3d_mesh.vertices)
    o3d_f = np.asarray(o3d_mesh.triangles)
    o3d_n = np.cross(
        o3d_v[o3d_f[:, 1]] - o3d_v[o3d_f[:, 0]], o3d_v[o3d_f[:, 2]] - o3d_v[o3d_f[:, 0]]
    )
    o3d_nz = o3d_n[:, 2] / (np.linalg.norm(o3d_n, axis=1) + 1e-12)

    # fVDB volume
    vol = fvdb_tsdf.FvdbSparseTsdfVolume(
        voxel_size=voxel_size,
        truncation_voxels=trunc_voxels,
        device=device,
        weight_threshold=0.0,
    )
    try:
        valid_count = vol.integrate(torch.as_tensor(depth_np, device=device), intr, w2c)
        assert valid_count == int(np.count_nonzero(depth_np))
        fv_v, fv_f = vol.extract_triangle_mesh()
    finally:
        vol.release()

    assert len(fv_f) > 0
    assert np.allclose(fv_v[:, 2], 2.0, atol=voxel_size * 0.1)
    fv_n = np.cross(fv_v[fv_f[:, 1]] - fv_v[fv_f[:, 0]], fv_v[fv_f[:, 2]] - fv_v[fv_f[:, 0]])
    fv_nz = fv_n[:, 2] / (np.linalg.norm(fv_n, axis=1) + 1e-12)
    assert np.sign(fv_nz.mean()) == np.sign(o3d_nz.mean())
    assert abs(fv_nz.mean()) > 0.99

    # Increasing weight_threshold above observed weight (1.0) produces an empty mesh.
    vol_high = fvdb_tsdf.FvdbSparseTsdfVolume(
        voxel_size=voxel_size,
        truncation_voxels=trunc_voxels,
        device=device,
        weight_threshold=1.5,
    )
    try:
        vol_high.integrate(torch.as_tensor(depth_np, device=device), intr, w2c)
        hv, hf = vol_high.extract_triangle_mesh()
        assert len(hv) == 0 and len(hf) == 0
    finally:
        vol_high.release()


def test_reconstruct_single_tile_passes_clip_bounds_to_fvdb_sparse(monkeypatch, tmp_path):
    captured: dict = {}

    def fake_render(*_args, **kwargs):
        captured["clip_lower"] = kwargs.get("clip_lower")
        captured["clip_upper"] = kwargs.get("clip_upper")
        return np.empty((0, 3), dtype=np.float64), np.empty((0, 3), dtype=np.int64), 0

    monkeypatch.setattr(stitched, "_render_tile_mesh", fake_render)
    monkeypatch.setattr(stitched.torch.cuda, "reset_peak_memory_stats", lambda *_a: None)
    monkeypatch.setattr(stitched.torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(stitched.torch.cuda, "max_memory_allocated", lambda *_a: 0)
    clip_lo = np.array([0.0, 0.0], dtype=np.float64)
    clip_hi = np.array([1.0, 1.0], dtype=np.float64)
    stitched._reconstruct_single_tile(
        key=(0, 0),
        tile_label="[tile 1/1]",
        tile_bounds=(clip_lo, clip_hi, clip_lo, clip_hi),
        normalized_minimum=np.array([0.0, 0.0, 0.0]),
        normalized_maximum=np.array([1.0, 1.0, 1.0]),
        run_root=tmp_path,
        run_hash="h",
        tsdf_backend="fvdb_sparse",
        use_3d_tiling=False,
        core_counts={(0, 0): 1},
        candidate_indices={(0, 0): np.array([0], dtype=np.int64)},
        data=object(),
        normalization_center=np.zeros(3),
        normalization_scale=1.0,
        normalized_voxel_size=0.05,
        truncation_voxels=4.0,
        views=4,
        resolution=(64, 64),
        fov_degrees=60.0,
        alpha_threshold=0.5,
        camera_margin=1.1,
        clip_radius_factor=2.0,
        device=torch.device("cpu"),
        up_axis="Z",
        profiler=None,
        tsdf_settings={"backend": "fvdb_sparse"},
        depth_method="expected",
        camera_layout="orbit",
        nbv_settings={},
        meters_per_unit=1.0,
        artifact_dir=None,
        shared_volume=None,
        capture=None,
        capture_tile=lambda *_a: None,
        tile_simplification_enabled=False,
        tile_simplification_ratio=1.0,
        tile_simplification_preserve_border=True,
        run_gpu_peak_memory_bytes=0,
    )
    np.testing.assert_array_equal(captured["clip_lower"], clip_lo)
    np.testing.assert_array_equal(captured["clip_upper"], clip_hi)
