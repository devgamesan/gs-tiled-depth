"""Unit and regression tests for commercial ONNX stereo depth and hybrid merging."""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import yaml

from gs_tiled_depth.config import _validate
from gs_tiled_depth.stereo_depth import (
    DEFAULT_STEREO_SETTINGS,
    StereoDepthEstimator,
    _compute_inference_size,
    _pad_to_multiple,
    _prepare_stereo_input,
    _resolve_trt_cache_dir,
    compute_adaptive_baseline,
    compute_lr_occlusion_mask,
    disparity_to_depth,
    merge_hybrid_depth,
    render_stereo_depth_view,
    stereo_right_world_to_camera,
)
from gs_tiled_depth.stitched import _build_generation_metadata


class _FakeSession:
    def __init__(self, output_value: float = 10.0) -> None:
        self.output_value = output_value
        self.calls = 0
        self.last_feeds: dict[str, np.ndarray] = {}

    def get_inputs(self):
        return [SimpleNamespace(name="left_image"), SimpleNamespace(name="right_image")]

    def get_outputs(self):
        return [SimpleNamespace(name="disparity")]

    def run(self, output_names, feeds):
        del output_names
        self.calls += 1
        self.last_feeds = feeds
        batch, _, height, width = feeds["left_image"].shape
        return [np.full((batch, 1, height, width), self.output_value, dtype=np.float32)]


def _base_config() -> dict:
    sample_path = Path(__file__).resolve().parents[1] / "pipeline_config.indoor.sample.yaml"
    return yaml.safe_load(sample_path.read_text(encoding="utf-8"))


def _metadata_kwargs(**overrides):
    kwargs = {
        "source_sha256": "abc123",
        "tile_size": 10.0,
        "overlap": 1.0,
        "voxel_size": 0.05,
        "views": 24,
        "resolution": (768, 768),
        "fov_degrees": 60.0,
        "alpha_threshold": 0.5,
        "camera_margin": 1.35,
        "clip_radius_factor": 1.15,
        "truncation_voxels": 4.0,
        "anchor_center": None,
        "anchor_size": None,
        "weld_match_tolerance_voxels": 0.25,
        "seam_plane_tolerance_voxels": 0.0001,
        "normalization_scale": 1.0,
        "normalization_center": np.zeros(3, dtype=np.float64),
        "normalized_tile_size": 10.0,
        "normalized_overlap": 1.0,
        "normalized_voxel_size": 0.05,
        "depth_method": "median",
        "camera_layout": "nbv",
        "nbv_settings": {"orbit_views": 24},
        "meters_per_unit": 1.0,
        "tsdf_backend": "open3d_scalable",
        "tsdf_settings": {"backend": "open3d_scalable"},
        "use_3d_tiling": False,
        "vertical_tile_size": None,
        "vertical_overlap": 0.0,
        "vertical_grid_origin": 0.0,
        "normalized_vertical_origin": None,
        "floater_removal": {"enabled": False},
        "tile_simplification_enabled": False,
        "tile_simplification_ratio": 1.0,
        "tile_simplification_preserve_border": True,
        "up_axis": "Y",
        "selected_tiles": None,
        "median_backend": "warp",
    }
    kwargs.update(overrides)
    return kwargs


def test_stereo_right_world_to_camera_shifts_x_translation():
    w2c = torch.eye(4, dtype=torch.float32)
    w2c[0, 3] = 1.5
    right = stereo_right_world_to_camera(w2c, 0.25)
    assert torch.isclose(right[0, 3], torch.tensor(1.25))
    assert torch.isclose(w2c[0, 3], torch.tensor(1.5))
    assert torch.allclose(right[:3, :3], w2c[:3, :3])
    assert torch.allclose(right[1:, 3], w2c[1:, 3])


def test_compute_adaptive_baseline_relative_and_fixed():
    depth = torch.full((4, 4), 10.0, dtype=torch.float32)
    valid = torch.ones((4, 4), dtype=torch.bool)
    assert compute_adaptive_baseline(
        depth, valid, baseline_ratio=0.07, baseline_units_norm=None
    ) == pytest.approx(0.7)
    assert compute_adaptive_baseline(
        depth, valid, baseline_ratio=0.07, baseline_units_norm=0.4
    ) == pytest.approx(0.4)
    assert (
        compute_adaptive_baseline(
            depth, torch.zeros_like(valid), baseline_ratio=0.07, baseline_units_norm=None
        )
        == 0.0
    )


def test_disparity_to_depth_masks_invalid():
    disp = torch.tensor([[10.0, 0.0], [-2.0, float("nan")]], dtype=torch.float32)
    depth = disparity_to_depth(disp, fx=100.0, baseline=0.5)
    assert torch.isclose(depth[0, 0], torch.tensor(5.0))
    assert depth[0, 1].item() == 0.0
    assert depth[1, 0].item() == 0.0
    assert depth[1, 1].item() == 0.0

    disp_low = torch.tensor([[0.5, 1.0, 2.0]], dtype=torch.float32)
    gated = disparity_to_depth(disp_low, fx=100.0, baseline=0.5, min_disparity=1.0)
    assert gated[0, 0].item() == 0.0
    assert gated[0, 1].item() == pytest.approx(50.0)
    assert gated[0, 2].item() == pytest.approx(25.0)


def test_lr_occlusion_mask():
    disp_l2r = torch.full((4, 16), 3.0, dtype=torch.float32)
    disp_r2l = torch.full((4, 16), 3.0, dtype=torch.float32)
    disp_r2l[2, 5] = 9.0  # pixel x=8 projects to x=5, reprojects to 14 -> error 6 > 3
    mask = compute_lr_occlusion_mask(disp_l2r, disp_r2l, reprojection_threshold=3.0)
    assert not bool(mask[:, :3].any())  # out of bounds on left border
    assert bool(mask[1, 8])
    assert not bool(mask[2, 8])
    assert bool(mask[2, 9])


def test_lr_occlusion_mask_subpixel_and_min_disparity():
    disp_l2r = torch.full((2, 16), 3.5, dtype=torch.float32)
    disp_r2l = torch.full((2, 16), 3.5, dtype=torch.float32)
    # At x=8, x_proj = 4.5 -> linear interpolation of r2l[y, 4] and r2l[y, 5]
    disp_r2l[0, 4] = 3.0
    disp_r2l[0, 5] = 4.0  # midpoint = 3.5 -> exact 0.0 error
    disp_r2l[1, 4] = 2.0
    disp_r2l[1, 5] = 2.0  # midpoint = 2.0 -> error 1.5 > 1.0
    mask = compute_lr_occlusion_mask(
        disp_l2r, disp_r2l, reprojection_threshold=1.0, min_disparity=1.0
    )
    assert bool(mask[0, 8])
    assert not bool(mask[1, 8])
    # x=15 has x_proj=11.5 (in bounds); rightmost border x=3 has x_proj=-0.5 (out of bounds)
    assert not bool(mask[0, 3])

    # min_disparity rejects low disparity pixels in l2r and interpolated r2l
    disp_l2r_low = torch.full((2, 16), 0.75, dtype=torch.float32)
    disp_r2l_low = torch.full((2, 16), 0.75, dtype=torch.float32)
    mask_low = compute_lr_occlusion_mask(
        disp_l2r_low, disp_r2l_low, reprojection_threshold=1.5, min_disparity=1.0
    )
    assert not bool(mask_low.any())


def test_merge_hybrid_depth_policy():
    median = torch.full((5, 5), 4.0, dtype=torch.float32)
    stereo = torch.full((5, 5), 3.0, dtype=torch.float32)
    alpha = torch.ones((5, 5), dtype=torch.float32)
    d25 = torch.full((5, 5), 3.98, dtype=torch.float32)
    d75 = torch.full((5, 5), 4.02, dtype=torch.float32)
    stereo_valid = torch.ones((5, 5), dtype=torch.bool)

    # Wide quartile spread -> replaced by stereo
    d25[0, 0], d75[0, 0] = 3.0, 5.0
    # Invalid median -> replaced only when fill_invalid_median=True
    median[0, 4] = 0.0
    # Wide spread but stereo invalid -> falls back to median
    d25[4, 0], d75[4, 0] = 3.0, 5.0
    stereo_valid[4, 0] = False
    # Depth discontinuity -> center and neighbor replaced by stereo
    median[2, 2] = 6.0

    merged_no_fill = merge_hybrid_depth(
        median,
        stereo,
        alpha,
        d25,
        d75,
        stereo_valid,
        near=0.1,
        far=20.0,
        alpha_threshold=0.5,
        voxel_size=0.05,
        hybrid_spread_voxels=2.0,
        fill_invalid_median=False,
    )
    assert merged_no_fill[0, 0].item() == pytest.approx(3.0)
    assert merged_no_fill[0, 4].item() == pytest.approx(0.0)
    assert merged_no_fill[4, 0].item() == pytest.approx(4.0)
    assert merged_no_fill[2, 2].item() == pytest.approx(3.0)
    assert merged_no_fill[4, 4].item() == pytest.approx(4.0)

    merged_fill = merge_hybrid_depth(
        median,
        stereo,
        alpha,
        d25,
        d75,
        stereo_valid,
        near=0.1,
        far=20.0,
        alpha_threshold=0.5,
        voxel_size=0.05,
        hybrid_spread_voxels=2.0,
        fill_invalid_median=True,
    )
    assert merged_fill[0, 4].item() == pytest.approx(3.0)

    # max_depth_diff_ratio rejects large stereo-vs-median divergence on valid median pixels
    stereo_div = stereo.clone()
    stereo_div[0, 0] = 3.5  # |3.5 - 4.0| / 4.0 = 0.125 <= 0.25 -> accepted
    stereo_div[2, 2] = 3.0  # |3.0 - 6.0| / 6.0 = 0.50 > 0.25 -> rejected
    merged_capped = merge_hybrid_depth(
        median,
        stereo_div,
        alpha,
        d25,
        d75,
        stereo_valid,
        near=0.1,
        far=20.0,
        alpha_threshold=0.5,
        voxel_size=0.05,
        hybrid_spread_voxels=2.0,
        fill_invalid_median=True,
        max_depth_diff_ratio=0.25,
    )
    assert merged_capped[0, 0].item() == pytest.approx(3.5)
    assert merged_capped[2, 2].item() == pytest.approx(6.0)
    assert merged_capped[0, 4].item() == pytest.approx(3.0)  # invalid median bypasses ratio check


def test_estimator_padding_lazy_load_and_close():
    tensor = torch.zeros((1, 3, 50, 70), dtype=torch.float32)
    padded, pad_h, pad_w = _pad_to_multiple(tensor, 32)
    assert padded.shape == (1, 3, 64, 96)
    assert (pad_h, pad_w) == (14, 26)

    rgb = torch.ones((50, 70, 3), dtype=torch.float32)
    prepared = _prepare_stereo_input(rgb)
    assert prepared.shape == (1, 3, 64, 96)
    assert prepared[0, 0, 0, 0] == pytest.approx((1.0 - 0.485) / 0.229, rel=1e-5)

    created: list[_FakeSession] = []

    def factory(path, device):
        del path, device
        sess = _FakeSession(output_value=12.5)
        created.append(sess)
        return sess

    estimator = StereoDepthEstimator(device="cpu", session_factory=factory)
    assert not estimator.is_loaded
    d1 = estimator.predict_disparity(rgb, rgb)
    d2 = estimator.predict_disparity(rgb, rgb)
    assert len(created) == 1
    assert created[0].calls == 2
    assert estimator.is_loaded
    assert d1.shape == (50, 70)
    assert d2[0, 0].item() == pytest.approx(12.5)
    estimator.close()
    assert not estimator.is_loaded


def test_config_validation_stereo_and_hybrid():
    for method in ("stereo", "hybrid"):
        cfg = _base_config()
        cfg["pipelines"]["reconstruction"]["virtual_depth"]["method"] = method
        cfg["pipelines"]["reconstruction"]["virtual_depth"]["stereo"] = {
            "model": "foundation_stereo_s",
            "baseline_ratio": 0.05,
            "baseline_units": 0.2,
            "reprojection_threshold": 2.5,
            "hybrid_spread_voxels": 3.0,
        }
        _validate(copy.deepcopy(cfg))

    bad_model = _base_config()
    bad_model["pipelines"]["reconstruction"]["virtual_depth"]["method"] = "stereo"
    bad_model["pipelines"]["reconstruction"]["virtual_depth"]["stereo"] = {"model": "unknown"}
    with pytest.raises(ValueError, match="virtual_depth.stereo.model"):
        _validate(bad_model)

    bad_ratio = _base_config()
    bad_ratio["pipelines"]["reconstruction"]["virtual_depth"]["stereo"] = {"baseline_ratio": 0.0}
    with pytest.raises(ValueError, match="baseline_ratio"):
        _validate(bad_ratio)

    ok_opt = _base_config()
    ok_opt["pipelines"]["reconstruction"]["virtual_depth"]["method"] = "hybrid"
    ok_opt["pipelines"]["reconstruction"]["virtual_depth"]["stereo"] = {
        "inference_max_size": 512,
        "hybrid_min_uncertain_ratio": 0.05,
    }
    _validate(ok_opt)

    ok_none = _base_config()
    ok_none["pipelines"]["reconstruction"]["virtual_depth"]["stereo"] = {
        "inference_max_size": None,
        "hybrid_min_uncertain_ratio": 0.0,
    }
    _validate(ok_none)

    bad_size = _base_config()
    bad_size["pipelines"]["reconstruction"]["virtual_depth"]["stereo"] = {"inference_max_size": 16}
    with pytest.raises(ValueError, match="inference_max_size"):
        _validate(bad_size)

    bad_unc = _base_config()
    bad_unc["pipelines"]["reconstruction"]["virtual_depth"]["stereo"] = {
        "hybrid_min_uncertain_ratio": 1.5
    }
    with pytest.raises(ValueError, match="hybrid_min_uncertain_ratio"):
        _validate(bad_unc)

    ok_gates = _base_config()
    ok_gates["pipelines"]["reconstruction"]["virtual_depth"]["method"] = "hybrid"
    ok_gates["pipelines"]["reconstruction"]["virtual_depth"]["stereo"] = {
        "min_disparity": 1.5,
        "min_alpha": 0.9,
        "hybrid_fill_invalid_median": False,
        "hybrid_max_depth_diff_ratio": 0.3,
    }
    _validate(ok_gates)

    ok_gates_none = _base_config()
    ok_gates_none["pipelines"]["reconstruction"]["virtual_depth"]["stereo"] = {
        "min_alpha": None,
        "hybrid_max_depth_diff_ratio": None,
    }
    _validate(ok_gates_none)

    bad_min_disp = _base_config()
    bad_min_disp["pipelines"]["reconstruction"]["virtual_depth"]["stereo"] = {"min_disparity": 0.0}
    with pytest.raises(ValueError, match="min_disparity"):
        _validate(bad_min_disp)

    bad_min_alpha = _base_config()
    bad_min_alpha["pipelines"]["reconstruction"]["virtual_depth"]["stereo"] = {"min_alpha": 1.2}
    with pytest.raises(ValueError, match="min_alpha"):
        _validate(bad_min_alpha)

    bad_fill = _base_config()
    bad_fill["pipelines"]["reconstruction"]["virtual_depth"]["stereo"] = {
        "hybrid_fill_invalid_median": "yes"
    }
    with pytest.raises(ValueError, match="hybrid_fill_invalid_median"):
        _validate(bad_fill)

    bad_ratio_cap = _base_config()
    bad_ratio_cap["pipelines"]["reconstruction"]["virtual_depth"]["stereo"] = {
        "hybrid_max_depth_diff_ratio": 0.0
    }
    with pytest.raises(ValueError, match="hybrid_max_depth_diff_ratio"):
        _validate(bad_ratio_cap)


def test_inference_size_and_disparity_upsampling():
    assert _compute_inference_size(768, 768, 512) == (512, 512)
    assert _compute_inference_size(768, 768, None) == (768, 768)
    assert _compute_inference_size(320, 320, 512) == (320, 320)
    assert _compute_inference_size(500, 1000, 512) == (256, 512)

    rgb = torch.zeros((768, 768, 3), dtype=torch.float32)
    sess = _FakeSession(output_value=10.0)
    estimator = StereoDepthEstimator(device="cpu", session_factory=lambda *_: sess)
    disp = estimator.predict_disparity(rgb, rgb, inference_max_size=512)
    assert disp.shape == (768, 768)
    assert sess.last_feeds["left_image"].shape == (1, 3, 512, 512)
    # 10.0 px disparity at 512px scales to 15.0 px at 768px (768 / 512 = 1.5).
    assert disp[384, 384].item() == pytest.approx(15.0, rel=1e-4)


def test_hybrid_view_level_skip(monkeypatch):
    def fake_raster(**kwargs):
        height, width = kwargs["height"], kwargs["width"]
        if kwargs["render_mode"] == "ED":
            return (
                torch.full((1, height, width, 1), 4.0, dtype=torch.float32),
                torch.ones((1, height, width, 1), dtype=torch.float32),
                {},
            )
        raise AssertionError("Stereo RGB render should have been skipped")

    def fake_median(meta, alpha, *, quartiles=None):
        del meta, alpha
        med = torch.full((64, 64), 4.0, dtype=torch.float32)
        if quartiles is not None:
            quartiles["d25"] = torch.full((64, 64), 3.99, dtype=torch.float32)
            quartiles["d75"] = torch.full((64, 64), 4.01, dtype=torch.float32)
        return med

    import gs_tiled_depth.stereo_depth as mod

    monkeypatch.setattr(mod, "_render_opacity_median", fake_median)
    sess = _FakeSession(output_value=10.0)
    estimator = StereoDepthEstimator(device="cpu", session_factory=lambda *_: sess)
    depth, alpha = render_stereo_depth_view(
        fake_raster,
        torch.zeros((1, 3)),
        torch.zeros((1, 4)),
        torch.ones((1, 3)),
        torch.ones((1,)),
        torch.zeros((1, 3)),
        torch.zeros((1, 1, 3)),
        torch.eye(4),
        torch.eye(3).unsqueeze(0),
        64,
        64,
        0.1,
        20.0,
        0.5,
        0.05,
        1.0,
        "hybrid",
        estimator,
        {**DEFAULT_STEREO_SETTINGS, "hybrid_min_uncertain_ratio": 0.02},
        median_backend="torch",
    )
    assert sess.calls == 0
    assert not estimator.is_loaded
    assert depth.shape == (64, 64)
    assert alpha.shape == (64, 64)
    assert torch.allclose(depth, torch.full((64, 64), 4.0))


def test_render_stereo_depth_view_min_alpha_gate():
    def fake_raster(**kwargs):
        height, width = kwargs["height"], kwargs["width"]
        if kwargs["render_mode"] == "ED":
            alpha = torch.full((1, height, width, 1), 0.7, dtype=torch.float32)
            alpha[:, :, width // 2 :, :] = 0.95
            return (
                torch.full((1, height, width, 1), 4.0, dtype=torch.float32),
                alpha,
                {},
            )
        return (
            torch.zeros((2, height, width, 3), dtype=torch.float32),
            torch.ones((2, height, width, 1), dtype=torch.float32),
            {},
        )

    sess = _FakeSession(output_value=8.0)
    estimator = StereoDepthEstimator(device="cpu", session_factory=lambda *_: sess)
    intrinsics = torch.tensor([[[100.0, 0.0, 32.0], [0.0, 100.0, 32.0], [0.0, 0.0, 1.0]]])
    depth, _ = render_stereo_depth_view(
        fake_raster,
        torch.zeros((1, 3)),
        torch.zeros((1, 4)),
        torch.ones((1, 3)),
        torch.ones((1,)),
        torch.zeros((1, 3)),
        torch.zeros((1, 1, 3)),
        torch.eye(4),
        intrinsics,
        64,
        64,
        0.1,
        20.0,
        0.5,
        0.05,
        1.0,
        "stereo",
        estimator,
        {**DEFAULT_STEREO_SETTINGS, "min_alpha": 0.85, "min_disparity": 1.0},
    )
    # Left half has alpha=0.7 < 0.85 -> rejected; right interior has alpha=0.95 -> accepted.
    assert not bool((depth[:, :32] > 0.0).any())
    assert bool((depth[:, 40:] > 0.0).all())


def test_checkpoint_metadata_stability_and_stereo_keys():
    median_meta = _build_generation_metadata(**_metadata_kwargs(depth_method="median"))
    expected_meta = _build_generation_metadata(**_metadata_kwargs(depth_method="expected"))
    assert "virtual_depth_stereo_settings" not in median_meta
    assert "virtual_depth_stereo_settings" not in expected_meta
    assert "virtual_depth_method" not in expected_meta
    assert median_meta["virtual_depth_median_backend"] == "warp"

    stereo_a = _build_generation_metadata(
        **_metadata_kwargs(depth_method="stereo", stereo_settings=dict(DEFAULT_STEREO_SETTINGS))
    )
    assert stereo_a["virtual_depth_stereo_algorithm"] == 3
    stereo_b = _build_generation_metadata(
        **_metadata_kwargs(
            depth_method="stereo",
            stereo_settings={**DEFAULT_STEREO_SETTINGS, "baseline_ratio": 0.12},
        )
    )
    stereo_c = _build_generation_metadata(
        **_metadata_kwargs(
            depth_method="stereo",
            stereo_settings={**DEFAULT_STEREO_SETTINGS, "min_disparity": 3.0},
        )
    )
    hybrid_meta = _build_generation_metadata(
        **_metadata_kwargs(depth_method="hybrid", stereo_settings=dict(DEFAULT_STEREO_SETTINGS))
    )
    hashes = [
        hashlib.sha256(json.dumps(m, sort_keys=True).encode()).hexdigest()
        for m in (median_meta, expected_meta, stereo_a, stereo_b, stereo_c, hybrid_meta)
    ]
    assert len(set(hashes)) == 6


def test_resolve_trt_cache_dir(monkeypatch, tmp_path):
    explicit = tmp_path / "custom_trt_cache"
    monkeypatch.setenv("GS_TILED_DEPTH_TRT_CACHE_DIR", str(explicit))
    assert _resolve_trt_cache_dir() == explicit
    assert explicit.is_dir()

    monkeypatch.delenv("GS_TILED_DEPTH_TRT_CACHE_DIR", raising=False)
    xdg = tmp_path / "xdg"
    monkeypatch.setenv("XDG_CACHE_HOME", str(xdg))
    default_dir = _resolve_trt_cache_dir()
    assert default_dir == xdg / "gs-tiled-depth" / "trt_cache"
    assert default_dir.is_dir()

    unwritable_file = tmp_path / "not_a_dir"
    unwritable_file.write_text("x", encoding="utf-8")
    monkeypatch.setenv("GS_TILED_DEPTH_TRT_CACHE_DIR", str(unwritable_file))
    assert _resolve_trt_cache_dir() is None


def _install_fake_ort(
    monkeypatch,
    *,
    available_providers: list[str],
    session_hook,
):
    import sys

    class _FakeOptions:
        log_severity_level = 0

    fake_ort = SimpleNamespace(
        set_default_logger_severity=lambda _level: None,
        preload_dlls=lambda directory="": None,
        get_available_providers=lambda: list(available_providers),
        SessionOptions=_FakeOptions,
        InferenceSession=session_hook,
    )
    monkeypatch.setitem(sys.modules, "onnxruntime", fake_ort)


def test_ensure_session_uses_trt_fp16_with_cache(monkeypatch, tmp_path):
    import gs_tiled_depth.stereo_depth as mod

    cache_dir = tmp_path / "trt_cache"
    monkeypatch.setenv("GS_TILED_DEPTH_TRT_CACHE_DIR", str(cache_dir))
    monkeypatch.delenv("GS_TILED_DEPTH_STEREO_DISABLE_TRT", raising=False)
    monkeypatch.setattr(mod, "_preload_tensorrt_libs", lambda: True)
    monkeypatch.setattr(mod, "resolve_stereo_model_path", lambda *_: Path("/tmp/fake.onnx"))

    calls: list[list] = []

    class _FakeTrtSession(_FakeSession):
        def get_providers(self):
            return ["TensorrtExecutionProvider", "CUDAExecutionProvider", "CPUExecutionProvider"]

    def fake_inference_session(model_path, sess_options=None, providers=None):
        del model_path, sess_options
        calls.append(providers)
        return _FakeTrtSession()

    _install_fake_ort(
        monkeypatch,
        available_providers=[
            "TensorrtExecutionProvider",
            "CUDAExecutionProvider",
            "CPUExecutionProvider",
        ],
        session_hook=fake_inference_session,
    )

    estimator = StereoDepthEstimator(device="cuda:1")
    estimator._ensure_session()

    assert len(calls) == 1
    trt_name, trt_opts = calls[0][0]
    assert trt_name == "TensorrtExecutionProvider"
    assert trt_opts == {
        "device_id": 1,
        "trt_fp16_enable": True,
        "trt_engine_cache_enable": True,
        "trt_engine_cache_path": str(cache_dir),
    }
    assert calls[0][1] == ("CUDAExecutionProvider", {"device_id": 1})
    assert calls[0][2] == "CPUExecutionProvider"
    assert estimator._use_cuda_iobinding is True


def test_ensure_session_falls_back_to_cuda_on_trt_error(monkeypatch, tmp_path):
    import gs_tiled_depth.stereo_depth as mod

    monkeypatch.setenv("GS_TILED_DEPTH_TRT_CACHE_DIR", str(tmp_path / "trt_cache"))
    monkeypatch.delenv("GS_TILED_DEPTH_STEREO_DISABLE_TRT", raising=False)
    monkeypatch.setattr(mod, "_preload_tensorrt_libs", lambda: True)
    monkeypatch.setattr(mod, "resolve_stereo_model_path", lambda *_: Path("/tmp/fake.onnx"))

    calls: list[list] = []

    class _FakeCudaSession(_FakeSession):
        def get_providers(self):
            return ["CUDAExecutionProvider", "CPUExecutionProvider"]

    def fake_inference_session(model_path, sess_options=None, providers=None):
        del model_path, sess_options
        calls.append(providers)
        if (
            providers
            and isinstance(providers[0], tuple)
            and providers[0][0] == ("TensorrtExecutionProvider")
        ):
            raise RuntimeError("TRT init boom")
        return _FakeCudaSession()

    _install_fake_ort(
        monkeypatch,
        available_providers=[
            "TensorrtExecutionProvider",
            "CUDAExecutionProvider",
            "CPUExecutionProvider",
        ],
        session_hook=fake_inference_session,
    )

    estimator = StereoDepthEstimator(device="cuda:0")
    estimator._ensure_session()

    assert len(calls) == 2
    assert calls[0][0][0] == "TensorrtExecutionProvider"
    assert calls[1] == [("CUDAExecutionProvider", {"device_id": 0}), "CPUExecutionProvider"]
    assert estimator._use_cuda_iobinding is True


def test_ensure_session_skips_trt_when_disabled_or_missing_and_cpu(monkeypatch):
    import gs_tiled_depth.stereo_depth as mod

    monkeypatch.setattr(mod, "resolve_stereo_model_path", lambda *_: Path("/tmp/fake.onnx"))

    calls: list[list] = []

    class _FakeFallbackSession(_FakeSession):
        def __init__(self, active):
            super().__init__()
            self._active = active

        def get_providers(self):
            return self._active

    def fake_inference_session(model_path, sess_options=None, providers=None):
        del model_path, sess_options
        calls.append(providers)
        active = (
            ["CPUExecutionProvider"]
            if providers == ["CPUExecutionProvider"]
            else [
                "CUDAExecutionProvider",
                "CPUExecutionProvider",
            ]
        )
        return _FakeFallbackSession(active)

    _install_fake_ort(
        monkeypatch,
        available_providers=[
            "TensorrtExecutionProvider",
            "CUDAExecutionProvider",
            "CPUExecutionProvider",
        ],
        session_hook=fake_inference_session,
    )

    # Disabled via env var
    monkeypatch.setenv("GS_TILED_DEPTH_STEREO_DISABLE_TRT", "1")
    monkeypatch.setattr(mod, "_preload_tensorrt_libs", lambda: True)
    est_disabled = StereoDepthEstimator(device="cuda:0")
    est_disabled._ensure_session()
    assert calls[-1] == [("CUDAExecutionProvider", {"device_id": 0}), "CPUExecutionProvider"]
    assert est_disabled._use_cuda_iobinding is True

    # TensorRT libraries missing
    monkeypatch.delenv("GS_TILED_DEPTH_STEREO_DISABLE_TRT", raising=False)
    monkeypatch.setattr(mod, "_preload_tensorrt_libs", lambda: False)
    est_missing = StereoDepthEstimator(device="cuda:0")
    est_missing._ensure_session()
    assert calls[-1] == [("CUDAExecutionProvider", {"device_id": 0}), "CPUExecutionProvider"]
    assert est_missing._use_cuda_iobinding is True

    # CPU device
    est_cpu = StereoDepthEstimator(device="cpu")
    est_cpu._ensure_session()
    assert calls[-1] == ["CPUExecutionProvider"]
    assert est_cpu._use_cuda_iobinding is False


def test_hybrid_fill_invalid_median_does_not_skip_when_median_invalid(monkeypatch):
    def fake_raster(**kwargs):
        height, width = kwargs["height"], kwargs["width"]
        if kwargs["render_mode"] == "ED":
            return (
                torch.full((1, height, width, 1), 4.0, dtype=torch.float32),
                torch.ones((1, height, width, 1), dtype=torch.float32),
                {},
            )
        return (
            torch.zeros((2, height, width, 3), dtype=torch.float32),
            torch.ones((2, height, width, 1), dtype=torch.float32),
            {},
        )

    def fake_median(meta, alpha, *, quartiles=None):
        del meta, alpha
        med = torch.zeros((64, 64), dtype=torch.float32)
        if quartiles is not None:
            quartiles["d25"] = torch.zeros((64, 64), dtype=torch.float32)
            quartiles["d75"] = torch.zeros((64, 64), dtype=torch.float32)
        return med

    import gs_tiled_depth.stereo_depth as mod

    monkeypatch.setattr(mod, "_render_opacity_median", fake_median)
    sess = _FakeSession(output_value=10.0)
    estimator = StereoDepthEstimator(device="cpu", session_factory=lambda *_: sess)
    render_stereo_depth_view(
        fake_raster,
        torch.zeros((1, 3)),
        torch.zeros((1, 4)),
        torch.ones((1, 3)),
        torch.ones((1,)),
        torch.zeros((1, 3)),
        torch.zeros((1, 1, 3)),
        torch.eye(4),
        torch.eye(3).unsqueeze(0),
        64,
        64,
        0.1,
        20.0,
        0.5,
        0.05,
        1.0,
        "hybrid",
        estimator,
        {
            **DEFAULT_STEREO_SETTINGS,
            "hybrid_min_uncertain_ratio": 0.02,
            "hybrid_fill_invalid_median": True,
        },
        median_backend="torch",
    )
    assert sess.calls > 0


@pytest.mark.parametrize("bad_neighbor", [float("nan"), float("inf"), float("-inf")])
def test_lr_occlusion_mask_exact_integer_ignores_nonfinite_zero_weight_neighbor(bad_neighbor):
    # Issue #358 repro: width=16, x=8, disp_l2r=3.0 -> exact x_proj=5.0.
    # disp_r2l[0, 5] = 3.0 and disp_r2l[0, 6] = NaN/Inf must still pass.
    disp_l2r = torch.full((1, 16), 3.0, dtype=torch.float32)
    disp_r2l = torch.full((1, 16), 3.0, dtype=torch.float32)
    disp_r2l[0, 6] = bad_neighbor

    mask_exact = compute_lr_occlusion_mask(
        disp_l2r, disp_r2l, reprojection_threshold=1.0, min_disparity=2.0
    )
    assert bool(mask_exact[0, 8])

    # Non-finite target sample itself must still be rejected.
    disp_r2l_bad_target = disp_r2l.clone()
    disp_r2l_bad_target[0, 5] = bad_neighbor
    mask_bad_target = compute_lr_occlusion_mask(
        disp_l2r, disp_r2l_bad_target, reprojection_threshold=1.0, min_disparity=2.0
    )
    assert not bool(mask_bad_target[0, 8])

    # Fractional coordinate touching non-finite neighbor must still be rejected.
    disp_l2r_frac = torch.full((1, 16), 2.5, dtype=torch.float32)  # x=8 -> x_proj=5.5
    mask_frac = compute_lr_occlusion_mask(
        disp_l2r_frac, disp_r2l, reprojection_threshold=1.0, min_disparity=2.0
    )
    assert not bool(mask_frac[0, 8])


def test_exact_stereo_match_beside_nan_and_hybrid_fallback():
    # Issue #358 values: fx=120, baseline=0.1, alpha=1, near=0.1, far=20 -> depth = 12 / 3 = 4.0.
    disp_l2r = torch.full((1, 16), 3.0, dtype=torch.float32)
    disp_r2l = torch.full((1, 16), 3.0, dtype=torch.float32)
    disp_r2l[0, 6] = float("nan")

    lr_valid = compute_lr_occlusion_mask(
        disp_l2r, disp_r2l, reprojection_threshold=1.0, min_disparity=2.0
    )
    stereo_depth = disparity_to_depth(disp_l2r, fx=120.0, baseline=0.1, min_disparity=2.0)
    alpha = torch.ones_like(stereo_depth)
    stereo_valid = lr_valid & (stereo_depth >= 0.1) & (stereo_depth <= 20.0) & (alpha >= 0.5)
    masked_stereo = torch.where(stereo_valid, stereo_depth, torch.zeros_like(stereo_depth))
    assert masked_stereo[0, 8].item() == pytest.approx(4.0)

    # Opacity gate below threshold still rejects stereo match.
    low_alpha = torch.full_like(alpha, 0.4)
    stereo_valid_low_alpha = (
        lr_valid & (stereo_depth >= 0.1) & (stereo_depth <= 20.0) & (low_alpha >= 0.5)
    )
    masked_low_alpha = torch.where(
        stereo_valid_low_alpha, stereo_depth, torch.zeros_like(stereo_depth)
    )
    assert masked_low_alpha[0, 8].item() == 0.0

    # Hybrid with uncertain valid median 4.5 and 25% gate replaces 4.5 with 4.0.
    median = torch.full((1, 16), 4.5, dtype=torch.float32)
    d25 = torch.full((1, 16), 4.0, dtype=torch.float32)
    d75 = torch.full((1, 16), 5.0, dtype=torch.float32)
    merged = merge_hybrid_depth(
        median,
        stereo_depth,
        alpha,
        d25,
        d75,
        stereo_valid,
        near=0.1,
        far=20.0,
        alpha_threshold=0.5,
        voxel_size=0.05,
        hybrid_spread_voxels=2.0,
        max_depth_diff_ratio=0.25,
    )
    assert merged[0, 8].item() == pytest.approx(4.0)

    # Invalid stereo match falls back to median 4.5.
    merged_fallback = merge_hybrid_depth(
        median,
        stereo_depth,
        alpha,
        d25,
        d75,
        torch.zeros_like(stereo_valid),
        near=0.1,
        far=20.0,
        alpha_threshold=0.5,
        voxel_size=0.05,
        hybrid_spread_voxels=2.0,
        max_depth_diff_ratio=0.25,
    )
    assert merged_fallback[0, 8].item() == pytest.approx(4.5)


@pytest.mark.parametrize("method", ["expected", "median", "stereo", "hybrid"])
def test_gaussian_inputs_gpu_profiler_includes_sh_for_stereo_only(monkeypatch, method):
    import sys
    import types

    from gs_tiled_depth import stereo_depth, tile_render

    n = 10

    class _FakeData:
        def __init__(self):
            self.columns = {
                "scale_0": np.zeros(n, dtype=np.float32),
                "scale_1": np.zeros(n, dtype=np.float32),
                "scale_2": np.zeros(n, dtype=np.float32),
                "rot_0": np.ones(n, dtype=np.float32),
                "rot_1": np.zeros(n, dtype=np.float32),
                "rot_2": np.zeros(n, dtype=np.float32),
                "rot_3": np.zeros(n, dtype=np.float32),
                "opacity": np.full(n, 2.0, dtype=np.float32),
                "f_dc_0": np.zeros(n, dtype=np.float32),
                "f_dc_1": np.zeros(n, dtype=np.float32),
                "f_dc_2": np.zeros(n, dtype=np.float32),
            }
            self._pts = np.zeros((n, 3), dtype=np.float32)

        def positions_at(self, idx):
            return self._pts[idx]

    class _FakeVolume:
        def integrate(self, *args, **kwargs):
            pass

        def extract_triangle_mesh(self):
            return types.SimpleNamespace(
                has_triangles=lambda: False,
                vertices=np.empty((0, 3)),
                triangles=np.empty((0, 3), dtype=np.int64),
            )

    class _FakeProfiler:
        def __init__(self):
            self.buffer_bytes: dict[str, int] = {}

        def set_stage(self, _name: str):
            pass

        def record(self, _name: str, _seconds: float):
            pass

        def buffers(self, **kwargs):
            self.buffer_bytes.update(kwargs)

    fake_o3d = types.SimpleNamespace(
        pipelines=types.SimpleNamespace(
            integration=types.SimpleNamespace(
                ScalableTSDFVolume=lambda **kwargs: _FakeVolume(),
                TSDFVolumeColorType=types.SimpleNamespace(NoColor=0),
            )
        ),
        geometry=types.SimpleNamespace(
            Image=lambda arr: arr,
            RGBDImage=types.SimpleNamespace(create_from_color_and_depth=lambda *a, **k: object()),
        ),
        camera=types.SimpleNamespace(PinholeCameraIntrinsic=lambda *a, **k: object()),
    )
    fake_gsplat = types.SimpleNamespace(rasterization=lambda *a, **k: None)
    monkeypatch.setitem(sys.modules, "open3d", fake_o3d)
    monkeypatch.setitem(sys.modules, "gsplat", fake_gsplat)
    monkeypatch.setattr(
        tile_render,
        "_render_depth_view",
        lambda *_a, **_k: (
            torch.zeros((64, 64), dtype=torch.float32),
            torch.zeros((64, 64), dtype=torch.float32),
        ),
    )

    class _FakeCudaEvent:
        def __init__(self, enable_timing: bool = False):
            self.enable_timing = enable_timing

        def record(self, _stream=None):
            pass

        def elapsed_time(self, _end):
            return 0.0

    class _FakeCudaStream:
        def synchronize(self):
            pass

    monkeypatch.setattr(torch.cuda, "Event", _FakeCudaEvent)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda _device=None: _FakeCudaStream())
    monkeypatch.setattr(torch.cuda, "synchronize", lambda _device=None: None)
    monkeypatch.setattr(
        stereo_depth,
        "render_stereo_depth_view",
        lambda *_a, **_k: (
            torch.zeros((64, 64), dtype=torch.float32),
            torch.zeros((64, 64), dtype=torch.float32),
        ),
    )

    profiler = _FakeProfiler()
    tile_render._render_tile_mesh(
        _FakeData(),
        np.arange(n),
        np.zeros(3),
        1.0,
        0.05,
        4.0,
        4,
        (64, 64),
        60.0,
        0.5,
        1.35,
        1.15,
        "cpu",
        "Z",
        depth_method=method,
        profiler=profiler,
        stereo_estimator=object() if method in {"stereo", "hybrid"} else None,
        stereo_settings=dict(DEFAULT_STEREO_SETTINGS) if method in {"stereo", "hybrid"} else None,
    )
    # points(12) + scales(12) + quaternions(16) + opacity(4) + zero_colors(12) = 56 bytes/Gaussian.
    expected_base = n * (3 + 3 + 4 + 1 + 3) * 4
    expected_sh = n * 3 * 4 if method in {"stereo", "hybrid"} else 0
    assert profiler.buffer_bytes["gaussian_inputs_gpu"] == expected_base + expected_sh
