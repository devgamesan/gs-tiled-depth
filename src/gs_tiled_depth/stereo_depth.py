"""Commercial-ready ONNX stereo depth estimation and hybrid depth merging."""

from __future__ import annotations

import ctypes
import gc
import importlib.util
import os
from collections.abc import Callable
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from .console import Progress, log
from .virtual_depth import _gsplat_first_use, _render_opacity_median, _valid_depth

DEFAULT_STEREO_SETTINGS: dict[str, Any] = {
    "model": "fast_foundation_stereo",
    "weights_path": None,
    "baseline_ratio": 0.10,
    "baseline_units": None,
    "reprojection_threshold": 1.0,
    "min_disparity": 2.0,
    "min_alpha": 0.85,
    "hybrid_spread_voxels": 2.0,
    "hybrid_fill_invalid_median": False,
    "hybrid_max_depth_diff_ratio": 0.25,
    "inference_max_size": 768,
    "hybrid_min_uncertain_ratio": 0.02,
}

# Commercially licensed zero-shot stereo ONNX models hosted on Hugging Face.
STEREO_MODEL_SPECS: dict[str, tuple[str, str]] = {
    "fast_foundation_stereo": (
        "nvidia/c-fast-foundationstereo",
        "onnx/c_fast_foundationstereo_bp2_dynbatch_dynhw.onnx",
    ),
    "foundation_stereo_s": (
        "nvidia/c-foundationstereo-s",
        "onnx/deployable_foundation_stereo_s_dynamic.onnx",
    ),
}

_IMAGENET_MEAN = (0.485, 0.456, 0.406)
_IMAGENET_STD = (0.229, 0.224, 0.225)
_PAD_DIVISOR = 32
_MIN_DISPARITY = 1e-3
_TRT_CACHE_ENV = "GS_TILED_DEPTH_TRT_CACHE_DIR"
_TRT_DISABLE_ENV = "GS_TILED_DEPTH_STEREO_DISABLE_TRT"
_TRT_PRELOAD_LIBS = (
    "libnvinfer.so.10",
    "libnvinfer_plugin.so.10",
    "libnvonnxparser.so.10",
)
_TRT_REQUIRED_LIBS = ("libnvinfer.so.10", "libnvonnxparser.so.10")
_LOADED_TRT_HANDLES: list[Any] = []


def _is_trt_disabled() -> bool:
    return os.environ.get(_TRT_DISABLE_ENV, "").strip().lower() in {"1", "true", "yes"}


def _resolve_trt_cache_dir() -> Path | None:
    """Resolve a writable directory for cached TensorRT engines, or None if unavailable."""
    raw = os.environ.get(_TRT_CACHE_ENV, "").strip()
    if raw:
        cache_dir = Path(raw).expanduser()
    else:
        xdg_cache = os.environ.get("XDG_CACHE_HOME", "").strip()
        base = Path(xdg_cache).expanduser() if xdg_cache else Path.home() / ".cache"
        cache_dir = base / "gs-tiled-depth" / "trt_cache"
    try:
        cache_dir.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        log(f"[stereo] warning: cannot create TensorRT cache dir {cache_dir}: {exc}")
        return None
    if not os.access(cache_dir, os.W_OK):
        log(f"[stereo] warning: TensorRT cache dir is not writable: {cache_dir}")
        return None
    return cache_dir


def _preload_tensorrt_libs() -> bool:
    """Preload TensorRT 10 shared libraries from tensorrt_libs or system library paths."""
    spec = importlib.util.find_spec("tensorrt_libs")
    search_dirs: list[Path] = []
    if spec is not None and spec.submodule_search_locations:
        search_dirs = [Path(loc) for loc in spec.submodule_search_locations]
    elif spec is not None and spec.origin is not None:
        search_dirs = [Path(spec.origin).parent]

    loaded: set[str] = set()
    for directory in search_dirs:
        if not directory.is_dir():
            continue
        for name in _TRT_PRELOAD_LIBS:
            lib_path = directory / name
            if not lib_path.is_file():
                continue
            try:
                handle = ctypes.CDLL(str(lib_path), mode=ctypes.RTLD_GLOBAL)
                _LOADED_TRT_HANDLES.append(handle)
                loaded.add(name)
            except OSError:
                continue

    for name in _TRT_REQUIRED_LIBS:
        if name in loaded:
            continue
        try:
            handle = ctypes.CDLL(name, mode=ctypes.RTLD_GLOBAL)
            _LOADED_TRT_HANDLES.append(handle)
            loaded.add(name)
        except OSError:
            return False

    return all(name in loaded for name in _TRT_REQUIRED_LIBS)


def resolve_stereo_model_path(model_name: str, weights_path: str | None = None) -> Path:
    """Resolve a local ONNX stereo weights path or download from Hugging Face."""
    if weights_path is not None:
        resolved = Path(weights_path).expanduser().resolve()
        if not resolved.is_file():
            raise FileNotFoundError(f"Stereo ONNX weights file not found: {resolved}")
        return resolved
    spec = STEREO_MODEL_SPECS.get(model_name)
    if spec is None:
        choices = ", ".join(sorted(STEREO_MODEL_SPECS))
        raise ValueError(f"Unknown stereo model '{model_name}'; expected one of: {choices}")
    repo_id, filename = spec
    from huggingface_hub import hf_hub_download

    log(f"[stereo] resolving {repo_id}/{filename} (first use may download model files)")
    with Progress("[stereo]", emit=log).waiting("downloading stereo ONNX model"):
        cached = hf_hub_download(repo_id=repo_id, filename=filename)
    return Path(cached)


def _compute_inference_size(height: int, width: int, max_size: int | None) -> tuple[int, int]:
    """Return resized (infer_h, infer_w) capped at max_size, rounded to multiples of 32."""
    if max_size is None or max(height, width) <= int(max_size):
        return height, width
    scale = float(max_size) / float(max(height, width))
    infer_h = max(_PAD_DIVISOR, int(round((height * scale) / _PAD_DIVISOR)) * _PAD_DIVISOR)
    infer_w = max(_PAD_DIVISOR, int(round((width * scale) / _PAD_DIVISOR)) * _PAD_DIVISOR)
    return min(height, infer_h), min(width, infer_w)


def _pad_to_multiple(
    image: torch.Tensor, divisor: int = _PAD_DIVISOR
) -> tuple[torch.Tensor, int, int]:
    """Pad [1, 3, H, W] tensor on bottom/right so H and W are multiples of divisor."""
    _, _, height, width = image.shape
    pad_h = (divisor - height % divisor) % divisor
    pad_w = (divisor - width % divisor) % divisor
    if pad_h == 0 and pad_w == 0:
        return image, 0, 0
    padded = F.pad(image, (0, pad_w, 0, pad_h), mode="replicate")
    return padded, pad_h, pad_w


def _prepare_stereo_tensor(
    image: torch.Tensor, target_size: tuple[int, int]
) -> tuple[torch.Tensor, int, int]:
    """Normalize [H, W, 3] RGB tensor in [0, 1], optionally resize, and pad for ONNX."""
    height, width = int(image.shape[0]), int(image.shape[1])
    infer_h, infer_w = target_size
    mean = image.new_tensor(_IMAGENET_MEAN)
    std = image.new_tensor(_IMAGENET_STD)
    normalized = (image.to(torch.float32) - mean) / std
    nchw = normalized.permute(2, 0, 1).unsqueeze(0)
    if (infer_h, infer_w) != (height, width):
        nchw = F.interpolate(
            nchw, size=(infer_h, infer_w), mode="bilinear", align_corners=False, antialias=True
        )
    padded, _, _ = _pad_to_multiple(nchw.contiguous(), _PAD_DIVISOR)
    return padded.contiguous(), infer_h, infer_w


def _prepare_stereo_input(image: torch.Tensor) -> np.ndarray:
    """Normalize [H, W, 3] RGB tensor in [0, 1] with ImageNet stats into NCHW float32 numpy."""
    height, width = int(image.shape[0]), int(image.shape[1])
    padded, _, _ = _prepare_stereo_tensor(image, (height, width))
    return padded.detach().cpu().numpy().astype(np.float32, copy=False)


class StereoDepthEstimator:
    """Lazy-loading, reusable ONNX Runtime stereo disparity estimator."""

    def __init__(
        self,
        *,
        model_name: str = "fast_foundation_stereo",
        weights_path: str | None = None,
        device: torch.device | str = "cuda:0",
        session_factory: Callable[[Path, torch.device], Any] | None = None,
    ) -> None:
        self.model_name = model_name
        self.weights_path = weights_path
        self.device = torch.device(device)
        self._session_factory = session_factory
        self._session: Any | None = None
        self._use_cuda_iobinding = False
        self._input_names: tuple[str, str] = ("left_image", "right_image")
        self._output_name: str = "disparity"

    @property
    def is_loaded(self) -> bool:
        return self._session is not None

    def _ensure_session(self) -> Any:
        if self._session is not None:
            return self._session
        if self._session_factory is not None:
            model_path = Path(self.weights_path) if self.weights_path else Path(self.model_name)
            session = self._session_factory(model_path, self.device)
            self._use_cuda_iobinding = False
        else:
            import onnxruntime as ort

            ort.set_default_logger_severity(3)
            if self.device.type == "cuda" and hasattr(ort, "preload_dlls"):
                ort.preload_dlls(directory="")
            model_path = resolve_stereo_model_path(self.model_name, self.weights_path)
            options = ort.SessionOptions()
            options.log_severity_level = 3
            providers: list[Any]
            cuda_providers: list[Any] | None = None
            trt_cache_dir: Path | None = None
            if self.device.type == "cuda":
                device_id = self.device.index if self.device.index is not None else 0
                cuda_provider = ("CUDAExecutionProvider", {"device_id": device_id})
                cuda_providers = [cuda_provider, "CPUExecutionProvider"]
                available = ort.get_available_providers()
                if (
                    not _is_trt_disabled()
                    and "TensorrtExecutionProvider" in available
                    and _preload_tensorrt_libs()
                ):
                    trt_options: dict[str, Any] = {
                        "device_id": device_id,
                        "trt_fp16_enable": True,
                    }
                    trt_cache_dir = _resolve_trt_cache_dir()
                    if trt_cache_dir is not None:
                        trt_options["trt_engine_cache_enable"] = True
                        trt_options["trt_engine_cache_path"] = str(trt_cache_dir)
                    providers = [
                        ("TensorrtExecutionProvider", trt_options),
                        cuda_provider,
                        "CPUExecutionProvider",
                    ]
                    if trt_cache_dir is None or not any(trt_cache_dir.iterdir()):
                        log(
                            "[stereo] initializing TensorRT FP16 engine "
                            "(first build may take several minutes)"
                        )
                else:
                    providers = cuda_providers
            else:
                providers = ["CPUExecutionProvider"]

            try:
                session = ort.InferenceSession(
                    str(model_path), sess_options=options, providers=providers
                )
            except Exception as exc:
                if cuda_providers is None or providers is cuda_providers:
                    raise
                log(
                    "[stereo] warning: TensorrtExecutionProvider initialization failed "
                    f"({exc}); falling back to CUDAExecutionProvider"
                )
                session = ort.InferenceSession(
                    str(model_path), sess_options=options, providers=cuda_providers
                )

            active = session.get_providers()
            self._use_cuda_iobinding = self.device.type == "cuda" and (
                "TensorrtExecutionProvider" in active or "CUDAExecutionProvider" in active
            )
            if "TensorrtExecutionProvider" in active:
                cache_note = f"cache={trt_cache_dir}" if trt_cache_dir is not None else "cache=off"
                log(
                    f"[stereo] loaded {model_path.name} with providers={active} "
                    f"(fp16=True, {cache_note})"
                )
            else:
                log(f"[stereo] loaded {model_path.name} with providers={active}")

        inputs = session.get_inputs()
        outputs = session.get_outputs()
        if len(inputs) >= 2:
            self._input_names = (inputs[0].name, inputs[1].name)
        if outputs:
            self._output_name = outputs[0].name
        self._session = session
        return session

    def predict_disparity(
        self,
        image_l: torch.Tensor,
        image_r: torch.Tensor,
        *,
        inference_max_size: int | None = None,
    ) -> torch.Tensor:
        """Predict positive pixel disparity [H, W] from [H, W, 3] RGB images in [0, 1]."""
        height, width = int(image_l.shape[0]), int(image_l.shape[1])
        target_size = _compute_inference_size(height, width, inference_max_size)
        session = self._ensure_session()
        left_t, infer_h, infer_w = _prepare_stereo_tensor(image_l, target_size)
        right_t, _, _ = _prepare_stereo_tensor(image_r, target_size)

        if self._use_cuda_iobinding and left_t.is_cuda and right_t.is_cuda:
            device_id = self.device.index if self.device.index is not None else 0
            out_t = torch.empty(
                (1, 1, int(left_t.shape[2]), int(left_t.shape[3])),
                dtype=torch.float32,
                device=left_t.device,
            )
            torch.cuda.current_stream(left_t.device).synchronize()
            binding = session.io_binding()
            binding.bind_input(
                self._input_names[0],
                "cuda",
                device_id,
                np.float32,
                tuple(left_t.shape),
                left_t.data_ptr(),
            )
            binding.bind_input(
                self._input_names[1],
                "cuda",
                device_id,
                np.float32,
                tuple(right_t.shape),
                right_t.data_ptr(),
            )
            binding.bind_output(
                self._output_name,
                "cuda",
                device_id,
                np.float32,
                tuple(out_t.shape),
                out_t.data_ptr(),
            )
            session.run_with_iobinding(binding)
            binding.synchronize_outputs()
            disparity_4d = out_t[:, :, :infer_h, :infer_w]
        else:
            feeds = {
                self._input_names[0]: left_t.detach().cpu().numpy().astype(np.float32, copy=False),
                self._input_names[1]: right_t.detach().cpu().numpy().astype(np.float32, copy=False),
            }
            raw = session.run([self._output_name], feeds)[0]
            disparity_np = np.asarray(raw, dtype=np.float32)
            if disparity_np.ndim == 2:
                disparity_4d = torch.from_numpy(
                    np.ascontiguousarray(disparity_np[:infer_h, :infer_w])
                ).to(device=image_l.device, dtype=torch.float32)[None, None]
            elif disparity_np.ndim == 3:
                disparity_4d = torch.from_numpy(
                    np.ascontiguousarray(disparity_np[:1, :infer_h, :infer_w])
                ).to(device=image_l.device, dtype=torch.float32)[None]
            else:
                disparity_4d = torch.from_numpy(
                    np.ascontiguousarray(disparity_np[:1, :1, :infer_h, :infer_w])
                ).to(device=image_l.device, dtype=torch.float32)

        if (infer_h, infer_w) != (height, width):
            disparity_4d = F.interpolate(
                disparity_4d, size=(height, width), mode="bilinear", align_corners=False
            ) * (float(width) / float(infer_w))
        return disparity_4d[0, 0].contiguous()

    def close(self) -> None:
        """Release ONNX Runtime session and free cached CUDA memory."""
        if self._session is None:
            return
        self._session = None
        self._use_cuda_iobinding = False
        gc.collect()
        if self.device.type == "cuda" and torch.cuda.is_available():
            with torch.cuda.device(self.device):
                torch.cuda.empty_cache()


def stereo_right_world_to_camera(world_to_camera: torch.Tensor, baseline: float) -> torch.Tensor:
    """Shift a world-to-camera matrix by +baseline along camera +X (translation -= baseline)."""
    right = world_to_camera.clone()
    right[0, 3] = right[0, 3] - float(baseline)
    return right


def compute_adaptive_baseline(
    ref_depth: torch.Tensor,
    valid_mask: torch.Tensor,
    *,
    baseline_ratio: float,
    baseline_units_norm: float | None,
    min_baseline: float = 1e-4,
    max_baseline: float = 1e4,
) -> float:
    """Compute a normalized-space stereo baseline from fixed units or mean reference depth."""
    if baseline_units_norm is not None:
        return float(max(min_baseline, min(max_baseline, baseline_units_norm)))
    if not bool(valid_mask.any().item()):
        return 0.0
    mean_depth = float(ref_depth[valid_mask].mean().item())
    if not np.isfinite(mean_depth) or mean_depth <= 0.0:
        return 0.0
    baseline = float(baseline_ratio) * mean_depth
    return float(max(min_baseline, min(max_baseline, baseline)))


def disparity_to_depth(
    disparity: torch.Tensor,
    fx: float,
    baseline: float,
    *,
    min_disparity: float = _MIN_DISPARITY,
) -> torch.Tensor:
    """Convert positive pixel disparity to depth using Z = fx * B / d."""
    if baseline <= 0.0 or fx <= 0.0:
        return torch.zeros_like(disparity, dtype=torch.float32)
    min_disp = float(min_disparity)
    positive = torch.isfinite(disparity) & (disparity > 0.0) & (disparity >= min_disp)
    safe_disp = torch.where(positive, disparity, torch.ones_like(disparity))
    depth = (float(fx) * float(baseline)) / safe_disp
    return torch.where(positive, depth, torch.zeros_like(depth)).to(torch.float32)


def compute_lr_occlusion_mask(
    disp_l2r: torch.Tensor,
    disp_r2l: torch.Tensor,
    reprojection_threshold: float,
    *,
    min_disparity: float = _MIN_DISPARITY,
) -> torch.Tensor:
    """Return boolean mask of pixels passing subpixel left-right disparity consistency."""
    height, width = int(disp_l2r.shape[0]), int(disp_l2r.shape[1])
    xs = torch.arange(width, device=disp_l2r.device, dtype=torch.float32)
    ys = torch.arange(height, device=disp_l2r.device, dtype=torch.long)
    x_grid = xs.unsqueeze(0).expand(height, width)
    y_grid = ys.unsqueeze(1).expand(height, width)

    x_proj = x_grid - disp_l2r
    x0 = torch.floor(x_proj).to(torch.long)
    x1 = x0 + 1
    weight = (x_proj - x0.to(torch.float32)).clamp(0.0, 1.0)
    exact = weight == 0.0
    in_bounds = (x0 >= 0) & torch.where(exact, x0 < width, x1 < width)
    x0_clamped = x0.clamp(0, width - 1)
    x1_clamped = x1.clamp(0, width - 1)
    disp_r0 = disp_r2l[y_grid, x0_clamped]
    disp_r1 = disp_r2l[y_grid, x1_clamped]
    disp_r2l_interp = torch.where(exact, disp_r0, (1.0 - weight) * disp_r0 + weight * disp_r1)
    x_reproj = x_proj + disp_r2l_interp
    reproj_error = (x_grid - x_reproj).abs()
    min_disp = float(min_disparity)
    return (
        in_bounds
        & torch.isfinite(disp_l2r)
        & torch.isfinite(disp_r2l_interp)
        & (disp_l2r >= min_disp)
        & (disp_r2l_interp >= min_disp)
        & (reproj_error <= float(reprojection_threshold))
    )


def compute_hybrid_uncertain_mask(
    median_depth: torch.Tensor,
    alpha: torch.Tensor,
    d25: torch.Tensor,
    d75: torch.Tensor,
    *,
    near: float,
    far: float,
    alpha_threshold: float,
    voxel_size: float,
    hybrid_spread_voxels: float,
    fill_invalid_median: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (median_valid, uncertain_mask) identifying pixels to replace with stereo depth."""
    median_valid = _valid_depth(median_depth, alpha, near, far, alpha_threshold)
    spread_threshold = float(hybrid_spread_voxels) * float(voxel_size)
    wide_spread = (
        median_valid
        & torch.isfinite(d25)
        & torch.isfinite(d75)
        & (d25 > 0.0)
        & (d75 > 0.0)
        & ((d75 - d25) > spread_threshold)
    )

    # 4-neighbor depth discontinuity indicator for silhouettes and thin structures.
    med_safe = torch.where(median_valid, median_depth, torch.zeros_like(median_depth))
    edge_threshold = max(2.0 * float(voxel_size), 1e-6)
    padded_d = F.pad(med_safe.unsqueeze(0).unsqueeze(0), (1, 1, 1, 1), mode="replicate")[0, 0]
    padded_v = (
        F.pad(
            median_valid.to(torch.float32).unsqueeze(0).unsqueeze(0),
            (1, 1, 1, 1),
            mode="replicate",
        )[0, 0]
        > 0.5
    )
    height, width = int(med_safe.shape[0]), int(med_safe.shape[1])
    max_diff = torch.zeros_like(med_safe)
    for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        neighbor_d = padded_d[1 + dy : 1 + dy + height, 1 + dx : 1 + dx + width]
        neighbor_v = padded_v[1 + dy : 1 + dy + height, 1 + dx : 1 + dx + width]
        diff = torch.where(
            median_valid & neighbor_v,
            (med_safe - neighbor_d).abs(),
            torch.zeros_like(med_safe),
        )
        max_diff = torch.maximum(max_diff, diff)
    depth_edge = median_valid & (max_diff > edge_threshold)

    uncertain = wide_spread | depth_edge
    if fill_invalid_median:
        uncertain = (~median_valid) | uncertain
    return median_valid, uncertain


def merge_hybrid_depth(
    median_depth: torch.Tensor,
    stereo_depth: torch.Tensor,
    alpha: torch.Tensor,
    d25: torch.Tensor,
    d75: torch.Tensor,
    stereo_valid: torch.Tensor,
    *,
    near: float,
    far: float,
    alpha_threshold: float,
    voxel_size: float,
    hybrid_spread_voxels: float,
    fill_invalid_median: bool = False,
    max_depth_diff_ratio: float | None = None,
    median_valid: torch.Tensor | None = None,
    uncertain_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Replace uncertain/edge (and optionally invalid) median depth pixels with stereo depth."""
    if median_valid is None or uncertain_mask is None:
        computed_valid, computed_uncertain = compute_hybrid_uncertain_mask(
            median_depth,
            alpha,
            d25,
            d75,
            near=near,
            far=far,
            alpha_threshold=alpha_threshold,
            voxel_size=voxel_size,
            hybrid_spread_voxels=hybrid_spread_voxels,
            fill_invalid_median=fill_invalid_median,
        )
        if median_valid is None:
            median_valid = computed_valid
        if uncertain_mask is None:
            uncertain_mask = computed_uncertain
    use_stereo = stereo_valid & uncertain_mask
    if max_depth_diff_ratio is not None:
        depth_consistent = (~median_valid) | (
            (stereo_depth - median_depth).abs() <= float(max_depth_diff_ratio) * median_depth
        )
        use_stereo = use_stereo & depth_consistent
    return torch.where(use_stereo, stereo_depth, median_depth).to(torch.float32)


def render_stereo_depth_view(
    rasterization: Any,
    points: torch.Tensor,
    quaternions: torch.Tensor,
    scales: torch.Tensor,
    opacity: torch.Tensor,
    zero_colors: torch.Tensor,
    sh_colors: torch.Tensor,
    view_matrix: torch.Tensor,
    intrinsics: torch.Tensor,
    width: int,
    height: int,
    near: float,
    far: float,
    alpha_threshold: float,
    voxel_size: float,
    normalization_scale: float,
    method: str,
    estimator: StereoDepthEstimator,
    stereo_settings: dict[str, Any],
    *,
    median_backend: str = "torch",
    profile_stage: Callable[[str], Any] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Render stereo RGB pair via gsplat and compute stereo or hybrid depth."""
    stage = profile_stage if profile_stage is not None else nullcontext
    with stage("gsplat_output"), _gsplat_first_use(view_matrix.device):
        rendered_ed, alpha, meta = rasterization(
            means=points,
            quats=quaternions,
            scales=scales,
            opacities=opacity,
            colors=zero_colors,
            viewmats=view_matrix.unsqueeze(0),
            Ks=intrinsics,
            width=width,
            height=height,
            near_plane=near,
            far_plane=far,
            render_mode="ED",
            packed=True,
        )
    ref_depth = rendered_ed[0, ..., 0]
    alpha_2d = alpha[0, ..., 0]

    median_depth: torch.Tensor | None = None
    median_valid: torch.Tensor | None = None
    d25: torch.Tensor | None = None
    d75: torch.Tensor | None = None
    uncertain_mask: torch.Tensor | None = None
    fill_invalid_median = bool(stereo_settings.get("hybrid_fill_invalid_median", False))
    max_depth_diff_ratio_raw = stereo_settings.get("hybrid_max_depth_diff_ratio")
    max_depth_diff_ratio = (
        float(max_depth_diff_ratio_raw) if max_depth_diff_ratio_raw is not None else None
    )
    if method == "hybrid":
        with stage("opacity_median"):
            if median_backend == "warp" and alpha.is_cuda:
                from ._opacity_median_warp import render_opacity_median_quartiles_warp

                d25, median_depth, d75 = render_opacity_median_quartiles_warp(meta, alpha)
            else:
                quartiles: dict[str, torch.Tensor] = {}
                median_depth = _render_opacity_median(meta, alpha, quartiles=quartiles)
                d25 = quartiles["d25"]
                d75 = quartiles["d75"]
        median_valid, uncertain_mask = compute_hybrid_uncertain_mask(
            median_depth,
            alpha_2d,
            d25,
            d75,
            near=near,
            far=far,
            alpha_threshold=alpha_threshold,
            voxel_size=voxel_size,
            hybrid_spread_voxels=float(stereo_settings.get("hybrid_spread_voxels", 2.0)),
            fill_invalid_median=fill_invalid_median,
        )
        min_uncertain_ratio = float(stereo_settings.get("hybrid_min_uncertain_ratio", 0.02))
        if min_uncertain_ratio > 0.0:
            if fill_invalid_median:
                denom_mask = median_valid | uncertain_mask
                denom_count = float(denom_mask.sum().item())
                uncertain_ratio = (
                    float(uncertain_mask.sum().item()) / denom_count if denom_count > 0.0 else 0.0
                )
            elif bool(median_valid.any().item()):
                uncertain_ratio = float((uncertain_mask & median_valid).sum().item()) / float(
                    median_valid.sum().item()
                )
            else:
                uncertain_ratio = 0.0
            if uncertain_ratio < min_uncertain_ratio:
                return median_depth, alpha_2d

    ref_valid = _valid_depth(ref_depth, alpha_2d, near, far, alpha_threshold)
    baseline_units = stereo_settings.get("baseline_units")
    baseline_units_norm = (
        float(baseline_units) * float(normalization_scale) if baseline_units is not None else None
    )
    baseline = compute_adaptive_baseline(
        ref_depth,
        ref_valid,
        baseline_ratio=float(stereo_settings.get("baseline_ratio", 0.10)),
        baseline_units_norm=baseline_units_norm,
        max_baseline=max(0.5 * float(far - near), 1e-3),
    )
    if baseline <= 0.0:
        if method == "hybrid" and median_depth is not None:
            return median_depth, alpha_2d
        return torch.zeros_like(ref_depth, dtype=torch.float32), alpha_2d

    right_view = stereo_right_world_to_camera(view_matrix, baseline)
    stereo_viewmats = torch.stack((view_matrix, right_view), dim=0)
    stereo_ks = intrinsics.expand(2, -1, -1).contiguous()
    with stage("stereo_rgb_render"), _gsplat_first_use(view_matrix.device):
        rendered_rgb, _, _ = rasterization(
            means=points,
            quats=quaternions,
            scales=scales,
            opacities=opacity,
            colors=sh_colors,
            viewmats=stereo_viewmats,
            Ks=stereo_ks,
            width=width,
            height=height,
            near_plane=near,
            far_plane=far,
            sh_degree=0,
            render_mode="RGB",
            packed=True,
        )
    image_l = rendered_rgb[0].clamp(0.0, 1.0)
    image_r = rendered_rgb[1].clamp(0.0, 1.0)

    inference_max_size = stereo_settings.get("inference_max_size", 768)
    with stage("stereo_inference"):
        disp_l2r = estimator.predict_disparity(
            image_l, image_r, inference_max_size=inference_max_size
        )
        disp_r2l_flip = estimator.predict_disparity(
            torch.flip(image_r, dims=[1]),
            torch.flip(image_l, dims=[1]),
            inference_max_size=inference_max_size,
        )
        disp_r2l = torch.flip(disp_r2l_flip, dims=[1])

    with stage("stereo_depth_merge"):
        reproj_threshold = float(stereo_settings.get("reprojection_threshold", 1.0))
        min_disparity = float(stereo_settings.get("min_disparity", 2.0))
        stereo_min_alpha = stereo_settings.get("min_alpha")
        stereo_alpha_threshold = (
            max(alpha_threshold, float(stereo_min_alpha))
            if stereo_min_alpha is not None
            else alpha_threshold
        )
        lr_valid = compute_lr_occlusion_mask(
            disp_l2r, disp_r2l, reproj_threshold, min_disparity=min_disparity
        )
        fx = float(intrinsics[0, 0, 0].item())
        stereo_depth = disparity_to_depth(disp_l2r, fx, baseline, min_disparity=min_disparity)
        stereo_valid = lr_valid & _valid_depth(
            stereo_depth, alpha_2d, near, far, stereo_alpha_threshold
        )
        if method == "hybrid":
            assert median_depth is not None and d25 is not None and d75 is not None
            merged = merge_hybrid_depth(
                median_depth,
                stereo_depth,
                alpha_2d,
                d25,
                d75,
                stereo_valid,
                near=near,
                far=far,
                alpha_threshold=alpha_threshold,
                voxel_size=voxel_size,
                hybrid_spread_voxels=float(stereo_settings.get("hybrid_spread_voxels", 2.0)),
                fill_invalid_median=fill_invalid_median,
                max_depth_diff_ratio=max_depth_diff_ratio,
                median_valid=median_valid,
                uncertain_mask=uncertain_mask,
            )
            return merged, alpha_2d
        masked_stereo = torch.where(stereo_valid, stereo_depth, torch.zeros_like(stereo_depth))
        return masked_stereo.to(torch.float32), alpha_2d
