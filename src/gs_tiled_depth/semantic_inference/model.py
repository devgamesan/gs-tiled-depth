"""EoMT semantic segmentation model loading and per-view inference."""

from __future__ import annotations

import time

import numpy as np
import torch

from .labels import CLASS_NAMES


def _import_semantic_dependencies():
    try:
        import safetensors  # noqa: F401
        from PIL import Image
        from transformers import AutoImageProcessor, EomtForUniversalSegmentation
    except ImportError as exc:
        raise RuntimeError(
            "Semantic postprocessing dependencies are missing. "
            "Install project dependencies with: uv sync --locked"
        ) from exc
    return AutoImageProcessor, EomtForUniversalSegmentation, Image


def _load_eomt(model_id: str, device: torch.device):
    from huggingface_hub import utils as hub_utils
    from transformers.utils import logging as transformers_logging

    auto_processor_cls, model_cls, image_cls = _import_semantic_dependencies()
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    transformers_progress = transformers_logging.is_progress_bar_enabled()
    hub_progress = not hub_utils.are_progress_bars_disabled()
    transformers_logging.disable_progress_bar()
    try:
        processor = auto_processor_cls.from_pretrained(model_id)
        model = model_cls.from_pretrained(model_id, dtype=dtype).to(device)
    finally:
        if transformers_progress:
            transformers_logging.enable_progress_bar()
        if hub_progress and hub_utils.are_progress_bars_disabled():
            hub_utils.enable_progress_bars()
        elif not hub_progress and not hub_utils.are_progress_bars_disabled():
            hub_utils.disable_progress_bars()
    model.eval()
    commit = getattr(model.config, "_commit_hash", None)
    if commit is None:
        try:
            from huggingface_hub import model_info

            commit = model_info(model_id).sha
        except Exception:
            commit = None
    id2label = {int(k): v for k, v in model.config.id2label.items()}
    return processor, model, image_cls, dtype, commit, id2label


@torch.inference_mode()
def _infer_view(
    processor,
    model,
    image_cls,
    dtype,
    device: torch.device,
    rgb_u8: np.ndarray,
    coarse_lut: np.ndarray,
    bg_mask: np.ndarray | None,
):
    img_arr = rgb_u8.copy()
    if bg_mask is not None:
        img_arr[bg_mask] = 128
    image = image_cls.fromarray(img_arr)
    inputs = processor(images=image, return_tensors="pt")
    pixel_values = inputs["pixel_values"].to(device=device, dtype=dtype)
    extra = {k: v for k, v in inputs.items() if k != "pixel_values"}
    t0 = time.perf_counter()
    outputs = model(pixel_values=pixel_values, **extra)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - t0
    h, w, _ = rgb_u8.shape
    post = processor.post_process_semantic_segmentation(
        outputs, target_sizes=[(h, w)], return_segmentation_scores=True
    )[0]
    scores = post.segmentation_scores.float()
    coarse_scores = torch.zeros((len(CLASS_NAMES), h, w), dtype=torch.float32, device=scores.device)
    lut_t = torch.as_tensor(coarse_lut, dtype=torch.long, device=scores.device)
    num_c = min(scores.shape[0], lut_t.shape[0])
    coarse_scores.index_add_(0, lut_t[:num_c], scores[:num_c])
    total = coarse_scores.sum(dim=0, keepdim=True)
    coarse_probs = coarse_scores / torch.clamp(total, min=1e-6)
    valid_probs = coarse_probs[1:]
    conf, _ = valid_probs.max(dim=0)
    return coarse_probs.cpu().numpy(), conf.cpu().numpy(), elapsed
