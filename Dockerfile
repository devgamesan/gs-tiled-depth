# CUDA 12.8 devel image so nvcc can precompile gsplat kernels for
# RTX 30xx (8.6), RTX 40xx (8.9), and RTX 50xx (12.0) at build time.
FROM nvidia/cuda:12.8.1-devel-ubuntu24.04

ENV DEBIAN_FRONTEND=noninteractive

# Python 3.12 ships with Ubuntu 24.04 and matches requires-python (>=3.12,<3.13).
# libgl1/libx11-6/libxcb1/libgomp1 are the shared libraries open3d 0.19 loads at import.
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3.12 python3.12-venv python3.12-dev \
    libgl1 libx11-6 libxcb1 libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Pin uv to the version used to generate uv.lock.
COPY --from=ghcr.io/astral-sh/uv:0.13.7 /uv /uvx /usr/local/bin/

# TORCH_CUDA_ARCH_LIST covers the three target GPU generations with SASS plus
# PTX so future architectures fall back to JIT. TORCH_EXTENSIONS_DIR keeps the
# precompiled gsplat kernels in a stable, writable location.
ENV UV_LINK_MODE=copy \
    UV_PYTHON=/usr/bin/python3.12 \
    TORCH_CUDA_ARCH_LIST="8.6;8.9;12.0+PTX" \
    TORCH_EXTENSIONS_DIR=/opt/torch_extensions \
    HF_HOME=/opt/hf_cache \
    GS_TILED_DEPTH_TRT_CACHE_DIR=/opt/trt_cache \
    LD_LIBRARY_PATH="/app/.venv/lib/python3.12/site-packages/tensorrt_libs${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
    PYTHONDONTWRITEBYTECODE=1

WORKDIR /app

# Install dependencies first so Docker caches the heavy torch/open3d layer
# independently of source changes. uv cache clean keeps the wheel cache
# out of the image. Prune TensorRT Windows cross-compile and unused arch
# builder resources, keeping sm86, sm89, sm120, and ptx to match
# TORCH_CUDA_ARCH_LIST (cuts TensorRT size from ~6.2 GiB to ~2.0 GiB).
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-dev --no-install-project \
    && rm -f /app/.venv/lib/python3.12/site-packages/tensorrt_libs/libnvinfer_builder_resource_win_*.so* \
             /app/.venv/lib/python3.12/site-packages/tensorrt_libs/libnvinfer_builder_resource_sm75.so* \
             /app/.venv/lib/python3.12/site-packages/tensorrt_libs/libnvinfer_builder_resource_sm80.so* \
             /app/.venv/lib/python3.12/site-packages/tensorrt_libs/libnvinfer_builder_resource_sm90.so* \
             /app/.venv/lib/python3.12/site-packages/tensorrt_libs/libnvinfer_builder_resource_sm100.so* \
    && uv cache clean \
    && mkdir -p /opt/trt_cache

# Project source. README.md feeds the hatchling readme metadata, and the YAML
# samples plus license file satisfy the force-include mapping in pyproject.toml.
COPY src ./src
COPY README.md THIRD-PARTY-LICENSES.md pipeline_config.indoor.sample.yaml pipeline_config.outdoor.sample.yaml ./
RUN uv sync --locked --no-dev && uv cache clean

# Precompile the gsplat CUDA kernels at build time (nvcc only, no GPU needed)
# so the container does not JIT-compile on first run.
RUN uv run --no-dev python -c "from gsplat.cuda._backend import _C"

# Pre-download the default commercially licensed stereo ONNX model and both
# sample EoMT semantic segmentation models into HF_HOME so runs work offline.
RUN uv run --no-dev python - <<'PY'
from gs_tiled_depth.stereo_depth import resolve_stereo_model_path
from transformers import AutoImageProcessor, EomtForUniversalSegmentation

resolve_stereo_model_path("fast_foundation_stereo")
for model_id in (
    "tue-mps/ade20k_semantic_eomt_large_512",
    "tue-mps/coco_panoptic_eomt_small_640_2x",
):
    AutoImageProcessor.from_pretrained(model_id)
    EomtForUniversalSegmentation.from_pretrained(model_id)
PY

ENV HF_HUB_OFFLINE=1
ENV PATH="/app/.venv/bin:$PATH"

WORKDIR /work
ENTRYPOINT ["gs-tiled-depth"]
