# Third-party software licenses

The project source code is MIT licensed. The runtime dependencies are independently licensed and retain their respective notices:

| Dependency | License | Upstream license |
| --- | --- | --- |
| gsplat 1.5.3 | Apache-2.0 | https://github.com/nerfstudio-project/gsplat/blob/v1.5.3/LICENSE |
| NVIDIA Warp 1.12.1 | Apache-2.0 | https://github.com/NVIDIA/warp/blob/v1.12.1/LICENSE.md |
| PyTorch 2.8 | BSD-3-Clause | https://github.com/pytorch/pytorch/blob/v2.8.0/LICENSE |
| Open3D 0.19 | MIT | https://github.com/isl-org/Open3D/blob/v0.19.0/LICENSE |
| OpenUSD (`usd-core`) | Tomorrow Open Source Technology License 1.0 | https://github.com/PixarAnimationStudios/OpenUSD/blob/v26.11/LICENSE.txt |
| usd-convert-gsplat 0.2.1 | Apache-2.0 AND CC-BY-4.0 | https://docs.omniverse.nvidia.com/kit/docs/gsplat-converter |
| NumPy | BSD-3-Clause | https://github.com/numpy/numpy/blob/main/LICENSE.txt |
| Numba | BSD-2-Clause | https://github.com/numba/numba/blob/main/LICENSE |
| llvmlite | BSD-2-Clause AND Apache-2.0 WITH LLVM-exception | https://github.com/numba/llvmlite/blob/main/LICENSE |
| SciPy | BSD-3-Clause | https://github.com/scipy/scipy/blob/main/LICENSE.txt |
| trimesh | MIT | https://github.com/mikedh/trimesh/blob/main/LICENSE.md |
| mapbox-earcut | ISC | https://github.com/skogler/mapbox_earcut_python/blob/main/LICENSE.md |
| fast-simplification | MIT | https://github.com/pyvista/fast-simplification/blob/main/LICENSE |
| PyYAML | MIT | https://github.com/yaml/pyyaml/blob/main/LICENSE |
| transformers | Apache-2.0 | https://github.com/huggingface/transformers/blob/main/LICENSE |
| Pillow | MIT-CMU | https://github.com/python-pillow/Pillow/blob/main/LICENSE |
| safetensors | Apache-2.0 | https://github.com/huggingface/safetensors/blob/main/LICENSE |
| huggingface-hub (transitive) | Apache-2.0 | https://github.com/huggingface/huggingface_hub/blob/main/LICENSE |
| tokenizers (transitive) | Apache-2.0 | https://github.com/huggingface/tokenizers/blob/main/LICENSE |
| onnxruntime-gpu (>=1.21,<1.27) | MIT | https://github.com/microsoft/onnxruntime/blob/main/LICENSE |
| tensorrt-cu12-libs (>=10.13,<11, Linux x86_64) | NVIDIA Software License Agreement (TensorRT Supplement); `libnvonnxparser` is Apache-2.0 | https://docs.nvidia.com/deeplearning/tensorrt/sla/index.html |
| flatbuffers (transitive) | Apache-2.0 | https://github.com/google/flatbuffers/blob/master/LICENSE |
| protobuf (transitive) | BSD-3-Clause | https://github.com/protocolbuffers/protobuf/blob/main/LICENSE |
| fvdb-core 0.3.0 (Linux x86_64) | Apache-2.0 | https://github.com/openvdb/fvdb-core/blob/v0.3.0/LICENSE |

These dependencies use commercial-permitting licenses. OpenUSD uses its own permissive license, which includes additional terms. Review the upstream license text and retain its notices when redistributing OpenUSD. CUDA-enabled PyTorch also relies on NVIDIA CUDA components governed by NVIDIA's license terms. `tensorrt-cu12-libs` is distributed from `https://pypi.nvidia.com` under the NVIDIA Software License Agreement (TensorRT Supplement) bundled in the wheel's `LICENSE.txt` (with `libnvonnxparser` under Apache-2.0); binary redistribution of `libnvinfer` and `libnvinfer_plugin` is limited to embedded use inside applications providing material additional functionality beyond TensorRT (standalone redistribution is prohibited). Review the bundled `LICENSE.txt` for hosted-service, notice, and renewal-term conditions before distributing built containers or binaries.

## Pretrained stereo models (downloaded on demand or during Docker build)

The optional `stereo` and `hybrid` virtual depth modes download commercially licensed ONNX models from Hugging Face rather than bundling weights in the Python wheel:

| Model | Hugging Face repository | License |
| --- | --- | --- |
| `fast_foundation_stereo` (default) | `nvidia/c-fast-foundationstereo` | [NVIDIA Open Model Agreement](https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-open-model-agreement/) |
| `foundation_stereo_s` | `nvidia/c-foundationstereo-s` | [NVIDIA Open Model License](https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-open-model-license/) |

Note: Official DLNR pretrained weights were not adopted because their training datasets (SceneFlow / FlyingThings3D) restrict commercial use.

## Pretrained semantic segmentation models (downloaded on demand or during Docker build)

The Docker image pre-downloads these models, which are also the defaults in the sample configurations:

| Model | Hugging Face repository | License |
| --- | --- | --- |
| `tue-mps/ade20k_semantic_eomt_large_512` | [tue-mps/ade20k_semantic_eomt_large_512](https://huggingface.co/tue-mps/ade20k_semantic_eomt_large_512) | MIT |
| `tue-mps/coco_panoptic_eomt_small_640_2x` | [tue-mps/coco_panoptic_eomt_small_640_2x](https://huggingface.co/tue-mps/coco_panoptic_eomt_small_640_2x) | MIT |

## Development tools

Development-only dependencies are not distributed with the package:

| Dependency | License | Upstream license |
| --- | --- | --- |
| ty | MIT | https://github.com/astral-sh/ty/blob/main/LICENSE |

The remaining development dependencies (pytest, ruff) are also MIT licensed.

## mapbox-earcut

The bindings to the earcut library are licensed under the following terms:

> ISC License
>
> Copyright (c) 2018, Samuel Kogler
>
> Permission to use, copy, modify, and/or distribute this software for any purpose
> with or without fee is hereby granted, provided that the above copyright notice
> and this permission notice appear in all copies.
>
> THE SOFTWARE IS PROVIDED "AS IS" AND THE AUTHOR DISCLAIMS ALL WARRANTIES WITH
> REGARD TO THIS SOFTWARE INCLUDING ALL IMPLIED WARRANTIES OF MERCHANTABILITY AND
> FITNESS. IN NO EVENT SHALL THE AUTHOR BE LIABLE FOR ANY SPECIAL, DIRECT,
> INDIRECT, OR CONSEQUENTIAL DAMAGES OR ANY DAMAGES WHATSOEVER RESULTING FROM LOSS
> OF USE, DATA OR PROFITS, WHETHER IN AN ACTION OF CONTRACT, NEGLIGENCE OR OTHER
> TORTIOUS ACTION, ARISING OUT OF OR IN CONNECTION WITH THE USE OR PERFORMANCE OF
> THIS SOFTWARE.

The bundled earcut library carries the following notice.

ISC License

Copyright (c) 2015, Mapbox

Permission to use, copy, modify, and/or distribute this software for any purpose
with or without fee is hereby granted, provided that the above copyright notice
and this permission notice appear in all copies.

THE SOFTWARE IS PROVIDED "AS IS" AND THE AUTHOR DISCLAIMS ALL WARRANTIES WITH
REGARD TO THIS SOFTWARE INCLUDING ALL IMPLIED WARRANTIES OF MERCHANTABILITY AND
FITNESS. IN NO EVENT SHALL THE AUTHOR BE LIABLE FOR ANY SPECIAL, DIRECT,
INDIRECT, OR CONSEQUENTIAL DAMAGES OR ANY DAMAGES WHATSOEVER RESULTING FROM LOSS
OF USE, DATA OR PROFITS, WHETHER IN AN ACTION OF CONTRACT, NEGLIGENCE OR OTHER
TORTIOUS ACTION, ARISING OUT OF OR IN CONNECTION WITH THE USE OR PERFORMANCE OF
THIS SOFTWARE.
