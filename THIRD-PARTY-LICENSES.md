# Third-party software licenses

The project source code is MIT licensed. The runtime dependencies are independently licensed and retain their respective notices:

| Dependency | License | Upstream license |
| --- | --- | --- |
| gsplat 1.5.3 | Apache-2.0 | https://github.com/nerfstudio-project/gsplat/blob/v1.5.3/LICENSE |
| PyTorch 2.8 | BSD-3-Clause | https://github.com/pytorch/pytorch/blob/v2.8.0/LICENSE |
| Open3D 0.19 | MIT | https://github.com/isl-org/Open3D/blob/v0.19.0/LICENSE |
| OpenUSD (`usd-core`) | Tomorrow Open Source Technology License 1.0 | https://github.com/PixarAnimationStudios/OpenUSD/blob/v26.11/LICENSE.txt |
| NumPy | BSD-3-Clause | https://github.com/numpy/numpy/blob/main/LICENSE.txt |
| SciPy | BSD-3-Clause | https://github.com/scipy/scipy/blob/main/LICENSE.txt |
| trimesh | MIT | https://github.com/mikedh/trimesh/blob/main/LICENSE.md |
| fast-simplification | MIT | https://github.com/pyvista/fast-simplification/blob/main/LICENSE |
| PyYAML | MIT | https://github.com/yaml/pyyaml/blob/main/LICENSE |

These dependencies use commercial-permitting licenses. OpenUSD uses its own permissive license, which includes additional terms. Review the upstream license text and retain its notices when redistributing OpenUSD. CUDA-enabled PyTorch also relies on NVIDIA CUDA components governed by NVIDIA's license terms.

## Optional Depth Anything 3 experiment

The standalone PoC in `tools/da3_poc` uses the following independently licensed
software and weights in its own environment. Keep their notices with any
redistribution. The experiment uses the already-listed NumPy and PyTorch
dependencies in that environment as well.

| Dependency or checkpoint | License | Upstream notice |
| --- | --- | --- |
| Depth Anything 3 | Apache-2.0 | https://github.com/ByteDance-Seed/Depth-Anything-3/blob/3d835ec1a5802d64a8b8b15f817a1ab54809bfe4/LICENSE |
| DA3-Small checkpoint | Apache-2.0 | https://huggingface.co/depth-anything/DA3-SMALL/blob/e08cab65ca0ec38e7826075418411ab90cab4da3/README.md |
| DA3-Base checkpoint | Apache-2.0 | https://huggingface.co/depth-anything/DA3-BASE/blob/f4a6c9b3c95e41c82048423e3493a81ec3fa810e/README.md |
| DA3-Large-1.1 checkpoint | Apache-2.0 | https://huggingface.co/depth-anything/DA3-LARGE-1.1/blob/0e109ae307c5982f319a67cf6f9f99ccdc0ec97c/README.md |
| Addict | MIT | https://github.com/mewwts/addict/blob/master/LICENSE |
| einops | MIT | https://github.com/arogozhnikov/einops/blob/main/LICENSE |
| huggingface-hub | Apache-2.0 | https://github.com/huggingface/huggingface_hub/blob/main/LICENSE |
| ImageIO | BSD-2-Clause | https://github.com/imageio/imageio/blob/master/LICENSE |
| OmegaConf | BSD-3-Clause | https://github.com/omry/omegaconf/blob/master/LICENSE |
| Pillow | MIT-CMU | https://github.com/python-pillow/Pillow/blob/12.0.0/LICENSE |
| safetensors | Apache-2.0 | https://github.com/huggingface/safetensors/blob/main/LICENSE |
| Torchvision | BSD-3-Clause | https://github.com/pytorch/vision/blob/v0.23.0/LICENSE |
