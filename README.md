# gs-tiled-depth

![CI](https://github.com/devgamesan/gs-tiled-depth/actions/workflows/ci.yml/badge.svg)
![License](https://img.shields.io/badge/license-MIT-blue.svg)
![Python](https://img.shields.io/badge/python-3.12-blue.svg)
![Release](https://img.shields.io/github/v/release/devgamesan/gs-tiled-depth)
![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)

gs-tiled-depth reconstructs triangle meshes from Graphdeco 3D Gaussian
Splatting (3DGS) PLY files. It renders virtual depth, reconstructs overlapping
tiles, and stitches their meshes. The input can use logit-space `opacity` or
pre-activated `opacity_linear` in [0, 1]. Completed tiles can be reused.

| 3DGS capture | Reconstructed mesh |
| --- | --- |
| <img src="docs/images/main-square-trogir-capture.png" alt="Gaussian splat view of Main Square, Trogir"> | <img src="docs/images/main-square-trogir-mesh-standard.png" alt="Reconstructed mesh of Main Square, Trogir"> |

[Main Square, Trogir, Croatia](https://superspl.at/scene/89f82474) by Paolo Tosolini, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

## Requirements

Use Linux x86_64, an NVIDIA GPU, and a compatible NVIDIA driver. For local
installation, install Python 3.12, `uv`, a CUDA Toolkit with `nvcc` that
supports your GPU, and a compatible C++ compiler. The first local run can
compile the `gsplat` CUDA extension.

## Reconstruct a mesh

From the repository root, install the dependencies and copy the
[outdoor sample](pipeline_config.outdoor.sample.yaml). For an indoor scene, use
the [indoor sample](pipeline_config.indoor.sample.yaml) in the copy command.

```bash
uv sync --locked
cp pipeline_config.outdoor.sample.yaml scene-config.yaml
```

Set `scene.up_axis` to `Y`, `Z`, `"-Y"`, or `"-Z"` and `scene.meters_per_unit`
to match the input scene. Quote negative values in YAML so they are parsed as
strings (for example, `up_axis: "-Y"` for a SuperSplat PLY exported with `-Y`
up). Reconstructed meshes default to Z-up (`output.up_axis: Z`). To keep a
Y-up output frame, set `output.up_axis: Y`. Then run the reconstruction.

```bash
uv run gs-tiled-depth reconstruct /path/to/scene.ply \
  --config scene-config.yaml \
  --output scene.usdc \
  --report scene-report.json
```

Both samples use 0.03 input-unit voxels, 2D tiling, and median depth with
adaptive cameras. Their semantic correction requires the Gaussian color
properties `f_dc_0`, `f_dc_1`, and `f_dc_2`. A local run downloads the semantic
model from Hugging Face if it is missing from the cache.

Try `virtual_depth.method: hybrid` for stereo-assisted depth completion.
See the [configuration guide](docs/configuration.md) and
[full template](docs/templates/pipeline_config.full.yaml) for more settings.

## Docker

Install the NVIDIA driver and enable GPU access in Docker.
[NVIDIA Container Toolkit setup](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html#configuring-docker)

The image includes CUDA 12.8, precompiled `gsplat` kernels for RTX 30, 40,
and 50 series GPUs, and the default models for offline use. The cache mount
below preserves TensorRT engines across runs. The container runs as root and
can create root-owned files in the mounted directory.
[Model and cache settings](docs/configuration.md#pipelinesreconstructionvirtual_depthstereo)

Run from the repository root with `scene.ply` and the prepared
`scene-config.yaml` in the current directory.

```bash
docker build -t gs-tiled-depth .
docker run --rm --gpus all -v "$PWD:/work" -v "$PWD/trt-cache:/opt/trt_cache" gs-tiled-depth \
  reconstruct /work/scene.ply \
  --config /work/scene-config.yaml \
  --output /work/scene.usdc \
  --report /work/scene-report.json
```

## Output formats and reporting

The output extension selects USD (`.usd`, `.usda`, `.usdc`), PLY, GLB, OBJ,
or STL. A path without an extension gets `.usdc`. Pass `--overwrite` to
replace an existing mesh. Reconstructed meshes are rotated into
`output.up_axis` (default `Z`; accepts `Y` or `Z`) and use a uniform display
color where supported. USD records `output.up_axis` and `scene.meters_per_unit`
as stage metadata. Changing only `output.up_axis` reuses reconstruction
checkpoints and re-exports in the requested frame.

To resume, use the same input, reconstruction settings, and checkpoint
directory. Checkpoints are saved beside the output by default. Use
`--work-dir` to select their location.

The CLI logs progress and a completion summary. Pass `--report run.json` to
save the JSON report, and add `--profile` for detailed timings and a memory
timeline. [Report fields](docs/configuration.md#json-run-report)

## Examples and performance measurements

The examples use cropped scenes by [Paolo Tosolini](https://superspl.at/user/tosolini)
under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). These runs used
the standard samples, fresh checkpoints, and `--profile` on Ubuntu 24.04.5
with a Ryzen 5 7600, 64 GiB RAM, and an RTX 3060 (12 GiB). Peak RSS is the
process memory high-water mark. GPU figures are PyTorch allocated memory.

| Scene | 3DGS capture | Reconstructed mesh | Time (min) | Peak RSS (GiB) | PyTorch peak VRAM (GiB) |
| --- | --- | --- | ---: | ---: | ---: |
| [Tucson Military Vehicle Museum, Arizona](https://superspl.at/scene/e15bf2d0) | [Capture](docs/images/tucson-capture.png) | [Mesh](docs/images/tucson-mesh-standard.png) | 26.50 | 9.58 | 3.385 |
| [Main Square, Trogir, Croatia](https://superspl.at/scene/89f82474) | [Capture](docs/images/main-square-trogir-capture.png) | [Mesh](docs/images/main-square-trogir-mesh-standard.png) | 25.74 | 13.47 | 1.854 |

## Reducing peak RAM use

Increase `pipelines.reconstruction.tsdf.voxel_size` from `0.03` to a value
such as `0.05` to reduce memory and triangle count. Use a smaller value such as
`0.02` when detail such as stair treads matters. Lengths use input units.

For large scenes, enable [tile simplification](docs/configuration.md#simplify-tiles-before-stitching)
to reduce the number of faces before stitching. See the
[final simplification settings](docs/configuration.md#final-simplification)
for memory and accuracy trade-offs.

## Reconstruction pipeline

![Standard reconstruction using per-tile Open3D scalable TSDF, seam welding, and mesh postprocessing](docs/images/gs-tiled-depth-pipeline-vertical.svg)

[Stage-by-stage guide](docs/pipeline.md) · [TSDF backends](docs/configuration.md#tsdf-backends)

## Compare collider quality

Use [the mesh comparison tool](tools/README.md#compare-collider-quality) to
measure surface differences and topology defects. The
[mesh quality metrics guide](docs/mesh-quality-metrics.md) explains what the
metrics measure.

## Run one mesh postprocessing stage

Use `clean`, `fill-holes`, `smooth`, `flatten-planes`, `simplify`,
`shrinkwrap`, or `validate-topology` on an existing mesh.

```bash
uv run gs-tiled-depth simplify mesh.usdc --config scene-config.yaml --output light.glb
uv run gs-tiled-depth validate-topology mesh.usdc --config scene-config.yaml \
  --mode validate --report topology.json
```

For `flatten-planes`, pass `--source <gaussian.ply>` when semantic inference
or stair flattening (`stairs_mode: flatten`) is enabled. `fill-holes` and
`shrinkwrap` also accept `--source` as optional surface evidence. USD inputs
supply their authored `upAxis` metadata; for formats without up-axis metadata
(such as PLY or OBJ), set `scene.up_axis` to match the mesh's up direction.
[Postprocessing settings](docs/configuration.md#adjust-reconstruction-and-postprocessing)

## Merge splats and a mesh into one USD file

Combine the original Gaussian splats and the reconstructed mesh into one
self-contained `.usdc` for viewers that support the
`ParticleField3DGaussianSplat` schema, such as Isaac Sim 6 and Omniverse.

```bash
uv run gs-tiled-depth merge scene.ply scene.usdc \
  --ply-up-axis=Y \
  --output scene-merged.usdc
```

`--ply-up-axis` is required (`Y`, `Z`, `-Y`, or `-Z`); for a PLY used in
reconstruction, pass the same value as `scene.up_axis`. For a SuperSplat PLY
whose up direction is `-Y`, reconstruct with `scene.up_axis: "-Y"` and merge
the original PLY with the exported USD using `--ply-up-axis=-Y`:

```bash
uv run gs-tiled-depth merge scene.ply scene.usdc \
  --ply-up-axis=-Y \
  --output scene-merged.usdc
```

The input mesh's USD metadata supplies the mesh up axis and unit scale.
`--output-up-axis` accepts `Y` or `Z` and defaults to `Z`. Use a distinct
`.usdc` output path and pass `--overwrite` to replace an existing output.

## Development

```bash
uv run pytest
uv run ruff check src tests
uv run ruff format --check src tests
uv run ty check src
```

## License

[MIT](LICENSE) · [Third-party software and model licenses](THIRD-PARTY-LICENSES.md)
