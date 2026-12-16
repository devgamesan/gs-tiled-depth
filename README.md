# gs-tiled-depth

![CI](https://github.com/devgamesan/gs-tiled-depth/actions/workflows/ci.yml/badge.svg)
![License](https://img.shields.io/badge/license-MIT-blue.svg)
![Python](https://img.shields.io/badge/python-3.12-blue.svg)
![Release](https://img.shields.io/github/v/release/devgamesan/gs-tiled-depth)
![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)

gs-tiled-depth reconstructs triangle meshes from trained 3D Gaussian Splatting
(3DGS) scenes. To handle large scenes, it divides the scene into smaller,
overlapping regions called tiles. It generates virtual depth views from a
standard Graphdeco PLY file, reconstructs a mesh for each tile, and joins those
meshes into one. It also supports optional floater removal and mesh postprocessing.

## Key features

- **Start from a single scene file.** A standard Graphdeco 3DGS PLY is enough.
  The tool generates virtual camera views, so the original images, camera
  poses, and calibration files are not required.
- **Process and resume by tile.** Reconstruct the scene with horizontal 2D
  tiles or 3D tiles that also divide along the up axis. Rerun with the same
  input, reconstruction settings, and work directory to reuse completed tiles.
- **Check mesh statistics in the report.** The report records the number and
  total length of open edges along tile seams after joining. It also counts
  boundary and non-manifold edges for the joined mesh, each enabled
  postprocessing stage, and the final mesh.
- **Adjust reconstruction and postprocessing.** Configure voxel size and
  optional postprocessing such as hole filling and smoothing. Set separate
  target face ratios for tiles before joining and for the final mesh.

## Requirements

- Linux x86_64, an NVIDIA GPU, and a compatible NVIDIA driver.
- If system RAM is limited, start with a 25% sample configuration. See the
  [sample measurements](#examples-and-performance-measurements) for observed
  peak RAM use with both configurations.

### Local installation

Install Python 3.12, `uv`, a CUDA Toolkit with `nvcc`, and a C++ compiler
supported by the toolkit. Use a toolkit that supports your GPU's compute
capability. `uv sync` installs the Python dependencies, including PyTorch
and `gsplat`. The first reconstruction builds the `gsplat` CUDA extension
if it is missing from the cache.

Run these commands from the repository root.

```bash
uv sync --locked
uv run gs-tiled-depth --help
```

### Docker

The image includes CUDA 12.8 and precompiled `gsplat` kernels for RTX 30, 40,
and 50 series GPUs. Install the NVIDIA driver and configure Docker for GPU
access. [NVIDIA Container Toolkit setup](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html#configuring-docker)

The container runs as root. Depending on your Docker setup, it can create
root-owned files in the mounted directory.

Build from the repository root, then run with `scene.ply` in the mounted
directory.

```bash
docker build -t gs-tiled-depth .
docker run --rm --gpus all -v "$PWD:/work" gs-tiled-depth \
  reconstruct /work/scene.ply \
  --config /work/pipeline_config.outdoor.sample.yaml \
  --output /work/scene.usdc \
  --work-dir /work/scene-work \
  --report /work/scene-report.json
```

## Reconstruct a mesh

Copy the [indoor](pipeline_config.indoor.sample.yaml) or
[outdoor](pipeline_config.outdoor.sample.yaml) sample to `scene-config.yaml`.
Set `scene.up_axis` to `Y` or `Z` to match the input PLY. The exported mesh
uses the source coordinate frame.

```bash
uv run gs-tiled-depth reconstruct /path/to/scene.ply \
  --config scene-config.yaml \
  --output /path/to/scene.usdc
```

Use the same input, reconstruction settings, and checkpoint directory to
resume a run. Checkpoints are saved beside the output mesh by default. Use
`--work-dir` to choose a different directory.

`pipelines.reconstruction.virtual_depth.method` selects Expected Depth or
opacity-median depth. Expected Depth remains the default. See the
[configuration guide](docs/configuration.md#adjust-reconstruction-and-postprocessing)
for the method definitions and optional depth-map export.

## Examples and performance measurements

The examples use four preprocessed 3D Gaussian Splatting scenes published on
SuperSplat by Paolo Tosolini (@tosolini). Each scene is licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Sky and unwanted
Gaussians were removed before cropping each scene to the ground surface and
structures of interest.

| Scene | Environment | Source | Author |
| --- | --- | --- | --- |
| Tucson Military Vehicle Museum, Arizona | Indoor | [SuperSplat](https://superspl.at/scene/e15bf2d0) | [tosolini](https://superspl.at/user/tosolini) |
| Council Chamber, Trieste, Italy | Indoor | [SuperSplat](https://superspl.at/scene/b1143d5c) | [tosolini](https://superspl.at/user/tosolini) |
| Gold King Mine, Arizona | Outdoor | [SuperSplat](https://superspl.at/scene/bb5062d1) | [tosolini](https://superspl.at/user/tosolini) |
| Main Square, Trogir, Croatia | Outdoor | [SuperSplat](https://superspl.at/scene/89f82474) | [tosolini](https://superspl.at/user/tosolini) |

Processing time and peak memory were measured on Ubuntu 24.04.5 with an AMD
Ryzen 5 7600 CPU (6 cores / 12 threads), 64 GiB RAM, and an NVIDIA GeForce RTX
3060 (12 GiB). All sample configurations use 24 virtual views, voxel size
0.05, and 15 smoothing iterations.

The indoor scenes contain geometry across the room height, including walls,
ceilings, and exhibits. The indoor sample uses 3D tiles to divide that volume
along the up axis, so each tile covers a smaller vertical range. We recommend
this configuration for these indoor scenes. The outdoor sample uses 2D tiles
to partition the scene across the ground plane.

### Standard sample configurations

Use `pipeline_config.indoor.sample.yaml` for indoor scenes and
`pipeline_config.outdoor.sample.yaml` for outdoor scenes.

**Indoor scenes**

| Scene | 3DGS capture | Reconstructed mesh | Time (min) | Peak RSS (GiB) | PyTorch peak VRAM (GiB) |
| --- | --- | --- | ---: | ---: | ---: |
| Tucson | <img src="docs/images/tucson-capture.png"> | <img src="docs/images/tucson-mesh-standard.png"> | 5.9 | 10.02 | 0.295 |
| Council Chamber | <img src="docs/images/council-chamber-capture.png"> | <img src="docs/images/council-chamber-mesh-standard.png"> | 1.2 | 3.47 | 0.342 |

**Outdoor scenes**

| Scene | 3DGS capture | Reconstructed mesh | Time (min) | Peak RSS (GiB) | PyTorch peak VRAM (GiB) |
| --- | --- | --- | ---: | ---: | ---: |
| Gold King Mine | <img src="docs/images/gold-king-mine-capture.png"> | <img src="docs/images/gold-king-mine-mesh-standard.png"> | 4.9 | 10.16 | 0.664 |
| Main Square, Trogir | <img src="docs/images/main-square-trogir-capture.png"> | <img src="docs/images/main-square-trogir-mesh-standard.png"> | 5.4 | 12.26 | 0.103 |

### Sample configurations targeting 25% of each tile's faces

These configurations simplify each clipped tile before stitching, aiming to
keep about 25% of its faces (roughly 75% fewer). This reduces the mesh size
handled during stitching and postprocessing, which can lower RAM use and
processing time. Tiles use the same [safety checks as final simplification](docs/configuration.md#simplify-tiles-before-stitching).
These checks can leave more than 25% of the faces or keep a tile unchanged.
Inspect the result for loss of geometric detail.

Use `pipeline_config.indoor.tile_simplification_25.sample.yaml` for indoor
scenes and `pipeline_config.outdoor.tile_simplification_25.sample.yaml` for
outdoor scenes.

**Indoor scenes**

| Scene | 3DGS capture | Reconstructed mesh | Time (min) | Peak RSS (GiB) | PyTorch peak VRAM (GiB) |
| --- | --- | --- | ---: | ---: | ---: |
| Tucson | <img src="docs/images/tucson-capture.png"> | <img src="docs/images/tucson-mesh-tile-25.png"> | 4.2 | 3.99 | 0.295 |
| Council Chamber | <img src="docs/images/council-chamber-capture.png"> | <img src="docs/images/council-chamber-mesh-tile-25.png"> | 0.9 | 2.37 | 0.342 |

**Outdoor scenes**

| Scene | 3DGS capture | Reconstructed mesh | Time (min) | Peak RSS (GiB) | PyTorch peak VRAM (GiB) |
| --- | --- | --- | ---: | ---: | ---: |
| Gold King Mine | <img src="docs/images/gold-king-mine-capture.png"> | <img src="docs/images/gold-king-mine-mesh-tile-25.png"> | 3.1 | 4.55 | 0.664 |
| Main Square, Trogir | <img src="docs/images/main-square-trogir-capture.png"> | <img src="docs/images/main-square-trogir-mesh-tile-25.png"> | 3.3 | 5.02 | 0.103 |

## Reconstruction pipeline

![Reconstruction pipeline showing tile clipping, optional tile simplification, seam welding, and mesh postprocessing](docs/images/gs-tiled-depth-pipeline-vertical.svg)

The tool reconstructs a mesh for each tile, clips it to the tile's core,
and joins neighboring meshes along their seams.
See the [configuration guide](docs/configuration.md) for tuning and TSDF backends.

## Output formats and reporting

The output extension selects the format. Supported formats are USD
(`.usd`, `.usda`, `.usdc`), PLY, GLB, OBJ, and STL. A path without an
extension gets `.usdc`. Use `--overwrite` to replace an existing mesh.
The output uses a uniform display color where supported; it does not transfer
colors or textures from the 3DGS scene.

USD stores the up axis and unit scale from `scene.up_axis` and
`scene.meters_per_unit` as stage metadata. Set these values to match the
source scene. If the destination stage uses a different axis or scale,
apply the corresponding transform when placing the mesh.

Use `--report` to save the JSON run report to a file. By default the CLI prints
it after the progress messages. Add `--profile` for per-stage timings and
a memory timeline saved alongside the mesh. See the [report fields](docs/configuration.md#json-run-report)
for details.

## Compare collider quality

Use [`tools/compare_mesh_quality.py`](tools/compare_mesh_quality.py) to compare
mesh quality and collision-related defects. For metrics, input units, options,
and benchmark usage, see the [tool documentation](tools/README.md).

## Run one mesh postprocessing stage

Use `clean`, `fill-holes`, `smooth`, `flatten-planes`, or `simplify` to process an existing mesh. Set the selected surface to `true` under `pipelines.mesh_postprocess.plane_flattening` to use `flatten-planes`.
Corrections run after simplification. Set `floor: true` for floors and ramps. Planar interiors are retriangulated automatically. Pass `flatten-planes --source <gaussian.ply>` to allow small gaps supported by source observations to be filled. See [surface correction](docs/configuration.md#plane-flattening) for limitations.

Smoothing holds sharp creases in place and limits vertex movements that would
flip or collapse triangles. When a contraction is reduced or blocked, the
corresponding expansion is reduced by the same fraction or blocked. Enable
`smoothing.preserve_boundary` to pin open
mesh boundaries. Smoothing runs on CPU threads and may take a few extra seconds
on first use to compile the geometry checks. The iteration count is an upper
limit. Smoothing stops early when a full pair of steps leaves all
vertices unchanged.

Simplification keeps open boundary vertices fixed by default
and keeps the input mesh when no reduction candidate preserves topology and
border vertices. By default, final simplification processes the whole mesh.
To reduce peak memory on large meshes, set
[`pipelines.mesh_postprocess.simplification.partitioned`](docs/configuration.md#final-simplification)
to `true`. This can change local surface detail.

Hole filling skips self-intersecting projected boundaries, caps that face
back over a flat sheet, and patches that create non-manifold edges or duplicate
faces. During reconstruction, each new triangle's centroid must have a Gaussian
center within twice `tsdf.voxel_size` and closer than the nearest segment of
the hole boundary. This keeps points on the rim alone from justifying a fill.
Use `fill-holes --source <gaussian.ply>` to apply the same check to an existing mesh.

For example:

```bash
uv run gs-tiled-depth simplify mesh.usdc --config pipeline_config.outdoor.sample.yaml --output light.glb
```

The stage's `enabled` setting controls whether it runs as part of `reconstruct`.

## Merge splats and a mesh into one USD file

Combine the original Gaussian splats and the reconstructed mesh into one
self-contained `.usdc` for viewers that support the
`ParticleField3DGaussianSplat` schema, such as Isaac Sim 6 and Omniverse.

```bash
uv run gs-tiled-depth merge scene.ply scene.usdc --output scene-merged.usdc
```

- The input up axis and unit scale are read from the mesh USD stage metadata
  that `reconstruct` writes. `--output-up-axis` selects the up axis of the
  merged stage (default `Z`, the Isaac Sim convention). When the axes differ,
  the merged content is rotated 90 degrees around X on `/World`.
- The output stage flattens `/World/GaussianSplats` and `/World/Mesh` into one
  `.usdc` that no longer references the input files.
- The output must end in `.usdc` and differ from both inputs. Use `--overwrite`
  to replace an existing file.
- Splats require Isaac Sim 6 or an Omniverse-based viewer; USD builds without
  the `ParticleField3DGaussianSplat` schema still show the mesh.

## Development

```bash
uv run pytest
uv run ruff check src tests
uv run ruff format --check src tests
```

## License

[MIT](LICENSE) · [Third-party software licenses](THIRD-PARTY-LICENSES.md)
