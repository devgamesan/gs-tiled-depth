# gs-tiled-depth

![CI](https://github.com/devgamesan/gs-tiled-depth/actions/workflows/ci.yml/badge.svg)
![License](https://img.shields.io/badge/license-MIT-blue.svg)
![Python](https://img.shields.io/badge/python-3.12-blue.svg)
![Release](https://img.shields.io/github/v/release/devgamesan/gs-tiled-depth)
![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)

gs-tiled-depth reconstructs triangle meshes from a standard Graphdeco 3D
Gaussian Splatting (3DGS) PLY file. The input PLY may provide opacity either
as the standard logit-space `opacity` property or as the pre-activated
`opacity_linear` property in [0, 1]. It renders virtual depth views, processes
large scenes in tiles, and joins the tile meshes. Completed tiles can be
reused when resuming a run.

Project dependencies and default pretrained models use licenses that permit
commercial use, subject to their terms. See the
[third-party license list](THIRD-PARTY-LICENSES.md) for details.

## Requirements

- Linux x86_64, an NVIDIA GPU, and a compatible NVIDIA driver.
- If system RAM is limited, see [Reducing peak RAM use](#reducing-peak-ram-use).

### Local installation

Install Python 3.12, `uv`, a CUDA Toolkit with `nvcc`, and a C++ compiler
supported by the toolkit. Use a toolkit that supports your GPU's compute
capability. `uv sync` installs the Python dependencies, including PyTorch,
`gsplat`, and Warp. Median depth uses Warp by default on NVIDIA CUDA compute
capability 8.6 or newer. Mesh smoothing, semantic camera raycasting, and
semantic label transfer use Warp on CUDA by default when the data fits within
the GPU memory budget, falling back to CPU otherwise. The first reconstruction
builds the `gsplat` CUDA extension if it is missing from the cache.

Run these commands from the repository root.

```bash
uv sync --locked
uv run gs-tiled-depth --help
```

### Docker

The image includes CUDA 12.8, TensorRT 10 runtime libraries for `sm_86`/`sm_89`/`sm_120`+PTX (FP16 `stereo`/`hybrid` acceleration), and precompiled `gsplat` kernels for RTX 30, 40,
and 50 series GPUs, along with the semantic segmentation and stereo depth
runtime packages. The default stereo ONNX model (`nvidia/c-fast-foundationstereo`)
and both sample EoMT semantic segmentation models
(`tue-mps/ade20k_semantic_eomt_large_512` and
`tue-mps/coco_panoptic_eomt_small_640_2x`) are pre-downloaded into
`/opt/hf_cache` (`HF_HOME`) during `docker build`, and `HF_HUB_OFFLINE=1` is set
so runs work offline without external network access. Mount a host directory to
`/opt/trt_cache` (`GS_TILED_DEPTH_TRT_CACHE_DIR`) to persist compiled TensorRT
engines across container runs and avoid the first-run engine build (several minutes);
override `HF_HOME` and unset `HF_HUB_OFFLINE` only if you want to fetch
additional Hugging Face models. Install the NVIDIA driver and configure Docker
for GPU access. [NVIDIA Container Toolkit setup](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html#configuring-docker)

The container runs as root. Depending on your Docker setup, it can create
root-owned files in the mounted directory.

Build from the repository root, then run with `scene.ply` in the mounted
directory.

```bash
docker build -t gs-tiled-depth .
docker run --rm --gpus all -v "$PWD:/work" -v "$PWD/trt-cache:/opt/trt_cache" gs-tiled-depth \
  reconstruct /work/scene.ply \
  --config /work/pipeline_config.outdoor.sample.yaml \
  --output /work/scene.usdc \
  --work-dir /work/scene-work \
  --report /work/scene-report.json
```

## Reconstruct a mesh

Copy the [indoor](pipeline_config.indoor.sample.yaml) or
[outdoor](pipeline_config.outdoor.sample.yaml) sample to `scene-config.yaml`. For advanced settings, copy the options
you need from the [full configuration template](docs/templates/pipeline_config.full.yaml).
Set `scene.up_axis` to `Y` or `Z` to match the input PLY. The exported mesh
uses the source coordinate frame. Both samples default to a voxel size of
`0.03` input units (3 cm for meter-based scenes). Lower `tsdf.voxel_size` to
`0.02` (2 cm) when fine detail such as stairs matters, or use a value larger
than `0.03` (for example `0.05`, 5 cm) if system RAM is limited; see
[Reducing peak RAM use](#reducing-peak-ram-use).

```bash
uv run gs-tiled-depth reconstruct /path/to/scene.ply \
  --config scene-config.yaml \
  --output /path/to/scene.usdc
```

Use the same input, reconstruction settings, and checkpoint directory to
resume a run. Checkpoints are saved beside the output mesh by default. Use
`--work-dir` to choose a different directory.

Reconstruction and standalone mesh postprocessing write timestamped, single-line
progress and summaries to stdout. Use `--report run.json` with `reconstruct` to
save the full JSON report.

Both samples enable floor correction, stair-tread flattening, and
semantic veto under `pipelines.mesh_postprocess.plane_flattening`. Wall and
ceiling correction are optional and disabled in both samples. The indoor sample
defaults to `tue-mps/ade20k_semantic_eomt_large_512` and the outdoor sample
defaults to `tue-mps/coco_panoptic_eomt_small_640_2x`; models are downloaded
from Hugging Face on first run. Set `semantic.enabled` and `stairs` to `false`
to run geometry-only plane flattening, or set `floor` to `false` to disable
floor correction. See the [configuration guide](docs/configuration.md) for depth methods and
postprocessing settings. Keep the default `median` depth method for the fastest reconstruction and
lowest floater ratio on general and outdoor scenes.
Use `virtual_depth.method: hybrid` when you want stereo depth completion to
reduce boundary edges and holes (indoor or outdoor scenes); quality gates limit
floaters while falling back to `median` on occluded regions. Pure `stereo` has
no `median` fallback, so tight indoor scenes may need looser gates in
`virtual_depth.stereo` (see the configuration guide). The first `hybrid` or
`stereo` run with an empty TensorRT cache builds the FP16 engine (several
minutes—around 10 minutes on an RTX 3060), and subsequent runs reuse the cached
engine in a few seconds.

Set `pipelines.mesh_postprocess.remeshing.enabled` to `true` to try
experimental adaptive remeshing of the assembled mesh. It runs after structural
correction and before local shrinkwrap. It targets poor triangle shapes and
uneven edge lengths while protecting openings, sharp edges, tile seams,
corrected structures, and semantic boundaries when labels are available.
Edge lengths, displacement, and surface error use input-coordinate units.
The stage works on bounded patches and keeps the original faces when a
patch exceeds the geometry or topology limits. Dense regions can be skipped.
Use `--report` to review triangle quality and accepted, skipped, or rolled-back
patches.

## Examples and performance measurements

The examples use cropped [SuperSplat scenes by Paolo Tosolini](https://superspl.at/user/tosolini)
under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Both samples
use 2D tiles with adaptive `nbv` camera placement and `median` depth by default;
`3d` tiling, `orbit` camera placement, and `expected` depth remain available as
options.

Measurements were taken on Ubuntu 24.04.5 with an AMD Ryzen 5 7600,
64 GiB RAM, and a GeForce RTX 3060 (12 GiB). The runs used the standard
samples (0.03-unit voxels), fresh checkpoints, and `--profile`. Peak RSS is the process
memory high-water mark, and PyTorch peak VRAM is the peak allocated GPU memory
across all reconstruction and postprocessing stages. The mesh images show
these reconstructions with camera poses matching the 3DGS captures.

**Indoor scenes**

| Scene | 3DGS capture | Reconstructed mesh | Time (min) | Peak RSS (GiB) | PyTorch peak VRAM (GiB) |
| --- | --- | --- | ---: | ---: | ---: |
| [Tucson Military Vehicle Museum, Arizona](https://superspl.at/scene/e15bf2d0) | <img src="docs/images/tucson-capture.png"> | <img src="docs/images/tucson-mesh-standard.png"> | 26.50 | 9.58 | 3.385 |

**Outdoor scenes**

| Scene | 3DGS capture | Reconstructed mesh | Time (min) | Peak RSS (GiB) | PyTorch peak VRAM (GiB) |
| --- | --- | --- | ---: | ---: | ---: |
| [Main Square, Trogir, Croatia](https://superspl.at/scene/89f82474) | <img src="docs/images/main-square-trogir-capture.png"> | <img src="docs/images/main-square-trogir-mesh-standard.png"> | 25.74 | 13.47 | 1.854 |

## Reducing peak RAM use

- **Increase `tsdf.voxel_size`.** Both samples default to `0.03` input units
  (3 cm for meter-based scenes). Use `0.02` (2 cm) when fine detail such as
  stairs matters, or set a value larger than `0.03` (for example `0.05`,
  5 cm) when system RAM is limited to reduce TSDF memory, extracted triangle
  counts, and host RAM use under `pipelines.reconstruction.tsdf` in
  `scene-config.yaml`.

  ```yaml
    tsdf:
      voxel_size: 0.05
  ```

- **25% tile simplification.** Simplify each clipped tile before stitching,
  targeting 25% of its original faces. This lowers peak RAM use during
  stitching and postprocessing. Topology and border checks may retain more
  faces. Both samples leave this stage disabled. Add the following settings
  under `pipelines.reconstruction` in `scene-config.yaml`.

  ```yaml
    tile_simplification:
      enabled: true
      target_face_ratio: 0.25
      preserve_border: true
  ```

- **Semantic-aware tolerance-based simplification (opt-in).**
  Set `pipelines.mesh_postprocess.simplification.mode` to `tolerance` to
  control decimation by physical surface-error tolerances (in meters,
  converted via `scene.meters_per_unit`) instead of a fixed face ratio.
  Default per-class budgets are 5 mm (`floor`, `stairs`, `ramp`), 10 mm
  (`obstacle`), 15 mm (`wall`, `unknown`), and 30 mm (`ceiling`, applied only to
  downward-facing horizontal surfaces above the scene median height). Missing
  or low-confidence labels fall back conservatively to `unknown`. Shared patch
  boundaries, tile seams, corrected surfaces, curve corners, and thin two-sided
  obstacles are locked, while straight ridge, semantic-boundary, and open
  boundary segments permit 1D collinear collapses. When enabled together with
  `plane_flattening`, `post_plane_flattening: true` (default) runs tolerance
  decimation after plane flattening. Retained planar floor faces remain eligible
  for simplification. Stair treads, rebuilt and filled patches, and replacement
  meshes with their blended seams stay protected. Patches that exceed error or
  topology checks are rolled back. Leave
  `mode: ratio` (default) for existing face-budget QEM behavior.

- **Partitioned final simplification.**
  `pipelines.mesh_postprocess.simplification.partitioned` defaults to
  `true`. When `preserve_border` is enabled and the mesh has at least
  5 million triangles, the final simplifier splits faces into flat spatial
  partitions targeting at most 20 million triangles per partition (up to 16
  partitions, or 32 above 320 million triangles) and simplifies them
  sequentially to lower peak host RAM. It retries with the full mesh if the
  partitioned result fails topology or boundary validation. Set `partitioned`
  to `false` to process the whole mesh in one pass. See the
  [configuration guide](docs/configuration.md#final-simplification) for details.

## Reconstruction pipeline

The diagram shows the standard `open3d_scalable` reconstruction path. See the
[configuration guide](docs/configuration.md#tsdf-backends) for other TSDF backends.

![Reconstruction pipeline showing tile clipping, optional tile simplification, seam welding, and mesh postprocessing](docs/images/gs-tiled-depth-pipeline-vertical.svg)

For a stage-by-stage explanation with diagrams, see the [pipeline guide](docs/pipeline.md).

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
and benchmark usage, see the [tool documentation](tools/README.md). For an
explanation of every reported metric and how to interpret it, see the
[mesh quality metrics guide](docs/mesh-quality-metrics.md).

## Run one mesh postprocessing stage

Use `clean`, `fill-holes`, `smooth`, `flatten-planes`, or `simplify` on an
existing mesh. Use `shrinkwrap` for opt-in bounded sparse volumetric closure
(`pipelines.mesh_postprocess.local_shrinkwrap`, disabled by default). Use
`validate-topology` to inspect mesh topology defects or run opt-in bounded
local repairs (`pipelines.mesh_postprocess.topology_validation`, disabled by
default). Repair reports include the edits applied to the output mesh and the
locations of rejected edits. With coincident-vertex merging enabled, repair
also limits pinch-vertex splits to keep the coincident duplicate count from
increasing.

```bash
uv run gs-tiled-depth simplify mesh.usdc --config pipeline_config.outdoor.sample.yaml --output light.glb
uv run gs-tiled-depth shrinkwrap mesh.usdc --config pipeline_config.outdoor.sample.yaml --output wrapped.usdc --report shrinkwrap.json
uv run gs-tiled-depth validate-topology mesh.usdc --config pipeline_config.outdoor.sample.yaml --mode validate --report topology.json
```

For `flatten-planes`, select surfaces under
`pipelines.mesh_postprocess.plane_flattening`. Pass `--source <gaussian.ply>`
to `flatten-planes` or `fill-holes` to use the original scene as evidence for
filling gaps; `flatten-planes` also requires `--source` when
`semantic.enabled` or `stairs` is `true`, and accepts `--device` (default
`cuda:0`) for semantic inference. See the
[configuration guide](docs/configuration.md#adjust-reconstruction-and-postprocessing)
for stage settings and limitations.

## Merge splats and a mesh into one USD file

Combine the original Gaussian splats and the reconstructed mesh into one
self-contained `.usdc` for viewers that support the
`ParticleField3DGaussianSplat` schema, such as Isaac Sim 6 and Omniverse.

```bash
uv run gs-tiled-depth merge scene.ply scene.usdc --output scene-merged.usdc
```

The input mesh's USD metadata supplies the up axis and unit scale.
`--output-up-axis` defaults to `Z`. Use a distinct `.usdc` output path and
pass `--overwrite` to replace an existing output.

## Development

```bash
uv run pytest
uv run ruff check src tests
uv run ruff format --check src tests
uv run ty check src
```

## License

[MIT](LICENSE) · [Third-party software licenses](THIRD-PARTY-LICENSES.md)
