# gs-tiled-depth

![CI](https://github.com/devgamesan/gs-tiled-depth/actions/workflows/ci.yml/badge.svg)
![License](https://img.shields.io/badge/license-MIT-blue.svg)
![Python](https://img.shields.io/badge/python-3.12-blue.svg)
![Release](https://img.shields.io/github/v/release/devgamesan/gs-tiled-depth)
![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)

gs-tiled-depth reconstructs triangle meshes for physics simulation from
trained 3D Gaussian Splatting (3DGS) scenes. It generates virtual depth views
from a standard Graphdeco-layout PLY, reconstructs the scene in overlapping
tiles, and joins the tile meshes into one output. Optional floater removal and
mesh postprocessing help prepare the geometry for use as a static collider.
Import the mesh into your simulator and configure its collision properties there.

## Key features

- **Start from a single scene file.** A standard Graphdeco 3DGS PLY is enough.
  The tool generates virtual camera views, so the original images, camera
  poses, and calibration files are not required.
- **Process and resume by tile.** Reconstruct the scene with horizontal 2D
  tiles or 3D tiles that also divide along the up axis. Matching tile and mesh
  checkpoints can be reused after an interrupted run.
- **Inspect the joined mesh.** The tool clips and joins tile meshes into one
  output. Its report includes seam measurements and mesh topology counts for
  the stitched mesh, enabled postprocessing stages, and final output.
- **Adjust reconstruction and postprocessing.** Configure voxel size and
  optional floater removal, per-tile simplification, cleaning, hole filling,
  smoothing, and final simplification. Set target face ratios to control both
  simplification stages.

## Examples and performance measurements

The examples use five preprocessed 3D Gaussian Splatting scenes published on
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
| Historical Muggia, Italy | Outdoor | [SuperSplat](https://superspl.at/scene/44a2f8cc) | [tosolini](https://superspl.at/user/tosolini) |

Processing time and peak memory were measured on Ubuntu 24.04.5 with an AMD
Ryzen 5 7600 CPU (6 cores / 12 threads), 64 GiB RAM, and an NVIDIA GeForce RTX
3060 (12 GiB). All sample configurations use 24 virtual views, voxel size
0.05, and 15 smoothing iterations. Indoor configurations use 3D tiling and
outdoor configurations use 2D tiling.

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
| Tucson | <img src="docs/images/1-1_3dgs.png"> | <img src="docs/images/1-1_mesh.png"> | 5.9 | 10.02 | 0.295 |
| Council Chamber | <img src="docs/images/1-4_3dgs.png"> | <img src="docs/images/1-4_mesh.png"> | 1.2 | 3.47 | 0.342 |

**Outdoor scenes**

| Scene | 3DGS capture | Reconstructed mesh | Time (min) | Peak RSS (GiB) | PyTorch peak VRAM (GiB) |
| --- | --- | --- | ---: | ---: | ---: |
| Gold King Mine | <img src="docs/images/1-2_3dgs.png"> | <img src="docs/images/1-2_mesh.png"> | 4.9 | 10.16 | 0.664 |
| Main Square, Trogir | <img src="docs/images/1-3_3dgs.png"> | <img src="docs/images/1-3_mesh.png"> | 5.4 | 12.26 | 0.103 |
| Historical Muggia | <!-- Add capture and mesh images manually --> | <!-- Add capture and mesh images manually --> | 16.4 | 30.93 | 0.291 |

### Sample configurations targeting 25% of each tile's faces

These configurations simplify each clipped tile before stitching, aiming to
keep about 25% of its faces (roughly 75% fewer). This reduces the mesh size
handled during stitching and postprocessing, which can lower RAM use and
processing time. Border preservation can leave more than 25%, and simplification
can remove geometric details, so inspect the mesh before adopting this setting.

Use `pipeline_config.indoor.tile_simplification_25.sample.yaml` for indoor
scenes and `pipeline_config.outdoor.tile_simplification_25.sample.yaml` for
outdoor scenes.

**Indoor scenes**

| Scene | 3DGS capture | Reconstructed mesh | Time (min) | Peak RSS (GiB) | PyTorch peak VRAM (GiB) |
| --- | --- | --- | ---: | ---: | ---: |
| Tucson | <img src="docs/images/2-1_3dgs.png"> | <img src="docs/images/2-1_mesh.png"> | 4.2 | 3.99 | 0.295 |
| Council Chamber | <img src="docs/images/2-4_3dgs.png"> | <img src="docs/images/2-4_mesh.png"> | 0.9 | 2.37 | 0.342 |

**Outdoor scenes**

| Scene | 3DGS capture | Reconstructed mesh | Time (min) | Peak RSS (GiB) | PyTorch peak VRAM (GiB) |
| --- | --- | --- | ---: | ---: | ---: |
| Gold King Mine | <img src="docs/images/2-2_3dgs.png"> | <img src="docs/images/2-2_mesh.png"> | 3.1 | 4.55 | 0.664 |
| Main Square, Trogir | <img src="docs/images/2-3_3dgs.png"> | <img src="docs/images/2-3_mesh.png"> | 3.3 | 5.02 | 0.103 |
| Historical Muggia | <!-- Add capture and mesh images manually --> | <!-- Add capture and mesh images manually --> | 10.6 | 9.99 | 0.291 |

### Profiling

Pass `--profile` to include per-stage timings and sampled resource usage in the
JSON run report.

```bash
uv run gs-tiled-depth reconstruct /path/to/input.ply \
  --config pipeline_config.outdoor.tile_simplification_25.sample.yaml \
  --output /path/to/scene.usdc \
  --work-dir /path/to/scene-work \
  --report /path/to/scene-report.json \
  --profile
```

## Requirements

- Linux x86_64, an NVIDIA GPU, and a compatible NVIDIA driver.
- **32 GiB of system RAM is recommended** for the 25% sample configurations.
  Peak RSS ranged from **2.37 to 9.99 GiB** in those runs. The standard
  configurations ranged from **3.47 to 30.93 GiB**, so 64 GiB provides more
  headroom for large scenes like Muggia.
- The examples were run on an NVIDIA GeForce RTX 3060 with **12 GiB VRAM**.
  PyTorch-reported peak VRAM ranged from **0.103 to 0.664 GiB**. GPU memory
  use can vary with the scene, configuration, and other GPU workloads.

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

Choose the indoor or outdoor sample configuration and pass its path with
`--config`. Set `scene.up_axis` in a copy when the input uses Z-up.

## Reconstruct a mesh

Choose the indoor or outdoor sample configuration. Copy it to a working YAML
file, then set `scene.up_axis` to `Y` or `Z` to match the input PLY. The exported
mesh uses the source coordinate frame.

```bash
uv run gs-tiled-depth reconstruct /path/to/scene.ply \
  --config pipeline_config.outdoor.sample.yaml \
  --output /path/to/scene.usdc \
  --device cuda:0 \
  --work-dir /path/to/scene-work \
  --report /path/to/scene-report.json
```

`--config` is required for reconstruction and postprocessing. The indoor
sample uses 3D tiling. The outdoor sample uses 2D tiling. Set `vertical_tile_size`
when configuring 3D tiling. Tile sizes and overlaps use source coordinate units.
- Set `floater_removal.enabled: true` to filter isolated Gaussians before
  tiling. The filter can remove isolated low-opacity Gaussians and large
  Gaussians with too few nearby smaller Gaussians. The two checks can be
  enabled independently. Floater removal is off in the sample.
- Use `tsdf.voxel_size` to control the reconstruction detail. Smaller voxels
  preserve finer details and can increase time and memory use. Under
  `pipelines.mesh_postprocess`, you can clean the mesh, fill small holes,
  smooth the surface, and simplify the result. The sample enables all four
  stages and aims to keep about 10% of the faces present before simplification.
  Set `simplification.target_face_count` to use a triangle count instead.

### Configuration guidance

Parameter choices can substantially affect reconstruction quality, processing
time, and memory use, and finding suitable settings can be challenging. For
scene-specific tuning, consider using an AI coding agent that can inspect this
repository's source code and sample configurations. It can help explain the
available parameters and suggest settings to try for your scene and resource
constraints.

### Simplify tiles before stitching

Reducing the number of faces per tile can lower RAM use and processing time
during stitching and postprocessing. The standard samples leave this stage
disabled. The indoor and outdoor 25% samples enable it with
`target_face_ratio: 0.25` and `preserve_border: true` under
`pipelines.reconstruction.tile_simplification`.

```bash
uv run gs-tiled-depth reconstruct /path/to/scene.ply \
  --config pipeline_config.outdoor.tile_simplification_25.sample.yaml \
  --output /path/to/scene.usdc
```

The target is relative to each clipped tile's face count. Border preservation
can leave more than 25% of the faces. After stitching, the final simplification
stage still uses its own target under `pipelines.mesh_postprocess.simplification`.

If an older YAML reports an unknown setting, start from the current sample
and copy over the settings you use.

## Reconstruction pipeline

![Reconstruction pipeline showing tile clipping, optional tile simplification, seam welding, and mesh postprocessing](docs/images/gs-tiled-depth-pipeline-vertical.svg)

For each tile, the tool fuses depth samples that meet the opacity threshold
into a truncated signed distance field (TSDF) and extracts a surface mesh.
The overlap gives neighboring tiles shared input near their edges. After
extraction, the tool clips each mesh to its tile core, optionally simplifies
each clipped mesh, and welds matching vertices along the seams.

`tsdf.backend` selects the TSDF integration and extraction path. The default
`open3d_scalable` uses Open3D's CPU `ScalableTSDFVolume` separately for each
tile. `open3d_tensor` uses Open3D's CUDA `VoxelBlockGrid` separately for each
tile and requires a CUDA-enabled Open3D build. Both per-tile paths clip and
weld extracted meshes.
`shared_grid` integrates every tile's depth views into one CPU
`ScalableTSDFVolume` and extracts the combined surface once. It is experimental
and may use substantial CPU memory. For this backend, disable tile
simplification and hole filling. Each depth pixel is integrated only by the
tile whose core contains its 3D position. This avoids weighting overlap samples
from different tile camera rigs as repeated observations. Smoothing must
preserve mesh boundaries. Final mesh simplification keeps border vertices
fixed. All backends still use CUDA for virtual-depth rendering.

Tensor-only options belong under `tsdf.open3d_tensor`:

```yaml
pipelines:
  reconstruction:
    tsdf:
      backend: open3d_tensor
      open3d_tensor:
        block_count: 16384
        weight_threshold: 0.0
        vram_budget_mib: 4096
```

| Tensor option | Purpose | Default |
| --- | --- | ---: |
| `block_count` | Maximum number of 16³-voxel blocks per tile | 16,384 |
| `weight_threshold` | Minimum TSDF weight for mesh extraction | 0.0 |
| `vram_budget_mib` | Estimated TSDF volume allocation limit in MiB | 4,096 |

Other GPU allocations require additional VRAM. Reconstruction stops if a tile
exceeds the block capacity or available GPU memory. Tensor checkpoints are
tied to their settings and Open3D version.

Rerunning with the same input, reconstruction settings, and work directory
reuses matching tile and stitched-mesh checkpoints. If the output mesh already
exists, pass `--overwrite` or choose a different output path. If you omit
`--work-dir`, the tool saves checkpoints beside the output mesh.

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

USD stores the mesh origin as a double-precision transform and vertex offsets
as single-precision local coordinates. PLY, GLB, and STL store vertex
coordinates as 32-bit floats. OBJ stores decimal text coordinates.

The JSON run report includes the input hash, Gaussian and face counts per
tile, the count and total length of remaining seam boundary edges, mesh
counts, elapsed time, peak process RSS, and peak GPU memory allocated by
PyTorch. The GPU peak can include measurements stored in reused tile
checkpoints.

When tile simplification is enabled, the report also records face counts
before and after simplification and its elapsed time, per tile and in total.

Its `mesh_topology` field records boundary edges, which are used by one face,
and non-manifold edges, which are used by at least three faces, for the
stitched mesh, each enabled postprocessing stage, and the final mesh. Counts
use shared vertex indices. Boundary edges can be intentional, a zero seam
count does not rule out gaps away from tile boundaries, and these counts do
not detect self-intersections.

Use `--report` to write the report to a file, replacing it if it exists.
Without `--report`, the CLI prints the JSON after the progress messages on
stdout.

## Compare collider quality

`tools/compare_mesh_quality.py` compares two mesh files using fixed camera
views and area-weighted surface samples. It reports silhouette overlap, depth
error, bidirectional surface distance percentiles, normal angle error, edge
topology, self-intersections, and final face count. Distances and voxel
thresholds in the report are in meters.

Pass `--skip-self-intersection-check` to omit the potentially expensive
self-intersection check. The report sets `self_intersection_checked` to
`false` and the self-intersection results to `null`; other topology counts are
still reported.

USD inputs use their `metersPerUnit` stage metadata. Pass
`--meters-per-unit` to apply an explicit scale to both inputs, or to scale
formats without USD metadata. When no explicit scale is given, non-USD inputs
are treated as meters. Camera positions and `--voxel-size` use the `before`
mesh's input units and are converted using that mesh's scale.

```bash
uv run python tools/compare_mesh_quality.py before.usdc after.usdc \
  camera-metrics.json quality-results --voxel-size 0.04
uv run python tools/compare_mesh_quality.py before.usdc after.usdc \
  camera-metrics.json quality-results --voxel-size 0.04 \
  --skip-self-intersection-check
uv run python tools/compare_mesh_quality.py before.ply after.ply \
  camera-metrics.json quality-results --meters-per-unit 0.01 --voxel-size 4
```

Run the deterministic synthetic benchmark to check detection of a missing thin
column, a collapsed stair, a cracked seam, and a snagging protrusion. It writes
`quality_benchmark.json` and returns a failing exit status if any expected
regression goes undetected.

```bash
uv run python tools/compare_mesh_quality.py benchmark benchmark-results
```

The benchmark uses 0.1 m voxels and 10,000 fixed-seed samples per feature by
default. Surface retention means the fraction of reference feature samples
within half a voxel of the candidate mesh. Collision probes include finite
raycasts and swept spheres and capsules along paths that cross the synthetic
defects.

## Run one mesh postprocessing stage

```bash
uv run gs-tiled-depth clean mesh.usdc --config pipeline_config.outdoor.sample.yaml --output clean.ply
uv run gs-tiled-depth fill-holes mesh.usdc --config pipeline_config.outdoor.sample.yaml --output filled.usdc
uv run gs-tiled-depth smooth mesh.usdc --config pipeline_config.outdoor.sample.yaml --output smooth.usdc
uv run gs-tiled-depth simplify mesh.usdc --config pipeline_config.outdoor.sample.yaml --output light.glb
```

Each command runs its stage once on an existing mesh. Pass `--config` to
override the sample settings. The stage's `enabled` flag controls only whether
the stage runs as part of `reconstruct`.

## Development

```bash
uv run pytest
uv run ruff check src tests
uv run ruff format --check src tests
```

## License

[MIT](LICENSE) · [Third-party software licenses](THIRD-PARTY-LICENSES.md)
