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

The following examples use four scenes published on SuperSplat by Paolo
Tosolini (@tosolini). Each scene is licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
Before reconstruction, sky and other unwanted Gaussians were removed from each
scene, then the scene was cropped to the ground surface and structures of
interest. The measurements below therefore reflect these preprocessed scenes.

| Scene | Source | Author |
| --- | --- | --- |
| Tucson Military Vehicle Museum, Arizona | [SuperSplat](https://superspl.at/scene/e15bf2d0) | [tosolini](https://superspl.at/user/tosolini) |
| Gold King Mine Ghost Town - Lower Truck Loop - Jerome, Arizona | [SuperSplat](https://superspl.at/scene/bb5062d1) | [tosolini](https://superspl.at/user/tosolini) |
| Main square in Trogir, Croatia | [SuperSplat](https://superspl.at/scene/89f82474) | [tosolini](https://superspl.at/user/tosolini) |
| Council Chamber (Sala del Consiglio) of Trieste, Italy | [SuperSplat](https://superspl.at/scene/b1143d5c) | [tosolini](https://superspl.at/user/tosolini) |

Processing time and peak memory were measured on a machine with an AMD Ryzen 5
7600 CPU (6 cores / 12 threads), 64 GiB RAM, and an NVIDIA GeForce RTX 3060
(12 GiB).

### Default sample configuration

Results using [`pipeline_config.sample.yaml`](pipeline_config.sample.yaml):

| Scene | 3DGS capture | Reconstructed mesh | Time (min) | Peak RSS (GiB) | PyTorch peak VRAM (GiB) |
| --- | --- | --- | ---: | ---: | ---: |
| Tucson Military Vehicle Museum, Arizona | <img src="docs/images/1-1_3dgs.png"> | <img src="docs/images/1-1_mesh.png"> | 1.6 | 4.347 | 0.396 |
| Gold King Mine Ghost Town - Lower Truck Loop - Jerome, Arizona | <img src="docs/images/1-2_3dgs.png"> | <img src="docs/images/1-2_mesh.png"> | 8.4 | 16.81 | 0.341 |
| Main square in Trogir, Croatia | <img src="docs/images/1-3_3dgs.png"> | <img src="docs/images/1-3_mesh.png"> | 13.1 | 20.813 | 0.105 |
| Council Chamber (Sala del Consiglio) of Trieste, Italy | <img src="docs/images/1-4_3dgs.png"> | <img src="docs/images/1-4_mesh.png"> | 11 | 17.228 | 0.663 |

### 25% tile simplification

Results using [`pipeline_config.tile_simplification_25.sample.yaml`](pipeline_config.tile_simplification_25.sample.yaml):

| Scene | 3DGS capture | Reconstructed mesh | Time (min) | Peak RSS (GiB) | PyTorch peak VRAM (GiB) |
| --- | --- | --- | ---: | ---: | ---: |
| Tucson Military Vehicle Museum, Arizona | <img src="docs/images/2-1_3dgs.png"> | <img src="docs/images/2-1_mesh.png"> | 0.8 | 3.518 | 0.396 |
| Gold King Mine Ghost Town - Lower Truck Loop - Jerome, Arizona | <img src="docs/images/2-2_3dgs.png"> | <img src="docs/images/2-2_mesh.png"> | 4 | 6.44 | 0.341 |
| Main square in Trogir, Croatia | <img src="docs/images/2-3_3dgs.png"> | <img src="docs/images/2-3_mesh.png"> | 5.9 | 8.414 | 0.105 |
| Council Chamber (Sala del Consiglio) of Trieste, Italy | <img src="docs/images/2-4_3dgs.png"> | <img src="docs/images/2-4_mesh.png"> | 5.1 | 7.064 | 0.663 |

These measurements are specific to this machine and can vary with GPU
selection, input scene, and system load. Peak RSS is process resident memory.
Peak VRAM is the maximum allocation reported by PyTorch.

### Detailed profile for the Tucson crop

The following baseline uses `scene_crop.ply` with
[`pipeline_config.tile_simplification_25.sample.yaml`](pipeline_config.tile_simplification_25.sample.yaml)
and the sample's Y-up scene setting. The input contained 13,914,281 Gaussians
and was 779 MB. Profiling completed in 212.8 seconds across 47 tiles after the
`gsplat` CUDA extension was already available in the build cache.

| Stage | Time (s) |
| --- | ---: |
| Input loading | 0.95 |
| Tile selection | 3.90 |
| Tile processing, including the following subtotals | 128.44 |
| CUDA rasterization execution | 3.37 |
| Device-to-host transfer and wait | 2.77 |
| TSDF integration | 9.05 |
| Mesh extraction | 31.74 |
| Tile clipping | 30.74 |
| Tile simplification | 28.63 |
| Tile stitching | 29.39 |
| Topology aggregation | 7.09 |
| Output | 1.74 |

The subtotals overlap the tile-processing total. CUDA rasterization time comes
from CUDA events. The first rasterization's host-call and event times are
reported separately because that call can include extension compilation.
Device-to-host time includes waiting for each rendered depth image to become
available. The measured CUDA event synchronization calls took 0.0015 seconds
in total.

| Measurement | Result |
| --- | ---: |
| Process peak RSS | 6.70 GiB |
| Highest sampled stage RSS / PSS | 5.59 / 5.49 GiB |
| PyTorch peak allocated VRAM | 0.341 GiB |
| NVML process VRAM peak, sampled every 0.5 s | 0.535 GiB |
| Tile checkpoints | 0.945 GiB |
| Final mesh | 535,331 vertices / 927,890 faces |
| Final boundary / non-manifold edges | 178,006 / 20,753 |

Measured on an AMD Ryzen 5 7600, 64 GiB RAM, and NVIDIA GeForce RTX 3060
12 GiB with driver 620.73.04, CUDA Toolkit 12.8, PyTorch 2.8.0, and Open3D
0.19.0. The final vertices and faces matched the unprofiled reconstruction
exactly. Per-stage RSS and PSS are sampled values, so short peaks can be missed.

Recreate this measurement with `--profile`. The JSON report includes the
`profile.stage_metrics` timings, sampled memory, process disk I/O, process VRAM,
checkpoint size, and CUDA event synchronization time.

```bash
uv run gs-tiled-depth reconstruct /path/to/scene_crop.ply \
  --config pipeline_config.tile_simplification_25.sample.yaml \
  --device cuda:1 \
  --output /path/to/scene.usdc \
  --work-dir /path/to/scene-work \
  --report /path/to/scene-report.json \
  --profile
```

## Requirements

- Linux x86_64, an NVIDIA GPU, and a compatible NVIDIA driver.
- **32 GB of system RAM is recommended** for scenes and configurations like
  those in the examples. Across the four tested scenes and two sample
  configurations, peak process memory (RSS) ranged from **3.52 to 20.81 GiB**.
  Actual memory use depends on the input scene and parameter settings. Larger
  scenes or settings that retain more mesh detail may require more RAM.
- The examples were run on an NVIDIA GeForce RTX 3060 with **12 GiB VRAM**.
  PyTorch-reported peak VRAM ranged from **0.105 to 0.663 GiB** in these runs.
  GPU memory use can vary with the scene, configuration, and other GPU
  workloads.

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
  --output /work/scene.usdc \
  --work-dir /work/scene-work \
  --report /work/scene-report.json
```

The container uses the bundled configuration by default, which assumes Y-up.
To use a different up axis or other settings, edit a copy of the sample in the
mounted directory and pass `--config /work/config.yaml` to `reconstruct`.

## Reconstruct a mesh

Copy the [sample configuration](pipeline_config.sample.yaml) with
`cp pipeline_config.sample.yaml config.yaml`. In `config.yaml`, set
`scene.up_axis` to `Y` or `Z` to match the input PLY, then run the command below.
The exported mesh uses the source coordinate frame.

```bash
uv run gs-tiled-depth reconstruct /path/to/scene.ply \
  --config config.yaml \
  --output /path/to/scene.usdc \
  --device cuda:0 \
  --work-dir /path/to/scene-work \
  --report /path/to/scene-report.json
```

Omit `--config` to use the bundled sample, which defaults to Y-up.

- Under `pipelines.reconstruction.tiling`, use `mode: 2d` for horizontal tiles
  (the default) or `mode: 3d` to divide along the up axis as well. Set
  `vertical_tile_size` in 3D mode. Tile sizes and overlaps use source coordinate
  units.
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
during stitching and postprocessing. The bundled configuration leaves this
stage disabled. The [25% sample configuration](pipeline_config.tile_simplification_25.sample.yaml)
enables it with `target_face_ratio: 0.25` and `preserve_border: true` under
`pipelines.reconstruction.tile_simplification`.

```bash
cp pipeline_config.tile_simplification_25.sample.yaml config-25.yaml
uv run gs-tiled-depth reconstruct /path/to/scene.ply \
  --config config-25.yaml \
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

USD inputs use their `metersPerUnit` stage metadata. Pass
`--meters-per-unit` to apply an explicit scale to both inputs, or to scale
formats without USD metadata. When no explicit scale is given, non-USD inputs
are treated as meters. Camera positions and `--voxel-size` use the `before`
mesh's input units and are converted using that mesh's scale.

```bash
uv run python tools/compare_mesh_quality.py before.usdc after.usdc \
  camera-metrics.json quality-results --voxel-size 0.04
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
uv run gs-tiled-depth clean mesh.usdc --output clean.ply
uv run gs-tiled-depth fill-holes mesh.usdc --output filled.usdc
uv run gs-tiled-depth smooth mesh.usdc --output smooth.usdc
uv run gs-tiled-depth simplify mesh.usdc --output light.glb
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
