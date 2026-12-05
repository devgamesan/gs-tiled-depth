# gs-tiled-depth

Standalone command-line tool for reconstructing triangle meshes from 3D Gaussian
Splatting (3DGS) PLY scenes with tiled virtual depth.

## Key strengths

- **Single-file scene input.** A trained 3DGS PLY in the standard Graphdeco
  layout is the only required scene file. The pipeline generates its own camera
  views, so it can reconstruct compatible PLY exports from capture services,
  marketplaces, and third-party tools without source images, camera poses, or
  calibration files.
- **Tiled rendering for large scenes.** Overlapping horizontal tiles limit
  each render to the Gaussians relevant to that region. The pipeline processes
  tile depth frames one tile at a time during rendering and fusion.
- **One mesh file from tiled reconstruction.** Each overlapping tile is meshed
  independently, clipped at shared tile boundaries, and joined by welding
  matching boundary vertices. The join can leave unmatched seam edges, which
  the run report measures. Tile checkpoints are read one at a time during the
  join to limit temporary system memory.
- **Mesh controls for physics use.** After extraction, optional cleaning, hole
  filling, boundary-preserving smoothing, and quadric-error simplification help
  prepare the mesh for collider use. Set the voxel size to control detail and
  a target face count to guide simplification toward a triangle budget.
- **USD export for simulation workflows.** USD keeps the mesh in the source
  scene's coordinate frame and records the configured up axis and meters per
  unit. Match these settings in the destination stage when using the mesh as
  static collider geometry in Isaac Sim.
- **Measurable results.** The `--report` JSON records input hash, per-tile
  Gaussian and face counts, seam metrics, mesh counts, elapsed time, and peak
  CPU and PyTorch GPU memory.
- **Resumable tile processing.** Checkpoints store clipped tile meshes and a
  cache key derived from the input SHA-256 and rendering settings. Interrupted
  runs can reuse matching tiles, then repeat stitching and postprocessing. A
  file lock prevents concurrent access to the same run's checkpoint directory.
  Without `--work-dir`, checkpoints are stored beside the output mesh.
- **Permissive licensing.** The project is MIT licensed. The third-party
  license summary is bundled with the package and covers the runtime
  dependencies, including OpenUSD and NVIDIA CUDA terms.
  [Third-party software licenses](THIRD-PARTY-LICENSES.md)

## Requirements and setup

- Linux x86_64, Python 3.12, `uv`, an NVIDIA GPU, a CUDA-compatible PyTorch installation, CUDA Toolkit with `nvcc`, and a host C++ compiler.
- `gsplat` compiles its CUDA kernels on the first run. Match `TORCH_CUDA_ARCH_LIST` to the installed CUDA Toolkit and GPU. For example, CUDA Toolkit 12.5 can target an RTX 3060 with `8.6`, while this environment's RTX 5060 Ti was tested with `9.0+PTX` because nvcc 12.5 does not recognize `compute_120`.

### System RAM

For the three validated scenes and the sample settings, **32 GB of system RAM
is the bare minimum, and 64 GB is recommended**. Five recent low-RAM runs
peaked between 9.91 and 22.29 GiB RSS. The previous highest peak came from a
2D run before the memory reductions and measured 29.18 GiB. That case was not
completed with the current implementation, so the RAM recommendation remains
based on the higher measurement. A 32 GB machine leaves little room for the OS
at that peak. Run only one reconstruction at a time and close other
memory-heavy applications.
The 32 GB minimum is an estimate from the measured peak, not a run validated on
a 32 GB machine. The measurements used 16 views at 768 × 768 resolution, a
10-unit horizontal tile size, 1-unit horizontal overlap, and (in 3D mode) a
5-unit vertical tile size with 1-unit overlap. Running two reconstructions
concurrently exhausted system memory on the 64 GB validation host. Larger
scenes or different reconstruction settings may need more RAM.

Run the setup and command examples from the repository root.

```bash
uv sync --locked
uv run gs-tiled-depth --help
```

For a Blackwell GPU on a CUDA Toolkit 12.5 environment, set the architecture before the first CLI run:

```bash
export TORCH_CUDA_ARCH_LIST='9.0+PTX'
```

### Docker

A Dockerfile builds an image that removes the per-GPU setup above: it ships CUDA 12.8, pins Python 3.12 and `uv`, sets `TORCH_CUDA_ARCH_LIST="8.6;8.9;12.0+PTX"` for RTX 30xx, 40xx, and 50xx GPUs, and precompiles the `gsplat` CUDA kernels at build time so the first container run does not JIT-compile. The container runs as root, so files it writes under the mounted directory are owned by root on the host, and the mount must be writable by root.

Prerequisites: an NVIDIA driver and [nvidia-container-toolkit](https://docs.nvidia.com/data-center/cloud-native/container-toolkit/latest/install-guide.html) with `--gpus all` support.

Build the image from the repository root:

```bash
docker build -t gs-tiled-depth .
```

Run a command inside a directory mounted at `/work`. Omitting `--config` uses
the bundled sample configuration that ships inside the image:

```bash
docker run --rm --gpus all -v "$PWD:/work" gs-tiled-depth \
  reconstruct /work/scene.ply \
  --output /work/scene.usdc \
  --device cuda:0 \
  --work-dir /work/scene-work \
  --report /work/scene-report.json
```

A config file from the mounted directory works too (`--config /work/pipeline_config.sample.en.yaml`).

Print the CLI help:

```bash
docker run --rm --gpus all --entrypoint uv gs-tiled-depth \
  run gs-tiled-depth --help
```

To restrict the run to a specific GPU, replace `--gpus all` with, for example, `--gpus '"device=0"'`.

## Reconstruct

The English-commented `pipeline_config.sample.en.yaml` is a starting point for
indoor and outdoor scenes. It explains settings, accepted ranges, and units.
Set `scene.up_axis` to `Y` or `Z` to match the input PLY. Reconstruction uses a
Z-up internal frame and converts the result back to the input coordinate frame.
The CLI uses this sample by default.

Tile count is derived from the PLY bounds, tile size, and optional grid anchor.
Set `pipelines.reconstruction.tiling.mode` to `2d` or `3d`. The default is
`2d`, which preserves horizontal tiling. In `3d`, `vertical_tile_size` is
required and must be finite and greater than zero. `vertical_overlap` must be
finite and non-negative, and `vertical_grid_origin` must be finite. The sample
uses a 5-unit vertical tile size, 1-unit overlap, and grid origin 0; the same
values were used for the sample-scene runs. These values use input-coordinate
units and apply along `scene.up_axis`. The vertical grid planes are located at
`vertical_grid_origin + k * vertical_tile_size`. For example:

```yaml
tiling:
  mode: 3d
  vertical_tile_size: 5.0
  vertical_overlap: 1.0
  vertical_grid_origin: 0.0
```

Tile size, overlap, number of views, image resolution, voxel size, camera
clipping, and seam-welding tolerances are configurable. The default view layout
is Fibonacci, matching the reference reconstruction.

The sample uses the following pipeline settings. Cleaning is enabled
with `min_component_area: 0.5` to remove disconnected components below that
surface area. Hole filling then considers closed boundary loops with at most
32 edges and a diameter of at most 0.1 input-coordinate units. Smoothing is
enabled with five Taubin iterations (`lambda: 0.5`, `mu: -0.53`) while preserving
open boundaries. Simplification retains about 10% of the faces after these
stages with `target_face_ratio: 0.1`.

`floater_removal` is disabled in the sample by its master `enabled` switch.
The `low_opacity_enabled` and `isolated_scale_enabled` checks can then be
turned on or off independently. The low-opacity check runs once across the
complete input scene before tile selection. A Gaussian is removed when its
sigmoid opacity is at or below
`opacity_max` and fewer than `min_neighbors` other Gaussians lie within
`neighbor_radius_voxels × tsdf.voxel_size`. It also checks Gaussians whose
largest activated scale reaches
`isolated_scale_threshold_voxels × tsdf.voxel_size`, regardless of opacity,
and removes them if they have fewer than `isolated_scale_min_neighbors`
normal-sized neighbors within
`isolated_scale_neighbor_radius_voxels × tsdf.voxel_size`. Large Gaussians do
not count as support for each other in this second check. Its separate wider
radius and support count preserve large splats near ordinary-scale scene
geometry, while the ordinary low-opacity floater threshold stays independent.
The report records input, removed, and retained Gaussian counts, candidate
counts for both checks, and the retained scene bounds. These settings are part
of the checkpoint identity.

The configured input filters `gaussian_thinning` and `voxel_filter` remain
disabled for this reconstruction route. The `support_sigma`,
`elevation_degrees`, and `min_observations` values are also retained for
compatibility and are not used by the current route. Cleaning, hole filling,
smoothing, and simplification are optional during reconstruction and can affect
small objects and thin features. Inspect the resulting silhouettes and topology
for each dataset before downstream use.

Run reconstruction with the sample configuration:

```bash
uv run gs-tiled-depth reconstruct /path/to/scene.ply \
  --config pipeline_config.sample.en.yaml \
  --output /path/to/scene_recommended.usdc \
  --device cuda:0 \
  --work-dir /path/to/scene-work \
  --report /path/to/scene-recommended-report.json
```

## Example: mesh from a published SuperSplat scene

The following example builds a mesh from a publicly published Gaussian splat
scene.

![Overview of the published SuperSplat scene](docs/images/3dgs_scene_1.png)
![Close-up view of the published scene](docs/images/3dgs_scene_2.png)

### Source data

- Title: Gold King Mine Ghost Town - Lower Truck Loop - Jerome, Arizona
- Author: Paolo Tosolini ([@tosolini](https://playcanvas.com/user/tosolini))
- Source scene: <https://superspl.at/scene/bb5062d1> (hosted on
  [SuperSplat](https://superspl.at))
- License: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
- Capture: XGRIDS PortalCam, processed with LCC Studio (as listed on the scene
  page)

### Download the 3DGS PLY

1. Open the scene page and sign in to a PlayCanvas account. Downloading
   requires login.
2. Open the download dialog, accept the CC BY 4.0 terms, and save the archive.
3. Extract the archive. This tool reads the standard (Graphdeco layout)
   Gaussian PLY with `x`, `y`, `z`, `opacity`, `scale_0` through `scale_2`, and
   `rot_0` through `rot_3` properties. If the download provides SuperSplat's
   compressed PLY instead, import it into the
   [SuperSplat editor](https://playcanvas.com/supersplat) and export PLY with
   `Compress PLY` disabled and `Classic 3DGS Layout` enabled.

### Preprocess the 3DGS PLY

The published scene also contains sky and other floating Gaussians that do
not belong to the ground. The example mesh in this section was reconstructed
from a cleaned version of the PLY: sky and stray Gaussians were deleted in
the [SuperSplat editor](https://playcanvas.com/supersplat), and the scene was
cropped down to the ground surface before running the pipeline. Removing
these Gaussians beforehand keeps the reconstruction focused on the ground and
avoids rebuilding the sky as a surface.

### Attribution

CC BY 4.0 requires crediting the author when redistributing the scene or a
mesh derived from it. The download dialog on the scene page can copy this
attribution text:

> "Gold King Mine Ghost Town - Lower Truck Loop - Jerome, Arizona" by Paolo
> Tosolini (https://playcanvas.com/user/tosolini)
> Source: https://superspl.at/scene/bb5062d1
> Licensed under CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/)
> Changes: removed sky and stray Gaussians, cropped the scene to the ground,
> and reconstructed a mesh.

Keep this credit next to any redistributed mesh or rendered output built from
the scene.

### Run the reconstruction

Copy the general sample configuration, then set `scene.up_axis` and the grid
anchor values for this example:

```bash
cp pipeline_config.sample.en.yaml /path/to/gold_king_mine.yaml
```

```yaml
scene:
  up_axis: Y

pipelines:
  reconstruction:
    tiling:
      grid_anchor_center: [1.0, -1.0, -6.0]
      grid_anchor_size: [10.0, 6.0, 10.0]
```

Keep the remaining sample settings, and adjust `scene.meters_per_unit` if the
source coordinate units require it. Then run:

```bash
uv run gs-tiled-depth reconstruct /path/to/gold_king_mine.ply \
  --config /path/to/gold_king_mine.yaml \
  --output /path/to/gold_king_mine.usdc \
  --device cuda:0 \
  --work-dir /path/to/gold-king-mine-work \
  --report /path/to/gold-king-mine-report.json
```

### Result

The reconstructed mesh, viewed in Blender:

![Overview of the reconstructed mesh](docs/images/mesh_scene_1.png)
![Close-up view of the reconstructed mesh](docs/images/mesh_scene_2.png)

## Pipeline flow

```mermaid
flowchart TD
    A[3DGS PLY] --> B[Normalize into internal Z-up frame]
    B --> C{Tiling mode}
    C -->|2d| D[Select overlapping horizontal tiles]
    C -->|3d| E[Select overlapping XYZ tiles]
    D --> F[Per tile: render Fibonacci depth and alpha views]
    E --> F
    F --> G[Integrate accepted depths into the tile TSDF]
    G --> H[Extract mesh and clip at shared tile boundaries]
    H --> I[Load tile meshes and weld matching boundary vertices]
    I --> J[Restore input coordinate frame]
    J --> K["Mesh cleaning [optional]"]
    K --> L["Hole filling [optional]"]
    L --> M["Mesh smoothing [optional]"]
    M --> N["Mesh simplification [optional]"]
    N --> O[Set light-gray appearance and export]
```

On resume, matching clipped tile meshes are loaded from the checkpoint and the
pipeline continues with stitching. Mesh postprocessing stages can also run by
themselves on an existing mesh.

| Process | What it does |
| --- | --- |
| Read Gaussian PLY | Reads Gaussian positions, rotations, scales, and opacity, then maps Y-up or Z-up input into the internal Z-up frame. |
| Tile selection | Divides the scene into overlapping horizontal regions in 2D mode or XYZ regions in 3D mode. |
| Virtual depth rendering | Places Fibonacci-distributed cameras around each tile and renders expected depth and alpha from the Gaussians. |
| TSDF integration | Integrates depths whose alpha meets `min_alpha` into the tile's sparse TSDF volume. |
| Mesh extraction and clipping | Extracts each tile mesh and clips it at shared tile boundaries. Outer scene boundaries are not capped. |
| Seam welding | Joins matching boundary vertices between adjacent clipped tiles. Unmatched seam edges can remain and are reported. |
| Coordinate restoration | Converts the stitched mesh from the internal Z-up frame to the source coordinate frame before postprocessing. |
| Mesh cleaning `[optional]` | Removes duplicate and degenerate faces, unreferenced vertices, and components or triangles below configured area limits. |
| Hole filling `[optional]` | Fills small closed boundary loops that satisfy both edge-count and diameter limits. |
| Mesh smoothing `[optional]` | Reduces fine surface roughness with Taubin smoothing while optionally preserving open boundaries. |
| Mesh simplification `[optional]` | Reduces triangle count with quadric-error edge collapses. |
| Appearance and export | Applies the configured light-gray color where supported and writes the selected mesh format. |

The standalone postprocessing commands and their options are shown below.

## Output formats and reporting

The output extension selects the mesh format. Supported formats are binary USD (`.usdc`), USD (`.usd`), text USD (`.usda`), PLY, GLB, OBJ, and STL. If the output argument has no extension, `.usdc` is appended. Existing mesh outputs require `--overwrite`. An existing report file is overwritten when `--report` is used.

USD records a default prim, mesh bounds, subdivision scheme, double-sided
rendering, up axis, and meters per unit. Mesh points are stored relative to the
mesh bounds center, and the root prim's translation places them in the input
scene's coordinate frame. Match the destination stage's up axis and meters per
unit to place the asset without axis or scale conversion.

The CLI reports stages, tile progress, checkpoints, and elapsed time to stdout.
The reconstruction report includes the input hash, reconstruction settings,
per-tile Gaussian and face counts, seam metrics, raw and final mesh counts,
whole-mesh topology counts, and peak memory measurements. `mesh_topology`
records `boundary_edges` (edges used by one face) and `non_manifold_edges`
(edges used by three or more faces) for `stitched`, each enabled postprocessing
stage, and `final` immediately before saving. Counts describe shared vertex
indices and do not identify why a boundary exists. They include intentional
openings, and a zero seam count can coexist with a gap away from a tile plane.
These counts do not detect self-intersections. Pass `--report` to save the JSON
to a file. Successful runs print the same report to stdout when this option is
omitted.

During simplification, large meshes temporarily use memory-mapped vertex and
face arrays. Reconstruction stores these temporary arrays in the checkpoint run
directory; standalone simplification uses a scratch folder beside the output.
Leave disk space for these arrays (about 1.8 GB for a mesh with a few million
faces). The temporary arrays are removed when simplification finishes.

## Run one mesh postprocessing stage

```bash
uv run gs-tiled-depth clean mesh.usdc --config pipeline_config.sample.en.yaml --output clean.ply
uv run gs-tiled-depth fill-holes mesh.usdc --config pipeline_config.sample.en.yaml --output filled.usdc
uv run gs-tiled-depth smooth mesh.usdc --config pipeline_config.sample.en.yaml --output smooth.usdc
uv run gs-tiled-depth simplify mesh.usdc --config pipeline_config.sample.en.yaml --output light.glb
```

Each standalone command runs its named stage once. The `enabled` setting
controls whether that stage runs as part of `reconstruct`.

## Development

Run the test suite, the linter, and the formatter (ruff) from a synced environment:

```sh
uv run pytest
uv run ruff check src tests
uv run ruff format --check src tests
```

`ruff` configuration lives in `pyproject.toml` (`[tool.ruff]`). Auto-fixable lint findings can be applied with `uv run ruff check --fix src tests`, and formatting with `uv run ruff format src tests`.
