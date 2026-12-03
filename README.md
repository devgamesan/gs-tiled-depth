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
- **One fused mesh.** Neighboring tiles contribute depth observations to
  the same voxels in a world-aligned sparse TSDF. Marching Cubes extracts the
  mesh directly from the shared volume.
- **Mesh controls for physics use.** Before fusion, optional filters can
  require support from multiple views, smooth depth at the voxel scale, remove
  floaters, and thin Gaussians. After extraction, optional cleaning, hole
  filling, boundary-preserving smoothing, and quadric-error simplification help
  prepare the mesh for collider use. Set the voxel size to control detail and
  a target face count to guide simplification toward a triangle budget.
- **USD export for simulation workflows.** USD keeps the mesh in the source
  scene's coordinate frame and records the configured up axis and meters per
  unit. Match these settings in the destination stage when using the mesh as
  static collider geometry in Isaac Sim.
- **Measurable results.** The `--report` JSON records vertex and face counts,
  boundary and non-manifold edge counts, watertight status, peak PyTorch GPU
  memory allocation, and peak process resident memory.
- **Resumable rendering.** SHA-256-verified tile checkpoints let interrupted
  runs reuse completed depth renders with the same input, configuration, and
  work directory. A file lock prevents concurrent access to the same run's
  checkpoint directory.
- **Permissive licensing.** The project is MIT licensed. The third-party
  license summary is bundled with the package and covers the runtime
  dependencies, including OpenUSD and NVIDIA CUDA terms.
  [Third-party software licenses](THIRD-PARTY-LICENSES.md)

## Requirements and setup

- Linux x86_64, Python 3.12, `uv`, and an NVIDIA GPU with a CUDA-compatible PyTorch installation.
- `gsplat` compiles its CUDA kernels on the first run. Match `TORCH_CUDA_ARCH_LIST` to the installed CUDA Toolkit and GPU. For example, CUDA Toolkit 12.5 can target an RTX 3060 with `8.6`, while this environment's RTX 5060 Ti was tested with `9.0+PTX` because nvcc 12.5 does not recognize `compute_120`.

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
the bundled outdoor sample that ships inside the image:

```bash
docker run --rm --gpus all -v "$PWD:/work" gs-tiled-depth \
  reconstruct /work/scene.ply \
  --output /work/scene.usdc \
  --device cuda:0 \
  --work-dir /work/scene-work \
  --report /work/scene-report.json
```

A config file from the mounted directory works too (`--config /work/pipeline_config.sample.outdoor.ja.yaml`).

Print the CLI help:

```bash
docker run --rm --gpus all --entrypoint uv gs-tiled-depth \
  run gs-tiled-depth --help
```

To restrict the run to a specific GPU, replace `--gpus all` with, for example, `--gpus '"device=0"'`.

## Reconstruct

The sample configuration is a starting point for outdoor scenes. It has
Japanese comments in `pipeline_config.sample.outdoor.ja.yaml` and English
comments in `pipeline_config.sample.outdoor.en.yaml`. Both versions explain
the settings, including accepted ranges and units. Set `scene.up_axis` to match
the input scene. The CLI uses the Japanese-commented outdoor sample by default.

Both files use the same pipeline settings. Cleaning is enabled
with `min_component_area: 0.5` to remove disconnected components below that
surface area. Hole filling then considers closed boundary loops with at most
32 edges and a diameter of at most 0.1 input-coordinate units. Smoothing is
enabled with five Taubin iterations (`lambda: 0.5`, `mu: -0.53`) while preserving
open boundaries. Simplification retains about 10% of the faces after these
stages with `target_face_ratio: 0.1`.

On the full `direct.usdc` reference, cleaning reduced 28,412,597 faces to
25,695,674; mild hole filling added 74,976 faces, and the five-iteration
smoothing profile produced a 2,577,065-face mesh after simplification. These
counts and the effect on small real objects depend on the input scene, so
inspect the resulting silhouettes and topology for each dataset.

Run reconstruction with the outdoor sample:

```bash
uv run gs-tiled-depth reconstruct /path/to/scene.ply \
  --config pipeline_config.sample.outdoor.ja.yaml \
  --output /path/to/scene_recommended.usdc \
  --device cuda:0 \
  --work-dir /path/to/scene-work \
  --report /path/to/scene-recommended-report.json
```

Use `pipeline_config.sample.outdoor.en.yaml` for the English-commented version.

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
   [SuperSplat editor](https://playcanvas.com/supersplat) and export it as a
   regular PLY.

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

Keep this credit next to any redistributed mesh or rendered output built from
the scene.

### Run the reconstruction

Set `scene.up_axis` (and `scene.meters_per_unit`) in the configuration to
match the preprocessed scene, then run:

```bash
uv run gs-tiled-depth reconstruct /path/to/gold_king_mine.ply \
  --config pipeline_config.sample.outdoor.ja.yaml \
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
    A[3DGS PLY] --> B[Read Gaussian data and preserve source coordinates]
    B --> C[Select overlapping horizontal tiles]
    C --> D["Floater removal [optional]"]
    D --> E["Gaussian thinning [optional]"]
    E --> F[Render virtual depth and alpha per view]
    F --> O["Multi-view observation filter [optional]"]
    O --> G["Voxel-scale depth filter [optional]"]
    G --> H[Integrate all tile depths into one shared sparse TSDF]
    H --> I[Extract one triangle mesh with Marching Cubes]
    I --> J["Mesh cleaning [optional]"]
    J --> K["Hole filling [optional]"]
    K --> L["Mesh smoothing [optional]"]
    L --> M["Mesh simplification [optional]"]
    M --> N[Set light-gray appearance and export]
```

Most optional stages use an `enabled` flag in YAML. The multi-view observation
filter is controlled by `min_observations`. Each mesh postprocessing stage can
also run by itself on an existing mesh.

| Process | What it does |
| --- | --- |
| Read Gaussian PLY | Reads Gaussian positions, rotations, scales, and opacity while retaining the input coordinate frame. |
| Tile selection | Divides the scene into horizontal regions with overlap so adjacent regions observe common geometry. |
| Floater removal `[optional]` | Removes low-opacity Gaussians with too few nearby neighbors before rendering. |
| Gaussian thinning `[optional]` | Keeps the highest-ranked Gaussians in each spatial cell to reduce rendering work. Ranking can use opacity or opacity multiplied by scale volume. |
| Virtual depth rendering | Places virtual cameras around each tile and renders expected depth and alpha from the Gaussians. |
| Multi-view observation filter `[optional]` | Keeps depth samples whose voxel is observed in at least `min_observations` views within the tile. This filter runs when `min_observations` is greater than 1. |
| Voxel filter `[optional]` | Smooths depth samples at a scale derived from the configured voxel size before TSDF integration. |
| TSDF integration | Fuses all tile depth samples into one world-aligned sparse TSDF volume, so neighboring tiles update common boundary voxels. |
| Mesh extraction | Extracts one triangle mesh from the shared TSDF with Marching Cubes. |
| Mesh cleaning `[optional]` | Removes duplicate and degenerate faces, unreferenced vertices, and components or triangles below configured area limits. |
| Hole filling `[optional]` | Fills small closed boundary loops that satisfy both edge-count and diameter limits. |
| Mesh smoothing `[optional]` | Reduces fine surface roughness with Taubin smoothing while optionally preserving open boundaries. |
| Mesh simplification `[optional]` | Reduces triangle count with quadric-error edge collapses. |
| Appearance and export | Applies the configured light-gray color where supported and writes the selected mesh format. |

The four mesh postprocessing stages can also run independently on an existing
mesh:

```mermaid
flowchart LR
    A[Existing triangle mesh] --> B[Run one selected command]
    B --> C[Processed mesh]
```

```bash
uv run gs-tiled-depth reconstruct /path/to/scene.ply \
  --config pipeline_config.sample.outdoor.ja.yaml \
  --output /path/to/scene.usdc \
  --device cuda:0 \
  --work-dir /path/to/checkpoints \
  --report /path/to/scene-report.json
```

## Output formats and reporting

The output extension selects the mesh format. Supported formats are binary USD (`.usdc`), USD (`.usd`), text USD (`.usda`), PLY, GLB, OBJ, and STL. If the output argument has no extension, `.usdc` is appended. Existing outputs require `--overwrite`.

USD records a default prim, mesh bounds, subdivision scheme, double-sided
rendering, up axis, and meters per unit. Mesh points are stored relative to the
mesh bounds center, and the root prim's translation places them in the input
scene's coordinate frame. Match the destination stage's up axis and meters per
unit to place the asset without axis or scale conversion.

The CLI reports stages, tile progress, checkpoints, and elapsed time to stdout.
It emits a heartbeat during long operations. The reconstruction report includes
per-tile counts and timings, source and mesh bounds, topology metrics, and peak
memory measurements. Pass `--report` to save the JSON to a file. Successful runs
print the report to stdout when this option is omitted.

## Run one mesh postprocessing stage

```bash
uv run gs-tiled-depth clean mesh.usdc --config pipeline_config.sample.outdoor.ja.yaml --output clean.ply
uv run gs-tiled-depth fill-holes mesh.usdc --config pipeline_config.sample.outdoor.ja.yaml --output filled.usdc
uv run gs-tiled-depth smooth mesh.usdc --config pipeline_config.sample.outdoor.ja.yaml --output smooth.usdc
uv run gs-tiled-depth simplify mesh.usdc --config pipeline_config.sample.outdoor.ja.yaml --output light.glb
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
