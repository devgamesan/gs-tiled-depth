# gs-tiled-depth

Standalone command-line tool for reconstructing triangle meshes from 3D Gaussian Splatting PLY scenes with tiled virtual depth. Run the setup and command examples from this repository's root directory.

The reconstruction is designed for large scenes. It divides a scene into overlapping horizontal tiles, renders virtual depth for each tile, integrates the depth observations into one shared sparse TSDF, and extracts a single mesh from the fused volume. This lets neighboring tiles contribute to the same surface, with the configured voxel size controlling mesh detail.

## Key strengths

- **Start from a single 3DGS PLY.** A compatible trained Gaussian PLY is the
  only scene file required. The tool generates its own virtual views, so you
  can reconstruct a mesh without the original images, camera poses, or
  calibration data.
- **Tiled rendering for large scenes.** Overlapping horizontal tiles let the
  renderer process one region at a time, reducing the amount of scene data
  needed on the GPU for each rendering pass.
- **One fused mesh without stitching.** Depth observations from all tiles feed
  one world-aligned sparse TSDF volume. Neighboring tiles contribute to the
  same voxels where they overlap, and the mesh is extracted from that shared
  volume.
- **Mesh controls for collider workflows.** Voxel size controls reconstruction
  detail. Optional stages include multi-view filtering, depth smoothing,
  floater removal, Gaussian thinning, mesh cleaning, limited hole filling, and
  boundary-preserving smoothing. Quadric-error simplification accepts a target
  face count or ratio.
- **USD export with explicit scene units.** USD export preserves the input
  vertex coordinates and records the configured up axis and meters per unit.
  Use matching settings in the destination stage to keep the mesh at its
  original scale and orientation.
- **Measurable results.** The `--report` JSON records vertex and face counts,
  boundary and non-manifold edge counts, watertight status, peak PyTorch GPU
  memory allocation, and peak process resident memory.
- **Resumable depth rendering.** Rerun with the same input, configuration, and
  work directory to reuse completed tile depth frames after SHA-256
  verification. A file lock prevents concurrent access to the same run's
  checkpoints.
- **MIT-licensed project.** See [third-party licenses](THIRD-PARTY-LICENSES.md)
  for dependency terms and redistribution notices.

## Requirements and setup

- Linux x86_64, Python 3.12, `uv`, and an NVIDIA GPU with a CUDA-compatible PyTorch installation.
- The Python project is MIT licensed. Third-party licenses are installed with the package and must be preserved when redistributing dependencies.
- `gsplat` compiles its CUDA kernels on the first run. Match `TORCH_CUDA_ARCH_LIST` to the installed CUDA Toolkit and GPU. For example, CUDA Toolkit 12.5 can target an RTX 3060 with `8.6`, while this environment's RTX 5060 Ti was tested with `9.0+PTX` because nvcc 12.5 does not recognize `compute_120`.

```bash
uv sync --locked
uv run gs-tiled-depth --help
```

For a Blackwell GPU on a CUDA Toolkit 12.5 environment, set the architecture before the first CLI run:

```bash
export TORCH_CUDA_ARCH_LIST='9.0+PTX'
```

## Reconstruct

`pipeline_config.sample.ja.yaml` is the Japanese sample configuration. The English
version is `pipeline_config.sample.en.yaml`. Both explain every stage and
setting, including accepted ranges, units, and the effect of changing a value.
`scene.up_axis` is required and must match the input scene.
Without `--config`, the CLI uses the Japanese sample. Pass
`--config pipeline_config.sample.en.yaml` to use the English-commented version.

Both sample configurations use the same pipeline settings. Cleaning is enabled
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

Run a profile by passing its configuration file:

```bash
uv run gs-tiled-depth reconstruct /path/to/scene.ply \
  --config pipeline_config.sample.ja.yaml \
  --output /path/to/scene_recommended.usdc \
  --device cuda:0 \
  --work-dir /path/to/scene-work \
  --report /path/to/scene-recommended-report.json
```

Use `pipeline_config.sample.en.yaml` for the English-commented version.

## Pipeline flow

```mermaid
flowchart TD
    A[3DGS PLY] --> B[Read Gaussian data and preserve source coordinates]
    B --> C["Floater removal [optional]"]
    C --> D["Gaussian thinning [optional]"]
    D --> E[Select overlapping horizontal tiles]
    E --> F[Render virtual depth and alpha per view]
    F --> G["Voxel-scale depth filter [optional]"]
    G --> H[Integrate all tile depths into one shared sparse TSDF]
    H --> I[Extract one complete mesh with Marching Cubes]
    I --> J["Mesh cleaning [optional]"]
    J --> K["Hole filling [optional]"]
    K --> L["Mesh smoothing [optional]"]
    L --> M["Mesh simplification [optional]"]
    M --> N[Set light-gray appearance and export]
```

The pipeline runs optional stages only when their YAML `enabled` value is `true`. Each postprocessing stage can also be run by itself on an existing mesh.

| Process | What it does |
| --- | --- |
| Read Gaussian PLY | Reads Gaussian positions, rotations, scales, and opacity while retaining the input coordinate frame. |
| Floater removal `[optional]` | Removes low-opacity Gaussians with too few nearby neighbors before rendering. |
| Gaussian thinning `[optional]` | Keeps the highest-ranked Gaussians in each spatial cell to reduce rendering work. Ranking can use opacity or opacity multiplied by scale volume. |
| Tile selection | Divides the scene into horizontal regions with overlap so adjacent regions observe common geometry. |
| Virtual depth rendering | Places virtual cameras around each tile and renders expected depth and alpha from the Gaussians. |
| Voxel filter `[optional]` | Smooths depth samples at a scale derived from the configured voxel size before TSDF integration. |
| TSDF integration | Fuses all tile depth samples into one world-aligned sparse TSDF volume, so neighboring tiles update common boundary voxels. |
| Mesh extraction | Extracts one complete triangle surface from the shared TSDF with Marching Cubes. |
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
  --config pipeline_config.sample.ja.yaml \
  --output /path/to/scene.usdc \
  --device cuda:0 \
  --work-dir /path/to/checkpoints \
  --report /path/to/scene-report.json
```

The output extension selects the mesh format. Supported formats are binary USD (`.usdc`), USD (`.usd`), text USD (`.usda`), PLY, GLB, OBJ, and STL. If the output argument has no extension, `.usdc` is appended. Existing outputs require `--overwrite`.

USD records a default prim, mesh bounds, subdivision scheme, double-sided rendering, up axis, and meters per unit. Vertex coordinates remain in the input scene's coordinate frame. When adding the asset to an existing USD stage, configure that stage with the same up axis and meters per unit to place it without an automatic scale or axis conversion. Non-USD formats store vertex coordinates but do not carry a standardized stage unit convention.

The CLI reports stages, completed tile counts, checkpoints, and elapsed time to stdout. It emits a heartbeat during long operations. `--report` saves tile counts, timing, GPU memory peak, output bounds, TSDF volume count, boundary-edge count, non-manifold-edge count, and watertight status as JSON. All tile depths feed one TSDF volume, so there is no separate tile-mesh stitching stage. A result can retain open boundaries; the hole-filling stage only fills loops within its configured edge-count and diameter limits.

## Run one mesh postprocessing stage

```bash
uv run gs-tiled-depth clean mesh.usdc --config pipeline_config.sample.ja.yaml --output clean.ply
uv run gs-tiled-depth fill-holes mesh.usdc --config pipeline_config.sample.ja.yaml --output filled.usdc
uv run gs-tiled-depth smooth mesh.usdc --config pipeline_config.sample.ja.yaml --output smooth.usdc
uv run gs-tiled-depth simplify mesh.usdc --config pipeline_config.sample.ja.yaml --output light.glb
```

The standalone command runs its named stage once, even if that stage's `enabled` option is false. `enabled` controls inclusion in the `reconstruct` pipeline.

## Development

Run the test suite, the linter, and the formatter (ruff) from a synced environment:

```sh
uv run pytest
uv run ruff check src tests
uv run ruff format --check src tests
```

`ruff` configuration lives in `pyproject.toml` (`[tool.ruff]`). Auto-fixable lint findings can be applied with `uv run ruff check --fix src tests`, and formatting with `uv run ruff format src tests`.
