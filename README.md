# gs-tiled-depth

Standalone command-line tool for reconstructing triangle meshes from 3D Gaussian Splatting PLY scenes with tiled virtual depth. Run the setup and command examples from this repository's root directory.

The reconstruction is designed for large scenes. It divides a scene into overlapping horizontal tiles, renders virtual depth for each tile, integrates the depth observations into one shared sparse TSDF, and extracts a single mesh from the fused volume. This lets neighboring tiles contribute to the same surface, with the configured voxel size controlling mesh detail.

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
  --config pipeline_config.sample.ja.yaml \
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
