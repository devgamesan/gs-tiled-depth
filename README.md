# gs-tiled-depth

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

## Example

This mesh was reconstructed from a preprocessed version of the SuperSplat
scene **Gold King Mine Ghost Town - Lower Truck Loop - Jerome, Arizona** by
Paolo Tosolini (@tosolini). Before reconstruction, sky and stray Gaussians
were removed and the scene was cropped to the ground.
[Source scene](https://superspl.at/scene/bb5062d1) ·
[Author](https://playcanvas.com/user/tosolini) ·
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

![Overview of the published SuperSplat scene](docs/images/3dgs_scene_1.png)
![Close-up view of the published scene](docs/images/3dgs_scene_2.png)

The reconstructed mesh, shown in Blender:

![Overview of the reconstructed mesh](docs/images/mesh_scene_1.png)
![Close-up view of the reconstructed mesh](docs/images/mesh_scene_2.png)

## Requirements

- Linux x86_64, an NVIDIA GPU, and a compatible NVIDIA driver.
- At least **32 GB of system RAM**, with **64 GB or more recommended**. In the
  scenes tested by the author, peak process memory (RSS) ranged from
  **9.91 to 22.29 GiB**.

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
