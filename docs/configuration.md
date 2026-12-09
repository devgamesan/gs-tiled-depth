# Configuration and reporting

Use the [README](../README.md#reconstruct-a-mesh) to run your first reconstruction.

## Adjust reconstruction and postprocessing

The indoor samples use 3D tiling and the outdoor samples use 2D tiling.
Set `vertical_tile_size` for 3D tiling. Tile sizes and overlaps use source
coordinate units.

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
- `plane_flattening.floor`, `plane_flattening.walls`, and
  `plane_flattening.ceiling` independently enable detection and flattening for
  major horizontal and vertical surfaces after smoothing. They default to
  `false`. The floor and ceiling settings use the lowest and highest horizontal
  planes respectively. Walls use up to eight detected planes.
  `plane_flattening.distance_threshold` is the maximum
  distance, in input-coordinate units, at which a vertex can be moved toward a
  plane. Vertices near plane intersections move less. The threshold defaults
  to `0.1`. The reconstruction report records p50, p95, p99, and maximum
  vertex displacement in input-coordinate units, along with per-plane distance
  and normal-angle measurements before and after flattening.

## Simplify tiles before stitching

The standard samples leave this stage disabled. The 25% samples set
`target_face_ratio: 0.25` and `preserve_border: true` under
`pipelines.reconstruction.tile_simplification`. The ratio applies to the
face count of each clipped tile before stitching. Border preservation can leave
more faces. Final simplification uses a separate target under
`pipelines.mesh_postprocess.simplification`.

If an older YAML reports an unknown setting, start from a current sample and
copy over the settings you use.

## TSDF backends

The tool fuses depth samples that meet the opacity threshold into a truncated
signed distance field (TSDF) and extracts a surface mesh. With per-tile
backends, neighboring tiles share input near their edges because their
reconstruction regions overlap.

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

## Output coordinate precision

USD stores the mesh origin as a double-precision transform and vertex offsets
as single-precision local coordinates. PLY, GLB, and STL store vertex
coordinates as 32-bit floats. OBJ stores decimal text coordinates.

## JSON run report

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

With `--profile`, the report also includes per-stage timings and sampled
resource usage.
