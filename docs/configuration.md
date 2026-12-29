# Configuration and reporting

Use the [README](../README.md#reconstruct-a-mesh) to run your first reconstruction.

## Adjust reconstruction and postprocessing

Both indoor and outdoor samples use 2D tiling by default.
Set `tiling.mode: 3d` and `vertical_tile_size` to also divide along the up axis.
Tile sizes and overlaps use source coordinate units.

- `floater_removal.enabled` is `true` in both samples to filter isolated
  Gaussians before tiling. The filter can remove isolated low-opacity
  Gaussians and large Gaussians with too few nearby smaller Gaussians, and the
  two checks can be enabled independently (`low_opacity_enabled` and
  `isolated_scale_enabled`). Set `floater_removal.enabled: false` (or disable
  either sub-check) if sparse structures such as distant details or thin
  vegetation are removed unintentionally. Changing floater removal settings
  invalidates tile checkpoints.
- Use `tsdf.voxel_size` to control the reconstruction detail. Smaller voxels
  preserve finer details and can increase time and memory use. Under
  `pipelines.mesh_postprocess`, you can clean the mesh, fill small holes,
  smooth the surface, and simplify the result. The sample enables all four
  stages and aims to keep about 10% of the faces present before simplification.
  Set `simplification.target_face_count` to use a triangle count instead.
  Final simplification keeps open boundary vertices fixed by default and
  rejects candidates that add non-manifold edges or move border vertices,
  retrying once with a milder target before keeping the mesh unchanged.
- Cleaning removes duplicate and zero-area triangles before filtering components.
  A positive `cleaning.min_triangle_area` also removes triangles below that area.
  Faces that share an edge belong to the same component, even if three or more
  faces share it. A shared vertex alone does not connect faces.
  Set `cleaning.min_component_area` to zero to keep small components. Both
  thresholds use squared input units. If cleaning removes every face, the run
  stops before export.
- Set `smoothing.preserve_boundary: true` to pin open boundaries. Smoothing
  preserves sharp creases and limits vertex movement to avoid flipped or
  collapsed faces. It stops early if a full pair of passes leaves the mesh
  unchanged.

`pipelines.reconstruction.virtual_depth.camera_layout` selects `nbv` (the
default) or `orbit`. `nbv` renders an initial Fibonacci orbit pass
(`nbv.orbit_views`, default `24`) at `vertical_fov_degrees`, tracks probe depth
coverage inside the tile, and iteratively adds enclosed free-space interior
views at `nbv.interior_fov_degrees` (default `90°`) with selective axial
directions until coverage reaches `nbv.target_coverage` (default `0.88`),
combined gain drops below `nbv.min_gain` (default `0.008`) for `nbv.patience`
consecutive positions (default `3`), or `nbv.max_positions` (default `12`) is
reached. Set `camera_layout: orbit` to use only the fixed external Fibonacci
views controlled by `virtual_depth.views`. Changing `camera_layout` or `nbv`
parameters invalidates tile checkpoints automatically.

`pipelines.reconstruction.virtual_depth.method` selects `median` (the default
with `nbv`) or `expected` (the default when `camera_layout` is `orbit`). Median
depth selects the first front-to-back Gaussian contribution that reaches 50% of
the pixel's final opacity, excluding background transmittance. Median uses
separate checkpoints from Expected Depth. Set
`pipelines.reconstruction.virtual_depth.save_maps: true` to save per-tile
depth, opacity, and validity arrays as compressed NPZ files beside the output.
For scalable TSDF, see [tile replay](../tools/README.md#replay-a-scalable-tsdf-tile) for camera metadata and offline fusion.

## Simplify tiles before stitching

The standard samples leave this stage disabled. To target 25% of the faces,
set `enabled: true`, `target_face_ratio: 0.25`, and `preserve_border: true` under
`pipelines.reconstruction.tile_simplification`. The ratio applies to the
face count of each clipped tile before stitching. Border preservation can leave
more faces. Final simplification uses a separate target under
`pipelines.mesh_postprocess.simplification` and also preserves open boundaries
by default; set `simplification.preserve_border: false` to let the borders
collapse.

With border preservation, a triangle with at least two fixed vertices
cannot be removed by an edge collapse. If these triangles already exceed the
requested count, simplification starts with a more conservative target
(at least 54% of the input faces) and smaller error increments.

Both stages try to undo collapses that create duplicate
faces or increase the number of non-manifold edges. If a candidate remains
unsafe or is empty, the pipeline tries a milder target and keeps the input
if both attempts fail. For final simplification, the report's
`postprocess_stage_metrics.simplification` records the requested and applied
targets and the reason each rejected candidate was dropped.

### Final simplification

`pipelines.mesh_postprocess.simplification.partitioned` defaults to `true`
to reduce peak memory by processing spatial regions in sequence (set it to
`false` to process the whole mesh in one pass). This option only applies to
meshes with at least 5 million triangles and `preserve_border: true`; faces
are split into flat spatial partitions targeting at most 20 million triangles
each (up to 16 partitions, or 32 above 320 million triangles). Smaller meshes
and meshes with unprotected borders use the whole mesh.

Splits follow the longest sampled axis of each bucket and assign whole
triangles by their centers. The conservative target rule above considers
the full mesh before splitting, so a region with fewer protected faces
does not lose detail simply because the global target is unreachable.

Partitions share fixed vertices along the cuts. If the rejoined mesh
fails the topology or boundary checks, simplification retries the whole mesh
and may need more memory. This option does not change per-tile simplification.
A successful boundary check does not bound the surface error inside each
region. For collision geometry, compare steps, narrow features, and ground
clearance with the original mesh before using the partitioned result.

### Hole filling checks

Hole filling accepts or rejects each boundary loop as a whole. It checks
for self-intersecting boundaries, duplicate faces, non-manifold edges,
and uses the boundary face normals to reject patches that fold back over
the surrounding surface.

During reconstruction and in `fill-holes --source`, each fill-triangle
centroid is checked for a Gaussian within `2 x tsdf.voxel_size` and closer
than the nearest boundary segment. If this check fails, a small loop can
still qualify when the patch follows the surrounding surface. The
edge-length-weighted mean normal dot product must be at least 0.8 and the
dot product must be nonnegative at every boundary edge.

`geometric_fill_max_diameter` limits this fallback in input-coordinate units,
using the diagonal of the loop's bounding box. The standard edge-count
and diameter caps still apply. Both samples set the fallback to 0.04
(4 cm for meter-based scenes). Set it to 0 or omit it to disable the
fallback. Running `fill-holes` without `--source` skips the Gaussian check.

The report's `postprocess_stage_metrics.hole_filling` records the loop
locations and outcomes. When the fallback is enabled,
`accepted_by_geometry` reports its loop count, triangle count, and area,
and each patch accepted this way has `method: geometry`.

If an older YAML reports an unknown setting, start from a current sample and
copy over the settings you use.

## TSDF backends

The tool fuses depth samples that meet the opacity threshold into a truncated
signed distance field (TSDF) and extracts a surface mesh. With per-tile
backends, neighboring tiles share input near their edges because their
reconstruction regions overlap. Gaussian centers are assigned to every tile
their opacity-aware, rotated 3D support intersects, including tiles with no
Gaussian centers of their own.
Tile selection excludes Gaussians with activated opacity below 1/255. For
opacity `a` at or above that threshold, the support box extends by
`min(3.33, sqrt(2 * ln(255 * a)))` standard deviations along each world
axis, using the rotated covariance. The overlap expands each tile before
the intersection test. Lower bounds are inclusive and upper bounds exclusive.
This threshold is independent of the rendered depth setting `min_alpha`.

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

`open3d_scalable` remains the default and reference backend. `open3d_tensor`
is an optional CUDA path; benchmark it with the target scenes and hardware
before use because performance and memory use are workload dependent.
`shared_grid` is an experimental diagnostic for inspecting tile seams and may
use substantially more host RAM, so ensure sufficient memory before running
it.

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

`open3d_tensor` integrates only blocks touched by each view's truncation band
(unlike `open3d_scalable`, which also carves nearby previously allocated
blocks in front of later views), so cluttered multi-view scenes can retain more
uncarved extra surfaces and open boundary edges. In addition, CUDA Marching
Cubes mesh extraction (`ExtractTriangleMeshCUDA`) allocates substantial
temporary VRAM beyond the TSDF block estimate (`vram_budget_mib`). Dense tiles
at fine voxel sizes (such as `0.02`) can fail extraction on 12 GiB GPUs even
when active blocks stay below `block_count`; use `open3d_scalable`, a coarser
voxel size, or a smaller tile size in that case.

### Truncation band limits

`tsdf.truncation_voxels` sets the TSDF half-band distance in voxels
(`truncation_voxels * voxel_size` in input-coordinate units; the full band
spans `2 * truncation_voxels * voxel_size`). The reference default is `4.0`
(0.12 m half-band at 0.03 m voxels, 0.08 m at 0.02 m voxels, 0.20 m at 0.05 m voxels).

- **Minimum (`2.0` voxels, all backends):** Bands at or below `1.0` voxel can
  drop axis-aligned planes completely depending on subvoxel lattice phase, and
  bands below `sqrt(3)` (~1.73) voxels can leave phase-dependent holes on
  oblique surfaces relative to the voxel grid. Validation rejects values below
  `2.0`.
- **Maximum (`24.0` voxels, `open3d_tensor` only):** Open3D 0.19.0's CUDA
  depth-touch kernel samples four points across the integration band for
  16³-voxel blocks (step `2 * truncation_voxels / 3` voxels). Above `24.0`
  voxels, the kernel can skip the block containing the surface and extract zero
  faces. Validation rejects values above `24.0` for `open3d_tensor`.
- **Incidence-angle and trade-off notes:** Steep grazing views (above ~60°)
  thin the optical-Z crossing relative to the voxel lattice, so narrow bands
  are more vulnerable to dropouts. Narrower supported bands (for example
  `2.5–3.5`) can sharpen closely spaced local features, but increase missing
  returns and small boundary loops compared with `4.0`.
- **Empty-extraction diagnostics:** If a tile has valid depth pixels but TSDF
  extraction returns zero faces, the pipeline logs a warning and records the
  tile status as `empty-after-extraction` (distinct from `empty-depth` when no
  valid depth pixels exist and `empty-after-clip` when clipping removes all
  extracted faces).

## Plane flattening

All enabled surfaces are corrected after final simplification. The standalone
`flatten-planes` command performs the same corrections on its input mesh. When
`plane_flattening.semantic.enabled` or `plane_flattening.stairs` is `true`,
standalone `flatten-planes` requires `--source <gaussian.ply>` (and accepts
`--device`, defaulting to `cuda:0`) to run semantic veto and stair flattening;
omitting `--source` exits with an error. For USD inputs, standalone stage
commands only override `scene.up_axis` and `scene.meters_per_unit` when those
metadata fields are authored on the input stage.
Walls and ceilings are processed first, followed by floors. Each surface uses
its own detection rules. The correction groups nearby fragments, blends
toward fixed edges, limits new height changes and checks for flipped or
degenerate triangles, including after rounding to float32.

Floor and ramp correction is enabled by default. Wall and ceiling correction
are disabled by default. To enable all three surfaces, use the following settings.

```yaml
pipelines:
  mesh_postprocess:
    plane_flattening:
      floor: true
      walls: true
      ceiling: true
```

Connected coplanar interiors are
automatically retriangulated when this reduces the face count and preserves
the contours, winding and area. Collinear contour vertices can be removed
where no other surface uses them. If these checks fail, the corrected
vertices keep their existing triangles. Curved ground retains its connectivity.

Shared edges of fitted planes can move toward their intersection by up to
half a voxel. Small interior holes (at most 16 edges and a bounding box
diagonal of four voxels) are eligible for filling only when Gaussian positions
support the proposed triangles and no nearby layer is detected on either side.
Reconstruction supplies this evidence automatically. For standalone processing,
pass `flatten-planes --source <gaussian.ply>` in the mesh coordinate frame.
Without a source, geometry-only mode leaves holes open (and errors if
`semantic.enabled` or `stairs` is enabled).

Wall detection scores vertical planes and refines the fitted orientation.
Ceiling detection requires at least 80% of the near-horizontal face area to
face downward. Wall and ceiling groups need at least 50 faces and 64 voxel
areas. Nearby fragments can contribute to the same group. Open edges on
walls and ceilings stay fixed during projection.
Grouping alone does not fill gaps. Match the configured TSDF voxel size
to the input reconstruction.

### Replace floors and ramps

Floor correction rebuilds supported ground in the output mesh and can change
the vertex and triangle counts. Set `floor: false` to disable it.

Set `floor_mode` to `box` under `plane_flattening` to replace detected flat
floor regions with bounded box/slab geometry instead of planar correction.
Regions that fail reliability, flatness, footprint or clearance gates keep
their original triangles, and the rejection reasons are reported in the stage
logs and the `floor_box_replacement` section of the plane flattening metrics.

The detector favors the lowest well-supported surface in each neighborhood.
It fits planes up to 15 degrees from horizontal and can retain separate
elevations side by side. Where floors overlap vertically, the lower one takes
priority. Roofs or tabletops can still be selected if the ground below is
missing. This geometric estimate does not establish robot clearance or safe
traversability.

Nearby fragments on the same plane can contribute to a common floor estimate
when sampled vertices are within 1.5 voxels. Grouping alone leaves gaps open.

With source evidence, separate fitted floor components can also be joined
across narrow missing strips. The stage projects opposing open contours
onto a common plane. Their vertices may have different counts and spacing.
Contours must advance in the same projected direction after reversing one
side, stay within two voxels and agree within one degree and 0.06 voxel.
The stage samples across the gap along its length, checks for obstructions
and rejects the entire connection if observations are missing along the run.
Branches, sharp turns, unmatched endpoints and closed loops can prevent a join.

Inspect `gap_filling` to follow the checks. `open_edges` and `contours` count
exposed edges and runs. `nearby_contours` and `coplanar_contours` count pairs
that pass proximity and plane checks. `candidate_bridges`, `supported_contours`
and `bridged_contours` count pairs after triangulation, source verification
and final acceptance respectively. `bridge_faces` counts triangles added
before planar retriangulation.

For broad, connected ground that does not fit a single plane or a set of
well-defined planes, replacement uses a local height field. It estimates the
grade from surrounding surface samples on a grid spaced four voxels apart
and adjusts vertex heights before testing for local planes. The
correction is limited to one voxel on this terrain. Unsupported areas and
local grades above 15 degrees retain their original heights. On both planes
and terrain, corrections near transitions are reduced when they would
introduce sharp height changes along mesh edges.

The corrected terrain is split along its longer horizontal axis until a plane
fits at least 80% of the projected area or the remaining patch is too small.
Only triangles with all three heights within 0.06 voxel of the plane qualify.
Adjacent fits can be combined when they share mesh edges, differ by at most
one degree and agree within 0.06 voxel in height along the common boundary.
The combined plane is fitted again using projected area weights. Each side
must retain at least 90% of its projected area. Outliers keep their triangles.
Vertices shared with other patches stay fixed. Planar interiors can then be
retriangulated while curved transitions retain their triangles.
`terrain.local_planes` counts candidate fits after merging.
`terrain.merged_local_planes` counts successful joins before triangulation. In `remesh`, `rebuilt_area` and
`largest_area` report total and largest successfully retriangulated areas in
squared scene units across all enabled surfaces when any are rebuilt.

Inspect ramps, low obstacles, step edges and openings before collision
simulation. Narrow or ambiguous sloping regions may retain noise. If
simplification removes narrow features, increase `target_face_ratio` or
disable simplification.

Check `postprocess_stage_metrics.plane_flattening` for surface results.
The `intersections`, `gap_filling` and `remesh` sections summarize the shared
operations when fitted planes are available.

### Stairs

Stair handling follows `plane_flattening.stairs_mode`. The default `flatten`
mode runs semantic-seeded, geometry-verified stair-tread flattening and
requires `plane_flattening.semantic.enabled`. Set `stairs_mode` to `replace`
to detect straight stair flights and rebuild each flight as a clean closed
triangle patch. `replace` uses semantic evidence to veto candidates when
available and does not require it. Replacement results are reported under
`stair_mesh_replacement` in the plane flattening metrics.
Its `floor_replacement` section includes floor plane equations
(`normal · position + offset = 0`), projected areas in squared scene units
and rejected patch counts. The optional `terrain` section summarizes the
height-field regions. The `limited_vertices` count records vertices whose
correction was reduced to limit new steps. If no region is accepted the mesh
stays unchanged.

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

With `--profile`, reconstruction also writes a per-run
`<output>.profile-<id>.jsonl` timeline beside the mesh and adds a `profile`
summary to the run report. The CLI logs the timeline path at startup.
Each line is a JSON object. Stage boundary and periodic records include
the elapsed time, stage, tile when applicable, and measurements in bytes.
Buffer records describe selected arrays and capacity estimates. A final
record summarizes the measurements and reports a handled failure if one
occurred. An externally killed process may leave a partial timeline.

- RSS is measured at stage boundaries and periodically. Linux's RSS
  high-water mark can show an increase within a short stage even if the
  allocation was released before the next sample. It is a cumulative
  process value. PSS is sampled periodically. Array sizes and memory-mapped
  attribute sizes describe logical data sizes rather than resident pages.
- PyTorch allocated and reserved peaks cover allocator activity within
  each stage interval. The top-level legacy GPU peak still summarizes
  newly computed tiles. Sampled process VRAM includes CUDA memory outside
  the PyTorch allocator and is matched by GPU UUID and process ID.
- Periodic sampling targets a 0.5-second interval. Native calls that hold
  Python's interpreter lock can delay sampling. Use the observation counts
  to check coverage and the RSS high-water mark to detect missed host-memory
  peaks. PSS or VRAM queries that span stage transitions count only toward
  the run-wide summary. The `attributed_peaks` field reports
  the highest observations with a stage assignment. CUDA work may outlive
  the host stage that launched it. Missing readings are represented by
  null values or zero observations in the coverage counts.
- Checkpoint reuse is reported separately. A current sample taken while
  loading a checkpoint describes the load, while any historical tile GPU
  peak comes from the run that computed that tile.

To measure profiling overhead, run the same input and configuration with
and without `--profile` in separate fresh checkpoint directories, using
the same GPU and a prepared gsplat extension. Compare elapsed time and
process peak RSS, and confirm that the resulting meshes agree.
