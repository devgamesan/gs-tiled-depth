# Reconstruction pipeline

This guide follows the standard `open3d_scalable` path from a Graphdeco 3D
Gaussian Splatting (3DGS) PLY file to a triangle mesh. The pipeline processes
large scenes one tile at a time, then joins the tile meshes. The configured
postprocessing stages may be enabled or disabled; optional behavior is called
out below.

## 1. Input: load the Gaussian PLY

![A Gaussian PLY file represented by colored 3D splats](images/pipeline-input.svg)

The input is a PLY file containing 3D Gaussian splats. A splat represents a
small region of the scene as an oriented, soft 3D shape with a position, size,
rotation, and opacity. The loader reads these values so the scene can be
rendered from generated camera views. It does not need camera images as input.

## 2. Scene preparation: filter splats and normalize

![Scene preparation removes isolated splats and normalizes the scene](images/pipeline-scene-preparation.svg)

When `floater_removal.enabled` is on, the pipeline can remove isolated,
low-opacity splats and unsupported splats with unusually large scales. It then
centers and scales the retained scene for stable processing and uses an
internal Z-up coordinate frame. The source axes and scale are restored after
tile meshes are stitched.

## 3. Overlapping tile selection

![A scene divided into overlapping tile regions with separate tile cores](images/pipeline-tile-selection.svg)

The normalized scene is divided into horizontal 2D tiles or XYZ 3D tiles.
Neighboring tiles overlap so both can reconstruct geometry near their shared
edge. Each tile has a core, the central region it owns in the final assembly.
Gaussians whose opacity-aware 3D support intersects a tile's expanded region
are assigned to that tile. Assignment tests each Gaussian's axis-aligned support
bounding box against the expanded tile bounds, which is a conservative
approximation of the oriented ellipsoid.

## 4. Per-tile virtual depth rendering (GPU)

![Several virtual camera views produce depth images for one tile](images/pipeline-virtual-depth.svg)

For each selected tile, the pipeline places virtual cameras and renders the
splats on the GPU. A virtual depth image records the surface's coordinate along
the camera's forward axis (camera Z) at each pixel. An opacity image helps
identify valid samples. `virtual_depth.camera_layout` selects adaptive interior
NBV (`nbv`, the default) or a fixed external orbit (`orbit`). `virtual_depth.method`
supports four estimators; its default is `median` with `nbv` and `expected`
with `orbit`:

- `expected` uses the renderer's opacity-weighted expected depth.
- `median` selects the front-to-back depth where accumulated opacity reaches
  half of the pixel's final opacity.
- `stereo` renders a rectified color pair for each view and estimates depth
  from disparity. It rejects occluded matches, small disparities, and samples
  below the opacity threshold.
- `hybrid` starts with median depth and substitutes valid stereo depth where
  median quartile spread is wide or a depth discontinuity is detected. It can
  also fill invalid median pixels when `hybrid_fill_invalid_median` is enabled.
  Stereo pixels that fail validity or depth-consistency checks fall back to
  median depth.

`stereo` and `hybrid` require the input PLY to contain Gaussian SH color
properties (`f_dc_0`, `f_dc_1`, and `f_dc_2`). See the
[configuration guide](configuration.md) for method settings and model details.

## 5. Per-tile TSDF fusion and mesh extraction

![Depth views are fused into a voxel volume and extracted as a triangle mesh](images/pipeline-tsdf-fusion.svg)

The default `open3d_scalable` backend fuses each tile's valid depth samples
into its own Open3D CPU scalable truncated signed distance field (TSDF). A
TSDF stores an approximate signed distance to the observed surface in nearby
voxels and truncates distances outside a set band. The pipeline extracts a
triangle mesh, a surface represented by triangles with shared corner points
(vertices). This creates one mesh for each tile.

Other backends are available: `open3d_tensor` uses an Open3D CUDA volume per
tile, and `fvdb_sparse` uses NVIDIA fvdb-core for sparse CUDA fusion per tile.
The experimental `shared_grid` backend integrates all tile views into one CPU
TSDF and extracts one combined mesh. See the
[configuration guide](configuration.md#tsdf-backends) for backend requirements
and tradeoffs.

## 6. Clip tile meshes to their cores

![Overlap geometry is cut at tile-core planes before optional simplification](images/pipeline-tile-core-clipping.svg)

With per-tile backends, an extracted mesh can extend into the overlap. Clipping
cuts it at the tile core planes, leaving each tile responsible for its own
interior and avoiding duplicate surfaces in the assembled result. Optional
per-tile simplification reduces the number of triangles while keeping the
clipped borders fixed by default. `shared_grid` extracts one combined surface,
so it does not clip separate tile meshes or support per-tile simplification.

## 7. Stitch tiles and weld seam vertices

![Neighboring tile meshes are joined and matching seam vertices are welded](images/pipeline-stitching.svg)

For per-tile backends, stitching joins the clipped tile meshes into one mesh.
At a seam, vertices from neighboring tiles may represent the same location but
have slightly different coordinates. Welding merges matching seam vertices
within the configured tolerance so triangles on both sides share one boundary.
`shared_grid` extracts a single combined surface, so it skips tile stitching
and seam welding. The pipeline then restores the source axes and scale.

## 8. Postprocess the assembled mesh

![Mesh cleanup and optional repair stages improve the assembled surface](images/pipeline-postprocessing.svg)

Postprocessing works on the assembled mesh in source coordinates. In the
default ratio-simplification path, enabled stages run in this order: cleaning,
hole filling, smoothing, semantic inference (if enabled), final simplification,
plane flattening, adaptive remeshing, local shrinkwrap, and topology
validation. With tolerance simplification and `post_plane_flattening: true`,
plane flattening moves before final simplification. Local shrinkwrap runs
before topology validation when both are enabled. Each stage below can be
enabled or disabled in the configuration.

### Cleaning

![Duplicate and degenerate triangles are removed from a mesh](images/pipeline-cleaning.svg)

Cleaning removes duplicate faces, zero-area triangles, and vertices that no
triangle uses. Configured thresholds can also remove small connected
components.

### Hole filling

![A supported open boundary loop is capped with new triangles](images/pipeline-hole-filling.svg)

Hole filling finds loops of open boundary edges and triangulates accepted
loops. An open boundary edge belongs to only one triangle. Size, shape, and
surface-evidence checks can leave intentional openings untouched.

### Smoothing

![Neighboring mesh vertices move slightly to reduce surface variation](images/pipeline-smoothing.svg)

Smoothing moves neighboring vertices in small steps to reduce fine surface
variation. Boundary preservation can keep open edges fixed; Taubin smoothing
counteracts shrinkage.

### Semantic inference

![Surface regions receive semantic labels such as floor, wall, stair, or obstacle](images/pipeline-semantic-inference.svg)

When enabled, semantic inference assigns labels and confidence values to mesh
regions from rendered views. The semantic stage also performs stair-tread
flattening when `stairs: true` uses `stairs_mode: flatten`. Semantic labels
can help veto incorrect corrections and protect features during later stages.

### Plane flattening

![An illustration of plane correction on uneven surfaces](images/pipeline-plane-flattening.svg)

Plane flattening detects and corrects configured floors, walls, and ceilings.
The floor detector can include supported shallow slopes. With `stairs: true`
and `stairs_mode: replace`, the stage can rebuild eligible straight stair
flights. Unsupported or unsafe candidate regions keep their original geometry.
Tolerance-based simplification has a separate error budget for the `ramp`
class.

### Final simplification

![A dense triangle mesh is reduced while keeping its overall surface shape](images/pipeline-final-simplification.svg)

Final simplification collapses selected edges to reduce triangle count while
approximating the surface. Ratio mode targets a face budget; tolerance mode
limits measured surface error. Protected borders and features can retain extra
triangles.

### Adaptive remeshing

![An uneven triangle patch is rebuilt with more regular triangles](images/pipeline-remeshing.svg)

Optional adaptive remeshing rebuilds bounded areas to improve triangle shape
and edge-length consistency. It checks the result against surface-error,
displacement, and feature-protection limits and can keep the original patch.
Surface-error checks gate on bidirectional P95 (`symmetric_p95` and
`edited_symmetric_p95`), while maximum distances are recorded in the run report.

### Local shrinkwrap

![A bounded mesh defect is enclosed by a locally reconstructed surface](images/pipeline-local-shrinkwrap.svg)

Optional local shrinkwrap rebuilds selected bounded regions to repair eligible
gaps or openings. It checks displacement, surface error, and resource limits.
Without independent evidence, the default settings can still consider smaller
openings and apply a diameter limit to larger unverified openings.

### Topology validation

![A mesh is checked for connectivity defects after postprocessing](images/pipeline-topology-validation.svg)

Optional topology validation checks connectivity defects such as non-manifold
edges, T-junctions, and self-intersections. Validate mode reports findings;
repair mode can attempt bounded local fixes. An open edge alone is not
necessarily a defect.

See the [configuration guide](configuration.md) for stage settings and
validation details.

## 9. Write output formats and report

![The reconstructed mesh is saved in a selected format with an optional JSON report](images/pipeline-output-reporting.svg)

The output extension selects USD (`.usd`, `.usda`, `.usdc`), PLY, GLB, OBJ, or
STL. Reconstructed meshes are rotated into `output.up_axis` (default `Z`;
accepts `Y` or `Z`) for every format. USD records `output.up_axis` and
`scene.meters_per_unit` as stage metadata; these values describe the exported
coordinate frame and unit scale. The mesh uses a uniform display color where
supported and does not inherit the 3DGS colors or textures. Pass
`--report run.json` to write a JSON report with tile, seam, mesh, and timing
information. See [Output formats and reporting](../README.md#output-formats-and-reporting)
and the [report field reference](configuration.md#json-run-report).
