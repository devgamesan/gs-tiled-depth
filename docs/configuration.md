# Configuration and reporting

Use the [README](../README.md#reconstruct-a-mesh) for installation and the
first reconstruction command.

[Practical settings](#adjust-reconstruction-and-postprocessing) ·
[TSDF backends](#tsdf-backends) · [JSON report and profiling](#json-run-report) ·
[All settings](#configuration-reference)

## Adjust reconstruction and postprocessing

Start with the [indoor](../pipeline_config.indoor.sample.yaml) or
[outdoor](../pipeline_config.outdoor.sample.yaml) sample. Set `scene.up_axis`
(`Y`, `Z`, `"-Y"`, or `"-Z"`) and `scene.meters_per_unit` to match the input
before tuning. For a SuperSplat PLY exported with `-Y` up, set
`scene.up_axis: "-Y"`. Reconstructed meshes default to Z-up regardless of the
input frame; set `output.up_axis: Y` explicitly to keep a Y-up output frame.
For a scene measured in centimeters, set `meters_per_unit: 0.01`. A 3 cm voxel
then requires `voxel_size: 3.0` because voxel size uses input units.

Apply the examples below to the matching fields in your existing YAML. Keep
the other keys and edit each mapping in place. The loader rejects duplicate
and unknown keys. See the [full template](templates/pipeline_config.full.yaml)
for a complete file and the [configuration reference](#configuration-reference)
for defaults and ranges.

| If you see… | Start here |
| --- | --- |
| Stairs, curbs, or thin details disappear in the fused mesh | Try a finer [voxel size](#preserve-fine-details). If sparse Gaussians disappear before rendering, compare a run with [floater filtering](#pipelinesreconstructionfloater_removal) disabled. |
| Detail is present before simplification and missing afterward | Increase `simplification.target_face_ratio` or use [tolerance mode](#final-simplification) when you can set an acceptable surface error. |
| Host RAM runs out during fusion or stitching | Try a coarser `tsdf.voxel_size`. If memory peaks during stitching or postprocessing, try [per-tile simplification](#simplify-tiles-before-stitching). |
| A CUDA TSDF tile exceeds its memory budget | Try a smaller `tiling.tile_size`, a coarser `tsdf.voxel_size`, or the [CPU TSDF backend](#tsdf-backends). Virtual-depth rendering still uses CUDA. |
| A tall scene has too much geometry in each tile | Use [3D tiling](#divide-a-tall-scene-into-vertical-tiles) to split across height as well as the horizontal plane. |
| Close-range surfaces have gaps in median depth | Try [hybrid depth](#try-stereo-assisted-depth). Compare openings and floaters with the median run. |
| A doorway or other opening is filled | Reduce `hole_filling.max_diameter` or disable [hole filling](#hole-filling-checks). Compare the meshes before and after that stage. |
| You need a mesh with fewer faces | Set a face budget under [final simplification](#final-simplification). Lower the tile face ratio when the intermediate meshes also need to be smaller. |
| You want floor correction without downloading a semantic model | Use [geometry-only correction](#correct-floors-without-a-semantic-model). |
| You want to inspect defects before trying repairs | Enable `topology_validation` with `mode: validate` or run the standalone [validation command](../README.md#run-one-mesh-postprocessing-stage). |

### Preserve fine details

For a meter-based scene, try 2 cm voxels for stairs and curb edges. This
increases the number of voxels and may increase run time and memory. To
reduce memory, try the same setting with `0.05` for 5 cm voxels.

```yaml
pipelines:
  reconstruction:
    tsdf:
      voxel_size: 0.02
```

Check whether a missing feature is already absent before postprocessing.
`cleaning.min_component_area` removes small edge-connected components,
and a positive `cleaning.min_triangle_area` removes small triangles.
Both thresholds use squared input units. Set the component threshold to
zero to keep small components. If smoothing softens details, reduce
`smoothing.iterations` or compare with smoothing disabled.

### Divide a tall scene into vertical tiles

Both samples use horizontal tiles. For a meter-based scene, this example
adds 5 m layers with 1 m vertical overlap. Adjust these distances to the
input units and the structure of the scene.

```yaml
pipelines:
  reconstruction:
    tiling:
      mode: 3d
      vertical_tile_size: 5.0
      vertical_overlap: 1.0
```

Tile selection uses each Gaussian's opacity-aware, rotated support.
Gaussians below activated opacity `1/255` are excluded before tile selection.
A support box can overlap a tile even when the Gaussian center lies outside
it. This selection threshold is separate from the rendered opacity cutoff
`virtual_depth.min_alpha`.

### Try stereo-assisted depth

Both samples use `median` with adaptive NBV cameras. To try stereo
completion while retaining median depth where stereo is rejected, set
`method: hybrid`. Hybrid depth, stereo depth, and the semantic correction
enabled in both samples require `f_dc_0`, `f_dc_1`, and `f_dc_2` in the input PLY.

```yaml
pipelines:
  reconstruction:
    virtual_depth:
      method: hybrid
```

Use `camera_layout: orbit` for a fixed external Fibonacci camera rig and set
its camera count with `views`. NBV starts with `nbv.orbit_views` and adds
interior views based on probe coverage. Use `method: stereo` for stereo-only
depth or `method: expected` for opacity-weighted expected depth. The
[depth reference](#pipelinesreconstructionvirtual_depth) distinguishes
layout-dependent defaults from sample settings.

To inspect the rendered frames, set `virtual_depth.save_maps: true`. Use a
fresh `--work-dir` and an output name whose `<output-stem>_artifacts` directory
does not exist. Keep the output mesh outside the work directory. Depth arrays
store camera Z. See [tile replay](../tools/README.md#replay-a-scalable-tsdf-tile)
for the saved camera metadata and offline fusion.

### Correct floors without a semantic model

This keeps geometric floor correction active and disables semantic inference
and semantic stair flattening. To try geometric replacement of straight
stair flights, set `stairs: true` and `stairs_mode: replace` together.

```yaml
pipelines:
  mesh_postprocess:
    plane_flattening:
      floor: true
      stairs: false
      semantic:
        enabled: false
```

### Check the effect of a change

Change one stage at a time, write a separate mesh and `--report`, and compare
the affected area as well as the face and boundary-edge counts. Use
[stage diagnostics](../tools/README.md#diagnose-reconstruction-stages) to
locate where a feature first changes and the
[quality metrics guide](mesh-quality-metrics.md) to interpret mesh comparisons.
Changes to depth, tiling, or floater filtering can invalidate tile checkpoints.
For timing and memory comparisons, use fresh work directories for both runs.

## Simplify tiles before stitching

Both samples leave tile simplification disabled. Enable it to reduce the
number of intermediate faces before stitching. This example targets 25%
of the faces in each clipped tile. Protected borders and topology checks
can leave more faces.

```yaml
pipelines:
  reconstruction:
    tile_simplification:
      enabled: true
      target_face_ratio: 0.25
      preserve_border: true
```

### Final simplification

Use `simplification.mode: ratio` for a face budget. Set
`target_face_ratio` or use `target_face_count` for an explicit target.
In `tolerance` mode, the configured surface-error limits are in meters
and `target_face_count` acts as a face-count floor. See the
[tolerance reference](#pipelinesmesh_postprocesssimplificationtolerance)
for class-specific budgets and protection settings.

With `partitioned: true` (the default), ratio simplification can process
meshes with at least 5 million triangles and `preserve_border: true` in
spatial partitions to reduce peak host RAM. If the result fails boundary
or topology checks, it can retry the full mesh and use more memory.
Inspect `postprocess_stage_metrics.simplification` for the target and
the applied result.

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

Every backend uses CUDA for virtual-depth rendering. `tsdf.backend`
selects how those depth maps are fused and how the mesh is extracted.

| Backend | Fusion and extraction | When to use it |
| --- | --- | --- |
| `open3d_scalable` | Open3D CPU TSDF per tile | Default. Start here for general reconstruction or to keep TSDF allocations off the GPU. |
| `open3d_tensor` | Open3D CUDA voxel blocks per tile | Try on representative tiles with a CUDA-enabled Open3D build. Extraction needs temporary VRAM beyond the configured volume estimate. |
| `fvdb_sparse` | Sparse CUDA TSDF per tile on a shared voxel lattice | Try with a Linux x86_64 `fvdb-core` build matching PyTorch and CUDA. Tune the volume budget under `tsdf.fvdb_sparse`. |
| `shared_grid` | One experimental Open3D CPU volume for all tiles | Use to inspect seams. This can use substantially more host RAM. |

The per-tile paths clip and stitch the extracted meshes. `shared_grid`
assigns depth samples to the tile core containing their 3D positions and
extracts one mesh. It requires tile simplification and hole filling to be
disabled. Keep `smoothing.preserve_boundary` and
`simplification.preserve_border` enabled when their stages are enabled.

### Truncation band limits

The TSDF half-band is `truncation_voxels * voxel_size` in input units.
The default is 4 voxels, so 3 cm voxels give a 12 cm half-band.
The minimum is 2 voxels for every backend. The maximum is 24 for
`open3d_tensor` and 15 for `fvdb_sparse`. Narrow bands can preserve nearby
surfaces but can leave gaps, especially at grazing angles. Use the
[per-tile report](#json-run-report) to distinguish missing depth from failed
extraction or over-clipping.

## Plane flattening

The plane-flattening stage normally follows final simplification. In tolerance
mode, `simplification.tolerance.post_plane_flattening: true` (the default)
runs it before final simplification. Semantic inference and semantic-seeded
stair-tread flattening run in the earlier semantic stage when enabled.

The standalone `flatten-planes` command requires `--source <gaussian.ply>`
when `plane_flattening.semantic.enabled` is `true` or when `stairs: true`
uses `stairs_mode: flatten`. With `stairs_mode: replace` and semantic inference
disabled, `--source` is optional. The `--device` option selects the device
for semantic inference and defaults to `cuda:0`. For USD inputs, standalone
stage commands use the authored up axis and unit scale where available and
otherwise use the corresponding configuration settings.

Wall and ceiling correction are off in both samples. Enable them by
setting `walls: true` and `ceiling: true` under `plane_flattening`.
Plane correction groups supported fragments, blends toward fixed edges,
and checks for flipped or degenerate faces. When source evidence is
available, it can also fill supported small interior holes. For
standalone correction, match the TSDF voxel size of the input mesh and
supply any evidence in the mesh coordinate frame.

### Correct floors and shallow slopes

The floor detector favors the lowest well-supported surface in each
neighborhood. It can correct shallow slopes up to 15 degrees from
horizontal and can retain separate elevations side by side. Narrow or
ambiguous slopes can retain noise. Use `floor: false` to disable floor
correction or `floor_mode: box` to try bounded slabs on flat regions.

Review `postprocess_stage_metrics.plane_flattening` to see what changed:

- `floor_replacement` reports fitted floor planes and projected areas.
  Its optional `terrain` section describes height-field correction on
  irregular ground.
- `floor_box_replacement` describes accepted slabs and rejected candidates
  when box correction runs.
- `intersections`, `gap_filling`, and `remesh` describe adjustments between
  surfaces, supported bridges or fills, and rebuilt planar patches.

### Stairs

Stair handling follows `plane_flattening.stairs_mode`. The default `flatten`
mode runs semantic-seeded, geometry-verified stair-tread flattening and
requires `plane_flattening.semantic.enabled`. Set `stairs_mode` to `replace`
to detect straight stair flights and rebuild each flight as a clean closed
triangle patch. `replace` uses semantic evidence to veto candidates when
available and does not require it. Replacement results are reported under
`stair_mesh_replacement` in the plane flattening metrics.

## Output coordinate precision

USD stores the mesh origin as a double-precision transform and vertex offsets
as single-precision local coordinates. PLY, GLB, and STL store vertex
coordinates as 32-bit floats. OBJ stores decimal text coordinates.

## JSON run report

Use `--report run.json` to save the reconstruction report. Choose a path
distinct from the input and output files. The CLI replaces an existing report
at that path. With no report path, it logs progress and a completion summary.

| To inspect… | Look at… |
| --- | --- |
| Tile coverage and extraction | `tiles[]` for the tile status and Gaussian and face counts. |
| Stitching | Remaining seam boundary counts and lengths. These cover tile seams. |
| Changes during postprocessing | `mesh_topology` for edge counts and `postprocess_stage_metrics` for stage outcomes. Boundary edges can be intentional. Use topology validation to check self-intersections. |
| Total resources | `elapsed_seconds`, `cpu_peak_rss_bytes`, and `gpu_peak_memory_bytes`. The GPU value is the largest PyTorch allocation peak among newly computed tiles and is zero when all tiles are reused. |
| Output and USD readback | `output_elapsed_seconds` for writing the mesh, `output_file_bytes` for the saved file size, and `usd_readback_elapsed_seconds` plus `usd_readback_validation` (including `failed_checks`) when USD readback validation runs. |
| Reused work | `checkpoint_reused_tiles`, `stitched_checkpoint_reused`, and `postprocess_checkpoint_reused_stages`. Historical GPU measurements are in `tiles[].historical_gpu_peak_memory_bytes` when available. |

Common tile statuses:

| Status | Meaning |
| --- | --- |
| `empty-candidates`, `empty-core` | No Gaussians were selected for rendering. |
| `empty-depth` | The tile rendered no valid depth pixels. Check the input coverage and depth settings. |
| `empty-after-extraction` | Fusion saw valid depth but returned no faces. Check voxel size, truncation, and the TSDF backend. |
| `empty-after-clip` | Extraction produced faces outside the retained tile core. |
| `empty-after-tile-simplification` | The tile produced faces before simplification and had none afterward. |
| `completed`, `integrated-into-shared-grid` | The tile produced a mesh or contributed observations to the shared volume. |

### Profile time and memory

Add `--profile` to write a per-run `<output>.profile-<id>.jsonl` timeline
beside the mesh. The CLI logs its path at startup. With `--report`, the
JSON report also includes a `profile` summary. The timeline records stage
boundaries, periodic process samples, and buffer estimates.

- Use RSS for process memory and PSS for a proportional estimate of shared
  memory. Buffer sizes describe logical sizes.
- Use PyTorch allocation and reservation peaks for allocator activity.
  Sampled process VRAM also covers GPU allocations outside PyTorch.
- Periodic sampling targets a 0.5-second interval. Short peaks can fall
  between samples. Inspect observation counts and RSS high-water marks
  before comparing runs. A killed process may leave an incomplete timeline.

## Configuration reference

Settings are relative to the full YAML path in each heading. Numeric values
must be finite. Distances and areas use input units and squared input units
unless stated otherwise. Voxel counts use `tsdf.voxel_size`, except the
[local shrinkwrap settings](#pipelinesmesh_postprocesslocal_shrinkwrap).

The [full template](templates/pipeline_config.full.yaml) shows all setting
groups with indoor starting values. A single value in the last column is
both the implementation default and the template value. Required settings
must be supplied within their containing mapping, including when a stage is
disabled or a mode does not use the value. For example, the loader requires
`virtual_depth.views` with NBV and `simplification.target_face_ratio` in
tolerance mode.

### scene

| Setting | Purpose and accepted value | Default / template |
| --- | --- | --- |
| **up_axis** | Input scene up direction: `Y`, `Z`, `"-Y"`, or `"-Z"`. Quote negative values in YAML. Changing the sign invalidates incompatible checkpoints. | Required; template Y |
| **meters_per_unit** | Meters represented by one input-coordinate unit; finite number > 0. | Required; template 1.0 |

### output

| Setting | Purpose and accepted value | Default / template |
| --- | --- | --- |
| **up_axis** | Exported mesh up direction: `Y` or `Z` (unsigned). All formats are rotated into this frame and USD records matching `upAxis` metadata. Changing only `output.up_axis` reuses reconstruction checkpoints. | Default Z; template Z |

### pipelines.reconstruction.floater_removal

| Setting | Purpose and accepted value | Default / template |
| --- | --- | --- |
| **enabled** | Master switch for floater filtering; boolean. | Required; template true |
| **low_opacity_enabled** | Check isolated low-opacity Gaussians; boolean. | Default true; template true |
| **isolated_scale_enabled** | Check unsupported large Gaussians regardless of opacity; boolean. | Default true; template true |
| **opacity_max** | Activated-opacity cutoff in [0, 1]. | 0.1 |
| **neighbor_radius_voxels** | Neighborhood radius in voxels; finite number > 0. | 3 |
| **min_neighbors** | Minimum nearby Gaussians; integer >= 1. | 3 |
| **isolated_scale_threshold_voxels** | Largest-scale threshold in voxels; finite number > 0. | Default 4.0; template 4 |
| **isolated_scale_neighbor_radius_voxels** | Search radius for smaller supporting Gaussians; finite number > 0 voxels. | Default 12.0; template 12 |
| **isolated_scale_min_neighbors** | Minimum supporting Gaussians; integer >= 1. | Default 1; template 1 |

### pipelines.reconstruction.tiling

| Setting | Purpose and accepted value | Default / template |
| --- | --- | --- |
| **mode** | Tile in the horizontal plane (2d) or also along the up axis (3d). | Default 2d; template 2d |
| **tile_size** | Horizontal tile width; finite number > 0. | Required; template 10.0 |
| **overlap** | Horizontal overlap; finite number >= 0. | Required; template 1.0 |
| **vertical_tile_size** | Vertical tile height; finite number > 0, required when mode is 3d. | Optional in 2d; template 5.0 |
| **vertical_overlap** | Vertical overlap; finite number >= 0. | Default 0.0; template 1.0 |
| **vertical_grid_origin** | Height offset for vertical grid planes in 3d mode; any finite number. | Default 0.0; template 0.0 |
| **grid_anchor_center** | Optional finite [x, y, z] grid anchor center in the input frame; set together with grid_anchor_size. | Default null; template null |
| **grid_anchor_size** | Optional [x, y, z] grid anchor size with each component > 0; set together with grid_anchor_center. | Default null; template null |
| **weld_match_tolerance_voxels** | Seam vertex matching tolerance; finite number > 0 voxels. | Default 0.25; template 0.25 |
| **seam_plane_tolerance_voxels** | Tolerance for identifying vertices on tile planes; finite number > 0 voxels. | Default 0.0001; template 0.0001 |

### pipelines.reconstruction.tile_simplification

This mapping is optional. Omitting it disables tile simplification.

| Setting | Purpose and accepted value | Default / template |
| --- | --- | --- |
| **enabled** | Enable simplification of clipped tile meshes; boolean. | Required when configured; template false |
| **target_face_ratio** | Target fraction of each clipped tile's faces; finite number in (0, 1]. | Required when configured; template 1.0 |
| **preserve_border** | Keep tile-core border vertices fixed; boolean. | true |

### pipelines.reconstruction.virtual_depth

| Setting | Purpose and accepted value | Default / template |
| --- | --- | --- |
| **method** | Depth estimator: expected, median, stereo, or hybrid. Default is median for nbv and expected for orbit. | Layout-dependent; template median |
| **median_backend** | Median implementation for median and hybrid depth, `warp` or `torch`. Warp requires an installed Warp package and an NVIDIA CUDA device with compute capability 8.6 or newer. It falls back to Torch when those conditions are unmet. | `warp` |
| **camera_layout** | Adaptive enclosed-view layout (nbv) or fixed external Fibonacci orbit (orbit). | Default nbv; template nbv |
| **save_maps** | Save per-tile depth, opacity, and validity arrays; boolean. | Default false; template false |
| **views** | Number of external orbit views; integer >= 4. Used with camera_layout orbit. The loader also requires it for nbv. | Required; template 24 |
| **resolution** | [width, height] in pixels; each dimension is an integer >= 32. | Required; template [768, 768] |
| **vertical_fov_degrees** | Vertical field of view; finite number in (0, 179). | 60 |
| **camera_margin** | Camera distance multiplier; finite number >= 1. | 1.35 |
| **clip_radius_factor** | Factor used for camera clipping planes; finite number > 0. | Default 1.15; template 1.15 |
| **min_alpha** | Minimum rendered opacity for a depth observation; finite number in [0, 1]. | Required; template 0.5 |

### pipelines.reconstruction.virtual_depth.stereo

These settings apply to `stereo` and `hybrid`. The default ONNX model comes
from Hugging Face and is pre-cached in the Docker image.
The proposed stereo baseline is clamped for each view using its depth range.
In hybrid mode, the uncertainty threshold can skip stereo for a whole view,
including when `hybrid_fill_invalid_median` is enabled. Set
`hybrid_min_uncertain_ratio: 0` to disable that skip.

ONNX Runtime prefers TensorRT with FP16 when the provider and runtime
libraries are available. It falls back to CUDA and CPU providers if TensorRT
is unavailable or fails to initialize. The first engine build may take
several minutes. An engine cache can be reused across runs.

- Set `GS_TILED_DEPTH_TRT_CACHE_DIR` to store TensorRT engines. The default is
  `$XDG_CACHE_HOME/gs-tiled-depth/trt_cache` or
  `~/.cache/gs-tiled-depth/trt_cache`. Docker uses `/opt/trt_cache`.
- Set `GS_TILED_DEPTH_STEREO_DISABLE_TRT` to `1`, `true`, or `yes` to skip
  the TensorRT provider.

| Setting | Purpose and accepted value | Default / template |
| --- | --- | --- |
| **model** | Stereo ONNX model: `fast_foundation_stereo` (`nvidia/c-fast-foundationstereo`, NVIDIA Open Model Agreement) or `foundation_stereo_s` (`nvidia/c-foundationstereo-s`, NVIDIA Open Model License). | `fast_foundation_stereo` |
| **weights_path** | Optional local `.onnx` file path overriding Hugging Face download. | `null` |
| **baseline_ratio** | Adaptive stereo baseline as a fraction of mean valid reference depth; finite number in (0, 1]. | `0.10` |
| **baseline_units** | Optional fixed stereo baseline in input-coordinate units; overrides `baseline_ratio` when set. | `null` |
| **reprojection_threshold** | Subpixel left-right disparity consistency threshold in pixels; finite number > 0. | `1.0` |
| **min_disparity** | Minimum positive pixel disparity accepted in render resolution (rejects noisy far-range estimates); finite number > 0. | `2.0` |
| **min_alpha** | Minimum rendered opacity for accepting stereo depth; `null` uses `virtual_depth.min_alpha`, or finite number in [0, 1] (effective floor is `max(virtual_depth.min_alpha, min_alpha)`). | `0.85` |
| **hybrid_spread_voxels** | Quartile spread threshold (`d75 - d25`) in voxels for replacing median depth with stereo depth in `hybrid` mode; finite number > 0. | `2.0` |
| **hybrid_fill_invalid_median** | In `hybrid` mode, whether to replace invalid median pixels (such as sky or beyond-`far` background) with valid stereo depth; boolean. | `false` |
| **hybrid_max_depth_diff_ratio** | In `hybrid` mode, maximum allowed relative difference `abs(stereo - median) / median` when replacing a valid median pixel; `null` disables the check, or finite number > 0. | `0.25` |
| **inference_max_size** | Target maximum side length in pixels before rounding or padding to multiples of 32. Disparity is scaled back to render resolution. Use an integer >= 32, or `null` to disable downscaling. | `768` |
| **hybrid_min_uncertain_ratio** | In `hybrid` mode, skip stereo rendering and ONNX inference on views where the fraction of valid median pixels flagged as uncertain is below this threshold; finite number in [0, 1] (`0.0` disables skipping). | `0.02` |

### pipelines.reconstruction.virtual_depth.nbv

All fields in this optional mapping have defaults.

| Setting | Purpose and accepted value | Default / template |
| --- | --- | --- |
| **orbit_views** | Initial external Fibonacci views; integer >= 0. | 24 |
| **max_positions** | Maximum adaptive interior camera positions per tile; integer >= 1. | 12 |
| **interior_fov_degrees** | Interior-view field of view; finite number in (0, 179). | 90 |
| **interior_near_units** | Interior-view near plane in input-coordinate units; finite number > 0. | 0.05 |
| **target_coverage** | Stop when this fraction of tile probes has coverage from at least two views; finite number in (0, 1]. | 0.88 |
| **min_gain** | Minimum combined coverage gain per interior position; finite number in [0, 1]. | 0.008 |
| **patience** | Consecutive low-gain positions before stopping; integer >= 1. | 3 |
| **preview_shortlist_size** | Number of coarse candidates reranked with previews; integer >= 0. Values 0 and 1 disable reranking. | 6 |
| **preview_resolution** | Target preview height in pixels; integer >= 32. | 96 |

### pipelines.reconstruction.tsdf

| Setting | Purpose and accepted value | Default / template |
| --- | --- | --- |
| **backend** | TSDF path: open3d_scalable, open3d_tensor, shared_grid, or fvdb_sparse. | Default open3d_scalable; template open3d_scalable |
| **voxel_size** | TSDF voxel size; finite number > 0 in input-coordinate units. | Required; template 0.03 |
| **truncation_voxels** | TSDF half-band in voxels; finite number >= 2, <= 24 with open3d_tensor, and <= 15 with fvdb_sparse. | 4.0 |

### pipelines.reconstruction.tsdf.open3d_tensor

These options apply to the open3d_tensor backend.

| Setting | Purpose and accepted value | Default / template |
| --- | --- | --- |
| **block_count** | Maximum 16³-voxel blocks per tile; integer >= 1. | Default 16384; template 16384 |
| **weight_threshold** | Minimum TSDF weight for mesh extraction; finite number >= 0. | Default 0.0; template 0.0 |
| **vram_budget_mib** | Estimated TSDF allocation limit in MiB; integer >= 1. | Default 4096; template 4096 |

### pipelines.reconstruction.tsdf.fvdb_sparse

These options apply to `fvdb_sparse`. The full template shows them in a commented example.

| Setting | Purpose and accepted value | Default / template |
| --- | --- | --- |
| **weight_threshold** | Minimum TSDF weight for mesh extraction (strictly greater than threshold); finite number >= 0. | Default 0.0; template 0.0 |
| **vram_budget_mib** | Per-tile VRAM growth limit during sparse TSDF integration in MiB. Mesh extraction can require additional VRAM; integer >= 1. | Default 4096; template 4096 |

### pipelines.mesh_postprocess.cleaning

| Setting | Purpose and accepted value | Default / template |
| --- | --- | --- |
| **enabled** | Run mesh cleaning; boolean. | Required; template true |
| **min_component_area** | Remove smaller edge-connected components; finite number >= 0 in squared input-coordinate units. | Required; template 0.5 |
| **min_triangle_area** | Remove triangles below this area; finite number >= 0 in squared input-coordinate units. | 0.0 |

### pipelines.mesh_postprocess.hole_filling

| Setting | Purpose and accepted value | Default / template |
| --- | --- | --- |
| **enabled** | Fill eligible boundary loops; boolean. | Required; template true |
| **max_boundary_edges** | Largest loop edge count considered; integer >= 3. | 32 |
| **max_diameter** | Largest loop diameter considered; finite number > 0 in input-coordinate units. | Required; template 0.1 |
| **geometric_fill_max_diameter** | Diameter cap for geometry-supported fallback; finite number >= 0 in input-coordinate units. 0 disables it. | Default 0; template 0.04 |

### pipelines.mesh_postprocess.smoothing

| Setting | Purpose and accepted value | Default / template |
| --- | --- | --- |
| **enabled** | Run Taubin smoothing; boolean. | Required; template true |
| **backend** | Smoothing implementation: auto (Warp CUDA when available and within the GPU memory budget), cpu, or cuda. | `auto` |
| **iterations** | Maximum pass pairs; integer >= 1. | Required; template 15 |
| **lambda** | Forward smoothing step; finite number in (0, 1). | 0.5 |
| **mu** | Shrinkage correction; finite number >= -1 and < -lambda. | -0.53 |
| **preserve_boundary** | Keep open boundary vertices fixed; boolean. | true |

### pipelines.mesh_postprocess.plane_flattening

| Setting | Purpose and accepted value | Default / template |
| --- | --- | --- |
| **floor** | Correct floor surfaces; boolean. | Default true; template true |
| **floor_mode** | Floor correction mode: planar or bounded box/slab replacement with box. | Default planar; template planar |
| **stairs** | Process stairs; boolean. | Default false; template true |
| **stairs_mode** | Stair handling: semantic-seeded flatten or geometry-based replace. | Default flatten; template flatten |
| **walls** | Correct wall surfaces; boolean. | Default false; template false |
| **ceiling** | Correct ceiling surfaces; boolean. | Default false; template false |
| **semantic.enabled** | Enable semantic inference and semantic stair flattening; boolean. Flatten-mode stairs require this. | Default false; template true |
| **semantic.model** | Non-empty string identifying a compatible EoMT model. Use a Hugging Face owner/model ID or a local model directory. | Default and outdoor sample tue-mps/coco_panoptic_eomt_small_640_2x; template and indoor sample tue-mps/ade20k_semantic_eomt_large_512 |
| **semantic.camera_mode** | Semantic camera selection: combined, auto_surface, or indoor_freespace. | Default combined; template combined |
| **semantic.transfer_backend** | Label transfer implementation: auto (Warp CUDA when available and within the GPU memory budget), cpu, or cuda. | `auto` |
| **semantic.raycast_backend** | Camera placement raycast implementation: auto (Warp CUDA when available and within the GPU memory budget), cpu, or cuda. | `auto` |
| **semantic.floor_veto** | Reject semantic obstacles, walls, ceilings, and stairs during floor replacement; boolean. | Default true; template true |
| **semantic.ceiling_veto** | Prevent floor-dominated planes from being accepted as ceilings; boolean. | Default true; template true |
| **semantic.min_confidence** | Minimum semantic confidence; finite number in [0, 1]. | Default 0.5; template 0.5 |
| **semantic.min_views** | Minimum supporting semantic views; integer >= 1. | Default 2; template 2 |

### pipelines.mesh_postprocess.simplification

| Setting | Purpose and accepted value | Default / template |
| --- | --- | --- |
| **enabled** | Run final simplification; boolean. | Required; template true |
| **mode** | Face-budget simplification (ratio) or error-limited semantic decimation (tolerance). | Default ratio; template ratio |
| **target_face_ratio** | Target fraction of faces in ratio mode; finite number in (0, 1]. | Required; template 0.1 |
| **target_face_count** | Optional face target; null or integer >= 1. Overrides ratio target or sets the tolerance-mode face floor. | Default null; template null |
| **preserve_border** | Keep open boundary vertices fixed; boolean. | Default true; template true |
| **partitioned** | Process qualifying large meshes in spatial partitions in ratio mode; boolean. | Default true; template true |

### pipelines.mesh_postprocess.simplification.tolerance

Error and thickness values below are in meters; confidence values and counts
are unitless. This mapping is used with simplification.mode tolerance.

| Setting | Purpose and accepted value | Default / template |
| --- | --- | --- |
| **global_max_error_m** | Global symmetric surface-error cap; finite number > 0. | 0.030 |
| **class_tolerances_m.floor** | Error cap for floors; finite number > 0. | 0.005 |
| **class_tolerances_m.stairs** | Error cap for stairs; finite number > 0. | 0.005 |
| **class_tolerances_m.ramp** | Error cap for ramps; finite number > 0. | 0.005 |
| **class_tolerances_m.wall** | Error cap for walls; finite number > 0. | 0.015 |
| **class_tolerances_m.obstacle** | Error cap for obstacles; finite number > 0. | 0.010 |
| **class_tolerances_m.unknown** | Fallback error cap for unknown classes; finite number > 0. | 0.015 |
| **class_tolerances_m.ceiling** | Error cap for ceilings; finite number > 0. | 0.030 |
| **feature_angle_degrees** | Dihedral-angle threshold for protecting sharp edges; finite number in (0, 180]. | 60.0 |
| **max_normal_deviation_degrees** | Maximum cumulative face-normal deviation per collapse; finite number in (0, 180]. | 30.0 |
| **thin_obstacle_thickness_m** | Thickness below which two-sided barriers are protected; finite number >= 0. | 0.04 |
| **min_confidence** | Minimum semantic confidence before using the unknown class; finite number in [0, 1]. | 0.5 |
| **min_views** | Minimum supporting semantic views; integer >= 1. | 2 |
| **patch_target_faces** | Target faces per validation and rollback patch; integer >= 100. | 150000 |
| **validation_samples_per_patch** | Surface samples per direction for patch validation; integer >= 64. | 4096 |
| **check_self_intersections** | Check self-intersections in patch validation; boolean. | false |
| **post_plane_flattening** | Run tolerance decimation after plane flattening when both stages are enabled; boolean. | true |

### pipelines.mesh_postprocess.remeshing

| Setting | Purpose and accepted value | Default / template |
| --- | --- | --- |
| **enabled** | Enable adaptive remeshing; boolean. | false |
| **min_edge_length** | Minimum target edge length; finite number > 0 in input-coordinate units. | 0.02 |
| **max_edge_length** | Maximum target edge length; finite number >= min_edge_length. | 0.10 |
| **feature_angle_degrees** | Dihedral-angle threshold for protecting sharp edges; finite number in (0, 180]. | 45.0 |
| **max_displacement** | Maximum vertex displacement; finite number >= 0 in input-coordinate units. | 0.01 |
| **max_surface_error** | Maximum bidirectional surface-distance P95 (`symmetric_p95` and `edited_symmetric_p95`); finite number >= 0 in input-coordinate units. Maximum distances (`*_max`) are recorded in reports, and a single outlier above the threshold does not veto a patch when P95 stays within it. | 0.01 |
| **max_triangle_growth_ratio** | Maximum output-to-input face-count ratio; finite number >= 1. | 1.20 |
| **iterations** | Number of remeshing iterations; integer >= 1. | 2 |

### pipelines.mesh_postprocess.local_shrinkwrap

Local voxel lengths use `voxel_size_scale * tsdf.voxel_size`.
During reconstruction, configured boxes use the centered processing frame.
To specify a box in the exported mesh's coordinates, run standalone
`shrinkwrap --region` on that mesh.

| Setting | Purpose and accepted value | Default / template |
| --- | --- | --- |
| **enabled** | Enable bounded local shrinkwrap; boolean. | false |
| **method** | Reconstruction method: occupancy_closing or local_sdf. | occupancy_closing |
| **sign_rule** | Inside/outside rule: consensus, flood_fill, normal, or raycast. | consensus |
| **min_sign_agreement** | Minimum sign agreement in consensus mode; finite number in [0, 1]. | 0.7 |
| **auto_propose_candidates** | Propose regions from topology defects and small loops; boolean. | true |
| **regions** | Explicit region list with finite 3-vectors min and max, where each min component is less than its matching max; list. | [] |
| **component_ids** | Explicit component IDs; list of integers >= 0 (0 is the largest component). | [] |
| **voxel_size_scale** | Multiplier on tsdf.voxel_size; finite number > 0. | 1.0 |
| **closing_radius_voxels** | Morphological closing radius; integer >= 0. | 1 |
| **overlap_voxels** | Region overlap padding; integer >= 1. | 3 |
| **max_active_voxels** | Per-region voxel budget; integer >= 64. | 2000000 |
| **max_region_extent** | Maximum region side length; finite number > 0 in input-coordinate units. | 2.0 |
| **max_regions** | Maximum regions processed per run; integer >= 1. | 16 |
| **max_displacement** | Maximum surface projection shift; finite number > 0 in input-coordinate units. | 0.06 |
| **max_surface_error** | Maximum accepted symmetric P95 surface error; finite number > 0 in input-coordinate units. | 0.06 |
| **boundary_weld_tolerance_voxels** | Weld tolerance across neighboring region boundaries; finite number > 0 voxels. | 0.75 |
| **remove_internal_faces** | Remove internal faces from reconstructed regions; boolean. | true |
| **protect_structural** | Reject regions touching protected structural or stair labels; boolean. | true |
| **free_space_clearance** | Required clearance from independent free-space observations; finite number >= 0 in input-coordinate units. | 0.05 |
| **conservative_without_evidence** | Apply conservative checks when independent evidence is unavailable; boolean. | true |
| **max_unverified_opening_diameter** | Reject larger openings without independent evidence; finite number > 0 in input-coordinate units. | 0.35 |
| **max_candidate_loop_edges** | Maximum boundary-loop edge count proposed as a candidate; integer >= 3. | 64 |
| **max_candidate_loop_diameter** | Maximum boundary-loop diameter proposed as a candidate; finite number > 0 in input-coordinate units. | 0.5 |

Standalone `shrinkwrap` enables the stage for that invocation. Pass
`--source <gaussian.ply>` to supply optional Gaussian surface evidence in the
mesh coordinate frame. Reconstruction supplies the Gaussian evidence it
prepares for hole filling or floor, wall, or ceiling correction. Without
independent evidence, the default settings still allow small openings to be
considered and reject larger openings in candidates other than whole components.
The presence of Gaussian positions counts as independent evidence for that
diameter rule. The separate clearance check uses free-space points or rays
when supplied to the underlying operation. The CLI has no option to pass
those free-space observations.

### pipelines.mesh_postprocess.topology_validation

| Setting | Purpose and accepted value | Default / template |
| --- | --- | --- |
| **enabled** | Enable topology validation; boolean. | false |
| **mode** | Read-only validation (validate) or bounded repair (repair). | validate |
| **check_self_intersections** | Check self-intersections; boolean. | true |
| **check_t_junctions** | Check T-junctions; boolean. | true |
| **repair_non_manifold** | Allow local non-manifold repair in repair mode; boolean. | true |
| **repair_t_junctions** | Allow local T-junction repair in repair mode; boolean. | true |
| **repair_self_intersections** | Allow local self-intersection repair in repair mode; boolean. | true |
| **repair_winding** | Allow local winding repair in repair mode; boolean. | true |
| **merge_coincident_vertices** | Merge coincident vertices; boolean. | true |
| **vertex_merge_tolerance_voxels** | Maximum merge distance; finite number > 0 voxels. | 0.05 |
| **t_junction_tolerance_voxels** | Maximum T-junction gap; finite number > 0 voxels. | 0.1 |
| **max_t_junction_face_growth_ratio** | Maximum face-count growth for T-junction repair; finite number >= 0. | 0.05 |
| **small_loop_max_edges** | Maximum edge count for small-loop repair candidates; integer >= 3. | 32 |
| **small_loop_max_diameter** | Diameter cap for small-loop repair candidates; finite number > 0 in input-coordinate units. | 0.1 |
| **small_component_max_area** | Area cap for small-component repair candidates; finite number >= 0 in squared input-coordinate units. | 0.5 |
| **chunk_face_budget** | Faces processed per validation chunk; integer >= 1. | 250000 |
| **max_reported_locations** | Maximum issue locations included in the report; integer >= 1. | 256 |
| **validate_usd_readback** | Reopen and validate exported USD; boolean. | false |

### pipelines.mesh_postprocess.appearance

| Setting | Purpose and accepted value | Default / template |
| --- | --- | --- |
| **color_srgb** | RGB display color for the whole output mesh; three finite components in [0, 1]. | Required; template [0.72, 0.72, 0.72] |
