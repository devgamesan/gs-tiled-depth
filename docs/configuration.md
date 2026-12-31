# Configuration and reporting

Use the [README](../README.md#reconstruct-a-mesh) to run your first reconstruction.

## Configuration reference

Each table is scoped to the full path in its heading; nested names in the
**Setting** column are relative to that path. Numeric values must be finite.
Distances use input-coordinate units unless marked in voxels or meters; area
values use squared input-coordinate units. Voxel values are relative to
tsdf.voxel_size. “Required” means the loader needs the value when its
containing mapping is present. The [full template](templates/pipeline_config.full.yaml)
shows all settings with indoor starting values. A single value in the
Default / template column is both the implementation default and the value
in the full template. When supplying class_tolerances_m explicitly, include
all seven listed classes.

### scene

| Setting | Purpose and accepted value | Default / template |
| --- | --- | --- |
| **up_axis** | Input scene up direction: Y or Z. Output stays in the input coordinate frame. | Required; template Y |
| **meters_per_unit** | Meters represented by one input-coordinate unit; finite number > 0. | Required; template 1.0 |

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
| **vertical_grid_origin** | Height offset for vertical grid planes; any finite number. | Default 0.0; template 0.0 |
| **grid_anchor_center** | Optional finite [x, y, z] grid anchor center; set together with grid_anchor_size. | Default null; template null |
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
| **median_backend** | Median implementation. NVIDIA CUDA compute capability 8.6 or newer uses Warp by default. | `warp` |
| **camera_layout** | Adaptive enclosed-view layout (nbv) or fixed external Fibonacci orbit (orbit). | Default nbv; template nbv |
| **save_maps** | Save per-tile depth, opacity, and validity arrays; boolean. | Default false; template false |
| **views** | Number of external orbit views; integer >= 4. Used with camera_layout orbit. | Required; template 24 |
| **resolution** | [width, height] in pixels; each dimension is an integer >= 32. | Required; template [768, 768] |
| **vertical_fov_degrees** | Vertical field of view; finite number in (0, 179). | 60 |
| **camera_margin** | Camera distance multiplier; finite number >= 1. | 1.35 |
| **clip_radius_factor** | Factor used for camera clipping planes; finite number > 0. | Default 1.15; template 1.15 |
| **min_alpha** | Minimum rendered opacity for a depth observation; finite number in [0, 1]. | Required; template 0.5 |

### pipelines.reconstruction.virtual_depth.stereo

All fields in this optional mapping have defaults and are used when `virtual_depth.method` is `stereo` or `hybrid`. Models are downloaded from Hugging Face on first use (or pre-downloaded in Docker builds) using commercially licensed NVIDIA ONNX checkpoints via `onnxruntime-gpu`.

On CUDA devices, stereo inference automatically uses `TensorrtExecutionProvider` with FP16 precision and engine caching when the TensorRT 10 runtime libraries (`tensorrt-cu12-libs` on Linux x86_64, or system-installed TensorRT 10) are available, and falls back automatically to `CUDAExecutionProvider` (and `CPUExecutionProvider`) if TensorRT is unavailable or fails to initialize. The first `stereo` or `hybrid` run with an empty engine cache builds the TensorRT FP16 engine, which takes several minutes (about 10 minutes on an RTX 3060) and temporarily uses substantial host RAM; subsequent runs reuse the cached engine in a few seconds.

- `GS_TILED_DEPTH_TRT_CACHE_DIR`: Directory for cached TensorRT engines (default: `$XDG_CACHE_HOME/gs-tiled-depth/trt_cache` or `~/.cache/gs-tiled-depth/trt_cache`; `/opt/trt_cache` in Docker).
- `GS_TILED_DEPTH_STEREO_DISABLE_TRT`: Set to `1`, `true`, or `yes` to disable TensorRT and run stereo inference directly on `CUDAExecutionProvider` (FP32).

**Choosing a depth method:**

- Keep `median` (default for `nbv`) for the fastest reconstruction and lowest floater ratio on general and outdoor scenes.
- Use `hybrid` for indoor or close-range scenes—and on outdoor scenes when reducing boundary edges and holes matters more than raw speed; quality gates (subpixel left-right consistency, minimum disparity and opacity, and median consistency checking) limit floaters while falling back to `median` on occluded regions. With a warm TensorRT cache, indoor runtime is comparable to `median`.
- Use `stereo` only when you specifically want pure stereo depth without `median` fallback. Because strict quality gates reject occluded pixels, tight indoor scenes may benefit from relaxing `reprojection_threshold` (for example `2.0`–`3.0`), `min_alpha` (`null`), or `baseline_ratio` (`0.07`).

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
| **hybrid_max_depth_diff_ratio** | In `hybrid` mode, maximum allowed relative difference `|stereo - median| / median` when replacing a valid median pixel; `null` disables the check, or finite number > 0. | `0.25` |
| **inference_max_size** | Maximum side length in pixels for stereo ONNX inference (resized proportionally and rounded to multiples of 32, disparity scaled back to render resolution); `null` disables downscaling, or integer >= 32. Lowering to `512` speeds up inference at the cost of slightly higher boundary edges and floaters. | `768` |
| **hybrid_min_uncertain_ratio** | In `hybrid` mode, skip stereo rendering and ONNX inference on views where the fraction of uncertain valid pixels is below this threshold; finite number in [0, 1] (`0.0` disables skipping). | `0.02` |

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

These options apply to the fvdb_sparse backend.

| Setting | Purpose and accepted value | Default / template |
| --- | --- | --- |
| **weight_threshold** | Minimum TSDF weight for mesh extraction (strictly greater than threshold); finite number >= 0. | Default 0.0; template 0.0 |
| **vram_budget_mib** | Per-tile VRAM growth limit for sparse TSDF integration in MiB; integer >= 1. | Default 4096; template 4096 |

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
| **partitioned** | Process qualifying large meshes in spatial partitions; boolean. | Default true; template true |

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
| **max_surface_error** | Maximum bidirectional surface-distance P95; finite number >= 0 in input-coordinate units. | 0.01 |
| **max_triangle_growth_ratio** | Maximum output-to-input face-count ratio; finite number >= 1. | 1.20 |
| **iterations** | Number of remeshing iterations; integer >= 1. | 2 |

### pipelines.mesh_postprocess.local_shrinkwrap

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
with `nbv`), `expected` (the default when `camera_layout` is `orbit`),
`stereo`, or `hybrid`. Median
depth selects the first front-to-back Gaussian contribution that reaches 50% of
the pixel's final opacity, excluding background transmittance. `stereo` renders
a rectified stereo RGB pair with `gsplat` and estimates disparity using a
commercially licensed NVIDIA FoundationStereo ONNX model via `onnxruntime-gpu`,
filtering occluded, low-disparity, and semi-transparent pixels with subpixel
left-right reprojection consistency, minimum disparity, and opacity gates.
`hybrid` combines opacity median and stereo depth per view, substituting valid,
consistent stereo depth where median depth has wide quartile spread or lies on
a depth discontinuity (and optionally where median depth is invalid when
`hybrid_fill_invalid_median` is `true`), and falling back to median depth where
stereo is occluded or rejected. Both `stereo` and `hybrid` require Gaussian SH color
properties (`f_dc_0`, `f_dc_1`, `f_dc_2`) in the input PLY. Each depth mode uses
separate tile checkpoints. Set
`pipelines.reconstruction.virtual_depth.save_maps: true` to save per-tile
depth, opacity, and validity arrays as compressed NPZ files beside the output.
For scalable TSDF, see [tile replay](../tools/README.md#replay-a-scalable-tsdf-tile) for camera metadata and offline fusion.

The fused median uses Warp by default on NVIDIA CUDA devices with compute
capability 8.6 or newer. The Warp wheel uses CUDA 12.9 and requires a
compatible NVIDIA driver. The first launch may compile the kernel. CPU, HIP,
older compute capabilities, and quartile diagnostics use Torch. The Warp
kernel was exercised on compute capabilities 8.6 and 12.0; other supported
devices have not all been validated. The effective median backend distinguishes
tile checkpoints.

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
`fvdb_sparse` is an optional CUDA path using NVIDIA `fvdb-core` (Linux x86_64)
for per-tile sparse TSDF fusion and sparse Marching Cubes on a shared normalized
voxel lattice; it requires `fvdb-core` matching the installed PyTorch/CUDA
build.
`shared_grid` is an experimental diagnostic for inspecting tile seams and may
use substantially more host RAM, so ensure sufficient memory before running
it.

fVDB-only options belong under `tsdf.fvdb_sparse`:

```yaml
pipelines:
  reconstruction:
    tsdf:
      backend: fvdb_sparse
      fvdb_sparse:
        weight_threshold: 0.0
        vram_budget_mib: 4096
```

Invalid depth pixels (`depth == 0`) are passed with zero weight, and voxels
with `weight <= weight_threshold` are excluded before Marching Cubes.
`fvdb_sparse` checkpoints are tied to their settings and `fvdb-core` version.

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
spans `2 * truncation_voxels * voxel_size`). The default is `4.0`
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
- **Maximum (`15.0` voxels, `fvdb_sparse` only):** `fvdb-core` 0.3.0 caps
  surface-band dilation at `< 16` voxels (`MAX_PAD_VOXELS = 16`). Validation
  rejects values above `15.0` for `fvdb_sparse`.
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
