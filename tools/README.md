# Compare collider quality

[`compare_mesh_quality.py`](compare_mesh_quality.py) compares two mesh files using fixed camera
views and area-weighted surface samples. It reports silhouette overlap, depth
error, bidirectional surface distance percentiles, normal angle error, edge
topology, self-intersections, and final face count. Distances and voxel
thresholds in the report are in meters.

See the [mesh quality metrics guide](../docs/mesh-quality-metrics.md) for the
meaning and interpretation of each reported metric, with illustrations.

Pass `--skip-self-intersection-check` to omit the potentially expensive
self-intersection check. The report sets `self_intersection_checked` to
`false` and the self-intersection results to `null`; other topology counts are
still reported.

USD inputs use their `metersPerUnit` stage metadata. Pass
`--meters-per-unit` to apply an explicit scale to both inputs, or to scale
formats without USD metadata. When no explicit scale is given, non-USD inputs
are treated as meters. Camera positions and `--voxel-size` use the `before`
mesh's input units and are converted using that mesh's scale.

Save the following as `camera-metrics.json`. Replace the example coordinates
with views of your scene. Each view uses an `eye` and `target` in the before
mesh's input coordinates. The camera uses Y as its up reference. Choose a
nonzero viewing direction with a component along X or Z.

```json
{
  "views": {
    "west_closeup": {"eye": [-3, 1.6, 2], "target": [0, 0.8, 0]},
    "central_closeup": {"eye": [0, 1.6, 3], "target": [0, 0.8, 0]},
    "ground_closeup": {"eye": [1, 0.6, 2], "target": [0, 0, 0]}
  }
}
```

```bash
uv run python tools/compare_mesh_quality.py before.usdc after.usdc \
  camera-metrics.json quality-results --voxel-size 0.04
uv run python tools/compare_mesh_quality.py before.usdc after.usdc \
  camera-metrics.json quality-results --voxel-size 0.04 \
  --skip-self-intersection-check
uv run python tools/compare_mesh_quality.py before.ply after.ply \
  camera-metrics.json quality-results --meters-per-unit 0.01 --voxel-size 4
```

Run the deterministic synthetic benchmark to check detection of a missing thin
column, a collapsed stair, a cracked seam, and a snagging protrusion. It writes
`quality_benchmark.json` and returns a failing exit status if any expected
regression goes undetected.

```bash
uv run python tools/compare_mesh_quality.py benchmark benchmark-results
```

The benchmark uses 0.1 m voxels and 10,000 fixed-seed samples per feature by
default. Surface retention means the fraction of reference feature samples
within half a voxel of the candidate mesh. Collision probes include finite
raycasts and swept spheres and capsules along paths that cross the synthetic
defects.

## Compare floor correction on fixed replays

Use the Y-up, meter-scale `fixed.usdc` replays from PR #88 (0.05 m spacing,
triangles at `/MeshAsset/Mesh`). These research tools run independently of the
reconstruction CLI. They use the experimental height field from a pinned revision.
The `sed` step selects the shared horizontal height search through the remaining
ceiling option. The experiment filters upward-facing samples itself.
From the repository root, with that commit available locally, run:

```bash
trial_dir=$(mktemp -d)
git show d5cca592e57ec43bdd817508b6cdfbf63bf222498a6d88cf27144969f7eb6d40:tools/trial_floor.py | sed 's/\["floor"\]/["ceiling"]/' > "$trial_dir/trial_floor.py"
export PYTHONPATH="$trial_dir${PYTHONPATH:+:$PYTHONPATH}"
export OPENBLAS_NUM_THREADS=1
uv run python tools/floor_probes.py
source_mesh=/path/to/trogir/fixed.usdc
out=$(mktemp -d)
for method in fixed field replace report; do
    uv run python tools/compare_floor.py "$source_mesh" "$out" "$method" || break
done
```

Use a fresh output directory per input. The first three processes print elapsed
correction time (excluding USD load and disk output) and Linux peak RSS through
correction, including input loading. Allow space for two float32 point arrays and
the guide grid. The report prints JSON and writes `comparison.png`. The replacement run stores its own connectivity and projected-area metrics. The report includes missing-ray fractions and absolute neighboring height differences within each usable square (including real steps and grades). For unchanged connectivity the area
counts each original triangle touching a displaced vertex once. The face audit
uses an area threshold of 1e-12 square meters and flags nonpositive normal dot
products separately from new degeneracies.

Downward rays sample the height field's supported interior at 5 cm spacing,
within 16 cm of the guide. Each 1 m square needs 90% common hits. The two P95
values measure absolute vertical residuals from each result's local fit and
from the original fit. They describe that shared subset only. The feature probes
use exact geometric meshes to expose changes in small structures independently
of the replay measurements.

## Diagnose reconstruction stages

Run from the repository root on a CUDA host. Use a real Y-up PLY, a
`scene-config.yaml` based on the indoor or outdoor sample with the
[25% tile simplification settings](../docs/configuration.md#simplify-tiles-before-stitching), and tile
indices from the `tiles` list in a full reconstruction report. Choose adjacent
tiles for a seam or one tile for an interior feature. Use a new output
directory per selection.

```bash
uv run python tools/capture_stages.py scene.ply \
  scene-config.yaml diagnostics \
  --tile 2,3 --tile 3,3
uv run python tools/compare_stages.py diagnostics --center 0 1 0 --radius 0.5
```

Replace the example center and radius with a feature location and scale in
source coordinates. Keep the feature away from the outer cut planes. Capture
keeps the full input for normalization, grid placement and Gaussian selection.
Only the chosen tiles participate in welding and postprocessing, which can
change component sizes and plane detection relative to a whole scene.

Capture runs the four combinations of tile and final simplification, each
other postprocess in isolation, and the unchanged sample. Use repeatable
`--case` arguments to run a subset. Comparison requires `baseline`. Each case
creates a fresh work directory, configuration, stage PLYs, final USDC, profile
and `report.json` with file order, hashes and Git revision. Empty tile stages
have a null file. Profile memory includes diagnostic I/O and can miss short
peaks. First use may compile CUDA code.

Comparison saves camera matrices and Gaussian expected depths in `views.npz`.
Three held-out views use a 256-pixel square sensor with 256-pixel focal length
at twice the radius, covering depths from one to three radii. Gaussian clipping
uses splat centers, so interpret slab boundaries with care. The PNGs show
agreement in white, missing mesh in red, extra mesh in cyan and depth differences
above one voxel in yellow. These views measure agreement with the source splats,
not ground-truth geometry.

Each `metrics.json` contains the following measurements in input units.

- Cleaning lists removed component areas and world bounds. Hole filling lists
  added area and triangle centers. Inspect these locations in the source views
  to distinguish real openings from gaps.
- Smoothing and plane correction report P95 and maximum vertex displacement,
  nonpositive normal alignment and new degeneracies (area at most 1e-12).
  Keep plane merging disabled for corresponding-face comparisons.
- Export checks the reopened USD axis, units, connectivity, world bounds and
  up to 4,096 evenly spaced vertex indices against the final captured PLY.
  Position tolerance is twice float32 epsilon times the largest absolute
  coordinate, with a minimum scale of one.
- `held_out` pools pixels across the three feature views. `views` separates them.
  Coverage is the fraction of valid reference pixels with a mesh hit within
  one voxel in depth. IoU compares hit masks. Depth P95 uses common hits.
  Undefined ratios and percentiles are null.
- `previous` and `baseline` compare against the preceding stage and the
  unsimplified welded mesh. Forward and reverse arrays give P50, P95 and P99
  distances from 20,000 area-weighted surface samples per direction.
  Retention is the face count divided by the preceding count.
- Components use vertex connectivity. Total open length includes crop edges.
  Feature open length counts boundary edges with midpoints inside a cube of
  half-width `radius` around the center. Before welding, tile meshes are
  concatenated with separate vertices. Extraction includes overlapping halos,
  so a drop in area or faces at clipping alone does not establish feature loss.

## Audit Gaussian selection and camera coverage

Run the CPU audit on a real PLY and an unanchored sample configuration with
square views and vertical tiling settings. Supply a feature cube in input
coordinates (center and half-width). Use a cube around a thin structure to
measure how many of its nearby centers the filters reject.

```bash
OPENBLAS_NUM_THREADS=1 uv run python tools/check_gaussians.py \
  /path/to/scene.ply pipeline_config.outdoor.sample.yaml audit.json \
  --center 5.03 -0.46 -13.45 --radius 0.48
```

- Input errors and float32 spacing are in voxels. A zero cast error for a
  float32 file says nothing about rounding before the file was written.
  Infinite opacity logits are valid. NaN logits, non-finite scales and
  unusable quaternions stop the audit.
- Both grids use the original unfiltered bounds. The audit counts the tile
  intervals intersected by each support box and verifies bucket membership
  against the [selection thresholds](../docs/configuration.md#divide-a-tall-scene-into-vertical-tiles).
- Each tile reports candidate-view pairs where the support box extends
  beyond any image or depth plane, the subset crossing depth limits, and
  candidates never fully inside a view. These conservative box tests do
  not measure occlusion or establish visible feature loss. Sampling is
  focal length times voxel size divided by center depth, with per-view
  percentiles averaged over the camera rig.
- Filter counts are rejections relative to the unfiltered input, including
  centers inside the cube and a large planar proxy (at least two scales
  of four voxels or more and one of at most one voxel). To compare meshes,
  run `capture_stages.py --case baseline` in fresh directories with the same
  tiles and separate YAML copies enabling each rule alone and together.
  Check retained bounds before attributing changes to individual splats,
  since filtering can shift the grid.

## Replay a scalable TSDF tile

Set `pipelines.reconstruction.virtual_depth.save_maps` to `true` and use a
fresh work directory and output name with `open3d_scalable`. Capture rejects
an existing artifact directory or a reused mesh checkpoint, since a checkpoint
does not contain the rendered depth frames. Keep each tile's completed
`params.npz` and numbered `view_*.npz` together. Tiles with no render candidates
have no depth archive.

The versioned metadata records the configured view count (`views`), completed
frame count (`actual_views`) and initial orbit count (`orbit_views`). The
remaining frames are NBV interior views. Both replay tools require this metadata
and the exact contiguous set of frames. An interrupted capture or an older
unversioned archive cannot establish completeness. Recapture with a fresh work
directory and output name. Earlier fixed-orbit results are not invalidated by
this change.

```bash
uv run python tools/replay_depth.py scene_artifacts/tile_5_5 pipeline_config.outdoor.sample.yaml tile.usdc --truncation 3
```

Use the original config for export settings. The tool integrates masked
camera-Z depths in view order, using each frame's saved pose, intrinsics and
clip range, and the normalized voxel length. Mixed orbit/interior fields of
view are supported. Omit `--truncation` to reuse the captured band in voxels.
Output is the extracted mesh in input coordinates before clipping or
simplification. Neighboring tiles overlap. No PLY or GPU is needed for replay.

## Inspect frozen reference regions

Use the original Y-up Gaussian crop matching the reference JSON's
`input_sha256` (check with `sha256sum`). Capture baseline and production
with `capture_stages.py` and a `scene-config.yaml` prepared as described in
[Diagnose reconstruction stages](#diagnose-reconstruction-stages).

| Reference | Sample | Tile arguments |
| --- | --- | --- |
| tucson | indoor | `--tile 2,4,0 --tile 3,4,0` |
| trogir | outdoor | `--tile 6,5` |
| muggia | outdoor | `--tile 14,5` |

For example, from the repository root:

```bash
uv run python tools/capture_stages.py "$PLY" scene-config.yaml results --tile 14,5 --case baseline --case production
for variant in baseline production; do
  uv run python tools/reference_overlay.py tools/references/muggia.json \
    "results/$variant/mesh.usdc" "results/$variant/overlay.usda"
done
```

Keep the USDA beside its referenced USDC. The PNG shows three orthographic
wireframe projections with identical framing for the same annotations.
Red boxes indicate expected surface intersections, green indicates expected
empty space, amber is unknown and blue marks probe paths. Read the evidence
and uncertainty before using a label. Unannotated space is unknown.
Coordinates are source XYZ units. The USD scale of 1 does not establish
surveyed dimensions. Overlay checks verify round trips, not physical accuracy.

These annotations are derived from crops of Paolo Tosolini's
[Tucson Military Vehicle Museum, Arizona](https://superspl.at/scene/e15bf2d0),
[Main square in Trogir, Croatia](https://superspl.at/scene/89f82474) and
[Get lost in the alleys of historical Muggia, Italy](https://superspl.at/scene/44a2f8cc)
under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
The source scenes are not included.

## Measure local surface differences

Capture three fresh baseline/production pairs for Tucson and Trogir using
the tiles and samples above. Use one output directory per pair, for example
`captures/tucson/run-01`, with both cases below it. Number runs 01 through 03.
Supply the frozen Gaussian views used to annotate each scene at
`views/<scene>/run-01/views.npz`. Their SHA-256 must match the reference JSON.
Use the archived arrays from #119.
Regenerating views on different hardware may change the hash.

```bash
uv run python tools/measure_surfaces.py captures views
```

Read `captures/RESULTS.md` for paired medians, `metrics.json` for individual
measurements and `comparisons/` for height, signed residual and X-Y profiles.
Each column uses the same scale. Black marks the Tucson seam. The tool checks
the reopened export against the last captured mesh before comparing it
with the stitched stage, which precedes postprocessing.

Only the Tucson seam patch and Trogir floor are scored. Whole 0.0125 u cells
inside each XZ box require a back-projected Gaussian sample inside the XYZ
box. Downward rays use the annotated probe's Y interval. A miss contributes
one cell to the projected missing area in u². This includes partial gaps
and does not establish a physical hole. Check `box_hits` for first hits
inside the narrower source box. Unobserved cells and other annotations
are excluded. Tucson's elevated surface is not a verified floor.

Fit Y against X and Z independently per mesh on cells hit by all stages
and runs. Report vertical RMS and absolute P95 in u, RMS acute face-normal
angle to the plane in degrees and P95 absolute height jump in u between
adjacent seam columns after removing the fitted trend with separate side
intercepts. Null means insufficient support or no applicable feature.
Neither patch has a verified ramp or steps. For separately annotated
profiles, pass one mask per plane to `surface_stats.stats` for slope and
use `step_dimensions(distance, height, centers)` for median rises and
interior widths between half-height crossings.

A direction requires three paired differences beyond the larger of the
baseline range and the precision floor (two float32 epsilons times 80 u
for these scene bounds, 0.1 degree or one cell). This compares fixed mesh
samples only. Localization uncertainty of at least 0.05 u limits physical
interpretation. Inspect coverage and support before interpreting residuals.

## Measure occupancy and clearance

Probe the frozen #120 occupied and free regions and paths on captured
final meshes. Capture three fresh baseline/production pairs per scene
with `capture_stages.py` using the tiles and samples from the reference
inspection section. Use one output directory per pair, for example
`captures/tucson/run-01`, with both cases below it, and supply the frozen
Gaussian views at `views/<scene>/views.npz`. Their SHA-256 must match the
reference JSON. Use the archived arrays from #119 and #120.

```bash
uv run python tools/measure_occupancy.py captures views
```

Read `captures/RESULTS.md` for paired medians with denominators,
`metrics.json` for individual measurements and `reference_overlay.py`
for annotated views of the reopened exports.

Occupied regions are scored with downward column probes over the whole
0.0125 u cells that a back-projected frozen view observes inside the
region box, using the union of the region box Y interval and the frozen
probe path Y interval. Narrow annotation boxes alone can sit beside the
surface, so hits within the wider band count as retained and separate
box hits count hits inside the region box Y only. A region whose probe
path is horizontal marks a vertical face that downward columns cannot
see; path rows carry its measurement. Report misses over observed cells
with retention and the projected gap area in u², plus 4-connected gap
clusters and their largest area. A miss is a missing-surface candidate;
unobserved space is undetermined because an opening and a missing wall
surface look the same without source evidence. No reference contains a
verified wall, so wall gaps stay unknown. Free regions are scored with
downward column probes over every whole cell in the region box
regardless of view coverage. Any hit in the region Y interval is a
false hit. Each false hit is classified through its face-connected
component: a component fully contained in the region box is a debris
candidate and one extending outside is an obstacle candidate. These are
candidate labels from component extent, not physical anchoring. Paths
are finite segment probes scored per segment against the annotated
expectation, with segment count as denominator. A clear path also
reports the minimum swept-sphere clearance at one voxel radius.
Reported clearance is sampled at half-radius spacing and can exceed the
true minimum by up to a quarter radius. A path is blocked when a
segment hits or the clearance drops to zero or below; confirmed
blockage of a clear annotation fails the #119 gate, while measured
misses on real meshes are reported as findings because occupied boxes
only prove a surface, not a solid.

A direction requires three paired differences beyond the larger of the
baseline range and the precision floor (one count for probes and
segments, two float32 epsilons times 80 u for clearance). Run counts
other than three are reported without a verdict. Localization
uncertainty of at least 0.05 u limits physical interpretation.

## Characterize retention across spatial scales

Score the frozen #120 features on captured meshes at nominal 1, 2, 5, 10,
20, 50 and 100 cm scales with `measure_scales.py`. Inputs are the same
captures and frozen views as the occupancy section (three runs per scene,
`baseline` and `production` below each). Unlike the other measurement
tools, pass a separate output directory so the stored capture results are
not overwritten. The tool reads meshes and reports only; no GPU is used.

```bash
uv run python tools/measure_scales.py captures views results
```

Read `results/RESULTS.md` for the per-scene scale matrix and
`results/metrics.json` for per-run measurements. Scales are interpreted as
source units under the working assumption 1 u = 1 m. The evidence is
circumstantial: the Muggia stair profile measures rises of 0.157-0.211 u
and runs of 0.25-0.32 u, which match standard stair dimensions only under
that assumption, and no scene is surveyed. The cm labels inherit that
uncertainty.

Each feature is evaluated at scales up to its annotated size. Occupied
regions are retained at scale s when hits are present and every observed
cell lies within s/2 of a hit; they are lost when hits are absent or
support sits further away. Free regions are spurious at s when a false
component of extent at least s exists, and retained otherwise. Hit paths
must hit every segment. Clear paths take a swept sphere of diameter s
(radius s/2) per scale: C passes, B blocked, bounded by the largest
annotated free region because wider spheres exceed the annotated corridor.
Muggia stair rises compare adjacent level surface medians against the
frozen profile within max(0.05 u, s/2), and the flight row carries the
total rise for the 100 cm column. Surface patches are retained at s when
the residual P95 stays within s/2 and, at the Tucson seam, the jump stays
below s.

Verdicts pair baseline and production as letter pairs, with ? for split
runs and an em dash for scales beyond the feature size. Two floor rules produce
unverified cells: grid probes cannot prove claims below 2 grid cells
(2.5 cm) because a feature that small can sit between the 1.25 cm ray
centers, and rise agreement below 10 cm is hidden by the 0.05 u source
localization floor. This separates sampling resolution from demonstrated
accuracy: paired measurement precision is about 1.9e-5 u, so reported
residuals are far more accurate than the smallest scale the grid can
prove. Scales below the 0.05 u reconstruction voxel describe artifacts the
pipeline does not produce deliberately. The report also summarizes
per-capture elapsed time and CPU/GPU peaks from the stored run reports,
plus the tool's own CPU runtime.

### Inspect an X seam

Run `uv run python tools/measure_seams.py CAPTURE_CASE X` on a case directory
from `capture_stages.py`. Supply the interface X coordinate in source units.
The JSON includes the reloaded export. Interface edges are open edges with both
ends on the plane (within 0.0001 voxel). Before stitching each side is counted
independently. The band includes open edges with midpoints within one voxel.
T-junction candidates are boundary vertices inside another interface edge.
Opposing pairs have negatively aligned incident normals within a quarter voxel.
Vertex distance is the P95 nearest-vertex distance from the previous stage's
band boundary, so it also reflects vertex removal. Use the same X for a shifted
grid to check the original location, then repeat at the moved interface.

## Diagnose opacity depth spread

Use a median reconstruction with saved virtual depth maps. Replaying the original
PLY on CUDA is necessary because a median map alone cannot recover quartiles.
Supply the matching configuration, report and tile directory. The last arguments
are saved camera indices. Capture stops before integration and requires a new
output directory.

```bash
tile=mesh_artifacts/tile_0_0
uv run python tools/capture_opacity_quantiles.py scene.ply config.yaml report.json \
  "$tile" captures/scene-a 0 3 6 9 12 15 18 21
for i in 001 004 007 013 016 019; do
  cp "$tile/view_$i.npz" "captures/scene-a/ref_$i.npz"
done
```

Repeat for a different scene with its own references, then run

```bash
uv run python tools/eval_opacity_quantiles.py captures/scene-a captures/scene-b
```

Use distinct reference poses from the same tile in normalized coordinates.
The evaluator treats agreement with any reference as support. It counts an
error only when a farther surface contradicts the sample and no reference
agrees within the tolerance. Occlusion alone stays unknown. These same-model
comparisons are proxies for depth errors. Thin features and planes are inferred
from local depth neighborhoods.

Each scene is evaluated using cutoffs fitted on the other scenes. The tool
prints distribution percentiles, precision, recall, F1 and false positives on
supported thin features, and writes matched overlays to each capture directory.
Spread is (D75 − D25) in normalized voxel units. No diagnostic changes fusion.

## Benchmark opacity-median implementations

On a supported NVIDIA CUDA device, capture views
from a real PLY using a median-depth configuration with `open3d_scalable` TSDF.
The capture directory must be new. Pass the matching reconstruction report to
limit the scan to its densest tile.

```bash
uv sync --locked
uv run python tools/benchmark_opacity_median.py capture \
  scene.ply config.yaml captures/median --reference-report report.json
uv run python tools/benchmark_opacity_median.py replay \
  captures/median --repeats 5
```

Replay uses the same gsplat metadata and final opacity for both implementations.
It records selected-depth and mask comparisons, synchronized warm and first-call
timings, and PyTorch peak allocations in `replay.json`. The optional
`--budget-mib`, `--resident-mib`, and `--headroom-mib` flags constrain the
PyTorch allocator during replay. Observe total VRAM separately to include
allocations outside that allocator.
