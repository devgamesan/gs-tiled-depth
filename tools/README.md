# Compare collider quality

[`compare_mesh_quality.py`](compare_mesh_quality.py) compares two mesh files using fixed camera
views and area-weighted surface samples. It reports silhouette overlap, depth
error, bidirectional surface distance percentiles, normal angle error, edge
topology, self-intersections, and final face count. Distances and voxel
thresholds in the report are in meters.

Pass `--skip-self-intersection-check` to omit the potentially expensive
self-intersection check. The report sets `self_intersection_checked` to
`false` and the self-intersection results to `null`; other topology counts are
still reported.

USD inputs use their `metersPerUnit` stage metadata. Pass
`--meters-per-unit` to apply an explicit scale to both inputs, or to scale
formats without USD metadata. When no explicit scale is given, non-USD inputs
are treated as meters. Camera positions and `--voxel-size` use the `before`
mesh's input units and are converted using that mesh's scale.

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
From the repository root, with that commit available locally, run:

```bash
trial_dir=$(mktemp -d)
git show d5cca592e57ec43bdd817508b6cdfbf63bf222498a6d88cf27144969f7eb6d40:tools/trial_floor.py > "$trial_dir/trial_floor.py"
export PYTHONPATH="$trial_dir${PYTHONPATH:+:$PYTHONPATH}"
export OPENBLAS_NUM_THREADS=1
uv run python tools/floor_probes.py
source_mesh=/path/to/trogir/fixed.usdc
out=$(mktemp -d)
for method in fixed plane field report; do
    uv run python tools/compare_floor.py "$source_mesh" "$out" "$method" || break
done
```

Use a fresh output directory per input. The first three processes print elapsed
correction time (excluding USD load and disk output) and Linux peak RSS through
correction, including input loading. Allow space for two float32 point arrays and
the guide grid. The report prints JSON and writes `comparison.png`. The area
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
`tile_simplification_25` sample and tile indices from the `tiles` list in a
full reconstruction report. Choose adjacent tiles for a seam or one tile for
an interior feature. Use a new output directory per selection.

```bash
uv run python tools/capture_stages.py scene.ply \
  pipeline_config.outdoor.tile_simplification_25.sample.yaml diagnostics \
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
