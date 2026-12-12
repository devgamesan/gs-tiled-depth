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

## Replay a two-level TSDF trial

Use `adaptive_trial.py` on Linux with a CUDA GPU. This is an experimental
comparison tool. It does not change the reconstruction backend or defaults.
It holds truncation at 0.20 input units and compares fixed 0.05 cells with
0.05/0.10 cells. Only interiors of connected floor and wall patches observed
from at least three directions can use coarse cells.

Start with an empty scene directory and a fresh work directory so all views
are saved. Place the pipeline configuration at `configs/scene.yaml` next to
the scene directory. Set `virtual_depth.save_maps: true`, use at least eight
views, and set `tsdf.backend: open3d_tensor`, `voxel_size: 0.05` and
`truncation_voxels: 4`. Disable tile simplification and mesh postprocessing.

```bash
uv run gs-tiled-depth reconstruct "$PLY" --config configs/scene.yaml \
  --output scene/baseline.usdc --work-dir scene/checkpoints --profile \
  --report scene/baseline.json --device cuda:0
uv run python tools/adaptive_trial.py scene prepare
uv run python tools/adaptive_trial.py scene fixed
uv run python tools/adaptive_trial.py scene adaptive
uv run python tools/adaptive_trial.py scene evaluate
```

Check `classification.json` before running fusion. If no coarse blocks qualify,
the adaptive run stops. The replay cache stores uncompressed depth images.
Keep it with its original configuration and depth maps. Use a new directory
when changing inputs. In `resolution_map.ply`, orange marks coarse blocks
and blue marks fine blocks.

The two replay runs share core-masked depths and reserve every eighth view
for evaluation. The baseline uses all views and the normal tile pipeline.
Compare replay times separately from rendering and USD export, adding
`classification_seconds` to the adaptive cost. Peak CUDA allocation covers
PyTorch tensors. Evaluation loads the full mesh, so allow extra RAM.
The quality JSON files report held-out consistency near detected features.
Open-edge length within one fine voxel of a transition includes natural
openings. Compare both meshes at the same interfaces. Neither measure
establishes ground-truth accuracy.

### Compare detail refinement and floor correction

For a quality trial, run the baseline, `prepare` and `fixed` steps above.
Then run these commands in order:

```bash
uv run python tools/adaptive_trial.py scene detail
uv run python tools/trial_floor.py scene fixed
uv run python tools/trial_floor.py scene detail
uv run python tools/adaptive_trial.py scene quality
```

The detail run uses 0.025 cells around depth discontinuities seen from
multiple directions and 0.05 elsewhere. It retains the same physical TSDF
weighting and truncation as the fixed run. Allow extra GPU memory for the
finer boundary samples. The last command compares `fixed.usdc`,
`fixed_floor.usdc`, `detail.usdc` and `detail_floor.usdc` at the same
detail interfaces. It replaces the fixed mesh's quality report, so use a
separate directory if keeping both trials.

The floor tool works on these replay outputs. It estimates one dominant
floor band from the fixed mesh, then reuses its height field for both
meshes. It moves vertices vertically, without changing face indices.
The local fit follows gentle slopes and excludes sustained height jumps.
Small ledges, low objects and shallow channels can still be smoothed.
Inspect the result before using it. Other storeys outside the selected
height band are left alone. The reported floor P95 values are absolute
vertical residuals on supported interior vertices relative to the fitted
field, in input units. These values describe smoothing, not absolute
accuracy.
