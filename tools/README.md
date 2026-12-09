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

# Direct Gaussian field trial

`gaussian_field_trial.py` is an experimental CPU prototype that extracts
meshes from an opacity-weighted Gaussian sum and a six-direction effective
opacity approximation. It selects the most populated 5-unit cell and evaluates
a 10 x 10 x 5-unit crop on a 0.1-unit sparse voxel grid. Each grid point uses
up to 24 nearest Gaussian centers. The six-direction field approximates the
GOF ray-opacity definition and does not use training camera poses.

Pass a real Gaussian PLY, an output directory, and a stable scene name. The
script writes PLY meshes for the tested levels plus JSON metrics and a
content-settings hash. `--bounds` can specify an explicit crop as six values
`min_x min_y min_z max_x max_y max_z`.

```bash
uv run python tools/gaussian_field_trial.py \
  "/path/to/scene_crop.ply" /path/to/results scene-name
```

This prototype supports method exploration. Its local-neighbourhood and
axis-view approximations should be recorded when interpreting comparisons.
