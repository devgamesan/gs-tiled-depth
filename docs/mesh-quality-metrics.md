# Mesh quality metrics

[`tools/compare_mesh_quality.py`](../tools/compare_mesh_quality.py) compares
two meshes in fixed camera views and by sampling their surfaces. Its report
describes differences between the supplied `before` and `after` files. It does
not establish that either mesh agrees with ground-truth geometry.

The script reads camera poses from the supplied JSON file and evaluates three
named views independently: `west_closeup`, `central_closeup`, and
`ground_closeup`. Each view uses a 960 × 720 image and a 60° vertical field of
view. The results are not pooled across views. See each illustration below for
the geometric quantity used by the corresponding fields.

The comparison cameras use world Y as their up reference for every mesh.
Choose distinct `eye` and `target` positions with a viewing direction that
is not parallel to Y. See the [camera setup](../tools/README.md#compare-collider-quality)
for the JSON format.

## View-based measurements

### Silhouette IoU

![Silhouette IoU compares the intersection and union of the two hit masks.](mesh-quality-metrics/silhouette-iou.svg)

For each view, a pixel is a hit when its ray intersects a mesh. `silhouette_iou`
is the number of pixels hit by both meshes divided by the number hit by either
mesh. A larger value means more similar projected coverage. If neither mesh
has any hit pixels, the value is defined as 1.0. `silhouette_pass` checks
whether the value is at least 0.99.

IoU ignores how far apart two surfaces are along a ray. It can be high even
when common pixels have large depth errors, and it can be low because of a
small projected feature. Read it together with depth and surface measurements.

### Absolute depth error

![Absolute depth error is the absolute distance between the two hit depths on a common pixel.](mesh-quality-metrics/depth-error.svg)

The comparison measures distance from the camera along each normalized ray.
On pixels where both meshes have a hit, the report computes the absolute
difference between those distances. Reconstruction depth maps instead store
camera Z, the distance projected onto the camera's forward axis.
For each view it reports `depth_abs_error_median`, `depth_abs_error_p90`, and
`depth_abs_error_p95`, in meters. Smaller values mean closer depths.
`depth_p95_pass` checks whether P95 is at most `voxel_size_m`.

Depth errors exclude pixels hit by only one mesh. A missing or extra silhouette
region can therefore leave the depth percentiles looking good. When there are
no common hit pixels, the percentiles are `null` and `depth_p95_pass` is false.

### Common pixels within one voxel

![The fraction counts common hit pixels whose absolute depth difference is no greater than one voxel.](mesh-quality-metrics/common-within-voxel.svg)

`fraction_common_within_one_voxel` is the fraction of common-hit pixels whose
absolute depth difference is at most `voxel_size_m`. Larger is better. It
shares the same common-hit limitation as depth percentiles and is `null` when
there are no common-hit pixels.

## Sampled-surface measurements

The script draws 100,000 area-weighted points from each mesh surface using
seed 42. It finds each point's closest point on the other mesh. These samples
are deterministic for the same mesh and sampling implementation, but they are
still a finite sample: small features can be missed, and the denser or larger
surface areas contribute more samples.

### Before-to-after surface distance

![Each sampled point on the before mesh is measured to its closest point on the after mesh.](mesh-quality-metrics/before-to-after.svg)

`before_to_after_median_m`, `before_to_after_p95_m`, and
`before_to_after_p99_m` summarize distances from samples on `before` to the
closest points on `after`. Smaller is better. A large value can indicate a
region of the before surface that is absent or displaced in after.

### After-to-before surface distance

![Each sampled point on the after mesh is measured to its closest point on the before mesh.](mesh-quality-metrics/after-to-before.svg)

`after_to_before_median_m`, `after_to_before_p95_m`, and
`after_to_before_p99_m` summarize distances from samples on `after` to the
closest points on `before`. Smaller is better. A large value can reveal added
or displaced surface that the reverse direction does not expose.

### Symmetric surface distance

![The symmetric distribution combines both directions of sampled surface distance.](mesh-quality-metrics/symmetric-distance.svg)

`symmetric_median_m`, `symmetric_p95_m`, and `symmetric_p99_m` are percentiles
of the concatenated before-to-after and after-to-before sample distances.
Smaller is better. The symmetric values summarize both directions, while the
directional values help locate which mesh contains the unmatched surface.

### Symmetric fraction within one voxel

![The fraction counts samples in both directions whose closest-point distance is at most one voxel.](mesh-quality-metrics/symmetric-within-voxel.svg)

`symmetric_fraction_within_one_voxel` is the share of the combined samples
whose closest-point distance is at most `voxel_size_m`. Larger is better. Like
the percentiles, it depends on area-weighted sampling and does not guarantee
that every small feature is represented.

### Normal-angle error

![Normal-angle error is the angle between a sampled face normal and the closest face normal on the other mesh.](mesh-quality-metrics/normal-angle.svg)

`symmetric_angle_median_degrees`, `symmetric_angle_p95_degrees`, and
`symmetric_angle_p99_degrees` summarize the angle between each sampled face
normal and the closest face normal on the other mesh, in both directions.
Smaller angles mean more aligned surface orientation. The implementation uses
the absolute dot product, so opposite normal directions count as aligned and
the angle does not measure winding consistency. Similar normals can also occur
on surfaces that are far apart, so consider distance values too.

## Topology and complexity

Topology counts are computed separately for each input mesh. They describe
connectivity and intersections, not geometric agreement between the meshes.

### Boundary edges

![A boundary edge belongs to exactly one triangle.](mesh-quality-metrics/boundary-edges.svg)

`topology.before.boundary_edges` and `topology.after.boundary_edges` count
unique edges incident to exactly one triangle. Fewer is often preferable for a
closed solid, but open boundaries can be intentional (for example, a surface
sheet or a cropped mesh). Interpret the count in the context of the intended
mesh.

### Non-manifold edges

![A non-manifold edge is incident to more than two triangles.](mesh-quality-metrics/non-manifold-edges.svg)

`topology.before.non_manifold_edges` and
`topology.after.non_manifold_edges` count unique edges incident to more than
two triangles. Fewer is generally preferable for a conventional two-manifold
surface. The count does not say where defects occur or how much surface they
affect.

### Self-intersections

![A self-intersection occurs where non-adjacent triangles cross.](mesh-quality-metrics/self-intersections.svg)

`topology.before.self_intersecting` and `topology.after.self_intersecting`
are booleans indicating whether each mesh has a self-intersection. `false` is
preferable. With `--skip-self-intersection-check`,
`self_intersection_checked` is `false` and both result fields are `null`;
`null` means the check was skipped, not that the mesh passed. This check can be
expensive.

### Final face count

![Final face count is the number of triangles in the after mesh.](mesh-quality-metrics/final-face-count.svg)

`topology.final_face_count` is the number of triangles in the `after` mesh.
It is a complexity measure, not a quality score: fewer faces can reduce storage
and processing cost, but a lower count alone does not show that important
geometry was preserved. The input summaries also report each mesh's
`vertex_count` and `face_count`.

## Units and comparison context

All measured coordinates are converted to meters before comparison. USD inputs
use their `metersPerUnit` metadata unless `--meters-per-unit` is supplied;
non-USD inputs default to meters. An explicit override scales both meshes.
Camera positions and `--voxel-size` are interpreted in the `before` mesh's
input units. Thus `voxel_size` is the supplied value,
`voxel_size_m` is that value converted using the before mesh scale, and all
reported surface/depth distances use meters. Normal angles use degrees.

The JSON also includes fixed acceptance thresholds: `silhouette_iou_min` is
0.99, `depth_p95_abs_error_max_m` is one converted voxel, and
`surface_distance_p95_max_m` is half a converted voxel. These are comparison
criteria, not evidence of ground-truth accuracy. For a useful comparison, use
the same coordinate frame, suitable camera views, and a voxel threshold that
matches the scale of the differences you care about.
