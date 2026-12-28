"""Audit real Gaussian input, unanchored tile selection and square virtual cameras."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from gs_tiled_depth import stitched as s
from gs_tiled_depth.config import load_config
from gs_tiled_depth.gaussian_geometry import _activated_opacity
from gs_tiled_depth.plyio import _header, read_gaussian_ply
from gs_tiled_depth.virtual_depth import (
    _build_nbv_probes,
    _build_occupancy_grid,
    _los_visible_mask,
)


def summary(values):
    finite = values[np.isfinite(values)]
    return dict(
        nonfinite=values.size - finite.size,
        min_median_max=np.percentile(finite, [0, 50, 100]).tolist() if finite.size else [],
    )


def input_metrics(data, axis, voxel, center, scale, points):
    _, props, fmt, _ = _header(data.path)
    logits = data.columns["opacity"]
    scales = np.column_stack([data.columns[f"scale_{i}"] for i in range(3)])
    norms = np.linalg.norm(
        np.column_stack([data.columns[f"rot_{i}"] for i in range(4)]).astype(float), axis=1
    )
    result = dict(
        format=fmt,
        types=dict(props),
        count=data.count,
        sha256=data.source_sha256,
        minimum=data.minimum.tolist(),
        maximum=data.maximum.tolist(),
        log_scales=summary(scales),
        quaternion_norm=summary(norms),
        degenerate_quaternions=int((norms < 1e-8).sum()),
        finite_logits=summary(logits),
        nan_logits=int(np.isnan(logits).sum()),
        positive_infinity=int(np.isposinf(logits).sum()),
        negative_infinity=int(np.isneginf(logits).sum()),
    )
    if (
        result["nan_logits"]
        or result["log_scales"]["nonfinite"]
        or result["quaternion_norm"]["nonfinite"]
        or result["degenerate_quaternions"]
    ):
        raise ValueError(f"Invalid Gaussian attributes: {result}")
    errors = np.zeros(4)
    for start in range(0, data.count, 500_000):
        idx = slice(start, start + 500_000)
        xyz = data.positions_at(idx).astype(float)
        restored = points[idx].astype(np.float32).astype(float) / scale + center
        if axis == "Y":
            restored = restored[:, [0, 2, 1]] * [1, 1, -1]
        q = s._transformed_quaternions(data, idx, axis).astype(float)
        if axis == "Y":
            w, x, y, z = q.T
            q = np.column_stack([w + x, x - w, y + z, z - y]) / np.sqrt(2)
        source = (
            np.column_stack([data.columns[f"rot_{i}"][idx] for i in range(4)]).astype(float)
            / norms[idx, None]
        )
        q /= np.linalg.norm(q, axis=1, keepdims=True)
        chord = np.minimum(np.linalg.norm(q - source, axis=1), np.linalg.norm(q + source, axis=1))
        # Twice the quaternion chord bounds the displacement of a unit vector.
        errors = np.maximum(
            errors,
            [
                abs(xyz - xyz.astype(np.float32)).max(),
                np.spacing(abs(xyz).astype(np.float32)).max(),
                np.linalg.norm(restored - xyz, axis=1).max(),
                (2 * chord * 3.33 * np.exp(scales[idx].max(axis=1))).max(),
            ],
        )
    result["max_in_voxels"] = dict(
        zip(
            ("float32_cast", "float32_spacing", "restoration", "rotation_support_bound"),
            errors / voxel,
            strict=True,
        )
    )
    return result


def _clip_for_view(view_clip, default_near, default_far):
    if view_clip is None:
        return default_near, default_far
    return view_clip


def _sampling_stats(values: np.ndarray) -> dict[str, object]:
    if values.size == 0:
        return dict(count=0, p05_p50_p95=[], below_1px_fraction=None)
    return dict(
        count=int(values.size),
        p05_p50_p95=np.percentile(values, [5, 50, 95]).tolist(),
        below_1px_fraction=float((values < 1.0).mean()),
    )


def _estimate_probe_normals(probes: np.ndarray, k: int = 16, chunk_size: int = 8192) -> np.ndarray:
    """Estimate unoriented unit surface normals via local kNN PCA."""
    count = len(probes)
    normals = np.zeros((count, 3), dtype=np.float32)
    normals[:, 2] = 1.0
    if count < 4:
        return normals
    k_eff = min(k, count)
    pts = np.asarray(probes, dtype=np.float64)
    tree = cKDTree(pts)
    for start in range(0, count, chunk_size):
        stop = min(start + chunk_size, count)
        _, idx = tree.query(pts[start:stop], k=k_eff)
        if idx.ndim == 1:
            idx = idx[:, None]
        neighbors = pts[idx]
        centered = neighbors - neighbors.mean(axis=1, keepdims=True)
        cov = np.einsum("nki,nkj->nij", centered, centered)
        _, eigvecs = np.linalg.eigh(cov)
        n = eigvecs[:, :, 0]
        norms = np.linalg.norm(n, axis=1, keepdims=True)
        valid = norms[:, 0] > 1e-12
        n[valid] /= norms[valid]
        n[~valid] = (0.0, 0.0, 1.0)
        normals[start:stop] = n.astype(np.float32)
    return normals


def _core_z_stats(points: np.ndarray, lower, upper) -> dict[str, float]:
    """Summarize full vs robust (p1/p99) Z span inside a tile core relative to XY span."""
    pts = np.asarray(points, dtype=np.float64)
    if lower is not None and upper is not None:
        dim = len(lower)
        mask = np.ones(len(pts), dtype=bool)
        for axis in range(dim):
            mask &= (pts[:, axis] >= lower[axis]) & (pts[:, axis] < upper[axis])
        core_pts = pts[mask] if np.any(mask) else pts
        xy_span = float(max(upper[0] - lower[0], upper[1] - lower[1])) if dim >= 2 else 0.0
    else:
        core_pts = pts
        xy_span = (
            float(
                max(
                    core_pts[:, 0].max() - core_pts[:, 0].min(),
                    core_pts[:, 1].max() - core_pts[:, 1].min(),
                )
            )
            if len(core_pts)
            else 0.0
        )
    if len(core_pts) == 0:
        return dict(
            full_z_min=0.0,
            full_z_max=0.0,
            full_z_span=0.0,
            p01_p99_z_min=0.0,
            p01_p99_z_max=0.0,
            p01_p99_z_span=0.0,
            xy_span=xy_span,
        )
    z = core_pts[:, 2]
    z_min, z_max = float(z.min()), float(z.max())
    p01, p99 = (float(v) for v in np.percentile(z, [1, 99]))
    return dict(
        full_z_min=z_min,
        full_z_max=z_max,
        full_z_span=z_max - z_min,
        p01_p99_z_min=p01,
        p01_p99_z_max=p99,
        p01_p99_z_span=p99 - p01,
        xy_span=xy_span,
    )


def _sphere_distance_metrics(points, lower, upper, fov_degrees, camera_margin, extents=None):
    """Report bounding-sphere camera distance and the effect of distant/broad splats."""
    import math

    def _radius(pts):
        lo = pts.min(axis=0)
        hi = pts.max(axis=0)
        if lower is not None:
            dim = len(lower)
            lo[:dim] = np.minimum(lo[:dim], lower)
            hi[:dim] = np.maximum(hi[:dim], upper)
        return max(float(np.linalg.norm(hi - lo)) / 2.0, 1e-5)

    sin_half = math.sin(math.radians(fov_degrees) / 2.0)
    full_r = _radius(points)
    result = dict(
        full_radius=full_r,
        full_camera_distance=full_r * camera_margin / sin_half,
    )
    if lower is not None:
        dim = len(lower)
        in_core = np.ones(len(points), dtype=bool)
        for axis in range(dim):
            in_core &= (points[:, axis] >= lower[axis]) & (points[:, axis] < upper[axis])
        if np.any(in_core):
            core_r = _radius(points[in_core])
            result["core_only_radius"] = core_r
            result["core_only_camera_distance"] = core_r * camera_margin / sin_half
            result["distance_inflation_ratio"] = float(
                (full_r * camera_margin / sin_half) / (core_r * camera_margin / sin_half)
            )
    if extents is not None and len(points) >= 100:
        max_ext = extents.max(axis=1)
        cutoff = np.percentile(max_ext, 99.0)
        keep = max_ext <= cutoff
        if np.any(keep):
            trim_r = _radius(points[keep])
            result["drop_broadest_1pct_radius"] = trim_r
            result["drop_broadest_1pct_distance"] = trim_r * camera_margin / sin_half
    return result


def coverage(
    points,
    extents,
    lower,
    upper,
    voxel,
    depth,
    opacity=None,
    core_lower=None,
    core_upper=None,
    per_view_clips=None,
    cameras_override=None,
):
    """Test full support boxes and optional core probes against the six camera planes."""
    width, height = depth["resolution"]
    if cameras_override is None:
        cameras, focal, near, far = s._tile_cameras(
            points.astype(np.float32),
            lower,
            upper,
            depth["views"],
            depth["resolution"],
            depth["vertical_fov_degrees"],
            depth["camera_margin"],
            depth["clip_radius_factor"],
        )
    else:
        cameras, focal, near, far = cameras_override
    slope_x = width / (2 * focal)
    slope_y = height / (2 * focal)
    planes = np.array(
        [
            [1, 0, slope_x],
            [-1, 0, slope_x],
            [0, 1, slope_y],
            [0, -1, slope_y],
            [0, 0, 1],
            [0, 0, -1],
        ]
    )
    ever = np.zeros(len(points), bool)
    partial = clipped = 0
    edge_lost = 0
    spacing = []
    near_planes = []
    far_planes = []
    neg_elev_flags = []
    for idx, (c2w, view) in enumerate(cameras):
        forward = c2w[:3, 2] if c2w is not None else view[2, :3]
        # Positive forward.z means the camera looks upward from below its target.
        neg_elev_flags.append(bool(forward[2] > 0.0))
        v_near, v_far = (
            _clip_for_view(per_view_clips[idx], near, far)
            if per_view_clips is not None
            else (near, far)
        )
        near_planes.append(float(v_near))
        far_planes.append(float(v_far))
        limits = np.array([0, 0, 0, 0, v_near, -v_far])
        normals = planes @ view[:3, :3]
        margin = points @ normals.T
        margin += planes @ view[:3, 3] - limits
        z_cam = margin[:, 4] + v_near
        valid_z = z_cam > 0
        if np.any(valid_z):
            spacing.append(np.percentile(focal * voxel / z_cam[valid_z], [5, 50, 95]))
        margin -= extents @ abs(normals.T)
        outside_edge = margin[:, :4].min(axis=1) < 0
        outside_clip = margin[:, 4:].min(axis=1) < 0
        outside = outside_edge | outside_clip
        ever |= ~outside
        partial += int(outside.sum())
        edge_lost += int(outside_edge.sum())
        clipped += int(outside_clip.sum())
    neg_z_views = sum(neg_elev_flags)
    result = dict(
        candidates=len(points),
        never_fully_inside=int((~ever).sum()),
        partial_or_outside_views=partial,
        edge_outside_views=edge_lost,
        depth_clipped_views=clipped,
        near_min_max=[min(near_planes), max(near_planes)],
        far_min_max=[min(far_planes), max(far_planes)],
        mean_view_pixels_per_voxel_p05_p50_p95=np.mean(spacing, axis=0).tolist() if spacing else [],
        core_z_stats=_core_z_stats(
            points,
            lower if core_lower is None else core_lower,
            upper if core_upper is None else core_upper,
        ),
        exterior_elevation_stats=dict(
            negative_z_view_count=int(neg_z_views),
            negative_z_view_fraction=float(neg_z_views / len(cameras)) if cameras else 0.0,
            negative_z_visible_hit_fraction=None,
            non_negative_z_visible_hit_fraction=None,
        ),
    )
    if lower is not None or core_lower is not None:
        result["sphere_distance"] = _sphere_distance_metrics(
            points,
            lower,
            upper,
            depth["vertical_fov_degrees"],
            depth["camera_margin"],
            extents,
        )
    if opacity is not None:
        c_lo = lower if core_lower is None else core_lower
        c_hi = upper if core_upper is None else core_upper
        probes = _build_nbv_probes(
            points.astype(np.float32), opacity.astype(np.float32), c_lo, c_hi, voxel
        )
        if len(probes) > 0:
            occ_lo = np.minimum(points.min(axis=0), probes.min(axis=0))
            occ_hi = np.maximum(points.max(axis=0), probes.max(axis=0))
            grid, cell_size, dims, _ = _build_occupancy_grid(
                points,
                opacity,
                occ_lo,
                occ_hi,
                max(voxel * 4.0, float(np.max(occ_hi - occ_lo)) / 128.0),
            )
            vis_samples = []
            occ_samples = []
            all_samples = []
            eff_samples = []
            dist_samples = []
            angle_samples = []
            probe_normals = _estimate_probe_normals(probes)
            visible_counts = np.zeros(len(probes), dtype=np.int32)
            good_counts = np.zeros(len(probes), dtype=np.int32)
            near_normal_hr_counts = np.zeros(len(probes), dtype=np.int32)
            neg_z_vis_hits = 0
            non_neg_z_vis_hits = 0
            probe_edge_outside = 0
            probe_clipped = 0
            probe_ever = np.zeros(len(probes), dtype=bool)
            for idx, (c2w, view) in enumerate(cameras):
                v_near, v_far = (
                    _clip_for_view(per_view_clips[idx], near, far)
                    if per_view_clips is not None
                    else (near, far)
                )
                limits = np.array([0, 0, 0, 0, v_near, -v_far])
                normals = planes @ view[:3, :3]
                margin = probes @ normals.T + planes @ view[:3, 3] - limits
                z_cam = margin[:, 4] + v_near
                edge_ok = margin[:, :4].min(axis=1) >= 0
                clip_ok = margin[:, 4:].min(axis=1) >= 0
                inside = edge_ok & clip_ok
                probe_ever |= inside
                probe_edge_outside += int((~edge_ok).sum())
                probe_clipped += int((~clip_ok).sum())
                if np.any(inside):
                    cam_origin = (
                        c2w[:3, 3].astype(np.float32)
                        if c2w is not None
                        else (-view[:3, :3].T @ view[:3, 3]).astype(np.float32)
                    )
                    in_idx = np.nonzero(inside)[0]
                    in_probes = probes[in_idx]
                    ppv = focal * voxel / z_cam[in_idx]
                    vis = _los_visible_mask(
                        cam_origin,
                        in_probes - cam_origin,
                        grid,
                        occ_lo,
                        cell_size,
                        dims,
                    )
                    all_samples.append(ppv)
                    if np.any(vis):
                        vis_idx = in_idx[vis]
                        vis_ppv = ppv[vis]
                        vis_samples.append(vis_ppv)
                        ray = cam_origin - probes[vis_idx]
                        ray_dist = np.linalg.norm(ray, axis=1)
                        ray_dir = ray / np.maximum(ray_dist[:, None], 1e-8)
                        cos_theta = np.clip(
                            np.abs(np.einsum("ij,ij->i", ray_dir, probe_normals[vis_idx])),
                            0.0,
                            1.0,
                        )
                        theta_deg = np.degrees(np.arccos(cos_theta))
                        eff_ppv = vis_ppv * cos_theta
                        eff_samples.append(eff_ppv)
                        dist_samples.append(ray_dist)
                        angle_samples.append(theta_deg)
                        visible_counts[vis_idx] += 1
                        good_mask = (vis_ppv >= 1.0) & (cos_theta >= 0.5)
                        hr_nn_mask = (vis_ppv >= 1.0) & (cos_theta >= 0.70710678)
                        good_counts[vis_idx[good_mask]] += 1
                        near_normal_hr_counts[vis_idx[hr_nn_mask]] += 1
                        if neg_elev_flags[idx]:
                            neg_z_vis_hits += int(vis.sum())
                        else:
                            non_neg_z_vis_hits += int(vis.sum())
                    if np.any(~vis):
                        occ_samples.append(ppv[~vis])
            total_vis_hits = neg_z_vis_hits + non_neg_z_vis_hits
            if total_vis_hits > 0:
                result["exterior_elevation_stats"]["negative_z_visible_hit_fraction"] = float(
                    neg_z_vis_hits / total_vis_hits
                )
                result["exterior_elevation_stats"]["non_negative_z_visible_hit_fraction"] = float(
                    non_neg_z_vis_hits / total_vis_hits
                )
            all_angles = np.concatenate(angle_samples) if angle_samples else np.empty(0)
            all_dists = np.concatenate(dist_samples) if dist_samples else np.empty(0)
            result["core_probes"] = dict(
                count=int(len(probes)),
                never_inside=int((~probe_ever).sum()),
                edge_outside_views=probe_edge_outside,
                depth_clipped_views=probe_clipped,
                all_pixels_per_voxel=_sampling_stats(
                    np.concatenate(all_samples) if all_samples else np.empty(0)
                ),
                visible_pixels_per_voxel=_sampling_stats(
                    np.concatenate(vis_samples) if vis_samples else np.empty(0)
                ),
                occluded_pixels_per_voxel=_sampling_stats(
                    np.concatenate(occ_samples) if occ_samples else np.empty(0)
                ),
                effective_pixels_per_voxel=_sampling_stats(
                    np.concatenate(eff_samples) if eff_samples else np.empty(0)
                ),
                camera_distance_p05_p50_p95=(
                    np.percentile(all_dists, [5, 50, 95]).tolist() if all_dists.size else []
                ),
                incidence_angle_deg_p05_p50_p95=(
                    np.percentile(all_angles, [5, 50, 95]).tolist() if all_angles.size else []
                ),
                grazing_fraction_gt_60deg=(
                    float((all_angles > 60.0).mean()) if all_angles.size else None
                ),
                near_normal_fraction_le_45deg=(
                    float((all_angles <= 45.0).mean()) if all_angles.size else None
                ),
                fraction_good_views_ge_1=float((good_counts >= 1).mean()),
                fraction_good_views_ge_2=float((good_counts >= 2).mean()),
                fraction_high_res_near_normal_ge_2=float((near_normal_hr_counts >= 2).mean()),
                fraction_visible_only_poor=float(
                    ((visible_counts >= 1) & (good_counts == 0)).mean()
                ),
            )
        else:
            result["core_probes"] = dict(count=0)
    return result


def audit_tiles(
    points, extents, visible, lo, hi, origin, size, overlap, voxel, depth, opacity=None
):
    dim = len(size)
    if dim == 2:
        tiles = s._tile_grid(lo, hi, size[0], voxel, None, None)
        _, buckets = s._tile_gaussian_buckets_2d(
            points[:, 0], points[:, 1], origin, size[0], overlap[0], None, extents, visible
        )
    else:
        tiles = s._tile_grid_3d(lo, hi, size[0], size[2], origin[:2], origin[2])
        _, buckets = s._tile_gaussian_buckets_3d(
            points, origin, size, overlap, None, extents, visible
        )
    # Independent oracle: count the Cartesian product of intersected slabs per
    # source row. Check every actual membership and disallow duplicates.
    keys = np.array(list(tiles))
    expected = np.zeros(len(points), dtype=np.int64)
    for start in range(0, len(points), 500_000):
        sl = slice(start, start + 500_000)
        low = np.floor((points[sl, :dim] - extents[sl, :dim] - overlap - origin) / size)
        high = np.floor((points[sl, :dim] + extents[sl, :dim] + overlap - origin) / size)
        counts = np.maximum(
            0, np.minimum(high, keys.max(axis=0)) - np.maximum(low, keys.min(axis=0)) + 1
        )
        expected[sl] = visible[sl] * counts.prod(axis=1)
    results = {}
    extra = 0
    for key in sorted(tiles.keys() & buckets.keys()):
        indices = buckets[key]
        if np.any(np.diff(indices) <= 0):
            raise ValueError("Duplicate or unordered candidate")
        lower, upper = tiles[key][:2]
        p, e = points[indices], extents[indices]
        valid = visible[indices] & (
            (p[:, :dim] + e[:, :dim] >= lower - overlap)
            & (p[:, :dim] - e[:, :dim] < upper + overlap)
        ).all(axis=1)
        extra += int((~valid).sum())
        expected[indices] -= valid
        results[",".join(map(str, key))] = coverage(
            p,
            e,
            np.maximum(lower, lo[:dim]),
            np.minimum(upper, hi[:dim]),
            voxel,
            depth,
            opacity=None if opacity is None else opacity[indices],
            core_lower=lower,
            core_upper=upper,
        )
    return dict(missing=int(expected.clip(min=0).sum()), extra=extra, tiles=results)


def filters(data, config, voxel, center, radius):
    scales = np.sort(np.column_stack([data.columns[f"scale_{i}"] for i in range(3)]), axis=1)
    planar = (scales[:, 1] >= np.log(4 * voxel)) & (scales[:, 0] <= np.log(voxel))
    region = np.max(abs(data.positions - center), axis=1) <= radius
    masks = dict(all=np.ones(data.count, bool), feature=region, large_planar=planar)
    result = {"input": {k: int(v.sum()) for k, v in masks.items()}}
    for rule in ("low_opacity", "isolated_scale", "both"):
        settings = dict(
            config,
            enabled=True,
            low_opacity_enabled=rule != "isolated_scale",
            isolated_scale_enabled=rule != "low_opacity",
        )
        kept, *_ = s._filter_floater_gaussians(data, {"floater_removal": settings}, voxel)
        removed = np.zeros(data.count, bool)
        if kept is not None:
            removed[:] = True
            removed[kept] = False
        result[rule] = {k: int((v & removed).sum()) for k, v in masks.items()}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("sample", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--center", type=float, nargs=3, required=True)
    parser.add_argument("--radius", type=float, required=True)
    args = parser.parse_args()
    if not np.isfinite(args.center).all() or not np.isfinite(args.radius) or args.radius <= 0:
        parser.error("Use a finite center and positive radius")
    config = load_config(args.sample)
    r = config["pipelines"]["reconstruction"]
    grid = r["tiling"]
    if grid.get("grid_anchor_center") is not None:
        parser.error("Use an unanchored grid")
    if "vertical_tile_size" not in grid:
        parser.error("Set vertical_tile_size for the 3D audit")
    voxel = r["tsdf"]["voxel_size"]
    axis = config["scene"]["up_axis"]
    data = read_gaussian_ply(args.input)
    center, scale, lo, hi = s._normalize_scene_bounds(data.minimum, data.maximum, axis)
    points = s._selection_positions(
        data, None, s._UP_Y_TO_Z if axis == "Y" else np.eye(3), center, scale, 3
    )
    report = dict(
        input=input_metrics(data, axis, voxel, center, scale, points),
        scene=config["scene"],
        reconstruction=r,
        feature_center=args.center,
        feature_radius=args.radius,
    )
    extents, visible = s._gaussian_support_half_extents(data, None, scale, axis)
    opacity = _activated_opacity(data.columns)
    report["below_threshold"] = int((~visible).sum())
    size = np.array([grid["tile_size"]] * 2 + [grid["vertical_tile_size"]]) * scale
    origin = np.r_[
        np.floor(lo[:2] / size[:2]) * size[:2],
        (grid.get("vertical_grid_origin", 0.0) - center[2]) * scale,
    ]
    overlap = np.array([grid["overlap"]] * 2 + [grid.get("vertical_overlap", 0.0)]) * scale
    for dim in (2, 3):
        report[f"{dim}d"] = audit_tiles(
            points,
            extents,
            visible,
            lo,
            hi,
            origin[:dim],
            size[:dim],
            overlap[:dim],
            voxel * scale,
            r["virtual_depth"],
            opacity=opacity,
        )
        print(f"Checked {dim}D tiles", flush=True)
    report["filters"] = filters(data, r["floater_removal"], voxel, args.center, args.radius)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
