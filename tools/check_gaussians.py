"""Audit real Gaussian input, unanchored tile selection and square virtual cameras."""

import argparse
import json
from pathlib import Path

import numpy as np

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
    for idx, (_c2w, view) in enumerate(cameras):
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
    result = dict(
        candidates=len(points),
        never_fully_inside=int((~ever).sum()),
        partial_or_outside_views=partial,
        edge_outside_views=edge_lost,
        depth_clipped_views=clipped,
        near_min_max=[min(near_planes), max(near_planes)],
        far_min_max=[min(far_planes), max(far_planes)],
        mean_view_pixels_per_voxel_p05_p50_p95=np.mean(spacing, axis=0).tolist() if spacing else [],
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
                        vis_samples.append(ppv[vis])
                    if np.any(~vis):
                        occ_samples.append(ppv[~vis])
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
