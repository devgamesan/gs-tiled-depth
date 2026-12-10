"""Compare matched ED and DA3 depth maps and write view and profile figures."""

import argparse
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from common import ALPHA_MIN, write_report

from gs_tiled_depth.plyio import _file_sha256

OCCLUSION_FRACTION = 0.02


def percentiles(values: np.ndarray) -> dict:
    p50, p90 = np.quantile(values, [0.5, 0.9]) if values.size else (None, None)
    return {"count": int(values.size), "p50": p50, "p90": p90}


def project_samples(depth, pixels, valid, intrinsics, poses, source, target):
    """Project source camera-Z samples and compare with the nearest valid target pixel."""
    height, width = depth.shape[1:]
    rays = pixels @ np.linalg.inv(intrinsics[source]).T
    points = rays * depth[source][valid[source], None]
    relative = poses[target] @ np.linalg.inv(poses[source])
    camera = points @ relative[:3, :3].T + relative[:3, 3]
    positive = camera[:, 2] > 0
    projected = camera @ intrinsics[target].T
    xy = np.full((len(points), 2), -1000, dtype=np.float64)
    xy[positive] = projected[positive, :2] / projected[positive, 2, None]
    xy = np.rint(xy)
    inside = positive & (xy[:, 0] >= 0) & (xy[:, 0] < width) & (xy[:, 1] >= 0)
    inside &= xy[:, 1] < height
    index = np.flatnonzero(inside)
    x, y = xy[index].astype(int).T
    observed = valid[target, y, x]
    index, x, y = index[observed], x[observed], y[observed]
    target_depth = depth[target, y, x]
    delta = np.full(len(points), np.nan)
    delta[index] = (camera[index, 2] - target_depth) / target_depth
    return delta


def compare_reprojection(ed, da3, valid, intrinsics, poses):
    samples = defaultdict(list)
    counts = defaultdict(int)
    for source, source_mask in enumerate(valid):
        y, x = np.nonzero(source_mask)
        pixels = np.column_stack([x, y, np.ones_like(x)])
        for target in range(len(valid)):
            if target == source:
                continue
            expected = project_samples(ed, pixels, valid, intrinsics, poses, source, target)
            predicted = project_samples(da3, pixels, valid, intrinsics, poses, source, target)
            matches = np.isfinite(expected) & np.isfinite(predicted)
            ed_behind = expected > OCCLUSION_FRACTION
            da3_behind = predicted > OCCLUSION_FRACTION
            visible = matches & ~ed_behind & ~da3_behind
            counts["source_samples"] += len(expected)
            counts["ed_target_supported"] += int(np.isfinite(expected).sum())
            counts["da3_target_supported"] += int(np.isfinite(predicted).sum())
            counts["paired_target_supported"] += int(matches.sum())
            counts["paired_with_ed_behind"] += int((matches & ed_behind).sum())
            counts["paired_with_da3_behind"] += int((matches & da3_behind).sum())
            counts["paired_with_both_behind"] += int((matches & ed_behind & da3_behind).sum())
            counts["paired_visible"] += int(visible.sum())
            for name, errors in (("ed", expected), ("da3", predicted)):
                samples[f"{name}_all_paired"].append(np.abs(errors[matches]))
                samples[f"{name}_visible_paired"].append(np.abs(errors[visible]))
    return {
        "behind_target_depth_fraction": OCCLUSION_FRACTION,
        "counts": dict(counts),
        "relative_camera_z_error": {
            name: percentiles(np.concatenate(values)) for name, values in samples.items()
        },
    }


def save_depth_views(output, rgb, ed, da3, visibility):
    if not visibility.any():
        raise ValueError("The alpha mask has no valid ED pixels for display.")
    lower, upper = np.quantile(ed[visibility], [0.02, 0.98])
    rows = (len(rgb) + 1) // 2
    figure, axes = plt.subplots(
        rows, 6, figsize=(14, 2.4 * rows), squeeze=False, layout="constrained"
    )
    for view in range(len(rgb)):
        row = view // 2
        groups = axes[row, view % 2 * 3 : view % 2 * 3 + 3]
        for axis, image, name in zip(
            groups, (rgb[view], ed[view], da3[view]), ("RGB", "ED", "DA3"), strict=True
        ):
            axis.set_title(f"View {view} · {name}")
            axis.set_axis_off()
            if name == "RGB":
                axis.imshow(image)
            else:
                image = np.ma.masked_where(~visibility[view], image)
                color_image = axis.imshow(image, vmin=lower, vmax=upper, cmap="viridis")
    figure.colorbar(color_image, ax=axes.ravel().tolist(), label="Camera Z (source units)")
    figure.savefig(output / "depth-views.png", dpi=150)
    plt.close(figure)
    return [float(lower), float(upper)]


def save_profiles(output, rgb, ed, da3, visible, profiles):
    measurements = []
    for index, entries in enumerate(profiles):
        view, axis, line, start, stop, edge = entries
        view, line, start, stop, edge = map(int, (view, line, start, stop, edge))
        height, width = ed.shape[1:]
        limit, length = (height, width) if axis == "row" else (width, height)
        if (
            not 0 <= view < len(ed)
            or axis not in {"row", "col"}
            or not 0 <= line < limit
            or not 0 <= start < edge < stop <= length
        ):
            raise ValueError("Invalid profile view or pixel coordinates.")
        span = np.arange(start, stop)
        y, x = (
            (np.full_like(span, line), span) if axis == "row" else (span, np.full_like(span, line))
        )
        mask = visible[view, y, x]
        measurement = {
            "view": view,
            "axis": axis,
            "line": line,
            "span_half_open": [start, stop],
            "rgb_edge_pixel": edge,
            "depth_edge_search_radius_pixels": 12,
        }
        figure, (overview, profile) = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
        overview.imshow(rgb[view])
        overview.plot(x, y, color="yellow")
        mark = edge - start
        overview.scatter(x[mark], y[mark], color="red", s=12)
        overview.set_axis_off()
        for name, depth in (("ED", ed), ("DA3", da3)):
            section = np.where(mask, depth[view, y, x], np.nan)
            profile.plot(span, section, label=name)
            midpoint = (span[1:] + span[:-1]) / 2
            gradients = np.abs(np.diff(section))
            selected = np.isfinite(gradients) & (np.abs(midpoint - edge) <= 12)
            peak = None
            if selected.any():
                candidates = np.flatnonzero(selected)
                best = candidates[np.argmax(gradients[selected])]
                peak = {
                    "pixel": float(midpoint[best]),
                    "offset_from_rgb_edge_pixels": float(midpoint[best] - edge),
                    "camera_z_jump": float(gradients[best]),
                }
            measurement[name.lower()] = peak
        profile.axvline(edge, color="red", linestyle=":", label="Marked RGB edge")
        profile.set(xlabel=f"Pixel along {axis}", ylabel="Camera Z (source units)")
        profile.legend()
        figure.savefig(output / f"depth-profile-{index:02d}.png", dpi=150)
        plt.close(figure)
        measurements.append(measurement)
    return measurements


def compare(output: Path, profiles: list) -> None:
    render_path = output / "render.npz"
    with np.load(render_path) as frames, np.load(output / "da3.npz") as inference:
        if inference["render_sha256"].item() != _file_sha256(render_path):
            raise ValueError("The render archive has changed. Run DA3 inference again.")
        ed, da3 = frames["ed"], inference["depth"]
        rgb, alpha = frames["rgb"], frames["alpha"]
        near, far = float(frames["near"]), float(frames["far"])
        intrinsics, poses = frames["intrinsics"], frames["extrinsics"]
        np.testing.assert_allclose(inference["intrinsics"], intrinsics, atol=1e-4, rtol=0)
        np.testing.assert_allclose(inference["extrinsics"], poses[:, :3], atol=1e-5, rtol=0)
    has_alpha = alpha >= ALPHA_MIN
    ed_valid = has_alpha & np.isfinite(ed) & (ed >= near) & (ed <= far)
    da3_valid = has_alpha & np.isfinite(da3) & (da3 >= near) & (da3 <= far)
    common = ed_valid & da3_valid
    display_range = save_depth_views(output, rgb, ed, da3, ed_valid)
    profile_results = save_profiles(output, rgb, ed, da3, ed_valid, profiles)
    report = {
        "alpha_threshold": ALPHA_MIN,
        "near_far": [near, far],
        "depth_display_camera_z": display_range,
        "fraction_of_all_pixels": {
            "alpha": float(has_alpha.mean()),
            "ed_valid": float(ed_valid.mean()),
            "da3_valid": float(da3_valid.mean()),
            "paired_valid": float(common.mean()),
        },
        "ed_da3_absolute_camera_z_difference": percentiles(np.abs(ed[common] - da3[common])),
        "inter_view": compare_reprojection(ed, da3, common, intrinsics, poses),
        "profiles": profile_results,
    }
    write_report(output / "comparison.json", report)
    print(f"Wrote depth comparisons to {output}.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--profile",
        nargs=6,
        action="append",
        default=[],
        metavar=("VIEW", "AXIS", "LINE", "START", "STOP", "RGB_EDGE"),
        help="Sample a row or col around a visually marked RGB edge. STOP is exclusive.",
    )
    args = parser.parse_args()
    compare(args.output, args.profile)


if __name__ == "__main__":
    main()
