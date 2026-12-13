"""Compare #120 surface patches across fixed #119 captures."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import open3d as o3d
from PIL import Image, ImageDraw

from gs_tiled_depth.meshio import load_mesh, usd_scene_settings

if __package__:
    from .compare_mesh_quality import _scene_for_mesh
    from .surface_stats import stats
else:
    from compare_mesh_quality import _scene_for_mesh
    from surface_stats import stats

STEP = 0.0125
PATCHES = {"tucson": ("seam-surface", 5.88958), "trogir": ("floor", None)}
FILES = ("stitched.ply", "mesh.usdc")


def support(views, lo, hi):
    # Keep only whole cells, centered in the frozen annotation.
    size = np.floor((hi - lo)[[0, 2]] / STEP).astype(int)
    origin = ((hi + lo)[[0, 2]] - size * STEP) / 2
    x, z = np.meshgrid(
        *(a + (np.arange(n) + 0.5) * STEP for a, n in zip(origin, size, strict=True))
    )
    mask = np.zeros(x.shape, bool)
    for depth, view in zip(views["depth"], views["view"], strict=True):
        v, u = np.where(np.isfinite(depth) & (depth > 0))
        pixels = np.column_stack((u + 0.5, v + 0.5, np.ones(len(u))))
        xyz = (
            pixels @ np.linalg.inv(views["intrinsics"]).T * depth[v, u, None] - view[:3, 3]
        ) @ view[:3, :3]
        points = xyz[((xyz > lo) & (xyz < hi)).all(axis=1)]
        cells = np.floor((points[:, [0, 2]] - origin) / STEP).astype(int)
        i, j = cells[((cells >= 0) & (cells < size)).all(axis=1)].T
        mask[j, i] = True
    return x, z, mask


def sample(mesh, x, z, low, high):
    rays = np.zeros((*x.shape, 6), np.float32)
    rays[..., 0], rays[..., 1], rays[..., 2], rays[..., 4] = x, high, z, -1
    result = _scene_for_mesh(mesh).cast_rays(o3d.core.Tensor(rays))
    y = high - result["t_hit"].numpy().astype(float)
    y[y < low] = np.nan
    return y, result["primitive_normals"].numpy().astype(float)


def capture(root, ref, x, z, lo, hi):
    report = json.loads((root / "report.json").read_text())
    usd = root / FILES[1]
    if sorted(t["tile"] for t in report["tiles"]) != sorted(ref["tiles"]):
        raise ValueError(f"Tile mismatch in {root}")
    if report["input_sha256"] != ref["input_sha256"] or usd_scene_settings(usd) != {
        "up_axis": "Y",
        "meters_per_unit": 1.0,
    }:
        raise ValueError(f"Input or frame mismatch in {root}")
    meshes = [load_mesh(root / name) for name in FILES]
    stages = [
        entry["file"]
        for key, entries in report["stages"].items()
        if key != "export"
        for entry in entries
        if entry["file"]
    ]
    final = load_mesh(root / stages[-1])
    if (
        not np.array_equal(final.faces, meshes[1].faces)
        or final.vertices.shape != meshes[1].vertices.shape
    ):
        raise ValueError(f"Topology mismatch in {root}")
    error = float(np.max(np.abs(final.vertices - meshes[1].vertices)))
    if not np.isfinite(error) or error > 2 * np.finfo(np.float32).eps * max(
        1, np.abs(final.bounds).max()
    ):
        raise ValueError(f"Export error in {root}")
    return report["config_sha256"], error, [sample(m, x, z, lo[1], hi[1]) for m in meshes]


def panel(target, x, z, observed, common, fields, lo, hi, seam):
    image = Image.new("RGB", (920, 590), "white")
    draw = ImageDraw.Draw(image)
    for i, (name, (y, _)) in enumerate(fields.items()):
        left = 10 + 228 * i
        draw.text((left, 8), name, fill="black")
        valid = observed & np.isfinite(y)
        for row in range(2):
            rgb = np.full((*y.shape, 3), 210, np.uint8)
            rgb[observed] = [255, 60, 30]
            mask = valid if row == 0 else common
            values = (y - lo[1]) / (hi[1] - lo[1])
            if row:
                rgb[valid] = [160, 160, 160]
                a = np.stack([x, z, np.ones_like(x)], axis=-1)
                if common.sum() >= 3 and np.linalg.matrix_rank(a[common]) == 3:
                    values = (
                        0.5 + (y - a @ np.linalg.lstsq(a[common], y[common], rcond=None)[0]) / 0.05
                    )
                else:
                    mask = np.zeros_like(valid)
            t = np.clip(values[mask], 0, 1)
            rgb[mask] = np.column_stack((30 + 210 * t, 70 + 160 * t, 200 - 160 * t))
            w, h = np.round(210 * np.array(y.shape[::-1]) / max(y.shape)).astype(int)
            top = 30 + row * 220
            image.paste(Image.fromarray(rgb).resize((w, h), Image.Resampling.NEAREST), (left, top))
            if seam is not None:
                sx = left + w * ((seam - x.min()) / STEP + 0.5) / x.shape[1]
                draw.line((sx, top, sx, top + h), fill="black")
        for j, k in zip(*np.where(valid), strict=True):
            px = left + 210 * (k + 0.5) / x.shape[1]
            py = 550 - 80 * (y[j, k] - lo[1]) / (hi[1] - lo[1])
            draw.ellipse((px - 1, py - 1, px + 1, py + 1), fill="navy")
    draw.text(
        (10, 562),
        f"Height / residual (+/-0.025 u) / X-Y profile [{lo[1]}, {hi[1]}] u. Blue to yellow. Red: missing. Gray: excluded.",
        fill="black",
    )
    image.save(target)


def measure(root, scene, path):
    ref = json.loads((Path(__file__).parent / "references" / f"{scene}.json").read_text())
    if hashlib.sha256(path.read_bytes()).hexdigest() != ref["views"]["sha256"]:
        raise ValueError("Expected frozen #120 views")
    region, seam = PATCHES[scene]
    lo, hi = np.array(next(r["bounds"] for r in ref["regions"] if r["id"] == region))
    with np.load(path) as views:
        x, z, observed = support(views, lo, hi)
    path_points = next(p["points"] for p in ref["paths"] if p["id"] == region + "-probe")
    box_low, box_high = lo[1], hi[1]
    lo[1], hi[1] = sorted(point[1] for point in path_points)
    runs = {}
    common = observed.copy()
    configs = {}
    errors = {}
    for run in ("run-01", "run-02", "run-03"):
        fields = {}
        for case in ("baseline", "production"):
            config, error, samples = capture(root / scene / run / case, ref, x, z, lo, hi)
            if configs.setdefault(case, config) != config:
                raise ValueError(f"Configuration changed in {scene}/{run}/{case}")
            errors[f"{run}/{case}"] = error
            for file, pair in zip(FILES, samples, strict=True):
                fields[f"{case}/{file}"] = pair
                common &= np.isfinite(pair[0])
        runs[run] = fields
    results = {}
    for run, fields in runs.items():
        panel(
            root / "comparisons" / f"{scene}-{run}.png",
            x,
            z,
            observed,
            common,
            fields,
            lo,
            hi,
            seam,
        )
        results[run] = {}
        for name, (y, n) in fields.items():
            metrics = stats(x, z, y, n, common, seam)
            metrics["slope_deg"] = None
            metrics["step"] = None
            metrics["box_hits"] = int((observed & (y >= box_low) & (y <= box_high)).sum())
            misses = int((observed & ~np.isfinite(y)).sum())
            metrics.update(misses=misses, hole_area=misses * STEP**2 if observed.any() else None)
            results[run][name] = metrics
    return dict(
        region=region,
        configs=configs,
        probe_y=[lo[1], hi[1]],
        observed=int(observed.sum()),
        common=int(common.sum()),
        export_error=errors,
        runs=results,
        limitations="No verified ramp or steps. Jump requires an internal seam and paired hits. Fits require common non-collinear hits. Missing support is a proxy.",
    )


def contrast(runs, file, key, precision):
    """Classify three paired differences using the #119 control range."""
    values = np.array(
        [
            [run[f"{case}/{file}"][key] for case in ("baseline", "production")]
            for run in runs.values()
        ],
        dtype=float,
    )
    if not np.isfinite(values).all():
        return None
    band = max(float(np.ptp(values[:, 0])), precision)
    delta = values[:, 1] - values[:, 0]
    # A difference of exactly one cell can round above the band.
    within = (np.abs(delta) <= band) | np.isclose(np.abs(delta), band, rtol=1e-12, atol=0)
    if (~within & (delta > 0)).all():
        verdict = "higher"
    elif (~within & (delta < 0)).all():
        verdict = "lower"
    elif within.all():
        verdict = "within band"
    else:
        verdict = "mixed"
    return dict(band=band, deltas=delta.tolist(), verdict=verdict)


def summary(data):
    length = 2 * float(np.finfo(np.float32).eps) * 80
    floors = dict(rms=length, p95=length, normal_deg=0.1, jump=length, hole_area=STEP**2)
    lines = [
        "# Regional mesh diagnostics",
        "",
        "Fixed source coordinates in u. Differences describe sampled geometry only. Physical scale and surface identity are unverified.",
    ]
    for scene, item in data.items():
        lines.extend(
            [
                "",
                f"## {scene} / {item['region']}",
                "",
                f"Observed cells {item['observed']}, shared hits {item['common']}. Maximum export error {max(item['export_error'].values()):.5g} u.",
                "",
                item["limitations"],
                "",
                "|Stage|Metric|Baseline median|Production median|Band|Production vs baseline|",
                "|---|---|---:|---:|---:|---|",
            ]
        )
        for file in FILES:
            for key, precision in floors.items():
                result = contrast(item["runs"], file, key, precision)
                row = f"|{file}|{key}|"
                if result is None:
                    lines.append(row + "—|—|—|unknown|")
                    continue
                for case in ("baseline", "production"):
                    median = np.median(
                        [run[f"{case}/{file}"][key] for run in item["runs"].values()]
                    )
                    row += f"{median:.6g}|"
                lines.append(row + f"{result['band']:.5g}|{result['verdict']}|")
        lines.extend(["", f"![Paired measurements](comparisons/{scene}-run-01.png)"])
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("views_root", type=Path)
    args = parser.parse_args()
    (args.root / "comparisons").mkdir(exist_ok=True)
    data = {s: measure(args.root, s, args.views_root / s / "run-01/views.npz") for s in PATCHES}
    (args.root / "RESULTS.md").write_text(summary(data))
    (args.root / "metrics.json").write_text(json.dumps(data, allow_nan=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
