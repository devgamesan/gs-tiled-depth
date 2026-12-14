"""Compare the Y-up, metre-scale fixed replays from #88."""

import json
import resource
import time
from pathlib import Path

import numpy as np
import trimesh
from pxr import Usd, UsdGeom

from gs_tiled_depth.meshops import flatten_mesh_planes, replace_floor


def load(path):
    stage = Usd.Stage.Open(str(path))
    mesh = UsdGeom.Mesh.Get(stage, "/MeshAsset/Mesh")
    if UsdGeom.GetStageUpAxis(stage) != "Y" or UsdGeom.GetStageMetersPerUnit(stage) != 1:
        raise ValueError("Expected Y-up replay in meters")
    return np.asarray(mesh.GetPointsAttr().Get()), np.asarray(
        mesh.GetFaceVertexIndicesAttr().Get()
    ).reshape(-1, 3)


def run(source, out, method):
    v, f = load(source)
    start = time.perf_counter()
    if method == "replace":
        metrics = {}
        result = replace_floor(trimesh.Trimesh(v, f, process=False), "Y", 0.05, metrics)
        points = np.asarray(result.vertices, dtype=np.float32)
        np.save(out / "replace_faces.npy", result.faces)
        (out / "replace.json").write_text(json.dumps(metrics))
    elif method == "plane":
        mesh = trimesh.Trimesh(v, f, process=False)
        result = flatten_mesh_planes(
            mesh, dict(floor=True, walls=False, ceiling=False, merge=False), "Y", 0.05
        )
        if not np.array_equal(result.faces, f):
            raise ValueError("Face indices changed")
        points = np.asarray(result.vertices, dtype=np.float32)
    elif method == "field":
        from trial_floor import flatten, floor_grid

        points = v.copy()
        points[:, 1] = -v[:, 2]
        points[:, 2] = v[:, 1]
        origin, guide, strength = floor_grid(points, f)
        flatten(points, f, (origin, guide, strength))
        points = points[:, [0, 2, 1]]
        points[:, 2] *= -1
    else:
        points = v
    print(
        json.dumps(
            dict(
                method=method,
                seconds=time.perf_counter() - start,
                peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            )
        ),
        flush=True,
    )
    if method == "field":
        np.savez(out / "grid.npz", origin=origin, guide=guide, strength=strength)
    if method != "fixed":
        np.save(out / f"{method}.npy", points)


def audit(v, w, faces):
    """Count original area incident to moved vertices and defects after float32 rounding."""
    changed = (v != w).any(1)
    area = 0.0
    flips = degenerate = 0

    def normal(points, ids):
        a, b, c = points[ids].astype(float).transpose(1, 0, 2)
        return np.cross(b - a, c - a)

    for chunk in np.array_split(faces, 200):
        ids = chunk[changed[chunk].any(1)]
        a, b = normal(v, ids), normal(w, ids)
        size = np.linalg.norm(a, axis=1)
        area += size.sum() / 2
        collapsed = np.linalg.norm(b, axis=1) <= 2e-12
        degenerate += int(((size > 2e-12) & collapsed).sum())
        flips += int(((size > 2e-12) & ~collapsed & ((a * b).sum(1) <= 0)).sum())
    return dict(
        moved=int(changed.sum()), area_m2=float(area), flips=flips, new_degenerate=degenerate
    )


def samples(grid):
    """Sample disjoint 1 m squares and one dense 3.6 m patch in the Z-up guide."""
    from scipy import ndimage

    strength = grid["strength"]
    origin = grid["origin"]
    tiles = (
        np.argwhere(ndimage.minimum_filter(strength, 5, mode="constant")[2::5, 2::5] >= 0.75) * 5
        + 2
    )
    offset = np.indices((20, 20)).reshape(2, -1).T * 0.05 - 0.475
    xy = origin + (tiles[:, None] + 0.5) * 0.2 + offset
    z = ndimage.map_coordinates(
        grid["guide"], np.moveaxis((xy - origin) / 0.2 - 0.5, -1, 0), order=1, mode="nearest"
    )
    smooth = ndimage.uniform_filter(strength, 18)
    center = np.unravel_index(smooth.argmax(), smooth.shape)
    y, x = np.indices((420, 420))
    patch = origin + np.array(center) * 0.2 + np.stack([x - 210, 210 - y], axis=-1) * 3.6 / 420

    def rays(xy, z):
        return np.stack(
            [xy[..., 0], z + 0.16, -xy[..., 1], 0 * z, 0 * z - 1, 0 * z], axis=-1
        ).astype("f")

    return offset, rays(xy, z), rays(patch, np.full(x.shape, grid["guide"][center]))


def cast(points, faces, rays):
    import open3d as o

    scene = o.t.geometry.RaycastingScene()
    low, high = rays[:, 1].min() - 0.32, rays[:, 1].max()
    parts = []
    for block in np.array_split(faces, 200):
        heights = points[block, 1]
        parts.append(block[(heights.min(1) <= high) & (heights.max(1) >= low)])
    ids = np.concatenate(parts)
    used = np.zeros(len(points), dtype=bool)
    used[ids] = True
    index = np.cumsum(used, dtype=np.uint32) - 1
    scene.add_triangles(o.core.Tensor(points[used]), o.core.Tensor(index[ids]))
    hit = scene.cast_rays(o.core.Tensor(rays))["t_hit"].numpy()
    return np.where(hit < 0.32, rays[:, 1] - hit, np.nan)


def residuals(offset, height):
    """Fit each variant on common hits and keep the first fit as the fixed reference."""
    common = np.isfinite(height).all(0)
    usable = common.sum(1) >= 360
    if not usable.any():
        raise ValueError("No squares with 90% common coverage")
    design = np.column_stack([offset, np.ones(len(offset))])
    local = []
    reference = []
    for i in np.flatnonzero(usable):
        mask = common[i]
        x = design[mask]
        values = height[:, i, :][:, mask]
        fit = (x @ np.linalg.lstsq(x, values.T, rcond=None)[0]).T
        local.append(values - fit)
        reference.append(values - fit[0])

    def p95(errors):
        return np.percentile(abs(np.hstack(errors)), 95, axis=1).tolist()

    grid = height[:, usable].reshape(len(height), -1, 20, 20)
    steps = np.concatenate(
        [np.abs(np.diff(grid, axis=i)).reshape(len(height), -1) for i in (2, 3)], axis=1
    )
    return dict(
        missing_fraction=np.isnan(height).mean(axis=(1, 2)).tolist(),
        adjacent_p95_m=np.nanpercentile(steps, 95, axis=1).tolist(),
        adjacent_max_m=np.nanmax(steps, axis=1).tolist(),
        squares=int(usable.sum()),
        attempted=len(usable),
        rays=int(common[usable].sum()),
        local_p95_m=p95(local),
        reference_p95_m=p95(reference),
    )


def visual(out, patch, images, names):
    from PIL import Image, ImageDraw, ImageFont

    canvas = Image.new("RGB", (16 + 436 * len(names), 546), "#101926")
    draw = ImageDraw.Draw(canvas)

    def label(x, y, t, size):
        draw.text((x, y), t, font=ImageFont.load_default(size=size), fill="white")

    label(16, 12, out.name.title() + "    /    3.6 m floor patch    /    same downward rays", 24)
    label(
        16,
        510,
        "Height from original fitted plane     Blue  -10 cm       White   0       Red  +10 cm       Dark   no hit in slice",
        18,
    )
    design = np.stack([patch[..., 0], patch[..., 2], np.ones(patch.shape[:2])], axis=-1).astype(
        float
    )
    valid = np.isfinite(images[0])
    if not valid.any():
        raise ValueError("Empty reference patch")
    plane = design @ np.linalg.lstsq(design[valid], images[0][valid], rcond=None)[0]
    for i, (name, h) in enumerate(zip(names, images, strict=True)):
        c = np.clip(np.nan_to_num(h - plane) / 0.1, -1, 1)[..., None]
        rgb = (
            240 * (1 - abs(c))
            + np.maximum(c, 0) * [202, 46, 24]
            + np.maximum(-c, 0) * [26, 94, 179]
        )
        rgb[~np.isfinite(h)] = [33, 43, 57]
        left = 16 + 436 * i
        canvas.paste(Image.fromarray(rgb.astype("uint8")), (left, 78))
        label(left, 48, name, 21)
    canvas.save(out / "comparison.png")


def report(source, out):
    v, f = load(source)
    offset, squares, patch = samples(np.load(out / "grid.npz"))
    rays = np.vstack([squares.reshape(-1, 6), patch.reshape(-1, 6)])
    names = ["fixed", "plane", "field"]
    if (out / "replace.npy").exists():
        names.append("replace")
    stats = {"order": names}
    heights = []
    images = []
    for name in names:
        w = v if name == "fixed" else np.load(out / f"{name}.npy", mmap_mode="r")
        faces = f
        if name == "replace":
            faces = np.load(out / "replace_faces.npy", mmap_mode="r")
            stats[name] = json.loads((out / "replace.json").read_text())
        elif name != "fixed":
            stats[name] = audit(v, w, f)
        hit = cast(w, faces, rays)
        n = squares.shape[0] * squares.shape[1]
        heights.append(hit[:n].reshape(squares.shape[:2]))
        images.append(hit[n:].reshape(patch.shape[:2]))
    stats.update(residuals(offset, np.array(heights)))
    visual(out, patch, images, names)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("method", choices=["fixed", "plane", "field", "replace", "report"])
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.method == "report":
        report(args.source, args.out)
    else:
        run(args.source, args.out, args.method)
