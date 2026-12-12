"""Floor correction for the quality replay. Work in centered, Z-up coordinates."""

import numpy as np
from scipy import ndimage

from gs_tiled_depth.meshops import _plane_hypotheses

CELL = 0.20
VOXEL = 0.05


def floor_grid(vertices, faces):
    """Fit a local floor height field from upward-facing area, not vertex density."""
    sample = faces[:: max(1, len(faces) // 1500000)]
    a, b, c = vertices[sample].transpose(1, 0, 2)
    cross = np.cross(b - a, c - a)
    area = np.linalg.norm(cross, axis=1)
    centers = (a + b + c) / 3
    up = np.array([0.0, 0.0, 1.0])
    hypotheses = _plane_hypotheses(
        centers, cross / np.maximum(area[:, None], 1e-15), area, up, ["floor"], VOXEL
    )
    support = cross[:, 2] > 0.75 * area
    points = centers[support]
    weight = cross[support, 2]
    if not hypotheses or not len(points):
        raise ValueError("No supported floor height")
    levels = [-h[2] for h in hypotheses]
    # Pick the broadest upward-facing floor. Local fits follow ramps and
    # gradual grade changes without pulling nearby steps onto one plane.
    peak = max(levels, key=lambda z: weight[np.abs(points[:, 2] - z) < 0.15].sum())
    keep = np.abs(points[:, 2] - peak) < 0.6
    if not keep.any():
        raise ValueError("No upward-facing floor samples")
    points, weight = points[keep], weight[keep]
    origin = points[:, :2].min(0) - CELL
    xy = np.floor((points[:, :2] - origin) / CELL).astype(int)
    shape = xy.max(0) + 2
    if np.prod(shape) > 16000000:
        raise ValueError("Floor footprint is too large for this experiment")
    index = np.ravel_multi_index(xy.T, shape)
    # Use the dominant 0.10-wide height band in each cell. Reject mixed
    # cells at ledges rather than averaging across two different surfaces.
    z = points[:, 2] - peak
    bins = np.clip(np.floor(z / 0.1 + 6).astype(int), 0, 11)
    histogram = np.bincount(index * 12 + bins, weight, minlength=np.prod(shape) * 12).reshape(
        -1, 12
    )
    best = histogram.argmax(1)
    near = np.abs(z - (best[index] - 5.5) * 0.1) < 0.11

    def accum(values):
        return np.bincount(index, values, minlength=np.prod(shape)).reshape(shape)

    mass = accum(weight * near)
    height = accum(weight * near * z) / np.maximum(mass, 1.0e-15)
    usable = (mass > 0) & (mass >= 0.55 * accum(weight))

    # A symmetric neighborhood preserves constant slopes in the interior.
    def smooth(a):
        return ndimage.gaussian_filter(a.astype(float), sigma=3, mode="constant")

    # A raw height jump between two noisy cells is not reliable evidence
    # of a step. Look for a persistent jump across neighboring strips.
    density = smooth(usable)
    guide = smooth(usable * height) / np.maximum(density, 1e-10)
    trusted = usable & (abs(height - guide) < 0.12)
    coherence = ndimage.uniform_filter(trusted.astype(float), size=3)
    local = ndimage.uniform_filter(trusted * height, size=3) / np.maximum(coherence, 1e-10)
    ledge = np.zeros_like(usable)
    for axis in (0, 1):
        low, high = [slice(None)] * 2, [slice(None)] * 2
        low[axis], high[axis] = slice(None, -3), slice(3, None)
        low, high = tuple(low), tuple(high)
        jump = (
            (abs(local[high] - local[low]) > 0.115)
            & (coherence[low] > 0.55)
            & (coherence[high] > 0.55)
        )
        for i in (1, 2):
            band = [slice(None)] * 2
            band[axis] = slice(i, -3 + i)
            ledge[tuple(band)] |= jump
    usable = (smooth(trusted) > 0.42) & (coherence > 0.3) & ~ledge
    labels, _ = ndimage.label(usable)
    sizes = np.bincount(labels.ravel())
    inside = usable & (sizes[labels] * CELL**2 >= 1)
    if not inside.any():
        raise ValueError("No connected floor interior")
    density = smooth(inside & trusted)
    guide = smooth((inside & trusted) * height) / np.maximum(density, 1e-10)
    slope = np.hypot(*np.gradient(guide, CELL))
    inside &= slope < np.tan(np.deg2rad(10))
    strength = np.minimum(ndimage.distance_transform_edt(inside) / 2, 1.0)
    return origin, guide + peak, strength


def flatten(vertices, faces, grid):
    origin, guide, strength = grid
    delta = np.zeros(len(vertices), np.float32)
    residual = np.zeros_like(delta)
    probe = np.zeros(len(vertices), bool)
    for start in range(0, len(vertices), 500000):
        section = slice(start, start + 500000)
        pts = vertices[section]
        xy = ((pts[:, :2] - origin) / CELL - 0.5).T
        gain = ndimage.map_coordinates(strength, xy, order=1)
        z = ndimage.map_coordinates(guide, xy, order=1)
        diff = z - pts[:, 2]
        gain *= np.clip((0.16 - abs(diff)) / 0.06, 0, 1)
        residual[section] = diff
        delta[section] = gain * np.clip(diff, -0.1, 0.1) * 0.92
        probe[section] = (gain > 0.75) & (abs(diff) <= 0.1)
    # Retain connectivity. Reduce displacement around unstable triangles.
    nearby = []
    for i in range(0, len(faces), 500000):
        f = faces[i : i + 500000]
        nearby.append(f[(delta[f] != 0).any(1)])
    active = np.concatenate(nearby)
    del nearby
    neighborhood = active
    changed = np.zeros(len(vertices), bool)
    for attempt in range(128):
        bad = []
        for i in range(0, len(active), 300000):
            f = active[i : i + 300000]
            tri = vertices[f].astype(float)

            def normal(tri):
                return np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])

            before = normal(tri)
            tri[:, :, 2] = vertices[f, 2] + delta[f]
            after = normal(tri)
            unstable = (before * after).sum(1) < 0.05 * (before * before).sum(1)
            if unstable.any():
                bad.append(f[unstable].ravel())
        if not bad:
            break
        ids = np.unique(np.concatenate(bad))
        delta[ids] *= 0.5 if attempt < 10 else 0.0
        changed.fill(False)
        changed[ids] = True
        active = neighborhood[changed[neighborhood].any(1)]
    else:
        raise ValueError("Floor correction could not preserve face orientation")
    if not probe.any():
        raise ValueError("No interior floor probes")
    vertices[:, 2] += delta
    return dict(
        moved_vertices=int(np.count_nonzero(delta)),
        probes=int(probe.sum()),
        before_p95=float(np.percentile(abs(residual[probe]), 95)),
        after_p95=float(np.percentile(abs(residual[probe] - delta[probe]), 95)),
    )


def correct(root, kind):
    import json
    import time

    from pxr import Usd, UsdGeom, Vt

    start = time.perf_counter()
    source = root / f"{kind}.usdc"
    target = root / f"{kind}_floor.usdc"
    if target.exists():
        raise FileExistsError(target)
    stage = Usd.Stage.Open(str(source))
    mesh = UsdGeom.Mesh.Get(stage, "/MeshAsset/Mesh")
    points = np.asarray(mesh.GetPointsAttr().Get())
    faces = np.asarray(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)
    y_up = UsdGeom.GetStageUpAxis(stage) == UsdGeom.Tokens.y
    v = points.copy()
    if y_up:
        v[:, 1] = -points[:, 2]
        v[:, 2] = points[:, 1]
    # Use the reference mesh's guide in both comparisons.
    translation = np.asarray(UsdGeom.XformCache().GetLocalToWorldTransform(mesh.GetPrim()))[3, :3]
    if y_up:
        translation = translation[[0, 2, 1]] * [1, -1, 1]
    path = root / "floor_grid.npz"
    if kind == "fixed":
        origin, guide, strength = floor_grid(v, faces)
        np.savez(path, origin=origin, guide=guide, strength=strength, translation=translation)
    with np.load(path) as data:
        diff = data["translation"] - translation
        grid = data["origin"] + diff[:2], data["guide"] + diff[2], data["strength"]
    print("Grid", grid[1].shape, "supported cells", np.count_nonzero(grid[2]), flush=True)
    metrics = flatten(v, faces, grid)
    metrics["seconds"] = time.perf_counter() - start
    print(metrics, flush=True)
    if y_up:
        v[:, 1] = v[:, 2]
        v[:, 2] = points[:, 2]
    mesh.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(v))
    mesh.GetExtentAttr().Set(Vt.Vec3fArray.FromNumpy(np.stack([v.min(0), v.max(0)])))
    if not stage.GetRootLayer().Export(str(target)):
        raise OSError("USD export failed")
    target.with_suffix(".json").write_text(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("kind", choices=["fixed", "detail"])
    args = parser.parse_args()
    correct(args.root, args.kind)
