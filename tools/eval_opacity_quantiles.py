"""Compare opacity spread with other depth error predictors on held-out scenes.

References are same-model proxies. A match in any view takes precedence over
free-space conflict. Occlusion alone and missing observations remain unknown.
"""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.optimize import minimize
from scipy.special import expit

FEATURES = ("1-alpha", "ED-D50(abs)", "jump", "range", "footprint", "spread")
REGIONS = ("other", "thin", "boundary", "plane", "slanted")
# Columns following the six predictors in each pixel row.
ERROR, CONFLICT, REGION, FRAME, Y, X = range(6, 12)


def residual(points, ref, voxel):
    """Signed axial depth residual at the projected pixel, in voxels."""
    k, pose = ref["intrinsic_matrix"], ref["pose"]
    camera = points @ pose[:3, :3].T + pose[:3, 3]
    z = camera[:, 2]
    x, y = (
        np.floor(camera[:, :2] * k.diagonal()[:2] / np.maximum(z[:, None], 1e-8) + k[:2, 2])
        .astype(int)
        .T
    )
    h, w = ref["depth"].shape
    idx = np.flatnonzero(
        (z >= ref["near"]) & (z <= ref["far"]) & (x >= 0) & (x < w) & (y >= 0) & (y < h)
    )
    depth = ref["depth"][y[idx], x[idx]]
    diff = np.full(len(z), np.nan)
    diff[idx] = np.where(depth > 0, (depth - z[idx]) / voxel, np.nan)
    return diff


def neighborhoods(depth, y, x, alpha, voxel, focal):
    """Freeze geometry proxies independently of the opacity quartiles."""
    d = depth[y, x]
    jump = np.zeros_like(d)
    thin = np.zeros_like(d, dtype=bool)
    curve = np.zeros_like(d)
    slope = np.zeros_like(d)
    padded = np.pad(depth, 4)
    for dy, dx in [(0, 1), (1, 0)]:

        def sample(n, dy=dy, dx=dx):
            return padded[y + 4 + n * dy, x + 4 + n * dx]

        for neighbor in (sample(-1), sample(1)):
            jump = np.maximum(jump, np.where(neighbor > 0, abs(d - neighbor) / voxel, 0))
        thin |= (sample(-3) > d + 4 * voxel) & (sample(3) > d + 4 * voxel)
        left, right = sample(-4), sample(4)
        bend = np.where((left > 0) & (right > 0), abs(left + right - 2 * d) / voxel, np.inf)
        curve = np.maximum(curve, bend)
        slope = np.maximum(slope, abs(right - left) / (8 * d / focal))
    plane = (curve < 0.25) & (alpha > 0.98) & (jump < 1)
    region = np.select([thin, jump > 4, plane & (slope < 0.5), plane & (slope > 1)], [1, 2, 3, 4])
    return jump, region


def pixels(view, refs, frame):
    voxel = float(view["voxel_size"])
    k, pose = view["intrinsic_matrix"], np.linalg.inv(view["pose"])
    depth = view["depth"]
    y, x = np.where(view["valid"])
    rays = np.c_[(x + 0.5 - k[0, 2]) / k[0, 0], (y + 0.5 - k[1, 2]) / k[1, 1], np.ones(len(x))]
    points = (rays * depth[y, x, None]) @ pose[:3, :3].T + pose[:3, 3]
    lo, hi = view["lo"], view["hi"]
    core = ((points[:, : len(lo)] >= lo) & (points[:, : len(hi)] < hi)).all(axis=1)
    y, x = y[core], x[core]
    points = points[core]
    diff = np.array([residual(points, ref, voxel) for ref in refs])
    error = np.min(np.where(np.isfinite(diff), abs(diff), np.inf), axis=0)
    conflict = np.max(np.where(np.isfinite(diff), diff, -np.inf), axis=0)
    d, alpha = depth[y, x], view["alpha"][y, x]
    jump, region = neighborhoods(depth, y, x, alpha, voxel, k[0, 0])
    return np.column_stack(
        [
            1 - alpha,
            abs(view["expected"][y, x] - d) / voxel,
            jump,
            np.linalg.norm(rays[core], axis=1) * d / voxel,
            d / (voxel * k[0, 0]),
            (view["d75"][y, x] - view["d25"][y, x]) / voxel,
            error,
            conflict,
            region,
            np.full(len(y), frame),
            y,
            x,
        ]
    ).astype(np.float32)


def load_scene(folder):
    views = sorted(folder.glob("view_*.npz"))
    refs = []
    for path in sorted(folder.glob("ref_*.npz")):
        with np.load(path) as ref:
            refs.append(dict(ref))
    if not views or not refs:
        raise ValueError(f"{folder} needs both view_*.npz and ref_*.npz")
    rows = []
    for i, path in enumerate(views):
        with np.load(path) as view:
            pose = view["pose"]
            if any(np.allclose(pose, ref["pose"], rtol=0, atol=1e-6) for ref in refs):
                raise ValueError(f"{path} shares a camera pose with a reference view")
            rows.append(pixels(view, refs, i))
    return np.vstack(rows)


def logistic(train, labels, test):
    """Fit a standardized log-feature baseline, with or without spread."""
    x = np.log1p(train.astype(float))
    mu, sd = x.mean(axis=0), x.std(axis=0)
    sd[sd == 0] = 1
    x = np.column_stack([np.ones(len(x)), (x - mu) / sd])

    def loss(weights):
        z = x @ weights
        return np.logaddexp(0, z).mean() - z @ labels / len(z), x.T @ (expit(z) - labels) / len(z)

    weights = minimize(loss, np.zeros(x.shape[1]), jac=True, method="BFGS").x
    return x @ weights, weights[0] + ((np.log1p(test.astype(float)) - mu) / sd) @ weights[1:]


def threshold(scores, labels):
    """Maximize training F1 using whole groups of tied scores."""
    order = np.argsort(-scores)
    ranked = scores[order]
    last = np.r_[ranked[1:] != ranked[:-1], True]
    f1 = 2 * np.cumsum(labels[order]) / (np.arange(1, len(labels) + 1) + labels.sum())
    return ranked[np.argmax(f1 * last)]


def overlay(folder, limit, test, truth, predictions):
    # Show the same view with the largest labeled area for every predictor.
    i = np.bincount(test[:, FRAME].astype(int)).argmax()
    path = sorted(folder.glob("view_*.npz"))[i]
    with np.load(path) as view:
        depth = view["depth"]
    h, w = depth.shape
    gray = np.clip(depth / depth.max() * 180, 0, 180).astype(np.uint8)
    canvas = Image.new("RGB", (len(predictions) * w, h + 48))
    draw = ImageDraw.Draw(canvas)
    draw.text(
        (6, 4),
        f"{path.stem} >{limit} voxel proxy   Green: hit   Red: false alarm   Blue: missed error",
    )
    mask = test[:, FRAME] == i
    y, x = test[mask, Y : X + 1].astype(int).T
    for j, (name, pred) in enumerate(predictions.items()):
        rgb = np.repeat(gray[:, :, None], 3, axis=2)
        for selected, color in [
            (truth & pred, (70, 220, 110)),
            (~truth & pred, (255, 65, 50)),
            (truth & ~pred, (65, 150, 255)),
        ]:
            keep = selected[mask]
            rgb[y[keep], x[keep]] = color
        draw.text((j * w + 6, 26), name)
        canvas.paste(Image.fromarray(rgb), (j * w, 48))
    canvas.save(folder / f"overlay_{limit}.png")


def known(rows, limit):
    return rows[(rows[:, ERROR] <= limit) | (rows[:, CONFLICT] > limit)]


def evaluate(folder, scenes, limit):
    train = np.vstack([known(rows, limit)[::8] for path, rows in scenes.items() if path != folder])
    test = known(scenes[folder], limit)
    labels, truth = train[:, ERROR] > limit, test[:, ERROR] > limit
    if not len(test) or not labels.any() or labels.all():
        raise ValueError(f"Insufficient labeled pixels for {folder} at {limit} voxels")
    thin = (test[:, REGION] == 1) & ~truth
    print(
        f"Error (voxels) > {limit}: known={len(test)} errors={truth.sum()} supported_thin={thin.sum()}"
    )
    print("predictor cutoff precision% recall% F1% thin_FP%")
    predictions = {}
    for j, name in enumerate((*FEATURES, "baseline", "baseline+spread")):
        if j < len(FEATURES):
            scores, values = train[:, j], test[:, j]
        else:
            count = len(FEATURES) - int(name == "baseline")
            scores, values = logistic(train[:, :count], labels, test[:, :count])
        cut = threshold(scores, labels)
        pred = values >= cut
        hits = (truth & pred).sum()
        p = hits / max(1, pred.sum())
        r = hits / truth.sum() if truth.any() else np.nan
        f1 = 2 * hits / max(1, truth.sum() + pred.sum())
        fp = pred[thin].mean() if thin.any() else np.nan
        print(name, f"{cut:.4f}", *(f"{100 * z:.2f}" for z in [p, r, f1, fp]))
        if name in ("spread", "baseline", "baseline+spread"):
            predictions[name] = pred
    overlay(folder, limit, test, truth, predictions)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scenes", type=Path, nargs="+")
    args = parser.parse_args()
    folders = [path.resolve() for path in args.scenes]
    if len(set(folders)) < 2:
        parser.error("Supply at least two distinct scene directories.")
    scenes = {folder: load_scene(folder) for folder in folders}
    for folder, rows in scenes.items():
        print(folder.name, "proxy evaluation, percentiles 50/90/99")
        for j, name in enumerate(FEATURES):
            print(name, np.percentile(rows[:, j], [50, 90, 99]).round(3))
        for j, name in enumerate(REGIONS[1:], 1):
            sub = rows[rows[:, REGION] == j]
            if len(sub):
                spread = sub[:, 5]
                broad = (sub[:, ERROR] <= 1) & (spread > 1)
                narrow = (sub[:, ERROR] > 2) & (sub[:, CONFLICT] > 2) & (spread < 0.25)
                print(
                    name,
                    len(sub),
                    "spread",
                    np.percentile(spread, [50, 90, 99]).round(3),
                    "supported broad",
                    broad.sum(),
                    "narrow errors",
                    narrow.sum(),
                )
        for limit in (1, 2):
            evaluate(folder, scenes, limit)


if __name__ == "__main__":
    main()
