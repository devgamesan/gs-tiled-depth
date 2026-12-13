"""Local Y-up surface measurements in source units and degrees."""

import numpy as np


def stats(x, z, y, normals, mask, seam=None):
    """Measure vertical plane residuals on a shared mask of XZ grid samples."""
    result = dict(rms=None, p95=None, normal_deg=None, slope_deg=None, jump=None)
    valid = mask & np.isfinite(y)
    if valid.sum() < 3:
        return result
    coords = np.column_stack((x[valid], z[valid])).astype(float)
    coords -= coords.mean(axis=0)
    heights = y[valid].astype(float)
    heights -= heights.mean()
    slope, _, rank, _ = np.linalg.lstsq(coords, heights, rcond=None)
    if rank < 2:
        return result
    errors = heights - coords @ slope
    result.update(
        rms=float(np.sqrt(np.mean(errors**2))),
        p95=float(np.percentile(np.abs(errors), 95)),
        slope_deg=float(np.degrees(np.arctan(np.linalg.norm(slope)))),
    )

    plane = np.array([-slope[0], 1.0, -slope[1]])
    faces = normals[valid].astype(float)
    faces = faces[np.isfinite(faces).all(axis=1) & (np.linalg.norm(faces, axis=1) > 0)]
    if len(faces):
        angles = np.arctan2(np.linalg.norm(np.cross(faces, plane), axis=1), np.abs(faces @ plane))
        result["normal_deg"] = float(np.degrees(np.sqrt(np.mean(angles**2))))

    if seam is not None:
        left = np.flatnonzero(x[0] < seam)
        right = np.flatnonzero(x[0] > seam)
        if len(left) and len(right):
            i, j = left[-1], right[0]
            pairs = valid[:, i] & valid[:, j]
            # Fit an independent intercept across the seam so the jump cannot tilt the plane.
            side = x[valid] > seam
            design = np.column_stack((coords, side - side.mean()))
            gradient, _, rank, _ = np.linalg.lstsq(design, heights, rcond=None)
            if rank == 3 and pairs.any():
                delta = y[pairs, j] - y[pairs, i] - gradient[0] * (x[pairs, j] - x[pairs, i])
                result["jump"] = float(np.percentile(np.abs(delta), 95))
    return result


def step_dimensions(distance, height, centers):
    """Measure signed rises and interior tread widths along an ascending distance axis."""
    distance, height, centers = (np.asarray(a, dtype=float) for a in (distance, height, centers))
    if (
        distance.ndim != 1
        or height.shape != distance.shape
        or centers.ndim != 1
        or len(centers) < 2
        or not all(np.isfinite(a).all() and (np.diff(a) > 0).all() for a in (distance, centers))
    ):
        raise ValueError("Expected an ordered profile and at least two ordered tread centers")
    spacing = np.diff(centers)
    levels = []
    for i, center in enumerate(centers):
        lo = center - spacing[max(i - 1, 0)] / 4
        hi = center + spacing[min(i, len(spacing) - 1)] / 4
        samples = height[(distance >= lo) & (distance <= hi) & np.isfinite(height)]
        levels.append(float(np.median(samples)) if len(samples) else None)
    rises, edges = [], []
    for i, (a, b) in enumerate(zip(levels[:-1], levels[1:], strict=True)):
        rises.append(b - a if a is not None and b is not None else None)
        edge = None
        if a is not None and b is not None and a != b:
            offset = (height - (a + b) / 2) * np.sign(b - a)
            hits = np.flatnonzero(
                (distance[:-1] >= centers[i])
                & (distance[1:] <= centers[i + 1])
                & (offset[:-1] < 0)
                & (offset[1:] >= 0)
            )
            if len(hits) == 1:
                k = hits[0]
                t = -offset[k] / (offset[k + 1] - offset[k])
                edge = float(distance[k] + t * (distance[k + 1] - distance[k]))
        edges.append(edge)
    widths = [
        b - a if a is not None and b is not None else None
        for a, b in zip(edges[:-1], edges[1:], strict=True)
    ]
    return {"rise": rises, "width": widths}
