"""Detect broad floors and ramps in centered Y-up coordinates."""

import numpy as np
import trimesh
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

from .surface_geometry import join_fragments


def _height_map(centers, areas, voxel_size):
    # Sparse height histogram. Limit each bin's influence to one cell of coverage
    # so overlapping sheets and dense tessellation cannot dominate the fit.
    width = 2 * voxel_size
    bins = np.floor(centers / [width, voxel_size, width]).astype(np.int64)
    _, inverse = np.unique(bins, axis=0, return_inverse=True)
    inverse = inverse.ravel()
    weight = np.bincount(inverse, weights=areas)
    points = np.column_stack(
        [np.bincount(inverse, weights=areas * col) / weight for col in centers.T]
    )
    weight = np.minimum(weight, width**2)
    return points, weight


def _fit(points, scale):
    x, y, z = points.T
    design = np.column_stack((x, z, np.ones_like(x)))
    coeff, _, rank, _ = np.linalg.lstsq(design * scale[:, None], -y * scale, rcond=None)
    if rank < 3 or np.hypot(*coeff[:2]) > np.tan(np.deg2rad(15.00001)):
        return None
    normal = np.array([coeff[0], 1.0, coeff[1]])
    length = np.linalg.norm(normal)
    return normal / length, float(coeff[2] / length)


def _floor_plane(points, weight, voxel_size):
    if len(points) < 6 or weight.sum() < 64 * voxel_size**2:
        return None

    rng = np.random.default_rng(73)
    # Bound RANSAC work on large reconstructions. Sample proportional to support.
    sample = points[rng.choice(len(points), 4096, p=weight / weight.sum())]
    a, b, c = sample[:384].reshape(3, 128, 3)
    normals = np.cross(b - a, c - a)
    lengths = np.linalg.norm(normals, axis=1)
    valid = (lengths > 0) & (abs(normals[:, 1]) >= np.cos(np.deg2rad(15.00001)) * lengths)
    # Include level hypotheses even when local noise obscures the surface normal.
    candidates = [(np.array([0.0, 1.0, 0.0]), -y) for y in sample[:32, 1]]
    for normal, point in zip(normals[valid], a[valid], strict=True):
        normal = normal / normal[1]
        candidates.append((normal, -normal @ point))

    best = 0
    model = None
    for normal, offset in candidates:
        residual = (sample @ normal + offset) / voxel_size
        score = np.maximum(0, 1 - (residual / 0.25) ** 2).sum()
        if score > best:
            best = score
            model = normal, offset
    if model is None:
        return None

    normal, offset = model
    for _ in range(4):
        residual = (points @ normal + offset) / voxel_size
        support = np.abs(residual) < 0.25
        if weight[support].sum() < 64 * voxel_size**2:
            return None
        scale = np.sqrt(weight[support]) * (1 - (residual[support] / 0.25) ** 2)
        fitted = _fit(points[support], scale)
        if fitted is None:
            return None
        normal, offset = fitted
    return normal, offset


def _ground_band(centers, areas, seed, voxel_size, width=10):
    """Locate the bottom supported layer by projected area, ignoring sparse low outliers."""
    bins = np.floor(centers[:, [0, 2]] / (width * voxel_size)).astype(np.int64)
    _, cells = np.unique(bins, axis=0, return_inverse=True)
    cells = cells.ravel()
    ids = np.flatnonzero(seed)
    ids = ids[np.lexsort((centers[ids, 1], cells[ids]))]
    group = cells[ids]
    starts = np.r_[0, np.flatnonzero(np.diff(group)) + 1]
    cumulative = np.r_[0.0, np.cumsum(areas[ids])]
    totals = np.diff(np.r_[cumulative[starts], cumulative[-1]])
    supported = totals >= 8 * voxel_size**2
    targets = cumulative[starts] + totals * 0.15
    low = np.full(cells.max() + 1, np.nan)
    low[group[starts[supported]]] = centers[
        ids[np.searchsorted(cumulative[1:], targets[supported])], 1
    ]
    rise = centers[:, 1] - low[cells]
    if width > 10:
        # A larger neighborhood supplies evidence below roofs even where the
        # lower surface is locally missing. Allow relief across steep ramps.
        return ~(rise > width * voxel_size * 0.5)
    return (rise >= -3 * voxel_size) & (rise <= 4 * voxel_size)


def _terrain_mask(faces, centers, areas, eligible, owner, best, voxel_size):
    """Reserve broad continuous sheets that compete for several poor plane fits."""
    ids = np.flatnonzero(eligible)
    pairs = trimesh.graph.face_adjacency(faces=faces[ids])
    graph = csr_matrix(
        (np.ones(len(pairs), bool), (pairs[:, 0], pairs[:, 1])), shape=(len(ids), len(ids))
    )
    _, labels = connected_components(graph, directed=False)
    support = np.bincount(labels, weights=areas[ids])
    mask = np.zeros(len(faces), bool)
    order = np.argsort(labels)
    bounds = np.searchsorted(labels[order], np.arange(len(support) + 1))
    for group in np.flatnonzero(support >= 400 * voxel_size**2):
        region = ids[order[bounds[group] : bounds[group + 1]]]
        weights = areas[region]
        votes = np.bincount(owner[region] + 1, weights=weights)
        # Leave well-resolved planes and sharp ramp junctions to the planar path.
        if votes[1:].max(initial=0) >= 0.9 * support[group]:
            continue
        if weights[best[region] < 0.15 * voxel_size].sum() > 0.9 * support[group]:
            continue
        xz = centers[region][:, [0, 2]]
        delta = xz - np.average(xz, axis=0, weights=weights)
        covariance = (delta.T * weights) @ delta / weights.sum()
        if np.linalg.eigvalsh(covariance)[0] >= (4 * voxel_size) ** 2:
            mask[region] = True
    return mask


def detect_floors(vertices: np.ndarray, faces: np.ndarray, voxel_size: float):
    """Yield disjoint floor masks with plane parameters, or None for local terrain."""
    triangles = vertices[faces]
    cross = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    areas = cross[:, 1] * 0.5
    lengths = np.linalg.norm(cross, axis=1)
    seed = areas > 0.25 * lengths
    if not seed.any():
        return
    centers = triangles.mean(axis=1)
    del triangles, cross
    ground = _ground_band(centers, areas, seed, voxel_size)
    ground &= _ground_band(centers, areas, seed, voxel_size, width=40)
    seed &= ground
    if not seed.any():
        return
    points, weight = _height_map(centers[seed], areas[seed], voxel_size)

    # Peel off the strongest consensus before fitting the next level. Resolve
    # ramp transitions by nearest plane over all three vertices, not fit order.
    models = []
    owner = np.full(len(faces), -1, dtype=np.int32)
    best = np.full(len(faces), np.inf)
    for _ in range(16):
        plane = _floor_plane(points, weight, voxel_size)
        if plane is None:
            break
        normal, offset = plane
        residual = abs(points @ normal + offset)
        core = residual < 0.25 * voxel_size
        if not core.any():
            break
        tolerance = np.clip(
            9 * np.median(residual[residual < 0.75 * voxel_size]),
            0.25 * voxel_size,
            1.5 * voxel_size,
        )
        keep = residual > 0.75 * voxel_size
        points, weight = points[keep], weight[keep]
        distance = np.abs(vertices @ normal + offset)[faces].max(axis=1)
        closer = ground & (areas > 0.08 * lengths) & (distance <= tolerance) & (distance < best)
        # Secondary peaks in noisy level surfaces describe the same floor.
        # Preserve the strongest consensus wherever it already explains all
        # three vertices. Inclined transitions still use nearest-plane fitting.
        if normal[1] > np.cos(np.deg2rad(1)) and models:
            level = np.array([n[1] > np.cos(np.deg2rad(1)) for n, _ in models] + [False])
            closer &= ~level[owner]
        best[closer] = distance[closer]
        owner[closer] = len(models)
        models.append(plane)

    terrain = _terrain_mask(
        faces,
        centers,
        areas,
        ground & ((areas > 0.43 * lengths) | ((owner >= 0) & (areas > 0.18 * lengths))),
        owner,
        best,
        voxel_size,
    )
    if terrain.any():
        owner[terrain] = -1
        yield terrain, None, None

    # Adjacent, nearly parallel fits at different heights on a continuous sheet
    # can split noisy ramps into artificial terraces. Keep such regions intact.
    ambiguous = np.zeros(len(faces), dtype=bool)
    if len(models) > 1:
        pairs = trimesh.graph.face_adjacency(faces=faces)
        left, right = owner[pairs].T
        borders = pairs[(left >= 0) & (right >= 0) & (left != right)]
        normals = np.array([model[0] for model in models])
        a, b = owner[borders].T
        parallel = np.sum(normals[a] * normals[b], axis=1) > np.cos(np.deg2rad(1))
        inclined = np.minimum(normals[a, 1], normals[b, 1]) < np.cos(np.deg2rad(1))
        ambiguous[borders[parallel & inclined]] = True

    for index, (normal, offset) in enumerate(models):
        ids = np.flatnonzero(owner == index)
        if not len(ids):
            continue
        pairs = trimesh.graph.face_adjacency(faces=faces[ids])
        graph = csr_matrix(
            (np.ones(len(pairs), dtype=bool), (pairs[:, 0], pairs[:, 1])),
            shape=(len(ids), len(ids)),
        )
        _, labels = connected_components(graph, directed=False)
        # Check each island before grouping so a low obstacle cannot borrow floor support.
        area = np.bincount(labels, weights=areas[ids])
        signed = centers[ids] @ normal + offset
        bias = np.bincount(labels, weights=areas[ids] * signed) / area
        conflict = np.bincount(labels, weights=ambiguous[ids]) / np.bincount(labels)
        valid = (np.abs(bias) <= 0.25 * voxel_size) & (conflict < 0.02)
        ids, labels = ids[valid[labels]], labels[valid[labels]]
        if not len(ids):
            continue
        groups = join_fragments(faces[ids], vertices, labels, voxel_size)
        support = np.bincount(groups, weights=areas[ids])
        mask = np.zeros(len(faces), dtype=bool)
        order = np.argsort(groups)
        bounds = np.searchsorted(groups[order], np.arange(len(support) + 1))
        for group in np.flatnonzero(support >= 64 * voxel_size**2):
            region = ids[order[bounds[group] : bounds[group + 1]]]
            xz = centers[region][:, [0, 2]]
            weights = areas[region]
            delta = xz - np.average(xz, axis=0, weights=weights)
            covariance = (delta.T * weights) @ delta / weights.sum()
            if np.linalg.eigvalsh(covariance)[0] >= (2 * voxel_size) ** 2:
                mask[region] = True
        if mask.any():
            # Use the entire accepted surface to avoid bias toward the high
            # or low points of periodic reconstruction noise.
            fitted = _fit(centers[mask], np.sqrt(areas[mask]))
            if fitted is not None:
                yield mask, *fitted


def shared_floor_regions(vertices, faces, mask, voxel_size, floor_support, diagnostics):
    """Find broad planar sheets within the terrain left after semantic vetoes."""
    ids = np.flatnonzero(mask)
    triangles = vertices[faces[ids]]
    cross = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    # A steep connector must not let separate levels share a consensus.
    keep = cross[:, 1] > 0.86 * np.linalg.norm(cross, axis=1)
    ids = ids[keep]
    weights = cross[keep, 1] * 0.5
    centers = triangles[keep].mean(axis=1)
    del triangles, cross
    yield from _fit_connected_regions(
        vertices, faces, ids, centers, weights, voxel_size, floor_support, diagnostics, split=True
    )


def _fit_connected_regions(
    vertices, faces, ids, centers, weights, voxel_size, floor_support, diagnostics, *, split
):
    pairs = trimesh.graph.face_adjacency(faces=faces[ids])
    graph = csr_matrix(
        (np.ones(len(pairs), bool), (pairs[:, 0], pairs[:, 1])), shape=(len(ids), len(ids))
    )
    _, labels = connected_components(graph, directed=False)
    support = np.bincount(labels, weights=weights)
    order = np.argsort(labels)
    bounds = np.searchsorted(labels[order], np.arange(len(support) + 1))
    for group in np.flatnonzero(support >= 400 * voxel_size**2):
        rows = order[bounds[group] : bounds[group + 1]]
        points = centers[rows]
        area = weights[rows]
        region = ids[rows]
        record: dict = dict(area=float(support[group]), faces=len(region))
        record["partial"] = not split
        diagnostics.append(record)
        xz = points[:, [0, 2]]
        delta = xz - np.average(xz, axis=0, weights=area)
        if np.linalg.eigvalsh((delta.T * area) @ delta / area.sum())[0] < (4 * voxel_size) ** 2:
            record["reason"] = "narrow"
            continue

        # Give multiview floor seeds more weight without discarding uncertain geometry.
        seed = np.zeros(len(region), bool) if floor_support is None else floor_support[region]
        record["semantic_fraction"] = float(area[seed].sum() / area.sum())
        # Partial fits come from an ambiguous parent, so require positive
        # multiview support. Otherwise keep the original terrain correction.
        if not split and record["semantic_fraction"] < 0.15:
            record["reason"] = "insufficient_floor_evidence"
            continue
        base = area * (1.0 + seed)
        weight = base
        for _ in range(4):
            model = _fit(points, np.sqrt(weight))
            if model is None:
                break
            normal, offset = model
            residual = (points @ normal + offset) / (normal[1] * voxel_size)
            weight = base * np.maximum(0, 1 - residual**2) ** 2
        if model is None:
            record["reason"] = "unsupported_grade"
            continue
        core = abs(residual) <= 0.5
        record["inlier_fraction"] = float(area[core].sum() / area.sum())
        if record["inlier_fraction"] < 0.9:
            record["reason"] = "weak_consensus"
            # Cutting at a grade break can leave several unrelated islands.
            # Recheck their width, support and grade separately. Never peel
            # repeated bands off a slope to approximate it with terraces.
            if split and area[core].sum() >= 400 * voxel_size**2:
                yield from _fit_connected_regions(
                    vertices,
                    faces,
                    region[core],
                    points[core],
                    area[core],
                    voxel_size,
                    floor_support,
                    diagnostics,
                    split=False,
                )
            continue

        # Reject systematic departures from the fit, even if a global RMS
        # would hide a grade change near the edge of a large plaza.
        _, cells = np.unique(np.floor(delta / (20 * voxel_size)), axis=0, return_inverse=True)
        cells = cells.ravel()
        mass = np.bincount(cells, weights=area)
        bias = np.bincount(cells, weights=area * residual) / mass
        peak = float(np.max(abs(bias[mass >= 16 * voxel_size**2]), initial=0))
        record["max_bias_voxels"] = peak
        if peak > 0.22:
            record["reason"] = "grade_change"
            continue
        distance = abs(vertices[faces[region]] @ normal + offset).max(axis=1)
        within = distance <= normal[1] * voxel_size
        if area[within].sum() < 400 * voxel_size**2:
            record["reason"] = "vertex_outliers"
            continue
        accepted = region[within]
        record["reason"] = "supported"
        record["selected_faces"] = len(accepted)
        yield accepted, normal, offset
