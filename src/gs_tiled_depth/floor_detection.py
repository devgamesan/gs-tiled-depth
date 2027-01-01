"""Detect broad floors and ramps in centered Y-up coordinates."""

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

from .mesh_topology import _FACE_BATCH_SIZE, _face_adjacency_pairs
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


def _terrain_mask(faces, centers, areas, eligible, owner, best, voxel_size, vertex_count):
    """Reserve broad continuous sheets that compete for several poor plane fits."""
    ids = np.flatnonzero(eligible)
    if not len(ids):
        return np.zeros(len(faces), bool), []
    pairs = _face_adjacency_pairs(faces[ids], vertex_count)
    graph = csr_matrix(
        (np.ones(len(pairs), bool), (pairs[:, 0], pairs[:, 1])), shape=(len(ids), len(ids))
    )
    _, labels = connected_components(graph, directed=False)
    support = np.bincount(labels, weights=areas[ids])
    mask = np.zeros(len(faces), bool)
    groups: list[np.ndarray] = []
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
            groups.append(region)
    return mask, groups


def detect_floors(
    vertices: np.ndarray,
    faces: np.ndarray,
    voxel_size: float,
    *,
    include_groups: bool = False,
):
    """Yield disjoint floor masks with plane parameters, or None for local terrain.

    When ``include_groups`` is True, yield a 4-tuple whose last element is the
    list of independent face-index groups comprising the mask.
    """
    n_faces = len(faces)
    areas = np.empty(n_faces, dtype=np.float64)
    lengths = np.empty(n_faces, dtype=np.float64)
    centers = np.empty((n_faces, 3), dtype=np.float64)
    for start in range(0, n_faces, _FACE_BATCH_SIZE):
        stop = min(start + _FACE_BATCH_SIZE, n_faces)
        triangles = vertices[faces[start:stop]]
        cross = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
        areas[start:stop] = cross[:, 1] * 0.5
        lengths[start:stop] = np.linalg.norm(cross, axis=1)
        centers[start:stop] = triangles.mean(axis=1)
    seed = areas > 0.25 * lengths
    if not seed.any():
        return
    ground = _ground_band(centers, areas, seed, voxel_size)
    ground &= _ground_band(centers, areas, seed, voxel_size, width=40)
    seed &= ground
    if not seed.any():
        return
    points, weight = _height_map(centers[seed], areas[seed], voxel_size)

    # Peel off the strongest consensus before fitting the next level. Resolve
    # ramp transitions by nearest plane over all three vertices, not fit order.
    models = []
    owner = np.full(n_faces, -1, dtype=np.int32)
    best = np.full(n_faces, np.inf)
    distance = np.empty(n_faces, dtype=np.float64)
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
        vertex_distance = np.abs(vertices @ normal + offset)
        for start in range(0, n_faces, _FACE_BATCH_SIZE):
            stop = min(start + _FACE_BATCH_SIZE, n_faces)
            distance[start:stop] = vertex_distance[faces[start:stop]].max(axis=1)
        del vertex_distance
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
    del distance

    terrain, terrain_groups = _terrain_mask(
        faces,
        centers,
        areas,
        ground & ((areas > 0.43 * lengths) | ((owner >= 0) & (areas > 0.18 * lengths))),
        owner,
        best,
        voxel_size,
        len(vertices),
    )
    del best, lengths
    if terrain.any():
        owner[terrain] = -1
        yield (terrain, None, None, terrain_groups) if include_groups else (terrain, None, None)

    # Adjacent, nearly parallel fits at different heights on a continuous sheet
    # can split noisy ramps into artificial terraces. Keep such regions intact.
    ambiguous = np.zeros(len(faces), dtype=bool)
    if len(models) > 1:
        owned_ids = np.flatnonzero(owner >= 0)
        if len(owned_ids):
            local_pairs = _face_adjacency_pairs(faces[owned_ids], len(vertices))
            if len(local_pairs):
                pairs = owned_ids[local_pairs]
                left, right = owner[pairs].T
                borders = pairs[left != right]
                if len(borders):
                    normals = np.array([model[0] for model in models])
                    a, b = owner[borders].T
                    parallel = np.sum(normals[a] * normals[b], axis=1) > np.cos(np.deg2rad(1))
                    inclined = np.minimum(normals[a, 1], normals[b, 1]) < np.cos(np.deg2rad(1))
                    ambiguous[borders[parallel & inclined]] = True

    for index, (normal, offset) in enumerate(models):
        ids = np.flatnonzero(owner == index)
        if not len(ids):
            continue
        pairs = _face_adjacency_pairs(faces[ids], len(vertices))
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
        passing_groups: list[np.ndarray] = []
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
                passing_groups.append(region)
        if mask.any():
            # Use the entire accepted surface to avoid bias toward the high
            # or low points of periodic reconstruction noise.
            fitted = _fit(centers[mask], np.sqrt(areas[mask]))
            if fitted is not None:
                yield (mask, *fitted, passing_groups) if include_groups else (mask, *fitted)
