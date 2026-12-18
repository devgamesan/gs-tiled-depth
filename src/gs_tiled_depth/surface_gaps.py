"""Close small interior gaps supported by observations on a detected plane."""

import numpy as np
from scipy.spatial import cKDTree


def _candidates(vertices, faces, regions, voxel_size, source_origin):
    from .mesh_hole_filling import _triangulate_simple_loop
    from .mesh_topology import _boundary_loops

    # A boundary shared with another surface is not a hole. Count mesh incidence
    # once rather than rebuilding an outside-face mask for every plane.
    degree = np.bincount(faces.ravel(), minlength=len(vertices))
    local = np.zeros_like(degree)
    incident = np.empty(len(vertices), dtype=np.int64)
    for ids, normal, offset in regions:
        patch = faces[ids]
        if not len(patch):
            continue
        np.add.at(local, patch.ravel(), 1)
        incident[patch] = np.arange(len(patch))[:, None]
        axis = np.argmax(np.abs(normal))
        for loop in _boundary_loops(patch):
            if len(loop) > 16 or np.any(local[loop] != degree[loop]):
                continue
            ring = vertices[loop]
            if np.linalg.norm(np.ptp(ring, axis=0)) > 4 * voxel_size:
                continue
            if np.max(abs(ring @ normal + offset)) > 0.5 * voxel_size:
                continue
            triangles = _triangulate_simple_loop(np.delete(ring - ring[0], axis, axis=1))
            if not triangles:
                continue
            # Reverse the open edges. On an exterior contour this produces
            # normals opposite the adjacent faces, even if the fitted normal
            # uses the other sign.
            cap = np.asarray(loop)[np.asarray(triangles)[:, ::-1]]
            a, b, c = vertices[patch[incident[loop]]].transpose(1, 0, 2)
            winding = np.sign(np.cross(b - a, c - a) @ normal)
            if not winding[0] or np.any(winding != winding[0]):
                continue
            direction = normal * winding[0]
            points = vertices[cap]
            for coords in (points, (points + source_origin).astype(np.float32)):
                a, b, c = coords.transpose(1, 0, 2)
                if np.any(np.cross(b - a, c - a) @ direction <= 2e-12):
                    break
            else:
                yield cap, direction, ring
        local[patch] = 0


def _clearance(centers, ring):
    """Bound evidence searches by the distance to the rim, excluding rim-only hits."""
    edges = np.roll(ring, -1, axis=0) - ring
    # Bound pairwise temporaries on long contours.
    batch = max(1, 100_000 // len(ring))
    if len(centers) > batch:
        return np.concatenate(
            [_clearance(centers[i : i + batch], ring) for i in range(0, len(centers), batch)]
        )
    relative = centers[:, None] - ring
    t = np.sum(relative * edges, axis=2) / np.sum(edges**2, axis=1)
    delta = relative - np.clip(t, 0, 1)[..., None] * edges
    return np.linalg.norm(delta, axis=2).min(axis=1)


def _blocked(vertices, faces, centers, normals, voxel_size):
    """Check both sides of all proposed fills with one mesh acceleration structure."""
    import open3d as o3d

    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(
        o3d.core.Tensor(np.asarray(vertices, dtype=np.float32)),
        o3d.core.Tensor(np.asarray(faces, dtype=np.uint32)),
    )
    rays = np.vstack((np.column_stack((centers, normals)), np.column_stack((centers, -normals))))
    distances = scene.cast_rays(o3d.core.Tensor(rays.astype(np.float32)))["t_hit"].numpy()
    return distances.reshape(2, -1).min(axis=0) <= 8 * voxel_size


def fill_observed_gaps(
    vertices, faces, regions, voxel_size, evidence, *, source_origin=0.0, bridge_regions=()
):
    """Append supported caps, retaining all original face indices and vertex positions."""
    metrics = dict(
        bridged_contours=0,
        bridge_faces=0,
        open_edges=0,
        contours=0,
        nearby_contours=0,
        coplanar_contours=0,
        supported_contours=0,
        candidate_bridges=0,
        candidate_loops=0,
        filled_loops=0,
        filled_faces=0,
        filled_area=0.0,
    )
    if evidence is None or not len(evidence["positions"]) or not len(faces):
        return faces, metrics

    tree = None
    caps, normals = [], []
    for cap, direction, ring in _candidates(vertices, faces, regions, voxel_size, source_origin):
        metrics["candidate_loops"] += 1
        if tree is None:
            tree = cKDTree(evidence["positions"])
        centers = vertices[cap].mean(axis=1)
        distances, _ = tree.query(centers)
        tolerance = min(evidence["tolerance"], 0.5 * voxel_size)
        if np.any(distances > tolerance) or np.any(distances >= _clearance(centers, ring)):
            continue
        caps.append(cap)
        normals.append(direction)
    cap_count = len(caps)
    from .floor_contours import bridges as contour_bridges

    runs = []
    for cap, direction, ring, samples, pair in contour_bridges(
        vertices, faces, bridge_regions, voxel_size, source_origin, metrics
    ):
        metrics["candidate_bridges"] += 1
        if tree is None:
            tree = cKDTree(evidence["positions"])
        distances, nearest = tree.query(samples)
        if np.any(distances >= _clearance(samples, ring)) or np.any(
            distances > min(evidence["tolerance"], 0.25 * voxel_size)
        ):
            continue
        if np.max(abs((evidence["positions"][nearest] - samples) @ direction)) > 0.1 * voxel_size:
            continue
        caps.append(cap)
        normals.append(direction)
        runs.append(pair)
    metrics["supported_contours"] = len(runs)
    if not caps:
        return faces, metrics

    del tree
    lengths = np.array([len(cap) for cap in caps])
    centers = vertices[np.vstack(caps)].mean(axis=1)
    blocked = _blocked(vertices, faces, centers, np.repeat(normals, lengths, axis=0), voxel_size)
    rejected = np.logical_or.reduceat(blocked, np.r_[0, np.cumsum(lengths)[:-1]])
    # Centroid rays can miss a small obstacle near a corner. Conservatively
    # veto overlapping bounds of unrelated triangles in the swept volume.
    accepted = []
    bridges = 0
    taken = set()
    if not rejected.all():
        low = vertices[faces[:, 0]].copy()
        high = low.copy()
        for column in (1, 2):
            points = vertices[faces[:, column]]
            np.minimum(low, points, out=low)
            np.maximum(high, points, out=high)
        spatial = cKDTree((low + high) * 0.5)
        radius = np.max(high - low) * 0.5
        for i in np.flatnonzero(~rejected):
            cap = caps[i]
            rim = np.unique(cap)
            extent = np.abs(normals[i]) * (8 * voxel_size)
            lower = vertices[rim].min(0) - extent
            upper = vertices[rim].max(0) + extent
            ids = spatial.query_ball_point(
                (lower + upper) * 0.5, radius + np.max(upper - lower) * 0.5, p=np.inf
            )
            overlap = ((low[ids] < upper) & (high[ids] > lower)).all(axis=1)
            if np.isin(faces[ids][overlap], rim).any(axis=1).all():
                if i >= cap_count:
                    links = set(runs[i - cap_count])
                    if links & taken or _overlaps(
                        vertices, cap, [faces[ids][overlap], *accepted], normals[i], voxel_size
                    ):
                        continue
                    taken.update(links)
                    bridges += 1
                accepted.append(cap)
    if not accepted:
        return faces, metrics
    added = np.vstack(accepted)
    from .mesh_topology import edge_topology_counts

    combined = np.vstack((faces, added))
    if (
        edge_topology_counts(combined, len(vertices))["non_manifold_edges"]
        > edge_topology_counts(faces, len(vertices))["non_manifold_edges"]
    ):
        return faces, metrics
    a, b, c = vertices[added].transpose(1, 0, 2)
    area = np.linalg.norm(np.cross(b - a, c - a), axis=1).sum() / 2
    metrics.update(
        bridged_contours=bridges,
        bridge_faces=sum(map(len, accepted[-bridges:])) if bridges else 0,
        filled_loops=len(accepted) - bridges,
        filled_faces=len(added),
        filled_area=float(area),
    )
    return combined, metrics


def _overlaps(vertices, cap, accepted, normal, voxel_size):
    """Separating-axis test for projected triangles, allowing common edges."""
    if not accepted:
        return False
    proposed = vertices[cap]
    previous = vertices[np.vstack(accepted)]
    low = previous.min(axis=1)
    high = previous.max(axis=1)
    for triangle in proposed:
        nearby = ((high >= triangle.min(0)) & (low <= triangle.max(0))).all(axis=1)
        for other in previous[nearby]:
            sides = np.vstack([np.roll(t, -1, axis=0) - t for t in (triangle, other)])
            axes = np.cross(normal, sides).T
            a = (triangle - triangle[0]) @ axes
            b = (other - triangle[0]) @ axes
            overlap = np.minimum(a.max(0), b.max(0)) - np.maximum(a.min(0), b.min(0))
            if (overlap > 1e-10 * voxel_size**2).all():
                return True
    return False
