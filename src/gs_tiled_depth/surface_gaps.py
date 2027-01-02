"""Close small interior gaps supported by observations on a detected plane."""

import numpy as np
from scipy.spatial import cKDTree

from .console import Progress
from .console import log as log_message

_RAYCAST_BATCH_SIZE = 250_000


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


def _clearance_with_rim(centers, ring):
    """Return distances, nearest rim points, and unit centroid-to-rim directions."""
    edges = np.roll(ring, -1, axis=0) - ring
    # Bound pairwise temporaries on long contours.
    batch = max(1, 100_000 // len(ring))
    if len(centers) > batch:
        parts = [
            _clearance_with_rim(centers[i : i + batch], ring) for i in range(0, len(centers), batch)
        ]
        return (
            np.concatenate([part[0] for part in parts]),
            np.concatenate([part[1] for part in parts], axis=0),
            np.concatenate([part[2] for part in parts], axis=0),
        )
    edge_len_sq = np.sum(edges**2, axis=1)
    safe_len_sq = np.where(edge_len_sq > 0.0, edge_len_sq, 1.0)
    relative = centers[:, None] - ring
    t = np.where(edge_len_sq > 0.0, np.sum(relative * edges, axis=2) / safe_len_sq, 0.0)
    proj = ring + np.clip(t, 0.0, 1.0)[..., None] * edges
    delta = centers[:, None] - proj
    dists = np.linalg.norm(delta, axis=2)
    best_idx = np.argmin(dists, axis=1)
    rows = np.arange(len(centers))
    best_dists = dists[rows, best_idx]
    best_rim = proj[rows, best_idx]
    best_delta = delta[rows, best_idx]
    unit_dirs = np.zeros_like(best_delta, dtype=np.float64)
    nonzero = best_dists > 0.0
    if np.any(nonzero):
        unit_dirs[nonzero] = best_delta[nonzero] / best_dists[nonzero, None]
    return best_dists, best_rim, unit_dirs


class _IncrementalTopologyGuard:
    """Validate candidate caps one by one against existing and accepted faces."""

    def __init__(self, faces: np.ndarray, vertex_count: int) -> None:
        from .mesh_hole_filling import (
            _hole_edge_count_table,
            _hole_edge_count_table_large,
            _hole_face_key_table,
        )
        from .mesh_topology import _UINT32_MAX

        self._fits_packing = vertex_count <= _UINT32_MAX
        if self._fits_packing:
            self._edge_keys, self._edge_counts = _hole_edge_count_table(faces)
            self._face_lows, self._face_highs = _hole_face_key_table(faces)
            self._face_rows = None
        else:
            self._edge_keys, self._edge_counts = _hole_edge_count_table_large(faces)
            self._face_rows = np.unique(np.sort(np.asarray(faces, dtype=np.int64), axis=1), axis=0)
            self._face_lows = None
            self._face_highs = None
        self._extra_edge_counts: dict = {}
        self._accepted_face_triples: set[tuple[int, int, int]] = set()

    def try_add(self, cap: np.ndarray) -> bool:
        from .mesh_hole_filling import _hole_duplicate_in_table, _hole_edge_over_limit_large

        cap_faces = np.asarray(cap, dtype=np.int64)
        if not len(cap_faces) or np.any(
            (cap_faces[:, 0] == cap_faces[:, 1])
            | (cap_faces[:, 1] == cap_faces[:, 2])
            | (cap_faces[:, 2] == cap_faces[:, 0])
        ):
            return False

        edges = np.concatenate((cap_faces[:, [0, 1]], cap_faces[:, [1, 2]], cap_faces[:, [2, 0]]))
        edges.sort(axis=1)
        if self._fits_packing:
            patch_keys = (edges[:, 0].astype(np.uint64) << 32) | edges[:, 1].astype(np.uint64)
            patch_keys, patch_multiplicity = np.unique(patch_keys, return_counts=True)
            if len(self._edge_keys):
                positions = np.minimum(
                    np.searchsorted(self._edge_keys, patch_keys), len(self._edge_keys) - 1
                )
                existing = np.where(
                    self._edge_keys[positions] == patch_keys, self._edge_counts[positions], 0
                )
            else:
                existing = np.zeros(len(patch_keys), dtype=np.int64)
            extra = np.fromiter(
                (self._extra_edge_counts.get(int(key), 0) for key in patch_keys),
                dtype=np.int64,
                count=len(patch_keys),
            )
            if np.any(existing + extra + patch_multiplicity > 2):
                return False
        else:
            multiplicities: dict[tuple[int, int], int] = {}
            for edge in edges:
                key = (int(edge[0]), int(edge[1]))
                multiplicities[key] = multiplicities.get(key, 0) + 1
            patch_keys = list(multiplicities)
            patch_multiplicity = list(multiplicities.values())
            if any(
                _hole_edge_over_limit_large(
                    self._edge_keys,
                    self._edge_counts,
                    self._extra_edge_counts,
                    key,
                    multiplicity,
                )
                for key, multiplicity in zip(patch_keys, patch_multiplicity, strict=True)
            ):
                return False

        sorted_cap = np.sort(cap_faces, axis=1)
        if self._fits_packing:
            sorted_u64 = sorted_cap.astype(np.uint64)
            patch_lows = (sorted_u64[:, 0] << 32) | sorted_u64[:, 1]
            patch_highs = sorted_u64[:, 2]
        else:
            patch_lows = None
            patch_highs = None
        cap_triples: set[tuple[int, int, int]] = set()
        for position, face in enumerate(sorted_cap):
            triple = (int(face[0]), int(face[1]), int(face[2]))
            if triple in self._accepted_face_triples or triple in cap_triples:
                return False
            if patch_lows is not None:
                low = patch_lows[position]
                start = int(np.searchsorted(self._face_lows, low, side="left"))  # ty: ignore[no-matching-overload]
                stop = int(np.searchsorted(self._face_lows, low, side="right"))  # ty: ignore[no-matching-overload]
                if stop > start and np.any(
                    self._face_highs[start:stop] == patch_highs[position]  # ty: ignore[not-subscriptable]
                ):
                    return False
            elif _hole_duplicate_in_table(self._face_rows, face):  # ty: ignore[invalid-argument-type]
                return False
            cap_triples.add(triple)

        for key, multiplicity in zip(patch_keys, patch_multiplicity, strict=True):
            packed_key = int(key) if self._fits_packing else key  # ty: ignore[invalid-argument-type]
            self._extra_edge_counts[packed_key] = self._extra_edge_counts.get(packed_key, 0) + int(
                multiplicity
            )
        self._accepted_face_triples.update(cap_triples)
        return True


def _blocked(vertices, faces, centers, normals, voxel_size, log):
    """Check both sides of all proposed fills with one mesh acceleration structure."""
    import open3d as o3d

    log(f"[plane_flattening] indexing {len(faces):,} faces for gap raycasts")
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(
        o3d.core.Tensor(np.asarray(vertices, dtype=np.float32)),
        o3d.core.Tensor(np.asarray(faces, dtype=np.uint32)),
    )
    log(f"[plane_flattening] checking {len(centers):,} gap sample points with raycasts")
    blocked = np.empty(len(centers), dtype=bool)
    progress = Progress("[plane_flattening] gap raycast samples checked", emit=log)
    for start in range(0, len(centers), _RAYCAST_BATCH_SIZE):
        batch = slice(start, start + _RAYCAST_BATCH_SIZE)
        points = centers[batch]
        directions = normals[batch]
        rays = np.vstack(
            (np.column_stack((points, directions)), np.column_stack((points, -directions)))
        )
        distances = scene.cast_rays(o3d.core.Tensor(rays.astype(np.float32)))["t_hit"].numpy()
        blocked[batch] = distances.reshape(2, -1).min(axis=0) <= 8 * voxel_size
        progress.update(min(batch.stop, len(centers)), len(centers))
    return blocked


def fill_observed_gaps(
    vertices,
    faces,
    regions,
    voxel_size,
    evidence,
    *,
    source_origin=0.0,
    bridge_regions=(),
    log=log_message,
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
    log("[plane_flattening] looking for gaps with surface evidence")
    progress = Progress("[plane_flattening] looking for supported gap patches", emit=log)
    for cap, direction, ring in _candidates(vertices, faces, regions, voxel_size, source_origin):
        progress.heartbeat(f"candidate {metrics['candidate_loops']:,}")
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

    log("[plane_flattening] looking for bridges between contours")
    progress = Progress("[plane_flattening] looking for supported bridges", emit=log)
    runs = []
    for cap, direction, ring, samples, pair in contour_bridges(
        vertices, faces, bridge_regions, voxel_size, source_origin, metrics
    ):
        progress.heartbeat(f"candidate {metrics['candidate_bridges']:,}")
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
    blocked = _blocked(
        vertices, faces, centers, np.repeat(normals, lengths, axis=0), voxel_size, log
    )
    rejected = np.logical_or.reduceat(blocked, np.r_[0, np.cumsum(lengths)[:-1]])
    # Centroid rays can miss a small obstacle near a corner. Conservatively
    # veto overlapping bounds of unrelated triangles in the swept volume.
    accepted = []
    bridges = 0
    taken = set()
    if not rejected.all():
        log("[plane_flattening] indexing faces for gap overlap checks")
        low = vertices[faces[:, 0]].copy()
        high = low.copy()
        for column in (1, 2):
            points = vertices[faces[:, column]]
            np.minimum(low, points, out=low)
            np.maximum(high, points, out=high)
        spatial = cKDTree((low + high) * 0.5)
        radius = np.max(high - low) * 0.5
        guard = _IncrementalTopologyGuard(faces, len(vertices))
        candidates = np.flatnonzero(~rejected)
        log(f"[plane_flattening] checking {len(candidates):,} gap patches for overlap")
        progress = Progress("[plane_flattening] gap patches checked for overlap", emit=log)
        for index, i in enumerate(candidates):
            progress.update(index, len(candidates))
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
                    if not guard.try_add(cap):
                        continue
                    taken.update(links)
                    bridges += 1
                elif not guard.try_add(cap):
                    continue
                accepted.append(cap)
    if not accepted:
        return faces, metrics
    added = np.vstack(accepted)
    combined = np.vstack((faces, added))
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
