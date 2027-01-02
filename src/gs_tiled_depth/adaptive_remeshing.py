"""Bounded adaptive remeshing on an assembled triangle mesh."""

from __future__ import annotations

from collections import Counter, deque
from itertools import product
from typing import Any

import numpy as np
import trimesh
from scipy.spatial import cKDTree

from .mesh_validation import validate_local_edit, validate_mesh_topology

_MAX_PATCH_FACES = 4096
_MAX_PATCH_TRIALS = 128
_GEOMETRY_SAMPLE_SIZE = 100_000
_EPS = 1e-12


def _triangle_geometry(triangles):
    sides = np.roll(triangles, -1, axis=1) - triangles
    lengths = np.linalg.norm(sides, axis=2)
    cross = np.cross(sides[:, 0], -sides[:, 2])
    double_area = np.linalg.norm(cross, axis=1)
    cosine = -np.einsum("fji,fji->fj", sides, np.roll(sides, 1, axis=1))
    sine = np.broadcast_to(double_area[:, None], cosine.shape)
    angles = np.degrees(np.arctan2(sine, cosine))
    # Longest side divided by its altitude, normalized to 1 for equilateral faces.
    aspect = np.sqrt(3) * 0.5 * lengths.max(axis=1) ** 2 / np.maximum(double_area, _EPS)
    return lengths, cross, double_area, angles.min(axis=1), aspect


def _quality(vertices, faces):
    if not len(faces):
        return {}
    stride = max(1, (len(faces) + _GEOMETRY_SAMPLE_SIZE - 1) // _GEOMETRY_SAMPLE_SIZE)
    lengths, _, _, angle, aspect = _triangle_geometry(vertices[faces[::stride]])
    degenerate = 0
    for start in range(0, len(faces), _GEOMETRY_SAMPLE_SIZE):
        _, _, area, _, _ = _triangle_geometry(
            vertices[faces[start : start + _GEOMETRY_SAMPLE_SIZE]]
        )
        degenerate += np.count_nonzero(area <= 2 * _EPS)

    def summary(values):
        return {
            key: float(value)
            for key, value in zip(
                ("p05", "median", "p95"), np.percentile(values, [5, 50, 95]), strict=True
            )
        }

    return {
        "triangles": len(faces),
        "degenerate_triangles": int(degenerate),
        "sampled_triangles": len(angle),
        "edge_length": summary(lengths),
        "aspect_ratio": summary(aspect),
        "min_angle_degrees": summary(angle),
    }


def _normals(vertices, faces):
    a, b, c = vertices[faces].transpose(1, 0, 2)
    cross = np.cross(b - a, c - a)
    return cross / np.maximum(np.linalg.norm(cross, axis=1, keepdims=True), _EPS)


def _valid_replacement(vertices, faces, reference_normals):
    _, cross, area, _, _ = _triangle_geometry(vertices[faces])
    return bool(np.all(area > 2 * _EPS) and np.all(np.sum(cross * reference_normals, axis=1) > 0))


def _edge_key(a, b):
    return (a, b) if a < b else (b, a)


def _directed_edge(face, edge):
    for a, b, c in zip(face, np.roll(face, -1), np.roll(face, -2), strict=True):
        if _edge_key(a, b) == edge:
            return a, b, c
    raise ValueError("Edge is missing from its incident face")


class _Patch:
    def __init__(self, vertices, faces, editable, locked, labels, settings):
        self.vertices = vertices.copy()
        self.initial_vertices = vertices
        self.anchors = vertices.copy()
        self.faces = faces.copy()
        self.editable = editable.copy()
        self.labels = labels.copy() if labels is not None else None
        self.locked = locked.copy()
        self.settings = settings
        self.feature_angle = max(np.radians(settings["feature_angle_degrees"]), _EPS)
        self.feature_cosine = np.cos(self.feature_angle)
        self.edits: Counter[str] = Counter()
        self.max_displacement = 0.0
        self.original_face_ids = np.arange(len(faces), dtype=np.int64)
        self.touched_original = np.zeros(len(faces), dtype=bool)
        self.modified = np.zeros(len(faces), dtype=bool)
        self.feature_edges = set()
        _, _, _, _, self.feature_edges, self.locked, _ = self.adjacency()

    def adjacency(self):
        edges = {}
        incidents = [set() for _ in self.vertices]
        neighbors = [set() for _ in self.vertices]
        for index, (a, b, c) in enumerate(self.faces):
            for start, stop in ((a, b), (b, c), (c, a)):
                edges.setdefault(_edge_key(start, stop), []).append(index)
                incidents[start].add(index)
                neighbors[start].add(stop)
                neighbors[stop].add(start)
        normals = _normals(self.vertices, self.faces)
        protected = set()
        locked = self.locked.copy()
        curvature = np.zeros(len(self.vertices))
        for edge, pair in edges.items():
            a, b = edge
            if len(pair) != 2:
                protected.add(edge)
                locked[[a, b]] = True
                continue
            left, right = pair
            dot = float(np.clip(normals[left] @ normals[right], -1, 1))
            angle = np.arccos(dot)
            curvature[[a, b]] = np.maximum(curvature[[a, b]], angle)
            if (
                edge in self.feature_edges
                or not self.editable[pair].all()
                or angle >= self.feature_angle
                or (self.labels is not None and self.labels[left] != self.labels[right])
            ):
                protected.add(edge)
                locked[[a, b]] = True
        scale = np.minimum(1, curvature / self.feature_angle)
        target = self.settings["max_edge_length"] - scale * (
            self.settings["max_edge_length"] - self.settings["min_edge_length"]
        )
        return edges, incidents, neighbors, normals, protected, locked, target

    def edges_pass(self, operation, growth_budget):
        edges, incidents, neighbors, normals, protected, locked, target = self.adjacency()
        candidates = [
            (
                float(np.linalg.norm(self.vertices[a] - self.vertices[b]))
                / min(target[a], target[b]),
                (a, b),
            )
            for a, b in edges
            if (a, b) not in protected
        ]
        candidates.sort(reverse=operation == "split")
        occupied = set()
        keep = np.ones(len(self.faces), dtype=bool)
        added_faces = []
        added_vertices = []
        added_labels = []
        remaining_growth = growth_budget
        for ratio, edge in candidates:
            a, b = edge
            pair = edges[edge]
            adjacent = self.faces[pair]
            opposite = [int(next(x for x in row if x not in edge)) for row in adjacent]
            if len(set(opposite)) != 2:
                continue
            if operation == "split":
                if ratio <= 4 / 3 or remaining_growth < 2:
                    break
                if self.locked[a] and self.locked[b]:
                    continue
                touched = set(adjacent.ravel())
                if touched & occupied:
                    continue
                position = (self.vertices[a] + self.vertices[b]) * 0.5
                new_id = len(self.vertices) + len(added_vertices)
                replacement = []
                for row in adjacent:
                    p, q, r = _directed_edge(row, edge)
                    replacement.extend(((p, new_id, r), (new_id, q, r)))
                removed = pair
                sources = [pair[0], pair[0], pair[1], pair[1]]
                added_vertices.append(position)
                remaining_growth -= 2
            elif operation == "collapse":
                if ratio >= 0.8:
                    break
                if locked[a] or locked[b] or neighbors[a] & neighbors[b] != set(opposite):
                    continue
                removed = sorted(incidents[a] | incidents[b])
                touched = set(self.faces[removed].ravel())
                if touched & occupied:
                    continue
                # Keep an existing point on the source surface and enforce both endpoint budgets.
                shift = float(np.linalg.norm(self.anchors[b] - self.vertices[a]))
                if shift > self.settings["max_displacement"]:
                    continue
                sources = [index for index in removed if index not in pair]
                replacement = self.faces[sources].copy()
                replacement[replacement == b] = a
                if not len(replacement) or not _valid_replacement(
                    self.vertices, replacement, normals[sources]
                ):
                    continue
                # Keep the survivor at its anchor after collapse, so the removed
                # endpoint's cumulative displacement cannot increase in relaxation.
                self.locked[a] = True
                self.max_displacement = max(self.max_displacement, shift)
                remaining_growth += 2
            else:
                touched = set(adjacent.ravel())
                if touched & occupied:
                    continue
                c, d = opposite
                if _edge_key(c, d) in edges:
                    continue
                p, q, _ = _directed_edge(adjacent[0], edge)
                q2, p2, _ = _directed_edge(adjacent[1], edge)
                if (p2, q2) != (p, q):
                    continue
                replacement = np.array([(c, p, d), (d, q, c)])
                old = self.vertices[adjacent]
                new = self.vertices[replacement]
                if (
                    _triangle_geometry(new)[3].min() <= _triangle_geometry(old)[3].min() + 0.01
                    or not _valid_replacement(self.vertices, replacement, normals[pair])
                    or not _valid_replacement(self.vertices, replacement, normals[pair[::-1]])
                ):
                    continue
                removed = pair
                sources = pair
            keep[removed] = False
            orig = self.original_face_ids[removed]
            self.touched_original[orig[orig >= 0]] = True
            added_faces.extend(replacement)
            occupied.update(touched)
            if self.labels is not None:
                added_labels.extend(self.labels[sources])
            self.edits[operation] += 1
        if not added_faces:
            return
        if added_vertices:
            self.vertices = np.vstack((self.vertices, added_vertices))
            self.anchors = np.vstack((self.anchors, added_vertices))
            self.locked = np.append(self.locked, np.zeros(len(added_vertices), dtype=bool))
        self.faces = np.vstack((self.faces[keep], added_faces))
        self.editable = np.append(self.editable[keep], np.ones(len(added_faces), dtype=bool))
        self.original_face_ids = np.append(
            self.original_face_ids[keep], np.full(len(added_faces), -1, dtype=np.int64)
        )
        self.modified = np.append(self.modified[keep], np.ones(len(added_faces), dtype=bool))
        if self.labels is not None:
            self.labels = np.append(self.labels[keep], added_labels)

    def relax(self, reference_triangles, lower, upper):
        import open3d as o3d

        _, incidents, neighbors, normals, _, locked, target = self.adjacency()
        indices = np.array(
            [i for i in np.flatnonzero(~locked) if len(neighbors[i]) >= 3], dtype=np.int64
        )
        budget = self.settings["max_displacement"]
        if not len(indices) or budget == 0:
            return
        scene = o3d.t.geometry.RaycastingScene(nthreads=1)
        scene.add_triangles(
            o3d.core.Tensor(reference_triangles.reshape(-1, 3).astype(np.float32)),
            o3d.core.Tensor(
                np.arange(reference_triangles.size // 3, dtype=np.uint32).reshape(-1, 3)
            ),
        )
        points = self.vertices[indices]
        shifts = np.empty_like(points)
        vertex_normals = np.empty_like(points)
        for row, i in enumerate(indices):
            norm = normals[list(incidents[i])].sum(axis=0)
            vertex_normals[row] = norm / max(np.linalg.norm(norm), _EPS)
            shifts[row] = self.vertices[sorted(neighbors[i])].mean(axis=0) - self.vertices[i]
        shifts -= np.sum(shifts * vertex_normals, axis=1)[:, None] * vertex_normals
        length = np.linalg.norm(shifts, axis=1)
        amounts = np.minimum(
            0.35, np.minimum(budget, target[indices] * 0.25) / np.maximum(length, _EPS)
        )
        closest = scene.compute_closest_points(
            o3d.core.Tensor((points + shifts * amounts[:, None]).astype(np.float32)), nthreads=1
        )
        projected = closest["points"].numpy()
        near_normals = closest["primitive_normals"].numpy()
        displacement = np.linalg.norm(projected - self.anchors[indices], axis=1)
        acceptable = (
            (displacement <= budget)
            & (np.sum(vertex_normals * near_normals, axis=1) >= self.feature_cosine)
            & np.all((projected > lower) & (projected < upper), axis=1)
        )
        for row in np.flatnonzero(acceptable):
            i = indices[row]
            point = self.vertices[i].copy()
            faces = self.faces[sorted(incidents[i])]
            old_minimum = _triangle_geometry(self.vertices[faces])[3].min()
            self.vertices[i] = projected[row]
            new_minimum = _triangle_geometry(self.vertices[faces])[3].min()
            if new_minimum <= old_minimum + 0.01 or not _valid_replacement(
                self.vertices, faces, normals[sorted(incidents[i])]
            ):
                self.vertices[i] = point
            else:
                self.max_displacement = max(self.max_displacement, float(displacement[row]))
                self.edits["relax"] += 1
                inc = sorted(incidents[i])
                self.modified[inc] = True
                orig = self.original_face_ids[inc]
                self.touched_original[orig[orig >= 0]] = True


def _thin_surface_vertices(vertices, faces, editable, distance):
    """Identify vertices near another surface along either normal direction."""
    import open3d as o3d

    locked = np.zeros(len(vertices), dtype=bool)
    if distance <= 0 or not np.any(editable):
        return locked
    ids = np.unique(faces[editable].ravel())
    face_normals = _normals(vertices, faces)
    normals = np.zeros_like(vertices)
    np.add.at(normals, faces.ravel(), np.repeat(face_normals, 3, axis=0))
    norms = np.linalg.norm(normals[ids], axis=1)
    directions = normals[ids] / np.maximum(norms[:, None], _EPS)
    valid = norms > _EPS
    ids, directions = ids[valid], directions[valid]
    if not len(ids):
        return locked
    shift = max(1e-7, distance * 1e-4)
    scene = o3d.t.geometry.RaycastingScene(nthreads=1)
    scene.add_triangles(
        o3d.core.Tensor(vertices.astype(np.float32)),
        o3d.core.Tensor(faces.astype(np.uint32)),
    )
    for sign in (-1, 1):
        rays = np.hstack((vertices[ids] + directions * (sign * shift), sign * directions))
        hit = scene.cast_rays(o3d.core.Tensor(rays.astype(np.float32)), nthreads=1)
        hit_distance = hit["t_hit"].numpy()
        candidate = np.flatnonzero(hit_distance < distance)
        triangles = faces[hit["primitive_ids"].numpy()[candidate]]
        nonincident = ~np.any(triangles == ids[candidate, None], axis=1)
        locked[ids[candidate[nonincident]]] = True
    return locked


def _bounded_patches(vertices, faces, max_length, displacement, guard, protected_face_mask=None):
    """Yield a cell and its complete intersection neighborhood using a face AABB index."""
    cell_size = max(max_length * 16, 4 * displacement)
    centers = np.empty((len(faces), 3))
    radii = np.empty(len(faces))
    priority = np.empty(len(faces), dtype=bool)
    for start in range(0, len(faces), _GEOMETRY_SAMPLE_SIZE):
        end = min(start + _GEOMETRY_SAMPLE_SIZE, len(faces))
        triangles = vertices[faces[start:end]]
        lo = triangles.min(axis=1)
        hi = triangles.max(axis=1)
        centers[start:end] = (lo + hi) * 0.5
        radii[start:end] = (hi - lo).max(axis=1) * 0.5
        length, _, _, angle, _ = _triangle_geometry(triangles)
        face_priority = (angle < 30) | (length.max(axis=1) > 4 * max_length / 3)
        if protected_face_mask is not None:
            face_priority &= ~protected_face_mask[start:end]
        priority[start:end] = face_priority
    origin = vertices.min(axis=0) - cell_size * 0.5
    cells = np.floor((centers - origin) / cell_size).astype(np.int64)
    order = np.lexsort(cells.T[::-1])
    breaks = np.flatnonzero(np.any(np.diff(cells[order], axis=0), axis=1)) + 1
    starts = np.r_[0, breaks]
    ranks = np.add.reduceat(priority[order], starts)
    # Favor cells containing several candidate defects and bound trials on dense scenes.
    eligible = np.flatnonzero(ranks > 0)
    if not len(eligible):
        return
    ranking = eligible[np.argsort(-ranks[eligible], kind="stable")]
    powers = np.ceil(np.log2(np.maximum(1, radii / (cell_size * 0.25)))).astype(np.int64)
    indices = []
    for power in np.unique(powers):
        ids = np.flatnonzero(powers == power)
        indices.append((ids, cKDTree(centers[ids]), float(radii[ids].max())))
    pending = deque(
        (
            origin + cells[order[starts[index]]] * cell_size,
            np.full(3, cell_size, dtype=np.float64),
            0,
        )
        for index in ranking[:_MAX_PATCH_TRIALS]
    )
    trials = 0
    queries = 0
    while pending and trials < _MAX_PATCH_TRIALS and queries < _MAX_PATCH_TRIALS * 4:
        lower, extent, depth = pending.popleft()
        queries += 1
        upper = lower + extent
        middle = lower + extent * 0.5
        half_span = float(extent.max()) * 0.5
        candidates = []
        for ids, tree, radius in indices:
            nearby = np.asarray(
                tree.query_ball_point(middle, half_span + radius + guard, p=np.inf),
                dtype=np.int64,
            )
            if len(nearby):
                candidates.append(ids[nearby])
        if not candidates:
            continue
        ids = np.sort(np.concatenate(candidates))
        triangles = vertices[faces[ids]]
        overlap = np.all(triangles.max(axis=1) >= lower - guard, axis=1) & np.all(
            triangles.min(axis=1) <= upper + guard, axis=1
        )
        local_ids = ids[overlap]
        if len(local_ids) > _MAX_PATCH_FACES and depth < 3:
            local_triangles = triangles[overlap]
            local_span = local_triangles.max(axis=(0, 1)) - local_triangles.min(axis=(0, 1))
            split_axes = (local_span > 2 * guard) & (extent * 0.5 > 2 * guard)
            if np.any(split_axes):
                child_extent = np.where(split_axes, extent * 0.5, extent)
                axis_choices = [(0, 1) if split else (0,) for split in split_axes]
                child_offsets = np.asarray(list(product(*axis_choices)), dtype=np.float64)
                pending.extendleft(
                    (lower + offset * child_extent, child_extent, depth + 1)
                    for offset in child_offsets[::-1]
                )
            else:
                trials += 1
                yield lower, upper, None
        elif len(local_ids):
            trials += 1
            yield lower, upper, local_ids if len(local_ids) <= _MAX_PATCH_FACES else None


def _quality_not_regressed(old, new):
    # Use both tails so improvement in ordinary faces does not conceal worse slivers.
    old_angle, new_angle = old["min_angle_degrees"], new["min_angle_degrees"]
    old_aspect, new_aspect = old["aspect_ratio"], new["aspect_ratio"]
    return (
        new_angle["p05"] >= old_angle["p05"] - 0.1 and new_aspect["p95"] <= old_aspect["p95"] * 1.01
    )


def _quality_strictly_improved(old, new):
    old_angle, new_angle = old["min_angle_degrees"], new["min_angle_degrees"]
    old_aspect, new_aspect = old["aspect_ratio"], new["aspect_ratio"]
    return (
        new_angle["p05"] > old_angle["p05"] + 0.1
        or new_angle["median"] > old_angle["median"] + 0.1
        or new_aspect["p95"] < old_aspect["p95"] * 0.99
        or new_aspect["median"] < old_aspect["median"] * 0.99
    )


def _quality_improved(old, new):
    return _quality_not_regressed(old, new) and _quality_strictly_improved(old, new)


def _patch_quality_gate(before, after, editable_before, editable_after, settings, voxel):
    opts = {"max_reported_locations": 16}
    validation = validate_local_edit(
        before,
        after,
        voxel_size=voxel,
        max_surface_error=settings["max_surface_error"],
        settings=opts,
        sample_count=max(1024, min(8192, 8 * len(after.faces))),
    )
    reasons = list(validation["reasons"])
    if reasons:
        return reasons, {}
    counts = validation["after"]["counts"]
    if counts["self_intersections"] or counts["t_junctions"]:
        # Aggregate counts can hide a new defect when another disappears.
        edited = validate_mesh_topology(
            after, voxel_size=voxel, settings=opts, return_details=True
        )["_details"]
        if any(
            editable_after[a] or editable_after[b] for a, b in edited["self_intersection_pairs"]
        ):
            reasons.append("edited_faces_intersect")
        if edited["t_junctions"]:
            original = validate_mesh_topology(
                before, voxel_size=voxel, settings=opts, return_details=True
            )["_details"]["t_junctions"]
            original_keys = {(j["vertex"], tuple(j["edge"])) for j in original}
            if any(
                (j["vertex"], tuple(j["edge"])) not in original_keys for j in edited["t_junctions"]
            ):
                reasons.append("new_t_junction")
    if reasons:
        return reasons, {}

    # Include editable face centers and vertices so an unchanged halo cannot
    # dilute local error. Query the whole neighborhood for shifted boundaries.
    err_ab, normal_ab = _patch_surface_error(before, after, editable_before)
    err_ba, normal_ba = _patch_surface_error(after, before, editable_after)
    distances = np.r_[err_ab, err_ba]
    normals = np.r_[normal_ab, normal_ba]
    error = dict(validation["surface_error"])
    error.update(
        edited_symmetric_p95=float(np.percentile(distances, 95)),
        edited_symmetric_max=float(distances.max()),
        edited_normal_degrees_p95=float(np.percentile(normals, 95)),
        edited_normal_degrees_max=float(normals.max()),
    )
    # Surface checks gate on bidirectional P95 (symmetric_p95 and edited_symmetric_p95).
    # Maximum distances (*_max) are recorded for reporting and do not veto a patch
    # on their own when P95 stays within max_surface_error.
    if error["edited_symmetric_p95"] > settings["max_surface_error"]:
        reasons.append("edited_surface_error_exceeded")
    return reasons, error


def _patch_surface_error(source, target, editable):
    import open3d as o3d

    triangles = source.triangles[editable]
    samples = np.vstack((triangles.mean(axis=1), triangles.reshape(-1, 3)))
    normals = source.face_normals[editable]
    scene = o3d.t.geometry.RaycastingScene(nthreads=1)
    scene.add_triangles(
        o3d.core.Tensor(np.asarray(target.vertices, dtype=np.float32)),
        o3d.core.Tensor(np.asarray(target.faces, dtype=np.uint32)),
    )
    closest = scene.compute_closest_points(o3d.core.Tensor(samples.astype(np.float32)), nthreads=1)
    distances = np.linalg.norm(samples - closest["points"].numpy(), axis=1)
    # At vertices many faces tie for closest point and can have distinct normals.
    dots = np.sum(normals * closest["primitive_normals"].numpy()[: len(normals)], axis=1)
    return distances, np.degrees(np.arccos(np.clip(dots, -1.0, 1.0)))


def _seam_constraints(points, faces, seam_planes, tolerance):
    protected = np.zeros(len(faces), dtype=bool)
    locked = np.zeros(len(points), dtype=bool)
    for axis, raw_planes in (seam_planes or {}).items():
        planes = np.sort(np.asarray(raw_planes))
        if not len(planes):
            continue
        coords = points[:, axis]
        ids = np.searchsorted(planes, coords)
        high = planes[np.minimum(ids, len(planes) - 1)]
        low = planes[np.maximum(ids - 1, 0)]
        locked |= (np.abs(coords - high) <= tolerance) | (np.abs(coords - low) <= tolerance)
        face_coords = coords[faces]
        low_id = np.searchsorted(planes, face_coords.min(axis=1) - tolerance)
        high_id = np.searchsorted(planes, face_coords.max(axis=1) + tolerance, side="right")
        protected |= high_id > low_id
    return protected, locked


def adaptive_remesh(
    mesh: trimesh.Trimesh,
    settings: dict[str, Any],
    *,
    log=None,
    metrics: dict[str, Any] | None = None,
    protected_face_mask: np.ndarray | None = None,
    semantic_labels: np.ndarray | None = None,
    seam_planes: dict[int, np.ndarray] | None = None,
    seam_tolerance: float = 0.0,
    validation_voxel_size: float | None = None,
) -> trimesh.Trimesh:
    """Apply feature-constrained remeshing to disjoint bounded regions."""
    if not settings.get("enabled", False):
        return mesh
    vertices = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    if not np.all(np.isfinite(vertices)):
        if metrics is not None:
            metrics["skipped_reasons"] = {"nonfinite_vertices": 1}
        return mesh
    if not len(faces):
        if metrics is not None:
            metrics.update(input_faces=0, output_faces=0, accepted_patches=0)
        return mesh
    if protected_face_mask is not None and protected_face_mask.shape != (len(faces),):
        raise ValueError("Remeshing protection mask does not match the face count")
    if semantic_labels is not None and semantic_labels.shape != (len(faces),):
        raise ValueError("Remeshing semantic labels do not match the face count")
    keep = np.ones(len(faces), dtype=bool)
    updated_ids, updated_points, extra_points, extra_faces = [], [], [], []
    vertex_count = len(vertices)
    nfaces = len(faces)
    max_supported_growth = _MAX_PATCH_TRIALS * _MAX_PATCH_FACES
    max_faces = int(
        min(nfaces + max_supported_growth, nfaces * settings["max_triangle_growth_ratio"])
    )
    rejected: Counter[str] = Counter()
    skipped: Counter[str] = Counter()
    edits: Counter[str] = Counter()
    max_displacement = 0.0
    accepted = 0
    rolled_back = 0
    surface_error: dict[str, float] = {}
    references = _quality(vertices, faces)
    voxel = settings["min_edge_length"] if validation_voxel_size is None else validation_voxel_size
    # The topology validator considers vertex-edge proximity within one tenth
    # of a voxel. Keep edits this far from other cells and include nearby faces.
    guard = 0.1 * voxel + 1e-8
    for lower, upper, ids in _bounded_patches(
        vertices,
        faces,
        settings["max_edge_length"],
        settings["max_displacement"],
        guard,
        protected_face_mask=protected_face_mask,
    ):
        if ids is None:
            skipped["patch_face_budget"] += 1
            continue
        unique, inverse = np.unique(faces[ids].ravel(), return_inverse=True)
        local_faces = inverse.reshape(-1, 3)
        origin = lower
        points = vertices[unique] - origin
        extent = upper - lower
        editable = np.all((points > guard) & (points < extent - guard), axis=1)[local_faces].all(
            axis=1
        )
        _, _, area, _, _ = _triangle_geometry(points[local_faces])
        editable &= area > 2 * _EPS
        if protected_face_mask is not None:
            editable &= ~protected_face_mask[ids]
        seam_faces, seam_vertices = _seam_constraints(
            vertices[unique], local_faces, seam_planes, seam_tolerance
        )
        editable &= ~seam_faces
        if not np.any(editable):
            skipped["fully_protected"] += 1
            continue
        thin = _thin_surface_vertices(
            points, local_faces, editable, settings["max_displacement"] * 2
        )
        editable &= ~thin[local_faces].any(axis=1)
        if not np.any(editable):
            skipped["thin_surface"] += 1
            continue
        locked = seam_vertices | thin
        locked[local_faces[~editable].ravel()] = True
        labels = None if semantic_labels is None else semantic_labels[ids]
        patch = _Patch(points, local_faces, editable, locked, labels, settings)
        old_count = int(np.count_nonzero(editable))
        for _ in range(settings["iterations"]):
            previous_edits = patch.edits.total()
            growth_left = max_faces - nfaces - (len(patch.faces) - len(local_faces))
            patch.edges_pass("split", min(growth_left, 2 * _MAX_PATCH_FACES - len(patch.faces)))
            patch.edges_pass("collapse", 0)
            patch.edges_pass("flip", 0)
            patch.relax(points[local_faces], np.full(3, guard), extent - guard)
            if patch.edits.total() == previous_edits:
                break
        if not patch.edits:
            skipped["no_valid_edits"] += 1
            continue
        original = _quality(points, local_faces[editable])
        candidate = _quality(patch.vertices, patch.faces[patch.editable])
        improved = bool(candidate) and _quality_not_regressed(original, candidate)
        if improved and not _quality_strictly_improved(original, candidate):
            replaced_before = _quality(points, local_faces[editable & patch.touched_original])
            replaced_after = _quality(patch.vertices, patch.faces[patch.editable & patch.modified])
            improved = bool(replaced_before and replaced_after) and _quality_improved(
                replaced_before, replaced_after
            )
        if not improved:
            rejected["quality_not_improved"] += 1
            rolled_back += 1
            continue
        before = trimesh.Trimesh(vertices=points, faces=local_faces, process=False)
        after = trimesh.Trimesh(vertices=patch.vertices, faces=patch.faces, process=False)
        reasons, error = _patch_quality_gate(
            before, after, editable, patch.editable, settings, voxel
        )
        if reasons:
            rolled_back += 1
            rejected.update({reason.split(":", 1)[0] for reason in reasons})
            continue
        moved = np.flatnonzero(np.any(patch.vertices[: len(unique)] != points, axis=1))
        updated_ids.append(unique[moved])
        updated_points.append(patch.vertices[moved] + origin)
        additions = patch.vertices[len(unique) :] + origin
        extra_points.append(additions)
        mapping = np.r_[unique, np.arange(vertex_count, vertex_count + len(additions))]
        replacement = mapping[patch.faces[patch.editable]]
        extra_faces.append(replacement)
        keep[ids[editable]] = False
        nfaces += len(replacement) - old_count
        vertex_count += len(additions)
        accepted += 1
        edits.update(patch.edits)
        max_displacement = max(max_displacement, patch.max_displacement)
        for key, value in error.items():
            surface_error[key] = max(surface_error.get(key, 0.0), value)

    result = mesh
    if accepted:
        out_vertices = np.vstack((vertices, *extra_points))
        out_vertices[np.concatenate(updated_ids)] = np.concatenate(updated_points)
        out_faces = np.vstack((faces[keep], *extra_faces))
        if metrics is not None:
            metrics["accepted_target_before"] = _quality(vertices, faces[~keep])
            metrics["accepted_target_after"] = _quality(
                out_vertices, out_faces[np.count_nonzero(keep) :]
            )
        result = trimesh.Trimesh(vertices=out_vertices, faces=out_faces, process=False)
        result.remove_unreferenced_vertices()
    if metrics is not None:
        metrics.update(
            input_faces=len(faces),
            output_faces=len(result.faces),
            accepted_patches=accepted,
            rolled_back_patches=rolled_back,
            rollback_reasons=dict(rejected),
            skipped_reasons=dict(skipped),
            edits=dict(edits),
            max_displacement=max_displacement,
            surface_error=surface_error,
            before=references,
            after=_quality(np.asarray(result.vertices), np.asarray(result.faces))
            if accepted
            else references,
        )
    if log is not None:
        log(f"[remeshing] accepted {accepted} patches, faces {len(faces)} -> {len(result.faces)}")
    return result
