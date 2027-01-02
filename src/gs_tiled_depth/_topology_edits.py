"""Local topology checks for tentative face replacements."""

from __future__ import annotations

import math
from collections import Counter

import numpy as np
from scipy.spatial import cKDTree

from .mesh_validation import _DEGENERATE_AREA_EPS, _triangles_intersect
from .mesh_validation.intersections import _shared_triangles_intersect

type Face = tuple[int, int, int]
type Edge = tuple[int, int]


def _faces_intersect(vertices: np.ndarray, face_a: Face, face_b: Face) -> bool:
    if set(face_a).intersection(face_b):
        return bool(
            _shared_triangles_intersect(
                vertices,
                face_a[0],
                face_a[1],
                face_a[2],
                face_b[0],
                face_b[1],
                face_b[2],
            )
        )
    return bool(_triangles_intersect(vertices[list(face_a)], vertices[list(face_b)]))


def directed_edges(face: Face) -> tuple[Edge, Edge, Edge]:
    a, b, c = face
    return (a, b), (b, c), (c, a)


def edge_key(a: int, b: int) -> Edge:
    return (a, b) if a < b else (b, a)


def preserves_normal(vertices: np.ndarray, original: Face, candidate: Face) -> bool:
    if len(set(candidate)) != 3:
        return False
    a, b, c = vertices[list(original)]
    old_normal = np.cross(b - a, c - a)
    a, b, c = vertices[list(candidate)]
    new_normal = np.cross(b - a, c - a)
    size = float(np.linalg.norm(new_normal))
    return size > 2.0 * _DEGENERATE_AREA_EPS and float(np.dot(old_normal, new_normal)) >= (
        0.5 * size * float(np.linalg.norm(old_normal))
    )


def _fan_defects(vertex: int, faces: list[Face]) -> tuple[int, int]:
    spokes: dict[int, list[int]] = {}
    for face in faces:
        other = [x for x in face if x != vertex]
        if len(other) == 2:
            a, b = other
            spokes.setdefault(a, []).append(b)
            spokes.setdefault(b, []).append(a)
    branching = sum(max(0, len(neighbors) - 2) for neighbors in spokes.values())
    fans = 0
    visited: set[int] = set()
    for spoke in spokes:
        if spoke in visited:
            continue
        fans += 1
        visited.add(spoke)
        pending = [spoke]
        while pending:
            for neighbor in spokes[pending.pop()]:
                if neighbor not in visited:
                    visited.add(neighbor)
                    pending.append(neighbor)
    return branching, max(0, fans - 1)


class LocalTopologyEdits:
    """Face incidences and bounded spatial queries for mutable mesh edits."""

    def __init__(
        self,
        vertices: np.ndarray,
        faces: np.ndarray,
        *,
        displacement: float,
        check_intersections: bool,
        junction_tolerance: float,
    ) -> None:
        self.vertices = vertices
        self.faces = faces
        self.check_intersections = check_intersections
        self.junction_tolerance = junction_tolerance
        self.padding = displacement + 1e-12
        vertices_by_corner = faces.ravel()
        self._ordered_corners = np.argsort(vertices_by_corner, kind="stable")
        self._incident_offsets = np.r_[
            0, np.cumsum(np.bincount(vertices_by_corner, minlength=len(vertices)))
        ]
        self._changed_incidence: dict[int, set[int]] = {}
        self._changed_faces: dict[int, Face] = {}
        self._children: dict[int, list[int]] = {}
        self._child_origins: dict[int, int] = {}
        self.next_face = len(faces)
        self._vertex_tree = cKDTree(vertices) if junction_tolerance > 0 else None
        self._face_trees: list[tuple[float, np.ndarray, cKDTree]] = []
        self._lower = np.empty((0, 3))
        self._upper = np.empty((0, 3))
        if check_intersections or junction_tolerance > 0:
            lower = vertices[faces[:, 0]].copy()
            upper = lower.copy()
            for column in (1, 2):
                points = vertices[faces[:, column]]
                np.minimum(lower, points, out=lower)
                np.maximum(upper, points, out=upper)
            # Radius bins prevent one oversized face from widening every query.
            # Each edited face must stay within the padded bounds of its original.
            centers = 0.5 * (lower + upper)
            radii = np.max(0.5 * (upper - lower), axis=1)
            _, exponents = np.frexp(radii)
            for exponent in np.unique(exponents):
                face_ids = np.flatnonzero(exponents == exponent)
                self._face_trees.append(
                    (float(radii[face_ids].max()), face_ids, cKDTree(centers[face_ids]))
                )
            self._lower = lower
            self._upper = upper

    def incident(self, vertex: int) -> set[int]:
        changed = self._changed_incidence.get(vertex)
        if changed is not None:
            return changed
        lo, hi = self._incident_offsets[vertex : vertex + 2]
        return set((self._ordered_corners[lo:hi] // 3).tolist())

    def face(self, face_id: int) -> Face:
        edited = self._changed_faces.get(face_id)
        if edited is not None:
            return edited
        a, b, c = self.faces[face_id]
        return int(a), int(b), int(c)

    def root(self, face_id: int) -> int:
        return self._child_origins.get(face_id, face_id)

    def host_edges(self, a: int, b: int) -> list[int]:
        return sorted(self.incident(a) & self.incident(b))

    def _nearby_faces(self, lower: np.ndarray, upper: np.ndarray) -> set[int]:
        center = 0.5 * (lower + upper)
        radius = float(np.max(upper - center)) + self.padding
        matches: set[int] = set()
        for limit, face_ids, tree in self._face_trees:
            hits = face_ids[tree.query_ball_point(center, r=limit + radius, p=np.inf)]
            if not len(hits):
                continue
            kept = hits[
                (self._lower[hits] <= upper + self.padding).all(axis=1)
                & (self._upper[hits] >= lower - self.padding).all(axis=1)
            ]
            for face_id in kept.tolist():
                matches.add(face_id)
                matches.update(self._children.get(face_id, ()))
        return matches

    def _intersection_regresses(
        self, replacements: dict[int, Face], parents: dict[int, int]
    ) -> bool:
        seen: set[tuple[int, int]] = set()
        existing: set[tuple[int, int]] = set()
        for face_id, face in replacements.items():
            triangle = self.vertices[list(face)]
            nearby = self._nearby_faces(triangle.min(axis=0), triangle.max(axis=0))
            nearby.update(replacements)
            for other_id in nearby:
                pair = edge_key(face_id, other_id)
                if pair in seen or face_id == other_id:
                    continue
                seen.add(pair)
                other = replacements[other_id] if other_id in replacements else self.face(other_id)
                if not _faces_intersect(self.vertices, face, other):
                    continue
                before_a = parents.get(face_id, face_id)
                before_b = parents.get(other_id, other_id)
                if before_a == before_b:
                    return True
                before_pair = edge_key(before_a, before_b)
                if before_pair in existing:
                    return True
                left = self.face(before_a)
                right = self.face(before_b)
                if not _faces_intersect(self.vertices, left, right):
                    return True
                existing.add(before_pair)
        return False

    def _junction_regresses(
        self,
        replacements: dict[int, Face],
        vertices: set[int],
        before_rings: dict[int, dict[int, Face]],
        after_rings: dict[int, dict[int, Face]],
        split: tuple[int, int, int] | None,
    ) -> bool:
        vertex_tree = self._vertex_tree
        if vertex_tree is None:
            return False
        tolerance = self.junction_tolerance
        affected_edges = {
            edge_key(a, b)
            for triangle in replacements.values()
            for a, b in directed_edges(triangle)
        }
        affected_edges.update(
            edge_key(a, b)
            for face_id in replacements
            if face_id < self.next_face
            for a, b in directed_edges(self.face(face_id))
        )
        before_boundary: dict[int, bool] = {}
        after_boundary: dict[int, bool] = {}

        def is_boundary(
            vertex: int, rings: dict[int, dict[int, Face]], memo: dict[int, bool]
        ) -> bool:
            if vertex not in memo:
                if vertex in rings:
                    faces = rings[vertex].values()
                else:
                    faces = (self.face(face_id) for face_id in self.incident(vertex))
                counts = Counter(other for face in faces for other in face if other != vertex)
                memo[vertex] = any(count == 1 for count in counts.values())
            return memo[vertex]

        def host_faces(a: int, b: int, rings: dict[int, dict[int, Face]]) -> list[Face]:
            if a in rings:
                return [face for face in rings[a].values() if b in face]
            if b in rings:
                return [face for face in rings[b].values() if a in face]
            return [self.face(face_id) for face_id in self.incident(a) & self.incident(b)]

        pairs: set[tuple[int, Edge]] = set()
        for a, b in affected_edges:
            pa, pb = self.vertices[[a, b]]
            center = 0.5 * (pa + pb)
            radius = 0.5 * float(np.linalg.norm(pa - pb)) + tolerance
            pairs.update((idx, (a, b)) for idx in vertex_tree.query_ball_point(center, radius))
        # Unchanged host edges can only gain or lose a T-junction if the
        # candidate vertex becomes or ceases to be a boundary vertex.
        for vertex in vertices:
            if is_boundary(vertex, before_rings, before_boundary) == is_boundary(
                vertex, after_rings, after_boundary
            ):
                continue
            point = self.vertices[vertex]
            for face_id in self._nearby_faces(point - tolerance, point + tolerance):
                for a, b in directed_edges(self.face(face_id)):
                    pairs.add((vertex, edge_key(a, b)))

        before_junctions: set[tuple[int, Edge]] = set()
        after_junctions: set[tuple[int, Edge]] = set()
        for vertex, (a, b) in pairs:
            if vertex == a or vertex == b:
                continue
            pa, pb = self.vertices[[a, b]]
            point = self.vertices[vertex]
            vector = pb - pa
            length_sq = float(np.dot(vector, vector))
            if length_sq <= (2.0 * tolerance) ** 2:
                continue
            edge_len = math.sqrt(length_sq)
            t = float(np.dot(point - pa, vector)) / length_sq
            if t * edge_len <= tolerance or (1.0 - t) * edge_len <= tolerance:
                continue
            delta = point - (pa + t * vector)
            if float(np.dot(delta, delta)) > tolerance * tolerance:
                continue
            for found, rings, boundary in (
                (before_junctions, before_rings, before_boundary),
                (after_junctions, after_rings, after_boundary),
            ):
                if not is_boundary(vertex, rings, boundary):
                    continue
                hosts = host_faces(a, b, rings)
                if not hosts or any(vertex in face for face in hosts):
                    continue
                found.add((vertex, (a, b)))
        if len(after_junctions) > len(before_junctions):
            return True
        if split is None:
            return False

        start, middle, end = split
        host = edge_key(start, end)
        children = {edge_key(start, middle), edge_key(middle, end)}
        # A junction already on the original edge can survive on one child edge.
        # Any other new vertex-edge relationship is a regression.
        inherited: set[int] = set()
        for vertex, edge in after_junctions - before_junctions:
            if (
                edge not in children
                or (vertex, host) not in before_junctions
                or vertex in inherited
            ):
                return True
            inherited.add(vertex)
        return False

    def rejection(
        self,
        replacements: dict[int, Face],
        parents: dict[int, int],
        *,
        split: tuple[int, int, int] | None = None,
    ) -> str | None:
        before = {
            face_id: self.face(face_id) for face_id in replacements if face_id < self.next_face
        }
        affected = {
            vertex for face in (*before.values(), *replacements.values()) for vertex in face
        }
        before_rings = {
            vertex: {face_id: self.face(face_id) for face_id in self.incident(vertex)}
            for vertex in affected
        }
        after_rings = {
            vertex: {face_id: face for face_id, face in ring.items() if face_id not in replacements}
            for vertex, ring in before_rings.items()
        }
        for face_id, face in replacements.items():
            for vertex in face:
                after_rings[vertex][face_id] = face
            if len(self._lower):
                root = self.root(parents.get(face_id, face_id))
                triangle = self.vertices[list(face)]
                if (triangle < self._lower[root] - self.padding).any() or (
                    triangle > self._upper[root] + self.padding
                ).any():
                    return "exceeded_local_displacement_bound"

        relevant_edges = {
            edge_key(a, b)
            for face in (*before.values(), *replacements.values())
            for a, b in directed_edges(face)
        }
        relevant_triangles = {tuple(sorted(face)) for face in replacements.values()}
        for a, b, c in relevant_triangles:
            old_count = sum(b in face and c in face for face in before_rings[a].values())
            new_count = sum(b in face and c in face for face in after_rings[a].values())
            if new_count > max(1, old_count):
                return "would_create_duplicate_face"
        for a, b in relevant_edges:
            old = [face for face in before_rings[a].values() if b in face]
            new = [face for face in after_rings[a].values() if b in face]
            if len(new) > max(2, len(old)):
                return "would_create_non_manifold_edge"
            if len(new) == 2:
                new_direction = sum((a, b) in directed_edges(face) for face in new)
                old_direction = sum((a, b) in directed_edges(face) for face in old)
                if new_direction != 1 and (len(old) != 2 or old_direction == 1):
                    return "would_create_winding_inconsistency"
        for vertex in affected:
            after_branching, after_disconnected = _fan_defects(
                vertex, list(after_rings[vertex].values())
            )
            if after_branching or after_disconnected:
                before_branching, before_disconnected = _fan_defects(
                    vertex, list(before_rings[vertex].values())
                )
                if after_branching > before_branching or after_disconnected > before_disconnected:
                    return "would_create_non_manifold_vertex"
        if self.check_intersections and self._intersection_regresses(replacements, parents):
            return "would_create_self_intersection"
        if self._junction_regresses(replacements, affected, before_rings, after_rings, split):
            return "would_create_t_junction"
        return None

    def commit(self, replacements: dict[int, Face], parents: dict[int, int]) -> None:
        old = {face_id: self.face(face_id) for face_id in replacements if face_id < self.next_face}
        for face_id, face in old.items():
            for vertex in face:
                ids = self._changed_incidence.setdefault(vertex, self.incident(vertex))
                ids.discard(face_id)
        for face_id, face in replacements.items():
            self._changed_faces[face_id] = face
            for vertex in face:
                ids = self._changed_incidence.setdefault(vertex, self.incident(vertex))
                ids.add(face_id)
            if face_id >= self.next_face:
                root = self.root(parents[face_id])
                self._child_origins[face_id] = root
                self._children.setdefault(root, []).append(face_id)
        self.next_face += len(parents)

    def result(self) -> np.ndarray:
        result = np.empty((self.next_face, 3), dtype=np.int64)
        result[: len(self.faces)] = self.faces
        if self._changed_faces:
            result[list(self._changed_faces)] = list(self._changed_faces.values())
        return result
