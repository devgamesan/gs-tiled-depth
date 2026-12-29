"""Bounded, locally-guarded mesh topology repair stage."""

from __future__ import annotations

from collections import Counter, deque
from typing import Any

import numpy as np
import trimesh
from scipy.spatial import cKDTree

from ._topology_edits import LocalTopologyEdits, edge_key, preserves_normal
from .console import log as log_message
from .mesh_geometry import _face_geometry_arrays
from .mesh_topology import _unique_face_keep_mask
from .mesh_validation import (
    _DEGENERATE_AREA_EPS,
    _OPPOSITE_NORMAL_DOT,
    _TRACKED_DEFECT_KEYS,
    _edge_incidence_analysis,
    _resolve_settings,
    _vertex_normals_safe,
    validate_mesh_topology,
)


def _compact_mesh_arrays(vertices: np.ndarray, faces: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if not len(faces):
        return np.empty((0, 3), dtype=np.float64), np.empty((0, 3), dtype=np.int64)
    referenced = np.zeros(len(vertices), dtype=bool)
    referenced[faces.ravel()] = True
    remap = np.cumsum(referenced, dtype=np.int64) - 1
    return (
        np.ascontiguousarray(vertices[referenced], dtype=np.float64),
        np.ascontiguousarray(remap[faces], dtype=np.int64),
    )


def _shift_point(point: np.ndarray | list[float], origin: np.ndarray | None) -> list[float]:
    arr = np.asarray(point, dtype=np.float64).reshape(3)
    if origin is not None:
        arr = arr + origin.reshape(3)
    return [float(arr[0]), float(arr[1]), float(arr[2])]


def _record_region(
    bucket: list[dict[str, Any]],
    total_counter: list[int],
    max_items: int,
    *,
    defect: str,
    reason: str,
    point: np.ndarray | list[float],
    origin: np.ndarray | None,
) -> None:
    total_counter[0] += 1
    if len(bucket) < max_items:
        bucket.append(
            {
                "defect": defect,
                "reason": reason,
                "point": _shift_point(point, origin),
            }
        )


def _build_face_valid_mask(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    if not len(faces):
        return np.zeros(0, dtype=bool)
    repeated = (
        (faces[:, 0] == faces[:, 1]) | (faces[:, 1] == faces[:, 2]) | (faces[:, 2] == faces[:, 0])
    )
    finite_verts = np.isfinite(vertices).all(axis=1).astype(bool, copy=False)
    finite_face = (
        np.take(finite_verts, faces[:, 0])
        & np.take(finite_verts, faces[:, 1])
        & np.take(finite_verts, faces[:, 2])
    )
    areas, _ = _face_geometry_arrays(vertices, faces)
    return ~repeated & finite_face & np.isfinite(areas) & (areas > _DEGENERATE_AREA_EPS)


def _edge_counts_for_faces(faces: np.ndarray) -> dict[tuple[int, int], int]:
    counts: dict[tuple[int, int], int] = {}
    for fi in range(len(faces)):
        a, b, c = int(faces[fi, 0]), int(faces[fi, 1]), int(faces[fi, 2])
        for u, v in ((a, b), (b, c), (c, a)):
            key = (u, v) if u < v else (v, u)
            counts[key] = counts.get(key, 0) + 1
    return counts


def _cleanup_degenerate_and_duplicate(
    vertices: np.ndarray,
    faces: np.ndarray,
    *,
    remove_duplicates: bool = True,
) -> tuple[np.ndarray, np.ndarray, int, int, int]:
    if not len(faces):
        removed_v = len(vertices)
        return np.empty((0, 3), dtype=np.float64), np.empty((0, 3), dtype=np.int64), 0, 0, removed_v
    valid_mask = _build_face_valid_mask(vertices, faces)
    degenerate_removed = int(np.count_nonzero(~valid_mask))
    kept_faces = faces[valid_mask]
    duplicate_removed = 0
    if remove_duplicates and len(kept_faces):
        unique_mask = _unique_face_keep_mask(kept_faces, len(vertices))
        duplicate_removed = int(np.count_nonzero(~unique_mask))
        kept_faces = kept_faces[unique_mask]
    before_v = len(vertices)
    compacted_v, compacted_f = _compact_mesh_arrays(vertices, kept_faces)
    unused_removed = int(before_v - len(compacted_v))
    return compacted_v, compacted_f, degenerate_removed, duplicate_removed, unused_removed


def _merge_coincident_vertices_conservative(
    vertices: np.ndarray,
    faces: np.ndarray,
    duplicate_pairs: list[tuple[int, int]],
    *,
    origin: np.ndarray | None,
    accepted: list[dict[str, Any]],
    accepted_total: list[int],
    rejected: list[dict[str, Any]],
    rejected_total: list[int],
    max_items: int,
    merge_tolerance: float,
    check_self_intersections: bool,
    t_junction_tolerance: float,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Weld compatible duplicates, pairing endpoints of a matching seam as needed."""
    if not duplicate_pairs or not len(faces):
        return vertices, faces, 0

    areas, normals = _face_geometry_arrays(vertices, faces)
    valid_mask = _build_face_valid_mask(vertices, faces)
    vnormals, has_normal = _vertex_normals_safe(vertices, faces, normals, areas, valid_mask)
    edits = LocalTopologyEdits(
        vertices,
        faces,
        displacement=merge_tolerance,
        check_intersections=check_self_intersections,
        junction_tolerance=t_junction_tolerance,
    )
    parent = np.arange(len(vertices), dtype=np.int64)
    partners: dict[int, set[int]] = {}
    for a, b in duplicate_pairs:
        partners.setdefault(a, set()).add(b)
        partners.setdefault(b, set()).add(a)

    def root(vertex: int) -> int:
        while parent[vertex] != vertex:
            parent[vertex] = parent[parent[vertex]]
            vertex = int(parent[vertex])
        return vertex

    def attempt(pairs: list[tuple[int, int]]) -> str | None:
        keep_for = {b: a for a, b in pairs}
        changed: dict[int, tuple[int, int, int]] = {}
        for a, b in pairs:
            if np.linalg.norm(vertices[a] - vertices[b]) > merge_tolerance:
                return "merge_exceeds_tolerance"
            if has_normal[a] and has_normal[b]:
                if float(np.dot(vnormals[a], vnormals[b])) < _OPPOSITE_NORMAL_DOT:
                    return "opposite_facing_thin_sheet_preserved"
            for face_id in edits.incident(b):
                old = edits.face(face_id)
                x, y, z = old
                new = (keep_for.get(x, x), keep_for.get(y, y), keep_for.get(z, z))
                if not preserves_normal(vertices, old, new):
                    return "merge_would_create_degenerate_or_flipped_face"
                changed[face_id] = new
        reason = edits.rejection(changed, {})
        if reason is not None:
            return f"merge_{reason}"
        edits.commit(changed, {})
        return None

    def adjacent_vertices(vertex: int) -> set[int]:
        return {
            other
            for face_id in edits.incident(vertex)
            for other in edits.face(face_id)
            if other != vertex
        }

    merged = 0
    for a_raw, b_raw in duplicate_pairs:
        a, b = edge_key(root(a_raw), root(b_raw))
        if a == b:
            continue
        pairs = [(a, b)]
        reason = attempt(pairs)
        if reason == "merge_would_create_non_manifold_vertex":
            # A seam with distinct IDs at both endpoints pinches if just one is welded.
            near_b = adjacent_vertices(b)
            other_pairs = {
                edge_key(c, d)
                for c in adjacent_vertices(a)
                for partner in partners.get(c, ())
                if (d := root(partner)) in near_b and len({a, b, c, d}) == 4
            }
            for pair in sorted(other_pairs):
                candidate = [(a, b), pair]
                if attempt(candidate) is None:
                    pairs = candidate
                    reason = None
                    break
        if reason is not None:
            _record_region(
                rejected,
                rejected_total,
                max_items,
                defect="duplicate_vertices",
                reason=reason,
                point=0.5 * (vertices[a] + vertices[b]),
                origin=origin,
            )
            continue

        for keep, drop in pairs:
            parent[drop] = keep
            if has_normal[drop]:
                if has_normal[keep]:
                    combined = vnormals[keep] + vnormals[drop]
                    length = float(np.linalg.norm(combined))
                    if length > 1e-30:
                        vnormals[keep] = combined / length
                else:
                    vnormals[keep] = vnormals[drop]
                    has_normal[keep] = True
            merged += 1
            _record_region(
                accepted,
                accepted_total,
                max_items,
                defect="duplicate_vertices",
                reason="merged_coincident_compatible_vertices",
                point=0.5 * (vertices[keep] + vertices[drop]),
                origin=origin,
            )

    if not merged:
        return vertices, faces, 0
    work_v, work_f = _compact_mesh_arrays(vertices, edits.result())
    return work_v, work_f, merged


def _repair_winding_consistency(
    vertices: np.ndarray,
    faces: np.ndarray,
    *,
    origin: np.ndarray | None,
    accepted: list[dict[str, Any]],
    accepted_total: list[int],
    rejected: list[dict[str, Any]],
    rejected_total: list[int],
    max_items: int,
) -> tuple[np.ndarray, int]:
    """Propagate consistent face winding across 2-manifold edges per component via BFS."""
    if not len(faces):
        return faces, 0

    edge_to_directed: dict[tuple[int, int], list[tuple[int, int]]] = {}
    for fi in range(len(faces)):
        a, b, c = int(faces[fi, 0]), int(faces[fi, 1]), int(faces[fi, 2])
        for u, v in ((a, b), (b, c), (c, a)):
            if u < v:
                edge_to_directed.setdefault((u, v), []).append((fi, 1))
            else:
                edge_to_directed.setdefault((v, u), []).append((fi, -1))

    # Build 2-manifold adjacency graph with relative flip sign:
    # same direction (+1) means one face must be flipped relative to the other.
    adj: list[list[tuple[int, int, tuple[int, int]]]] = [[] for _ in range(len(faces))]
    for edge, inc in edge_to_directed.items():
        if len(inc) != 2:
            continue
        (f0, d0), (f1, d1) = inc
        if f0 == f1:
            continue
        needs_flip = 1 if d0 == d1 else 0
        adj[f0].append((f1, needs_flip, edge))
        adj[f1].append((f0, needs_flip, edge))

    sign = np.full(len(faces), -1, dtype=np.int8)
    out_faces = faces.copy()
    flipped_total = 0

    for start in range(len(faces)):
        if sign[start] != -1 or not adj[start]:
            continue
        sign[start] = 0
        comp_nodes = [start]
        conflicts: set[tuple[int, int]] = set()
        queue: deque[int] = deque([start])
        while queue:
            cur = queue.popleft()
            cur_s = int(sign[cur])
            for nxt, needs_flip, edge in adj[cur]:
                expected = cur_s ^ needs_flip
                if sign[nxt] == -1:
                    sign[nxt] = expected
                    comp_nodes.append(nxt)
                    queue.append(nxt)
                elif int(sign[nxt]) != expected and edge not in conflicts:
                    conflicts.add(edge)
                    mid = 0.5 * (vertices[edge[0]] + vertices[edge[1]])
                    _record_region(
                        rejected,
                        rejected_total,
                        max_items,
                        defect="winding_inconsistencies",
                        reason="non_orientable_conflict_preserved",
                        point=mid,
                        origin=origin,
                    )

        if conflicts:
            continue

        comp_arr = np.asarray(comp_nodes, dtype=np.int64)
        flip_mask = sign[comp_arr] == 1
        # Choose orientation that flips the minority of faces in the component.
        if int(np.count_nonzero(flip_mask)) > len(comp_arr) // 2:
            flip_mask = ~flip_mask
        to_flip = comp_arr[flip_mask]
        if len(to_flip):
            out_faces[to_flip] = out_faces[to_flip][:, [0, 2, 1]]
            flipped_total += int(len(to_flip))
            center = vertices[out_faces[to_flip[0]]].mean(axis=0)
            _record_region(
                accepted,
                accepted_total,
                max_items,
                defect="winding_inconsistencies",
                reason=f"oriented_{len(to_flip)}_faces",
                point=center,
                origin=origin,
            )

    return out_faces, flipped_total


def _remove_non_manifold_fins(
    vertices: np.ndarray,
    faces: np.ndarray,
    *,
    origin: np.ndarray | None,
    accepted: list[dict[str, Any]],
    accepted_total: list[int],
    rejected: list[dict[str, Any]],
    rejected_total: list[int],
    max_items: int,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Remove clearly redundant non-manifold fins."""
    if not len(faces):
        return vertices, faces, 0

    work_v = vertices
    work_f = faces
    removed_fins = 0

    valid_mask = _build_face_valid_mask(work_v, work_f)
    areas, _ = _face_geometry_arrays(work_v, work_f)
    nm_edges, _ = _edge_incidence_analysis(work_f, valid_mask, len(work_v))
    if nm_edges:
        edge_counts = _edge_counts_for_faces(work_f)
        drop_faces: set[int] = set()
        for u, v, incident in nm_edges:
            mid = 0.5 * (work_v[u] + work_v[v])
            active = [fi for fi in incident if fi not in drop_faces]
            if len(active) < 3:
                continue
            inc_areas = [float(areas[fi]) for fi in active]
            median_area = float(np.median(inc_areas))
            candidates: list[tuple[float, int]] = []
            for fi in active:
                a, b, c = int(work_f[fi, 0]), int(work_f[fi, 1]), int(work_f[fi, 2])
                boundary_edges = 0
                for p, q in ((a, b), (b, c), (c, a)):
                    key = (p, q) if p < q else (q, p)
                    if edge_counts.get(key, 0) == 1:
                        boundary_edges += 1
                is_tiny = float(areas[fi]) < 0.1 * median_area
                is_hanging_fin = boundary_edges >= 2
                if is_tiny and is_hanging_fin:
                    candidates.append((float(areas[fi]), fi))
            if not candidates:
                _record_region(
                    rejected,
                    rejected_total,
                    max_items,
                    defect="non_manifold_edges",
                    reason="ambiguous_non_manifold_edge_preserved",
                    point=mid,
                    origin=origin,
                )
                continue
            candidates.sort()
            # Keep at least 2 valid incident faces on the edge.
            max_drop = len(active) - 2
            dropped_here = 0
            for _, fi in candidates[:max_drop]:
                drop_faces.add(fi)
                dropped_here += 1
            if dropped_here:
                removed_fins += dropped_here
                _record_region(
                    accepted,
                    accepted_total,
                    max_items,
                    defect="non_manifold_edges",
                    reason=f"removed_{dropped_here}_redundant_fin_faces",
                    point=mid,
                    origin=origin,
                )
            if len(active) - dropped_here >= 3:
                _record_region(
                    rejected,
                    rejected_total,
                    max_items,
                    defect="non_manifold_edges",
                    reason="ambiguous_non_manifold_edge_preserved",
                    point=mid,
                    origin=origin,
                )

        if drop_faces:
            keep = np.ones(len(work_f), dtype=bool)
            keep[list(drop_faces)] = False
            work_f = work_f[keep]
            work_v, work_f = _compact_mesh_arrays(work_v, work_f)

    return work_v, work_f, removed_fins


def _split_pinch_vertices(
    vertices: np.ndarray,
    faces: np.ndarray,
    vertex_fans: dict[int, list[list[int]]],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Split disconnected fans and retain the original ID for each clone."""
    output = faces.copy()
    clone_origins: list[int] = []
    for vid, fans in vertex_fans.items():
        # Keep the largest fan on the original vertex.
        for fan in sorted(fans, key=len, reverse=True)[1:]:
            new_id = len(vertices) + len(clone_origins)
            face_ids = np.asarray(fan, dtype=np.int64)
            output[face_ids] = np.where(output[face_ids] == vid, new_id, output[face_ids])
            clone_origins.append(vid)

    originals = np.r_[
        np.arange(len(vertices), dtype=np.int64), np.asarray(clone_origins, dtype=np.int64)
    ]
    return vertices[originals], output, originals


def _pinch_split_exposures(
    before: dict[str, Any],
    after: dict[str, Any],
    faces: np.ndarray,
    originals: np.ndarray,
    split_vertices: set[int],
) -> dict[int, set[str]]:
    """Find splits that expose pre-existing proximity by removing ID-based exclusions."""
    conflicts: dict[int, set[str]] = {}

    def junction_key(item: dict[str, Any], *, remap: bool) -> tuple[int, int, int]:
        vid = item["vertex"]
        a, b = item["edge"]
        if remap:
            vid, a, b = (int(originals[index]) for index in (vid, a, b))
        return vid, min(a, b), max(a, b)

    previous = Counter(junction_key(item, remap=False) for item in before["t_junctions"])
    proposed = Counter(junction_key(item, remap=True) for item in after["t_junctions"])
    for vid, _, _ in proposed - previous:
        # Each edge stays in a single fan. Only splitting the candidate vertex
        # can add another record for the same geometric vertex and edge.
        if vid in split_vertices:
            conflicts.setdefault(vid, set()).add("t_junction_proximity_exposed")

    for a, b in set(after["self_intersection_pairs"]) - set(before["self_intersection_pairs"]):
        for vid in set(faces[a]).intersection(faces[b], split_vertices):
            conflicts.setdefault(vid, set()).add("self_intersection_proximity_exposed")

    return conflicts


def _pinch_duplicate_budget(
    vertices: np.ndarray,
    fans: dict[int, list[list[int]]],
    duplicate_pairs: list[tuple[int, int]],
    *,
    tolerance: float,
    budget: int,
) -> set[int]:
    """Choose splits that fit the remaining coincident-vertex budget."""
    duplicates = set(duplicate_pairs)
    clone_counts = {vid: len(fan) - 1 for vid, fan in fans.items()}
    ids = list(clone_counts)
    nearby = cKDTree(vertices).query_ball_point(vertices[ids], tolerance)
    costs: dict[int, int] = {}
    for vid, neighbors in zip(ids, nearby, strict=True):
        clones = clone_counts[vid]
        # Count possible new pairs at this coordinate, even if fan normals would
        # classify some pairs as opposite-facing. Charge cross-split pairs to both
        # endpoints so the bound also holds when only one split is kept.
        cost = clones * (clones + 1) // 2
        for other in neighbors:
            if other != vid:
                cost += clones * (1 + clone_counts.get(other, 0))
                cost += edge_key(vid, other) not in duplicates
        costs[vid] = cost

    rejected: set[int] = set()
    for vid in sorted(costs, key=lambda vid: (costs[vid], vid)):
        if costs[vid] <= budget:
            budget -= costs[vid]
        else:
            rejected.add(vid)
    return rejected


def _repair_t_junctions(
    vertices: np.ndarray,
    faces: np.ndarray,
    t_junctions: list[dict[str, Any]],
    *,
    max_growth_ratio: float,
    origin: np.ndarray | None,
    accepted: list[dict[str, Any]],
    accepted_total: list[int],
    rejected: list[dict[str, Any]],
    rejected_total: list[int],
    max_items: int,
    check_self_intersections: bool,
    t_junction_tolerance: float,
) -> tuple[np.ndarray, int]:
    """Split host faces only if the local topology and surface checks pass."""
    if not t_junctions or not len(faces):
        return faces, 0

    max_added_faces = (
        max(1, int(len(faces) * float(max_growth_ratio))) if max_growth_ratio > 0 else 0
    )
    if not max_added_faces:
        for item in t_junctions:
            _record_region(
                rejected,
                rejected_total,
                max_items,
                defect="t_junctions",
                reason="face_growth_budget_exhausted",
                point=item["point"],
                origin=origin,
            )
        return faces, 0

    edits = LocalTopologyEdits(
        vertices,
        faces,
        displacement=t_junction_tolerance,
        check_intersections=check_self_intersections,
        junction_tolerance=t_junction_tolerance,
    )
    splits_applied = 0
    for item in t_junctions:
        vertex = int(item["vertex"])
        a, b = item["edge"]
        hosts = edits.host_edges(a, b)
        if not hosts:
            continue
        reason = None
        replacements: dict[int, tuple[int, int, int]] = {}
        parents: dict[int, int] = {}
        if edits.next_face + len(hosts) - len(faces) > max_added_faces:
            reason = "face_growth_budget_exhausted"
        else:
            for face_id in hosts:
                face = edits.face(face_id)
                if vertex in face:
                    reason = "host_already_contains_t_junction_vertex"
                    break
                other_index = next(index for index, vid in enumerate(face) if vid not in (a, b))
                u = face[(other_index + 1) % 3]
                v = face[(other_index + 2) % 3]
                w = face[other_index]
                left = (u, vertex, w)
                right = (vertex, v, w)
                if not preserves_normal(vertices, face, left) or not preserves_normal(
                    vertices, face, right
                ):
                    reason = "split_would_create_degenerate_or_flipped_face"
                    break
                child_id = edits.next_face + len(parents)
                replacements[face_id] = left
                replacements[child_id] = right
                parents[child_id] = face_id
            if reason is None:
                defect_reason = edits.rejection(replacements, parents, split=(a, vertex, b))
                if defect_reason is not None:
                    reason = f"split_{defect_reason}"
        if reason is not None:
            _record_region(
                rejected,
                rejected_total,
                max_items,
                defect="t_junctions",
                reason=reason,
                point=item["point"],
                origin=origin,
            )
            continue

        edits.commit(replacements, parents)
        splits_applied += 1
        _record_region(
            accepted,
            accepted_total,
            max_items,
            defect="t_junctions",
            reason=f"split_{len(hosts)}_host_faces",
            point=item["point"],
            origin=origin,
        )

    return (edits.result(), splits_applied) if splits_applied else (faces, 0)


def _repair_self_intersections(
    vertices: np.ndarray,
    faces: np.ndarray,
    si_pairs: list[tuple[int, int]],
    *,
    origin: np.ndarray | None,
    accepted: list[dict[str, Any]],
    accepted_total: list[int],
    rejected: list[dict[str, Any]],
    rejected_total: list[int],
    max_items: int,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Remove only clearly redundant tiny hanging sliver fins; retain ambiguous intersections."""
    if not si_pairs or not len(faces):
        return vertices, faces, 0

    areas, _ = _face_geometry_arrays(vertices, faces)
    centers = vertices[faces].mean(axis=1)
    edge_counts = _edge_counts_for_faces(faces)
    drop_faces: set[int] = set()

    for fa, fb in si_pairs:
        if fa in drop_faces or fb in drop_faces:
            continue
        mid = 0.5 * (centers[fa] + centers[fb])
        area_a = float(areas[fa])
        area_b = float(areas[fb])

        def _is_hanging_sliver(fid: int, my_area: float, other_area: float) -> bool:
            if my_area >= 0.1 * other_area:
                return False
            a, b, c = int(faces[fid, 0]), int(faces[fid, 1]), int(faces[fid, 2])
            b_edges = 0
            for u, v in ((a, b), (b, c), (c, a)):
                key = (u, v) if u < v else (v, u)
                if edge_counts.get(key, 0) == 1:
                    b_edges += 1
            return b_edges >= 2

        if _is_hanging_sliver(fa, area_a, area_b):
            drop_faces.add(fa)
            _record_region(
                accepted,
                accepted_total,
                max_items,
                defect="self_intersections",
                reason="removed_tiny_hanging_sliver_face",
                point=mid,
                origin=origin,
            )
        elif _is_hanging_sliver(fb, area_b, area_a):
            drop_faces.add(fb)
            _record_region(
                accepted,
                accepted_total,
                max_items,
                defect="self_intersections",
                reason="removed_tiny_hanging_sliver_face",
                point=mid,
                origin=origin,
            )
        else:
            _record_region(
                rejected,
                rejected_total,
                max_items,
                defect="self_intersections",
                reason="unsafe_self_intersection_retained",
                point=mid,
                origin=origin,
            )

    if not drop_faces:
        return vertices, faces, 0
    keep = np.ones(len(faces), dtype=bool)
    keep[list(drop_faces)] = False
    new_v, new_f = _compact_mesh_arrays(vertices, faces[keep])
    return new_v, new_f, len(drop_faces)


def _geometry_summary(mesh: trimesh.Trimesh, origin: np.ndarray | None) -> dict[str, Any]:
    if len(mesh.vertices) == 0:
        return {"vertices": 0, "faces": int(len(mesh.faces)), "bounds": None}
    verts = np.asarray(mesh.vertices, dtype=np.float64)
    bmin = verts.min(axis=0)
    bmax = verts.max(axis=0)
    if origin is not None:
        bmin = bmin + origin
        bmax = bmax + origin
    return {
        "vertices": int(len(verts)),
        "faces": int(len(mesh.faces)),
        "bounds": [bmin.tolist(), bmax.tolist()],
    }


def _strip_internal_details(report: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in report.items() if k != "_details"}


def repair_mesh_topology(
    mesh: trimesh.Trimesh,
    settings: dict[str, Any] | None = None,
    *,
    voxel_size: float = 0.03,
    source_origin: np.ndarray | None = None,
    log=log_message,
    metrics: dict[str, Any] | None = None,
) -> trimesh.Trimesh:
    """Validate mesh topology and optionally apply bounded, locally-guarded repairs."""
    cfg = _resolve_settings(settings)
    mode = str(cfg["mode"])
    if mode not in {"validate", "repair"}:
        raise ValueError("topology_validation.mode must be validate or repair")
    max_items = int(cfg["max_reported_locations"])
    origin = np.asarray(source_origin, dtype=np.float64) if source_origin is not None else None

    current_report = validate_mesh_topology(
        mesh,
        voxel_size=voxel_size,
        settings=cfg,
        source_origin=origin,
        return_details=mode == "repair",
    )
    before_report = _strip_internal_details(current_report)
    before_geom = _geometry_summary(mesh, origin)
    log(
        "[topology_validation] "
        f"mode={mode} valid_open_manifold={before_report['is_valid_open_manifold']} "
        f"nm_edges={before_report['counts']['non_manifold_edges']} "
        f"nm_verts={before_report['counts']['non_manifold_vertices']} "
        f"self_ix={before_report['counts']['self_intersections']} "
        f"t_junc={before_report['counts']['t_junctions']} "
        f"winding={before_report['counts']['winding_inconsistencies']} "
        f"dup_v={before_report['counts']['duplicate_vertices']} "
        f"thin_sheets={before_report['counts']['coincident_thin_sheet_pairs']}"
    )

    if mode == "validate":
        if metrics is not None:
            metrics.update(
                {
                    "mode": "validate",
                    "before": before_report,
                    "after": before_report,
                    "before_after_geometry": {"before": before_geom, "after": before_geom},
                    "repairs_applied": {},
                    "accepted_regions_total": 0,
                    "accepted_regions": [],
                    "rejected_regions_total": 0,
                    "rejected_regions": [],
                    "rolled_back_passes": [],
                }
            )
        return mesh

    accepted: list[dict[str, Any]] = []
    accepted_total = [0]
    rejected: list[dict[str, Any]] = []
    rejected_total = [0]
    rolled_back: list[str] = []
    repairs_applied: dict[str, int] = {
        "degenerate_faces_removed": 0,
        "duplicate_faces_removed": 0,
        "unused_vertices_removed": 0,
        "duplicate_vertices_merged": 0,
        "faces_reoriented": 0,
        "non_manifold_fins_removed": 0,
        "pinch_vertices_split": 0,
        "t_junctions_split": 0,
        "self_intersection_slivers_removed": 0,
    }

    work_v = np.asarray(mesh.vertices, dtype=np.float64).copy()
    work_f = np.asarray(mesh.faces, dtype=np.int64).copy()
    merge_tolerance = float(cfg["vertex_merge_tolerance_voxels"]) * voxel_size
    duplicate_limit = (
        before_report["counts"]["duplicate_vertices"] if cfg["merge_coincident_vertices"] else None
    )

    def _validate_candidate(vertices: np.ndarray, faces: np.ndarray) -> dict[str, Any]:
        return validate_mesh_topology(
            trimesh.Trimesh(vertices=vertices, faces=faces, process=False),
            voxel_size=voxel_size,
            settings=cfg,
            source_origin=origin,
            return_details=True,
        )

    def _commit_pass(
        name: str,
        vertices: np.ndarray,
        faces: np.ndarray,
        accepted_before: int,
        *,
        candidate_report: dict[str, Any] | None = None,
    ) -> bool:
        nonlocal current_report, work_v, work_f
        if candidate_report is None:
            candidate_report = _validate_candidate(vertices, faces)
        counts = current_report["counts"]
        candidate_counts = candidate_report["counts"]
        reasons = [
            f"{key}_increased:{counts[key]}->{candidate_counts[key]}"
            for key in _TRACKED_DEFECT_KEYS
            if candidate_counts[key] > counts[key]
        ]
        if duplicate_limit is not None and candidate_counts["duplicate_vertices"] > duplicate_limit:
            reasons.append(
                f"duplicate_vertices_increased:{duplicate_limit}->{candidate_counts['duplicate_vertices']}"
            )
        if reasons:
            reason = ",".join(reasons)
            rolled_back.append(f"{name}:{reason}")
            # Accepted entries must describe edits that survived the full-mesh audit.
            del accepted[accepted_before:]
            accepted_total[0] = accepted_before
            _record_region(
                rejected,
                rejected_total,
                max_items,
                defect=name,
                reason=f"rolled_back:{reason}",
                point=work_v.mean(axis=0) if len(work_v) else [0.0, 0.0, 0.0],
                origin=origin,
            )
            return False
        work_v, work_f = vertices, faces
        current_report = candidate_report
        return True

    # Share the last committed validation with the next pass, including its defect IDs.
    cand_v, cand_f, deg_rem, dup_rem, unused_rem = _cleanup_degenerate_and_duplicate(work_v, work_f)
    cleaned = False
    if deg_rem or dup_rem or unused_rem:
        cleaned = _commit_pass("cleanup", cand_v, cand_f, 0)
    if not cleaned and dup_rem:
        # Dropping duplicate faces can expose a winding defect on an edge they
        # shared. Keep the independent removal of invalid and unused geometry.
        cand_v, cand_f, deg_rem, dup_rem, unused_rem = _cleanup_degenerate_and_duplicate(
            work_v, work_f, remove_duplicates=False
        )
        if deg_rem or unused_rem:
            cleaned = _commit_pass("invalid_geometry_cleanup", cand_v, cand_f, 0)
    if cleaned:
        repairs_applied["degenerate_faces_removed"] = deg_rem
        repairs_applied["duplicate_faces_removed"] = dup_rem
        repairs_applied["unused_vertices_removed"] = unused_rem
        _record_region(
            accepted,
            accepted_total,
            max_items,
            defect="cleanup",
            reason=f"removed_deg={deg_rem}_dup={dup_rem}_unused={unused_rem}",
            point=work_v.mean(axis=0) if len(work_v) else [0.0, 0.0, 0.0],
            origin=origin,
        )

    t_junction_tolerance = (
        float(cfg["t_junction_tolerance_voxels"]) * voxel_size if cfg["check_t_junctions"] else 0.0
    )
    if cfg["merge_coincident_vertices"] and current_report["_details"]["duplicate_vertex_pairs"]:
        accepted_before = accepted_total[0]
        cand_v, cand_f, merged = _merge_coincident_vertices_conservative(
            work_v,
            work_f,
            current_report["_details"]["duplicate_vertex_pairs"],
            origin=origin,
            accepted=accepted,
            accepted_total=accepted_total,
            rejected=rejected,
            rejected_total=rejected_total,
            max_items=max_items,
            check_self_intersections=bool(cfg["check_self_intersections"]),
            t_junction_tolerance=t_junction_tolerance,
            merge_tolerance=merge_tolerance,
        )
        if merged and _commit_pass("vertex_merge", cand_v, cand_f, accepted_before):
            repairs_applied["duplicate_vertices_merged"] = merged

    if cfg["repair_winding"] and current_report["_details"]["winding_inconsistencies"]:
        accepted_before = accepted_total[0]
        cand_f, flipped = _repair_winding_consistency(
            work_v,
            work_f,
            origin=origin,
            accepted=accepted,
            accepted_total=accepted_total,
            rejected=rejected,
            rejected_total=rejected_total,
            max_items=max_items,
        )
        if flipped and _commit_pass("winding", work_v, cand_f, accepted_before):
            repairs_applied["faces_reoriented"] = flipped

    # Split T-junctions before pinch vertices. A junction can join two disconnected fans.
    if cfg["repair_t_junctions"] and current_report["_details"]["t_junctions"]:
        accepted_before = accepted_total[0]
        cand_f, splits = _repair_t_junctions(
            work_v,
            work_f,
            current_report["_details"]["t_junctions"],
            max_growth_ratio=float(cfg["max_t_junction_face_growth_ratio"]),
            origin=origin,
            accepted=accepted,
            accepted_total=accepted_total,
            rejected=rejected,
            rejected_total=rejected_total,
            max_items=max_items,
            check_self_intersections=bool(cfg["check_self_intersections"]),
            t_junction_tolerance=t_junction_tolerance,
        )
        if splits and _commit_pass("t_junctions", work_v, cand_f, accepted_before):
            repairs_applied["t_junctions_split"] = splits

    if cfg["repair_non_manifold"] and current_report["_details"]["non_manifold_edges"]:
        accepted_before = accepted_total[0]
        cand_v, cand_f, fins_removed = _remove_non_manifold_fins(
            work_v,
            work_f,
            origin=origin,
            accepted=accepted,
            accepted_total=accepted_total,
            rejected=rejected,
            rejected_total=rejected_total,
            max_items=max_items,
        )
        if fins_removed and _commit_pass("non_manifold_fins", cand_v, cand_f, accepted_before):
            repairs_applied["non_manifold_fins_removed"] = fins_removed

    fans = {
        vid: vertex_fans
        for vid, vertex_fans in current_report["_details"]["non_manifold_vertex_fans"].items()
        if len(vertex_fans) > 1
    }
    if cfg["repair_non_manifold"] and fans:
        cand_v, cand_f, originals = _split_pinch_vertices(work_v, work_f, fans)
        candidate_report = _validate_candidate(cand_v, cand_f)
        exposures = _pinch_split_exposures(
            current_report["_details"], candidate_report["_details"], work_f, originals, set(fans)
        )
        if (
            duplicate_limit is not None
            and candidate_report["counts"]["duplicate_vertices"] > duplicate_limit
        ):
            available = duplicate_limit - current_report["counts"]["duplicate_vertices"]
            over_budget = _pinch_duplicate_budget(
                work_v,
                {vid: fan for vid, fan in fans.items() if vid not in exposures},
                current_report["_details"]["duplicate_vertex_pairs"],
                tolerance=merge_tolerance,
                budget=available,
            )
            for vid in over_budget:
                exposures[vid] = {"coincident_duplicate_budget_exceeded"}
        for vid, reasons in sorted(exposures.items()):
            del fans[vid]
            _record_region(
                rejected,
                rejected_total,
                max_items,
                defect="non_manifold_vertices",
                reason=",".join(sorted(reasons)),
                point=work_v[vid],
                origin=origin,
            )
        if fans:
            if exposures:
                cand_v, cand_f, _ = _split_pinch_vertices(work_v, work_f, fans)
                candidate_report = _validate_candidate(cand_v, cand_f)
            if _commit_pass(
                "pinch_vertices",
                cand_v,
                cand_f,
                accepted_total[0],
                candidate_report=candidate_report,
            ):
                repairs_applied["pinch_vertices_split"] = len(fans)
                for vid, vertex_fans in fans.items():
                    _record_region(
                        accepted,
                        accepted_total,
                        max_items,
                        defect="non_manifold_vertices",
                        reason=f"split_pinch_vertex_into_{len(vertex_fans)}_fans",
                        point=work_v[vid],
                        origin=origin,
                    )

    if cfg["repair_self_intersections"] and current_report["_details"]["self_intersection_pairs"]:
        accepted_before = accepted_total[0]
        cand_v, cand_f, slivers_removed = _repair_self_intersections(
            work_v,
            work_f,
            current_report["_details"]["self_intersection_pairs"],
            origin=origin,
            accepted=accepted,
            accepted_total=accepted_total,
            rejected=rejected,
            rejected_total=rejected_total,
            max_items=max_items,
        )
        if slivers_removed and _commit_pass("self_intersections", cand_v, cand_f, accepted_before):
            repairs_applied["self_intersection_slivers_removed"] = slivers_removed

    if any(repairs_applied.values()):
        result = trimesh.Trimesh(vertices=work_v, faces=work_f, process=False)
        after_report = _strip_internal_details(current_report)
        after_geom = _geometry_summary(result, origin)
    else:
        result = mesh
        after_report = before_report
        after_geom = before_geom

    if metrics is not None:
        metrics.update(
            {
                "mode": "repair",
                "before": before_report,
                "after": after_report,
                "before_after_geometry": {"before": before_geom, "after": after_geom},
                "repairs_applied": repairs_applied,
                "accepted_regions_total": int(accepted_total[0]),
                "accepted_regions": accepted,
                "rejected_regions_total": int(rejected_total[0]),
                "rejected_regions": rejected,
                "rolled_back_passes": rolled_back,
            }
        )
    return result
