"""Bounded, locally-guarded mesh topology repair stage."""

from __future__ import annotations

from collections import deque
from typing import Any

import numpy as np
import trimesh

from .console import log as log_message
from .mesh_geometry import _face_geometry_arrays
from .mesh_topology import _unique_face_keep_mask
from .mesh_validation import (
    _DEGENERATE_AREA_EPS,
    _OPPOSITE_NORMAL_DOT,
    _TRACKED_DEFECT_KEYS,
    _edge_incidence_analysis,
    _non_manifold_vertex_fans,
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
) -> tuple[np.ndarray, np.ndarray, int, int, int]:
    if not len(faces):
        removed_v = len(vertices)
        return np.empty((0, 3), dtype=np.float64), np.empty((0, 3), dtype=np.int64), 0, 0, removed_v
    valid_mask = _build_face_valid_mask(vertices, faces)
    degenerate_removed = int(np.count_nonzero(~valid_mask))
    kept_faces = faces[valid_mask]
    duplicate_removed = 0
    if len(kept_faces):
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
) -> tuple[np.ndarray, np.ndarray, int]:
    """Merge coincident vertices only when normals match and no new topology defect arises."""
    if not duplicate_pairs or not len(faces):
        return vertices, faces, 0

    valid_mask = _build_face_valid_mask(vertices, faces)
    areas, normals = _face_geometry_arrays(vertices, faces)
    vnormals, has_normal = _vertex_normals_safe(vertices, faces, normals, areas, valid_mask)

    parent = np.arange(len(vertices), dtype=np.int64)

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = int(parent[x])
        return x

    # Map vertex -> incident faces for fast local invariant checks.
    v_faces: list[list[int]] = [[] for _ in range(len(vertices))]
    for fi in range(len(faces)):
        for c in range(3):
            v_faces[int(faces[fi, c])].append(fi)

    edge_counts = _edge_counts_for_faces(faces)
    work_faces = faces.copy()
    merged = 0

    for a_raw, b_raw in duplicate_pairs:
        a = _find(a_raw)
        b = _find(b_raw)
        if a == b:
            continue
        if a > b:
            a, b = b, a
        midpoint = 0.5 * (vertices[a] + vertices[b])

        # Re-check normal compatibility (protect opposite-facing thin sheets).
        if has_normal[a] and has_normal[b]:
            if float(np.dot(vnormals[a], vnormals[b])) < _OPPOSITE_NORMAL_DOT:
                _record_region(
                    rejected,
                    rejected_total,
                    max_items,
                    defect="duplicate_vertices",
                    reason="opposite_facing_thin_sheet_preserved",
                    point=midpoint,
                    origin=origin,
                )
                continue

        # Tentatively remap faces incident to b from b -> a and validate locally.
        affected_b = v_faces[b]
        if not affected_b:
            parent[b] = a
            continue

        # Check for newly degenerate or duplicate triangles and non-manifold edges.
        local_ok = True
        affected_set = set(v_faces[a]) | set(affected_b)
        before_local_edges: dict[tuple[int, int], int] = {}
        after_local_edges: dict[tuple[int, int], int] = {}
        seen_tris: set[tuple[int, int, int]] = set()

        for fi in affected_set:
            orig_tri = (
                int(work_faces[fi, 0]),
                int(work_faces[fi, 1]),
                int(work_faces[fi, 2]),
            )
            for u, v in (
                (orig_tri[0], orig_tri[1]),
                (orig_tri[1], orig_tri[2]),
                (orig_tri[2], orig_tri[0]),
            ):
                key = (u, v) if u < v else (v, u)
                before_local_edges[key] = before_local_edges.get(key, 0) + 1

            new_tri = tuple(a if vid == b else vid for vid in orig_tri)
            if new_tri[0] == new_tri[1] or new_tri[1] == new_tri[2] or new_tri[2] == new_tri[0]:
                local_ok = False
                break
            s0, s1, s2 = sorted(new_tri)
            canon = (s0, s1, s2)
            if canon in seen_tris:
                local_ok = False
                break
            seen_tris.add(canon)
            for u, v in (
                (new_tri[0], new_tri[1]),
                (new_tri[1], new_tri[2]),
                (new_tri[2], new_tri[0]),
            ):
                key = (u, v) if u < v else (v, u)
                after_local_edges[key] = after_local_edges.get(key, 0) + 1

        if local_ok:
            for key, new_count in after_local_edges.items():
                old_count = edge_counts.get(key, 0) - before_local_edges.get(key, 0)
                if old_count + new_count >= 3:
                    local_ok = False
                    break

        if not local_ok:
            _record_region(
                rejected,
                rejected_total,
                max_items,
                defect="duplicate_vertices",
                reason="merge_would_introduce_topology_defect",
                point=midpoint,
                origin=origin,
            )
            continue

        # Commit merge.
        for key, cnt in before_local_edges.items():
            rem = edge_counts.get(key, 0) - cnt
            if rem <= 0:
                edge_counts.pop(key, None)
            else:
                edge_counts[key] = rem
        for key, cnt in after_local_edges.items():
            edge_counts[key] = edge_counts.get(key, 0) + cnt
        for fi in affected_b:
            for c in range(3):
                if work_faces[fi, c] == b:
                    work_faces[fi, c] = a
            v_faces[a].append(fi)
        v_faces[b] = []
        parent[b] = a
        if has_normal[b]:
            if has_normal[a]:
                combined = vnormals[a] + vnormals[b]
                nlen = float(np.linalg.norm(combined))
                if nlen > 1e-30:
                    vnormals[a] = combined / nlen
            else:
                vnormals[a] = vnormals[b]
                has_normal[a] = True
        merged += 1
        _record_region(
            accepted,
            accepted_total,
            max_items,
            defect="duplicate_vertices",
            reason="merged_coincident_compatible_vertices",
            point=midpoint,
            origin=origin,
        )

    if merged > 0:
        vertices, work_faces = _compact_mesh_arrays(vertices, work_faces)
    return vertices, work_faces, merged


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
    for edge_key, inc in edge_to_directed.items():
        if len(inc) != 2:
            continue
        (f0, d0), (f1, d1) = inc
        if f0 == f1:
            continue
        needs_flip = 1 if d0 == d1 else 0
        adj[f0].append((f1, needs_flip, edge_key))
        adj[f1].append((f0, needs_flip, edge_key))

    sign = np.full(len(faces), -1, dtype=np.int8)
    out_faces = faces.copy()
    flipped_total = 0
    conflicts_seen: set[tuple[int, int]] = set()

    for start in range(len(faces)):
        if sign[start] != -1 or not adj[start]:
            continue
        sign[start] = 0
        comp_nodes = [start]
        queue: deque[int] = deque([start])
        while queue:
            cur = queue.popleft()
            cur_s = int(sign[cur])
            for nxt, needs_flip, edge_key in adj[cur]:
                expected = cur_s ^ needs_flip
                if sign[nxt] == -1:
                    sign[nxt] = expected
                    comp_nodes.append(nxt)
                    queue.append(nxt)
                elif int(sign[nxt]) != expected and edge_key not in conflicts_seen:
                    conflicts_seen.add(edge_key)
                    mid = 0.5 * (vertices[edge_key[0]] + vertices[edge_key[1]])
                    _record_region(
                        rejected,
                        rejected_total,
                        max_items,
                        defect="winding_inconsistencies",
                        reason="non_orientable_conflict_preserved",
                        point=mid,
                        origin=origin,
                    )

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


def _repair_non_manifold(
    vertices: np.ndarray,
    faces: np.ndarray,
    *,
    origin: np.ndarray | None,
    accepted: list[dict[str, Any]],
    accepted_total: list[int],
    rejected: list[dict[str, Any]],
    rejected_total: list[int],
    max_items: int,
) -> tuple[np.ndarray, np.ndarray, int, int]:
    """Conservatively remove clearly redundant non-manifold fins and split pinch vertices."""
    if not len(faces):
        return vertices, faces, 0, 0

    work_v = vertices.copy()
    work_f = faces.copy()
    removed_fins = 0
    split_vertices = 0

    # Pass A: non-manifold edges — only drop clearly redundant tiny/hanging fin faces.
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

    # Pass B: non-manifold pinch vertices (multiple disconnected fans around one vertex).
    # Splitting fans preserves all surfaces with zero shape loss.
    if len(work_f):
        valid_mask = _build_face_valid_mask(work_v, work_f)
        nm_edges_after, _ = _edge_incidence_analysis(work_f, valid_mask, len(work_v))
        pinch_ids, vertex_fans = _non_manifold_vertex_fans(
            work_f, valid_mask, nm_edges_after, len(work_v)
        )
        new_vertices: list[np.ndarray] = []
        next_vid = len(work_v)
        for vid in pinch_ids:
            fans = vertex_fans.get(vid, [])
            if len(fans) <= 1:
                continue
            # Keep the largest fan on the original vertex ID; duplicate for each extra fan.
            fans_sorted = sorted(fans, key=len, reverse=True)
            for extra_fan in fans_sorted[1:]:
                new_vertices.append(work_v[vid].copy())
                for fi in extra_fan:
                    for c in range(3):
                        if work_f[fi, c] == vid:
                            work_f[fi, c] = next_vid
                next_vid += 1
            split_vertices += 1
            _record_region(
                accepted,
                accepted_total,
                max_items,
                defect="non_manifold_vertices",
                reason=f"split_pinch_vertex_into_{len(fans_sorted)}_fans",
                point=work_v[vid],
                origin=origin,
            )
        if new_vertices:
            work_v = np.vstack((work_v, np.asarray(new_vertices, dtype=np.float64)))

    return work_v, work_f, removed_fins, split_vertices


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
) -> tuple[np.ndarray, int]:
    """Split host triangles at T-junction vertices with growth cap and local guards."""
    if not t_junctions or not len(faces):
        return faces, 0

    max_added_faces = max(1, int(len(faces) * max(0.0, float(max_growth_ratio))))
    if max_growth_ratio <= 0.0:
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

    face_list: list[list[int]] = faces.tolist()
    removed_host: set[int] = set()
    edge_to_hosts: dict[tuple[int, int], list[int]] = {}
    for fi, tri in enumerate(face_list):
        a, b, c = tri
        for u, v in ((a, b), (b, c), (c, a)):
            key = (u, v) if u < v else (v, u)
            edge_to_hosts.setdefault(key, []).append(fi)

    added_faces = 0
    splits_applied = 0

    for item in t_junctions:
        vid = int(item["vertex"])
        ea, eb = int(item["edge"][0]), int(item["edge"][1])
        key = (ea, eb) if ea < eb else (eb, ea)
        hosts = [fi for fi in edge_to_hosts.get(key, []) if fi not in removed_host]
        if not hosts:
            continue
        if added_faces + len(hosts) > max_added_faces:
            _record_region(
                rejected,
                rejected_total,
                max_items,
                defect="t_junctions",
                reason="face_growth_budget_exhausted",
                point=item["point"],
                origin=origin,
            )
            continue

        # Validate every host triangle split before committing this T-junction.
        new_tris: list[list[int]] = []
        ok = True
        for fi in hosts:
            tri = face_list[fi]
            if vid in tri:
                ok = False
                break
            # Find directed edge matching (ea, eb) inside tri to preserve winding.
            found_edge = False
            for idx in range(3):
                u = tri[idx]
                v = tri[(idx + 1) % 3]
                w = tri[(idx + 2) % 3]
                if (u == ea and v == eb) or (u == eb and v == ea):
                    t1 = [u, vid, w]
                    t2 = [vid, v, w]
                    orig_cross = np.cross(vertices[v] - vertices[u], vertices[w] - vertices[u])
                    orig_norm = float(np.linalg.norm(orig_cross))
                    if orig_norm <= 2.0 * _DEGENERATE_AREA_EPS:
                        ok = False
                        break
                    orig_n = orig_cross / orig_norm
                    for cand in (t1, t2):
                        c_cross = np.cross(
                            vertices[cand[1]] - vertices[cand[0]],
                            vertices[cand[2]] - vertices[cand[0]],
                        )
                        c_norm = float(np.linalg.norm(c_cross))
                        if c_norm <= 2.0 * _DEGENERATE_AREA_EPS:
                            ok = False
                            break
                        if float(np.dot(c_cross / c_norm, orig_n)) < 0.5:
                            ok = False
                            break
                    if ok:
                        new_tris.append(t1)
                        new_tris.append(t2)
                    found_edge = True
                    break
            if not found_edge or not ok:
                ok = False
                break

        if not ok:
            _record_region(
                rejected,
                rejected_total,
                max_items,
                defect="t_junctions",
                reason="split_would_create_degenerate_or_flipped_face",
                point=item["point"],
                origin=origin,
            )
            continue

        # Commit split: replace each host with two children.
        for fi in hosts:
            removed_host.add(fi)
        for cand in new_tris:
            new_fi = len(face_list)
            face_list.append(cand)
            a, b, c = cand
            for u, v in ((a, b), (b, c), (c, a)):
                ekey = (u, v) if u < v else (v, u)
                edge_to_hosts.setdefault(ekey, []).append(new_fi)
        added_faces += len(hosts)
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

    if not splits_applied:
        return faces, 0
    kept = [tri for idx, tri in enumerate(face_list) if idx not in removed_host]
    return np.asarray(kept, dtype=np.int64), splits_applied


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

    before_full = validate_mesh_topology(
        mesh,
        voxel_size=voxel_size,
        settings=cfg,
        source_origin=origin,
        return_details=True,
    )
    before_report = _strip_internal_details(before_full)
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

    # Pass 1: Conservative cleanup of degenerate/duplicate faces and unused vertices.
    work_v, work_f, deg_rem, dup_rem, unused_rem = _cleanup_degenerate_and_duplicate(work_v, work_f)
    repairs_applied["degenerate_faces_removed"] = deg_rem
    repairs_applied["duplicate_faces_removed"] = dup_rem
    repairs_applied["unused_vertices_removed"] = unused_rem
    if deg_rem or dup_rem or unused_rem:
        _record_region(
            accepted,
            accepted_total,
            max_items,
            defect="cleanup",
            reason=f"removed_deg={deg_rem}_dup={dup_rem}_unused={unused_rem}",
            point=work_v.mean(axis=0) if len(work_v) else [0.0, 0.0, 0.0],
            origin=origin,
        )

    current_counts = dict(before_report["counts"])

    def _run_guarded_pass(
        pass_name: str,
        prev_v: np.ndarray,
        prev_f: np.ndarray,
        cand_v: np.ndarray,
        cand_f: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, bool]:
        nonlocal current_counts
        if np.array_equal(prev_v, cand_v) and np.array_equal(prev_f, cand_f):
            return prev_v, prev_f, True
        check_si = bool(
            cfg["check_self_intersections"]
            and pass_name in {"vertex_merge", "t_junctions", "self_intersections"}
        )
        check_tj = bool(cfg["check_t_junctions"] and pass_name in {"vertex_merge", "t_junctions"})
        pass_cfg = {
            **cfg,
            "check_self_intersections": check_si,
            "check_t_junctions": check_tj,
        }
        cand_mesh = trimesh.Trimesh(vertices=cand_v, faces=cand_f, process=False)
        after_pass = validate_mesh_topology(cand_mesh, voxel_size=voxel_size, settings=pass_cfg)
        keys_to_check = [
            key
            for key in _TRACKED_DEFECT_KEYS
            if (key != "self_intersections" or check_si) and (key != "t_junctions" or check_tj)
        ]
        reasons = [
            f"{key}_increased:{current_counts[key]}->{after_pass['counts'][key]}"
            for key in keys_to_check
            if after_pass["counts"][key] > current_counts[key]
        ]
        if reasons:
            rolled_back.append(f"{pass_name}:{','.join(reasons)}")
            _record_region(
                rejected,
                rejected_total,
                max_items,
                defect=pass_name,
                reason=f"rolled_back:{','.join(reasons)}",
                point=prev_v.mean(axis=0) if len(prev_v) else [0.0, 0.0, 0.0],
                origin=origin,
            )
            return prev_v, prev_f, False
        for key in keys_to_check:
            current_counts[key] = after_pass["counts"][key]
        return cand_v, cand_f, True

    # Pass 2: Conservative coincident vertex merge (preserves opposite-facing thin sheets).
    if cfg["merge_coincident_vertices"] and len(work_f):
        cur_details = validate_mesh_topology(
            trimesh.Trimesh(vertices=work_v, faces=work_f, process=False),
            voxel_size=voxel_size,
            settings={**cfg, "check_self_intersections": False, "check_t_junctions": False},
            return_details=True,
        )["_details"]
        cand_v, cand_f, merged = _merge_coincident_vertices_conservative(
            work_v,
            work_f,
            cur_details["duplicate_vertex_pairs"],
            origin=origin,
            accepted=accepted,
            accepted_total=accepted_total,
            rejected=rejected,
            rejected_total=rejected_total,
            max_items=max_items,
        )
        if merged:
            work_v, work_f, ok = _run_guarded_pass("vertex_merge", work_v, work_f, cand_v, cand_f)
            if ok:
                repairs_applied["duplicate_vertices_merged"] = merged

    # Pass 3: Winding / normal orientation consistency.
    if cfg["repair_winding"] and len(work_f):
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
        if flipped:
            work_v, work_f, ok = _run_guarded_pass("winding", work_v, work_f, work_v, cand_f)
            if ok:
                repairs_applied["faces_reoriented"] = flipped

    # Pass 4: T-junction splitting (must run BEFORE pinch-vertex splitting because
    # T-junction endpoint vertices temporarily look like two disconnected fans).
    if cfg["repair_t_junctions"] and cfg["check_t_junctions"] and len(work_f):
        tj_details = validate_mesh_topology(
            trimesh.Trimesh(vertices=work_v, faces=work_f, process=False),
            voxel_size=voxel_size,
            settings={**cfg, "check_self_intersections": False, "check_t_junctions": True},
            return_details=True,
        )["_details"]["t_junctions"]
        if tj_details:
            cand_f, splits = _repair_t_junctions(
                work_v,
                work_f,
                tj_details,
                max_growth_ratio=float(cfg["max_t_junction_face_growth_ratio"]),
                origin=origin,
                accepted=accepted,
                accepted_total=accepted_total,
                rejected=rejected,
                rejected_total=rejected_total,
                max_items=max_items,
            )
            if splits:
                work_v, work_f, ok = _run_guarded_pass(
                    "t_junctions", work_v, work_f, work_v, cand_f
                )
                if ok:
                    repairs_applied["t_junctions_split"] = splits

    # Pass 5: Non-manifold edges (tiny hanging fins only) and pinch vertex splitting.
    if cfg["repair_non_manifold"] and len(work_f):
        cand_v, cand_f, fins_removed, verts_split = _repair_non_manifold(
            work_v,
            work_f,
            origin=origin,
            accepted=accepted,
            accepted_total=accepted_total,
            rejected=rejected,
            rejected_total=rejected_total,
            max_items=max_items,
        )
        if fins_removed or verts_split:
            work_v, work_f, ok = _run_guarded_pass("non_manifold", work_v, work_f, cand_v, cand_f)
            if ok:
                repairs_applied["non_manifold_fins_removed"] = fins_removed
                repairs_applied["pinch_vertices_split"] = verts_split

    # Pass 6: Self-intersection repair (tiny hanging sliver fins only; retain ambiguous pairs).
    if cfg["repair_self_intersections"] and cfg["check_self_intersections"] and len(work_f):
        si_details = validate_mesh_topology(
            trimesh.Trimesh(vertices=work_v, faces=work_f, process=False),
            voxel_size=voxel_size,
            settings={**cfg, "check_self_intersections": True, "check_t_junctions": False},
            return_details=True,
        )["_details"]["self_intersection_pairs"]
        if si_details:
            cand_v, cand_f, slivers_removed = _repair_self_intersections(
                work_v,
                work_f,
                si_details,
                origin=origin,
                accepted=accepted,
                accepted_total=accepted_total,
                rejected=rejected,
                rejected_total=rejected_total,
                max_items=max_items,
            )
            if slivers_removed:
                work_v, work_f, ok = _run_guarded_pass(
                    "self_intersections", work_v, work_f, cand_v, cand_f
                )
                if ok:
                    repairs_applied["self_intersection_slivers_removed"] = slivers_removed

    # Final compaction and validation.
    work_v, work_f = _compact_mesh_arrays(work_v, work_f)
    any_change = any(value > 0 for value in repairs_applied.values())
    if not any_change:
        result = mesh
        after_report = before_report
        after_geom = before_geom
    else:
        result = trimesh.Trimesh(vertices=work_v, faces=work_f, process=False)
        after_report = validate_mesh_topology(
            result, voxel_size=voxel_size, settings=cfg, source_origin=origin
        )
        # Global safety guard: never return a mesh with strictly worse tracked defects.
        regressed = [
            key
            for key in _TRACKED_DEFECT_KEYS
            if after_report["counts"][key] > before_report["counts"][key]
        ]
        if regressed:
            rolled_back.append(f"global:{','.join(regressed)}")
            result = mesh
            after_report = before_report
            after_geom = before_geom
        else:
            after_geom = _geometry_summary(result, origin)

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
