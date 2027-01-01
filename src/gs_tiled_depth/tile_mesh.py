"""Clip overlapping tile meshes and weld their matching seam vertices."""

from __future__ import annotations

import time
from collections.abc import Callable, Iterable
from typing import TYPE_CHECKING

import numpy as np
from scipy.spatial import cKDTree
from trimesh import Trimesh
from trimesh import grouping as trimesh_grouping
from trimesh import triangles as trimesh_triangles
from trimesh.constants import tol as trimesh_tol

from .console import Progress
from .mesh_simplification import _trim_free_heap_pages, simplify_mesh
from .mesh_topology import (
    _UINT32_MAX,
    _singleton_edges_from_keys,
    _sorted_edge_keys,
    _unique_face_keep_mask,
)

_FACE_VALIDATION_BATCH_SIZE = 250_000
_FACE_REMAP_BATCH_SIZE = 250_000


if TYPE_CHECKING:
    from .profiling import RunProfiler


def _min_triangle_angle(p0: np.ndarray, p1: np.ndarray, p2: np.ndarray) -> np.ndarray:
    """Return the minimum interior angle (radians) for each triangle in a batch."""
    e01 = p1 - p0
    e02 = p2 - p0
    e12 = p2 - p1
    a0 = np.arctan2(np.linalg.norm(np.cross(e01, e02), axis=-1), np.sum(e01 * e02, axis=-1))
    a1 = np.arctan2(np.linalg.norm(np.cross(-e01, e12), axis=-1), np.sum(-e01 * e12, axis=-1))
    a2 = np.arctan2(np.linalg.norm(np.cross(-e02, -e12), axis=-1), np.sum(-e02 * -e12, axis=-1))
    return np.minimum(np.minimum(a0, a1), a2)


def _triangulate_clipped_quads(quad_faces: np.ndarray, quad_coords: np.ndarray) -> np.ndarray:
    """Split each clipped quad [A, B, C, E] along the diagonal maximizing minimum angle.

    Keeps the original winding, vertex IDs, and the existing A-C diagonal on ties.
    """
    a = quad_coords[:, 0, :]
    b = quad_coords[:, 1, :]
    c = quad_coords[:, 2, :]
    e = quad_coords[:, 3, :]
    min_ac = np.minimum(_min_triangle_angle(a, b, c), _min_triangle_angle(a, c, e))
    min_be = np.minimum(_min_triangle_angle(a, b, e), _min_triangle_angle(b, c, e))
    use_be = min_be > min_ac
    tri0 = np.where(use_be[:, None], quad_faces[:, [0, 1, 3]], quad_faces[:, [0, 1, 2]])
    tri1 = np.where(use_be[:, None], quad_faces[:, [1, 2, 3]], quad_faces[:, [0, 2, 3]])
    return np.vstack((tri0, tri1)).astype(np.int64, copy=False)


def _clip_axis_plane(
    vertices: np.ndarray,
    faces: np.ndarray,
    axis: int,
    bound: float,
    keep_direction: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Keep the positive side of an axis-aligned plane without copying all triangles."""
    out_v, out_f, _ = _clip_axis_plane_impl(
        vertices, faces, axis, bound, keep_direction, owns_faces=False
    )
    return out_v, out_f


def _clip_axis_plane_impl(
    vertices: np.ndarray,
    faces: np.ndarray,
    axis: int,
    bound: float,
    keep_direction: float,
    *,
    owns_faces: bool,
) -> tuple[np.ndarray, np.ndarray, bool]:
    """Keep the positive side of an axis-aligned plane while tracking face buffer ownership."""
    if not len(vertices) or not len(faces):
        return np.empty((0, 3), dtype=np.float64), np.empty((0, 3), dtype=np.int64), True
    normal = np.zeros(3, dtype=np.float64)
    normal[axis] = keep_direction

    dots = (vertices[:, axis] - bound) * keep_direction
    if float(dots.max()) < -trimesh_tol.merge:
        del dots
        return np.empty((0, 3), dtype=np.float64), np.empty((0, 3), dtype=np.int64), True
    if float(dots.min()) > trimesh_tol.merge:
        del dots
        referenced = np.zeros(len(vertices), dtype=bool)
        referenced[faces] = True
        if referenced.all():
            return np.ascontiguousarray(vertices, dtype=np.float64), faces, owns_faces
        del referenced
        vertices = np.ascontiguousarray(vertices, dtype=np.float64)
        if not owns_faces:
            faces = np.array(faces, dtype=np.int64, copy=True)
            owns_faces = True
        else:
            new_faces = np.ascontiguousarray(faces, dtype=np.int64)
            owns_faces = owns_faces or (new_faces is not faces)
            faces = new_faces
        vertices = _compact_vertices_in_place(vertices, faces)
        _trim_free_heap_pages()
        return vertices, faces, owns_faces

    v_signs = np.zeros(len(vertices), dtype=np.int8)
    v_signs[dots < -trimesh_tol.merge] = 1
    v_signs[dots > trimesh_tol.merge] = -1
    del dots

    kept_chunks: list[np.ndarray] = []
    cut_chunks: list[np.ndarray] = []
    for start in range(0, len(faces), _FACE_REMAP_BATCH_SIZE):
        stop = min(start + _FACE_REMAP_BATCH_SIZE, len(faces))
        batch = faces[start:stop]
        f_signs = v_signs[batch]
        signs_sum = f_signs.sum(axis=1, dtype=np.int8)
        signs_asum = np.abs(f_signs).sum(axis=1, dtype=np.int8)
        onedge = (signs_asum >= 2) & (np.abs(signs_sum) <= 1)
        inside = signs_sum == -signs_asum
        on_plane = signs_asum == 0
        if on_plane.any():
            on_plane_faces = batch[on_plane]
            on_plane_verts = vertices[on_plane_faces]
            check, valid = trimesh_triangles.normals(on_plane_verts)
            dot_check = np.dot(check, normal)
            keep_on_plane = dot_check < 0.0
            zero_dot = dot_check == 0.0
            if zero_dot.any():
                valid_verts = on_plane_verts[valid]
                offset_sum = (valid_verts[zero_dot, :, axis] - bound).sum(axis=1) * keep_direction
                keep_on_plane[zero_dot] = (offset_sum > 0.0) | (
                    (offset_sum == 0.0) & (keep_direction > 0.0)
                )
            inside_on_plane = np.zeros(len(on_plane_faces), dtype=bool)
            inside_on_plane[valid] = keep_on_plane
            inside[on_plane] = inside_on_plane
        if inside.any():
            kept_chunks.append(batch[inside])
        if onedge.any():
            cut_chunks.append(batch[onedge])

    if not kept_chunks and not cut_chunks:
        del v_signs
        return np.empty((0, 3), dtype=np.float64), np.empty((0, 3), dtype=np.int64), True

    kept_faces = (
        np.concatenate(kept_chunks, axis=0) if kept_chunks else np.empty((0, 3), dtype=np.int64)
    )
    del kept_chunks

    if cut_chunks:
        cut_faces = np.concatenate(cut_chunks, axis=0)
        del cut_chunks
        cut_signs = v_signs[cut_faces]
        del v_signs
        cut_signs_sum = cut_signs.sum(axis=1, dtype=np.int8)

        # Compute edge intersections against the axis-aligned plane directly while
        # preserving original vertex IDs on the retained side so kept and clipped
        # faces remain connected along interior edges.
        o = vertices[cut_faces]
        d = np.roll(o, -1, axis=1) - o
        num = (bound - o[:, :, axis]) * keep_direction
        denom = d[:, :, axis] * keep_direction
        denom[denom == 0.0] = 1e-12
        dist = np.divide(num, denom)
        int_points = dist[:, :, None] * d + o
        del o, d, num, denom, dist

        new_vertex_chunks: list[np.ndarray] = [vertices]
        new_face_chunks: list[np.ndarray] = [kept_faces] if len(kept_faces) else []
        next_vertex_id = len(vertices)

        quad_mask = cut_signs_sum < 0
        if quad_mask.any():
            quad_faces = cut_faces[quad_mask]
            quad_signs = cut_signs[quad_mask]
            quad_int_points = int_points[quad_mask]
            num_quads = len(quad_faces)
            row_idx = np.arange(num_quads)
            quad_int_inds = np.where(quad_signs == 1)[1]
            quad_int_verts = quad_faces[
                row_idx[:, None],
                np.stack(((quad_int_inds + 1) % 3, (quad_int_inds + 2) % 3), axis=1),
            ]
            new_quad_ids = np.arange(
                next_vertex_id, next_vertex_id + 2 * num_quads, dtype=np.int64
            ).reshape(num_quads, 2)
            new_quad_faces = np.concatenate((quad_int_verts, new_quad_ids), axis=1)
            new_quad_vertices = quad_int_points[
                row_idx[:, None],
                np.stack(((quad_int_inds + 2) % 3, quad_int_inds), axis=1),
                :,
            ].reshape(2 * num_quads, 3)
            quad_coords = np.concatenate(
                (vertices[quad_int_verts], new_quad_vertices.reshape(num_quads, 2, 3)),
                axis=1,
            )
            new_vertex_chunks.append(new_quad_vertices)
            new_face_chunks.append(_triangulate_clipped_quads(new_quad_faces, quad_coords))
            next_vertex_id += 2 * num_quads
            del (
                quad_faces,
                quad_signs,
                quad_int_points,
                row_idx,
                quad_int_inds,
                quad_int_verts,
                new_quad_ids,
                new_quad_faces,
                new_quad_vertices,
                quad_coords,
            )

        zero_mask = cut_signs_sum == 0
        if zero_mask.any():
            zero_faces = cut_faces[zero_mask]
            zero_signs = cut_signs[zero_mask]
            zero_int_points = int_points[zero_mask]
            num_zero = len(zero_faces)
            row_idx = np.arange(num_zero)
            kept_idx = np.where(zero_signs == -1)[1]
            zero_idx = np.where(zero_signs == 0)[1]
            drop_idx = np.where(zero_signs == 1)[1]
            kept_then_zero = ((kept_idx + 1) % 3) == zero_idx
            edge_idx = np.where(kept_then_zero, drop_idx, kept_idx)
            new_zero_ids = np.arange(next_vertex_id, next_vertex_id + num_zero, dtype=np.int64)
            new_zero_vertices = zero_int_points[row_idx, edge_idx, :]
            kept_verts = zero_faces[row_idx, kept_idx]
            zero_verts = zero_faces[row_idx, zero_idx]
            new_zero_faces = np.empty((num_zero, 3), dtype=np.int64)
            new_zero_faces[:, 0] = kept_verts
            new_zero_faces[:, 1] = np.where(kept_then_zero, zero_verts, new_zero_ids)
            new_zero_faces[:, 2] = np.where(kept_then_zero, new_zero_ids, zero_verts)
            new_vertex_chunks.append(new_zero_vertices)
            new_face_chunks.append(new_zero_faces)
            next_vertex_id += num_zero
            del (
                zero_faces,
                zero_signs,
                zero_int_points,
                row_idx,
                kept_idx,
                zero_idx,
                drop_idx,
                kept_then_zero,
                edge_idx,
                new_zero_ids,
                new_zero_vertices,
                kept_verts,
                zero_verts,
                new_zero_faces,
            )

        tri_mask = cut_signs_sum > 0
        if tri_mask.any():
            tri_faces = cut_faces[tri_mask]
            tri_signs = cut_signs[tri_mask]
            tri_int_points = int_points[tri_mask]
            num_tris = len(tri_faces)
            row_idx = np.arange(num_tris)
            tri_int_inds = np.where(tri_signs == -1)[1]
            tri_int_verts = tri_faces[row_idx, tri_int_inds].reshape(num_tris, 1)
            new_tri_ids = np.arange(
                next_vertex_id, next_vertex_id + 2 * num_tris, dtype=np.int64
            ).reshape(num_tris, 2)
            new_tri_faces = np.concatenate((tri_int_verts, new_tri_ids), axis=1)
            new_tri_vertices = tri_int_points[
                row_idx[:, None],
                np.stack((tri_int_inds, (tri_int_inds + 2) % 3), axis=1),
                :,
            ].reshape(2 * num_tris, 3)
            new_vertex_chunks.append(new_tri_vertices)
            new_face_chunks.append(new_tri_faces)
            next_vertex_id += 2 * num_tris
            del (
                tri_faces,
                tri_signs,
                tri_int_points,
                row_idx,
                tri_int_inds,
                tri_int_verts,
                new_tri_ids,
                new_tri_faces,
                new_tri_vertices,
            )

        del (
            cut_faces,
            cut_signs,
            cut_signs_sum,
            int_points,
            quad_mask,
            zero_mask,
            tri_mask,
            kept_faces,
        )
        if len(new_vertex_chunks) > 1:
            vertices = np.concatenate(new_vertex_chunks, axis=0)
        del new_vertex_chunks
        faces = (
            np.concatenate(new_face_chunks, axis=0)
            if len(new_face_chunks) > 1
            else new_face_chunks[0]
            if new_face_chunks
            else np.empty((0, 3), dtype=np.int64)
        )
        del new_face_chunks
    else:
        del v_signs
        faces = kept_faces
        del kept_faces

    if not len(faces):
        return np.empty((0, 3), dtype=np.float64), np.empty((0, 3), dtype=np.int64), True

    vertices = np.ascontiguousarray(vertices, dtype=np.float64)
    faces = np.ascontiguousarray(faces, dtype=np.int64)
    vertices = _compact_vertices_in_place(vertices, faces)
    _trim_free_heap_pages()
    return vertices, faces, True


def clip_tile(vertices, faces, lower, upper):
    """Keep mesh faces inside a tile core without adding caps."""
    orig_faces = faces
    vertices = np.asarray(vertices, dtype=np.float64)
    faces = np.asarray(faces, dtype=np.int64)
    faces_owned = faces is not orig_faces
    for axis in range(len(lower)):
        for bound, keep_direction in ((lower[axis], 1.0), (upper[axis], -1.0)):
            if np.isfinite(bound) and len(faces):
                vertices, faces, faces_owned = _clip_axis_plane_impl(
                    vertices,
                    faces,
                    axis,
                    float(bound),
                    keep_direction,
                    owns_faces=faces_owned,
                )
    if not len(faces):
        return np.empty((0, 3), dtype=np.float64), np.empty((0, 3), dtype=np.int64)
    # Only vertices near finite clip planes can be duplicated by slicing.
    band_mask = np.zeros(len(vertices), dtype=bool)
    for axis in range(len(lower)):
        for bound in (lower[axis], upper[axis]):
            if np.isfinite(bound):
                band_mask |= np.abs(vertices[:, axis] - float(bound)) <= 1e-5
    if band_mask.any():
        band_ids = np.flatnonzero(band_mask)
        unique_rel, inverse = trimesh_grouping.unique_rows(vertices[band_ids], digits=10)
        if len(unique_rel) < len(band_ids):
            if not faces_owned:
                faces = np.array(faces, dtype=np.int64, copy=True)
                faces_owned = True
            remap = np.arange(len(vertices), dtype=np.int64)
            remap[band_ids] = band_ids[unique_rel[inverse]]
            for start in range(0, len(faces), _FACE_REMAP_BATCH_SIZE):
                batch = faces[start : start + _FACE_REMAP_BATCH_SIZE]
                batch[:] = remap[batch]
            del remap
        del band_ids, unique_rel, inverse
    del band_mask
    a, b, c = faces.T
    valid = (a != b) & (b != c) & (c != a)
    if not valid.all():
        faces = faces[valid]
        faces_owned = True
    if not len(faces):
        return np.empty((0, 3), dtype=np.float64), np.empty((0, 3), dtype=np.int64)
    referenced = np.zeros(len(vertices), dtype=bool)
    referenced[faces] = True
    if not referenced.all():
        if not faces_owned:
            faces = np.array(faces, dtype=np.int64, copy=True)
            faces_owned = True
        vertices = _compact_vertices_in_place(vertices, faces)
    del referenced
    _trim_free_heap_pages()
    return vertices.reshape(-1, 3), faces.reshape(-1, 3)


def simplify_tile_mesh(vertices, faces, target_face_ratio, *, preserve_border=True):
    """Simplify a clipped tile while optionally retaining its open boundary."""
    vertices = np.asarray(vertices, dtype=np.float64).reshape(-1, 3)
    faces = np.asarray(faces, dtype=np.int64).reshape(-1, 3)
    if target_face_ratio >= 1.0 or not len(faces):
        return vertices, faces

    # Clipping and welding can collapse a triangle onto a point or an edge.
    # Remove these faces before counting boundary and non-manifold edges.
    a, b, c = faces.T
    valid = (a != b) & (b != c) & (c != a)
    if not valid.all():
        faces = faces[valid]
        if not len(faces):
            return vertices[:0], faces

    simplified = simplify_mesh(
        Trimesh(vertices=vertices, faces=faces, process=False),
        {"target_face_ratio": target_face_ratio, "preserve_border": preserve_border},
    )
    return np.asarray(simplified.vertices), np.asarray(simplified.faces)


def _seam_normals(points, faces, ids):
    """Area-weighted incident normals for interface vertices only."""
    index = np.full(len(points), -1, dtype=np.int64)
    index[ids] = np.arange(len(ids))
    local = index[faces]
    selected = (local >= 0).any(axis=1)
    a, b, c = points[faces[selected]].transpose(1, 0, 2)
    normals = np.zeros((len(ids) + 1, 3))
    np.add.at(normals, local[selected], np.cross(b - a, c - a)[:, None, :])
    return normals[:-1] / np.maximum(np.linalg.norm(normals[:-1], axis=1, keepdims=True), 1e-30)


_INT32_MAX = np.iinfo(np.int32).max


def _faces_matching_vertex_mask(faces, mask, *, min_count: int = 1):
    selected = []
    for start in range(0, len(faces), _FACE_VALIDATION_BATCH_SIZE):
        stop = min(start + _FACE_VALIDATION_BATCH_SIZE, len(faces))
        hits = mask[faces[start:stop]].sum(axis=1) >= min_count
        if hits.any():
            selected.append(np.flatnonzero(hits) + start)
    return np.concatenate(selected) if selected else np.empty(0, dtype=np.int64)


def _split_seams(
    points,
    faces,
    owners,
    epsilon,
    tolerance,
    progress: Progress | None = None,
    *,
    face_buffer: np.ndarray | None = None,
):
    """Split a coarse edge only along a unique in-plane open path between welded endpoints."""
    if not owners:
        return faces
    boundary = _boundary_edges(faces, vertex_count=len(points))
    neighbors = {}
    for index, (a, b) in enumerate(boundary):
        if progress is not None and index % 1024 == 0:
            progress.update(index, len(boundary), detail="indexing seam edges")
        a, b = int(a), int(b)
        neighbors.setdefault(a, []).append(b)
        neighbors.setdefault(b, []).append(a)
    splits = {}
    for index, (a, b) in enumerate(boundary):
        if progress is not None and index % 1024 == 0:
            progress.update(index, len(boundary), detail="scanning seam edges")
        a, b = int(a), int(b)
        if a not in owners or b not in owners or len(owners[a] & owners[b]) < 2:
            continue
        shared = sorted(owners[a] & owners[b])
        axes = np.flatnonzero(np.ptp(shared, axis=0))
        direction = points[b] - points[a]
        length = np.linalg.norm(direction)
        if length <= epsilon:
            continue
        direction /= length
        path = [a]
        along = 0.0
        while path[-1] != b:
            options = []
            for v in neighbors[path[-1]]:
                if path[-1] == a and v == b:
                    continue
                delta = points[v] - points[a]
                t = delta @ direction
                if (
                    along < t <= length + epsilon
                    and np.all(np.abs(delta[axes]) <= epsilon)
                    and np.linalg.norm(delta - t * direction) <= min(tolerance, length / 4)
                ):
                    options.append((v, t))
            if len(options) != 1:
                break
            v, along = options[0]
            path.append(v)
        if path[-1] == b:
            splits[a, b] = path
            splits[b, a] = path[::-1]
    del boundary, neighbors
    if not splits:
        return faces

    def edge(u, v):
        return (u, v) if u < v else (v, u)

    # Only edges incident to interior path vertices can conflict with new fan spokes.
    interior_mask = np.zeros(len(points), dtype=bool)
    for path in splits.values():
        interior_mask[path[1:-1]] = True
    incident = faces[_faces_matching_vertex_mask(faces, interior_mask, min_count=1)]
    del interior_mask
    occupied = {edge(int(u), int(v)) for a, b, c in incident for u, v in ((a, b), (b, c), (c, a))}
    del incident
    consumed = set()
    owner_mask = np.zeros(len(points), dtype=bool)
    owner_mask[list(owners)] = True
    affected = _faces_matching_vertex_mask(faces, owner_mask, min_count=2)
    del owner_mask
    extra = []
    for index, i in enumerate(affected):
        if progress is not None and index % 1024 == 0:
            progress.update(index, len(affected), detail="splitting seam faces")
        f0, f1, f2 = int(faces[i, 0]), int(faces[i, 1]), int(faces[i, 2])
        remaining = {e for e in ((f0, f1), (f1, f2), (f2, f0)) if e in splits}
        if not remaining:
            continue
        pending = [(f0, f1, f2)]
        final_tris = []
        changed = False
        while pending:
            t0, t1, t2 = pending.pop()
            was_split = False
            for a, b, c in ((t0, t1, t2), (t1, t2, t0), (t2, t0, t1)):
                if (a, b) not in remaining:
                    continue
                path = splits.get((a, b))
                if path and c not in path:
                    rays = points[path] - points[c]
                    normal = np.cross(rays[0], rays[-1])
                    if np.any(np.cross(rays[:-1], rays[1:]) @ normal <= 0):
                        continue
                    spokes = {edge(c, v) for v in path[1:-1]}
                    boundary_edges = {edge(u, v) for u, v in zip(path[:-1], path[1:], strict=True)}
                    boundary_edges.add(edge(a, b))
                    if not occupied.isdisjoint(spokes) or not consumed.isdisjoint(boundary_edges):
                        continue
                    occupied.update(spokes)
                    consumed.update(boundary_edges)
                    remaining.discard((a, b))
                    changed = True
                    was_split = True
                    for u, v in zip(path[:-1], path[1:], strict=True):
                        child = (u, v, c)
                        if remaining and (
                            (u, v) in remaining or (v, c) in remaining or (c, u) in remaining
                        ):
                            pending.append(child)
                        else:
                            final_tris.append(child)
                    break
            if not was_split:
                final_tris.append((t0, t1, t2))
        if changed:
            faces[i] = final_tris[0]
            extra.extend(final_tris[1:])
    del splits, occupied, consumed, affected
    if not extra:
        return faces
    extra_arr = np.asarray(extra, dtype=faces.dtype)
    del extra
    if (
        face_buffer is not None
        and np.shares_memory(faces, face_buffer)
        and len(faces) + len(extra_arr) <= len(face_buffer)
    ):
        end = len(faces) + len(extra_arr)
        face_buffer[len(faces) : end] = extra_arr
        return face_buffer[:end]
    return np.vstack((faces, extra_arr))


def _boundary_edges(faces, *, return_topology: bool = False, vertex_count: int | None = None):
    if len(faces):
        min_index = int(faces.min())
        max_index = int(faces.max()) if vertex_count is None else vertex_count - 1
    else:
        min_index = 0
        max_index = -1
    if len(faces) == 0:
        boundary = np.empty((0, 2), dtype=np.int64)
        if not return_topology:
            return boundary
        return boundary, {"boundary_edges": 0, "non_manifold_edges": 0}
    if min_index >= 0 and max_index < _INT32_MAX and len(faces) <= _INT32_MAX:
        from ._simplification import boundary_edges_and_topology

        bucket_faces = (
            faces
            if faces.dtype in (np.dtype(np.int32), np.dtype(np.int64))
            else np.asarray(faces, dtype=np.int64)
        )
        n = max_index + 1
        boundary, boundary_count, non_manifold = boundary_edges_and_topology(bucket_faces, n)
        if not return_topology:
            return boundary
        return boundary, {
            "boundary_edges": int(boundary_count),
            "non_manifold_edges": int(non_manifold),
        }
    if min_index >= 0 and max_index <= _UINT32_MAX:
        keys = _sorted_edge_keys(faces)
        singleton = _singleton_edges_from_keys(keys)
        boundary = keys[singleton]
        boundary = np.column_stack((boundary >> 32, boundary & _UINT32_MAX)).astype(
            np.int64, copy=False
        )
        if not return_topology:
            return boundary
        group_ends = np.empty(len(keys), dtype=bool)
        group_ends[:-1] = keys[:-1] != keys[1:]
        group_ends[-1] = True
        non_manifold = group_ends[2:] & (keys[2:] == keys[1:-1]) & (keys[1:-1] == keys[:-2])
        return boundary, {
            "boundary_edges": int(np.count_nonzero(singleton)),
            "non_manifold_edges": int(np.count_nonzero(non_manifold)),
        }

    edges = np.sort(
        np.concatenate((faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]])),
        axis=1,
    )
    unique, counts = np.unique(edges, return_counts=True, axis=0)
    boundary = unique[counts == 1]
    if not return_topology:
        return boundary
    return boundary, {
        "boundary_edges": int(np.count_nonzero(counts == 1)),
        "non_manifold_edges": int(np.count_nonzero(counts >= 3)),
    }


def _unique_face_indices(faces):
    _, first = np.unique(np.sort(faces, axis=1), return_index=True, axis=0)
    index_dtype = np.uint32 if len(faces) <= _UINT32_MAX else np.uint64
    return np.sort(first).astype(index_dtype, copy=False)


def _unique_faces(faces):
    keep = _unique_face_keep_mask(faces, int(faces.max(initial=0)) + 1)
    if keep.all():
        return faces
    write = 0
    for start in range(0, len(faces), _FACE_VALIDATION_BATCH_SIZE):
        stop = min(start + _FACE_VALIDATION_BATCH_SIZE, len(faces))
        retained = faces[start:stop][keep[start:stop]]
        next_write = write + len(retained)
        faces[write:next_write] = retained
        write = next_write
    return faces[:write]


def _nondegenerate_face_mask(points, faces):
    valid = np.empty(len(faces), dtype=bool)
    for start in range(0, len(faces), _FACE_VALIDATION_BATCH_SIZE):
        stop = min(start + _FACE_VALIDATION_BATCH_SIZE, len(faces))
        face_points = points[faces[start:stop]]
        first, second, third = face_points.transpose(1, 0, 2)
        valid[start:stop] = np.any(
            np.cross(second - first, third - first) != 0,
            axis=1,
        )
    return valid


def _on_plane(vertices, axis, plane, epsilon):
    return np.abs(vertices[..., axis] - plane) <= epsilon


def _mutual_matches(left, right, tolerance):
    if not len(left) or not len(right):
        return np.empty((0, 2), dtype=np.int64)
    distance, nearest_right = cKDTree(right).query(left)
    _, nearest_left = cKDTree(left).query(right)
    left_index = np.arange(len(left))
    match = (distance <= tolerance) & (nearest_left[nearest_right] == left_index)
    return np.column_stack((left_index[match], nearest_right[match]))


def _weld_root(parent, vertex):
    root = vertex
    while root in parent and parent[root] != root:
        root = parent[root]
    while vertex in parent and parent[vertex] != vertex:
        next_vertex = parent[vertex]
        parent[vertex] = root
        vertex = next_vertex
    return root


def _remap_faces_in_place(faces, parent):
    if not parent:
        return
    dtype = faces.dtype if faces.dtype in (np.dtype(np.int32), np.dtype(np.int64)) else np.int64
    welded_vertices = np.fromiter(parent, dtype=dtype, count=len(parent))
    roots = np.fromiter(
        (_weld_root(parent, int(vertex)) for vertex in welded_vertices),
        dtype=dtype,
        count=len(welded_vertices),
    )
    order = np.argsort(welded_vertices)
    welded_vertices = welded_vertices[order]
    roots = roots[order]
    for start in range(0, len(faces), _FACE_REMAP_BATCH_SIZE):
        stop = min(start + _FACE_REMAP_BATCH_SIZE, len(faces))
        batch = faces[start:stop]
        positions = np.searchsorted(welded_vertices, batch)
        matched = positions < len(welded_vertices)
        matched &= welded_vertices[np.minimum(positions, len(welded_vertices) - 1)] == batch
        batch[matched] = roots[positions[matched]]


def _remove_degenerate_faces_in_place(points, faces):
    write = 0
    for start in range(0, len(faces), _FACE_VALIDATION_BATCH_SIZE):
        stop = min(start + _FACE_VALIDATION_BATCH_SIZE, len(faces))
        batch = faces[start:stop]
        valid = _nondegenerate_face_mask(points, batch)
        retained = batch[valid]
        next_write = write + len(retained)
        faces[write:next_write] = retained
        write = next_write
    return faces[:write]


def _compact_vertices_in_place(points, faces):
    """Keep referenced points in source order and renumber the owned face buffer."""
    referenced = np.zeros(len(points), dtype=bool)
    referenced[faces] = True
    if referenced.all():
        return points
    if faces.dtype == np.dtype(np.int32) and len(points) <= _INT32_MAX:
        dtype = np.int32
    elif len(points) <= _UINT32_MAX:
        dtype = np.uint32
    else:
        dtype = np.uint64
    mapping = np.cumsum(referenced, dtype=dtype)
    for start in range(0, len(faces), _FACE_REMAP_BATCH_SIZE):
        batch = faces[start : start + _FACE_REMAP_BATCH_SIZE]
        batch[:] = mapping[batch] - 1
    del mapping
    return points[referenced]


def join_tiles(
    parts,
    voxel_width,
    *,
    match_tolerance_voxels: float = 0.25,
    plane_tolerance_voxels: float = 0.0001,
):
    """Weld reciprocal seam vertices between adjacent clipped tile meshes."""
    return _join_tiles_from_loader(
        parts,
        parts.__getitem__,
        voxel_width,
        match_tolerance_voxels=match_tolerance_voxels,
        plane_tolerance_voxels=plane_tolerance_voxels,
    )


def join_tiles_from_loader(
    tile_keys: Iterable,
    load_part: Callable,
    voxel_width,
    *,
    match_tolerance_voxels: float = 0.25,
    plane_tolerance_voxels: float = 0.0001,
    stage_elapsed_seconds: dict[str, float] | None = None,
    profiler: RunProfiler | None = None,
    progress: Progress | None = None,
):
    """Join tiles from a loader while keeping at most one tile's arrays in memory."""
    return _join_tiles_from_loader(
        tile_keys,
        load_part,
        voxel_width,
        match_tolerance_voxels=match_tolerance_voxels,
        plane_tolerance_voxels=plane_tolerance_voxels,
        stage_elapsed_seconds=stage_elapsed_seconds,
        profiler=profiler,
        progress=progress,
    )


def _join_tiles_from_loader(
    tile_keys,
    load_part,
    voxel_width,
    *,
    match_tolerance_voxels: float,
    plane_tolerance_voxels: float,
    stage_elapsed_seconds: dict[str, float] | None = None,
    profiler: RunProfiler | None = None,
    progress: Progress | None = None,
):
    ordered_tiles = sorted(tile_keys)
    boundary_vertices = {}
    normals = {}
    bounds = {}
    offsets = {}
    retained_face_masks = {}
    offset = 0
    face_count = 0
    for index, tile in enumerate(ordered_tiles):
        if progress is not None:
            progress.update(index, len(ordered_tiles), detail="scanning tile boundaries")
        points, source_faces, lower, upper = load_part(tile)
        source_faces = np.asarray(source_faces, dtype=np.int64)
        if len(source_faces):
            non_degenerate = (
                (source_faces[:, 0] != source_faces[:, 1])
                & (source_faces[:, 1] != source_faces[:, 2])
                & (source_faces[:, 2] != source_faces[:, 0])
            )
            if not np.all(non_degenerate):
                valid_ids = np.flatnonzero(non_degenerate)
                face_indices = valid_ids[_unique_face_indices(source_faces[valid_ids])]
            else:
                face_indices = _unique_face_indices(source_faces)
            del non_degenerate
        else:
            face_indices = np.empty(0, dtype=np.int64)
        triangles = source_faces
        if len(face_indices) < len(source_faces):
            triangles = source_faces[face_indices]
            keep_mask = np.zeros(len(source_faces), dtype=bool)
            keep_mask[face_indices] = True
            retained_face_masks[tile] = np.packbits(keep_mask)
            del keep_mask
        del face_indices
        points = np.asarray(points, dtype=np.float64)
        boundary_edges = _boundary_edges(triangles, vertex_count=len(points))
        boundary_vertices[tile] = np.unique(boundary_edges).astype(np.int64, copy=False)
        normals[tile] = _seam_normals(points, triangles, boundary_vertices[tile])
        bounds[tile] = (np.asarray(lower), np.asarray(upper))
        offsets[tile] = offset
        offset += len(points)
        face_count += len(triangles)
        del points, source_faces, triangles, boundary_edges

    face_dtype = np.int32 if offset <= _INT32_MAX else np.int64
    points = np.empty((offset, 3), dtype=np.float64)
    triangles = np.empty((face_count, 3), dtype=face_dtype)
    if profiler is not None:
        profiler.buffers(staged_vertices=points.nbytes, staged_faces=triangles.nbytes)
    face_offset = 0
    for index, tile in enumerate(ordered_tiles):
        if progress is not None:
            progress.update(index, len(ordered_tiles), detail="assembling tiles")
        source_points, source_faces, _, _ = load_part(tile)
        source_faces = np.asarray(source_faces, dtype=face_dtype)
        packed_keep_mask = retained_face_masks.get(tile)
        if packed_keep_mask is None:
            tile_faces = source_faces
        else:
            face_indices = np.flatnonzero(np.unpackbits(packed_keep_mask, count=len(source_faces)))
            tile_faces = source_faces[face_indices]
            del face_indices
        vertex_offset = offsets[tile]
        points[vertex_offset : vertex_offset + len(source_points)] = source_points
        next_face_offset = face_offset + len(tile_faces)
        np.add(
            tile_faces,
            vertex_offset,
            out=triangles[face_offset:next_face_offset],
            casting="unsafe",
        )
        face_offset = next_face_offset
        del source_points, source_faces, tile_faces
    del retained_face_masks

    epsilon = voxel_width * plane_tolerance_voxels
    match_tolerance = voxel_width * match_tolerance_voxels
    normal_offset_tolerance = 0.5 * match_tolerance
    if profiler is not None:
        profiler.set_stage("tile_welding")
    if profiler is not None:
        profiler.buffers(
            boundary_vertices=sum(vertices.nbytes for vertices in boundary_vertices.values()),
        )
    parent = {}
    owners = {}
    members: dict[int, list[tuple[int, np.ndarray]]] = {}
    pairs_found = 0
    interfaces = []
    dimensions = len(next(iter(bounds))) if bounds else 2
    for index, (tile, (_, high)) in enumerate(bounds.items()):
        if progress is not None:
            progress.update(index, len(bounds), detail="welding tile seams")
        for axis in range(dimensions):
            neighbor = tuple(value + (index == axis) for index, value in enumerate(tile))
            if neighbor not in bounds:
                continue
            plane = high[axis]
            other_axes = [index for index in range(dimensions) if index != axis]
            face_bounds = [(index, bounds[tile][0][index], high[index]) for index in other_axes]
            interfaces.append((axis, plane, face_bounds))
            candidates = []
            for key in (tile, neighbor):
                ids = boundary_vertices[key] + offsets[key]
                candidates.append(ids[_on_plane(points[ids], axis, plane, epsilon)])
            left, right = candidates
            matches = _mutual_matches(points[left], points[right], match_tolerance)
            if len(matches):
                vectors = []
                for k, key in enumerate((tile, neighbor)):
                    indices = candidates[k][matches[:, k]] - offsets[key]
                    vectors.append(normals[key][np.searchsorted(boundary_vertices[key], indices)])
                delta = points[left[matches[:, 0]]] - points[right[matches[:, 1]]]
                cosine = np.sum(vectors[0] * vectors[1], axis=1)
                # Two offset, parallel sheets must not collapse onto one another,
                # while small sub-voxel planar seam disagreements should still weld.
                offset_normal = 0.5 * (
                    np.abs(np.sum(delta * vectors[0], axis=1))
                    + np.abs(np.sum(delta * vectors[1], axis=1))
                )
                keep = (cosine > -0.99) & ~(
                    (cosine > 0.99999) & (offset_normal > normal_offset_tolerance)
                )
                matches = matches[keep]
                vectors = [vectors[0][keep], vectors[1][keep]]
            else:
                vectors = [np.empty((0, 3), dtype=np.float64), np.empty((0, 3), dtype=np.float64)]
            for other_axis, low, upper in face_bounds:
                for crossing in (low, upper):
                    if not np.isfinite(crossing):
                        continue
                    on_left = _on_plane(points[left[matches[:, 0]]], other_axis, crossing, epsilon)
                    on_right = _on_plane(
                        points[right[matches[:, 1]]], other_axis, crossing, epsilon
                    )
                    keep = on_left == on_right
                    matches = matches[keep]
                    vectors = [vectors[0][keep], vectors[1][keep]]
            for match_idx, (first_match, second_match) in enumerate(matches):
                first_orig = int(left[first_match])
                second_orig = int(right[second_match])
                first = _weld_root(parent, first_orig)
                second = _weld_root(parent, second_orig)
                first_owners = owners.get(first, {tile})
                second_owners = owners.get(second, {neighbor})
                if first == second or first_owners & second_owners:
                    continue
                representative, other = sorted((first, second))
                first_members = members.get(first, [(first_orig, vectors[0][match_idx])])
                second_members = members.get(second, [(second_orig, vectors[1][match_idx])])
                if len(first_owners) > 1 or len(second_owners) > 1:
                    rep_source = first_members if representative == first else second_members
                    rep_normal = next(
                        v_normal for vid, v_normal in rep_source if vid == representative
                    )
                    rep_point = points[representative]
                    compatible = True
                    for vid, v_normal in (*first_members, *second_members):
                        if vid == representative:
                            continue
                        member_delta = points[vid] - rep_point
                        if float(np.linalg.norm(member_delta)) > match_tolerance:
                            compatible = False
                            break
                        member_cos = float(np.dot(v_normal, rep_normal))
                        member_offset = 0.5 * (
                            abs(float(np.dot(member_delta, v_normal)))
                            + abs(float(np.dot(member_delta, rep_normal)))
                        )
                        if member_cos <= -0.99 or (
                            member_cos > 0.99999 and member_offset > normal_offset_tolerance
                        ):
                            compatible = False
                            break
                    if not compatible:
                        continue
                parent[representative] = representative
                parent[other] = representative
                owners[representative] = first_owners | second_owners
                members[representative] = first_members + second_members
                members.pop(other, None)
                pairs_found += 1

    del members
    if profiler is not None:
        profiler.set_stage("tile_remapping")
        profiler.buffers(
            weld_parent_entries=len(parent),
            remapped_face_array=triangles.nbytes,
        )
    del boundary_vertices, normals, offsets, bounds
    _trim_free_heap_pages()
    _remap_faces_in_place(triangles, parent)
    del parent
    face_buffer = triangles
    triangles = _remove_degenerate_faces_in_place(points, triangles)
    triangles = _unique_faces(triangles)
    _trim_free_heap_pages()
    triangles = _split_seams(
        points,
        triangles,
        owners,
        epsilon,
        match_tolerance,
        progress,
        face_buffer=face_buffer,
    )
    del face_buffer, owners
    _trim_free_heap_pages()
    points = _compact_vertices_in_place(points, triangles)
    _trim_free_heap_pages()
    if profiler is not None:
        profiler.set_stage("topology_aggregation")
        profiler.buffers(stitched_vertices=points.nbytes, stitched_faces=triangles.nbytes)
    topology_started = time.perf_counter() if stage_elapsed_seconds is not None else 0.0
    boundary_edges, topology = _boundary_edges(
        triangles, return_topology=True, vertex_count=len(points)
    )
    _trim_free_heap_pages()
    if stage_elapsed_seconds is not None:
        stage_elapsed_seconds["topology_aggregation"] = (
            stage_elapsed_seconds.get("topology_aggregation", 0.0)
            + time.perf_counter()
            - topology_started
        )
    if profiler is not None:
        profiler.set_stage("seam_measurement")
    interface_bounds = {}
    for axis, plane, face_bounds in interfaces:
        interface_bounds.setdefault(axis, {}).setdefault(plane, []).append(face_bounds)
    interface_planes = {
        axis: np.asarray(sorted(planes), dtype=np.float64)
        for axis, planes in interface_bounds.items()
    }
    xy_interface_intervals = {}
    if dimensions == 2:
        for axis, planes_map in interface_bounds.items():
            for plane, bounds_list in planes_map.items():
                other_axis = bounds_list[0][0][0]
                lows = np.asarray([b[0][1] - epsilon for b in bounds_list], dtype=np.float64)
                highs = np.asarray([b[0][2] + epsilon for b in bounds_list], dtype=np.float64)
                order = np.argsort(lows, kind="mergesort")
                sorted_lows = lows[order]
                prefix_max_highs = np.maximum.accumulate(highs[order])
                xy_interface_intervals[(axis, plane)] = (other_axis, sorted_lows, prefix_max_highs)
    seam_boundary_edges = 0
    seam_boundary_length = 0.0
    for start in range(0, len(boundary_edges), _FACE_REMAP_BATCH_SIZE):
        if progress is not None:
            progress.update(start, len(boundary_edges), detail="measuring seam boundaries")
        stop = min(start + _FACE_REMAP_BATCH_SIZE, len(boundary_edges))
        edges = points[boundary_edges[start:stop]]
        on_seam = np.zeros(len(edges), dtype=bool)
        for axis, planes in interface_planes.items():
            midpoint = edges[:, 0, axis] + (edges[:, 1, axis] - edges[:, 0, axis]) * 0.5
            plane_indices = np.searchsorted(planes, midpoint).clip(max=len(planes) - 1)
            previous_indices = np.maximum(plane_indices - 1, 0)
            closer_to_previous = np.abs(midpoint - planes[previous_indices]) < np.abs(
                midpoint - planes[plane_indices]
            )
            plane_indices[closer_to_previous] = previous_indices[closer_to_previous]
            on_plane = np.all(
                np.abs(edges[:, :, axis] - planes[plane_indices, None]) <= epsilon,
                axis=1,
            )
            for plane_index in np.unique(plane_indices[on_plane]):
                selected = np.flatnonzero(on_plane & (plane_indices == plane_index))
                plane = planes[plane_index]
                xy_entry = xy_interface_intervals.get((axis, plane))
                if xy_entry is not None:
                    other_axis, sorted_lows, prefix_max_highs = xy_entry
                    coords = edges[selected, :, other_axis]
                    e_min = np.minimum(coords[:, 0], coords[:, 1])
                    e_max = np.maximum(coords[:, 0], coords[:, 1])
                    idx = np.searchsorted(sorted_lows, e_min, side="right") - 1
                    valid = idx >= 0
                    within_face = np.zeros(len(selected), dtype=bool)
                    within_face[valid] = prefix_max_highs[idx[valid]] >= e_max[valid]
                    on_seam[selected] |= within_face
                else:
                    within_face = np.zeros(len(selected), dtype=bool)
                    for face_bounds in interface_bounds[axis][plane]:
                        within_interface = np.ones(len(selected), dtype=bool)
                        for other_axis, low, high in face_bounds:
                            within_interface &= (
                                (edges[selected, :, other_axis] >= low - epsilon)
                                & (edges[selected, :, other_axis] <= high + epsilon)
                            ).all(axis=1)
                        within_face |= within_interface
                    on_seam[selected] |= within_face
        seam_boundary_edges += int(on_seam.sum())
        seam_boundary_length += float(
            np.linalg.norm(edges[on_seam, 1] - edges[on_seam, 0], axis=1).sum()
        )
    return (
        points,
        triangles,
        {
            "welded_pairs": pairs_found,
            "seam_boundary_edges": seam_boundary_edges,
            "seam_boundary_length": seam_boundary_length,
            "mesh_topology": {"stitched": topology},
        },
    )
