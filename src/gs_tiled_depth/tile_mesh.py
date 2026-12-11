"""Clip overlapping tile meshes and weld their matching seam vertices."""

from __future__ import annotations

import time
from collections.abc import Callable, Iterable
from typing import TYPE_CHECKING

import numpy as np
from scipy.spatial import cKDTree
from trimesh import Trimesh
from trimesh.intersections import slice_faces_plane

from .meshops import _UINT32_MAX, _singleton_edges_from_keys, _sorted_edge_keys

_FACE_VALIDATION_BATCH_SIZE = 250_000
_FACE_REMAP_BATCH_SIZE = 250_000


if TYPE_CHECKING:
    from .profiling import RunProfiler


def clip_tile(vertices, faces, lower, upper):
    """Keep mesh faces inside a tile core without adding caps."""
    vertices = np.asarray(vertices, dtype=np.float64)
    for axis in range(len(lower)):
        normal = np.eye(3)[axis]
        for bound, keep_direction in ((lower[axis], 1), (upper[axis], -1)):
            if np.isfinite(bound) and len(faces):
                vertices, faces, _ = slice_faces_plane(
                    vertices,
                    faces,
                    normal * keep_direction,
                    normal * bound,
                )
    mesh = Trimesh(vertices=vertices, faces=faces, process=False)
    mesh.merge_vertices(digits_vertex=10)
    return (
        np.asarray(mesh.vertices).reshape(-1, 3),
        np.asarray(mesh.faces, dtype=np.int64).reshape(-1, 3),
    )


def simplify_tile_mesh(vertices, faces, target_face_ratio, *, preserve_border=True):
    """Simplify a clipped tile while optionally retaining its open boundary."""
    vertices = np.asarray(vertices, dtype=np.float64).reshape(-1, 3)
    faces = np.asarray(faces, dtype=np.int64).reshape(-1, 3)
    if len(faces) < 4 or target_face_ratio >= 1.0:
        return vertices, faces

    import fast_simplification

    simplified_vertices, simplified_faces = fast_simplification.simplify(
        vertices,
        faces,
        target_reduction=1.0 - target_face_ratio,
        preserve_border=preserve_border,
    )
    return (
        np.asarray(simplified_vertices, dtype=np.float64).reshape(-1, 3),
        np.asarray(simplified_faces, dtype=np.int64).reshape(-1, 3),
    )


def _boundary_edges(faces, *, return_topology: bool = False):
    if len(faces) and faces.min() >= 0 and faces.max() <= _UINT32_MAX:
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
    return faces[_unique_face_indices(faces)]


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
    welded_vertices = np.fromiter(parent, dtype=np.int64, count=len(parent))
    roots = np.fromiter(
        (_weld_root(parent, int(vertex)) for vertex in welded_vertices),
        dtype=np.int64,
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


def _compact_faces(faces, referenced):
    compact = np.empty(faces.shape, dtype=np.int64)
    for start in range(0, len(faces), _FACE_REMAP_BATCH_SIZE):
        stop = min(start + _FACE_REMAP_BATCH_SIZE, len(faces))
        compact[start:stop] = np.searchsorted(referenced, faces[start:stop])
    return compact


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
):
    ordered_tiles = sorted(tile_keys)
    boundary_vertices = {}
    bounds = {}
    offsets = {}
    retained_face_masks = {}
    offset = 0
    face_count = 0
    for tile in ordered_tiles:
        points, source_faces, lower, upper = load_part(tile)
        source_faces = np.asarray(source_faces, dtype=np.int64)
        face_indices = _unique_face_indices(source_faces)
        triangles = source_faces[face_indices]
        if len(face_indices) < len(source_faces):
            keep_mask = np.zeros(len(source_faces), dtype=bool)
            keep_mask[face_indices] = True
            retained_face_masks[tile] = np.packbits(keep_mask)
        points = np.asarray(points, dtype=np.float64)
        boundary_edges = _boundary_edges(triangles)
        boundary_vertices[tile] = np.unique(boundary_edges)
        bounds[tile] = (np.asarray(lower), np.asarray(upper))
        offsets[tile] = offset
        offset += len(points)
        face_count += len(triangles)

    points = np.empty((offset, 3), dtype=np.float64)
    triangles = np.empty((face_count, 3), dtype=np.int64)
    if profiler is not None:
        profiler.buffers(staged_vertices=points.nbytes, staged_faces=triangles.nbytes)
    face_offset = 0
    for tile in ordered_tiles:
        source_points, source_faces, _, _ = load_part(tile)
        source_faces = np.asarray(source_faces, dtype=np.int64)
        packed_keep_mask = retained_face_masks.get(tile)
        if packed_keep_mask is None:
            tile_faces = source_faces
        else:
            face_indices = np.flatnonzero(np.unpackbits(packed_keep_mask, count=len(source_faces)))
            tile_faces = source_faces[face_indices]
        vertex_offset = offsets[tile]
        points[vertex_offset : vertex_offset + len(source_points)] = source_points
        next_face_offset = face_offset + len(tile_faces)
        np.add(
            tile_faces,
            vertex_offset,
            out=triangles[face_offset:next_face_offset],
        )
        face_offset = next_face_offset

    epsilon = voxel_width * plane_tolerance_voxels
    match_tolerance = voxel_width * match_tolerance_voxels
    if profiler is not None:
        profiler.set_stage("tile_welding")
    if profiler is not None:
        profiler.buffers(
            boundary_vertices=sum(vertices.nbytes for vertices in boundary_vertices.values()),
        )
    parent = {}
    owners = {}
    pairs_found = 0
    interfaces = []
    dimensions = len(next(iter(bounds))) if bounds else 2
    for tile, (_, high) in bounds.items():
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
            for other_axis, low, upper in face_bounds:
                for crossing in (low, upper):
                    if not np.isfinite(crossing):
                        continue
                    on_left = _on_plane(points[left[matches[:, 0]]], other_axis, crossing, epsilon)
                    on_right = _on_plane(
                        points[right[matches[:, 1]]], other_axis, crossing, epsilon
                    )
                    matches = matches[on_left == on_right]
            for first_match, second_match in matches:
                first = int(left[first_match])
                second = int(right[second_match])
                first = _weld_root(parent, first)
                second = _weld_root(parent, second)
                first_owners = owners.get(first, {tile})
                second_owners = owners.get(second, {neighbor})
                if first == second or first_owners & second_owners:
                    continue
                representative, other = sorted((first, second))
                parent[representative] = representative
                parent[other] = representative
                owners[representative] = first_owners | second_owners
                pairs_found += 1

    if profiler is not None:
        profiler.set_stage("tile_remapping")
        profiler.buffers(
            weld_parent_entries=len(parent),
            remapped_face_array=triangles.nbytes,
        )
    _remap_faces_in_place(triangles, parent)
    triangles = _remove_degenerate_faces_in_place(points, triangles)
    triangles = _unique_faces(triangles)
    referenced = np.unique(triangles)
    points = points[referenced]
    triangles = _compact_faces(triangles, referenced)
    if profiler is not None:
        profiler.set_stage("topology_aggregation")
        profiler.buffers(stitched_vertices=points.nbytes, stitched_faces=triangles.nbytes)
    topology_started = time.perf_counter() if stage_elapsed_seconds is not None else 0.0
    boundary_edges, topology = _boundary_edges(triangles, return_topology=True)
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
    seam_boundary_edges = 0
    seam_boundary_length = 0.0
    for start in range(0, len(boundary_edges), _FACE_REMAP_BATCH_SIZE):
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
                within_face = np.zeros(len(selected), dtype=bool)
                for face_bounds in interface_bounds[axis][planes[plane_index]]:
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
