"""Clip overlapping tile meshes and weld their matching seam vertices."""

from __future__ import annotations

import time
from collections.abc import Callable, Iterable

import numpy as np
from scipy.spatial import cKDTree
from trimesh import Trimesh
from trimesh.graph import connected_components
from trimesh.intersections import slice_faces_plane
from trimesh.sample import sample_surface
from trimesh.triangles import closest_point

from .meshops import _UINT32_MAX, _singleton_edges_from_keys, _sorted_edge_keys

_FACE_VALIDATION_BATCH_SIZE = 250_000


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


def _sample_mesh_surface(vertices, faces, sample_count):
    mesh = Trimesh(vertices=vertices, faces=faces, process=False)
    points, face_indices = sample_surface(mesh, sample_count, seed=42)
    normals = np.asarray(mesh.face_normals)[face_indices]
    return np.vstack((points, vertices)), normals


def _nearest_surface(points, vertices, faces):
    triangles = vertices[faces]
    areas_twice = np.linalg.norm(
        np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]), axis=1
    )
    triangles = triangles[areas_twice > 0]
    if not len(triangles):
        return np.full(len(points), np.inf), np.zeros((len(points), 3))
    centroids = triangles.mean(axis=1)
    tree = cKDTree(centroids)
    candidate_count = min(8, len(triangles))
    distances = np.empty(len(points), dtype=np.float64)
    matched_normals = np.empty((len(points), 3), dtype=np.float64)
    face_normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    face_normals /= np.maximum(np.linalg.norm(face_normals, axis=1, keepdims=True), 1e-30)
    for start in range(0, len(points), 10_000):
        stop = min(start + 10_000, len(points))
        _, indices = tree.query(points[start:stop], k=candidate_count)
        indices = np.asarray(indices).reshape(stop - start, candidate_count)
        repeated_points = np.repeat(points[start:stop], candidate_count, axis=0)
        candidate_triangles = triangles[indices.reshape(-1)]
        offsets = np.linalg.norm(
            closest_point(candidate_triangles, repeated_points) - repeated_points,
            axis=1,
        ).reshape(stop - start, candidate_count)
        best = np.argmin(offsets, axis=1)
        distances[start:stop] = offsets[np.arange(stop - start), best]
        matched_normals[start:stop] = face_normals[indices[np.arange(stop - start), best]]
    return distances, matched_normals


def _constrained_surface_metrics(
    source_vertices,
    source_faces,
    candidate_vertices,
    candidate_faces,
    max_surface_error,
    max_normal_change_degrees,
):
    sample_count = min(100_000, max(10_000, len(source_faces) * 2))
    source_points, source_sample_normals = _sample_mesh_surface(
        source_vertices, source_faces, sample_count
    )
    candidate_points, candidate_sample_normals = _sample_mesh_surface(
        candidate_vertices, candidate_faces, sample_count
    )
    source_to_candidate, candidate_normals = _nearest_surface(
        source_points, candidate_vertices, candidate_faces
    )
    candidate_to_source, source_normals = _nearest_surface(
        candidate_points, source_vertices, source_faces
    )
    max_distance = float(max(source_to_candidate.max(), candidate_to_source.max()))

    sample_to_candidate_normals = candidate_normals[:sample_count]
    sample_to_source_normals = source_normals[:sample_count]
    normal_dots = np.concatenate(
        (
            np.sum(source_sample_normals * sample_to_candidate_normals, axis=1),
            np.sum(candidate_sample_normals * sample_to_source_normals, axis=1),
        )
    )
    max_normal_change = (
        float(np.degrees(np.arccos(np.clip(normal_dots, -1.0, 1.0))).max())
        if len(normal_dots)
        else 0.0
    )

    source_mesh = Trimesh(vertices=source_vertices, faces=source_faces, process=False)
    source_adjacency = source_mesh.face_adjacency
    feature_vertices = np.empty(0, dtype=np.int64)
    if len(source_adjacency):
        sharp = source_mesh.face_adjacency_angles >= np.deg2rad(45.0)
        feature_vertices = np.unique(source_mesh.face_adjacency_edges[sharp])
    feature_distance = 0.0
    if len(feature_vertices):
        feature_distance = float(
            cKDTree(candidate_vertices).query(source_vertices[feature_vertices])[0].max()
        )

    candidate_triangles = candidate_vertices[candidate_faces]
    candidate_areas_twice = np.linalg.norm(
        np.cross(
            candidate_triangles[:, 1] - candidate_triangles[:, 0],
            candidate_triangles[:, 2] - candidate_triangles[:, 0],
        ),
        axis=1,
    )
    degenerate_faces = int(np.count_nonzero(candidate_areas_twice == 0))
    shape_constraints_pass = (
        max_distance <= max_surface_error
        and max_normal_change <= max_normal_change_degrees
        and feature_distance <= max_surface_error
        and degenerate_faces == 0
    )
    source_component_count = None
    candidate_component_count = None
    if shape_constraints_pass:
        candidate_mesh = Trimesh(vertices=candidate_vertices, faces=candidate_faces, process=False)
        source_component_count = len(
            connected_components(
                source_adjacency,
                nodes=np.arange(len(source_faces)),
                min_len=1,
            )
        )
        candidate_component_count = len(
            connected_components(
                candidate_mesh.face_adjacency,
                nodes=np.arange(len(candidate_faces)),
                min_len=1,
            )
        )
    return {
        "sampled_surface_distance_max": max_distance,
        "sampled_normal_change_degrees_max": max_normal_change,
        "feature_vertex_displacement_max": feature_distance,
        "degenerate_faces": degenerate_faces,
        "topology_check_performed": shape_constraints_pass,
        "source_component_count": source_component_count,
        "candidate_component_count": candidate_component_count,
        "surface_error_within_limit": max_distance <= max_surface_error,
        "normal_change_within_limit": max_normal_change <= max_normal_change_degrees,
        "features_within_limit": feature_distance <= max_surface_error,
        "topology_within_limit": (
            candidate_component_count == source_component_count
            if candidate_component_count is not None
            else None
        ),
    }


def simplify_tile_mesh_constrained(
    vertices,
    faces,
    target_face_ratio,
    voxel_width,
    *,
    max_surface_error_voxels,
    max_normal_change_degrees=15.0,
    preserve_border=True,
):
    """Simplify a tile and reject candidates that exceed sampled shape limits."""
    vertices = np.asarray(vertices, dtype=np.float64).reshape(-1, 3)
    faces = np.asarray(faces, dtype=np.int64).reshape(-1, 3)
    target_count = max(4, int(len(faces) * target_face_ratio))
    surface_limit = max_surface_error_voxels * voxel_width
    result = {
        "target_faces": target_count,
        "achieved_faces": len(faces),
        "max_surface_error": surface_limit,
        "reason": "target-reached",
        "algorithm_version": 3,
    }
    if len(faces) < 4 or target_count >= len(faces):
        result["reason"] = "input-below-target"
        return vertices, faces, result

    import fast_simplification

    desired = target_count
    last_metrics = {}
    for _ in range(6):
        candidate_vertices, candidate_faces = fast_simplification.simplify(
            vertices,
            faces,
            target_count=desired,
            preserve_border=preserve_border,
        )
        candidate_vertices = np.asarray(candidate_vertices, dtype=np.float64).reshape(-1, 3)
        candidate_faces = np.asarray(candidate_faces, dtype=np.int64).reshape(-1, 3)
        last_metrics = _constrained_surface_metrics(
            vertices,
            faces,
            candidate_vertices,
            candidate_faces,
            surface_limit,
            max_normal_change_degrees,
        )
        if all(
            last_metrics[key]
            for key in (
                "surface_error_within_limit",
                "normal_change_within_limit",
                "features_within_limit",
                "topology_within_limit",
            )
        ):
            result.update(last_metrics)
            result["achieved_faces"] = len(candidate_faces)
            if len(candidate_faces) > target_count:
                result["reason"] = "constraints-prevented-target"
            return candidate_vertices, candidate_faces, result
        desired = max(target_count + 1, (desired + len(faces)) // 2)

    result.update(last_metrics)
    result["reason"] = "constraints-prevented-target"
    return vertices, faces, result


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
):
    """Join tiles from a loader while keeping at most one tile's arrays in memory."""
    return _join_tiles_from_loader(
        tile_keys,
        load_part,
        voxel_width,
        match_tolerance_voxels=match_tolerance_voxels,
        plane_tolerance_voxels=plane_tolerance_voxels,
        stage_elapsed_seconds=stage_elapsed_seconds,
    )


def _join_tiles_from_loader(
    tile_keys,
    load_part,
    voxel_width,
    *,
    match_tolerance_voxels: float,
    plane_tolerance_voxels: float,
    stage_elapsed_seconds: dict[str, float] | None = None,
):
    ordered_tiles = sorted(tile_keys)
    boundary = {}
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
        boundary[tile] = _boundary_edges(triangles)
        bounds[tile] = (np.asarray(lower), np.asarray(upper))
        offsets[tile] = offset
        offset += len(points)
        face_count += len(triangles)

    points = np.empty((offset, 3), dtype=np.float64)
    triangles = np.empty((face_count, 3), dtype=np.int64)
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
    parent = np.arange(len(points))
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
                ids = np.unique(boundary[key]) + offsets[key]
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
                while parent[first] != first:
                    first = parent[first]
                while parent[second] != second:
                    second = parent[second]
                first_owners = owners.get(first, {tile})
                second_owners = owners.get(second, {neighbor})
                if first == second or first_owners & second_owners:
                    continue
                representative, other = sorted((first, second))
                parent[other] = representative
                owners[representative] = first_owners | second_owners
                pairs_found += 1

    for vertex in np.flatnonzero(parent != np.arange(len(parent))):
        parent[vertex] = parent[parent[vertex]]
    triangles = parent[triangles]
    valid = _nondegenerate_face_mask(points, triangles)
    triangles = _unique_faces(triangles[valid])
    referenced, compact = np.unique(triangles.reshape(-1), return_inverse=True)
    points = points[referenced]
    triangles = compact.reshape(-1, 3)
    topology_started = time.perf_counter() if stage_elapsed_seconds is not None else 0.0
    boundary_edges, topology = _boundary_edges(triangles, return_topology=True)
    if stage_elapsed_seconds is not None:
        stage_elapsed_seconds["topology_aggregation"] = (
            stage_elapsed_seconds.get("topology_aggregation", 0.0)
            + time.perf_counter()
            - topology_started
        )
    edges = points[boundary_edges]
    on_seam = np.zeros(len(edges), dtype=bool)
    for axis, plane, face_bounds in interfaces:
        within_face = np.ones(len(edges), dtype=bool)
        for other_axis, low, high in face_bounds:
            within_face &= (
                (edges[..., other_axis] >= low - epsilon)
                & (edges[..., other_axis] <= high + epsilon)
            ).all(axis=1)
        on_seam |= _on_plane(edges, axis, plane, epsilon).all(axis=1) & within_face
    return (
        points,
        triangles,
        {
            "welded_pairs": pairs_found,
            "seam_boundary_edges": int(on_seam.sum()),
            "seam_boundary_length": float(
                np.linalg.norm(edges[on_seam, 1] - edges[on_seam, 0], axis=1).sum()
            ),
            "mesh_topology": {"stitched": topology},
        },
    )
