"""Clip overlapping tile meshes and weld their matching seam vertices."""

from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree
from trimesh import Trimesh
from trimesh.intersections import slice_faces_plane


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


def _boundary_edges(faces):
    edges = np.sort(
        np.concatenate((faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]])),
        axis=1,
    )
    unique, counts = np.unique(edges, return_counts=True, axis=0)
    return unique[counts == 1]


def _unique_faces(faces):
    _, first = np.unique(np.sort(faces, axis=1), return_index=True, axis=0)
    return faces[np.sort(first)]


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
    vertices = []
    faces = []
    boundary = {}
    bounds = {}
    offsets = {}
    offset = 0
    for tile, (points, triangles, lower, upper) in sorted(parts.items()):
        triangles = _unique_faces(np.asarray(triangles, dtype=np.int64))
        points = np.asarray(points, dtype=np.float64)
        vertices.append(points)
        faces.append(triangles + offset)
        boundary[tile] = _boundary_edges(triangles)
        bounds[tile] = (np.asarray(lower), np.asarray(upper))
        offsets[tile] = offset
        offset += len(points)
    points = np.concatenate(vertices) if vertices else np.empty((0, 3))
    triangles = np.concatenate(faces) if faces else np.empty((0, 3), dtype=np.int64)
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
                    on_left = _on_plane(
                        points[left[matches[:, 0]]], other_axis, crossing, epsilon
                    )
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
    first, second, third = points[triangles].transpose(1, 0, 2)
    valid = np.any(np.cross(second - first, third - first) != 0, axis=1)
    triangles = _unique_faces(triangles[valid])
    referenced, compact = np.unique(triangles.reshape(-1), return_inverse=True)
    points = points[referenced]
    triangles = compact.reshape(-1, 3)
    edges = points[_boundary_edges(triangles)]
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
        },
    )
