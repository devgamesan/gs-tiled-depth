"""Standalone mesh cleanup, hole filling, smoothing and simplification."""

from __future__ import annotations

import numpy as np
import trimesh
from scipy.sparse import coo_matrix


def clean_mesh(mesh: trimesh.Trimesh, settings: dict) -> trimesh.Trimesh:
    result = mesh.copy()
    if len(result.faces):
        ordered = np.sort(result.faces, axis=1)
        _, unique_indices = np.unique(ordered, axis=0, return_index=True)
        result.update_faces(np.isin(np.arange(len(result.faces)), unique_indices))
        result.update_faces(result.nondegenerate_faces())
        result.remove_unreferenced_vertices()
        minimum_area = float(settings["min_triangle_area"])
        if minimum_area > 0:
            result.update_faces(result.area_faces >= minimum_area)
            result.remove_unreferenced_vertices()
        minimum_component_area = float(settings["min_component_area"])
        if minimum_component_area > 0 and len(result.faces):
            components = result.split(only_watertight=False)
            kept = [
                component
                for component in components
                if float(component.area) >= minimum_component_area
            ]
            result = trimesh.util.concatenate(kept) if kept else trimesh.Trimesh()
    return result


def _boundary_loops(faces: np.ndarray) -> list[list[int]]:
    directed = np.concatenate((faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]))
    undirected = np.sort(directed, axis=1)
    _, inverse, counts = np.unique(undirected, axis=0, return_inverse=True, return_counts=True)
    boundary_edges = directed[counts[inverse] == 1]
    outgoing: dict[int, int] = {}
    incoming: dict[int, int] = {}
    invalid_vertices: set[int] = set()
    for start, end in boundary_edges:
        start, end = int(start), int(end)
        if start in outgoing or end in incoming:
            invalid_vertices.update((start, end))
        outgoing[start] = end
        incoming[end] = start
    invalid_vertices.update(set(outgoing) ^ set(incoming))
    loops = []
    visited: set[int] = set()
    for first in outgoing:
        if first in visited or first in invalid_vertices:
            continue
        loop = []
        current = first
        while current not in visited and current not in invalid_vertices:
            visited.add(current)
            loop.append(current)
            current = outgoing.get(current, -1)
            if current == first:
                if len(loop) >= 3:
                    loops.append(loop)
                break
            if current < 0 or len(loop) > len(boundary_edges):
                break
    return loops


def _project_loop(points: np.ndarray) -> np.ndarray:
    centered = points - points.mean(axis=0)
    _, _, axes = np.linalg.svd(centered, full_matrices=False)
    return centered @ axes[:2].T


def _triangulate_simple_loop(points_2d: np.ndarray) -> list[tuple[int, int, int]] | None:
    area = 0.5 * np.sum(
        points_2d[:, 0] * np.roll(points_2d[:, 1], -1)
        - points_2d[:, 1] * np.roll(points_2d[:, 0], -1)
    )
    if abs(area) < 1e-12:
        return None
    vertices = list(range(len(points_2d)))
    orientation = 1 if area > 0 else -1
    triangles = []

    def cross(a, b, c):
        return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])

    while len(vertices) > 3:
        clipped = False
        for position, current in enumerate(vertices):
            previous = vertices[position - 1]
            following = vertices[(position + 1) % len(vertices)]
            a, b, c = points_2d[[previous, current, following]]
            if cross(a, b, c) * orientation <= 1e-12:
                continue
            inside = False
            for candidate in vertices:
                if candidate in {previous, current, following}:
                    continue
                p = points_2d[candidate]
                crosses = (
                    cross(a, b, p) * orientation >= -1e-10,
                    cross(b, c, p) * orientation >= -1e-10,
                    cross(c, a, p) * orientation >= -1e-10,
                )
                if all(crosses):
                    inside = True
                    break
            if inside:
                continue
            triangles.append((previous, current, following))
            del vertices[position]
            clipped = True
            break
        if not clipped:
            return None
    triangles.append(tuple(vertices))
    return triangles


def fill_holes(mesh: trimesh.Trimesh, settings: dict, log=lambda message: None) -> trimesh.Trimesh:
    result = mesh.copy()
    faces_to_add = []
    maximum_edges = int(settings["max_boundary_edges"])
    maximum_diameter = float(settings["max_diameter"])
    for loop in _boundary_loops(result.faces):
        if len(loop) > maximum_edges:
            log(f"穴埋めをスキップ: 境界辺数 {len(loop)} が上限 {maximum_edges} を超過")
            continue
        fill_loop = loop[::-1]
        points = np.asarray(result.vertices)[fill_loop]
        diameter = float(np.linalg.norm(points.max(axis=0) - points.min(axis=0)))
        if diameter > maximum_diameter:
            log(f"穴埋めをスキップ: 直径 {diameter:.6g} が上限 {maximum_diameter:.6g} を超過")
            continue
        triangles = _triangulate_simple_loop(_project_loop(points))
        if triangles is None:
            log("穴埋めをスキップ: 境界が自己交差または退化している")
            continue
        faces_to_add.extend(tuple(fill_loop[index] for index in face) for face in triangles)
    if faces_to_add:
        result.faces = np.vstack((result.faces, np.asarray(faces_to_add, dtype=np.int64)))
    return result


def smooth_mesh(mesh: trimesh.Trimesh, settings: dict) -> trimesh.Trimesh:
    result = mesh.copy()
    vertex_count = len(result.vertices)
    if vertex_count == 0:
        return result
    edges = np.concatenate(
        (result.faces[:, [0, 1]], result.faces[:, [1, 2]], result.faces[:, [2, 0]])
    )
    directed = np.concatenate((edges, edges[:, ::-1]))
    adjacency = coo_matrix(
        (np.ones(len(directed)), (directed[:, 0], directed[:, 1])),
        shape=(vertex_count, vertex_count),
    ).tocsr()
    adjacency.data[:] = 1.0
    degrees = np.asarray(adjacency.sum(axis=1)).ravel()
    boundary_vertices = (
        np.unique(np.concatenate(_boundary_edges(result.faces)))
        if settings["preserve_boundary"] and len(result.faces)
        else np.empty(0, dtype=np.int64)
    )
    fixed = np.zeros(vertex_count, dtype=bool)
    fixed[boundary_vertices] = True
    vertices = np.asarray(result.vertices).copy()
    lam = float(settings["lambda"])
    mu = float(settings["mu"])
    for _ in range(int(settings["iterations"])):
        for coefficient in (lam, mu):
            average = adjacency @ vertices / np.maximum(degrees[:, None], 1.0)
            updated = vertices + coefficient * (average - vertices)
            vertices[~fixed] = updated[~fixed]
    result.vertices = vertices
    return result


def _boundary_edges(faces: np.ndarray) -> list[np.ndarray]:
    edges = np.concatenate((faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]))
    edges.sort(axis=1)
    unique, counts = np.unique(edges, axis=0, return_counts=True)
    return [unique[counts == 1]]


def simplify_mesh(mesh: trimesh.Trimesh, settings: dict) -> trimesh.Trimesh:
    if len(mesh.faces) < 4:
        return mesh.copy()
    target = settings.get("target_face_count")
    target_count = (
        int(target)
        if target is not None
        else max(4, int(len(mesh.faces) * float(settings["target_face_ratio"])))
    )
    target_count = max(4, min(target_count, len(mesh.faces) - 1))
    import fast_simplification

    vertices, faces = fast_simplification.simplify(
        np.asarray(mesh.vertices, dtype=np.float64),
        np.asarray(mesh.faces, dtype=np.int32),
        target_count=target_count,
    )
    result = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
    return result


def apply_pipeline(mesh: trimesh.Trimesh, config: dict, *, log=print) -> trimesh.Trimesh:
    settings = config["pipelines"]["mesh_postprocess"]
    result = mesh
    stages = (
        ("cleaning", clean_mesh),
        ("hole_filling", fill_holes),
        ("smoothing", smooth_mesh),
        ("simplification", simplify_mesh),
    )
    for name, operation in stages:
        stage = settings[name]
        if stage["enabled"]:
            log(f"[{name}] 開始")
            result = (
                operation(result, stage, log=log)
                if name == "hole_filling"
                else operation(result, stage)
            )
            log(f"[{name}] 完了 vertices={len(result.vertices)} faces={len(result.faces)}")
    return result
