"""Mesh hole filling and patch validation."""

from __future__ import annotations

import numpy as np
import trimesh
from scipy.spatial import cKDTree

from .console import Progress
from .mesh_geometry import _face_geometry_arrays
from .mesh_simplification import _trim_free_heap_pages
from .mesh_topology import (
    _FACE_BATCH_SIZE,
    _UINT32_MAX,
    _boundary_loops,
    _edge_records,
    _sorted_edge_keys,
)
from .surface_gaps import _clearance_with_rim

HOLE_EVIDENCE_TOLERANCE_VOXELS = 2.0
HOLE_OVERLAP_NORMAL_DOT_THRESHOLD = -0.5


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

    def same_side(a, b, c, d):
        x, y = cross(a, b, c), cross(a, b, d)
        return min(x, y) > 1e-12 or max(x, y) < -1e-12

    # Ear clipping assumes nonadjacent edges never cross, touch or overlap.
    points = points_2d.tolist()
    for i in range(len(points) - 2):
        a, b = points[i - 1], points[i]
        for j in range(i + 2, len(points) - (i == 0)):
            c, d = points[j - 1], points[j]
            if same_side(a, b, c, d) or same_side(c, d, a, b):
                continue
            if all(
                max(min(a[k], b[k]), min(c[k], d[k])) <= min(max(a[k], b[k]), max(c[k], d[k]))
                for k in (0, 1)
            ):
                return None

    while len(vertices) > 3:
        clipped = False
        for position, current in enumerate(vertices):
            previous = vertices[position - 1]
            following = vertices[(position + 1) % len(vertices)]
            a, b, c = points[previous], points[current], points[following]
            if cross(a, b, c) * orientation <= 1e-12:
                continue
            inside = False
            for candidate in vertices:
                if candidate in {previous, current, following}:
                    continue
                p = points[candidate]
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
    if cross(*(points[index] for index in vertices)) * orientation <= 1e-12:
        return None
    # The clipping loop above exits with exactly three vertices.
    triangles.append((vertices[0], vertices[1], vertices[2]))
    return triangles


def _hole_edge_count_table(faces: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return sorted unique packed edge keys and their distinct incident face counts.

    Matches the per-edge counting inside edge_topology_counts, including its
    deduplication of repeated (edge, face) pairs from degenerate faces.
    """
    # With three distinct vertices each edge occurs only once per face.
    if len(faces) and not np.any(
        (faces[:, 0] == faces[:, 1]) | (faces[:, 1] == faces[:, 2]) | (faces[:, 2] == faces[:, 0])
    ):
        keys = _sorted_edge_keys(faces)
        starts = np.flatnonzero(np.r_[True, keys[1:] != keys[:-1]])
        return keys[starts], np.diff(starts, append=len(keys))

    records = _edge_records(faces, len(faces))
    keys = records["key"]
    face_ids = records["edge_id"] // 3
    edge_starts = np.flatnonzero(np.r_[True, keys[1:] != keys[:-1]])
    face_starts = np.r_[True, (keys[1:] != keys[:-1]) | (face_ids[1:] != face_ids[:-1])]
    edge_keys = keys[edge_starts]
    return edge_keys, np.add.reduceat(face_starts, edge_starts)


def _hole_edge_count_table_large(faces: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Edge counts for vertex ids beyond the packed-key range, as in edge_topology_counts."""
    edges = np.concatenate((faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]])).astype(np.int64)
    edges.sort(axis=1)
    kept = edges[:, 0] != edges[:, 1]
    edges = edges[kept]
    face_ids = np.tile(np.arange(len(faces), dtype=np.int64), 3)[kept]
    unique_edges, inverse = np.unique(edges, axis=0, return_inverse=True)
    pairs = np.unique(np.column_stack((inverse, face_ids)), axis=0)
    return unique_edges, np.bincount(pairs[:, 0], minlength=len(unique_edges))


def _hole_face_key_table(faces: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (lows, highs) sorted by (low, high) for undirected face-triple lookup.

    A face (a, b, c) with a <= b <= c and vertex ids below 2**32 maps to
    low = (a << 32) | b and high = c.
    """
    sorted_faces = np.sort(np.asarray(faces, dtype=np.uint64), axis=1)
    lows = (sorted_faces[:, 0] << 32) | sorted_faces[:, 1]
    highs = sorted_faces[:, 2]
    order = np.lexsort((highs, lows))
    return lows[order], highs[order]


def _hole_duplicate_in_table(rows: np.ndarray, triangle: np.ndarray) -> bool:
    """Check whether a sorted vertex triple exists among sorted face rows."""
    return bool(np.any(np.all(rows == triangle, axis=1)))


def _hole_edge_over_limit_large(
    unique_edges: np.ndarray,
    edge_counts: np.ndarray,
    extra_edge_counts: dict,
    key: tuple[int, int],
    multiplicity: int,
) -> bool:
    """Non-manifold check for a single edge beyond the packed-key range."""
    edge = np.asarray(key, dtype=unique_edges.dtype)
    existing = int(edge_counts[np.flatnonzero(np.all(unique_edges == edge, axis=1))].sum())
    return existing + extra_edge_counts.get(key, 0) + multiplicity > 2


def _boundary_normal_alignment(
    vertices: np.ndarray,
    mesh_faces: np.ndarray,
    boundary_faces: np.ndarray,
    loop: list[int],
    triangles: list[tuple[int, int, int]],
    patch_faces: np.ndarray,
) -> tuple[float, float]:
    """Compare the patch and mesh face normals at the boundary edges."""
    loop_len = len(loop)
    patch_edge_face = np.empty(loop_len, dtype=np.int64)
    for face_index, (a, b, c) in enumerate(triangles):
        for start, end in ((a, b), (b, c), (c, a)):
            if (end - start) % loop_len == 1:
                # fill_loop[start] == loop[loop_len - 1 - start], so edge (start -> start+1)
                # is the reverse of loop edge (i -> (i+1) % loop_len) for i = (loop_len - 2 - start) % loop_len.
                patch_edge_face[(loop_len - 2 - start) % loop_len] = face_index
    _, rim_normals = _face_geometry_arrays(vertices, mesh_faces[boundary_faces[loop]])
    _, patch_normals = _face_geometry_arrays(vertices, patch_faces)
    edge_dots = np.sum(rim_normals * patch_normals[patch_edge_face], axis=1)
    loop_array = np.asarray(loop, dtype=np.int64)
    edge_lengths = np.linalg.norm(vertices[np.roll(loop_array, -1)] - vertices[loop_array], axis=1)
    total_length = float(edge_lengths.sum())
    if total_length <= 0.0:
        return 0.0, -1.0
    weighted_dot = float(np.dot(edge_dots, edge_lengths) / total_length)
    return weighted_dot, float(edge_dots.min())


def _hole_reject(summary: dict, reason: str) -> None:
    rejected = summary["rejected"]
    rejected[reason] = rejected.get(reason, 0) + 1


def _shift_hole_fill_locations(metrics: dict, source_origin: np.ndarray | None) -> dict:
    """Move recorded fill locations from the centered frame into the source frame."""
    if source_origin is None or not metrics.get("fills"):
        return metrics
    shifted = dict(metrics)
    fills = []
    for record in metrics["fills"]:
        record = dict(record)
        record["center"] = [
            float(value + origin)
            for value, origin in zip(record["center"], source_origin, strict=True)
        ]
        record["bounds"] = [
            [float(value + origin) for value, origin in zip(corner, source_origin, strict=True)]
            for corner in record["bounds"]
        ]
        fills.append(record)
    shifted["fills"] = fills
    return shifted


def fill_holes(
    mesh: trimesh.Trimesh,
    settings: dict,
    log=lambda message: None,
    evidence: dict | None = None,
    metrics: dict | None = None,
) -> trimesh.Trimesh:
    """Fill small boundary loops whose patches keep the mesh manifold.

    Each boundary loop is accepted or rejected atomically. A patch is rejected
    when it would create a non-manifold edge, duplicate an existing face, or,
    when evidence positions are provided, when any fill-triangle centroid has
    no Gaussian within tolerance and strictly closer than the rim. Small loops
    can instead qualify through consistent patch and boundary face normals when
    geometric filling is enabled. Metrics record the result of each loop.
    """
    result = mesh
    faces_to_add = []
    vertices = np.asarray(mesh.vertices)
    maximum_edges = int(settings["max_boundary_edges"])
    maximum_diameter = float(settings["max_diameter"])
    geometry_diameter = float(settings.get("geometric_fill_max_diameter", 0.0))
    boundary_faces = np.zeros(len(vertices), dtype=np.int64)
    log(f"[hole_filling] finding boundaries in {len(mesh.faces):,} faces")
    loops = _boundary_loops(mesh.faces, boundary_faces)
    summary: dict = {
        "boundary_loops": len(loops),
        "accepted": {"loops": 0, "triangles": 0, "area": 0.0},
        "rejected": {},
        "fills": [],
    }
    if geometry_diameter > 0:
        summary["accepted_by_geometry"] = {"loops": 0, "triangles": 0, "area": 0.0}
    log(f"[hole_filling] found {len(loops):,} boundary loops")
    if not loops:
        if metrics is not None:
            metrics.update(summary)
        return result

    candidate_loops: list[tuple[list[int], dict]] = []
    candidate_vertices = np.zeros(len(vertices), dtype=bool)
    progress = Progress("[hole_filling] screening boundary loops", emit=log)
    for index, loop in enumerate(loops):
        progress.update(index, len(loops))
        loop_points = vertices[loop]
        lower, upper = loop_points.min(axis=0), loop_points.max(axis=0)
        diameter = float(np.linalg.norm(upper - lower))
        record: dict = {
            "accepted": False,
            "reason": None,
            "edges": len(loop),
            "triangles": None,
            "area": None,
            "center": [float(value) for value in loop_points.mean(axis=0)],
            "bounds": [
                [float(value) for value in lower],
                [float(value) for value in upper],
            ],
            "diameter": diameter,
            "centroid_distance_max": None,
            "evidence_tolerance": None,
            "unsupported_centroids": None,
            "evidence_distance_min": None,
            "evidence_distance_median": None,
        }
        summary["fills"].append(record)
        if len(loop) > maximum_edges:
            record["reason"] = "max_boundary_edges"
            _hole_reject(summary, record["reason"])
            continue
        if diameter > maximum_diameter:
            record["reason"] = "max_diameter"
            _hole_reject(summary, record["reason"])
            continue
        candidate_loops.append((loop, record))
        candidate_vertices[loop] = True

    if not candidate_loops:
        _log_hole_fill_summary(summary, log)
        if metrics is not None:
            metrics.update(summary)
        return result

    # Only faces with >= 2 vertices in candidate loops can share an edge or
    # duplicate a triangle produced by ear-clipping those loops.
    incident_chunks: list[np.ndarray] = []
    mesh_faces = np.asarray(mesh.faces)
    log(f"[hole_filling] finding incident faces for {len(candidate_loops):,} candidate loops")
    progress = Progress("[hole_filling] scanning incident faces", emit=log)
    for start in range(0, len(mesh_faces), _FACE_BATCH_SIZE):
        progress.update(start, len(mesh_faces))
        batch = mesh_faces[start : start + _FACE_BATCH_SIZE]
        hit = candidate_vertices[batch].sum(axis=1) >= 2
        if np.any(hit):
            incident_chunks.append(batch[hit])
    del candidate_vertices
    incident_faces = (
        np.concatenate(incident_chunks, axis=0)
        if incident_chunks
        else np.empty((0, 3), dtype=mesh_faces.dtype)
    )
    del incident_chunks

    fits_packing = len(mesh.vertices) <= _UINT32_MAX
    if fits_packing:
        edge_keys, edge_counts = _hole_edge_count_table(incident_faces)
        face_lows, face_highs = _hole_face_key_table(incident_faces)
    else:
        edge_keys, edge_counts = _hole_edge_count_table_large(incident_faces)
        face_rows = np.unique(np.sort(np.asarray(incident_faces, dtype=np.int64), axis=1), axis=0)
        face_lows = None
    del incident_faces
    extra_edge_counts: dict[int, int] = {}
    accepted_face_triples: set[tuple[int, int, int]] = set()
    has_evidence = evidence is not None
    evidence_tree = None
    evidence_tolerance = float(evidence["tolerance"]) if has_evidence else 0.0
    log(f"[hole_filling] checking {len(candidate_loops):,} candidate loops")
    progress = Progress("[hole_filling] checking candidate loops", emit=log)
    for index, (loop, record) in enumerate(candidate_loops):
        progress.update(index, len(candidate_loops))
        loop_points = vertices[loop]
        diameter = record["diameter"]
        fill_loop = loop[::-1]
        points = vertices[fill_loop]
        triangles = _triangulate_simple_loop(_project_loop(points))
        if triangles is None:
            record["reason"] = "self_intersecting"
            _hole_reject(summary, record["reason"])
            continue
        patch_faces = np.asarray(
            [tuple(fill_loop[index] for index in face) for face in triangles], dtype=np.int64
        )
        if any(len(set(face)) != 3 for face in patch_faces):
            record["reason"] = "degenerate_triangulation"
            _hole_reject(summary, record["reason"])
            continue
        patch_points = vertices[patch_faces]
        record["triangles"] = int(len(patch_faces))
        record["area"] = float(
            np.linalg.norm(
                np.cross(
                    patch_points[:, 1] - patch_points[:, 0],
                    patch_points[:, 2] - patch_points[:, 0],
                ),
                axis=1,
            ).sum()
            / 2.0
        )
        edges = np.concatenate(
            (patch_faces[:, [0, 1]], patch_faces[:, [1, 2]], patch_faces[:, [2, 0]])
        )
        edges.sort(axis=1)
        if fits_packing:
            patch_keys = (edges[:, 0].astype(np.uint64) << 32) | edges[:, 1].astype(np.uint64)
            patch_keys, patch_multiplicity = np.unique(patch_keys, return_counts=True)
            positions = np.searchsorted(edge_keys, patch_keys)
            positions = np.minimum(positions, len(edge_keys) - 1)
            hits = edge_keys[positions] == patch_keys
            existing = np.where(hits, edge_counts[positions], 0)
            extra = np.fromiter(
                (extra_edge_counts.get(int(key), 0) for key in patch_keys),
                dtype=np.int64,
                count=len(patch_keys),
            )
            unsafe = existing + extra + patch_multiplicity > 2
        else:
            multiplicities: dict[tuple[int, int], int] = {}
            for edge in edges:
                key = (int(edge[0]), int(edge[1]))
                multiplicities[key] = multiplicities.get(key, 0) + 1
            patch_keys = list(multiplicities)
            patch_multiplicity = list(multiplicities.values())
            unsafe = np.array(
                [
                    _hole_edge_over_limit_large(
                        edge_keys, edge_counts, extra_edge_counts, key, multiplicity
                    )
                    for key, multiplicity in zip(patch_keys, patch_multiplicity, strict=True)
                ],
                dtype=bool,
            )
        if np.any(unsafe):
            record["reason"] = "non_manifold_edges"
            _hole_reject(summary, record["reason"])
            continue
        if fits_packing:
            sorted_patches = np.sort(patch_faces.astype(np.uint64), axis=1)
            patch_lows = (sorted_patches[:, 0] << 32) | sorted_patches[:, 1]
            patch_highs = sorted_patches[:, 2]
        else:
            patch_lows = None
            patch_highs = None
        duplicate = False
        for position, patch_face in enumerate(patch_faces):
            triple = tuple(sorted(int(value) for value in patch_face))
            if triple in accepted_face_triples:
                duplicate = True
                break
            if patch_lows is not None:
                # Keep uint64 to avoid casting the entire lookup table to float64.
                # ty cannot infer the uint64 element type through the None-guard.
                low = patch_lows[position]
                start = int(np.searchsorted(face_lows, low, side="left"))  # ty: ignore[no-matching-overload]
                stop = int(np.searchsorted(face_lows, low, side="right"))  # ty: ignore[no-matching-overload]
                if stop > start and np.any(face_highs[start:stop] == int(patch_highs[position])):  # ty: ignore[not-subscriptable]
                    duplicate = True
                    break
            elif _hole_duplicate_in_table(face_rows, np.sort(patch_face)):
                duplicate = True
                break
        if duplicate:
            record["reason"] = "duplicate_faces"
            _hole_reject(summary, record["reason"])
            continue
        # An open sheet rim would be capped with faces folded back over the existing surface.
        mean_alignment, min_alignment = _boundary_normal_alignment(
            vertices, mesh.faces, boundary_faces, loop, triangles, patch_faces
        )
        if mean_alignment < HOLE_OVERLAP_NORMAL_DOT_THRESHOLD:
            record["reason"] = "overlapping_surface"
            _hole_reject(summary, record["reason"])
            continue
        if has_evidence:
            assert evidence is not None
            if evidence_tree is None:
                log("[hole_filling] indexing Gaussian surface evidence")
                evidence_tree = cKDTree(np.asarray(evidence["positions"], dtype=np.float32))
            centroids = patch_points.mean(axis=1)
            distances, _ = evidence_tree.query(np.vstack((centroids, loop_points)))
            distances, rim_distances = np.split(distances, [len(centroids)])
            if evidence_tree.n:
                record["evidence_distance_min"] = float(rim_distances.min())
                record["evidence_distance_median"] = float(np.median(rim_distances))
                record["centroid_distance_max"] = float(distances.max())
            # A point on the rim alone cannot establish support inside the hole.
            clearance, nearest_rim, unit_dirs = _clearance_with_rim(centroids, points)
            # Gaussian coordinates are stored in float32. Bound roundoff along centroid-to-rim.
            margin = np.sum(
                np.abs(unit_dirs) * (np.finfo(np.float32).eps * np.abs(nearest_rim)), axis=1
            )
            unsupported = (distances > evidence_tolerance) | (distances + margin >= clearance)
            record["evidence_tolerance"] = evidence_tolerance
            record["unsupported_centroids"] = int(unsupported.sum())
            if np.any(unsupported):
                if (
                    0 < diameter <= geometry_diameter
                    and mean_alignment >= 0.8
                    and min_alignment >= 0.0
                ):
                    record["method"] = "geometry"
                else:
                    record["reason"] = "no_surface_evidence"
                    _hole_reject(summary, record["reason"])
                    continue
        for key, multiplicity in zip(patch_keys, patch_multiplicity, strict=True):
            # numpy integers round-trip through int() at runtime; ty's stubs reject them.
            packed_key = int(key) if fits_packing else key  # ty: ignore[invalid-argument-type]
            count = extra_edge_counts.get(packed_key, 0) + int(multiplicity)
            extra_edge_counts[packed_key] = count  # ty: ignore[invalid-assignment]
        for face in np.sort(patch_faces, axis=1):
            # patch_faces rows are always 3-wide; ty cannot narrow the row tuples.
            accepted_face_triples.add(tuple(int(value) for value in face))  # ty: ignore[invalid-argument-type]
        faces_to_add.extend(tuple(fill_loop[index] for index in face) for face in triangles)
        record["accepted"] = True
        summary["accepted"]["loops"] += 1
        summary["accepted"]["triangles"] += int(len(patch_faces))
        summary["accepted"]["area"] += float(record["area"])
        if record.get("method") == "geometry":
            accepted = summary["accepted_by_geometry"]
            accepted["loops"] += 1
            accepted["triangles"] += int(len(patch_faces))
            accepted["area"] += float(record["area"])
    if faces_to_add:
        new_faces = np.vstack((mesh.faces, np.asarray(faces_to_add, dtype=np.int64)))
        result = trimesh.Trimesh(vertices=mesh.vertices, faces=new_faces, process=False)
    del edge_keys, edge_counts, face_lows, evidence_tree
    _trim_free_heap_pages()
    _log_hole_fill_summary(summary, log)
    if metrics is not None:
        metrics.update(summary)
    return result


def _log_hole_fill_summary(summary, log):
    accepted = summary["accepted"]
    rejected = ", ".join(
        f"{reason.replace('_', ' ')}={count:,}"
        for reason, count in sorted(summary["rejected"].items())
    )
    log(
        f"[hole_filling] accepted {accepted['loops']:,}/{summary['boundary_loops']:,} loops "
        f"({accepted['triangles']:,} triangles, area {accepted['area']:.6g})"
        + (f", rejected by reason {rejected}" if rejected else "")
    )
