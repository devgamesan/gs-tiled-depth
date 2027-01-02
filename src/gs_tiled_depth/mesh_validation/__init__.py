"""General mesh topology validation, chunked defect detection, and USD readback checks."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import trimesh
from scipy.spatial import cKDTree

from ..mesh_cleaning import _packed_edge_component_labels
from ..mesh_geometry import _face_centers_and_geometry
from ..mesh_topology import (
    _FACE_BATCH_SIZE,
    _UINT32_MAX,
    _boundary_loops,
    _face_adjacency_pairs,
    _unique_face_keep_mask,
    edge_topology_counts,
)
from .intersections import (
    _DEGENERATE_AREA_EPS,
    _cross3,
    _detect_self_intersections_chunked,
    _detect_self_intersections_summary,
    _load_triangle,
    _lower_bound,
    _pack_cell_entries,
    _point_in_triangle_2d,
    _scan_large_vs_large_pairs,
    _scan_large_vs_normal_pairs,
    _scan_sorted_cell_pairs,
    _segment_intersects_triangle,
    _segments_intersect_2d,
    _triangles_intersect,
    _upper_bound,
)
from .manifold import (
    _OPPOSITE_NORMAL_DOT,
    _build_vertex_face_csr,
    _default_validation_workers,
    _detect_duplicate_vertices,
    _edge_incidence_analysis,
    _flag_non_manifold_vertices,
    _non_manifold_vertex_fans,
    _pack_locations,
    _vertex_normals_safe,
)
from .t_junctions import (
    _T_JUNCTION_PARAM_EPS,
    _detect_t_junctions_chunked,
)

_TRACKED_DEFECT_KEYS = (
    "non_manifold_edges",
    "non_manifold_vertices",
    "self_intersections",
    "t_junctions",
    "degenerate_faces",
    "duplicate_faces",
    "winding_inconsistencies",
)


def default_topology_validation_settings() -> dict[str, Any]:
    """Return default settings for mesh topology validation and optional repair."""
    return {
        "enabled": False,
        "mode": "validate",
        "check_self_intersections": True,
        "check_t_junctions": True,
        "repair_non_manifold": True,
        "repair_t_junctions": True,
        "repair_self_intersections": True,
        "repair_winding": True,
        "merge_coincident_vertices": True,
        "vertex_merge_tolerance_voxels": 0.05,
        "t_junction_tolerance_voxels": 0.1,
        "max_t_junction_face_growth_ratio": 0.05,
        "small_loop_max_edges": 32,
        "small_loop_max_diameter": 0.1,
        "small_component_max_area": 0.5,
        "chunk_face_budget": 250_000,
        "max_reported_locations": 256,
        "validate_usd_readback": False,
    }


def _resolve_settings(settings: dict[str, Any] | None) -> dict[str, Any]:
    resolved = default_topology_validation_settings()
    if settings:
        resolved.update(settings)
    return resolved


def validate_mesh_topology(
    mesh: trimesh.Trimesh,
    *,
    voxel_size: float = 0.03,
    settings: dict[str, Any] | None = None,
    source_origin: np.ndarray | None = None,
    return_details: bool = False,
) -> dict[str, Any]:
    """Validate mesh topology and return defect counts, locations, and candidate classifications."""
    cfg = _resolve_settings(settings)
    max_locs = int(cfg["max_reported_locations"])
    chunk_budget = int(cfg["chunk_face_budget"])
    origin = np.asarray(source_origin, dtype=np.float64) if source_origin is not None else None

    vertices = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    vcount = len(vertices)
    fcount = len(faces)

    if fcount == 0:
        unused_count = vcount
        counts = {
            "vertices": vcount,
            "faces": 0,
            "degenerate_faces": 0,
            "duplicate_faces": 0,
            "unused_vertices": unused_count,
            "duplicate_vertices": 0,
            "coincident_thin_sheet_pairs": 0,
            "non_manifold_edges": 0,
            "non_manifold_vertices": 0,
            "winding_inconsistencies": 0,
            "boundary_edges": 0,
            "boundary_loops": 0,
            "small_boundary_loop_candidates": 0,
            "connected_components": 0,
            "small_component_candidates": 0,
            "self_intersections": 0,
            "t_junctions": 0,
        }
        empty_loc = _pack_locations([], max_locs, origin)
        report: dict[str, Any] = {
            "is_valid_open_manifold": True,
            "counts": counts,
            "locations": {
                name: dict(empty_loc)
                for name in (
                    "degenerate_faces",
                    "duplicate_faces",
                    "unused_vertices",
                    "duplicate_vertices",
                    "non_manifold_edges",
                    "non_manifold_vertices",
                    "winding_inconsistencies",
                    "self_intersections",
                    "t_junctions",
                )
            },
            "candidates": {"small_boundary_loops": [], "small_components": []},
        }
        if return_details:
            report["_details"] = {
                "degenerate_face_ids": np.empty(0, dtype=np.int64),
                "duplicate_face_ids": np.empty(0, dtype=np.int64),
                "unused_vertex_ids": np.arange(vcount, dtype=np.int64),
                "duplicate_vertex_pairs": [],
                "non_manifold_edges": [],
                "non_manifold_vertex_ids": [],
                "non_manifold_vertex_fans": {},
                "winding_inconsistencies": [],
                "self_intersection_pairs": [],
                "t_junctions": [],
                "boundary_loops": [],
            }
        return report

    # 1. Degenerate faces & face geometry.
    repeated = (
        (faces[:, 0] == faces[:, 1]) | (faces[:, 1] == faces[:, 2]) | (faces[:, 2] == faces[:, 0])
    )
    finite_verts = np.isfinite(vertices).all(axis=1).astype(bool, copy=False)
    finite_face = (
        np.take(finite_verts, faces[:, 0])
        & np.take(finite_verts, faces[:, 1])
        & np.take(finite_verts, faces[:, 2])
    )
    centers, areas, normals = _face_centers_and_geometry(vertices, faces)
    degenerate_mask = (
        repeated | ~finite_face | ~np.isfinite(areas) | (areas <= _DEGENERATE_AREA_EPS)
    )
    degenerate_ids = np.flatnonzero(degenerate_mask)
    valid_face_mask = ~degenerate_mask

    # 2. Duplicate faces.
    unique_keep = _unique_face_keep_mask(faces, vcount)
    duplicate_mask = ~unique_keep & valid_face_mask
    duplicate_ids = np.flatnonzero(duplicate_mask)

    # 3. Unused vertices.
    referenced = np.zeros(vcount, dtype=bool)
    for start in range(0, fcount, _FACE_BATCH_SIZE):
        stop = min(start + _FACE_BATCH_SIZE, fcount)
        referenced[faces[start:stop]] = True
    unused_ids = np.flatnonzero(~referenced)

    # 4. Coincident duplicate vertices vs opposite-facing thin sheets.
    vertex_normals, has_normal = _vertex_normals_safe(
        vertices, faces, normals, areas, valid_face_mask
    )
    merge_tol = float(cfg["vertex_merge_tolerance_voxels"]) * float(voxel_size)
    dup_vertex_pairs, thin_sheet_pairs = _detect_duplicate_vertices(
        vertices, vertex_normals, has_normal, referenced, merge_tol
    )

    # 5 & 7. Non-manifold edges and winding inconsistencies.
    nm_edges, winding_bad = _edge_incidence_analysis(faces, valid_face_mask, vcount)

    # 6. Non-manifold vertex fans.
    nm_vertex_ids, nm_vertex_fans = _non_manifold_vertex_fans(
        faces, valid_face_mask, nm_edges, vcount
    )

    # 8. Boundary edges & small boundary loop candidates.
    clean_valid_faces = faces[valid_face_mask]
    topo_counts = (
        edge_topology_counts(clean_valid_faces, vcount)
        if len(clean_valid_faces)
        else {
            "boundary_edges": 0,
            "non_manifold_edges": 0,
        }
    )
    loops = _boundary_loops(clean_valid_faces) if len(clean_valid_faces) else []
    small_loop_max_edges = int(cfg["small_loop_max_edges"])
    small_loop_max_diam = float(cfg["small_loop_max_diameter"])
    small_loops: list[dict[str, Any]] = []
    small_loop_total = 0
    for loop in loops:
        pts = vertices[np.asarray(loop, dtype=np.int64)]
        if not np.isfinite(pts).all():
            continue
        bmin = pts.min(axis=0)
        bmax = pts.max(axis=0)
        diameter = float(np.linalg.norm(bmax - bmin))
        if len(loop) <= small_loop_max_edges and diameter <= small_loop_max_diam:
            small_loop_total += 1
            if len(small_loops) < max_locs:
                centroid = pts.mean(axis=0)
                if origin is not None:
                    centroid = centroid + origin
                small_loops.append(
                    {
                        "edge_count": int(len(loop)),
                        "diameter": diameter,
                        "centroid": [float(c) for c in centroid],
                        "classification": "small_loop_candidate",
                    }
                )

    # 9. Connected components & small component candidates.
    comp_count = 0
    small_components: list[dict[str, Any]] = []
    small_comp_total = 0
    small_comp_max_area = float(cfg["small_component_max_area"])
    if len(clean_valid_faces):
        valid_ids = np.flatnonzero(valid_face_mask)
        if max(len(clean_valid_faces), vcount) <= np.iinfo(np.int32).max and vcount <= _UINT32_MAX:
            comp_count, comp_labels = _packed_edge_component_labels(
                clean_valid_faces.astype(np.int32, copy=False), vcount
            )
        else:
            from scipy.sparse import coo_matrix
            from scipy.sparse.csgraph import connected_components

            adj = _face_adjacency_pairs(clean_valid_faces, vcount, include_nonmanifold=True)
            rows = np.concatenate((adj[:, 0], adj[:, 1]))
            cols = np.concatenate((adj[:, 1], adj[:, 0]))
            graph = coo_matrix(
                (np.ones(len(rows), dtype=np.uint8), (rows, cols)),
                shape=(len(clean_valid_faces), len(clean_valid_faces)),
            ).tocsr()
            comp_count, comp_labels = connected_components(graph, directed=False)
        valid_areas = areas[valid_ids]
        comp_areas = np.bincount(comp_labels, weights=valid_areas, minlength=comp_count)
        comp_face_counts = np.bincount(comp_labels, minlength=comp_count)
        small_comp_ids = np.flatnonzero(comp_areas < small_comp_max_area)
        small_comp_total = int(len(small_comp_ids))
        valid_centers = centers[valid_ids]
        for cid in small_comp_ids[:max_locs]:
            mask = comp_labels == cid
            c_pts = valid_centers[mask]
            centroid = c_pts.mean(axis=0)
            if origin is not None:
                centroid = centroid + origin
            small_components.append(
                {
                    "component_id": int(cid),
                    "face_count": int(comp_face_counts[cid]),
                    "area": float(comp_areas[cid]),
                    "centroid": [float(c) for c in centroid],
                    "classification": "small_component_candidate",
                }
            )

    # 10. Triangle self-intersections.
    self_intersections: list[tuple[int, int]] = []
    si_sample_pairs: list[tuple[int, int]] = []
    si_total = 0
    if cfg["check_self_intersections"]:
        if return_details:
            self_intersections = _detect_self_intersections_chunked(
                vertices,
                faces,
                valid_face_mask & ~duplicate_mask,
                voxel_size=float(voxel_size),
                chunk_face_budget=chunk_budget,
            )
            si_total = len(self_intersections)
            si_sample_pairs = self_intersections[:max_locs]
        else:
            si_total, si_sample_pairs = _detect_self_intersections_summary(
                vertices,
                faces,
                valid_face_mask & ~duplicate_mask,
                voxel_size=float(voxel_size),
                chunk_face_budget=chunk_budget,
                max_sample_pairs=max_locs,
            )

    # 11. T-junctions.
    t_junctions: list[dict[str, Any]] = []
    if cfg["check_t_junctions"]:
        t_tol = float(cfg["t_junction_tolerance_voxels"]) * float(voxel_size)
        t_junctions = _detect_t_junctions_chunked(
            vertices,
            faces,
            valid_face_mask & ~duplicate_mask,
            tolerance=t_tol,
            chunk_face_budget=chunk_budget,
        )

    # Pack sample locations.
    deg_points = centers[degenerate_ids[:max_locs]] if len(degenerate_ids) else np.empty((0, 3))
    dup_f_points = centers[duplicate_ids[:max_locs]] if len(duplicate_ids) else np.empty((0, 3))
    unused_points = vertices[unused_ids[:max_locs]] if len(unused_ids) else np.empty((0, 3))
    dup_v_points = [
        (0.5 * (vertices[a] + vertices[b])).tolist() for a, b in dup_vertex_pairs[:max_locs]
    ]
    nm_edge_points = [
        (0.5 * (vertices[u] + vertices[v])).tolist() for u, v, _ in nm_edges[:max_locs]
    ]
    nm_vert_points = (
        vertices[np.asarray(nm_vertex_ids[:max_locs], dtype=np.int64)]
        if nm_vertex_ids
        else np.empty((0, 3))
    )
    winding_points = [
        (0.5 * (vertices[u] + vertices[v])).tolist() for u, v, _, _ in winding_bad[:max_locs]
    ]
    si_points = [(0.5 * (centers[fa] + centers[fb])).tolist() for fa, fb in si_sample_pairs]
    tj_points = [item["point"] for item in t_junctions[:max_locs]]

    counts = {
        "vertices": int(vcount),
        "faces": int(fcount),
        "degenerate_faces": int(len(degenerate_ids)),
        "duplicate_faces": int(len(duplicate_ids)),
        "unused_vertices": int(len(unused_ids)),
        "duplicate_vertices": int(len(dup_vertex_pairs)),
        "coincident_thin_sheet_pairs": int(thin_sheet_pairs),
        "non_manifold_edges": int(len(nm_edges)),
        "non_manifold_vertices": int(len(nm_vertex_ids)),
        "winding_inconsistencies": int(len(winding_bad)),
        "boundary_edges": int(topo_counts["boundary_edges"]),
        "boundary_loops": int(len(loops)),
        "small_boundary_loop_candidates": int(small_loop_total),
        "connected_components": int(comp_count),
        "small_component_candidates": int(small_comp_total),
        "self_intersections": int(si_total),
        "t_junctions": int(len(t_junctions)),
    }
    is_valid_open_manifold = all(counts[k] == 0 for k in _TRACKED_DEFECT_KEYS)

    def _loc_from_sample(sample_pts: Any, total: int) -> dict[str, Any]:
        loc = _pack_locations(sample_pts, max_locs, origin)
        loc["total"] = int(total)
        loc["truncated"] = int(total) > max_locs
        return loc

    report = {
        "is_valid_open_manifold": bool(is_valid_open_manifold),
        "counts": counts,
        "locations": {
            "degenerate_faces": _loc_from_sample(deg_points, len(degenerate_ids)),
            "duplicate_faces": _loc_from_sample(dup_f_points, len(duplicate_ids)),
            "unused_vertices": _loc_from_sample(unused_points, len(unused_ids)),
            "duplicate_vertices": _loc_from_sample(dup_v_points, len(dup_vertex_pairs)),
            "non_manifold_edges": _loc_from_sample(nm_edge_points, len(nm_edges)),
            "non_manifold_vertices": _loc_from_sample(nm_vert_points, len(nm_vertex_ids)),
            "winding_inconsistencies": _loc_from_sample(winding_points, len(winding_bad)),
            "self_intersections": _loc_from_sample(si_points, si_total),
            "t_junctions": _loc_from_sample(tj_points, len(t_junctions)),
        },
        "candidates": {
            "small_boundary_loops": small_loops,
            "small_components": small_components,
        },
    }
    if return_details:
        report["_details"] = {
            "degenerate_face_ids": degenerate_ids,
            "duplicate_face_ids": duplicate_ids,
            "unused_vertex_ids": unused_ids,
            "duplicate_vertex_pairs": dup_vertex_pairs,
            "non_manifold_edges": nm_edges,
            "non_manifold_vertex_ids": nm_vertex_ids,
            "non_manifold_vertex_fans": nm_vertex_fans,
            "winding_inconsistencies": winding_bad,
            "self_intersection_pairs": self_intersections,
            "t_junctions": t_junctions,
            "face_areas": areas,
            "face_normals": normals,
            "face_centers": centers,
            "boundary_loops": loops,
        }
    return report


def bidirectional_surface_error(
    mesh_a: trimesh.Trimesh,
    mesh_b: trimesh.Trimesh,
    *,
    sample_count: int = 20_000,
    seed: int = 42,
) -> dict[str, float]:
    """Compute bidirectional point-to-surface distance metrics between two meshes."""
    if len(mesh_a.faces) == 0 and len(mesh_b.faces) == 0:
        return {
            "a_to_b_mean": 0.0,
            "a_to_b_p95": 0.0,
            "a_to_b_max": 0.0,
            "b_to_a_mean": 0.0,
            "b_to_a_p95": 0.0,
            "b_to_a_max": 0.0,
            "symmetric_p95": 0.0,
            "symmetric_max": 0.0,
        }
    if len(mesh_a.faces) == 0 or len(mesh_b.faces) == 0:
        inf = float("inf")
        return {
            "a_to_b_mean": inf,
            "a_to_b_p95": inf,
            "a_to_b_max": inf,
            "b_to_a_mean": inf,
            "b_to_a_p95": inf,
            "b_to_a_max": inf,
            "symmetric_p95": inf,
            "symmetric_max": inf,
        }

    import open3d as o3d

    def _build_scene(mesh: trimesh.Trimesh) -> o3d.t.geometry.RaycastingScene:
        scene = o3d.t.geometry.RaycastingScene()
        scene.add_triangles(
            o3d.core.Tensor(
                np.ascontiguousarray(mesh.vertices, dtype=np.float32),
                dtype=o3d.core.Dtype.Float32,
            ),
            o3d.core.Tensor(
                np.ascontiguousarray(mesh.faces, dtype=np.uint32),
                dtype=o3d.core.Dtype.UInt32,
            ),
        )
        return scene

    def _query_distances(scene: o3d.t.geometry.RaycastingScene, points: np.ndarray) -> np.ndarray:
        batch_size = 20_000
        chunks: list[np.ndarray] = []
        pts32 = np.ascontiguousarray(points, dtype=np.float32)
        for start in range(0, len(pts32), batch_size):
            stop = min(start + batch_size, len(pts32))
            closest = scene.compute_closest_points(
                o3d.core.Tensor(pts32[start:stop], dtype=o3d.core.Dtype.Float32)
            )
            diff = pts32[start:stop] - closest["points"].numpy()
            chunks.append(np.linalg.norm(diff, axis=1).astype(np.float64))
        return np.concatenate(chunks)

    n = max(1, int(sample_count))
    samples_a, _ = trimesh.sample.sample_surface(mesh_a, n, seed=seed)
    samples_b, _ = trimesh.sample.sample_surface(mesh_b, n, seed=seed + 1)
    scene_a = _build_scene(mesh_a)
    scene_b = _build_scene(mesh_b)
    d_ab = _query_distances(scene_b, np.asarray(samples_a))
    d_ba = _query_distances(scene_a, np.asarray(samples_b))
    sym = np.concatenate((d_ab, d_ba))
    return {
        "a_to_b_mean": float(np.mean(d_ab)),
        "a_to_b_p95": float(np.percentile(d_ab, 95)),
        "a_to_b_max": float(np.max(d_ab)),
        "b_to_a_mean": float(np.mean(d_ba)),
        "b_to_a_p95": float(np.percentile(d_ba, 95)),
        "b_to_a_max": float(np.max(d_ba)),
        "symmetric_p95": float(np.percentile(sym, 95)),
        "symmetric_max": float(np.max(sym)),
    }


def validate_local_edit(
    before_mesh: trimesh.Trimesh,
    after_mesh: trimesh.Trimesh,
    *,
    voxel_size: float = 0.03,
    max_surface_error: float | None = None,
    protected_points: np.ndarray | None = None,
    protected_tolerance: float | None = None,
    settings: dict[str, Any] | None = None,
    sample_count: int = 20_000,
) -> dict[str, Any]:
    """Shared pre/post validation guard for local edits across pipeline stages."""
    before = validate_mesh_topology(before_mesh, voxel_size=voxel_size, settings=settings)
    after = validate_mesh_topology(after_mesh, voxel_size=voxel_size, settings=settings)
    reasons: list[str] = []

    for key in _TRACKED_DEFECT_KEYS:
        if after["counts"][key] > before["counts"][key]:
            reasons.append(f"{key}_increased:{before['counts'][key]}->{after['counts'][key]}")

    surface_error: dict[str, float] | None = None
    if max_surface_error is not None:
        surface_error = bidirectional_surface_error(
            before_mesh, after_mesh, sample_count=sample_count
        )
        if surface_error["symmetric_p95"] > float(max_surface_error):
            reasons.append(
                f"surface_error_exceeded:{surface_error['symmetric_p95']:.6f}>{float(max_surface_error):.6f}"
            )

    protected_coverage: float | None = None
    if protected_points is not None and len(protected_points):
        tol = float(protected_tolerance if protected_tolerance is not None else voxel_size)
        if len(after_mesh.faces) == 0:
            protected_coverage = 0.0
            reasons.append("protected_region_lost")
        else:
            samples, _ = trimesh.sample.sample_surface(after_mesh, max(sample_count, 5000), seed=42)
            tree = cKDTree(np.asarray(samples, dtype=np.float64))
            dists, _ = tree.query(np.asarray(protected_points, dtype=np.float64))
            protected_coverage = float(np.mean(dists <= tol))
            if protected_coverage < 0.99:
                reasons.append(f"protected_coverage_low:{protected_coverage:.4f}<0.9900")

    return {
        "accepted": len(reasons) == 0,
        "reasons": reasons,
        "before": before,
        "after": after,
        "surface_error": surface_error,
        "protected_coverage": protected_coverage,
    }


def validate_usd_readback(
    usd_path: str | Path,
    expected_mesh: trimesh.Trimesh,
    *,
    voxel_size: float = 0.03,
    settings: dict[str, Any] | None = None,
    expected_up_axis: str | None = None,
    expected_meters_per_unit: float | None = None,
) -> dict[str, Any]:
    """Read back an exported USD mesh and verify topology, metadata, and coordinate fidelity."""
    from ..meshio import load_mesh, usd_scene_settings

    path = Path(usd_path)
    loaded = load_mesh(path)
    expected_v = np.asarray(expected_mesh.vertices, dtype=np.float64)
    expected_f = np.asarray(expected_mesh.faces, dtype=np.int64)
    loaded_v = np.asarray(loaded.vertices, dtype=np.float64)
    loaded_f = np.asarray(loaded.faces, dtype=np.int64)

    vertex_match = len(expected_v) == len(loaded_v)
    face_match = len(expected_f) == len(loaded_f)
    max_coord_error: float | None = None
    if vertex_match and len(expected_v):
        max_coord_error = float(np.max(np.abs(expected_v - loaded_v)))
    face_exact_match = bool(face_match and np.array_equal(expected_f, loaded_f))

    # USD stores local float32 coordinates shifted by the bounding-box center,
    # with a double-precision root translation.
    if len(expected_v):
        origin = 0.5 * (expected_v.min(axis=0) + expected_v.max(axis=0))
        centered_scale = float(np.max(np.abs(expected_v - origin)))
        abs_scale = float(np.max(np.abs(expected_v)))
        float32_tol = max(1e-5, centered_scale * 2e-6 + abs_scale * 1e-14)
    else:
        float32_tol = 1e-5

    failed_checks: list[str] = []
    if not vertex_match:
        failed_checks.append("vertex_count_mismatch")
    if not face_match:
        failed_checks.append("face_count_mismatch")
    if not face_exact_match:
        failed_checks.append("face_indices_mismatch")
    if max_coord_error is not None and max_coord_error > float32_tol:
        failed_checks.append("coordinate_error_exceeded")

    actual_scene = usd_scene_settings(path)
    expected_scene: dict[str, float | str] = {}
    if expected_up_axis is not None:
        expected_scene["up_axis"] = str(expected_up_axis)
        if "up_axis" not in actual_scene:
            failed_checks.append("missing_up_axis")
        elif str(actual_scene["up_axis"]) != str(expected_up_axis):
            failed_checks.append("up_axis_mismatch")
    if expected_meters_per_unit is not None:
        expected_scene["meters_per_unit"] = float(expected_meters_per_unit)
        if "meters_per_unit" not in actual_scene:
            failed_checks.append("missing_meters_per_unit")
        elif not math.isclose(
            float(actual_scene["meters_per_unit"]),
            float(expected_meters_per_unit),
            rel_tol=1e-6,
            abs_tol=1e-9,
        ):
            failed_checks.append("meters_per_unit_mismatch")
    metadata_match = not any(
        check in failed_checks
        for check in (
            "missing_up_axis",
            "up_axis_mismatch",
            "missing_meters_per_unit",
            "meters_per_unit_mismatch",
        )
    )

    expected_report = validate_mesh_topology(
        expected_mesh, voxel_size=voxel_size, settings=settings
    )
    readback_report = validate_mesh_topology(loaded, voxel_size=voxel_size, settings=settings)
    expected_counts = expected_report["counts"]
    readback_counts = readback_report["counts"]
    topology_regressions = {
        key: {"before": int(expected_counts[key]), "after": int(readback_counts[key])}
        for key in _TRACKED_DEFECT_KEYS
        if readback_counts[key] > expected_counts[key]
    }
    topology_preserved = len(topology_regressions) == 0
    if not topology_preserved:
        failed_checks.append("topology_regression")

    passed = len(failed_checks) == 0
    return {
        "passed": bool(passed),
        "failed_checks": failed_checks,
        "path": str(path),
        "vertex_count_match": bool(vertex_match),
        "face_count_match": bool(face_match),
        "face_indices_exact_match": bool(face_exact_match),
        "max_coordinate_error": max_coord_error,
        "coordinate_tolerance": float32_tol,
        "metadata_match": bool(metadata_match),
        "expected_scene": expected_scene,
        "actual_scene": actual_scene,
        "topology_preserved": bool(topology_preserved),
        "topology_regressions": topology_regressions,
        "topology": readback_report,
    }


__all__ = [
    "_DEGENERATE_AREA_EPS",
    "_OPPOSITE_NORMAL_DOT",
    "_TRACKED_DEFECT_KEYS",
    "_T_JUNCTION_PARAM_EPS",
    "_build_vertex_face_csr",
    "_cross3",
    "_default_validation_workers",
    "_detect_duplicate_vertices",
    "_detect_self_intersections_chunked",
    "_detect_self_intersections_summary",
    "_detect_t_junctions_chunked",
    "_edge_incidence_analysis",
    "_flag_non_manifold_vertices",
    "_load_triangle",
    "_lower_bound",
    "_non_manifold_vertex_fans",
    "_pack_cell_entries",
    "_pack_locations",
    "_point_in_triangle_2d",
    "_resolve_settings",
    "_scan_large_vs_large_pairs",
    "_scan_large_vs_normal_pairs",
    "_scan_sorted_cell_pairs",
    "_segment_intersects_triangle",
    "_segments_intersect_2d",
    "_triangles_intersect",
    "_upper_bound",
    "_vertex_normals_safe",
    "bidirectional_surface_error",
    "default_topology_validation_settings",
    "validate_local_edit",
    "validate_mesh_topology",
    "validate_usd_readback",
]
