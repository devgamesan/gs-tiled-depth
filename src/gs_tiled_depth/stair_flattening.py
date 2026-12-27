"""Semantic-seeded, geometry-verified stair-tread flattening."""

from __future__ import annotations

import math
from collections import deque
from typing import Any

import numpy as np
import trimesh
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree

from .console import log as log_message
from .meshio import mesh_from_arrays
from .semantic_inference import OBSTACLE_ID, STAIRS_ID

BACKOFF_FACTORS = (1.0, 0.85, 0.70, 0.50, 0.30, 0.15, 0.0)


def _weighted_median(values: np.ndarray, weights: np.ndarray) -> float:
    order = np.argsort(values)
    v_sorted = values[order]
    w_sorted = weights[order]
    cdf = np.cumsum(w_sorted)
    cutoff = 0.5 * float(cdf[-1])
    return float(v_sorted[np.searchsorted(cdf, cutoff)])


_CLUSTER_NEIGHBOR_OFFSETS: tuple[tuple[int, int, int], ...] = tuple(
    (dx, dy, dz)
    for dx in range(-2, 3)
    for dy in range(-2, 3)
    for dz in range(-2, 3)
    if (dx, dy, dz) > (0, 0, 0)
)


def _cluster_seed_faces(points: np.ndarray, radius: float) -> list[np.ndarray]:
    points = np.asarray(points, dtype=np.float64)
    n = len(points)
    if n == 0:
        return []
    if radius < 0:
        return [np.array([i], dtype=np.int64) for i in range(n)]
    if radius == 0:
        order = np.lexsort((points[:, 2], points[:, 1], points[:, 0]))
        sorted_pts = points[order]
        breaks = np.flatnonzero(np.any(sorted_pts[1:] != sorted_pts[:-1], axis=1)) + 1
        groups = np.split(order, breaks)
        return [np.sort(g.astype(np.int64, copy=False)) for g in groups]

    cell_size = (radius / math.sqrt(3.0)) * (1.0 - 1e-9)
    origin = points.min(axis=0)
    coords = np.floor((points - origin) / cell_size).astype(np.int64)
    order = np.lexsort((coords[:, 2], coords[:, 1], coords[:, 0]))
    sorted_coords = coords[order]
    del coords

    breaks = np.flatnonzero(np.any(sorted_coords[1:] != sorted_coords[:-1], axis=1)) + 1
    starts = np.concatenate(([0], breaks))
    stops = np.concatenate((breaks, [n]))
    num_cells = len(starts)

    cell_keys: list[tuple[int, int, int]] = []
    cell_to_id: dict[tuple[int, int, int], int] = {}
    cell_slices: list[tuple[int, int]] = []
    cell_lo = np.empty((num_cells, 3), dtype=np.float64)
    cell_hi = np.empty((num_cells, 3), dtype=np.float64)
    for cell_id in range(num_cells):
        s = int(starts[cell_id])
        e = int(stops[cell_id])
        cx, cy, cz = (
            int(sorted_coords[s, 0]),
            int(sorted_coords[s, 1]),
            int(sorted_coords[s, 2]),
        )
        key = (cx, cy, cz)
        cell_keys.append(key)
        cell_to_id[key] = cell_id
        cell_slices.append((s, e))
        cell_pts = points[order[s:e]]
        cell_lo[cell_id] = cell_pts.min(axis=0)
        cell_hi[cell_id] = cell_pts.max(axis=0)
    del sorted_coords, breaks, starts, stops

    parent = list(range(num_cells))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    radius_sq_tol = (radius * (1.0 + 1e-12)) ** 2
    upper_bound = math.nextafter(float(radius), math.inf)

    for i in range(num_cells):
        cx, cy, cz = cell_keys[i]
        lo_i = cell_lo[i]
        hi_i = cell_hi[i]
        tree_i: cKDTree | None = None
        for dx, dy, dz in _CLUSTER_NEIGHBOR_OFFSETS:
            j = cell_to_id.get((cx + dx, cy + dy, cz + dz))
            if j is None:
                continue
            ri = find(i)
            rj = find(j)
            if ri == rj:
                continue
            lo_j = cell_lo[j]
            hi_j = cell_hi[j]
            gx = max(0.0, float(lo_i[0] - hi_j[0]), float(lo_j[0] - hi_i[0]))
            gy = max(0.0, float(lo_i[1] - hi_j[1]), float(lo_j[1] - hi_i[1]))
            gz = max(0.0, float(lo_i[2] - hi_j[2]), float(lo_j[2] - hi_i[2]))
            if gx * gx + gy * gy + gz * gz > radius_sq_tol:
                continue
            if tree_i is None:
                si, ei = cell_slices[i]
                tree_i = cKDTree(points[order[si:ei]])
            sj, ej = cell_slices[j]
            dists, _ = tree_i.query(points[order[sj:ej]], k=1, distance_upper_bound=upper_bound)
            if np.any(dists <= radius):
                parent[rj] = ri

    components: dict[int, list[np.ndarray]] = {}
    for cell_id in range(num_cells):
        root = find(cell_id)
        s, e = cell_slices[cell_id]
        components.setdefault(root, []).append(order[s:e])
    return [
        np.sort(np.concatenate(parts).astype(np.int64, copy=False)) for parts in components.values()
    ]


def _detect_height_peaks(
    heights: np.ndarray,
    weights: np.ndarray,
    *,
    bin_size: float = 0.01,
    smooth_sigma_bins: float = 1.5,
    min_peak_area: float = 0.015,
    min_rise: float = 0.09,
) -> list[tuple[float, float]]:
    if not len(heights):
        return []
    lo = float(np.floor(heights.min() / bin_size) * bin_size) - 3 * bin_size
    hi = float(np.ceil(heights.max() / bin_size) * bin_size) + 4 * bin_size
    bins = np.arange(lo, hi, bin_size)
    if len(bins) < 4:
        return []
    hist, edges = np.histogram(heights, bins=bins, weights=weights)
    smooth = gaussian_filter1d(hist.astype(np.float64), sigma=smooth_sigma_bins)
    centers = 0.5 * (edges[:-1] + edges[1:])

    cand = []
    for i in range(1, len(smooth) - 1):
        if smooth[i] >= smooth[i - 1] and smooth[i] >= smooth[i + 1]:
            window_area = float(hist[max(0, i - 1) : min(len(hist), i + 2)].sum())
            if window_area >= min_peak_area:
                cand.append((float(centers[i]), window_area, float(smooth[i])))

    cand.sort(key=lambda x: x[2], reverse=True)
    selected: list[tuple[float, float]] = []
    for y_val, w_area, _ in cand:
        if all(abs(y_val - sy) >= min_rise for sy, _ in selected):
            selected.append((y_val, w_area))
    selected.sort(key=lambda x: x[0])
    return selected


def _verify_regular_flight(
    peaks: list[tuple[float, float]],
    *,
    min_steps: int = 3,
    min_rise: float = 0.09,
    max_rise: float = 0.28,
) -> list[tuple[float, float]]:
    if len(peaks) < min_steps:
        return []
    best: list[tuple[float, float]] = []
    cur: list[tuple[float, float]] = [peaks[0]]
    for prev, nxt in zip(peaks[:-1], peaks[1:], strict=True):
        rise = nxt[0] - prev[0]
        if min_rise <= rise <= max_rise:
            cur.append(nxt)
        else:
            if len(cur) > len(best):
                best = cur
            cur = [nxt]
    if len(cur) > len(best):
        best = cur
    return best if len(best) >= min_steps else []


def _build_local_face_adjacency(local_faces: np.ndarray) -> list[list[int]]:
    adj: list[list[int]] = [[] for _ in range(len(local_faces))]
    if len(local_faces) < 2:
        return adj
    pairs = trimesh.graph.face_adjacency(faces=local_faces)
    for a, b in pairs:
        ia, ib = int(a), int(b)
        adj[ia].append(ib)
        adj[ib].append(ia)
    return adj


def _subset_face_geometry(
    vertices: np.ndarray,
    faces: np.ndarray,
    face_indices: np.ndarray,
    origin: np.ndarray,
    order: list[int],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute work-space (centroids, normals, areas) only for the indexed faces."""
    f_sub = faces[face_indices]
    v0 = (np.asarray(vertices[f_sub[:, 0]], dtype=np.float64) - origin)[:, order]
    v1 = (np.asarray(vertices[f_sub[:, 1]], dtype=np.float64) - origin)[:, order]
    v2 = (np.asarray(vertices[f_sub[:, 2]], dtype=np.float64) - origin)[:, order]
    centroids = (v0 + v1 + v2) / 3.0
    cross = np.cross(v1 - v0, v2 - v0)
    twice_area = np.linalg.norm(cross, axis=1)
    areas = 0.5 * twice_area
    normals = np.divide(cross, np.maximum(twice_area[:, None], 1e-30))
    return centroids, normals, areas


def _grow_tread(
    seed_faces: np.ndarray,
    y_peak: float,
    adj: list[list[int]],
    centroids: np.ndarray,
    normals: np.ndarray,
    areas: np.ndarray,
    labels: np.ndarray,
    claimed: np.ndarray,
    *,
    band_half: float,
    grow_ny_min: float,
    max_tread_area: float,
    max_seed_xy_dist: float,
) -> np.ndarray:
    queue: deque[int] = deque()
    tread: list[int] = []
    visited: set[int] = set()
    total_area = 0.0
    step_seeds: list[int] = []

    for fi in seed_faces:
        idx = int(fi)
        if claimed[idx] or idx in visited:
            continue
        if abs(float(centroids[idx, 1]) - y_peak) <= band_half and float(normals[idx, 1]) >= 0.70:
            visited.add(idx)
            queue.append(idx)
            step_seeds.append(idx)

    if not step_seeds:
        return np.empty(0, dtype=np.int64)
    seed_tree = cKDTree(centroids[step_seeds][:, [0, 2]]) if max_seed_xy_dist > 0 else None

    while queue:
        idx = queue.popleft()
        face_area = float(areas[idx])
        if total_area + face_area > max_tread_area:
            break
        tread.append(idx)
        total_area += face_area
        for nb in adj[idx]:
            if nb in visited or claimed[nb]:
                continue
            if int(labels[nb]) == OBSTACLE_ID:
                continue
            if (
                float(normals[nb, 1]) >= grow_ny_min
                and abs(float(centroids[nb, 1]) - y_peak) <= band_half
            ):
                if seed_tree is not None:
                    d_xz, _ = seed_tree.query(centroids[nb, [0, 2]])
                    if float(d_xz) > max_seed_xy_dist:
                        continue
                visited.add(nb)
                queue.append(nb)

    return np.asarray(tread, dtype=np.int64)


def _face_normals_and_areas(
    vertices: np.ndarray, faces: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    tris = vertices[faces]
    cross = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    twice_area = np.linalg.norm(cross, axis=1)
    areas = 0.5 * twice_area
    normals = np.divide(cross, np.maximum(twice_area[:, None], 1e-30))
    return normals, areas


_FACE_BATCH_SIZE = 500_000


def flatten_stairs(
    mesh: trimesh.Trimesh,
    labels: np.ndarray,
    confidences: np.ndarray,
    up_axis: str,
    *,
    min_conf: float = 0.35,
    seed_ny_min: float = 0.70,
    grow_ny_min: float = 0.75,
    cluster_radius: float = 0.85,
    band_half: float = 0.045,
    min_rise: float = 0.09,
    max_rise: float = 0.28,
    min_steps: int = 3,
    min_peak_area: float = 0.015,
    max_tread_area: float = 1.5,
    max_seed_xy_dist: float = 0.45,
    max_disp: float = 0.06,
    boundary_weight: float = 1.0,
    min_normal_dot: float = 0.05,
    source_origin: np.ndarray | None = None,
    in_place: bool = False,
    log=log_message,
    metrics: dict[str, Any] | None = None,
) -> tuple[trimesh.Trimesh, np.ndarray]:
    """Detect regular stair flights and flatten treads with stepwise flip backoff."""
    if up_axis not in ("Y", "Z"):
        raise ValueError("scene.up_axis must be Y or Z")
    n_faces = len(mesh.faces)
    empty_mask = np.zeros(n_faces, dtype=bool)
    if not n_faces:
        if metrics is not None:
            metrics.update(flights=0, step_counts=[], tread_faces=0, moved_vertices=0)
        return mesh, empty_mask

    def _empty_metrics(seed_count: int = 0) -> dict[str, Any]:
        return {
            "flights": 0,
            "step_counts": [],
            "seed_faces": seed_count,
            "tread_faces": 0,
            "moved_vertices": 0,
            "backoff_vertices": 0,
            "rolled_back_vertices": 0,
            "flipped_faces": 0,
            "new_degenerate_faces": 0,
        }

    # Pass 1: evaluate geometry only on candidate semantic stair seeds.
    cand_seed_indices = np.flatnonzero((labels == STAIRS_ID) & (confidences >= min_conf))
    if not len(cand_seed_indices):
        if metrics is not None:
            metrics.update(_empty_metrics(0))
        return mesh, empty_mask

    vertices = mesh.vertices
    faces = mesh.faces
    order = [1, 2, 0] if up_axis == "Z" else [0, 1, 2]
    up_idx = 2 if up_axis == "Z" else 1
    origin = np.asarray(mesh.bounds, dtype=np.float64).mean(axis=0)

    cand_seed_centroids, cand_seed_normals, cand_seed_areas = _subset_face_geometry(
        vertices, faces, cand_seed_indices, origin, order
    )
    seed_ok = cand_seed_normals[:, 1] >= seed_ny_min
    seed_indices = cand_seed_indices[seed_ok]
    if not len(seed_indices):
        if metrics is not None:
            metrics.update(_empty_metrics(0))
        return mesh, empty_mask

    seed_centroids = cand_seed_centroids[seed_ok]
    seed_areas = cand_seed_areas[seed_ok]
    clusters = _cluster_seed_faces(seed_centroids, cluster_radius)
    clusters.sort(key=lambda cl: float(seed_centroids[cl, 1].min()))

    # Pass 2: verify regular stair flights and compute tight work-space AABBs.
    verified_clusters: list[
        tuple[np.ndarray, np.ndarray, list[tuple[float, float]], np.ndarray, np.ndarray]
    ] = []
    for local_cl in clusters:
        peaks = _detect_height_peaks(
            seed_centroids[local_cl, 1],
            seed_areas[local_cl],
            min_peak_area=min_peak_area,
            min_rise=min_rise,
        )
        verified_peaks = _verify_regular_flight(
            peaks,
            min_steps=min_steps,
            min_rise=min_rise,
            max_rise=max_rise,
        )
        if not verified_peaks:
            continue
        cl_faces = seed_indices[local_cl]
        cl_centroids = seed_centroids[local_cl]
        y_min = min(p[0] for p in verified_peaks) - band_half - 1e-4
        y_max = max(p[0] for p in verified_peaks) + band_half + 1e-4
        if max_seed_xy_dist > 0:
            pad = max_seed_xy_dist + 1e-4
            x_min = float(cl_centroids[:, 0].min()) - pad
            x_max = float(cl_centroids[:, 0].max()) + pad
            z_min = float(cl_centroids[:, 2].min()) - pad
            z_max = float(cl_centroids[:, 2].max()) + pad
        else:
            x_min = z_min = -np.inf
            x_max = z_max = np.inf
        lo = np.asarray((x_min, y_min, z_min), dtype=np.float64)
        hi = np.asarray((x_max, y_max, z_max), dtype=np.float64)
        verified_clusters.append((cl_faces, cl_centroids, verified_peaks, lo, hi))

    if not verified_clusters:
        if metrics is not None:
            metrics.update(_empty_metrics(int(len(seed_indices))))
        return mesh, empty_mask

    # Pass 3: stream faces in batches to collect only local candidates around verified flights.
    local_cand_parts: list[np.ndarray] = [vc[0] for vc in verified_clusters]
    aabbs = [(vc[3], vc[4]) for vc in verified_clusters]
    for start in range(0, n_faces, _FACE_BATCH_SIZE):
        end = min(start + _FACE_BATCH_SIZE, n_faces)
        f_batch = faces[start:end]
        non_obs = labels[start:end] != OBSTACLE_ID
        if not np.any(non_obs):
            continue
        f_sub = f_batch[non_obs]
        c_batch = (
            (
                np.asarray(vertices[f_sub[:, 0]], dtype=np.float64)
                + np.asarray(vertices[f_sub[:, 1]], dtype=np.float64)
                + np.asarray(vertices[f_sub[:, 2]], dtype=np.float64)
            )
            / 3.0
            - origin
        )[:, order]
        in_any = np.zeros(len(c_batch), dtype=bool)
        for lo, hi in aabbs:
            in_any |= np.all((c_batch >= lo) & (c_batch <= hi), axis=1)
        if np.any(in_any):
            batch_ids = np.flatnonzero(non_obs)[in_any] + start
            local_cand_parts.append(batch_ids.astype(np.int64, copy=False))

    cand_face_ids = np.unique(np.concatenate(local_cand_parts)).astype(np.int64, copy=False)
    del local_cand_parts
    verified_seed_ids = np.unique(np.concatenate([vc[0] for vc in verified_clusters]))

    cand_centroids, cand_normals, cand_areas = _subset_face_geometry(
        vertices, faces, cand_face_ids, origin, order
    )
    min_keep_ny = min(0.70, seed_ny_min, grow_ny_min)
    is_verified_seed = np.isin(cand_face_ids, verified_seed_ids, assume_unique=True)
    keep_cand = (cand_normals[:, 1] >= min_keep_ny) | is_verified_seed
    cand_face_ids = cand_face_ids[keep_cand]
    cand_centroids = cand_centroids[keep_cand]
    cand_normals = cand_normals[keep_cand]
    cand_areas = cand_areas[keep_cand]
    cand_labels = labels[cand_face_ids]
    cand_faces_local = np.asarray(faces[cand_face_ids], dtype=np.int64)
    adj = _build_local_face_adjacency(cand_faces_local)

    local_claimed = np.zeros(len(cand_face_ids), dtype=bool)
    claimed = np.zeros(n_faces, dtype=bool)
    vert_target_sum: dict[int, float] = {}
    vert_target_w: dict[int, float] = {}
    step_counts: list[int] = []

    for cl_faces, _, verified_peaks, _, _ in verified_clusters:
        cl_local = np.searchsorted(cand_face_ids, cl_faces)
        cluster_claimed = local_claimed.copy()
        cluster_treads_local: list[np.ndarray] = []
        for y_peak, _ in verified_peaks:
            tread_local = _grow_tread(
                cl_local,
                y_peak,
                adj,
                cand_centroids,
                cand_normals,
                cand_areas,
                cand_labels,
                cluster_claimed,
                band_half=band_half,
                grow_ny_min=grow_ny_min,
                max_tread_area=max_tread_area,
                max_seed_xy_dist=max_seed_xy_dist,
            )
            if len(tread_local) < 3:
                continue
            cluster_claimed[tread_local] = True
            cluster_treads_local.append(tread_local)

        if len(cluster_treads_local) < min_steps:
            continue

        for tread_local in cluster_treads_local:
            local_claimed[tread_local] = True
            claimed[cand_face_ids[tread_local]] = True
            t_verts = cand_faces_local[tread_local]
            t_y_target = _weighted_median(cand_centroids[tread_local, 1], cand_areas[tread_local])
            t_area_per_face = cand_areas[tread_local] / 3.0
            for fi_verts, w in zip(t_verts, t_area_per_face, strict=True):
                wf = float(w)
                for v_raw in fi_verts:
                    vi = int(v_raw)
                    vert_target_sum[vi] = vert_target_sum.get(vi, 0.0) + t_y_target * wf
                    vert_target_w[vi] = vert_target_w.get(vi, 0.0) + wf
        step_counts.append(len(cluster_treads_local))

    del adj, cand_face_ids, cand_centroids, cand_normals, cand_areas, cand_labels, cand_faces_local
    if not step_counts or not vert_target_w:
        if metrics is not None:
            metrics.update(_empty_metrics(int(len(seed_indices))))
        return mesh, empty_mask

    # Pass 4: local backoff check only on faces incident to moved vertices.
    moved_verts = np.asarray(sorted(vert_target_w), dtype=np.int64)
    moved_set = np.zeros(len(vertices), dtype=bool)
    moved_set[moved_verts] = True

    touch_parts: list[np.ndarray] = []
    for start in range(0, n_faces, _FACE_BATCH_SIZE):
        end = min(start + _FACE_BATCH_SIZE, n_faces)
        hit = moved_set[faces[start:end]].any(axis=1)
        if np.any(hit):
            touch_parts.append(np.flatnonzero(hit).astype(np.int64) + start)
    touch_faces = np.concatenate(touch_parts)
    touch_face_verts = np.asarray(faces[touch_faces], dtype=np.int64)

    has_non_tread = np.zeros(len(vertices), dtype=bool)
    non_tread_mask = ~claimed[touch_faces]
    if np.any(non_tread_mask):
        has_non_tread[touch_face_verts[non_tread_mask].ravel()] = True

    touch_verts, inv_touch = np.unique(touch_face_verts, return_inverse=True)
    local_touch_faces = inv_touch.reshape(-1, 3)
    touch_verts_orig = (np.asarray(vertices[touch_verts], dtype=np.float64) - origin)[:, order]
    normals_orig_t, areas_orig_t = _face_normals_and_areas(touch_verts_orig, local_touch_faces)
    origin_offset = (
        np.zeros(3, dtype=np.float64)
        if source_origin is None
        else np.asarray(source_origin, dtype=np.float64)
    )
    export_offset = (origin + origin_offset)[order]
    touch_verts_orig_f32 = (touch_verts_orig + export_offset).astype(np.float32).astype(np.float64)
    normals_orig_f32, areas_orig_f32 = _face_normals_and_areas(
        touch_verts_orig_f32, local_touch_faces
    )
    valid_orig_t = areas_orig_t > 1e-12
    valid_orig_f32 = areas_orig_f32 > 1e-12

    def _assess_touch_faces(
        verts_work: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        n_after, a_after = _face_normals_and_areas(verts_work, local_touch_faces)
        dots = np.sum(normals_orig_t * n_after, axis=1)
        bad_f64 = valid_orig_t & (
            ~np.isfinite(dots)
            | ~np.isfinite(a_after)
            | (dots <= min_normal_dot)
            | (a_after <= 1e-12)
        )
        flipped_f64 = valid_orig_t & (~np.isfinite(dots) | (dots <= 0.0))
        new_degen_f64 = valid_orig_t & (~np.isfinite(a_after) | (a_after <= 1e-12))

        verts_f32 = (verts_work + export_offset).astype(np.float32).astype(np.float64)
        n_after_f32, a_after_f32 = _face_normals_and_areas(verts_f32, local_touch_faces)
        dots_f32 = np.sum(normals_orig_f32 * n_after_f32, axis=1)
        bad_f32 = valid_orig_f32 & (
            ~np.isfinite(dots_f32)
            | ~np.isfinite(a_after_f32)
            | (dots_f32 <= min_normal_dot)
            | (a_after_f32 <= 1e-12)
        )
        flipped_f32 = valid_orig_f32 & (~np.isfinite(dots_f32) | (dots_f32 <= 0.0))
        new_degen_f32 = valid_orig_f32 & (~np.isfinite(a_after_f32) | (a_after_f32 <= 1e-12))
        return bad_f64 | bad_f32, flipped_f64 | flipped_f32, new_degen_f64 | new_degen_f32

    local_moved_set = moved_set[touch_verts]
    local_moved_idx = np.flatnonzero(local_moved_set)
    local_desired_delta = np.zeros(len(touch_verts), dtype=np.float64)
    for li in local_moved_idx:
        vi = int(touch_verts[li])
        target_y = vert_target_sum[vi] / vert_target_w[vi]
        weight = boundary_weight if has_non_tread[vi] else 1.0
        local_desired_delta[li] = float(
            np.clip((target_y - touch_verts_orig[li, 1]) * weight, -max_disp, max_disp)
        )

    touch_verts_new = touch_verts_orig.copy()
    local_factor_idx = np.zeros(len(touch_verts), dtype=np.int8)
    touch_verts_new[local_moved_idx, 1] = (
        touch_verts_orig[local_moved_idx, 1] + local_desired_delta[local_moved_idx]
    )

    max_step_idx = len(BACKOFF_FACTORS) - 1
    for _ in range(max_step_idx * 4):
        bad_local, _, _ = _assess_touch_faces(touch_verts_new)
        if not np.any(bad_local):
            break
        bad_verts = np.unique(local_touch_faces[bad_local])
        changed = False
        for iv in bad_verts:
            if local_moved_set[iv] and local_factor_idx[iv] < max_step_idx:
                local_factor_idx[iv] += 1
                f = BACKOFF_FACTORS[int(local_factor_idx[iv])]
                touch_verts_new[iv, 1] = touch_verts_orig[iv, 1] + local_desired_delta[iv] * f
                changed = True
        if not changed:
            break

    while True:
        _, flipped_mask, new_degen_mask = _assess_touch_faces(touch_verts_new)
        critical = flipped_mask | new_degen_mask
        if not np.any(critical):
            break
        bad_verts = np.unique(local_touch_faces[critical])
        rolled_any = False
        for iv in bad_verts:
            if local_moved_set[iv] and local_factor_idx[iv] < max_step_idx:
                local_factor_idx[iv] = max_step_idx
                touch_verts_new[iv, 1] = touch_verts_orig[iv, 1]
                rolled_any = True
        if not rolled_any:
            break

    _, flipped_mask, new_degen_mask = _assess_touch_faces(touch_verts_new)
    flipped_faces = int(np.count_nonzero(flipped_mask))
    new_degen_faces = int(np.count_nonzero(new_degen_mask))
    if flipped_faces > 0 or new_degen_faces > 0:
        log(
            f"[stair_flattening] rejected edit: flipped={flipped_faces} "
            f"new_degenerate={new_degen_faces}"
        )
        if metrics is not None:
            metrics.update(_empty_metrics(int(len(seed_indices))))
        return mesh, empty_mask
    final_deltas = touch_verts_new[local_moved_idx, 1] - touch_verts_orig[local_moved_idx, 1]
    moved_count = int(np.count_nonzero(np.abs(final_deltas) > 0))
    backoff_verts = int(np.count_nonzero(local_factor_idx[local_moved_idx] > 0))
    rolled_back_verts = int(np.count_nonzero(local_factor_idx[local_moved_idx] == max_step_idx))

    if metrics is not None:
        metrics.update(
            flights=len(step_counts),
            step_counts=step_counts,
            seed_faces=int(len(seed_indices)),
            tread_faces=int(claimed.sum()),
            moved_vertices=moved_count,
            backoff_vertices=backoff_verts,
            rolled_back_vertices=rolled_back_verts,
            flipped_faces=flipped_faces,
            new_degenerate_faces=new_degen_faces,
        )
    log(
        f"[stair_flattening] flights={len(step_counts)} steps={step_counts} "
        f"tread_faces={int(claimed.sum()):,} moved_vertices={moved_count:,} "
        f"flipped={flipped_faces} new_degenerate={new_degen_faces}"
    )
    if in_place and vertices.flags.writeable and vertices.dtype == np.float64:
        vertices[touch_verts[local_moved_idx], up_idx] += final_deltas
        return mesh, claimed
    vertices_out = np.array(vertices, dtype=np.float64, copy=True)
    vertices_out[touch_verts[local_moved_idx], up_idx] += final_deltas
    return mesh_from_arrays(vertices_out, np.asarray(faces, dtype=np.int64)), claimed
