"""Semantic-seeded, geometry-verified stair-tread flattening."""

from __future__ import annotations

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


def _cluster_seed_faces(points: np.ndarray, radius: float) -> list[np.ndarray]:
    n = len(points)
    if n == 0:
        return []
    parent = np.arange(n, dtype=np.int64)

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = int(parent[x])
        return x

    tree = cKDTree(points)
    for a, b in tree.query_pairs(radius):
        ra, rb = find(int(a)), find(int(b))
        if ra != rb:
            parent[rb] = ra

    groups: dict[int, list[int]] = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(i)
    return [np.asarray(v, dtype=np.int64) for v in groups.values()]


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


def _build_face_adjacency_list(mesh: trimesh.Trimesh) -> list[list[int]]:
    adj: list[list[int]] = [[] for _ in range(len(mesh.faces))]
    for a, b in mesh.face_adjacency:
        ia, ib = int(a), int(b)
        adj[ia].append(ib)
        adj[ib].append(ia)
    return adj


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

    order = [1, 2, 0] if up_axis == "Z" else [0, 1, 2]
    restore = np.argsort(order)
    origin = np.asarray(mesh.bounds, dtype=np.float64).mean(axis=0)
    vertices_orig = (np.asarray(mesh.vertices, dtype=np.float64) - origin)[:, order].copy()
    faces = np.asarray(mesh.faces, dtype=np.int64).copy()
    work_mesh = trimesh.Trimesh(vertices=vertices_orig, faces=faces, process=False)
    centroids = np.asarray(work_mesh.triangles_center, dtype=np.float64)
    normals_orig, areas_orig = _face_normals_and_areas(vertices_orig, faces)

    seed_mask = (
        (labels == STAIRS_ID) & (confidences >= min_conf) & (normals_orig[:, 1] >= seed_ny_min)
    )
    seed_indices = np.flatnonzero(seed_mask)
    if not len(seed_indices):
        if metrics is not None:
            metrics.update(
                flights=0,
                step_counts=[],
                seed_faces=0,
                tread_faces=0,
                moved_vertices=0,
                backoff_vertices=0,
                rolled_back_vertices=0,
                flipped_faces=0,
                new_degenerate_faces=0,
            )
        return mesh, empty_mask

    claimed = np.zeros(n_faces, dtype=bool)
    adj = _build_face_adjacency_list(work_mesh)
    clusters = _cluster_seed_faces(centroids[seed_indices], cluster_radius)
    clusters.sort(key=lambda cl: float(centroids[seed_indices[cl], 1].min()))

    vert_target_sum = np.zeros(len(vertices_orig), dtype=np.float64)
    vert_target_w = np.zeros(len(vertices_orig), dtype=np.float64)
    step_counts: list[int] = []

    for local_cl in clusters:
        cl_faces = seed_indices[local_cl]
        peaks = _detect_height_peaks(
            centroids[cl_faces, 1],
            areas_orig[cl_faces],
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

        flight_treads: list[np.ndarray] = []
        for y_peak, _ in verified_peaks:
            tread_faces = _grow_tread(
                cl_faces,
                y_peak,
                adj,
                centroids,
                normals_orig,
                areas_orig,
                labels,
                claimed,
                band_half=band_half,
                grow_ny_min=grow_ny_min,
                max_tread_area=max_tread_area,
                max_seed_xy_dist=max_seed_xy_dist,
            )
            if len(tread_faces) < 3:
                continue
            claimed[tread_faces] = True
            t_verts = faces[tread_faces]
            t_y_target = _weighted_median(centroids[tread_faces, 1], areas_orig[tread_faces])
            t_area_per_face = areas_orig[tread_faces] / 3.0
            for corner in range(3):
                np.add.at(vert_target_sum, t_verts[:, corner], t_y_target * t_area_per_face)
                np.add.at(vert_target_w, t_verts[:, corner], t_area_per_face)
            flight_treads.append(tread_faces)

        if len(flight_treads) >= min_steps:
            step_counts.append(len(flight_treads))

    if not step_counts:
        if metrics is not None:
            metrics.update(
                flights=0,
                step_counts=[],
                seed_faces=int(len(seed_indices)),
                tread_faces=0,
                moved_vertices=0,
                backoff_vertices=0,
                rolled_back_vertices=0,
                flipped_faces=0,
                new_degenerate_faces=0,
            )
        return mesh, empty_mask

    has_non_tread = np.zeros(len(vertices_orig), dtype=bool)
    has_non_tread[faces[~claimed].ravel()] = True
    moved_verts = np.flatnonzero(vert_target_w > 0)
    vert_is_interior = ~has_non_tread[moved_verts]

    desired_delta = np.zeros(len(vertices_orig), dtype=np.float64)
    for vi, is_int in zip(moved_verts, vert_is_interior, strict=True):
        target_y = vert_target_sum[vi] / vert_target_w[vi]
        weight = 1.0 if is_int else boundary_weight
        desired_delta[vi] = float(
            np.clip((target_y - vertices_orig[vi, 1]) * weight, -max_disp, max_disp)
        )

    vertices_new = vertices_orig.copy()
    factor_idx = np.zeros(len(vertices_orig), dtype=np.int8)
    moved_set = np.zeros(len(vertices_orig), dtype=bool)
    moved_set[moved_verts] = True
    touch_faces = np.flatnonzero(moved_set[faces].any(axis=1))
    vertices_new[moved_verts, 1] = vertices_orig[moved_verts, 1] + desired_delta[moved_verts]

    max_step_idx = len(BACKOFF_FACTORS) - 1
    for _ in range(max_step_idx * 4):
        n_after, a_after = _face_normals_and_areas(vertices_new, faces[touch_faces])
        dots = np.sum(normals_orig[touch_faces] * n_after, axis=1)
        bad_local = (dots <= min_normal_dot) | (a_after <= 1e-12)
        if not np.any(bad_local):
            break
        bad_verts = np.unique(faces[touch_faces[bad_local]])
        changed = False
        for iv in bad_verts:
            if moved_set[iv] and factor_idx[iv] < max_step_idx:
                factor_idx[iv] += 1
                f = BACKOFF_FACTORS[int(factor_idx[iv])]
                vertices_new[iv, 1] = vertices_orig[iv, 1] + desired_delta[iv] * f
                changed = True
        if not changed:
            break

    n_after_t, a_after_t = _face_normals_and_areas(vertices_new, faces[touch_faces])
    dots_t = np.sum(normals_orig[touch_faces] * n_after_t, axis=1)
    flipped_faces = int(np.count_nonzero(dots_t <= 0.0))
    new_degen_faces = int(
        np.count_nonzero((a_after_t <= 1e-12) & (areas_orig[touch_faces] > 1e-12))
    )
    disps = np.abs(vertices_new[moved_verts, 1] - vertices_orig[moved_verts, 1])
    moved_count = int(np.count_nonzero(disps > 0))
    backoff_verts = int(np.count_nonzero(factor_idx[moved_verts] > 0))
    rolled_back_verts = int(np.count_nonzero(factor_idx[moved_verts] == max_step_idx))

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
    restored = vertices_new[:, restore] + origin
    return mesh_from_arrays(restored, faces), claimed
