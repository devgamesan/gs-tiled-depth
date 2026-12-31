"""Automatic straight-flight stair detection and mesh replacement (Issue #245)."""

from __future__ import annotations

import gc
from collections.abc import Callable
from typing import Any

import mapbox_earcut
import numpy as np
import trimesh
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

from .console import log as log_message
from .mesh_topology import (
    _FACE_BATCH_SIZE,
    _face_adjacency_pairs,
    _FaceProtection,
    edge_topology_counts,
)

DEFAULT_STAIR_REPLACEMENT_SETTINGS: dict[str, float | int] = {
    "tread_max_tilt_degrees": 22.0,
    "min_tread_area": 0.04,
    "max_tread_area": 8.0,
    "min_tread_width": 0.35,
    "min_tread_depth": 0.08,
    "max_floor_like_dim": 0.70,
    "layer_split_span": 0.08,
    "layer_bin_size": 0.01,
    "layer_band_half": 0.035,
    "layer_min_peak_sep": 0.07,
    "min_steps": 3,
    "min_rise": 0.09,
    "max_rise": 0.26,
    "min_mean_rise": 0.10,
    "max_mean_rise": 0.25,
    "max_rise_cv": 0.22,
    "max_rise_deviation": 0.05,
    "min_step_spacing": 0.15,
    "max_step_spacing": 0.55,
    "min_mean_run": 0.18,
    "max_mean_run": 0.48,
    "max_run_cv": 0.28,
    "min_lateral_overlap": 0.35,
    "max_direction_angle_degrees": 25.0,
    "max_lateral_drift": 0.20,
    "riser_min_support_ratio": 0.10,
    "riser_min_supported_fraction": 0.50,
    "headroom_min_height": 0.15,
    "headroom_max_height": 1.00,
    "headroom_max_coverage": 0.35,
    "max_residual_p95_voxels": 3.5,
    "max_residual_p95_min": 0.07,
    "waist_thickness_voxels": 3.5,
    "removal_tolerance_voxels": 3.5,
    "removal_tolerance_min": 0.07,
    "blend_max_delta_voxels": 2.0,
    "blend_width_voxels": 8.0,
    "semantic_obstacle_veto_known_frac": 0.40,
    "semantic_obstacle_veto_frac": 0.70,
    "semantic_obstacle_veto_stairs_max": 0.05,
}


def _merge_settings(settings: dict[str, Any] | None) -> dict[str, float | int]:
    merged = dict(DEFAULT_STAIR_REPLACEMENT_SETTINGS)
    if settings:
        for key, value in settings.items():
            if key in merged:
                merged[key] = value
    return merged


def _weighted_quantile(values: np.ndarray, weights: np.ndarray, q: float) -> float:
    if len(values) == 0:
        return 0.0
    if len(values) == 1:
        return float(values[0])
    order = np.argsort(values, kind="mergesort")
    v = values[order]
    w = np.maximum(weights[order], 0.0)
    total = float(w.sum())
    if total <= 0.0:
        return float(np.quantile(values, q))
    cdf = (np.cumsum(w) - 0.5 * w) / total
    return float(np.interp(q, cdf, v))


def _record_rejection(summary: dict[str, Any], reason: str, detail: dict[str, Any]) -> None:
    counts = summary["rejection_reasons"]
    counts[reason] = int(counts.get(reason, 0)) + 1
    summary["rejected_flights"].append({"reason": reason, **detail})


def _face_geometry_y_up(
    vertices: np.ndarray, faces: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute (centers, normals, areas) in batches."""
    n = len(faces)
    centers = np.empty((n, 3), dtype=np.float64)
    normals = np.empty((n, 3), dtype=np.float64)
    areas = np.empty(n, dtype=np.float64)
    for start in range(0, n, _FACE_BATCH_SIZE):
        stop = min(start + _FACE_BATCH_SIZE, n)
        tris = vertices[faces[start:stop]]
        cross = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
        twice = np.linalg.norm(cross, axis=1)
        areas[start:stop] = 0.5 * twice
        normals[start:stop] = np.divide(cross, np.maximum(twice[:, None], 1e-30))
        centers[start:stop] = tris.mean(axis=1)
    return centers, normals, areas


def _connected_face_components(
    faces: np.ndarray, face_indices: np.ndarray, vertex_count: int
) -> list[np.ndarray]:
    if len(face_indices) == 0:
        return []
    pairs = _face_adjacency_pairs(faces[face_indices], vertex_count)
    if len(pairs) == 0:
        return [np.array([fi], dtype=np.int64) for fi in face_indices]
    graph = csr_matrix(
        (np.ones(len(pairs), dtype=np.uint8), (pairs[:, 0], pairs[:, 1])),
        shape=(len(face_indices), len(face_indices)),
    )
    n_comp, labels = connected_components(graph, directed=False)
    order = np.argsort(labels, kind="stable")
    counts = np.bincount(labels, minlength=n_comp)
    bounds = np.r_[0, np.cumsum(counts)]
    return [face_indices[order[bounds[i] : bounds[i + 1]]] for i in range(n_comp)]


def _split_component_by_height(
    comp_faces: np.ndarray,
    centers: np.ndarray,
    areas: np.ndarray,
    faces: np.ndarray,
    vertex_count: int,
    cfg: dict[str, float | int],
) -> list[np.ndarray]:
    ys = centers[comp_faces, 1]
    if float(ys.max() - ys.min()) <= float(cfg["layer_split_span"]):
        return [comp_faces]
    bin_size = float(cfg["layer_bin_size"])
    band_half = float(cfg["layer_band_half"])
    min_sep = float(cfg["layer_min_peak_sep"])
    min_area = float(cfg["min_tread_area"])

    lo = float(np.floor(ys.min() / bin_size) * bin_size) - 2 * bin_size
    hi = float(np.ceil(ys.max() / bin_size) * bin_size) + 3 * bin_size
    bins = np.arange(lo, hi, bin_size)
    if len(bins) < 4:
        return [comp_faces]
    w = areas[comp_faces]
    hist, edges = np.histogram(ys, bins=bins, weights=w)
    # Lightweight 3-tap smoothing matches mesh_plane_flattening histogram peaks.
    scores = np.convolve(hist.astype(np.float64), np.array([0.25, 0.5, 0.25]), mode="same")
    padded = np.pad(scores, (1, 1))
    peak_idx = np.flatnonzero(
        (padded[1:-1] >= padded[:-2]) & (padded[1:-1] >= padded[2:]) & (scores > 0.0)
    )
    if len(peak_idx) == 0:
        return [comp_faces]
    peak_centers = 0.5 * (edges[:-1] + edges[1:])
    selected: list[float] = []
    for idx in peak_idx[np.argsort(scores[peak_idx])[::-1]]:
        yc = float(peak_centers[idx])
        if all(abs(yc - s) >= min_sep for s in selected):
            selected.append(yc)
    selected.sort()

    layers: list[np.ndarray] = []
    claimed = np.zeros(len(comp_faces), dtype=bool)
    for yc in selected:
        mask = (~claimed) & (np.abs(ys - yc) <= band_half)
        if not np.any(mask):
            continue
        if float(w[mask].sum()) < min_area:
            continue
        claimed[mask] = True
        sub_ids = comp_faces[mask]
        sub_comps = _connected_face_components(faces, sub_ids, vertex_count)
        for sc in sub_comps:
            if float(areas[sc].sum()) >= min_area:
                layers.append(sc)
    return layers


def _strip_from_faces(
    strip_faces: np.ndarray,
    centers: np.ndarray,
    areas: np.ndarray,
    voxel_size: float,
    cfg: dict[str, float | int],
) -> dict[str, Any] | None:
    area = float(areas[strip_faces].sum())
    if area < float(cfg["min_tread_area"]) or area > float(cfg["max_tread_area"]):
        return None
    pts = centers[strip_faces]
    w = areas[strip_faces]
    y_med = _weighted_quantile(pts[:, 1], w, 0.5)
    y_res = np.abs(pts[:, 1] - y_med)
    res_p95 = _weighted_quantile(y_res, w, 0.95)
    if res_p95 > max(3.0 * voxel_size, 0.06):
        return None

    xz = pts[:, [0, 2]]
    cx = float(np.average(xz[:, 0], weights=w))
    cz = float(np.average(xz[:, 1], weights=w))
    rel = xz - np.array([cx, cz])
    w_norm = w / max(float(w.sum()), 1e-30)
    cov = (rel * w_norm[:, None]).T @ rel
    eigvals, eigvecs = np.linalg.eigh(cov)
    # Largest eigenvector is width_axis for wide treads.
    width_axis = eigvecs[:, 1]
    depth_axis = np.array([-width_axis[1], width_axis[0]])
    proj_w = rel @ width_axis
    proj_d = rel @ depth_axis
    w_lo = _weighted_quantile(proj_w, w, 0.01)
    w_hi = _weighted_quantile(proj_w, w, 0.99)
    d_lo = _weighted_quantile(proj_d, w, 0.01)
    d_hi = _weighted_quantile(proj_d, w, 0.99)
    width = max(0.0, w_hi - w_lo)
    depth = max(0.0, d_hi - d_lo)

    if width < float(cfg["min_tread_width"]) or depth < float(cfg["min_tread_depth"]):
        return None
    max_floor_dim = float(cfg["max_floor_like_dim"])
    if width > max_floor_dim and depth > max_floor_dim:
        return None

    return {
        "faces": strip_faces,
        "area": area,
        "y": y_med,
        "cx": cx,
        "cz": cz,
        "xz": np.array([cx, cz], dtype=np.float64),
        "pts_xz": xz,
        "weights": w,
        "width_axis": width_axis,
        "depth_axis": depth_axis,
        "width": width,
        "depth": depth,
        "res_p95": res_p95,
    }


def _lateral_overlap_ratio(a: dict[str, Any], b: dict[str, Any], v_dir: np.ndarray) -> float:
    pa = a["pts_xz"] @ v_dir
    pb = b["pts_xz"] @ v_dir
    wa = a["weights"]
    wb = b["weights"]
    a0 = _weighted_quantile(pa, wa, 0.02)
    a1 = _weighted_quantile(pa, wa, 0.98)
    b0 = _weighted_quantile(pb, wb, 0.02)
    b1 = _weighted_quantile(pb, wb, 0.98)
    overlap = min(a1, b1) - max(a0, b0)
    min_span = min(a1 - a0, b1 - b0)
    if min_span <= 1e-6 or overlap <= 0.0:
        return 0.0
    return float(overlap / min_span)


def _merge_step_fragments(
    strips: list[dict[str, Any]],
    cfg: dict[str, float | int],
) -> list[dict[str, Any]]:
    """Merge coplanar side-by-side fragments belonging to the same tread step."""
    if len(strips) < 2:
        return strips
    n = len(strips)
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i in range(n):
        a = strips[i]
        for j in range(i + 1, n):
            b = strips[j]
            if abs(a["y"] - b["y"]) > 0.04:
                continue
            # Require similar orientation if both are elongated.
            if (
                a["width"] / max(a["depth"], 1e-6) >= 1.8
                and b["width"] / max(b["depth"], 1e-6) >= 1.8
            ):
                if abs(float(a["width_axis"] @ b["width_axis"])) < np.cos(np.deg2rad(25.0)):
                    continue
            d_axis = a["depth_axis"]
            w_axis = a["width_axis"]
            delta = b["xz"] - a["xz"]
            if abs(float(delta @ d_axis)) > 0.12:
                continue
            gap_w = abs(float(delta @ w_axis)) - 0.5 * (a["width"] + b["width"])
            if gap_w > 1.2:
                continue
            ri, rj = find(i), find(j)
            if ri != rj:
                parent[rj] = ri

    groups: dict[int, list[int]] = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(i)
    if len(groups) == n:
        return strips

    merged: list[dict[str, Any]] = []
    for ids in groups.values():
        if len(ids) == 1:
            merged.append(strips[ids[0]])
            continue
        all_faces = np.concatenate([strips[k]["faces"] for k in ids])
        all_xz = np.vstack([strips[k]["pts_xz"] for k in ids])
        all_w = np.concatenate([strips[k]["weights"] for k in ids])
        area = float(sum(strips[k]["area"] for k in ids))
        y_med = float(
            np.average([strips[k]["y"] for k in ids], weights=[strips[k]["area"] for k in ids])
        )
        cx = float(np.average(all_xz[:, 0], weights=all_w))
        cz = float(np.average(all_xz[:, 1], weights=all_w))
        rel = all_xz - np.array([cx, cz])
        w_norm = all_w / max(float(all_w.sum()), 1e-30)
        cov = (rel * w_norm[:, None]).T @ rel
        _, eigvecs = np.linalg.eigh(cov)
        width_axis = eigvecs[:, 1]
        depth_axis = np.array([-width_axis[1], width_axis[0]])
        width = max(
            0.0,
            _weighted_quantile(rel @ width_axis, all_w, 0.99)
            - _weighted_quantile(rel @ width_axis, all_w, 0.01),
        )
        depth = max(
            0.0,
            _weighted_quantile(rel @ depth_axis, all_w, 0.99)
            - _weighted_quantile(rel @ depth_axis, all_w, 0.01),
        )
        merged.append(
            {
                "faces": all_faces,
                "area": area,
                "y": y_med,
                "cx": cx,
                "cz": cz,
                "xz": np.array([cx, cz], dtype=np.float64),
                "pts_xz": all_xz,
                "weights": all_w,
                "width_axis": width_axis,
                "depth_axis": depth_axis,
                "width": width,
                "depth": depth,
                "res_p95": max(strips[k]["res_p95"] for k in ids),
            }
        )
    return merged


def _extract_straight_chains(
    strips: list[dict[str, Any]], cfg: dict[str, float | int]
) -> list[list[int]]:
    n = len(strips)
    if n < int(cfg["min_steps"]):
        return []
    min_rise = float(cfg["min_rise"])
    max_rise = float(cfg["max_rise"])
    min_spacing = float(cfg["min_step_spacing"])
    max_spacing = float(cfg["max_step_spacing"])
    min_overlap = float(cfg["min_lateral_overlap"])
    cos_dir = float(np.cos(np.deg2rad(float(cfg["max_direction_angle_degrees"]))))
    cos_perp = float(np.cos(np.deg2rad(35.0)))
    min_steps = int(cfg["min_steps"])

    order = sorted(range(n), key=lambda k: strips[k]["y"])
    adj: list[list[tuple[int, np.ndarray, float, float]]] = [[] for _ in range(n)]
    for oi in range(len(order)):
        i = order[oi]
        si = strips[i]
        for oj in range(oi + 1, len(order)):
            j = order[oj]
            sj = strips[j]
            dy = sj["y"] - si["y"]
            if dy < min_rise:
                continue
            if dy > max_rise:
                break
            d_xz = sj["xz"] - si["xz"]
            dist = float(np.linalg.norm(d_xz))
            if dist < min_spacing or dist > max_spacing * 1.8:
                continue
            # Prefer strip's depth_axis for wide treads so partial lateral occlusion
            # (e.g., handrail shadow shifting a step centroid) does not bend the run direction.
            u_cand: np.ndarray | None = None
            if si["width"] / max(si["depth"], 1e-6) >= 1.5:
                d_ax = si["depth_axis"]
                if float(d_xz @ d_ax) < 0:
                    d_ax = -d_ax
                u_cand = d_ax
            elif sj["width"] / max(sj["depth"], 1e-6) >= 1.5:
                d_ax = sj["depth_axis"]
                if float(d_xz @ d_ax) < 0:
                    d_ax = -d_ax
                u_cand = d_ax
            u_dir = u_cand if u_cand is not None else (d_xz / dist)
            run_along = float(d_xz @ u_dir)
            if run_along < min_spacing or run_along > max_spacing:
                continue
            v_dir = np.array([-u_dir[1], u_dir[0]])
            if si["width"] / max(si["depth"], 1e-6) >= 1.5:
                if abs(float(si["width_axis"] @ v_dir)) < cos_perp:
                    continue
            if sj["width"] / max(sj["depth"], 1e-6) >= 1.5:
                if abs(float(sj["width_axis"] @ v_dir)) < cos_perp:
                    continue
            if _lateral_overlap_ratio(si, sj, v_dir) < min_overlap:
                continue
            adj[i].append((j, u_dir, dy, run_along))

    # Build candidate straight chains starting from every directed edge.
    candidate_chains: list[list[int]] = []
    for start in order:
        for nxt, u0, dy0, dist0 in adj[start]:
            chain = [start, nxt]
            u_sum = u0.copy()
            rises = [dy0]
            dists = [dist0]
            cur = nxt
            while True:
                u_ref = u_sum / max(float(np.linalg.norm(u_sum)), 1e-12)
                mean_r = float(np.mean(rises))
                mean_d = float(np.mean(dists))
                best_choice: tuple[float, int, np.ndarray, float, float] | None = None
                for cand, u_c, dy_c, dist_c in adj[cur]:
                    if float(u_c @ u_ref) < cos_dir:
                        continue
                    score = (
                        abs(dy_c - mean_r) / 0.05
                        + abs(dist_c - mean_d) / 0.08
                        + (1.0 - float(u_c @ u_ref)) * 5.0
                    )
                    if best_choice is None or score < best_choice[0]:
                        best_choice = (score, cand, u_c, dy_c, dist_c)
                if best_choice is None:
                    break
                _, cand, u_c, dy_c, dist_c = best_choice
                chain.append(cand)
                u_sum += u_c
                rises.append(dy_c)
                dists.append(dist_c)
                cur = cand
            if len(chain) >= min_steps:
                candidate_chains.append(chain)

    # Greedily select longest (tie-broken by total area) node-disjoint chains.
    candidate_chains.sort(
        key=lambda ch: (len(ch), sum(strips[k]["area"] for k in ch)),
        reverse=True,
    )
    used: set[int] = set()
    selected: list[list[int]] = []
    for ch in candidate_chains:
        if any(k in used for k in ch):
            continue
        selected.append(ch)
        used.update(ch)
    return selected


def _build_stair_patch(
    u_edges: np.ndarray,
    tread_y: np.ndarray,
    y_base: float,
    v_min: float,
    v_max: float,
    waist_thickness: float,
    u_hat: np.ndarray,
    v_hat: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Build a closed, watertight, outward-facing straight-flight stair mesh in Y-up frame."""
    n_steps = len(tread_y)
    # 2D profile in (u, y): strictly simple, non-self-intersecting polygon.
    profile: list[tuple[float, float]] = [(float(u_edges[0]), float(y_base))]
    for k in range(n_steps):
        profile.append((float(u_edges[k]), float(tread_y[k])))
        profile.append((float(u_edges[k + 1]), float(tread_y[k])))

    u_start = float(u_edges[0])
    u_end = float(u_edges[-1])
    y_top = float(tread_y[-1])
    slope = (y_top - y_base) / max(u_end - u_start, 1e-6)

    # Ensure sloped soffit stays at least waist_thickness below every inner corner (u_k, y_{k-1}).
    drop = float(waist_thickness)
    for k in range(1, n_steps):
        y_line_k = y_base + slope * (float(u_edges[k]) - u_start)
        drop = max(drop, y_line_k - (float(tread_y[k - 1]) - waist_thickness))

    y_soffit_end = max(float(y_base), float(y_base + slope * (u_end - u_start) - drop))
    if y_soffit_end <= y_base + 1e-4:
        profile.append((u_end, float(y_base)))
    else:
        profile.append((u_end, y_soffit_end))
        u_kink = u_start + drop / max(slope, 1e-6)
        if u_start + 1e-4 < u_kink < u_end - 1e-4:
            profile.append((float(u_kink), float(y_base)))

    ring_2d = np.asarray(profile, dtype=np.float64)
    # Ensure CCW winding in (u, y).
    signed_area = 0.5 * float(
        np.sum(
            ring_2d[:, 0] * np.roll(ring_2d[:, 1], -1) - np.roll(ring_2d[:, 0], -1) * ring_2d[:, 1]
        )
    )
    if signed_area < 0.0:
        ring_2d = ring_2d[::-1].copy()

    cap_tris = mapbox_earcut.triangulate_float64(ring_2d, np.array([len(ring_2d)], dtype=np.uint32))
    cap_faces = np.asarray(cap_tris, dtype=np.int64).reshape(-1, 3)

    m = len(ring_2d)
    u_vals = ring_2d[:, 0]
    y_vals = ring_2d[:, 1]
    base_xz = u_vals[:, None] * u_hat[None, :]
    left_xz = base_xz + v_min * v_hat[None, :]
    right_xz = base_xz + v_max * v_hat[None, :]
    left_verts = np.column_stack((left_xz[:, 0], y_vals, left_xz[:, 1]))
    right_verts = np.column_stack((right_xz[:, 0], y_vals, right_xz[:, 1]))
    verts = np.vstack((left_verts, right_verts))

    face_parts: list[np.ndarray] = []
    # Side cheeks (v_min and v_max).
    face_parts.append(cap_faces[:, [0, 2, 1]])
    face_parts.append(cap_faces + m)
    # Extruded strip around the polygon perimeter.
    idx = np.arange(m, dtype=np.int64)
    nxt = (idx + 1) % m
    f_strip_1 = np.column_stack((idx, nxt, m + nxt))
    f_strip_2 = np.column_stack((idx, m + nxt, m + idx))
    face_parts.append(f_strip_1)
    face_parts.append(f_strip_2)
    faces = np.vstack(face_parts)

    # Orient strictly outward via signed volume.
    v0 = verts[faces[:, 0]]
    v1 = verts[faces[:, 1]]
    v2 = verts[faces[:, 2]]
    signed_vol = float(np.sum(np.einsum("ij,ij->i", v0, np.cross(v1, v2))) / 6.0)
    if signed_vol < 0.0:
        faces = faces[:, [0, 2, 1]].copy()
    return verts, faces


def _soffit_height_at(
    u: np.ndarray,
    u_start: float,
    u_end: float,
    y_base: float,
    y_top: float,
    u_edges: np.ndarray,
    tread_y: np.ndarray,
    waist_thickness: float,
) -> np.ndarray:
    slope = (y_top - y_base) / max(u_end - u_start, 1e-6)
    drop = float(waist_thickness)
    for k in range(1, len(tread_y)):
        y_line_k = y_base + slope * (float(u_edges[k]) - u_start)
        drop = max(drop, y_line_k - (float(tread_y[k - 1]) - waist_thickness))
    return np.maximum(y_base, y_base + slope * (u - u_start) - drop)


def _step_profile_height_at(u: np.ndarray, u_edges: np.ndarray, tread_y: np.ndarray) -> np.ndarray:
    idx = np.searchsorted(u_edges, u, side="right") - 1
    idx = np.clip(idx, 0, len(tread_y) - 1)
    return tread_y[idx]


def _blend_seam_vertices(
    vertices: np.ndarray,
    kept_faces: np.ndarray,
    flight_records: list[dict[str, Any]],
    blend_width: float,
    blend_max_delta: float,
    *,
    in_place: bool = False,
    moved_vertices_out: list[np.ndarray] | None = None,
) -> tuple[np.ndarray, int, int]:
    """Tuck retained boundary vertices slightly below stair entry/exit planes."""
    if not len(kept_faces) or not flight_records:
        return vertices, 0, 0
    n_verts = len(vertices)

    # Exact per-flight rotated corner bounds avoid any sign mistake on negative u_hat/v_hat.
    xs_lo: list[float] = []
    xs_hi: list[float] = []
    zs_lo: list[float] = []
    zs_hi: list[float] = []
    ys_lo: list[float] = []
    ys_hi: list[float] = []
    for rec in flight_records:
        u_hat = rec["u_hat"]
        v_hat = rec["v_hat"]
        for u_val in (rec["u_edges"][0], rec["u_edges"][-1]):
            for v_val in (rec["v_min"] - blend_width, rec["v_max"] + blend_width):
                px = float(u_val * u_hat[0] + v_val * v_hat[0])
                pz = float(u_val * u_hat[1] + v_val * v_hat[1])
                xs_lo.append(px - blend_width)
                xs_hi.append(px + blend_width)
                zs_lo.append(pz - blend_width)
                zs_hi.append(pz + blend_width)
        ys_lo.append(float(rec["y_base"]) - blend_max_delta)
        ys_hi.append(float(rec["tread_y"][-1]) + blend_max_delta)
        ys_lo.append(float(rec["tread_y"][-1]) - blend_max_delta)
        ys_hi.append(float(rec["y_base"]) + blend_max_delta)
    seam_x0, seam_x1 = min(xs_lo), max(xs_hi)
    seam_z0, seam_z1 = min(zs_lo), max(zs_hi)
    seam_y0, seam_y1 = min(ys_lo), max(ys_hi)

    seam_cand_mask = np.zeros(n_verts, dtype=bool)
    any_cand = False
    for start in range(0, n_verts, _FACE_BATCH_SIZE):
        stop = min(start + _FACE_BATCH_SIZE, n_verts)
        chunk = vertices[start:stop]
        m = (
            (chunk[:, 0] >= seam_x0)
            & (chunk[:, 0] <= seam_x1)
            & (chunk[:, 1] >= seam_y0)
            & (chunk[:, 1] <= seam_y1)
            & (chunk[:, 2] >= seam_z0)
            & (chunk[:, 2] <= seam_z1)
        )
        if np.any(m):
            seam_cand_mask[start:stop] = m
            any_cand = True
    if not any_cand:
        return vertices, 0, 0

    # Collect faces incident to candidate vertices; every edge touching a
    # candidate vertex appears in this subset, so boundary classification on
    # candidate vertices is exact.
    cand_face_chunks: list[np.ndarray] = []
    for start in range(0, len(kept_faces), _FACE_BATCH_SIZE):
        stop = min(start + _FACE_BATCH_SIZE, len(kept_faces))
        hit = np.flatnonzero(seam_cand_mask[kept_faces[start:stop]].any(axis=1))
        if len(hit):
            cand_face_chunks.append(hit + start)
    if not cand_face_chunks:
        return vertices, 0, 0
    cand_face_ids = np.concatenate(cand_face_chunks)
    cand_faces = kept_faces[cand_face_ids]

    edge_pairs = np.vstack([cand_faces[:, [0, 1]], cand_faces[:, [1, 2]], cand_faces[:, [2, 0]]])
    edge_pairs.sort(axis=1)
    order = np.lexsort((edge_pairs[:, 1], edge_pairs[:, 0]))
    sorted_e = edge_pairs[order]
    same_prev = np.zeros(len(sorted_e), dtype=bool)
    same_prev[1:] = np.all(sorted_e[1:] == sorted_e[:-1], axis=1)
    same_next = np.zeros(len(sorted_e), dtype=bool)
    same_next[:-1] = np.all(sorted_e[:-1] == sorted_e[1:], axis=1)
    boundary_edges = sorted_e[~same_prev & ~same_next]
    if len(boundary_edges) == 0:
        return vertices, 0, 0
    b_verts = np.unique(boundary_edges.ravel())
    b_ids = b_verts[seam_cand_mask[b_verts]]
    del seam_cand_mask, edge_pairs, order, sorted_e, same_prev, same_next, boundary_edges
    if len(b_ids) == 0:
        return vertices, 0, 0

    b_pts = vertices[b_ids]
    proposed_w = np.zeros(len(b_ids), dtype=np.float64)
    target_sum = np.zeros(len(b_ids), dtype=np.float64)

    for rec in flight_records:
        u_hat = rec["u_hat"]
        v_hat = rec["v_hat"]
        u0 = rec["u_edges"][0]
        u1 = rec["u_edges"][-1]
        v0 = rec["v_min"]
        v1 = rec["v_max"]
        y_bot = rec["y_base"]
        y_top = rec["tread_y"][-1]

        b_xz = b_pts[:, [0, 2]]
        bu = b_xz @ u_hat
        bv = b_xz @ v_hat
        in_v = (bv >= v0 - blend_width) & (bv <= v1 + blend_width)
        if not np.any(in_v):
            continue

        # Bottom floor seam near u0
        dist_bot = np.abs(bu - u0)
        m_bot = in_v & (dist_bot <= blend_width) & (np.abs(b_pts[:, 1] - y_bot) <= blend_max_delta)
        if np.any(m_bot):
            w = 1.0 - dist_bot[m_bot] / max(blend_width, 1e-6)
            target_sum[m_bot] += w * (y_bot - 0.001)
            proposed_w[m_bot] += w

        # Top landing seam near u1
        dist_top = np.abs(bu - u1)
        m_top = in_v & (dist_top <= blend_width) & (np.abs(b_pts[:, 1] - y_top) <= blend_max_delta)
        if np.any(m_top):
            w = 1.0 - dist_top[m_top] / max(blend_width, 1e-6)
            target_sum[m_top] += w * (y_top - 0.001)
            proposed_w[m_top] += w

    active = proposed_w > 0.0
    if not np.any(active):
        return vertices, 0, 0
    active_ids = b_ids[active]
    orig_active_y = b_pts[active, 1].copy()
    blend_alpha = np.clip(proposed_w[active], 0.0, 1.0)
    desired_y = (1.0 - blend_alpha) * orig_active_y + blend_alpha * (
        target_sum[active] / proposed_w[active]
    )
    delta_y = np.clip(desired_y - orig_active_y, -blend_max_delta, blend_max_delta)
    moved_local = np.abs(delta_y) > 1e-6
    if not np.any(moved_local):
        return vertices, 0, 0
    moved_vids = active_ids[moved_local]

    # Map candidate face vertices against moved_vids without allocating full-mesh arrays.
    touch_local = np.isin(cand_faces, moved_vids).any(axis=1)
    if not np.any(touch_local):
        return vertices, 0, 0
    touch_faces = cand_faces[touch_local]
    orig_tris = vertices[touch_faces].copy()

    out = vertices if in_place else vertices.copy()
    out[moved_vids, 1] = orig_active_y[moved_local] + delta_y[moved_local]

    n_orig = np.cross(orig_tris[:, 1] - orig_tris[:, 0], orig_tris[:, 2] - orig_tris[:, 0])
    a_orig = np.linalg.norm(n_orig, axis=1)
    rollbacks = 0
    moved_pos = {int(v): i for i, v in enumerate(active_ids.tolist())}
    while True:
        new_tris = out[touch_faces]
        n_new = np.cross(new_tris[:, 1] - new_tris[:, 0], new_tris[:, 2] - new_tris[:, 0])
        a_new = np.linalg.norm(n_new, axis=1)
        dots = np.sum(n_orig * n_new, axis=1)
        bad = (a_orig > 1e-12) & ((a_new <= 1e-12) | (dots <= 0.05 * a_orig * a_new))
        if not np.any(bad):
            break
        bad_verts = np.unique(touch_faces[bad].ravel())
        reverted = 0
        for vi in bad_verts.tolist():
            pos = moved_pos.get(vi)
            if pos is not None and moved_local[pos]:
                out[vi, 1] = orig_active_y[pos]
                moved_local[pos] = False
                reverted += 1
        if reverted == 0:
            break
        rollbacks += reverted
    final_moved_ids = active_ids[moved_local]
    if moved_vertices_out is not None and len(final_moved_ids):
        moved_vertices_out.append(final_moved_ids)
    return out, int(len(final_moved_ids)), rollbacks


def _extract_stair_chains(
    vertices: np.ndarray,
    faces: np.ndarray,
    centers: np.ndarray,
    normals: np.ndarray,
    areas: np.ndarray,
    obstacle_mask: np.ndarray,
    voxel_size: float,
    cfg: dict[str, float | int],
    log: Callable[[str], None],
) -> tuple[list[dict[str, Any]], list[list[int]]]:
    """Extract upward tread strips and link them into straight staircase chains."""
    cos_tread = float(np.cos(np.deg2rad(float(cfg["tread_max_tilt_degrees"]))))
    tread_cand = np.flatnonzero((normals[:, 1] >= cos_tread) & (areas > 1e-10) & ~obstacle_mask)
    if len(tread_cand) == 0:
        log("[stair_replace] no upward horizontal candidate faces found")
        return [], []

    raw_comps = _connected_face_components(faces, tread_cand, len(vertices))
    min_tread_area = float(cfg["min_tread_area"])
    strips: list[dict[str, Any]] = []
    for comp in raw_comps:
        if float(areas[comp].sum()) < min_tread_area:
            continue
        for layer in _split_component_by_height(comp, centers, areas, faces, len(vertices), cfg):
            strip = _strip_from_faces(layer, centers, areas, voxel_size, cfg)
            if strip is not None:
                strips.append(strip)

    strips = _merge_step_fragments(strips, cfg)
    log(f"[stair_replace] candidate tread strips={len(strips)}")
    if len(strips) < int(cfg["min_steps"]):
        return strips, []

    chains = _extract_straight_chains(strips, cfg)
    log(f"[stair_replace] candidate straight chains={len(chains)}")
    return strips, chains


def _fit_and_validate_chain(
    chain_idx: int,
    step_strips: list[dict[str, Any]],
    vertices: np.ndarray,
    faces: np.ndarray,
    centers: np.ndarray,
    areas: np.ndarray,
    *,
    vert_centers: np.ndarray,
    vert_normals: np.ndarray,
    vert_areas: np.ndarray,
    horiz_centers: np.ndarray,
    horiz_areas: np.ndarray,
    obstacle_mask: np.ndarray,
    remove_mask: np.ndarray,
    before_nm: int,
    voxel_size: float,
    removal_tol: float,
    waist_thickness: float,
    max_res_p95: float,
    cfg: dict[str, float | int],
    use_semantic: bool,
    sem_labels: np.ndarray | None,
    sem_confs: np.ndarray | None,
    sem_views: np.ndarray | None,
    sem_min_conf: float,
    sem_min_views: int,
    summary: dict[str, Any],
    log: Callable[[str], None],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any], dict[str, Any]] | None:
    """Fit geometry, validate gates, compute cutout, and build closed patch for one chain."""
    n_steps = len(step_strips)
    step_y_raw = np.array([s["y"] for s in step_strips], dtype=np.float64)
    step_xz = np.array([s["xz"] for s in step_strips], dtype=np.float64)

    # Estimate flight run direction via least-squares line through step centroids,
    # refined with area-weighted wide-strip depth axes for occlusion invariance.
    k_idx = np.arange(n_steps, dtype=np.float64)
    k_centered = k_idx - k_idx.mean()
    xz_centered = step_xz - step_xz.mean(axis=0)
    run_vec = (k_centered[:, None] * xz_centered).sum(axis=0)
    run_norm = float(np.linalg.norm(run_vec))
    if run_norm <= 1e-6:
        _record_rejection(summary, "degenerate_direction", {"chain": chain_idx, "steps": n_steps})
        log(f"[stair_replace] chain {chain_idx} rejected: degenerate_direction")
        return None
    u_hat = run_vec / run_norm
    wide_axes = []
    wide_weights = []
    for st in step_strips:
        if st["width"] / max(st["depth"], 1e-6) >= 2.0:
            d_ax = st["depth_axis"]
            if float(d_ax @ u_hat) < 0:
                d_ax = -d_ax
            wide_axes.append(d_ax)
            wide_weights.append(st["area"])
    if len(wide_axes) >= 2:
        avg_ax = np.average(np.asarray(wide_axes), axis=0, weights=np.asarray(wide_weights))
        if float(np.linalg.norm(avg_ax)) > 1e-6:
            u_hat = avg_ax / float(np.linalg.norm(avg_ax))
    v_hat = np.array([-u_hat[1], u_hat[0]], dtype=np.float64)

    # Fit per-step tread height, nosing u, back u, and width [v_lo, v_hi].
    u_fronts = np.empty(n_steps, dtype=np.float64)
    u_backs = np.empty(n_steps, dtype=np.float64)
    v_los = np.empty(n_steps, dtype=np.float64)
    v_his = np.empty(n_steps, dtype=np.float64)
    v_centers = np.empty(n_steps, dtype=np.float64)
    tread_y = np.empty(n_steps, dtype=np.float64)
    res_list: list[np.ndarray] = []
    all_tread_faces: list[np.ndarray] = []

    for s_i, st in enumerate(step_strips):
        sf = st["faces"]
        step_v_ids = np.unique(faces[sf].ravel())
        step_v_xz = vertices[step_v_ids][:, [0, 2]]
        vu = step_v_xz @ u_hat
        vv = step_v_xz @ v_hat
        u_fronts[s_i] = float(np.quantile(vu, 0.01))
        u_backs[s_i] = float(np.quantile(vu, 0.99))
        v_los[s_i] = float(np.quantile(vv, 0.01))
        v_his[s_i] = float(np.quantile(vv, 0.99))
        v_centers[s_i] = 0.5 * (v_los[s_i] + v_his[s_i])
        tread_y[s_i] = st["y"]
        all_tread_faces.append(sf)
        res_list.append(np.abs(centers[sf, 1] - tread_y[s_i]))

    rises = np.diff(tread_y)
    mean_rise = float(np.mean(rises))
    std_rise = float(np.std(rises))
    max_rise_dev = float(np.max(np.abs(rises - mean_rise)))

    if not (float(cfg["min_mean_rise"]) <= mean_rise <= float(cfg["max_mean_rise"])):
        _record_rejection(
            summary, "rise_out_of_range", {"chain": chain_idx, "mean_rise": mean_rise}
        )
        log(f"[stair_replace] chain {chain_idx} rejected: rise_out_of_range ({mean_rise:.3f})")
        return None
    if std_rise / max(mean_rise, 1e-6) > float(cfg["max_rise_cv"]) or max_rise_dev > float(
        cfg["max_rise_deviation"]
    ):
        _record_rejection(
            summary,
            "rise_irregular",
            {"chain": chain_idx, "mean_rise": mean_rise, "std_rise": std_rise},
        )
        log(
            f"[stair_replace] chain {chain_idx} rejected: rise_irregular "
            f"(mean={mean_rise:.3f}, std={std_rise:.3f})"
        )
        return None

    runs = np.diff(u_fronts)
    mean_run = float(np.mean(runs))
    std_run = float(np.std(runs))
    if not (float(cfg["min_mean_run"]) <= mean_run <= float(cfg["max_mean_run"])):
        _record_rejection(summary, "run_out_of_range", {"chain": chain_idx, "mean_run": mean_run})
        log(f"[stair_replace] chain {chain_idx} rejected: run_out_of_range ({mean_run:.3f})")
        return None
    if std_run / max(mean_run, 1e-6) > float(cfg["max_run_cv"]):
        _record_rejection(
            summary,
            "run_irregular",
            {"chain": chain_idx, "mean_run": mean_run, "std_run": std_run},
        )
        log(
            f"[stair_replace] chain {chain_idx} rejected: run_irregular "
            f"(mean={mean_run:.3f}, std={std_run:.3f})"
        )
        return None

    v_min = float(np.median(v_los))
    v_max = float(np.median(v_his))
    width = v_max - v_min
    if width < float(cfg["min_tread_width"]):
        _record_rejection(summary, "width_too_narrow", {"chain": chain_idx, "width": width})
        return None
    # Occlusion-invariant lateral alignment: require every step to stay inside the
    # flight width corridor and overlap it significantly (ignoring centroid shift when
    # one side of a tread is partially occluded).
    overlaps = np.minimum(v_his, v_max) - np.maximum(v_los, v_min)
    step_spans = np.maximum(v_his - v_los, 1e-6)
    min_step_overlap = float(np.min(overlaps / step_spans))
    out_of_corridor = float(np.max(np.maximum(v_min - v_los, v_his - v_max)))
    if min_step_overlap < 0.50 or out_of_corridor > max(
        float(cfg["max_lateral_drift"]), 0.15 * width
    ):
        _record_rejection(
            summary,
            "lateral_drift",
            {
                "chain": chain_idx,
                "min_overlap": min_step_overlap,
                "out_of_corridor": out_of_corridor,
            },
        )
        log(
            f"[stair_replace] chain {chain_idx} rejected: lateral_drift "
            f"(overlap={min_step_overlap:.2f}, out={out_of_corridor:.3f})"
        )
        return None

    # Plane residual check.
    all_res = np.concatenate(res_list)
    all_tf = np.concatenate(all_tread_faces)
    all_tw = areas[all_tf]
    res_p50 = _weighted_quantile(all_res, all_tw, 0.5)
    res_p95 = _weighted_quantile(all_res, all_tw, 0.95)
    if res_p95 > max_res_p95:
        _record_rejection(summary, "residual_too_high", {"chain": chain_idx, "res_p95": res_p95})
        log(f"[stair_replace] chain {chain_idx} rejected: residual_too_high ({res_p95:.4f})")
        return None

    # Semantic obstacle veto (only when semantic labels are available).
    if use_semantic and sem_labels is not None and sem_confs is not None and sem_views is not None:
        from .semantic_inference import STAIRS_ID, semantic_breakdown

        t_mask = np.zeros(len(faces), dtype=bool)
        t_mask[all_tf] = True
        sem = semantic_breakdown(
            t_mask,
            areas,
            sem_labels,
            sem_confs,
            sem_views,
            sem_min_conf,
            sem_min_views,
            veto_stairs=True,
        )
        stairs_frac = float(
            areas[all_tf][
                (sem_labels[all_tf] == STAIRS_ID) & (sem_confs[all_tf] >= sem_min_conf)
            ].sum()
            / max(float(areas[all_tf].sum()), 1e-30)
        )
        if (
            sem["known_frac"] >= float(cfg["semantic_obstacle_veto_known_frac"])
            and sem["non_floor_frac_of_known"] >= float(cfg["semantic_obstacle_veto_frac"])
            and stairs_frac < float(cfg["semantic_obstacle_veto_stairs_max"])
        ):
            _record_rejection(
                summary,
                "semantic_obstacle_veto",
                {"chain": chain_idx, "non_floor_frac": sem["non_floor_frac_of_known"]},
            )
            log(f"[stair_replace] chain {chain_idx} rejected: semantic_obstacle_veto")
            return None

    # Build monotonic u_edges [u_0 .. u_N] using individual nosings refined by step ordering.
    u_edges = np.empty(n_steps + 1, dtype=np.float64)
    u_edges[:n_steps] = u_fronts
    for s_i in range(1, n_steps):
        if u_edges[s_i] <= u_edges[s_i - 1] + 0.08:
            u_edges[s_i] = u_edges[s_i - 1] + mean_run
    u_edges[n_steps] = max(float(u_backs[-1]), float(u_edges[n_steps - 1] + mean_run))

    # Estimate base elevation y_base (below step 0).
    y_base = float(tread_y[0] - mean_rise)

    # Riser support check: vertical faces facing -u_hat near each riser plane u_edges[k].
    riser_tol = max(0.06, 2.5 * voxel_size)
    vert_u = vert_centers[:, [0, 2]] @ u_hat if len(vert_centers) else np.empty(0)
    vert_v = vert_centers[:, [0, 2]] @ v_hat if len(vert_centers) else np.empty(0)
    vert_face_dot = -(vert_normals[:, [0, 2]] @ u_hat) if len(vert_centers) else np.empty(0)
    vert_in_v = (
        (vert_v >= v_min - voxel_size) & (vert_v <= v_max + voxel_size) & (vert_face_dot >= 0.25)
    )

    supported_steps = 0
    for s_i in range(n_steps):
        y_lo = y_base if s_i == 0 else float(tread_y[s_i - 1])
        y_hi = float(tread_y[s_i])
        nom_area = max(width * (y_hi - y_lo), 1e-6)
        m_riser = (
            vert_in_v
            & (np.abs(vert_u - u_edges[s_i]) <= riser_tol)
            & (vert_centers[:, 1] >= y_lo + 0.015)
            & (vert_centers[:, 1] <= y_hi - 0.015)
        )
        r_area = float(vert_areas[m_riser].sum()) if np.any(m_riser) else 0.0
        if r_area / nom_area >= float(cfg["riser_min_support_ratio"]):
            supported_steps += 1
    riser_support_ratio = supported_steps / max(n_steps, 1)
    if riser_support_ratio < float(cfg["riser_min_supported_fraction"]):
        _record_rejection(
            summary,
            "insufficient_riser_support",
            {"chain": chain_idx, "riser_support_ratio": riser_support_ratio},
        )
        log(
            f"[stair_replace] chain {chain_idx} rejected: insufficient_riser_support "
            f"({riser_support_ratio:.2f})"
        )
        return None

    # Headroom / shelf rejection check: overhead horizontal faces directly above treads.
    h_u = horiz_centers[:, [0, 2]] @ u_hat if len(horiz_centers) else np.empty(0)
    h_v = horiz_centers[:, [0, 2]] @ v_hat if len(horiz_centers) else np.empty(0)
    h_in_v = (h_v >= v_min + 0.02) & (h_v <= v_max - 0.02)
    h_min = float(cfg["headroom_min_height"])
    h_max = float(cfg["headroom_max_height"])
    blocked_area = 0.0
    total_tread_area = 0.0
    for s_i in range(n_steps):
        du = max(float(u_edges[s_i + 1] - u_edges[s_i]), 1e-6)
        total_tread_area += du * width
        m_over = (
            h_in_v
            & (h_u >= u_edges[s_i] + 0.02)
            & (h_u <= u_edges[s_i + 1] - 0.02)
            & (horiz_centers[:, 1] >= tread_y[s_i] + h_min)
            & (horiz_centers[:, 1] <= tread_y[s_i] + h_max)
        )
        if np.any(m_over):
            blocked_area += float(horiz_areas[m_over].sum())
    overhead_cov = blocked_area / max(total_tread_area, 1e-6)
    if overhead_cov >= float(cfg["headroom_max_coverage"]):
        _record_rejection(
            summary,
            "headroom_blocked",
            {"chain": chain_idx, "overhead_coverage": overhead_cov},
        )
        log(
            f"[stair_replace] chain {chain_idx} rejected: headroom_blocked "
            f"(coverage={overhead_cov:.2f})"
        )
        return None

    # Cutout mask: only faces strictly on the stair top surface or inside the stair waist,
    # never faces below the soffit (preserves under-stair clearance!).
    side_pad = 0.5 * voxel_size
    end_pad = 0.5 * voxel_size
    u_lo = float(u_edges[0]) - end_pad
    u_hi = float(u_edges[-1]) + end_pad
    v_lo = float(v_min) - side_pad
    v_hi = float(v_max) + side_pad
    env_chunks: list[np.ndarray] = []
    for start in range(0, len(centers), _FACE_BATCH_SIZE):
        stop = min(start + _FACE_BATCH_SIZE, len(centers))
        c_xz = centers[start:stop, [0, 2]]
        cu_b = c_xz @ u_hat
        cv_b = c_xz @ v_hat
        m_b = (
            (cu_b >= u_lo)
            & (cu_b <= u_hi)
            & (cv_b >= v_lo)
            & (cv_b <= v_hi)
            & ~remove_mask[start:stop]
        )
        if np.any(m_b):
            env_chunks.append(np.flatnonzero(m_b) + start)
    if not env_chunks:
        _record_rejection(summary, "empty_cutout", {"chain": chain_idx})
        return None
    env_ids = np.concatenate(env_chunks)
    eu = centers[env_ids][:, [0, 2]] @ u_hat
    ey = centers[env_ids, 1]
    y_top_at = _step_profile_height_at(eu, u_edges, tread_y)
    y_sof_at = _soffit_height_at(
        eu,
        float(u_edges[0]),
        float(u_edges[-1]),
        y_base,
        float(tread_y[-1]),
        u_edges,
        tread_y,
        waist_thickness,
    )
    # Keep faces strictly below soffit and high-confidence obstacles protruding above treads.
    on_stair = (ey >= y_sof_at - 0.5 * voxel_size) & (ey <= y_top_at + removal_tol)
    if use_semantic:
        on_stair &= ~(obstacle_mask[env_ids] & (ey > y_top_at + 0.5 * removal_tol))
    # Do not delete large surrounding floor/landing triangles whose centroid falls
    # inside the stair footprint while their vertices extend well outside it.
    if np.any(on_stair):
        vert_margin = 2.0 * voxel_size
        cand_tris = vertices[faces[env_ids[on_stair]]]
        tri_xz = cand_tris[:, :, [0, 2]]
        tri_u = tri_xz @ u_hat
        tri_v = tri_xz @ v_hat
        verts_inside = np.all(
            (tri_u >= u_lo - vert_margin)
            & (tri_u <= u_hi + vert_margin)
            & (tri_v >= v_lo - vert_margin)
            & (tri_v <= v_hi + vert_margin),
            axis=1,
        )
        on_stair_ids = np.flatnonzero(on_stair)
        on_stair[on_stair_ids[~verts_inside]] = False
    cand_remove = env_ids[on_stair]
    if len(cand_remove) == 0:
        _record_rejection(summary, "empty_cutout", {"chain": chain_idx})
        return None

    # Build watertight closed stair patch.
    pv, pf = _build_stair_patch(
        u_edges, tread_y, y_base, v_min, v_max, waist_thickness, u_hat, v_hat
    )
    patch_topo = edge_topology_counts(pf, len(pv))
    if patch_topo["non_manifold_edges"] > 0 or patch_topo["boundary_edges"] > 0:
        _record_rejection(summary, "patch_topology_invalid", {"chain": chain_idx, **patch_topo})
        log(f"[stair_replace] chain {chain_idx} rejected: patch_topology_invalid ({patch_topo})")
        return None

    # Check combined non-manifold count after this flight.
    trial_remove = remove_mask.copy()
    trial_remove[cand_remove] = True
    trial_kept = faces[~trial_remove]
    trial_nm = edge_topology_counts(trial_kept, len(vertices))["non_manifold_edges"]
    del trial_kept
    if trial_nm > before_nm:
        del trial_remove
        _record_rejection(
            summary,
            "topology_degraded",
            {"chain": chain_idx, "before_nm": before_nm, "after_nm": trial_nm},
        )
        log(
            f"[stair_replace] chain {chain_idx} rejected: topology_degraded "
            f"(non_manifold {before_nm}->{trial_nm})"
        )
        return None

    flight_info = {
        "chain": chain_idx,
        "step_count": int(n_steps),
        "mean_rise": float(mean_rise),
        "mean_run": float(mean_run),
        "width": float(width),
        "y_base": float(y_base),
        "tread_y": [float(v) for v in tread_y],
        "nosing_u": [float(v) for v in u_edges[:-1]],
        "u_end": float(u_edges[-1]),
        "v_min": float(v_min),
        "v_max": float(v_max),
        "u_hat": [float(u_hat[0]), float(u_hat[1])],
        "v_hat": [float(v_hat[0]), float(v_hat[1])],
        "tread_residual_p50": float(res_p50),
        "tread_residual_p95": float(res_p95),
        "riser_support_ratio": float(riser_support_ratio),
        "overhead_coverage": float(overhead_cov),
        "removed_faces": int(len(cand_remove)),
        "added_faces": int(len(pf)),
        "blended_vertices": 0,
        "step_y_raw": [float(v) for v in step_y_raw],
    }
    record = {
        "u_hat": u_hat,
        "v_hat": v_hat,
        "u_edges": u_edges,
        "tread_y": tread_y,
        "y_base": y_base,
        "v_min": v_min,
        "v_max": v_max,
    }
    log(
        f"[stair_replace] accepted chain {chain_idx}: steps={n_steps} "
        f"rise={mean_rise:.3f} run={mean_run:.3f} width={width:.2f} "
        f"riser_support={riser_support_ratio:.2f} res_p95={res_p95:.4f} "
        f"removed={len(cand_remove):,} added={len(pf):,}"
    )
    return trial_remove, pv, pf, flight_info, record


def _apply_stair_replacements(
    vertices: np.ndarray,
    faces: np.ndarray,
    remove_mask: np.ndarray,
    patch_verts_list: list[np.ndarray],
    patch_faces_list: list[np.ndarray],
    accepted_records: list[dict[str, Any]],
    *,
    origin: np.ndarray,
    restore: np.ndarray,
    voxel_size: float,
    cfg: dict[str, float | int],
    summary: dict[str, Any],
    metrics: dict[str, Any] | None,
    face_protection: _FaceProtection | None,
    input_face_count: int,
    log: Callable[[str], None],
) -> trimesh.Trimesh:
    """Blend seam vertices, merge accepted stair patches, and restore frame."""
    kept_mask = ~remove_mask
    removed_total = int(remove_mask.sum())
    del remove_mask
    kept_faces = faces[kept_mask]
    del faces
    moved_vertices_out: list[np.ndarray] = []
    blended_verts, blended_count, blend_rollbacks = _blend_seam_vertices(
        vertices,
        kept_faces,
        accepted_records,
        float(cfg["blend_width_voxels"]) * voxel_size,
        float(cfg["blend_max_delta_voxels"]) * voxel_size,
        in_place=True,
        moved_vertices_out=moved_vertices_out,
    )

    all_vertices = np.vstack([blended_verts, *patch_verts_list])
    del blended_verts, vertices, patch_verts_list
    all_faces = np.vstack([kept_faces, *patch_faces_list])
    added_total = int(sum(len(pf) for pf in patch_faces_list))
    del patch_faces_list

    summary.update(
        detected=True,
        flight_count=len(accepted_records),
        total_steps=int(sum(f["step_count"] for f in summary["flights"])),
        removed_faces=removed_total,
        added_faces=added_total,
        net_face_delta=added_total - removed_total,
        blended_vertices=blended_count,
        blend_rollbacks=blend_rollbacks,
    )
    if metrics is not None:
        metrics.clear()
        metrics.update(summary)

    # Restore coordinate order and add origin in-place to avoid doubling the vertex array.
    if not np.array_equal(restore, np.arange(3)):
        for start in range(0, len(all_vertices), _FACE_BATCH_SIZE):
            stop = min(start + _FACE_BATCH_SIZE, len(all_vertices))
            all_vertices[start:stop] = all_vertices[start:stop, restore] + origin
    else:
        all_vertices += origin
    result = trimesh.Trimesh(vertices=all_vertices, faces=all_faces, process=False)
    del all_vertices, all_faces
    result.remove_unreferenced_vertices()
    if face_protection is not None:
        face_protection.add_faces(added_total, keep=kept_mask)
        if moved_vertices_out:
            moved_mask = np.zeros(len(kept_mask) + 1, dtype=bool)
            moved_ids = np.concatenate(moved_vertices_out)
            n_mv = int(moved_ids.max()) + 1
            if n_mv > len(moved_mask):
                moved_mask = np.zeros(n_mv, dtype=bool)
            moved_mask[moved_ids] = True
            for start in range(0, len(kept_faces), _FACE_BATCH_SIZE):
                stop = min(start + _FACE_BATCH_SIZE, len(kept_faces))
                batch = kept_faces[start:stop]
                in_rng = batch < len(moved_mask)
                hit = np.zeros(batch.shape, dtype=bool)
                hit[in_rng] = moved_mask[batch[in_rng]]
                face_protection.mask[start:stop] |= hit.any(axis=1)
    del kept_faces, kept_mask
    from .mesh_simplification import _trim_free_heap_pages

    gc.collect()
    _trim_free_heap_pages()
    log(
        f"[stair_replace] replaced_flights={summary['flight_count']} "
        f"total_steps={summary['total_steps']} blended_vertices={blended_count:,} "
        f"faces={input_face_count:,}->{len(result.faces):,}"
    )
    return result


def replace_stairs_with_mesh(
    mesh: trimesh.Trimesh,
    up_axis: str,
    voxel_size: float,
    *,
    semantic_data: dict[str, Any] | None = None,
    semantic_settings: dict[str, Any] | None = None,
    source_origin: np.ndarray | None = None,
    settings: dict[str, Any] | None = None,
    metrics: dict[str, Any] | None = None,
    log: Callable[[str], None] = log_message,
    face_protection: _FaceProtection | None = None,
) -> trimesh.Trimesh:
    """Detect straight staircases and replace them with clean closed triangle patches."""
    del source_origin
    if up_axis not in ("Y", "Z"):
        raise ValueError("scene.up_axis must be Y or Z")
    if not np.isfinite(voxel_size) or voxel_size <= 0:
        raise ValueError("voxel_size must be finite and > 0")

    cfg = _merge_settings(settings)
    summary: dict[str, Any] = {
        "detected": False,
        "flight_count": 0,
        "total_steps": 0,
        "flights": [],
        "rejected_flights": [],
        "rejection_reasons": {},
        "removed_faces": 0,
        "added_faces": 0,
        "net_face_delta": 0,
        "blended_vertices": 0,
        "blend_rollbacks": 0,
    }
    if metrics is not None:
        metrics.clear()
        metrics.update(summary)
    if not len(mesh.faces):
        return mesh

    order = [1, 2, 0] if up_axis == "Z" else [0, 1, 2]
    restore = np.argsort(order)
    origin = np.asarray(mesh.bounds, dtype=np.float64).mean(axis=0)
    vertices = (np.asarray(mesh.vertices, dtype=np.float64) - origin)[:, order]
    faces = np.asarray(mesh.faces, dtype=np.int64)
    centers, normals, areas = _face_geometry_y_up(vertices, faces)

    use_semantic = (
        semantic_data is not None
        and "labels" in semantic_data
        and len(semantic_data["labels"]) == len(faces)
    )
    sem_labels = None
    sem_confs = None
    sem_views = None
    sem_min_conf = 0.5
    sem_min_views = 2
    obstacle_mask = np.zeros(len(faces), dtype=bool)
    if use_semantic and semantic_data is not None:
        from .semantic_inference import OBSTACLE_ID

        sem_labels = np.asarray(semantic_data["labels"])
        sem_confs = np.asarray(semantic_data["confidences"])
        sem_views = np.asarray(semantic_data["views"])
        if semantic_settings is not None:
            sem_min_conf = float(semantic_settings.get("min_confidence", 0.5))
            sem_min_views = int(semantic_settings.get("min_views", 2))
        obstacle_mask = (
            (sem_labels == OBSTACLE_ID) & (sem_confs >= sem_min_conf) & (sem_views >= sem_min_views)
        )

    strips, chains = _extract_stair_chains(
        vertices, faces, centers, normals, areas, obstacle_mask, voxel_size, cfg, log
    )
    if not chains:
        return mesh

    # Pre-index vertical faces and horizontal faces for support & headroom checks.
    sin_riser = float(np.sin(np.deg2rad(35.0)))
    vert_face_ids = np.flatnonzero((np.abs(normals[:, 1]) <= sin_riser) & (areas > 1e-10))
    vert_centers = centers[vert_face_ids]
    vert_normals = normals[vert_face_ids]
    vert_areas = areas[vert_face_ids]

    cos_overhead = float(np.cos(np.deg2rad(30.0)))
    horiz_face_ids = np.flatnonzero((np.abs(normals[:, 1]) >= cos_overhead) & (areas > 1e-10))
    horiz_centers = centers[horiz_face_ids]
    horiz_areas = areas[horiz_face_ids]

    removal_tol = max(
        float(cfg["removal_tolerance_voxels"]) * voxel_size, float(cfg["removal_tolerance_min"])
    )
    waist_thickness = float(cfg["waist_thickness_voxels"]) * voxel_size
    max_res_p95 = max(
        float(cfg["max_residual_p95_voxels"]) * voxel_size, float(cfg["max_residual_p95_min"])
    )
    before_nm = edge_topology_counts(faces, len(vertices))["non_manifold_edges"]

    remove_mask = np.zeros(len(faces), dtype=bool)
    accepted_records: list[dict[str, Any]] = []
    patch_verts_list: list[np.ndarray] = []
    patch_faces_list: list[np.ndarray] = []
    next_vert_offset = len(vertices)

    for chain_idx, chain in enumerate(chains, start=1):
        step_strips = sorted((strips[k] for k in chain), key=lambda s: s["y"])
        fitted = _fit_and_validate_chain(
            chain_idx,
            step_strips,
            vertices,
            faces,
            centers,
            areas,
            vert_centers=vert_centers,
            vert_normals=vert_normals,
            vert_areas=vert_areas,
            horiz_centers=horiz_centers,
            horiz_areas=horiz_areas,
            obstacle_mask=obstacle_mask,
            remove_mask=remove_mask,
            before_nm=before_nm,
            voxel_size=voxel_size,
            removal_tol=removal_tol,
            waist_thickness=waist_thickness,
            max_res_p95=max_res_p95,
            cfg=cfg,
            use_semantic=use_semantic,
            sem_labels=sem_labels,
            sem_confs=sem_confs,
            sem_views=sem_views,
            sem_min_conf=sem_min_conf,
            sem_min_views=sem_min_views,
            summary=summary,
            log=log,
        )
        if fitted is None:
            continue
        trial_remove, pv, pf, flight_info, record = fitted
        remove_mask = trial_remove
        patch_verts_list.append(pv)
        patch_faces_list.append(pf + next_vert_offset)
        next_vert_offset += len(pv)
        summary["flights"].append(flight_info)
        accepted_records.append(record)

    if not patch_faces_list:
        log(f"[stair_replace] no stairs replaced (rejected={len(summary['rejected_flights'])})")
        if metrics is not None:
            metrics.clear()
            metrics.update(summary)
        return mesh

    del (
        centers,
        normals,
        areas,
        vert_centers,
        vert_normals,
        vert_areas,
        horiz_centers,
        horiz_areas,
        obstacle_mask,
    )
    gc.collect()

    return _apply_stair_replacements(
        vertices,
        faces,
        remove_mask,
        patch_verts_list,
        patch_faces_list,
        accepted_records,
        origin=origin,
        restore=restore,
        voxel_size=voxel_size,
        cfg=cfg,
        summary=summary,
        metrics=metrics,
        face_protection=face_protection,
        input_face_count=len(mesh.faces),
        log=log,
    )
