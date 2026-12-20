#!/usr/bin/env python3
"""Issue #170 evaluation harness: targeted NBV camera placement study.

Runs production `reconstruct_stitched` without modifying `src/gs_tiled_depth/` by
installing a controlled replacement for `gs_tiled_depth.stitched._render_tile_mesh`.
Always saves per-tile telemetry, raw stitched mesh, final USDC, and JSON report
in isolated per-variant/per-scene directories.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy import ndimage

from gs_tiled_depth import stitched as stitched_mod
from gs_tiled_depth.config import load_config
from gs_tiled_depth.gaussian_geometry import (
    _UP_Y_TO_Z,
    _activated_opacity,
    _transformed_quaternions,
)
from gs_tiled_depth.meshio import mesh_from_arrays, save_mesh_atomic
from gs_tiled_depth.tile_render import (
    _check_tensor_vram_budget,
    _open3d_cuda_device,
    _open3d_depth_image,
)
from gs_tiled_depth.virtual_depth import (
    _AXIAL_6_DIRECTIONS,
    DEFAULT_NBV_SETTINGS,
    _build_nbv_candidate_pool,
    _camera_matrices,
    _focal_for_fov,
    _los_visible_mask,
    _mask_depth_to_tile_core,
    _nbv_visible_directions,
    _render_depth_view,
    _score_nbv_candidates_los,
    _tile_cameras,
    _tile_interior_box,
    _valid_depth,
)

REPO_ROOT = Path("/home/tadashi/develop/gs-tiled-depth")
OUT_ROOT = Path("/home/tadashi/Desktop/3D_RESULT/issue-170")

SCENES: dict[str, tuple[Path, Path]] = {
    "cafe": (
        Path("/home/tadashi/Desktop/ply/03 Study Cafe, Newtown/scene.ply"),
        REPO_ROOT / "pipeline_config.indoor.sample.yaml",
    ),
    "trieste": (
        Path(
            "/home/tadashi/Desktop/ply/Council Chamber (Sala del Consiglio) of Trieste, Italy/scene_crop.ply"
        ),
        REPO_ROOT / "pipeline_config.indoor.sample.yaml",
    ),
    "tucson": (
        Path("/home/tadashi/Desktop/ply/Tucson Military Vehicle Museum, Arizona/scene_crop.ply"),
        REPO_ROOT / "pipeline_config.indoor.sample.yaml",
    ),
    "trogir": (
        Path("/home/tadashi/Desktop/ply/Main square in Trogir, Croatia/scene_crop.ply"),
        REPO_ROOT / "pipeline_config.outdoor.sample.yaml",
    ),
    "torrey": (
        Path(
            "/home/tadashi/Desktop/ply/Torrey Pines High School Back Parking 14 Stair/scene_crop.ply"
        ),
        REPO_ROOT / "pipeline_config.outdoor.sample.yaml",
    ),
    "muggia": (
        Path(
            "/home/tadashi/Desktop/ply/Get lost in the alleys of historical Muggia, Italy/scene_crop.ply"
        ),
        REPO_ROOT / "pipeline_config.outdoor.sample.yaml",
    ),
    "goldking": (
        Path(
            "/home/tadashi/Desktop/ply/Gold King Mine Ghost Town - Lower Truck Loop - Jerome, Arizona/scene_crop.ply"
        ),
        REPO_ROOT / "pipeline_config.outdoor.sample.yaml",
    ),
}

_STRUCT_26 = np.ones((3, 3, 3), dtype=np.int8)


def _cluster_cells(pts: np.ndarray, cell_size: float) -> tuple[np.ndarray, np.ndarray]:
    """Group points into 26-connected coarse voxel clusters.

    Returns (point_cluster_ids [0..K-1], cluster_point_counts [K]).
    """
    if len(pts) == 0:
        return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int32)
    origin = pts.min(axis=0)
    ijk = np.floor((pts - origin) / max(cell_size, 1e-5)).astype(np.int64)
    uniq_cells, inv = np.unique(ijk, axis=0, return_inverse=True)
    dims = uniq_cells.max(axis=0) + 1
    total_voxels = int(dims[0]) * int(dims[1]) * int(dims[2])
    if total_voxels > 20_000_000:
        scale_up = (total_voxels / 10_000_000) ** (1.0 / 3.0)
        return _cluster_cells(pts, cell_size * scale_up)
    occ = np.zeros(tuple(int(d) for d in dims), dtype=bool)
    occ[uniq_cells[:, 0], uniq_cells[:, 1], uniq_cells[:, 2]] = True
    labels, num = ndimage.label(occ, structure=_STRUCT_26)
    cell_labels = labels[uniq_cells[:, 0], uniq_cells[:, 1], uniq_cells[:, 2]].astype(np.int32) - 1
    pt_labels = cell_labels[inv]
    counts = np.bincount(pt_labels, minlength=max(num, 0)).astype(np.int32)
    return pt_labels, counts


def _cluster_summary(pts: np.ndarray, cell_size: float) -> dict[str, Any]:
    if len(pts) == 0:
        return {
            "count": 0,
            "largest": 0,
            "top10": [],
            "clusters_ge10": 0,
            "pts_in_ge10_frac": 0.0,
        }
    _, counts = _cluster_cells(pts, cell_size)
    order = np.sort(counts)[::-1]
    ge10 = order[order >= 10]
    return {
        "count": int(len(order)),
        "largest": int(order[0]) if len(order) else 0,
        "top10": [int(x) for x in order[:10]],
        "clusters_ge10": int(len(ge10)),
        "pts_in_ge10_frac": round(float(ge10.sum() / max(len(pts), 1)), 4),
    }


def _build_probes_with_meta(
    points: np.ndarray,
    opacity: np.ndarray,
    tile_lower,
    tile_upper,
    voxel_size: float,
    coarse_cell_size: float,
    max_probes: int = 200_000,
    seed: int = 156,
    cluster_balanced_cap: bool = False,
) -> tuple[np.ndarray, int, bool]:
    """Select one highest-opacity Gaussian center per voxel cell inside the tile core."""
    mask = opacity >= 0.5
    if tile_lower is not None:
        for axis in range(len(tile_lower)):
            mask &= (points[:, axis] >= tile_lower[axis]) & (points[:, axis] < tile_upper[axis])
    pts = points[mask]
    ops = opacity[mask]
    if len(pts) == 0:
        return np.empty((0, 3), dtype=np.float32), 0, False
    cells = np.floor(pts / voxel_size).astype(np.int64)
    order = np.argsort(-ops)
    _, unique = np.unique(cells[order], axis=0, return_index=True)
    probes = pts[order][unique].astype(np.float32)
    pre_cap_count = int(len(probes))
    was_capped = pre_cap_count > max_probes
    if was_capped:
        rng = np.random.default_rng(seed)
        if cluster_balanced_cap:
            # Group into coarse cells first so small dense regions are proportionally preserved
            # and guaranteed at least some representation before the 200k cap.
            pt_lbl, counts = _cluster_cells(probes, coarse_cell_size)
            n_clusters = len(counts)
            if n_clusters > 0:
                picked_parts = []
                # Guarantee at least min(cluster_size, quota_min) per cluster, then fill proportionally.
                quota_min = max(1, min(32, max_probes // max(n_clusters * 4, 1)))
                remaining = max_probes
                taken = np.zeros(len(probes), dtype=bool)
                for cid in np.argsort(-counts):
                    idx = np.nonzero(pt_lbl == cid)[0]
                    k = min(len(idx), quota_min, remaining)
                    if k <= 0:
                        continue
                    sel = idx if len(idx) == k else rng.choice(idx, k, replace=False)
                    picked_parts.append(sel)
                    taken[sel] = True
                    remaining -= k
                if remaining > 0:
                    left_idx = np.nonzero(~taken)[0]
                    if len(left_idx) > remaining:
                        picked_parts.append(rng.choice(left_idx, remaining, replace=False))
                    else:
                        picked_parts.append(left_idx)
                chosen = np.concatenate(picked_parts)
                probes = probes[chosen]
            else:
                probes = probes[rng.choice(len(probes), max_probes, replace=False)]
        else:
            probes = probes[rng.choice(len(probes), max_probes, replace=False)]
    return probes, pre_cap_count, was_capped


def _sample_cluster_balanced(
    uncov_pts: np.ndarray,
    coarse_cell_size: float,
    budget: int,
    rng: np.random.Generator,
    base_weights: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (subsampled_pts, subsampled_weights, cluster_centroids) balanced across clusters."""
    pt_lbl, counts = _cluster_cells(uncov_pts, coarse_cell_size)
    # Keep clusters of size >= 3 if enough points exist, else all.
    big_cids = np.nonzero(counts >= 3)[0]
    if len(big_cids) == 0:
        big_cids = np.arange(len(counts))
    # Sort clusters largest first, allocate sqrt-proportional quota so small gaps stay visible.
    big_counts = counts[big_cids].astype(np.float64)
    w_cluster = np.sqrt(big_counts)
    w_cluster /= max(w_cluster.sum(), 1e-9)
    quotas = np.maximum(1, np.floor(w_cluster * budget).astype(np.int64))
    # Cap each cluster quota at its actual size.
    quotas = np.minimum(quotas, counts[big_cids])
    chosen_idx = []
    chosen_w = []
    centroids = []
    for cid, q in zip(big_cids, quotas, strict=True):
        idx = np.nonzero(pt_lbl == cid)[0]
        if len(idx) == 0:
            continue
        centroids.append(uncov_pts[idx].mean(axis=0))
        sel = idx if len(idx) <= q else rng.choice(idx, int(q), replace=False)
        chosen_idx.append(sel)
        # Weight inversely to sampling probability so scores reflect real cluster mass gently.
        bw = (
            base_weights[sel].astype(np.float32)
            if base_weights is not None
            else np.ones(len(sel), dtype=np.float32)
        )
        chosen_w.append(bw * float(len(idx)) / max(len(sel), 1))
    if not chosen_idx:
        if len(uncov_pts) <= budget:
            idx_sel = np.arange(len(uncov_pts))
        else:
            idx_sel = rng.choice(len(uncov_pts), budget, replace=False)
        bw = (
            base_weights[idx_sel].astype(np.float32)
            if base_weights is not None
            else np.ones(len(idx_sel), dtype=np.float32)
        )
        return uncov_pts[idx_sel], bw, np.empty((0, 3), dtype=np.float32)
    idx_all = np.concatenate(chosen_idx)
    w_all = np.concatenate(chosen_w)
    if len(idx_all) > budget:
        pick = rng.choice(len(idx_all), budget, replace=False)
        idx_all = idx_all[pick]
        w_all = w_all[pick]
    # Normalize weights softly (sqrt dampening so one giant cluster can't dominate).
    w_all = np.sqrt(np.maximum(w_all, 1.0)).astype(np.float32)
    return uncov_pts[idx_all], w_all, np.asarray(centroids, dtype=np.float32)


def _score_candidates_weighted(
    candidates: np.ndarray,
    uncovered_points: np.ndarray,
    weights: np.ndarray,
    grid: np.ndarray,
    lo: np.ndarray,
    cell_size: float,
    dims: np.ndarray,
    scale: float,
    max_range: float = 6.0,
) -> np.ndarray:
    """Weighted LOS visibility score per candidate."""
    if len(candidates) == 0 or len(uncovered_points) == 0:
        return np.zeros(len(candidates), dtype=np.float32)
    min_dist = 0.20 * scale
    max_dist = max_range * scale
    scores = np.zeros(len(candidates), dtype=np.float32)
    cand_f = np.asarray(candidates, dtype=np.float32)
    uncov_f = np.asarray(uncovered_points, dtype=np.float32)
    w_f = np.asarray(weights, dtype=np.float32)
    chunk_size = 32
    for start in range(0, len(cand_f), chunk_size):
        stop = min(start + chunk_size, len(cand_f))
        cc = cand_f[start:stop]
        diff = uncov_f[None, :, :] - cc[:, None, :]
        dist = np.linalg.norm(diff, axis=2)
        in_range = (dist >= min_dist) & (dist <= max_dist)
        if not in_range.any():
            continue
        ci, ui = np.nonzero(in_range)
        visible = _los_visible_mask(cc[ci], diff[ci, ui], grid, lo, cell_size, dims)
        if visible.any():
            scores[start:stop] = np.bincount(
                ci[visible], weights=w_f[ui[visible]], minlength=stop - start
            ).astype(np.float32)
    return scores


def _score_candidates_weighted_angular(
    candidates: np.ndarray,
    uncovered_points: np.ndarray,
    weights: np.ndarray,
    first_ray_dirs: np.ndarray,
    is_one_match: np.ndarray,
    grid: np.ndarray,
    lo: np.ndarray,
    cell_size: float,
    dims: np.ndarray,
    scale: float,
    max_range: float = 6.0,
) -> np.ndarray:
    """Weighted LOS visibility score with soft angular-separation bonus for 1-match probes."""
    if len(candidates) == 0 or len(uncovered_points) == 0:
        return np.zeros(len(candidates), dtype=np.float32)
    min_dist = 0.20 * scale
    max_dist = max_range * scale
    scores = np.zeros(len(candidates), dtype=np.float32)
    cand_f = np.asarray(candidates, dtype=np.float32)
    uncov_f = np.asarray(uncovered_points, dtype=np.float32)
    w_f = np.asarray(weights, dtype=np.float32)
    ref_dirs = np.asarray(first_ray_dirs, dtype=np.float32)
    one_mask = np.asarray(is_one_match, dtype=bool)
    chunk_size = 32
    for start in range(0, len(cand_f), chunk_size):
        stop = min(start + chunk_size, len(cand_f))
        cc = cand_f[start:stop]
        diff = uncov_f[None, :, :] - cc[:, None, :]
        dist = np.linalg.norm(diff, axis=2)
        in_range = (dist >= min_dist) & (dist <= max_dist)
        if not in_range.any():
            continue
        ci, ui = np.nonzero(in_range)
        visible = _los_visible_mask(cc[ci], diff[ci, ui], grid, lo, cell_size, dims)
        if visible.any():
            v_ci = ci[visible]
            v_ui = ui[visible]
            w_eff = w_f[v_ui].copy()
            om = one_mask[v_ui]
            if om.any():
                # Probe -> candidate ray direction.
                ray = -diff[v_ci[om], v_ui[om]]
                ray_norm = np.maximum(np.linalg.norm(ray, axis=1, keepdims=True), 1e-6)
                ray_dir = ray / ray_norm
                dots = np.clip(np.sum(ray_dir * ref_dirs[v_ui[om]], axis=1), -1.0, 1.0)
                sin_ang = np.sqrt(np.maximum(0.0, 1.0 - dots * dots))
                w_eff[om] *= 1.0 + 0.5 * sin_ang
            scores[start:stop] = np.bincount(v_ci, weights=w_eff, minlength=stop - start).astype(
                np.float32
            )
    return scores


def _aimed_directions_greedy(
    position: np.ndarray,
    uncovered_points: np.ndarray,
    weights: np.ndarray,
    width: int,
    height: int,
    fov_y_degrees: float,
    near: float,
    far: float,
    grid: np.ndarray,
    lo: np.ndarray,
    cell_size: float,
    dims: np.ndarray,
    scale: float,
    max_dirs: int = 4,
    min_gain_frac: float = 0.005,
    total_probes: int = 1,
    candidate_targets: np.ndarray | None = None,
) -> tuple[list[np.ndarray], list[int]]:
    """Select up to max_dirs unit viewing directions aimed at LOS-visible uncovered points.

    Uses actual intrinsics (aspect ratio = width/height) and near/far clip planes.
    """
    if len(uncovered_points) == 0:
        return [], []
    pos_f = np.asarray(position, dtype=np.float32)
    diff = np.asarray(uncovered_points, dtype=np.float32) - pos_f
    dist = np.linalg.norm(diff, axis=1)
    min_d = max(near * 1.05, 0.15 * scale)
    max_d = min(far * 0.98, 6.0 * scale)
    keep = (dist >= min_d) & (dist <= max_d)
    if not keep.any():
        return [], []
    diff = diff[keep]
    w = np.asarray(weights, dtype=np.float32)[keep]
    pts_k = np.asarray(uncovered_points, dtype=np.float32)[keep]
    _ = pts_k
    visible = _los_visible_mask(pos_f, diff, grid, lo, cell_size, dims)
    if not visible.any():
        return [], []
    vis_diff = diff[visible]
    vis_w = w[visible]

    tan_half_y = math.tan(math.radians(fov_y_degrees) / 2.0)
    aspect = float(width) / float(height)
    tan_half_x = tan_half_y * aspect

    # Build direction pool: 6 axial + cluster-centroid aimed directions (up to 16).
    dir_list = [d.copy() for d in _AXIAL_6_DIRECTIONS]
    if candidate_targets is not None and len(candidate_targets) > 0:
        tdiff = np.asarray(candidate_targets, dtype=np.float64) - np.asarray(
            position, dtype=np.float64
        )
        tdist = np.linalg.norm(tdiff, axis=1)
        valid_t = tdist >= min_d
        if valid_t.any():
            tdiff = tdiff[valid_t]
            tdist = tdist[valid_t]
            # Check LOS to cluster targets as well.
            t_vis = _los_visible_mask(pos_f, tdiff.astype(np.float32), grid, lo, cell_size, dims)
            if t_vis.any():
                tdiff = tdiff[t_vis]
                tdist = tdist[t_vis]
            for v in (tdiff / tdist[:, None])[:16]:
                dir_list.append(v)
    # Also add unit vectors toward top-weight visible points (deduped by angle > 20 deg).
    if len(vis_diff) > 0:
        vnorm = vis_diff / np.maximum(np.linalg.norm(vis_diff, axis=1, keepdims=True), 1e-6)
        order = np.argsort(-vis_w)
        step = max(1, len(order) // 12)
        for idx in order[::step][:12]:
            d = vnorm[idx].astype(np.float64)
            if all(float(np.dot(d, ex)) < math.cos(math.radians(20.0)) for ex in dir_list):
                dir_list.append(d)

    # Precompute visibility mask per candidate direction.
    dir_masks: list[np.ndarray] = []
    for d in dir_list:
        _, w2c = _camera_matrices(
            np.asarray(position, dtype=np.float64), np.asarray(position, dtype=np.float64) + d
        )
        cam = vis_diff @ w2c[:3, :3].T.astype(np.float32)
        z = cam[:, 2]
        in_f = (
            (z >= near)
            & (z <= far)
            & (np.abs(cam[:, 0]) <= z * tan_half_x)
            & (np.abs(cam[:, 1]) <= z * tan_half_y)
        )
        dir_masks.append(in_f)

    # Greedy set-cover selection of directions.
    remaining = np.ones(len(vis_diff), dtype=bool)
    chosen_dirs: list[np.ndarray] = []
    chosen_counts: list[int] = []
    min_pts = max(30, int(min_gain_frac * total_probes))
    for _ in range(max_dirs):
        best_i = -1
        best_score = 0.0
        best_cnt = 0
        for i, m in enumerate(dir_masks):
            new_hit = m & remaining
            cnt = int(new_hit.sum())
            if cnt == 0:
                continue
            sc = float(vis_w[new_hit].sum())
            if sc > best_score:
                best_score = sc
                best_i = i
                best_cnt = cnt
        if best_i < 0:
            break
        if chosen_dirs and best_cnt < min_pts:
            break
        chosen_dirs.append(dir_list[best_i])
        chosen_counts.append(best_cnt)
        remaining &= ~dir_masks[best_i]
        if not remaining.any():
            break
    return chosen_dirs, chosen_counts


def _update_probe_telemetry_gpu(
    agree: torch.Tensor,
    unique_agree: torch.Tensor,
    last_origin_id: torch.Tensor,
    first_ray_dir: torch.Tensor,
    max_ray_angle_deg: torch.Tensor,
    stats: dict[str, int],
    probes_gpu: torch.Tensor,
    depth: torch.Tensor,
    valid: torch.Tensor,
    intrinsic_matrix: np.ndarray,
    world_to_camera: np.ndarray,
    cam_pos: np.ndarray,
    origin_id: int,
    near: float,
    far: float,
    voxel_size: float,
    device: torch.device,
) -> None:
    """Update raw agree count + independent-origin & ray-angle telemetry on GPU."""
    if probes_gpu.numel() == 0:
        return
    height, width = depth.shape
    rotation = torch.as_tensor(world_to_camera[:3, :3], dtype=torch.float32, device=device)
    translation = torch.as_tensor(world_to_camera[:3, 3], dtype=torch.float32, device=device)
    cam = probes_gpu @ rotation.T + translation
    z = cam[:, 2]
    in_z = (z >= near) & (z <= far)
    z_safe = torch.where(in_z, z, torch.ones_like(z))
    u = torch.floor(intrinsic_matrix[0, 0] * cam[:, 0] / z_safe + intrinsic_matrix[0, 2]).to(
        torch.int64
    )
    v = torch.floor(intrinsic_matrix[1, 1] * cam[:, 1] / z_safe + intrinsic_matrix[1, 2]).to(
        torch.int64
    )
    inside = in_z & (u >= 0) & (u < width) & (v >= 0) & (v < height)
    idx = torch.nonzero(inside, as_tuple=False).squeeze(-1)
    if idx.numel() == 0:
        return
    ui = u[idx]
    vi = v[idx]
    valid_mask = valid[vi, ui]
    n_invalid = int((~valid_mask).sum().item())
    stats["obs_invalid_pixel"] += n_invalid
    vidx = idx[valid_mask]
    if vidx.numel() == 0:
        return
    d_val = depth[vi[valid_mask], ui[valid_mask]]
    z_val = z[vidx]
    diff_d = d_val - z_val
    hit_mask = torch.abs(diff_d) <= voxel_size
    occ_mask = diff_d < -voxel_size
    deep_mask = diff_d > voxel_size
    stats["obs_valid_match"] += int(hit_mask.sum().item())
    stats["obs_nearer_occluder"] += int(occ_mask.sum().item())
    stats["obs_deeper_conflict"] += int(deep_mask.sum().item())

    hidx = vidx[hit_mask]
    if hidx.numel() == 0:
        return
    agree[hidx] += 1

    # Independent camera-origin count + ray angular separation.
    is_new_origin = last_origin_id[hidx] != origin_id
    new_hidx = hidx[is_new_origin]
    if new_hidx.numel() > 0:
        cam_pos_gpu = torch.as_tensor(cam_pos, dtype=torch.float32, device=device)
        ray = cam_pos_gpu[None, :] - probes_gpu[new_hidx]
        ray_norm = torch.linalg.norm(ray, dim=1, keepdim=True).clamp_min(1e-6)
        ray_dir = ray / ray_norm
        prev_cnt = unique_agree[new_hidx]
        first_mask = prev_cnt == 0
        if first_mask.any():
            first_ray_dir[new_hidx[first_mask]] = ray_dir[first_mask]
        second_mask = ~first_mask
        if second_mask.any():
            sidx = new_hidx[second_mask]
            dots = (first_ray_dir[sidx] * ray_dir[second_mask]).sum(dim=1).clamp(-1.0, 1.0)
            angles = torch.rad2deg(torch.acos(dots))
            max_ray_angle_deg[sidx] = torch.maximum(max_ray_angle_deg[sidx], angles)
        unique_agree[new_hidx] += 1
        last_origin_id[new_hidx] = origin_id


def make_instrumented_render_tile_mesh(
    variant: str,
    telemetry_tiles: list[dict[str, Any]],
    *,
    retry_budget_frames: int = 8,
    min_retry_cluster_cells: int = 20,
    angle_bonus_deg: float = 30.0,
    max_aimed_dirs: int = 4,
):
    @torch.inference_mode()
    def _instrumented_render_tile_mesh(
        data,
        indices,
        normalization_center,
        normalization_scale,
        voxel_size,
        truncation_voxels,
        views,
        resolution,
        fov_degrees,
        alpha_threshold,
        camera_margin,
        clip_radius_factor,
        device,
        up_axis,
        profiler=None,
        tsdf_settings=None,
        shared_volume=None,
        shared_core_lower=None,
        shared_core_upper=None,
        shared_dimensions=2,
        depth_method="expected",
        artifact_dir=None,
        tile_key=(),
        tile_lower=None,
        tile_upper=None,
        camera_layout="orbit",
        nbv_settings=None,
    ):
        import open3d as o3d
        from gsplat import rasterization

        t0_tile = time.perf_counter()
        if profiler is not None:
            profiler.set_stage("tile_preprocessing")
        source_points = data.positions_at(indices).astype(np.float64, copy=False)
        coordinate_transform = _UP_Y_TO_Z if up_axis == "Y" else np.eye(3)
        rotated_points = source_points @ coordinate_transform.T
        points = ((rotated_points - normalization_center) * normalization_scale).astype(np.float32)
        del source_points, rotated_points
        scales_log = np.column_stack(
            [data.columns[f"scale_{axis}"][indices] for axis in range(3)]
        ).astype(np.float64)
        scales = (np.exp(scales_log) * normalization_scale).astype(np.float32)
        del scales_log
        quaternions = _transformed_quaternions(data, indices, up_axis)
        opacity = _activated_opacity(data.columns, indices)
        width, height = map(int, resolution)
        use_nbv = camera_layout == "nbv"
        nbv = {**DEFAULT_NBV_SETTINGS, **(nbv_settings or {})}
        orbit_views = int(nbv["orbit_views"]) if use_nbv else views
        cameras = []
        focal = _focal_for_fov(height, fov_degrees)
        near = 1e-5
        far = 1.0
        if orbit_views > 0:
            cameras, focal, near, far = _tile_cameras(
                points,
                tile_lower,
                tile_upper,
                orbit_views,
                resolution,
                fov_degrees,
                camera_margin,
                clip_radius_factor,
            )
        else:
            _, _, _, far = _tile_cameras(
                points,
                tile_lower,
                tile_upper,
                4,
                resolution,
                float(nbv["interior_fov_degrees"]),
                camera_margin,
                clip_radius_factor,
            )

        settings = tsdf_settings or {}
        tensor_backend = settings.get("backend", "open3d_scalable") == "open3d_tensor"
        shared_grid_backend = settings.get("backend") == "shared_grid"
        if tensor_backend:
            tensor_settings = settings.get("open3d_tensor", {})
            backend_device = _open3d_cuda_device(o3d, torch.device(device).index or 0)
            block_count = int(tensor_settings.get("block_count", 16384))
            block_resolution = 16
            bytes_per_block = block_resolution**3 * 2 * np.dtype(np.float32).itemsize + 64
            estimated_volume_bytes = block_count * bytes_per_block
            budget_bytes = int(tensor_settings.get("vram_budget_mib", 4096)) * 1024**2
            free_bytes, _ = torch.cuda.mem_get_info(torch.device(device))
            _check_tensor_vram_budget(estimated_volume_bytes, budget_bytes, free_bytes)
            volume = o3d.t.geometry.VoxelBlockGrid(
                ("tsdf", "weight"),
                (o3d.core.float32, o3d.core.float32),
                ((1,), (1,)),
                voxel_size=voxel_size,
                block_resolution=block_resolution,
                block_count=block_count,
                device=backend_device,
            )
            weight_threshold = float(tensor_settings.get("weight_threshold", 0.0))
        elif shared_grid_backend:
            volume = shared_volume
            weight_threshold = 0.0
        else:
            volume = o3d.pipelines.integration.ScalableTSDFVolume(
                voxel_length=voxel_size,
                sdf_trunc=voxel_size * truncation_voxels,
                color_type=o3d.pipelines.integration.TSDFVolumeColorType.NoColor,
            )
            weight_threshold = 0.0

        color = o3d.geometry.Image(np.zeros((height, width, 3), dtype=np.uint8))
        target_device = torch.device(device)
        points_gpu = torch.as_tensor(points, device=target_device)
        scales_gpu = torch.as_tensor(scales, device=target_device)
        quaternions_gpu = torch.as_tensor(quaternions, device=target_device)
        opacity_gpu = torch.as_tensor(opacity, device=target_device)
        colors_gpu = torch.zeros((len(points), 3), dtype=torch.float32, device=target_device)
        gpu_state = {
            "volume": volume,
            "points": points_gpu,
            "scales": scales_gpu,
            "quaternions": quaternions_gpu,
            "opacity": opacity_gpu,
            "colors": colors_gpu,
        }
        valid_depth_pixels = 0
        view_index = 0
        orbit_frames = 0
        interior_frames = 0
        retry_frames = 0
        interior_positions = 0
        retry_positions = 0
        intrinsic_cache: dict[float, tuple[np.ndarray, object, torch.Tensor, object]] = {}

        def _intrinsic_bundle(view_focal: float):
            bundle = intrinsic_cache.get(view_focal)
            if bundle is None:
                matrix = np.asarray(
                    (
                        (view_focal, 0.0, width / 2.0),
                        (0.0, view_focal, height / 2.0),
                        (0.0, 0.0, 1.0),
                    ),
                    dtype=np.float64,
                )
                o3d_intr = o3d.camera.PinholeCameraIntrinsic(
                    width, height, view_focal, view_focal, width / 2.0, height / 2.0
                )
                gpu_intr = torch.as_tensor(
                    matrix, dtype=torch.float32, device=target_device
                ).unsqueeze(0)
                o3d_intr_tensor = (
                    o3d.core.Tensor(matrix, o3d.core.float64) if tensor_backend else None
                )
                bundle = (matrix, o3d_intr, gpu_intr, o3d_intr_tensor)
                intrinsic_cache[view_focal] = bundle
            return bundle

        obs_stats = {
            "obs_valid_match": 0,
            "obs_invalid_pixel": 0,
            "obs_nearer_occluder": 0,
            "obs_deeper_conflict": 0,
        }

        def _integrate_view(
            world_to_camera: np.ndarray,
            cam_pos: np.ndarray,
            origin_id: int,
            view_focal: float,
            view_near: float,
            view_far: float,
            probes_gpu=None,
            agree_gpu=None,
            uniq_agree_gpu=None,
            last_orig_gpu=None,
            first_ray_gpu=None,
            max_ang_gpu=None,
        ) -> None:
            nonlocal valid_depth_pixels, view_index
            intrinsic_matrix, intrinsic, intrinsics_gpu, view_intrinsic_tensor = _intrinsic_bundle(
                view_focal
            )
            camera_tensor = torch.as_tensor(
                world_to_camera, dtype=torch.float32, device=target_device
            )
            depth, alpha_image = _render_depth_view(
                rasterization,
                gpu_state["points"],
                gpu_state["quaternions"],
                gpu_state["scales"],
                gpu_state["opacity"],
                gpu_state["colors"],
                camera_tensor,
                intrinsics_gpu,
                width,
                height,
                view_near,
                view_far,
                depth_method,
            )
            valid = _valid_depth(depth, alpha_image, view_near, view_far, alpha_threshold)
            if probes_gpu is not None and agree_gpu is not None:
                _update_probe_telemetry_gpu(
                    agree_gpu,
                    uniq_agree_gpu,
                    last_orig_gpu,
                    first_ray_gpu,
                    max_ang_gpu,
                    obs_stats,
                    probes_gpu,
                    depth,
                    valid,
                    intrinsic_matrix,
                    world_to_camera,
                    cam_pos,
                    origin_id,
                    view_near,
                    view_far,
                    voxel_size,
                    target_device,
                )
            masked_depth = torch.where(valid, depth, 0.0).to(torch.float32)
            if tensor_backend:
                depth_image = _open3d_depth_image(masked_depth, target_device)
                depth_max = float(view_far)
                cam_o3d = o3d.core.Tensor(world_to_camera, o3d.core.float64)
                try:
                    block_coordinates = gpu_state["volume"].compute_unique_block_coordinates(
                        depth_image,
                        view_intrinsic_tensor,
                        cam_o3d,
                        1.0,
                        depth_max,
                        truncation_voxels,
                    )
                    if block_coordinates.shape[0] > 0:
                        gpu_state["volume"].integrate(
                            block_coordinates,
                            depth_image,
                            view_intrinsic_tensor,
                            cam_o3d,
                            1.0,
                            depth_max,
                            truncation_voxels,
                        )
                        o3d.core.cuda.synchronize()
                except RuntimeError as exc:
                    if "No block is touched in TSDF volume" not in str(exc):
                        raise
                valid_count = int(torch.count_nonzero(masked_depth).item())
                del depth_image
            else:
                depth_array = masked_depth.cpu().numpy()
                if shared_grid_backend:
                    depth_array = _mask_depth_to_tile_core(
                        depth_array,
                        intrinsic_matrix,
                        world_to_camera,
                        shared_core_lower,
                        shared_core_upper,
                        shared_dimensions,
                    )
                rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
                    color,
                    o3d.geometry.Image(np.ascontiguousarray(depth_array)),
                    depth_scale=1.0,
                    depth_trunc=view_far,
                    convert_rgb_to_intensity=False,
                )
                gpu_state["volume"].integrate(rgbd, intrinsic, world_to_camera)
                valid_count = int(np.count_nonzero(depth_array))
                del depth_array
            valid_depth_pixels += valid_count
            view_index += 1
            del camera_tensor, depth, alpha_image, valid, masked_depth

        coarse_cell_size = max(voxel_size * 4.0, 0.1 * normalization_scale)
        stop_reason = "orbit_only"
        tile_record: dict[str, Any] = {
            "tile_key": list(tile_key),
            "variant": variant,
            "resolution": [width, height],
        }

        if not use_nbv:
            for i, (c2w, w2c) in enumerate(cameras):
                _integrate_view(w2c, c2w[:3, 3], i, focal, near, far)
                orbit_frames += 1
        else:
            cluster_cap = variant in {"var_b_cluster", "var_bc_both"}
            probes_np, pre_cap_count, was_capped = _build_probes_with_meta(
                points,
                opacity,
                tile_lower,
                tile_upper,
                voxel_size,
                coarse_cell_size,
                cluster_balanced_cap=cluster_cap,
            )
            probes_gpu = torch.as_tensor(probes_np, dtype=torch.float32, device=target_device)
            agree_gpu = torch.zeros(len(probes_np), dtype=torch.int32, device=target_device)
            uniq_agree_gpu = torch.zeros(len(probes_np), dtype=torch.int32, device=target_device)
            last_orig_gpu = torch.full(
                (len(probes_np),), -1, dtype=torch.int32, device=target_device
            )
            first_ray_gpu = torch.zeros(
                (len(probes_np), 3), dtype=torch.float32, device=target_device
            )
            max_ang_gpu = torch.zeros(len(probes_np), dtype=torch.float32, device=target_device)

            next_origin_id = 0
            for c2w, w2c in cameras:
                _integrate_view(
                    w2c,
                    c2w[:3, 3],
                    next_origin_id,
                    focal,
                    near,
                    far,
                    probes_gpu,
                    agree_gpu,
                    uniq_agree_gpu,
                    last_orig_gpu,
                    first_ray_gpu,
                    max_ang_gpu,
                )
                next_origin_id += 1
                orbit_frames += 1

            def _snapshot() -> tuple[float, float, float, float]:
                if len(probes_np) == 0:
                    return 0.0, 0.0, 0.0, 0.0
                c0 = float((agree_gpu == 0).float().mean().item())
                c2 = float((agree_gpu >= 2).float().mean().item())
                u0 = float((uniq_agree_gpu == 0).float().mean().item())
                u2 = float((uniq_agree_gpu >= 2).float().mean().item())
                return c0, c2, u0, u2

            c0, c2, u0, u2 = _snapshot()
            post_orbit_snap = (c0, c2, u0, u2)
            target_cov = float(nbv["target_coverage"])
            min_gain = float(nbv["min_gain"])
            patience = int(nbv["patience"])
            max_positions = int(nbv["max_positions"])
            interior_fov = float(nbv["interior_fov_degrees"])
            interior_focal = _focal_for_fov(height, interior_fov)
            interior_near = float(nbv["interior_near_units"]) * normalization_scale

            use_indep = variant in {"var_a_indep", "var_bc_both", "var_ad_both"}
            use_cluster = variant in {"var_b_cluster", "var_bc_both"}
            use_aimed = variant in {"var_c_aimed", "var_bc_both"}
            use_retry = variant in {"var_d_retry", "var_ad_both"}

            def _cov_metric() -> tuple[float, float]:
                if use_indep:
                    return u0, u2
                return c0, c2

            stop_reason = "empty_probes" if len(probes_np) == 0 else "target_coverage"
            lo, hi = _tile_interior_box(points, tile_lower, tile_upper, normalization_scale)
            candidates = np.empty((0, 3), dtype=np.float64)
            grid = np.zeros((1, 1, 1), dtype=bool)
            cell_size = coarse_cell_size
            dims = np.ones(3, dtype=np.int64)
            chosen_positions: list[np.ndarray] = []
            min_sep = 1.0 * normalization_scale
            rng = np.random.default_rng(156)

            if len(probes_np) > 0 and _cov_metric()[1] < target_cov:
                candidates, grid, cell_size, dims = _build_nbv_candidate_pool(
                    points, opacity, lo, hi, normalization_scale, voxel_size
                )
                low_gain_streak = 0
                stop_reason = "max_positions"
                if len(candidates) == 0:
                    stop_reason = "no_candidates"
                else:
                    for _ in range(max_positions):
                        if _cov_metric()[1] >= target_cov:
                            stop_reason = "target_coverage"
                            break
                        first_ray_sub = None
                        is_one_sub = None
                        if use_indep:
                            u_np = uniq_agree_gpu.cpu().numpy()
                            first_ray_np = first_ray_gpu.cpu().numpy()
                            uncovered_mask = u_np < 2
                            uncovered_pts = probes_np[uncovered_mask]
                            if len(uncovered_pts) == 0:
                                stop_reason = "target_coverage"
                                break
                            u_uncov = u_np[uncovered_mask]
                            first_ray_uncov = first_ray_np[uncovered_mask]
                            is_one_uncov = u_uncov == 1
                            # 0-match prioritized first; 1-match gets soft angular-separation bonus.
                            w_all = np.where(u_uncov == 0, 2.5, 1.0).astype(np.float32)
                            if use_cluster and len(uncovered_pts) > 3000:
                                uncov_sub, w_sub, centroids = _sample_cluster_balanced(
                                    uncovered_pts, coarse_cell_size, 3000, rng, base_weights=w_all
                                )
                            elif len(uncovered_pts) > 3000:
                                pick = rng.choice(len(uncovered_pts), 3000, replace=False)
                                uncov_sub = uncovered_pts[pick]
                                w_sub = w_all[pick]
                                first_ray_sub = first_ray_uncov[pick]
                                is_one_sub = is_one_uncov[pick]
                                centroids = np.empty((0, 3), dtype=np.float32)
                            else:
                                uncov_sub = uncovered_pts
                                w_sub = w_all
                                first_ray_sub = first_ray_uncov
                                is_one_sub = is_one_uncov
                                centroids = np.empty((0, 3), dtype=np.float32)
                        else:
                            a_np = agree_gpu.cpu().numpy()
                            uncovered_mask = a_np < 2
                            uncovered_pts = probes_np[uncovered_mask]
                            if len(uncovered_pts) == 0:
                                stop_reason = "target_coverage"
                                break
                            w_all = np.ones(len(uncovered_pts), dtype=np.float32)
                            if use_cluster and len(uncovered_pts) > 3000:
                                uncov_sub, w_sub, centroids = _sample_cluster_balanced(
                                    uncovered_pts, coarse_cell_size, 3000, rng, base_weights=w_all
                                )
                            elif len(uncovered_pts) > 3000:
                                pick = rng.choice(len(uncovered_pts), 3000, replace=False)
                                uncov_sub = uncovered_pts[pick]
                                w_sub = w_all[pick]
                                centroids = np.empty((0, 3), dtype=np.float32)
                            else:
                                uncov_sub = uncovered_pts
                                w_sub = w_all
                                centroids = np.empty((0, 3), dtype=np.float32)

                        available = np.ones(len(candidates), dtype=bool)
                        for prev in chosen_positions:
                            available &= np.linalg.norm(candidates - prev, axis=1) >= min_sep
                        if not available.any():
                            stop_reason = "no_available_candidates"
                            break
                        avail_idx = np.nonzero(available)[0]
                        if variant in {"baseline", "control_extra", "control_matched", "patience5"}:
                            scores = _score_nbv_candidates_los(
                                candidates[avail_idx],
                                uncov_sub,
                                grid,
                                lo,
                                cell_size,
                                dims,
                                normalization_scale,
                            )
                        elif use_indep and first_ray_sub is not None and is_one_sub is not None:
                            scores = _score_candidates_weighted_angular(
                                candidates[avail_idx],
                                uncov_sub,
                                w_sub,
                                first_ray_sub,
                                is_one_sub,
                                grid,
                                lo,
                                cell_size,
                                dims,
                                normalization_scale,
                            )
                        else:
                            scores = _score_candidates_weighted(
                                candidates[avail_idx],
                                uncov_sub,
                                w_sub,
                                grid,
                                lo,
                                cell_size,
                                dims,
                                normalization_scale,
                            )
                        if float(scores.max()) <= 0:
                            stop_reason = "zero_score"
                            break
                        pos = candidates[int(avail_idx[int(np.argmax(scores))])]
                        chosen_positions.append(pos)
                        interior_positions += 1

                        prev_m0, prev_m2 = _cov_metric()
                        origin_id = next_origin_id
                        next_origin_id += 1

                        if use_aimed:
                            dirs, _ = _aimed_directions_greedy(
                                pos,
                                uncov_sub if len(uncov_sub) > 0 else uncovered_pts,
                                w_sub if len(uncov_sub) > 0 else w_all,
                                width,
                                height,
                                interior_fov,
                                interior_near,
                                far,
                                grid,
                                lo,
                                cell_size,
                                dims,
                                normalization_scale,
                                max_dirs=max_aimed_dirs,
                                min_gain_frac=0.005,
                                total_probes=len(probes_np),
                                candidate_targets=centroids,
                            )
                            if not dirs:
                                dirs = [_AXIAL_6_DIRECTIONS[0]]
                            for d in dirs:
                                _, w2c = _camera_matrices(pos, pos + d)
                                _integrate_view(
                                    w2c,
                                    pos,
                                    origin_id,
                                    interior_focal,
                                    interior_near,
                                    far,
                                    probes_gpu,
                                    agree_gpu,
                                    uniq_agree_gpu,
                                    last_orig_gpu,
                                    first_ray_gpu,
                                    max_ang_gpu,
                                )
                                interior_frames += 1
                        else:
                            dir_counts = _nbv_visible_directions(
                                pos,
                                uncovered_pts,
                                _AXIAL_6_DIRECTIONS,
                                interior_fov,
                                grid,
                                lo,
                                cell_size,
                                dims,
                                normalization_scale,
                            )
                            min_dir = max(30, int(0.005 * len(probes_np)))
                            chosen_dirs = [i for i, cnt in enumerate(dir_counts) if cnt >= min_dir]
                            if not chosen_dirs:
                                chosen_dirs = [int(np.argmax(dir_counts))]
                            for di in chosen_dirs:
                                _, w2c = _camera_matrices(pos, pos + _AXIAL_6_DIRECTIONS[di])
                                _integrate_view(
                                    w2c,
                                    pos,
                                    origin_id,
                                    interior_focal,
                                    interior_near,
                                    far,
                                    probes_gpu,
                                    agree_gpu,
                                    uniq_agree_gpu,
                                    last_orig_gpu,
                                    first_ray_gpu,
                                    max_ang_gpu,
                                )
                                interior_frames += 1

                        c0, c2, u0, u2 = _snapshot()
                        cur_m0, cur_m2 = _cov_metric()
                        gain = 0.5 * ((prev_m0 - cur_m0) + (cur_m2 - prev_m2))
                        if gain < min_gain:
                            low_gain_streak += 1
                            if low_gain_streak >= patience:
                                stop_reason = "patience"
                                break
                        else:
                            low_gain_streak = 0

            # Variant D: bounded local retry after main NBV pass if large c0 clusters remain.
            if (
                use_retry
                and len(probes_np) > 0
                and stop_reason in {"target_coverage", "patience", "max_positions"}
            ):
                if len(candidates) == 0:
                    candidates, grid, cell_size, dims = _build_nbv_candidate_pool(
                        points, opacity, lo, hi, normalization_scale, voxel_size
                    )
                if len(candidates) > 0:
                    budget_left = retry_budget_frames
                    tried_centers: list[np.ndarray] = []
                    no_gain_streak = 0
                    while budget_left > 0 and no_gain_streak < 2:
                        a_np = agree_gpu.cpu().numpy()
                        z_pts = probes_np[a_np == 0]
                        if len(z_pts) < min_retry_cluster_cells:
                            break
                        pt_lbl, counts = _cluster_cells(z_pts, coarse_cell_size)
                        selected_cid = None
                        for cid in np.argsort(-counts):
                            if int(counts[cid]) < min_retry_cluster_cells:
                                break
                            c_pts = z_pts[pt_lbl == int(cid)]
                            c_ctr = c_pts.mean(axis=0)
                            if any(
                                float(np.linalg.norm(c_ctr - prev_c)) < coarse_cell_size * 2.0
                                for prev_c in tried_centers
                            ):
                                continue
                            selected_cid = int(cid)
                            break
                        if selected_cid is None:
                            break
                        cl_pts = z_pts[pt_lbl == selected_cid]
                        cl_center = cl_pts.mean(axis=0)
                        tried_centers.append(cl_center)
                        available = np.ones(len(candidates), dtype=bool)
                        for prev in chosen_positions:
                            available &= np.linalg.norm(candidates - prev, axis=1) >= (
                                0.6 * normalization_scale
                            )
                        if not available.any():
                            break
                        avail_idx = np.nonzero(available)[0]
                        cl_sub = (
                            cl_pts
                            if len(cl_pts) <= 600
                            else cl_pts[rng.choice(len(cl_pts), 600, replace=False)]
                        )
                        sc = _score_candidates_weighted(
                            candidates[avail_idx],
                            cl_sub,
                            np.ones(len(cl_sub), dtype=np.float32),
                            grid,
                            lo,
                            cell_size,
                            dims,
                            normalization_scale,
                        )
                        if float(sc.max()) <= 0:
                            no_gain_streak += 1
                            continue
                        pos = candidates[int(avail_idx[int(np.argmax(sc))])]
                        chosen_positions.append(pos)
                        retry_positions += 1
                        origin_id = next_origin_id
                        next_origin_id += 1
                        dirs, _ = _aimed_directions_greedy(
                            pos,
                            cl_sub,
                            np.ones(len(cl_sub), dtype=np.float32),
                            width,
                            height,
                            interior_fov,
                            interior_near,
                            far,
                            grid,
                            lo,
                            cell_size,
                            dims,
                            normalization_scale,
                            max_dirs=min(2, budget_left),
                            min_gain_frac=0.0,
                            total_probes=max(len(cl_pts), 1),
                            candidate_targets=cl_center[None, :],
                        )
                        if not dirs:
                            no_gain_streak += 1
                            continue
                        prev_z = int((agree_gpu == 0).sum().item())
                        for d in dirs:
                            _, w2c = _camera_matrices(pos, pos + d)
                            _integrate_view(
                                w2c,
                                pos,
                                origin_id,
                                interior_focal,
                                interior_near,
                                far,
                                probes_gpu,
                                agree_gpu,
                                uniq_agree_gpu,
                                last_orig_gpu,
                                first_ray_gpu,
                                max_ang_gpu,
                            )
                            retry_frames += 1
                            budget_left -= 1
                        new_z = int((agree_gpu == 0).sum().item())
                        c0, c2, u0, u2 = _snapshot()
                        if (prev_z - new_z) < 10:
                            no_gain_streak += 1
                        else:
                            no_gain_streak = 0
                    if retry_frames > 0:
                        stop_reason = f"{stop_reason}+retry({retry_frames}f)"

            # Final independent-observation & residual-cluster telemetry.
            agree_np = agree_gpu.cpu().numpy()
            uniq_np = uniq_agree_gpu.cpu().numpy()
            ang_np = max_ang_gpu.cpu().numpy()
            redundant_ge2_mask = (agree_np >= 2) & (uniq_np < 2)
            multi_uniq_mask = uniq_np >= 2
            angles_multi = ang_np[multi_uniq_mask]
            zero_pts = probes_np[agree_np == 0]
            under2_pts = probes_np[agree_np < 2]
            tile_record.update(
                {
                    "probes": int(len(probes_np)),
                    "probes_pre_cap": pre_cap_count,
                    "probes_was_capped": was_capped,
                    "orbit_frames": orbit_frames,
                    "interior_positions": interior_positions,
                    "interior_frames": interior_frames,
                    "retry_positions": retry_positions,
                    "retry_frames": retry_frames,
                    "total_frames": orbit_frames + interior_frames + retry_frames,
                    "total_pixels": (orbit_frames + interior_frames + retry_frames)
                    * width
                    * height,
                    "stop_reason": stop_reason,
                    "post_orbit_c0": round(post_orbit_snap[0], 5),
                    "post_orbit_c2": round(post_orbit_snap[1], 5),
                    "post_orbit_u0": round(post_orbit_snap[2], 5),
                    "post_orbit_u2": round(post_orbit_snap[3], 5),
                    "final_c0": round(c0, 5),
                    "final_c2": round(c2, 5),
                    "final_u0": round(u0, 5),
                    "final_u2": round(u2, 5),
                    "redundant_raw_ge2_uniq_lt2_count": int(redundant_ge2_mask.sum()),
                    "redundant_raw_ge2_uniq_lt2_frac_of_raw_ge2": round(
                        float(redundant_ge2_mask.sum() / max(int((agree_np >= 2).sum()), 1)), 5
                    ),
                    "ray_angle_deg_p25": round(float(np.percentile(angles_multi, 25)), 2)
                    if len(angles_multi)
                    else None,
                    "ray_angle_deg_median": round(float(np.median(angles_multi)), 2)
                    if len(angles_multi)
                    else None,
                    "ray_angle_deg_p75": round(float(np.percentile(angles_multi, 75)), 2)
                    if len(angles_multi)
                    else None,
                    "ray_angle_deg_p90": round(float(np.percentile(angles_multi, 90)), 2)
                    if len(angles_multi)
                    else None,
                    "obs_stats": obs_stats,
                    "residual_clusters_c0": _cluster_summary(zero_pts, coarse_cell_size),
                    "residual_clusters_lt2": _cluster_summary(under2_pts, coarse_cell_size),
                    "tile_seconds": round(time.perf_counter() - t0_tile, 2),
                }
            )
            telemetry_tiles.append(tile_record)
            del probes_gpu, agree_gpu, uniq_agree_gpu, last_orig_gpu, first_ray_gpu, max_ang_gpu

        intrinsic_cache.clear()
        gpu_state.clear()
        del points_gpu, scales_gpu, quaternions_gpu, opacity_gpu, colors_gpu
        if not valid_depth_pixels:
            if not shared_grid_backend:
                del volume
            return np.empty((0, 3)), np.empty((0, 3), dtype=np.int64), 0
        if shared_grid_backend:
            return np.empty((0, 3)), np.empty((0, 3), dtype=np.int64), valid_depth_pixels
        try:
            mesh = (
                volume.extract_triangle_mesh(weight_threshold=weight_threshold)
                if tensor_backend
                else volume.extract_triangle_mesh()
            )
        except RuntimeError as exc:
            if tensor_backend and "Tensor has shape {0}" in str(exc):
                return np.empty((0, 3)), np.empty((0, 3), dtype=np.int64), valid_depth_pixels
            raise
        if tensor_backend:
            o3d.core.cuda.synchronize()
            vertices = np.asarray(
                mesh.vertex.positions.to(o3d.core.Device("CPU:0")).numpy(), dtype=np.float64
            )
            triangles = np.asarray(
                mesh.triangle.indices.to(o3d.core.Device("CPU:0")).numpy(), dtype=np.int64
            )
            del volume, mesh
            if not len(triangles):
                return np.empty((0, 3)), np.empty((0, 3), dtype=np.int64), valid_depth_pixels
            return vertices, triangles, valid_depth_pixels
        del volume
        if not mesh.has_triangles():
            return np.empty((0, 3)), np.empty((0, 3), dtype=np.int64), valid_depth_pixels
        return (
            np.asarray(mesh.vertices, dtype=np.float64),
            np.asarray(mesh.triangles, dtype=np.int64),
            valid_depth_pixels,
        )

    return _instrumented_render_tile_mesh


def summarize_telemetry(tiles: list[dict[str, Any]]) -> dict[str, Any]:
    if not tiles:
        return {}
    total_probes = sum(t["probes"] for t in tiles)
    total_raw_ge2 = sum(int(round(t["final_c2"] * t["probes"])) for t in tiles)
    total_redundant = sum(t["redundant_raw_ge2_uniq_lt2_count"] for t in tiles)
    total_obs = {
        k: sum(t["obs_stats"][k] for t in tiles)
        for k in (
            "obs_valid_match",
            "obs_invalid_pixel",
            "obs_nearer_occluder",
            "obs_deeper_conflict",
        )
    }
    stop_counts: dict[str, int] = {}
    for t in tiles:
        sr = t["stop_reason"]
        stop_counts[sr] = stop_counts.get(sr, 0) + 1
    return {
        "tile_count": len(tiles),
        "capped_tiles": sum(1 for t in tiles if t["probes_was_capped"]),
        "total_probes": total_probes,
        "total_probes_pre_cap": sum(t["probes_pre_cap"] for t in tiles),
        "total_orbit_frames": sum(t["orbit_frames"] for t in tiles),
        "total_interior_positions": sum(t["interior_positions"] for t in tiles),
        "total_interior_frames": sum(t["interior_frames"] for t in tiles),
        "total_retry_positions": sum(t["retry_positions"] for t in tiles),
        "total_retry_frames": sum(t["retry_frames"] for t in tiles),
        "total_frames": sum(t["total_frames"] for t in tiles),
        "total_pixels": sum(t["total_pixels"] for t in tiles),
        "stop_reasons": stop_counts,
        "weighted_post_orbit_c0": round(
            sum(t["post_orbit_c0"] * t["probes"] for t in tiles) / max(total_probes, 1), 5
        ),
        "weighted_post_orbit_c2": round(
            sum(t["post_orbit_c2"] * t["probes"] for t in tiles) / max(total_probes, 1), 5
        ),
        "weighted_final_c0": round(
            sum(t["final_c0"] * t["probes"] for t in tiles) / max(total_probes, 1), 5
        ),
        "weighted_final_c2": round(
            sum(t["final_c2"] * t["probes"] for t in tiles) / max(total_probes, 1), 5
        ),
        "weighted_final_u0": round(
            sum(t["final_u0"] * t["probes"] for t in tiles) / max(total_probes, 1), 5
        ),
        "weighted_final_u2": round(
            sum(t["final_u2"] * t["probes"] for t in tiles) / max(total_probes, 1), 5
        ),
        "total_redundant_raw_ge2_uniq_lt2": total_redundant,
        "redundant_frac_of_raw_ge2": round(total_redundant / max(total_raw_ge2, 1), 5),
        "max_residual_cluster_c0": max(t["residual_clusters_c0"]["largest"] for t in tiles),
        "max_residual_cluster_lt2": max(t["residual_clusters_lt2"]["largest"] for t in tiles),
        "total_clusters_ge10_c0": sum(t["residual_clusters_c0"]["clusters_ge10"] for t in tiles),
        "total_clusters_ge10_lt2": sum(t["residual_clusters_lt2"]["clusters_ge10"] for t in tiles),
        "obs_stats": total_obs,
        "median_ray_angle_deg": round(
            float(
                np.median(
                    [
                        t["ray_angle_deg_median"]
                        for t in tiles
                        if t["ray_angle_deg_median"] is not None
                    ]
                )
            ),
            2,
        )
        if any(t["ray_angle_deg_median"] is not None for t in tiles)
        else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scene", required=True, choices=sorted(SCENES))
    parser.add_argument("--variant", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--orbit-views", type=int, default=None)
    parser.add_argument("--max-positions", type=int, default=None)
    parser.add_argument("--target-coverage", type=float, default=None)
    parser.add_argument("--min-gain", type=float, default=None)
    parser.add_argument("--patience", type=int, default=None)
    parser.add_argument("--retry-budget-frames", type=int, default=8)
    parser.add_argument("--min-retry-cluster-cells", type=int, default=20)
    parser.add_argument("--max-aimed-dirs", type=int, default=4)
    parser.add_argument("--save-raw", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    ply_path, cfg_path = SCENES[args.scene]
    cfg = load_config(cfg_path)
    nbv_cfg = cfg["pipelines"]["reconstruction"]["virtual_depth"].setdefault("nbv", {})
    if args.orbit_views is not None:
        nbv_cfg["orbit_views"] = args.orbit_views
    if args.max_positions is not None:
        nbv_cfg["max_positions"] = args.max_positions
    if args.target_coverage is not None:
        nbv_cfg["target_coverage"] = args.target_coverage
    if args.min_gain is not None:
        nbv_cfg["min_gain"] = args.min_gain
    if args.patience is not None:
        nbv_cfg["patience"] = args.patience

    out_dir = OUT_ROOT / args.variant / args.scene
    work_dir = OUT_ROOT / "_work" / args.variant / args.scene
    out_dir.mkdir(parents=True, exist_ok=True)
    work_dir.mkdir(parents=True, exist_ok=True)
    out_usdc = out_dir / f"{args.scene}.usdc"
    raw_usdc = out_dir / f"{args.scene}_raw.usdc"
    report_path = out_dir / "report.json"
    telemetry_path = out_dir / "telemetry.json"

    telemetry_tiles: list[dict[str, Any]] = []
    orig_render = stitched_mod._render_tile_mesh
    stitched_mod._render_tile_mesh = make_instrumented_render_tile_mesh(
        args.variant,
        telemetry_tiles,
        retry_budget_frames=args.retry_budget_frames,
        min_retry_cluster_cells=args.min_retry_cluster_cells,
        max_aimed_dirs=args.max_aimed_dirs,
    )

    def _capture(stage, key, verts, faces):
        if args.save_raw and stage == "stitched":
            raw_mesh = mesh_from_arrays(verts, faces)
            save_mesh_atomic(raw_mesh, raw_usdc, cfg, overwrite=True)
            if telemetry_tiles:
                summary = summarize_telemetry(telemetry_tiles)
                telemetry_path.write_text(
                    json.dumps({"summary": summary, "tiles": telemetry_tiles}, indent=2) + "\n",
                    encoding="utf-8",
                )

    try:
        report = stitched_mod._reconstruct_stitched(
            ply_path,
            out_usdc,
            cfg,
            args.device,
            work_dir,
            report_path,
            args.overwrite,
            profiler=None,
            capture=_capture if args.save_raw else None,
        )
    finally:
        stitched_mod._render_tile_mesh = orig_render

    report_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    summary = summarize_telemetry(telemetry_tiles)
    telemetry_path.write_text(
        json.dumps({"summary": summary, "tiles": telemetry_tiles}, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"[eval-done] {args.variant}/{args.scene}")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
