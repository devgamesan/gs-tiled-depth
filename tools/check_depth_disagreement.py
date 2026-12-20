#!/usr/bin/env python3
"""Stage 4a diagnostic: evaluate whether |expected - median| predicts held-out errors.

Also checks per-cell floor RMS breakdown on Study Cafe across baseline/control/retry.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import open3d as o3d
import torch
from scipy.stats import pearsonr, spearmanr

from gs_tiled_depth.config import load_config
from gs_tiled_depth.gaussian_geometry import (
    _UP_Y_TO_Z,
    _activated_opacity,
    _transformed_quaternions,
)
from gs_tiled_depth.meshio import load_mesh
from gs_tiled_depth.plyio import read_gaussian_ply
from gs_tiled_depth.virtual_depth import _render_depth_view, _valid_depth

REPO_ROOT = Path("/home/tadashi/develop/gs-tiled-depth")
OUT_ROOT = Path("/home/tadashi/Desktop/3D_RESULT/issue-170")

SCENES = {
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
}


def _auroc(scores: np.ndarray, labels: np.ndarray) -> float | None:
    pos = labels.astype(bool)
    n_pos = int(pos.sum())
    n_neg = int((~pos).sum())
    if n_pos == 0 or n_neg == 0:
        return None
    # Rank-based AUROC (Mann-Whitney U), fast on subsampled arrays.
    order = np.argsort(scores)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(scores) + 1, dtype=np.float64)
    u = float(ranks[pos].sum() - n_pos * (n_pos + 1) / 2.0)
    return round(u / (n_pos * n_neg), 4)


def check_expected_vs_median(scene_name: str, device: str = "cuda:0") -> dict[str, Any]:
    from gsplat import rasterization

    heldout = np.load(OUT_ROOT / "_heldout" / f"{scene_name}_views.npz")
    med_depths = heldout["depths"]
    valids = heldout["valids"]
    w2cs = heldout["w2cs"]
    c2ws = heldout["c2ws"]
    intr = heldout["intr"]
    near = float(heldout["near"])
    far = float(heldout["far"])
    center = heldout["center"]
    scale = float(heldout["scale"])
    coord_tx = heldout["coord_tx"]

    ply_path, cfg_path = SCENES[scene_name]
    cfg = load_config(cfg_path)
    up_axis = cfg["scene"]["up_axis"]
    data = read_gaussian_ply(ply_path)
    src_pts = data.positions.astype(np.float64)
    rot_pts = src_pts @ (_UP_Y_TO_Z if up_axis == "Y" else np.eye(3)).T
    pts_n = ((rot_pts - center) * scale).astype(np.float32)
    scales_log = np.column_stack([data.columns[f"scale_{a}"] for a in range(3)]).astype(np.float64)
    scales_n = (np.exp(scales_log) * scale).astype(np.float32)
    quats_n = _transformed_quaternions(data, slice(None), up_axis)
    opacity = _activated_opacity(data.columns, slice(None))

    n_views, height, width = med_depths.shape
    dev = torch.device(device)
    pts_g = torch.as_tensor(pts_n, device=dev)
    sc_g = torch.as_tensor(scales_n, device=dev)
    q_g = torch.as_tensor(quats_n, device=dev)
    op_g = torch.as_tensor(opacity, device=dev)
    col_g = torch.zeros((len(pts_n), 3), dtype=torch.float32, device=dev)
    intr_g = torch.as_tensor(intr, dtype=torch.float32, device=dev).unsqueeze(0)

    exp_depths = []
    exp_valids = []
    with torch.inference_mode():
        for w2c in w2cs:
            vm = torch.as_tensor(w2c, dtype=torch.float32, device=dev)
            d, a = _render_depth_view(
                rasterization,
                pts_g,
                q_g,
                sc_g,
                op_g,
                col_g,
                vm,
                intr_g,
                width,
                height,
                near,
                far,
                "expected",
            )
            val = _valid_depth(d, a, near, far, 0.5)
            exp_depths.append(d.cpu().numpy().astype(np.float32))
            exp_valids.append(val.cpu().numpy().astype(bool))
    del pts_g, sc_g, q_g, op_g, col_g
    torch.cuda.empty_cache()

    mesh_path = OUT_ROOT / "baseline" / scene_name / f"{scene_name}.usdc"
    mesh = load_mesh(mesh_path)
    v_n = ((np.asarray(mesh.vertices, dtype=np.float64) @ coord_tx.T) - center) * scale
    f = np.asarray(mesh.faces, dtype=np.uint32)
    sc = o3d.t.geometry.RaycastingScene()
    sc.add_triangles(
        o3d.core.Tensor(np.ascontiguousarray(v_n, dtype=np.float32)),
        o3d.core.Tensor(np.ascontiguousarray(f, dtype=np.uint32)),
    )

    fx, fy = float(intr[0, 0]), float(intr[1, 1])
    cx, cy = float(intr[0, 2]), float(intr[1, 2])
    cols = (np.arange(width, dtype=np.float32) + 0.5 - cx) / fx
    rows = (np.arange(height, dtype=np.float32) + 0.5 - cy) / fy
    gx, gy = np.meshgrid(cols, rows)
    cam_dirs = np.stack([gx, gy, np.ones_like(gx)], axis=-1)

    diff_list = []
    err_list = []
    missed_list = []
    diff_for_miss = []
    for vi in range(n_views):
        mv = valids[vi] & exp_valids[vi]
        if not mv.any():
            continue
        c2w = c2ws[vi]
        raw_d = cam_dirs @ c2w[:3, :3].astype(np.float32).T
        norms = np.linalg.norm(raw_d, axis=-1, keepdims=True)
        unit_d = raw_d / norms
        origins = np.broadcast_to(c2w[:3, 3].astype(np.float32), unit_d.shape)
        rays = np.ascontiguousarray(np.concatenate([origins, unit_d], axis=-1), dtype=np.float32)
        t_hit = sc.cast_rays(o3d.core.Tensor(rays))["t_hit"].numpy().reshape(height, width)
        mesh_z = np.where(np.isfinite(t_hit), t_hit / norms[..., 0], np.inf)
        hit = mv & np.isfinite(mesh_z) & (mesh_z >= near * 0.5) & (mesh_z <= far * 1.1)
        d_em = np.abs(exp_depths[vi] - med_depths[vi]) / scale
        diff_for_miss.append(d_em[mv])
        missed_list.append((~hit[mv]).astype(np.int8))
        if hit.any():
            diff_list.append(d_em[hit])
            err_list.append(np.abs(mesh_z[hit] - med_depths[vi][hit]) / scale)

    diffs = np.concatenate(diff_list)
    errs = np.concatenate(err_list)
    all_d = np.concatenate(diff_for_miss)
    all_m = np.concatenate(missed_list)

    # Subsample deterministically for fast rank-based stats.
    rng = np.random.default_rng(170)
    idx = rng.choice(len(diffs), min(200_000, len(diffs)), replace=False)
    ds, es = diffs[idx], errs[idx]
    idx_m = rng.choice(len(all_d), min(200_000, len(all_d)), replace=False)
    dm, mm = all_d[idx_m], all_m[idx_m]

    return {
        "n_hit_pixels": int(len(diffs)),
        "n_valid_pixels": int(len(all_d)),
        "exp_med_diff_median_m": round(float(np.median(diffs)), 4),
        "exp_med_diff_p95_m": round(float(np.percentile(diffs, 95)), 4),
        "spearman_r": round(float(spearmanr(ds, es).statistic), 4),
        "pearson_r": round(float(pearsonr(ds, es).statistic), 4),
        "auroc_err_gt_005m": _auroc(ds, es > 0.05),
        "auroc_err_gt_010m": _auroc(ds, es > 0.10),
        "auroc_missed_surface": _auroc(dm, mm),
        "missed_rate_pct": round(100.0 * float(all_m.mean()), 2),
    }


def check_cafe_floor_cells() -> dict[str, Any]:
    ply_path, _ = SCENES["cafe"]
    data = read_gaussian_ply(ply_path)
    op5_list = []
    for s in range(0, data.count, 1_000_000):
        sl = slice(s, min(s + 1_000_000, data.count))
        op = _activated_opacity(data.columns, sl)
        m = op >= 0.5
        if m.any():
            op5_list.append(data.positions_at(sl)[m])
    op5 = np.vstack(op5_list).astype(np.float64)
    bins = np.floor(op5[:, [0, 2]] / 2.0).astype(np.int64)
    uniq, inv, counts = np.unique(bins, axis=0, return_inverse=True, return_counts=True)
    cells = []
    for ci in np.nonzero(counts >= 200)[0]:
        ys = op5[inv == ci, 1]
        y05 = float(np.percentile(ys, 5))
        band = ys[(ys >= y05 - 0.15) & (ys <= y05 + 0.35)]
        if len(band) >= 150 and float(np.percentile(band, 95) - np.percentile(band, 5)) < 0.25:
            cells.append((int(uniq[ci, 0]), int(uniq[ci, 1]), float(np.median(band))))

    variants = ["baseline", "control_matched", "var_d_retry", "var_ad_both"]
    scenes = {}
    origin = None
    for var in variants:
        p = OUT_ROOT / var / "cafe" / "cafe.usdc"
        if not p.exists():
            continue
        m = load_mesh(p)
        v = np.asarray(m.vertices, dtype=np.float64)
        f = np.asarray(m.faces, dtype=np.uint32)
        if origin is None:
            origin = v.mean(axis=0)
        sc = o3d.t.geometry.RaycastingScene()
        sc.add_triangles(
            o3d.core.Tensor(np.ascontiguousarray(v - origin, dtype=np.float32)),
            o3d.core.Tensor(np.ascontiguousarray(f, dtype=np.uint32)),
        )
        scenes[var] = sc

    ax = np.linspace(0.05, 1.95, 20)
    gx, gz = np.meshgrid(ax, ax)
    gx, gz = gx.ravel(), gz.ravel()
    design = np.column_stack([gx, gz, np.ones_like(gx)])
    per_cell = []
    for bx, bz, mid_y in cells:
        rays = np.zeros((len(gx), 6), dtype=np.float32)
        rays[:, 0] = bx * 2.0 + gx - origin[0]
        rays[:, 1] = mid_y + 0.35 - origin[1]
        rays[:, 2] = bz * 2.0 + gz - origin[2]
        rays[:, 4] = -1.0
        row: dict[str, Any] = {"cell": [bx, bz]}
        for var, sc in scenes.items():
            th = sc.cast_rays(o3d.core.Tensor(rays))["t_hit"].numpy()
            valid = np.isfinite(th) & (th >= 0.0) & (th <= 0.7)
            if int(valid.sum()) < 320:
                row[var] = None
                continue
            Dv = design[valid]
            h = (mid_y + 0.35) - th[valid]
            resid = h - Dv @ np.linalg.lstsq(Dv, h, rcond=None)[0]
            row[var] = round(float(np.sqrt(np.mean(resid**2))), 5)
        if any(row.get(v) is not None for v in scenes):
            per_cell.append(row)
    return {"variants": list(scenes.keys()), "cells": per_cell}


def main() -> None:
    out: dict[str, Any] = {"expected_vs_median": {}, "cafe_floor_cells": {}}
    for scene in ("cafe", "trieste"):
        print(f"[stage4a] checking |expected - median| on {scene}...")
        out["expected_vs_median"][scene] = check_expected_vs_median(scene)
        print(json.dumps(out["expected_vs_median"][scene], indent=2))
    print("[stage4a] checking cafe per-cell floor RMS...")
    out["cafe_floor_cells"] = check_cafe_floor_cells()
    for row in out["cafe_floor_cells"]["cells"]:
        print(row)
    out_path = OUT_ROOT / "stage4a_diag.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n")
    print(f"[stage4a] wrote {out_path}")


if __name__ == "__main__":
    main()
