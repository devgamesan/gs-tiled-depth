#!/usr/bin/env python3
"""Score Issue #170 USDC meshes (raw & final) and held-out reprojection consistency."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import open3d as o3d
import torch
from scipy import ndimage
from scipy.spatial import cKDTree

from gs_tiled_depth.config import load_config
from gs_tiled_depth.gaussian_geometry import (
    _UP_Y_TO_Z,
    _activated_opacity,
    _normalize_scene_bounds,
    _transformed_quaternions,
)
from gs_tiled_depth.meshio import load_mesh
from gs_tiled_depth.meshops import edge_topology_counts
from gs_tiled_depth.plyio import read_gaussian_ply
from gs_tiled_depth.virtual_depth import (
    _camera_matrices,
    _fibonacci_directions,
    _focal_for_fov,
    _render_depth_view,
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


def compute_boundary_loops(faces: np.ndarray, vertices: np.ndarray) -> dict[str, Any]:
    if len(faces) == 0:
        return {
            "bnd_edges": 0,
            "bnd_len": 0.0,
            "loops": 0,
            "lt_01": 0,
            "mid_01_05": 0,
            "ge_05": 0,
        }
    edges = np.vstack([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    edges_sorted = np.sort(edges, axis=1)
    # Use int64 packing for fast unique edge counts.
    n_v = int(len(vertices)) + 1
    keys = edges_sorted[:, 0].astype(np.int64) * n_v + edges_sorted[:, 1].astype(np.int64)
    uniq, counts = np.unique(keys, return_counts=True)
    bnd_keys = uniq[counts == 1]
    if len(bnd_keys) == 0:
        return {
            "bnd_edges": 0,
            "bnd_len": 0.0,
            "loops": 0,
            "lt_01": 0,
            "mid_01_05": 0,
            "ge_05": 0,
        }
    u = bnd_keys // n_v
    v = bnd_keys % n_v
    lens = np.linalg.norm(vertices[v] - vertices[u], axis=1)
    bnd_len = float(lens.sum())

    adj: dict[int, list[int]] = {}
    for a, b in zip(u.tolist(), v.tolist(), strict=True):
        adj.setdefault(a, []).append(b)
        adj.setdefault(b, []).append(a)

    visited: set[int] = set()
    lt_01 = mid_01_05 = ge_05 = loops = 0
    for start in adj:
        if start in visited:
            continue
        stack = [start]
        comp: list[int] = []
        visited.add(start)
        while stack:
            cur = stack.pop()
            comp.append(cur)
            for nb in adj.get(cur, ()):
                if nb not in visited:
                    visited.add(nb)
                    stack.append(nb)
        if len(comp) < 3:
            continue
        loops += 1
        pts = vertices[np.asarray(comp, dtype=np.int64)]
        diag = float(np.linalg.norm(pts.max(axis=0) - pts.min(axis=0)))
        if diag < 0.1:
            lt_01 += 1
        elif diag < 0.5:
            mid_01_05 += 1
        else:
            ge_05 += 1

    return {
        "bnd_edges": int(len(bnd_keys)),
        "bnd_len": round(bnd_len, 1),
        "loops": loops,
        "lt_01": lt_01,
        "mid_01_05": mid_01_05,
        "ge_05": ge_05,
    }


def load_ply_probes_and_tree(ply_path: Path, voxel_size: float = 0.05):
    data = read_gaussian_ply(ply_path)
    hi_list = []
    op5_list = []
    for start in range(0, data.count, 1_000_000):
        stop = min(start + 1_000_000, data.count)
        sl = slice(start, stop)
        op = _activated_opacity(data.columns, sl)
        pts = data.positions_at(sl)
        hi = op >= 0.8
        if hi.any():
            hi_list.append(pts[hi])
        m5 = op >= 0.5
        if m5.any():
            op5_list.append(pts[m5])
    hi_pts = np.vstack(hi_list) if hi_list else np.empty((0, 3), dtype=np.float32)
    op5_pts = (
        np.vstack(op5_list).astype(np.float64) if op5_list else np.empty((0, 3), dtype=np.float64)
    )
    if len(hi_pts) > 0:
        cells = np.floor(hi_pts / voxel_size).astype(np.int64)
        _, uniq = np.unique(cells, axis=0, return_index=True)
        uniq.sort()
        probes = hi_pts[uniq].astype(np.float32)
    else:
        probes = np.empty((0, 3), dtype=np.float32)
    tree = cKDTree(data.positions.astype(np.float32))
    return probes, tree, op5_pts


def score_mesh_vs_gaussians(mesh_path: Path, probes: np.ndarray, tree: cKDTree) -> dict[str, Any]:
    import trimesh

    mesh = load_mesh(mesh_path)
    v = np.asarray(mesh.vertices, dtype=np.float64)
    f = np.asarray(mesh.faces, dtype=np.int64)
    if len(f) == 0:
        return {"empty": True}
    origin = v.mean(axis=0)
    sc = o3d.t.geometry.RaycastingScene()
    sc.add_triangles(
        o3d.core.Tensor(np.ascontiguousarray(v - origin, dtype=np.float32)),
        o3d.core.Tensor(np.ascontiguousarray(f, dtype=np.uint32)),
    )
    # Gaussian-to-mesh proxy distance
    d_list = []
    batch = 100_000
    for s in range(0, len(probes), batch):
        q = o3d.core.Tensor(np.ascontiguousarray(probes[s : s + batch] - origin, dtype=np.float32))
        d_list.append(sc.compute_distance(q).numpy())
    g2m = np.concatenate(d_list) if d_list else np.empty(0, dtype=np.float32)

    # Unsupported mesh area proxy
    tri_mesh = trimesh.Trimesh(vertices=v, faces=f, process=False)
    samples, _ = trimesh.sample.sample_surface(tri_mesh, 100_000, seed=42)
    m2g, _ = tree.query(samples.astype(np.float32), workers=-1)
    area = float(tri_mesh.area)

    bnd = compute_boundary_loops(f, v)
    topo = edge_topology_counts(f, len(v))

    return {
        "vertices": len(v),
        "faces": len(f),
        "area": round(area, 2),
        "W025_pct": round(100.0 * float((g2m <= 0.025).mean()), 2) if len(g2m) else 0.0,
        "W05_pct": round(100.0 * float((g2m <= 0.05).mean()), 2) if len(g2m) else 0.0,
        "B10_pct": round(100.0 * float((g2m > 0.10).mean()), 2) if len(g2m) else 0.0,
        "medG2M": round(float(np.median(g2m)), 4) if len(g2m) else None,
        "unsup_pct": round(100.0 * float((m2g > 0.10).mean()), 2) if len(m2g) else 0.0,
        "non_manifold_edges": topo["non_manifold_edges"],
        **bnd,
    }


def eval_floor_rms_single(op5_pts: np.ndarray, mesh_path: Path) -> dict[str, Any]:
    if len(op5_pts) == 0:
        return {}
    mesh = load_mesh(mesh_path)
    v = np.asarray(mesh.vertices, dtype=np.float64)
    f = np.asarray(mesh.faces, dtype=np.int64)
    if len(f) == 0:
        return {}
    bins = np.floor(op5_pts[:, [0, 2]] / 2.0).astype(np.int64)
    uniq, inv, counts = np.unique(bins, axis=0, return_inverse=True, return_counts=True)
    cells = []
    for ci in np.nonzero(counts >= 200)[0]:
        ys = op5_pts[inv == ci, 1]
        y05 = float(np.percentile(ys, 5))
        band = ys[(ys >= y05 - 0.15) & (ys <= y05 + 0.35)]
        if len(band) >= 150:
            span = float(np.percentile(band, 95) - np.percentile(band, 5))
            if span < 0.25:
                cells.append((uniq[ci, 0], uniq[ci, 1], float(np.median(band))))
    if not cells:
        return {"cells": 0}
    origin = v.mean(axis=0)
    sc = o3d.t.geometry.RaycastingScene()
    sc.add_triangles(
        o3d.core.Tensor(np.ascontiguousarray(v - origin, dtype=np.float32)),
        o3d.core.Tensor(np.ascontiguousarray(f, dtype=np.uint32)),
    )
    ax = np.linspace(0.05, 1.95, 20)
    gx, gz = np.meshgrid(ax, ax)
    gx, gz = gx.ravel(), gz.ravel()
    design = np.column_stack([gx, gz, np.ones_like(gx)])
    rms_list = []
    for bx, bz, mid_y in cells:
        rays = np.zeros((len(gx), 6), dtype=np.float32)
        rays[:, 0] = bx * 2.0 + gx - origin[0]
        rays[:, 1] = mid_y + 0.35 - origin[1]
        rays[:, 2] = bz * 2.0 + gz - origin[2]
        rays[:, 4] = -1.0
        th = sc.cast_rays(o3d.core.Tensor(rays))["t_hit"].numpy()
        valid = np.isfinite(th) & (th >= 0.0) & (th <= 0.7)
        if int(valid.sum()) < 320:
            continue
        Dv = design[valid]
        h = (mid_y + 0.35) - th[valid]
        resid = h - Dv @ np.linalg.lstsq(Dv, h, rcond=None)[0]
        rms_list.append(float(np.sqrt(np.mean(resid**2))))
    if not rms_list:
        return {"cells": 0}
    arr = np.asarray(rms_list)
    return {
        "cells": len(rms_list),
        "median_rms": round(float(np.median(arr)), 5),
        "p90_rms": round(float(np.percentile(arr, 90)), 5),
    }


def _ensure_heldout_views(scene_name: str, device: str = "cuda:0") -> Path:
    """Render and cache deterministic held-out 3DGS median depth views per scene."""
    cache_path = OUT_ROOT / "_heldout" / f"{scene_name}_views.npz"
    if cache_path.exists():
        return cache_path
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    ply_path, cfg_path = SCENES[scene_name]
    cfg = load_config(cfg_path)
    up_axis = cfg["scene"]["up_axis"]
    coord_tx = _UP_Y_TO_Z if up_axis == "Y" else np.eye(3)

    from gsplat import rasterization

    data = read_gaussian_ply(ply_path)
    src_pts = data.positions.astype(np.float64)
    rot_pts = src_pts @ coord_tx.T
    center, scale, _, _ = _normalize_scene_bounds(src_pts.min(axis=0), src_pts.max(axis=0), up_axis)
    pts_n = ((rot_pts - center) * scale).astype(np.float32)
    scales_log = np.column_stack([data.columns[f"scale_{a}"] for a in range(3)]).astype(np.float64)
    scales_n = (np.exp(scales_log) * scale).astype(np.float32)
    quats_n = _transformed_quaternions(data, slice(None), up_axis)
    opacity = _activated_opacity(data.columns, slice(None))

    # Deterministic 12 held-out poses: 6 oblique mid-range + 6 low-elevation offset (different from Fibonacci orbit).
    lo = np.percentile(pts_n, 2, axis=0)
    hi = np.percentile(pts_n, 98, axis=0)
    mid = 0.5 * (lo + hi)
    span = np.maximum(hi - lo, 0.5 * scale)
    radius = float(np.linalg.norm(span)) * 0.5
    rng = np.random.default_rng(1700 + hash(scene_name) % 997)
    width, height = 512, 512
    fov_deg = 70.0
    focal = _focal_for_fov(height, fov_deg)
    intr = np.array(
        [[focal, 0.0, width / 2.0], [0.0, focal, height / 2.0], [0.0, 0.0, 1.0]], dtype=np.float64
    )
    near = 0.05 * scale
    far = max(radius * 3.0, 1.0)

    # 6 exterior oblique poses rotated off Fibonacci axes
    fib = _fibonacci_directions(6)
    rot_z = np.array(
        [
            [math.cos(0.45), -math.sin(0.45), 0.0],
            [math.sin(0.45), math.cos(0.45), 0.0],
            [0.0, 0.0, 1.0],
        ]
    )
    poses_c2w = []
    for d in fib @ rot_z.T:
        eye = mid + d * (radius * 1.4)
        c2w, w2c = _camera_matrices(eye, mid)
        poses_c2w.append((c2w, w2c))
    # 6 interior-like poses looking horizontally/slightly downward from free-space-ish offsets
    op_mask = opacity >= 0.25
    tree = cKDTree(pts_n[op_mask] if op_mask.sum() >= 500 else pts_n)
    added = 0
    for _ in range(400):
        if added >= 6:
            break
        cand = lo + rng.uniform(0.18, 0.82, 3) * span
        dist, _ = tree.query(cand)
        if dist < 0.15 * scale:
            continue
        ang = float(rng.uniform(0.0, 2.0 * math.pi))
        dz = float(rng.uniform(-0.25, 0.15))
        look = np.array([math.cos(ang), math.sin(ang), dz])
        look /= np.linalg.norm(look)
        c2w, w2c = _camera_matrices(cand, cand + look)
        poses_c2w.append((c2w, w2c))
        added += 1

    dev = torch.device(device)
    pts_g = torch.as_tensor(pts_n, device=dev)
    sc_g = torch.as_tensor(scales_n, device=dev)
    q_g = torch.as_tensor(quats_n, device=dev)
    op_g = torch.as_tensor(opacity, device=dev)
    col_g = torch.zeros((len(pts_n), 3), dtype=torch.float32, device=dev)
    intr_g = torch.as_tensor(intr, dtype=torch.float32, device=dev).unsqueeze(0)

    depths = []
    valids = []
    w2cs = []
    c2ws = []
    with torch.inference_mode():
        for c2w, w2c in poses_c2w:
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
                "median",
            )
            val = _valid_depth(d, a, near, far, 0.5)
            depths.append(d.cpu().numpy().astype(np.float32))
            valids.append(val.cpu().numpy().astype(bool))
            w2cs.append(w2c.astype(np.float64))
            c2ws.append(c2w.astype(np.float64))
    del pts_g, sc_g, q_g, op_g, col_g
    torch.cuda.empty_cache()

    np.savez_compressed(
        cache_path,
        depths=np.stack(depths),
        valids=np.stack(valids),
        w2cs=np.stack(w2cs),
        c2ws=np.stack(c2ws),
        intr=intr,
        near=np.float64(near),
        far=np.float64(far),
        center=center,
        scale=np.float64(scale),
        coord_tx=coord_tx,
    )
    return cache_path


def eval_heldout_reproj(heldout_npz: Path, mesh_path: Path) -> dict[str, Any]:
    h = np.load(heldout_npz)
    depths = h["depths"]
    valids = h["valids"]
    c2ws = h["c2ws"]
    intr = h["intr"]
    near = float(h["near"])
    far = float(h["far"])
    center = h["center"]
    scale = float(h["scale"])
    coord_tx = h["coord_tx"]

    mesh = load_mesh(mesh_path)
    # Transform mesh into normalized Z-up frame matching heldout cameras.
    v_src = np.asarray(mesh.vertices, dtype=np.float64)
    v_n = ((v_src @ coord_tx.T) - center) * scale
    f = np.asarray(mesh.faces, dtype=np.uint32)
    if len(f) == 0:
        return {}
    sc = o3d.t.geometry.RaycastingScene()
    sc.add_triangles(
        o3d.core.Tensor(np.ascontiguousarray(v_n, dtype=np.float32)),
        o3d.core.Tensor(np.ascontiguousarray(f, dtype=np.uint32)),
    )

    n_views, height, width = depths.shape
    fx, fy = float(intr[0, 0]), float(intr[1, 1])
    cx, cy = float(intr[0, 2]), float(intr[1, 2])
    cols = (np.arange(width, dtype=np.float32) + 0.5 - cx) / fx
    rows = (np.arange(height, dtype=np.float32) + 0.5 - cy) / fy
    gx, gy = np.meshgrid(cols, rows)
    cam_dirs = np.stack([gx, gy, np.ones_like(gx)], axis=-1)

    abs_errs = []
    total_valid = 0
    total_hit = 0
    max_gap_px = 0
    per_view_overlap = []
    per_view_med = []

    for vi in range(n_views):
        gs_d = depths[vi]
        val = valids[vi]
        nv = int(val.sum())
        if nv == 0:
            continue
        c2w = c2ws[vi]
        rot = c2w[:3, :3].astype(np.float32)
        eye = c2w[:3, 3].astype(np.float32)
        # Note: Open3D ray t_hit scales with direction norm; normalize direction and convert back to optical z.
        raw_d = cam_dirs @ rot.T
        norms = np.linalg.norm(raw_d, axis=-1, keepdims=True)
        unit_d = raw_d / norms
        origins = np.broadcast_to(eye, unit_d.shape)
        rays = np.ascontiguousarray(np.concatenate([origins, unit_d], axis=-1), dtype=np.float32)
        t_hit = sc.cast_rays(o3d.core.Tensor(rays))["t_hit"].numpy().reshape(height, width)
        # Optical Z = t_hit / ||cam_dir||
        mesh_z = np.where(np.isfinite(t_hit), t_hit / norms[..., 0], np.inf)
        hit = val & np.isfinite(mesh_z) & (mesh_z >= near * 0.5) & (mesh_z <= far * 1.1)
        nh = int(hit.sum())
        total_valid += nv
        total_hit += nh
        per_view_overlap.append(nh / nv)
        if nh > 0:
            err = np.abs(mesh_z[hit] - gs_d[hit]) / scale  # Convert back to source meters
            abs_errs.append(err)
            per_view_med.append(float(np.median(err)))
        missed = val & ~hit
        if missed.any():
            lbl, num = ndimage.label(missed)
            if num > 0:
                cnts = np.bincount(lbl.ravel())[1:]
                max_gap_px = max(max_gap_px, int(cnts.max()))

    all_err = np.concatenate(abs_errs) if abs_errs else np.empty(0, dtype=np.float32)
    return {
        "views": n_views,
        "valid_overlap_pct": round(100.0 * total_hit / max(total_valid, 1), 2),
        "missed_surface_pct": round(100.0 * (1.0 - total_hit / max(total_valid, 1)), 2),
        "reproj_abs_median_m": round(float(np.median(all_err)), 4) if len(all_err) else None,
        "reproj_abs_p95_m": round(float(np.percentile(all_err, 95)), 4) if len(all_err) else None,
        "largest_gap_px": int(max_gap_px),
        "min_view_overlap_pct": round(100.0 * min(per_view_overlap), 2)
        if per_view_overlap
        else 0.0,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scene", required=True, choices=sorted(SCENES))
    parser.add_argument("--variants", nargs="+", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--include-raw", action="store_true")
    parser.add_argument("--skip-heldout", action="store_true")
    args = parser.parse_args()

    ply_path, _ = SCENES[args.scene]
    print(f"[score] loading PLY {args.scene}...")
    probes, tree, op5_pts = load_ply_probes_and_tree(ply_path, voxel_size=0.05)

    heldout_npz = None
    if not args.skip_heldout:
        print(f"[score] ensuring held-out views for {args.scene}...")
        heldout_npz = _ensure_heldout_views(args.scene, args.device)

    results: dict[str, Any] = {"scene": args.scene, "variants": {}}
    for var in args.variants:
        vdir = OUT_ROOT / var / args.scene
        final_path = vdir / f"{args.scene}.usdc"
        raw_path = vdir / f"{args.scene}_raw.usdc"
        report_path = vdir / "report.json"
        tel_path = vdir / "telemetry.json"
        if not final_path.exists():
            print(f"[score] SKIP missing {final_path}")
            continue
        entry: dict[str, Any] = {}
        entry["final"] = score_mesh_vs_gaussians(final_path, probes, tree)
        entry["floor_final"] = eval_floor_rms_single(op5_pts, final_path)
        if heldout_npz is not None:
            entry["heldout_final"] = eval_heldout_reproj(heldout_npz, final_path)
        if args.include_raw and raw_path.exists():
            entry["raw"] = score_mesh_vs_gaussians(raw_path, probes, tree)
            if heldout_npz is not None:
                entry["heldout_raw"] = eval_heldout_reproj(heldout_npz, raw_path)
        if report_path.exists():
            rep = json.loads(report_path.read_text())
            entry["cost"] = {
                "elapsed_s": round(float(rep.get("elapsed_seconds") or 0.0), 1),
                "depth_s": round(float(rep.get("tile_depth_generation_seconds") or 0.0), 1),
                "stitch_s": round(float(rep.get("stitching_seconds") or 0.0), 1),
                "post_s": round(float(rep.get("postprocess_elapsed_seconds") or 0.0), 1),
                "rss_gib": round((rep.get("cpu_peak_rss_bytes") or 0) / 1024**3, 2),
                "vram_mib": round((rep.get("gpu_peak_memory_bytes") or 0) / 1024**2, 1),
            }
        if tel_path.exists():
            entry["telemetry"] = json.loads(tel_path.read_text())["summary"]
        results["variants"][var] = entry
        out_json = OUT_ROOT / f"score_{args.scene}.json"
        # Merge with existing if present.
        if out_json.exists():
            prev = json.loads(out_json.read_text())
            prev["variants"].update(results["variants"])
            results = prev
        out_json.write_text(json.dumps(results, indent=2) + "\n")
        print(
            f"[score] {args.scene}/{var}: final_W05={entry['final']['W05_pct']}%, "
            f"bndLen={entry['final']['bnd_len']}, ge05={entry['final']['ge_05']}, "
            f"ho_ovl={entry.get('heldout_final', {}).get('valid_overlap_pct')}%"
        )


if __name__ == "__main__":
    main()
