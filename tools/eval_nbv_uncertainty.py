"""Run matched-frame NBV uncertainty experiments on real Gaussian scenes."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import yaml

REPO = Path(__file__).resolve().parents[1]
SCENES = {
    "cafe": ("03 Study Cafe, Newtown/scene.ply", "indoor"),
    "trieste": (
        "Council Chamber (Sala del Consiglio) of Trieste, Italy/scene_crop.ply",
        "indoor",
    ),
    "tucson": ("Tucson Military Vehicle Museum, Arizona/scene_crop.ply", "indoor"),
    "trogir": ("Main square in Trogir, Croatia/scene_crop.ply", "outdoor"),
}


def read_json(path):
    return json.loads(path.read_text())


def write_json(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def configuration(kind, patience):
    cfg = yaml.safe_load((REPO / f"pipeline_config.{kind}.sample.yaml").read_text())
    rec = cfg["pipelines"]["reconstruction"]
    rec["tiling"]["mode"] = "2d"
    rec["virtual_depth"].update(method="median", camera_layout="nbv", resolution=[768, 768])
    rec["virtual_depth"]["nbv"].update(orbit_views=24, patience=patience)
    rec["tsdf"].update(backend="open3d_scalable", voxel_size=0.05)
    return cfg


def reconstruct_case(case, ply, device, control):
    from gs_tiled_depth.cli import main
    from gs_tiled_depth.tile_render import _nbv_experiment

    with _nbv_experiment(control=read_json(control) if control else None) as tiles:
        status = main(
            [
                "reconstruct",
                str(ply),
                "--config",
                str(case / "config.yaml"),
                "--output",
                str(case / "mesh.usdc"),
                "--work-dir",
                str(case / "work"),
                "--report",
                str(case / "report.json"),
                "--profile",
                "--device",
                device,
            ]
        )
    if status != 0:
        raise SystemExit(status)
    report = read_json(case / "report.json")
    if report["checkpoint_reused_tiles"] or not tiles:
        raise RuntimeError("Expected fresh reconstruction with tile telemetry")
    write_json(case / "tiles.json", tiles)


def probe_data(ply):
    from scipy.spatial import cKDTree

    from gs_tiled_depth.gaussian_geometry import _activated_opacity
    from gs_tiled_depth.plyio import read_gaussian_ply

    data = read_gaussian_ply(ply)
    high, floor = [], []
    for start in range(0, data.count, 1_000_000):
        sl = slice(start, min(start + 1_000_000, data.count))
        op = _activated_opacity(data.columns, sl)
        pts = data.positions_at(sl)
        high.append(pts[op >= 0.8])
        floor.append(pts[op >= 0.5])
    pts = np.concatenate(high)
    _, ids = np.unique(np.floor(pts / 0.05).astype(np.int64), axis=0, return_index=True)
    return pts[np.sort(ids)], cKDTree(data.positions.astype(np.float32)), np.concatenate(floor)


def boundaries(vertices, faces):
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    from gs_tiled_depth.tile_mesh import _boundary_edges

    edges, topology = _boundary_edges(faces, return_topology=True)
    length = float(np.linalg.norm(vertices[edges[:, 0]] - vertices[edges[:, 1]], axis=1).sum())
    # Group connected boundary vertices, including open paths.
    ids, inv = np.unique(edges, return_inverse=True)
    pairs = inv.reshape(-1, 2)
    graph = coo_matrix((np.ones(len(edges)), (pairs[:, 0], pairs[:, 1])), shape=(len(ids),) * 2)
    count, labels = connected_components(graph, directed=False)
    sizes = np.bincount(labels, minlength=count)
    lo = np.full((count, 3), np.inf)
    hi = np.full((count, 3), -np.inf)
    np.minimum.at(lo, labels, vertices[ids])
    np.maximum.at(hi, labels, vertices[ids])
    large = (sizes >= 3) & (np.linalg.norm(hi - lo, axis=1) >= 0.5)
    return {**topology, "bndLen": length, "ge05": int(large.sum())}


def ray_scene(vertices, faces):
    import open3d as o3d

    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(
        o3d.core.Tensor(np.ascontiguousarray(vertices, dtype=np.float32)),
        o3d.core.Tensor(np.ascontiguousarray(faces, dtype=np.uint32)),
    )
    return scene


def floor_rms(scene, pts, origin):
    import open3d as o3d

    # Same low-height band and grid spacing as the #170 evaluation.
    bins = np.floor(pts[:, [0, 2]] / 2.0).astype(np.int64)
    cells, inv, counts = np.unique(bins, axis=0, return_inverse=True, return_counts=True)
    order = np.argsort(inv, kind="stable")
    starts = np.r_[0, np.cumsum(counts)]
    gx, gz = np.meshgrid(np.linspace(0.05, 1.95, 20), np.linspace(0.05, 1.95, 20))
    gx, gz = gx.ravel(), gz.ravel()
    design = np.column_stack([gx, gz, np.ones_like(gx)])
    rms = []
    for ci in np.flatnonzero(counts >= 200):
        ys = pts[order[starts[ci] : starts[ci + 1]], 1]
        y05 = np.percentile(ys, 5)
        band = ys[(ys >= y05 - 0.15) & (ys <= y05 + 0.35)]
        if len(band) < 150 or np.ptp(np.percentile(band, [5, 95])) >= 0.25:
            continue
        mid_y = float(np.median(band))
        bx, bz = cells[ci]
        rays = np.zeros((len(gx), 6), dtype=np.float32)
        rays[:, :3] = (
            np.column_stack([bx * 2 + gx, np.full(len(gx), mid_y + 0.35), bz * 2 + gz]) - origin
        )
        rays[:, 4] = -1
        hit = scene.cast_rays(o3d.core.Tensor(rays))["t_hit"].numpy()
        valid = np.isfinite(hit) & (hit >= 0) & (hit <= 0.7)
        if valid.sum() >= 320:
            d = design[valid]
            h = mid_y + 0.35 - hit[valid]
            rms.append(float(np.sqrt(np.mean((h - d @ np.linalg.lstsq(d, h, rcond=None)[0]) ** 2))))
    return {"floor_rms": float(np.median(rms)) if rms else None, "floor_cells": len(rms)}


def heldout_metrics(path, vertices, faces):
    import open3d as o3d

    with np.load(path) as h:
        depths, valids, c2ws, intr = (h[key] for key in ("depths", "valids", "c2ws", "intr"))
        near, far, scale = (float(h[key]) for key in ("near", "far", "scale"))
        scene = ray_scene(((vertices @ h["coord_tx"].T) - h["center"]) * scale, faces)
    if depths.shape != valids.shape or depths.shape[0] != 12 or c2ws.shape != (12, 4, 4):
        raise ValueError("Expected twelve matching frozen held-out views")
    if not np.isfinite(depths[valids]).all() or scale <= 0 or near <= 0 or far <= near:
        raise ValueError("Invalid held-out depths or normalization")
    _, height, width = depths.shape
    x, y = np.meshgrid(
        (np.arange(width) + 0.5 - intr[0, 2]) / intr[0, 0],
        (np.arange(height) + 0.5 - intr[1, 2]) / intr[1, 1],
    )
    directions = np.stack([x, y, np.ones_like(x)], axis=-1)
    errors = []
    total_valid = int(valids.sum())
    if total_valid == 0:
        raise ValueError("Held-out views have no valid pixels")
    for ref, valid, c2w in zip(depths, valids, c2ws, strict=True):
        raw = directions @ c2w[:3, :3].T
        norm = np.linalg.norm(raw, axis=-1)
        rays = np.concatenate(
            [np.broadcast_to(c2w[:3, 3], raw.shape), raw / norm[..., None]], axis=-1
        )
        depth = scene.cast_rays(o3d.core.Tensor(rays.astype(np.float32)))["t_hit"].numpy() / norm
        # Keep the #170 clipping tolerance for comparable scores.
        hit = valid & np.isfinite(depth) & (depth >= near * 0.5) & (depth <= far * 1.1)
        errors.append(np.abs(depth[hit] - ref[hit]) / scale)
    err = np.concatenate(errors)
    overlap = 100 * len(err) / total_valid
    return {
        "heldout_overlap_pct": overlap,
        "heldout_missed_pct": 100 - overlap,
        "heldout_median": float(np.median(err)) if len(err) else None,
        "heldout_p90": float(np.percentile(err, 90)) if len(err) else None,
    }


def score_case(case, ply, heldout):
    import open3d as o3d
    import trimesh

    from gs_tiled_depth.meshio import load_mesh

    probes, tree, floor = probe_data(ply)
    mesh = load_mesh(case / "mesh.usdc")
    vertices, faces = np.asarray(mesh.vertices), np.asarray(mesh.faces)
    if not len(faces) or not len(probes):
        raise ValueError("Evaluation requires a nonempty mesh and high-opacity probes")
    origin = vertices.mean(axis=0)
    scene = ray_scene(vertices - origin, faces)
    distances = np.concatenate(
        [
            scene.compute_distance(
                o3d.core.Tensor((probes[i : i + 100_000] - origin).astype(np.float32))
            ).numpy()
            for i in range(0, len(probes), 100_000)
        ]
    )
    samples, _ = trimesh.sample.sample_surface(mesh, 100_000, seed=42)
    m2g, _ = tree.query(samples.astype(np.float32), workers=-1)
    result = {
        "W05": float(100 * np.mean(distances <= 0.05)),
        "B10": float(100 * np.mean(distances > 0.10)),
        "unsup": float(100 * np.mean(m2g > 0.10)),
        **boundaries(vertices, faces),
        **floor_rms(scene, floor, origin),
    }
    del scene, tree, probes, floor, distances
    result.update(heldout_metrics(heldout, vertices, faces))
    write_json(case / "quality.json", result)


def summarize(case, control):
    report = read_json(case / "report.json")
    tiles = read_json(case / "tiles.json")
    counts = {
        key: sum(t[key] for t in tiles.values())
        for key in (
            "frames",
            "pixels",
            "probes",
            "flagged",
            "flagged_unresolved",
            "fallback_frames",
        )
    }
    counts["flagged_satisfied"] = counts["flagged"] - counts["flagged_unresolved"]
    for key in ("c0", "c2"):
        counts[key] = (
            sum(t[key] * t["probes"] for t in tiles.values()) / counts["probes"]
            if counts["probes"]
            else None
        )
    matched = None
    if control:
        reference = read_json(control)
        matched = tiles.keys() == reference.keys() and all(
            t["matched"]
            and (t["frames"], t["pixels"]) == (reference[key]["frames"], reference[key]["pixels"])
            for key, t in tiles.items()
        )
    return {
        **read_json(case / "quality.json"),
        **counts,
        "budget_matched": matched,
        "elapsed_seconds": report["elapsed_seconds"],
        "peak_rss_bytes": report["cpu_peak_rss_bytes"],
        "peak_vram_bytes": report["profile"]["process_vram_peak_bytes"],
        "tile_peak_vram_bytes": report["gpu_peak_memory_bytes"],
    }


def run(args):
    args.output.mkdir(parents=True, exist_ok=True)
    for name in args.scenes:
        relative, kind = SCENES[name]
        ply = args.ply_root / relative
        heldout = args.reference_dir / "_heldout" / f"{name}_views.npz"
        old_report = read_json(args.reference_dir / "control_matched" / name / "report.json")
        input_hash = sha256(ply)
        if old_report["input_sha256"] != input_hash:
            raise ValueError(f"Frozen reference input hash mismatch: {ply}")
        heldout_hash = sha256(heldout)
        with np.load(heldout) as frozen:
            if (
                frozen["depths"].shape != (12, 512, 512)
                or frozen["valids"].shape != frozen["depths"].shape
                or frozen["valids"].dtype != np.bool_
                or frozen["c2ws"].shape != (12, 4, 4)
                or not np.isfinite(frozen["c2ws"]).all()
                or not np.isfinite(frozen["intr"]).all()
                or not np.isfinite(frozen["depths"][frozen["valids"]]).all()
            ):
                raise ValueError(f"Malformed frozen held-out views: {heldout}")
        scene_root = args.output / name
        scene_root.mkdir(exist_ok=True)
        summary_path = scene_root / "summary.json"
        summary = {}
        for patience in (3, 5):
            for mode in ("control", "uncertainty"):
                case = scene_root / f"{mode}_p{patience}"
                control = (
                    scene_root / f"control_p{patience}" / "tiles.json"
                    if mode == "uncertainty"
                    else None
                )
                cfg = configuration(kind, patience)
                manifest = {
                    "input_sha256": input_hash,
                    "heldout_sha256": heldout_hash,
                    "config": cfg,
                    "mode": mode,
                    "control_sha256": sha256(control) if control else None,
                    "device": args.device,
                }
                case.mkdir(exist_ok=True)
                manifest_path = case / "manifest.json"
                if manifest_path.exists() and read_json(manifest_path) != manifest:
                    raise ValueError(f"Case manifest differs; use a new output directory: {case}")
                write_json(manifest_path, manifest)
                print(f"[evaluation] {name} {case.name}", flush=True)
                if not all(
                    (case / f).is_file() for f in ("mesh.usdc", "report.json", "tiles.json")
                ):
                    # Incomplete reconstructions must rerender every tile for valid telemetry.
                    if (case / "work").exists():
                        shutil.rmtree(case / "work")
                    for path in ("mesh.usdc", "report.json", "tiles.json", "quality.json"):
                        (case / path).unlink(missing_ok=True)
                    (case / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
                    command = [
                        sys.executable,
                        __file__,
                        "_reconstruct",
                        str(case),
                        str(ply),
                        args.device,
                    ]
                    if control:
                        command.append(str(control))
                    with (case / "reconstruction.log").open("w") as log:
                        subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
                    shutil.rmtree(case / "work")
                if not (case / "quality.json").is_file():
                    subprocess.run(
                        [sys.executable, __file__, "_score", str(case), str(ply), str(heldout)],
                        check=True,
                    )
                metrics = summarize(case, control)
                if control and metrics["budget_matched"]:
                    baseline = summary[f"control_p{patience}"]
                    metrics["delta"] = {
                        key: val - baseline[key]
                        for key, val in metrics.items()
                        if type(val) in (int, float) and type(baseline.get(key)) in (int, float)
                    }
                summary[case.name] = metrics
                write_json(summary_path, summary)
                print(json.dumps(metrics, indent=2), flush=True)


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "_reconstruct":
        reconstruct_case(
            Path(sys.argv[2]),
            Path(sys.argv[3]),
            sys.argv[4],
            Path(sys.argv[5]) if len(sys.argv) == 6 else None,
        )
        return
    if len(sys.argv) > 1 and sys.argv[1] == "_score":
        score_case(*(Path(x) for x in sys.argv[2:]))
        return
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ply-root", required=True, type=Path)
    parser.add_argument("--reference-dir", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--scenes", nargs="+", choices=SCENES, default=list(SCENES))
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    for key in ("ply_root", "reference_dir", "output"):
        setattr(args, key, getattr(args, key).resolve())
    run(args)


if __name__ == "__main__":
    main()
