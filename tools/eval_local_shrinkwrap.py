#!/usr/bin/env python3
"""Compare existing hole filling against opt-in local shrinkwrap on synthetic and real meshes."""

from __future__ import annotations

import argparse
import json
import resource
import time
from pathlib import Path
from typing import Any

import numpy as np
import trimesh

from gs_tiled_depth.config import load_config
from gs_tiled_depth.local_shrinkwrap import default_local_shrinkwrap_settings, shrinkwrap_mesh
from gs_tiled_depth.mesh_hole_filling import fill_holes
from gs_tiled_depth.mesh_validation import bidirectional_surface_error, validate_mesh_topology
from gs_tiled_depth.meshio import load_mesh, save_mesh_atomic, usd_scene_settings


def _subdivided_box(extents: tuple[float, float, float], subdivisions: int = 3) -> trimesh.Trimesh:
    mesh = trimesh.creation.box(extents=extents)
    for _ in range(subdivisions):
        mesh = mesh.subdivide()
    return trimesh.Trimesh(vertices=mesh.vertices, faces=mesh.faces, process=False)


def _make_hole_box(hole_radius: float = 0.08) -> tuple[trimesh.Trimesh, np.ndarray]:
    box = _subdivided_box((0.8, 0.8, 0.8), subdivisions=3)
    centers = box.triangles_center
    remove = (centers[:, 2] > 0.39) & (np.linalg.norm(centers[:, :2], axis=1) < hole_radius)
    kept_faces = box.faces[~remove]
    used = np.zeros(len(box.vertices), dtype=bool)
    used[kept_faces.ravel()] = True
    remap = np.cumsum(used, dtype=np.int64) - 1
    mesh = trimesh.Trimesh(vertices=box.vertices[used], faces=remap[kept_faces], process=False)
    return mesh, box.triangles_center[remove]


def _make_internal_face_box() -> trimesh.Trimesh:
    outer = _subdivided_box((0.8, 0.8, 0.8), subdivisions=2)
    inner = trimesh.creation.box(extents=(0.25, 0.25, 0.25))
    dup = outer.faces[:2].copy()
    verts = np.vstack((outer.vertices, inner.vertices))
    faces = np.vstack((outer.faces, inner.faces + len(outer.vertices), dup))
    return trimesh.Trimesh(vertices=verts, faces=faces, process=False)


def _make_crack_box() -> trimesh.Trimesh:
    box = _subdivided_box((0.8, 0.8, 0.8), subdivisions=3)
    centers = box.triangles_center
    crack = (centers[:, 2] > 0.39) & (np.abs(centers[:, 0]) < 0.04) & (np.abs(centers[:, 1]) < 0.18)
    kept_faces = box.faces[~crack]
    used = np.zeros(len(box.vertices), dtype=bool)
    used[kept_faces.ravel()] = True
    remap = np.cumsum(used, dtype=np.int64) - 1
    return trimesh.Trimesh(vertices=box.vertices[used], faces=remap[kept_faces], process=False)


def _make_thin_sheet() -> trimesh.Trimesh:
    xs = np.linspace(-0.3, 0.3, 7)
    ys = np.linspace(-0.3, 0.3, 7)
    gx, gy = np.meshgrid(xs, ys, indexing="ij")
    verts = np.stack((gx, gy, np.zeros_like(gx)), axis=-1).reshape(-1, 3)
    faces = []
    for i in range(6):
        for j in range(6):
            a = i * 7 + j
            b = a + 1
            c = a + 7
            d = c + 1
            faces.append([a, b, d])
            faces.append([a, d, c])
    return trimesh.Trimesh(vertices=verts, faces=np.asarray(faces, dtype=np.int64), process=False)


def _measure_case(
    name: str,
    mesh: trimesh.Trimesh,
    *,
    voxel_size: float = 0.04,
    sw_overrides: dict[str, Any] | None = None,
    free_space_points: np.ndarray | None = None,
) -> dict[str, Any]:
    before_topo = validate_mesh_topology(mesh, voxel_size=voxel_size)
    row: dict[str, Any] = {
        "case": name,
        "before": {
            "vertices": len(mesh.vertices),
            "faces": len(mesh.faces),
            "watertight": bool(mesh.is_watertight),
            "counts": before_topo["counts"],
        },
        "methods": {},
    }

    # Existing hole filling baseline.
    t0 = time.perf_counter()
    hf_mesh = fill_holes(
        mesh,
        {"enabled": True, "max_boundary_edges": 64, "max_diameter": 0.4},
    )
    hf_elapsed = time.perf_counter() - t0
    hf_topo = validate_mesh_topology(hf_mesh, voxel_size=voxel_size)
    row["methods"]["fill_holes"] = {
        "watertight": bool(hf_mesh.is_watertight),
        "counts": hf_topo["counts"],
        "surface_error": bidirectional_surface_error(mesh, hf_mesh, sample_count=5_000),
        "elapsed_seconds": hf_elapsed,
    }

    for method in ("occupancy_closing", "local_sdf"):
        cfg = default_local_shrinkwrap_settings()
        cfg.update(
            {
                "enabled": True,
                "method": method,
                "auto_propose_candidates": False,
                "component_ids": [0],
                "closing_radius_voxels": 3,
                "max_displacement": 0.06,
                "max_surface_error": 0.08,
            }
        )
        if sw_overrides:
            cfg.update(sw_overrides)
        metrics: dict[str, Any] = {}
        t0 = time.perf_counter()
        out_mesh = shrinkwrap_mesh(
            mesh,
            cfg,
            voxel_size=voxel_size,
            free_space_points=free_space_points,
            metrics=metrics,
            log=lambda _msg: None,
        )
        elapsed = time.perf_counter() - t0
        out_topo = validate_mesh_topology(out_mesh, voxel_size=voxel_size)
        row["methods"][method] = {
            "watertight": bool(out_mesh.is_watertight),
            "counts": out_topo["counts"],
            "accepted_regions": metrics.get("accepted_regions", 0),
            "skipped_regions": metrics.get("skipped_regions", 0),
            "vetoed_regions": metrics.get("vetoed_regions", 0),
            "rolled_back_regions": metrics.get("rolled_back_regions", 0),
            "internal_faces_removed": metrics.get("internal_faces_removed", 0),
            "max_projection_displacement": metrics.get("max_projection_displacement", 0.0),
            "reasons": [r.get("reason") for r in metrics.get("regions", []) if r.get("reason")],
            "sign_comparison": [
                r.get("sign_comparison")
                for r in metrics.get("regions", [])
                if r.get("sign_comparison")
            ],
            "surface_error": bidirectional_surface_error(mesh, out_mesh, sample_count=5_000),
            "elapsed_seconds": elapsed,
        }
    return row


def run_synthetic_suite() -> dict[str, Any]:
    hole_mesh, _ = _make_hole_box(hole_radius=0.09)
    crack_mesh = _make_crack_box()
    internal_mesh = _make_internal_face_box()
    sheet_mesh = _make_thin_sheet()
    fs_pts = np.array([[0.0, 0.0, 0.40], [0.02, 0.0, 0.39]], dtype=np.float64)

    cases = [
        _measure_case("bounded_hole", hole_mesh, voxel_size=0.04),
        _measure_case("crack_gap", crack_mesh, voxel_size=0.04),
        _measure_case(
            "internal_and_duplicate_faces",
            internal_mesh,
            voxel_size=0.04,
            sw_overrides={"closing_radius_voxels": 1},
        ),
        _measure_case("thin_open_sheet", sheet_mesh, voxel_size=0.04),
        _measure_case(
            "free_space_veto",
            hole_mesh,
            voxel_size=0.04,
            free_space_points=fs_pts,
        ),
        _measure_case(
            "budget_exhausted_skip",
            hole_mesh,
            voxel_size=0.04,
            sw_overrides={"max_active_voxels": 128},
        ),
        _measure_case(
            "rollback_tight_error",
            hole_mesh,
            voxel_size=0.04,
            sw_overrides={"max_surface_error": 1e-10},
        ),
    ]
    return {
        "mode": "synthetic",
        "cases": cases,
        "peak_rss_bytes": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024),
    }


def _parse_region(spec: str) -> dict[str, list[float]]:
    vals = [float(x) for x in spec.split(",")]
    if len(vals) != 6:
        raise ValueError(f"--region expects 6 comma-separated floats: {spec!r}")
    return {"min": vals[:3], "max": vals[3:]}


def run_real_mesh(args: argparse.Namespace) -> dict[str, Any]:
    config = load_config(args.config)
    voxel_size = float(config["pipelines"]["reconstruction"]["tsdf"]["voxel_size"])
    base_cfg = dict(config["pipelines"]["mesh_postprocess"]["local_shrinkwrap"])
    base_cfg["enabled"] = True
    if args.region:
        base_cfg["regions"] = [_parse_region(r) for r in args.region]
        base_cfg["auto_propose_candidates"] = False
    if args.component_id:
        base_cfg["component_ids"] = [int(c) for c in args.component_id]
        if not args.region:
            base_cfg["auto_propose_candidates"] = False
    if args.max_regions is not None:
        base_cfg["max_regions"] = int(args.max_regions)

    t_load = time.perf_counter()
    mesh = load_mesh(args.input)
    load_seconds = time.perf_counter() - t_load
    result: dict[str, Any] = {
        "mode": "real",
        "input": str(args.input),
        "voxel_size": voxel_size,
        "load_seconds": load_seconds,
        "input_vertices": len(mesh.vertices),
        "input_faces": len(mesh.faces),
        "methods": {},
    }

    best_mesh: trimesh.Trimesh | None = None
    for method in ("occupancy_closing", "local_sdf"):
        cfg = dict(base_cfg)
        cfg["method"] = method
        metrics: dict[str, Any] = {}
        t0 = time.perf_counter()
        out_mesh = shrinkwrap_mesh(
            mesh,
            cfg,
            voxel_size=voxel_size,
            metrics=metrics,
            log=lambda msg: print(msg, flush=True),
        )
        elapsed = time.perf_counter() - t0
        result["methods"][method] = {
            "output_vertices": len(out_mesh.vertices),
            "output_faces": len(out_mesh.faces),
            "elapsed_seconds": elapsed,
            "metrics": metrics,
        }
        if method == "occupancy_closing":
            best_mesh = out_mesh

    if args.save_usdc is not None and best_mesh is not None:
        if args.input.suffix.lower() in {".usd", ".usda", ".usdc"}:
            config["scene"].update(usd_scene_settings(args.input))
        save_mesh_atomic(best_mesh, args.save_usdc, config, overwrite=True)
        result["saved_usdc"] = str(args.save_usdc)

    result["peak_rss_bytes"] = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024)
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--synthetic", action="store_true", help="run synthetic comparison suite")
    parser.add_argument("--input", type=Path, help="real mesh file to evaluate")
    parser.add_argument("--config", type=Path, help="pipeline YAML configuration")
    parser.add_argument("--region", action="append", help="minx,miny,minz,maxx,maxy,maxz")
    parser.add_argument("--component-id", type=int, action="append")
    parser.add_argument("--max-regions", type=int)
    parser.add_argument("--save-usdc", type=Path, help="save occupancy_closing output mesh")
    parser.add_argument("--output-json", type=Path, required=True)
    args = parser.parse_args()

    if args.synthetic:
        report = run_synthetic_suite()
    elif args.input is not None and args.config is not None:
        report = run_real_mesh(args)
    else:
        raise SystemExit("Pass either --synthetic or both --input and --config")

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"wrote {args.output_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
