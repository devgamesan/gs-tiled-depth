#!/usr/bin/env python3
"""Evaluate mesh topology validation, bounded repair, USD readback, and diagnostic views."""

from __future__ import annotations

import argparse
import json
import math
import resource
import time
from pathlib import Path
from typing import Any

import numpy as np
import trimesh

from gs_tiled_depth.config import load_config
from gs_tiled_depth.mesh_repair import repair_mesh_topology
from gs_tiled_depth.mesh_validation import (
    bidirectional_surface_error,
    default_topology_validation_settings,
    validate_mesh_topology,
    validate_usd_readback,
)
from gs_tiled_depth.meshio import load_mesh, save_mesh_atomic, usd_scene_settings


def _render_defect_views(
    mesh: trimesh.Trimesh,
    points: list[list[float]],
    output_dir: Path,
    *,
    max_views: int = 4,
    width: int = 640,
    height: int = 480,
) -> list[str]:
    """Render simple Open3D raycast diagnostic views around reported defect points."""
    if not points or not len(mesh.faces):
        return []
    import open3d as o3d
    from PIL import Image

    output_dir.mkdir(parents=True, exist_ok=True)
    scene = o3d.t.geometry.RaycastingScene()
    verts = o3d.core.Tensor(
        np.ascontiguousarray(mesh.vertices, dtype=np.float32), dtype=o3d.core.Dtype.Float32
    )
    tris = o3d.core.Tensor(
        np.ascontiguousarray(mesh.faces, dtype=np.uint32), dtype=o3d.core.Dtype.UInt32
    )
    scene.add_triangles(verts, tris)

    bounds = np.asarray(mesh.bounds, dtype=np.float64)
    diag = float(np.linalg.norm(bounds[1] - bounds[0]))
    dist = max(0.5, min(3.0, diag * 0.15))
    fov_y = 60.0
    focal = height / (2.0 * math.tan(math.radians(fov_y) / 2.0))
    cols = (np.arange(width, dtype=np.float32) + 0.5 - width / 2.0) / focal
    rows = (np.arange(height, dtype=np.float32) + 0.5 - height / 2.0) / focal
    gx, gy = np.meshgrid(cols, rows)
    cam_dirs = np.stack((gx, gy, np.ones_like(gx)), axis=-1)

    saved: list[str] = []
    for idx, pt in enumerate(points[:max_views]):
        target = np.asarray(pt, dtype=np.float64)
        eye = target + np.array([dist, dist * 0.7, dist], dtype=np.float64)
        forward = target - eye
        forward /= np.linalg.norm(forward)
        world_up = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        if abs(float(np.dot(forward, world_up))) > 0.95:
            world_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        right = np.cross(forward, world_up)
        right /= np.linalg.norm(right)
        down = np.cross(forward, right)
        c2w = np.column_stack((right, down, forward))
        dirs = cam_dirs @ c2w.T
        dirs /= np.linalg.norm(dirs, axis=-1, keepdims=True)
        origins = np.broadcast_to(eye.astype(np.float32), dirs.shape)
        rays = np.ascontiguousarray(np.concatenate((origins, dirs), axis=-1), dtype=np.float32)
        cast = scene.cast_rays(o3d.core.Tensor(rays, dtype=o3d.core.Dtype.Float32))
        t_hit = cast["t_hit"].numpy().reshape(height, width)
        normals = cast["primitive_normals"].numpy().reshape(height, width, 3)
        img = np.zeros((height, width, 3), dtype=np.uint8)
        hit = np.isfinite(t_hit)
        if np.any(hit):
            shaded = np.clip((normals[hit] * 0.5 + 0.5) * 255.0, 0.0, 255.0).astype(np.uint8)
            img[hit] = shaded
        out_path = output_dir / f"defect_view_{idx:02d}.png"
        Image.fromarray(img).save(out_path)
        saved.append(str(out_path))
    return saved


def _collect_sample_points(report: dict[str, Any]) -> list[list[float]]:
    points: list[list[float]] = []
    for key in (
        "non_manifold_edges",
        "non_manifold_vertices",
        "self_intersections",
        "t_junctions",
        "winding_inconsistencies",
        "duplicate_vertices",
        "degenerate_faces",
        "duplicate_faces",
    ):
        pts = report.get("locations", {}).get(key, {}).get("points", [])
        if pts:
            points.extend(pts[:2])
    return points


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="input mesh path")
    parser.add_argument("--compare", type=Path, help="optional repaired/after mesh to compare")
    parser.add_argument("--config", type=Path, help="optional pipeline YAML config")
    parser.add_argument("--voxel-size", type=float, default=0.03, help="voxel size override")
    parser.add_argument(
        "--repair",
        action="store_true",
        help="run bounded local repair in-memory when --compare is not provided",
    )
    parser.add_argument("--save-repaired", type=Path, help="save repaired mesh to this path")
    parser.add_argument("--output-json", type=Path, required=True, help="output JSON summary path")
    parser.add_argument(
        "--views-dir", type=Path, help="optional directory for diagnostic view PNGs"
    )
    parser.add_argument("--sample-count", type=int, default=20_000, help="surface error samples")
    parser.add_argument(
        "--no-self-intersections",
        action="store_true",
        help="skip self-intersection detection",
    )
    parser.add_argument(
        "--no-t-junctions",
        action="store_true",
        help="skip T-junction detection",
    )
    parser.add_argument(
        "--check-usd-readback",
        action="store_true",
        help="validate USD readback on --compare or --save-repaired",
    )
    args = parser.parse_args()

    settings = default_topology_validation_settings()
    config: dict[str, Any] | None = None
    voxel_size = float(args.voxel_size)
    if args.config is not None:
        config = load_config(args.config)
        settings.update(config["pipelines"]["mesh_postprocess"]["topology_validation"])
        voxel_size = float(config["pipelines"]["reconstruction"]["tsdf"]["voxel_size"])
    if args.no_self_intersections:
        settings["check_self_intersections"] = False
    if args.no_t_junctions:
        settings["check_t_junctions"] = False

    started = time.perf_counter()
    before_mesh = load_mesh(args.input)
    result: dict[str, Any] = {
        "input": str(args.input),
        "voxel_size": voxel_size,
    }

    if args.compare is not None:
        before_report = validate_mesh_topology(
            before_mesh, voxel_size=voxel_size, settings=settings
        )
        after_mesh = load_mesh(args.compare)
        after_report = validate_mesh_topology(after_mesh, voxel_size=voxel_size, settings=settings)
        result["compare"] = str(args.compare)
        result["before"] = before_report
        result["after"] = after_report
        result["surface_error"] = bidirectional_surface_error(
            before_mesh, after_mesh, sample_count=args.sample_count
        )
        if args.check_usd_readback and args.compare.suffix.lower() in {".usd", ".usda", ".usdc"}:
            result["usd_readback_validation"] = validate_usd_readback(
                args.compare, after_mesh, voxel_size=voxel_size, settings=settings
            )
    elif args.repair:
        settings["mode"] = "repair"
        repair_metrics: dict[str, Any] = {}
        after_mesh = repair_mesh_topology(
            before_mesh, settings, voxel_size=voxel_size, metrics=repair_metrics
        )
        result["repair"] = repair_metrics
        result["surface_error"] = bidirectional_surface_error(
            before_mesh, after_mesh, sample_count=args.sample_count
        )
        if args.save_repaired is not None:
            if config is None:
                raise SystemExit("--config is required when using --save-repaired")
            if args.input.suffix.lower() in {".usd", ".usda", ".usdc"}:
                config["scene"].update(usd_scene_settings(args.input))
            save_mesh_atomic(after_mesh, args.save_repaired, config, overwrite=True)
            if args.check_usd_readback and args.save_repaired.suffix.lower() in {
                ".usd",
                ".usda",
                ".usdc",
            }:
                result["usd_readback_validation"] = validate_usd_readback(
                    args.save_repaired, after_mesh, voxel_size=voxel_size, settings=settings
                )
        before_report = repair_metrics["before"]
    else:
        before_report = validate_mesh_topology(
            before_mesh, voxel_size=voxel_size, settings=settings
        )
        result["validation"] = before_report
        after_mesh = before_mesh

    if args.views_dir is not None:
        pts = _collect_sample_points(result.get("before", result.get("validation", {})))
        result["diagnostic_views"] = _render_defect_views(before_mesh, pts, args.views_dir)

    result["elapsed_seconds"] = time.perf_counter() - started
    result["peak_rss_bytes"] = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024)

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"wrote {args.output_json} (elapsed={result['elapsed_seconds']:.2f}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
