"""Reproducible validation & benchmark harness for Issue #246 floor box replacement."""

from __future__ import annotations

import argparse
import hashlib
import json
import resource
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np
import open3d as o3d
import trimesh
import yaml

from gs_tiled_depth.config import load_config
from gs_tiled_depth.floor_box_replacement import replace_floor_with_boxes
from gs_tiled_depth.mesh_topology import edge_topology_counts
from gs_tiled_depth.meshio import load_mesh, usd_scene_settings


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _git_commit(repo_root: Path) -> str:
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo_root, text=True).strip()


def _raycast_scene(mesh: trimesh.Trimesh) -> o3d.t.geometry.RaycastingScene:
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(
        o3d.core.Tensor(np.asarray(mesh.vertices, dtype=np.float32)),
        o3d.core.Tensor(np.asarray(mesh.faces, dtype=np.uint32)),
    )
    return scene


def _cast_down_y(
    scene: o3d.t.geometry.RaycastingScene,
    xz: np.ndarray,
    start_y: float | np.ndarray,
) -> np.ndarray:
    if len(xz) == 0:
        return np.empty(0, dtype=np.float64)
    sy = np.full(len(xz), start_y, dtype=np.float32) if np.ndim(start_y) == 0 else start_y
    rays = np.zeros((len(xz), 6), dtype=np.float32)
    rays[:, 0] = xz[:, 0]
    rays[:, 1] = sy
    rays[:, 2] = xz[:, 1]
    rays[:, 4] = -1.0
    t_hit = scene.cast_rays(o3d.core.Tensor(rays))["t_hit"].numpy().astype(np.float64)
    return np.asarray(sy, dtype=np.float64) - t_hit


def _make_grid_floor_y(
    size_x: float,
    size_z: float,
    step: float,
    height_fn,
    *,
    opening_box: tuple[float, float, float, float] | None = None,
    l_cutout: tuple[float, float, float, float] | None = None,
) -> trimesh.Trimesh:
    nx = int(round(size_x / step)) + 1
    nz = int(round(size_z / step)) + 1
    xs = np.linspace(-size_x / 2, size_x / 2, nx)
    zs = np.linspace(-size_z / 2, size_z / 2, nz)
    gx, gz = np.meshgrid(xs, zs, indexing="xy")
    gy = height_fn(gx, gz)
    vertices = np.column_stack((gx.ravel(), gy.ravel(), gz.ravel()))
    cells = np.arange(gx.size).reshape(gx.shape)[:-1, :-1]
    cx = 0.5 * (gx[:-1, :-1] + gx[1:, 1:])
    cz = 0.5 * (gz[:-1, :-1] + gz[1:, 1:])
    keep = np.ones(cells.shape, dtype=bool)
    if opening_box is not None:
        ox0, oz0, ox1, oz1 = opening_box
        keep &= ~((cx > ox0) & (cx < ox1) & (cz > oz0) & (cz < oz1))
    if l_cutout is not None:
        lx0, lz0, lx1, lz1 = l_cutout
        keep &= ~((cx > lx0) & (cx < lx1) & (cz > lz0) & (cz < lz1))
    cells = cells[keep]
    faces = cells.reshape(-1, 1, 1) + np.array([[0, nx, 1], [1, nx, nx + 1]])
    mesh = trimesh.Trimesh(vertices=vertices, faces=faces.reshape(-1, 3), process=False)
    mesh.remove_unreferenced_vertices()
    return mesh


def _make_stairs_with_landing(base_y: float = 0.0) -> trimesh.Trimesh:
    parts = []
    # Lower floor
    lower = _make_grid_floor_y(3.0, 2.5, 0.05, lambda x, z: base_y + 0.002 * np.sin(x))
    lower.apply_translation((-1.5, 0.0, 0.0))
    parts.append(lower)
    # 5 straight steps (rise 0.16 m, tread 0.28 m)
    for i in range(5):
        step_box = trimesh.creation.box(extents=(0.28, 0.16, 2.5))
        step_box.apply_translation((0.14 + i * 0.28, base_y + 0.08 + i * 0.16, 0.0))
        parts.append(step_box)
    # Upper landing
    landing = _make_grid_floor_y(3.0, 2.5, 0.05, lambda x, z: base_y + 5 * 0.16 + 0.002 * np.cos(z))
    landing.apply_translation((0.28 * 5 + 1.5, 0.0, 0.0))
    parts.append(landing)
    return trimesh.util.concatenate(parts)


def run_synthetic_controls(voxel_size: float = 0.02) -> dict[str, Any]:
    level = 1.0
    controls: dict[str, tuple[trimesh.Trimesh, Any]] = {}

    controls["flat_floor"] = (
        _make_grid_floor_y(4.0, 4.0, 0.05, lambda x, z: level + 0.004 * np.sin(np.pi * x)),
        lambda before, after, m: (
            m["box_count"] == 1 and len(after.faces) < 0.05 * len(before.faces)
        ),
    )
    controls["ramp_6pct"] = (
        _make_grid_floor_y(4.0, 4.0, 0.05, lambda x, z: level + 0.06 * x),
        lambda before, after, m: (
            m["box_count"] == 0 and m["rejection_reasons"].get("slope_exceeds_flat_limit", 0) >= 1
        ),
    )
    controls["stairs_and_landing"] = (
        _make_stairs_with_landing(level),
        lambda before, after, m: (
            float(
                _cast_down_y(
                    _raycast_scene(after),
                    np.array([[0.14 + 2 * 0.28, 0.0]]),
                    level + 2.0,
                )[0]
            )
            >= level + 0.45
        ),
    )
    controls["threshold_4cm"] = (
        _make_grid_floor_y(4.0, 4.0, 0.05, lambda x, z: level + 0.04 * (np.abs(x) < 0.1)),
        lambda before, after, m: (
            abs(
                float(_cast_down_y(_raycast_scene(after), np.array([[0.0, 0.0]]), level + 2.0)[0])
                - (level + 0.04)
            )
            < 0.01
        ),
    )
    controls["opening"] = (
        _make_grid_floor_y(
            4.0,
            4.0,
            0.05,
            lambda x, z: level + 0.003 * np.sin(x),
            opening_box=(-0.5, -0.5, 0.5, 0.5),
        ),
        lambda before, after, m: (
            m["box_count"] >= 2
            and not np.isfinite(
                float(_cast_down_y(_raycast_scene(after), np.array([[0.0, 0.0]]), level + 2.0)[0])
            )
        ),
    )
    lower = _make_grid_floor_y(3.0, 3.0, 0.05, lambda x, z: level + 0.003 * np.sin(x))
    upper = _make_grid_floor_y(3.0, 3.0, 0.05, lambda x, z: level + 0.35 + 0.003 * np.cos(z))
    upper.apply_translation((3.5, 0.0, 0.0))
    controls["multi_elevation"] = (
        trimesh.util.concatenate([lower, upper]),
        lambda before, after, m: (
            m["accepted_regions"] == 2
            and m["box_count"] == 2
            and not np.isfinite(
                float(_cast_down_y(_raycast_scene(after), np.array([[1.75, 0.0]]), level + 2.0)[0])
            )
        ),
    )
    l_floor = _make_grid_floor_y(
        5.0,
        5.0,
        0.05,
        lambda x, z: level + 0.003 * np.sin(x),
        l_cutout=(0.0, 0.0, 2.5, 2.5),
    )
    pillar = trimesh.creation.box(extents=(0.4, 1.5, 0.4))
    pillar.apply_translation((-1.0, level + 0.75, -1.0))
    controls["l_room_with_pillar"] = (
        trimesh.util.concatenate([l_floor, pillar]),
        lambda before, after, m: (
            m["box_count"] >= 2
            and not np.isfinite(
                float(_cast_down_y(_raycast_scene(after), np.array([[1.2, 1.2]]), level + 2.0)[0])
            )
            and float(_cast_down_y(_raycast_scene(after), np.array([[-1.0, -1.0]]), level + 3.0)[0])
            > level + 1.4
        ),
    )

    results: dict[str, Any] = {}
    for name, (mesh, check_fn) in controls.items():
        metrics: dict[str, Any] = {}
        t0 = time.perf_counter()
        patched = replace_floor_with_boxes(
            mesh.copy(), "Y", voxel_size, metrics=metrics, log=lambda _: None
        )
        elapsed = time.perf_counter() - t0
        passed = bool(check_fn(mesh, patched, metrics))
        topo_after = edge_topology_counts(np.asarray(patched.faces), len(patched.vertices))
        results[name] = {
            "passed": passed,
            "faces_before": int(len(mesh.faces)),
            "faces_after": int(len(patched.faces)),
            "net_face_delta": int(len(patched.faces) - len(mesh.faces)),
            "box_count": int(metrics["box_count"]),
            "slab_count": int(metrics.get("slab_count", metrics["box_count"])),
            "blended_vertices": int(metrics.get("blended_vertices", 0)),
            "reused_stage1_detection": bool(metrics.get("reused_stage1_detection", False)),
            "accepted_regions": int(metrics["accepted_regions"]),
            "replaced_area_m2": float(metrics["replaced_area"]),
            "rejection_reasons": metrics["rejection_reasons"],
            "non_manifold_edges_after": int(topo_after["non_manifold_edges"]),
            "elapsed_seconds": float(elapsed),
        }
    return results


def _mesh_topology_summary(mesh: trimesh.Trimesh) -> dict[str, int]:
    faces = np.asarray(mesh.faces, dtype=np.int64)
    vertices = np.asarray(mesh.vertices, dtype=np.float64)
    topo = edge_topology_counts(faces, len(vertices))
    tris = vertices[faces]
    areas = np.linalg.norm(np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0]), axis=1) * 0.5
    degenerate = int(np.count_nonzero(areas <= 1e-12))
    sorted_faces = np.sort(faces, axis=1)
    _, counts = np.unique(sorted_faces, axis=0, return_counts=True)
    duplicate_faces = int(np.count_nonzero(counts > 1))
    return {
        "vertices": int(len(vertices)),
        "faces": int(len(faces)),
        "non_manifold_edges": int(topo["non_manifold_edges"]),
        "boundary_edges": int(topo["boundary_edges"]),
        "degenerate_faces": degenerate,
        "duplicate_faces": duplicate_faces,
    }


def _evaluate_boxes_against_baseline(
    baseline: trimesh.Trimesh,
    patched: trimesh.Trimesh,
    boxes: list[dict[str, Any]],
) -> dict[str, Any]:
    if not boxes:
        return {"box_count": 0, "regions_evaluated": 0}
    scene_base = _raycast_scene(baseline)
    scene_patch = _raycast_scene(patched)

    base_errs: list[np.ndarray] = []
    patch_errs: list[np.ndarray] = []
    boundary_jumps: list[np.ndarray] = []
    boundary_jumps_floor: list[np.ndarray] = []
    clearance_false_base = 0
    clearance_false_patch = 0
    clearance_total = 0
    slopes_deg: list[float] = []

    for box in boxes:
        normal = np.asarray(box["plane_normal"], dtype=np.float64)
        offset = float(box["plane_offset"])
        if normal[1] < 0:
            normal = -normal
            offset = -offset
        slopes_deg.append(float(np.degrees(np.arccos(np.clip(normal[1], -1.0, 1.0)))))
        center = np.asarray(box["center"], dtype=np.float64)
        angle = np.deg2rad(float(box["yaw_degrees"]))
        cos_a, sin_a = float(np.cos(angle)), float(np.sin(angle))
        wu = float(box["width_u"])
        lv = float(box["length_v"])
        # Sample interior points (inset by 0.05 m to stay cleanly inside box)
        step = max(0.10, float(np.sqrt(wu * lv / 400.0)))
        nu = max(2, int(np.floor(max(wu - 0.1, 0.1) / step)))
        nv = max(2, int(np.floor(max(lv - 0.1, 0.1) / step)))
        us = np.linspace(-0.5 * wu + 0.05, 0.5 * wu - 0.05, nu)
        vs = np.linspace(-0.5 * lv + 0.05, 0.5 * lv - 0.05, nv)
        gu, gv = np.meshgrid(us, vs, indexing="xy")
        u_flat, v_flat = gu.ravel(), gv.ravel()
        xs = center[0] + u_flat * cos_a - v_flat * sin_a
        zs = center[2] + u_flat * sin_a + v_flat * cos_a
        xz = np.column_stack((xs, zs))
        plane_y = -(normal[0] * xs + normal[2] * zs + offset) / normal[1]

        # Cast from 0.25 m above the floor plane to avoid hitting ceilings/furniture tops
        start_y = plane_y + 0.25
        hb = _cast_down_y(scene_base, xz, start_y)
        hp = _cast_down_y(scene_patch, xz, start_y)
        valid = np.isfinite(hb) & np.isfinite(hp) & (np.abs(hb - plane_y) < 0.2)
        if np.any(valid):
            base_errs.append(hb[valid] - plane_y[valid])
            patch_errs.append(hp[valid] - plane_y[valid])

        # Boundary discontinuity probe: sample ring 6 cm inside vs 6 cm outside each edge
        edge_pts_in = []
        edge_pts_out = []
        n_edge = 16
        for t in np.linspace(-0.45, 0.45, n_edge):
            for u_in, v_in, u_out, v_out in (
                (t * wu, -0.5 * lv + 0.06, t * wu, -0.5 * lv - 0.06),
                (t * wu, 0.5 * lv - 0.06, t * wu, 0.5 * lv + 0.06),
                (-0.5 * wu + 0.06, t * lv, -0.5 * wu - 0.06, t * lv),
                (0.5 * wu - 0.06, t * lv, 0.5 * wu + 0.06, t * lv),
            ):
                edge_pts_in.append((u_in, v_in))
                edge_pts_out.append((u_out, v_out))
        ei = np.asarray(edge_pts_in)
        eo = np.asarray(edge_pts_out)
        xz_in = np.column_stack(
            (
                center[0] + ei[:, 0] * cos_a - ei[:, 1] * sin_a,
                center[2] + ei[:, 0] * sin_a + ei[:, 1] * cos_a,
            )
        )
        xz_out = np.column_stack(
            (
                center[0] + eo[:, 0] * cos_a - eo[:, 1] * sin_a,
                center[2] + eo[:, 0] * sin_a + eo[:, 1] * cos_a,
            )
        )
        py_edge = -(normal[0] * xz_in[:, 0] + normal[2] * xz_in[:, 1] + offset) / normal[1]
        hin = _cast_down_y(scene_patch, xz_in, py_edge + 0.25)
        hout = _cast_down_y(scene_patch, xz_out, py_edge + 0.25)
        ok_edge = np.isfinite(hin) & np.isfinite(hout) & (np.abs(hout - py_edge) < 0.25)
        if np.any(ok_edge):
            boundary_jumps.append(np.abs(hin[ok_edge] - hout[ok_edge]))
        ok_floor = np.isfinite(hin) & np.isfinite(hout) & (np.abs(hout - py_edge) < 0.10)
        if np.any(ok_floor):
            boundary_jumps_floor.append(np.abs(hin[ok_floor] - hout[ok_floor]))

        # Free-space clearance probe in [y_plane + 0.15, y_plane + 1.50]
        h_clr_b = _cast_down_y(scene_base, xz, plane_y + 1.50)
        h_clr_p = _cast_down_y(scene_patch, xz, plane_y + 1.50)
        clearance_total += len(xz)
        clearance_false_base += int(
            np.count_nonzero(np.isfinite(h_clr_b) & (h_clr_b > plane_y + 0.15))
        )
        clearance_false_patch += int(
            np.count_nonzero(np.isfinite(h_clr_p) & (h_clr_p > plane_y + 0.15))
        )

    def _stats(arrays: list[np.ndarray]) -> dict[str, float] | None:
        if not arrays:
            return None
        vals = np.concatenate(arrays)
        return {
            "count": int(len(vals)),
            "rms_m": float(np.sqrt(np.mean(vals * vals))),
            "p95_m": float(np.percentile(np.abs(vals), 95)),
            "max_m": float(np.max(np.abs(vals))),
        }

    return {
        "box_count": len(boxes),
        "max_slope_degrees": float(max(slopes_deg)) if slopes_deg else 0.0,
        "baseline_height_error": _stats(base_errs),
        "patched_height_error": _stats(patch_errs),
        "boundary_jump": _stats(boundary_jumps),
        "boundary_jump_floor_only": _stats(boundary_jumps_floor),
        "clearance_probes": clearance_total,
        "clearance_hits_baseline": clearance_false_base,
        "clearance_hits_patched": clearance_false_patch,
        "clearance_hit_delta": clearance_false_patch - clearance_false_base,
    }


def _write_variant_config(
    base_cfg: dict[str, Any], path: Path, *, floor: bool, floor_mode: str
) -> None:
    cfg = json.loads(json.dumps(base_cfg))
    pf = cfg["pipelines"]["mesh_postprocess"]["plane_flattening"]
    pf["floor"] = floor
    pf["floor_mode"] = floor_mode
    path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")


def _run_reconstruct(
    ply_path: Path,
    cfg_path: Path,
    out_usdc: Path,
    work_dir: Path,
    report_path: Path,
    device: str,
) -> dict[str, Any]:
    cmd = [
        "uv",
        "run",
        "gs-tiled-depth",
        "reconstruct",
        str(ply_path),
        "--config",
        str(cfg_path),
        "--output",
        str(out_usdc),
        "--work-dir",
        str(work_dir),
        "--report",
        str(report_path),
        "--device",
        device,
        "--overwrite",
    ]
    t0 = time.perf_counter()
    subprocess.run(cmd, check=True)
    wall = time.perf_counter() - t0
    report = json.loads(report_path.read_text(encoding="utf-8"))
    report["_launcher_wall_seconds"] = wall
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ply", type=Path, help="Input Gaussian PLY for real-scene validation")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("pipeline_config.indoor.sample.yaml"),
        help="Base pipeline YAML configuration",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("/home/tadashi/Desktop/3D_RESULT"),
        help="Directory for output USDC files",
    )
    parser.add_argument(
        "--work-dir",
        type=Path,
        default=Path("/tmp/gs_tiled_depth_issue246_work"),
        help="Shared checkpoint directory",
    )
    parser.add_argument(
        "--report-json",
        type=Path,
        default=Path("/tmp/issue246_validation_report.json"),
        help="Path to write JSON summary report",
    )
    parser.add_argument("--device", default="cuda:1", help="CUDA device (e.g. cuda:1 for RTX 3060)")
    parser.add_argument("--skip-real", action="store_true", help="Run synthetic controls only")
    parser.add_argument("--prefix", default="council_chamber_issue246", help="Output USDC prefix")
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[1]
    base_cfg = load_config(args.config)
    voxel_size = float(base_cfg["pipelines"]["reconstruction"]["tsdf"]["voxel_size"])

    report: dict[str, Any] = {
        "git_commit": _git_commit(repo_root),
        "voxel_size": voxel_size,
        "up_axis": base_cfg["scene"]["up_axis"],
        "meters_per_unit": base_cfg["scene"]["meters_per_unit"],
        "device": args.device,
        "synthetic_controls": run_synthetic_controls(voxel_size),
    }

    if not args.skip_real:
        if args.ply is None or not args.ply.is_file():
            raise FileNotFoundError(f"PLY not found: {args.ply}")
        args.out_dir.mkdir(parents=True, exist_ok=True)
        args.work_dir.mkdir(parents=True, exist_ok=True)
        cfg_dir = args.work_dir / "configs"
        cfg_dir.mkdir(parents=True, exist_ok=True)

        report["input_ply"] = str(args.ply)
        report["input_sha256"] = _sha256_file(args.ply)

        base_cfg_path = cfg_dir / "baseline.yaml"
        box_cfg_path = cfg_dir / "floor_box.yaml"
        planar_cfg_path = cfg_dir / "floor_planar.yaml"
        _write_variant_config(base_cfg, base_cfg_path, floor=False, floor_mode="planar")
        _write_variant_config(base_cfg, box_cfg_path, floor=True, floor_mode="box")
        _write_variant_config(base_cfg, planar_cfg_path, floor=True, floor_mode="planar")

        base_usdc = args.out_dir / f"{args.prefix}_baseline.usdc"
        box_usdc = args.out_dir / f"{args.prefix}_floor_box.usdc"
        planar_usdc = args.work_dir.parent / f"{args.prefix}_planar_ref.usdc"

        base_rep = _run_reconstruct(
            args.ply,
            base_cfg_path,
            base_usdc,
            args.work_dir,
            cfg_dir / "report_base.json",
            args.device,
        )
        # Ensure plane_flattening always runs freshly against current code while
        # reusing tile, stitch, cleaning, hole_filling, smoothing, semantic, and simplification.
        for pf_ckpt in args.work_dir.glob("**/postprocess-plane_flattening.npz"):
            pf_ckpt.unlink(missing_ok=True)
        box_rep = _run_reconstruct(
            args.ply,
            box_cfg_path,
            box_usdc,
            args.work_dir,
            cfg_dir / "report_box.json",
            args.device,
        )
        for pf_ckpt in args.work_dir.glob("**/postprocess-plane_flattening.npz"):
            pf_ckpt.unlink(missing_ok=True)
        planar_rep = _run_reconstruct(
            args.ply,
            planar_cfg_path,
            planar_usdc,
            args.work_dir,
            cfg_dir / "report_planar.json",
            args.device,
        )

        base_mesh = load_mesh(base_usdc)
        box_mesh = load_mesh(box_usdc)
        planar_mesh = load_mesh(planar_usdc)

        box_metrics = (
            box_rep.get("postprocess_stage_metrics", {})
            .get("plane_flattening", {})
            .get("floor_box_replacement", {})
        )
        boxes = box_metrics.get("boxes", [])

        report["real_scene"] = {
            "baseline": {
                "usdc": str(base_usdc),
                "usd_settings": usd_scene_settings(base_usdc),
                "topology": _mesh_topology_summary(base_mesh),
                "elapsed_seconds": base_rep.get("elapsed_seconds"),
                "peak_rss_bytes": base_rep.get("cpu_peak_rss_bytes"),
                "peak_vram_bytes": base_rep.get("gpu_peak_memory_bytes"),
            },
            "floor_box": {
                "usdc": str(box_usdc),
                "usd_settings": usd_scene_settings(box_usdc),
                "topology": _mesh_topology_summary(box_mesh),
                "elapsed_seconds": box_rep.get("elapsed_seconds"),
                "plane_flattening_seconds": box_rep.get(
                    "postprocess_stage_elapsed_seconds", {}
                ).get("plane_flattening"),
                "peak_rss_bytes": box_rep.get("cpu_peak_rss_bytes"),
                "peak_vram_bytes": box_rep.get("gpu_peak_memory_bytes"),
                "metrics": box_metrics,
                "comparison": _evaluate_boxes_against_baseline(base_mesh, box_mesh, boxes),
            },
            "floor_planar_ref": {
                "usdc": str(planar_usdc),
                "usd_settings": usd_scene_settings(planar_usdc),
                "topology": _mesh_topology_summary(planar_mesh),
                "elapsed_seconds": planar_rep.get("elapsed_seconds"),
                "plane_flattening_seconds": planar_rep.get(
                    "postprocess_stage_elapsed_seconds", {}
                ).get("plane_flattening"),
                "peak_rss_bytes": planar_rep.get("cpu_peak_rss_bytes"),
                "peak_vram_bytes": planar_rep.get("gpu_peak_memory_bytes"),
                "metrics": planar_rep.get("postprocess_stage_metrics", {})
                .get("plane_flattening", {})
                .get("floor_replacement", {}),
            },
            "launcher_peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        }

    args.report_json.parent.mkdir(parents=True, exist_ok=True)
    args.report_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
