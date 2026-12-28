"""Reproducible validation & benchmark harness for Issue #245 stair mesh replacement."""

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
import trimesh

from gs_tiled_depth.mesh_topology import edge_topology_counts
from gs_tiled_depth.meshio import load_mesh, usd_scene_settings
from gs_tiled_depth.stair_mesh_replacement import replace_stairs_with_mesh


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _git_commit(repo_root: Path) -> str:
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo_root, text=True).strip()


def _make_grid_floor_y(size_x: float, size_z: float, step: float, height_fn) -> trimesh.Trimesh:
    nx = int(round(size_x / step)) + 1
    nz = int(round(size_z / step)) + 1
    xs = np.linspace(-size_x / 2, size_x / 2, nx)
    zs = np.linspace(-size_z / 2, size_z / 2, nz)
    gx, gz = np.meshgrid(xs, zs, indexing="xy")
    gy = height_fn(gx, gz)
    vertices = np.column_stack((gx.ravel(), gy.ravel(), gz.ravel()))
    cells = np.arange(gx.size).reshape(gx.shape)[:-1, :-1]
    faces = cells.reshape(-1, 1, 1) + np.array([[0, nx, 1], [1, nx, nx + 1]])
    return trimesh.Trimesh(vertices=vertices, faces=faces.reshape(-1, 3), process=False)


def _make_stair_control(
    *,
    steps: int = 6,
    rise: float = 0.16,
    run: float = 0.28,
    width: float = 1.6,
    noise_amp: float = 0.0,
    include_floors: bool = True,
    open_underneath: bool = False,
    seed: int = 7,
) -> trimesh.Trimesh:
    rng = np.random.default_rng(seed)
    verts_list: list[np.ndarray] = []
    faces_list: list[np.ndarray] = []
    v_off = 0

    def add_quad_grid(
        p00: np.ndarray, p10: np.ndarray, p01: np.ndarray, p11: np.ndarray, nu: int, nv: int
    ) -> None:
        nonlocal v_off
        us = np.linspace(0.0, 1.0, nu + 1)
        vs = np.linspace(0.0, 1.0, nv + 1)
        uu, vv = np.meshgrid(us, vs, indexing="xy")
        pts = (
            (1 - uu)[..., None] * (1 - vv)[..., None] * p00
            + uu[..., None] * (1 - vv)[..., None] * p10
            + (1 - uu)[..., None] * vv[..., None] * p01
            + uu[..., None] * vv[..., None] * p11
        ).reshape(-1, 3)
        if noise_amp > 0.0:
            pts[:, 1] += rng.uniform(-noise_amp, noise_amp, size=len(pts))
        nx = nu + 1
        cells = np.arange(nx * (nv + 1)).reshape(nv + 1, nx)[:-1, :-1]
        fs = (cells.reshape(-1, 1, 1) + np.array([[0, 1, nx], [1, nx + 1, nx]])).reshape(-1, 3)
        verts_list.append(pts)
        faces_list.append(fs + v_off)
        v_off += len(pts)

    z0, z1 = -width / 2, width / 2
    for k in range(steps):
        x0, x1 = k * run, (k + 1) * run
        y_lo, y_hi = k * rise, (k + 1) * rise
        # Riser facing -X (outward normal).
        add_quad_grid(
            np.array([x0, y_lo, z0]),
            np.array([x0, y_lo, z1]),
            np.array([x0, y_hi, z0]),
            np.array([x0, y_hi, z1]),
            8,
            2,
        )
        add_quad_grid(
            np.array([x0, y_hi, z1]),
            np.array([x1, y_hi, z1]),
            np.array([x0, y_hi, z0]),
            np.array([x1, y_hi, z0]),
            4,
            8,
        )

    parts = [
        trimesh.Trimesh(vertices=np.vstack(verts_list), faces=np.vstack(faces_list), process=False)
    ]
    if include_floors:
        lower = _make_grid_floor_y(2.5, width + 1.0, 0.1, lambda x, z: 0.0 * x)
        lower.apply_translation((-1.25, 0.0, 0.0))
        parts.append(lower)
        upper = _make_grid_floor_y(2.5, width + 1.0, 0.1, lambda x, z: steps * rise + 0.0 * x)
        upper.apply_translation((steps * run + 1.25, 0.0, 0.0))
        parts.append(upper)
    if open_underneath:
        under = _make_grid_floor_y(steps * run, width + 0.6, 0.1, lambda x, z: 0.0 * x)
        under.apply_translation((steps * run * 0.5, 0.0, 0.0))
        parts.append(under)
    return trimesh.util.concatenate(parts)


def _make_shelf() -> trimesh.Trimesh:
    parts = []
    for k in range(5):
        board = trimesh.creation.box(extents=(0.30, 0.03, 1.2))
        board.apply_translation((0.0, 0.15 + k * 0.18, 0.0))
        parts.append(board)
    return trimesh.util.concatenate(parts)


def run_synthetic_controls(voxel_size: float = 0.02) -> dict[str, Any]:
    controls: dict[str, tuple[trimesh.Trimesh, Any]] = {
        "straight_6step": (
            _make_stair_control(steps=6, rise=0.16, run=0.28, width=1.6),
            lambda b, a, m: m["flight_count"] == 1 and m["total_steps"] == 6,
        ),
        "noisy_14step": (
            _make_stair_control(steps=14, rise=0.165, run=0.30, width=2.4, noise_amp=0.015),
            lambda b, a, m: (
                m["flight_count"] == 1
                and m["total_steps"] == 14
                and abs(m["flights"][0]["mean_rise"] - 0.165) < 0.015
                and abs(m["flights"][0]["mean_run"] - 0.30) < 0.025
            ),
        ),
        "open_underneath": (
            _make_stair_control(steps=8, rise=0.17, run=0.28, width=1.4, open_underneath=True),
            lambda b, a, m: (
                m["flight_count"] == 1
                and int(
                    (
                        (a.triangles_center[:, 0] > 1.5)
                        & (a.triangles_center[:, 0] < 2.1)
                        & (np.abs(a.triangles_center[:, 2]) < 0.5)
                        & (a.triangles_center[:, 1] > 0.15)
                        & (a.triangles_center[:, 1] < 0.65)
                    ).sum()
                )
                == 0
            ),
        ),
        "shelf_control": (
            _make_shelf(),
            lambda b, a, m: m["flight_count"] == 0,
        ),
        "isolated_1step": (
            _make_stair_control(steps=1, rise=0.16, run=0.28),
            lambda b, a, m: m["flight_count"] == 0,
        ),
        "two_step_platform": (
            _make_stair_control(steps=2, rise=0.16, run=0.28),
            lambda b, a, m: m["flight_count"] == 0,
        ),
        "ramp_10deg": (
            _make_grid_floor_y(4.0, 2.0, 0.05, lambda x, z: np.tan(np.deg2rad(10.0)) * x),
            lambda b, a, m: m["flight_count"] == 0,
        ),
    }

    results: dict[str, Any] = {}
    passed = 0
    for name, (mesh, check) in controls.items():
        t0 = time.perf_counter()
        metrics: dict[str, Any] = {}
        out = replace_stairs_with_mesh(mesh, "Y", voxel_size, metrics=metrics, log=lambda _: None)
        elapsed = time.perf_counter() - t0
        ok = bool(check(mesh, out, metrics))
        before_nm = edge_topology_counts(mesh.faces, len(mesh.vertices))["non_manifold_edges"]
        after_nm = edge_topology_counts(out.faces, len(out.vertices))["non_manifold_edges"]
        ok = ok and after_nm <= before_nm
        if ok:
            passed += 1
        results[name] = {
            "passed": ok,
            "elapsed_seconds": round(elapsed, 4),
            "faces_before": int(len(mesh.faces)),
            "faces_after": int(len(out.faces)),
            "flight_count": int(metrics["flight_count"]),
            "total_steps": int(metrics["total_steps"]),
            "non_manifold_before": int(before_nm),
            "non_manifold_after": int(after_nm),
            "rejection_reasons": metrics["rejection_reasons"],
        }
    return {"passed": passed, "total": len(controls), "controls": results}


def _evaluate_pair(baseline_path: Path, replaced_path: Path) -> dict[str, Any]:
    b_mesh = load_mesh(baseline_path)
    r_mesh = load_mesh(replaced_path)
    b_meta = (
        usd_scene_settings(baseline_path)
        if baseline_path.suffix.lower() in {".usd", ".usda", ".usdc"}
        else {}
    )
    r_meta = (
        usd_scene_settings(replaced_path)
        if replaced_path.suffix.lower() in {".usd", ".usda", ".usdc"}
        else {}
    )
    b_topo = edge_topology_counts(b_mesh.faces, len(b_mesh.vertices))
    r_topo = edge_topology_counts(r_mesh.faces, len(r_mesh.vertices))
    return {
        "baseline_path": str(baseline_path),
        "baseline_sha256": _sha256_file(baseline_path),
        "replaced_path": str(replaced_path),
        "replaced_sha256": _sha256_file(replaced_path),
        "baseline_usd": b_meta,
        "replaced_usd": r_meta,
        "baseline_faces": int(len(b_mesh.faces)),
        "replaced_faces": int(len(r_mesh.faces)),
        "face_delta": int(len(r_mesh.faces) - len(b_mesh.faces)),
        "baseline_vertices": int(len(b_mesh.vertices)),
        "replaced_vertices": int(len(r_mesh.vertices)),
        "baseline_topology": b_topo,
        "replaced_topology": r_topo,
        "non_manifold_delta": int(r_topo["non_manifold_edges"] - b_topo["non_manifold_edges"]),
        "boundary_edge_delta": int(r_topo["boundary_edges"] - b_topo["boundary_edges"]),
        "bounds_match": bool(np.allclose(b_mesh.bounds, r_mesh.bounds, atol=0.05)),
        "peak_rss_mib": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 1),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-real", action="store_true", help="run synthetic controls only")
    parser.add_argument("--voxel-size", type=float, default=0.02)
    parser.add_argument("--baseline", type=Path, help="baseline mesh path for comparison")
    parser.add_argument("--replaced", type=Path, help="stair-replaced mesh path for comparison")
    parser.add_argument("--output-json", type=Path, help="optional JSON report output path")
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[1]
    report: dict[str, Any] = {
        "git_commit": _git_commit(repo_root),
        "voxel_size": args.voxel_size,
        "synthetic": run_synthetic_controls(args.voxel_size),
    }
    print(
        f"Synthetic controls: {report['synthetic']['passed']}/{report['synthetic']['total']} passed"
    )
    for name, item in report["synthetic"]["controls"].items():
        status = "PASS" if item["passed"] else "FAIL"
        print(
            f"  [{status}] {name}: flights={item['flight_count']} steps={item['total_steps']} "
            f"faces={item['faces_before']}->{item['faces_after']} "
            f"nm={item['non_manifold_before']}->{item['non_manifold_after']} "
            f"rejections={item['rejection_reasons']}"
        )

    if not args.skip_real and args.baseline is not None and args.replaced is not None:
        report["real_comparison"] = _evaluate_pair(args.baseline, args.replaced)
        rc = report["real_comparison"]
        print(
            f"Real comparison: faces={rc['baseline_faces']:,}->{rc['replaced_faces']:,} "
            f"(delta={rc['face_delta']:+,}) "
            f"nm={rc['baseline_topology']['non_manifold_edges']}->"
            f"{rc['replaced_topology']['non_manifold_edges']}"
        )

    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    return 0 if report["synthetic"]["passed"] == report["synthetic"]["total"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
