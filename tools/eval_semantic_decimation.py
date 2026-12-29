#!/usr/bin/env python3
"""Evaluate semantic-aware tolerance-based decimation against control QEM (Issue #269)."""

from __future__ import annotations

import argparse
import json
import resource
import time
from pathlib import Path
from typing import Any

import numpy as np
import trimesh

from gs_tiled_depth.mesh_simplification import simplify_mesh
from gs_tiled_depth.meshio import load_mesh
from gs_tiled_depth.semantic_decimation import (
    CLASS_NAMES_DECIMATION,
    DEFAULT_CLASS_TOLERANCES_M,
    compute_bidirectional_surface_distances,
    decimate_mesh_tolerance,
    default_tolerance_decimation_settings,
    resolve_face_classes,
)


def _peak_rss_gib() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0)


def _summary_stats(values: np.ndarray, scale: float) -> dict[str, float]:
    if not len(values):
        return {"mae_m": 0.0, "rmse_m": 0.0, "p95_m": 0.0, "max_m": 0.0}
    scaled = values * scale
    return {
        "mae_m": float(np.mean(scaled)),
        "rmse_m": float(np.sqrt(np.mean(scaled * scaled))),
        "p95_m": float(np.percentile(scaled, 95)),
        "max_m": float(np.max(scaled)),
    }


def _evaluate_candidate(
    name: str,
    orig: trimesh.Trimesh,
    cand: trimesh.Trimesh,
    *,
    class_ids: np.ndarray,
    meters_per_unit: float,
    runtime_seconds: float,
    sample_count: int,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    d_ab, fids_a, d_ba, _ = compute_bidirectional_surface_distances(
        np.asarray(orig.vertices, dtype=np.float64),
        np.asarray(orig.faces, dtype=np.int64),
        np.asarray(cand.vertices, dtype=np.float64),
        np.asarray(cand.faces, dtype=np.int64),
        sample_count=sample_count,
        seed=42,
    )
    sym = np.concatenate((d_ab, d_ba)) if len(d_ab) or len(d_ba) else d_ab
    c_ab = class_ids[fids_a] if len(fids_a) else np.empty(0, dtype=np.int8)
    per_class = {}
    for cid, cname in enumerate(CLASS_NAMES_DECIMATION):
        vals = d_ab[c_ab == cid]
        if len(vals):
            per_class[cname] = _summary_stats(vals, meters_per_unit)

    result: dict[str, Any] = {
        "name": name,
        "input_faces": int(len(orig.faces)),
        "output_faces": int(len(cand.faces)),
        "achieved_reduction": 1.0 - float(len(cand.faces)) / max(1, len(orig.faces)),
        "runtime_seconds": float(runtime_seconds),
        "peak_rss_gib": float(_peak_rss_gib()),
        "before_to_after": _summary_stats(d_ab, meters_per_unit),
        "after_to_before": _summary_stats(d_ba, meters_per_unit),
        "symmetric": _summary_stats(sym, meters_per_unit),
        "per_class_before_to_after": per_class,
    }
    if extra:
        result.update(extra)
    return result


def _load_semantic_sidecar(path: Path | None, n_faces: int) -> dict[str, Any] | None:
    if path is None:
        return None
    with np.load(path, allow_pickle=False) as data:
        if "labels" not in data:
            return None
        labels = np.asarray(data["labels"])
        if len(labels) != n_faces:
            return None
        return {
            "labels": labels,
            "confidences": np.asarray(data["confidences"])
            if "confidences" in data
            else np.ones(n_faces, dtype=np.float32),
            "views": np.asarray(data["views"])
            if "views" in data
            else np.full(n_faces, 2, dtype=np.int32),
        }


def _load_mesh_or_npz(path: Path) -> trimesh.Trimesh:
    if path.suffix.lower() == ".npz":
        with np.load(path, allow_pickle=False) as data:
            return trimesh.Trimesh(
                vertices=np.asarray(data["vertices"], dtype=np.float64),
                faces=np.asarray(data["faces"], dtype=np.int64),
                process=False,
            )
    return load_mesh(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="Pre-simplification mesh (.usdc/.ply/.npz)")
    parser.add_argument(
        "--semantic", type=Path, default=None, help="Optional semantic sidecar .npz"
    )
    parser.add_argument("--up-axis", choices=("Y", "Z"), default="Z")
    parser.add_argument("--meters-per-unit", type=float, default=1.0)
    parser.add_argument("--voxel-size", type=float, default=0.03)
    parser.add_argument("--samples", type=int, default=40_000)
    parser.add_argument("--output", type=Path, required=True, help="JSON report output path")
    parser.add_argument("--run-sweep", action="store_true", help="Run tolerance multiplier sweep")
    args = parser.parse_args()

    mesh = _load_mesh_or_npz(args.input)
    sem = _load_semantic_sidecar(args.semantic, len(mesh.faces))
    class_ids, class_info = resolve_face_classes(
        np.asarray(mesh.vertices, dtype=np.float64),
        np.asarray(mesh.faces, dtype=np.int64),
        up_axis=args.up_axis,
        semantic_data=sem,
    )

    runs: list[dict[str, Any]] = []

    # 1. Proposed tolerance mode (default 5/10/30 mm)
    tol_cfg = default_tolerance_decimation_settings()
    tol_metrics: dict[str, Any] = {}
    t0 = time.perf_counter()
    tol_mesh = decimate_mesh_tolerance(
        mesh,
        tol_cfg,
        meters_per_unit=args.meters_per_unit,
        up_axis=args.up_axis,
        voxel_size=args.voxel_size,
        semantic_data=sem,
        metrics=tol_metrics,
    )
    dt = time.perf_counter() - t0
    runs.append(
        _evaluate_candidate(
            "tolerance_default_5_10_30mm",
            mesh,
            tol_mesh,
            class_ids=class_ids,
            meters_per_unit=args.meters_per_unit,
            runtime_seconds=dt,
            sample_count=args.samples,
            extra={
                "conservative_error_bound_m": tol_metrics.get("conservative_error_bound_m"),
                "rolled_back_patches": tol_metrics.get("rolled_back_patches"),
                "rollback_reasons": tol_metrics.get("rollback_reasons"),
                "per_class_metrics": tol_metrics.get("per_class"),
            },
        )
    )

    # 2. Control QEM at matched face budget
    matched_faces = len(tol_mesh.faces)
    qem_matched_metrics: dict[str, Any] = {}
    t0 = time.perf_counter()
    qem_matched = simplify_mesh(
        mesh,
        {
            "enabled": True,
            "mode": "ratio",
            "target_face_ratio": 0.5,
            "target_face_count": matched_faces,
            "preserve_border": True,
            "partitioned": False,
        },
        metrics=qem_matched_metrics,
    )
    dt = time.perf_counter() - t0
    runs.append(
        _evaluate_candidate(
            "control_qem_matched_faces",
            mesh,
            qem_matched,
            class_ids=class_ids,
            meters_per_unit=args.meters_per_unit,
            runtime_seconds=dt,
            sample_count=args.samples,
        )
    )

    # 3. Less-reduced QEM control (halfway between matched budget and input)
    less_faces = (matched_faces + len(mesh.faces)) // 2
    t0 = time.perf_counter()
    qem_less = simplify_mesh(
        mesh,
        {
            "enabled": True,
            "mode": "ratio",
            "target_face_ratio": 0.75,
            "target_face_count": less_faces,
            "preserve_border": True,
            "partitioned": False,
        },
    )
    dt = time.perf_counter() - t0
    runs.append(
        _evaluate_candidate(
            "control_qem_less_reduced",
            mesh,
            qem_less,
            class_ids=class_ids,
            meters_per_unit=args.meters_per_unit,
            runtime_seconds=dt,
            sample_count=args.samples,
        )
    )

    # 4. Missing semantics regression
    no_sem_metrics: dict[str, Any] = {}
    t0 = time.perf_counter()
    no_sem_mesh = decimate_mesh_tolerance(
        mesh,
        tol_cfg,
        meters_per_unit=args.meters_per_unit,
        up_axis=args.up_axis,
        voxel_size=args.voxel_size,
        semantic_data=None,
        metrics=no_sem_metrics,
    )
    dt = time.perf_counter() - t0
    runs.append(
        _evaluate_candidate(
            "tolerance_missing_semantics",
            mesh,
            no_sem_mesh,
            class_ids=class_ids,
            meters_per_unit=args.meters_per_unit,
            runtime_seconds=dt,
            sample_count=args.samples,
            extra={
                "conservative_error_bound_m": no_sem_metrics.get("conservative_error_bound_m"),
                "unknown_face_ratio": no_sem_metrics.get("unknown_face_ratio"),
            },
        )
    )

    # 5. Optional tolerance multiplier sweep
    if args.run_sweep:
        for mult in (0.5, 2.0):
            cfg_s = default_tolerance_decimation_settings()
            cfg_s["global_max_error_m"] = 0.030 * mult
            cfg_s["class_tolerances_m"] = {
                k: v * mult for k, v in DEFAULT_CLASS_TOLERANCES_M.items()
            }
            m_s: dict[str, Any] = {}
            t0 = time.perf_counter()
            out_s = decimate_mesh_tolerance(
                mesh,
                cfg_s,
                meters_per_unit=args.meters_per_unit,
                up_axis=args.up_axis,
                voxel_size=args.voxel_size,
                semantic_data=sem,
                metrics=m_s,
            )
            dt = time.perf_counter() - t0
            runs.append(
                _evaluate_candidate(
                    f"tolerance_sweep_x{mult}",
                    mesh,
                    out_s,
                    class_ids=class_ids,
                    meters_per_unit=args.meters_per_unit,
                    runtime_seconds=dt,
                    sample_count=args.samples,
                    extra={
                        "conservative_error_bound_m": m_s.get("conservative_error_bound_m"),
                        "rolled_back_patches": m_s.get("rolled_back_patches"),
                    },
                )
            )

    report = {
        "input": str(args.input),
        "semantic": str(args.semantic) if args.semantic else None,
        "meters_per_unit": args.meters_per_unit,
        "class_info": class_info,
        "runs": runs,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote evaluation report to {args.output}")


if __name__ == "__main__":
    main()
