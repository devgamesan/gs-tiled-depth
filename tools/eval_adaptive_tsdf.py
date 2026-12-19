"""Evaluate semantic-guided adaptive TSDF selection masks (Stage 4A) and 2-level TSDF (Stage 4B).

Stage 4A (`audit-masks`):
  Audits block-level coarsening masks on the exact same spatial grid without
  changing TSDF extraction:
    - geometry_only: planar normal consistency + plane-fit residual (analogous to #49/#92)
    - semantic_only: broad corroborated floor_ground / wall_ceiling interiors with
      protection band around stairs, obstacle, unknown, and class boundaries
    - semantic_plus_geom: predicted multiview semantic mask + geometry corroboration
    - oracle (when --reference is provided): reference-box-aware planar upper bound

  Measures coarsened block/area fractions, theoretical sparse-voxel savings
  (with and without a 1-block fine transition band), false coarsening of
  annotated features, and boundary uncertainty.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import resource
import time
from pathlib import Path

import numpy as np
import trimesh

from gs_tiled_depth.meshio import load_mesh

CLASS_NAMES = ("unknown", "floor_ground", "wall_ceiling", "stairs", "obstacle")
UNKNOWN_ID = 0
FLOOR_ID = 1
WALL_ID = 2
STAIRS_ID = 3
OBSTACLE_ID = 4


def _peak_rss_mib() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _plane_fit_metrics(points: np.ndarray, normals: np.ndarray, weights: np.ndarray) -> dict:
    """Weighted PCA plane fit residual and normal alignment for a block's faces."""
    w = weights / max(float(weights.sum()), 1e-12)
    centroid = np.sum(points * w[:, None], axis=0)
    centered = points - centroid
    cov = (centered * w[:, None]).T @ centered
    eigvals, eigvecs = np.linalg.eigh(cov)
    plane_n = eigvecs[:, 0]
    norm_n = np.linalg.norm(plane_n)
    if norm_n < 1e-12:
        return {"residual_p95": float("inf"), "normal_dot_mean": 0.0, "normal_angle_p95": 90.0}
    plane_n = plane_n / norm_n
    dists = np.abs(centered @ plane_n)
    dots = np.abs(normals @ plane_n)
    dots = np.clip(dots, 0.0, 1.0)
    angles = np.degrees(np.arccos(dots))
    return {
        "residual_p95": float(np.percentile(dists, 95)),
        "normal_dot_mean": float(np.sum(dots * w)),
        "normal_angle_p95": float(np.percentile(angles, 95)),
        "plane_normal": plane_n,
    }


def _block_keys(points: np.ndarray, block_size: float) -> np.ndarray:
    return np.floor(points / block_size).astype(np.int64)


def _neighbor_offsets_26() -> list[tuple[int, int, int]]:
    offsets = []
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for dz in (-1, 0, 1):
                if dx or dy or dz:
                    offsets.append((dx, dy, dz))
    return offsets


def _erode_mask_26(
    coarse_keys: set[tuple[int, int, int]], all_keys: set[tuple[int, int, int]]
) -> set[tuple[int, int, int]]:
    """Keep a block coarse only if none of its observed 26-neighbors is forced fine."""
    offsets = _neighbor_offsets_26()
    eroded = set()
    for k in coarse_keys:
        ok = True
        for dx, dy, dz in offsets:
            nk = (k[0] + dx, k[1] + dy, k[2] + dz)
            if nk in all_keys and nk not in coarse_keys:
                ok = False
                break
        if ok:
            eroded.add(k)
    return eroded


def _transition_band_keys(
    coarse_keys: set[tuple[int, int, int]], all_keys: set[tuple[int, int, int]]
) -> set[tuple[int, int, int]]:
    """Observed fine blocks adjacent to at least one coarse block."""
    offsets = _neighbor_offsets_26()
    band = set()
    for k in all_keys - coarse_keys:
        for dx, dy, dz in offsets:
            if (k[0] + dx, k[1] + dy, k[2] + dz) in coarse_keys:
                band.add(k)
                break
    return band


def _box_intersects_block(
    block_key: tuple[int, int, int],
    block_size: float,
    lo: np.ndarray,
    hi: np.ndarray,
    margin: float = 0.0,
) -> bool:
    b_lo = np.asarray(block_key, dtype=np.float64) * block_size
    b_hi = b_lo + block_size
    return bool(np.all((b_hi >= lo - margin) & (b_lo <= hi + margin)))


def _evaluate_mask(
    name: str,
    coarse_raw: set[tuple[int, int, int]],
    all_keys: set[tuple[int, int, int]],
    blocks: dict[tuple[int, int, int], dict],
    face_block_keys: list[tuple[int, int, int]],
    face_areas: np.ndarray,
    face_centroids: np.ndarray,
    reference: dict | None,
    apply_transition_erosion: bool = True,
) -> dict:
    # With a 1-block fine transition band around non-coarse blocks:
    coarse = _erode_mask_26(coarse_raw, all_keys) if apply_transition_erosion else set(coarse_raw)
    band = _transition_band_keys(coarse, all_keys)

    total_blocks = len(all_keys)
    total_area = float(face_areas.sum())
    total_faces = len(face_areas)

    coarse_blocks = len(coarse)
    coarse_area = sum(blocks[k]["area"] for k in coarse)
    coarse_faces = sum(blocks[k]["face_count"] for k in coarse)

    # Sparse voxel savings assuming coarse = 2x fine (1/8 voxels in coarse blocks).
    # Transition band stays fine (no savings there).
    raw_frac = len(coarse_raw) / max(total_blocks, 1)
    coarse_frac = coarse_blocks / max(total_blocks, 1)
    theoretical_voxel_savings_raw = raw_frac * (7.0 / 8.0)
    theoretical_voxel_savings_with_band = coarse_frac * (7.0 / 8.0)

    # Boundary uncertainty: fraction of coarse blocks adjacent to mixed-class/unknown blocks.
    mixed_or_unk_keys = {k for k, b in blocks.items() if b["has_boundary_or_unknown"]}
    offsets = _neighbor_offsets_26()
    coarse_adj_uncertain = sum(
        1
        for k in coarse
        if any((k[0] + dx, k[1] + dy, k[2] + dz) in mixed_or_unk_keys for dx, dy, dz in offsets)
    )

    # False coarsening per annotated feature box (if reference is present).
    feature_coarsened = {}
    if reference is not None:
        in_coarse_face = np.fromiter(
            (k in coarse for k in face_block_keys), dtype=bool, count=total_faces
        )
        for reg in reference.get("regions", []):
            rid = reg["id"]
            lbl = reg["label"]
            lo = np.asarray(reg["bounds"][0], dtype=np.float64)
            hi = np.asarray(reg["bounds"][1], dtype=np.float64)
            inside = np.all((face_centroids >= lo) & (face_centroids <= hi), axis=1)
            n_in = int(inside.sum())
            n_bad = int((inside & in_coarse_face).sum())
            feature_coarsened[rid] = {
                "label": lbl,
                "faces_in_box": n_in,
                "coarsened_faces": n_bad,
                "coarsened_frac": float(n_bad / n_in) if n_in else None,
            }

    return {
        "name": name,
        "transition_erosion": apply_transition_erosion,
        "total_blocks": total_blocks,
        "coarse_blocks_raw": len(coarse_raw),
        "coarse_blocks": coarse_blocks,
        "coarse_block_frac_raw": float(raw_frac),
        "coarse_block_frac": float(coarse_frac),
        "transition_band_blocks": len(band),
        "transition_band_frac": float(len(band) / max(total_blocks, 1)),
        "coarse_area_frac": float(coarse_area / max(total_area, 1e-12)),
        "coarse_face_frac": float(coarse_faces / max(total_faces, 1)),
        "theoretical_voxel_savings_raw": float(theoretical_voxel_savings_raw),
        "theoretical_voxel_savings_with_band": float(theoretical_voxel_savings_with_band),
        "coarse_adjacent_uncertain_blocks": coarse_adj_uncertain,
        "coarse_adjacent_uncertain_frac": float(coarse_adj_uncertain / max(coarse_blocks, 1)),
        "feature_coarsening": feature_coarsened,
    }


def _audit_masks(args: argparse.Namespace) -> None:
    t0 = time.perf_counter()
    mesh = load_mesh(args.baseline_mesh)
    if not isinstance(mesh, trimesh.Trimesh):
        raise ValueError(f"Expected Trimesh from {args.baseline_mesh}")
    centroids = np.asarray(mesh.triangles_center, dtype=np.float64)
    normals = np.asarray(mesh.face_normals, dtype=np.float64)
    areas = np.asarray(mesh.area_faces, dtype=np.float64)
    n_faces = len(centroids)

    with np.load(args.sidecar_npz) as sc:
        multi_label = np.asarray(sc["multi_label"], dtype=np.int64)
        multi_conf = np.asarray(sc["multi_conf"], dtype=np.float32)
        multi_views = np.asarray(sc["multi_views"], dtype=np.int64)
        sc_centroids = np.asarray(sc["face_centroids"], dtype=np.float64)

    if len(multi_label) != n_faces:
        raise ValueError(f"Sidecar face count ({len(multi_label)}) != mesh face count ({n_faces})")
    centroid_err = float(np.max(np.abs(centroids - sc_centroids))) if n_faces else 0.0
    if centroid_err > 1e-3:
        raise ValueError(f"Sidecar/mesh centroid mismatch: max_err={centroid_err:.6f}")

    reference = json.loads(args.reference.read_text()) if args.reference is not None else None
    semantic_summary = (
        json.loads(args.semantic_summary.read_text()) if args.semantic_summary is not None else None
    )

    voxel_size = float(args.voxel_size)
    out = {
        "baseline_mesh": str(args.baseline_mesh),
        "baseline_sha256": _sha256(args.baseline_mesh),
        "sidecar_npz": str(args.sidecar_npz),
        "sidecar_sha256": _sha256(args.sidecar_npz),
        "reference": str(args.reference) if args.reference else None,
        "faces": n_faces,
        "total_area": float(areas.sum()),
        "voxel_size": voxel_size,
        "centroid_alignment_max_err": centroid_err,
        "semantic_class_face_frac": {
            CLASS_NAMES[c]: float((areas[multi_label == c].sum()) / max(float(areas.sum()), 1e-12))
            for c in range(len(CLASS_NAMES))
        },
        "semantic_timing_from_summary": (
            {
                k: semantic_summary[k]
                for k in (
                    "inference_seconds",
                    "render_seconds",
                    "aggregation_seconds",
                    "peak_vram_mib",
                )
                if k in semantic_summary
            }
            if semantic_summary
            else None
        ),
        "block_audits": {},
    }

    for block_voxels in args.block_voxels:
        block_size = block_voxels * voxel_size
        keys_arr = _block_keys(centroids, block_size)
        face_keys = [tuple(map(int, row)) for row in keys_arr]

        # Group faces by block.
        buckets: dict[tuple[int, int, int], list[int]] = {}
        for idx, k in enumerate(face_keys):
            buckets.setdefault(k, []).append(idx)

        blocks: dict[tuple[int, int, int], dict] = {}
        for k, idxs in buckets.items():
            ii = np.asarray(idxs, dtype=np.int64)
            pts = centroids[ii]
            nrms = normals[ii]
            w = areas[ii]
            lbls = multi_label[ii]
            confs = multi_conf[ii]
            vws = multi_views[ii]
            total_w = float(w.sum())

            pfit = _plane_fit_metrics(pts, nrms, w)
            class_fracs = {
                c: float(w[lbls == c].sum() / max(total_w, 1e-12)) for c in range(len(CLASS_NAMES))
            }
            dominant_c = max(class_fracs, key=lambda c: class_fracs[c])
            coarse_sem_frac = class_fracs[FLOOR_ID] + class_fracs[WALL_ID]
            protected_sem_frac = class_fracs[STAIRS_ID] + class_fracs[OBSTACLE_ID]
            unknown_sem_frac = class_fracs[UNKNOWN_ID]
            high_conf_mask = (vws >= args.min_views) & (confs >= args.min_conf)
            high_conf_frac = float(w[high_conf_mask].sum() / max(total_w, 1e-12))

            blocks[k] = {
                "face_count": len(ii),
                "area": total_w,
                "residual_p95": pfit["residual_p95"],
                "normal_dot_mean": pfit["normal_dot_mean"],
                "normal_angle_p95": pfit["normal_angle_p95"],
                "class_fracs": class_fracs,
                "dominant_class": dominant_c,
                "coarse_sem_frac": coarse_sem_frac,
                "protected_sem_frac": protected_sem_frac,
                "unknown_sem_frac": unknown_sem_frac,
                "high_conf_frac": high_conf_frac,
                "has_boundary_or_unknown": (
                    (unknown_sem_frac > 0.01) or (max(class_fracs.values()) < 0.95)
                ),
            }

        all_keys = set(blocks.keys())

        # Mask 1: geometry-only (#49/#92 analog: strict planar fit + normal consistency).
        geom_only_raw = {
            k
            for k, b in blocks.items()
            if b["face_count"] >= args.min_faces
            and b["normal_dot_mean"] >= 0.96
            and b["normal_angle_p95"] <= 15.0
            and b["residual_p95"] <= 0.5 * voxel_size
        }

        # Mask 2: semantic-only (pure floor_ground or wall_ceiling, zero stairs/obstacle/unknown).
        sem_only_raw = {
            k
            for k, b in blocks.items()
            if b["face_count"] >= args.min_faces
            and b["dominant_class"] in (FLOOR_ID, WALL_ID)
            and b["class_fracs"][b["dominant_class"]] >= args.semantic_purity
            and b["protected_sem_frac"] <= args.max_protected_frac
            and b["unknown_sem_frac"] <= args.max_unknown_frac
            and b["high_conf_frac"] >= args.min_high_conf_frac
        }

        # Mask 3: predicted semantic + geometry corroboration (Issue #149 requirement).
        sem_geom_raw = {
            k
            for k in sem_only_raw
            if blocks[k]["normal_dot_mean"] >= 0.93
            and blocks[k]["normal_angle_p95"] <= 20.0
            and blocks[k]["residual_p95"] <= 1.0 * voxel_size
        }

        # Mask 4: oracle (reference-aware planar interior excluding non-floor features + margin).
        oracle_raw = None
        if reference is not None:
            protected_boxes = []
            for reg in reference.get("regions", []):
                # Only "floor" is a verified broad coarsenable surface; everything else stays fine.
                if reg["id"] != "floor":
                    protected_boxes.append(
                        (
                            np.asarray(reg["bounds"][0], dtype=np.float64),
                            np.asarray(reg["bounds"][1], dtype=np.float64),
                        )
                    )
            margin = 2.0 * voxel_size
            oracle_raw = {
                k
                for k, b in blocks.items()
                if b["face_count"] >= args.min_faces
                and b["normal_dot_mean"] >= 0.93
                and b["normal_angle_p95"] <= 20.0
                and b["residual_p95"] <= 1.0 * voxel_size
                and not any(
                    _box_intersects_block(k, block_size, lo, hi, margin)
                    for lo, hi in protected_boxes
                )
            }

        results = {}
        for mname, raw in (
            ("geometry_only", geom_only_raw),
            ("semantic_only", sem_only_raw),
            ("semantic_plus_geom", sem_geom_raw),
            *((("oracle", oracle_raw),) if oracle_raw is not None else ()),
        ):
            results[f"{mname}_eroded"] = _evaluate_mask(
                mname, raw, all_keys, blocks, face_keys, areas, centroids, reference, True
            )
            results[f"{mname}_uneroded"] = _evaluate_mask(
                mname, raw, all_keys, blocks, face_keys, areas, centroids, reference, False
            )

        out["block_audits"][f"b{block_voxels}"] = {
            "block_voxels": block_voxels,
            "block_size": block_size,
            "total_blocks": len(all_keys),
            "masks": results,
        }

        print(
            f"=== block_voxels={block_voxels} (size={block_size:.2f} u, blocks={len(all_keys)}) ==="
        )
        for mkey, mres in results.items():
            if not mkey.endswith("_eroded"):
                continue
            bad = {
                rid: f"{info['coarsened_frac'] * 100:.1f}%"
                for rid, info in mres["feature_coarsening"].items()
                if info["coarsened_frac"] and info["coarsened_frac"] > 0 and rid != "floor"
            }
            print(
                f"  {mres['name']:20s}: raw={mres['coarse_block_frac_raw'] * 100:5.1f}% "
                f"eroded={mres['coarse_block_frac'] * 100:5.1f}% "
                f"area={mres['coarse_area_frac'] * 100:5.1f}% "
                f"band={mres['transition_band_frac'] * 100:5.1f}% "
                f"save(w/band)={mres['theoretical_voxel_savings_with_band'] * 100:5.1f}% "
                f"false_coarse={bad or 'none'}"
            )

    out["elapsed_seconds"] = time.perf_counter() - t0
    out["peak_rss_mib"] = _peak_rss_mib()
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(out, indent=2))
    print(
        f"Wrote {args.output_json} ({out['elapsed_seconds']:.2f}s, peak RSS {out['peak_rss_mib']:.1f} MiB)"
    )


def _fuse_tile_custom(
    params: dict,
    frames: list[dict],
    voxel_size_input: float,
    sdf_trunc_input: float,
) -> tuple[np.ndarray, np.ndarray]:
    import open3d as o3d

    scale = float(params["normalization_scale"])
    k = np.asarray(params["intrinsic_matrix"], dtype=np.float64)
    v_norm = voxel_size_input * scale
    trunc_norm = sdf_trunc_input * scale
    far = float(params["far"])
    api = o3d.pipelines.integration
    volume = api.ScalableTSDFVolume(
        voxel_length=v_norm, sdf_trunc=trunc_norm, color_type=api.TSDFVolumeColorType.NoColor
    )
    h, w = frames[0]["depth"].shape
    intrinsic = o3d.camera.PinholeCameraIntrinsic(w, h, k[0, 0], k[1, 1], k[0, 2], k[1, 2])
    blank = o3d.geometry.Image(np.zeros((h, w, 3), dtype=np.uint8))
    for fr in frames:
        rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
            blank,
            o3d.geometry.Image(np.ascontiguousarray(fr["depth"])),
            depth_scale=1.0,
            depth_trunc=far,
            convert_rgb_to_intensity=False,
        )
        volume.integrate(rgbd, intrinsic, fr["pose"])
    mesh = volume.extract_triangle_mesh()
    if not mesh.has_triangles():
        return np.empty((0, 3), dtype=np.float64), np.empty((0, 3), dtype=np.int64)
    return np.asarray(mesh.vertices, dtype=np.float64), np.asarray(mesh.triangles, dtype=np.int64)


def _fine_upper_bound(args: argparse.Namespace) -> None:
    """Replay saved depth maps at standard (0.05 u) vs fine (0.025 u) voxels."""
    from gs_tiled_depth.config import load_config
    from gs_tiled_depth.tile_mesh import _boundary_edges

    if __package__:
        from .eval_confidence_tsdf import (
            _compute_tile_clip_bounds,
            _export_variant,
            _load_tile_artifacts,
            _weld_and_convert,
        )
    else:
        from eval_confidence_tsdf import (
            _compute_tile_clip_bounds,
            _export_variant,
            _load_tile_artifacts,
            _weld_and_convert,
        )

    config = load_config(args.config_path)
    rep = json.loads((args.replay_case_dir / "report.json").read_text())
    artifact_root = args.replay_case_dir / "mesh_artifacts"
    tile_keys = [tuple(t["tile"]) for t in rep["tiles"]]

    tile_artifacts = []
    clip_bounds = {}
    for key in tile_keys:
        tdir = artifact_root / f"tile_{'_'.join(map(str, key))}"
        params, frames = _load_tile_artifacts(tdir)
        tile_artifacts.append((key, params, frames))
        clip_bounds[key] = _compute_tile_clip_bounds(rep, config, params, key)
    params0 = tile_artifacts[0][1]

    variants = (
        ("v005_t020", 0.05, 0.20),
        ("v0025_t020", 0.025, 0.20),
        ("v0025_t010", 0.025, 0.10),
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary: dict[str, dict] = {"tiles": [list(k) for k in tile_keys], "variants": {}}
    for name, v_in, t_in in variants:
        tv = time.perf_counter()
        tiles_out = []
        for key, params, frames in tile_artifacts:
            vn, fn = _fuse_tile_custom(params, frames, v_in, t_in)
            tiles_out.append((key, vn, fn))
        # Adjust params0 voxel_size copy so weld tolerances scale properly in source units.
        p_weld = dict(params0)
        p_weld["voxel_size"] = v_in * float(params0["normalization_scale"])
        v_out, f_out = _weld_and_convert(
            tiles_out, clip_bounds, p_weld, config, args.output_dir / f"_work_{name}"
        )
        elapsed = time.perf_counter() - tv
        _, topo = _boundary_edges(f_out, return_topology=True)
        meta = {
            "voxel_size_input": v_in,
            "sdf_trunc_input": t_in,
            "truncation_voxels": t_in / v_in,
            "elapsed_seconds": elapsed,
            **topo,
        }
        _export_variant(args.output_dir, name, v_out, f_out, config, meta)
        summary["variants"][name] = {"faces": len(f_out), "vertices": len(v_out), **meta}
        print(
            f"[{name}] voxel={v_in} trunc={t_in} faces={len(f_out):,} "
            f"bnd={topo['boundary_edges']:,} nm={topo['non_manifold_edges']} "
            f"time={elapsed:.2f}s rss={_peak_rss_mib():.1f}MiB",
            flush=True,
        )
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_audit = sub.add_parser(
        "audit-masks", help="Stage 4A: audit selection masks without changing TSDF"
    )
    p_audit.add_argument("baseline_mesh", type=Path)
    p_audit.add_argument("sidecar_npz", type=Path)
    p_audit.add_argument("output_json", type=Path)
    p_audit.add_argument("--reference", type=Path, default=None)
    p_audit.add_argument("--semantic-summary", type=Path, default=None)
    p_audit.add_argument("--voxel-size", type=float, default=0.05)
    p_audit.add_argument("--block-voxels", type=int, nargs="+", default=[8, 16])
    p_audit.add_argument("--min-faces", type=int, default=8)
    p_audit.add_argument("--min-views", type=int, default=2)
    p_audit.add_argument("--min-conf", type=float, default=0.5)
    p_audit.add_argument("--min-high-conf-frac", type=float, default=0.75)
    p_audit.add_argument("--semantic-purity", type=float, default=0.90)
    p_audit.add_argument("--max-protected-frac", type=float, default=0.01)
    p_audit.add_argument("--max-unknown-frac", type=float, default=0.05)
    p_audit.set_defaults(func=_audit_masks)

    p_fine = sub.add_parser(
        "fine-upper-bound", help="Replay saved depth maps at 0.05 u vs 0.025 u voxels"
    )
    p_fine.add_argument("replay_case_dir", type=Path)
    p_fine.add_argument("config_path", type=Path)
    p_fine.add_argument("output_dir", type=Path)
    p_fine.set_defaults(func=_fine_upper_bound)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
