"""Offline Phase 2 evaluation of semantic-assisted floor selection for Issue #152.

Leaves src/gs_tiled_depth/ untouched. Compares:
  1. unmodified_baseline: raw unreduced stitched mesh (floor correction disabled)
  2. geom_only_floor: current develop detect_floors + replace_patches
  3. semantic_veto_floor: same geometric floor detection & safeguards, adding
     high-confidence non-floor (obstacle / wall_ceiling) veto at candidate and
     face levels while falling back to existing behavior on unknown/low-conf faces.

Also audits ceiling-plane hypotheses (e.g. Trogir's outdoor floor grabbed as
ceiling) when --test-ceiling-confusion is passed.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import open3d as o3d
import trimesh
from scipy.spatial import cKDTree

from gs_tiled_depth.floor_detection import detect_floors
from gs_tiled_depth.floor_geometry import replace_patches
from gs_tiled_depth.mesh_plane_flattening import _plane_hypotheses
from gs_tiled_depth.meshio import load_mesh, save_mesh
from gs_tiled_depth.tile_mesh import _boundary_edges

CLASS_NAMES = ("unknown", "floor_ground", "wall_ceiling", "stairs", "obstacle")
UNKNOWN_ID = 0
FLOOR_ID = 1
WALL_ID = 2
STAIRS_ID = 3
OBSTACLE_ID = 4


def _semantic_breakdown(
    mask: np.ndarray,
    areas: np.ndarray,
    labels: np.ndarray,
    confs: np.ndarray,
    views: np.ndarray,
    min_conf: float,
    min_views: int,
    veto_stairs: bool = False,
) -> dict:
    m_areas = areas[mask]
    total = float(m_areas.sum())
    if total <= 0:
        return {"total_area": 0.0, "known_area": 0.0, "known_frac": 0.0, "classes": {}}
    trusted = (labels[mask] != UNKNOWN_ID) & (confs[mask] >= min_conf) & (views[mask] >= min_views)
    eff_labels = np.where(trusted, labels[mask], UNKNOWN_ID)
    classes = {}
    for cid, name in enumerate(CLASS_NAMES):
        c_area = float(m_areas[eff_labels == cid].sum())
        classes[name] = {"area": c_area, "area_frac": c_area / total}
    known_area = total - classes["unknown"]["area"]
    non_floor_known = (
        classes["obstacle"]["area"]
        + classes["wall_ceiling"]["area"]
        + (classes["stairs"]["area"] if veto_stairs else 0.0)
    )
    floor_known = classes["floor_ground"]["area"]
    return {
        "faces": int(mask.sum()),
        "total_area": total,
        "known_area": known_area,
        "known_frac": known_area / total,
        "non_floor_frac_of_known": non_floor_known / known_area if known_area > 0 else 0.0,
        "floor_frac_of_known": floor_known / known_area if known_area > 0 else 0.0,
        "stairs_area": classes["stairs"]["area"],
        "stairs_frac_of_known": classes["stairs"]["area"] / known_area if known_area > 0 else 0.0,
        "classes": classes,
    }


def _mesh_topology_and_displacement(
    orig_verts: np.ndarray,
    new_verts: np.ndarray,
    faces: np.ndarray,
) -> dict:
    _, stats = _boundary_edges(faces, return_topology=True)
    disp = np.linalg.norm(new_verts - orig_verts, axis=1)
    moved = disp > 1e-9
    v0, v1, v2 = new_verts[faces[:, 0]], new_verts[faces[:, 1]], new_verts[faces[:, 2]]
    n_new = np.cross(v1 - v0, v2 - v0)
    a_new = 0.5 * np.linalg.norm(n_new, axis=1)
    ov0, ov1, ov2 = orig_verts[faces[:, 0]], orig_verts[faces[:, 1]], orig_verts[faces[:, 2]]
    n_old = np.cross(ov1 - ov0, ov2 - ov0)
    a_old = 0.5 * np.linalg.norm(n_old, axis=1)
    new_degen = int(np.sum((a_new <= 1e-12) & (a_old > 1e-12)))
    flipped = int(np.sum((np.sum(n_new * n_old, axis=1) < 0) & (a_new > 1e-12) & (a_old > 1e-12)))
    return {
        "boundary_edges": int(stats["boundary_edges"]),
        "non_manifold_edges": int(stats["non_manifold_edges"]),
        "moved_vertices": int(moved.sum()),
        "disp_max": float(disp.max()) if len(disp) else 0.0,
        "disp_p95_moved": float(np.percentile(disp[moved], 95)) if np.any(moved) else 0.0,
        "new_degenerate_faces": new_degen,
        "flipped_faces": flipped,
    }


def _probe_reference(mesh: trimesh.Trimesh, reference: dict) -> dict:
    t_mesh = o3d.t.geometry.TriangleMesh.from_legacy(
        o3d.geometry.TriangleMesh(
            o3d.utility.Vector3dVector(np.asarray(mesh.vertices, dtype=np.float64)),
            o3d.utility.Vector3iVector(np.asarray(mesh.faces, dtype=np.int32)),
        )
    )
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(t_mesh)
    results = {}
    for p in reference.get("paths", []):
        pts = np.asarray(p["points"], dtype=np.float32)
        direction = pts[1] - pts[0]
        length = float(np.linalg.norm(direction))
        ray = np.concatenate((pts[0], direction / max(length, 1e-8))).reshape(1, 6)
        res = scene.cast_rays(o3d.core.Tensor(ray))
        t_hit = float(res["t_hit"].numpy()[0])
        hit = np.isfinite(t_hit) and t_hit <= length
        results[p["id"]] = {
            "expected": p["expected"],
            "hit": bool(hit),
            "pass": bool(
                (hit and p["expected"] == "hit") or (not hit and p["expected"] == "clear")
            ),
            "t_hit": t_hit if np.isfinite(t_hit) else None,
        }
    return results


def _run_ceiling_confusion_audit(
    vertices_centered: np.ndarray,
    faces: np.ndarray,
    areas: np.ndarray,
    voxel_size: float,
    labels: np.ndarray,
    confs: np.ndarray,
    views: np.ndarray,
    min_conf: float,
    min_views: int,
) -> list[dict]:
    mesh_c = trimesh.Trimesh(vertices=vertices_centered, faces=faces, process=False)
    centers = np.asarray(mesh_c.triangles_center, dtype=np.float64)
    normals = np.asarray(mesh_c.face_normals, dtype=np.float64)
    up = np.asarray((0.0, 1.0, 0.0), dtype=np.float64)
    hyps = _plane_hypotheses(centers, normals, areas, up, ["ceiling"], voxel_size)
    out = []
    for kind, n, d in hyps:
        close = (np.abs(centers @ n + d) <= 1.5 * voxel_size) & (
            np.abs(normals @ n) >= np.cos(np.deg2rad(30))
        )
        if not np.any(close):
            continue
        sem = _semantic_breakdown(close, areas, labels, confs, views, min_conf, min_views)
        veto = sem["known_frac"] >= 0.15 and sem["floor_frac_of_known"] >= 0.5
        out.append(
            {
                "kind": kind,
                "normal": [float(x) for x in n],
                "offset": float(d),
                "semantic": sem,
                "vetoed_as_floor_ground": bool(veto),
            }
        )
    return out


def _apply_floor_mode(
    vertices_centered: np.ndarray,
    faces: np.ndarray,
    areas: np.ndarray,
    origin: np.ndarray,
    voxel_size: float,
    semantic_veto: bool,
    labels: np.ndarray,
    confs: np.ndarray,
    views: np.ndarray,
    args,
):
    points = vertices_centered.copy()
    candidates = []
    total_replaced_area = 0.0
    total_replaced_patches = 0
    vetoed_candidates = 0
    vetoed_faces_total = 0

    veto_ids = (OBSTACLE_ID, WALL_ID, STAIRS_ID) if args.veto_stairs else (OBSTACLE_ID, WALL_ID)
    non_floor_face_mask = (
        np.isin(labels, veto_ids) & (confs >= args.min_conf) & (views >= args.min_views)
    )

    for idx, (mask, normal, offset) in enumerate(
        detect_floors(vertices_centered, faces, voxel_size)
    ):
        sem = _semantic_breakdown(
            mask,
            areas,
            labels,
            confs,
            views,
            args.min_conf,
            args.min_views,
            veto_stairs=args.veto_stairs,
        )
        y_vals = vertices_centered[faces[mask]].mean(axis=1)[:, 1] + origin[1]
        cand_info = {
            "index": idx,
            "is_terrain": normal is None,
            "normal": None if normal is None else [float(x) for x in normal],
            "offset_centered": None if offset is None else float(offset),
            "y_range": [float(y_vals.min()), float(y_vals.max())],
            "y_median": float(np.median(y_vals)),
            "semantic": sem,
        }

        use_mask = mask
        if semantic_veto:
            candidate_rejected = (
                sem["known_frac"] >= args.min_known_frac
                and sem["non_floor_frac_of_known"] >= args.veto_obstacle_ratio
                and sem["floor_frac_of_known"] < 0.2
            )
            if candidate_rejected:
                vetoed_candidates += 1
                cand_info["action"] = "vetoed_candidate"
                cand_info["replaced_area"] = 0.0
                cand_info["replaced_patches"] = 0
                candidates.append(cand_info)
                continue
            veto_faces = mask & non_floor_face_mask
            vetoed_faces_total += int(veto_faces.sum())
            use_mask = mask & ~veto_faces
            cand_info["vetoed_faces_inside"] = int(veto_faces.sum())
            if not np.any(use_mask):
                cand_info["action"] = "all_faces_vetoed"
                cand_info["replaced_area"] = 0.0
                cand_info["replaced_patches"] = 0
                candidates.append(cand_info)
                continue

        fitted = []
        points, _, summary = replace_patches(
            points,
            faces,
            use_mask,
            normal,
            offset,
            voxel_size,
            origin=origin,
            terrain_regions=fitted,
        )
        cand_info["action"] = "replaced"
        cand_info["replaced_area"] = float(summary["replaced_area"])
        cand_info["replaced_patches"] = int(summary["replaced_patches"])
        total_replaced_area += float(summary["replaced_area"])
        total_replaced_patches += int(summary["replaced_patches"])
        candidates.append(cand_info)

    return points, {
        "replaced_area": total_replaced_area,
        "replaced_patches": total_replaced_patches,
        "vetoed_candidates": vetoed_candidates,
        "vetoed_faces_inside_accepted": vetoed_faces_total,
        "candidates": candidates,
        "topology": _mesh_topology_and_displacement(vertices_centered, points, faces),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline_dir", type=Path)
    parser.add_argument("sidecar_path", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--up-axis", choices=("Y", "Z"), default="Y")
    parser.add_argument("--voxel-size", type=float, default=0.05)
    parser.add_argument("--min-conf", type=float, default=0.5)
    parser.add_argument("--min-views", type=int, default=2)
    parser.add_argument("--min-known-frac", type=float, default=0.15)
    parser.add_argument("--veto-obstacle-ratio", type=float, default=0.5)
    parser.add_argument("--reference", type=Path, default=None)
    parser.add_argument("--seam-x", type=float, default=None)
    parser.add_argument("--test-ceiling-confusion", action="store_true")
    parser.add_argument("--veto-stairs", action="store_true")
    parser.add_argument("--target-mesh", type=Path, default=None)
    args = parser.parse_args()

    t0 = time.perf_counter()
    target_path = (
        args.target_mesh if args.target_mesh is not None else args.baseline_dir / "stitched.ply"
    )
    mesh = load_mesh(target_path)
    side = np.load(args.sidecar_path)
    reprojected_from_sidecar = False
    if len(side["multi_label"]) == len(mesh.faces):
        labels = side["multi_label"].astype(np.int32)
        confs = side["multi_conf"].astype(np.float32)
        views = side["multi_views"].astype(np.int32)
    else:
        # Reproject sidecar semantic probabilities/views onto a simplified/modified target mesh
        src_centroids = side["face_centroids"].astype(np.float32)
        src_probs = side["multi_probs"].astype(np.float32)
        src_views = side["multi_views"].astype(np.int32)
        dst_centroids = np.asarray(mesh.triangles_center, dtype=np.float32)
        tree = cKDTree(src_centroids)
        radius = 2.5 * args.voxel_size
        dists, idxs = tree.query(dst_centroids, k=8, distance_upper_bound=radius)
        n_src = len(src_centroids)
        hit = idxs < n_src
        safe_idx = np.where(hit, idxs, 0)
        w = np.exp(-0.5 * (np.where(hit, dists, 0.0) / max(args.voxel_size, 1e-6)) ** 2).astype(
            np.float32
        )
        w *= hit.astype(np.float32)
        dst_probs = np.einsum("fk,fkc->fc", w, src_probs[safe_idx])
        w_sum = dst_probs.sum(axis=1)
        valid_dst = w_sum > 1e-6
        norm_probs = np.zeros_like(dst_probs)
        norm_probs[valid_dst] = dst_probs[valid_dst] / w_sum[valid_dst, None]
        valid_cls = norm_probs[:, 1:]
        v_sum = valid_cls.sum(axis=1)
        best_cls = np.argmax(valid_cls, axis=1) + 1
        confs = np.where(
            v_sum > 1e-6, valid_cls.max(axis=1) / np.maximum(v_sum, 1e-6) * v_sum, 0.0
        ).astype(np.float32)
        views = np.max(np.where(hit, src_views[safe_idx], 0), axis=1).astype(np.int32)
        labels = np.where(
            valid_dst & (views >= args.min_views) & (confs >= args.min_conf), best_cls, UNKNOWN_ID
        ).astype(np.int32)
        reprojected_from_sidecar = True

    args.output_dir.mkdir(parents=True, exist_ok=True)
    order = [1, 2, 0] if args.up_axis == "Z" else [0, 1, 2]
    restore = np.argsort(order)
    origin = np.asarray(mesh.bounds, dtype=np.float64).mean(axis=0)
    verts_c = (np.asarray(mesh.vertices, dtype=np.float64) - origin)[:, order]
    faces = np.asarray(mesh.faces, dtype=np.int64)
    areas = np.asarray(mesh.area_faces, dtype=np.float64)
    origin_y = origin[order]

    reference = json.loads(args.reference.read_text()) if args.reference is not None else None

    geom_verts_c, geom_stats = _apply_floor_mode(
        verts_c, faces, areas, origin_y, args.voxel_size, False, labels, confs, views, args
    )
    sem_verts_c, sem_stats = _apply_floor_mode(
        verts_c, faces, areas, origin_y, args.voxel_size, True, labels, confs, views, args
    )

    meshes = {
        "unmodified_baseline": mesh,
        "geom_only_floor": trimesh.Trimesh(
            vertices=geom_verts_c[:, restore] + origin, faces=faces, process=False
        ),
        "semantic_veto_floor": trimesh.Trimesh(
            vertices=sem_verts_c[:, restore] + origin, faces=faces, process=False
        ),
    }

    save_cfg = {
        "scene": {"up_axis": args.up_axis, "meters_per_unit": 1.0},
        "pipelines": {"mesh_postprocess": {"appearance": {"color_srgb": [0.72, 0.72, 0.72]}}},
    }
    probes = {}
    seams = {}
    for name, m in meshes.items():
        out_usdc = args.output_dir / f"{name}.usdc"
        save_mesh(m, out_usdc, save_cfg)
        if reference is not None:
            probes[name] = _probe_reference(m, reference)
        if args.seam_x is not None:
            from measure_seams import measure as measure_seam

            seam_stat, _ = measure_seam(m, args.seam_x, args.voxel_size)
            seams[name] = seam_stat

    report = {
        "baseline_dir": str(args.baseline_dir),
        "target_mesh": str(target_path),
        "reprojected_from_sidecar": reprojected_from_sidecar,
        "sidecar_path": str(args.sidecar_path),
        "mesh_faces": int(len(faces)),
        "settings": {
            "min_conf": args.min_conf,
            "min_views": args.min_views,
            "min_known_frac": args.min_known_frac,
            "veto_obstacle_ratio": args.veto_obstacle_ratio,
            "veto_stairs": args.veto_stairs,
        },
        "geom_only_floor": geom_stats,
        "semantic_veto_floor": sem_stats,
        "path_probes": probes,
        "seams": seams,
        "elapsed_seconds": time.perf_counter() - t0,
        "command": sys.argv,
    }
    if args.test_ceiling_confusion:
        report["ceiling_confusion_audit"] = _run_ceiling_confusion_audit(
            verts_c,
            faces,
            areas,
            args.voxel_size,
            labels,
            confs,
            views,
            args.min_conf,
            args.min_views,
        )

    out_json = args.output_dir / "floor_eval_report.json"
    out_json.write_text(json.dumps(report, indent=2))
    print(
        f"geom_only: replaced_area={geom_stats['replaced_area']:.3f} patches={geom_stats['replaced_patches']} "
        f"moved={geom_stats['topology']['moved_vertices']}"
    )
    print(
        f"semantic_veto: replaced_area={sem_stats['replaced_area']:.3f} patches={sem_stats['replaced_patches']} "
        f"vetoed_cands={sem_stats['vetoed_candidates']} vetoed_faces={sem_stats['vetoed_faces_inside_accepted']} "
        f"moved={sem_stats['topology']['moved_vertices']}"
    )
    print("Saved:", out_json)


if __name__ == "__main__":
    main()
