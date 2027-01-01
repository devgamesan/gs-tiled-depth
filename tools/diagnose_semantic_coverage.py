#!/usr/bin/env python3
"""Diagnose semantic label coverage and mutually exclusive Unknown face causes."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
import trimesh

from gs_tiled_depth._semantic_raycast_warp import create_warp_mesh_raycaster
from gs_tiled_depth.config import load_config
from gs_tiled_depth.console import log as log_message
from gs_tiled_depth.meshio import mesh_from_arrays
from gs_tiled_depth.plyio import read_gaussian_ply
from gs_tiled_depth.semantic_inference import (
    _SEMANTIC_FOV_DEGREES,
    CLASS_NAMES,
    FLOOR_ID,
    OBSTACLE_ID,
    STAIRS_ID,
    UNKNOWN_ID,
    WALL_ID,
    _auto_surface_cameras,
    _iter_face_geometry,
    _load_sidecar,
    _normalized_to_source,
    _occupied_surface_cells,
    _plan_visibility_cameras,
    _sidecar_cache_key,
    _source_to_normalized,
    _transfer_multiview,
    run_semantic_inference,
)
from gs_tiled_depth.stitched import (
    _UP_Y_TO_Z,
    _filter_floater_gaussians,
    _normalize_scene_bounds,
)

# Diagnostic category IDs and linear RGB colors (for USD displayColor / PLY face_colors).
DIAG_CATEGORIES: tuple[tuple[str, tuple[float, float, float]], ...] = (
    ("trusted_floor_ground", (0.15, 0.72, 0.25)),
    ("trusted_wall_ceiling", (0.20, 0.45, 0.85)),
    ("trusted_stairs", (0.95, 0.78, 0.12)),
    ("trusted_obstacle", (0.85, 0.30, 0.85)),
    ("unobserved", (0.15, 0.15, 0.15)),
    ("visible_no_transfer", (0.95, 0.12, 0.12)),
    ("insufficient_views", (0.98, 0.50, 0.10)),
    ("mapped_unknown_dominant", (0.10, 0.85, 0.90)),
    ("low_conf_conflict", (0.65, 0.65, 0.65)),
)
DIAG_ID = {name: idx for idx, (name, _) in enumerate(DIAG_CATEGORIES)}
DIAG_COLORS = np.asarray([rgb for _, rgb in DIAG_CATEGORIES], dtype=np.float32)


def _find_pre_semantic_mesh_path(work_dir: Path) -> Path:
    for stage in ("smoothing", "hole_filling", "cleaning"):
        candidate = work_dir / f"postprocess-{stage}.npz"
        if candidate.exists():
            return candidate
    for stage in ("smoothing", "hole_filling", "cleaning"):
        matches = sorted(work_dir.rglob(f"postprocess-{stage}.npz"))
        if matches:
            return matches[-1]
    raise FileNotFoundError(
        f"Could not find postprocess-smoothing.npz (or hole_filling/cleaning) under {work_dir}"
    )


def _load_mesh_from_npz(path: Path) -> trimesh.Trimesh:
    with np.load(path, allow_pickle=False) as archive:
        return mesh_from_arrays(archive["vertices"], archive["faces"])


def _build_semantic_context(
    ply_path: Path,
    config: dict[str, Any],
    work_dir: Path,
    device: torch.device,
    report_path: Path | None,
) -> tuple[dict[str, Any], np.ndarray]:
    recon = config["pipelines"]["reconstruction"]
    up_axis = config["scene"]["up_axis"]
    meters_per_unit = float(config["scene"]["meters_per_unit"])
    voxel_size = float(recon["tsdf"]["voxel_size"])
    vdepth = recon["virtual_depth"]
    coordinate_transform = _UP_Y_TO_Z if up_axis == "Y" else np.eye(3)

    if report_path is not None and report_path.exists():
        report = json.loads(report_path.read_text(encoding="utf-8"))
        rs = report["reconstruction_settings"]
        norm_center = np.asarray(rs["normalization_center"], dtype=np.float64)
        norm_scale = float(rs["normalization_scale"])
        source_sha256 = str(report["input_sha256"])
        active_indices: np.ndarray | None = None
        if recon["floater_removal"]["enabled"]:
            data = read_gaussian_ply(ply_path)
            active_indices, _, _, _, _, _ = _filter_floater_gaussians(data, recon, voxel_size)
            del data
    else:
        data = read_gaussian_ply(ply_path)
        source_sha256 = data.source_sha256
        active_indices, scene_min, scene_max, _, _, _ = _filter_floater_gaussians(
            data, recon, voxel_size
        )
        norm_center, norm_scale, _, _ = _normalize_scene_bounds(scene_min, scene_max, up_axis)
        del data

    source_origin = norm_center @ coordinate_transform
    context = {
        "ply_path": ply_path,
        "source_sha256": source_sha256,
        "active_indices": active_indices,
        "normalization_center": norm_center,
        "normalization_scale": norm_scale,
        "coordinate_transform": coordinate_transform,
        "up_axis": up_axis,
        "meters_per_unit": meters_per_unit,
        "voxel_size": voxel_size,
        "resolution": list(vdepth["resolution"]),
        "vertical_fov_degrees": float(vdepth["vertical_fov_degrees"]),
        "min_alpha": float(vdepth["min_alpha"]),
        "work_dir": work_dir,
        "source_origin": source_origin,
        "device": device,
    }
    return context, source_origin


def _plan_cameras(
    mesh: trimesh.Trimesh,
    source_origin: np.ndarray,
    context: dict[str, Any],
    semantic_settings: dict[str, Any],
    device: torch.device,
    *,
    width: int = 512,
    height: int = 512,
) -> list[dict[str, Any]]:
    fov_degrees = float(_SEMANTIC_FOV_DEGREES)
    camera_mode = semantic_settings["camera_mode"]
    raycast_backend = str(semantic_settings.get("raycast_backend", "auto"))
    occupied_cells = _occupied_surface_cells(mesh, source_origin, context)

    groups: list[
        tuple[str, list[tuple[np.ndarray, np.ndarray]], list[int], float, float, float]
    ] = []
    cams_v, station_ids_v, focal_v, near_v, far_v = _plan_visibility_cameras(
        mesh,
        source_origin,
        context,
        camera_mode,
        (width, height),
        fov_degrees,
        occupied_cells=occupied_cells,
        device=device,
        raycast_backend=raycast_backend,
        log=log_message,
    )
    if cams_v:
        groups.append(("visibility", cams_v, station_ids_v, focal_v, near_v, far_v))

    if not groups:
        data = read_gaussian_ply(context["ply_path"])
        active = context.get("active_indices")
        indices = np.arange(data.count, dtype=np.int64) if active is None else np.asarray(active)
        src_pts = data.positions_at(indices).astype(np.float64, copy=False)
        pts_norm = _source_to_normalized(src_pts, context).astype(np.float32)
        core_lower = pts_norm.min(axis=0)
        core_upper = pts_norm.max(axis=0)
        del data, indices, src_pts
        cams_a, focal_a, near_a, far_a = _auto_surface_cameras(
            pts_norm,
            core_lower,
            core_upper,
            context,
            16,
            (width, height),
            fov_degrees,
            occupied_cells=occupied_cells,
        )
        del pts_norm
        if cams_a:
            groups.append(
                ("auto_surface", cams_a, list(range(len(cams_a))), focal_a, near_a, far_a)
            )

    cam_list: list[dict[str, Any]] = []
    for group_name, cameras, station_ids, focal, near, far in groups:
        for (_, w2c), sid in zip(cameras, station_ids, strict=True):
            c2w = np.linalg.inv(w2c)
            pos_norm = c2w[:3, 3]
            pos_centered = _normalized_to_source(pos_norm[None, :], context)[0] - source_origin
            cam_list.append(
                {
                    "group": group_name,
                    "w2c": np.asarray(w2c, dtype=np.float64),
                    "pos_centered": np.asarray(pos_centered, dtype=np.float64),
                    "station_id": int(sid),
                    "station_key": int(sid),
                    "focal": float(focal),
                    "near": float(near),
                    "far": float(far),
                    "width": width,
                    "height": height,
                }
            )
    return cam_list


def _compute_face_visibility(
    mesh: trimesh.Trimesh,
    cameras: list[dict[str, Any]],
    context: dict[str, Any],
    source_origin: np.ndarray,
    device: torch.device,
    *,
    ray_batch_size: int = 2_000_000,
    sample_indices: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (visible_cam_count, visible_station_count) per evaluated mesh face."""
    eval_indices = None if sample_indices is None else np.asarray(sample_indices, dtype=np.int64)
    n_eval = len(mesh.faces) if eval_indices is None else len(eval_indices)
    vis_cam_count = np.zeros(n_eval, dtype=np.int32)
    vis_station_count = np.zeros(n_eval, dtype=np.int32)
    if n_eval == 0 or not cameras:
        return vis_cam_count, vis_station_count

    units_per_meter = 1.0 / float(context.get("meters_per_unit", 1.0))
    voxel_size = float(context["voxel_size"])
    hit_tol = max(1.5 * voxel_size, 0.02 * units_per_meter)
    coord_tf = np.asarray(context["coordinate_transform"], dtype=np.float64)
    norm_center = np.asarray(context["normalization_center"], dtype=np.float64)
    norm_scale = float(context["normalization_scale"])

    # Assign unique integer station IDs to cameras sharing the same 3D station.
    station_map: dict[Any, int] = {}
    cam_station_ids = np.empty(len(cameras), dtype=np.int32)
    for ci, cam in enumerate(cameras):
        key = cam["station_key"]
        if key not in station_map:
            station_map[key] = len(station_map)
        cam_station_ids[ci] = station_map[key]
    n_stations = len(station_map)
    use_u64_station_mask = n_stations <= 64
    station_mask_u64 = np.zeros(n_eval, dtype=np.uint64) if use_u64_station_mask else None

    raycaster = create_warp_mesh_raycaster(
        mesh.vertices,
        mesh.faces,
        device=device,
        max_dist_points=0,
        max_rays=ray_batch_size,
        log=log_message,
    )
    use_open3d = raycaster is None
    o3d_scene = None
    if use_open3d:
        import open3d as o3d

        t_mesh = o3d.t.geometry.TriangleMesh()
        t_mesh.vertex.positions = o3d.core.Tensor(
            np.ascontiguousarray(mesh.vertices, dtype=np.float32)
        )
        t_mesh.triangle.indices = o3d.core.Tensor(np.ascontiguousarray(mesh.faces, dtype=np.int32))
        o3d_scene = o3d.t.geometry.RaycastingScene()
        o3d_scene.add_triangles(t_mesh)

    def _iter_eval_geometry():
        if eval_indices is None:
            yield from _iter_face_geometry(mesh.vertices, mesh.faces, batch_size=500_000)
        else:
            step = 500_000
            for start in range(0, n_eval, step):
                end = min(start + step, n_eval)
                f_batch = mesh.faces[eval_indices[start:end]]
                v0 = np.asarray(mesh.vertices[f_batch[:, 0]], dtype=np.float64)
                v1 = np.asarray(mesh.vertices[f_batch[:, 1]], dtype=np.float64)
                v2 = np.asarray(mesh.vertices[f_batch[:, 2]], dtype=np.float64)
                centroids = (v0 + v1 + v2) / 3.0
                cross = np.cross(v1 - v0, v2 - v0)
                lengths = np.linalg.norm(cross, axis=1, keepdims=True)
                normals = np.divide(
                    cross,
                    lengths,
                    out=np.zeros_like(cross),
                    where=lengths > 1e-12,
                )
                yield start, end, centroids, normals

    def _flush_rays(
        pending_rays: list[np.ndarray],
        pending_dists: list[np.ndarray],
        pending_local: list[np.ndarray],
        pending_sids: list[np.ndarray],
        start: int,
        batch_station_seen: np.ndarray | None,
        fallback_scene: Any,
    ) -> None:
        if not pending_rays:
            return
        rays_all = np.concatenate(pending_rays, axis=0)
        dists_all = np.concatenate(pending_dists, axis=0)
        local_all = np.concatenate(pending_local, axis=0)
        sids_all = np.concatenate(pending_sids, axis=0)
        pending_rays.clear()
        pending_dists.clear()
        pending_local.clear()
        pending_sids.clear()

        for r0 in range(0, len(rays_all), ray_batch_size):
            r1 = min(r0 + ray_batch_size, len(rays_all))
            chunk = rays_all[r0:r1]
            if raycaster is not None:
                _, hits = raycaster.query(rays=chunk)
                assert hits is not None
            else:
                import open3d as o3d

                assert fallback_scene is not None
                hits = fallback_scene.cast_rays(o3d.core.Tensor(chunk))["t_hit"].numpy()
            unocc = hits >= (dists_all[r0:r1] - hit_tol)
            if not np.any(unocc):
                continue
            vis_local = local_all[r0:r1][unocc]
            vis_global = start + vis_local
            np.add.at(vis_cam_count, vis_global, 1)
            vis_sids = sids_all[r0:r1][unocc]
            if station_mask_u64 is not None:
                np.bitwise_or.at(
                    station_mask_u64,
                    vis_global,
                    np.uint64(1) << vis_sids.astype(np.uint64),
                )
            else:
                assert batch_station_seen is not None
                batch_station_seen[vis_local, vis_sids] = True

    try:
        for start, end, c_batch, n_batch in _iter_eval_geometry():
            c_src = c_batch + source_origin
            c_norm = (c_src @ coord_tf.T - norm_center) * norm_scale
            batch_len = end - start
            batch_station_seen = (
                None if use_u64_station_mask else np.zeros((batch_len, n_stations), dtype=bool)
            )
            pending_rays: list[np.ndarray] = []
            pending_dists: list[np.ndarray] = []
            pending_local: list[np.ndarray] = []
            pending_sids: list[np.ndarray] = []
            pending_count = 0

            for ci, cam in enumerate(cameras):
                w2c = cam["w2c"]
                R = w2c[:3, :3]
                t = w2c[:3, 3]
                pts_cam = c_norm @ R.T + t
                z = pts_cam[:, 2]
                in_z = (z >= cam["near"]) & (z <= cam["far"])
                if not np.any(in_z):
                    continue
                idx_z = np.flatnonzero(in_z)
                zc = z[idx_z]
                u = cam["focal"] * pts_cam[idx_z, 0] / zc + cam["width"] * 0.5
                v = cam["focal"] * pts_cam[idx_z, 1] / zc + cam["height"] * 0.5
                in_img = (u >= 0.0) & (u < cam["width"]) & (v >= 0.0) & (v < cam["height"])
                if not np.any(in_img):
                    continue
                local_idx = idx_z[in_img]
                vec = cam["pos_centered"][None, :] - c_batch[local_idx]
                dot = np.sum(n_batch[local_idx] * vec, axis=1)
                front = dot > 0.0
                if not np.any(front):
                    continue
                local_idx = local_idx[front]
                vec = vec[front]
                dists = np.linalg.norm(vec, axis=1)
                valid_d = dists > 1e-6
                if not np.any(valid_d):
                    continue
                local_idx = local_idx[valid_d]
                dists = dists[valid_d]
                dirs = -vec[valid_d] / dists[:, None]
                origins = np.broadcast_to(cam["pos_centered"], dirs.shape)
                rays = np.hstack((origins, dirs)).astype(np.float32)

                pending_rays.append(rays)
                pending_dists.append(dists.astype(np.float32))
                pending_local.append(local_idx.astype(np.int64))
                pending_sids.append(
                    np.full(len(local_idx), int(cam_station_ids[ci]), dtype=np.int32)
                )
                pending_count += len(local_idx)
                if pending_count >= ray_batch_size:
                    _flush_rays(
                        pending_rays,
                        pending_dists,
                        pending_local,
                        pending_sids,
                        start,
                        batch_station_seen,
                        o3d_scene,
                    )
                    pending_count = 0

            _flush_rays(
                pending_rays,
                pending_dists,
                pending_local,
                pending_sids,
                start,
                batch_station_seen,
                o3d_scene,
            )

            if station_mask_u64 is None:
                assert batch_station_seen is not None
                vis_station_count[start:end] = batch_station_seen.sum(axis=1).astype(np.int32)
    finally:
        if raycaster is not None:
            raycaster.close()
        del o3d_scene

    if station_mask_u64 is not None:
        # Count set bits in uint64 array.
        counts = np.zeros(n_eval, dtype=np.int32)
        for bit in range(n_stations):
            counts += ((station_mask_u64 >> np.uint64(bit)) & np.uint64(1)).astype(np.int32)
        vis_station_count = counts

    return vis_cam_count, vis_station_count


def _summarize_mask(mask: np.ndarray, areas: np.ndarray, total_area: float) -> dict[str, Any]:
    count = int(np.count_nonzero(mask))
    area = float(areas[mask].sum()) if count else 0.0
    n_total = len(mask)
    return {
        "faces": count,
        "face_pct": 100.0 * count / n_total if n_total else 0.0,
        "area": area,
        "area_pct": 100.0 * area / total_area if total_area > 0 else 0.0,
    }


def _export_diagnostic_mesh(
    mesh: trimesh.Trimesh,
    diag_ids: np.ndarray,
    out_path: Path,
    config: dict[str, Any],
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ext = out_path.suffix.lower()
    colors_f32 = DIAG_COLORS[diag_ids]
    if ext in {".usd", ".usda", ".usdc"}:
        from pxr import Usd, UsdGeom, Vt

        if out_path.exists():
            out_path.unlink()
        stage = Usd.Stage.CreateNew(str(out_path))
        UsdGeom.SetStageUpAxis(stage, config["scene"]["up_axis"])
        UsdGeom.SetStageMetersPerUnit(stage, float(config["scene"]["meters_per_unit"]))
        root = UsdGeom.Xform.Define(stage, "/DiagAsset")
        stage.SetDefaultPrim(root.GetPrim())
        usd_mesh = UsdGeom.Mesh.Define(stage, "/DiagAsset/Mesh")
        pts = np.ascontiguousarray(mesh.vertices, dtype=np.float32)
        usd_mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(pts))
        usd_mesh.CreateFaceVertexCountsAttr(Vt.IntArray(len(mesh.faces), 3))
        usd_mesh.CreateFaceVertexIndicesAttr(
            Vt.IntArray.FromNumpy(np.ascontiguousarray(mesh.faces.reshape(-1), dtype=np.int32))
        )
        usd_mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
        usd_mesh.CreateDoubleSidedAttr(True)
        bounds = np.stack((pts.min(axis=0), pts.max(axis=0)))
        usd_mesh.CreateExtentAttr(Vt.Vec3fArray.FromNumpy(bounds))
        pvar = usd_mesh.CreateDisplayColorPrimvar(UsdGeom.Tokens.uniform)
        pvar.Set(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(colors_f32, dtype=np.float32)))
        stage.GetRootLayer().Save()
    else:
        rgba = np.rint(
            np.hstack((np.clip(colors_f32, 0.0, 1.0), np.ones((len(colors_f32), 1)))) * 255.0
        ).astype(np.uint8)
        m_copy = mesh.copy()
        m_copy.visual.face_colors = rgba  # ty: ignore[invalid-assignment]
        m_copy.export(out_path)


def _print_table(title: str, rows: list[tuple[str, dict[str, Any]]]) -> None:
    print(f"\n=== {title} ===")
    print(f"{'category':<28} {'faces':>12} {'face %':>8} {'area':>12} {'area %':>8}")
    print("-" * 72)
    for name, s in rows:
        print(
            f"{name:<28} {s['faces']:>12,} {s['face_pct']:>7.2f}% "
            f"{s['area']:>12.2f} {s['area_pct']:>7.2f}%"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ply", required=True, type=Path, help="Input Gaussian PLY")
    parser.add_argument("--config", required=True, type=Path, help="Pipeline YAML config")
    parser.add_argument("--work-dir", required=True, type=Path, help="Reconstruction work-dir")
    parser.add_argument("--mesh", type=Path, help="Explicit pre-semantic mesh path (.npz or mesh)")
    parser.add_argument("--report", type=Path, help="Baseline reconstruction JSON report")
    parser.add_argument("--device", default="cuda:0", help="CUDA device")
    parser.add_argument(
        "--sample-faces",
        type=int,
        default=0,
        help="Deterministically sample this many faces for attribution (0 = all faces)",
    )
    parser.add_argument("--out-json", type=Path, help="Output JSON summary path")
    parser.add_argument("--out-mesh", type=Path, help="Output color-coded diagnostic mesh path")
    args = parser.parse_args()
    if args.sample_faces < 0:
        raise ValueError("--sample-faces must be >= 0")

    config = load_config(args.config)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    semantic_settings = config["pipelines"]["mesh_postprocess"]["plane_flattening"]["semantic"]
    min_conf = float(semantic_settings.get("min_confidence", 0.5))
    min_views = int(semantic_settings.get("min_views", 2))

    mesh_path = args.mesh if args.mesh is not None else _find_pre_semantic_mesh_path(args.work_dir)
    if mesh_path.suffix.lower() == ".npz":
        mesh = _load_mesh_from_npz(mesh_path)
    else:
        from gs_tiled_depth.meshio import load_mesh

        mesh = load_mesh(mesh_path)

    log_message(
        f"[diag] loaded pre-semantic mesh {mesh_path} "
        f"(vertices={len(mesh.vertices):,}, faces={len(mesh.faces):,})"
    )

    context, source_origin = _build_semantic_context(
        args.ply, config, args.work_dir, device, args.report
    )
    cache_key = _sidecar_cache_key(context, semantic_settings, mesh)
    sidecar_name = f"semantic_sidecar_{cache_key[:12]}.npz"
    cache_path = args.work_dir / sidecar_name
    if not cache_path.exists():
        matches = sorted(args.work_dir.rglob(sidecar_name))
        if matches:
            cache_path = matches[-1]
        elif (mesh_path.parent / sidecar_name).exists():
            cache_path = mesh_path.parent / sidecar_name
    context["work_dir"] = cache_path.parent
    sidecar = _load_sidecar(cache_path, cache_key)
    if sidecar is None or len(sidecar.get("labels", [])) != len(mesh.faces):
        log_message(f"[diag] cache miss at {cache_path}; running semantic inference")
        sidecar = run_semantic_inference(mesh, semantic_settings, context, log=log_message)
    else:
        log_message(f"[diag] loaded cached sidecar {cache_path}")

    voxel_field = sidecar.get("voxel_field")
    if voxel_field is None:
        raise RuntimeError("Diagnostic requires voxel_field in semantic sidecar")

    log_message("[diag] re-transferring voxel field with include_probs=True")
    transferred = _transfer_multiview(
        mesh,
        voxel_field,
        float(voxel_field["voxel_size"]),
        radius_voxels=1.5,
        normal_dot_min=0.3,
        normal_weight_power=0.0,
        include_probs=True,
        device=device,
        transfer_backend=str(semantic_settings.get("transfer_backend", "auto")),
        log=log_message,
    )
    labels = transferred["labels"]
    confs = transferred["confidences"]
    views = transferred["views"]
    probs = transferred["probs"]

    log_message("[diag] planning cameras and computing geometric visibility")
    cameras = _plan_cameras(mesh, source_origin, context, semantic_settings, device)
    unique_stations = len({c["station_key"] for c in cameras})
    group_counts: dict[str, int] = {}
    for c in cameras:
        group_counts[c["group"]] = group_counts.get(c["group"], 0) + 1
    log_message(
        f"[diag] planned {len(cameras)} cameras across {unique_stations} stations {group_counts}"
    )

    n_faces = len(mesh.faces)
    sample_indices: np.ndarray | None = None
    if 0 < args.sample_faces < n_faces:
        if args.out_mesh is not None:
            raise ValueError("--out-mesh cannot be combined with --sample-faces")
        rng = np.random.default_rng(42)
        sample_indices = np.sort(rng.choice(n_faces, size=args.sample_faces, replace=False))
        log_message(
            f"[diag] sampling {len(sample_indices):,}/{n_faces:,} faces deterministically (seed=42)"
        )

    vis_cam_count, vis_station_count = _compute_face_visibility(
        mesh,
        cameras,
        context,
        source_origin,
        device,
        sample_indices=sample_indices,
    )

    # Compute face areas and normals.
    up_idx = 1 if config["scene"]["up_axis"] == "Y" else 2
    full_total_area = 0.0
    if sample_indices is None:
        areas = np.zeros(n_faces, dtype=np.float64)
        normal_up = np.zeros(n_faces, dtype=np.float32)
        for start, end, _, normals in _iter_face_geometry(mesh.vertices, mesh.faces):
            f_batch = mesh.faces[start:end]
            v0 = mesh.vertices[f_batch[:, 0]]
            v1 = mesh.vertices[f_batch[:, 1]]
            v2 = mesh.vertices[f_batch[:, 2]]
            areas[start:end] = 0.5 * np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=1)
            normal_up[start:end] = normals[:, up_idx].astype(np.float32)
        full_total_area = float(areas.sum())
        eval_labels = labels
        eval_confs = confs
        eval_views = views
        eval_probs = probs
    else:
        for start, end, _, _ in _iter_face_geometry(mesh.vertices, mesh.faces):
            f_batch = mesh.faces[start:end]
            v0 = mesh.vertices[f_batch[:, 0]]
            v1 = mesh.vertices[f_batch[:, 1]]
            v2 = mesh.vertices[f_batch[:, 2]]
            full_total_area += float(
                (0.5 * np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=1)).sum()
            )
        f_sub = mesh.faces[sample_indices]
        v0 = np.asarray(mesh.vertices[f_sub[:, 0]], dtype=np.float64)
        v1 = np.asarray(mesh.vertices[f_sub[:, 1]], dtype=np.float64)
        v2 = np.asarray(mesh.vertices[f_sub[:, 2]], dtype=np.float64)
        cross = np.cross(v1 - v0, v2 - v0)
        lengths = np.linalg.norm(cross, axis=1)
        areas = 0.5 * lengths
        normal_up = np.divide(
            cross[:, up_idx],
            lengths,
            out=np.zeros(len(sample_indices), dtype=np.float64),
            where=lengths > 1e-12,
        ).astype(np.float32)
        eval_labels = labels[sample_indices]
        eval_confs = confs[sample_indices]
        eval_views = views[sample_indices]
        eval_probs = probs[sample_indices]

    n_eval = len(eval_labels)
    total_area = float(areas.sum())

    raw_non_unknown = eval_labels > UNKNOWN_ID
    trusted = raw_non_unknown & (eval_confs >= min_conf) & (eval_views >= min_views)
    untrusted = ~trusted

    diag_ids = np.full(n_eval, DIAG_ID["low_conf_conflict"], dtype=np.int32)
    diag_ids[trusted & (eval_labels == FLOOR_ID)] = DIAG_ID["trusted_floor_ground"]
    diag_ids[trusted & (eval_labels == WALL_ID)] = DIAG_ID["trusted_wall_ceiling"]
    diag_ids[trusted & (eval_labels == STAIRS_ID)] = DIAG_ID["trusted_stairs"]
    diag_ids[trusted & (eval_labels == OBSTACLE_ID)] = DIAG_ID["trusted_obstacle"]

    unobs = untrusted & (vis_cam_count == 0)
    vis_no_xfer = untrusted & (~unobs) & (eval_views == 0)
    insuff_views = untrusted & (~unobs) & (~vis_no_xfer) & (eval_views < min_views)
    unk_dom = (
        untrusted & (~unobs) & (~vis_no_xfer) & (~insuff_views) & (eval_probs[:, UNKNOWN_ID] >= 0.5)
    )
    low_conf = untrusted & (~unobs) & (~vis_no_xfer) & (~insuff_views) & (~unk_dom)

    diag_ids[unobs] = DIAG_ID["unobserved"]
    diag_ids[vis_no_xfer] = DIAG_ID["visible_no_transfer"]
    diag_ids[insuff_views] = DIAG_ID["insufficient_views"]
    diag_ids[unk_dom] = DIAG_ID["mapped_unknown_dominant"]
    diag_ids[low_conf] = DIAG_ID["low_conf_conflict"]

    exclusive_summary = {
        name: _summarize_mask(diag_ids == idx, areas, total_area)
        for idx, (name, _) in enumerate(DIAG_CATEGORIES)
    }

    overlap_summary = {
        "raw_non_unknown": _summarize_mask(raw_non_unknown, areas, total_area),
        "trusted_any": _summarize_mask(trusted, areas, total_area),
        "untrusted_any": _summarize_mask(untrusted, areas, total_area),
        "vis_cam_0": _summarize_mask(vis_cam_count == 0, areas, total_area),
        "vis_cam_1": _summarize_mask(vis_cam_count == 1, areas, total_area),
        "vis_cam_2_plus": _summarize_mask(vis_cam_count >= 2, areas, total_area),
        "vis_station_0": _summarize_mask(vis_station_count == 0, areas, total_area),
        "vis_station_1": _summarize_mask(vis_station_count == 1, areas, total_area),
        "vis_station_2_plus": _summarize_mask(vis_station_count >= 2, areas, total_area),
        "xfer_views_0": _summarize_mask(eval_views == 0, areas, total_area),
        "xfer_views_1": _summarize_mask(eval_views == 1, areas, total_area),
        "xfer_views_2": _summarize_mask(eval_views == 2, areas, total_area),
        "xfer_views_3_plus": _summarize_mask(eval_views >= 3, areas, total_area),
        "untrusted_prob_unk_ge_05": _summarize_mask(
            untrusted & (eval_probs[:, UNKNOWN_ID] >= 0.5), areas, total_area
        ),
        "untrusted_argmax_unk": _summarize_mask(
            untrusted & (np.argmax(eval_probs, axis=1) == UNKNOWN_ID), areas, total_area
        ),
        "untrusted_conf_lt_min": _summarize_mask(
            untrusted & (eval_confs < min_conf), areas, total_area
        ),
        "untrusted_views_lt_min": _summarize_mask(
            untrusted & (eval_views < min_views), areas, total_area
        ),
    }

    # Consumer-specific breakdowns.
    upward = normal_up >= 0.85
    upward_area = float(areas[upward].sum())
    floor_cand_summary = {
        "all_upward": _summarize_mask(upward, areas, total_area),
        "upward_trusted_floor": _summarize_mask(
            upward & trusted & (eval_labels == FLOOR_ID), areas, upward_area
        ),
        "upward_trusted_non_floor": _summarize_mask(
            upward & trusted & (eval_labels != FLOOR_ID), areas, upward_area
        ),
        "upward_untrusted": _summarize_mask(upward & untrusted, areas, upward_area),
        "upward_unobs": _summarize_mask(upward & unobs, areas, upward_area),
        "upward_vis_no_xfer": _summarize_mask(upward & vis_no_xfer, areas, upward_area),
        "upward_insuff_views": _summarize_mask(upward & insuff_views, areas, upward_area),
        "upward_unk_dom": _summarize_mask(upward & unk_dom, areas, upward_area),
        "upward_low_conf": _summarize_mask(upward & low_conf, areas, upward_area),
    }

    stair_seed = (eval_labels == STAIRS_ID) & (eval_confs >= 0.35)
    stair_trusted = (eval_labels == STAIRS_ID) & trusted
    stair_raw = eval_labels == STAIRS_ID
    stair_summary = {
        "raw_stairs": _summarize_mask(stair_raw, areas, total_area),
        "stair_seeds_conf035_noview": _summarize_mask(stair_seed, areas, total_area),
        "trusted_stairs": _summarize_mask(stair_trusted, areas, total_area),
        "seed_but_1_view": _summarize_mask(stair_seed & (eval_views == 1), areas, total_area),
        "seed_but_0_view": _summarize_mask(stair_seed & (eval_views == 0), areas, total_area),
    }

    raw_class_summary = {
        name: _summarize_mask(eval_labels == cid, areas, total_area)
        for cid, name in enumerate(CLASS_NAMES)
    }

    print(f"\nScene: {args.ply.parent.name}/{args.ply.name}")
    if sample_indices is None:
        print(f"Mesh: {n_faces:,} faces, total area = {full_total_area:.2f}")
    else:
        print(
            f"Mesh: {n_faces:,} faces (full total area = {full_total_area:.2f}); "
            f"sampled {n_eval:,} faces (sampled area = {total_area:.2f})"
        )
    print(
        f"Cameras: {len(cameras)} ({group_counts}), unique stations: {unique_stations}, "
        f"inference_seconds={sidecar.get('inference_seconds', 0.0):.2f}, "
        f"voxels={len(voxel_field['centers']):,}"
    )
    print(f"Trust thresholds: min_conf={min_conf}, min_views={min_views}")
    _print_table("Mutually Exclusive Attribution", list(exclusive_summary.items()))
    _print_table("Raw vs Trusted & Distributions", list(overlap_summary.items()))
    _print_table("Raw Predicted Classes", list(raw_class_summary.items()))
    _print_table("Upward Floor Candidates (area % of upward)", list(floor_cand_summary.items()))
    _print_table("Stair Consumer Coverage", list(stair_summary.items()))

    if args.out_mesh is not None:
        log_message(f"[diag] writing diagnostic mesh to {args.out_mesh}")
        _export_diagnostic_mesh(mesh, diag_ids, args.out_mesh, config)

    result = {
        "ply": str(args.ply),
        "config": str(args.config),
        "mesh_path": str(mesh_path),
        "cache_path": str(cache_path),
        "model": sidecar.get("model"),
        "camera_count": len(cameras),
        "camera_groups": group_counts,
        "unique_stations": unique_stations,
        "inference_seconds": float(sidecar.get("inference_seconds", 0.0)),
        "voxel_count": int(len(voxel_field["centers"])),
        "faces": n_faces,
        "sampled_faces": 0 if sample_indices is None else n_eval,
        "total_area": full_total_area,
        "evaluated_area": total_area,
        "min_confidence": min_conf,
        "min_views": min_views,
        "exclusive": exclusive_summary,
        "distributions": overlap_summary,
        "raw_classes": raw_class_summary,
        "floor_candidates": floor_cand_summary,
        "stairs": stair_summary,
    }
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(result, indent=2), encoding="utf-8")
        log_message(f"[diag] wrote JSON summary to {args.out_json}")


if __name__ == "__main__":
    main()
