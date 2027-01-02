"""Opt-in post-TSDF semantic segmentation, multiview aggregation, and sidecar caching."""

from __future__ import annotations

import gc
from pathlib import Path
from typing import Any

import numpy as np
import torch
import trimesh
from scipy.spatial import cKDTree

from ..console import Progress
from ..console import log as log_message
from ..gaussian_geometry import _activated_opacity, _transformed_quaternions
from ..plyio import read_gaussian_ply
from ..virtual_depth import _gsplat_first_use, _valid_depth
from .cameras import (
    _FACE_BATCH_SIZE,
    _FREESPACE_RAYCAST_CHUNK_FACES,
    _SEMANTIC_FOV_DEGREES,
    _auto_surface_cameras,
    _chunked_raycast_queries,
    _estimate_camera_normals,
    _indoor_freespace_cameras,
    _iter_face_geometry,
    _normalized_to_source,
    _occupied_surface_cells,
    _plan_visibility_cameras,
    _select_fps_indices,
    _source_to_normalized,
)
from .labels import (
    _FLOOR_EXACT_OR_TOKENS,
    _FLOOR_EXCLUDE,
    _STAIRS_TOKENS,
    _UNKNOWN_TOKENS,
    _WALL_TOKENS,
    CLASS_NAMES,
    FLOOR_ID,
    OBSTACLE_ID,
    STAIRS_ID,
    UNKNOWN_ID,
    WALL_ID,
    build_coarse_mapping,
    map_label_to_coarse,
)
from .model import (
    _import_semantic_dependencies,
    _infer_view,
    _load_eomt,
)
from .sidecar import (
    _load_sidecar,
    _save_sidecar,
    _sidecar_cache_key,
)
from .voxels import (
    _aggregate_multiview_voxel_field,
    _depth_edge_weight,
    _transfer_multiview,
    _VoxelFieldAccumulator,
)


def run_semantic_inference(
    mesh: trimesh.Trimesh,
    semantic_settings: dict[str, Any],
    context: dict[str, Any],
    *,
    log=log_message,
) -> dict[str, Any]:
    """Run opt-in post-TSDF semantic segmentation and return a face-aligned sidecar."""
    if "precomputed_sidecar" in context and context["precomputed_sidecar"] is not None:
        return context["precomputed_sidecar"]

    # Check optional dependencies before heavy loading/rendering on cache miss.
    source_origin = np.asarray(context.get("source_origin", np.zeros(3)), dtype=np.float64)
    work_dir = context.get("work_dir")
    cache_key = _sidecar_cache_key(context, semantic_settings, mesh)
    cache_path = (
        Path(work_dir) / f"semantic_sidecar_{cache_key[:12]}.npz" if work_dir is not None else None
    )
    if cache_path is not None:
        cached = _load_sidecar(cache_path, cache_key)
        if cached is not None and len(cached["labels"]) == len(mesh.faces):
            log(f"[semantic] reused sidecar cache ({len(cached['labels']):,} faces)")
            return cached

    _import_semantic_dependencies()
    from gsplat import rasterization

    device = context.get("device")
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    elif isinstance(device, str):
        device = torch.device(device)

    model_id = semantic_settings["model"]
    camera_mode = semantic_settings["camera_mode"]
    width, height = 512, 512
    fov_degrees = float(_SEMANTIC_FOV_DEGREES)
    alpha_threshold = float(context.get("min_alpha", 0.5))
    voxel_size = float(context["voxel_size"])
    norm_voxel = voxel_size * float(context["normalization_scale"])

    # Compute mesh-based regions and visibility-driven cameras before loading PLY/EoMT
    # so the BVH is released prior to Gaussian and model allocations.
    log(f"[semantic] planning cameras mode={camera_mode} faces={len(mesh.faces):,}")
    camera_progress = Progress("[semantic]", emit=log)
    occupied_cells = _occupied_surface_cells(mesh, source_origin, context, progress=camera_progress)
    n_cells = max(1, len(occupied_cells))
    cameras_groups: list[
        tuple[list[tuple[np.ndarray, np.ndarray]], list[int], float, float, float]
    ] = []
    cams_v, station_ids_v, focal_v, near_v, far_v = _plan_visibility_cameras(
        mesh,
        source_origin,
        context,
        camera_mode,
        (width, height),
        fov_degrees,
        occupied_cells=occupied_cells,
        progress=camera_progress,
        device=device,
        raycast_backend=str(semantic_settings.get("raycast_backend", "auto")),
        memory_budget_bytes=context.get("semantic_raycast_memory_budget_bytes"),
        log=log,
    )
    if cams_v:
        cameras_groups.append((cams_v, station_ids_v, focal_v, near_v, far_v))
    from ..mesh_simplification import _trim_free_heap_pages

    _trim_free_heap_pages()

    log(f"[semantic] loading model={model_id} on {device} (first use may download model files)")
    with Progress("[semantic]", emit=log).waiting("loading model files"):
        processor, model, image_cls, dtype, commit, id2label = _load_eomt(model_id, device)
    coarse_lut, _ = build_coarse_mapping(id2label)

    log("[semantic] loading source Gaussians for color rendering")
    data = read_gaussian_ply(context["ply_path"])
    missing_dc = [f"f_dc_{c}" for c in range(3) if f"f_dc_{c}" not in data.columns]
    if missing_dc:
        raise ValueError(
            f"Semantic postprocessing requires Gaussian SH color properties "
            f"({', '.join(missing_dc)}) in the input PLY"
        )
    active = context.get("active_indices")
    indices = np.arange(data.count, dtype=np.int64) if active is None else np.asarray(active)
    src_pts = data.positions_at(indices).astype(np.float64, copy=False)
    ply_transform = context.get("ply_coordinate_transform", context["coordinate_transform"])
    ply_up_axis = context.get("ply_up_axis", context["up_axis"])
    pts_norm = (
        (src_pts @ ply_transform.T - context["normalization_center"])
        * context["normalization_scale"]
    ).astype(np.float32)
    scales_log = np.column_stack(
        [data.columns[f"scale_{axis}"][indices] for axis in range(3)]
    ).astype(np.float64)
    scales = (np.exp(scales_log) * float(context["normalization_scale"])).astype(np.float32)
    quats = _transformed_quaternions(data, indices, ply_up_axis)
    opacity = _activated_opacity(data.columns, indices).astype(np.float32)
    sh_dc = np.column_stack([data.columns[f"f_dc_{c}"][indices] for c in range(3)]).astype(
        np.float32
    )[:, None, :]

    means_gpu = torch.as_tensor(pts_norm, device=device)
    quats_gpu = torch.as_tensor(quats, device=device)
    scales_gpu = torch.as_tensor(scales, device=device)
    opacities_gpu = torch.as_tensor(opacity, device=device)
    colors_gpu = torch.as_tensor(sh_dc, device=device)

    if not cameras_groups:
        core_lower = pts_norm.min(axis=0)
        core_upper = pts_norm.max(axis=0)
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
        cameras_groups.append((cams_a, list(range(len(cams_a))), focal_a, near_a, far_a))
    del data, indices, src_pts, scales_log, scales, quats, opacity, sh_dc, pts_norm

    accumulator = _VoxelFieldAccumulator(context, pixel_offset=0.5, stride=1, voxel_multiplier=2.0)
    infer_seconds = 0.0
    total_cams = sum(len(group[0]) for group in cameras_groups)
    total_stations = len({sid for group in cameras_groups for sid in group[1]})
    log(
        f"[semantic] rendering and inferring {total_cams} views "
        f"(stations={total_stations}, regions={n_cells}, resolution={width}x{height}, "
        f"fov={fov_degrees:.0f})"
    )
    view_progress = Progress("[semantic]", emit=log)
    rendered_views = 0

    for cameras, station_ids, focal, near, far in cameras_groups:
        intrinsic_matrix = np.asarray(
            ((focal, 0.0, width / 2.0), (0.0, focal, height / 2.0), (0.0, 0.0, 1.0)),
            dtype=np.float64,
        )
        intrinsics_gpu = torch.as_tensor(
            intrinsic_matrix, dtype=torch.float32, device=device
        ).unsqueeze(0)

        for (_, w2c), station_id in zip(cameras, station_ids, strict=True):
            camera_tensor = torch.as_tensor(w2c, dtype=torch.float32, device=device).unsqueeze(0)
            with _gsplat_first_use(device, log), torch.inference_mode():
                rendered, alpha, _ = rasterization(
                    means=means_gpu,
                    quats=quats_gpu,
                    scales=scales_gpu,
                    opacities=opacities_gpu,
                    colors=colors_gpu,
                    viewmats=camera_tensor,
                    Ks=intrinsics_gpu,
                    width=width,
                    height=height,
                    near_plane=near,
                    far_plane=far,
                    sh_degree=0,
                    render_mode="RGB+ED",
                    packed=True,
                )
            if device.type == "cuda":
                torch.cuda.synchronize(device)

            rgb_f = rendered[0, ..., :3].clamp(0.0, 1.0)
            depth_t = rendered[0, ..., 3]
            alpha_t = alpha[0, ..., 0]
            valid_t = _valid_depth(depth_t, alpha_t, near, far, alpha_threshold)
            rgb_u8 = (rgb_f.cpu().numpy() * 255.0).round().astype(np.uint8)
            depth_np = torch.where(valid_t, depth_t, 0.0).cpu().numpy().astype(np.float32)
            alpha_np = alpha_t.cpu().numpy().astype(np.float32)
            valid_np = valid_t.cpu().numpy()
            edge_ok = _depth_edge_weight(depth_np, valid_np, norm_voxel, 0.03, 2.0) > 0.5
            cam_normals = _estimate_camera_normals(depth_np, intrinsic_matrix, valid_np)

            coarse_probs, conf, dt_inf = _infer_view(
                processor,
                model,
                image_cls,
                dtype,
                device,
                rgb_u8,
                coarse_lut,
                alpha_np < alpha_threshold,
            )
            infer_seconds += dt_inf
            accumulator.add_view(
                intrinsic=intrinsic_matrix,
                w2c=w2c,
                depth=depth_np,
                alpha=alpha_np,
                valid=valid_np,
                edge_ok=edge_ok,
                cam_normals=cam_normals,
                coarse_probs=coarse_probs,
                conf=conf,
                station_id=station_id,
            )
            rendered_views += 1
            view_progress.update(rendered_views, total_cams, detail="views inferred")

    del means_gpu, quats_gpu, scales_gpu, opacities_gpu, colors_gpu, model, processor
    if device.type == "cuda":
        torch.cuda.empty_cache()

    log(f"[semantic] transferring labels to {len(mesh.faces):,} mesh faces")
    transfer_progress = Progress("[semantic]", emit=log)
    semantic_voxel_size = voxel_size * 2.0
    field = accumulator.finalize(source_origin=source_origin)
    del accumulator
    gc.collect()
    from ..mesh_simplification import _trim_free_heap_pages

    _trim_free_heap_pages()
    transferred = _transfer_multiview(
        mesh,
        field,
        semantic_voxel_size,
        radius_voxels=1.5,
        normal_dot_min=0.3,
        normal_weight_power=0.0,
        progress=transfer_progress,
        device=device,
        transfer_backend=str(semantic_settings.get("transfer_backend", "auto")),
        memory_budget_bytes=context.get("semantic_transfer_memory_budget_bytes"),
        log=log,
    )
    voxel_field = {
        "centers": field["centers"],
        "scores": field["scores"],
        "normals": field["normals"],
        "view_counts": field["view_counts"],
        "view_masks": field["view_masks"],
        "voxel_size": semantic_voxel_size,
    }
    del field
    sidecar: dict[str, Any] = {
        **transferred,
        "voxel_field": voxel_field,
        "model": model_id,
        "commit": commit,
        "camera_count": total_cams,
        "station_count": total_stations,
        "inference_seconds": infer_seconds,
        "cache_reused": False,
    }
    if cache_path is not None:
        _save_sidecar(cache_path, cache_key, sidecar)
    min_conf = float(semantic_settings.get("min_confidence", 0.5))
    min_views = int(semantic_settings.get("min_views", 2))
    raw_labeled = int(np.count_nonzero(sidecar["labels"] > UNKNOWN_ID))
    trusted_labeled = int(
        np.count_nonzero(
            (sidecar["labels"] > UNKNOWN_ID)
            & (sidecar["confidences"] >= min_conf)
            & (sidecar["views"] >= min_views)
        )
    )
    log(
        f"[semantic] completed views={total_cams} stations={total_stations} "
        f"inference_seconds={infer_seconds:.2f} "
        f"voxels={len(voxel_field['centers']):,} "
        f"labeled_faces={raw_labeled:,}/{len(mesh.faces):,} "
        f"trusted_faces={trusted_labeled:,}/{len(mesh.faces):,} "
        f"(min_conf={min_conf}, min_views={min_views})"
    )
    return sidecar


def reproject_semantic_labels(
    sidecar: dict[str, Any],
    target_mesh: trimesh.Trimesh,
    voxel_size: float,
    *,
    batch_size: int = _FACE_BATCH_SIZE,
    device: str | torch.device | None = None,
    transfer_backend: str = "auto",
    memory_budget_bytes: int | None = None,
    log=log_message,
) -> dict[str, Any]:
    """Reproject semantic predictions onto a modified target mesh in bounded-memory batches."""
    voxel_field = sidecar.get("voxel_field")
    if voxel_field is not None:
        return _transfer_multiview(
            target_mesh,
            voxel_field,
            float(voxel_field.get("voxel_size", voxel_size * 2.0)),
            radius_voxels=1.5,
            normal_dot_min=0.3,
            normal_weight_power=0.0,
            batch_size=batch_size,
            device=device,
            transfer_backend=transfer_backend,
            memory_budget_bytes=memory_budget_bytes,
            log=log,
        )

    src_centroids = np.asarray(sidecar["face_centroids"], dtype=np.float32)
    src_probs = np.asarray(sidecar["probs"], dtype=np.float32)
    src_views = np.asarray(sidecar["views"], dtype=np.int32)
    n_dst = len(target_mesh.faces)
    labels = np.zeros(n_dst, dtype=np.int32)
    confs = np.zeros(n_dst, dtype=np.float32)
    views = np.zeros(n_dst, dtype=np.int32)
    if not len(src_centroids) or not n_dst:
        return {
            "labels": labels,
            "confidences": confs,
            "views": views,
        }

    tree = cKDTree(src_centroids)
    radius = 3.0 * voxel_size
    n_src = len(src_centroids)
    inv_voxel = 1.0 / max(voxel_size, 1e-6)
    for start, end, c_batch, _ in _iter_face_geometry(
        target_mesh.vertices, target_mesh.faces, batch_size=batch_size
    ):
        dists, idxs = tree.query(
            c_batch.astype(np.float32, copy=False), k=16, distance_upper_bound=radius
        )
        hit = idxs < n_src
        safe_idx = np.where(hit, idxs, 0)
        w = np.exp(-0.5 * (np.where(hit, dists, 0.0) * inv_voxel) ** 2).astype(np.float32)
        w *= hit.astype(np.float32)
        dst_probs = np.einsum("fk,fkc->fc", w, src_probs[safe_idx])
        w_sum = dst_probs.sum(axis=1)
        valid_dst = w_sum > 1e-6
        norm_probs = np.zeros_like(dst_probs)
        norm_probs[valid_dst] = dst_probs[valid_dst] / w_sum[valid_dst, None]
        valid_cls = norm_probs[:, 1:]
        v_sum = valid_cls.sum(axis=1)
        best_cls = np.argmax(valid_cls, axis=1) + 1
        confs[start:end] = np.where(v_sum > 1e-6, valid_cls.max(axis=1), 0.0).astype(np.float32)
        views[start:end] = np.max(np.where(hit, src_views[safe_idx], 0), axis=1).astype(np.int32)
        labels[start:end] = np.where(valid_dst & (v_sum > 1e-6), best_cls, UNKNOWN_ID).astype(
            np.int32
        )
    return {
        "labels": labels,
        "confidences": confs,
        "views": views,
    }


def semantic_breakdown(
    mask: np.ndarray,
    areas: np.ndarray,
    labels: np.ndarray,
    confidences: np.ndarray,
    views: np.ndarray,
    min_conf: float,
    min_views: int,
    *,
    veto_stairs: bool = False,
) -> dict[str, Any]:
    """Compute trusted semantic area fractions over a boolean mask or 1D face index array."""
    m_areas = areas[mask]
    total = float(m_areas.sum())
    if total <= 0:
        return {
            "total_area": 0.0,
            "known_area": 0.0,
            "known_frac": 0.0,
            "non_floor_frac_of_known": 0.0,
            "floor_frac_of_known": 0.0,
            "stairs_frac": 0.0,
        }
    trusted = (
        (labels[mask] != UNKNOWN_ID) & (confidences[mask] >= min_conf) & (views[mask] >= min_views)
    )
    eff_labels = np.where(trusted, labels[mask], UNKNOWN_ID)
    class_areas = {
        name: float(m_areas[eff_labels == cid].sum()) for cid, name in enumerate(CLASS_NAMES)
    }
    known_area = total - class_areas["unknown"]
    non_floor_known = (
        class_areas["obstacle"]
        + class_areas["wall_ceiling"]
        + (class_areas["stairs"] if veto_stairs else 0.0)
    )
    floor_known = class_areas["floor_ground"]
    return {
        "total_area": total,
        "known_area": known_area,
        "known_frac": known_area / total,
        "non_floor_frac_of_known": non_floor_known / known_area if known_area > 0 else 0.0,
        "floor_frac_of_known": floor_known / known_area if known_area > 0 else 0.0,
        "stairs_frac": class_areas["stairs"] / total,
    }


__all__ = [
    "CLASS_NAMES",
    "FLOOR_ID",
    "OBSTACLE_ID",
    "STAIRS_ID",
    "UNKNOWN_ID",
    "WALL_ID",
    "_FACE_BATCH_SIZE",
    "_FLOOR_EXACT_OR_TOKENS",
    "_FLOOR_EXCLUDE",
    "_FREESPACE_RAYCAST_CHUNK_FACES",
    "_SEMANTIC_FOV_DEGREES",
    "_STAIRS_TOKENS",
    "_UNKNOWN_TOKENS",
    "_VoxelFieldAccumulator",
    "_WALL_TOKENS",
    "_aggregate_multiview_voxel_field",
    "_auto_surface_cameras",
    "_chunked_raycast_queries",
    "_depth_edge_weight",
    "_estimate_camera_normals",
    "_import_semantic_dependencies",
    "_indoor_freespace_cameras",
    "_infer_view",
    "_iter_face_geometry",
    "_load_eomt",
    "_load_sidecar",
    "_normalized_to_source",
    "_occupied_surface_cells",
    "_plan_visibility_cameras",
    "_save_sidecar",
    "_select_fps_indices",
    "_sidecar_cache_key",
    "_source_to_normalized",
    "_transfer_multiview",
    "build_coarse_mapping",
    "map_label_to_coarse",
    "reproject_semantic_labels",
    "run_semantic_inference",
    "semantic_breakdown",
]
