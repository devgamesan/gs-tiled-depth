"""Warp HashGrid CUDA kernel for semantic voxel-to-face label transfer."""

from __future__ import annotations

import gc
import math
import time
from typing import Any

import numpy as np
import torch
import warp as wp

from .console import Progress
from .console import log as log_message

wp.set_module_options({"enable_backward": False, "fuse_fp": False})

_NUM_CLASSES = 5
_TOP_K = 8
_TARGET_DEVICE_VRAM_BYTES = 8192 * 1024 * 1024
_BUDGET_HEADROOM_FRACTION = 0.25
_BUDGET_RESERVE_BYTES = 256 * 1024 * 1024
_MIN_FACE_BATCH_SIZE = 65_536
_MAX_GRID_AXIS = 256
_MAX_GRID_CELLS = 4_194_304


@wp.func
def _popcount_u32_wp(x: wp.uint32) -> wp.int32:
    x = x - ((x >> wp.uint32(1)) & wp.uint32(0x55555555))
    x = (x & wp.uint32(0x33333333)) + ((x >> wp.uint32(2)) & wp.uint32(0x33333333))
    x = (x + (x >> wp.uint32(4))) & wp.uint32(0x0F0F0F0F)
    x = x * wp.uint32(0x01010101)
    return wp.int32(x >> wp.uint32(24))


@wp.kernel
def _transfer_multiview_kernel(
    grid_id: wp.uint64,
    voxel_centers: wp.array[wp.vec3f],
    voxel_normals: wp.array[wp.vec3f],
    voxel_scores: wp.array2d[wp.float32],
    voxel_view_counts: wp.array[wp.int32],
    voxel_view_masks: wp.array2d[wp.int32],
    num_mask_words: int,
    face_centroids: wp.array[wp.vec3f],
    face_normals: wp.array[wp.vec3f],
    query_radius_f32: wp.float32,
    radius_f64: wp.float64,
    inv_voxel_f64: wp.float64,
    normal_dot_min: wp.float32,
    normal_weight_power: wp.float32,
    write_probs: int,
    out_labels: wp.array[wp.int32],
    out_confs: wp.array[wp.float32],
    out_views: wp.array[wp.int32],
    out_probs: wp.array2d[wp.float32],
):
    i = wp.tid()
    fc = face_centroids[i]
    fn = face_normals[i]
    fx = wp.float64(fc[0])
    fy = wp.float64(fc[1])
    fz = wp.float64(fc[2])
    radius_sq = radius_f64 * radius_f64

    top_d2 = wp.vector(
        wp.float64(wp.inf),
        wp.float64(wp.inf),
        wp.float64(wp.inf),
        wp.float64(wp.inf),
        wp.float64(wp.inf),
        wp.float64(wp.inf),
        wp.float64(wp.inf),
        wp.float64(wp.inf),
    )
    top_idx = wp.vector(-1, -1, -1, -1, -1, -1, -1, -1)
    count = wp.int32(0)

    # Track the current worst slot inside the top-K buffer for O(1) rejection.
    worst_slot = wp.int32(0)
    worst_d2 = wp.float64(wp.inf)
    worst_idx = wp.int32(2147483647)

    query = wp.hash_grid_query(grid_id, fc, query_radius_f32)
    idx = wp.int32(0)
    while wp.hash_grid_query_next(query, idx):
        vc = voxel_centers[idx]
        dx = wp.float64(vc[0]) - fx
        dy = wp.float64(vc[1]) - fy
        dz = wp.float64(vc[2]) - fz
        d2 = dx * dx + dy * dy + dz * dz
        if d2 >= radius_sq:
            continue
        # Match scipy.spatial.cKDTree strict distance_upper_bound exclusion.
        if wp.sqrt(d2) >= radius_f64:
            continue

        if count < _TOP_K:
            top_d2[count] = d2
            top_idx[count] = idx
            if count == 0 or d2 > worst_d2 or (d2 == worst_d2 and idx > worst_idx):
                worst_slot = count
                worst_d2 = d2
                worst_idx = idx
            count += 1
        elif d2 < worst_d2 or (d2 == worst_d2 and idx < worst_idx):
            top_d2[worst_slot] = d2
            top_idx[worst_slot] = idx
            new_worst_slot = wp.int32(0)
            new_worst_d2 = top_d2[0]
            new_worst_idx = top_idx[0]
            for s in range(1, _TOP_K):
                sd2 = top_d2[s]
                sidx = top_idx[s]
                if sd2 > new_worst_d2 or (sd2 == new_worst_d2 and sidx > new_worst_idx):
                    new_worst_slot = s
                    new_worst_d2 = sd2
                    new_worst_idx = sidx
            worst_slot = new_worst_slot
            worst_d2 = new_worst_d2
            worst_idx = new_worst_idx

    # Sort kept entries by (distance, voxel index) ascending for deterministic accumulation.
    for a in range(1, count):
        key_d2 = top_d2[a]
        key_idx = top_idx[a]
        b = a - 1
        while b >= 0 and (top_d2[b] > key_d2 or (top_d2[b] == key_d2 and top_idx[b] > key_idx)):
            top_d2[b + 1] = top_d2[b]
            top_idx[b + 1] = top_idx[b]
            b -= 1
        top_d2[b + 1] = key_d2
        top_idx[b + 1] = key_idx

    s0 = wp.float32(0.0)
    s1 = wp.float32(0.0)
    s2 = wp.float32(0.0)
    s3 = wp.float32(0.0)
    s4 = wp.float32(0.0)
    max_views = wp.int32(0)
    elig = wp.vector(0, 0, 0, 0, 0, 0, 0, 0)

    for k in range(count):
        n_idx = top_idx[k]
        vn = voxel_normals[n_idx]
        dot = wp.abs(vn[0] * fn[0] + vn[1] * fn[1] + vn[2] * fn[2])
        n_len = wp.sqrt(vn[0] * vn[0] + vn[1] * vn[1] + vn[2] * vn[2])
        low_normal = n_len < wp.float32(0.2)
        if not (low_normal or dot >= normal_dot_min):
            continue
        elig[k] = 1
        scaled = wp.sqrt(top_d2[k]) * inv_voxel_f64
        dist_w = wp.float32(wp.exp(wp.float64(-0.5) * scaled * scaled))
        if normal_weight_power > wp.float32(0.0) and not low_normal:
            clamped = wp.clamp(dot, wp.float32(0.0), wp.float32(1.0))
            dist_w = dist_w * wp.pow(clamped, normal_weight_power)
        s0 += dist_w * voxel_scores[n_idx, 0]
        s1 += dist_w * voxel_scores[n_idx, 1]
        s2 += dist_w * voxel_scores[n_idx, 2]
        s3 += dist_w * voxel_scores[n_idx, 3]
        s4 += dist_w * voxel_scores[n_idx, 4]
        v_count = voxel_view_counts[n_idx]
        if v_count > max_views:
            max_views = v_count

    if num_mask_words > 0:
        distinct_views = wp.int32(0)
        for w in range(num_mask_words):
            u = wp.uint32(0)
            for k in range(count):
                if elig[k] != 0:
                    u = u | wp.uint32(voxel_view_masks[top_idx[k], w])
            distinct_views += _popcount_u32_wp(u)
        out_views_val = distinct_views
    else:
        out_views_val = max_views

    total = s0 + s1 + s2 + s3 + s4
    has_score = total > wp.float32(1e-6)
    p0 = wp.float32(0.0)
    p1 = wp.float32(0.0)
    p2 = wp.float32(0.0)
    p3 = wp.float32(0.0)
    p4 = wp.float32(0.0)
    if has_score:
        p0 = s0 / total
        p1 = s1 / total
        p2 = s2 / total
        p3 = s3 / total
        p4 = s4 / total

    if write_probs != 0:
        out_probs[i, 0] = p0
        out_probs[i, 1] = p1
        out_probs[i, 2] = p2
        out_probs[i, 3] = p3
        out_probs[i, 4] = p4

    valid_sum = p1 + p2 + p3 + p4
    best_cls = wp.int32(1)
    best_prob = p1
    if p2 > best_prob:
        best_cls = wp.int32(2)
        best_prob = p2
    if p3 > best_prob:
        best_cls = wp.int32(3)
        best_prob = p3
    if p4 > best_prob:
        best_cls = wp.int32(4)
        best_prob = p4

    has_valid = valid_sum > wp.float32(1e-6)
    if has_valid:
        best_conf = best_prob / valid_sum
        out_confs[i] = best_conf * valid_sum
    else:
        out_confs[i] = wp.float32(0.0)

    out_labels[i] = best_cls if (has_score and has_valid) else wp.int32(0)
    out_views[i] = out_views_val


def choose_hash_grid_dims(
    centers: np.ndarray,
    radius: float,
    *,
    max_axis: int = _MAX_GRID_AXIS,
    max_cells: int = _MAX_GRID_CELLS,
) -> tuple[int, int, int]:
    """Select bounded HashGrid table dimensions from point extent and query radius."""
    if not len(centers) or radius <= 0.0:
        return (1, 1, 1)
    c_min = np.min(centers, axis=0).astype(np.float64)
    c_max = np.max(centers, axis=0).astype(np.float64)
    extents = np.maximum(c_max - c_min, radius)
    dims = [max(1, min(max_axis, int(math.ceil(float(ext) / radius)))) for ext in extents]
    total = dims[0] * dims[1] * dims[2]
    if total > max_cells:
        scale = (float(max_cells) / float(total)) ** (1.0 / 3.0)
        dims = [max(1, int(math.floor(d * scale))) for d in dims]
        while dims[0] * dims[1] * dims[2] > max_cells:
            largest = int(np.argmax(dims))
            dims[largest] = max(1, dims[largest] - 1)
    return (dims[0], dims[1], dims[2])


def estimate_semantic_transfer_gpu_bytes(
    num_voxels: int,
    batch_faces: int,
    grid_cells: int,
    *,
    include_probs: bool = False,
    num_mask_words: int = 0,
) -> int:
    """Estimate GPU VRAM required for field, HashGrid, face batch, and headroom."""
    # centers (3*f32), normals (3*f32), scores (5*f32), view_counts (i32), optional masks (W*u32)
    field_bytes = num_voxels * (12 + 12 + _NUM_CLASSES * 4 + 4 + max(0, int(num_mask_words)) * 4)
    # cell_start + cell_end (2*i32 per cell) + point cell/id sort buffers (~32 bytes/voxel)
    grid_bytes = grid_cells * 8 + num_voxels * 32
    # centroids (3*f32), normals (3*f32), labels (i32), confs (f32), views (i32)
    face_per_item = 12 + 12 + 4 + 4 + 4 + (_NUM_CLASSES * 4 if include_probs else 0)
    batch_bytes = batch_faces * face_per_item
    subtotal = field_bytes + grid_bytes + batch_bytes
    return subtotal + int(subtotal * _BUDGET_HEADROOM_FRACTION) + _BUDGET_RESERVE_BYTES


def available_semantic_transfer_gpu_budget(
    device: torch.device,
    *,
    memory_budget_bytes: int | None = None,
    target_device_bytes: int = _TARGET_DEVICE_VRAM_BYTES,
) -> int:
    """Return usable GPU bytes respecting free memory and the 8 GiB total target."""
    free_bytes, total_bytes = torch.cuda.mem_get_info(device)
    resident_bytes = max(0, total_bytes - free_bytes)
    target_free_bytes = max(0, target_device_bytes - resident_bytes)
    budget = min(free_bytes, target_free_bytes) if total_bytes > target_device_bytes else free_bytes
    if memory_budget_bytes is not None:
        budget = min(budget, max(0, int(memory_budget_bytes)))
    return budget


def transfer_multiview_warp(
    mesh_vertices: np.ndarray,
    mesh_faces: np.ndarray,
    field: dict[str, np.ndarray],
    voxel_size: float,
    *,
    source_origin: np.ndarray | None = None,
    radius_voxels: float = 1.5,
    normal_dot_min: float = 0.3,
    normal_weight_power: float = 0.0,
    batch_size: int = 500_000,
    include_probs: bool = False,
    device: str | torch.device = "cuda:0",
    memory_budget_bytes: int | None = None,
    progress: Progress | None = None,
    log=log_message,
    stats: dict[str, Any] | None = None,
) -> dict[str, np.ndarray] | None:
    """Transfer semantic voxel field to mesh faces using Warp HashGrid.

    Returns None when the GPU path is unsupported or exceeds the VRAM budget,
    signaling the caller to fall back to the CPU cKDTree implementation.
    """
    from .semantic_inference import _iter_face_geometry

    centers = field["centers"]
    scores = field["scores"]
    normals_field = field["normals"]
    view_counts = field["view_counts"]
    view_masks = field.get("view_masks")
    n_vox = len(centers)
    use_masks = (
        view_masks is not None
        and view_masks.ndim == 2
        and view_masks.shape[1] >= 1
        and len(view_masks) == n_vox
    )
    num_mask_words = int(view_masks.shape[1]) if use_masks and view_masks is not None else 0
    n_faces = len(mesh_faces)
    int32_max = np.iinfo(np.int32).max

    if scores.ndim != 2 or scores.shape[1] != _NUM_CLASSES:
        log(
            f"[semantic] Warp transfer expects {_NUM_CLASSES} coarse classes "
            f"(got {scores.shape}); falling back to CPU"
        )
        return None
    if n_vox > int32_max or min(n_faces, max(1, int(batch_size))) > int32_max:
        log("[semantic] scene exceeds int32 index limits for Warp transfer; falling back to CPU")
        return None

    torch_device = torch.device(device)
    if torch_device.type != "cuda" or not torch.cuda.is_available():
        log("[semantic] CUDA device unavailable for Warp transfer; falling back to CPU")
        return None

    radius = float(radius_voxels) * float(voxel_size)
    if radius <= 0.0:
        log("[semantic] non-positive radius for Warp transfer; falling back to CPU")
        return None

    grid_dims = choose_hash_grid_dims(centers, radius)
    grid_cells = grid_dims[0] * grid_dims[1] * grid_dims[2]
    budget = available_semantic_transfer_gpu_budget(
        torch_device, memory_budget_bytes=memory_budget_bytes
    )

    effective_batch = min(n_faces, max(1, int(batch_size)))
    required = estimate_semantic_transfer_gpu_bytes(
        n_vox,
        effective_batch,
        grid_cells,
        include_probs=include_probs,
        num_mask_words=num_mask_words,
    )
    while required > budget and effective_batch > _MIN_FACE_BATCH_SIZE:
        effective_batch = max(_MIN_FACE_BATCH_SIZE, effective_batch // 2)
        required = estimate_semantic_transfer_gpu_bytes(
            n_vox,
            effective_batch,
            grid_cells,
            include_probs=include_probs,
            num_mask_words=num_mask_words,
        )

    if stats is not None:
        stats["estimated_gpu_bytes"] = required
        stats["gpu_budget_bytes"] = budget
        stats["effective_batch_size"] = effective_batch
        stats["grid_dims"] = grid_dims

    if required > budget:
        log(
            f"[semantic] Warp transfer VRAM estimate ({required / 1024**2:.1f} MiB) exceeds budget "
            f"({budget / 1024**2:.1f} MiB); falling back to CPU"
        )
        return None

    wp.init()
    log(
        f"[semantic] transferring labels on {torch_device} (Warp HashGrid {grid_dims}, "
        f"batch={effective_batch:,}, est={required / 1024**2:.1f} MiB, "
        f"budget={budget / 1024**2:.1f} MiB)"
    )

    t_total_start = time.perf_counter()
    free_before, _ = torch.cuda.mem_get_info(torch_device)
    if stats is not None:
        stats["free_vram_before_bytes"] = int(free_before)
        stats["upload_seconds"] = 0.0
        stats["hash_grid_build_seconds"] = 0.0
        stats["kernel_seconds"] = 0.0
        stats["download_seconds"] = 0.0

    try:
        return _run_transfer_multiview_warp(
            mesh_vertices,
            mesh_faces,
            centers,
            normals_field,
            scores,
            view_counts,
            view_masks if use_masks else None,
            voxel_size,
            radius,
            grid_dims,
            source_origin=source_origin,
            normal_dot_min=normal_dot_min,
            normal_weight_power=normal_weight_power,
            batch_size=effective_batch,
            include_probs=include_probs,
            torch_device=torch_device,
            iter_face_geometry=_iter_face_geometry,
            progress=progress,
            stats=stats,
        )
    finally:
        gc.collect()
        if torch.cuda.is_available():
            with torch.cuda.device(torch_device):
                torch.cuda.empty_cache()
                free_after, _ = torch.cuda.mem_get_info(torch_device)
                if stats is not None:
                    stats["free_vram_after_bytes"] = int(free_after)
                    stats["total_seconds"] = time.perf_counter() - t_total_start


def _run_transfer_multiview_warp(
    mesh_vertices: np.ndarray,
    mesh_faces: np.ndarray,
    centers: np.ndarray,
    normals_field: np.ndarray,
    scores: np.ndarray,
    view_counts: np.ndarray,
    view_masks: np.ndarray | None,
    voxel_size: float,
    radius: float,
    grid_dims: tuple[int, int, int],
    *,
    source_origin: np.ndarray | None,
    normal_dot_min: float,
    normal_weight_power: float,
    batch_size: int,
    include_probs: bool,
    torch_device: torch.device,
    iter_face_geometry,
    progress: Progress | None,
    stats: dict[str, Any] | None,
) -> dict[str, np.ndarray]:
    n_faces = len(mesh_faces)
    labels = np.zeros(n_faces, dtype=np.int32)
    confs = np.zeros(n_faces, dtype=np.float32)
    views = np.zeros(n_faces, dtype=np.int32)
    probs = np.zeros((n_faces, _NUM_CLASSES), dtype=np.float32) if include_probs else None
    centroids_out = np.zeros((n_faces, 3), dtype=np.float32) if include_probs else None

    origin = np.asarray(source_origin, dtype=np.float64) if source_origin is not None else None
    inv_voxel_f64 = 1.0 / max(float(voxel_size), 1e-6)
    query_radius_f32 = float(np.float32(math.nextafter(radius, math.inf)))
    dev_index = (
        torch_device.index if torch_device.index is not None else torch.cuda.current_device()
    )
    wp_device = f"cuda:{dev_index}"

    grid: wp.HashGrid | None = None
    centers_t: torch.Tensor | None = None
    normals_t: torch.Tensor | None = None
    scores_t: torch.Tensor | None = None
    view_counts_t: torch.Tensor | None = None
    view_masks_t: torch.Tensor | None = None
    fc_t: torch.Tensor | None = None
    fn_t: torch.Tensor | None = None
    out_labels_t: torch.Tensor | None = None
    out_confs_t: torch.Tensor | None = None
    out_views_t: torch.Tensor | None = None
    out_probs_t: torch.Tensor | None = None

    try:
        with torch.cuda.device(torch_device):
            cuda_stream = torch.cuda.current_stream(torch_device)
            wp_stream = wp.stream_from_torch(cuda_stream)

            t0 = time.perf_counter()
            centers_c = np.ascontiguousarray(centers, dtype=np.float32)
            normals_c = np.ascontiguousarray(normals_field, dtype=np.float32)
            scores_c = np.ascontiguousarray(scores, dtype=np.float32)
            views_c = np.ascontiguousarray(view_counts, dtype=np.int32)
            if view_masks is not None:
                masks_u32_c = np.ascontiguousarray(view_masks, dtype=np.uint32)
                masks_c = np.ascontiguousarray(masks_u32_c.view(np.int32))
                num_mask_words = int(masks_c.shape[1])
            else:
                masks_c = np.zeros((1, 1), dtype=np.int32)
                num_mask_words = 0

            centers_t = torch.from_numpy(centers_c).to(device=torch_device, dtype=torch.float32)
            normals_t = torch.from_numpy(normals_c).to(device=torch_device, dtype=torch.float32)
            scores_t = torch.from_numpy(scores_c).to(device=torch_device, dtype=torch.float32)
            view_counts_t = torch.from_numpy(views_c).to(device=torch_device, dtype=torch.int32)
            view_masks_t = torch.from_numpy(masks_c).to(device=torch_device, dtype=torch.int32)
            cuda_stream.synchronize()
            if stats is not None:
                stats["upload_seconds"] += time.perf_counter() - t0

            centers_wp = wp.from_torch(centers_t, dtype=wp.vec3f, requires_grad=False)
            normals_wp = wp.from_torch(normals_t, dtype=wp.vec3f, requires_grad=False)
            scores_wp = wp.from_torch(scores_t, requires_grad=False)
            view_counts_wp = wp.from_torch(view_counts_t, requires_grad=False)
            view_masks_wp = wp.from_torch(view_masks_t, requires_grad=False)

            t0 = time.perf_counter()
            grid = wp.HashGrid(
                grid_dims[0], grid_dims[1], grid_dims[2], device=wp_device, dtype=wp.float32
            )
            grid.build(centers_wp, query_radius_f32)
            wp.synchronize_device(wp_device)
            if stats is not None:
                stats["hash_grid_build_seconds"] += time.perf_counter() - t0

            max_batch = min(n_faces, batch_size)
            out_labels_t = torch.empty((max_batch,), dtype=torch.int32, device=torch_device)
            out_confs_t = torch.empty((max_batch,), dtype=torch.float32, device=torch_device)
            out_views_t = torch.empty((max_batch,), dtype=torch.int32, device=torch_device)
            if include_probs:
                out_probs_t = torch.empty(
                    (max_batch, _NUM_CLASSES), dtype=torch.float32, device=torch_device
                )
            else:
                out_probs_t = torch.empty(
                    (1, _NUM_CLASSES), dtype=torch.float32, device=torch_device
                )
            out_labels_wp = wp.from_torch(out_labels_t, requires_grad=False)
            out_confs_wp = wp.from_torch(out_confs_t, requires_grad=False)
            out_views_wp = wp.from_torch(out_views_t, requires_grad=False)
            out_probs_wp = wp.from_torch(out_probs_t, requires_grad=False)

            for start, end, c_batch, n_batch in iter_face_geometry(
                mesh_vertices, mesh_faces, batch_size=batch_size
            ):
                if progress is not None:
                    progress.update(start, n_faces, detail="transferring labels by face")
                if origin is not None:
                    c_batch = c_batch + origin
                c_f32 = np.ascontiguousarray(c_batch, dtype=np.float32)
                n_f32 = np.ascontiguousarray(n_batch, dtype=np.float32)
                if centroids_out is not None:
                    centroids_out[start:end] = c_f32
                count = end - start

                t0 = time.perf_counter()
                fc_t = torch.from_numpy(c_f32).to(device=torch_device, dtype=torch.float32)
                fn_t = torch.from_numpy(n_f32).to(device=torch_device, dtype=torch.float32)
                cuda_stream.synchronize()
                if stats is not None:
                    stats["upload_seconds"] += time.perf_counter() - t0

                t0 = time.perf_counter()
                wp.launch(
                    _transfer_multiview_kernel,
                    dim=count,
                    inputs=[
                        grid.id,
                        centers_wp,
                        normals_wp,
                        scores_wp,
                        view_counts_wp,
                        view_masks_wp,
                        num_mask_words,
                        wp.from_torch(fc_t, dtype=wp.vec3f, requires_grad=False),
                        wp.from_torch(fn_t, dtype=wp.vec3f, requires_grad=False),
                        wp.float32(query_radius_f32),
                        wp.float64(radius),
                        wp.float64(inv_voxel_f64),
                        wp.float32(normal_dot_min),
                        wp.float32(normal_weight_power),
                        1 if include_probs else 0,
                        out_labels_wp,
                        out_confs_wp,
                        out_views_wp,
                        out_probs_wp,
                    ],
                    stream=wp_stream,
                )
                cuda_stream.synchronize()
                if stats is not None:
                    stats["kernel_seconds"] += time.perf_counter() - t0

                t0 = time.perf_counter()
                labels[start:end] = out_labels_t[:count].cpu().numpy()
                confs[start:end] = out_confs_t[:count].cpu().numpy()
                views[start:end] = out_views_t[:count].cpu().numpy()
                if probs is not None:
                    probs[start:end] = out_probs_t[:count].cpu().numpy()
                if stats is not None:
                    stats["download_seconds"] += time.perf_counter() - t0

                fc_t = None
                fn_t = None
    finally:
        del grid
        del centers_t, normals_t, scores_t, view_counts_t, view_masks_t
        del fc_t, fn_t, out_labels_t, out_confs_t, out_views_t, out_probs_t

    result: dict[str, np.ndarray] = {
        "labels": labels,
        "confidences": confs,
        "views": views,
    }
    if include_probs:
        assert probs is not None and centroids_out is not None
        result["probs"] = probs
        result["face_centroids"] = centroids_out
    return result
