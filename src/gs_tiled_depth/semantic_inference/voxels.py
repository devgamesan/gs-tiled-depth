"""Voxel-field accumulation and multiview semantic label transfer."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
import trimesh
from scipy.spatial import cKDTree

from ..console import Progress
from ..console import log as log_message
from .cameras import _FACE_BATCH_SIZE, _iter_face_geometry, _normalized_to_source
from .labels import CLASS_NAMES, UNKNOWN_ID


def _depth_edge_weight(
    depth: np.ndarray, valid: np.ndarray, voxel_norm: float, rel_thresh: float, vox_thresh: float
) -> np.ndarray:
    """Suppress pixels adjacent to sharp foreground/background depth jumps."""
    if not np.any(valid):
        return np.zeros_like(depth, dtype=np.float32)
    d = np.where(valid, depth, np.nan)
    h, w = depth.shape
    max_jump = np.zeros_like(depth, dtype=np.float32)
    for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        shifted = np.full_like(d, np.nan)
        ys_dst = slice(max(0, dy), h + min(0, dy))
        xs_dst = slice(max(0, dx), w + min(0, dx))
        ys_src = slice(max(0, -dy), h + min(0, -dy))
        xs_src = slice(max(0, -dx), w + min(0, -dx))
        shifted[ys_dst, xs_dst] = d[ys_src, xs_src]
        diff = np.abs(d - shifted)
        diff = np.where(np.isfinite(diff), diff, 0.0)
        max_jump = np.maximum(max_jump, diff)
    thresh = np.maximum(vox_thresh * voxel_norm, rel_thresh * np.maximum(depth, 0.0))
    return (valid & (max_jump <= thresh)).astype(np.float32)


def _popcount_u32(arr: np.ndarray) -> np.ndarray:
    """Count set bits per row across a uint32 array of shape (..., W) -> int32 (...)."""
    x = np.asarray(arr, dtype=np.uint32)
    x = x - ((x >> np.uint32(1)) & np.uint32(0x55555555))
    x = (x & np.uint32(0x33333333)) + ((x >> np.uint32(2)) & np.uint32(0x33333333))
    x = (x + (x >> np.uint32(4))) & np.uint32(0x0F0F0F0F)
    counts = (x * np.uint32(0x01010101)) >> np.uint32(24)
    return counts.sum(axis=-1, dtype=np.int32)


def _pad_mask_width(masks: np.ndarray, width: int) -> np.ndarray:
    if masks.shape[1] == width:
        return masks
    out = np.zeros((masks.shape[0], width), dtype=np.uint32)
    out[:, : masks.shape[1]] = masks
    return out


class _VoxelFieldAccumulator:
    """Incrementally aggregate per-view semantic predictions into a sparse voxel grid."""

    def __init__(
        self,
        context: dict[str, Any],
        *,
        pixel_offset: float = 0.5,
        stride: int = 1,
        voxel_multiplier: float = 2.0,
        compact_threshold: int = 2_000_000,
    ) -> None:
        self.context = context
        self.voxel_size = float(context["voxel_size"]) * voxel_multiplier
        self.pixel_offset = float(pixel_offset)
        self.stride = int(stride)
        self.compact_threshold = max(1, int(compact_threshold))
        self.num_coarse = len(CLASS_NAMES)
        self._keys: np.ndarray | None = None
        self._scores: np.ndarray | None = None
        self._weights: np.ndarray | None = None
        self._normals: np.ndarray | None = None
        self._counts: np.ndarray | None = None
        self._masks: np.ndarray | None = None
        self._pending_keys: list[np.ndarray] = []
        self._pending_scores: list[np.ndarray] = []
        self._pending_weights: list[np.ndarray] = []
        self._pending_normals: list[np.ndarray] = []
        self._pending_masks: list[np.ndarray] = []
        self._pending_voxel_count = 0
        self._next_station_id = 0

    def add_view(
        self,
        *,
        intrinsic: np.ndarray,
        w2c: np.ndarray,
        depth: np.ndarray,
        alpha: np.ndarray,
        valid: np.ndarray,
        edge_ok: np.ndarray,
        cam_normals: np.ndarray,
        coarse_probs: np.ndarray,
        conf: np.ndarray,
        station_id: int | None = None,
    ) -> None:
        if station_id is None:
            sid = self._next_station_id
            self._next_station_id += 1
        else:
            sid = int(station_id)
            if sid < 0:
                raise ValueError(f"station_id must be >= 0 (got {sid})")
            if sid >= self._next_station_id:
                self._next_station_id = sid + 1

        mask = valid & edge_ok
        if self.stride > 1:
            sub = np.zeros_like(mask, dtype=bool)
            sub[:: self.stride, :: self.stride] = True
            ys, xs = np.nonzero(mask & sub)
        else:
            ys, xs = np.nonzero(mask)
        if not len(ys):
            return

        c2w = np.linalg.inv(w2c)
        ds = depth[ys, xs]
        cam_pts = np.column_stack(
            (
                (xs + self.pixel_offset - intrinsic[0, 2]) * ds / intrinsic[0, 0],
                (ys + self.pixel_offset - intrinsic[1, 2]) * ds / intrinsic[1, 1],
                ds,
                np.ones(len(ds)),
            )
        )
        pts_norm = (cam_pts @ c2w.T)[:, :3]
        pts_src = _normalized_to_source(pts_norm, self.context)

        ray = cam_pts[:, :3]
        ray_norm = np.linalg.norm(ray, axis=1, keepdims=True)
        ray_dir = -ray / np.maximum(ray_norm, 1e-8)
        cn = cam_normals[ys, xs]
        cos_angle = np.clip(np.sum(cn * ray_dir, axis=1), 0.05, 1.0)
        n_norm = cn @ c2w[:3, :3].T
        n_src = n_norm @ self.context["coordinate_transform"]

        w = (alpha[ys, xs] * conf[ys, xs] * cos_angle).astype(np.float32)
        p = coarse_probs[:, ys, xs].T.astype(np.float32)
        keep = w > 1e-4
        if not np.any(keep):
            return

        ijk = np.floor(pts_src[keep] / self.voxel_size).astype(np.int32)
        sc = p[keep] * w[keep, None]
        wt = w[keep]
        nr = n_src[keep].astype(np.float32) * w[keep, None]

        # Deduplicate voxels within each view to bound CPU RAM and track station bitmasks.
        order_v = (
            np.ascontiguousarray(ijk, dtype=np.int32)
            .view([("i", np.int32), ("j", np.int32), ("k", np.int32)])
            .ravel()
        )
        perm_v = np.argsort(order_v, kind="mergesort")
        ijk_s = ijk[perm_v]
        new_v = (
            np.r_[True, np.any(ijk_s[1:] != ijk_s[:-1], axis=1)]
            if len(ijk_s) > 1
            else np.asarray([True])
        )
        vid = np.cumsum(new_v) - 1
        nv = int(vid[-1]) + 1
        v_scores = np.zeros((nv, self.num_coarse), dtype=np.float32)
        np.add.at(v_scores, vid, sc[perm_v])
        v_weights = np.bincount(vid, weights=wt[perm_v], minlength=nv).astype(np.float32)
        v_normals = np.zeros((nv, 3), dtype=np.float32)
        np.add.at(v_normals, vid, nr[perm_v])
        word_idx = sid >> 5
        v_masks = np.zeros((nv, word_idx + 1), dtype=np.uint32)
        v_masks[:, word_idx] = np.uint32(1) << np.uint32(sid & 31)

        self._pending_keys.append(ijk_s[new_v])
        self._pending_scores.append(v_scores)
        self._pending_weights.append(v_weights)
        self._pending_normals.append(v_normals)
        self._pending_masks.append(v_masks)
        self._pending_voxel_count += nv
        if self._pending_voxel_count >= self.compact_threshold:
            self._compact()

    def _compact(self) -> None:
        if not self._pending_keys:
            return
        keys_parts = self._pending_keys if self._keys is None else [self._keys, *self._pending_keys]
        scores_parts = (
            self._pending_scores if self._scores is None else [self._scores, *self._pending_scores]
        )
        weights_parts = (
            self._pending_weights
            if self._weights is None
            else [self._weights, *self._pending_weights]
        )
        normals_parts = (
            self._pending_normals
            if self._normals is None
            else [self._normals, *self._pending_normals]
        )
        masks_parts = (
            self._pending_masks if self._masks is None else [self._masks, *self._pending_masks]
        )
        max_width = max(part.shape[1] for part in masks_parts)
        keys_arr = np.concatenate(keys_parts, axis=0)
        scores_arr = np.concatenate(scores_parts, axis=0)
        weights_arr = np.concatenate(weights_parts, axis=0)
        normals_arr = np.concatenate(normals_parts, axis=0)
        masks_arr = np.concatenate(
            [_pad_mask_width(part, max_width) for part in masks_parts], axis=0
        )
        self._pending_keys.clear()
        self._pending_scores.clear()
        self._pending_weights.clear()
        self._pending_normals.clear()
        self._pending_masks.clear()
        self._pending_voxel_count = 0
        del keys_parts, scores_parts, weights_parts, normals_parts, masks_parts

        order_all = (
            np.ascontiguousarray(keys_arr, dtype=np.int32)
            .view([("i", np.int32), ("j", np.int32), ("k", np.int32)])
            .ravel()
        )
        perm = np.argsort(order_all, kind="mergesort")
        keys_s = keys_arr[perm]
        new_voxel = (
            np.r_[True, np.any(keys_s[1:] != keys_s[:-1], axis=1)]
            if len(keys_s) > 1
            else np.asarray([True])
        )
        vox_id = np.cumsum(new_voxel) - 1
        num_vox = int(vox_id[-1]) + 1

        self._keys = np.ascontiguousarray(keys_s[new_voxel])
        agg_scores = np.zeros((num_vox, self.num_coarse), dtype=np.float32)
        np.add.at(agg_scores, vox_id, scores_arr[perm])
        self._scores = agg_scores
        self._weights = np.bincount(vox_id, weights=weights_arr[perm], minlength=num_vox).astype(
            np.float32
        )
        agg_normals = np.zeros((num_vox, 3), dtype=np.float32)
        np.add.at(agg_normals, vox_id, normals_arr[perm])
        self._normals = agg_normals
        agg_masks = np.zeros((num_vox, max_width), dtype=np.uint32)
        np.bitwise_or.at(agg_masks, vox_id, masks_arr[perm])
        self._masks = agg_masks
        self._counts = _popcount_u32(agg_masks)

    def finalize(self, *, source_origin: np.ndarray | None = None) -> dict[str, np.ndarray]:
        self._compact()
        if self._keys is None or not len(self._keys):
            return {
                "centers": np.empty((0, 3), dtype=np.float32),
                "scores": np.empty((0, self.num_coarse), dtype=np.float32),
                "weights": np.empty(0, dtype=np.float32),
                "normals": np.empty((0, 3), dtype=np.float32),
                "view_counts": np.empty(0, dtype=np.int32),
                "view_masks": np.empty((0, 1), dtype=np.uint32),
            }
        assert self._scores is not None
        assert self._weights is not None
        assert self._normals is not None
        assert self._counts is not None
        assert self._masks is not None
        nlen = np.linalg.norm(self._normals, axis=1, keepdims=True)
        agg_normals = np.where(nlen > 1e-6, self._normals / np.maximum(nlen, 1e-6), 0.0).astype(
            np.float32
        )
        centers_f64 = (self._keys.astype(np.float64) + 0.5) * self.voxel_size
        if source_origin is not None:
            centers_f64 -= np.asarray(source_origin, dtype=np.float64)
        return {
            "centers": centers_f64.astype(np.float32),
            "scores": self._scores,
            "weights": self._weights,
            "normals": agg_normals,
            "view_counts": self._counts,
            "view_masks": self._masks,
        }


def _aggregate_multiview_voxel_field(
    view_records: list[dict[str, Any]],
    context: dict[str, Any],
    pixel_offset: float = 0.5,
    stride: int = 1,
    voxel_multiplier: float = 2.0,
) -> dict[str, np.ndarray]:
    """Aggregate valid per-pixel coarse probabilities into a sparse source-frame voxel grid."""
    accumulator = _VoxelFieldAccumulator(
        context,
        pixel_offset=pixel_offset,
        stride=stride,
        voxel_multiplier=voxel_multiplier,
    )
    for rec in view_records:
        accumulator.add_view(
            intrinsic=rec["intrinsic"],
            w2c=rec["w2c"],
            depth=rec["depth"],
            alpha=rec["alpha"],
            valid=rec["valid"],
            edge_ok=rec["edge_ok"],
            cam_normals=rec["cam_normals"],
            coarse_probs=rec["coarse_probs"],
            conf=rec["conf"],
            station_id=rec.get("station_id"),
        )
    return accumulator.finalize(source_origin=None)


def _transfer_multiview(
    mesh: trimesh.Trimesh,
    field: dict[str, np.ndarray],
    voxel_size: float,
    *,
    source_origin: np.ndarray | None = None,
    radius_voxels: float = 1.5,
    normal_dot_min: float = 0.3,
    normal_weight_power: float = 0.0,
    batch_size: int = _FACE_BATCH_SIZE,
    include_probs: bool = False,
    progress: Progress | None = None,
    device: str | torch.device | None = None,
    transfer_backend: str = "auto",
    memory_budget_bytes: int | None = None,
    log=log_message,
    stats: dict[str, Any] | None = None,
) -> dict[str, np.ndarray]:
    """Transfer sparse voxel semantic field to mesh faces in bounded-memory batches."""
    if transfer_backend not in {"auto", "cpu", "cuda"}:
        raise ValueError(f"unsupported semantic transfer_backend: {transfer_backend}")
    n_faces = len(mesh.faces)
    num_coarse = len(CLASS_NAMES)
    labels = np.zeros(n_faces, dtype=np.int32)
    confs = np.zeros(n_faces, dtype=np.float32)
    views = np.zeros(n_faces, dtype=np.int32)
    probs = np.zeros((n_faces, num_coarse), dtype=np.float32) if include_probs else None
    centroids_out = np.zeros((n_faces, 3), dtype=np.float32) if include_probs else None

    if not len(field["centers"]) or not n_faces:
        result: dict[str, np.ndarray] = {
            "labels": labels,
            "confidences": confs,
            "views": views,
        }
        if include_probs:
            assert probs is not None and centroids_out is not None
            if source_origin is not None and n_faces:
                origin = np.asarray(source_origin, dtype=np.float64)
                for start, end, c_batch, _ in _iter_face_geometry(
                    mesh.vertices, mesh.faces, batch_size=batch_size
                ):
                    centroids_out[start:end] = (c_batch + origin).astype(np.float32)
            elif n_faces:
                for start, end, c_batch, _ in _iter_face_geometry(
                    mesh.vertices, mesh.faces, batch_size=batch_size
                ):
                    centroids_out[start:end] = c_batch.astype(np.float32)
            result["probs"] = probs
            result["face_centroids"] = centroids_out
        return result

    if transfer_backend in {"auto", "cuda"}:
        target_device = torch.device(device) if device is not None else torch.device("cuda:0")
        if target_device.type != "cuda" or not torch.cuda.is_available():
            if transfer_backend == "cuda":
                raise RuntimeError(
                    "semantic.transfer_backend 'cuda' requires an available CUDA device "
                    f"(got {target_device})"
                )
        else:
            from .._semantic_transfer_warp import transfer_multiview_warp

            warp_result = transfer_multiview_warp(
                mesh.vertices,
                mesh.faces,
                field,
                voxel_size,
                source_origin=source_origin,
                radius_voxels=radius_voxels,
                normal_dot_min=normal_dot_min,
                normal_weight_power=normal_weight_power,
                batch_size=batch_size,
                include_probs=include_probs,
                device=target_device,
                memory_budget_bytes=memory_budget_bytes,
                progress=progress,
                log=log,
                stats=stats,
            )
            if warp_result is not None:
                return warp_result

    tree = cKDTree(field["centers"])
    radius = radius_voxels * voxel_size
    n_vox = len(field["centers"])
    origin = np.asarray(source_origin, dtype=np.float64) if source_origin is not None else None
    f_normals_field = field["normals"]
    f_scores = field["scores"]
    f_view_counts = field["view_counts"]
    f_view_masks = field.get("view_masks")
    use_masks = (
        f_view_masks is not None
        and f_view_masks.ndim == 2
        and f_view_masks.shape[1] >= 1
        and len(f_view_masks) == n_vox
    )
    masks_u32 = np.asarray(f_view_masks, dtype=np.uint32) if use_masks else None
    inv_voxel = 1.0 / max(voxel_size, 1e-6)

    for start, end, c_batch, n_batch in _iter_face_geometry(
        mesh.vertices, mesh.faces, batch_size=batch_size
    ):
        if progress is not None:
            progress.update(start, n_faces, detail="transferring labels by face")
        if origin is not None:
            c_batch = c_batch + origin
        c_f32 = c_batch.astype(np.float32, copy=False)
        n_f32 = n_batch.astype(np.float32, copy=False)
        if centroids_out is not None:
            centroids_out[start:end] = c_f32

        dists, idxs = tree.query(c_f32, k=8, distance_upper_bound=radius)
        valid_hit = idxs < n_vox
        safe_idx = np.where(valid_hit, idxs, 0)
        v_normals = f_normals_field[safe_idx]
        dot = np.abs(np.sum(v_normals * n_f32[:, None, :], axis=-1))
        n_len = np.linalg.norm(v_normals, axis=-1)
        normal_ok = (n_len < 0.2) | (dot >= normal_dot_min)
        use = valid_hit & normal_ok
        dist_w = np.exp(-0.5 * (np.where(use, dists, 0.0) * inv_voxel) ** 2).astype(np.float32)
        if normal_weight_power > 0.0:
            ang_w = np.where(
                n_len < 0.2, 1.0, np.power(np.clip(dot, 0.0, 1.0), normal_weight_power)
            )
            dist_w *= ang_w.astype(np.float32)
        dist_w *= use.astype(np.float32)

        face_scores = np.einsum("fk,fkc->fc", dist_w, f_scores[safe_idx])
        if masks_u32 is not None:
            nbr_masks = np.where(use[:, :, None], masks_u32[safe_idx], np.uint32(0))
            union_masks = np.bitwise_or.reduce(nbr_masks, axis=1)
            views[start:end] = _popcount_u32(union_masks)
        else:
            views[start:end] = np.max(np.where(use, f_view_counts[safe_idx], 0), axis=1).astype(
                np.int32
            )

        total = face_scores.sum(axis=1)
        has_score = total > 1e-6
        batch_probs = np.zeros_like(face_scores)
        batch_probs[has_score] = face_scores[has_score] / total[has_score, None]
        if probs is not None:
            probs[start:end] = batch_probs
        valid_probs = batch_probs[:, 1:]
        valid_sum = valid_probs.sum(axis=1)
        best_cls = np.argmax(valid_probs, axis=1) + 1
        best_conf = np.where(
            valid_sum > 1e-6, valid_probs.max(axis=1) / np.maximum(valid_sum, 1e-6), 0.0
        )
        confs[start:end] = (best_conf * valid_sum).astype(np.float32)
        labels[start:end] = np.where(has_score & (valid_sum > 1e-6), best_cls, UNKNOWN_ID).astype(
            np.int32
        )

    result = {
        "labels": labels,
        "confidences": confs,
        "views": views,
    }
    if include_probs:
        assert probs is not None and centroids_out is not None
        result["probs"] = probs
        result["face_centroids"] = centroids_out
    return result
