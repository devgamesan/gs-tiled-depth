"""Opt-in local shrinkwrap and sparse volumetric watertight reconstruction stage."""

from __future__ import annotations

import os
import resource
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import numpy as np
import open3d as o3d
import trimesh
from numba import njit
from scipy import ndimage
from scipy.spatial import cKDTree

from .console import log as log_message
from .mesh_cleaning import _packed_edge_component_labels
from .mesh_geometry import _face_geometry_arrays
from .mesh_topology import _UINT32_MAX, _boundary_loops, _unique_face_keep_mask
from .mesh_validation import (
    _DEGENERATE_AREA_EPS,
    validate_local_edit,
    validate_mesh_topology,
)

_STAIRS_SEMANTIC_ID = 3
_VALID_METHODS = frozenset({"occupancy_closing", "local_sdf"})
_VALID_SIGN_RULES = frozenset({"consensus", "flood_fill", "normal", "raycast"})
_MAX_DEFECT_CLUSTERS_PER_TYPE = 64


def _default_shrinkwrap_workers() -> int:
    """Return bounded worker count for concurrent shrinkwrap region evaluation."""
    return min(2, max(1, os.cpu_count() or 1))


def default_local_shrinkwrap_settings() -> dict[str, Any]:
    """Return default opt-in settings for local shrinkwrap reconstruction."""
    return {
        "enabled": False,
        "method": "occupancy_closing",
        "sign_rule": "consensus",
        "min_sign_agreement": 0.7,
        "auto_propose_candidates": True,
        "regions": [],
        "component_ids": [],
        "voxel_size_scale": 1.0,
        "closing_radius_voxels": 1,
        "overlap_voxels": 3,
        "max_active_voxels": 2_000_000,
        "max_region_extent": 2.0,
        "max_regions": 16,
        "max_displacement": 0.06,
        "max_surface_error": 0.06,
        "boundary_weld_tolerance_voxels": 0.75,
        "remove_internal_faces": True,
        "protect_structural": True,
        "free_space_clearance": 0.05,
        "conservative_without_evidence": True,
        "max_unverified_opening_diameter": 0.35,
        "max_candidate_loop_edges": 64,
        "max_candidate_loop_diameter": 0.5,
    }


def _resolve_settings(settings: dict[str, Any] | None) -> dict[str, Any]:
    resolved = default_local_shrinkwrap_settings()
    if settings:
        resolved.update(settings)
    return resolved


def _compact_mesh(vertices: np.ndarray, faces: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if not len(faces):
        return np.empty((0, 3), dtype=np.float64), np.empty((0, 3), dtype=np.int64)
    used = np.zeros(len(vertices), dtype=bool)
    used[faces.ravel()] = True
    remap = np.cumsum(used, dtype=np.int64) - 1
    return (
        np.ascontiguousarray(vertices[used], dtype=np.float64),
        np.ascontiguousarray(remap[faces], dtype=np.int64),
    )


def _compact_subset(vertices: np.ndarray, faces: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compact a small face subset without O(|V|) allocations."""
    if not len(faces):
        return np.empty((0, 3), dtype=np.float64), np.empty((0, 3), dtype=np.int64)
    if len(faces) * 3 < len(vertices) // 4:
        unique_v, inv = np.unique(faces.ravel(), return_inverse=True)
        return (
            np.ascontiguousarray(vertices[unique_v], dtype=np.float64),
            np.ascontiguousarray(inv.reshape(-1, 3), dtype=np.int64),
        )
    return _compact_mesh(vertices, faces)


def _clean_extracted_faces(
    vertices: np.ndarray, faces: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    if not len(faces):
        return np.empty((0, 3), dtype=np.float64), np.empty((0, 3), dtype=np.int64)
    v = np.asarray(vertices, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int64)
    repeated = (f[:, 0] == f[:, 1]) | (f[:, 1] == f[:, 2]) | (f[:, 2] == f[:, 0])
    finite_v = np.isfinite(v).all(axis=1).astype(bool, copy=False)
    finite_f = np.take(finite_v, f[:, 0]) & np.take(finite_v, f[:, 1]) & np.take(finite_v, f[:, 2])
    areas, _ = _face_geometry_arrays(v, f)
    valid = ~repeated & finite_f & np.isfinite(areas) & (areas > _DEGENERATE_AREA_EPS)
    f = f[valid]
    if len(f):
        keep = _unique_face_keep_mask(f, len(v))
        f = f[keep]
    return _compact_mesh(v, f)


def _sorted_component_labels(faces: np.ndarray, vertex_count: int) -> tuple[np.ndarray, int]:
    """Label connected components ordered by descending face count (0 = largest)."""
    if not len(faces):
        return np.empty(0, dtype=np.int64), 0
    comp_count, raw_labels = _packed_edge_component_labels(faces, vertex_count)
    if comp_count <= 1:
        return np.zeros(len(faces), dtype=np.int64), int(comp_count)
    counts = np.bincount(raw_labels, minlength=comp_count)
    order = np.argsort(-counts, kind="mergesort")
    remap = np.empty(comp_count, dtype=np.int64)
    remap[order] = np.arange(comp_count, dtype=np.int64)
    return remap[raw_labels], int(comp_count)


def _build_raycasting_scene(
    vertices: np.ndarray, faces: np.ndarray
) -> o3d.t.geometry.RaycastingScene:
    scene = o3d.t.geometry.RaycastingScene()
    if len(faces):
        scene.add_triangles(
            o3d.core.Tensor(
                np.ascontiguousarray(vertices, dtype=np.float32),
                dtype=o3d.core.Dtype.Float32,
            ),
            o3d.core.Tensor(
                np.ascontiguousarray(faces, dtype=np.uint32),
                dtype=o3d.core.Dtype.UInt32,
            ),
        )
    return scene


def _faces_in_aabb(
    vertices: np.ndarray,
    faces: np.ndarray,
    box_min: np.ndarray,
    box_max: np.ndarray,
) -> np.ndarray:
    """Return boolean mask of faces intersecting the given axis-aligned bounding box."""
    if not len(faces):
        return np.zeros(0, dtype=bool)
    in_box = np.all((vertices >= box_min) & (vertices <= box_max), axis=1)
    hit = in_box[faces[:, 0]] | in_box[faces[:, 1]] | in_box[faces[:, 2]]
    if np.any(hit):
        # Also catch triangles that straddle the box without having a vertex inside.
        rem_ids = np.flatnonzero(~hit)
        if len(rem_ids):
            f_rem = faces[rem_ids]
            v0 = vertices[f_rem[:, 0]]
            v1 = vertices[f_rem[:, 1]]
            v2 = vertices[f_rem[:, 2]]
            tri_min = np.minimum(np.minimum(v0, v1), v2)
            tri_max = np.maximum(np.maximum(v0, v1), v2)
            straddle = np.all((tri_max >= box_min) & (tri_min <= box_max), axis=1)
            if np.any(straddle):
                hit[rem_ids[straddle]] = True
        return hit
    v0 = vertices[faces[:, 0]]
    v1 = vertices[faces[:, 1]]
    v2 = vertices[faces[:, 2]]
    tri_min = np.minimum(np.minimum(v0, v1), v2)
    tri_max = np.maximum(np.maximum(v0, v1), v2)
    return np.all((tri_max >= box_min) & (tri_min <= box_max), axis=1)


@njit(cache=True, nogil=True)
def _tri_intersects_aabb(
    v0x: float,
    v0y: float,
    v0z: float,
    v1x: float,
    v1y: float,
    v1z: float,
    v2x: float,
    v2y: float,
    v2z: float,
    bmin0: float,
    bmin1: float,
    bmin2: float,
    bmax0: float,
    bmax1: float,
    bmax2: float,
) -> bool:
    """Return True if triangle intersects the AABB, matching _faces_in_aabb semantics."""
    if (
        (
            v0x >= bmin0
            and v0x <= bmax0
            and v0y >= bmin1
            and v0y <= bmax1
            and v0z >= bmin2
            and v0z <= bmax2
        )
        or (
            v1x >= bmin0
            and v1x <= bmax0
            and v1y >= bmin1
            and v1y <= bmax1
            and v1z >= bmin2
            and v1z <= bmax2
        )
        or (
            v2x >= bmin0
            and v2x <= bmax0
            and v2y >= bmin1
            and v2y <= bmax1
            and v2z >= bmin2
            and v2z <= bmax2
        )
    ):
        return True
    if (
        np.isnan(v0x)
        or np.isnan(v0y)
        or np.isnan(v0z)
        or np.isnan(v1x)
        or np.isnan(v1y)
        or np.isnan(v1z)
        or np.isnan(v2x)
        or np.isnan(v2y)
        or np.isnan(v2z)
    ):
        return False
    tmin0 = min(v0x, v1x, v2x)
    tmax0 = max(v0x, v1x, v2x)
    if tmax0 < bmin0 or tmin0 > bmax0:
        return False
    tmin1 = min(v0y, v1y, v2y)
    tmax1 = max(v0y, v1y, v2y)
    if tmax1 < bmin1 or tmin1 > bmax1:
        return False
    tmin2 = min(v0z, v1z, v2z)
    tmax2 = max(v0z, v1z, v2z)
    return tmax2 >= bmin2 and tmin2 <= bmax2


@njit(cache=True, nogil=True)
def _batch_faces_in_aabbs_numba(
    vertices: np.ndarray,
    faces: np.ndarray,
    roi_mins: np.ndarray,
    roi_maxs: np.ndarray,
    pad_mins: np.ndarray,
    pad_maxs: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Two-pass single-scan CSR extraction of ROI and padded face indices for M boxes."""
    m = len(roi_mins)
    n_faces = len(faces)
    roi_counts = np.zeros(m, dtype=np.int64)
    pad_counts = np.zeros(m, dtype=np.int64)

    u_min0 = pad_mins[0, 0]
    u_min1 = pad_mins[0, 1]
    u_min2 = pad_mins[0, 2]
    u_max0 = pad_maxs[0, 0]
    u_max1 = pad_maxs[0, 1]
    u_max2 = pad_maxs[0, 2]
    for ci in range(1, m):
        if pad_mins[ci, 0] < u_min0:
            u_min0 = pad_mins[ci, 0]
        if pad_mins[ci, 1] < u_min1:
            u_min1 = pad_mins[ci, 1]
        if pad_mins[ci, 2] < u_min2:
            u_min2 = pad_mins[ci, 2]
        if pad_maxs[ci, 0] > u_max0:
            u_max0 = pad_maxs[ci, 0]
        if pad_maxs[ci, 1] > u_max1:
            u_max1 = pad_maxs[ci, 1]
        if pad_maxs[ci, 2] > u_max2:
            u_max2 = pad_maxs[ci, 2]

    for fi in range(n_faces):
        i0 = faces[fi, 0]
        i1 = faces[fi, 1]
        i2 = faces[fi, 2]
        v0x = vertices[i0, 0]
        v0y = vertices[i0, 1]
        v0z = vertices[i0, 2]
        v1x = vertices[i1, 0]
        v1y = vertices[i1, 1]
        v1z = vertices[i1, 2]
        v2x = vertices[i2, 0]
        v2y = vertices[i2, 1]
        v2z = vertices[i2, 2]
        if not (
            np.isnan(v0x)
            or np.isnan(v0y)
            or np.isnan(v0z)
            or np.isnan(v1x)
            or np.isnan(v1y)
            or np.isnan(v1z)
            or np.isnan(v2x)
            or np.isnan(v2y)
            or np.isnan(v2z)
        ):
            if (
                max(v0x, v1x, v2x) < u_min0
                or min(v0x, v1x, v2x) > u_max0
                or max(v0y, v1y, v2y) < u_min1
                or min(v0y, v1y, v2y) > u_max1
                or max(v0z, v1z, v2z) < u_min2
                or min(v0z, v1z, v2z) > u_max2
            ):
                continue
        for ci in range(m):
            if _tri_intersects_aabb(
                v0x,
                v0y,
                v0z,
                v1x,
                v1y,
                v1z,
                v2x,
                v2y,
                v2z,
                pad_mins[ci, 0],
                pad_mins[ci, 1],
                pad_mins[ci, 2],
                pad_maxs[ci, 0],
                pad_maxs[ci, 1],
                pad_maxs[ci, 2],
            ):
                pad_counts[ci] += 1
                if _tri_intersects_aabb(
                    v0x,
                    v0y,
                    v0z,
                    v1x,
                    v1y,
                    v1z,
                    v2x,
                    v2y,
                    v2z,
                    roi_mins[ci, 0],
                    roi_mins[ci, 1],
                    roi_mins[ci, 2],
                    roi_maxs[ci, 0],
                    roi_maxs[ci, 1],
                    roi_maxs[ci, 2],
                ):
                    roi_counts[ci] += 1

    roi_offsets = np.zeros(m + 1, dtype=np.int64)
    pad_offsets = np.zeros(m + 1, dtype=np.int64)
    for ci in range(m):
        roi_offsets[ci + 1] = roi_offsets[ci] + roi_counts[ci]
        pad_offsets[ci + 1] = pad_offsets[ci] + pad_counts[ci]

    roi_indices = np.empty(roi_offsets[m], dtype=np.int64)
    pad_indices = np.empty(pad_offsets[m], dtype=np.int64)
    roi_pos = roi_offsets[:-1].copy()
    pad_pos = pad_offsets[:-1].copy()

    if pad_offsets[m] == 0:
        return roi_offsets, roi_indices, pad_offsets, pad_indices

    for fi in range(n_faces):
        i0 = faces[fi, 0]
        i1 = faces[fi, 1]
        i2 = faces[fi, 2]
        v0x = vertices[i0, 0]
        v0y = vertices[i0, 1]
        v0z = vertices[i0, 2]
        v1x = vertices[i1, 0]
        v1y = vertices[i1, 1]
        v1z = vertices[i1, 2]
        v2x = vertices[i2, 0]
        v2y = vertices[i2, 1]
        v2z = vertices[i2, 2]
        if not (
            np.isnan(v0x)
            or np.isnan(v0y)
            or np.isnan(v0z)
            or np.isnan(v1x)
            or np.isnan(v1y)
            or np.isnan(v1z)
            or np.isnan(v2x)
            or np.isnan(v2y)
            or np.isnan(v2z)
        ):
            if (
                max(v0x, v1x, v2x) < u_min0
                or min(v0x, v1x, v2x) > u_max0
                or max(v0y, v1y, v2y) < u_min1
                or min(v0y, v1y, v2y) > u_max1
                or max(v0z, v1z, v2z) < u_min2
                or min(v0z, v1z, v2z) > u_max2
            ):
                continue
        for ci in range(m):
            if _tri_intersects_aabb(
                v0x,
                v0y,
                v0z,
                v1x,
                v1y,
                v1z,
                v2x,
                v2y,
                v2z,
                pad_mins[ci, 0],
                pad_mins[ci, 1],
                pad_mins[ci, 2],
                pad_maxs[ci, 0],
                pad_maxs[ci, 1],
                pad_maxs[ci, 2],
            ):
                p = pad_pos[ci]
                pad_indices[p] = fi
                pad_pos[ci] = p + 1
                if _tri_intersects_aabb(
                    v0x,
                    v0y,
                    v0z,
                    v1x,
                    v1y,
                    v1z,
                    v2x,
                    v2y,
                    v2z,
                    roi_mins[ci, 0],
                    roi_mins[ci, 1],
                    roi_mins[ci, 2],
                    roi_maxs[ci, 0],
                    roi_maxs[ci, 1],
                    roi_maxs[ci, 2],
                ):
                    r = roi_pos[ci]
                    roi_indices[r] = fi
                    roi_pos[ci] = r + 1

    return roi_offsets, roi_indices, pad_offsets, pad_indices


def _plan_region_grid(
    box_min: np.ndarray,
    box_max: np.ndarray,
    *,
    local_voxel: float,
    overlap_voxels: int,
    closing_radius_voxels: int,
    max_active_voxels: int,
    max_region_extent: float,
) -> tuple[dict[str, Any] | None, tuple[np.ndarray, np.ndarray, int, int, int, int] | None]:
    """Validate region extent and voxel budget and return aligned grid bounds."""
    extent = box_max - box_min
    if not np.all(np.isfinite(extent)) or not np.isfinite(local_voxel) or local_voxel <= 0.0:
        return (
            {
                "status": "skipped",
                "reason": "budget_exhausted_voxels",
                "required_voxels": None,
                "max_active_voxels": max_active_voxels,
            },
            None,
        )
    max_side = float(np.max(extent)) if len(extent) else 0.0
    if max_side > max_region_extent:
        return (
            {
                "status": "skipped",
                "reason": "budget_exhausted_extent",
                "max_side": max_side,
                "max_region_extent": max_region_extent,
            },
            None,
        )

    pad_voxels = max(2, int(overlap_voxels) + max(0, int(closing_radius_voxels)))
    pad = pad_voxels * local_voxel
    # Align origin to exact multiples of local_voxel for Open3D VoxelBlockGrid index parity.
    origin = np.floor((box_min - pad) / local_voxel) * local_voxel
    grid_hi = np.ceil((box_max + pad) / local_voxel) * local_voxel
    raw_dims = np.rint((grid_hi - origin) / local_voxel) + 1.0
    if (
        not np.all(np.isfinite(origin))
        or not np.all(np.isfinite(grid_hi))
        or not np.all(np.isfinite(raw_dims))
    ):
        return (
            {
                "status": "skipped",
                "reason": "budget_exhausted_voxels",
                "required_voxels": None,
                "max_active_voxels": max_active_voxels,
            },
            None,
        )
    if np.any(raw_dims > max_active_voxels):
        req_voxels: int | None = None
        if np.all(raw_dims <= 1e12):
            rx, ry, rz = (max(3, int(v)) for v in raw_dims)
            req_voxels = rx * ry * rz
        return (
            {
                "status": "skipped",
                "reason": "budget_exhausted_voxels",
                "required_voxels": req_voxels,
                "max_active_voxels": max_active_voxels,
            },
            None,
        )
    nx, ny, nz = (max(3, int(v)) for v in raw_dims)
    total_voxels = nx * ny * nz
    if total_voxels > max_active_voxels:
        return (
            {
                "status": "skipped",
                "reason": "budget_exhausted_voxels",
                "required_voxels": total_voxels,
                "max_active_voxels": max_active_voxels,
            },
            None,
        )
    return None, (origin, grid_hi, nx, ny, nz, total_voxels)


def _batch_faces_in_aabbs(
    vertices: np.ndarray,
    faces: np.ndarray,
    candidates: list[dict[str, Any]],
    pad_world: float,
    *,
    local_voxel: float,
    overlap_voxels: int,
    closing_radius_voxels: int,
    max_active_voxels: int,
    max_region_extent: float,
) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    """Extract ROI and padded face indices for all eligible non-component candidates in one pass."""
    if not len(faces) or not candidates:
        return {}
    eligible_idx: list[int] = []
    roi_min_list: list[np.ndarray] = []
    roi_max_list: list[np.ndarray] = []
    for idx, cand in enumerate(candidates):
        if cand.get("kind") == "component" or cand.get("missing", False):
            continue
        if "min" not in cand or "max" not in cand:
            continue
        bmin = np.asarray(cand["min"], dtype=np.float64)
        bmax = np.asarray(cand["max"], dtype=np.float64)
        if bmin.shape != (3,) or bmax.shape != (3,):
            continue
        budget_skip, _ = _plan_region_grid(
            bmin,
            bmax,
            local_voxel=local_voxel,
            overlap_voxels=overlap_voxels,
            closing_radius_voxels=closing_radius_voxels,
            max_active_voxels=max_active_voxels,
            max_region_extent=max_region_extent,
        )
        if budget_skip is not None:
            continue
        eligible_idx.append(idx)
        roi_min_list.append(bmin)
        roi_max_list.append(bmax)
    if not eligible_idx:
        return {}
    roi_mins = np.ascontiguousarray(np.stack(roi_min_list, axis=0), dtype=np.float64)
    roi_maxs = np.ascontiguousarray(np.stack(roi_max_list, axis=0), dtype=np.float64)
    pad_mins = np.ascontiguousarray(roi_mins - pad_world, dtype=np.float64)
    pad_maxs = np.ascontiguousarray(roi_maxs + pad_world, dtype=np.float64)
    roi_offsets, roi_indices, pad_offsets, pad_indices = _batch_faces_in_aabbs_numba(
        np.ascontiguousarray(vertices, dtype=np.float64),
        np.ascontiguousarray(faces, dtype=np.int64),
        roi_mins,
        roi_maxs,
        pad_mins,
        pad_maxs,
    )
    out: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for pos, cand_idx in enumerate(eligible_idx):
        out[cand_idx] = (
            roi_indices[roi_offsets[pos] : roi_offsets[pos + 1]],
            pad_indices[pad_offsets[pos] : pad_offsets[pos + 1]],
        )
    return out


def _signed_volume(vertices: np.ndarray, faces: np.ndarray) -> float:
    if not len(faces):
        return 0.0
    v0 = vertices[faces[:, 0]]
    v1 = vertices[faces[:, 1]]
    v2 = vertices[faces[:, 2]]
    return float(np.sum(np.einsum("ij,ij->i", v0, np.cross(v1, v2))) / 6.0)


def _keep_exterior_shell(
    vertices: np.ndarray, faces: np.ndarray
) -> tuple[np.ndarray, np.ndarray, int]:
    """Keep the largest outer connected shell and remove enclosed internal shells."""
    if not len(faces):
        return vertices, faces, 0
    labels, comp_count = _sorted_component_labels(faces, len(vertices))
    if comp_count <= 1:
        return vertices, faces, 0
    # Prefer the component with the largest bounding-box diagonal (ties broken by face count).
    best_cid = 0
    best_score = (-1.0, -1)
    for cid in range(comp_count):
        f_sub = faces[labels == cid]
        pts = vertices[np.unique(f_sub.ravel())]
        diag = float(np.linalg.norm(pts.max(axis=0) - pts.min(axis=0)))
        score = (diag, int(len(f_sub)))
        if score > best_score:
            best_score = score
            best_cid = cid
    keep_mask = labels == best_cid
    removed = int(np.count_nonzero(~keep_mask))
    kept_v, kept_f = _compact_mesh(vertices, faces[keep_mask])
    return kept_v, kept_f, removed


@njit(cache=True, nogil=True)
def _merge_boxes_numba(
    bmins: np.ndarray,
    bmaxs: np.ndarray,
    src_ids: np.ndarray,
    merge_margin: float,
    mixed_id: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Greedily merge overlapping defect boxes with exact order and expansion parity."""
    n = len(bmins)
    m_min = np.empty((n, 3), dtype=np.float64)
    m_max = np.empty((n, 3), dtype=np.float64)
    m_src = np.empty(n, dtype=np.int64)
    n_min = np.empty((n, 3), dtype=np.float64)
    n_max = np.empty((n, 3), dtype=np.float64)
    n_src = np.empty(n, dtype=np.int64)
    m_count = 0

    for i in range(n):
        cmin0 = bmins[i, 0]
        cmin1 = bmins[i, 1]
        cmin2 = bmins[i, 2]
        cmax0 = bmaxs[i, 0]
        cmax1 = bmaxs[i, 1]
        cmax2 = bmaxs[i, 2]
        csrc = src_ids[i]
        changed = True
        while changed:
            changed = False
            next_count = 0
            for j in range(m_count):
                if (
                    cmax0 + merge_margin >= m_min[j, 0]
                    and cmin0 - merge_margin <= m_max[j, 0]
                    and cmax1 + merge_margin >= m_min[j, 1]
                    and cmin1 - merge_margin <= m_max[j, 1]
                    and cmax2 + merge_margin >= m_min[j, 2]
                    and cmin2 - merge_margin <= m_max[j, 2]
                ):
                    if m_min[j, 0] < cmin0:
                        cmin0 = m_min[j, 0]
                    if m_min[j, 1] < cmin1:
                        cmin1 = m_min[j, 1]
                    if m_min[j, 2] < cmin2:
                        cmin2 = m_min[j, 2]
                    if m_max[j, 0] > cmax0:
                        cmax0 = m_max[j, 0]
                    if m_max[j, 1] > cmax1:
                        cmax1 = m_max[j, 1]
                    if m_max[j, 2] > cmax2:
                        cmax2 = m_max[j, 2]
                    if m_src[j] != csrc:
                        csrc = mixed_id
                    changed = True
                else:
                    n_min[next_count, 0] = m_min[j, 0]
                    n_min[next_count, 1] = m_min[j, 1]
                    n_min[next_count, 2] = m_min[j, 2]
                    n_max[next_count, 0] = m_max[j, 0]
                    n_max[next_count, 1] = m_max[j, 1]
                    n_max[next_count, 2] = m_max[j, 2]
                    n_src[next_count] = m_src[j]
                    next_count += 1
            m_min, n_min = n_min, m_min
            m_max, n_max = n_max, m_max
            m_src, n_src = n_src, m_src
            m_count = next_count
        m_min[m_count, 0] = cmin0
        m_min[m_count, 1] = cmin1
        m_min[m_count, 2] = cmin2
        m_max[m_count, 0] = cmax0
        m_max[m_count, 1] = cmax1
        m_max[m_count, 2] = cmax2
        m_src[m_count] = csrc
        m_count += 1

    return m_min[:m_count].copy(), m_max[:m_count].copy(), m_src[:m_count].copy()


def _merge_boxes(
    boxes: list[tuple[np.ndarray, np.ndarray, str]],
    merge_margin: float,
) -> list[tuple[np.ndarray, np.ndarray, str]]:
    """Greedily merge overlapping defect boxes within merge_margin."""
    if not boxes:
        return []
    n = len(boxes)
    bmins = np.empty((n, 3), dtype=np.float64)
    bmaxs = np.empty((n, 3), dtype=np.float64)
    src_ids = np.empty(n, dtype=np.int64)
    id_to_src = ["mixed_defects"]
    src_to_id = {"mixed_defects": 0}
    for i, (bmin, bmax, src) in enumerate(boxes):
        bmins[i] = bmin
        bmaxs[i] = bmax
        sid = src_to_id.get(src)
        if sid is None:
            sid = len(id_to_src)
            src_to_id[src] = sid
            id_to_src.append(src)
        src_ids[i] = sid

    out_min, out_max, out_src = _merge_boxes_numba(bmins, bmaxs, src_ids, float(merge_margin), 0)
    return [
        (out_min[i].copy(), out_max[i].copy(), id_to_src[int(out_src[i])])
        for i in range(len(out_min))
    ]


def _cluster_defect_points(
    points: list[np.ndarray],
    src: str,
    pad: float,
    cell_size: float,
    max_clusters: int = _MAX_DEFECT_CLUSTERS_PER_TYPE,
) -> tuple[list[tuple[np.ndarray, np.ndarray, str]], int]:
    """Spatially deduplicate defect locations before applying the per-type cluster cap."""
    clusters: dict[tuple[int, int, int], tuple[np.ndarray, np.ndarray]] = {}
    omitted = 0
    inv_cell = 1.0 / max(cell_size, 1e-12)
    for raw_pt in points:
        pt = np.asarray(raw_pt, dtype=np.float64)
        if pt.shape != (3,) or not np.all(np.isfinite(pt)):
            continue
        cell = (
            int(np.floor(pt[0] * inv_cell)),
            int(np.floor(pt[1] * inv_cell)),
            int(np.floor(pt[2] * inv_cell)),
        )
        existing = clusters.get(cell)
        if existing is not None:
            np.minimum(existing[0], pt, out=existing[0])
            np.maximum(existing[1], pt, out=existing[1])
        elif len(clusters) < max_clusters:
            clusters[cell] = (pt.copy(), pt.copy())
        else:
            omitted += 1
    boxes = [(cmin - pad, cmax + pad, src) for cmin, cmax in clusters.values()]
    return boxes, omitted


def propose_shrinkwrap_candidates(
    mesh: trimesh.Trimesh,
    settings: dict[str, Any] | None = None,
    *,
    voxel_size: float = 0.03,
    source_origin: np.ndarray | None = None,
) -> dict[str, Any]:
    """Select explicit regions/components and optionally propose candidates from #266 defects."""
    cfg = _resolve_settings(settings)
    vertices = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    local_voxel = float(voxel_size) * float(cfg["voxel_size_scale"])
    pad = max(1, int(cfg["overlap_voxels"])) * local_voxel
    origin_vec = (
        np.asarray(source_origin, dtype=np.float64).reshape(3)
        if source_origin is not None
        else None
    )

    candidates: list[dict[str, Any]] = []
    for idx, region in enumerate(cfg.get("regions") or []):
        bmin = np.asarray(region["min"], dtype=np.float64)
        bmax = np.asarray(region["max"], dtype=np.float64)
        if origin_vec is not None:
            bmin = bmin - origin_vec
            bmax = bmax - origin_vec
        candidates.append(
            {
                "id": f"region_{idx}",
                "kind": "explicit_region",
                "source": "explicit_region",
                "min": bmin,
                "max": bmax,
            }
        )

    component_ids = [int(c) for c in (cfg.get("component_ids") or [])]
    if component_ids and len(faces):
        comp_labels, comp_count = _sorted_component_labels(faces, len(vertices))
        for cid in component_ids:
            if cid < 0 or cid >= comp_count:
                candidates.append(
                    {
                        "id": f"component_{cid}",
                        "kind": "component",
                        "source": "explicit_component",
                        "component_id": cid,
                        "missing": True,
                        "min": np.zeros(3, dtype=np.float64),
                        "max": np.zeros(3, dtype=np.float64),
                    }
                )
                continue
            comp_faces = faces[comp_labels == cid]
            comp_verts = vertices[np.unique(comp_faces.ravel())]
            candidates.append(
                {
                    "id": f"component_{cid}",
                    "kind": "component",
                    "source": "explicit_component",
                    "component_id": cid,
                    "missing": False,
                    "min": comp_verts.min(axis=0),
                    "max": comp_verts.max(axis=0),
                }
            )

    topo_report: dict[str, Any] | None = None
    omitted_defects: dict[str, int] = {}
    if cfg.get("auto_propose_candidates", True) and len(faces):
        topo_report = validate_mesh_topology(
            mesh,
            voxel_size=voxel_size,
            settings={
                "check_self_intersections": True,
                "check_t_junctions": True,
                "max_reported_locations": 128,
            },
            return_details=True,
        )
        details = topo_report.get("_details", {})
        raw_boxes: list[tuple[np.ndarray, np.ndarray, str]] = []

        max_loop_edges = int(cfg["max_candidate_loop_edges"])
        max_loop_diam = float(cfg["max_candidate_loop_diameter"])
        if topo_report["counts"]["degenerate_faces"] == 0 and "boundary_loops" in details:
            loops = details["boundary_loops"]
        else:
            loops = _boundary_loops(faces)
        for loop in loops:
            if 3 <= len(loop) <= max_loop_edges:
                pts = vertices[np.asarray(loop, dtype=np.int64)]
                bmin = pts.min(axis=0)
                bmax = pts.max(axis=0)
                diam = float(np.linalg.norm(bmax - bmin))
                if diam <= max_loop_diam:
                    raw_boxes.append((bmin - local_voxel, bmax + local_voxel, "boundary_loop"))

        cell_size = max(pad, local_voxel, 1e-12)
        face_centers = details.get("face_centers")
        defect_groups: list[tuple[str, list[np.ndarray]]] = [
            (
                "non_manifold_edge",
                [
                    0.5 * (vertices[u] + vertices[v])
                    for u, v, _ in details.get("non_manifold_edges", [])
                ],
            ),
        ]
        if face_centers is not None and len(face_centers):
            defect_groups.append(
                (
                    "self_intersection",
                    [
                        0.5 * (face_centers[fa] + face_centers[fb])
                        for fa, fb in details.get("self_intersection_pairs", [])
                    ],
                )
            )
            defect_groups.append(
                (
                    "duplicate_face",
                    [face_centers[int(dfid)] for dfid in details.get("duplicate_face_ids", [])],
                )
            )
        defect_groups.append(
            (
                "t_junction",
                [
                    np.asarray(tj["point"], dtype=np.float64)
                    for tj in details.get("t_junctions", [])
                ],
            )
        )

        for src, pts in defect_groups:
            if not pts:
                continue
            clustered, omitted = _cluster_defect_points(pts, src, pad, cell_size)
            raw_boxes.extend(clustered)
            if omitted > 0:
                omitted_defects[src] = omitted

        if raw_boxes:
            merged_boxes = _merge_boxes(raw_boxes, merge_margin=local_voxel)
            for idx, (bmin, bmax, src) in enumerate(merged_boxes):
                candidates.append(
                    {
                        "id": f"auto_{idx}",
                        "kind": "auto_region",
                        "source": src,
                        "min": bmin,
                        "max": bmax,
                    }
                )

    max_regions = int(cfg["max_regions"])
    proposed_total = len(candidates)
    selected = candidates[:max_regions]
    omitted_defect_count = int(sum(omitted_defects.values()))
    incomplete = omitted_defect_count > 0
    return {
        "candidates": selected,
        "proposed_total": proposed_total,
        "truncated": (proposed_total > max_regions) or incomplete,
        "incomplete": incomplete,
        "omitted_defects": omitted_defects,
        "omitted_defect_count": omitted_defect_count,
        "topology_report": {
            "is_valid_open_manifold": topo_report["is_valid_open_manifold"],
            "counts": topo_report["counts"],
        }
        if topo_report is not None
        else None,
    }


def _morphological_closing_ball(radius: int) -> np.ndarray:
    r = max(1, int(radius))
    ax = np.arange(-r, r + 1, dtype=np.int32)
    gx, gy, gz = np.meshgrid(ax, ax, ax, indexing="ij")
    return (gx * gx + gy * gy + gz * gz) <= (r * r)


def _extract_vbg_mesh(
    sdf: np.ndarray,
    origin: np.ndarray,
    local_voxel: float,
    trunc_voxels: float = 3.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract zero-isosurface using Open3D sparse VoxelBlockGrid Marching Cubes."""
    trunc = max(2.0 * local_voxel, float(trunc_voxels) * local_voxel)
    narrow_idx = np.argwhere(np.abs(sdf) <= trunc)
    if not len(narrow_idx):
        return np.empty((0, 3), dtype=np.float64), np.empty((0, 3), dtype=np.int64)

    pts = origin.reshape(1, 3) + narrow_idx.astype(np.float64) * local_voxel
    block_res = 8
    block_coords = np.unique(narrow_idx // block_res, axis=0)
    block_count = max(16, int(len(block_coords) * 2))

    vbg = o3d.t.geometry.VoxelBlockGrid(
        attr_names=("tsdf", "weight"),
        attr_dtypes=(o3d.core.float32, o3d.core.float32),
        attr_channels=((1,), (1,)),
        voxel_size=float(local_voxel),
        block_resolution=block_res,
        block_count=block_count,
        device=o3d.core.Device("CPU:0"),
    )
    pcd = o3d.t.geometry.PointCloud(o3d.core.Tensor(pts.astype(np.float32), o3d.core.float32))
    unique_blocks = vbg.compute_unique_block_coordinates(pcd, 1.0)
    vbg.hashmap().activate(unique_blocks)
    buf_idx, _ = vbg.hashmap().find(unique_blocks)
    vox_coords, flat_idx = vbg.voxel_coordinates_and_flattened_indices(buf_idx)

    vc = vox_coords.numpy().astype(np.float64)
    grid_ijk = np.rint((vc - origin.reshape(1, 3)) / local_voxel).astype(np.int64)
    nx, ny, nz = sdf.shape
    in_bounds = (
        (grid_ijk[:, 0] >= 0)
        & (grid_ijk[:, 0] < nx)
        & (grid_ijk[:, 1] >= 0)
        & (grid_ijk[:, 1] < ny)
        & (grid_ijk[:, 2] >= 0)
        & (grid_ijk[:, 2] < nz)
    )
    tsdf_vals = np.full(len(grid_ijk), 1.0, dtype=np.float32)
    weight_vals = np.zeros(len(grid_ijk), dtype=np.float32)
    if np.any(in_bounds):
        ib = grid_ijk[in_bounds]
        s_vals = sdf[ib[:, 0], ib[:, 1], ib[:, 2]]
        tsdf_vals[in_bounds] = np.clip(s_vals / trunc, -1.0, 1.0).astype(np.float32)
        weight_vals[in_bounds] = 1.0

    vbg.attribute("tsdf").reshape((-1,))[flat_idx] = o3d.core.Tensor(tsdf_vals, o3d.core.float32)
    vbg.attribute("weight").reshape((-1,))[flat_idx] = o3d.core.Tensor(
        weight_vals, o3d.core.float32
    )
    extracted = vbg.extract_triangle_mesh(weight_threshold=0.5)
    if len(extracted.triangle.indices) == 0:
        return np.empty((0, 3), dtype=np.float64), np.empty((0, 3), dtype=np.int64)
    verts = extracted.vertex.positions.numpy().astype(np.float64)
    tris = extracted.triangle.indices.numpy().astype(np.int64)
    return _clean_extracted_faces(verts, tris)


def _evaluate_region_field(
    local_vertices: np.ndarray,
    local_faces: np.ndarray,
    box_min: np.ndarray,
    box_max: np.ndarray,
    *,
    local_voxel: float,
    overlap_voxels: int,
    closing_radius_voxels: int,
    method: str,
    sign_rule: str,
    min_sign_agreement: float,
    max_active_voxels: int,
    max_region_extent: float,
    remove_internal_faces: bool,
) -> dict[str, Any]:
    """Build local sparse occupancy/SDF field, compare sign rules, and extract mesh."""
    budget_skip, grid_plan = _plan_region_grid(
        box_min,
        box_max,
        local_voxel=local_voxel,
        overlap_voxels=overlap_voxels,
        closing_radius_voxels=closing_radius_voxels,
        max_active_voxels=max_active_voxels,
        max_region_extent=max_region_extent,
    )
    if budget_skip is not None or grid_plan is None:
        assert budget_skip is not None
        return budget_skip
    origin, _grid_hi, nx, ny, nz, total_voxels = grid_plan

    xs = origin[0] + np.arange(nx, dtype=np.float32) * np.float32(local_voxel)
    ys = origin[1] + np.arange(ny, dtype=np.float32) * np.float32(local_voxel)
    zs = origin[2] + np.arange(nz, dtype=np.float32) * np.float32(local_voxel)
    gx, gy, gz = np.meshgrid(xs, ys, zs, indexing="ij")
    query_pts = np.stack((gx, gy, gz), axis=-1).reshape(-1, 3)

    scene = _build_raycasting_scene(local_vertices, local_faces)
    q_tensor = o3d.core.Tensor(np.ascontiguousarray(query_pts), dtype=o3d.core.Dtype.Float32)
    unsigned_dist = scene.compute_distance(q_tensor).numpy().reshape(nx, ny, nz).astype(np.float64)

    surface_occ = unsigned_dist <= (0.75 * local_voxel)
    if not np.any(surface_occ):
        return {"status": "skipped", "reason": "empty_local_voxelization"}

    if closing_radius_voxels > 0:
        ball = _morphological_closing_ball(closing_radius_voxels)
        # Volumetric shrinkwrap closing: dilate thin shell to seal gaps, flood-fill
        # exterior around the dilated shell, then erode the *solid* volume back so
        # thin bridged caps are not punched back open by standard binary_closing.
        dilated_occ = ndimage.binary_dilation(surface_occ, structure=ball)
        free_dilated = ~dilated_occ
        labeled_dil, _ = ndimage.label(free_dilated)
        border_labels_dil = np.unique(
            np.concatenate(
                (
                    labeled_dil[0, :, :].ravel(),
                    labeled_dil[-1, :, :].ravel(),
                    labeled_dil[:, 0, :].ravel(),
                    labeled_dil[:, -1, :].ravel(),
                    labeled_dil[:, :, 0].ravel(),
                    labeled_dil[:, :, -1].ravel(),
                )
            )
        )
        border_labels_dil = border_labels_dil[border_labels_dil != 0]
        exterior_dilated = (
            np.isin(labeled_dil, border_labels_dil)
            if len(border_labels_dil)
            else np.zeros_like(free_dilated)
        )
        solid_dilated = ~exterior_dilated
        solid = ndimage.binary_erosion(solid_dilated, structure=ball)
        closed_occ = surface_occ | (solid & (~surface_occ))
        exterior = ~solid
    else:
        closed_occ = surface_occ.copy()
        free_mask = ~closed_occ
        labeled, _ = ndimage.label(free_mask)
        border_labels = np.unique(
            np.concatenate(
                (
                    labeled[0, :, :].ravel(),
                    labeled[-1, :, :].ravel(),
                    labeled[:, 0, :].ravel(),
                    labeled[:, -1, :].ravel(),
                    labeled[:, :, 0].ravel(),
                    labeled[:, :, -1].ravel(),
                )
            )
        )
        border_labels = border_labels[border_labels != 0]
        exterior = (
            np.isin(labeled, border_labels) if len(border_labels) else np.zeros_like(free_mask)
        )
    interior_flood = ~exterior
    interior_core = interior_flood & (~surface_occ)

    # Compare sign rules on the narrow band around the surface using band-sized buffers only.
    band_mask = (~surface_occ) & (unsigned_dist <= 2.5 * local_voxel)
    band_indices = np.flatnonzero(band_mask.ravel())
    normal_interior_count = 0
    raycast_interior_count = 0
    flood_vs_normal_agreement = 1.0
    flood_vs_raycast_agreement = 1.0
    normal_inside: np.ndarray | None = None
    ray_inside: np.ndarray | None = None
    has_interior_core = int(np.count_nonzero(interior_core)) > 0

    if sign_rule in {"consensus", "flood_fill"} and not has_interior_core:
        return {
            "status": "skipped",
            "reason": "ambiguous_sign_open_sheet",
            "sign_comparison": {
                "rule_requested": sign_rule,
                "voxel_count": total_voxels,
                "surface_voxels": int(np.count_nonzero(surface_occ)),
                "closed_voxels": int(np.count_nonzero(closed_occ)),
                "interior_core_voxels": 0,
                "band_voxels": int(len(band_indices)),
                "normal_interior_voxels": 0,
                "raycast_interior_voxels": 0,
                "flood_vs_normal_agreement": 1.0,
                "flood_vs_raycast_agreement": 1.0,
            },
        }

    if len(band_indices):
        band_pts = query_pts[band_indices]
        b_tensor = o3d.core.Tensor(np.ascontiguousarray(band_pts), dtype=o3d.core.Dtype.Float32)
        closest = scene.compute_closest_points(b_tensor)
        c_pts = closest["points"].numpy().astype(np.float64)
        c_norms = closest["primitive_normals"].numpy().astype(np.float64)
        dots = np.sum((band_pts.astype(np.float64) - c_pts) * c_norms, axis=1)
        normal_inside = dots < 0.0
        normal_interior_count = int(np.count_nonzero(normal_inside))

        ray_occ = scene.compute_occupancy(b_tensor).numpy()
        ray_inside = ray_occ > 0.5
        raycast_interior_count = int(np.count_nonzero(ray_inside))

        flood_band = interior_flood.ravel()[band_indices]
        flood_vs_normal_agreement = float(np.mean(flood_band == normal_inside))
        flood_vs_raycast_agreement = float(np.mean(flood_band == ray_inside))

    sign_comparison = {
        "rule_requested": sign_rule,
        "voxel_count": total_voxels,
        "surface_voxels": int(np.count_nonzero(surface_occ)),
        "closed_voxels": int(np.count_nonzero(closed_occ)),
        "interior_core_voxels": int(np.count_nonzero(interior_core)),
        "band_voxels": int(len(band_indices)),
        "normal_interior_voxels": normal_interior_count,
        "raycast_interior_voxels": raycast_interior_count,
        "flood_vs_normal_agreement": flood_vs_normal_agreement,
        "flood_vs_raycast_agreement": flood_vs_raycast_agreement,
    }

    if sign_rule == "consensus" and len(band_indices):
        if flood_vs_normal_agreement < min_sign_agreement:
            return {
                "status": "skipped",
                "reason": "ambiguous_sign",
                "sign_comparison": sign_comparison,
            }

    if method == "occupancy_closing":
        dist_out = ndimage.distance_transform_edt(exterior) * local_voxel
        dist_in = ndimage.distance_transform_edt(~exterior) * local_voxel
        sdf = np.where(exterior, dist_out - 0.5 * local_voxel, -(dist_in - 0.5 * local_voxel))
    else:
        # local_sdf method
        if sign_rule == "normal":
            # Initialize off-band signs from the flood interior so interior voxels
            # beyond 2.5h (e.g., closing_radius_voxels=0) do not flip positive.
            sign_field = np.where(interior_flood, -1.0, 1.0)
            if normal_inside is not None:
                sign_field.ravel()[band_indices] = np.where(normal_inside, -1.0, 1.0)
            sign_field[closed_occ] = -1.0
            sdf = unsigned_dist * sign_field
        elif sign_rule == "raycast":
            sign_field = np.where(interior_flood, -1.0, 1.0)
            if ray_inside is not None:
                sign_field.ravel()[band_indices] = np.where(ray_inside, -1.0, 1.0)
            sign_field[closed_occ] = -1.0
            sdf = unsigned_dist * sign_field
        else:
            # flood_fill or consensus: exact unsigned distance on the exterior side
            # combined with strictly negative interior EDT so internal faces/septa
            # inside the solid cannot touch zero and create pinch vertices or cavities.
            dist_in = ndimage.distance_transform_edt(~exterior) * local_voxel
            sdf = np.where(
                exterior,
                unsigned_dist,
                -np.maximum(dist_in, 0.5 * local_voxel),
            )
            if closing_radius_voxels > 0:
                closed_boundary = closed_occ & (~surface_occ)
                if np.any(closed_boundary):
                    sdf = np.where(closed_boundary, -0.5 * local_voxel, sdf)

    active_voxels = int(np.count_nonzero(np.abs(sdf) <= 3.0 * local_voxel))
    if active_voxels == 0:
        return {
            "status": "skipped",
            "reason": "no_active_isosurface_voxels",
            "sign_comparison": sign_comparison,
        }

    ext_v, ext_f = _extract_vbg_mesh(sdf, origin, local_voxel, trunc_voxels=3.0)
    if not len(ext_f):
        return {
            "status": "skipped",
            "reason": "empty_extraction",
            "sign_comparison": sign_comparison,
        }

    internal_faces_removed = 0
    if remove_internal_faces:
        ext_v, ext_f, internal_faces_removed = _keep_exterior_shell(ext_v, ext_f)

    # Ensure consistent outward winding on closed shells.
    if _signed_volume(ext_v, ext_f) < 0.0:
        ext_f = ext_f[:, [0, 2, 1]].copy()

    return {
        "status": "extracted",
        "vertices": ext_v,
        "faces": ext_f,
        "active_voxels": active_voxels,
        "grid_shape": [nx, ny, nz],
        "internal_faces_removed": internal_faces_removed,
        "sign_comparison": sign_comparison,
        "scene": scene,
    }


def _project_vertices_bounded(
    vertices: np.ndarray,
    faces: np.ndarray,
    scene: o3d.t.geometry.RaycastingScene,
    *,
    local_voxel: float,
    max_displacement: float,
) -> tuple[np.ndarray, float]:
    """Project reconstructed vertices near the original surface with clamped displacement.

    Reverts individual vertex shifts that would collapse an incident triangle to
    degenerate area so projection preserves watertight manifold topology.
    """
    if not len(vertices):
        return vertices, 0.0
    v_tensor = o3d.core.Tensor(
        np.ascontiguousarray(vertices, dtype=np.float32), dtype=o3d.core.Dtype.Float32
    )
    closest = scene.compute_closest_points(v_tensor)
    c_pts = closest["points"].numpy().astype(np.float64)
    delta = c_pts - vertices
    dist = np.linalg.norm(delta, axis=1)
    # Only snap vertices close to existing surface and cap shift to <= 0.5 * local_voxel
    # so projected vertices cannot fold adjacent Marching Cubes triangles across voxel cells.
    effective_cap = min(max_displacement, 0.5 * local_voxel)
    snap_mask = dist <= local_voxel
    out = vertices.copy()
    if np.any(snap_mask):
        d = dist[snap_mask]
        scale = np.minimum(1.0, effective_cap / np.maximum(d, 1e-12))
        shift = delta[snap_mask] * scale[:, None]
        out[snap_mask] = vertices[snap_mask] + shift

        # Guard against creating degenerate triangles on sharp creases/corners.
        if len(faces):
            area_floor = max(_DEGENERATE_AREA_EPS * 100.0, 1e-10)
            for _ in range(2):
                areas, _ = _face_geometry_arrays(out, faces)
                bad_faces = (~np.isfinite(areas)) | (areas <= area_floor)
                if not np.any(bad_faces):
                    break
                bad_verts = np.unique(faces[bad_faces].ravel())
                reverted = bad_verts[snap_mask[bad_verts]]
                if not len(reverted):
                    break
                out[reverted] = vertices[reverted]
                snap_mask[reverted] = False

    max_shift = float(np.max(np.linalg.norm(out - vertices, axis=1))) if len(vertices) else 0.0
    return out, max_shift


def _segments_intersect_aabb(
    origins: np.ndarray,
    ends: np.ndarray,
    box_lo: np.ndarray,
    box_hi: np.ndarray,
) -> np.ndarray:
    """Return boolean mask of line segments intersecting the axis-aligned box."""
    n = len(origins)
    if not n:
        return np.zeros(0, dtype=bool)
    delta = ends - origins
    tmin = np.zeros(n, dtype=np.float64)
    tmax = np.ones(n, dtype=np.float64)
    hit = np.ones(n, dtype=bool)
    for axis in range(3):
        o = origins[:, axis]
        d = delta[:, axis]
        parallel = np.abs(d) <= 1e-12
        if np.any(parallel):
            hit &= (~parallel) | ((o >= box_lo[axis]) & (o <= box_hi[axis]))
        moving = ~parallel
        if np.any(moving):
            inv_d = 1.0 / d[moving]
            t1 = (box_lo[axis] - o[moving]) * inv_d
            t2 = (box_hi[axis] - o[moving]) * inv_d
            lo_t = np.minimum(t1, t2)
            hi_t = np.maximum(t1, t2)
            tmin[moving] = np.maximum(tmin[moving], lo_t)
            tmax[moving] = np.minimum(tmax[moving], hi_t)
    return hit & (tmax >= tmin)


def _check_structural_veto(
    *,
    cfg: dict[str, Any],
    in_roi_sel: np.ndarray,
    face_count: int,
    protected_face_mask: np.ndarray | None,
    semantic_data: dict[str, Any] | None,
) -> str | None:
    """Return a veto reason if any face in the ROI is structurally protected."""
    if cfg.get("protect_structural", True):
        if protected_face_mask is not None and np.any(protected_face_mask[in_roi_sel]):
            return "protected_structure_mask"
        if semantic_data is not None and "labels" in semantic_data:
            labels = np.asarray(semantic_data["labels"])
            if len(labels) == face_count and np.any(labels[in_roi_sel] == _STAIRS_SEMANTIC_ID):
                return "protected_stair_semantic"
    return None


def _filter_local_free_space(
    box_lo: np.ndarray | None,
    box_hi: np.ndarray | None,
    free_space_points: np.ndarray | None,
    free_space_rays: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Filter finite free-space points and segments intersecting the given box."""
    local_fs_pts = np.empty((0, 3), dtype=np.float64)
    if (
        free_space_points is not None
        and len(free_space_points)
        and box_lo is not None
        and box_hi is not None
    ):
        fs_pts = np.asarray(free_space_points, dtype=np.float64)
        if fs_pts.ndim == 2 and fs_pts.shape[1] == 3:
            valid_pts = np.all(np.isfinite(fs_pts), axis=1)
            in_fs = valid_pts & np.all((fs_pts >= box_lo) & (fs_pts <= box_hi), axis=1)
            if np.any(in_fs):
                local_fs_pts = fs_pts[in_fs]

    local_ray_origins = np.empty((0, 3), dtype=np.float64)
    local_ray_unit_dirs = np.empty((0, 3), dtype=np.float64)
    local_ray_lengths = np.empty(0, dtype=np.float64)
    if (
        free_space_rays is not None
        and len(free_space_rays)
        and box_lo is not None
        and box_hi is not None
    ):
        segs = np.asarray(free_space_rays, dtype=np.float64)
        if segs.ndim == 3 and segs.shape[1:] == (2, 3):
            origins = segs[:, 0, :]
            ends = segs[:, 1, :]
            finite_r = np.all(np.isfinite(origins), axis=1) & np.all(np.isfinite(ends), axis=1)
            dirs = ends - origins
            lengths = np.linalg.norm(dirs, axis=1)
            valid_r = finite_r & (lengths > 1e-6)
            if np.any(valid_r):
                origins_v = origins[valid_r]
                ends_v = ends[valid_r]
                lengths_v = lengths[valid_r]
                in_box = _segments_intersect_aabb(origins_v, ends_v, box_lo, box_hi)
                if np.any(in_box):
                    local_ray_origins = origins_v[in_box]
                    local_ray_lengths = lengths_v[in_box]
                    local_ray_unit_dirs = (ends_v[in_box] - local_ray_origins) / local_ray_lengths[
                        :, None
                    ]
    return local_fs_pts, local_ray_origins, local_ray_unit_dirs, local_ray_lengths


def _check_unverified_large_opening(
    orig_local_faces: np.ndarray,
    orig_local_vertices: np.ndarray,
    *,
    cfg: dict[str, Any],
    local_voxel: float,
    evidence: dict[str, Any] | None,
) -> str | None:
    """Return veto reason if an unsupported boundary loop exceeds max_unverified_opening_diameter."""
    ev_positions = (
        np.asarray(evidence.get("positions", ()), dtype=np.float64)
        if evidence is not None
        else None
    )
    has_ev_positions = ev_positions is not None and ev_positions.ndim == 2 and len(ev_positions) > 0
    ev_tol = float(evidence.get("tolerance", 0.0)) if evidence is not None else 0.0
    max_unverified = float(cfg["max_unverified_opening_diameter"])
    for loop in _boundary_loops(orig_local_faces):
        if len(loop) >= 3:
            pts = orig_local_vertices[np.asarray(loop, dtype=np.int64)]
            diam = float(np.linalg.norm(pts.max(axis=0) - pts.min(axis=0)))
            if diam > max_unverified:
                supported = False
                if has_ev_positions and ev_positions is not None:
                    center = pts.mean(axis=0)
                    radius = max(ev_tol, local_voxel, 0.25 * diam)
                    in_box = np.all(
                        (ev_positions >= center - radius) & (ev_positions <= center + radius),
                        axis=1,
                    )
                    if np.any(in_box):
                        dists = np.linalg.norm(ev_positions[in_box] - center, axis=1)
                        supported = bool(np.any(dists <= radius))
                if not supported:
                    return f"unverified_large_opening:{diam:.3f}>{max_unverified:.3f}"
    return None


def _check_vetos(
    cand: dict[str, Any],
    cand_vertices: np.ndarray,
    cand_faces: np.ndarray,
    orig_scene: o3d.t.geometry.RaycastingScene,
    orig_local_faces: np.ndarray,
    orig_local_vertices: np.ndarray,
    *,
    cfg: dict[str, Any],
    local_voxel: float,
    in_roi_mask: np.ndarray,
    protected_face_mask: np.ndarray | None,
    semantic_data: dict[str, Any] | None,
    evidence: dict[str, Any] | None,
    free_space_points: np.ndarray | None,
    free_space_rays: np.ndarray | None,
) -> str | None:
    """Return a veto reason string if the candidate edit must be blocked, else None."""
    structural_veto = _check_structural_veto(
        cfg=cfg,
        in_roi_sel=in_roi_mask,
        face_count=len(in_roi_mask),
        protected_face_mask=protected_face_mask,
        semantic_data=semantic_data,
    )
    if structural_veto is not None:
        return structural_veto

    clearance = float(cfg["free_space_clearance"])
    has_cand_verts = len(cand_vertices) > 0
    box_lo = cand_vertices.min(axis=0) - clearance if has_cand_verts else None
    box_hi = cand_vertices.max(axis=0) + clearance if has_cand_verts else None

    local_fs_pts, local_ray_origins, local_ray_unit_dirs, local_ray_lengths = (
        _filter_local_free_space(box_lo, box_hi, free_space_points, free_space_rays)
    )

    has_free_space_evidence = (len(local_fs_pts) > 0) or (len(local_ray_lengths) > 0)
    if (
        cfg.get("conservative_without_evidence", True)
        and not has_free_space_evidence
        and cand["kind"] != "component"
    ):
        opening_veto = _check_unverified_large_opening(
            orig_local_faces,
            orig_local_vertices,
            cfg=cfg,
            local_voxel=local_voxel,
            evidence=evidence,
        )
        if opening_veto is not None:
            return opening_veto

    if has_free_space_evidence:
        tri_centers = cand_vertices[cand_faces].mean(axis=1).astype(np.float32)
        d_orig = orig_scene.compute_distance(
            o3d.core.Tensor(np.ascontiguousarray(tri_centers), dtype=o3d.core.Dtype.Float32)
        ).numpy()
        new_closure_mask = d_orig > max(0.5 * local_voxel, 0.5 * clearance)

        if len(local_fs_pts) and np.any(new_closure_mask):
            closure_scene = _build_raycasting_scene(cand_vertices, cand_faces[new_closure_mask])
            dists = closure_scene.compute_distance(
                o3d.core.Tensor(
                    np.ascontiguousarray(local_fs_pts, dtype=np.float32),
                    dtype=o3d.core.Dtype.Float32,
                )
            ).numpy()
            if float(np.min(dists)) < clearance:
                return f"free_space_violation:{float(np.min(dists)):.4f}<{clearance:.4f}"

        if len(local_ray_lengths) and np.any(new_closure_mask):
            rays = np.ascontiguousarray(
                np.concatenate((local_ray_origins, local_ray_unit_dirs), axis=1),
                dtype=np.float32,
            )
            ray_t = o3d.core.Tensor(rays, dtype=o3d.core.Dtype.Float32)
            cand_scene = _build_raycasting_scene(cand_vertices, cand_faces[new_closure_mask])
            t_cand = cand_scene.cast_rays(ray_t)["t_hit"].numpy().astype(np.float64)
            t_orig = orig_scene.cast_rays(ray_t)["t_hit"].numpy().astype(np.float64)
            blocked = (
                np.isfinite(t_cand)
                & (t_cand < local_ray_lengths - clearance)
                & ((~np.isfinite(t_orig)) | (t_cand + clearance < t_orig))
            )
            if np.any(blocked):
                return "free_space_ray_blocked"

    return None


def _clip_and_weld_roi_patch(
    outer_vertices: np.ndarray,
    outer_faces: np.ndarray,
    patch_vertices: np.ndarray,
    patch_faces: np.ndarray,
    box_min: np.ndarray,
    box_max: np.ndarray,
    weld_tol: float,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Keep outer_vertices/outer_faces unchanged and weld patch boundary vertices to the rim."""
    centers = patch_vertices[patch_faces].mean(axis=1)
    keep_patch = np.all((centers >= box_min) & (centers <= box_max), axis=1)
    if not np.any(keep_patch):
        return outer_vertices, outer_faces, 0
    pv, pf = _compact_mesh(patch_vertices, patch_faces[keep_patch])

    # Identify outer boundary vertices near the ROI cut rim without scanning the full mesh.
    rim_vert_ids: set[int] = set()
    if len(outer_faces):
        in_rim_box = np.all(
            (outer_vertices >= box_min - weld_tol) & (outer_vertices <= box_max + weld_tol),
            axis=1,
        )
        if np.any(in_rim_box):
            touch = (
                in_rim_box[outer_faces[:, 0]]
                | in_rim_box[outer_faces[:, 1]]
                | in_rim_box[outer_faces[:, 2]]
            )
            if np.any(touch):
                local_outer = outer_faces[touch]
                e0 = np.sort(local_outer[:, [0, 1]], axis=1)
                e1 = np.sort(local_outer[:, [1, 2]], axis=1)
                e2 = np.sort(local_outer[:, [2, 0]], axis=1)
                edges = np.vstack((e0, e1, e2)).astype(np.int64, copy=False)
                if len(outer_vertices) <= _UINT32_MAX:
                    keys = (edges[:, 0].astype(np.uint64) << np.uint64(32)) | edges[:, 1].astype(
                        np.uint64
                    )
                    order = np.argsort(keys, kind="quicksort")
                    keys_s = keys[order]
                    edges_s = edges[order]
                    starts = np.flatnonzero(np.r_[True, keys_s[1:] != keys_s[:-1]])
                    counts = np.diff(np.r_[starts, len(keys_s)])
                    boundary_edges = edges_s[starts[counts == 1]]
                else:
                    unique_edges, counts = np.unique(edges, axis=0, return_counts=True)
                    boundary_edges = unique_edges[counts == 1]
                if len(boundary_edges):
                    b_verts = np.unique(boundary_edges.ravel())
                    rim_vert_ids = {int(v) for v in b_verts if in_rim_box[v]}

    patch_loops = _boundary_loops(pf) if len(pf) else []
    patch_boundary_ids = sorted({int(v) for loop in patch_loops for v in loop})

    snapped = 0
    pv_offset = len(outer_vertices)
    remap = np.arange(len(pv), dtype=np.int64) + pv_offset
    if rim_vert_ids and patch_boundary_ids:
        rim_arr = np.asarray(sorted(rim_vert_ids), dtype=np.int64)
        tree = cKDTree(outer_vertices[rim_arr])
        pb_arr = np.asarray(patch_boundary_ids, dtype=np.int64)
        dists, nn = tree.query(pv[pb_arr])
        for i, pvid in enumerate(pb_arr):
            if float(dists[i]) <= weld_tol:
                remap[int(pvid)] = int(rim_arr[int(nn[i])])
                snapped += 1

    # Preserve outer vertices strictly in place (indices 0..len(outer_vertices)-1).
    merged_v = np.vstack((outer_vertices, pv))
    remapped_pf = remap[pf]
    # Drop degenerate triangles created by snapping.
    valid_pf = (
        (remapped_pf[:, 0] != remapped_pf[:, 1])
        & (remapped_pf[:, 1] != remapped_pf[:, 2])
        & (remapped_pf[:, 2] != remapped_pf[:, 0])
    )
    merged_f = (
        np.vstack((outer_faces, remapped_pf[valid_pf])) if np.any(valid_pf) else outer_faces.copy()
    )
    # Remove any now-unreferenced vertices from pv only, preserving outer indices intact.
    used_pv = np.zeros(len(pv), dtype=bool)
    if np.any(valid_pf):
        rpf = remapped_pf[valid_pf].ravel()
        pv_refs = rpf[rpf >= pv_offset] - pv_offset
        used_pv[pv_refs] = True
    pv_compact_remap = np.cumsum(used_pv, dtype=np.int64) - 1 + pv_offset
    full_remap = np.arange(len(merged_v), dtype=np.int64)
    full_remap[pv_offset:] = np.where(used_pv, pv_compact_remap, -1)
    out_v = np.vstack((outer_vertices, pv[used_pv])) if np.any(used_pv) else outer_vertices.copy()
    out_f = full_remap[merged_f]
    return out_v, out_f, snapped


def _boxes_overlap(
    a_min: np.ndarray, a_max: np.ndarray, b_min: np.ndarray, b_max: np.ndarray
) -> bool:
    return bool(np.all((a_max >= b_min) & (a_min <= b_max)))


def _evaluate_candidate_on_snapshot(
    cand: dict[str, Any],
    work_v: np.ndarray,
    work_f: np.ndarray,
    *,
    orig_comp_labels: np.ndarray | None,
    cfg: dict[str, Any],
    voxel_size: float,
    local_voxel: float,
    overlap_voxels: int,
    closing_radius: int,
    method: str,
    sign_rule: str,
    max_displacement: float,
    max_surface_error: float,
    weld_tol: float,
    evidence: dict[str, Any] | None,
    semantic_data: dict[str, Any] | None,
    protected_face_mask: np.ndarray | None,
    free_space_points: np.ndarray | None,
    free_space_rays: np.ndarray | None,
    shift_fn,
    precomputed_roi_ids: np.ndarray | None = None,
    precomputed_local_ids: np.ndarray | None = None,
) -> dict[str, Any]:
    """Evaluate a single candidate ROI read-only against the given mesh snapshot."""
    t0 = time.perf_counter()
    cid_label = str(cand["id"])
    box_min = np.asarray(cand["min"], dtype=np.float64)
    box_max = np.asarray(cand["max"], dtype=np.float64)
    pad_world = max(2, overlap_voxels + closing_radius) * local_voxel
    max_active_voxels = int(cfg["max_active_voxels"])
    max_region_extent = float(cfg["max_region_extent"])

    def _precheck_result(
        status: str, reason: str, extra: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        entry: dict[str, Any] = {
            "id": cid_label,
            "kind": cand["kind"],
            "source": cand["source"],
            "status": status,
            "reason": reason,
            "precheck_rejected": True,
        }
        if extra is not None:
            entry.update(extra)
        return {
            "entry": entry,
            "status": status,
            "precheck_rejected": True,
            "box_min": box_min,
            "box_max": box_max,
            "pad_world": pad_world,
            "elapsed": time.perf_counter() - t0,
        }

    # 1. Missing explicit component.
    if cand.get("missing", False):
        return _precheck_result("skipped", "component_not_found")

    # 2. Region budget check before AABB extraction or mesh compacting for non-components.
    budget_skip, grid_plan = _plan_region_grid(
        box_min,
        box_max,
        local_voxel=local_voxel,
        overlap_voxels=overlap_voxels,
        closing_radius_voxels=closing_radius,
        max_active_voxels=max_active_voxels,
        max_region_extent=max_region_extent,
    )
    if cand["kind"] != "component" and budget_skip is not None:
        extra: dict[str, Any] = {"min": shift_fn(box_min), "max": shift_fn(box_max)}
        for extra_k in (
            "max_side",
            "max_region_extent",
            "required_voxels",
            "max_active_voxels",
        ):
            if extra_k in budget_skip:
                extra[extra_k] = budget_skip[extra_k]
        return _precheck_result("skipped", str(budget_skip["reason"]), extra)

    # 3. Extract ROI/local face selection (empty check).
    in_roi_ids: np.ndarray | None = None
    in_roi_mask: np.ndarray | None = None
    local_ids: np.ndarray | None = None
    local_mask: np.ndarray | None = None
    if cand["kind"] == "component":
        assert orig_comp_labels is not None
        in_roi_mask = orig_comp_labels == int(cand["component_id"])
        if not np.any(in_roi_mask):
            return _precheck_result("skipped", "empty_component")
        if budget_skip is not None:
            extra = {"min": shift_fn(box_min), "max": shift_fn(box_max)}
            for extra_k in (
                "max_side",
                "max_region_extent",
                "required_voxels",
                "max_active_voxels",
            ):
                if extra_k in budget_skip:
                    extra[extra_k] = budget_skip[extra_k]
            return _precheck_result("skipped", str(budget_skip["reason"]), extra)
        local_mask = in_roi_mask
        in_roi_sel: np.ndarray = in_roi_mask
    else:
        if precomputed_roi_ids is not None and precomputed_local_ids is not None:
            in_roi_ids = precomputed_roi_ids
            if not len(in_roi_ids):
                return _precheck_result("skipped", "empty_region")
            local_ids = precomputed_local_ids
            in_roi_sel = in_roi_ids
        else:
            in_roi_mask = _faces_in_aabb(work_v, work_f, box_min, box_max)
            if not np.any(in_roi_mask):
                return _precheck_result("skipped", "empty_region")
            local_mask = _faces_in_aabb(work_v, work_f, box_min - pad_world, box_max + pad_world)
            in_roi_sel = in_roi_mask

    # 4. Structural protection veto before compacting / SDF / projection.
    structural_veto = _check_structural_veto(
        cfg=cfg,
        in_roi_sel=in_roi_sel,
        face_count=len(work_f),
        protected_face_mask=protected_face_mask,
        semantic_data=semantic_data,
    )
    if structural_veto is not None:
        return _precheck_result(
            "vetoed",
            structural_veto,
            {"min": shift_fn(box_min), "max": shift_fn(box_max)},
        )

    # 5. Compact local face subset.
    if local_ids is not None:
        local_v, local_f = _compact_subset(work_v, work_f[local_ids])
    else:
        assert local_mask is not None
        local_v, local_f = _compact_subset(work_v, work_f[local_mask])

    # 6. Sound unverified large-opening veto before building SDF or projecting vertices.
    if (
        cfg.get("conservative_without_evidence", True)
        and cand["kind"] != "component"
        and grid_plan is not None
    ):
        origin, _grid_hi, nx, ny, nz, _total_voxels = grid_plan
        clearance = float(cfg["free_space_clearance"])
        grid_max = origin + np.array([nx - 1, ny - 1, nz - 1], dtype=np.float64) * local_voxel
        margin = local_voxel + clearance
        cons_lo = origin - margin
        cons_hi = grid_max + margin
        cons_fs_pts, _cons_ro, _cons_rd, cons_rl = _filter_local_free_space(
            cons_lo, cons_hi, free_space_points, free_space_rays
        )
        if len(cons_fs_pts) == 0 and len(cons_rl) == 0:
            opening_veto = _check_unverified_large_opening(
                local_f,
                local_v,
                cfg=cfg,
                local_voxel=local_voxel,
                evidence=evidence,
            )
            if opening_veto is not None:
                return _precheck_result(
                    "vetoed",
                    opening_veto,
                    {"min": shift_fn(box_min), "max": shift_fn(box_max)},
                )

    field = _evaluate_region_field(
        local_v,
        local_f,
        box_min,
        box_max,
        local_voxel=local_voxel,
        overlap_voxels=overlap_voxels,
        closing_radius_voxels=closing_radius,
        method=method,
        sign_rule=sign_rule,
        min_sign_agreement=float(cfg["min_sign_agreement"]),
        max_active_voxels=max_active_voxels,
        max_region_extent=max_region_extent,
        remove_internal_faces=bool(cfg["remove_internal_faces"]),
    )
    entry: dict[str, Any] = {
        "id": cid_label,
        "kind": cand["kind"],
        "source": cand["source"],
        "min": shift_fn(box_min),
        "max": shift_fn(box_max),
        "status": field["status"],
    }
    if "sign_comparison" in field:
        entry["sign_comparison"] = field["sign_comparison"]
    if field["status"] != "extracted":
        entry["reason"] = field.get("reason", "skipped")
        for extra_k in (
            "max_side",
            "max_region_extent",
            "required_voxels",
            "max_active_voxels",
        ):
            if extra_k in field:
                entry[extra_k] = field[extra_k]
        return {
            "entry": entry,
            "status": "skipped",
            "box_min": box_min,
            "box_max": box_max,
            "pad_world": pad_world,
            "elapsed": time.perf_counter() - t0,
        }

    orig_scene = field["scene"]
    cand_f = field["faces"]
    cand_v, shift_max = _project_vertices_bounded(
        field["vertices"],
        cand_f,
        orig_scene,
        local_voxel=local_voxel,
        max_displacement=max_displacement,
    )
    entry["active_voxels"] = field["active_voxels"]
    entry["grid_shape"] = field["grid_shape"]
    entry["internal_faces_removed"] = field["internal_faces_removed"]
    entry["projection_max_displacement"] = shift_max

    if in_roi_mask is None:
        in_roi_mask = np.zeros(len(work_f), dtype=bool)
        if in_roi_ids is not None and len(in_roi_ids):
            in_roi_mask[in_roi_ids] = True

    veto_reason = _check_vetos(
        cand,
        cand_v,
        cand_f,
        orig_scene,
        local_f,
        local_v,
        cfg=cfg,
        local_voxel=local_voxel,
        in_roi_mask=in_roi_mask,
        protected_face_mask=protected_face_mask,
        semantic_data=semantic_data,
        evidence=evidence,
        free_space_points=free_space_points,
        free_space_rays=free_space_rays,
    )
    if veto_reason is not None:
        entry["status"] = "vetoed"
        entry["reason"] = veto_reason
        return {
            "entry": entry,
            "status": "vetoed",
            "box_min": box_min,
            "box_max": box_max,
            "pad_world": pad_world,
            "elapsed": time.perf_counter() - t0,
        }

    before_sub = trimesh.Trimesh(vertices=local_v, faces=local_f, process=False)
    if cand["kind"] == "component":
        after_sub = trimesh.Trimesh(vertices=cand_v, faces=cand_f, process=False)
        is_wt = bool(after_sub.is_watertight)
        validation = validate_local_edit(
            before_sub,
            after_sub,
            voxel_size=voxel_size,
            max_surface_error=max_surface_error,
            sample_count=5_000,
        )
        reasons = list(validation["reasons"])
        if not is_wt:
            reasons.append("component_not_watertight")
        if shift_max > 0.0 and any(r.startswith("self_intersections_increased") for r in reasons):
            fallback_sub = trimesh.Trimesh(vertices=field["vertices"], faces=cand_f, process=False)
            fallback_wt = bool(fallback_sub.is_watertight)
            fallback_val = validate_local_edit(
                before_sub,
                fallback_sub,
                voxel_size=voxel_size,
                max_surface_error=max_surface_error,
                sample_count=5_000,
            )
            fallback_reasons = list(fallback_val["reasons"])
            if not fallback_wt:
                fallback_reasons.append("component_not_watertight")
            if not fallback_reasons:
                cand_v = field["vertices"]
                shift_max = 0.0
                is_wt = fallback_wt
                validation = fallback_val
                reasons = fallback_reasons
                entry["projection_max_displacement"] = 0.0
                entry["projection_damped_to_unprojected"] = True
        entry["watertight"] = is_wt
        entry["surface_error"] = validation["surface_error"]
        entry["validation_reasons"] = reasons
        if reasons:
            entry["status"] = "rolled_back"
            entry["reason"] = ";".join(reasons)
            return {
                "entry": entry,
                "status": "rolled_back",
                "box_min": box_min,
                "box_max": box_max,
                "pad_world": pad_world,
                "elapsed": time.perf_counter() - t0,
            }
        entry["status"] = "accepted"
        return {
            "entry": entry,
            "status": "accepted",
            "cand_v": cand_v,
            "cand_f": cand_f,
            "in_roi_mask": in_roi_mask,
            "box_min": box_min,
            "box_max": box_max,
            "pad_world": pad_world,
            "shift_max": shift_max,
            "internal_faces_removed": int(field["internal_faces_removed"]),
            "elapsed": time.perf_counter() - t0,
        }

    # Local ROI patch validation.
    local_in_roi = _faces_in_aabb(local_v, local_f, box_min, box_max)
    local_outer_f = local_f[~local_in_roi]
    local_after_v, local_after_f, snapped = _clip_and_weld_roi_patch(
        local_v, local_outer_f, cand_v, cand_f, box_min, box_max, weld_tol
    )
    after_sub = trimesh.Trimesh(vertices=local_after_v, faces=local_after_f, process=False)
    validation = validate_local_edit(
        before_sub,
        after_sub,
        voxel_size=voxel_size,
        max_surface_error=max_surface_error,
        sample_count=5_000,
    )
    if shift_max > 0.0 and any(
        r.startswith("self_intersections_increased") for r in validation["reasons"]
    ):
        fb_after_v, fb_after_f, fb_snapped = _clip_and_weld_roi_patch(
            local_v, local_outer_f, field["vertices"], cand_f, box_min, box_max, weld_tol
        )
        fb_sub = trimesh.Trimesh(vertices=fb_after_v, faces=fb_after_f, process=False)
        fb_val = validate_local_edit(
            before_sub,
            fb_sub,
            voxel_size=voxel_size,
            max_surface_error=max_surface_error,
            sample_count=5_000,
        )
        if fb_val["accepted"]:
            cand_v = field["vertices"]
            shift_max = 0.0
            snapped = fb_snapped
            validation = fb_val
            entry["projection_max_displacement"] = 0.0
            entry["projection_damped_to_unprojected"] = True
    entry["snapped_boundary_vertices"] = snapped
    entry["surface_error"] = validation["surface_error"]
    entry["validation_reasons"] = list(validation["reasons"])
    entry["after_boundary_edges"] = int(validation["after"]["counts"]["boundary_edges"])
    if not validation["accepted"]:
        entry["status"] = "rolled_back"
        entry["reason"] = ";".join(validation["reasons"])
        return {
            "entry": entry,
            "status": "rolled_back",
            "box_min": box_min,
            "box_max": box_max,
            "pad_world": pad_world,
            "elapsed": time.perf_counter() - t0,
        }
    entry["status"] = "accepted"
    return {
        "entry": entry,
        "status": "accepted",
        "cand_v": cand_v,
        "cand_f": cand_f,
        "in_roi_mask": in_roi_mask,
        "box_min": box_min,
        "box_max": box_max,
        "pad_world": pad_world,
        "shift_max": shift_max,
        "internal_faces_removed": int(field["internal_faces_removed"]),
        "elapsed": time.perf_counter() - t0,
    }


def shrinkwrap_mesh(
    mesh: trimesh.Trimesh,
    settings: dict[str, Any] | None = None,
    *,
    voxel_size: float = 0.03,
    source_origin: np.ndarray | None = None,
    evidence: dict[str, Any] | None = None,
    semantic_data: dict[str, Any] | None = None,
    protected_face_mask: np.ndarray | None = None,
    free_space_points: np.ndarray | None = None,
    free_space_rays: np.ndarray | None = None,
    max_workers: int | None = None,
    log=log_message,
    metrics: dict[str, Any] | None = None,
) -> trimesh.Trimesh:
    """Apply opt-in bounded local shrinkwrap / watertight reconstruction with rollback."""
    started = time.perf_counter()
    cfg = _resolve_settings(settings)
    method = str(cfg["method"])
    sign_rule = str(cfg["sign_rule"])
    if method not in _VALID_METHODS:
        raise ValueError(f"local_shrinkwrap.method must be one of {sorted(_VALID_METHODS)}")
    if sign_rule not in _VALID_SIGN_RULES:
        raise ValueError(f"local_shrinkwrap.sign_rule must be one of {sorted(_VALID_SIGN_RULES)}")

    local_voxel = float(voxel_size) * float(cfg["voxel_size_scale"])
    max_displacement = float(cfg["max_displacement"])
    max_surface_error = float(cfg["max_surface_error"])
    overlap_voxels = int(cfg["overlap_voxels"])
    closing_radius = int(cfg["closing_radius_voxels"])
    weld_tol = float(cfg["boundary_weld_tolerance_voxels"]) * local_voxel
    workers = _default_shrinkwrap_workers() if max_workers is None else max(1, int(max_workers))

    work_v = np.asarray(mesh.vertices, dtype=np.float64).copy()
    work_f = np.asarray(mesh.faces, dtype=np.int64).copy()
    work_protected_mask = (
        np.asarray(protected_face_mask, dtype=bool).copy()
        if protected_face_mask is not None
        else None
    )
    work_semantic_data: dict[str, Any] | None = None
    if semantic_data is not None:
        work_semantic_data = dict(semantic_data)
        if "labels" in semantic_data:
            work_semantic_data["labels"] = np.asarray(semantic_data["labels"]).copy()

    def _shift(pt: np.ndarray) -> list[float]:
        p = np.asarray(pt, dtype=np.float64).reshape(3)
        if source_origin is not None:
            p = p + np.asarray(source_origin, dtype=np.float64).reshape(3)
        return [float(p[0]), float(p[1]), float(p[2])]

    log("[local_shrinkwrap] scanning candidates")
    scan_started = time.perf_counter()
    proposal = propose_shrinkwrap_candidates(
        mesh, cfg, voxel_size=voxel_size, source_origin=source_origin
    )
    scan_elapsed = time.perf_counter() - scan_started
    candidates = proposal["candidates"]
    log(
        "[local_shrinkwrap] candidate scan completed: "
        f"proposed={proposal['proposed_total']} selected={len(candidates)} "
        f"elapsed={scan_elapsed:.2f}s"
    )

    region_reports: list[dict[str, Any]] = []
    accepted_count = 0
    skipped_count = 0
    vetoed_count = 0
    rolled_back_count = 0
    precheck_rejected_count = 0
    total_internal_removed = 0
    max_shift_observed = 0.0
    any_change = False

    # Precompute original component IDs once if any explicit component_ids are requested.
    # Retained faces carry their original component ID across commits; newly added faces get -1.
    has_component_candidates = any(c["kind"] == "component" for c in candidates)
    work_comp_ids: np.ndarray | None = None
    if has_component_candidates and len(work_f):
        work_comp_ids, _ = _sorted_component_labels(work_f, len(work_v))

    def _skip_tainted_component(cand: dict[str, Any]) -> dict[str, Any]:
        return {
            "entry": {
                "id": str(cand["id"]),
                "kind": cand["kind"],
                "source": cand.get("source", "explicit_component"),
                "status": "skipped",
                "reason": "component_modified_by_earlier_edit",
            },
            "status": "skipped",
            "box_min": np.asarray(cand.get("min", np.zeros(3)), dtype=np.float64),
            "box_max": np.asarray(cand.get("max", np.zeros(3)), dtype=np.float64),
            "pad_world": max(2, overlap_voxels + closing_radius) * local_voxel,
            "elapsed": 0.0,
        }

    def _eval_one(
        cand: dict[str, Any],
        comp_labels: np.ndarray | None,
        precomputed_pair: tuple[np.ndarray, np.ndarray] | None = None,
    ) -> dict[str, Any]:
        roi_ids, local_ids = precomputed_pair if precomputed_pair is not None else (None, None)
        return _evaluate_candidate_on_snapshot(
            cand,
            work_v,
            work_f,
            orig_comp_labels=comp_labels,
            cfg=cfg,
            voxel_size=voxel_size,
            local_voxel=local_voxel,
            overlap_voxels=overlap_voxels,
            closing_radius=closing_radius,
            method=method,
            sign_rule=sign_rule,
            max_displacement=max_displacement,
            max_surface_error=max_surface_error,
            weld_tol=weld_tol,
            evidence=evidence,
            semantic_data=work_semantic_data,
            protected_face_mask=work_protected_mask,
            free_space_points=free_space_points,
            free_space_rays=free_space_rays,
            shift_fn=_shift,
            precomputed_roi_ids=roi_ids,
            precomputed_local_ids=local_ids,
        )

    effective_workers = min(workers, len(candidates)) if len(candidates) > 1 else 1
    eval_elapsed = 0.0
    commit_elapsed = 0.0
    pad_world_all = max(2, overlap_voxels + closing_radius) * local_voxel
    batch_started = time.perf_counter()
    batched_faces = _batch_faces_in_aabbs(
        work_v,
        work_f,
        candidates,
        pad_world_all,
        local_voxel=local_voxel,
        overlap_voxels=overlap_voxels,
        closing_radius_voxels=closing_radius,
        max_active_voxels=int(cfg["max_active_voxels"]),
        max_region_extent=float(cfg["max_region_extent"]),
    )
    eval_elapsed += time.perf_counter() - batch_started

    precomputed: list[dict[str, Any]] | None = None
    if effective_workers > 1:
        log(
            f"[local_shrinkwrap] evaluating {len(candidates)} regions (workers={effective_workers})"
        )
        eval_started = time.perf_counter()
        with ThreadPoolExecutor(max_workers=effective_workers) as executor:
            futures = [
                executor.submit(_eval_one, cand, work_comp_ids, batched_faces.get(idx))
                for idx, cand in enumerate(candidates)
            ]
            precomputed = [fut.result() for fut in futures]
        eval_elapsed += time.perf_counter() - eval_started
    else:
        log(f"[local_shrinkwrap] evaluating {len(candidates)} regions (workers=1)")

    accepted_padded_boxes: list[tuple[np.ndarray, np.ndarray]] = []
    tainted_component_ids: set[int] = set()

    for idx, cand in enumerate(candidates):
        if precomputed is None:
            # Serial mode: evaluate each candidate once directly in commit order.
            if cand["kind"] == "component" and int(cand["component_id"]) in tainted_component_ids:
                res = _skip_tainted_component(cand)
            else:
                ev_started = time.perf_counter()
                pair = None if any_change else batched_faces.get(idx)
                res = _eval_one(cand, work_comp_ids, pair)
                eval_elapsed += time.perf_counter() - ev_started
            pad_world = float(res["pad_world"])
            cand_pmin = np.asarray(res["box_min"], dtype=np.float64) - pad_world
            cand_pmax = np.asarray(res["box_max"], dtype=np.float64) + pad_world
            needs_reeval = True
        else:
            res = precomputed[idx]
            pad_world = float(res["pad_world"])
            cand_pmin = np.asarray(res["box_min"], dtype=np.float64) - pad_world
            cand_pmax = np.asarray(res["box_max"], dtype=np.float64) + pad_world
            needs_reeval = False
            if cand["kind"] == "component" and int(cand["component_id"]) in tainted_component_ids:
                res = _skip_tainted_component(cand)
            elif any_change and cand["kind"] != "component":
                for apmin, apmax in accepted_padded_boxes:
                    if _boxes_overlap(cand_pmin, cand_pmax, apmin, apmax):
                        needs_reeval = True
                        break
                if needs_reeval:
                    reeval_started = time.perf_counter()
                    res = _eval_one(cand, work_comp_ids, None)
                    eval_elapsed += time.perf_counter() - reeval_started

        entry = res["entry"]
        status = str(res["status"])
        reason = entry.get("reason", "")
        if res.get("precheck_rejected"):
            precheck_rejected_count += 1
        log(
            f"[local_shrinkwrap] region {idx + 1}/{len(candidates)} ({entry['id']}): "
            f"{status}" + (f" ({reason})" if reason else "") + f" elapsed={res['elapsed']:.2f}s"
        )

        if status == "skipped":
            skipped_count += 1
            region_reports.append(entry)
            continue
        if status == "vetoed":
            vetoed_count += 1
            region_reports.append(entry)
            continue
        if status == "rolled_back":
            rolled_back_count += 1
            region_reports.append(entry)
            continue

        # Accepted: commit deterministically in original candidate order.
        c_started = time.perf_counter()
        in_roi_mask = res["in_roi_mask"]
        if any_change and not needs_reeval:
            if cand["kind"] == "component" and work_comp_ids is not None:
                in_roi_mask = work_comp_ids == int(cand["component_id"])
            elif cand["kind"] != "component":
                in_roi_mask = _faces_in_aabb(work_v, work_f, res["box_min"], res["box_max"])
        if work_comp_ids is not None and len(work_comp_ids) == len(in_roi_mask):
            touched_ids = work_comp_ids[in_roi_mask]
            for raw_cid in np.unique(touched_ids[touched_ids >= 0]):
                tainted_component_ids.add(int(raw_cid))
        elif cand["kind"] == "component":
            tainted_component_ids.add(int(cand["component_id"]))

        cand_v = res["cand_v"]
        cand_f = res["cand_f"]
        box_min = res["box_min"]
        box_max = res["box_max"]
        if cand["kind"] == "component":
            keep_other_mask = ~in_roi_mask
            other_f = work_f[keep_other_mask]
            other_used = np.zeros(len(work_v), dtype=bool)
            if len(other_f):
                other_used[other_f.ravel()] = True
            other_remap = np.cumsum(other_used, dtype=np.int64) - 1
            other_v_kept = work_v[other_used]
            other_f_kept = (
                other_remap[other_f] if len(other_f) else np.empty((0, 3), dtype=np.int64)
            )
            offset = len(other_v_kept)
            work_v = np.vstack((other_v_kept, cand_v)) if len(other_v_kept) else cand_v.copy()
            work_f = (
                np.vstack((other_f_kept, cand_f + offset)) if len(other_f_kept) else cand_f.copy()
            )
        else:
            outer_f_orig = work_f[~in_roi_mask]
            new_v, new_f, _ = _clip_and_weld_roi_patch(
                work_v, outer_f_orig, cand_v, cand_f, box_min, box_max, weld_tol
            )
            work_v = new_v
            work_f = new_f

        # Keep component IDs, protection mask, and face semantic labels aligned with updated work_f.
        keep_mask = ~in_roi_mask
        n_kept = int(np.count_nonzero(keep_mask))
        n_added = len(work_f) - n_kept
        if work_comp_ids is not None and len(work_comp_ids) == len(keep_mask):
            kept_comp_ids = work_comp_ids[keep_mask]
            work_comp_ids = (
                np.concatenate((kept_comp_ids, np.full(n_added, -1, dtype=kept_comp_ids.dtype)))
                if n_added > 0
                else kept_comp_ids
            )
        if work_protected_mask is not None and len(work_protected_mask) == len(keep_mask):
            kept_prot = work_protected_mask[keep_mask]
            work_protected_mask = (
                np.concatenate((kept_prot, np.zeros(n_added, dtype=bool)))
                if n_added > 0
                else kept_prot
            )
        if (
            work_semantic_data is not None
            and "labels" in work_semantic_data
            and len(work_semantic_data["labels"]) == len(keep_mask)
        ):
            labels = work_semantic_data["labels"]
            kept_labels = labels[keep_mask]
            work_semantic_data["labels"] = (
                np.concatenate((kept_labels, np.zeros(n_added, dtype=labels.dtype)))
                if n_added > 0
                else kept_labels
            )

        accepted_padded_boxes.append((cand_pmin, cand_pmax))
        accepted_count += 1
        total_internal_removed += int(res["internal_faces_removed"])
        max_shift_observed = max(max_shift_observed, float(res["shift_max"]))
        any_change = True
        region_reports.append(entry)
        commit_elapsed += time.perf_counter() - c_started

    elapsed = time.perf_counter() - started
    peak_rss = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024)
    summary = {
        "method": method,
        "sign_rule": sign_rule,
        "voxel_size": float(voxel_size),
        "local_voxel_size": local_voxel,
        "workers": int(effective_workers),
        "proposed_total": int(proposal["proposed_total"]),
        "evaluated_regions": len(candidates),
        "truncated": bool(proposal["truncated"]),
        "incomplete": bool(proposal.get("incomplete", False)),
        "omitted_defects": dict(proposal.get("omitted_defects", {})),
        "omitted_defect_count": int(proposal.get("omitted_defect_count", 0)),
        "accepted_regions": accepted_count,
        "skipped_regions": skipped_count,
        "vetoed_regions": vetoed_count,
        "rolled_back_regions": rolled_back_count,
        "precheck_rejected_regions": precheck_rejected_count,
        "internal_faces_removed": total_internal_removed,
        "max_projection_displacement": max_shift_observed,
        "elapsed_seconds": elapsed,
        "phase_timings": {
            "candidate_scan_seconds": scan_elapsed,
            "region_eval_seconds": eval_elapsed,
            "commit_seconds": commit_elapsed,
        },
        "peak_rss_bytes": peak_rss,
        "regions": region_reports,
        "input_topology": proposal["topology_report"],
    }
    if metrics is not None:
        metrics.update(summary)
    log(
        "[local_shrinkwrap] "
        f"method={method} sign={sign_rule} proposed={summary['proposed_total']} "
        f"accepted={accepted_count} skipped={skipped_count} "
        f"vetoed={vetoed_count} rolled_back={rolled_back_count} "
        f"precheck_rejected={precheck_rejected_count} "
        f"workers={effective_workers} "
        f"scan={scan_elapsed:.2f}s eval={eval_elapsed:.2f}s commit={commit_elapsed:.2f}s "
        f"elapsed={elapsed:.2f}s"
    )
    if not any_change:
        return mesh
    return trimesh.Trimesh(vertices=work_v, faces=work_f, process=False)
