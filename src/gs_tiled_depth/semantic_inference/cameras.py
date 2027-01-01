"""Camera placement, raycast clearance checks, and face-geometry iteration."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import open3d as o3d
import torch
import trimesh

from ..console import Progress
from ..console import log as log_message
from ..virtual_depth import _camera_matrices


def _source_to_normalized(points_src: np.ndarray, context: dict[str, Any]) -> np.ndarray:
    return (
        points_src @ context["coordinate_transform"].T - context["normalization_center"]
    ) * context["normalization_scale"]


def _normalized_to_source(points_norm: np.ndarray, context: dict[str, Any]) -> np.ndarray:
    return (
        points_norm / context["normalization_scale"] + context["normalization_center"]
    ) @ context["coordinate_transform"]


def _estimate_camera_normals(
    depth: np.ndarray, intrinsic: np.ndarray, valid: np.ndarray
) -> np.ndarray:
    """Estimate unit surface normals in camera space pointing toward the camera."""
    h, w = depth.shape
    u = np.arange(w, dtype=np.float32)[None, :] + 0.5
    v = np.arange(h, dtype=np.float32)[:, None] + 0.5
    fx, fy, cx, cy = (
        float(intrinsic[0, 0]),
        float(intrinsic[1, 1]),
        float(intrinsic[0, 2]),
        float(intrinsic[1, 2]),
    )
    z = np.where(valid, depth, np.nan)
    x = (u - cx) * z / fx
    y = (v - cy) * z / fy
    pts = np.stack((x, y, z), axis=-1)

    dx = np.zeros_like(pts)
    dy = np.zeros_like(pts)
    dx[:, 1:-1] = pts[:, 2:] - pts[:, :-2]
    dy[1:-1, :] = pts[2:, :] - pts[:-2, :]
    n = np.cross(dy, dx)
    length = np.linalg.norm(n, axis=-1, keepdims=True)
    ok = np.isfinite(length[..., 0]) & (length[..., 0] > 1e-8)
    normals = np.zeros_like(pts, dtype=np.float32)
    normals[ok] = n[ok] / length[ok]
    view_dir = -pts
    vlen = np.linalg.norm(view_dir, axis=-1, keepdims=True)
    vok = np.isfinite(vlen[..., 0]) & (vlen[..., 0] > 1e-8)
    flip = np.zeros((h, w), dtype=bool)
    flip[ok & vok] = np.sum(normals[ok & vok] * view_dir[ok & vok], axis=-1) < 0
    normals[flip] *= -1.0
    return normals


def _select_fps_indices(points: np.ndarray, max_count: int) -> list[int]:
    """Deterministically pick well-spaced points using greedy farthest-point sampling."""
    n = len(points)
    if n <= max_count:
        return list(range(n))
    selected = [0]
    min_dists = np.linalg.norm(points - points[0], axis=1)
    while len(selected) < max_count:
        nxt = int(np.argmax(min_dists))
        selected.append(nxt)
        min_dists = np.minimum(min_dists, np.linalg.norm(points - points[nxt], axis=1))
    return selected


_FACE_BATCH_SIZE = 500_000
_SEMANTIC_FOV_DEGREES = 75.0


def _iter_face_geometry(
    vertices: np.ndarray,
    faces: np.ndarray,
    batch_size: int = _FACE_BATCH_SIZE,
):
    """Yield (start, end, centroids_f64, normals_f64) per batch without full mesh copies."""
    n_faces = len(faces)
    step = max(1, int(batch_size))
    for start in range(0, n_faces, step):
        end = min(start + step, n_faces)
        f_batch = faces[start:end]
        v0 = np.asarray(vertices[f_batch[:, 0]], dtype=np.float64)
        v1 = np.asarray(vertices[f_batch[:, 1]], dtype=np.float64)
        v2 = np.asarray(vertices[f_batch[:, 2]], dtype=np.float64)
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


def _occupied_surface_cells(
    mesh: trimesh.Trimesh,
    source_origin: np.ndarray,
    context: dict[str, Any],
    *,
    region_size: float = 16.0,
    min_faces: int = 20,
    max_camera_height_frac: float = 0.78,
    progress: Progress | None = None,
) -> list[dict[str, Any]]:
    """Find occupied horizontal scene cells for region-scaled semantic camera placement."""
    if not len(mesh.faces):
        return []
    origin = np.asarray(source_origin, dtype=np.float64)
    bounds = np.asarray(mesh.bounds, dtype=np.float64) + origin
    up_idx = 1 if context["up_axis"] == "Y" else 2
    horiz_idx = [i for i in range(3) if i != up_idx]
    units_per_meter = 1.0 / float(context.get("meters_per_unit", 1.0))
    region_size_units = region_size * units_per_meter
    span = float(np.max(bounds[1, horiz_idx] - bounds[0, horiz_idx]))
    if span <= 24.0 * units_per_meter:
        return []

    cell_points: dict[tuple[int, int], list[np.ndarray]] = {}
    upward_count = 0
    for start, _, centroids, normals in _iter_face_geometry(mesh.vertices, mesh.faces):
        if progress is not None:
            progress.update(start, len(mesh.faces), detail="finding occupied regions by face")
        upward = normals[:, up_idx] >= 0.7
        if not np.any(upward):
            continue
        c_src = centroids[upward] + origin
        upward_count += len(c_src)
        bins = np.floor(c_src[:, horiz_idx] / region_size_units).astype(np.int64)
        c_norm = _source_to_normalized(c_src, context).astype(np.float32)
        unique_bins, inv = np.unique(bins, axis=0, return_inverse=True)
        inv = inv.ravel()
        for idx, b in enumerate(unique_bins):
            key = (int(b[0]), int(b[1]))
            cell_points.setdefault(key, []).append(c_norm[inv == idx])

    if upward_count < min_faces:
        return []

    meter_scale = float(context["normalization_scale"]) * units_per_meter
    cells: list[dict[str, Any]] = []
    for key in sorted(cell_points):
        chunks = cell_points[key]
        if sum(len(chunk) for chunk in chunks) < min_faces:
            continue
        c_norm = np.concatenate(chunks, axis=0).astype(np.float64, copy=False)
        pmin, pmax = c_norm.min(axis=0), c_norm.max(axis=0)
        z_low = float(np.percentile(c_norm[:, 2], 15)) + 0.35 * meter_scale
        z_high = float(np.percentile(c_norm[:, 2], 90))
        z_max_cam = float(pmin[2]) + max_camera_height_frac * max(
            z_high - float(pmin[2]), meter_scale
        )
        z_max_cam = max(z_max_cam, z_low + 0.5 * meter_scale)
        cx = float(0.5 * (pmin[0] + pmax[0]))
        cy = float(0.5 * (pmin[1] + pmax[1]))
        cells.append(
            {
                "bin": np.asarray(key, dtype=np.int64),
                "center_xy": np.asarray((cx, cy), dtype=np.float64),
                "target": np.asarray((cx, cy, z_low), dtype=np.float64),
                "z_max_cam": z_max_cam,
            }
        )
    return cells


def _auto_surface_cameras(
    points_norm: np.ndarray,
    core_lower: np.ndarray,
    core_upper: np.ndarray,
    context: dict[str, Any],
    count: int,
    resolution: tuple[int, int],
    fov_degrees: float,
    max_camera_height_frac: float = 0.78,
    occupied_cells: list[dict[str, Any]] | None = None,
    region_size: float = 16.0,
):
    """Place oblique cameras covering the scene/region core with ceiling-height clamping."""
    units_per_meter = 1.0 / float(context.get("meters_per_unit", 1.0))
    scale = float(context["normalization_scale"])
    meter_scale = scale * units_per_meter
    pmin, pmax = points_norm.min(axis=0), points_norm.max(axis=0)
    diag = float(np.linalg.norm(pmax - pmin))
    height = int(resolution[1])
    focal = height / (2.0 * math.tan(math.radians(fov_degrees) / 2.0))

    if occupied_cells and len(occupied_cells) > 1:
        centers = np.asarray([c["center_xy"] for c in occupied_cells], dtype=np.float64)
        sel_idx = _select_fps_indices(centers, 24)
        chosen_cells = [occupied_cells[i] for i in sel_idx]
        views_per_cell = 4
        radius = max(region_size * 0.55, 6.0) * meter_scale
        elev = math.radians(28.0)
        cameras = []
        for ci, cell in enumerate(chosen_cells):
            target = cell["target"]
            z_max_cam = float(cell["z_max_cam"])
            az_offset = math.radians(45.0) if (ci % 2) else 0.0
            for k in range(views_per_cell):
                az = az_offset + 2.0 * math.pi * k / views_per_cell
                cam_pos = target + np.asarray(
                    (
                        radius * math.cos(elev) * math.cos(az),
                        radius * math.cos(elev) * math.sin(az),
                        radius * math.sin(elev),
                    ),
                    dtype=np.float64,
                )
                cam_pos[2] = min(cam_pos[2], z_max_cam)
                cameras.append(_camera_matrices(cam_pos, target))
        near = max(0.1 * meter_scale, 1e-4)
        far = max(diag * 2.0, radius * 4.0)
        return cameras, focal, near, far

    core_lo = np.maximum(pmin, core_lower)
    core_hi = np.minimum(pmax, core_upper)
    if np.any(core_hi <= core_lo):
        core_lo, core_hi = pmin, pmax

    in_core = np.all((points_norm >= core_lo) & (points_norm <= core_hi), axis=1)
    sample_z = points_norm[in_core, 2] if np.count_nonzero(in_core) >= 100 else points_norm[:, 2]
    z_low = float(np.percentile(sample_z, 15)) + 0.35 * meter_scale
    z_high = float(np.percentile(sample_z, 90))
    z_max_cam = float(core_lo[2]) + max_camera_height_frac * max(
        z_high - float(core_lo[2]), meter_scale
    )
    z_max_cam = max(z_max_cam, z_low + 0.5 * meter_scale)
    cx, cy = float((core_lo[0] + core_hi[0]) / 2.0), float((core_lo[1] + core_hi[1]) / 2.0)
    dx, dy = float(core_hi[0] - core_lo[0]), float(core_hi[1] - core_lo[1])
    span_m = max(dx, dy) / meter_scale
    target = np.asarray((cx, cy, z_low), dtype=np.float64)

    total = max(12, count)
    n_quad_each = 2
    n_quad = 4 * n_quad_each
    n_rings = max(8, total - n_quad)
    n_inner = n_rings // 2
    n_outer = n_rings - n_inner

    r_inner = max(span_m * 0.45, 3.5) * meter_scale
    r_outer = max(span_m * 0.70, 5.2) * meter_scale
    r_quad = max(span_m * 0.35, 2.8) * meter_scale

    def _clamped_cam(pos: np.ndarray, look_at: np.ndarray):
        cam_pos = pos.copy()
        cam_pos[2] = min(cam_pos[2], z_max_cam)
        return _camera_matrices(cam_pos, look_at)

    cameras = []
    for ring_idx, (n_ring, radius, elev_deg) in enumerate(
        ((n_inner, r_inner, 22.0), (n_outer, r_outer, 40.0))
    ):
        elev = math.radians(elev_deg)
        for i in range(n_ring):
            az = 2.0 * math.pi * (i + 0.5 * ring_idx) / n_ring
            offset = np.asarray(
                (
                    radius * math.cos(elev) * math.cos(az),
                    radius * math.cos(elev) * math.sin(az),
                    radius * math.sin(elev),
                ),
                dtype=np.float64,
            )
            cameras.append(_clamped_cam(target + offset, target))

    elev_q = math.radians(28.0)
    for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
        q_target = np.asarray((cx + sx * 0.25 * dx, cy + sy * 0.25 * dy, z_low), dtype=np.float64)
        base_az = math.atan2(-sy, -sx)
        for j in range(n_quad_each):
            az = base_az + (j - 0.5) * math.radians(60.0)
            offset = np.asarray(
                (
                    r_quad * math.cos(elev_q) * math.cos(az),
                    r_quad * math.cos(elev_q) * math.sin(az),
                    r_quad * math.sin(elev_q),
                ),
                dtype=np.float64,
            )
            cameras.append(_clamped_cam(q_target + offset, q_target))

    near = max(0.1 * meter_scale, 1e-4)
    far = max(diag * 2.0, r_outer * 4.0)
    return cameras, focal, near, far


_FREESPACE_RAYCAST_CHUNK_FACES = 10_000_000


def _chunked_raycast_queries(
    vertices: np.ndarray,
    faces: np.ndarray,
    *,
    dist_points: np.ndarray | None = None,
    rays: np.ndarray | None = None,
    chunk_faces: int = _FREESPACE_RAYCAST_CHUNK_FACES,
    progress: Progress | None = None,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Evaluate exact distance and ray-hit queries by streaming Embree scenes in face chunks."""
    from ..mesh_simplification import _trim_free_heap_pages

    min_dists = (
        np.full(len(dist_points), np.inf, dtype=np.float32) if dist_points is not None else None
    )
    min_hits = np.full(len(rays), np.inf, dtype=np.float32) if rays is not None else None
    dist_tensor = (
        o3d.core.Tensor(np.ascontiguousarray(dist_points, dtype=np.float32))
        if dist_points is not None and len(dist_points)
        else None
    )
    ray_tensor = (
        o3d.core.Tensor(np.ascontiguousarray(rays, dtype=np.float32))
        if rays is not None and len(rays)
        else None
    )
    step = max(1, int(chunk_faces))
    n_verts = len(vertices)
    for start in range(0, len(faces), step):
        if progress is not None:
            progress.update(start, len(faces), detail="raycasting camera clearance by face")
        sub_faces = faces[start : start + step]
        used = np.zeros(n_verts, dtype=bool)
        used[sub_faces] = True
        remap = np.cumsum(used, dtype=np.int32)
        remap -= 1
        verts_f32 = np.ascontiguousarray(vertices[used], dtype=np.float32)
        faces_i32 = np.ascontiguousarray(remap[sub_faces], dtype=np.int32)
        del used, remap, sub_faces
        t_mesh = o3d.t.geometry.TriangleMesh()
        t_mesh.vertex.positions = o3d.core.Tensor(verts_f32)
        t_mesh.triangle.indices = o3d.core.Tensor(faces_i32)
        scene = o3d.t.geometry.RaycastingScene()
        scene.add_triangles(t_mesh)
        del verts_f32, faces_i32, t_mesh
        if min_dists is not None and dist_tensor is not None:
            chunk_dists = scene.compute_distance(dist_tensor).numpy()
            np.minimum(min_dists, chunk_dists, out=min_dists)
            del chunk_dists
        if min_hits is not None and ray_tensor is not None:
            chunk_hits = scene.cast_rays(ray_tensor)["t_hit"].numpy()
            np.minimum(min_hits, chunk_hits, out=min_hits)
            del chunk_hits
        del scene
        _trim_free_heap_pages()
    return min_dists, min_hits


def _indoor_freespace_cameras(
    mesh: trimesh.Trimesh,
    source_origin: np.ndarray,
    context: dict[str, Any],
    count: int,
    resolution: tuple[int, int],
    fov_degrees: float,
    cell_size: float = 1.25,
    min_clearance: float = 0.35,
    min_ray_clearance: float = 0.65,
    n_occupied_cells: int = 1,
    *,
    progress: Progress | None = None,
    device: str | torch.device | None = None,
    raycast_backend: str = "auto",
    memory_budget_bytes: int | None = None,
    chunk_faces: int | None = None,
    log=log_message,
    stats: dict[str, Any] | None = None,
):
    """Place eye-level cameras in mesh-verified free space, preferring finite surface hits."""
    if raycast_backend not in {"auto", "cpu", "cuda"}:
        raise ValueError(f"unsupported semantic raycast_backend: {raycast_backend}")
    if not len(mesh.faces):
        return [], 0.0, 0.0, 0.0
    from ..mesh_simplification import _trim_free_heap_pages

    units_per_meter = 1.0 / float(context.get("meters_per_unit", 1.0))
    if n_occupied_cells > 1:
        count = min(96, max(16, 4 * n_occupied_cells))
        cell_size = 2.0
    cell_size_units = cell_size * units_per_meter
    min_clearance_units = min_clearance * units_per_meter
    min_ray_clearance_units = min_ray_clearance * units_per_meter
    origin = np.asarray(source_origin, dtype=np.float64)

    up_idx = 1 if context["up_axis"] == "Y" else 2
    horiz_idx = [i for i in range(3) if i != up_idx]
    up_vec = np.zeros(3, dtype=np.float64)
    up_vec[up_idx] = 1.0

    cell_points: dict[tuple[int, int], list[np.ndarray]] = {}
    for start, _, centroids, normals in _iter_face_geometry(mesh.vertices, mesh.faces):
        if progress is not None:
            progress.update(start, len(mesh.faces), detail="finding indoor camera stations by face")
        upward = normals[:, up_idx] >= 0.7
        if not np.any(upward):
            continue
        up_pts = centroids[upward]
        bins = np.floor((up_pts[:, horiz_idx] + origin[horiz_idx]) / cell_size_units).astype(
            np.int64
        )
        up_pts_f32 = up_pts.astype(np.float32)
        unique_bins, inv = np.unique(bins, axis=0, return_inverse=True)
        inv = inv.ravel()
        for idx, b in enumerate(unique_bins):
            key = (int(b[0]), int(b[1]))
            cell_points.setdefault(key, []).append(up_pts_f32[inv == idx])

    if not cell_points:
        return [], 0.0, 0.0, 0.0

    rep_points = []
    for key in sorted(cell_points):
        chunks = cell_points[key]
        if sum(len(chunk) for chunk in chunks) < 5:
            continue
        c_pts = np.concatenate(chunks, axis=0)
        target_h = float(np.percentile(c_pts[:, up_idx], 20))
        pick = int(np.argmin(np.abs(c_pts[:, up_idx] - target_h)))
        rep_points.append(c_pts[pick].astype(np.float64))
    cell_points.clear()
    if not rep_points:
        return [], 0.0, 0.0, 0.0

    rep_arr = np.asarray(rep_points, dtype=np.float64)
    starts = rep_arr + up_vec * (0.1 * units_per_meter)
    heights = (1.35, 1.85)
    cands_all = np.vstack([rep_arr + up_vec * (h_m * units_per_meter) for h_m in heights])
    rays_all = np.vstack(
        [np.hstack((starts, np.broadcast_to(up_vec, starts.shape))) for _ in heights]
    ).astype(np.float32)

    warp_raycaster = None
    if raycast_backend in {"auto", "cuda"}:
        target_device = torch.device(device) if device is not None else torch.device("cuda:0")
        if target_device.type != "cuda" or not torch.cuda.is_available():
            if raycast_backend == "cuda":
                raise RuntimeError(
                    "semantic.raycast_backend 'cuda' requires an available CUDA device "
                    f"(got {target_device})"
                )
        else:
            from .._semantic_raycast_warp import create_warp_mesh_raycaster

            warp_raycaster = create_warp_mesh_raycaster(
                mesh.vertices,
                mesh.faces,
                device=target_device,
                max_dist_points=len(cands_all),
                max_rays=max(len(rays_all), count * 4),
                memory_budget_bytes=memory_budget_bytes,
                chunk_faces=chunk_faces,
                log=log,
                stats=stats,
            )

    scene = None
    try:
        if warp_raycaster is not None:
            dists_all, hits_all = warp_raycaster.query(
                dist_points=cands_all, rays=rays_all, progress=progress
            )
            assert dists_all is not None and hits_all is not None
        else:
            use_chunked = len(mesh.faces) > _FREESPACE_RAYCAST_CHUNK_FACES
            if not use_chunked:
                verts_f32 = np.ascontiguousarray(mesh.vertices, dtype=np.float32)
                faces_i32 = np.ascontiguousarray(mesh.faces, dtype=np.int32)
                t_mesh = o3d.t.geometry.TriangleMesh()
                t_mesh.vertex.positions = o3d.core.Tensor(verts_f32)
                t_mesh.triangle.indices = o3d.core.Tensor(faces_i32)
                scene = o3d.t.geometry.RaycastingScene()
                scene.add_triangles(t_mesh)
                del verts_f32, faces_i32, t_mesh
                _trim_free_heap_pages()
                dists_all = scene.compute_distance(
                    o3d.core.Tensor(cands_all.astype(np.float32))
                ).numpy()
                hits_all = scene.cast_rays(o3d.core.Tensor(rays_all))["t_hit"].numpy()
            else:
                dists_all, hits_all = _chunked_raycast_queries(
                    mesh.vertices,
                    mesh.faces,
                    dist_points=cands_all,
                    rays=rays_all,
                    progress=progress,
                )
                assert dists_all is not None and hits_all is not None

        n_rep = len(rep_arr)

        def _find_stations(clearance_thresh: float) -> list[np.ndarray]:
            stations_out: list[np.ndarray] = []
            for idx_h, h_m in enumerate(heights):
                h = h_m * units_per_meter
                sl = slice(idx_h * n_rep, (idx_h + 1) * n_rep)
                ok = (dists_all[sl] >= clearance_thresh) & (
                    hits_all[sl] > (h - 0.05 * units_per_meter)
                )
                if np.any(ok):
                    stations_out.extend(cands_all[sl][ok])
            return stations_out

        valid_cands = _find_stations(min_clearance_units)
        if len(valid_cands) < 4:
            valid_cands = _find_stations(0.25 * units_per_meter)
        if not valid_cands:
            return [], 0.0, 0.0, 0.0

        cand_arr = np.asarray(valid_cands, dtype=np.float64)
        max_stations = max(6, count // 3) if n_occupied_cells > 1 else max(6, count // 4)
        selected_idx = [0]
        min_dists = np.linalg.norm(cand_arr - cand_arr[0], axis=1)
        while len(selected_idx) < min(max_stations, len(cand_arr)):
            nxt = int(np.argmax(min_dists))
            if min_dists[nxt] < 0.4 * units_per_meter:
                break
            selected_idx.append(nxt)
            min_dists = np.minimum(min_dists, np.linalg.norm(cand_arr - cand_arr[nxt], axis=1))
        stations = cand_arr[selected_idx]

        pitch = math.radians(-22.0)
        cos_p, sin_p = math.cos(pitch), math.sin(pitch)
        h0, h1 = horiz_idx
        diag_src = float(np.linalg.norm(mesh.bounds[1] - mesh.bounds[0]))
        max_hit = max(diag_src * 1.5, 4.0 * units_per_meter)

        ray_meta: list[tuple[int, np.ndarray, np.ndarray]] = []
        ray_rows: list[np.ndarray] = []
        for s_idx, pos in enumerate(stations):
            for k in range(4):
                az = math.radians(k * 90.0 + (s_idx % 2) * 45.0)
                direction = np.zeros(3, dtype=np.float64)
                direction[h0] = cos_p * math.cos(az)
                direction[h1] = cos_p * math.sin(az)
                direction[up_idx] = sin_p
                ray_meta.append((s_idx, pos, direction))
                ray_rows.append(np.concatenate((pos, direction)).astype(np.float32))
        station_rays = np.asarray(ray_rows, dtype=np.float32)
        if warp_raycaster is not None:
            _, station_hits = warp_raycaster.query(rays=station_rays, progress=progress)
            assert station_hits is not None
        elif scene is None:
            _, station_hits = _chunked_raycast_queries(
                mesh.vertices, mesh.faces, rays=station_rays, progress=progress
            )
            assert station_hits is not None
        else:
            station_hits = scene.cast_rays(o3d.core.Tensor(station_rays))["t_hit"].numpy()
    finally:
        if warp_raycaster is not None:
            warp_raycaster.close()
        scene = None

    def _collect_candidates(clearance_floor: float):
        found = []
        for (s_idx, pos, direction), t_raw in zip(ray_meta, station_hits, strict=True):
            t_hit = float(t_raw)
            # Reject void-facing rays so cameras look at observed geometry.
            if not math.isfinite(t_hit) or t_hit > max_hit:
                continue
            if t_hit >= clearance_floor:
                found.append(
                    (s_idx, t_hit, pos, pos + direction * min(t_hit, 2.0 * units_per_meter))
                )
        return found

    candidates = _collect_candidates(min_ray_clearance_units)
    if len(candidates) < 8:
        candidates = _collect_candidates(0.35 * units_per_meter)
    if not candidates:
        return [], 0.0, 0.0, 0.0

    # Prefer balanced station coverage with moderate finite hit distances.
    # Quantize to 1e-4 m (0.1 mm) so float32 raycast rounding does not flip exact ties.
    candidates.sort(key=lambda x: -round(x[1] / units_per_meter, 4))
    chosen = []
    chosen_ids: set[int] = set()
    per_station: dict[int, int] = {}
    for pass_limit in (2, 3, 4):
        for idx, item in enumerate(candidates):
            if len(chosen) >= count:
                break
            if idx in chosen_ids:
                continue
            if per_station.get(item[0], 0) < pass_limit:
                chosen.append(item)
                chosen_ids.add(idx)
                per_station[item[0]] = per_station.get(item[0], 0) + 1
        if len(chosen) >= count:
            break

    cameras = []
    for _, _, pos_centered, tgt_centered in chosen:
        pos_src = pos_centered + origin
        tgt_src = tgt_centered + origin
        pos_norm = _source_to_normalized(pos_src[None, :], context)[0]
        tgt_norm = _source_to_normalized(tgt_src[None, :], context)[0]
        cameras.append(_camera_matrices(pos_norm, tgt_norm))

    scale = float(context["normalization_scale"])
    meter_scale = scale * units_per_meter
    near = max(0.08 * meter_scale, 1e-4)
    far = max(diag_src * 1.5 * scale, near * 20.0)
    height = int(resolution[1])
    focal = height / (2.0 * math.tan(math.radians(fov_degrees) / 2.0))
    return cameras, focal, near, far


def _exterior_candidate_poses_centered(
    mesh: trimesh.Trimesh,
    source_origin: np.ndarray,
    context: dict[str, Any],
    occupied_cells: list[dict[str, Any]] | None,
    *,
    region_size: float = 16.0,
    max_camera_height_frac: float = 0.78,
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """Build oblique elevated candidate poses as (pos_centered, tgt_centered, pos_norm, tgt_norm)."""
    units_per_meter = 1.0 / float(context.get("meters_per_unit", 1.0))
    scale = float(context["normalization_scale"])
    meter_scale = scale * units_per_meter
    origin = np.asarray(source_origin, dtype=np.float64)

    poses_norm: list[tuple[np.ndarray, np.ndarray]] = []
    if occupied_cells and len(occupied_cells) > 1:
        centers = np.asarray([c["center_xy"] for c in occupied_cells], dtype=np.float64)
        sel_idx = _select_fps_indices(centers, 24)
        chosen_cells = [occupied_cells[i] for i in sel_idx]
        radius = max(region_size * 0.55, 6.0) * meter_scale
        elev = math.radians(28.0)
        for ci, cell in enumerate(chosen_cells):
            target = np.asarray(cell["target"], dtype=np.float64)
            z_max_cam = float(cell["z_max_cam"])
            az_offset = math.radians(45.0) if (ci % 2) else 0.0
            for k in range(4):
                az = az_offset + 2.0 * math.pi * k / 4.0
                cam_pos = target + np.asarray(
                    (
                        radius * math.cos(elev) * math.cos(az),
                        radius * math.cos(elev) * math.sin(az),
                        radius * math.sin(elev),
                    ),
                    dtype=np.float64,
                )
                cam_pos[2] = min(cam_pos[2], z_max_cam)
                poses_norm.append((cam_pos, target))
    else:
        bmin = np.asarray(mesh.bounds[0], dtype=np.float64) + origin
        bmax = np.asarray(mesh.bounds[1], dtype=np.float64) + origin
        corners = np.asarray(
            [
                (x, y, z)
                for x in (bmin[0], bmax[0])
                for y in (bmin[1], bmax[1])
                for z in (bmin[2], bmax[2])
            ],
            dtype=np.float64,
        )
        c_norm = _source_to_normalized(corners, context)
        pmin, pmax = c_norm.min(axis=0), c_norm.max(axis=0)
        z_low = float(pmin[2]) + 0.15 * max(float(pmax[2] - pmin[2]), meter_scale)
        z_max_cam = float(pmin[2]) + max_camera_height_frac * max(
            float(pmax[2] - pmin[2]), meter_scale
        )
        z_max_cam = max(z_max_cam, z_low + 0.5 * meter_scale)
        cx, cy = float(0.5 * (pmin[0] + pmax[0])), float(0.5 * (pmin[1] + pmax[1]))
        dx, dy = float(pmax[0] - pmin[0]), float(pmax[1] - pmin[1])
        span_m = max(dx, dy) / meter_scale
        target = np.asarray((cx, cy, z_low), dtype=np.float64)

        r_inner = max(span_m * 0.45, 3.5) * meter_scale
        r_outer = max(span_m * 0.70, 5.2) * meter_scale
        r_quad = max(span_m * 0.35, 2.8) * meter_scale
        for ring_idx, (n_ring, radius, elev_deg) in enumerate(
            ((4, r_inner, 22.0), (4, r_outer, 40.0))
        ):
            elev = math.radians(elev_deg)
            for i in range(n_ring):
                az = 2.0 * math.pi * (i + 0.5 * ring_idx) / n_ring
                cam_pos = target + np.asarray(
                    (
                        radius * math.cos(elev) * math.cos(az),
                        radius * math.cos(elev) * math.sin(az),
                        radius * math.sin(elev),
                    ),
                    dtype=np.float64,
                )
                cam_pos[2] = min(cam_pos[2], z_max_cam)
                poses_norm.append((cam_pos, target))

        elev_q = math.radians(28.0)
        for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
            q_target = np.asarray((cx + sx * 0.25 * dx, cy + sy * 0.25 * dy, z_low))
            base_az = math.atan2(-sy, -sx)
            for j in range(2):
                az = base_az + (j - 0.5) * math.radians(60.0)
                cam_pos = q_target + np.asarray(
                    (
                        r_quad * math.cos(elev_q) * math.cos(az),
                        r_quad * math.cos(elev_q) * math.sin(az),
                        r_quad * math.sin(elev_q),
                    ),
                    dtype=np.float64,
                )
                cam_pos[2] = min(cam_pos[2], z_max_cam)
                poses_norm.append((cam_pos, q_target))

    result: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    for pos_norm, tgt_norm in poses_norm:
        pos_centered = _normalized_to_source(pos_norm[None, :], context)[0] - origin
        tgt_centered = _normalized_to_source(tgt_norm[None, :], context)[0] - origin
        result.append((pos_centered, tgt_centered, pos_norm, tgt_norm))
    return result


def _plan_visibility_cameras(
    mesh: trimesh.Trimesh,
    source_origin: np.ndarray,
    context: dict[str, Any],
    camera_mode: str,
    resolution: tuple[int, int],
    fov_degrees: float = _SEMANTIC_FOV_DEGREES,
    *,
    occupied_cells: list[dict[str, Any]] | None = None,
    progress: Progress | None = None,
    device: str | torch.device | None = None,
    raycast_backend: str = "auto",
    memory_budget_bytes: int | None = None,
    chunk_faces: int | None = None,
    log=log_message,
    stats: dict[str, Any] | None = None,
) -> tuple[list[tuple[np.ndarray, np.ndarray]], list[int], float, float, float]:
    """Select semantic cameras greedily by newly visible and second-station surface area."""
    if raycast_backend not in {"auto", "cpu", "cuda"}:
        raise ValueError(f"unsupported semantic raycast_backend: {raycast_backend}")
    if not len(mesh.faces):
        return [], [], 0.0, 0.0, 0.0
    from ..mesh_simplification import _trim_free_heap_pages

    n_cells = max(1, len(occupied_cells or []))
    if camera_mode == "indoor_freespace":
        budget = min(96, max(16, 4 * n_cells)) if n_cells > 1 else 16
    elif camera_mode == "auto_surface":
        budget = 4 * min(24, n_cells) if n_cells > 1 else 16
    else:
        budget = min(144, max(32, 6 * n_cells)) if n_cells > 1 else 32

    units_per_meter = 1.0 / float(context.get("meters_per_unit", 1.0))
    scale = float(context["normalization_scale"])
    meter_scale = scale * units_per_meter
    origin = np.asarray(source_origin, dtype=np.float64)
    up_idx = 1 if context["up_axis"] == "Y" else 2
    horiz_idx = [i for i in range(3) if i != up_idx]
    h0, h1 = horiz_idx
    up_vec = np.zeros(3, dtype=np.float64)
    up_vec[up_idx] = 1.0

    diag_src = float(np.linalg.norm(mesh.bounds[1] - mesh.bounds[0]))
    width, height = int(resolution[0]), int(resolution[1])
    focal = height / (2.0 * math.tan(math.radians(fov_degrees) / 2.0))
    near = max(0.08 * meter_scale, 1e-4)
    far = max(diag_src * 2.0 * scale, near * 20.0)
    voxel_size = float(context["voxel_size"])
    hit_tol = max(1.5 * voxel_size, 0.02 * units_per_meter)
    max_eval_dist = max(20.0 * units_per_meter, 0.6 * diag_src)

    # Deterministically sample target faces for visibility scoring.
    max_targets = 25_000
    n_faces = len(mesh.faces)
    if n_faces <= max_targets:
        target_indices = np.arange(n_faces, dtype=np.int64)
    else:
        target_indices = np.linspace(0, n_faces - 1, max_targets, dtype=np.int64)
    tf_sub = mesh.faces[target_indices]
    v0 = np.asarray(mesh.vertices[tf_sub[:, 0]], dtype=np.float64)
    v1 = np.asarray(mesh.vertices[tf_sub[:, 1]], dtype=np.float64)
    v2 = np.asarray(mesh.vertices[tf_sub[:, 2]], dtype=np.float64)
    target_pts = (v0 + v1 + v2) / 3.0
    cross = np.cross(v1 - v0, v2 - v0)
    cross_len = np.linalg.norm(cross, axis=1)
    target_areas = 0.5 * cross_len
    valid_t = cross_len > 1e-12
    target_pts = target_pts[valid_t]
    target_normals = cross[valid_t] / cross_len[valid_t, None]
    target_areas = target_areas[valid_t]
    n_targets = len(target_pts)
    if n_targets == 0:
        return [], [], 0.0, 0.0, 0.0
    target_norm = _source_to_normalized(target_pts + origin, context)

    # Build indoor/eye-level station representatives before constructing the BVH.
    indoor_reps: list[np.ndarray] = []
    if camera_mode in ("indoor_freespace", "combined"):
        cell_size = 1.75 if n_cells > 1 else 1.25
        cell_size_units = cell_size * units_per_meter
        cell_points: dict[tuple[int, int], list[np.ndarray]] = {}
        for start, _, centroids, normals in _iter_face_geometry(mesh.vertices, mesh.faces):
            if progress is not None:
                progress.update(
                    start, len(mesh.faces), detail="finding visibility camera stations by face"
                )
            upward = normals[:, up_idx] >= 0.7
            if not np.any(upward):
                continue
            up_pts = centroids[upward]
            bins = np.floor((up_pts[:, horiz_idx] + origin[horiz_idx]) / cell_size_units).astype(
                np.int64
            )
            up_pts_f32 = up_pts.astype(np.float32)
            unique_bins, inv = np.unique(bins, axis=0, return_inverse=True)
            inv = inv.ravel()
            for idx, b in enumerate(unique_bins):
                key = (int(b[0]), int(b[1]))
                cell_points.setdefault(key, []).append(up_pts_f32[inv == idx])

        for key in sorted(cell_points):
            chunks = cell_points[key]
            if sum(len(chunk) for chunk in chunks) < 5:
                continue
            c_pts = np.concatenate(chunks, axis=0)
            p10, p90 = np.percentile(c_pts[:, up_idx], (10, 90))
            if float(p90 - p10) >= 2.2 * units_per_meter:
                percentiles = (15.0, 75.0)
            else:
                percentiles = (20.0,)
            for pct in percentiles:
                target_h = float(np.percentile(c_pts[:, up_idx], pct))
                pick = int(np.argmin(np.abs(c_pts[:, up_idx] - target_h)))
                indoor_reps.append(c_pts[pick].astype(np.float64))
        cell_points.clear()

    exterior_poses: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    if camera_mode in ("auto_surface", "combined"):
        exterior_poses = _exterior_candidate_poses_centered(
            mesh, source_origin, context, occupied_cells
        )

    ray_batch_size = 2_000_000
    warp_raycaster = None
    if raycast_backend in {"auto", "cuda"}:
        target_device = torch.device(device) if device is not None else torch.device("cuda:0")
        if target_device.type != "cuda" or not torch.cuda.is_available():
            if raycast_backend == "cuda":
                raise RuntimeError(
                    "semantic.raycast_backend 'cuda' requires an available CUDA device "
                    f"(got {target_device})"
                )
        else:
            from .._semantic_raycast_warp import create_warp_mesh_raycaster

            warp_raycaster = create_warp_mesh_raycaster(
                mesh.vertices,
                mesh.faces,
                device=target_device,
                max_dist_points=max(1, len(indoor_reps) * 2 + len(exterior_poses)),
                max_rays=ray_batch_size,
                memory_budget_bytes=memory_budget_bytes,
                chunk_faces=chunk_faces,
                log=log,
                stats=stats,
            )

    scene = None
    try:
        if warp_raycaster is None and n_faces <= _FREESPACE_RAYCAST_CHUNK_FACES:
            verts_f32 = np.ascontiguousarray(mesh.vertices, dtype=np.float32)
            faces_i32 = np.ascontiguousarray(mesh.faces, dtype=np.int32)
            t_mesh = o3d.t.geometry.TriangleMesh()
            t_mesh.vertex.positions = o3d.core.Tensor(verts_f32)
            t_mesh.triangle.indices = o3d.core.Tensor(faces_i32)
            scene = o3d.t.geometry.RaycastingScene()
            scene.add_triangles(t_mesh)
            del verts_f32, faces_i32, t_mesh
            _trim_free_heap_pages()

        def _query(
            dist_points: np.ndarray | None = None,
            rays: np.ndarray | None = None,
        ) -> tuple[np.ndarray | None, np.ndarray | None]:
            if warp_raycaster is not None:
                return warp_raycaster.query(dist_points=dist_points, rays=rays, progress=progress)
            if scene is not None:
                d_out = (
                    scene.compute_distance(
                        o3d.core.Tensor(np.ascontiguousarray(dist_points, dtype=np.float32))
                    ).numpy()
                    if dist_points is not None and len(dist_points)
                    else None
                )
                r_out = (
                    scene.cast_rays(o3d.core.Tensor(np.ascontiguousarray(rays, dtype=np.float32)))[
                        "t_hit"
                    ].numpy()
                    if rays is not None and len(rays)
                    else None
                )
                return d_out, r_out
            return _chunked_raycast_queries(
                mesh.vertices,
                mesh.faces,
                dist_points=dist_points,
                rays=rays,
                progress=progress,
            )

        # Each candidate is (station_id, pos_centered, R, w2c).
        candidates: list[tuple[int, np.ndarray, np.ndarray, np.ndarray]] = []
        next_station_id = 0

        if indoor_reps:
            rep_arr = np.asarray(indoor_reps, dtype=np.float64)
            starts = rep_arr + up_vec * (0.1 * units_per_meter)
            heights = (1.35, 1.85)
            cands_all = np.vstack([rep_arr + up_vec * (h_m * units_per_meter) for h_m in heights])
            rays_all = np.vstack(
                [np.hstack((starts, np.broadcast_to(up_vec, starts.shape))) for _ in heights]
            ).astype(np.float32)
            dists_all, hits_all = _query(dist_points=cands_all, rays=rays_all)
            assert dists_all is not None and hits_all is not None
            n_rep = len(rep_arr)

            def _find_stations(clearance_thresh: float) -> list[np.ndarray]:
                out_s: list[np.ndarray] = []
                for idx_h, h_m in enumerate(heights):
                    h = h_m * units_per_meter
                    sl = slice(idx_h * n_rep, (idx_h + 1) * n_rep)
                    ok = (dists_all[sl] >= clearance_thresh) & (
                        hits_all[sl] > (h - 0.05 * units_per_meter)
                    )
                    if np.any(ok):
                        out_s.extend(cands_all[sl][ok])
                return out_s

            valid_cands = _find_stations(0.35 * units_per_meter)
            if len(valid_cands) < 4:
                valid_cands = _find_stations(0.25 * units_per_meter)

            if valid_cands:
                cand_arr = np.asarray(valid_cands, dtype=np.float64)
                max_stations = min(len(cand_arr), max(16, budget // 2))
                selected_idx = [0]
                min_dists = np.linalg.norm(cand_arr - cand_arr[0], axis=1)
                while len(selected_idx) < max_stations:
                    nxt = int(np.argmax(min_dists))
                    if min_dists[nxt] < 0.6 * units_per_meter:
                        break
                    selected_idx.append(nxt)
                    min_dists = np.minimum(
                        min_dists, np.linalg.norm(cand_arr - cand_arr[nxt], axis=1)
                    )
                stations = cand_arr[selected_idx]

                # 6 azimuths (60° spacing, staggered) x 3 pitches (-30°, 0°, +30°).
                pitches_deg = (-30.0, 0.0, 30.0)
                ray_meta: list[tuple[int, np.ndarray, np.ndarray]] = []
                ray_rows: list[np.ndarray] = []
                for s_idx, pos in enumerate(stations):
                    sid = next_station_id + s_idx
                    stagger = 30.0 if (s_idx % 2) else 0.0
                    for k in range(6):
                        az = math.radians(k * 60.0 + stagger)
                        cos_az, sin_az = math.cos(az), math.sin(az)
                        for p_deg in pitches_deg:
                            pitch = math.radians(p_deg)
                            cos_p, sin_p = math.cos(pitch), math.sin(pitch)
                            direction = np.zeros(3, dtype=np.float64)
                            direction[h0] = cos_p * cos_az
                            direction[h1] = cos_p * sin_az
                            direction[up_idx] = sin_p
                            ray_meta.append((sid, pos, direction))
                            ray_rows.append(np.concatenate((pos, direction)).astype(np.float32))
                next_station_id += len(stations)

                _, station_hits = _query(rays=np.asarray(ray_rows, dtype=np.float32))
                assert station_hits is not None
                min_forward = 0.35 * units_per_meter
                for (sid, pos_centered, direction), t_raw in zip(
                    ray_meta, station_hits, strict=True
                ):
                    t_hit = float(t_raw)
                    # Reject point-blank wall stares; allow infinite upward rays.
                    if math.isfinite(t_hit) and t_hit < min_forward:
                        continue
                    tgt_centered = pos_centered + direction * (2.0 * units_per_meter)
                    pos_norm = _source_to_normalized((pos_centered + origin)[None, :], context)[0]
                    tgt_norm = _source_to_normalized((tgt_centered + origin)[None, :], context)[0]
                    R_mat, w2c_mat = _camera_matrices(pos_norm, tgt_norm)
                    candidates.append((sid, pos_centered, R_mat, w2c_mat))

        if exterior_poses:
            ext_positions = np.asarray([p[0] for p in exterior_poses], dtype=np.float64)
            ext_dists, _ = _query(dist_points=ext_positions)
            assert ext_dists is not None
            min_ext_clear = 0.35 * units_per_meter
            for idx_e, (pos_centered, _, pos_norm, tgt_norm) in enumerate(exterior_poses):
                if float(ext_dists[idx_e]) < min_ext_clear:
                    continue
                R_mat, w2c_mat = _camera_matrices(pos_norm, tgt_norm)
                candidates.append((next_station_id, pos_centered, R_mat, w2c_mat))
                next_station_id += 1

        if not candidates:
            return [], [], 0.0, 0.0, 0.0

        # Batched visibility scoring across all candidates against sampled target faces.
        cand_vis_lists: list[list[np.ndarray]] = [[] for _ in candidates]
        pending_rays: list[np.ndarray] = []
        pending_dists: list[np.ndarray] = []
        pending_cids: list[np.ndarray] = []
        pending_tids: list[np.ndarray] = []
        pending_count = 0

        def _flush() -> None:
            nonlocal pending_count
            if not pending_rays:
                return
            rays_all = np.concatenate(pending_rays, axis=0)
            dists_all = np.concatenate(pending_dists, axis=0)
            cids_all = np.concatenate(pending_cids, axis=0)
            tids_all = np.concatenate(pending_tids, axis=0)
            pending_rays.clear()
            pending_dists.clear()
            pending_cids.clear()
            pending_tids.clear()
            pending_count = 0

            for r0 in range(0, len(rays_all), ray_batch_size):
                r1 = min(r0 + ray_batch_size, len(rays_all))
                _, hits = _query(rays=rays_all[r0:r1])
                assert hits is not None
                unocc = hits >= (dists_all[r0:r1] - hit_tol)
                if not np.any(unocc):
                    continue
                vis_c = cids_all[r0:r1][unocc]
                vis_t = tids_all[r0:r1][unocc]
                order_c = np.argsort(vis_c, kind="mergesort")
                vis_c_s = vis_c[order_c]
                vis_t_s = vis_t[order_c]
                breaks = np.flatnonzero(vis_c_s[1:] != vis_c_s[:-1]) + 1
                starts_c = np.r_[0, breaks]
                ends_c = np.r_[breaks, len(vis_c_s)]
                for s_c, e_c in zip(starts_c, ends_c, strict=True):
                    cand_vis_lists[int(vis_c_s[s_c])].append(vis_t_s[s_c:e_c])

        for ci, (_, pos_centered, _, w2c) in enumerate(candidates):
            R_mat = w2c[:3, :3]
            t_vec = w2c[:3, 3]
            pts_cam = target_norm @ R_mat.T + t_vec
            z = pts_cam[:, 2]
            in_z = (z >= near) & (z <= far)
            if not np.any(in_z):
                continue
            idx_z = np.flatnonzero(in_z)
            zc = z[idx_z]
            u = focal * pts_cam[idx_z, 0] / zc + width * 0.5
            v = focal * pts_cam[idx_z, 1] / zc + height * 0.5
            in_img = (u >= 0.0) & (u < width) & (v >= 0.0) & (v < height)
            if not np.any(in_img):
                continue
            t_idx = idx_z[in_img]
            vec = pos_centered[None, :] - target_pts[t_idx]
            dists = np.linalg.norm(vec, axis=1)
            in_range = (dists > 1e-6) & (dists <= max_eval_dist)
            if not np.any(in_range):
                continue
            t_idx = t_idx[in_range]
            vec = vec[in_range]
            dists = dists[in_range]
            cos_inc = np.sum(target_normals[t_idx] * vec, axis=1) / dists
            front = cos_inc >= 0.15
            if not np.any(front):
                continue
            t_idx = t_idx[front]
            vec = vec[front]
            dists = dists[front]
            dirs = -vec / dists[:, None]
            origins = np.broadcast_to(pos_centered, dirs.shape)
            pending_rays.append(np.hstack((origins, dirs)).astype(np.float32))
            pending_dists.append(dists.astype(np.float32))
            pending_cids.append(np.full(len(t_idx), ci, dtype=np.int32))
            pending_tids.append(t_idx.astype(np.int32))
            pending_count += len(t_idx)
            if pending_count >= ray_batch_size:
                _flush()
        _flush()
    finally:
        if warp_raycaster is not None:
            warp_raycaster.close()
        scene = None

    cand_vis = [
        np.concatenate(parts, axis=0) if parts else np.empty(0, dtype=np.int32)
        for parts in cand_vis_lists
    ]
    n_cands = len(candidates)
    n_stations = next_station_id
    seen_count = np.zeros(n_targets, dtype=np.int32)
    seen_by_station = np.zeros((n_stations, n_targets), dtype=bool)
    chosen_mask = np.zeros(n_cands, dtype=bool)
    selected_cameras: list[tuple[np.ndarray, np.ndarray]] = []
    selected_station_ids: list[int] = []
    station_remap: dict[int, int] = {}

    for _ in range(min(budget, n_cands)):
        best_ci = -1
        best_score = 0.0
        for ci in range(n_cands):
            if chosen_mask[ci]:
                continue
            pts = cand_vis[ci]
            if not len(pts):
                continue
            sid = candidates[ci][0]
            fresh = pts[~seen_by_station[sid, pts]]
            if not len(fresh):
                continue
            sc = seen_count[fresh]
            gains = np.where(sc == 0, 1.0, np.where(sc == 1, 1.25, 0.05))
            score = float(np.dot(target_areas[fresh], gains))
            if score > best_score:
                best_score = score
                best_ci = ci
        if best_ci < 0:
            break
        chosen_mask[best_ci] = True
        sid, _, R_mat, w2c_mat = candidates[best_ci]
        pts = cand_vis[best_ci]
        fresh = pts[~seen_by_station[sid, pts]]
        seen_by_station[sid, fresh] = True
        seen_count[fresh] += 1
        if sid not in station_remap:
            station_remap[sid] = len(station_remap)
        selected_cameras.append((R_mat, w2c_mat))
        selected_station_ids.append(station_remap[sid])

    return selected_cameras, selected_station_ids, focal, near, far
