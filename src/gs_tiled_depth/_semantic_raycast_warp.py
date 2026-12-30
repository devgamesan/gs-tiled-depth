"""Warp wp.Mesh BVH CUDA kernels for semantic camera placement raycasts."""

from __future__ import annotations

import gc
import time
from typing import Any

import numpy as np
import torch
import warp as wp

from .console import Progress
from .console import log as log_message

wp.set_module_options({"enable_backward": False, "fuse_fp": False})

_TARGET_DEVICE_VRAM_BYTES = 8192 * 1024 * 1024
_BUDGET_HEADROOM_FRACTION = 0.25
_BUDGET_RESERVE_BYTES = 256 * 1024 * 1024
_MIN_CHUNK_FACES = 250_000
_ESTIMATED_BVH_BYTES_PER_FACE = 224
_MAX_SAFE_QUERY_DIST = 1e15


@wp.kernel
def _mesh_compute_distance_kernel(
    mesh_id: wp.uint64,
    points: wp.array[wp.vec3f],
    max_dist: wp.float32,
    out_dists: wp.array[wp.float32],
):
    i = wp.tid()
    p = points[i]
    face = wp.int32(0)
    bary_u = wp.float32(0.0)
    bary_v = wp.float32(0.0)
    if wp.mesh_query_point_no_sign(mesh_id, p, max_dist, face, bary_u, bary_v):
        closest = wp.mesh_eval_position(mesh_id, face, bary_u, bary_v)
        out_dists[i] = wp.length(p - closest)
    else:
        out_dists[i] = wp.inf


@wp.kernel
def _mesh_cast_rays_kernel(
    mesh_id: wp.uint64,
    ray_origins: wp.array[wp.vec3f],
    ray_dirs: wp.array[wp.vec3f],
    max_t: wp.float32,
    out_hits: wp.array[wp.float32],
):
    i = wp.tid()
    origin = ray_origins[i]
    direction = ray_dirs[i]
    dir_len = wp.length(direction)
    if dir_len <= wp.float32(0.0):
        out_hits[i] = wp.inf
        return
    is_unit = wp.abs(dir_len - wp.float32(1.0)) <= wp.float32(1e-6)
    dir_unit = direction if is_unit else (direction / dir_len)
    scaled_max_t = max_t if is_unit else (max_t * dir_len)
    if scaled_max_t > wp.float32(_MAX_SAFE_QUERY_DIST):
        scaled_max_t = wp.float32(_MAX_SAFE_QUERY_DIST)
    t = wp.float32(0.0)
    bary_u = wp.float32(0.0)
    bary_v = wp.float32(0.0)
    sign = wp.float32(0.0)
    normal = wp.vec3f()
    face = wp.int32(0)
    if wp.mesh_query_ray(
        mesh_id, origin, dir_unit, scaled_max_t, t, bary_u, bary_v, sign, normal, face
    ):
        out_hits[i] = t if is_unit else (t / dir_len)
    else:
        out_hits[i] = wp.inf


def estimate_mesh_bvh_gpu_bytes(
    num_vertices: int,
    num_faces: int,
    num_dist_points: int = 0,
    num_rays: int = 0,
) -> int:
    """Estimate GPU VRAM required for mesh buffers, LBVH build, queries, and headroom."""
    # vertex positions (3*f32), flattened triangle indices (3*i32), LBVH nodes/scratch
    mesh_bytes = max(0, int(num_vertices)) * 12 + max(0, int(num_faces)) * (
        12 + _ESTIMATED_BVH_BYTES_PER_FACE
    )
    # dist points: vec3f + f32; rays: origin vec3f + dir vec3f + f32
    query_bytes = max(0, int(num_dist_points)) * 16 + max(0, int(num_rays)) * 28
    subtotal = mesh_bytes + query_bytes
    return subtotal + int(subtotal * _BUDGET_HEADROOM_FRACTION) + _BUDGET_RESERVE_BYTES


def available_raycast_gpu_budget(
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


def _safe_query_bound(
    bbox_min: np.ndarray,
    bbox_max: np.ndarray,
    query_points: np.ndarray | None = None,
) -> float:
    """Compute a finite float32-safe upper bound distance covering the mesh and queries."""
    diag = float(np.linalg.norm(bbox_max - bbox_min))
    max_span = diag
    if query_points is not None and len(query_points):
        q_min = np.min(query_points, axis=0).astype(np.float64)
        q_max = np.max(query_points, axis=0).astype(np.float64)
        combined_min = np.minimum(bbox_min, q_min)
        combined_max = np.maximum(bbox_max, q_max)
        max_span = max(max_span, float(np.linalg.norm(combined_max - combined_min)))
    bound = max(1e6, 10.0 * max_span)
    return float(min(_MAX_SAFE_QUERY_DIST, bound))


class WarpMeshRaycaster:
    """Reusable Warp wp.Mesh BVH helper supporting single-mesh and face-chunked queries."""

    def __init__(
        self,
        vertices: np.ndarray,
        faces: np.ndarray,
        *,
        torch_device: torch.device,
        mode: str,
        chunk_faces: int,
        budget_bytes: int,
        estimated_bytes: int,
        log=log_message,
        stats: dict[str, Any] | None = None,
    ) -> None:
        self._vertices = vertices
        self._faces = faces
        self._torch_device = torch_device
        dev_index = (
            torch_device.index if torch_device.index is not None else torch.cuda.current_device()
        )
        self._wp_device = f"cuda:{dev_index}"
        self._mode = mode
        self._chunk_faces = max(1, int(chunk_faces))
        self._budget_bytes = budget_bytes
        self._estimated_bytes = estimated_bytes
        self._log = log
        self._stats = stats
        self._closed = False

        self._t_start = time.perf_counter()
        self._bbox_min = np.min(vertices, axis=0).astype(np.float64)
        self._bbox_max = np.max(vertices, axis=0).astype(np.float64)

        self._mesh: wp.Mesh | None = None
        self._verts_t: torch.Tensor | None = None
        self._faces_t: torch.Tensor | None = None
        self._verts_wp: wp.array | None = None
        self._faces_wp: wp.array | None = None
        self._peak_torch_allocated = 0
        self._min_free_vram: int | None = None

        with torch.cuda.device(self._torch_device):
            free_before, _ = torch.cuda.mem_get_info(self._torch_device)
        self._min_free_vram = int(free_before)
        if self._stats is not None:
            self._stats["mode"] = mode
            self._stats["chunk_faces"] = self._chunk_faces
            self._stats["num_chunks"] = 0
            self._stats["estimated_gpu_bytes"] = estimated_bytes
            self._stats["gpu_budget_bytes"] = budget_bytes
            self._stats["free_vram_before_bytes"] = int(free_before)
            self._stats["min_free_vram_bytes"] = int(free_before)
            self._stats["peak_torch_allocated_bytes"] = 0
            self._stats["upload_seconds"] = 0.0
            self._stats["bvh_build_seconds"] = 0.0
            self._stats["query_seconds"] = 0.0
            self._stats["download_seconds"] = 0.0

    def __enter__(self) -> WarpMeshRaycaster:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def _record_vram_sample(self) -> None:
        with torch.cuda.device(self._torch_device):
            free_now, _ = torch.cuda.mem_get_info(self._torch_device)
            alloc_now = int(torch.cuda.memory_allocated(self._torch_device))
        free_now_i = int(free_now)
        if self._min_free_vram is None or free_now_i < self._min_free_vram:
            self._min_free_vram = free_now_i
        if alloc_now > self._peak_torch_allocated:
            self._peak_torch_allocated = alloc_now
        if self._stats is not None:
            self._stats["min_free_vram_bytes"] = self._min_free_vram
            self._stats["peak_torch_allocated_bytes"] = self._peak_torch_allocated

    def _build_mesh_on_gpu(
        self, verts_f32: np.ndarray, faces_i32_flat: np.ndarray
    ) -> tuple[torch.Tensor, torch.Tensor, wp.array, wp.array, wp.Mesh]:
        cuda_stream = torch.cuda.current_stream(self._torch_device)
        t0 = time.perf_counter()
        verts_t = torch.from_numpy(verts_f32).to(device=self._torch_device, dtype=torch.float32)
        faces_t = torch.from_numpy(faces_i32_flat).to(device=self._torch_device, dtype=torch.int32)
        cuda_stream.synchronize()
        if self._stats is not None:
            self._stats["upload_seconds"] += time.perf_counter() - t0

        verts_wp = wp.from_torch(verts_t, dtype=wp.vec3f, requires_grad=False)
        faces_wp = wp.from_torch(faces_t, dtype=wp.int32, requires_grad=False)

        t0 = time.perf_counter()
        mesh = wp.Mesh(points=verts_wp, indices=faces_wp, bvh_constructor="lbvh")
        wp.synchronize_device(self._wp_device)
        if self._stats is not None:
            self._stats["bvh_build_seconds"] += time.perf_counter() - t0
            self._stats["num_chunks"] += 1
        self._record_vram_sample()
        return verts_t, faces_t, verts_wp, faces_wp, mesh

    def _ensure_single_mesh(self) -> wp.Mesh:
        if self._mesh is not None:
            return self._mesh
        verts_f32 = np.ascontiguousarray(self._vertices, dtype=np.float32)
        faces_i32_flat = np.ascontiguousarray(self._faces, dtype=np.int32).ravel()
        verts_t, faces_t, verts_wp, faces_wp, mesh = self._build_mesh_on_gpu(
            verts_f32, faces_i32_flat
        )
        self._verts_t = verts_t
        self._faces_t = faces_t
        self._verts_wp = verts_wp
        self._faces_wp = faces_wp
        self._mesh = mesh
        return mesh

    def _run_queries_on_mesh(
        self,
        mesh: wp.Mesh,
        *,
        dist_points_f32: np.ndarray | None,
        ray_origins_f32: np.ndarray | None,
        ray_dirs_f32: np.ndarray | None,
        max_dist: float,
        max_t: float,
    ) -> tuple[np.ndarray | None, np.ndarray | None]:
        cuda_stream = torch.cuda.current_stream(self._torch_device)
        wp_stream = wp.stream_from_torch(cuda_stream)
        dists_out: np.ndarray | None = None
        hits_out: np.ndarray | None = None

        if dist_points_f32 is not None and len(dist_points_f32):
            pts_t: torch.Tensor | None = None
            out_d_t: torch.Tensor | None = None
            try:
                t0 = time.perf_counter()
                pts_t = torch.from_numpy(dist_points_f32).to(
                    device=self._torch_device, dtype=torch.float32
                )
                out_d_t = torch.empty(
                    (len(dist_points_f32),), dtype=torch.float32, device=self._torch_device
                )
                cuda_stream.synchronize()
                if self._stats is not None:
                    self._stats["upload_seconds"] += time.perf_counter() - t0

                t0 = time.perf_counter()
                wp.launch(
                    _mesh_compute_distance_kernel,
                    dim=len(dist_points_f32),
                    inputs=[
                        mesh.id,
                        wp.from_torch(pts_t, dtype=wp.vec3f, requires_grad=False),
                        wp.float32(max_dist),
                        wp.from_torch(out_d_t, requires_grad=False),
                    ],
                    stream=wp_stream,
                )
                cuda_stream.synchronize()
                if self._stats is not None:
                    self._stats["query_seconds"] += time.perf_counter() - t0
                self._record_vram_sample()

                t0 = time.perf_counter()
                dists_out = out_d_t.cpu().numpy()
                if self._stats is not None:
                    self._stats["download_seconds"] += time.perf_counter() - t0
            finally:
                del pts_t, out_d_t

        if ray_origins_f32 is not None and ray_dirs_f32 is not None and len(ray_origins_f32):
            ro_t: torch.Tensor | None = None
            rd_t: torch.Tensor | None = None
            out_t_t: torch.Tensor | None = None
            try:
                t0 = time.perf_counter()
                ro_t = torch.from_numpy(ray_origins_f32).to(
                    device=self._torch_device, dtype=torch.float32
                )
                rd_t = torch.from_numpy(ray_dirs_f32).to(
                    device=self._torch_device, dtype=torch.float32
                )
                out_t_t = torch.empty(
                    (len(ray_origins_f32),), dtype=torch.float32, device=self._torch_device
                )
                cuda_stream.synchronize()
                if self._stats is not None:
                    self._stats["upload_seconds"] += time.perf_counter() - t0

                t0 = time.perf_counter()
                wp.launch(
                    _mesh_cast_rays_kernel,
                    dim=len(ray_origins_f32),
                    inputs=[
                        mesh.id,
                        wp.from_torch(ro_t, dtype=wp.vec3f, requires_grad=False),
                        wp.from_torch(rd_t, dtype=wp.vec3f, requires_grad=False),
                        wp.float32(max_t),
                        wp.from_torch(out_t_t, requires_grad=False),
                    ],
                    stream=wp_stream,
                )
                cuda_stream.synchronize()
                if self._stats is not None:
                    self._stats["query_seconds"] += time.perf_counter() - t0
                self._record_vram_sample()

                t0 = time.perf_counter()
                hits_out = out_t_t.cpu().numpy()
                if self._stats is not None:
                    self._stats["download_seconds"] += time.perf_counter() - t0
            finally:
                del ro_t, rd_t, out_t_t

        return dists_out, hits_out

    def query(
        self,
        *,
        dist_points: np.ndarray | None = None,
        rays: np.ndarray | None = None,
        progress: Progress | None = None,
    ) -> tuple[np.ndarray | None, np.ndarray | None]:
        """Run batched unsigned distance and/or ray hit queries on the mesh."""
        if self._closed:
            raise RuntimeError("WarpMeshRaycaster has already been closed")

        dist_points_f32 = (
            np.ascontiguousarray(dist_points, dtype=np.float32)
            if dist_points is not None and len(dist_points)
            else None
        )
        ray_origins_f32: np.ndarray | None = None
        ray_dirs_f32: np.ndarray | None = None
        if rays is not None and len(rays):
            rays_f32 = np.ascontiguousarray(rays, dtype=np.float32)
            ray_origins_f32 = np.ascontiguousarray(rays_f32[:, :3], dtype=np.float32)
            ray_dirs_f32 = np.ascontiguousarray(rays_f32[:, 3:6], dtype=np.float32)

        empty_dists = (
            np.full(len(dist_points), np.inf, dtype=np.float32) if dist_points is not None else None
        )
        empty_hits = np.full(len(rays), np.inf, dtype=np.float32) if rays is not None else None
        if dist_points_f32 is None and ray_origins_f32 is None:
            return empty_dists, empty_hits

        max_dist = _safe_query_bound(self._bbox_min, self._bbox_max, dist_points_f32)
        max_t = _safe_query_bound(self._bbox_min, self._bbox_max, ray_origins_f32)

        with torch.cuda.device(self._torch_device):
            if self._mode == "single":
                mesh = self._ensure_single_mesh()
                dists, hits = self._run_queries_on_mesh(
                    mesh,
                    dist_points_f32=dist_points_f32,
                    ray_origins_f32=ray_origins_f32,
                    ray_dirs_f32=ray_dirs_f32,
                    max_dist=max_dist,
                    max_t=max_t,
                )
                return (
                    dists if dists is not None else empty_dists,
                    hits if hits is not None else empty_hits,
                )

            min_dists = empty_dists
            min_hits = empty_hits
            n_verts = len(self._vertices)
            n_faces = len(self._faces)
            step = self._chunk_faces
            for start in range(0, n_faces, step):
                if progress is not None:
                    progress.update(start, n_faces, detail="raycasting camera clearance by face")
                sub_faces = self._faces[start : start + step]
                used = np.zeros(n_verts, dtype=bool)
                used[sub_faces] = True
                remap = np.cumsum(used, dtype=np.int32)
                remap -= 1
                verts_f32 = np.ascontiguousarray(self._vertices[used], dtype=np.float32)
                faces_i32_flat = np.ascontiguousarray(remap[sub_faces], dtype=np.int32).ravel()
                del used, remap, sub_faces

                verts_t = faces_t = verts_wp = faces_wp = mesh = None
                try:
                    verts_t, faces_t, verts_wp, faces_wp, mesh = self._build_mesh_on_gpu(
                        verts_f32, faces_i32_flat
                    )
                    del verts_f32, faces_i32_flat
                    chunk_dists, chunk_hits = self._run_queries_on_mesh(
                        mesh,
                        dist_points_f32=dist_points_f32,
                        ray_origins_f32=ray_origins_f32,
                        ray_dirs_f32=ray_dirs_f32,
                        max_dist=max_dist,
                        max_t=max_t,
                    )
                    if min_dists is not None and chunk_dists is not None:
                        np.minimum(min_dists, chunk_dists, out=min_dists)
                    if min_hits is not None and chunk_hits is not None:
                        np.minimum(min_hits, chunk_hits, out=min_hits)
                finally:
                    del mesh, verts_wp, faces_wp, verts_t, faces_t
                    wp.synchronize_device(self._wp_device)
            return min_dists, min_hits

    def close(self) -> None:
        """Release all Warp mesh/BVH and PyTorch CUDA buffers."""
        if self._closed:
            return
        self._closed = True
        try:
            if torch.cuda.is_available():
                with torch.cuda.device(self._torch_device):
                    wp.synchronize_device(self._wp_device)
        finally:
            self._mesh = None
            self._verts_wp = None
            self._faces_wp = None
            self._verts_t = None
            self._faces_t = None
            gc.collect()
            if torch.cuda.is_available():
                with torch.cuda.device(self._torch_device):
                    # Synchronize after freeing wp.Mesh so stream-ordered mempool frees return to CUDA.
                    wp.synchronize_device(self._wp_device)
                    torch.cuda.empty_cache()
                    free_after, _ = torch.cuda.mem_get_info(self._torch_device)
                    if self._stats is not None:
                        self._stats["free_vram_after_bytes"] = int(free_after)
                        self._stats["total_seconds"] = time.perf_counter() - self._t_start


def create_warp_mesh_raycaster(
    vertices: np.ndarray,
    faces: np.ndarray,
    *,
    device: str | torch.device = "cuda:0",
    max_dist_points: int = 0,
    max_rays: int = 0,
    memory_budget_bytes: int | None = None,
    chunk_faces: int | None = None,
    log=log_message,
    stats: dict[str, Any] | None = None,
) -> WarpMeshRaycaster | None:
    """Create a WarpMeshRaycaster if CUDA is available and the mesh/chunk fits in VRAM.

    Returns None when the GPU path is unsupported or exceeds the VRAM budget,
    signaling the caller to fall back to the CPU Open3D RaycastingScene path.
    """
    n_verts = len(vertices)
    n_faces = len(faces)
    if n_verts == 0 or n_faces == 0:
        return None

    int32_max = np.iinfo(np.int32).max
    if n_verts > int32_max or n_faces * 3 > int32_max:
        log("[semantic] scene exceeds int32 index limits for Warp raycast; falling back to CPU")
        return None

    torch_device = torch.device(device)
    if torch_device.type != "cuda" or not torch.cuda.is_available():
        log("[semantic] CUDA device unavailable for Warp raycast; falling back to CPU")
        return None

    budget = available_raycast_gpu_budget(torch_device, memory_budget_bytes=memory_budget_bytes)
    full_required = estimate_mesh_bvh_gpu_bytes(
        n_verts, n_faces, num_dist_points=max_dist_points, num_rays=max_rays
    )

    if chunk_faces is None and full_required <= budget:
        mode = "single"
        effective_chunk = n_faces
        required = full_required
    else:
        mode = "chunked"
        if chunk_faces is not None:
            effective_chunk = min(n_faces, max(1, int(chunk_faces)))
            min_chunk = min(_MIN_CHUNK_FACES, effective_chunk)
        else:
            effective_chunk = min(n_faces, max(_MIN_CHUNK_FACES, n_faces // 2))
            min_chunk = min(_MIN_CHUNK_FACES, n_faces)
        chunk_verts = min(n_verts, effective_chunk * 3)
        required = estimate_mesh_bvh_gpu_bytes(
            chunk_verts, effective_chunk, num_dist_points=max_dist_points, num_rays=max_rays
        )
        while required > budget and effective_chunk > min_chunk:
            effective_chunk = max(min_chunk, effective_chunk // 2)
            chunk_verts = min(n_verts, effective_chunk * 3)
            required = estimate_mesh_bvh_gpu_bytes(
                chunk_verts, effective_chunk, num_dist_points=max_dist_points, num_rays=max_rays
            )

    if stats is not None:
        stats["estimated_gpu_bytes"] = required
        stats["gpu_budget_bytes"] = budget
        stats["mode"] = mode
        stats["chunk_faces"] = effective_chunk

    if required > budget:
        log(
            f"[semantic] Warp raycast VRAM estimate ({required / 1024**2:.1f} MiB) exceeds budget "
            f"({budget / 1024**2:.1f} MiB); falling back to CPU"
        )
        return None

    wp.init()
    log(
        f"[semantic] raycasting camera clearance on {torch_device} "
        f"(Warp wp.Mesh {mode}, faces={n_faces:,}, chunk={effective_chunk:,}, "
        f"est={required / 1024**2:.1f} MiB, budget={budget / 1024**2:.1f} MiB)"
    )
    return WarpMeshRaycaster(
        vertices,
        faces,
        torch_device=torch_device,
        mode=mode,
        chunk_faces=effective_chunk,
        budget_bytes=budget,
        estimated_bytes=required,
        log=log,
        stats=stats,
    )
