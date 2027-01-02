"""Warp CUDA kernels for Taubin smoothing with IEEE-preserving safety checks."""

from __future__ import annotations

import gc
import math
from typing import Any

import numpy as np
import torch
import warp as wp

from .console import Progress
from .console import log as log_message

wp.set_module_options({"enable_backward": False, "fuse_fp": False})

_MIN_AREA2 = (2e-12) ** 2
_MIN_AREA_RATIO2 = 0.15**2
_SMOOTH_MAX_RETRIES = 8
_TARGET_DEVICE_VRAM_BYTES = 8192 * 1024 * 1024
_BUDGET_HEADROOM_FRACTION = 0.25
_BUDGET_RESERVE_BYTES = 256 * 1024 * 1024
_ORIGIN_CHUNK_SIZE = 524_288


@wp.func
def _coordinate(
    value: wp.float64, origin: wp.float64, center: wp.float64, space: int
) -> wp.float64:
    if space == 0:
        return value
    if space == 1:
        return wp.float64(wp.float32(value + origin))
    return wp.float64(wp.float32((value + origin) - center)) + center


@wp.func
def _unsafe(
    nx: wp.float64,
    ny: wp.float64,
    nz: wp.float64,
    px: wp.float64,
    py: wp.float64,
    pz: wp.float64,
    sx: wp.float64,
    sy: wp.float64,
    sz: wp.float64,
) -> bool:
    area = nx * nx + ny * ny + nz * nz
    old = px * px + py * py + pz * pz
    initial = sx * sx + sy * sy + sz * sz
    min_area2 = wp.float64(_MIN_AREA2)
    min_ratio2 = wp.float64(_MIN_AREA_RATIO2)
    valid = wp.isfinite(initial) and initial > min_area2
    was_valid = wp.isfinite(old) and old > min_area2
    if not wp.isfinite(area):
        return True
    if (valid or was_valid) and area <= min_area2:
        return True
    if valid and (area < min_ratio2 * initial or (nx * sx + ny * sy + nz * sz) <= wp.float64(0.0)):
        return True
    if was_valid and (nx * px + ny * py + nz * pz) <= wp.float64(0.0):
        return True
    return False


@wp.func
def _face_cross(
    points: wp.array2d[wp.float64],
    a: int,
    b: int,
    c: int,
    ox: wp.float64,
    oy: wp.float64,
    oz: wp.float64,
    cx: wp.float64,
    cy: wp.float64,
    cz: wp.float64,
    space: int,
) -> wp.vec3d:
    ax = _coordinate(points[a, 0], ox, cx, space)
    ux = _coordinate(points[b, 0], ox, cx, space) - ax
    vx = _coordinate(points[c, 0], ox, cx, space) - ax
    ay = _coordinate(points[a, 1], oy, cy, space)
    uy = _coordinate(points[b, 1], oy, cy, space) - ay
    vy = _coordinate(points[c, 1], oy, cy, space) - ay
    az = _coordinate(points[a, 2], oz, cz, space)
    uz = _coordinate(points[b, 2], oz, cz, space) - az
    vz = _coordinate(points[c, 2], oz, cz, space) - az
    return wp.vec3d(uy * vz - uz * vy, uz * vx - ux * vz, ux * vy - uy * vx)


@wp.kernel
def _propose_kernel(
    vertices: wp.array2d[wp.float64],
    out: wp.array2d[wp.float64],
    indptr: wp.array[wp.int32],
    indices: wp.array[wp.int32],
    fixed: wp.array[wp.uint8],
    coefficient: wp.float64,
    step_scale: wp.array[wp.float32],
    expand: int,
):
    i = wp.tid()
    if fixed[i] != wp.uint8(0):
        out[i, 0] = vertices[i, 0]
        out[i, 1] = vertices[i, 1]
        out[i, 2] = vertices[i, 2]
        return
    start = indptr[i]
    end = indptr[i + 1]
    sx = wp.float64(0.0)
    sy = wp.float64(0.0)
    sz = wp.float64(0.0)
    for k in range(start, end):
        j = indices[k]
        sx += vertices[j, 0]
        sy += vertices[j, 1]
        sz += vertices[j, 2]
    # Match CPU division order: total[axis] / (end - start)
    count = wp.float64(end - start)
    scale = wp.float64(step_scale[i]) if expand != 0 else wp.float64(1.0)
    vx = vertices[i, 0]
    vy = vertices[i, 1]
    vz = vertices[i, 2]
    dx = coefficient * (sx / count - vx)
    dy = coefficient * (sy / count - vy)
    dz = coefficient * (sz / count - vz)
    if expand != 0:
        dx *= scale
        dy *= scale
        dz *= scale
    out[i, 0] = vx + dx
    out[i, 1] = vy + dy
    out[i, 2] = vz + dz


@wp.kernel
def _check_faces_kernel(
    faces: wp.array2d[wp.int32],
    candidate: wp.array2d[wp.float64],
    previous: wp.array2d[wp.float64],
    source: wp.array2d[wp.float64],
    origin: wp.vec3d,
    cand_center: wp.vec3d,
    prev_center: wp.vec3d,
    src_center: wp.vec3d,
    changed: wp.array[wp.uint8],
    retry: int,
    recentered: int,
    rejected: wp.array[wp.uint8],
    status: wp.array[wp.int32],
):
    i = wp.tid()
    a = faces[i, 0]
    b = faces[i, 1]
    c = faces[i, 2]
    affected = (
        retry == 0
        or changed[a] != wp.uint8(0)
        or changed[b] != wp.uint8(0)
        or changed[c] != wp.uint8(0)
    )
    if affected or recentered != 0:
        start_space = wp.int32(0) if affected else wp.int32(2)
        failure = wp.int32(0)
        for space in range(start_space, 3):
            new_n = _face_cross(
                candidate,
                a,
                b,
                c,
                origin[0],
                origin[1],
                origin[2],
                cand_center[0],
                cand_center[1],
                cand_center[2],
                space,
            )
            prev_n = _face_cross(
                previous,
                a,
                b,
                c,
                origin[0],
                origin[1],
                origin[2],
                prev_center[0],
                prev_center[1],
                prev_center[2],
                space,
            )
            src_n = _face_cross(
                source,
                a,
                b,
                c,
                origin[0],
                origin[1],
                origin[2],
                src_center[0],
                src_center[1],
                src_center[2],
                space,
            )
            if _unsafe(
                new_n[0],
                new_n[1],
                new_n[2],
                prev_n[0],
                prev_n[1],
                prev_n[2],
                src_n[0],
                src_n[1],
                src_n[2],
            ):
                failure = wp.int32(2) if space == 2 else wp.int32(1)
        if failure != 0:
            rejected[a] = wp.uint8(1)
            rejected[b] = wp.uint8(1)
            rejected[c] = wp.uint8(1)
            status[0] = 1
            if failure == 2:
                stationary = (
                    candidate[a, 0] == previous[a, 0]
                    and candidate[a, 1] == previous[a, 1]
                    and candidate[a, 2] == previous[a, 2]
                    and candidate[b, 0] == previous[b, 0]
                    and candidate[b, 1] == previous[b, 1]
                    and candidate[b, 2] == previous[b, 2]
                    and candidate[c, 0] == previous[c, 0]
                    and candidate[c, 1] == previous[c, 1]
                    and candidate[c, 2] == previous[c, 2]
                )
                if stationary:
                    status[1] = 1


@wp.kernel
def _restore_bounds_axis_kernel(
    previous: wp.array2d[wp.float64],
    candidate: wp.array2d[wp.float64],
    axis: int,
    low: wp.float64,
    high: wp.float64,
    rejected: wp.array[wp.uint8],
    step_scale: wp.array[wp.float32],
):
    i = wp.tid()
    old = previous[i, axis]
    new = candidate[i, axis]
    if (old == low or old == high or new < low or new > high) and new != old:
        rejected[i] = wp.uint8(1)
        step_scale[i] = wp.float32(0.0)


@wp.kernel
def _apply_rejection_kernel(
    candidate: wp.array2d[wp.float64],
    previous: wp.array2d[wp.float64],
    rejected: wp.array[wp.uint8],
    step_scale: wp.array[wp.float32],
    force_reset: int,
):
    i = wp.tid()
    if rejected[i] == wp.uint8(0):
        return
    scale = step_scale[i]
    if force_reset != 0 or scale <= wp.float32(0.25):
        step_scale[i] = wp.float32(0.0)
        candidate[i, 0] = previous[i, 0]
        candidate[i, 1] = previous[i, 1]
        candidate[i, 2] = previous[i, 2]
    else:
        step_scale[i] = scale * wp.float32(0.5)
        px = previous[i, 0]
        py = previous[i, 1]
        pz = previous[i, 2]
        candidate[i, 0] = px + wp.float64(0.5) * (candidate[i, 0] - px)
        candidate[i, 1] = py + wp.float64(0.5) * (candidate[i, 1] - py)
        candidate[i, 2] = pz + wp.float64(0.5) * (candidate[i, 2] - pz)


@wp.kernel
def _vertex_digest_kernel(
    bits_array: wp.array[wp.uint64],
    out_hashes: wp.array[wp.uint64],
):
    i = wp.tid()
    bits = bits_array[i]
    # Canonicalize -0.0 to +0.0 to match numpy array_equal.
    if bits == wp.uint64(0x8000000000000000):
        bits = wp.uint64(0)
    z = bits + wp.uint64(i) * wp.uint64(0x9E3779B97F4A7C15)
    z = (z ^ (z >> wp.uint64(30))) * wp.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> wp.uint64(27))) * wp.uint64(0x94D049BB133111EB)
    z = z ^ (z >> wp.uint64(31))
    wp.atomic_xor(out_hashes, 0, z)
    wp.atomic_add(out_hashes, 1, z)


def estimate_smoothing_gpu_bytes(
    vertex_count: int,
    face_count: int,
    edge_count: int,
    *,
    has_isolated: bool = False,
    iterations: int = 2,
) -> int:
    """Estimate GPU bytes needed for Warp smoothing buffers plus headroom."""
    # source, buf_a, buf_b, plus buf_c when a second pair is possible (float64 x 3 or 4)
    vertex_buffers = 4 if iterations > 1 else 3
    vertices_bytes = vertex_buffers * vertex_count * 3 * 8
    faces_bytes = face_count * 3 * 4
    indptr_bytes = (vertex_count + 1) * 4
    indices_bytes = edge_count * 4
    # fixed, rejected, changed (uint8) + step_scale (float32)
    state_bytes = vertex_count * (1 + 1 + 1 + 4)
    if has_isolated:
        state_bytes += vertex_count
    # digest, status, and small chunk scratch for referenced usd_origin
    scratch_bytes = (min(vertex_count, _ORIGIN_CHUNK_SIZE) * 3 * 8) if has_isolated else 0
    subtotal = (
        vertices_bytes + faces_bytes + indptr_bytes + indices_bytes + state_bytes + scratch_bytes
    )
    return subtotal + int(subtotal * _BUDGET_HEADROOM_FRACTION) + _BUDGET_RESERVE_BYTES


def available_smoothing_gpu_budget(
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


def _axis_bounds_gpu(
    points: torch.Tensor,
    referenced: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    if referenced is None:
        return torch.amin(points, dim=0), torch.amax(points, dim=0)
    low = torch.full((3,), math.inf, dtype=torch.float64, device=points.device)
    high = torch.full((3,), -math.inf, dtype=torch.float64, device=points.device)
    vertex_count = points.shape[0]
    for start in range(0, vertex_count, _ORIGIN_CHUNK_SIZE):
        stop = min(start + _ORIGIN_CHUNK_SIZE, vertex_count)
        mask = referenced[start:stop]
        if not bool(mask.any().item()):
            continue
        chunk = points[start:stop][mask]
        low = torch.minimum(low, torch.amin(chunk, dim=0))
        high = torch.maximum(high, torch.amax(chunk, dim=0))
    return low, high


def _usd_origin_gpu(
    points: torch.Tensor,
    origin_t: torch.Tensor,
    referenced: torch.Tensor | None,
) -> tuple[float, float, float]:
    low, high = _axis_bounds_gpu(points, referenced)
    mid = ((low + origin_t) + (high + origin_t)) * 0.5
    vals = mid.cpu().tolist()
    return (float(vals[0]), float(vals[1]), float(vals[2]))


def _vertex_digest_gpu(
    points: torch.Tensor,
    digest_buf: torch.Tensor,
    stream: wp.Stream,
) -> tuple[int, int]:
    digest_buf.zero_()
    flat_bits = points.view(torch.int64).reshape(-1)
    wp.launch(
        _vertex_digest_kernel,
        dim=flat_bits.shape[0],
        inputs=[
            wp.from_torch(flat_bits, dtype=wp.uint64, requires_grad=False),
            wp.from_torch(digest_buf, dtype=wp.uint64, requires_grad=False),
        ],
        stream=stream,
    )
    values = digest_buf.cpu().tolist()
    return int(values[0]), int(values[1])


def _limit_smoothing_step_warp(
    candidate: torch.Tensor,
    previous: torch.Tensor,
    source: torch.Tensor,
    faces_wp: wp.array,
    origin_vec: wp.vec3d,
    origin_t: torch.Tensor,
    referenced: torch.Tensor | None,
    step_scale: torch.Tensor,
    step_scale_wp: wp.array,
    rejected: torch.Tensor,
    changed: torch.Tensor,
    status: torch.Tensor,
    source_usd: tuple[float, float, float],
    stream: wp.Stream,
    stats: dict[str, int] | None = None,
) -> tuple[torch.Tensor, tuple[float, float, float]]:
    vertex_count = source.shape[0]
    face_count = faces_wp.shape[0]
    previous_usd = _usd_origin_gpu(previous, origin_t, referenced)
    step_scale.fill_(1.0)
    source_wp = wp.from_torch(source, requires_grad=False)
    previous_wp = wp.from_torch(previous, requires_grad=False)
    candidate_wp = wp.from_torch(candidate, requires_grad=False)
    status_wp = wp.from_torch(status, requires_grad=False)
    src_center = wp.vec3d(*source_usd)
    prev_center = wp.vec3d(*previous_usd)
    last_candidate_usd: tuple[float, float, float] | None = None

    for attempt in range(_SMOOTH_MAX_RETRIES + 1):
        rejected.zero_()
        status.zero_()
        candidate_usd = _usd_origin_gpu(candidate, origin_t, referenced)
        recentered = last_candidate_usd is None or candidate_usd != last_candidate_usd
        cand_center = wp.vec3d(*candidate_usd)
        if stats is not None:
            stats["check_calls"] += 1
            if attempt > 0:
                stats["retry_calls"] += 1
            if recentered:
                stats["recentered_calls"] += 1
        wp.launch(
            _check_faces_kernel,
            dim=face_count,
            inputs=[
                faces_wp,
                candidate_wp,
                previous_wp,
                source_wp,
                origin_vec,
                cand_center,
                prev_center,
                src_center,
                wp.from_torch(changed, requires_grad=False),
                1 if attempt > 0 else 0,
                1 if recentered else 0,
                wp.from_torch(rejected, requires_grad=False),
                status_wp,
            ],
            stream=stream,
        )
        any_rejected, restore_bounds = status.cpu().tolist()
        if any_rejected == 0:
            return candidate, candidate_usd
        if attempt == _SMOOTH_MAX_RETRIES:
            break
        if restore_bounds != 0:
            if stats is not None:
                stats["restore_bounds_calls"] += 1
            prev_low, prev_high = _axis_bounds_gpu(previous, referenced)
            lows = prev_low.cpu().tolist()
            highs = prev_high.cpu().tolist()
            rejected_wp = wp.from_torch(rejected, requires_grad=False)
            for axis in range(3):
                if candidate_usd[axis] != previous_usd[axis]:
                    wp.launch(
                        _restore_bounds_axis_kernel,
                        dim=vertex_count,
                        inputs=[
                            previous_wp,
                            candidate_wp,
                            axis,
                            wp.float64(lows[axis]),
                            wp.float64(highs[axis]),
                            rejected_wp,
                            step_scale_wp,
                        ],
                        stream=stream,
                    )
        force_reset = 1 if attempt == _SMOOTH_MAX_RETRIES - 1 else 0
        wp.launch(
            _apply_rejection_kernel,
            dim=vertex_count,
            inputs=[
                candidate_wp,
                previous_wp,
                wp.from_torch(rejected, requires_grad=False),
                step_scale_wp,
                force_reset,
            ],
            stream=stream,
        )
        rejected, changed = changed, rejected
        last_candidate_usd = candidate_usd

    step_scale.zero_()
    if stats is not None:
        stats["global_rollbacks"] += 1
    return previous, previous_usd


def smooth_mesh_warp(
    source: np.ndarray,
    faces: np.ndarray,
    indptr: np.ndarray,
    indices: np.ndarray,
    fixed: np.ndarray,
    referenced: np.ndarray | None,
    source_origin: np.ndarray,
    iterations: int,
    lam: float,
    mu: float,
    *,
    device: str | torch.device = "cuda:0",
    memory_budget_bytes: int | None = None,
    log=log_message,
    stats: dict[str, Any] | None = None,
) -> np.ndarray | None:
    """Run Taubin smoothing on GPU with Warp. Return None when CPU fallback is required."""
    vertex_count = len(source)
    face_count = len(faces)
    edge_count = len(indices)
    int32_max = np.iinfo(np.int32).max
    if vertex_count > int32_max or face_count > int32_max or edge_count > int32_max:
        log("[smoothing] mesh exceeds int32 index limits for Warp backend; falling back to CPU")
        return None
    if source.dtype != np.dtype(np.float64):
        source = np.asarray(source, dtype=np.float64)

    torch_device = torch.device(device)
    if torch_device.type != "cuda" or not torch.cuda.is_available():
        log("[smoothing] CUDA device unavailable for Warp backend; falling back to CPU")
        return None

    required = estimate_smoothing_gpu_bytes(
        vertex_count,
        face_count,
        edge_count,
        has_isolated=referenced is not None,
        iterations=iterations,
    )
    budget = available_smoothing_gpu_budget(torch_device, memory_budget_bytes=memory_budget_bytes)
    if stats is not None:
        stats["estimated_gpu_bytes"] = required
        stats["gpu_budget_bytes"] = budget
    if required > budget:
        log(
            f"[smoothing] Warp GPU estimate ({required / 1024**2:.1f} MiB) exceeds budget "
            f"({budget / 1024**2:.1f} MiB); falling back to CPU"
        )
        return None

    wp.init()
    log(
        f"[smoothing] running up to {iterations:,} iterations on {torch_device} (Warp, "
        f"est={required / 1024**2:.1f} MiB, budget={budget / 1024**2:.1f} MiB)"
    )

    oom_message: str | None = None
    try:
        try:
            return _run_smooth_mesh_warp(
                source,
                faces,
                indptr,
                indices,
                fixed,
                referenced,
                source_origin,
                iterations,
                lam,
                mu,
                torch_device=torch_device,
                log=log,
                stats=stats,
            )
        except torch.cuda.OutOfMemoryError as exc:
            oom_message = str(exc)
    finally:
        gc.collect()
        if torch.cuda.is_available():
            with torch.cuda.device(torch_device):
                torch.cuda.empty_cache()
    log(
        f"[smoothing] Warp GPU allocation OOM on {torch_device} ({oom_message}); "
        "falling back to CPU"
    )
    return None


def _run_smooth_mesh_warp(
    source: np.ndarray,
    faces: np.ndarray,
    indptr: np.ndarray,
    indices: np.ndarray,
    fixed: np.ndarray,
    referenced: np.ndarray | None,
    source_origin: np.ndarray,
    iterations: int,
    lam: float,
    mu: float,
    *,
    torch_device: torch.device,
    log=log_message,
    stats: dict[str, Any] | None = None,
) -> np.ndarray:
    vertex_count = len(source)
    origin_arr = np.asarray(source_origin, dtype=np.float64)
    buf_b: torch.Tensor | None = None
    referenced_t: torch.Tensor | None = None
    with torch.cuda.device(torch_device):
        stream = wp.stream_from_torch(torch.cuda.current_stream(torch_device))
        source_t = torch.from_numpy(np.ascontiguousarray(source)).to(
            device=torch_device, dtype=torch.float64
        )
        faces_i32 = (
            np.ascontiguousarray(faces)
            if faces.dtype == np.dtype(np.int32)
            else np.ascontiguousarray(faces, dtype=np.int32)
        )
        faces_t = torch.from_numpy(faces_i32).to(device=torch_device, dtype=torch.int32)
        indptr_i32 = (
            np.ascontiguousarray(indptr)
            if indptr.dtype == np.dtype(np.int32)
            else np.ascontiguousarray(indptr, dtype=np.int32)
        )
        indptr_t = torch.from_numpy(indptr_i32).to(device=torch_device, dtype=torch.int32)
        # indices are non-negative vertex IDs <= int32_max (checked above).
        indices_i32 = np.ascontiguousarray(indices).view(np.int32)
        indices_t = torch.from_numpy(indices_i32).to(device=torch_device, dtype=torch.int32)
        fixed_t = torch.from_numpy(np.ascontiguousarray(fixed, dtype=np.uint8)).to(
            device=torch_device, dtype=torch.uint8
        )
        if referenced is not None:
            referenced_t = torch.from_numpy(np.ascontiguousarray(referenced)).to(
                device=torch_device, dtype=torch.bool
            )
        origin_t = torch.from_numpy(np.ascontiguousarray(origin_arr)).to(
            device=torch_device, dtype=torch.float64
        )
        buf_a = torch.empty_like(source_t)
        buf_b = None
        buf_c = None
        step_scale_t = torch.empty((vertex_count,), dtype=torch.float32, device=torch_device)
        rejected_t = torch.empty((vertex_count,), dtype=torch.uint8, device=torch_device)
        changed_t = torch.empty((vertex_count,), dtype=torch.uint8, device=torch_device)
        status_t = torch.empty((2,), dtype=torch.int32, device=torch_device)
        digest_t = torch.empty((2,), dtype=torch.int64, device=torch_device)

        indptr_wp = wp.from_torch(indptr_t, requires_grad=False)
        indices_wp = wp.from_torch(indices_t, requires_grad=False)
        fixed_wp = wp.from_torch(fixed_t, requires_grad=False)
        faces_wp = wp.from_torch(faces_t, requires_grad=False)
        step_scale_wp = wp.from_torch(step_scale_t, requires_grad=False)
        origin_vec = wp.vec3d(float(origin_arr[0]), float(origin_arr[1]), float(origin_arr[2]))

        source_usd = _usd_origin_gpu(source_t, origin_t, referenced_t)
        vertices_t = source_t
        if stats is not None:
            stats.setdefault("check_calls", 0)
            stats.setdefault("retry_calls", 0)
            stats.setdefault("recentered_calls", 0)
            stats.setdefault("restore_bounds_calls", 0)
            stats.setdefault("global_rollbacks", 0)
            stats["iterations_completed"] = 0

        progress = Progress("[smoothing] iterations completed", emit=log)
        lam_f = wp.float64(lam)
        mu_f = wp.float64(mu)
        last_digest: tuple[int, int] | None = None
        for completed in range(iterations):
            progress.update(completed, iterations)
            if stats is not None:
                stats["iterations_completed"] = completed + 1
            prev_vertices_t = vertices_t
            before_is_source = prev_vertices_t is source_t
            if before_is_source:
                before_digest = None
            elif last_digest is not None:
                before_digest = last_digest
            else:
                before_digest = _vertex_digest_gpu(prev_vertices_t, digest_t, stream)
            if before_is_source:
                lam_buf = buf_a
            elif prev_vertices_t is buf_a:
                if buf_b is None:
                    buf_b = torch.empty_like(source_t)
                lam_buf = buf_b
            else:
                lam_buf = buf_a
            wp.launch(
                _propose_kernel,
                dim=vertex_count,
                inputs=[
                    wp.from_torch(prev_vertices_t, requires_grad=False),
                    wp.from_torch(lam_buf, requires_grad=False),
                    indptr_wp,
                    indices_wp,
                    fixed_wp,
                    lam_f,
                    step_scale_wp,
                    0,
                ],
                stream=stream,
            )
            lam_out, _ = _limit_smoothing_step_warp(
                lam_buf,
                prev_vertices_t,
                source_t,
                faces_wp,
                origin_vec,
                origin_t,
                referenced_t,
                step_scale_t,
                step_scale_wp,
                rejected_t,
                changed_t,
                status_t,
                source_usd,
                stream,
                stats=stats,
            )
            if lam_out is not lam_buf:
                break

            if buf_a is not prev_vertices_t and buf_a is not lam_out:
                mu_buf = buf_a
            elif buf_b is not None and buf_b is not prev_vertices_t and buf_b is not lam_out:
                mu_buf = buf_b
            elif buf_b is None:
                buf_b = torch.empty_like(source_t)
                mu_buf = buf_b
            else:
                if buf_c is None:
                    buf_c = torch.empty_like(source_t)
                mu_buf = buf_c
            wp.launch(
                _propose_kernel,
                dim=vertex_count,
                inputs=[
                    wp.from_torch(lam_out, requires_grad=False),
                    wp.from_torch(mu_buf, requires_grad=False),
                    indptr_wp,
                    indices_wp,
                    fixed_wp,
                    mu_f,
                    step_scale_wp,
                    1,
                ],
                stream=stream,
            )
            mu_out, _ = _limit_smoothing_step_warp(
                mu_buf,
                lam_out,
                source_t,
                faces_wp,
                origin_vec,
                origin_t,
                referenced_t,
                step_scale_t,
                step_scale_wp,
                rejected_t,
                changed_t,
                status_t,
                source_usd,
                stream,
                stats=stats,
            )
            if mu_out is not mu_buf:
                vertices_t = prev_vertices_t
                break
            vertices_t = mu_out
            if before_is_source:
                if bool(torch.equal(source_t, vertices_t)):
                    break
                last_digest = None
            else:
                after_digest = _vertex_digest_gpu(vertices_t, digest_t, stream)
                if after_digest == before_digest:
                    break
                last_digest = after_digest

        torch.cuda.current_stream(torch_device).synchronize()
        if vertices_t is source_t:
            return source
        return vertices_t.cpu().numpy()
