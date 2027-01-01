"""Optional NVIDIA fVDB Sparse TSDF Fusion and Sparse Marching Cubes backend."""

from __future__ import annotations

import importlib
import importlib.metadata
from typing import Any

import numpy as np
import torch

# fvdb-core v0.3.0 IntegrateTSDF.cu enforces MAX_PAD_VOXELS = 16 with
# ceil(truncation_margin / voxel_size) < 16.
MAX_FVDB_TSDF_TRUNCATION_VOXELS = 15.0
DEFAULT_FVDB_VRAM_BUDGET_MIB = 4096
DEFAULT_FVDB_WEIGHT_THRESHOLD = 0.0
FVDB_EXCESS_CACHE_RECLAIM_BYTES = 512 * 1024**2


def import_fvdb() -> Any:
    """Import ``fvdb`` lazily, raising an actionable error when unavailable."""
    try:
        return importlib.import_module("fvdb")
    except ImportError as exc:
        raise RuntimeError(
            "tsdf.backend 'fvdb_sparse' requires fvdb-core "
            "(Linux x86_64 with matching PyTorch/CUDA build). "
            "Install fvdb-core==0.3.0+pt28.cu128 from "
            "https://d36m13axqqhiit.cloudfront.net/simple"
        ) from exc


def fvdb_core_version() -> str:
    """Return the installed fvdb-core version string, or 'unknown' if unavailable."""
    try:
        return importlib.metadata.version("fvdb-core")
    except importlib.metadata.PackageNotFoundError:
        return "unknown"


def _is_cuda_oom(exc: BaseException) -> bool:
    if isinstance(exc, torch.OutOfMemoryError):
        return True
    if isinstance(exc, RuntimeError):
        message = str(exc).lower()
        return "out of memory" in message or "cudaerrormemoryallocation" in message
    return False


def _mask_depth_to_tile_core_gpu(
    depth: torch.Tensor,
    intrinsic_matrix: np.ndarray,
    cam_to_world: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    dimensions: int,
) -> torch.Tensor:
    """Zero out depth pixels whose unprojected 3D point falls outside [lower, upper)."""
    if dimensions <= 0:
        return depth
    nonzero = torch.nonzero(depth > 0)
    if nonzero.shape[0] == 0:
        return depth
    rows = nonzero[:, 0]
    cols = nonzero[:, 1]
    values = depth[rows, cols].to(torch.float32)
    fx = float(intrinsic_matrix[0, 0])
    fy = float(intrinsic_matrix[1, 1])
    cx = float(intrinsic_matrix[0, 2])
    cy = float(intrinsic_matrix[1, 2])
    x_cam = (cols.to(torch.float32) + 0.5 - cx) * values / fx
    y_cam = (rows.to(torch.float32) + 0.5 - cy) * values / fy
    cam_pts = torch.stack((x_cam, y_cam, values, torch.ones_like(values)), dim=1)
    c2w_t = torch.as_tensor(cam_to_world, dtype=torch.float32, device=depth.device)
    world_pts = cam_pts @ c2w_t.T
    keep = torch.ones(rows.shape[0], dtype=torch.bool, device=depth.device)
    for axis in range(dimensions):
        keep &= (world_pts[:, axis] >= float(lower[axis])) & (
            world_pts[:, axis] < float(upper[axis])
        )
    masked = torch.zeros_like(depth)
    if bool(keep.any().item()):
        masked[rows[keep], cols[keep]] = depth[rows[keep], cols[keep]]
    return masked


class FvdbSparseTsdfVolume:
    """Per-tile sparse TSDF volume backed by ``fvdb.Grid`` on CUDA."""

    def __init__(
        self,
        *,
        voxel_size: float,
        truncation_voxels: float,
        device: torch.device | str,
        vram_budget_mib: int = DEFAULT_FVDB_VRAM_BUDGET_MIB,
        weight_threshold: float = DEFAULT_FVDB_WEIGHT_THRESHOLD,
        origin: tuple[float, float, float] = (0.0, 0.0, 0.0),
    ) -> None:
        if voxel_size <= 0 or not np.isfinite(voxel_size):
            raise ValueError("voxel_size must be a finite number > 0")
        if truncation_voxels <= 0 or truncation_voxels > MAX_FVDB_TSDF_TRUNCATION_VOXELS:
            raise ValueError(
                "truncation_voxels must be in "
                f"(0, {MAX_FVDB_TSDF_TRUNCATION_VOXELS:g}] for fvdb_sparse"
            )
        if vram_budget_mib < 1:
            raise ValueError("vram_budget_mib must be an integer >= 1")
        if weight_threshold < 0 or not np.isfinite(weight_threshold):
            raise ValueError("weight_threshold must be a finite number >= 0")

        self._fvdb = import_fvdb()
        self._voxel_size = float(voxel_size)
        self._truncation_voxels = float(truncation_voxels)
        self._truncation_distance = self._voxel_size * self._truncation_voxels
        self._device = torch.device(device)
        self._vram_budget_mib = int(vram_budget_mib)
        self._budget_bytes = self._vram_budget_mib * 1024**2
        self._weight_threshold = float(weight_threshold)
        self._origin = (float(origin[0]), float(origin[1]), float(origin[2]))
        self._baseline_free_bytes: int | None = None
        self._peak_active_voxels = 0
        self._peak_vram_delta_bytes = 0

        if self._device.type == "cuda" and torch.cuda.is_available():
            free_bytes, _ = torch.cuda.mem_get_info(self._device)
            if free_bytes <= 0:
                raise RuntimeError(
                    "fVDB Sparse TSDF initialization failed: no free GPU memory available"
                )

        self._grid: Any = self._fvdb.Grid.from_zero_voxels(
            device=self._device,
            voxel_size=self._voxel_size,
            origin=self._origin,
        )
        self._tsdf: torch.Tensor = torch.empty((0,), dtype=torch.float32, device=self._device)
        self._weights: torch.Tensor = torch.empty((0,), dtype=torch.float32, device=self._device)

    @property
    def active_voxel_count(self) -> int:
        if self._grid is None:
            return 0
        return int(self._grid.num_voxels)

    @property
    def peak_active_voxels(self) -> int:
        return self._peak_active_voxels

    @property
    def peak_vram_delta_bytes(self) -> int:
        return self._peak_vram_delta_bytes

    def _reclaim_excess_cuda_cache(self) -> None:
        if self._device.type != "cuda" or not torch.cuda.is_available():
            return
        reserved = torch.cuda.memory_reserved(self._device)
        allocated = torch.cuda.memory_allocated(self._device)
        if reserved - allocated >= FVDB_EXCESS_CACHE_RECLAIM_BYTES:
            torch.cuda.empty_cache()

    def _check_vram_budget(self, stage: str) -> None:
        if self._device.type != "cuda" or not torch.cuda.is_available():
            return
        if self._baseline_free_bytes is None:
            return
        free_bytes, _ = torch.cuda.mem_get_info(self._device)
        delta_bytes = max(0, self._baseline_free_bytes - free_bytes)
        if delta_bytes > self._budget_bytes:
            # Reclaim dead caching-allocator blocks left by incrementally growing
            # sparse grids before treating the delta as a real VRAM overrun.
            torch.cuda.empty_cache()
            free_bytes, _ = torch.cuda.mem_get_info(self._device)
            delta_bytes = max(0, self._baseline_free_bytes - free_bytes)
        if delta_bytes > self._peak_vram_delta_bytes:
            self._peak_vram_delta_bytes = delta_bytes
        if delta_bytes > self._budget_bytes:
            raise RuntimeError(
                f"fVDB Sparse TSDF exceeded configured VRAM budget during {stage} "
                f"({delta_bytes / 1024**2:.1f} MiB > {self._vram_budget_mib} MiB, "
                f"active_voxels={self.active_voxel_count:,})"
            )

    def _oom_error(self, stage: str, exc: BaseException) -> RuntimeError:
        return RuntimeError(
            f"fVDB Sparse TSDF ran out of GPU memory during {stage} "
            f"(active_voxels={self.active_voxel_count:,}, "
            f"vram_budget_mib={self._vram_budget_mib}): {exc}"
        )

    def integrate(
        self,
        depth: torch.Tensor,
        intrinsic_matrix: np.ndarray,
        world_to_camera: np.ndarray,
        *,
        core_mask_lower: np.ndarray | None = None,
        core_mask_upper: np.ndarray | None = None,
        core_mask_dims: int = 0,
    ) -> int:
        """Integrate one depth image into the sparse volume and return valid pixel count."""
        if self._grid is None:
            raise RuntimeError("Cannot integrate into a released FvdbSparseTsdfVolume")

        depth_f32 = depth.to(device=self._device, dtype=torch.float32)
        cam_to_world = np.linalg.inv(np.asarray(world_to_camera, dtype=np.float64))
        if core_mask_lower is not None and core_mask_upper is not None and core_mask_dims > 0:
            depth_f32 = _mask_depth_to_tile_core_gpu(
                depth_f32,
                intrinsic_matrix,
                cam_to_world,
                core_mask_lower,
                core_mask_upper,
                core_mask_dims,
            )

        valid_mask = depth_f32 > 0
        valid_count = int(torch.count_nonzero(valid_mask).item())
        if valid_count == 0:
            return 0

        if (
            self._baseline_free_bytes is None
            and self._device.type == "cuda"
            and torch.cuda.is_available()
        ):
            free_bytes, _ = torch.cuda.mem_get_info(self._device)
            self._baseline_free_bytes = free_bytes

        # fVDB IntegrateTSDF.cu uses integer pixel coordinates (0..W-1, 0..H-1);
        # offset cx/cy by -0.5 to match Open3D PinholeCameraIntrinsic and core masking.
        proj_np = np.asarray(intrinsic_matrix, dtype=np.float32).copy()
        proj_np[0, 2] -= 0.5
        proj_np[1, 2] -= 0.5
        proj_t = torch.as_tensor(proj_np, dtype=torch.float32, device=self._device).contiguous()
        c2w_t = torch.as_tensor(cam_to_world, dtype=torch.float32, device=self._device).contiguous()
        # Explicit zero weight for invalid depth prevents IntegrateTSDF.cu from carving
        # or polluting voxels with depth == 0 pixels.
        weight_image = valid_mask.to(dtype=torch.float32).contiguous()
        depth_contig = depth_f32.contiguous()

        old_grid = self._grid
        old_tsdf = self._tsdf
        old_weights = self._weights
        try:
            new_grid, new_tsdf, new_weights = old_grid.integrate_tsdf(
                self._truncation_distance,
                proj_t,
                c2w_t,
                old_tsdf,
                old_weights,
                depth_contig,
                weight_image,
            )
            if self._device.type == "cuda" and torch.cuda.is_available():
                torch.cuda.current_stream(self._device).synchronize()
        except (RuntimeError, torch.OutOfMemoryError) as exc:
            if _is_cuda_oom(exc):
                raise self._oom_error("integration", exc) from exc
            raise

        self._grid = new_grid
        self._tsdf = new_tsdf
        self._weights = new_weights
        del old_grid, old_tsdf, old_weights, weight_image, depth_contig, valid_mask

        active = self.active_voxel_count
        if active > self._peak_active_voxels:
            self._peak_active_voxels = active
        self._reclaim_excess_cuda_cache()
        self._check_vram_budget("integration")
        return valid_count

    def extract_triangle_mesh(self) -> tuple[np.ndarray, np.ndarray]:
        """Extract the zero-isosurface mesh filtered by ``weights > weight_threshold``."""
        if self._grid is None or self.active_voxel_count == 0:
            return np.empty((0, 3), dtype=np.float64), np.empty((0, 3), dtype=np.int64)

        try:
            valid_mask = self._weights > self._weight_threshold
            valid_count = int(torch.count_nonzero(valid_mask).item())
            if valid_count == 0:
                return np.empty((0, 3), dtype=np.float64), np.empty((0, 3), dtype=np.int64)

            if valid_count == self.active_voxel_count:
                extract_grid = self._grid
                extract_tsdf = self._tsdf
                owns_filtered = False
            else:
                # Filter out weight == 0 voxels allocated by zero-depth unprojection and
                # any voxels below the configured weight_threshold.
                valid_ijk = self._grid.ijk[valid_mask]
                extract_grid = self._fvdb.Grid.from_ijk(
                    valid_ijk,
                    voxel_size=self._voxel_size,
                    origin=self._origin,
                )
                index_in_filtered = extract_grid.ijk_to_index(valid_ijk)
                extract_tsdf = torch.empty(
                    (extract_grid.num_voxels,),
                    dtype=self._tsdf.dtype,
                    device=self._device,
                )
                extract_tsdf[index_in_filtered] = self._tsdf[valid_mask]
                del valid_ijk, index_in_filtered
                owns_filtered = True

            vertices_t, faces_t, _ = extract_grid.marching_cubes(extract_tsdf, level=0.0)
            if self._device.type == "cuda" and torch.cuda.is_available():
                torch.cuda.current_stream(self._device).synchronize()
            if owns_filtered:
                del extract_grid, extract_tsdf
        except (RuntimeError, torch.OutOfMemoryError) as exc:
            if _is_cuda_oom(exc):
                raise self._oom_error("marching_cubes", exc) from exc
            raise

        if faces_t.numel() == 0:
            return np.empty((0, 3), dtype=np.float64), np.empty((0, 3), dtype=np.int64)

        vertices = vertices_t.cpu().numpy().astype(np.float64, copy=False)
        # fVDB marching_cubes emits opposite winding relative to Open3D ScalableTSDFVolume;
        # swap the last two indices directly into one C-contiguous int64 output so outward
        # normals face the camera consistently.
        faces_src = faces_t.cpu().numpy()
        faces = np.empty(faces_src.shape, dtype=np.int64, order="C")
        faces[:, 0] = faces_src[:, 0]
        faces[:, 1] = faces_src[:, 2]
        faces[:, 2] = faces_src[:, 1]
        del faces_src, vertices_t, faces_t
        return vertices, faces

    def release(self) -> None:
        """Release GPU grid and field tensors."""
        self._grid = None
        self._tsdf = torch.empty((0,), dtype=torch.float32)
        self._weights = torch.empty((0,), dtype=torch.float32)
        if self._device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.empty_cache()
