"""Per-tile virtual depth rendering and TSDF mesh extraction."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch
import torch.utils.dlpack  # noqa: F401 -- imported explicitly so torch.utils.dlpack is statically visible

from .console import Progress
from .console import log as log_message
from .gaussian_geometry import _UP_Y_TO_Z, _activated_opacity, _transformed_quaternions
from .mesh_simplification import _trim_free_heap_pages
from .virtual_depth import (
    _AXIAL_6_DIRECTIONS,
    DEFAULT_NBV_SETTINGS,
    _build_nbv_candidate_pool,
    _build_nbv_probes,
    _camera_matrices,
    _focal_for_fov,
    _mask_depth_to_tile_core,
    _nbv_visible_directions,
    _preview_dimensions,
    _render_depth_view,
    _rerank_nbv_shortlist_preview,
    _score_nbv_candidates_los,
    _tile_cameras,
    _tile_cameras_with_clips,
    _tile_interior_box,
    _update_probe_coverage_gpu,
    _valid_depth,
)


def _pad_tensor_depth(depth: torch.Tensor) -> torch.Tensor:
    # Open3D 0.19.0 CUDA integration checks u <= width - 1 and v <= height - 1
    # before flooring, dropping gsplat half-open samples in the final row/column.
    # Pad one zero-depth pixel on the right and bottom with unchanged intrinsics.
    return torch.nn.functional.pad(depth.to(torch.float32), (0, 1, 0, 1), value=0.0)


def _open3d_depth_image(depth: torch.Tensor, device: torch.device):
    import open3d as o3d

    depth_tensor = depth.unsqueeze(-1).to(torch.float32).contiguous()
    torch.cuda.current_stream(device).synchronize()
    tensor = o3d.core.Tensor.from_dlpack(torch.utils.dlpack.to_dlpack(depth_tensor))
    return o3d.t.geometry.Image(tensor)


def _open3d_cuda_device(o3d, device_index: int):
    if o3d.core.cuda.device_count() <= device_index:
        raise RuntimeError("Open3D Tensor TSDF requires an Open3D build with CUDA support")
    return o3d.core.Device(f"CUDA:{device_index}")


def _check_tensor_vram_budget(estimated_bytes: int, budget_bytes: int, free_bytes: int) -> None:
    if estimated_bytes > budget_bytes:
        raise RuntimeError(
            "Open3D Tensor TSDF block capacity exceeds the configured VRAM budget "
            f"({estimated_bytes / 1024**2:.0f} MiB > {budget_bytes / 1024**2:.0f} MiB)"
        )
    if estimated_bytes > free_bytes:
        raise RuntimeError(
            "Open3D Tensor TSDF block capacity exceeds currently available GPU memory "
            f"({estimated_bytes / 1024**2:.0f} MiB > {free_bytes / 1024**2:.0f} MiB)"
        )


def _check_tensor_block_capacity(block_map, block_coordinates, block_count: int) -> None:
    import open3d as o3d

    active_blocks = block_map.size()
    _, existing_mask = block_map.find(block_coordinates)
    new_blocks = int(existing_mask.logical_not().to(o3d.core.int32).sum().item())
    if active_blocks + new_blocks > block_count:
        raise RuntimeError(
            "Open3D Tensor TSDF exceeded configured block capacity "
            f"({active_blocks}+{new_blocks} > {block_count})"
        )


def _new_tensor_volume(device: torch.device, voxel_size: float, settings: dict, profiler=None):
    import open3d as o3d

    backend_device = _open3d_cuda_device(o3d, device.index or 0)
    block_count = int(settings.get("block_count", 16384))
    block_resolution = 16
    bytes_per_block = block_resolution**3 * 2 * np.dtype(np.float32).itemsize + 64
    estimated_volume_bytes = block_count * bytes_per_block
    if profiler is not None:
        profiler.buffers(tsdf_tensor_capacity_estimate=estimated_volume_bytes)
    budget_bytes = int(settings.get("vram_budget_mib", 4096)) * 1024**2
    free_bytes, _ = torch.cuda.mem_get_info(device)
    _check_tensor_vram_budget(estimated_volume_bytes, budget_bytes, free_bytes)
    try:
        volume = o3d.t.geometry.VoxelBlockGrid(
            attr_names=("tsdf", "weight"),
            attr_dtypes=(o3d.core.float32, o3d.core.float32),
            attr_channels=((1,), (1,)),
            voxel_size=voxel_size,
            block_resolution=block_resolution,
            block_count=block_count,
            device=backend_device,
        )
    except RuntimeError as exc:
        raise RuntimeError(f"Open3D Tensor TSDF allocation failed: {exc}") from exc
    return volume, block_count


@torch.inference_mode()
def _render_tile_mesh(
    data,
    indices,
    normalization_center,
    normalization_scale,
    voxel_size,
    truncation_voxels,
    views,
    resolution,
    fov_degrees,
    alpha_threshold,
    camera_margin,
    clip_radius_factor,
    device,
    up_axis,
    profiler=None,
    tsdf_settings=None,
    shared_volume=None,
    shared_core_lower=None,
    shared_core_upper=None,
    shared_dimensions=2,
    depth_method="expected",
    artifact_dir=None,
    tile_key=(),
    tile_lower=None,
    tile_upper=None,
    camera_layout="orbit",
    nbv_settings=None,
    meters_per_unit: float = 1.0,
    clip_lower=None,
    clip_upper=None,
    *,
    progress_label: str = "[tile]",
):
    import open3d as o3d
    from gsplat import rasterization

    if profiler is not None:
        profiler.set_stage("tile_preprocessing")
    tile_preprocess_started = time.perf_counter()
    progress = Progress(progress_label, emit=log_message)
    source_points = data.positions_at(indices).astype(np.float64, copy=False)
    coordinate_transform = _UP_Y_TO_Z if up_axis == "Y" else np.eye(3)
    rotated_points = source_points @ coordinate_transform.T
    points = ((rotated_points - normalization_center) * normalization_scale).astype(np.float32)
    del source_points, rotated_points
    scales_log = np.column_stack(
        [data.columns[f"scale_{axis}"][indices] for axis in range(3)]
    ).astype(np.float64)
    scales = (np.exp(scales_log) * normalization_scale).astype(np.float32)
    del scales_log
    quaternions = _transformed_quaternions(data, indices, up_axis)
    opacity = _activated_opacity(data.columns, indices)
    width, height = map(int, resolution)
    use_nbv = camera_layout == "nbv"
    nbv = {**DEFAULT_NBV_SETTINGS, **(nbv_settings or {})}
    orbit_views = int(nbv["orbit_views"]) if use_nbv else views
    cameras = []
    view_clips: list[tuple[float, float]] = []
    focal = _focal_for_fov(height, fov_degrees)
    near = 1e-5
    far = 1.0
    if orbit_views > 0:
        cameras, focal, near, far, view_clips = _tile_cameras_with_clips(
            points,
            tile_lower,
            tile_upper,
            orbit_views,
            resolution,
            fov_degrees,
            camera_margin,
            clip_radius_factor,
        )
    else:
        _, _, _, far = _tile_cameras(
            points,
            tile_lower,
            tile_upper,
            4,
            resolution,
            float(nbv["interior_fov_degrees"]),
            camera_margin,
            clip_radius_factor,
        )
    if profiler is not None:
        profiler.buffers(
            points=points.nbytes,
            scales=scales.nbytes,
            quaternions=quaternions.nbytes,
            opacity=opacity.nbytes,
        )
        profiler.set_stage("tsdf_volume_setup")
    setup_started = time.perf_counter()
    settings = tsdf_settings or {}
    tensor_backend = settings.get("backend", "open3d_scalable") == "open3d_tensor"
    shared_grid_backend = settings.get("backend") == "shared_grid"
    if tensor_backend:
        tensor_settings = settings.get("open3d_tensor", {})
        volume, block_count = _new_tensor_volume(
            torch.device(device), voxel_size, tensor_settings, profiler
        )
        weight_threshold = float(tensor_settings.get("weight_threshold", 0.0))
    elif shared_grid_backend:
        volume = shared_volume
    else:
        volume = o3d.pipelines.integration.ScalableTSDFVolume(
            voxel_length=voxel_size,
            sdf_trunc=voxel_size * truncation_voxels,
            color_type=o3d.pipelines.integration.TSDFVolumeColorType.NoColor,
        )
    if profiler is not None and not shared_grid_backend:
        if tensor_backend:
            o3d.core.cuda.synchronize()
        profiler.record("tsdf_volume_setup", time.perf_counter() - setup_started)
    core_mask_lower = None
    core_mask_upper = None
    core_mask_dims = 0
    if (
        not tensor_backend
        and not shared_grid_backend
        and clip_lower is not None
        and clip_upper is not None
    ):
        core_mask_margin = (truncation_voxels + 2.0) * voxel_size
        core_mask_lower = np.asarray(clip_lower, dtype=np.float64) - core_mask_margin
        core_mask_upper = np.asarray(clip_upper, dtype=np.float64) + core_mask_margin
        core_mask_dims = len(core_mask_lower)
    color = o3d.geometry.Image(np.zeros((height, width, 3), dtype=np.uint8))
    target_device = torch.device(device)
    if profiler is not None:
        profiler.set_stage("gaussian_host_to_device_transfer")
    points_gpu = torch.as_tensor(points, device=target_device)
    scales_gpu = torch.as_tensor(scales, device=target_device)
    quaternions_gpu = torch.as_tensor(quaternions, device=target_device)
    opacity_gpu = torch.as_tensor(opacity, device=target_device)
    colors_gpu = torch.zeros((len(indices), 3), dtype=torch.float32, device=target_device)
    if profiler is not None:
        profiler.record("tile_preprocessing", time.perf_counter() - tile_preprocess_started)
        profiler.buffers(
            gaussian_inputs_gpu=sum(
                tensor.numel() * tensor.element_size()
                for tensor in (points_gpu, scales_gpu, quaternions_gpu, opacity_gpu, colors_gpu)
            ),
            depth_image_estimate=width * height * np.dtype(np.float32).itemsize,
        )
    valid_depth_pixels = 0
    raster_cuda_events = []
    rasterization_host_seconds = 0.0
    first_rasterization_host_seconds = 0.0
    transfer_seconds = 0.0
    integration_seconds = 0.0
    view_index = 0
    tile_artifact_dir = None
    first_view = {}
    if artifact_dir is not None:
        tile_name = "_".join(str(value) for value in tile_key)
        tile_artifact_dir = Path(artifact_dir) / f"tile_{tile_name}"
        tile_artifact_dir.mkdir(parents=True)
    intrinsic_cache: dict[float, tuple[np.ndarray, object, torch.Tensor, object]] = {}

    def _intrinsic_bundle(view_focal: float):
        bundle = intrinsic_cache.get(view_focal)
        if bundle is None:
            matrix = np.asarray(
                (
                    (view_focal, 0.0, width / 2.0),
                    (0.0, view_focal, height / 2.0),
                    (0.0, 0.0, 1.0),
                ),
                dtype=np.float64,
            )
            o3d_intr = o3d.camera.PinholeCameraIntrinsic(
                width, height, view_focal, view_focal, width / 2.0 - 0.5, height / 2.0 - 0.5
            )
            gpu_intr = torch.as_tensor(matrix, dtype=torch.float32, device=target_device).unsqueeze(
                0
            )
            o3d_intr_tensor = o3d.core.Tensor(matrix, o3d.core.float64) if tensor_backend else None
            bundle = (matrix, o3d_intr, gpu_intr, o3d_intr_tensor)
            intrinsic_cache[view_focal] = bundle
        return bundle

    gpu_state = {
        "volume": volume,
        "points": points_gpu,
        "scales": scales_gpu,
        "quaternions": quaternions_gpu,
        "opacity": opacity_gpu,
        "colors": colors_gpu,
    }

    def _integrate_view(
        world_to_camera: np.ndarray,
        view_focal: float,
        view_near: float,
        view_far: float,
        probes_gpu: torch.Tensor | None = None,
        agree_gpu: torch.Tensor | None = None,
    ) -> None:
        nonlocal valid_depth_pixels, rasterization_host_seconds, first_rasterization_host_seconds
        nonlocal transfer_seconds, integration_seconds, view_index
        if view_index < len(cameras):
            progress.update(
                view_index, len(cameras), detail="rendering and integrating orbit views"
            )
        else:
            progress.heartbeat(f"rendering adaptive views ({view_index:,} integrated)")
        intrinsic_matrix, intrinsic, intrinsics_gpu, view_intrinsic_tensor = _intrinsic_bundle(
            view_focal
        )
        if profiler is not None:
            profiler.set_stage("rasterization_host_call")
        render_started = time.perf_counter()
        if profiler is not None:
            cuda_start = torch.cuda.Event(enable_timing=True)
            cuda_end = torch.cuda.Event(enable_timing=True)
            cuda_start.record()
        camera_tensor = torch.as_tensor(world_to_camera, dtype=torch.float32, device=target_device)
        depth, alpha_image = _render_depth_view(
            rasterization,
            gpu_state["points"],
            gpu_state["quaternions"],
            gpu_state["scales"],
            gpu_state["opacity"],
            gpu_state["colors"],
            camera_tensor,
            intrinsics_gpu,
            width,
            height,
            view_near,
            view_far,
            depth_method,
        )
        if profiler is not None:
            cuda_end.record()
            raster_cuda_events.append((cuda_start, cuda_end))
        render_call_seconds = time.perf_counter() - render_started
        rasterization_host_seconds += render_call_seconds
        if view_index == 0:
            first_rasterization_host_seconds = render_call_seconds
        if profiler is not None:
            profiler.set_stage("depth_masking")
        valid = _valid_depth(depth, alpha_image, view_near, view_far, alpha_threshold)
        if probes_gpu is not None and agree_gpu is not None:
            _update_probe_coverage_gpu(
                agree_gpu,
                probes_gpu,
                depth,
                valid,
                intrinsic_matrix,
                world_to_camera,
                view_near,
                view_far,
                voxel_size,
                target_device,
            )
        masked_depth = torch.where(valid, depth, 0.0).to(torch.float32)
        if tile_artifact_dir is not None:
            if profiler is not None:
                profiler.set_stage("depth_artifact_capture")
            if view_index == 0:
                first_view.update(intrinsic_matrix=intrinsic_matrix, far=view_far, near=view_near)
            artifact_path = tile_artifact_dir / f"view_{view_index:03d}.npz"
            np.savez_compressed(
                artifact_path,
                depth=masked_depth.cpu().numpy(),
                alpha=alpha_image.cpu().numpy(),
                valid=valid.cpu().numpy(),
                pose=world_to_camera,
                intrinsic_matrix=intrinsic_matrix,
                near=view_near,
                far=view_far,
            )
        if tensor_backend:
            if profiler is not None:
                profiler.set_stage("tsdf_depth_handoff")
            transfer_started = time.perf_counter()
            integration_volume = gpu_state["volume"]
            depth_image = _open3d_depth_image(_pad_tensor_depth(masked_depth), target_device)
            depth_max = float(view_far)
            cam_o3d = o3d.core.Tensor(world_to_camera, o3d.core.float64)
            if profiler is not None:
                profiler.record("tsdf_depth_handoff", time.perf_counter() - transfer_started)
                profiler.set_stage("tsdf_block_discovery")
            discovery_started = time.perf_counter()
            try:
                block_coordinates = integration_volume.compute_unique_block_coordinates(  # ty: ignore[missing-union-attribute]
                    depth_image,
                    view_intrinsic_tensor,
                    cam_o3d,
                    1.0,
                    depth_max,
                    truncation_voxels,
                )
                if block_coordinates.shape[0] > 0:
                    block_map = integration_volume.hashmap()  # ty: ignore[missing-union-attribute]
                    _check_tensor_block_capacity(block_map, block_coordinates, block_count)
                if profiler is not None:
                    o3d.core.cuda.synchronize()
                    profiler.record("tsdf_block_discovery", time.perf_counter() - discovery_started)
                if block_coordinates.shape[0] > 0:
                    if profiler is not None:
                        profiler.set_stage("tsdf_integration")
                    integration_started = time.perf_counter()
                    integration_volume.integrate(  # ty: ignore[missing-union-attribute]
                        block_coordinates,
                        depth_image,
                        view_intrinsic_tensor,
                        cam_o3d,
                        1.0,
                        depth_max,
                        truncation_voxels,
                    )
                    o3d.core.cuda.synchronize()
                    integration_seconds += time.perf_counter() - integration_started
            except RuntimeError as exc:
                if "No block is touched in TSDF volume" not in str(exc):
                    raise
            valid_count = int(torch.count_nonzero(masked_depth).item())
            del depth_image
        else:
            if profiler is not None:
                profiler.set_stage("device_to_host_transfer_and_wait")
            transfer_started = time.perf_counter()
            depth_array = masked_depth.cpu().numpy()
            if shared_grid_backend:
                depth_array = _mask_depth_to_tile_core(
                    depth_array,
                    intrinsic_matrix,
                    world_to_camera,
                    shared_core_lower,
                    shared_core_upper,
                    shared_dimensions,
                )
            elif core_mask_lower is not None and core_mask_upper is not None:
                depth_array = _mask_depth_to_tile_core(
                    depth_array,
                    intrinsic_matrix,
                    world_to_camera,
                    core_mask_lower,
                    core_mask_upper,
                    core_mask_dims,
                )
            transfer_seconds += time.perf_counter() - transfer_started
            rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
                color,
                o3d.geometry.Image(np.ascontiguousarray(depth_array)),
                depth_scale=1.0,
                depth_trunc=view_far,
                convert_rgb_to_intensity=False,
            )
            if profiler is not None:
                profiler.set_stage("tsdf_integration")
            integration_started = time.perf_counter()
            gpu_state["volume"].integrate(rgbd, intrinsic, world_to_camera)  # ty: ignore[missing-union-attribute]
            integration_seconds += time.perf_counter() - integration_started
            valid_count = int(np.count_nonzero(depth_array))
            del depth_array
        valid_depth_pixels += valid_count
        view_index += 1
        del camera_tensor, depth, alpha_image, valid, masked_depth

    if not use_nbv:
        for (_, world_to_camera), (view_near, view_far) in zip(cameras, view_clips, strict=True):
            _integrate_view(world_to_camera, focal, view_near, view_far)
    else:
        progress.heartbeat("preparing next-best-view probes")
        probes_np = _build_nbv_probes(points, opacity, tile_lower, tile_upper, voxel_size)
        probes_gpu = torch.as_tensor(probes_np, dtype=torch.float32, device=target_device)
        agree_gpu = torch.zeros(len(probes_np), dtype=torch.int32, device=target_device)
        for (_, world_to_camera), (view_near, view_far) in zip(cameras, view_clips, strict=True):
            _integrate_view(world_to_camera, focal, view_near, view_far, probes_gpu, agree_gpu)

        def _coverage_snapshot() -> tuple[float, float]:
            if len(probes_np) == 0:
                return 0.0, 0.0
            c0 = float((agree_gpu == 0).float().mean().item())
            c2 = float((agree_gpu >= 2).float().mean().item())
            return c0, c2

        c0, c2 = _coverage_snapshot()
        target_cov = float(nbv["target_coverage"])
        min_gain = float(nbv["min_gain"])
        patience = int(nbv["patience"])
        max_positions = int(nbv["max_positions"])
        interior_fov = float(nbv["interior_fov_degrees"])
        interior_focal = _focal_for_fov(height, interior_fov)
        interior_near = float(nbv["interior_near_units"]) * normalization_scale
        preview_shortlist_size = int(nbv["preview_shortlist_size"])
        preview_resolution = int(nbv["preview_resolution"])
        preview_width, preview_height = _preview_dimensions(width, height, preview_resolution)

        if len(probes_np) > 0 and c2 < target_cov:
            progress.heartbeat("preparing next-best-view candidates")
            lo, hi = _tile_interior_box(
                points,
                tile_lower,
                tile_upper,
                normalization_scale,
                meters_per_unit=meters_per_unit,
            )
            candidates, grid, cell_size, dims = _build_nbv_candidate_pool(
                points,
                opacity,
                lo,
                hi,
                normalization_scale,
                voxel_size,
                meters_per_unit=meters_per_unit,
            )
            chosen_positions: list[np.ndarray] = []
            min_sep = 1.0 * normalization_scale / meters_per_unit
            low_gain_streak = 0
            rng = np.random.default_rng(156)

            for _ in range(max_positions):
                if c2 >= target_cov or len(candidates) == 0:
                    break
                uncovered_mask_gpu = agree_gpu < 2
                uncovered_mask = uncovered_mask_gpu.cpu().numpy()
                uncovered_pts = probes_np[uncovered_mask]
                if len(uncovered_pts) == 0:
                    break
                if len(uncovered_pts) > 3000:
                    uncov_sub = uncovered_pts[rng.choice(len(uncovered_pts), 3000, replace=False)]
                else:
                    uncov_sub = uncovered_pts
                available = np.ones(len(candidates), dtype=bool)
                for prev in chosen_positions:
                    available &= np.linalg.norm(candidates - prev, axis=1) >= min_sep
                if not available.any():
                    break
                avail_idx = np.nonzero(available)[0]
                scores = _score_nbv_candidates_los(
                    candidates[avail_idx],
                    uncov_sub,
                    grid,
                    lo,
                    cell_size,
                    dims,
                    normalization_scale,
                    meters_per_unit=meters_per_unit,
                    progress=progress,
                )
                if int(scores.max()) <= 0:
                    break
                min_dir = max(30, int(0.005 * len(probes_np)))
                if preview_shortlist_size > 1 and len(avail_idx) > 1:
                    order_local = sorted(
                        range(len(avail_idx)),
                        key=lambda li: (-int(scores[li]), int(avail_idx[li])),
                    )
                    shortlist_cids = [
                        int(avail_idx[li])
                        for li in order_local[: min(preview_shortlist_size, len(order_local))]
                    ]
                    shortlist_dirs: list[list[int]] = []
                    for cid in shortlist_cids:
                        dc = _nbv_visible_directions(
                            candidates[cid],
                            uncovered_pts,
                            _AXIAL_6_DIRECTIONS,
                            interior_fov,
                            grid,
                            lo,
                            cell_size,
                            dims,
                            normalization_scale,
                            meters_per_unit=meters_per_unit,
                            resolution=(width, height),
                        )
                        edirs = [i for i, cnt in enumerate(dc) if cnt >= min_dir]
                        if not edirs:
                            edirs = [int(np.argmax(dc))]
                        shortlist_dirs.append(edirs)
                    uncov_probes_gpu = probes_gpu[uncovered_mask_gpu]
                    chosen_cid, chosen_dirs, _, _ = _rerank_nbv_shortlist_preview(
                        shortlist_cids,
                        candidates,
                        shortlist_dirs,
                        uncov_probes_gpu,
                        rasterization,
                        gpu_state["points"],
                        gpu_state["quaternions"],
                        gpu_state["scales"],
                        gpu_state["opacity"],
                        gpu_state["colors"],
                        preview_width,
                        preview_height,
                        interior_fov,
                        interior_near,
                        far,
                        alpha_threshold,
                        voxel_size,
                        target_device,
                        progress=progress,
                    )
                    del uncov_probes_gpu
                    pos = candidates[chosen_cid]
                else:
                    pos = candidates[int(avail_idx[int(np.argmax(scores))])]
                    dir_counts = _nbv_visible_directions(
                        pos,
                        uncovered_pts,
                        _AXIAL_6_DIRECTIONS,
                        interior_fov,
                        grid,
                        lo,
                        cell_size,
                        dims,
                        normalization_scale,
                        meters_per_unit=meters_per_unit,
                        resolution=(width, height),
                    )
                    chosen_dirs = [i for i, cnt in enumerate(dir_counts) if cnt >= min_dir]
                    if not chosen_dirs:
                        chosen_dirs = [int(np.argmax(dir_counts))]
                chosen_positions.append(pos)

                prev_c0, prev_c2 = c0, c2
                for di in chosen_dirs:
                    _, world_to_camera = _camera_matrices(pos, pos + _AXIAL_6_DIRECTIONS[di])
                    _integrate_view(
                        world_to_camera,
                        interior_focal,
                        interior_near,
                        far,
                        probes_gpu,
                        agree_gpu,
                    )
                c0, c2 = _coverage_snapshot()
                gain = 0.5 * ((prev_c0 - c0) + (c2 - prev_c2))
                if gain < min_gain:
                    low_gain_streak += 1
                    if low_gain_streak >= patience:
                        break
                else:
                    low_gain_streak = 0

        del probes_gpu, agree_gpu
    if tile_artifact_dir is not None:
        # Publish the manifest only after every selected view has been integrated.
        pending = tile_artifact_dir / "params.tmp.npz"
        np.savez(
            pending,
            format_version=1,
            views=views,
            actual_views=view_index,
            orbit_views=len(cameras),
            alpha_threshold=alpha_threshold,
            voxel_size=voxel_size,
            truncation_voxels=truncation_voxels,
            normalization_center=normalization_center,
            normalization_scale=normalization_scale,
            coordinate_transform=coordinate_transform,
            method=depth_method,
            camera_layout=camera_layout,
            backend=settings.get("backend", "open3d_scalable"),
            **first_view,
        )
        pending.replace(tile_artifact_dir / "params.npz")
    intrinsic_cache.clear()
    gpu_state.clear()
    del points_gpu, scales_gpu, quaternions_gpu, opacity_gpu, colors_gpu
    if not valid_depth_pixels:
        if not shared_grid_backend:
            del volume
            _trim_free_heap_pages()
        if profiler is not None:
            profiler.set_stage("cuda_event_synchronization")
            sync_started = time.perf_counter()
            for _, event in raster_cuda_events:
                event.synchronize()
            profiler.record("cuda_event_synchronization", time.perf_counter() - sync_started)
            profiler.record("rasterization_host_calls", rasterization_host_seconds)
            profiler.record("first_rasterization_host_call", first_rasterization_host_seconds)
            profiler.record("device_to_host_transfer_and_wait", transfer_seconds)
            profiler.record("tsdf_integration", integration_seconds)
            profiler.record(
                "cuda_event_elapsed",
                sum(start.elapsed_time(end) for start, end in raster_cuda_events) / 1000.0,
            )
            if raster_cuda_events:
                profiler.record(
                    "first_rasterization_cuda_event",
                    raster_cuda_events[0][0].elapsed_time(raster_cuda_events[0][1]) / 1000.0,
                )
        return np.empty((0, 3)), np.empty((0, 3), dtype=np.int64), 0
    if shared_grid_backend:
        if profiler is not None:
            profiler.record("rasterization_host_calls", rasterization_host_seconds)
            profiler.record("device_to_host_transfer_and_wait", transfer_seconds)
            profiler.record("tsdf_integration", integration_seconds)
        return np.empty((0, 3)), np.empty((0, 3), dtype=np.int64), valid_depth_pixels
    if profiler is not None:
        profiler.set_stage("cuda_event_synchronization")
        sync_started = time.perf_counter()
        for _, event in raster_cuda_events:
            event.synchronize()
        profiler.record("cuda_event_synchronization", time.perf_counter() - sync_started)
        profiler.record("rasterization_host_calls", rasterization_host_seconds)
        profiler.record("first_rasterization_host_call", first_rasterization_host_seconds)
        profiler.record("device_to_host_transfer_and_wait", transfer_seconds)
        profiler.record("tsdf_integration", integration_seconds)
        profiler.record(
            "cuda_event_elapsed",
            sum(start.elapsed_time(end) for start, end in raster_cuda_events) / 1000.0,
        )
        if raster_cuda_events:
            profiler.record(
                "first_rasterization_cuda_event",
                raster_cuda_events[0][0].elapsed_time(raster_cuda_events[0][1]) / 1000.0,
            )
    if profiler is not None:
        profiler.set_stage("mesh_extraction")
        if tensor_backend and volume is not None:
            # Save counts as scalars so the snapshot does not keep the CUDA volume alive.
            profiler.device_memory_snapshot(
                "before_tsdf_extraction",
                active_blocks=volume.hashmap().size(),
                block_capacity=volume.hashmap().capacity(),
            )
    backend_name = settings.get("backend", "open3d_scalable")

    def _warn_empty_extraction() -> None:
        log_message(
            f"{progress_label} warning: TSDF extraction produced 0 faces despite "
            f"{valid_depth_pixels:,} valid depth pixels "
            f"(backend={backend_name}, truncation_voxels={truncation_voxels:g})"
        )

    extraction_started = time.perf_counter()
    progress.heartbeat(f"extracting TSDF mesh ({view_index:,} views integrated)")
    try:
        # The None member comes from the shared_volume default; not None here.
        mesh = (
            volume.extract_triangle_mesh(weight_threshold=weight_threshold)  # ty: ignore[missing-union-attribute]
            if tensor_backend
            else volume.extract_triangle_mesh()  # ty: ignore[missing-union-attribute]
        )
        if tensor_backend:
            o3d.core.cuda.synchronize()
    except RuntimeError as exc:
        if tensor_backend and "Tensor has shape {0}" in str(exc):
            _warn_empty_extraction()
            return np.empty((0, 3)), np.empty((0, 3), dtype=np.int64), valid_depth_pixels
        raise
    finally:
        if profiler is not None:
            profiler.record("mesh_extraction", time.perf_counter() - extraction_started)
    if tensor_backend:
        if profiler is not None:
            profiler.device_memory_snapshot("after_tsdf_extraction")
            profiler.set_stage("tsdf_mesh_download")
        download_started = time.perf_counter()
        vertices_tensor = mesh.vertex.positions.to(o3d.core.Device("CPU:0"))
        triangles_tensor = mesh.triangle.indices.to(o3d.core.Device("CPU:0"))
        vertices = np.asarray(vertices_tensor.numpy(), dtype=np.float64)
        triangles = np.asarray(triangles_tensor.numpy(), dtype=np.int64)
        del volume, mesh, vertices_tensor, triangles_tensor
        if profiler is not None:
            profiler.record("tsdf_mesh_download", time.perf_counter() - download_started)
            profiler.device_memory_snapshot("after_tsdf_release")
        _trim_free_heap_pages()
        if not len(triangles):
            _warn_empty_extraction()
            return np.empty((0, 3)), np.empty((0, 3), dtype=np.int64), valid_depth_pixels
        return vertices, triangles, valid_depth_pixels
    del volume
    _trim_free_heap_pages()
    if not mesh.has_triangles():
        del mesh
        _trim_free_heap_pages()
        _warn_empty_extraction()
        return np.empty((0, 3)), np.empty((0, 3), dtype=np.int64), valid_depth_pixels
    vertices = np.asarray(mesh.vertices, dtype=np.float64)
    triangles = np.asarray(mesh.triangles, dtype=np.int64)
    del mesh
    _trim_free_heap_pages()
    return vertices, triangles, valid_depth_pixels
