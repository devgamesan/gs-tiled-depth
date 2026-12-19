"""Per-tile virtual depth rendering and TSDF mesh extraction."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch
import torch.utils.dlpack  # noqa: F401 -- imported explicitly so torch.utils.dlpack is statically visible

from .console import log as log_message
from .gaussian_geometry import _UP_Y_TO_Z, _sigmoid, _transformed_quaternions
from .virtual_depth import _mask_depth_to_tile_core, _render_depth_view, _tile_cameras, _valid_depth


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
    local_depth_dir=None,
):
    import open3d as o3d
    from gsplat import rasterization

    if profiler is not None:
        profiler.set_stage("tile_preprocessing")
    tile_preprocess_started = time.perf_counter()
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
    opacity_logits = np.asarray(data.columns["opacity"][indices], dtype=np.float64)
    opacity = _sigmoid(opacity_logits).astype(np.float32)
    del opacity_logits
    width, height = map(int, resolution)
    cameras, focal, near, far = _tile_cameras(
        points,
        tile_lower,
        tile_upper,
        views,
        resolution,
        fov_degrees,
        camera_margin,
        clip_radius_factor,
    )
    intrinsic_matrix = np.asarray(
        ((focal, 0.0, width / 2.0), (0.0, focal, height / 2.0), (0.0, 0.0, 1.0)),
        dtype=np.float64,
    )
    intrinsic = o3d.camera.PinholeCameraIntrinsic(
        width, height, focal, focal, width / 2.0, height / 2.0
    )
    if profiler is not None:
        profiler.buffers(
            points=points.nbytes,
            scales=scales.nbytes,
            quaternions=quaternions.nbytes,
            opacity=opacity.nbytes,
        )
        profiler.set_stage("tsdf_volume_setup")
    settings = tsdf_settings or {}
    tensor_backend = settings.get("backend", "open3d_scalable") == "open3d_tensor"
    shared_grid_backend = settings.get("backend") == "shared_grid"
    if tensor_backend:
        tensor_settings = settings.get("open3d_tensor", {})
        backend_device = _open3d_cuda_device(o3d, torch.device(device).index or 0)
        block_count = int(tensor_settings.get("block_count", 16384))
        block_resolution = 16
        bytes_per_block = block_resolution**3 * 2 * np.dtype(np.float32).itemsize + 64
        estimated_volume_bytes = block_count * bytes_per_block
        if profiler is not None:
            profiler.buffers(tsdf_tensor_capacity_estimate=estimated_volume_bytes)
        budget_bytes = int(tensor_settings.get("vram_budget_mib", 4096)) * 1024**2
        free_bytes, _ = torch.cuda.mem_get_info(torch.device(device))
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
        intrinsic_tensor = o3d.core.Tensor(intrinsic_matrix, o3d.core.float64)
        weight_threshold = float(tensor_settings.get("weight_threshold", 0.0))
        log_message(
            f"[tsdf] backend=open3d_tensor blocks={block_count} "
            f"estimated_vram_mib={estimated_volume_bytes / 1024**2:.1f}"
        )
    elif shared_grid_backend:
        volume = shared_volume
    else:
        volume = o3d.pipelines.integration.ScalableTSDFVolume(
            voxel_length=voxel_size,
            sdf_trunc=voxel_size * truncation_voxels,
            color_type=o3d.pipelines.integration.TSDFVolumeColorType.NoColor,
        )
    color = o3d.geometry.Image(np.zeros((height, width, 3), dtype=np.uint8))
    target_device = torch.device(device)
    if profiler is not None:
        profiler.set_stage("gaussian_host_to_device_transfer")
    points_gpu = torch.as_tensor(points, device=target_device)
    scales_gpu = torch.as_tensor(scales, device=target_device)
    quaternions_gpu = torch.as_tensor(quaternions, device=target_device)
    opacity_gpu = torch.as_tensor(opacity, device=target_device)
    colors_gpu = torch.zeros((len(indices), 3), dtype=torch.float32, device=target_device)
    intrinsics_gpu = torch.as_tensor(
        intrinsic_matrix, dtype=torch.float32, device=target_device
    ).unsqueeze(0)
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
    for view_index, (_, world_to_camera) in enumerate(cameras):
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
            points_gpu,
            quaternions_gpu,
            scales_gpu,
            opacity_gpu,
            colors_gpu,
            camera_tensor,
            intrinsics_gpu,
            width,
            height,
            near,
            far,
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
        valid = _valid_depth(depth, alpha_image, near, far, alpha_threshold)
        if profiler is not None:
            profiler.set_stage("device_to_host_transfer_and_wait")
        transfer_started = time.perf_counter()
        masked_depth = torch.where(valid, depth, 0.0).to(torch.float32)
        if artifact_dir is not None:
            tile_name = "_".join(str(value) for value in tile_key)
            tile_artifact_dir = Path(artifact_dir) / f"tile_{tile_name}"
            tile_artifact_dir.mkdir(parents=True, exist_ok=True)
            if view_index == 0:
                np.savez(
                    tile_artifact_dir / "params.npz",
                    views=views,
                    intrinsic_matrix=intrinsic_matrix,
                    far=far,
                    near=near,
                    alpha_threshold=alpha_threshold,
                    voxel_size=voxel_size,
                    truncation_voxels=truncation_voxels,
                    normalization_center=normalization_center,
                    normalization_scale=normalization_scale,
                    coordinate_transform=coordinate_transform,
                    method=depth_method,
                    backend=settings.get("backend", "open3d_scalable"),
                )
            artifact_path = tile_artifact_dir / f"view_{view_index:03d}.npz"
            np.savez_compressed(
                artifact_path,
                depth=masked_depth.cpu().numpy(),
                alpha=alpha_image.cpu().numpy(),
                valid=valid.cpu().numpy(),
                pose=world_to_camera,
            )
        if tensor_backend:
            if profiler is not None:
                profiler.set_stage("tsdf_integration")
            integration_started = time.perf_counter()
            integration_volume = volume
            backend_device = _open3d_cuda_device(o3d, target_device.index or 0)
            depth_image = _open3d_depth_image(masked_depth, target_device)
            depth_max = float(far)
            camera_tensor = o3d.core.Tensor(world_to_camera, o3d.core.float64)
            try:
                # The open3d volume is never None in this backend branch; ty cannot
                # narrow it because the None member comes from the shared_volume default.
                block_coordinates = integration_volume.compute_unique_block_coordinates(  # ty: ignore[missing-union-attribute]
                    depth_image,
                    intrinsic_tensor,
                    camera_tensor,
                    1.0,
                    depth_max,
                    truncation_voxels,
                )
                if block_coordinates.shape[0] > 0:
                    active_blocks = integration_volume.hashmap().size()  # ty: ignore[missing-union-attribute]
                    _, existing_mask = integration_volume.hashmap().find(block_coordinates)  # ty: ignore[missing-union-attribute]
                    new_blocks = int(existing_mask.logical_not().to(o3d.core.int32).sum().item())
                    if active_blocks + new_blocks > block_count:
                        raise RuntimeError(
                            "Open3D Tensor TSDF exceeded configured block capacity "
                            f"({active_blocks}+{new_blocks} > {block_count})"
                        )
                    integration_volume.integrate(  # ty: ignore[missing-union-attribute]
                        block_coordinates,
                        depth_image,
                        intrinsic_tensor,
                        camera_tensor,
                        1.0,
                        depth_max,
                        truncation_voxels,
                    )
                    if tensor_backend:
                        o3d.core.cuda.synchronize()
                    integration_seconds += time.perf_counter() - integration_started
            except RuntimeError as exc:
                if "No block is touched in TSDF volume" in str(exc):
                    pass
                else:
                    raise
            valid_count = int(torch.count_nonzero(masked_depth).item())
            del depth_image
        else:
            depth_array = masked_depth.cpu().numpy()
            if local_depth_dir is not None:
                from .local_grid import write_frame

                write_frame(
                    local_depth_dir, view_index, depth_array, intrinsic_matrix, world_to_camera, far
                )
            if shared_grid_backend:
                depth_array = _mask_depth_to_tile_core(
                    depth_array,
                    intrinsic_matrix,
                    world_to_camera,
                    shared_core_lower,
                    shared_core_upper,
                    shared_dimensions,
                )
            transfer_seconds += time.perf_counter() - transfer_started
            rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
                color,
                o3d.geometry.Image(np.ascontiguousarray(depth_array)),
                depth_scale=1.0,
                depth_trunc=far,
                convert_rgb_to_intensity=False,
            )
            if profiler is not None:
                profiler.set_stage("tsdf_integration")
            integration_started = time.perf_counter()
            # The None member comes from the shared_volume default; not None here.
            volume.integrate(rgbd, intrinsic, world_to_camera)  # ty: ignore[missing-union-attribute]
            integration_seconds += time.perf_counter() - integration_started
            valid_count = int(np.count_nonzero(depth_array))
            del depth_array
        valid_depth_pixels += valid_count
        del camera_tensor, depth, alpha_image, valid, masked_depth
    del points_gpu, scales_gpu, quaternions_gpu, opacity_gpu, colors_gpu, intrinsics_gpu
    if not valid_depth_pixels:
        if not shared_grid_backend:
            del volume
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
    extraction_started = time.perf_counter()
    try:
        # The None member comes from the shared_volume default; not None here.
        mesh = (
            volume.extract_triangle_mesh(weight_threshold=weight_threshold)  # ty: ignore[missing-union-attribute]
            if tensor_backend
            else volume.extract_triangle_mesh()  # ty: ignore[missing-union-attribute]
        )
    except RuntimeError as exc:
        if tensor_backend and "Tensor has shape {0}" in str(exc):
            if profiler is not None:
                profiler.record("mesh_extraction", time.perf_counter() - extraction_started)
            return np.empty((0, 3)), np.empty((0, 3), dtype=np.int64), valid_depth_pixels
        raise
    if tensor_backend:
        o3d.core.cuda.synchronize()
        vertices_tensor = mesh.vertex.positions.to(o3d.core.Device("CPU:0"))
        triangles_tensor = mesh.triangle.indices.to(o3d.core.Device("CPU:0"))
        vertices = np.asarray(vertices_tensor.numpy(), dtype=np.float64)
        triangles = np.asarray(triangles_tensor.numpy(), dtype=np.int64)
        del volume, mesh
        if profiler is not None:
            profiler.record("mesh_extraction", time.perf_counter() - extraction_started)
        if not len(triangles):
            return np.empty((0, 3)), np.empty((0, 3), dtype=np.int64), valid_depth_pixels
        return vertices, triangles, valid_depth_pixels
    del volume
    if profiler is not None:
        profiler.record("mesh_extraction", time.perf_counter() - extraction_started)
    if not mesh.has_triangles():
        return np.empty((0, 3)), np.empty((0, 3), dtype=np.int64), valid_depth_pixels
    return (
        np.asarray(mesh.vertices, dtype=np.float64),
        np.asarray(mesh.triangles, dtype=np.int64),
        valid_depth_pixels,
    )
