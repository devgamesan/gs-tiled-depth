"""Tiled Gaussian virtual-depth rendering and TSDF reconstruction."""

from __future__ import annotations

import fcntl
import hashlib
import json
import math
import os
import resource
import threading
import time
from pathlib import Path

import numpy as np
import torch

from .meshio import MESH_EXTENSIONS, mesh_from_arrays, save_mesh_atomic
from .meshops import apply_pipeline
from .plyio import GaussianPly, read_gaussian_ply


def _log(message: str) -> None:
    print(message, flush=True)


class Heartbeat:
    def __init__(self, interval: float = 5.0):
        self.interval = interval
        self.stage = "initializing"
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def __enter__(self):
        self._thread.start()
        return self

    def set(self, stage: str):
        self.stage = stage

    def _run(self):
        while not self._stop.wait(self.interval):
            _log(f"[{self.stage}] 処理中 ({int(self.interval)}秒経過)")

    def __exit__(self, *_):
        self._stop.set()
        self._thread.join()


def _sigmoid(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float32)
    return 1.0 / (1.0 + np.exp(-np.clip(values, -80, 80)))


def _axis_vectors(up_axis: str) -> tuple[np.ndarray, tuple[int, int], int]:
    if up_axis == "Y":
        return np.array([0.0, 1.0, 0.0]), (0, 2), 1
    if up_axis == "Z":
        return np.array([0.0, 0.0, 1.0]), (0, 1), 2
    raise ValueError("scene.up_axis must be Y or Z")


def _tile_candidates(data: GaussianPly, tile_bounds, horizontal, overlap, support_sigma):
    x_min, x_max, y_min, y_max = tile_bounds
    keep = np.zeros(data.count, dtype=bool)
    chunk_size = 1_000_000
    for start in range(0, data.count, chunk_size):
        end = min(start + chunk_size, data.count)
        scale_max = np.maximum.reduce(
            [data.columns[f"scale_{axis}"][start:end] for axis in range(3)]
        )
        support = np.exp(np.clip(scale_max, -20, 20)) * support_sigma + overlap
        first = data.columns["xyz"[horizontal[0]]][start:end]
        second = data.columns["xyz"[horizontal[1]]][start:end]
        keep[start:end] = (
            (first + support >= x_min)
            & (first - support <= x_max)
            & (second + support >= y_min)
            & (second - support <= y_max)
        )
    return keep


def _filter_gaussians(data: GaussianPly, indices: np.ndarray, config: dict) -> np.ndarray:
    settings = config["pipelines"]["reconstruction"]
    positions = data.positions_at(indices)
    if settings["floater_removal"]["enabled"] and len(indices) > 1:
        from scipy.spatial import cKDTree

        floater = settings["floater_removal"]
        opacity = _sigmoid(data.columns["opacity"][indices])
        k = min(int(floater["min_neighbors"]) + 1, len(indices))
        distances, _ = cKDTree(positions).query(positions, k=k, workers=-1)
        if distances.ndim == 1:
            neighbor_count = (
                distances[:, None]
                <= floater["neighbor_radius_voxels"] * settings["tsdf"]["voxel_size"]
            ).sum(axis=1)
        else:
            neighbor_count = (
                distances[:, 1:]
                <= floater["neighbor_radius_voxels"] * settings["tsdf"]["voxel_size"]
            ).sum(axis=1)
        keep = (opacity > floater["opacity_max"]) | (neighbor_count >= floater["min_neighbors"])
        indices = indices[keep]
        positions = positions[keep]
    thinning = settings["gaussian_thinning"]
    if thinning["enabled"] and len(indices):
        cell_size = thinning["cell_size_voxels"] * settings["tsdf"]["voxel_size"]
        cells = np.floor(positions / cell_size).astype(np.int64)
        opacity = _sigmoid(data.columns["opacity"][indices])
        if thinning["priority"] == "opacity_scale_volume":
            scales = np.column_stack([data.columns[f"scale_{i}"][indices] for i in range(3)])
            scale_volume = np.exp(np.clip(scales, -20, 20)).prod(axis=1)
            score = opacity * scale_volume
        else:
            score = opacity
        order = np.lexsort((indices, -score, cells[:, 2], cells[:, 1], cells[:, 0]))
        sorted_cells = cells[order]
        starts = np.r_[True, np.any(sorted_cells[1:] != sorted_cells[:-1], axis=1)]
        group_start = np.maximum.accumulate(np.where(starts, np.arange(len(order)), 0))
        keep = np.arange(len(order)) - group_start < int(thinning["max_per_cell"])
        indices = indices[order[keep]]
    return indices


def _camera_matrices(position: np.ndarray, target: np.ndarray, world_up: np.ndarray):
    forward = target - position
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, world_up)
    right /= np.linalg.norm(right)
    down = np.cross(forward, right)
    camera_to_world = np.eye(4, dtype=np.float64)
    camera_to_world[:3, :3] = np.column_stack((right, down, forward))
    camera_to_world[:3, 3] = position
    return camera_to_world, np.linalg.inv(camera_to_world)


def _surface_voxel_keys(
    depth: np.ndarray,
    valid: np.ndarray,
    camera_to_world: np.ndarray,
    intrinsics: np.ndarray,
    voxel_size: float,
) -> np.ndarray:
    rows, columns = np.nonzero(valid)
    z = depth[rows, columns]
    camera_points = np.column_stack(
        (
            (columns - intrinsics[0, 2]) * z / intrinsics[0, 0],
            (rows - intrinsics[1, 2]) * z / intrinsics[1, 1],
            z,
            np.ones(len(z)),
        )
    )
    world_points = (camera_points @ camera_to_world.T)[:, :3]
    return np.floor(world_points / voxel_size).astype(np.int64)


def _structured_keys(keys: np.ndarray) -> np.ndarray:
    records = np.empty(len(keys), dtype=[("x", "i8"), ("y", "i8"), ("z", "i8")])
    records["x"], records["y"], records["z"] = keys.T
    return records


def _filter_depth_image(
    depth: np.ndarray, valid: np.ndarray, settings: dict, tsdf_settings: dict, focal_y: float
) -> np.ndarray:
    from scipy.ndimage import gaussian_filter

    if not valid.any():
        return depth
    median_depth = float(np.median(depth[valid]))
    pixels_per_voxel = (
        focal_y
        * float(tsdf_settings["voxel_size"])
        / max(median_depth, float(tsdf_settings["voxel_size"]))
    )
    sigma_pixels = float(settings["sigma_voxels"]) * pixels_per_voxel
    radius_pixels = int(math.ceil(float(settings["radius_voxels"]) * pixels_per_voxel))
    if radius_pixels < 1 or sigma_pixels <= 0:
        return depth
    weights = gaussian_filter(valid.astype(np.float32), sigma_pixels, radius=radius_pixels)
    values = gaussian_filter(depth * valid, sigma_pixels, radius=radius_pixels)
    filtered = depth.copy()
    filtered[valid] = (values / np.maximum(weights, 1e-8))[valid]
    return filtered


def _render_tile(
    indices: np.ndarray,
    data: GaussianPly,
    tile_bbox,
    config: dict,
    device: torch.device,
    heartbeat: Heartbeat,
):
    from gsplat import rasterization

    settings = config["pipelines"]["reconstruction"]
    depth_settings = settings["virtual_depth"]
    tsdf_settings = settings["tsdf"]
    world_up, horizontal, up_index = _axis_vectors(config["scene"]["up_axis"])
    width, height = map(int, depth_settings["resolution"])
    fov_y = math.radians(float(depth_settings["vertical_fov_degrees"]))
    fy = height / (2 * math.tan(fov_y / 2))
    fx = fy
    intrinsics = np.array([[fx, 0, width / 2], [0, fy, height / 2], [0, 0, 1]], dtype=np.float64)
    points = data.positions_at(indices).astype(np.float32)
    scales_log = np.column_stack([data.columns[f"scale_{i}"][indices] for i in range(3)]).astype(
        np.float32
    )
    scales = np.exp(np.clip(scales_log, -20, 20))
    quaternions = np.column_stack([data.columns[f"rot_{i}"][indices] for i in range(4)]).astype(
        np.float32
    )
    quaternion_lengths = np.linalg.norm(quaternions, axis=1, keepdims=True)
    quaternions = quaternions / np.maximum(quaternion_lengths, 1e-8)
    opacity = _sigmoid(data.columns["opacity"][indices])
    positions_gpu = torch.as_tensor(points, device=device)
    scales_gpu = torch.as_tensor(scales, device=device)
    quaternions_gpu = torch.as_tensor(quaternions, device=device)
    opacity_gpu = torch.as_tensor(opacity, device=device)
    bbox_extent = np.array([tile_bbox[1] - tile_bbox[0], tile_bbox[3] - tile_bbox[2], 0.0])
    scene_center = points.mean(axis=0).astype(np.float64)
    scene_center[horizontal[0]] = (tile_bbox[0] + tile_bbox[1]) / 2
    scene_center[horizontal[1]] = (tile_bbox[2] + tile_bbox[3]) / 2
    vertical_min, vertical_max = np.quantile(points[:, up_index], [0.01, 0.99])
    scene_center[up_index] = (vertical_min + vertical_max) / 2
    extent = points.max(axis=0) - points.min(axis=0)
    radius = max(float(np.linalg.norm(extent)) / 2, float(np.max(bbox_extent)) / 2, 1e-4)
    camera_distance = radius * float(depth_settings["camera_margin"]) / math.sin(fov_y / 2)
    near = max(camera_distance - radius * 1.2, float(tsdf_settings["voxel_size"]))
    far = camera_distance + radius * 1.2
    views = int(depth_settings["views"])
    elevations = depth_settings["elevation_degrees"]
    min_observations = int(tsdf_settings["min_observations"])
    observation_frames = []
    frame_voxel_keys = []
    voxel_filter = settings["voxel_filter"]
    for index in range(views):
        elevation = math.radians(float(elevations[index % len(elevations)]))
        azimuth = 2 * math.pi * index / views
        direction = (
            math.cos(elevation)
            * (
                math.cos(azimuth) * np.eye(3)[horizontal[0]]
                + math.sin(azimuth) * np.eye(3)[horizontal[1]]
            )
            + math.sin(elevation) * world_up
        )
        camera_position = scene_center + direction * camera_distance
        camera_to_world, world_to_camera = _camera_matrices(camera_position, scene_center, world_up)
        image, alpha, _ = rasterization(
            means=positions_gpu,
            quats=quaternions_gpu,
            scales=scales_gpu,
            opacities=opacity_gpu,
            colors=torch.zeros((len(indices), 3), dtype=torch.float32, device=device),
            viewmats=torch.as_tensor(world_to_camera, dtype=torch.float32, device=device).unsqueeze(
                0
            ),
            Ks=torch.as_tensor(intrinsics, dtype=torch.float32, device=device).unsqueeze(0),
            width=width,
            height=height,
            near_plane=near,
            far_plane=far,
            render_mode="ED",
        )
        depth = image[0, ..., 0]
        alpha_image = alpha[0, ..., 0]
        valid = (
            torch.isfinite(depth)
            & (depth >= near)
            & (depth <= far)
            & (alpha_image >= depth_settings["min_alpha"])
        )
        valid_array = valid.cpu().numpy()
        depth_array = torch.where(valid, depth, 0).float().cpu().numpy()
        if min_observations > 1 and valid_array.any():
            frame_keys = _surface_voxel_keys(
                depth_array,
                valid_array,
                camera_to_world,
                intrinsics,
                float(tsdf_settings["voxel_size"]),
            )
            frame_voxel_keys.append(np.unique(frame_keys, axis=0))
            observation_frames.append((depth_array, valid_array, world_to_camera, far))
        elif valid_array.any():
            observation_frames.append((depth_array, valid_array, world_to_camera, far))
        heartbeat.set(f"深度描画 {index + 1}/{views}")
    if min_observations > 1 and observation_frames:
        heartbeat.set("TSDF観測数の集計")
        all_keys = np.concatenate(frame_voxel_keys, axis=0)
        unique_keys, observation_counts = np.unique(_structured_keys(all_keys), return_counts=True)
        accepted_frames = []
        for depth_array, valid_array, world_to_camera, far in observation_frames:
            keys = _surface_voxel_keys(
                depth_array,
                valid_array,
                np.linalg.inv(world_to_camera),
                intrinsics,
                float(tsdf_settings["voxel_size"]),
            )
            observed = observation_counts[np.searchsorted(unique_keys, _structured_keys(keys))]
            accepted = np.zeros(valid_array.shape, dtype=bool)
            accepted[np.nonzero(valid_array)] = observed >= min_observations
            if accepted.any():
                if voxel_filter["enabled"]:
                    depth_array = _filter_depth_image(
                        depth_array, accepted, voxel_filter, tsdf_settings, fy
                    )
                accepted_frames.append((np.where(accepted, depth_array, 0), world_to_camera, far))
    else:
        accepted_frames = []
        for depth_array, valid_array, world_to_camera, far in observation_frames:
            if voxel_filter["enabled"]:
                depth_array = _filter_depth_image(
                    depth_array, valid_array, voxel_filter, tsdf_settings, fy
                )
            accepted_frames.append((depth_array, world_to_camera, far))

    if not observation_frames:
        accepted_frames = []
    depths = (
        np.stack([frame[0] for frame in accepted_frames]).astype(np.float32)
        if accepted_frames
        else np.empty((0, height, width), dtype=np.float32)
    )
    world_to_cameras = (
        np.stack([frame[1] for frame in accepted_frames]).astype(np.float64)
        if accepted_frames
        else np.empty((0, 4, 4), dtype=np.float64)
    )
    fars = np.asarray([frame[2] for frame in accepted_frames], dtype=np.float32)
    return {"depths": depths, "world_to_camera": world_to_cameras, "fars": fars}


def _create_tsdf_volume(config: dict):
    import open3d as o3d

    settings = config["pipelines"]["reconstruction"]["tsdf"]
    return o3d.pipelines.integration.ScalableTSDFVolume(
        voxel_length=float(settings["voxel_size"]),
        sdf_trunc=float(settings["voxel_size"]) * float(settings["truncation_voxels"]),
        color_type=o3d.pipelines.integration.TSDFVolumeColorType.NoColor,
    )


def _integrate_tile_frames(volume, checkpoint: Path, config: dict, heartbeat: Heartbeat):
    import open3d as o3d

    width, height = map(int, config["pipelines"]["reconstruction"]["virtual_depth"]["resolution"])
    depth_settings = config["pipelines"]["reconstruction"]["virtual_depth"]
    fov_y = math.radians(float(depth_settings["vertical_fov_degrees"]))
    fy = height / (2 * math.tan(fov_y / 2))
    fx = fy
    intrinsic = o3d.camera.PinholeCameraIntrinsic(width, height, fx, fy, width / 2, height / 2)
    black = o3d.geometry.Image(np.zeros((height, width, 3), dtype=np.uint8))
    with np.load(checkpoint / "depth.npz") as frames:
        depths = frames["depths"]
        matrices = frames["world_to_camera"]
        fars = frames["fars"]
        for index, (depth, world_to_camera, far) in enumerate(
            zip(depths, matrices, fars, strict=True), start=1
        ):
            valid = depth > 0
            _integrate_depth_frame(
                volume, black, depth, valid, intrinsic, world_to_camera, float(far)
            )
            heartbeat.set(f"共通 TSDF 融合 {checkpoint.name} 視点 {index}/{len(depths)}")


def _checkpoint_run_directory(base: Path, identity: dict) -> Path:
    run_hash = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    return base / "gs-tiled-depth" / run_hash


def _integrate_depth_frame(
    volume, black, depth_array, valid_array, intrinsic, world_to_camera, far
):
    import open3d as o3d

    accepted_depth = np.where(valid_array, depth_array, 0).astype(np.float32)
    rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
        black,
        o3d.geometry.Image(np.ascontiguousarray(accepted_depth)),
        depth_scale=1.0,
        depth_trunc=far,
        convert_rgb_to_intensity=False,
    )
    volume.integrate(rgbd, intrinsic, world_to_camera)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _mesh_checksum(vertices: np.ndarray, faces: np.ndarray) -> str:
    digest = hashlib.sha256()
    digest.update(np.ascontiguousarray(vertices).view(np.uint8))
    digest.update(np.ascontiguousarray(faces).view(np.uint8))
    return digest.hexdigest()


def _load_tile(checkpoint: Path, expected_hash: str):
    mesh_file = checkpoint / "depth.npz"
    marker_file = checkpoint / "done.json"
    if not mesh_file.exists() or not marker_file.exists():
        return None
    try:
        marker = json.loads(marker_file.read_text(encoding="utf-8"))
        if marker.get("key") != expected_hash or _sha256_file(mesh_file) != marker.get("sha256"):
            return None
        with np.load(mesh_file) as data:
            return {name: data[name] for name in ("depths", "world_to_camera", "fars")}
    except (OSError, ValueError, KeyError, json.JSONDecodeError):
        return None


def _save_tile(checkpoint: Path, key: str, frames: dict[str, np.ndarray]):
    checkpoint.mkdir(parents=True, exist_ok=True)
    temporary = checkpoint / "depth.npz.tmp"
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, **frames)
    mesh_file = checkpoint / "depth.npz"
    os.replace(temporary, mesh_file)
    metadata = {"key": key, "sha256": _sha256_file(mesh_file)}
    marker_temp = checkpoint / "done.json.tmp"
    marker_temp.write_text(json.dumps(metadata), encoding="utf-8")
    os.replace(marker_temp, checkpoint / "done.json")


def reconstruct(
    input_path: str | Path,
    output_path: str | Path,
    config: dict,
    *,
    device_name="cuda:0",
    work_dir: str | Path | None = None,
    report_path: str | Path | None = None,
    overwrite: bool = False,
) -> dict:
    source = Path(input_path).resolve()
    output = Path(output_path).resolve()
    if source == output:
        raise ValueError("input and output paths must differ")
    if output.suffix.lower() not in MESH_EXTENSIONS:
        raise ValueError(f"unsupported output format: {output.suffix}")
    if report_path is not None:
        report_output = Path(report_path).resolve()
        if report_output in {source, output}:
            raise ValueError("report path must differ from input and output paths")
    if work_dir is not None and output.is_relative_to(Path(work_dir).resolve()):
        raise ValueError("output file cannot be inside the checkpoint work directory")
    if not source.is_file():
        raise FileNotFoundError(source)
    if output.exists() and not overwrite:
        raise FileExistsError(f"output exists (pass --overwrite): {output}")
    if not torch.cuda.is_available():
        raise RuntimeError("virtual-depth reconstruction requires an available CUDA device")
    device = torch.device(device_name)
    if device.type != "cuda":
        raise ValueError("reconstruction device must be cuda:N")
    if device.index is not None and device.index >= torch.cuda.device_count():
        raise ValueError(f"CUDA device index is unavailable: {device_name}")
    torch.cuda.set_device(device)
    report = {"input": str(source), "output": str(output), "tiles": [], "started_at": time.time()}
    started = time.perf_counter()
    with Heartbeat() as heartbeat:
        heartbeat.set("PLY読み込み・座標索引")
        _log(f"[PLY] Gaussian 読込開始: {source}")
        data = read_gaussian_ply(source)
        input_hash = data.source_sha256
        _log(f"[PLY] {data.count:,} Gaussian, SHA-256={data.source_sha256[:16]}…")
        world_up, horizontal, up_index = _axis_vectors(config["scene"]["up_axis"])
        tile_size = float(config["pipelines"]["reconstruction"]["tiling"]["tile_size"])
        mins = data.minimum
        maxs = data.maximum
        grid_min = np.floor(mins[list(horizontal)] / tile_size).astype(int)
        grid_max = np.floor(maxs[list(horizontal)] / tile_size).astype(int)
        tile_specs = []
        for a in range(grid_min[0], grid_max[0] + 1):
            for b in range(grid_min[1], grid_max[1] + 1):
                tile_specs.append(
                    (a, b, a * tile_size, (a + 1) * tile_size, b * tile_size, (b + 1) * tile_size)
                )
        if work_dir is None:
            checkpoint_base = output.parent / f".{output.stem}.gs-tiled-depth-work"
        else:
            checkpoint_base = Path(work_dir).resolve()
        checkpoint_base.mkdir(parents=True, exist_ok=True)
        config_hash = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
        identity = {"input_sha256": input_hash, "config_sha256": config_hash, "algorithm": 3}
        checkpoint_root = _checkpoint_run_directory(checkpoint_base, identity)
        checkpoint_root.mkdir(parents=True, exist_ok=True)
        lock = checkpoint_root / ".lock"
        descriptor = os.open(lock, os.O_CREAT | os.O_RDWR, 0o600)
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            os.close(descriptor)
            raise RuntimeError(f"work directory is already in use: {checkpoint_root}") from exc
        try:
            os.ftruncate(descriptor, 0)
            os.write(descriptor, f"{os.getpid()}\n".encode())
            root_marker = checkpoint_root / "run.json"
            if root_marker.exists():
                try:
                    previous = json.loads(root_marker.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError):
                    previous = {}
                if previous != identity:
                    raise RuntimeError(f"checkpoint identity mismatch: {checkpoint_root}")
            root_marker.write_text(json.dumps(identity, indent=2), encoding="utf-8")
            torch.cuda.reset_peak_memory_stats(device.index)
            active_tiles: list[tuple[int, int, Path]] = []
            tiling = config["pipelines"]["reconstruction"]["tiling"]
            overlap = float(tiling["overlap"])
            support_sigma = float(tiling["support_sigma"])
            for tile_number, (a, b, x0, x1, y0, y1) in enumerate(tile_specs, start=1):
                heartbeat.set(f"タイル {tile_number}/{len(tile_specs)} Gaussian抽出")
                bounds = (x0, x1, y0, y1)
                candidate_mask = _tile_candidates(data, bounds, horizontal, overlap, support_sigma)
                indices = np.flatnonzero(candidate_mask)
                if len(indices) == 0:
                    _log(f"[tile {tile_number}/{len(tile_specs)}] 空タイルをスキップ")
                    continue
                indices = _filter_gaussians(data, indices, config)
                if len(indices) == 0:
                    _log(
                        f"[tile {tile_number}/{len(tile_specs)}] 前処理後に Gaussian が残らないためスキップ"
                    )
                    continue
                _log(f"[tile {tile_number}/{len(tile_specs)}] Gaussian={len(indices):,}")
                key_material = json.dumps(
                    {"identity": identity, "tile": [a, b]}, sort_keys=True
                ).encode()
                tile_key = hashlib.sha256(key_material).hexdigest()
                tile_checkpoint = checkpoint_root / f"tile-{a}-{b}"
                tile_started = time.perf_counter()
                cached = _load_tile(tile_checkpoint, tile_key)
                if cached is not None:
                    frames = cached
                    _log(
                        f"[tile {tile_number}/{len(tile_specs)}] checkpoint 再利用 depth_frames={len(frames['depths'])}"
                    )
                else:
                    heartbeat.set(f"タイル {tile_number}/{len(tile_specs)} 深度描画・TSDF融合")
                    frames = _render_tile(
                        indices, data, (x0, x1, y0, y1), config, device, heartbeat
                    )
                    _save_tile(tile_checkpoint, tile_key, frames)
                    _log(
                        f"[tile {tile_number}/{len(tile_specs)}] 深度完了 frames={len(frames['depths'])} time={time.perf_counter() - tile_started:.1f}s"
                    )
                active_tiles.append((a, b, tile_checkpoint))
                report["tiles"].append(
                    {
                        "tile": [a, b],
                        "gaussian_count": int(len(indices)),
                        "depth_frame_count": int(len(frames["depths"])),
                        "elapsed_seconds": time.perf_counter() - tile_started,
                    }
                )
            _log("[TSDF] 全タイルの深度を共通ボリュームへ融合")
            heartbeat.set("共通疎 TSDF の初期化")
            volume = _create_tsdf_volume(config)
            for a, b, tile_checkpoint in active_tiles:
                _log(f"[TSDF] タイル ({a}, {b}) 深度フレームを融合")
                _integrate_tile_frames(volume, tile_checkpoint, config, heartbeat)
            heartbeat.set("共通 TSDF から全体メッシュを抽出")
            fused_mesh = volume.extract_triangle_mesh()
            if not fused_mesh.has_triangles():
                raise RuntimeError("TSDF reconstruction produced no mesh faces")
            mesh = mesh_from_arrays(
                np.asarray(fused_mesh.vertices), np.asarray(fused_mesh.triangles)
            )
            del volume, fused_mesh
            heartbeat.set("境界・非多様体辺を計測")
            mesh = apply_pipeline(mesh, config, log=_log)
            unique_edge_counts = np.bincount(mesh.edges_unique_inverse)
            output.parent.mkdir(parents=True, exist_ok=True)
            heartbeat.set("メッシュの色設定と出力")
            save_mesh_atomic(mesh, output, config, overwrite=overwrite)
            report.update(
                {
                    "status": "completed",
                    "elapsed_seconds": time.perf_counter() - started,
                    "vertex_count": len(mesh.vertices),
                    "face_count": len(mesh.faces),
                    "mesh_sha256": _mesh_checksum(
                        np.asarray(mesh.vertices), np.asarray(mesh.faces)
                    ),
                    "gpu_peak_memory_bytes": int(torch.cuda.max_memory_allocated(device)),
                    "cpu_peak_rss_bytes": int(
                        resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
                    ),
                    "tile_count": len(active_tiles),
                    "tsdf_volume_count": 1,
                    "boundary_edge_count": int(np.count_nonzero(unique_edge_counts == 1)),
                    "non_manifold_edge_count": int(np.count_nonzero(unique_edge_counts > 2)),
                    "watertight": bool(
                        len(unique_edge_counts) > 0 and np.all(unique_edge_counts == 2)
                    ),
                    "source_bounds": {"minimum": mins.tolist(), "maximum": maxs.tolist()},
                    "mesh_bounds": {
                        "minimum": np.asarray(mesh.bounds[0]).tolist(),
                        "maximum": np.asarray(mesh.bounds[1]).tolist(),
                    },
                }
            )
        finally:
            fcntl.flock(descriptor, fcntl.LOCK_UN)
            os.close(descriptor)
    if report_path is not None:
        report_path = Path(report_path)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    _log(
        f"[done] {output} vertices={report['vertex_count']:,} faces={report['face_count']:,} time={report['elapsed_seconds']:.1f}s"
    )
    return report
