"""Reference-compatible per-tile direct-depth reconstruction for Y-up and Z-up PLYs."""

from __future__ import annotations

import fcntl
import hashlib
import importlib.metadata
import json
import os
import resource
import time
from collections.abc import Callable
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .checkpoints import (
    _load_tile,
    _save_tile,
)
from .config import output_up_axis as configured_output_up_axis
from .console import Progress
from .console import log as log_message
from .floater_filter import _filter_floater_gaussians
from .gaussian_geometry import _UP_Y_TO_Z as _UP_Y_TO_Z
from .gaussian_geometry import _UP_Y_TO_Z_QUATERNION as _UP_Y_TO_Z_QUATERNION
from .gaussian_geometry import _activated_opacity as _activated_opacity
from .gaussian_geometry import _covariance_support_half_extents as _covariance_support_half_extents
from .gaussian_geometry import (
    _gaussian_support_half_extents,
    _normalize_scene_bounds,
    _selection_positions,
    axis_rotation_matrix,
    positive_up_axis,
    up_axis_to_z_matrix,
)
from .gaussian_geometry import _sigmoid as _sigmoid
from .gaussian_geometry import _transformed_quaternions as _transformed_quaternions
from .mesh_simplification import _trim_free_heap_pages
from .mesh_topology import _FACE_BATCH_SIZE
from .meshio import (
    MESH_EXTENSIONS,
    mesh_from_arrays,
    paths_alias,
    rotate_mesh_in_place,
    save_mesh_atomic,
    validate_report_path,
    write_json_atomic,
)
from .meshops import (
    HOLE_EVIDENCE_TOLERANCE_VOXELS,
    apply_pipeline,
    edge_topology_counts,
)
from .plyio import read_gaussian_ply
from .profiling import RunProfiler
from .tile_mesh import clip_tile, join_tiles_from_loader, simplify_tile_mesh
from .tile_render import _check_tensor_vram_budget as _check_tensor_vram_budget
from .tile_render import _open3d_cuda_device as _open3d_cuda_device
from .tile_render import _open3d_depth_image as _open3d_depth_image
from .tile_render import _render_tile_mesh
from .tiling import (
    _shared_grid_seam_metrics,
    _tile_gaussian_buckets_2d,
    _tile_gaussian_buckets_3d,
    _tile_grid_spec,
    _tile_grid_spec_3d,
    _TileGridSpec,
)
from .tiling import _tile_core_count as _tile_core_count
from .tiling import _tile_core_count_3d as _tile_core_count_3d
from .tiling import _tile_gaussian_indices as _tile_gaussian_indices
from .tiling import _tile_gaussian_indices_3d as _tile_gaussian_indices_3d
from .tiling import _tile_grid as _tile_grid
from .tiling import _tile_grid_3d as _tile_grid_3d
from .virtual_depth import DEFAULT_NBV_SETTINGS, _resolve_median_backend
from .virtual_depth import _camera_matrices as _camera_matrices
from .virtual_depth import _fibonacci_directions as _fibonacci_directions
from .virtual_depth import _mask_depth_to_tile_core as _mask_depth_to_tile_core
from .virtual_depth import _render_depth_view as _render_depth_view
from .virtual_depth import _render_opacity_median as _render_opacity_median
from .virtual_depth import _tile_cameras as _tile_cameras
from .virtual_depth import _valid_depth as _valid_depth


@dataclass(slots=True)
class _AssembledStitchedMesh:
    mesh: Any
    source_origin: np.ndarray
    stitched_key: str
    checkpoint_reused: bool
    seam_metrics: dict[str, Any]
    mesh_topology: dict[str, dict[str, int]]
    report_timings: dict[str, float]


def _tile_cache_key(run_hash: str, key: tuple[int, ...]) -> str:
    return hashlib.sha256(
        json.dumps({"run": run_hash, "tile": key}, sort_keys=True).encode()
    ).hexdigest()


def _stitched_cache_key(run_hash: str, tsdf_backend: str) -> str:
    return hashlib.sha256(
        json.dumps(
            {"run": run_hash, "stitched_mesh": 3 if tsdf_backend == "shared_grid" else 2},
            sort_keys=True,
        ).encode()
    ).hexdigest()


def _shared_grid_tile_summary(tile_report: dict[str, Any]) -> dict[str, Any]:
    summary: dict[str, Any] = {
        "tile": tile_report["tile"],
        "status": tile_report["status"],
        "core_gaussians": int(tile_report["core_gaussians"]),
        "rendered_gaussians": int(tile_report["rendered_gaussians"]),
        "valid_depth_pixels": int(tile_report["valid_depth_pixels"]),
        "faces": int(tile_report["faces"]),
    }
    for field in (
        "faces_before_tile_simplification",
        "faces_after_tile_simplification",
        "tile_simplification_seconds",
    ):
        if field in tile_report:
            summary[field] = tile_report[field]
    gpu_peak = tile_report.get("gpu_peak_memory_bytes")
    if gpu_peak is not None:
        summary["historical_gpu_peak_memory_bytes"] = gpu_peak
        summary["historical_gpu_peak_memory_scope"] = tile_report.get(
            "gpu_peak_memory_scope", "tile"
        )
    return summary


def _reused_shared_grid_tile_reports(
    saved_summaries: list[dict[str, Any]] | None,
    tile_keys: list[tuple[int, ...]],
    core_counts: dict[tuple[int, ...], int],
    candidate_indices: dict[tuple[int, ...], np.ndarray],
) -> list[dict[str, Any]]:
    if saved_summaries is not None:
        reports = []
        for entry in saved_summaries:
            report: dict[str, Any] = {
                "tile": entry["tile"],
                "checkpoint_reused": True,
                "status": entry.get("status", "integrated-into-shared-grid"),
                "core_gaussians": int(entry.get("core_gaussians", 0)),
                "rendered_gaussians": int(entry.get("rendered_gaussians", 0)),
                "valid_depth_pixels": int(entry.get("valid_depth_pixels", 0)),
                "faces": int(entry.get("faces", 0)),
                "elapsed_seconds": 0.0,
                "gpu_peak_memory_bytes": None,
                "gpu_peak_memory_scope": "tile",
                "historical_gpu_peak_memory_bytes": entry.get("historical_gpu_peak_memory_bytes"),
                "historical_gpu_peak_memory_scope": entry.get("historical_gpu_peak_memory_scope"),
            }
            for field in (
                "faces_before_tile_simplification",
                "faces_after_tile_simplification",
                "tile_simplification_seconds",
            ):
                if field in entry:
                    report[field] = entry[field]
            reports.append(report)
        return reports
    return [
        {
            "tile": list(key),
            "checkpoint_reused": True,
            "status": "integrated-into-shared-grid",
            "core_gaussians": int(core_counts.get(key, 0)),
            "rendered_gaussians": int(len(candidate_indices.get(key, ()))),
            "valid_depth_pixels": 0,
            "faces": 0,
            "elapsed_seconds": 0.0,
            "gpu_peak_memory_bytes": None,
            "gpu_peak_memory_scope": "tile",
            "historical_gpu_peak_memory_bytes": None,
            "historical_gpu_peak_memory_scope": None,
        }
        for key in tile_keys
    ]


def _build_generation_metadata(
    *,
    source_sha256: str,
    tile_size: float,
    overlap: float,
    voxel_size: float,
    views: int,
    resolution: tuple[int, ...],
    fov_degrees: float,
    alpha_threshold: float,
    camera_margin: float,
    clip_radius_factor: float,
    truncation_voxels: float,
    anchor_center: Any,
    anchor_size: Any,
    weld_match_tolerance_voxels: float,
    seam_plane_tolerance_voxels: float,
    normalization_scale: float,
    normalization_center: np.ndarray,
    normalized_tile_size: float,
    normalized_overlap: float,
    normalized_voxel_size: float,
    depth_method: str,
    camera_layout: str,
    nbv_settings: dict[str, Any],
    meters_per_unit: float,
    tsdf_backend: str,
    tsdf_settings: dict[str, Any],
    use_3d_tiling: bool,
    vertical_tile_size: float | None,
    vertical_overlap: float,
    vertical_grid_origin: float,
    normalized_vertical_origin: float | None,
    floater_removal: dict[str, Any],
    tile_simplification_enabled: bool,
    tile_simplification_ratio: float,
    tile_simplification_preserve_border: bool,
    up_axis: str,
    selected_tiles: list[tuple[int, ...]] | None,
    median_backend: str = "torch",
    stereo_settings: dict[str, Any] | None = None,
    ascii_double_coordinates: bool = False,
) -> dict[str, Any]:
    generation: dict[str, Any] = {
        "algorithm": 3,
        "tile_assignment": 3,
        "input_sha256": source_sha256,
        "tile_size": tile_size,
        "overlap": overlap,
        "voxel_size": voxel_size,
        "views": views,
        "resolution": list(resolution),
        "fov_degrees": fov_degrees,
        "alpha_threshold": alpha_threshold,
        "camera_margin": camera_margin,
        "clip_radius_factor": clip_radius_factor,
        "truncation_voxels": truncation_voxels,
        "grid_anchor_center": list(anchor_center) if anchor_center is not None else None,
        "grid_anchor_size": list(anchor_size) if anchor_size is not None else None,
        "weld_match_tolerance_voxels": weld_match_tolerance_voxels,
        "seam_plane_tolerance_voxels": seam_plane_tolerance_voxels,
        "normalization_scale": normalization_scale,
        "normalization_center": normalization_center.tolist(),
        "normalized_tile_size": normalized_tile_size,
        "normalized_overlap": normalized_overlap,
        "normalized_voxel_size": normalized_voxel_size,
        "virtual_depth_framing_algorithm": 3,
    }
    if depth_method != "expected":
        generation["virtual_depth_method"] = depth_method
        generation["virtual_depth_algorithm"] = 2
        if depth_method in {"stereo", "hybrid"}:
            generation["virtual_depth_stereo_algorithm"] = 3
            generation["virtual_depth_stereo_settings"] = stereo_settings or {}
        if depth_method in {"median", "hybrid"} and median_backend == "warp":
            generation["virtual_depth_median_backend"] = median_backend
            generation["virtual_depth_warp_algorithm"] = 1
    if camera_layout != "orbit":
        generation["virtual_depth_camera_layout"] = camera_layout
        generation["virtual_depth_nbv_algorithm"] = 4
        generation["virtual_depth_nbv_settings"] = nbv_settings
        if meters_per_unit != 1.0:
            generation["meters_per_unit"] = meters_per_unit
    if tsdf_backend == "open3d_tensor":
        generation["tsdf_backend"] = tsdf_backend
        generation["tsdf_settings"] = tsdf_settings
        generation["open3d_version"] = importlib.metadata.version("open3d")
    elif tsdf_backend == "shared_grid":
        generation["algorithm"] = 7
        generation["tsdf_backend"] = tsdf_backend
        generation["tsdf_settings"] = tsdf_settings
        generation["open3d_version"] = importlib.metadata.version("open3d")
    elif tsdf_backend == "fvdb_sparse":
        from .fvdb_tsdf import fvdb_core_version

        generation["tsdf_backend"] = tsdf_backend
        generation["tsdf_settings"] = tsdf_settings
        generation["fvdb_core_version"] = fvdb_core_version()
    if use_3d_tiling:
        assert vertical_tile_size is not None
        assert normalized_vertical_origin is not None
        generation.update(
            {
                "algorithm": 4,
                "tiling_mode": "3d",
                "vertical_tile_size": vertical_tile_size,
                "vertical_overlap": vertical_overlap,
                "vertical_grid_origin": vertical_grid_origin,
                "normalized_vertical_tile_size": vertical_tile_size * normalization_scale,
                "normalized_vertical_overlap": vertical_overlap * normalization_scale,
                "normalized_vertical_grid_origin": normalized_vertical_origin,
            }
        )
    if floater_removal["enabled"]:
        generation["algorithm"] = 6 if use_3d_tiling else 5
        generation["floater_removal"] = {
            "algorithm": 6,
            **floater_removal,
        }
    if tile_simplification_enabled:
        generation["tile_simplification"] = {
            "algorithm": 3,
            "target_face_ratio": tile_simplification_ratio,
            "preserve_border": tile_simplification_preserve_border,
        }
    if up_axis == "Z":
        generation["up_axis"] = "Z"
    elif up_axis == "Y":
        generation["up_y_to_z_transform_algorithm"] = 2
    else:
        generation["up_axis"] = up_axis
        generation["signed_up_axis_transform_algorithm"] = 1
    if selected_tiles is not None:
        generation["selected_tiles"] = sorted(selected_tiles)
    generation["tsdf_projection_algorithm"] = 2
    if tsdf_backend in {"open3d_scalable", "fvdb_sparse"}:
        generation["tsdf_core_depth_masking"] = 1
    if tsdf_backend != "shared_grid":
        # Version 3 also changed tile simplification in the experimental branch.
        generation["seam_algorithm"] = 7
    if ascii_double_coordinates:
        generation["ply_ascii_double_coordinates"] = 1
    return generation


def _reconstruct_single_tile(
    *,
    key: tuple[int, ...],
    tile_label: str,
    tile_bounds: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    normalized_minimum: np.ndarray,
    normalized_maximum: np.ndarray,
    run_root: Path,
    run_hash: str,
    tsdf_backend: str,
    use_3d_tiling: bool,
    core_counts: dict[tuple[int, ...], int],
    candidate_indices: dict[tuple[int, ...], np.ndarray],
    data: Any,
    normalization_center: np.ndarray,
    normalization_scale: float,
    normalized_voxel_size: float,
    truncation_voxels: float,
    views: int,
    resolution: tuple[int, ...],
    fov_degrees: float,
    alpha_threshold: float,
    camera_margin: float,
    clip_radius_factor: float,
    device: torch.device,
    up_axis: str,
    profiler: RunProfiler | None,
    tsdf_settings: dict[str, Any],
    depth_method: str,
    camera_layout: str,
    nbv_settings: dict[str, Any],
    meters_per_unit: float,
    artifact_dir: Path | None,
    shared_volume: Any,
    capture: Callable[[str, tuple[int, ...] | None, np.ndarray, np.ndarray], None] | None,
    capture_tile: Callable[[str, tuple[int, ...], np.ndarray, np.ndarray], None],
    tile_simplification_enabled: bool,
    tile_simplification_ratio: float,
    tile_simplification_preserve_border: bool,
    run_gpu_peak_memory_bytes: int,
    median_backend: str = "torch",
    stereo_settings: dict[str, Any] | None = None,
    stereo_estimator: Any = None,
) -> tuple[dict[str, Any], Path, int, str, str]:
    if profiler is not None:
        profiler.set_tile(key, "tile_checkpoint_lookup")
    lower, upper, clip_lower, clip_upper = tile_bounds
    render_lower = np.maximum(lower, normalized_minimum[: len(lower)])
    render_upper = np.minimum(upper, normalized_maximum[: len(upper)])
    tile_name = f"tile-{'-'.join(map(str, key))}.npz"
    tile_path = run_root / tile_name
    cache_key = _tile_cache_key(run_hash, key)
    cached = (
        _load_tile(tile_path, cache_key)
        if tsdf_backend != "shared_grid" and tile_path.exists()
        else None
    )
    if cached is not None:
        vertices, faces, tile_report = cached
        if profiler is not None:
            profiler.buffers(checkpoint_vertices=vertices.nbytes, checkpoint_faces=faces.nbytes)
        status = "checkpoint reused"
        face_count = f"{len(faces):,}"
        tile_gpu_peak_memory_bytes = None
        historical_gpu_peak_memory_bytes = tile_report.get("gpu_peak_memory_bytes")
        historical_gpu_peak_memory_scope = tile_report.get(
            "gpu_peak_memory_scope", "run-cumulative"
        )
    else:
        if profiler is not None:
            profiler.set_stage("tile_preprocessing")
        else:
            torch.cuda.reset_peak_memory_stats(device)
        if use_3d_tiling:
            core_count = core_counts.get(key, 0)
            indices = candidate_indices.get(key, np.empty(0, dtype=np.int64))
            rendered_count = int(len(indices))
            should_render = rendered_count > 0
            valid_pixels = 0
            status = "empty-candidates"
        else:
            core_count = core_counts.get(key, 0)
            indices = candidate_indices[key]
            rendered_count = int(len(indices))
            should_render = rendered_count > 0
            valid_pixels = 0
            status = "empty-core"
        if not should_render:
            vertices = np.empty((0, 3), dtype=np.float64)
            faces = np.empty((0, 3), dtype=np.int64)
        else:
            vertices, faces, valid_pixels = _render_tile_mesh(
                data,
                indices,
                normalization_center,
                normalization_scale,
                normalized_voxel_size,
                truncation_voxels,
                views,
                resolution,
                fov_degrees,
                alpha_threshold,
                camera_margin,
                clip_radius_factor,
                str(device),
                up_axis,
                profiler,
                tsdf_settings,
                depth_method=depth_method,
                median_backend=median_backend,
                stereo_settings=stereo_settings,
                stereo_estimator=stereo_estimator,
                camera_layout=camera_layout,
                nbv_settings=nbv_settings,
                meters_per_unit=meters_per_unit,
                artifact_dir=artifact_dir,
                tile_key=key,
                tile_lower=render_lower,
                tile_upper=render_upper,
                progress_label=tile_label,
                **(
                    {
                        "shared_volume": shared_volume,
                        "shared_core_lower": lower,
                        "shared_core_upper": upper,
                        "shared_dimensions": len(key),
                        "shared_upper_inclusive": np.isposinf(clip_upper[: len(key)]),
                    }
                    if tsdf_backend == "shared_grid"
                    else (
                        {"clip_lower": clip_lower, "clip_upper": clip_upper}
                        if tsdf_backend in {"open3d_scalable", "fvdb_sparse"}
                        else {}
                    )
                ),
            )
            faces_before_clip = int(len(faces))
            if tsdf_backend != "shared_grid":
                if profiler is not None:
                    profiler.set_stage("tile_clipping")
                if capture is not None:
                    capture_tile("extracted", key, vertices, faces)
                clip_started = time.perf_counter()
                vertices, faces = clip_tile(vertices, faces, clip_lower, clip_upper)
                if profiler is not None:
                    profiler.record("tile_clipping", time.perf_counter() - clip_started)
            rendered_count = int(len(indices))
            if tsdf_backend == "shared_grid":
                status = "integrated-into-shared-grid" if valid_pixels else "empty-depth"
            elif len(faces):
                status = "completed"
            elif not valid_pixels:
                status = "empty-depth"
            elif not faces_before_clip:
                status = "empty-after-extraction"
            else:
                status = "empty-after-clip"
            del indices
            torch.cuda.empty_cache()
        if capture is not None:
            capture_tile("clipped", key, vertices, faces)
        faces_before_tile_simplification = int(len(faces))
        tile_simplification_seconds = 0.0
        if tile_simplification_enabled:
            if profiler is not None:
                profiler.set_stage("tile_simplification")
            simplify_started_at = time.perf_counter()
            vertices, faces = simplify_tile_mesh(
                vertices,
                faces,
                tile_simplification_ratio,
                preserve_border=tile_simplification_preserve_border,
            )
            tile_simplification_seconds = time.perf_counter() - simplify_started_at
            if profiler is not None:
                profiler.record("tile_simplification", tile_simplification_seconds)
            if capture is not None:
                capture_tile("tile_simplified", key, vertices, faces)
            if faces_before_tile_simplification and not len(faces):
                status = "empty-after-tile-simplification"
        tile_gpu_peak_memory_bytes = (
            profiler.tile_peak_allocated()
            if profiler is not None
            else int(torch.cuda.max_memory_allocated(device))
        )
        run_gpu_peak_memory_bytes = max(run_gpu_peak_memory_bytes, tile_gpu_peak_memory_bytes)
        historical_gpu_peak_memory_bytes = None
        historical_gpu_peak_memory_scope = None
        tile_report = {
            "status": status,
            "core_gaussians": core_count,
            "rendered_gaussians": rendered_count,
            "valid_depth_pixels": int(valid_pixels),
            "faces": int(len(faces)),
            "elapsed_seconds": 0.0,
            "gpu_peak_memory_bytes": tile_gpu_peak_memory_bytes,
            "gpu_peak_memory_scope": "tile",
        }
        if tile_simplification_enabled:
            tile_report.update(
                {
                    "faces_before_tile_simplification": faces_before_tile_simplification,
                    "faces_after_tile_simplification": int(len(faces)),
                    "tile_simplification_seconds": tile_simplification_seconds,
                }
            )
        if tsdf_backend != "shared_grid":
            if profiler is not None:
                profiler.set_stage("tile_checkpoint_write")
                profiler.buffers(vertices=vertices.nbytes, faces=faces.nbytes)
            _save_tile(tile_path, cache_key, vertices, faces, tile_report)
        face_count = f"{len(faces):,}"
        if tile_simplification_enabled and len(faces) != faces_before_tile_simplification:
            face_count = f"{faces_before_tile_simplification:,}->{face_count}"
    tile_entry = {
        "tile": list(key),
        "checkpoint_reused": cached is not None,
        **tile_report,
        "gpu_peak_memory_bytes": tile_gpu_peak_memory_bytes,
        "historical_gpu_peak_memory_bytes": historical_gpu_peak_memory_bytes,
        "historical_gpu_peak_memory_scope": historical_gpu_peak_memory_scope,
    }
    del cached, vertices, faces, tile_report
    return tile_entry, tile_path, run_gpu_peak_memory_bytes, status, face_count


def _extract_shared_grid_mesh(
    shared_volume_owner: list[Any],
    tiles: dict[tuple[int, ...], Any],
    normalization_scale: float,
    normalized_voxel_size: float,
    seam_plane_tolerance_voxels: float,
    profiler: RunProfiler | None,
    *,
    grid_bounds: tuple[np.ndarray, np.ndarray] | None = None,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any], float]:
    if profiler is not None:
        profiler.set_stage("mesh_extraction")
    extraction_started = time.perf_counter()
    log_message("[tsdf] extracting shared grid")
    shared_volume = shared_volume_owner.pop()
    shared_mesh = None
    try:
        shared_mesh = shared_volume.extract_triangle_mesh()
        vertices = np.array(shared_mesh.vertices, dtype=np.float64, copy=True)
        faces = np.array(shared_mesh.triangles, dtype=np.int64, copy=True)
    except RuntimeError as exc:
        if "Tensor has shape {0}" not in str(exc):
            raise
        vertices = np.empty((0, 3), dtype=np.float64)
        faces = np.empty((0, 3), dtype=np.int64)
    finally:
        del shared_mesh, shared_volume
        _trim_free_heap_pages()
    extraction_seconds = time.perf_counter() - extraction_started
    if profiler is not None:
        profiler.record("mesh_extraction", extraction_seconds)
        profiler.buffers(vertices=vertices.nbytes, faces=faces.nbytes)
        profiler.set_stage("topology_aggregation")
    shared_grid_topology = edge_topology_counts(faces, len(vertices))
    shared_seam_edges, shared_seam_length = _shared_grid_seam_metrics(
        vertices,
        faces,
        tiles,
        len(next(iter(tiles))) if tiles else 2,
        normalized_voxel_size * seam_plane_tolerance_voxels,
        grid_bounds=grid_bounds,
    )
    seam_metrics: dict[str, Any] = {
        "welded_pairs": 0,
        "seam_boundary_edges": shared_seam_edges,
        "seam_boundary_length": shared_seam_length / normalization_scale,
        "shared_grid": True,
        "mesh_topology": {"stitched": shared_grid_topology},
    }
    return vertices, faces, seam_metrics, extraction_seconds


def _stitch_tile_checkpoints(
    tile_paths: dict[tuple[int, ...], Path],
    tiles: dict[tuple[int, ...], Any],
    run_hash: str,
    normalization_scale: float,
    normalized_voxel_size: float,
    weld_match_tolerance_voxels: float,
    seam_plane_tolerance_voxels: float,
    stitch_topology_elapsed: dict[str, float],
    profiler: RunProfiler | None,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    log_message(f"[stitch] joining {len(tile_paths)} clipped tiles")
    if profiler is not None:
        profiler.set_stage("tile_stitching")

    def load_stitch_part(key):
        tile_path = tile_paths[key]
        if profiler is not None:
            profiler.set_tile(key, "tile_checkpoint_read")
        cached = _load_tile(tile_path, _tile_cache_key(run_hash, key))
        if cached is None:
            raise RuntimeError(f"invalid tile checkpoint: {tile_path}")
        _, _, clip_lower, clip_upper = tiles[key]
        if profiler is not None:
            profiler.buffers(
                checkpoint_vertices=cached[0].nbytes, checkpoint_faces=cached[1].nbytes
            )
            profiler.set_tile(None, "tile_stitching")
        return cached[0], cached[1], clip_lower, clip_upper

    vertices, faces, seam_metrics = join_tiles_from_loader(
        tile_paths,
        load_stitch_part,
        normalized_voxel_size,
        match_tolerance_voxels=weld_match_tolerance_voxels,
        plane_tolerance_voxels=seam_plane_tolerance_voxels,
        stage_elapsed_seconds=(stitch_topology_elapsed if profiler is not None else None),
        profiler=profiler,
        progress=Progress("[stitch]"),
    )
    seam_metrics["seam_boundary_length"] /= normalization_scale
    return vertices, faces, seam_metrics


def _assemble_stitched_mesh(
    *,
    run_root: Path,
    run_hash: str,
    tsdf_backend: str,
    shared_volume_owner: list[Any],
    tile_paths: dict[tuple[int, ...], Path],
    tiles: dict[tuple[int, ...], Any],
    normalization_center: np.ndarray,
    normalization_scale: float,
    coordinate_transform: np.ndarray,
    normalized_voxel_size: float,
    weld_match_tolerance_voxels: float,
    seam_plane_tolerance_voxels: float,
    profiler: RunProfiler | None,
    grid_bounds: tuple[np.ndarray, np.ndarray] | None = None,
    preloaded_stitched: tuple[np.ndarray, np.ndarray, dict[str, Any]] | None = None,
    skip_stitched_lookup: bool = False,
    shared_grid_tile_summaries: list[dict[str, Any]] | None = None,
) -> _AssembledStitchedMesh:
    if profiler is not None:
        profiler.set_stage("stitched_checkpoint_lookup")
    stitch_started = time.perf_counter()
    stitched_path = run_root / "stitched.npz"
    stitched_key = _stitched_cache_key(run_hash, tsdf_backend)
    if preloaded_stitched is not None:
        stitched = preloaded_stitched
    elif skip_stitched_lookup:
        stitched = None
    else:
        stitched = _load_tile(stitched_path, stitched_key) if stitched_path.exists() else None
    checkpoint_reused = stitched is not None
    report_timings: dict[str, float] = {}
    stitch_topology_elapsed: dict[str, float] = {}
    if stitched is not None:
        vertices, faces, seam_metrics = stitched
        seam_metrics.pop("shared_grid_tiles", None)
        del stitched
        shared_volume_owner.clear()
        log_message("[stitch] reusing stitched mesh checkpoint")
    elif tsdf_backend == "shared_grid":
        vertices, faces, seam_metrics, extraction_seconds = _extract_shared_grid_mesh(
            shared_volume_owner,
            tiles,
            normalization_scale,
            normalized_voxel_size,
            seam_plane_tolerance_voxels,
            profiler,
            grid_bounds=grid_bounds,
        )
        report_timings["mesh_extraction_seconds"] = extraction_seconds
        if profiler is not None:
            profiler.set_stage("stitched_checkpoint_write")
        stored_metadata = (
            {**seam_metrics, "shared_grid_tiles": shared_grid_tile_summaries}
            if shared_grid_tile_summaries is not None
            else seam_metrics
        )
        _save_tile(stitched_path, stitched_key, vertices, faces, stored_metadata)
    else:
        vertices, faces, seam_metrics = _stitch_tile_checkpoints(
            tile_paths,
            tiles,
            run_hash,
            normalization_scale,
            normalized_voxel_size,
            weld_match_tolerance_voxels,
            seam_plane_tolerance_voxels,
            stitch_topology_elapsed,
            profiler,
        )
        if profiler is not None:
            profiler.set_stage("stitched_checkpoint_write")
        _save_tile(stitched_path, stitched_key, vertices, faces, seam_metrics)
    mesh_topology: dict[str, dict[str, int]] | None = seam_metrics.get("mesh_topology")
    if mesh_topology is None or "stitched" not in mesh_topology:
        if profiler is not None:
            profiler.set_stage("topology_aggregation")
        mesh_topology = {"stitched": edge_topology_counts(faces, len(vertices))}
        seam_metrics["mesh_topology"] = mesh_topology
    if tsdf_backend == "shared_grid":
        report_timings["mesh_extraction_and_topology_seconds"] = (
            time.perf_counter() - stitch_started
        )
    else:
        report_timings["stitching_seconds"] = time.perf_counter() - stitch_started
    if profiler is not None:
        topology_seconds = stitch_topology_elapsed.get("topology_aggregation", 0.0)
        if tsdf_backend != "shared_grid":
            profiler.record(
                "tile_stitching", max(0.0, report_timings["stitching_seconds"] - topology_seconds)
            )
        if topology_seconds:
            profiler.record("topology_aggregation", topology_seconds)
    if profiler is not None:
        profiler.set_stage("scene_transform")
        profiler.buffers(vertices=vertices.nbytes, faces=faces.nbytes)
    # Match the reference import transform in place, then restore the source PLY frame.
    source_origin = normalization_center @ coordinate_transform
    vertices = np.array(vertices, dtype=np.float64, copy=False)
    vertices /= normalization_scale
    for start in range(0, len(vertices), _FACE_BATCH_SIZE):
        stop = min(start + _FACE_BATCH_SIZE, len(vertices))
        vertices[start:stop] = vertices[start:stop] @ coordinate_transform
    mesh = mesh_from_arrays(vertices, faces)
    del vertices, faces
    _trim_free_heap_pages()
    return _AssembledStitchedMesh(
        mesh=mesh,
        source_origin=source_origin,
        stitched_key=stitched_key,
        checkpoint_reused=checkpoint_reused,
        seam_metrics=seam_metrics,
        mesh_topology=mesh_topology,
        report_timings=report_timings,
    )


def _build_postprocess_inputs(
    *,
    config: dict,
    reconstruction: dict,
    data: Any,
    active_indices: np.ndarray | None,
    source: Path,
    normalization_center: np.ndarray,
    normalization_scale: float,
    coordinate_transform: np.ndarray,
    ply_coordinate_transform: np.ndarray | None = None,
    up_axis: str,
    ply_up_axis: str | None = None,
    meters_per_unit: float,
    voxel_size: float,
    run_root: Path,
    source_origin: np.ndarray,
    device: torch.device,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    hole_evidence = None
    semantic_context = None
    post = config["pipelines"]["mesh_postprocess"]
    pf = post["plane_flattening"]
    effective_ply_up_axis = up_axis if ply_up_axis is None else ply_up_axis
    effective_ply_transform = (
        coordinate_transform if ply_coordinate_transform is None else ply_coordinate_transform
    )
    ply_to_working = coordinate_transform.T @ effective_ply_transform
    rotate_evidence = not np.array_equal(ply_to_working, np.eye(3, dtype=np.float64))
    if pf.get("semantic", {}).get("enabled", False):
        vdepth = reconstruction["virtual_depth"]
        semantic_context = {
            "ply_path": source,
            "source_sha256": data.source_sha256,
            "active_indices": None if active_indices is None else active_indices.copy(),
            "normalization_center": normalization_center,
            "normalization_scale": normalization_scale,
            "coordinate_transform": coordinate_transform,
            "ply_coordinate_transform": effective_ply_transform,
            "up_axis": up_axis,
            "ply_up_axis": effective_ply_up_axis,
            "meters_per_unit": meters_per_unit,
            "voxel_size": voxel_size,
            "resolution": list(vdepth["resolution"]),
            "vertical_fov_degrees": float(vdepth["vertical_fov_degrees"]),
            "min_alpha": float(vdepth["min_alpha"]),
            "work_dir": run_root,
            "source_origin": source_origin,
            "device": device,
        }
    if (
        post["hole_filling"]["enabled"]
        or post.get("local_shrinkwrap", {}).get("enabled", False)
        or any(pf.get(k, False) for k in ("floor", "walls", "ceiling"))
    ):
        data_owner: list[Any] = [data, active_indices]
        origin_f32 = np.asarray(source_origin, dtype=np.float32)
        tolerance = HOLE_EVIDENCE_TOLERANCE_VOXELS * voxel_size

        def _build_evidence() -> dict[str, Any] | None:
            if not data_owner:
                return None
            owned_data, owned_indices = data_owner
            data_owner.clear()
            try:
                # Fill the centered evidence in batches without retaining a second
                # full copy of the Gaussian positions through postprocessing.
                count = owned_data.count if owned_indices is None else len(owned_indices)
                hole_positions = np.empty((count, 3), dtype=np.float32)
                for start in range(0, count, 250_000):
                    batch = slice(start, start + 250_000)
                    rows = batch if owned_indices is None else owned_indices[batch]
                    positions = owned_data.positions_at(rows)
                    if rotate_evidence:
                        positions = positions.astype(np.float64, copy=False) @ ply_to_working.T
                    hole_positions[batch] = positions
                hole_positions -= origin_f32
                return {
                    "positions": hole_positions,
                    "tolerance": tolerance,
                }
            finally:
                del owned_data, owned_indices

        hole_evidence = {"_source_owner": [_build_evidence]}
    return semantic_context, hole_evidence


def reconstruct_stitched(
    input_path: str | Path,
    output_path: str | Path,
    config: dict,
    *,
    device_name: str = "cuda:0",
    work_dir: str | Path | None = None,
    report_path: str | Path | None = None,
    overwrite: bool = False,
    profile: bool = False,
) -> dict:
    """Recreate the historical clipped-and-welded direct-depth mesh from PLY."""
    output = Path(output_path).resolve()
    context = RunProfiler(output) if profile else nullcontext()
    with context as profiler:
        report = _reconstruct_stitched(
            input_path, output, config, device_name, work_dir, report_path, overwrite, profiler
        )

    if report_path is not None:
        report_target = Path(report_path)
        log_message(f"[report] writing {report_target}")
        write_json_atomic(report_target, report)
    log_message(
        f"[done] {output} vertices={report['output_vertices']:,} "
        f"faces={report['output_faces']:,} time={report['elapsed_seconds']:.1f}s"
    )
    return report


@dataclass(slots=True)
class _StitchedRunConfig:
    source: Path
    up_axis: str
    working_up_axis: str
    output_up_axis: str
    meters_per_unit: float
    device: torch.device
    reconstruction: dict
    tiling: dict
    depth: dict
    tsdf: dict
    tile_simplification_enabled: bool
    tile_simplification_ratio: float
    tile_simplification_preserve_border: bool
    use_3d_tiling: bool
    camera_layout: str
    nbv_settings: dict[str, Any]
    depth_method: str
    median_backend: str | None
    stereo_settings: dict[str, Any] | None
    anchor_center: Any
    anchor_size: Any
    tile_size: float
    overlap: float
    voxel_size: float
    views: int
    resolution: tuple[int, ...]
    fov_degrees: float
    alpha_threshold: float
    camera_margin: float
    clip_radius_factor: float
    truncation_voxels: float
    tsdf_backend: str
    tsdf_settings: dict[str, Any]
    weld_match_tolerance_voxels: float
    seam_plane_tolerance_voxels: float
    report: dict


def _prepare_stitched_run(
    input_path: str | Path,
    output: Path,
    config: dict,
    device_name: str,
    work_dir: str | Path | None,
    report_path: str | Path | None,
    overwrite: bool,
    profiler: RunProfiler | None,
) -> _StitchedRunConfig:
    """Validate paths/device, resolve reconstruction settings, and initialize the report."""
    source = Path(input_path).resolve()
    if paths_alias(source, output):
        raise ValueError("input and output paths must differ")
    validate_report_path(report_path, (source, output))
    if output.suffix.lower() not in MESH_EXTENSIONS:
        raise ValueError(f"unsupported output format: {output.suffix}")
    up_axis = config["scene"]["up_axis"]
    working_up_axis = positive_up_axis(up_axis)
    out_up_axis = configured_output_up_axis(config)
    meters_per_unit = float(config["scene"]["meters_per_unit"])
    if output.exists() and not overwrite:
        raise FileExistsError(f"output exists (pass --overwrite): {output}")
    if not source.is_file():
        raise FileNotFoundError(source)
    if not torch.cuda.is_available():
        raise RuntimeError("stitched direct-depth reconstruction requires CUDA")
    device = torch.device(device_name)
    if device.type != "cuda" or (
        device.index is not None and device.index >= torch.cuda.device_count()
    ):
        raise ValueError(f"CUDA device is unavailable: {device_name}")
    torch.cuda.set_device(device)
    log_message(f"[reconstruct] device={device}")
    if profiler is not None:
        profiler.set_device(device)

    reconstruction = config["pipelines"]["reconstruction"]
    tiling = reconstruction["tiling"]
    tile_simplification = reconstruction.get("tile_simplification", {})
    tile_simplification_enabled = tile_simplification.get("enabled", False)
    tile_simplification_ratio = float(tile_simplification.get("target_face_ratio", 1.0))
    tile_simplification_preserve_border = tile_simplification.get("preserve_border", True)
    use_3d_tiling = tiling.get("mode", "2d") == "3d"
    depth = reconstruction["virtual_depth"]
    camera_layout = depth.get("camera_layout", "nbv")
    nbv_settings = {**DEFAULT_NBV_SETTINGS, **(depth.get("nbv") or {})}
    depth_method = depth.get("method", "median" if camera_layout == "nbv" else "expected")
    requested_median_backend = depth.get("median_backend", "warp")
    median_backend = (
        _resolve_median_backend(requested_median_backend, device)
        if depth_method in {"median", "hybrid"}
        else None
    )
    stereo_settings: dict[str, Any] | None = None
    if depth_method in {"stereo", "hybrid"}:
        from .stereo_depth import DEFAULT_STEREO_SETTINGS

        stereo_settings = {**DEFAULT_STEREO_SETTINGS, **(depth.get("stereo") or {})}
    tsdf = reconstruction["tsdf"]
    anchor_center = tiling.get("grid_anchor_center")
    anchor_size = tiling.get("grid_anchor_size")
    if report_path is not None and Path(report_path).resolve() in {source, output}:
        raise ValueError("report path must differ from input and output paths")
    if work_dir is not None and output.is_relative_to(Path(work_dir).resolve()):
        raise ValueError("output file cannot be inside the tile checkpoint directory")

    tile_size = float(tiling["tile_size"])
    overlap = float(tiling["overlap"])
    voxel_size = float(tsdf["voxel_size"])
    views = int(depth["views"])
    resolution = tuple(map(int, depth["resolution"]))
    fov_degrees = float(depth["vertical_fov_degrees"])
    alpha_threshold = float(depth["min_alpha"])
    camera_margin = float(depth["camera_margin"])
    clip_radius_factor = float(depth["clip_radius_factor"])
    truncation_voxels = float(tsdf["truncation_voxels"])
    tsdf_backend = tsdf.get("backend", "open3d_scalable")
    tsdf_settings: dict[str, Any] = {"backend": tsdf_backend}
    if tsdf_backend == "open3d_tensor":
        open3d_tensor = tsdf.get("open3d_tensor", {})
        tsdf_settings["open3d_tensor"] = {
            "block_count": int(open3d_tensor.get("block_count", 16384)),
            "weight_threshold": float(open3d_tensor.get("weight_threshold", 0.0)),
            "vram_budget_mib": int(open3d_tensor.get("vram_budget_mib", 4096)),
        }
    elif tsdf_backend == "fvdb_sparse":
        from .fvdb_tsdf import DEFAULT_FVDB_VRAM_BUDGET_MIB, DEFAULT_FVDB_WEIGHT_THRESHOLD

        fvdb_sparse = tsdf.get("fvdb_sparse", {})
        tsdf_settings["fvdb_sparse"] = {
            "weight_threshold": float(
                fvdb_sparse.get("weight_threshold", DEFAULT_FVDB_WEIGHT_THRESHOLD)
            ),
            "vram_budget_mib": int(
                fvdb_sparse.get("vram_budget_mib", DEFAULT_FVDB_VRAM_BUDGET_MIB)
            ),
        }
    weld_match_tolerance_voxels = float(tiling["weld_match_tolerance_voxels"])
    seam_plane_tolerance_voxels = float(tiling["seam_plane_tolerance_voxels"])

    report: dict = {
        "input": str(source),
        "output": str(output),
        "method": (
            "core-owned virtual depth integrated into one CPU TSDF volume and extracted once"
            if tsdf_backend == "shared_grid"
            else "direct virtual depth per overlapping tile, clipped and seam-welded"
        ),
        "status": "running",
        "virtual_depth_method": depth_method,
        "virtual_depth_camera_layout": camera_layout,
        "tsdf_backend": tsdf_backend,
        "tsdf_settings": tsdf_settings,
        "scene_settings": config["scene"],
        "output_settings": {"up_axis": out_up_axis},
        "tile_simplification_settings": {
            "enabled": tile_simplification_enabled,
            "target_face_ratio": tile_simplification_ratio,
            "preserve_border": tile_simplification_preserve_border,
        },
        "mesh_postprocess_settings": config["pipelines"]["mesh_postprocess"],
    }
    if median_backend is not None:
        report["virtual_depth_median_backend"] = median_backend
        report["virtual_depth_requested_median_backend"] = requested_median_backend
    if stereo_settings is not None:
        report["virtual_depth_stereo_settings"] = stereo_settings

    return _StitchedRunConfig(
        source=source,
        up_axis=up_axis,
        working_up_axis=working_up_axis,
        output_up_axis=out_up_axis,
        meters_per_unit=meters_per_unit,
        device=device,
        reconstruction=reconstruction,
        tiling=tiling,
        depth=depth,
        tsdf=tsdf,
        tile_simplification_enabled=tile_simplification_enabled,
        tile_simplification_ratio=tile_simplification_ratio,
        tile_simplification_preserve_border=tile_simplification_preserve_border,
        use_3d_tiling=use_3d_tiling,
        camera_layout=camera_layout,
        nbv_settings=nbv_settings,
        depth_method=depth_method,
        median_backend=median_backend,
        stereo_settings=stereo_settings,
        anchor_center=anchor_center,
        anchor_size=anchor_size,
        tile_size=tile_size,
        overlap=overlap,
        voxel_size=voxel_size,
        views=views,
        resolution=resolution,
        fov_degrees=fov_degrees,
        alpha_threshold=alpha_threshold,
        camera_margin=camera_margin,
        clip_radius_factor=clip_radius_factor,
        truncation_voxels=truncation_voxels,
        tsdf_backend=tsdf_backend,
        tsdf_settings=tsdf_settings,
        weld_match_tolerance_voxels=weld_match_tolerance_voxels,
        seam_plane_tolerance_voxels=seam_plane_tolerance_voxels,
        report=report,
    )


def _load_and_filter_input(
    cfg: _StitchedRunConfig,
    profiler: RunProfiler | None,
) -> tuple[Any, np.ndarray | None, np.ndarray, np.ndarray]:
    """Load Gaussian PLY, filter floaters, and populate input fields in cfg.report."""
    if profiler is not None:
        profiler.set_stage("input_loading")
    input_read_started = time.perf_counter()
    log_message(f"[input] loading {cfg.source} ({cfg.source.stat().st_size / 1024**2:,.1f} MiB)")
    data = read_gaussian_ply(cfg.source)
    input_read_seconds = time.perf_counter() - input_read_started
    log_message(f"[input] loaded {data.count:,} Gaussians in {input_read_seconds:.1f}s")
    if profiler is not None:
        profiler.record("input_loading", input_read_seconds)
        profiler.buffers(
            ply_columns_logical_bytes=sum(column.nbytes for column in data.columns.values())
        )
        profiler.set_stage("floater_filtering")
    cfg.report["input_sha256"] = data.source_sha256
    floater_started = time.perf_counter()
    filter_status = "started" if cfg.reconstruction["floater_removal"]["enabled"] else "disabled"
    log_message(f"[floater filtering] {filter_status}")
    (
        active_indices,
        scene_minimum,
        scene_maximum,
        removed_count,
        low_opacity_count,
        large_scale_count,
    ) = _filter_floater_gaussians(data, cfg.reconstruction, cfg.voxel_size)
    floater_filter_seconds = time.perf_counter() - floater_started
    if cfg.reconstruction["floater_removal"]["enabled"]:
        log_message(
            f"[floater filtering] removed={removed_count:,} elapsed={floater_filter_seconds:.1f}s"
        )
    if profiler is not None:
        profiler.record("floater_filtering", floater_filter_seconds)
        if active_indices is not None:
            profiler.buffers(active_gaussian_indices=active_indices.nbytes)
        profiler.set_stage("scene_normalization")
    cfg.report.update(
        {
            "input_gaussians": data.count,
            "low_opacity_gaussians": (
                low_opacity_count
                if cfg.reconstruction["floater_removal"]["enabled"]
                and cfg.reconstruction["floater_removal"].get("low_opacity_enabled", True)
                else None
            ),
            "large_scale_gaussians": (
                large_scale_count
                if cfg.reconstruction["floater_removal"]["enabled"]
                and cfg.reconstruction["floater_removal"].get("isolated_scale_enabled", True)
                else None
            ),
            "removed_gaussians": removed_count,
            "retained_gaussians": data.count - removed_count,
            "input_bounds": {
                "minimum": data.minimum.tolist(),
                "maximum": data.maximum.tolist(),
            },
            "retained_bounds": {
                "minimum": scene_minimum.tolist(),
                "maximum": scene_maximum.tolist(),
            },
        }
    )
    return data, active_indices, scene_minimum, scene_maximum


def _build_tile_grid_and_metadata(
    cfg: _StitchedRunConfig,
    source_sha256: str,
    scene_minimum: np.ndarray,
    scene_maximum: np.ndarray,
    output: Path,
    work_dir: str | Path | None,
    selected_tiles: list[tuple[int, ...]] | None,
    profiler: RunProfiler | None,
    ascii_double_coordinates: bool = False,
) -> tuple[
    np.ndarray,
    float,
    np.ndarray,
    np.ndarray,
    float,
    float,
    float,
    float | None,
    float | None,
    np.ndarray | None,
    np.ndarray | None,
    _TileGridSpec,
    dict,
    str,
    Path,
    Path | None,
]:
    """Normalize scene bounds, build 2D/3D tile grid spec, and compute generation metadata."""
    normalization_started = time.perf_counter()
    log_message(f"[normalization] normalizing scene and building tile grid (up={cfg.up_axis})")
    normalization_center, normalization_scale, normalized_minimum, normalized_maximum = (
        _normalize_scene_bounds(scene_minimum, scene_maximum, cfg.up_axis)
    )
    normalization_seconds = time.perf_counter() - normalization_started
    normalized_tile_size = cfg.tile_size * normalization_scale
    normalized_overlap = cfg.overlap * normalization_scale
    normalized_voxel_size = cfg.voxel_size * normalization_scale
    if cfg.anchor_center is not None:
        coordinate_transform = up_axis_to_z_matrix(cfg.up_axis)
        normalized_anchor_center = (
            coordinate_transform @ np.asarray(cfg.anchor_center, dtype=np.float64)
            - normalization_center
        ) * normalization_scale
        normalized_anchor_size = (
            np.abs(coordinate_transform) @ np.asarray(cfg.anchor_size, dtype=np.float64)
        ) * normalization_scale
    else:
        normalized_anchor_center = None
        normalized_anchor_size = None
    horizontal_origin: np.ndarray | None = None
    normalized_overlaps: np.ndarray | None = None
    if cfg.use_3d_tiling:
        vertical_tile_size = float(cfg.tiling["vertical_tile_size"])
        vertical_overlap = float(cfg.tiling.get("vertical_overlap", 0.0))
        vertical_grid_origin = float(cfg.tiling.get("vertical_grid_origin", 0.0))
        vertical_sign = -1.0 if cfg.up_axis.startswith("-") else 1.0
        normalized_vertical_origin: float | None = (
            vertical_sign * vertical_grid_origin - normalization_center[2]
        ) * normalization_scale
        if normalized_anchor_center is None or normalized_anchor_size is None:
            horizontal_origin = (
                np.floor(normalized_minimum[:2] / normalized_tile_size) * normalized_tile_size
            )
        else:
            horizontal_origin = (
                np.round(
                    (
                        normalized_anchor_center[:2]
                        - np.asarray((0.0, normalized_anchor_size[1] / 2.0))
                    )
                    / normalized_voxel_size
                )
                * normalized_voxel_size
            )
        grid_spec = _tile_grid_spec_3d(
            normalized_minimum,
            normalized_maximum,
            normalized_tile_size,
            vertical_tile_size * normalization_scale,
            horizontal_origin,
            normalized_vertical_origin,
        )
        normalized_overlaps = np.asarray(
            (normalized_overlap, normalized_overlap, vertical_overlap * normalization_scale),
            dtype=np.float64,
        )
    else:
        vertical_tile_size = None
        vertical_overlap = float(cfg.tiling.get("vertical_overlap", 0.0))
        vertical_grid_origin = float(cfg.tiling.get("vertical_grid_origin", 0.0))
        normalized_vertical_origin = None
        grid_spec = _tile_grid_spec(
            normalized_minimum,
            normalized_maximum,
            normalized_tile_size,
            normalized_voxel_size,
            normalized_anchor_center,
            normalized_anchor_size,
        )
    generation = _build_generation_metadata(
        source_sha256=source_sha256,
        tile_size=cfg.tile_size,
        overlap=cfg.overlap,
        voxel_size=cfg.voxel_size,
        views=cfg.views,
        resolution=cfg.resolution,
        fov_degrees=cfg.fov_degrees,
        alpha_threshold=cfg.alpha_threshold,
        camera_margin=cfg.camera_margin,
        clip_radius_factor=cfg.clip_radius_factor,
        truncation_voxels=cfg.truncation_voxels,
        anchor_center=cfg.anchor_center,
        anchor_size=cfg.anchor_size,
        weld_match_tolerance_voxels=cfg.weld_match_tolerance_voxels,
        seam_plane_tolerance_voxels=cfg.seam_plane_tolerance_voxels,
        normalization_scale=normalization_scale,
        normalization_center=normalization_center,
        normalized_tile_size=normalized_tile_size,
        normalized_overlap=normalized_overlap,
        normalized_voxel_size=normalized_voxel_size,
        depth_method=cfg.depth_method,
        median_backend=cfg.median_backend or "torch",
        stereo_settings=cfg.stereo_settings,
        camera_layout=cfg.camera_layout,
        nbv_settings=cfg.nbv_settings,
        meters_per_unit=cfg.meters_per_unit,
        tsdf_backend=cfg.tsdf_backend,
        tsdf_settings=cfg.tsdf_settings,
        use_3d_tiling=cfg.use_3d_tiling,
        vertical_tile_size=vertical_tile_size,
        vertical_overlap=vertical_overlap,
        vertical_grid_origin=vertical_grid_origin,
        normalized_vertical_origin=normalized_vertical_origin,
        floater_removal=cfg.reconstruction["floater_removal"],
        tile_simplification_enabled=cfg.tile_simplification_enabled,
        tile_simplification_ratio=cfg.tile_simplification_ratio,
        tile_simplification_preserve_border=cfg.tile_simplification_preserve_border,
        up_axis=cfg.up_axis,
        selected_tiles=selected_tiles,
        ascii_double_coordinates=ascii_double_coordinates,
    )
    if cfg.camera_layout != "orbit":
        cfg.report["virtual_depth_nbv_settings"] = cfg.nbv_settings
    artifact_dir = (
        output.with_name(f"{output.stem}_artifacts") if cfg.depth.get("save_maps") else None
    )
    run_hash = hashlib.sha256(json.dumps(generation, sort_keys=True).encode()).hexdigest()
    cache_root = (
        Path(work_dir).resolve()
        if work_dir is not None
        else output.parent / f".{output.name}.stitched-work"
    )
    run_root = cache_root / run_hash
    run_root.mkdir(parents=True, exist_ok=True)
    if profiler is not None:
        profiler.checkpoint_dir = run_root
        profiler.record("scene_normalization", normalization_seconds)
        profiler.set_stage("checkpoint_setup")
    return (
        normalization_center,
        normalization_scale,
        normalized_minimum,
        normalized_maximum,
        normalized_tile_size,
        normalized_overlap,
        normalized_voxel_size,
        vertical_tile_size,
        normalized_vertical_origin,
        horizontal_origin,
        normalized_overlaps,
        grid_spec,
        generation,
        run_hash,
        run_root,
        artifact_dir,
    )


def _select_tile_gaussians(
    cfg: _StitchedRunConfig,
    data: Any,
    active_indices: np.ndarray | None,
    grid_spec: _TileGridSpec,
    coordinate_transform: np.ndarray,
    normalization_center: np.ndarray,
    normalization_scale: float,
    normalized_tile_size: float,
    normalized_overlap: float,
    vertical_tile_size: float | None,
    normalized_vertical_origin: float | None,
    horizontal_origin: np.ndarray | None,
    normalized_overlaps: np.ndarray | None,
    selected_tiles: list[tuple[int, ...]] | None,
    run_root: Path,
    artifact_dir: Path | None,
    profiler: RunProfiler | None,
) -> tuple[list[tuple[int, ...]], dict, dict, dict]:
    """Bucket active Gaussians into 2D/3D tiles and validate selected tiles / artifacts."""
    if profiler is not None:
        profiler.set_stage("tile_selection")
    tile_selection_started = time.perf_counter()
    log_message(
        f"[tile selection] finding Gaussian candidates in {grid_spec.total_tiles:,} grid tiles"
    )
    normalized_positions = _selection_positions(
        data,
        active_indices,
        coordinate_transform,
        normalization_center,
        normalization_scale,
        3 if cfg.use_3d_tiling else 2,
    )
    if profiler is not None:
        profiler.buffers(normalized_coordinates=normalized_positions.nbytes)
    support_half_extents, eligible_gaussians = _gaussian_support_half_extents(
        data, active_indices, normalization_scale, cfg.up_axis
    )
    grid_bounds = (grid_spec.low, grid_spec.high)
    selected_set = set(selected_tiles) if selected_tiles is not None else None
    if cfg.use_3d_tiling:
        assert normalized_overlaps is not None
        core_counts, candidate_indices = _tile_gaussian_buckets_3d(
            normalized_positions,
            grid_spec.origin,
            grid_spec.sizes,
            normalized_overlaps,
            active_indices,
            support_half_extents,
            eligible_gaussians,
            grid_bounds,
            selected_tiles=selected_set,
        )
    else:
        core_counts, candidate_indices = _tile_gaussian_buckets_2d(
            normalized_positions[:, 0],
            normalized_positions[:, 1],
            grid_spec.origin,
            normalized_tile_size,
            normalized_overlap,
            active_indices,
            support_half_extents,
            eligible_gaussians,
            grid_bounds,
            selected_tiles=selected_set,
        )
    del normalized_positions, support_half_extents, eligible_gaussians
    tile_keys = sorted(key for key in candidate_indices if grid_spec.contains(key))
    if selected_set is not None:
        if not selected_set or not selected_set.issubset(tile_keys):
            raise ValueError("Selected tiles must have Gaussian candidates")
        tile_keys = sorted(selected_set)

    if artifact_dir is not None:
        if (run_root / "stitched.npz").exists() or any(run_root.glob("tile-*.npz")):
            raise ValueError("save_maps requires a fresh work directory to avoid checkpoint reuse")
        try:
            artifact_dir.mkdir(parents=True)
        except FileExistsError as exc:
            raise ValueError(
                f"Depth artifact directory already exists: {artifact_dir}. "
                "Use a new output name for save_maps."
            ) from exc

    tiles = grid_spec.materialize(tile_keys)
    if profiler is not None:
        profiler.record("tile_selection", time.perf_counter() - tile_selection_started)
        profiler.buffers(
            tile_candidate_indices=sum(indices.nbytes for indices in candidate_indices.values())
        )
    return tile_keys, tiles, core_counts, candidate_indices


def _run_tile_loop(
    cfg: _StitchedRunConfig,
    tile_keys: list[tuple[int, ...]],
    tiles: dict,
    core_counts: dict,
    candidate_indices: dict,
    *,
    data: Any,
    normalized_minimum: np.ndarray,
    normalized_maximum: np.ndarray,
    normalization_center: np.ndarray,
    normalization_scale: float,
    normalized_voxel_size: float,
    run_root: Path,
    run_hash: str,
    artifact_dir: Path | None,
    capture: Callable[[str, tuple[int, ...] | None, np.ndarray, np.ndarray], None] | None,
    capture_tile: Callable[[str, tuple[int, ...], np.ndarray, np.ndarray], None],
    profiler: RunProfiler | None,
) -> tuple[list[dict], dict, int, list[Any]]:
    """Process all tiles sequentially, managing shared TSDF volume and stereo estimator."""
    tile_reports = []
    tile_paths = {}
    run_gpu_peak_memory_bytes = 0
    shared_volume = None
    if cfg.tsdf_backend == "shared_grid":
        if profiler is not None:
            profiler.set_stage("tsdf_volume_setup")
        import open3d as o3d

        shared_volume = o3d.pipelines.integration.ScalableTSDFVolume(
            voxel_length=normalized_voxel_size,
            sdf_trunc=normalized_voxel_size * cfg.truncation_voxels,
            color_type=o3d.pipelines.integration.TSDFVolumeColorType.NoColor,
        )
    tile_started = time.perf_counter()
    backend_label = "shared_grid on CPU" if shared_volume is not None else cfg.tsdf_backend
    log_message(f"[tiles] processing {len(tile_keys):,} tiles (TSDF={backend_label})")
    if profiler is not None:
        profiler.set_stage("tile_depth_generation")
    stereo_estimator = None
    if cfg.stereo_settings is not None:
        from .stereo_depth import StereoDepthEstimator

        stereo_estimator = StereoDepthEstimator(
            model_name=str(cfg.stereo_settings["model"]),
            weights_path=cfg.stereo_settings.get("weights_path"),
            device=cfg.device,
        )
    try:
        for tile_index, key in enumerate(tile_keys, 1):
            tile_started_at = time.perf_counter()
            tile_label = f"[tile {tile_index}/{len(tile_keys)} {key}]"
            tile_entry, tile_path, run_gpu_peak_memory_bytes, status, face_count = (
                _reconstruct_single_tile(
                    key=key,
                    tile_label=tile_label,
                    tile_bounds=tiles[key],
                    normalized_minimum=normalized_minimum,
                    normalized_maximum=normalized_maximum,
                    run_root=run_root,
                    run_hash=run_hash,
                    tsdf_backend=cfg.tsdf_backend,
                    use_3d_tiling=cfg.use_3d_tiling,
                    core_counts=core_counts,
                    candidate_indices=candidate_indices,
                    data=data,
                    normalization_center=normalization_center,
                    normalization_scale=normalization_scale,
                    normalized_voxel_size=normalized_voxel_size,
                    truncation_voxels=cfg.truncation_voxels,
                    views=cfg.views,
                    resolution=cfg.resolution,
                    fov_degrees=cfg.fov_degrees,
                    alpha_threshold=cfg.alpha_threshold,
                    camera_margin=cfg.camera_margin,
                    clip_radius_factor=cfg.clip_radius_factor,
                    device=cfg.device,
                    up_axis=cfg.up_axis,
                    profiler=profiler,
                    tsdf_settings=cfg.tsdf_settings,
                    depth_method=cfg.depth_method,
                    median_backend=cfg.median_backend or "torch",
                    stereo_settings=cfg.stereo_settings,
                    stereo_estimator=stereo_estimator,
                    camera_layout=cfg.camera_layout,
                    nbv_settings=cfg.nbv_settings,
                    meters_per_unit=cfg.meters_per_unit,
                    artifact_dir=artifact_dir,
                    shared_volume=shared_volume,
                    capture=capture,
                    capture_tile=capture_tile,
                    tile_simplification_enabled=cfg.tile_simplification_enabled,
                    tile_simplification_ratio=cfg.tile_simplification_ratio,
                    tile_simplification_preserve_border=cfg.tile_simplification_preserve_border,
                    run_gpu_peak_memory_bytes=run_gpu_peak_memory_bytes,
                )
            )
            if not tile_entry["checkpoint_reused"]:
                tile_entry["elapsed_seconds"] = time.perf_counter() - tile_started_at
            candidate_indices.pop(key, None)
            core_counts.pop(key, None)
            tile_paths[key] = tile_path
            tile_reports.append(tile_entry)
            _trim_free_heap_pages()
            log_message(
                f"{tile_label} {status} faces={face_count} "
                f"elapsed={time.perf_counter() - tile_started_at:.1f}s"
            )
    finally:
        if stereo_estimator is not None:
            stereo_estimator.close()
    if profiler is not None:
        profiler.set_tile(None, "tile_cleanup")
    if cfg.use_3d_tiling:
        del candidate_indices, core_counts
    cfg.report["tile_depth_generation_seconds"] = time.perf_counter() - tile_started
    if profiler is not None:
        profiler.record("tile_depth_generation", cfg.report["tile_depth_generation_seconds"])
    if cfg.tile_simplification_enabled:
        cfg.report["tile_simplification_elapsed_seconds"] = sum(
            tile.get("tile_simplification_seconds", 0.0) for tile in tile_reports
        )
        cfg.report["tile_simplification_input_faces"] = sum(
            tile.get("faces_before_tile_simplification", tile["faces"]) for tile in tile_reports
        )
        cfg.report["tile_simplification_output_faces"] = sum(
            tile.get("faces_after_tile_simplification", tile["faces"]) for tile in tile_reports
        )
    shared_volume_owner = [shared_volume] if shared_volume is not None else []
    return tile_reports, tile_paths, run_gpu_peak_memory_bytes, shared_volume_owner


def _run_postprocess_and_write_output(
    cfg: _StitchedRunConfig,
    config: dict,
    mesh_owner: list[Any],
    *,
    output: Path,
    overwrite: bool,
    run_root: Path,
    stitched_key: str,
    source_origin: np.ndarray,
    mesh_topology: dict,
    tiles: dict,
    grid_spec: _TileGridSpec | None = None,
    coordinate_transform: np.ndarray,
    normalization_scale: float,
    semantic_context: dict | None,
    hole_evidence: dict | None = None,
    evidence_source_owner: list[Callable[[], dict | None]] | None = None,
    capture: Callable[[str, tuple[int, ...] | None, np.ndarray, np.ndarray], None] | None,
    capture_mesh: Callable[[str, Any], None],
    tile_reports: list[dict],
    generation: dict,
    run_gpu_peak_memory_bytes: int,
    started: float,
    profiler: RunProfiler | None,
) -> None:
    """Run postprocessing, write final mesh atomically, validate USD readback, and finalize report."""
    stage_elapsed: dict[str, float] = {}
    stage_metrics: dict[str, dict] = {}
    stage_topology_elapsed: dict[str, float] = {}
    postprocess_reused_stages: list[str] = []
    post_started = time.perf_counter()
    if profiler is not None:
        profiler.set_stage("postprocessing")
    seam_planes = None
    post_settings = config["pipelines"]["mesh_postprocess"]
    simp_settings = post_settings.get("simplification", {})
    need_seam_planes = bool(
        post_settings.get("remeshing", {}).get("enabled")
        or (
            simp_settings.get("enabled", False)
            and str(simp_settings.get("mode", "ratio")) == "tolerance"
        )
    )
    if need_seam_planes:
        seam_planes = {}
        for axis in range(3 if cfg.use_3d_tiling else 2):
            column = coordinate_transform[axis]
            output_axis = int(np.argmax(np.abs(column)))
            cuts = {
                float(cut)
                for _, _, clip_low, clip_high in tiles.values()
                for cut in (clip_low[axis], clip_high[axis])
                if np.isfinite(cut)
            }
            seam_planes[output_axis] = np.sort(
                np.asarray(sorted(cuts), dtype=np.float64)
                * column[output_axis]
                / normalization_scale
            )
    evidence_source: Callable[[], dict | None] | None = None
    if evidence_source_owner:
        evidence_source = evidence_source_owner.pop()
    elif hole_evidence is not None:
        owned_evidence = [hole_evidence]
        hole_evidence = None

        def _take_evidence() -> dict | None:
            return owned_evidence.pop() if owned_evidence else None

        evidence_source = _take_evidence
    mesh = apply_pipeline(
        None,
        config,
        log=log_message,
        scratch_dir=run_root,
        checkpoint_dir=run_root,
        checkpoint_base_key=stitched_key,
        reused_stages=postprocess_reused_stages,
        stage_elapsed_seconds=stage_elapsed,
        stage_metrics=stage_metrics,
        stage_topology=mesh_topology,
        topology_elapsed_seconds=(stage_topology_elapsed if profiler is not None else None),
        profiler=profiler,
        mesh_source=lambda: mesh_owner.pop(),
        source_origin=source_origin,
        evidence_source=evidence_source,
        stage_completed=capture_mesh if capture is not None else None,
        semantic_context=semantic_context,
        seam_planes=seam_planes,
        seam_tolerance=cfg.voxel_size * cfg.seam_plane_tolerance_voxels,
        device=str(cfg.device),
    )
    evidence_source = None
    cfg.report["postprocess_checkpoint_reused_stages"] = postprocess_reused_stages
    if profiler is not None:
        for stage_name, elapsed in stage_elapsed.items():
            profiler.record(f"postprocess_{stage_name}", elapsed)
        profiler.record("topology_aggregation", sum(stage_topology_elapsed.values()))
    pf_settings = post_settings["plane_flattening"]
    pf_enabled = bool(
        pf_settings["floor"]
        or pf_settings["walls"]
        or pf_settings["ceiling"]
        or (
            pf_settings.get("stairs", False)
            and pf_settings.get("stairs_mode", "flatten") == "replace"
        )
    )
    post_plane_flattening = bool(
        simp_settings.get("enabled", False)
        and str(simp_settings.get("mode", "ratio")) == "tolerance"
        and pf_enabled
        and simp_settings.get("tolerance", {}).get("post_plane_flattening", True)
    )
    stage_order = (
        (
            "topology_validation",
            "local_shrinkwrap",
            "remeshing",
            "simplification",
            "plane_flattening",
            "semantic",
            "smoothing",
            "hole_filling",
            "cleaning",
        )
        if post_plane_flattening
        else (
            "topology_validation",
            "local_shrinkwrap",
            "remeshing",
            "plane_flattening",
            "simplification",
            "semantic",
            "smoothing",
            "hole_filling",
            "cleaning",
        )
    )
    last_stage = next((name for name in stage_order if name in mesh_topology), "stitched")
    mesh_topology["final"] = mesh_topology[last_stage].copy()
    cfg.report["mesh_topology"] = mesh_topology
    cfg.report["postprocess_elapsed_seconds"] = time.perf_counter() - post_started
    cfg.report["postprocess_stage_elapsed_seconds"] = stage_elapsed
    cfg.report["postprocess_stage_metrics"] = stage_metrics
    cfg.report["output_vertices"] = int(len(mesh.vertices))
    cfg.report["output_faces"] = int(len(mesh.faces))
    output.parent.mkdir(parents=True, exist_ok=True)
    if profiler is not None:
        profiler.set_stage("output")
        profiler.buffers(vertices=mesh.vertices.nbytes, faces=mesh.faces.nbytes)
    output_started = time.perf_counter()
    log_message(f"[output] writing {output} (up={cfg.output_up_axis})")
    mesh.vertices += source_origin
    export_rotation = axis_rotation_matrix(cfg.working_up_axis, cfg.output_up_axis)
    rotate_mesh_in_place(mesh, export_rotation)
    save_mesh_atomic(mesh, output, config, overwrite=overwrite, up_axis=cfg.output_up_axis)
    output_elapsed_seconds = time.perf_counter() - output_started
    output_file_bytes = int(output.stat().st_size) if output.is_file() else 0
    if profiler is not None:
        profiler.record("output", output_elapsed_seconds)
    cfg.report["output_elapsed_seconds"] = output_elapsed_seconds
    cfg.report["output_file_bytes"] = output_file_bytes
    tv_settings = config["pipelines"]["mesh_postprocess"].get("topology_validation", {})
    if (
        tv_settings.get("enabled")
        and tv_settings.get("validate_usd_readback")
        and output.suffix.lower() in {".usd", ".usda", ".usdc"}
    ):
        from .mesh_validation import validate_usd_readback

        if profiler is not None:
            profiler.set_stage("usd_readback_validation")
        readback_started = time.perf_counter()
        log_message(f"[topology_validation] validating USD readback {output}")
        readback = validate_usd_readback(
            output,
            mesh,
            voxel_size=cfg.voxel_size,
            settings=tv_settings,
            expected_up_axis=cfg.output_up_axis,
            expected_meters_per_unit=float(config["scene"]["meters_per_unit"]),
        )
        usd_readback_elapsed_seconds = time.perf_counter() - readback_started
        if profiler is not None:
            profiler.record("usd_readback_validation", usd_readback_elapsed_seconds)
        cfg.report["usd_readback_elapsed_seconds"] = usd_readback_elapsed_seconds
        cfg.report["usd_readback_validation"] = readback
        if not readback["passed"]:
            log_message(
                "[topology_validation] warning: USD readback validation failed: "
                f"checks={readback['failed_checks']} regressions={readback['topology_regressions']}"
            )
    cfg.report.update(
        {
            "status": "completed",
            "tiling_mode": "3d" if cfg.use_3d_tiling else "2d",
            "tile_count": len(tile_reports),
            "grid_tile_count": grid_spec.total_tiles if grid_spec is not None else len(tiles),
            "checkpoint_reused_tiles": sum(tile["checkpoint_reused"] for tile in tile_reports),
            "tiles": tile_reports,
            "tile_cache_directory": str(run_root),
            "elapsed_seconds": time.perf_counter() - started,
            "cpu_peak_rss_bytes": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024),
            "gpu_peak_memory_bytes": int(run_gpu_peak_memory_bytes),
            "gpu_peak_memory_scope": "current-run-maximum-of-new-tiles",
            "reconstruction_settings": generation,
            "stitch_tolerance": cfg.voxel_size * cfg.weld_match_tolerance_voxels,
            "seam_match_tolerance": cfg.voxel_size * cfg.seam_plane_tolerance_voxels,
        }
    )
    if profiler is not None:
        cfg.report["profile"] = profiler.finish(
            tile_peak=cfg.report["gpu_peak_memory_bytes"],
            checkpoint_reuse={
                "tiles": cfg.report["checkpoint_reused_tiles"],
                "stitched_mesh": cfg.report["stitched_checkpoint_reused"],
            },
        )


def _reconstruct_stitched(
    input_path: str | Path,
    output: Path,
    config: dict,
    device_name: str,
    work_dir: str | Path | None,
    report_path: str | Path | None,
    overwrite: bool,
    profiler: RunProfiler | None,
    *,
    selected_tiles: list[tuple[int, ...]] | None = None,
    capture: Callable[[str, tuple[int, ...] | None, np.ndarray, np.ndarray], None] | None = None,
) -> dict:
    cfg = _prepare_stitched_run(
        input_path, output, config, device_name, work_dir, report_path, overwrite, profiler
    )
    started = time.perf_counter()
    data, active_indices, scene_minimum, scene_maximum = _load_and_filter_input(cfg, profiler)
    (
        normalization_center,
        normalization_scale,
        normalized_minimum,
        normalized_maximum,
        normalized_tile_size,
        normalized_overlap,
        normalized_voxel_size,
        vertical_tile_size,
        normalized_vertical_origin,
        horizontal_origin,
        normalized_overlaps,
        grid_spec,
        generation,
        run_hash,
        run_root,
        artifact_dir,
    ) = _build_tile_grid_and_metadata(
        cfg,
        data.source_sha256,
        scene_minimum,
        scene_maximum,
        output,
        work_dir,
        selected_tiles,
        profiler,
        ascii_double_coordinates=data.ascii_double_coordinates,
    )
    lock_path = run_root / ".lock"
    descriptor = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o600)
    try:
        fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as exc:
        os.close(descriptor)
        raise RuntimeError(f"tile checkpoint is already in use: {run_root}") from exc

    try:
        ply_to_z = up_axis_to_z_matrix(cfg.up_axis)
        working_to_z = up_axis_to_z_matrix(cfg.working_up_axis)
        tile_keys, tiles, core_counts, candidate_indices = _select_tile_gaussians(
            cfg,
            data,
            active_indices,
            grid_spec,
            ply_to_z,
            normalization_center,
            normalization_scale,
            normalized_tile_size,
            normalized_overlap,
            vertical_tile_size,
            normalized_vertical_origin,
            horizontal_origin,
            normalized_overlaps,
            selected_tiles,
            run_root,
            artifact_dir,
            profiler,
        )

        def capture_tile(stage, key, vertices, faces):
            # Tiles are normalized Z-up. Postprocessing uses centered positive-up working units.
            points = (vertices / normalization_scale + normalization_center) @ working_to_z
            # capture_tile is only invoked when capture is set; ty cannot narrow closure variables.
            capture(stage, key, points, faces)  # ty: ignore[not-callable]

        preloaded_stitched = None
        checked_shared_stitched = (
            cfg.tsdf_backend == "shared_grid" and artifact_dir is None and capture is None
        )
        if checked_shared_stitched:
            stitched_path = run_root / "stitched.npz"
            stitched_key_check = _stitched_cache_key(run_hash, cfg.tsdf_backend)
            if stitched_path.exists():
                preloaded_stitched = _load_tile(stitched_path, stitched_key_check)

        if preloaded_stitched is not None:
            saved_summaries = preloaded_stitched[2].get("shared_grid_tiles")
            tile_reports = _reused_shared_grid_tile_reports(
                saved_summaries, tile_keys, core_counts, candidate_indices
            )
            tile_paths = {}
            run_gpu_peak_memory_bytes = 0
            shared_volume_owner = []
            cfg.report["tile_depth_generation_seconds"] = 0.0
            if profiler is not None:
                profiler.record("tile_depth_generation", 0.0)
            del candidate_indices, core_counts
            log_message(
                f"[tiles] skipping {len(tile_keys):,} shared_grid tiles (stitched checkpoint hit)"
            )
        else:
            tile_reports, tile_paths, run_gpu_peak_memory_bytes, shared_volume_owner = (
                _run_tile_loop(
                    cfg,
                    tile_keys,
                    tiles,
                    core_counts,
                    candidate_indices,
                    data=data,
                    normalized_minimum=normalized_minimum,
                    normalized_maximum=normalized_maximum,
                    normalization_center=normalization_center,
                    normalization_scale=normalization_scale,
                    normalized_voxel_size=normalized_voxel_size,
                    run_root=run_root,
                    run_hash=run_hash,
                    artifact_dir=artifact_dir,
                    capture=capture,
                    capture_tile=capture_tile,
                    profiler=profiler,
                )
            )
        shared_grid_tile_summaries = (
            [_shared_grid_tile_summary(report) for report in tile_reports]
            if cfg.tsdf_backend == "shared_grid" and preloaded_stitched is None
            else None
        )
        assembled = _assemble_stitched_mesh(
            run_root=run_root,
            run_hash=run_hash,
            tsdf_backend=cfg.tsdf_backend,
            shared_volume_owner=shared_volume_owner,
            tile_paths=tile_paths,
            tiles=tiles,
            normalization_center=normalization_center,
            normalization_scale=normalization_scale,
            coordinate_transform=working_to_z,
            normalized_voxel_size=normalized_voxel_size,
            weld_match_tolerance_voxels=cfg.weld_match_tolerance_voxels,
            seam_plane_tolerance_voxels=cfg.seam_plane_tolerance_voxels,
            profiler=profiler,
            grid_bounds=(grid_spec.low, grid_spec.high),
            preloaded_stitched=preloaded_stitched,
            skip_stitched_lookup=checked_shared_stitched,
            shared_grid_tile_summaries=shared_grid_tile_summaries,
        )
        cfg.report["stitched_checkpoint_reused"] = assembled.checkpoint_reused
        cfg.report.update(assembled.report_timings)
        mesh = assembled.mesh
        source_origin = assembled.source_origin
        stitched_key = assembled.stitched_key
        seam_metrics = assembled.seam_metrics
        mesh_topology = assembled.mesh_topology
        del assembled

        def capture_mesh(stage, result):
            # capture_mesh is only invoked when capture is set; ty cannot narrow closure variables.
            capture(stage, None, result.vertices + source_origin, result.faces)  # ty: ignore[not-callable]

        if capture is not None:
            capture_mesh("stitched", mesh)
        cfg.report["raw_vertices"] = int(len(mesh.vertices))
        cfg.report["raw_faces"] = int(len(mesh.faces))
        cfg.report.update(seam_metrics)
        semantic_context, hole_evidence = _build_postprocess_inputs(
            config=config,
            reconstruction=cfg.reconstruction,
            data=data,
            active_indices=active_indices,
            source=cfg.source,
            normalization_center=normalization_center,
            normalization_scale=normalization_scale,
            coordinate_transform=working_to_z,
            ply_coordinate_transform=ply_to_z,
            up_axis=cfg.working_up_axis,
            ply_up_axis=cfg.up_axis,
            meters_per_unit=cfg.meters_per_unit,
            voxel_size=cfg.voxel_size,
            run_root=run_root,
            source_origin=source_origin,
            device=cfg.device,
        )
        evidence_source_owner = (
            hole_evidence.pop("_source_owner", None) if hole_evidence is not None else None
        )
        hole_evidence = None
        del data, active_indices
        _trim_free_heap_pages()

        mesh_owner = [mesh]
        mesh = None
        _run_postprocess_and_write_output(
            cfg,
            config,
            mesh_owner,
            output=output,
            overwrite=overwrite,
            run_root=run_root,
            stitched_key=stitched_key,
            source_origin=source_origin,
            mesh_topology=mesh_topology,
            tiles=tiles,
            grid_spec=grid_spec,
            coordinate_transform=working_to_z,
            normalization_scale=normalization_scale,
            semantic_context=semantic_context,
            hole_evidence=None,
            evidence_source_owner=evidence_source_owner,
            capture=capture,
            capture_mesh=capture_mesh,
            tile_reports=tile_reports,
            generation=generation,
            run_gpu_peak_memory_bytes=run_gpu_peak_memory_bytes,
            started=started,
            profiler=profiler,
        )
    finally:
        fcntl.flock(descriptor, fcntl.LOCK_UN)
        os.close(descriptor)
    return cfg.report
