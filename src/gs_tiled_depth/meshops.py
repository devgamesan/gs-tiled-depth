"""Standalone mesh stages and the postprocessing pipeline."""

from __future__ import annotations

import gc
import time
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import trimesh

from .console import log as log_message
from .mesh_cleaning import clean_mesh as clean_mesh
from .mesh_hole_filling import HOLE_EVIDENCE_TOLERANCE_VOXELS as HOLE_EVIDENCE_TOLERANCE_VOXELS
from .mesh_hole_filling import _shift_hole_fill_locations
from .mesh_hole_filling import fill_holes as fill_holes
from .mesh_plane_flattening import flatten_mesh_planes as flatten_mesh_planes
from .mesh_plane_flattening import replace_floor as replace_floor
from .mesh_simplification import simplify_mesh as simplify_mesh
from .mesh_smoothing import smooth_mesh as smooth_mesh
from .mesh_topology import edge_topology_counts as edge_topology_counts

if TYPE_CHECKING:
    from .profiling import RunProfiler


def apply_pipeline(
    mesh: trimesh.Trimesh | None,
    config: dict,
    *,
    log=log_message,
    stage_changed: Callable[[str], None] | None = None,
    stage_completed: Callable[[str, trimesh.Trimesh], None] | None = None,
    scratch_dir: str | Path | None = None,
    stage_elapsed_seconds: dict[str, float] | None = None,
    stage_metrics: dict[str, dict] | None = None,
    stage_topology: dict[str, dict[str, int]] | None = None,
    topology_elapsed_seconds: dict[str, float] | None = None,
    mesh_source: Callable[[], trimesh.Trimesh] | None = None,
    source_origin: np.ndarray | None = None,
    evidence: dict | None = None,
    profiler: RunProfiler | None = None,
) -> trimesh.Trimesh:
    settings = config["pipelines"]["mesh_postprocess"]
    if mesh_source is None:
        if mesh is None:
            raise ValueError("mesh is required when mesh_source is not provided")
        result = mesh
    else:
        if mesh is not None:
            raise ValueError("mesh and mesh_source cannot both be provided")
        result = mesh_source()
    # シグネチャはステージごとに異なるため、呼び出し側で選択される。
    stages: list[tuple[str, Callable[..., Any]]] = [
        ("cleaning", clean_mesh),
        ("hole_filling", fill_holes),
        ("smoothing", smooth_mesh),
        ("simplification", simplify_mesh),
        ("plane_flattening", flatten_mesh_planes),
    ]
    topology = stage_topology.get("stitched") if stage_topology is not None else None
    for name, operation in stages:
        stage = settings[name]
        if name == "plane_flattening":
            enabled = stage["floor"] or stage["walls"] or stage["ceiling"]
        else:
            enabled = stage["enabled"]
        if enabled:
            if stage_changed is not None:
                stage_changed(name)
            if profiler is not None:
                profiler.set_stage(f"postprocess_{name}")
                profiler.buffers(
                    input_vertices=result.vertices.nbytes, input_faces=result.faces.nbytes
                )
            log(f"[{name}] started")
            stage_started = time.perf_counter()
            previous = result
            connectivity_changed = False
            try:
                if name == "hole_filling":
                    metrics = {}
                    result = operation(result, stage, log=log, evidence=evidence, metrics=metrics)
                    if stage_metrics is not None:
                        stage_metrics[name] = _shift_hole_fill_locations(metrics, source_origin)
                elif name == "smoothing":
                    result = operation(result, stage, source_origin=source_origin)
                elif name == "plane_flattening":
                    metrics = {}
                    previous_faces = result.faces
                    previous_vertex_count = len(result.vertices)
                    result = operation(
                        result,
                        stage,
                        config["scene"]["up_axis"],
                        config["pipelines"]["reconstruction"]["tsdf"]["voxel_size"],
                        log=log,
                        metrics=metrics,
                        evidence=evidence,
                        source_origin=source_origin,
                    )
                    if source_origin is not None and "floor_replacement" in metrics:
                        for plane in metrics["floor_replacement"]["planes"]:
                            plane["offset"] -= float(np.dot(source_origin, plane["normal"]))
                    if stage_metrics is not None:
                        stage_metrics[name] = metrics
                    connectivity_changed = (
                        result.faces is not previous_faces
                        or len(result.vertices) != previous_vertex_count
                    )
                    del previous_faces
                elif name == "simplification":
                    metrics = {}
                    if scratch_dir is not None:
                        result = operation(
                            result, stage, scratch_dir=scratch_dir, log=log, metrics=metrics
                        )
                    else:
                        result = operation(result, stage, metrics=metrics)
                    if stage_metrics is not None:
                        stage_metrics[name] = metrics
                else:
                    result = operation(result, stage)
            finally:
                if stage_elapsed_seconds is not None:
                    stage_elapsed_seconds[name] = time.perf_counter() - stage_started
            if stage_completed is not None:
                stage_completed(name, result)
            if profiler is not None and result is not previous:
                profiler.buffers(
                    retained_input_vertices=previous.vertices.nbytes,
                    retained_input_faces=previous.faces.nbytes,
                    output_vertices=result.vertices.nbytes,
                    output_faces=result.faces.nbytes,
                )
            if stage_topology is not None:
                if profiler is not None:
                    profiler.set_stage(f"postprocess_{name}_topology")
                topology_started = (
                    time.perf_counter() if topology_elapsed_seconds is not None else 0.0
                )
                if (
                    topology is None
                    or connectivity_changed
                    or (result is not previous and name != "smoothing")
                ):
                    topology = edge_topology_counts(result.faces, len(result.vertices))
                stage_topology[name] = topology
                if topology_elapsed_seconds is not None:
                    topology_elapsed_seconds[name] = (
                        topology_elapsed_seconds.get(name, 0.0)
                        + time.perf_counter()
                        - topology_started
                    )
            if result is not previous:
                if profiler is not None:
                    profiler.set_stage(f"postprocess_{name}_cleanup")
                del previous
                gc.collect()
            log(f"[{name}] completed vertices={len(result.vertices)} faces={len(result.faces)}")
    return result
