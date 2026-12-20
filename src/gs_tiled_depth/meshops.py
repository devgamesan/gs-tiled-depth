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


def _simplify_with_protected_faces(
    mesh: trimesh.Trimesh,
    stage: dict,
    protected_face_mask: np.ndarray,
    *,
    scratch_dir: str | Path | None = None,
    log=log_message,
    metrics: dict | None = None,
) -> trimesh.Trimesh:
    """Simplify mesh while holding out protected faces and their 1-ring neighbors."""
    faces = np.asarray(mesh.faces)
    if not len(faces) or not np.any(protected_face_mask):
        if scratch_dir is not None:
            return simplify_mesh(mesh, stage, scratch_dir=scratch_dir, log=log, metrics=metrics)
        return simplify_mesh(mesh, stage, metrics=metrics)

    prot_verts = np.zeros(len(mesh.vertices), dtype=bool)
    prot_verts[faces[protected_face_mask].ravel()] = True
    prot_1ring = protected_face_mask | prot_verts[faces].any(axis=1)
    if np.all(prot_1ring):
        if metrics is not None:
            metrics.update(
                input_faces=int(len(faces)),
                output_faces=int(len(faces)),
                protected_faces=int(len(faces)),
                kept_input=True,
            )
        return mesh

    from ._partition import _merge, _remap_boundary, _validate
    from ._simplification import topology_with_boundary

    vertices = np.asarray(mesh.vertices)
    protected = faces[prot_1ring]

    def keep_input(reason: str) -> trimesh.Trimesh:
        log(f"[simplification] {reason}; keeping unsimplified protected mesh")
        if metrics is not None:
            metrics.update(
                input_faces=len(faces),
                output_faces=len(faces),
                protected_faces=len(protected),
                kept_input=True,
                fallback_reason=reason,
            )
        return mesh

    # Boundary ranks and the compacted mesh use signed 32-bit indices.
    if max(len(vertices), len(faces)) > np.iinfo(np.int32).max:
        return keep_input("protected mesh exceeds the index limit")

    before_nm = edge_topology_counts(faces, len(vertices))["non_manifold_edges"]
    used = np.zeros(len(vertices), dtype=bool)
    other = faces[~prot_1ring]
    used[other] = True
    ids = np.flatnonzero(used)
    local_faces = (np.cumsum(used) - 1)[other]
    del other, used
    before = topology_with_boundary(local_faces, len(ids))
    # Border pins cannot preserve a vertex-only connection outside the boundary.
    prot_verts[protected] = True
    if np.any(prot_verts[ids] & ~before[0]):
        return keep_input("shared vertex outside the protected boundary")
    boundary_ids = ids[before[0]]
    other_sub = trimesh.Trimesh(vertices=vertices[ids], faces=local_faces, process=False)
    del local_faces
    other_stage = {**stage, "preserve_border": True}
    target_count = stage.get("target_face_count")
    if target_count is not None:
        other_stage["target_face_count"] = max(4, int(target_count) - len(protected))

    other_metrics: dict = {}
    if scratch_dir is not None:
        other_simp = simplify_mesh(
            other_sub, other_stage, scratch_dir=scratch_dir, log=log, metrics=other_metrics
        )
    else:
        other_simp = simplify_mesh(other_sub, other_stage, metrics=other_metrics)

    points = np.asarray(other_simp.vertices)
    triangles = np.asarray(other_simp.faces)
    after = _validate(vertices[ids], before, points, triangles)
    if after is None:
        return keep_input("invalid protected boundary")

    # Only boundary vertices retain original IDs. Coincident vertices can
    # represent distinct surfaces even within the protected region itself.
    part = _remap_boundary(points, triangles, after, boundary_ids, len(vertices))
    result = _merge(vertices, part, (vertices[:0], protected))
    if result is None:
        return keep_input("protected merge exceeds the index limit")
    merged = trimesh.Trimesh(vertices=result[0], faces=result[1], process=False)
    after_nm = edge_topology_counts(merged.faces, len(merged.vertices))["non_manifold_edges"]
    if after_nm > before_nm:
        return keep_input("non-manifold edges after protected merge")

    if metrics is not None:
        metrics.update(other_metrics)
        metrics.update(
            input_faces=len(faces), output_faces=len(merged.faces), protected_faces=len(protected)
        )
    return merged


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
    semantic_context: dict | None = None,
) -> trimesh.Trimesh:
    settings = config["pipelines"]["mesh_postprocess"]
    pf_settings = settings["plane_flattening"]
    semantic_settings = pf_settings.get("semantic", {"enabled": False})
    semantic_enabled = bool(semantic_settings.get("enabled", False))
    stairs_enabled = bool(pf_settings.get("stairs", False))
    semantic_sidecar: dict[str, Any] | None = None
    tread_face_mask: np.ndarray | None = None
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
    if semantic_enabled:
        stages.insert(3, ("semantic", lambda m, *a, **kw: m))
    topology = stage_topology.get("stitched") if stage_topology is not None else None
    for name, operation in stages:
        stage = semantic_settings if name == "semantic" else settings.get(name, {})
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
                if name == "semantic":
                    from .semantic_inference import run_semantic_inference
                    from .stair_flattening import flatten_stairs

                    if semantic_context is None:
                        raise RuntimeError(
                            "Semantic postprocessing requires semantic_context with input metadata"
                        )
                    semantic_sidecar = run_semantic_inference(
                        result, semantic_settings, semantic_context, log=log
                    )
                    metrics = {
                        "model": semantic_sidecar.get("model"),
                        "commit": semantic_sidecar.get("commit"),
                        "camera_count": semantic_sidecar.get("camera_count"),
                        "inference_seconds": semantic_sidecar.get("inference_seconds"),
                        "cache_reused": bool(semantic_sidecar.get("cache_reused", False)),
                    }
                    if stairs_enabled:
                        stair_metrics: dict[str, Any] = {}
                        result, tread_face_mask = flatten_stairs(
                            result,
                            semantic_sidecar["labels"],
                            semantic_sidecar["confidences"],
                            config["scene"]["up_axis"],
                            log=log,
                            metrics=stair_metrics,
                        )
                        metrics["stair_flattening"] = stair_metrics
                    if stage_metrics is not None:
                        stage_metrics[name] = metrics
                elif name == "hole_filling":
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
                    plane_semantic = None
                    if semantic_sidecar is not None:
                        if len(result.faces) == len(semantic_sidecar["labels"]):
                            plane_semantic = semantic_sidecar
                        else:
                            from .semantic_inference import reproject_semantic_labels

                            plane_semantic = reproject_semantic_labels(
                                semantic_sidecar,
                                result,
                                config["pipelines"]["reconstruction"]["tsdf"]["voxel_size"],
                            )
                    result = operation(
                        result,
                        stage,
                        config["scene"]["up_axis"],
                        config["pipelines"]["reconstruction"]["tsdf"]["voxel_size"],
                        log=log,
                        metrics=metrics,
                        evidence=evidence,
                        source_origin=source_origin,
                        semantic_data=plane_semantic,
                        semantic_settings=semantic_settings if plane_semantic is not None else None,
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
                    if tread_face_mask is not None and np.any(tread_face_mask):
                        result = _simplify_with_protected_faces(
                            result,
                            stage,
                            tread_face_mask,
                            scratch_dir=scratch_dir,
                            log=log,
                            metrics=metrics,
                        )
                    elif scratch_dir is not None:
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
                    or (result is not previous and name not in {"smoothing", "semantic"})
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
