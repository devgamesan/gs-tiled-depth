"""Semantic sidecar cache key generation, saving, and loading."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import trimesh

_SIDECAR_SCHEMA_VERSION = 5


def _sidecar_cache_key(
    context: dict[str, Any],
    semantic_settings: dict[str, Any],
    mesh: trimesh.Trimesh,
) -> str:
    from .cameras import _SEMANTIC_FOV_DEGREES

    bounds = (
        np.round(np.asarray(mesh.bounds, dtype=np.float64), 6).tolist() if len(mesh.faces) else []
    )
    payload = {
        "schema_version": _SIDECAR_SCHEMA_VERSION,
        "source_sha256": context["source_sha256"],
        "model": semantic_settings["model"],
        "camera_mode": semantic_settings["camera_mode"],
        "up_axis": context["up_axis"],
        "voxel_size": float(context["voxel_size"]),
        "semantic_resolution": [512, 512],
        "semantic_voxel_multiplier": 2.0,
        "pixel_stride": 1,
        "semantic_fov_degrees": float(_SEMANTIC_FOV_DEGREES),
        "vertical_fov_degrees": float(context.get("vertical_fov_degrees", 60.0)),
        "min_alpha": float(context.get("min_alpha", 0.5)),
        "mesh_vertices": int(len(mesh.vertices)),
        "mesh_faces": int(len(mesh.faces)),
        "mesh_bounds": bounds,
    }
    meters_per_unit = float(context.get("meters_per_unit", 1.0))
    if meters_per_unit != 1.0:
        payload["meters_per_unit"] = meters_per_unit
    ply_up_axis = context.get("ply_up_axis")
    if ply_up_axis is not None and ply_up_axis != context["up_axis"]:
        payload["ply_up_axis"] = ply_up_axis
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()


def _save_sidecar(path: Path, key: str, sidecar: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    metadata = {
        "model": sidecar.get("model"),
        "commit": sidecar.get("commit"),
        "camera_count": int(sidecar.get("camera_count", 0)),
        "inference_seconds": float(sidecar.get("inference_seconds", 0.0)),
    }
    voxel_field = sidecar.get("voxel_field")
    try:
        with temporary.open("wb") as stream:
            if voxel_field is not None:
                save_arrays: dict[str, np.ndarray] = {
                    "cache_key": np.asarray(key),
                    "labels": np.asarray(sidecar["labels"], dtype=np.int32),
                    "confidences": np.asarray(sidecar["confidences"], dtype=np.float32),
                    "views": np.asarray(sidecar["views"], dtype=np.int32),
                    "voxel_centers": np.asarray(voxel_field["centers"], dtype=np.float32),
                    "voxel_scores": np.asarray(voxel_field["scores"], dtype=np.float32),
                    "voxel_normals": np.asarray(voxel_field["normals"], dtype=np.float32),
                    "voxel_view_counts": np.asarray(voxel_field["view_counts"], dtype=np.int32),
                    "voxel_size": np.asarray(float(voxel_field["voxel_size"]), dtype=np.float64),
                    "metadata": np.asarray(json.dumps(metadata, ensure_ascii=False)),
                }
                if "view_masks" in voxel_field and voxel_field["view_masks"] is not None:
                    save_arrays["voxel_view_masks"] = np.asarray(
                        voxel_field["view_masks"], dtype=np.uint32
                    )
                np.savez(stream, **save_arrays)  # ty: ignore[invalid-argument-type]
            elif "probs" in sidecar and "face_centroids" in sidecar:
                np.savez(
                    stream,
                    cache_key=np.asarray(key),
                    labels=np.asarray(sidecar["labels"], dtype=np.int32),
                    confidences=np.asarray(sidecar["confidences"], dtype=np.float32),
                    views=np.asarray(sidecar["views"], dtype=np.int32),
                    probs=np.asarray(sidecar["probs"], dtype=np.float32),
                    face_centroids=np.asarray(sidecar["face_centroids"], dtype=np.float32),
                    metadata=np.asarray(json.dumps(metadata, ensure_ascii=False)),
                )
            else:
                np.savez(
                    stream,
                    cache_key=np.asarray(key),
                    labels=np.asarray(sidecar["labels"], dtype=np.int32),
                    confidences=np.asarray(sidecar["confidences"], dtype=np.float32),
                    views=np.asarray(sidecar["views"], dtype=np.int32),
                    metadata=np.asarray(json.dumps(metadata, ensure_ascii=False)),
                )
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _load_sidecar(path: Path, key: str, *, voxel_field_only: bool = False) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        with np.load(path, allow_pickle=False) as archive:
            if str(archive["cache_key"].item()) != key:
                return None
            metadata = json.loads(str(archive["metadata"].item()))
            has_voxel = "voxel_centers" in archive.files
            result: dict[str, Any] = {
                "model": metadata.get("model"),
                "commit": metadata.get("commit"),
                "camera_count": int(metadata.get("camera_count", 0)),
                "inference_seconds": float(metadata.get("inference_seconds", 0.0)),
                "cache_reused": True,
            }
            if not (voxel_field_only and has_voxel):
                result["labels"] = np.asarray(archive["labels"], dtype=np.int32)
                result["confidences"] = np.asarray(archive["confidences"], dtype=np.float32)
                result["views"] = np.asarray(archive["views"], dtype=np.int32)
            if has_voxel:
                vf: dict[str, Any] = {
                    "centers": np.asarray(archive["voxel_centers"], dtype=np.float32),
                    "scores": np.asarray(archive["voxel_scores"], dtype=np.float32),
                    "normals": np.asarray(archive["voxel_normals"], dtype=np.float32),
                    "view_counts": np.asarray(archive["voxel_view_counts"], dtype=np.int32),
                    "voxel_size": float(archive["voxel_size"].item()),
                }
                if "voxel_view_masks" in archive.files:
                    vf["view_masks"] = np.asarray(archive["voxel_view_masks"], dtype=np.uint32)
                result["voxel_field"] = vf
            elif "probs" in archive.files and "face_centroids" in archive.files:
                result["probs"] = np.asarray(archive["probs"], dtype=np.float32)
                result["face_centroids"] = np.asarray(archive["face_centroids"], dtype=np.float32)
            return result
    except (OSError, ValueError, KeyError, json.JSONDecodeError):
        return None
