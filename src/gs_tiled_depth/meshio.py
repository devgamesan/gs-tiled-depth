"""Triangle mesh import and export helpers."""

from __future__ import annotations

import json
import os
import uuid
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import numpy as np
import trimesh

from .config import output_up_axis as configured_output_up_axis

MESH_EXTENSIONS = {".ply", ".obj", ".stl", ".glb", ".usd", ".usda", ".usdc"}


def rotate_mesh_in_place(mesh: trimesh.Trimesh, rotation: np.ndarray) -> trimesh.Trimesh:
    """Rotate mesh vertices in place by a 3x3 proper rotation matrix and refresh cached normals."""
    matrix = np.asarray(rotation, dtype=np.float64)
    if np.array_equal(matrix, np.eye(3, dtype=np.float64)):
        return mesh
    vertices = np.asarray(mesh.vertices, dtype=np.float64)
    # Reassigning mesh.vertices clears trimesh's cached vertex/face normals so
    # every export format recomputes them in the rotated coordinate frame.
    mesh.vertices = vertices @ matrix.T
    return mesh


def paths_alias(path_a: str | Path, path_b: str | Path) -> bool:
    """Return True when two paths resolve to the same name or refer to the same file."""
    first = Path(path_a).expanduser()
    second = Path(path_b).expanduser()
    if first.resolve() == second.resolve():
        return True
    try:
        return first.exists() and second.exists() and os.path.samefile(first, second)
    except OSError:
        return False


def validate_report_path(
    report_path: str | Path | None, protected_paths: Iterable[str | Path | None]
) -> Path | None:
    """Validate that a JSON report path does not point to a directory or alias a protected file."""
    if report_path is None:
        return None
    target = Path(report_path).expanduser()
    if target.is_dir():
        raise ValueError(f"report path must be a file, not a directory: {report_path}")
    for protected in protected_paths:
        if protected is not None and paths_alias(target, protected):
            raise ValueError(f"report path must differ from input and output paths: {report_path}")
    return target


def write_json_atomic(path: str | Path, payload: Any) -> Path:
    """Write a JSON document via a sibling temporary file and replace atomically."""
    target = Path(path).expanduser()
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(f".{target.stem}.{uuid.uuid4().hex}.tmp{target.suffix}")
    try:
        temporary.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        os.replace(temporary, target)
    finally:
        temporary.unlink(missing_ok=True)
    return target


def _mesh_from_usd(path: Path) -> trimesh.Trimesh:
    from pxr import Usd, UsdGeom

    stage = Usd.Stage.Open(str(path))
    if stage is None:
        raise ValueError(f"cannot open USD file: {path}")
    meshes = []
    cache = UsdGeom.XformCache()
    for prim in stage.Traverse():
        if not prim.IsA(UsdGeom.Mesh):
            continue
        schema = UsdGeom.Mesh(prim)
        points = np.asarray(schema.GetPointsAttr().Get(), dtype=np.float64)
        raw_counts = schema.GetFaceVertexCountsAttr().Get()
        raw_indices = schema.GetFaceVertexIndicesAttr().Get()
        if raw_counts is None or raw_indices is None:
            continue
        counts = np.asarray(raw_counts, dtype=np.int64)
        indices = np.asarray(raw_indices, dtype=np.int64)
        face_arr: np.ndarray | None = None
        if counts.size > 0 and bool(np.all(counts == 3)) and indices.size == counts.size * 3:
            face_arr = indices.reshape(-1, 3)
        elif counts.size > 0:
            faces = []
            offset = 0
            for count in counts.tolist():
                if count == 3:
                    faces.append(indices[offset : offset + 3].tolist())
                elif count > 3:
                    anchor = int(indices[offset])
                    for index in range(1, count - 1):
                        faces.append(
                            [anchor, int(indices[offset + index]), int(indices[offset + index + 1])]
                        )
                offset += count
            if faces:
                face_arr = np.asarray(faces, dtype=np.int64)
        if face_arr is not None and len(face_arr):
            if schema.GetOrientationAttr().Get() == UsdGeom.Tokens.leftHanded:
                face_arr = face_arr[:, ::-1]
            transform = np.asarray(cache.GetLocalToWorldTransform(prim), dtype=np.float64).T
            homogeneous = np.column_stack((points, np.ones(len(points))))
            world_points = (homogeneous @ transform.T)[:, :3]
            meshes.append(trimesh.Trimesh(vertices=world_points, faces=face_arr, process=False))
    if not meshes:
        raise ValueError("USD stage contains no triangle meshes")
    return trimesh.util.concatenate(meshes)


def load_mesh(path: str | Path) -> trimesh.Trimesh:
    source = Path(path)
    if source.suffix.lower() not in MESH_EXTENSIONS:
        raise ValueError(f"unsupported mesh extension: {source.suffix}")
    if source.suffix.lower() in {".usd", ".usda", ".usdc"}:
        mesh = _mesh_from_usd(source)
    else:
        loaded = trimesh.load(source, force="scene", process=False)
        if isinstance(loaded, trimesh.Scene):
            mesh = loaded.to_mesh()
        else:
            mesh = loaded
        if source.suffix.lower() == ".stl":
            # trimesh types the loaded mesh as a Geometry union lacking merge_vertices.
            mesh.merge_vertices(digits_vertex=None)  # ty: ignore[missing-union-attribute]
    if not isinstance(mesh, trimesh.Trimesh) or len(mesh.faces) == 0:
        raise ValueError("input file has no triangular mesh")
    if not np.isfinite(mesh.vertices).all():
        raise ValueError("mesh vertices contain non-finite coordinates")
    return mesh


def usd_scene_settings(path: str | Path) -> dict[str, float | str]:
    from pxr import Usd, UsdGeom

    stage = Usd.Stage.Open(str(path))
    if stage is None:
        raise ValueError(f"cannot open USD file: {path}")
    pseudo_root = stage.GetPseudoRoot()
    settings: dict[str, float | str] = {}
    if pseudo_root.HasAuthoredMetadata("upAxis"):
        settings["up_axis"] = str(UsdGeom.GetStageUpAxis(stage))
    if pseudo_root.HasAuthoredMetadata("metersPerUnit"):
        settings["meters_per_unit"] = float(UsdGeom.GetStageMetersPerUnit(stage))
    return settings


def _write_usd(
    mesh: trimesh.Trimesh, target: Path, config: dict, *, up_axis: str | None = None
) -> None:
    from pxr import Gf, Usd, UsdGeom, Vt

    stage = Usd.Stage.CreateNew(str(target))
    if stage is None:
        raise OSError(f"could not create USD output: {target}")
    resolved_up_axis = configured_output_up_axis(config) if up_axis is None else up_axis
    if resolved_up_axis not in {"Y", "Z"}:
        raise ValueError("output.up_axis for USD output must be Y or Z")
    UsdGeom.SetStageUpAxis(stage, resolved_up_axis)
    UsdGeom.SetStageMetersPerUnit(stage, float(config["scene"]["meters_per_unit"]))
    root = UsdGeom.Xform.Define(stage, "/MeshAsset")
    vertices = np.asarray(mesh.vertices)
    if len(vertices):
        bounds = np.asarray(mesh.bounds, dtype=np.float64)
        origin = (bounds[0] + bounds[1]) / 2
    else:
        origin = np.zeros(3, dtype=np.float64)
    root.AddTranslateOp().Set(Gf.Vec3d(*(float(component) for component in origin)))
    stage.SetDefaultPrim(root.GetPrim())
    usd_mesh = UsdGeom.Mesh.Define(stage, "/MeshAsset/Mesh")
    points = np.empty((len(vertices), 3), dtype=np.float32)
    chunk_size = 250_000
    for start in range(0, len(vertices), chunk_size):
        stop = min(start + chunk_size, len(vertices))
        points[start:stop] = vertices[start:stop] - origin
    local_bounds = (
        np.stack((points.min(axis=0), points.max(axis=0)))
        if len(points)
        else np.zeros((2, 3), dtype=np.float32)
    )
    point_array = Vt.Vec3fArray.FromNumpy(points)
    usd_mesh.CreatePointsAttr(point_array)
    del points, point_array
    from .mesh_simplification import _trim_free_heap_pages

    _trim_free_heap_pages()
    faces = np.asarray(mesh.faces, dtype=np.int32)
    face_count = len(faces)
    face_indices = Vt.IntArray.FromNumpy(np.ascontiguousarray(faces.reshape(-1)))
    del faces
    usd_mesh.CreateFaceVertexCountsAttr(Vt.IntArray(face_count, 3))
    usd_mesh.CreateFaceVertexIndicesAttr(face_indices)
    del face_indices
    usd_mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    usd_mesh.CreateDoubleSidedAttr(True)
    extent = Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(local_bounds, dtype=np.float32))
    usd_mesh.CreateExtentAttr(extent)
    srgb = np.asarray(config["pipelines"]["mesh_postprocess"]["appearance"]["color_srgb"])
    color = np.where(srgb <= 0.04045, srgb / 12.92, ((srgb + 0.055) / 1.055) ** 2.4)
    usd_mesh.CreateDisplayColorAttr([Gf.Vec3f(*(float(component) for component in color))])
    stage.GetRootLayer().Save()


def save_mesh(
    mesh: trimesh.Trimesh, path: str | Path, config: dict, *, up_axis: str | None = None
) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    extension = target.suffix.lower()
    if extension not in MESH_EXTENSIONS:
        raise ValueError(f"unsupported output extension: {extension}")
    if extension in {".usd", ".usda", ".usdc"}:
        _write_usd(mesh, target, config, up_axis=up_axis)
        return
    color = np.asarray(config["pipelines"]["mesh_postprocess"]["appearance"]["color_srgb"])
    rgba = np.rint(np.append(color, 1.0) * 255).astype(np.uint8)
    # Trimesh visual is typed `ColorVisuals | TextureVisuals | None`; a Trimesh
    # built here always carries ColorVisuals, so the None member never occurs.
    original_visual = mesh.visual.copy()  # ty: ignore[missing-union-attribute]
    try:
        mesh.visual.vertex_colors = np.tile(rgba, (len(mesh.vertices), 1))  # ty: ignore[invalid-assignment]
        mesh.export(target)
    finally:
        mesh.visual = original_visual


def save_mesh_atomic(
    mesh: trimesh.Trimesh,
    path: str | Path,
    config: dict,
    *,
    overwrite: bool = False,
    up_axis: str | None = None,
) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(f".{target.stem}.{uuid.uuid4().hex}.tmp{target.suffix}")
    try:
        save_mesh(mesh, temporary, config, up_axis=up_axis)
        if overwrite:
            os.replace(temporary, target)
        else:
            os.link(temporary, target)
    finally:
        temporary.unlink(missing_ok=True)


def mesh_from_arrays(vertices: np.ndarray, faces: np.ndarray) -> trimesh.Trimesh:
    return trimesh.Trimesh(
        vertices=np.asarray(vertices, dtype=np.float64),
        faces=np.asarray(faces, dtype=np.int64),
        process=False,
    )
