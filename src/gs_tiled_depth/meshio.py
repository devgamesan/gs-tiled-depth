"""Triangle mesh import and export helpers."""

from __future__ import annotations

import os
import uuid
from pathlib import Path

import numpy as np
import trimesh

MESH_EXTENSIONS = {".ply", ".obj", ".stl", ".glb", ".usd", ".usda", ".usdc"}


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
        counts = list(schema.GetFaceVertexCountsAttr().Get() or [])
        indices = list(schema.GetFaceVertexIndicesAttr().Get() or [])
        faces = []
        offset = 0
        for count in counts:
            if count == 3:
                faces.append(indices[offset : offset + 3])
            elif count > 3:
                for index in range(1, count - 1):
                    faces.append(
                        [indices[offset], indices[offset + index], indices[offset + index + 1]]
                    )
            offset += count
        if faces:
            transform = np.asarray(cache.GetLocalToWorldTransform(prim), dtype=np.float64).T
            homogeneous = np.column_stack((points, np.ones(len(points))))
            world_points = (homogeneous @ transform.T)[:, :3]
            meshes.append(
                trimesh.Trimesh(vertices=world_points, faces=np.asarray(faces), process=False)
            )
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
    return {
        "up_axis": UsdGeom.GetStageUpAxis(stage),
        "meters_per_unit": float(UsdGeom.GetStageMetersPerUnit(stage)),
    }


def _usd_points(mesh):
    bounds = np.asarray(mesh.bounds, dtype=np.float64)
    origin = (bounds[0] + bounds[1]) / 2
    return origin, np.asarray(mesh.vertices - origin, dtype=np.float32)


def discard_collapsed_usd_faces(mesh):
    """Remove only triangles with exactly zero area at USD storage precision."""
    original = len(mesh.faces)
    while len(mesh.faces):
        origin, points = _usd_points(mesh)
        keep = np.empty(len(mesh.faces), dtype=bool)
        for start in range(0, len(keep), 100_000):
            batch = slice(start, start + 100_000)
            a, b, c = (points[mesh.faces[batch]].astype(np.float64) + origin).transpose(1, 0, 2)
            keep[batch] = np.any(np.cross(b - a, c - a) != 0, axis=1)
        if keep.all():
            return original - len(mesh.faces)
        if not keep.any():
            raise ValueError("No triangles survive USD coordinate precision")
        mesh.update_faces(keep)
        mesh.remove_unreferenced_vertices()
        # Removing an extreme vertex can change the local origin used by USD.
    return 0


def _write_usd(mesh: trimesh.Trimesh, target: Path, config: dict) -> None:
    from pxr import Gf, Usd, UsdGeom, Vt

    stage = Usd.Stage.CreateNew(str(target))
    if stage is None:
        raise OSError(f"could not create USD output: {target}")
    up_axis = config["scene"]["up_axis"]
    if up_axis not in {"Y", "Z"}:
        raise ValueError("scene.up_axis for USD output must be Y or Z")
    UsdGeom.SetStageUpAxis(stage, up_axis)
    UsdGeom.SetStageMetersPerUnit(stage, float(config["scene"]["meters_per_unit"]))
    root = UsdGeom.Xform.Define(stage, "/MeshAsset")
    origin, points = _usd_points(mesh)
    root.AddTranslateOp().Set(Gf.Vec3d(*(float(component) for component in origin)))
    stage.SetDefaultPrim(root.GetPrim())
    usd_mesh = UsdGeom.Mesh.Define(stage, "/MeshAsset/Mesh")
    faces = np.asarray(mesh.faces, dtype=np.int32)
    point_array = Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(points))
    face_indices = Vt.IntArray.FromNumpy(np.ascontiguousarray(faces.reshape(-1)))
    usd_mesh.CreatePointsAttr(point_array)
    usd_mesh.CreateFaceVertexCountsAttr(Vt.IntArray(len(faces), 3))
    usd_mesh.CreateFaceVertexIndicesAttr(face_indices)
    usd_mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    usd_mesh.CreateDoubleSidedAttr(True)
    local_bounds = np.stack((points.min(axis=0), points.max(axis=0)))
    extent = Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(local_bounds, dtype=np.float32))
    usd_mesh.CreateExtentAttr(extent)
    srgb = np.asarray(config["pipelines"]["mesh_postprocess"]["appearance"]["color_srgb"])
    color = np.where(srgb <= 0.04045, srgb / 12.92, ((srgb + 0.055) / 1.055) ** 2.4)
    usd_mesh.CreateDisplayColorAttr([Gf.Vec3f(*(float(component) for component in color))])
    stage.GetRootLayer().Save()


def save_mesh(mesh: trimesh.Trimesh, path: str | Path, config: dict) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    extension = target.suffix.lower()
    if extension not in MESH_EXTENSIONS:
        raise ValueError(f"unsupported output extension: {extension}")
    if extension in {".usd", ".usda", ".usdc"}:
        _write_usd(mesh, target, config)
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
    mesh: trimesh.Trimesh, path: str | Path, config: dict, *, overwrite: bool = False
) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(f".{target.stem}.{uuid.uuid4().hex}.tmp{target.suffix}")
    try:
        save_mesh(mesh, temporary, config)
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
