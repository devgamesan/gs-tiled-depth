"""Merge a Gaussian PLY and a mesh USD file into one self-contained USDC."""

from __future__ import annotations

import os
import tempfile
import uuid
from pathlib import Path

from .gaussian_geometry import INPUT_UP_AXES, OUTPUT_UP_AXES, axis_rotation_x_degrees

_MESH_USD_EXTENSIONS = {".usd", ".usda", ".usdc"}


def _open_stage(Usd, path: Path):
    stage = Usd.Stage.Open(str(path))
    if stage is None:
        raise ValueError(f"cannot open USD file: {path}")
    return stage


def _default_prim(stage, path: Path):
    prim = stage.GetDefaultPrim()
    if prim and prim.IsValid():
        return prim

    root_prims = list(stage.GetPseudoRoot().GetChildren())
    if len(root_prims) == 1:
        return root_prims[0]
    raise ValueError(
        f"USD stage has no default prim and does not contain exactly one root prim: {path}"
    )


def _add_reference(stage, Sdf, source_stage, source_path: Path, target_path: str) -> None:
    source_prim = _default_prim(source_stage, source_path)
    target_prim = stage.OverridePrim(target_path)
    reference = Sdf.Reference(str(source_path.resolve()), source_prim.GetPath())
    if not target_prim.GetReferences().AddReference(reference):
        raise RuntimeError(f"could not add USD reference: {source_path}")


def _stage_scene_settings(mesh_stage, path: Path) -> tuple[str, float]:
    """Read the up axis and unit scale authored on a mesh USD stage.

    USD falls back silently (Y up axis, 0.01 meters per unit) when the metadata
    is absent, which would rotate a merged scene by accident, so unauthored
    values are rejected instead of guessed.
    """
    from pxr import UsdGeom

    pseudo_root = mesh_stage.GetPseudoRoot()
    for field in ("upAxis", "metersPerUnit"):
        if not pseudo_root.HasAuthoredMetadata(field):
            raise ValueError(f"mesh USD stage metadata is missing {field}: {path}")
    up_axis = str(UsdGeom.GetStageUpAxis(mesh_stage))
    if up_axis not in {"Y", "Z"}:
        raise ValueError(f"mesh USD up axis must be Y or Z, got {up_axis!r}: {path}")
    meters_per_unit = float(UsdGeom.GetStageMetersPerUnit(mesh_stage))
    return up_axis, meters_per_unit


def _validate_mesh_source(Usd, UsdGeom, mesh_stage, mesh_path: Path) -> None:
    """Confirm the selected mesh subtree contains at least one UsdGeom.Mesh."""
    source_prim = _default_prim(mesh_stage, mesh_path)
    for prim in Usd.PrimRange(source_prim):
        if prim.IsA(UsdGeom.Mesh):
            return
    raise ValueError(
        f"selected mesh USD prim {source_prim.GetPath()} contains no UsdGeom.Mesh: {mesh_path}"
    )


def merge_splat_mesh(
    ply_path: str | Path,
    mesh_path: str | Path,
    output_path: str | Path,
    *,
    ply_up_axis: str,
    output_up_axis: str = "Z",
    overwrite: bool = False,
) -> Path:
    """Combine a 3DGS PLY and a mesh USD file into one flattened USDC.

    The mesh up axis and unit scale are read from the mesh USD stage metadata.
    The Gaussian PLY is rotated from ``ply_up_axis`` into the mesh frame on
    ``/World/GaussianSplats`` so positions, orientations, and spherical
    harmonics stay aligned. When ``output_up_axis`` differs from the mesh up
    axis, the merged content is rotated around X on ``/World``. The flattened
    output contains ``/World/GaussianSplats`` and ``/World/Mesh`` and does not
    depend on the input files after it has been written. Returns the resolved
    output path.
    """
    from pxr import Sdf, Usd, UsdGeom

    ply_path = Path(ply_path).expanduser().resolve()
    mesh_path = Path(mesh_path).expanduser().resolve()
    output_path = Path(output_path).expanduser().resolve()

    if not ply_path.is_file():
        raise FileNotFoundError(f"Gaussian PLY not found: {ply_path}")
    if ply_path.suffix.lower() != ".ply":
        raise ValueError(f"Gaussian input must have a .ply extension: {ply_path}")
    if not mesh_path.is_file():
        raise FileNotFoundError(f"mesh USD not found: {mesh_path}")
    if mesh_path.suffix.lower() not in _MESH_USD_EXTENSIONS:
        raise ValueError(f"mesh input must have a .usd, .usda, or .usdc extension: {mesh_path}")
    if output_path.suffix.lower() != ".usdc":
        raise ValueError(f"output must have a .usdc extension: {output_path}")
    if output_path in {ply_path, mesh_path}:
        raise ValueError("output path must differ from both input paths")
    if ply_up_axis not in INPUT_UP_AXES:
        raise ValueError(f"PLY up axis must be Y, Z, -Y, or -Z, got {ply_up_axis!r}")
    if output_up_axis not in OUTPUT_UP_AXES:
        raise ValueError(f"output up axis must be Y or Z, got {output_up_axis!r}")
    if output_path.exists() and not overwrite:
        raise FileExistsError(f"output exists (pass --overwrite): {output_path}")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    mesh_stage = _open_stage(Usd, mesh_path)
    mesh_up_axis, meters_per_unit = _stage_scene_settings(mesh_stage, mesh_path)
    _validate_mesh_source(Usd, UsdGeom, mesh_stage, mesh_path)
    splat_to_mesh_rx = axis_rotation_x_degrees(ply_up_axis, mesh_up_axis)
    mesh_to_output_rx = axis_rotation_x_degrees(mesh_up_axis, output_up_axis)

    with tempfile.TemporaryDirectory(prefix="merge-3dgs-") as temp_dir:
        splat_path = Path(temp_dir) / "gaussian_splats.usdc"
        try:
            from usd_convert_gsplat import convertPlyUSD
        except ImportError as exc:
            raise RuntimeError(
                "usd-convert-gsplat is unavailable; "
                "reinstall the environment with 'uv sync --locked'"
            ) from exc
        convertPlyUSD(
            str(ply_path),
            str(splat_path),
            prim_name="GaussianSplats",
            up_axis=mesh_up_axis,
            rotation_degrees=(splat_to_mesh_rx, 0.0, 0.0),
        )

        splat_stage = _open_stage(Usd, splat_path)
        combined_stage = Usd.Stage.CreateInMemory()
        if combined_stage is None:
            raise RuntimeError("could not create an in-memory USD stage")

        output_axis_token = UsdGeom.Tokens.y if output_up_axis == "Y" else UsdGeom.Tokens.z
        UsdGeom.SetStageUpAxis(combined_stage, output_axis_token)
        UsdGeom.SetStageMetersPerUnit(combined_stage, meters_per_unit)
        world = UsdGeom.Xform.Define(combined_stage, "/World")
        if mesh_to_output_rx != 0.0:
            world.AddRotateXOp().Set(mesh_to_output_rx)
        combined_stage.SetDefaultPrim(world.GetPrim())

        _add_reference(combined_stage, Sdf, mesh_stage, mesh_path, "/World/Mesh")
        _add_reference(combined_stage, Sdf, splat_stage, splat_path, "/World/GaussianSplats")

        flattened_layer = combined_stage.Flatten()
        temporary_output = output_path.with_name(f".{output_path.stem}.{uuid.uuid4().hex}.tmp.usdc")
        try:
            if not flattened_layer.Export(str(temporary_output)):
                raise OSError(f"could not write combined USD file: {temporary_output}")
            if overwrite:
                os.replace(temporary_output, output_path)
            else:
                # Creating a hard link fails atomically if another process created
                # the destination after the initial existence check.
                os.link(temporary_output, output_path)
        finally:
            temporary_output.unlink(missing_ok=True)
    return output_path
