"""Command line entry point for standalone tiled Gaussian depth reconstruction."""

from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

if sys.platform == "linux":
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

from . import __version__
from .config import load_config
from .config import output_up_axis as configured_output_up_axis
from .console import log
from .gaussian_geometry import (
    INPUT_UP_AXES,
    axis_rotation_matrix,
    positive_up_axis,
    up_axis_to_z_matrix,
)
from .meshio import (
    MESH_EXTENSIONS,
    load_mesh,
    paths_alias,
    rotate_mesh_in_place,
    save_mesh_atomic,
    usd_scene_settings,
    validate_report_path,
    write_json_atomic,
)
from .meshops import (
    HOLE_EVIDENCE_TOLERANCE_VOXELS,
    clean_mesh,
    fill_holes,
    flatten_mesh_planes,
    simplify_mesh,
    smooth_mesh,
)
from .plyio import read_gaussian_ply
from .stitched import reconstruct_stitched as reconstruct
from .usdmerge import merge_splat_mesh

# シグネチャはステージごとに異なるため、呼び出し側で選択される。
STAGE_OPERATIONS: dict[str, tuple[str, Callable[..., Any]]] = {
    "clean": ("cleaning", clean_mesh),
    "fill-holes": ("hole_filling", fill_holes),
    "smooth": ("smoothing", smooth_mesh),
    "flatten-planes": ("plane_flattening", flatten_mesh_planes),
    "simplify": ("simplification", simplify_mesh),
}


def _output_path(value: str) -> Path:
    path = Path(value)
    return path if path.suffix else path.with_suffix(".usdc")


def _common_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--config",
        required=True,
        type=Path,
        help="pipeline YAML configuration",
    )
    parser.add_argument(
        "--output",
        required=True,
        type=_output_path,
        help="output mesh path; extension selects format, defaults to .usdc",
    )
    parser.add_argument("--overwrite", action="store_true", help="replace an existing output file")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="gs-tiled-depth",
        description="Build and refine meshes from tiled virtual depth rendered from 3DGS PLY.",
    )
    parser.add_argument("--version", action="version", version=f"gs-tiled-depth {__version__}")
    commands = parser.add_subparsers(dest="command", required=True)

    reconstruct_parser = commands.add_parser(
        "reconstruct", help="reconstruct a mesh from Gaussian PLY"
    )
    reconstruct_parser.add_argument("input", type=Path, help="Graphdeco Gaussian PLY")
    _common_options(reconstruct_parser)
    reconstruct_parser.add_argument(
        "--device", default="cuda:0", help="CUDA device, for example cuda:0"
    )
    reconstruct_parser.add_argument(
        "--work-dir", type=Path, help="checkpoint directory for resumable tile processing"
    )
    reconstruct_parser.add_argument("--report", type=Path, help="write JSON run report")
    reconstruct_parser.add_argument(
        "--profile", action="store_true", help="include detailed process and GPU profiling"
    )

    for name in STAGE_OPERATIONS:
        stage_parser = commands.add_parser(
            name, help=f"run the {name} mesh postprocessing step only"
        )
        stage_parser.add_argument("input", type=Path, help="input mesh file")
        _common_options(stage_parser)
        if name in ("fill-holes", "flatten-planes"):
            stage_parser.add_argument(
                "--source",
                type=Path,
                help=(
                    "Gaussian PLY for gap filling and required when semantic postprocessing "
                    "or stair flattening is enabled"
                    if name == "flatten-planes"
                    else "Gaussian PLY that provides surface evidence for hole filling; "
                    "without it, fills are only guarded against non-manifold edges "
                    "and duplicate faces"
                ),
            )
        if name in ("flatten-planes", "smooth"):
            stage_parser.add_argument(
                "--device",
                default="cuda:0",
                help=(
                    "CUDA device for semantic inference, for example cuda:0"
                    if name == "flatten-planes"
                    else "CUDA device for GPU smoothing, for example cuda:0"
                ),
            )

    merge_parser = commands.add_parser(
        "merge",
        help="combine a Gaussian PLY and a mesh USD file into one self-contained USDC",
    )
    merge_parser.add_argument("input", type=Path, help="Graphdeco Gaussian PLY")
    merge_parser.add_argument("mesh_usd", type=Path, help="mesh .usd, .usda, or .usdc file")
    merge_parser.add_argument(
        "--output",
        required=True,
        type=_output_path,
        help="output .usdc file",
    )
    merge_parser.add_argument(
        "--overwrite", action="store_true", help="replace an existing output file"
    )
    merge_parser.add_argument(
        "--ply-up-axis",
        required=True,
        choices=INPUT_UP_AXES,
        help="up-axis of the input Gaussian PLY (Y, Z, -Y, or -Z; match scene.up_axis)",
    )
    merge_parser.add_argument(
        "--output-up-axis",
        choices=("Y", "Z"),
        default="Z",
        help="up-axis of the merged stage (default: Z, the Isaac Sim convention)",
    )

    shrinkwrap_parser = commands.add_parser(
        "shrinkwrap",
        help="run opt-in bounded local shrinkwrap / watertight reconstruction",
    )
    shrinkwrap_parser.add_argument("input", type=Path, help="input mesh file")
    _common_options(shrinkwrap_parser)
    shrinkwrap_parser.add_argument(
        "--source",
        type=Path,
        help="optional Gaussian PLY providing surface evidence",
    )
    shrinkwrap_parser.add_argument(
        "--region",
        action="append",
        help="explicit ROI box as minx,miny,minz,maxx,maxy,maxz (repeatable)",
    )
    shrinkwrap_parser.add_argument(
        "--component-id",
        type=int,
        action="append",
        help="explicit component ID ordered by descending face count (repeatable)",
    )
    shrinkwrap_parser.add_argument(
        "--method",
        choices=("occupancy_closing", "local_sdf"),
        help="override local_shrinkwrap.method from config",
    )
    shrinkwrap_parser.add_argument(
        "--sign-rule",
        choices=("consensus", "flood_fill", "normal", "raycast"),
        help="override local_shrinkwrap.sign_rule from config",
    )
    shrinkwrap_parser.add_argument(
        "--report",
        type=Path,
        help="write JSON shrinkwrap report",
    )

    validate_parser = commands.add_parser(
        "validate-topology",
        help="validate mesh topology and optionally apply bounded local repairs",
    )
    validate_parser.add_argument("input", type=Path, help="input mesh file")
    validate_parser.add_argument(
        "--config",
        required=True,
        type=Path,
        help="pipeline YAML configuration",
    )
    validate_parser.add_argument(
        "--mode",
        choices=("validate", "repair"),
        help="override topology_validation.mode from config",
    )
    validate_parser.add_argument(
        "--output",
        type=_output_path,
        help="output mesh path (required for repair mode unless only validating)",
    )
    validate_parser.add_argument(
        "--report",
        type=Path,
        help="write JSON topology validation report",
    )
    validate_parser.add_argument(
        "--overwrite",
        action="store_true",
        help="replace an existing output file",
    )
    return parser


def _run_stage(args, config: dict) -> None:
    source = args.input.resolve()
    output = args.output.resolve()
    if paths_alias(source, output):
        raise ValueError("input and output paths must differ")
    if not source.is_file():
        raise FileNotFoundError(source)
    if output.exists() and not args.overwrite:
        raise FileExistsError(f"output exists (pass --overwrite): {output}")
    if output.suffix.lower() not in MESH_EXTENSIONS:
        raise ValueError(f"unsupported output format: {output.suffix}")
    stage_name, operation = STAGE_OPERATIONS[args.command]
    settings = config["pipelines"]["mesh_postprocess"][stage_name]
    semantic_settings = settings.get("semantic", {"enabled": False})
    semantic_enabled = bool(semantic_settings.get("enabled", False))
    stairs_enabled = bool(settings.get("stairs", False))
    stairs_mode = str(settings.get("stairs_mode", "flatten"))
    stair_replace_enabled = stairs_enabled and stairs_mode == "replace"
    if (
        args.command == "flatten-planes"
        and (semantic_enabled or (stairs_enabled and stairs_mode == "flatten"))
        and getattr(args, "source", None) is None
    ):
        raise ValueError(
            "flatten-planes requires --source <gaussian.ply> when "
            "plane_flattening.semantic.enabled or plane_flattening.stairs "
            "(with stairs_mode: flatten) is true"
        )
    usd_metadata = (
        usd_scene_settings(source) if source.suffix.lower() in {".usd", ".usda", ".usdc"} else {}
    )
    mesh_up_axis = str(usd_metadata.get("up_axis", config["scene"]["up_axis"]))
    working_up_axis = positive_up_axis(mesh_up_axis)
    ply_up_axis = str(config["scene"]["up_axis"])
    scene_meters_per_unit = float(
        usd_metadata.get("meters_per_unit", config["scene"]["meters_per_unit"])
    )
    _log(f"[input] loading {source}")
    mesh = load_mesh(source)
    if mesh_up_axis != working_up_axis:
        rotate_mesh_in_place(mesh, axis_rotation_matrix(mesh_up_axis, working_up_axis))
    _log(f"[{stage_name}] started vertices={len(mesh.vertices)} faces={len(mesh.faces)}")
    source_path: Path | None = None
    source_ply_meta: dict[str, Any] | None = None
    if args.command in ("fill-holes", "flatten-planes"):
        evidence = None
        if getattr(args, "source", None) is not None:
            source_path = args.source.resolve()
            if not source_path.is_file():
                raise FileNotFoundError(source_path)
            _log(f"[{stage_name}] loading Gaussian evidence from {source_path}")
            source_ply = read_gaussian_ply(source_path)
            voxel_size = float(config["pipelines"]["reconstruction"]["tsdf"]["voxel_size"])
            evidence_positions = np.asarray(source_ply.positions, dtype=np.float32)
            ply_to_working = axis_rotation_matrix(ply_up_axis, working_up_axis)
            if not np.array_equal(ply_to_working, np.eye(3, dtype=np.float64)):
                evidence_positions = (
                    evidence_positions.astype(np.float64, copy=False) @ ply_to_working.T
                ).astype(np.float32)
            evidence = {
                "positions": evidence_positions,
                "tolerance": HOLE_EVIDENCE_TOLERANCE_VOXELS * voxel_size,
            }
            if args.command == "flatten-planes" and semantic_enabled:
                source_ply_meta = {
                    "minimum": np.asarray(source_ply.minimum, dtype=np.float64).copy(),
                    "maximum": np.asarray(source_ply.maximum, dtype=np.float64).copy(),
                    "source_sha256": source_ply.source_sha256,
                }
            del source_ply
        elif args.command == "fill-holes":
            _log("[hole_filling] no source PLY given: surface evidence checks are skipped")
    if args.command == "fill-holes":
        mesh = operation(mesh, settings, log=_log, evidence=evidence)
    elif args.command == "flatten-planes":
        voxel_size = float(config["pipelines"]["reconstruction"]["tsdf"]["voxel_size"])
        semantic_sidecar = None
        reproject_semantic_labels = None
        if semantic_enabled:
            from .gaussian_geometry import _normalize_scene_bounds
            from .semantic_inference import reproject_semantic_labels, run_semantic_inference

            assert source_path is not None and source_ply_meta is not None
            normalization_center, normalization_scale, _, _ = _normalize_scene_bounds(
                source_ply_meta["minimum"], source_ply_meta["maximum"], ply_up_axis
            )
            working_to_z = up_axis_to_z_matrix(working_up_axis)
            ply_to_z = up_axis_to_z_matrix(ply_up_axis)
            vdepth = config["pipelines"]["reconstruction"]["virtual_depth"]
            semantic_context = {
                "ply_path": source_path,
                "source_sha256": source_ply_meta["source_sha256"],
                "active_indices": None,
                "normalization_center": normalization_center,
                "normalization_scale": normalization_scale,
                "coordinate_transform": working_to_z,
                "ply_coordinate_transform": ply_to_z,
                "up_axis": working_up_axis,
                "ply_up_axis": ply_up_axis,
                "meters_per_unit": scene_meters_per_unit,
                "voxel_size": voxel_size,
                "resolution": list(vdepth["resolution"]),
                "vertical_fov_degrees": float(vdepth["vertical_fov_degrees"]),
                "min_alpha": float(vdepth["min_alpha"]),
                "work_dir": None,
                "source_origin": np.zeros(3, dtype=np.float64),
                "device": args.device,
            }
            del source_ply_meta
            semantic_sidecar = run_semantic_inference(
                mesh, semantic_settings, semantic_context, log=_log
            )
            if stairs_enabled and stairs_mode == "flatten":
                from .stair_flattening import flatten_stairs

                mesh, _ = flatten_stairs(
                    mesh,
                    semantic_sidecar["labels"],
                    semantic_sidecar["confidences"],
                    working_up_axis,
                    log=_log,
                )
        if settings["floor"] or settings["walls"] or settings["ceiling"] or stair_replace_enabled:
            plane_semantic = None
            if semantic_sidecar is not None:
                if len(mesh.faces) == len(semantic_sidecar["labels"]):
                    plane_semantic = semantic_sidecar
                else:
                    assert reproject_semantic_labels is not None
                    plane_semantic = reproject_semantic_labels(
                        semantic_sidecar,
                        mesh,
                        voxel_size,
                        device=args.device,
                        transfer_backend=str(semantic_settings.get("transfer_backend", "auto")),
                        log=_log,
                    )
            mesh = operation(
                mesh,
                settings,
                working_up_axis,
                voxel_size,
                evidence=evidence,
                log=_log,
                semantic_data=plane_semantic,
                semantic_settings=semantic_settings if plane_semantic is not None else None,
            )
    elif args.command == "simplify":
        output.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(
            prefix=f".{output.name}.scratch-", dir=output.parent
        ) as scratch_dir:
            mesh = operation(
                mesh,
                settings,
                scratch_dir=scratch_dir,
                log=_log,
                meters_per_unit=scene_meters_per_unit,
                up_axis=working_up_axis,
                voxel_size=float(config["pipelines"]["reconstruction"]["tsdf"]["voxel_size"]),
            )
    elif args.command == "smooth":
        mesh = operation(mesh, settings, device=args.device, log=_log)
    else:
        mesh = operation(mesh, settings)
    _log(f"[{stage_name}] completed vertices={len(mesh.vertices)} faces={len(mesh.faces)}")
    save_config = config
    output_is_usd = output.suffix.lower() in {".usd", ".usda", ".usdc"}
    target_up_axis: str | None = None
    if output_is_usd:
        if "up_axis" in usd_metadata:
            target_up_axis = str(usd_metadata["up_axis"])
        elif mesh_up_axis in {"Y", "Z"}:
            target_up_axis = mesh_up_axis
        else:
            target_up_axis = configured_output_up_axis(config)
        rotate_mesh_in_place(mesh, axis_rotation_matrix(working_up_axis, target_up_axis))
        if usd_metadata:
            save_config = copy.deepcopy(config)
            save_config["scene"].update(usd_metadata)
    elif mesh_up_axis != working_up_axis:
        rotate_mesh_in_place(mesh, axis_rotation_matrix(working_up_axis, mesh_up_axis))
    _log(f"[output] writing {output}")
    save_mesh_atomic(mesh, output, save_config, overwrite=args.overwrite, up_axis=target_up_axis)
    _log(f"[done] {output}")


def _parse_region_arg(spec: str) -> dict[str, list[float]]:
    parts = [p.strip() for p in spec.split(",")]
    if len(parts) != 6:
        raise ValueError(f"--region must be minx,miny,minz,maxx,maxy,maxz (got {spec!r})")
    vals = [float(p) for p in parts]
    lo, hi = vals[:3], vals[3:]
    for axis in range(3):
        if lo[axis] >= hi[axis]:
            raise ValueError(f"--region min[{axis}] must be < max[{axis}] (got {spec!r})")
    return {"min": lo, "max": hi}


def _run_shrinkwrap(args, config: dict) -> None:
    from .local_shrinkwrap import shrinkwrap_mesh

    source = args.input.resolve()
    output = args.output.resolve()
    if paths_alias(source, output):
        raise ValueError("input and output paths must differ")
    source_ply_path = getattr(args, "source", None)
    validate_report_path(args.report, (source, output, source_ply_path))
    if not source.is_file():
        raise FileNotFoundError(source)
    if output.exists() and not args.overwrite:
        raise FileExistsError(f"output exists (pass --overwrite): {output}")
    if output.suffix.lower() not in MESH_EXTENSIONS:
        raise ValueError(f"unsupported output format: {output.suffix}")

    settings = copy.deepcopy(config["pipelines"]["mesh_postprocess"]["local_shrinkwrap"])
    settings["enabled"] = True
    if args.method is not None:
        settings["method"] = args.method
    if args.sign_rule is not None:
        settings["sign_rule"] = args.sign_rule
    if args.region:
        settings["regions"] = [_parse_region_arg(r) for r in args.region]
        settings["auto_propose_candidates"] = False
    if args.component_id:
        settings["component_ids"] = [int(c) for c in args.component_id]
        if not args.region:
            settings["auto_propose_candidates"] = False

    usd_metadata = (
        usd_scene_settings(source) if source.suffix.lower() in {".usd", ".usda", ".usdc"} else {}
    )
    mesh_up_axis = str(usd_metadata.get("up_axis", config["scene"]["up_axis"]))
    working_up_axis = positive_up_axis(mesh_up_axis)
    ply_up_axis = str(config["scene"]["up_axis"])
    voxel_size = float(config["pipelines"]["reconstruction"]["tsdf"]["voxel_size"])
    evidence = None
    if getattr(args, "source", None) is not None:
        source_path = args.source.resolve()
        if not source_path.is_file():
            raise FileNotFoundError(source_path)
        _log(f"[local_shrinkwrap] loading Gaussian evidence from {source_path}")
        source_ply = read_gaussian_ply(source_path)
        evidence_positions = np.asarray(source_ply.positions, dtype=np.float32)
        ply_to_working = axis_rotation_matrix(ply_up_axis, working_up_axis)
        if not np.array_equal(ply_to_working, np.eye(3, dtype=np.float64)):
            evidence_positions = (
                evidence_positions.astype(np.float64, copy=False) @ ply_to_working.T
            ).astype(np.float32)
        evidence = {
            "positions": evidence_positions,
            "tolerance": HOLE_EVIDENCE_TOLERANCE_VOXELS * voxel_size,
        }
        del source_ply

    _log(f"[input] loading {source}")
    mesh = load_mesh(source)
    if mesh_up_axis != working_up_axis:
        rotate_mesh_in_place(mesh, axis_rotation_matrix(mesh_up_axis, working_up_axis))
    metrics: dict[str, Any] = {}
    result = shrinkwrap_mesh(
        mesh,
        settings,
        voxel_size=voxel_size,
        evidence=evidence,
        log=_log,
        metrics=metrics,
    )
    save_config = config
    output_is_usd = output.suffix.lower() in {".usd", ".usda", ".usdc"}
    target_up_axis: str | None = None
    if output_is_usd:
        if "up_axis" in usd_metadata:
            target_up_axis = str(usd_metadata["up_axis"])
        elif mesh_up_axis in {"Y", "Z"}:
            target_up_axis = mesh_up_axis
        else:
            target_up_axis = configured_output_up_axis(config)
        rotate_mesh_in_place(result, axis_rotation_matrix(working_up_axis, target_up_axis))
        if usd_metadata:
            save_config = copy.deepcopy(config)
            save_config["scene"].update(usd_metadata)
    elif mesh_up_axis != working_up_axis:
        rotate_mesh_in_place(result, axis_rotation_matrix(working_up_axis, mesh_up_axis))
    _log(f"[output] writing {output}")
    save_mesh_atomic(result, output, save_config, overwrite=args.overwrite, up_axis=target_up_axis)
    if args.report is not None:
        write_json_atomic(args.report, metrics)
        _log(f"[report] wrote {args.report}")
    else:
        print(json.dumps(metrics, indent=2, ensure_ascii=False))
    _log("[done] shrinkwrap")


def _run_validate_topology(args, config: dict) -> None:
    from .mesh_repair import repair_mesh_topology

    source = args.input.resolve()
    if not source.is_file():
        raise FileNotFoundError(source)
    settings = copy.deepcopy(config["pipelines"]["mesh_postprocess"]["topology_validation"])
    if args.mode is not None:
        settings["mode"] = args.mode
    mode = str(settings["mode"])
    output = args.output.resolve() if args.output is not None else None
    validate_report_path(args.report, (source, output))
    if mode == "repair" and output is None:
        raise ValueError("validate-topology requires --output when mode is repair")
    if output is not None:
        if paths_alias(source, output):
            raise ValueError("input and output paths must differ")
        if output.exists() and not args.overwrite:
            raise FileExistsError(f"output exists (pass --overwrite): {output}")
        if output.suffix.lower() not in MESH_EXTENSIONS:
            raise ValueError(f"unsupported output format: {output.suffix}")

    usd_metadata = (
        usd_scene_settings(source) if source.suffix.lower() in {".usd", ".usda", ".usdc"} else {}
    )
    mesh_up_axis = str(usd_metadata.get("up_axis", config["scene"]["up_axis"]))
    working_up_axis = positive_up_axis(mesh_up_axis)
    voxel_size = float(config["pipelines"]["reconstruction"]["tsdf"]["voxel_size"])
    _log(f"[input] loading {source}")
    mesh = load_mesh(source)
    if mesh_up_axis != working_up_axis:
        rotate_mesh_in_place(mesh, axis_rotation_matrix(mesh_up_axis, working_up_axis))
    metrics: dict[str, Any] = {}
    result = repair_mesh_topology(
        mesh,
        settings,
        voxel_size=voxel_size,
        log=_log,
        metrics=metrics,
    )
    if output is not None:
        save_config = config
        output_is_usd = output.suffix.lower() in {".usd", ".usda", ".usdc"}
        target_up_axis: str | None = None
        if output_is_usd:
            if "up_axis" in usd_metadata:
                target_up_axis = str(usd_metadata["up_axis"])
            elif mesh_up_axis in {"Y", "Z"}:
                target_up_axis = mesh_up_axis
            else:
                target_up_axis = configured_output_up_axis(config)
            rotate_mesh_in_place(result, axis_rotation_matrix(working_up_axis, target_up_axis))
            if usd_metadata:
                save_config = copy.deepcopy(config)
                save_config["scene"].update(usd_metadata)
        elif mesh_up_axis != working_up_axis:
            rotate_mesh_in_place(result, axis_rotation_matrix(working_up_axis, mesh_up_axis))
        _log(f"[output] writing {output}")
        save_mesh_atomic(
            result, output, save_config, overwrite=args.overwrite, up_axis=target_up_axis
        )
        if settings.get("validate_usd_readback") and output_is_usd:
            from .mesh_validation import validate_usd_readback

            assert target_up_axis is not None
            metrics["usd_readback_validation"] = validate_usd_readback(
                output,
                result,
                voxel_size=voxel_size,
                settings=settings,
                expected_up_axis=target_up_axis,
                expected_meters_per_unit=float(save_config["scene"]["meters_per_unit"]),
            )
            if not metrics["usd_readback_validation"]["passed"]:
                _log(
                    "[topology_validation] warning: USD readback validation failed: "
                    f"checks={metrics['usd_readback_validation']['failed_checks']} "
                    f"regressions={metrics['usd_readback_validation']['topology_regressions']}"
                )
    if args.report is not None:
        write_json_atomic(args.report, metrics)
        _log(f"[report] wrote {args.report}")
    else:
        print(json.dumps(metrics, indent=2, ensure_ascii=False))
    _log("[done] validate-topology")


def _log(message: str) -> None:
    log(message)


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "merge":
            _log(f"[input] splat={args.input} mesh={args.mesh_usd}")
            output = merge_splat_mesh(
                args.input,
                args.mesh_usd,
                args.output,
                ply_up_axis=args.ply_up_axis,
                output_up_axis=args.output_up_axis,
                overwrite=args.overwrite,
            )
            _log(f"[done] {output}")
            return 0
        config = load_config(args.config)
        if args.command == "reconstruct":
            reconstruct(
                args.input,
                args.output,
                config,
                device_name=args.device,
                work_dir=args.work_dir,
                report_path=args.report,
                overwrite=args.overwrite,
                profile=args.profile,
            )
        elif args.command == "shrinkwrap":
            _run_shrinkwrap(args, config)
        elif args.command == "validate-topology":
            _run_validate_topology(args, config)
        else:
            _run_stage(args, config)
    except (ValueError, FileNotFoundError, FileExistsError, OSError, RuntimeError) as exc:
        log(f"error: {exc}", stream=sys.stderr)
        return 2
    return 0
