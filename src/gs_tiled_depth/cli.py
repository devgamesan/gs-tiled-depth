"""Command line entry point for standalone tiled Gaussian depth reconstruction."""

from __future__ import annotations

import argparse
import copy
import json
import sys
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from . import __version__
from .config import load_config
from .console import log
from .meshio import MESH_EXTENSIONS, load_mesh, save_mesh_atomic, usd_scene_settings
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
        if name == "flatten-planes":
            stage_parser.add_argument(
                "--device",
                default="cuda:0",
                help="CUDA device for semantic inference, for example cuda:0",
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
        "--output-up-axis",
        choices=("Y", "Z"),
        default="Z",
        help="up-axis of the merged stage (default: Z, the Isaac Sim convention)",
    )
    return parser


def _run_stage(args, config: dict) -> None:
    source = args.input.resolve()
    output = args.output.resolve()
    if source == output:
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
    if (
        args.command == "flatten-planes"
        and (semantic_enabled or stairs_enabled)
        and getattr(args, "source", None) is None
    ):
        raise ValueError(
            "flatten-planes requires --source <gaussian.ply> when "
            "plane_flattening.semantic.enabled or plane_flattening.stairs is true"
        )
    usd_metadata = (
        usd_scene_settings(source) if source.suffix.lower() in {".usd", ".usda", ".usdc"} else {}
    )
    scene_up_axis = str(usd_metadata.get("up_axis", config["scene"]["up_axis"]))
    scene_meters_per_unit = float(
        usd_metadata.get("meters_per_unit", config["scene"]["meters_per_unit"])
    )
    _log(f"[input] {source}")
    mesh = load_mesh(source)
    _log(f"[{stage_name}] started vertices={len(mesh.vertices)} faces={len(mesh.faces)}")
    source_path: Path | None = None
    source_ply = None
    if args.command in ("fill-holes", "flatten-planes"):
        metrics = {}
        evidence = None
        if getattr(args, "source", None) is not None:
            source_path = args.source.resolve()
            if not source_path.is_file():
                raise FileNotFoundError(source_path)
            source_ply = read_gaussian_ply(source_path)
            voxel_size = float(config["pipelines"]["reconstruction"]["tsdf"]["voxel_size"])
            evidence = {
                "positions": np.asarray(source_ply.positions, dtype=np.float32),
                "tolerance": HOLE_EVIDENCE_TOLERANCE_VOXELS * voxel_size,
            }
            _log(
                f"[{stage_name}] evidence source={source_path} tolerance={evidence['tolerance']:.6g}"
            )
        elif args.command == "fill-holes":
            _log("[hole_filling] no source PLY given: surface evidence checks are skipped")
    if args.command == "fill-holes":
        mesh = operation(mesh, settings, log=_log, evidence=evidence, metrics=metrics)
        _log(f"[hole_filling] metrics={json.dumps(metrics, sort_keys=True)}")
    elif args.command == "flatten-planes":
        voxel_size = float(config["pipelines"]["reconstruction"]["tsdf"]["voxel_size"])
        semantic_sidecar = None
        reproject_semantic_labels = None
        if semantic_enabled:
            from .gaussian_geometry import _UP_Y_TO_Z, _normalize_scene_bounds
            from .semantic_inference import reproject_semantic_labels, run_semantic_inference

            assert source_path is not None and source_ply is not None
            normalization_center, normalization_scale, _, _ = _normalize_scene_bounds(
                source_ply.minimum, source_ply.maximum, scene_up_axis
            )
            coordinate_transform = _UP_Y_TO_Z if scene_up_axis == "Y" else np.eye(3)
            vdepth = config["pipelines"]["reconstruction"]["virtual_depth"]
            semantic_context = {
                "ply_path": source_path,
                "source_sha256": source_ply.source_sha256,
                "active_indices": None,
                "normalization_center": normalization_center,
                "normalization_scale": normalization_scale,
                "coordinate_transform": coordinate_transform,
                "up_axis": scene_up_axis,
                "meters_per_unit": scene_meters_per_unit,
                "voxel_size": voxel_size,
                "resolution": list(vdepth["resolution"]),
                "vertical_fov_degrees": float(vdepth["vertical_fov_degrees"]),
                "min_alpha": float(vdepth["min_alpha"]),
                "work_dir": None,
                "source_origin": np.zeros(3, dtype=np.float64),
                "device": args.device,
            }
            semantic_sidecar = run_semantic_inference(
                mesh, semantic_settings, semantic_context, log=_log
            )
            semantic_metrics = {
                "model": semantic_sidecar.get("model"),
                "commit": semantic_sidecar.get("commit"),
                "camera_count": semantic_sidecar.get("camera_count"),
                "inference_seconds": semantic_sidecar.get("inference_seconds"),
                "cache_reused": bool(semantic_sidecar.get("cache_reused", False)),
            }
            _log(f"[semantic] metrics={json.dumps(semantic_metrics, sort_keys=True)}")
            if stairs_enabled:
                from .stair_flattening import flatten_stairs

                stair_metrics: dict[str, Any] = {}
                mesh, _ = flatten_stairs(
                    mesh,
                    semantic_sidecar["labels"],
                    semantic_sidecar["confidences"],
                    scene_up_axis,
                    log=_log,
                    metrics=stair_metrics,
                )
                _log(f"[stair_flattening] metrics={json.dumps(stair_metrics, sort_keys=True)}")
        if settings["floor"] or settings["walls"] or settings["ceiling"]:
            plane_semantic = None
            if semantic_sidecar is not None:
                if len(mesh.faces) == len(semantic_sidecar["labels"]):
                    plane_semantic = semantic_sidecar
                else:
                    assert reproject_semantic_labels is not None
                    plane_semantic = reproject_semantic_labels(semantic_sidecar, mesh, voxel_size)
            mesh = operation(
                mesh,
                settings,
                scene_up_axis,
                voxel_size,
                evidence=evidence,
                log=_log,
                metrics=metrics,
                semantic_data=plane_semantic,
                semantic_settings=semantic_settings if plane_semantic is not None else None,
            )
            _log(f"[plane_flattening] metrics={json.dumps(metrics, sort_keys=True)}")
    elif args.command == "simplify":
        output.parent.mkdir(parents=True, exist_ok=True)
        metrics = {}
        with tempfile.TemporaryDirectory(
            prefix=f".{output.name}.scratch-", dir=output.parent
        ) as scratch_dir:
            mesh = operation(mesh, settings, scratch_dir=scratch_dir, log=_log, metrics=metrics)
        _log(f"[simplification] metrics={json.dumps(metrics, sort_keys=True)}")
    else:
        mesh = operation(mesh, settings)
    _log(f"[{stage_name}] completed vertices={len(mesh.vertices)} faces={len(mesh.faces)}")
    save_config = config
    if usd_metadata and output.suffix.lower() in {".usd", ".usda", ".usdc"}:
        save_config = copy.deepcopy(config)
        save_config["scene"].update(usd_metadata)
    save_mesh_atomic(mesh, output, save_config, overwrite=args.overwrite)
    _log(f"[done] {output}")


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
                output_up_axis=args.output_up_axis,
                overwrite=args.overwrite,
            )
            _log(f"[done] {output}")
            return 0
        config = load_config(args.config)
        if args.command == "reconstruct":
            result = reconstruct(
                args.input,
                args.output,
                config,
                device_name=args.device,
                work_dir=args.work_dir,
                report_path=args.report,
                overwrite=args.overwrite,
                profile=args.profile,
            )
            if args.report is None:
                _log(json.dumps(result, ensure_ascii=False, indent=2))
        else:
            _run_stage(args, config)
    except (ValueError, FileNotFoundError, FileExistsError, OSError, RuntimeError) as exc:
        log(f"error: {exc}", stream=sys.stderr)
        return 2
    return 0
