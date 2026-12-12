"""Command line entry point for standalone tiled Gaussian depth reconstruction."""

from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

from . import __version__
from .config import load_config
from .console import log
from .meshio import MESH_EXTENSIONS, load_mesh, save_mesh_atomic, usd_scene_settings
from .meshops import clean_mesh, fill_holes, flatten_mesh_planes, simplify_mesh, smooth_mesh
from .stitched import reconstruct_stitched as reconstruct
from .usdmerge import merge_splat_mesh

STAGE_OPERATIONS = {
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
        "--simplification-candidate-output",
        type=_output_path,
        help="also save the configured target-face simplification candidate and its quality report",
    )
    reconstruct_parser.add_argument(
        "--profile", action="store_true", help="include detailed process and GPU profiling"
    )

    for name in STAGE_OPERATIONS:
        stage_parser = commands.add_parser(
            name, help=f"run the {name} mesh postprocessing step only"
        )
        stage_parser.add_argument("input", type=Path, help="input mesh file")
        _common_options(stage_parser)
        if name == "simplify":
            stage_parser.add_argument(
                "--simplification-candidate-output",
                type=_output_path,
                help="save the configured target-face candidate and its quality report",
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
    candidate_output = getattr(args, "simplification_candidate_output", None)
    quality_report_path = None
    if candidate_output is not None:
        candidate_output = candidate_output.resolve()
        quality_report_path = candidate_output.with_suffix(".quality.json")
        if args.command != "simplify":
            raise ValueError("simplification candidate output is available only for simplify")
        if not config["pipelines"]["mesh_postprocess"]["simplification"]["enabled"]:
            raise ValueError("simplification candidate output requires simplification.enabled")
        if candidate_output.suffix.lower() not in MESH_EXTENSIONS:
            raise ValueError(f"unsupported candidate output format: {candidate_output.suffix}")
        if candidate_output in {source, output} or quality_report_path in {source, output}:
            raise ValueError(
                "candidate output and its quality report must differ from input/output"
            )
        for path in (candidate_output, quality_report_path):
            if path.exists() and not args.overwrite:
                raise FileExistsError(f"output exists (pass --overwrite): {path}")
    _log(f"[input] {source}")
    mesh = load_mesh(source)
    stage_name, operation = STAGE_OPERATIONS[args.command]
    settings = config["pipelines"]["mesh_postprocess"][stage_name]
    _log(f"[{stage_name}] started vertices={len(mesh.vertices)} faces={len(mesh.faces)}")
    if args.command == "fill-holes":
        mesh = operation(mesh, settings, log=_log)
    elif args.command == "flatten-planes":
        metrics = {}
        tsdf_settings = config["pipelines"]["reconstruction"]["tsdf"]
        mesh = operation(
            mesh,
            settings,
            usd_scene_settings(source)["up_axis"]
            if source.suffix.lower() in {".usd", ".usda", ".usdc"}
            else config["scene"]["up_axis"],
            tsdf_settings["voxel_size"],
            log=_log,
            metrics=metrics,
        )
        _log(f"[plane_flattening] metrics={json.dumps(metrics, sort_keys=True)}")
    elif args.command == "simplify":
        output.parent.mkdir(parents=True, exist_ok=True)
        quality_report = {}
        target_candidate_report = {}

        def save_candidate(candidate, candidate_metrics):
            target_candidate_report.update(candidate_metrics)
            candidate_output.parent.mkdir(parents=True, exist_ok=True)
            save_mesh_atomic(candidate, candidate_output, config, overwrite=args.overwrite)
            _log(f"[simplification] target candidate saved: {candidate_output}")

        mesh = operation(
            mesh,
            settings,
            voxel_size=config["pipelines"]["reconstruction"]["tsdf"]["voxel_size"],
            candidate_callback=save_candidate if candidate_output is not None else None,
            quality_report=quality_report,
            log=_log,
        )
        if quality_report_path is not None:
            quality_report_path.write_text(
                json.dumps(
                    {
                        "candidate": str(candidate_output),
                        "target_candidate": target_candidate_report,
                        "quality_decision": quality_report,
                    },
                    indent=2,
                    ensure_ascii=False,
                )
                + "\n",
                encoding="utf-8",
            )
            _log(f"[simplification] quality report saved: {quality_report_path}")
    else:
        mesh = operation(mesh, settings)
    _log(f"[{stage_name}] completed vertices={len(mesh.vertices)} faces={len(mesh.faces)}")
    save_config = config
    if source.suffix.lower() in {".usd", ".usda", ".usdc"} and output.suffix.lower() in {
        ".usd",
        ".usda",
        ".usdc",
    }:
        save_config = copy.deepcopy(config)
        save_config["scene"].update(usd_scene_settings(source))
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
                simplification_candidate_path=args.simplification_candidate_output,
            )
            if args.report is None:
                _log(json.dumps(result, ensure_ascii=False, indent=2))
        else:
            _run_stage(args, config)
    except (ValueError, FileNotFoundError, FileExistsError, OSError, RuntimeError) as exc:
        log(f"error: {exc}", stream=sys.stderr)
        return 2
    return 0
