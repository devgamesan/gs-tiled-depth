"""Run a fresh, fixed-tile diagnostic matrix on real Gaussian input."""

import argparse
import hashlib
import json
import subprocess
import sys
from copy import deepcopy
from pathlib import Path

import yaml

from gs_tiled_depth.config import load_config
from gs_tiled_depth.meshio import load_mesh, mesh_from_arrays
from gs_tiled_depth.profiling import RunProfiler
from gs_tiled_depth.stitched import _reconstruct_stitched

CASES = (
    "baseline",
    "tile",
    "final",
    "both",
    "cleaning",
    "hole_filling",
    "smoothing",
    "plane_flattening",
    "production",
)


def settings(sample, case):
    config = deepcopy(sample)
    pipeline = config["pipelines"]
    reconstruction = pipeline["reconstruction"]
    post = pipeline["mesh_postprocess"]
    if case != "production":
        reconstruction["tile_simplification"]["enabled"] = case in ("tile", "both")
        for name in ("cleaning", "hole_filling", "smoothing"):
            post[name]["enabled"] = case == name
        post["simplification"]["enabled"] = case in ("final", "both")
        post["plane_flattening"] = {
            name: case == "plane_flattening" and name != "merge"
            for name in ("floor", "walls", "ceiling", "merge")
        }
    return config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("sample", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--tile", action="append", required=True, help="Comma-separated grid indices"
    )
    parser.add_argument("--case", choices=CASES, action="append")
    args = parser.parse_args()
    tiles = [tuple(map(int, key.split(","))) for key in args.tile]
    sample = load_config(args.sample)
    reconstruction = sample["pipelines"]["reconstruction"]
    if (
        reconstruction["tsdf"]["backend"] != "open3d_scalable"
        or "tile_simplification" not in reconstruction
    ):
        parser.error("Use a scalable tile simplification sample")
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    for case in args.case or CASES:
        root = args.output / case
        root.mkdir(parents=True)
        config_path = root / "config.yaml"
        config_path.write_text(yaml.safe_dump(settings(sample, case)))
        config = load_config(config_path)
        output = root / "mesh.usdc"
        stages = {}

        def capture(stage, key, vertices, faces, root=root, stages=stages):
            suffix = "" if key is None else "_" + "_".join(map(str, key))
            path = root / f"{stage}{suffix}.ply"
            if len(faces):
                mesh_from_arrays(vertices, faces).export(path)
            stages.setdefault(stage, []).append(
                {"file": path.name if len(faces) else None, "faces": len(faces), "tile": key}
            )

        with RunProfiler(output) as profiler:
            report = _reconstruct_stitched(
                args.input,
                output,
                config,
                "cuda:0",
                root / "work",
                None,
                False,
                profiler,
                selected_tiles=tiles,
                capture=capture,
            )
        exported = load_mesh(output)
        stages["export"] = [{"file": output.name, "faces": len(exported.faces), "tile": None}]
        report.update(
            stages=stages,
            commit=commit,
            command=sys.argv,
            config_sha256=hashlib.sha256(config_path.read_bytes()).hexdigest(),
        )
        (root / "report.json").write_text(json.dumps(report, indent=2))
        print(f"Completed {case}", flush=True)


if __name__ == "__main__":
    main()
