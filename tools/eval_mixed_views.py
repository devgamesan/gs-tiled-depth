"""Compare mixed and orbit camera layouts with 48 median depth views at 90 degrees."""

import argparse
import json
from functools import partial
from pathlib import Path
from unittest.mock import patch

import numpy as np
import yaml
from scipy.spatial import cKDTree

from gs_tiled_depth import tile_render
from gs_tiled_depth.config import load_config
from gs_tiled_depth.stitched import reconstruct_stitched
from gs_tiled_depth.virtual_depth import _camera_matrices, _tile_cameras


def mixed_cameras(points, lower, upper, views, *args, tiling):
    cameras, focal, _, far = _tile_cameras(points, lower, upper, views // 2, *args)
    if len(lower) == 2:
        scale = (upper[0] - lower[0]) / tiling["tile_size"]
        bottom, top = np.percentile(points[:, 2], [2, 98])
        lower = np.r_[lower, bottom]
        upper = np.r_[upper, max(top, bottom + 3 * scale)]
    else:
        scale = (upper[2] - lower[2]) / tiling["vertical_tile_size"]

    # Pick the largest clearance in each search region independently per tile.
    rng = np.random.default_rng(156)
    tree = cKDTree(points)
    regions = [(0.35, 0.35, 0.42), (0.65, 0.65, 0.6), (0.35, 0.65, 0.6), (0.65, 0.35, 0.42)]
    for region in regions:
        offsets = rng.uniform(-0.12, 0.12, (1000, 3))
        candidates = lower + (offsets + region) * (upper - lower)
        distances, _ = tree.query(candidates)
        position = candidates[distances.argmax()]
        for direction in np.r_[np.eye(3), -np.eye(3)]:
            cameras.append(_camera_matrices(position, position + direction))
    # The renderer shares a single near plane across both camera groups.
    return cameras, focal, 0.05 * scale, far


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="Gaussian PLY")
    parser.add_argument("config", type=Path, help="Pipeline YAML")
    parser.add_argument("output_dir", type=Path, help="New directory for one independent run")
    parser.add_argument("--layout", choices=("mixed", "orbit"), required=True)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    config = load_config(args.config)
    reconstruction = config["pipelines"]["reconstruction"]
    reconstruction["virtual_depth"].update(
        views=48, method="median", vertical_fov_degrees=90, save_maps=False
    )
    output = args.output_dir
    # Layout is absent from production checkpoint keys. Never resume these runs.
    try:
        output.mkdir(parents=True, exist_ok=False)
    except FileExistsError:
        parser.error(f"Output path already exists: {output}")
    (output / "config.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")
    cameras = _tile_cameras
    if args.layout == "mixed":
        cameras = partial(mixed_cameras, tiling=reconstruction["tiling"])
    with patch.object(tile_render, "_tile_cameras", cameras):
        report = reconstruct_stitched(
            args.input,
            output / "mesh.usdc",
            config,
            device_name=args.device,
            work_dir=output / "work",
        )
    report["camera_layout"] = args.layout
    (output / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
