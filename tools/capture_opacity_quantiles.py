"""Replay saved median cameras on the original Gaussians without fusing a mesh."""

import argparse
import json
import tempfile
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from gs_tiled_depth import stitched, tile_render, virtual_depth
from gs_tiled_depth.config import load_config

if __package__:
    from .eval_confidence_tsdf import _compute_tile_clip_bounds
else:
    from eval_confidence_tsdf import _compute_tile_clip_bounds


class CaptureComplete(Exception):
    """Stop before the first TSDF integration."""


def replay(inputs, saved, threshold, diagnostic):
    points = inputs[1]
    pose = points.new_tensor(saved["pose"])
    intrinsics = points.new_tensor(saved["intrinsic_matrix"])[None]
    height, width = saved["depth"].shape
    near, far = float(saved["near"]), float(saved["far"])
    maps = {}
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    depth, alpha = virtual_depth._render_depth_view(
        *inputs,
        pose,
        intrinsics,
        width,
        height,
        near,
        far,
        "median",
        diagnostics=maps if diagnostic else None,
    )
    valid = virtual_depth._valid_depth(depth, alpha, near, far, threshold)
    maps["depth"] = depth
    masked = {k: torch.where(valid, v, 0.0) for k, v in maps.items()}
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    peak = torch.cuda.max_memory_allocated()
    for key, value in (("depth", masked["depth"]), ("alpha", alpha), ("valid", valid)):
        if not np.array_equal(value.cpu().numpy(), saved[key]):
            raise ValueError(f"Saved {key} differs from replay")
    del masked["depth"]
    if diagnostic:
        if not torch.all(
            (masked["d25"] <= depth) & (depth <= masked["d75"]) & (masked["d25"] > 0) | ~valid
        ):
            raise ValueError("Missing or unordered quartiles")
    return {k: v.cpu().numpy() for k, v in masked.items()}, elapsed, peak


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("ply", "config", "report", "tile", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("views", type=int, nargs="+")
    args = parser.parse_args()
    config = load_config(args.config)
    report = json.loads(args.report.read_text())
    key = tuple(map(int, args.tile.name.removeprefix("tile_").split("_")))
    with np.load(args.tile / "params.npz") as params:
        if str(params["method"]) != "median":
            parser.error("Expected saved median maps")
        lo, hi = _compute_tile_clip_bounds(report, config, params, key)
        voxel = float(params["voxel_size"])
        threshold = float(params["alpha_threshold"])
    args.output.mkdir(parents=True, exist_ok=False)

    # Reuse production filtering, tile assignment and tensor preparation.
    # Only the first render call is intercepted, before integration or saving.
    def capture(rasterization, points, quats, scales, opacity, colors, *_, **_options):
        inputs = (rasterization, points, quats, scales, opacity, colors)
        for index, view in enumerate(args.views):
            name = f"view_{view:03d}.npz"
            with np.load(args.tile / name) as archive:
                saved = dict(archive)
            if not index:
                replay(inputs, saved, threshold, True)
            for diagnostic in (True, False) if index % 2 else (False, True):
                maps, elapsed, peak = replay(inputs, saved, threshold, diagnostic)
                print(f"{name} diagnostics={diagnostic} seconds={elapsed:.6f} peak_bytes={peak}")
                if diagnostic:
                    extra = maps
            path = args.output / name
            np.savez_compressed(path, **saved, **extra, lo=lo, hi=hi, voxel_size=voxel)
            print(f"{name} stored_bytes={path.stat().st_size}")
        raise CaptureComplete

    with (
        tempfile.TemporaryDirectory() as tmp,
        patch.object(tile_render, "_render_depth_view", capture),
    ):
        try:
            stitched._reconstruct_stitched(
                args.ply,
                Path(tmp) / "mesh.usdc",
                config,
                "cuda:0",
                Path(tmp) / "work",
                None,
                False,
                None,
                selected_tiles=[key],
            )
        except CaptureComplete:
            return
        raise RuntimeError("Tile did not render any depth views")


if __name__ == "__main__":
    main()
