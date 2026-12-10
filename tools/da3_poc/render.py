"""Render matched RGB, expected depth and alpha from a real Gaussian PLY crop."""

import argparse
import math
import time
from pathlib import Path

import numpy as np
import torch
from common import ALPHA_MIN, RESOLUTION, VIEWS, finish_profile, start_profile, write_report
from gsplat import rasterization
from PIL import Image

from gs_tiled_depth.plyio import read_gaussian_ply
from gs_tiled_depth.stitched import (
    _UP_Y_TO_Z,
    _camera_matrices,
    _fibonacci_directions,
    _sigmoid,
    _transformed_quaternions,
)


def _camera_directions(views: int, camera_arc_degrees: float | None) -> np.ndarray:
    directions = _fibonacci_directions(2 * views)[:views]
    if camera_arc_degrees is None:
        return directions

    # Use the default eight-view center elevation so view-count sweeps change only
    # azimuth spacing, not the camera tilt.
    x, y, z = _fibonacci_directions(2 * VIEWS)[2]
    azimuth = np.arctan2(y, x) + np.deg2rad(
        np.linspace(
            -camera_arc_degrees / 2,
            camera_arc_degrees / 2,
            views,
            endpoint=camera_arc_degrees < 360,
        )
    )
    horizontal = np.hypot(x, y)
    return np.column_stack(
        (horizontal * np.cos(azimuth), horizontal * np.sin(azimuth), np.full(views, z))
    )


@torch.inference_mode()
def render(
    path: Path,
    output: Path,
    bounds: np.ndarray,
    background: float,
    device: torch.device,
    camera_arc_degrees: float | None = None,
    resolution: int = RESOLUTION,
    views: int = VIEWS,
) -> None:
    lower, upper = bounds.reshape(2, 3)
    if not np.isfinite(bounds).all() or (lower >= upper).any():
        raise ValueError("Bounds must contain finite, increasing min/max XYZ.")
    output.mkdir(parents=True, exist_ok=True)
    profiler, started = start_profile(output, device)
    data = read_gaussian_ply(path)
    mask = np.ones(data.count, dtype=bool)
    for axis, low, high in zip("xyz", lower, upper, strict=True):
        coordinates = data.columns[axis]
        mask &= coordinates >= low
        mask &= coordinates <= high
    indices = np.flatnonzero(mask)
    if not len(indices):
        raise ValueError("No Gaussian centers are inside the bounds.")
    center = (lower + upper) / 2
    points = (data.positions_at(indices) - center) @ _UP_Y_TO_Z.T
    scales = np.exp(np.column_stack([data.columns[f"scale_{axis}"][indices] for axis in range(3)]))
    colors = np.column_stack([data.columns[f"f_dc_{axis}"][indices] for axis in range(3)])

    fov = math.radians(50)
    radius = np.linalg.norm(upper - lower) / 2
    distance = radius * 1.05 / math.sin(fov / 2)
    near = max(distance - 1.3 * radius, 1e-5)
    far = distance + 1.3 * radius
    focal = resolution / (2 * math.tan(fov / 2))
    principal = (resolution - 1) / 2
    intrinsic = np.array([[focal, 0, principal], [0, focal, principal], [0, 0, 1]])
    raster_intrinsic = intrinsic.copy()
    # gsplat samples pixels at (column + 0.5, row + 0.5).
    raster_intrinsic[:2, 2] += 0.5
    directions = _camera_directions(views, camera_arc_degrees)
    extrinsics = np.stack([_camera_matrices(d * distance, np.zeros(3))[1] for d in directions])

    options = {
        "means": torch.as_tensor(points, dtype=torch.float32, device=device),
        "quats": torch.as_tensor(_transformed_quaternions(data, indices, "Y"), device=device),
        "scales": torch.as_tensor(scales, device=device),
        "opacities": torch.as_tensor(_sigmoid(data.columns["opacity"][indices]), device=device),
        "colors": torch.as_tensor(colors[:, None], device=device),
        "Ks": torch.as_tensor(raster_intrinsic[None], dtype=torch.float32, device=device),
        "width": resolution,
        "height": resolution,
        "near_plane": near,
        "far_plane": far,
        "sh_degree": 0,
        "render_mode": "RGB+ED",
    }
    rgb, ed, alpha = [], [], []
    render_started = time.perf_counter()
    for extrinsic in extrinsics:
        image, opacity, _ = rasterization(
            viewmats=torch.as_tensor(extrinsic[None], dtype=torch.float32, device=device), **options
        )
        composited = image[0, ..., :3] + (1 - opacity[0]) * background
        color = composited.clamp(0, 1).mul(255).round().to(torch.uint8)
        rgb.append(color.cpu().numpy())
        ed.append(image[0, ..., 3].cpu().numpy())
        alpha.append(opacity[0, ..., 0].cpu().numpy())
    render_seconds = time.perf_counter() - render_started
    np.savez_compressed(
        output / "render.npz",
        rgb=rgb,
        ed=ed,
        alpha=alpha,
        intrinsics=np.repeat(intrinsic[None], len(directions), axis=0),
        extrinsics=extrinsics,
        center=center,
        near=near,
        far=far,
    )
    for first in range(0, len(rgb), 4):
        last = min(first + 3, len(rgb) - 1)
        preview = np.concatenate(rgb[first : last + 1], axis=1)
        Image.fromarray(preview).save(output / f"rgb-{first:02d}-{last:02d}.png")
    write_report(
        output / "render.json",
        {
            "input": str(data.path),
            "input_sha256": data.source_sha256,
            "bounds_in_source_xyz": bounds.reshape(2, 3).tolist(),
            "source_up_axis": "Y",
            "camera_world": "crop-centered, right-handed Z-up, source coordinate units",
            "gaussians": len(indices),
            "resolution": [resolution, resolution],
            "views": len(directions),
            "camera_arc_degrees": camera_arc_degrees,
            "alpha_min": ALPHA_MIN,
            "fov_degrees": 50,
            "sh_degree": 0,
            "background_rgb": [background] * 3,
            "rgb_ed_alpha_render_seconds": render_seconds,
            "resources": finish_profile(profiler, started, device),
        },
    )
    print(f"Rendered {len(directions)} views of {len(indices):,} Gaussians in {output}.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ply", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--bounds", required=True, nargs=6, type=float, metavar="XYZ")
    parser.add_argument("--background", type=float, choices=(0.0, 0.5), default=0.5)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--camera-arc-degrees", type=float)
    parser.add_argument("--resolution", type=int, default=RESOLUTION)
    parser.add_argument("--views", type=int, default=VIEWS)
    args = parser.parse_args()
    if args.camera_arc_degrees is not None and not 0 < args.camera_arc_degrees <= 360:
        parser.error("--camera-arc-degrees must be in (0, 360].")
    if args.resolution < 14 or args.resolution % 14:
        parser.error("--resolution must be a positive multiple of 14.")
    if args.views < 3:
        parser.error("--views must be at least 3.")
    render(
        args.ply,
        args.output,
        np.asarray(args.bounds),
        args.background,
        torch.device(args.device),
        args.camera_arc_degrees,
        args.resolution,
        args.views,
    )


if __name__ == "__main__":
    main()
