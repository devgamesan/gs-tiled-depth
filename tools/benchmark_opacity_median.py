"""Capture real reconstruction views and benchmark opacity-median backends on identical inputs."""

import argparse
import inspect
import json
import tempfile
import time
from pathlib import Path
from statistics import median
from unittest.mock import patch

import numpy as np
import torch

from gs_tiled_depth import stitched, tile_render, virtual_depth
from gs_tiled_depth.config import load_config

META_KEYS = ("means2d", "conics", "opacities", "depths", "isect_offsets", "flatten_ids")
CATEGORIES = ("exterior", "interior", "dense", "sparse")
MIB = 1024**2


class CaptureComplete(Exception):
    """Stop once the normal rendering pipeline finishes its final tile."""


def tile_counts(meta):
    offsets = meta["isect_offsets"].reshape(-1)
    ends = torch.cat((offsets[1:], offsets.new_tensor([meta["flatten_ids"].numel()])))
    return ends - offsets


def capture(args):
    config = load_config(args.config)
    reconstruction = config["pipelines"]["reconstruction"]
    depth_config = reconstruction["virtual_depth"]
    if depth_config.get("method", "median") != "median":
        raise ValueError("A median-depth configuration is required")
    if reconstruction["tsdf"].get("backend", "open3d_scalable") != "open3d_scalable":
        raise ValueError("The capture tool expects the open3d_scalable CPU TSDF")
    depth_config["median_backend"] = "torch"
    depth_config["save_maps"] = False
    selected_tiles = None
    if args.reference_report:
        report = json.loads(args.reference_report.read_text())
        if Path(report["input"]).resolve() != args.ply.resolve():
            raise ValueError("The reference report was produced from a different PLY")
        densest = max(report["tiles"], key=lambda row: row["rendered_gaussians"])
        selected_tiles = [tuple(densest["tile"])]
    args.directory.mkdir(parents=True, exist_ok=False)

    original_tile = stitched._render_tile_mesh
    tile_signature = inspect.signature(original_tile)
    original_render = tile_render._render_depth_view
    original_cameras = tile_render._tile_cameras_with_clips
    original_core_mask = tile_render._mask_depth_to_tile_core
    winners = {}
    views = {}
    pending = None
    tile = {}
    orbit_count = view_index = 0

    def flush():
        nonlocal pending
        if pending is None:
            return
        record, scores = pending
        for category, score in scores.items():
            path = args.directory / f"{category}.pt"
            torch.save(record, path)
            winners[category] = score
            if "camera" in record:
                views[category] = record["camera"]
            else:
                views.pop(category, None)
        pending = None

    def render_tile(*values, **keywords):
        nonlocal tile, orbit_count, view_index
        tile = tile_signature.bind(*values, **keywords).arguments
        orbit_count = view_index = 0
        result = original_tile(*values, **keywords)
        flush()
        return result

    def cameras(*values, **keywords):
        nonlocal orbit_count
        result = original_cameras(*values, **keywords)
        orbit_count = len(result[0])
        return result

    def render(rasterization, *values, **keywords):
        nonlocal pending, view_index
        flush()

        def rasterize(**raster_kwargs):
            nonlocal pending
            rendered, alpha, meta = rasterization(**raster_kwargs)
            max_overlap = int(tile_counts(meta).max().item())
            zero_pixels = int((alpha == 0).sum().item())
            intersections = int(meta["flatten_ids"].numel())
            point_count = int(len(tile["indices"]))
            view_kind = "exterior" if view_index < orbit_count else "interior"
            scores = {
                "dense": (point_count, max_overlap, intersections),
                "sparse": (zero_pixels, -intersections),
            }
            if zero_pixels < alpha.numel():
                scores[view_kind] = (point_count, -view_index)
            improved = {key: score for key, score in scores.items() if score > winners.get(key, ())}
            if improved:
                pending = (
                    {
                        "meta": {
                            **{key: meta[key].cpu() for key in META_KEYS},
                            **{key: int(meta[key]) for key in ("width", "height", "tile_size")},
                        },
                        "final_alpha": alpha.cpu(),
                        "near": float(raster_kwargs["near_plane"]),
                        "far": float(raster_kwargs["far_plane"]),
                        "threshold": float(tile["alpha_threshold"]),
                        "tile": tuple(tile["tile_key"]),
                        "tile_gaussians": point_count,
                        "view": view_index,
                        "view_kind": view_kind,
                        "max_tile_intersections": max_overlap,
                        "zero_alpha_pixels": zero_pixels,
                    },
                    improved,
                )
            return rendered, alpha, meta

        depth, alpha = original_render(rasterize, *values, **keywords)
        if pending is not None:
            pending[0]["captured_depth"] = depth.cpu()
        view_index += 1
        return depth, alpha

    def mask(depth, intrinsic, pose, lower, upper, dimensions):
        result = original_core_mask(depth, intrinsic, pose, lower, upper, dimensions)
        if pending is not None:
            pending[0]["core_mask"] = [
                torch.from_numpy(array.copy()) for array in (intrinsic, pose, lower, upper)
            ]
            pending[0]["captured_core_depth"] = torch.from_numpy(result.copy())
            camera_to_world = np.linalg.inv(pose)
            eye = camera_to_world[:3, 3]
            forward = camera_to_world[:3, 2]
            center = tile["normalization_center"]
            scale = tile["normalization_scale"]
            rotation = tile_render._UP_Y_TO_Z if tile["up_axis"] == "Y" else np.eye(3)
            # The mesh comparison's orbit camera uses input Y as the up direction.
            if abs((forward @ rotation)[1]) < 0.999:
                pending[0]["camera"] = {
                    "eye": ((eye / scale + center) @ rotation).tolist(),
                    "target": (((eye + forward) / scale + center) @ rotation).tolist(),
                }
        return result

    with (
        tempfile.TemporaryDirectory(prefix="opacity-median-capture-") as tmp,
        patch.object(stitched, "_render_tile_mesh", render_tile),
        patch.object(stitched, "_assemble_stitched_mesh", side_effect=CaptureComplete),
        patch.object(tile_render, "_tile_cameras_with_clips", cameras),
        patch.object(tile_render, "_render_depth_view", render),
        patch.object(tile_render, "_mask_depth_to_tile_core", mask),
    ):
        try:
            stitched._reconstruct_stitched(
                args.ply,
                Path(tmp) / "unused.usdc",
                config,
                args.device,
                Path(tmp) / "work",
                None,
                False,
                None,
                selected_tiles=selected_tiles,
            )
        except CaptureComplete:
            pass
    if views:
        (args.directory / "quality_cameras.json").write_text(json.dumps({"views": views}, indent=2))
    print(
        json.dumps(
            {"captured": sorted(winners), "missing": sorted(set(CATEGORIES) - winners.keys())}
        )
    )
    if not winners:
        raise RuntimeError("No integrated median-depth views were captured")


def compare_depth(reference, candidate, reference_valid, candidate_valid, region=True):
    validity = (reference_valid != candidate_valid) & region
    selected = reference_valid & candidate_valid & (reference != candidate) & region
    locations = np.argwhere(validity | selected)[:8]
    return {
        "validity_mismatches": int(validity.sum()),
        "selected_depth_mismatches": int(selected.sum()),
        "examples": [
            {
                "pixel_xy": [int(x), int(y)],
                "torch": float(reference[y, x]) if np.isfinite(reference[y, x]) else None,
                "warp": float(candidate[y, x]) if np.isfinite(candidate[y, x]) else None,
                "torch_valid": bool(reference_valid[y, x]),
                "warp_valid": bool(candidate_valid[y, x]),
            }
            for y, x in locations
        ],
    }


def parity(record, reference, candidate):
    meta = record["meta"]
    alpha = record["final_alpha"][0, ..., 0]
    depths = reference.numpy(), candidate.numpy()
    crossing = tuple(np.isfinite(value) & (value != 0) for value in depths)
    valid = tuple(
        virtual_depth._valid_depth(
            value, alpha, record["near"], record["far"], record["threshold"]
        ).numpy()
        for value in (reference, candidate)
    )
    zero = alpha.numpy() == 0
    counts = tile_counts(meta).numpy().reshape(meta["isect_offsets"].shape[-2:])
    tile_size = meta["tile_size"]
    dense = counts >= max(1, np.quantile(counts, 0.99))
    dense_pixels = dense.repeat(tile_size, axis=0).repeat(tile_size, axis=1)[
        : meta["height"], : meta["width"]
    ]
    comparisons = {
        "crossings": compare_depth(*depths, *crossing),
        "different_raw_depth_values": int(np.count_nonzero(depths[0] != depths[1])),
        "alpha_and_clip": compare_depth(*depths, *valid),
        "zero_opacity": compare_depth(*depths, *crossing, zero),
        "top_tile_intersection_percentile": compare_depth(*depths, *crossing, dense_pixels),
        "top_tile_intersection_pixels": int(dense_pixels.sum()),
        "torch_matches_original_capture": np.array_equal(
            depths[0], record["captured_depth"].numpy()
        ),
    }
    if "core_mask" in record:
        intrinsic, pose, lower, upper = (array.numpy() for array in record["core_mask"])
        core_depth = tuple(
            virtual_depth._mask_depth_to_tile_core(
                np.where(keep, value, 0.0), intrinsic, pose, lower, upper, len(lower)
            )
            for value, keep in zip(depths, valid, strict=True)
        )
        comparisons["tile_core"] = compare_depth(*core_depth, *(value != 0 for value in core_depth))
        comparisons["torch_core_matches_original_capture"] = np.array_equal(
            core_depth[0], record["captured_core_depth"].numpy()
        )
    return comparisons


def timed(function, meta, alpha, device):
    torch.cuda.synchronize(device)
    before = torch.cuda.memory_allocated(device)
    reserved = torch.cuda.memory_reserved(device)
    free_before, _ = torch.cuda.mem_get_info(device)
    torch.cuda.reset_peak_memory_stats(device)
    start = time.perf_counter()
    depth = function(meta, alpha)
    torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - start
    sample = {
        "seconds": elapsed,
        "allocated_before_bytes": before,
        "allocated_peak_bytes": torch.cuda.max_memory_allocated(device),
        "reserved_before_bytes": reserved,
        "reserved_peak_bytes": torch.cuda.max_memory_reserved(device),
        "device_free_before_bytes": free_before,
        "device_free_after_bytes": torch.cuda.mem_get_info(device)[0],
    }
    return depth, sample


@torch.inference_mode()
def replay(args):
    from gs_tiled_depth._opacity_median_warp import render_opacity_median_warp

    device = torch.device(args.device)
    torch.cuda.set_device(device)
    _, total = torch.cuda.mem_get_info(device)
    allocator_cap = None
    if args.budget_mib is not None:
        allocator_cap = (args.budget_mib - args.resident_mib - args.headroom_mib) * MIB
        if not 0 < allocator_cap <= total:
            raise ValueError("The budget minus resident use and headroom must fit on the device")
        torch.cuda.set_per_process_memory_fraction(allocator_cap / total, device)

    functions = {"torch": virtual_depth._render_opacity_median, "warp": render_opacity_median_warp}
    result = {
        "device": torch.cuda.get_device_name(device),
        "budget_mib": args.budget_mib,
        "resident_mib": args.resident_mib,
        "headroom_mib": args.headroom_mib,
        "pytorch_allocator_cap_bytes": allocator_cap,
        "views": {},
    }
    for category in CATEGORIES:
        path = args.directory / f"{category}.pt"
        if not path.exists():
            continue
        record = torch.load(path, weights_only=True, map_location="cpu")
        meta = {key: record["meta"][key].to(device) for key in META_KEYS}
        meta.update({key: record["meta"][key] for key in ("width", "height", "tile_size")})
        alpha = record["final_alpha"].to(device)
        destinations, failures = {}, {}
        samples = {backend: [] for backend in functions}
        for index in range(1 + args.repeats):
            order = tuple(functions) if index % 2 == 0 else tuple(reversed(functions))
            for backend in order:
                if backend in failures:
                    continue
                if index == 0:
                    torch.cuda.empty_cache()
                try:
                    depth, stats = timed(functions[backend], meta, alpha, device)
                except torch.OutOfMemoryError as exc:
                    failures[backend] = str(exc)
                    continue
                if index == 0:
                    destinations[backend] = depth.cpu()
                samples[backend].append(stats)
                del depth
        view = {
            key: record[key]
            for key in (
                "tile",
                "tile_gaussians",
                "view",
                "view_kind",
                "zero_alpha_pixels",
                "max_tile_intersections",
            )
        }
        view["failures"] = failures
        view["timings"] = {
            backend: {
                "first": entries[0],
                "warm": entries[1:],
                "warm_median_seconds": median(entry["seconds"] for entry in entries[1:])
                if len(entries) > 1
                else None,
                "warm_peak_temporary_bytes": max(
                    entry["allocated_peak_bytes"] - entry["allocated_before_bytes"]
                    for entry in entries[1:]
                )
                if len(entries) > 1
                else None,
            }
            for backend, entries in samples.items()
            if entries
        }
        if len(destinations) == 2:
            view["parity"] = parity(record, destinations["torch"], destinations["warp"])
        result["views"][category] = view
        del meta, alpha
    if not result["views"]:
        raise RuntimeError("No captures are available to replay")
    result["missing_categories"] = sorted(set(CATEGORIES) - result["views"].keys())
    result["all_views_match"] = not result["missing_categories"] and all(
        "parity" in view
        and view["parity"]["torch_matches_original_capture"]
        and view["parity"].get("torch_core_matches_original_capture", True)
        and view["parity"]["different_raw_depth_values"] == 0
        for view in result["views"].values()
    )
    report = args.report or args.directory / "replay.json"
    report.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(f"Wrote {report}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    save = modes.add_parser("capture")
    save.add_argument("ply", type=Path)
    save.add_argument("config", type=Path)
    save.add_argument(
        "--reference-report", type=Path, help="Scan only the reference run's densest tile"
    )
    compare = modes.add_parser("replay")
    compare.add_argument("--repeats", type=int, default=5)
    compare.add_argument("--report", type=Path)
    compare.add_argument("--budget-mib", type=int)
    compare.add_argument("--resident-mib", type=int, default=0)
    compare.add_argument("--headroom-mib", type=int, default=0)
    for mode in (save, compare):
        mode.add_argument("directory", type=Path)
        mode.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    if args.mode == "capture":
        capture(args)
    else:
        if args.repeats < 1 or min(args.resident_mib, args.headroom_mib) < 0:
            parser.error("Repeats must be positive and memory allowances must be nonnegative")
        replay(args)


if __name__ == "__main__":
    main()
