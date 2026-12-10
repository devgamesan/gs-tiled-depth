"""Compare ED-only depth with low-alpha DA3-assisted TSDF meshes."""

import argparse
import json
from pathlib import Path

import numpy as np
from common import ALPHA_MIN
from mesh import fuse_depth, render_preview, write_report

from gs_tiled_depth.meshio import mesh_from_arrays, save_mesh_atomic
from gs_tiled_depth.plyio import _file_sha256
from gs_tiled_depth.stitched import _UP_Y_TO_Z
from gs_tiled_depth.tile_mesh import clip_tile

FILL_ALPHA_MIN = 0.35
CONFIDENCE_BOTTOM_PERCENTILE = 30.0
MAX_RELATIVE_DEPTH_ERROR = 0.02
MIN_SUPPORTING_VIEWS = 2


def count_multiview_support(
    depth: np.ndarray,
    valid: np.ndarray,
    intrinsics: np.ndarray,
    poses: np.ndarray,
) -> np.ndarray:
    """Count other views that project a depth-consistent sample to each pixel."""
    view_count, height, width = depth.shape
    support = np.zeros((view_count, height, width), dtype=np.uint8)
    inverse_intrinsics = np.linalg.inv(intrinsics)
    inverse_poses = np.linalg.inv(poses)

    for source in range(view_count):
        source_y, source_x = np.nonzero(valid[source])
        pixels = np.column_stack((source_x, source_y, np.ones_like(source_x)))
        rays = pixels @ inverse_intrinsics[source].T
        points = rays * depth[source, source_y, source_x, None]

        for target in range(view_count):
            if target == source:
                continue
            relative = poses[target] @ inverse_poses[source]
            camera = points @ relative[:3, :3].T + relative[:3, 3]
            positive = camera[:, 2] > 0
            projected = camera @ intrinsics[target].T
            pixel_x = np.full(len(points), -1, dtype=np.int64)
            pixel_y = np.full(len(points), -1, dtype=np.int64)
            pixel_x[positive] = np.rint(projected[positive, 0] / projected[positive, 2]).astype(
                np.int64
            )
            pixel_y[positive] = np.rint(projected[positive, 1] / projected[positive, 2]).astype(
                np.int64
            )
            inside = positive & (pixel_x >= 0) & (pixel_x < width)
            inside &= (pixel_y >= 0) & (pixel_y < height)
            indices = np.flatnonzero(inside)
            x, y = pixel_x[indices], pixel_y[indices]
            observed = valid[target, y, x]
            indices, x, y = indices[observed], x[observed], y[observed]
            target_depth = depth[target, y, x]
            relative_error = np.abs(camera[indices, 2] - target_depth) / target_depth
            consistent = relative_error <= MAX_RELATIVE_DEPTH_ERROR
            flat_indices = np.unique(y[consistent] * width + x[consistent])
            support[target].reshape(-1)[flat_indices] += 1

    return support


def source_mesh(
    depth: np.ndarray,
    valid: np.ndarray,
    extrinsics: np.ndarray,
    intrinsics: np.ndarray,
    far: float,
    center: np.ndarray,
    bounds_source: np.ndarray,
    voxel_size: float,
    truncation_voxels: float,
) -> tuple[np.ndarray, np.ndarray, dict]:
    vertices, faces, measurements = fuse_depth(
        depth, valid, extrinsics, intrinsics, far, voxel_size, truncation_voxels
    )
    source_vertices = vertices @ _UP_Y_TO_Z + center
    uncut_bounds = np.stack((source_vertices.min(axis=0), source_vertices.max(axis=0)))
    source_vertices, faces = clip_tile(source_vertices, faces, bounds_source[0], bounds_source[1])
    if not len(faces):
        raise ValueError("Crop clipping removed every mesh face.")
    measurements["triangles_before_crop_clipping"] = measurements["triangles"]
    measurements["triangles"] = int(len(faces))
    measurements["bounds_before_crop_clipping_source_xyz"] = uncut_bounds.tolist()
    measurements["bounds_after_crop_clipping_source_xyz"] = np.stack(
        (source_vertices.min(axis=0), source_vertices.max(axis=0))
    ).tolist()
    measurements["vertices"] = int(len(source_vertices))
    measurements["surface_area"] = float(mesh_from_arrays(source_vertices, faces).area)
    return source_vertices, faces, measurements


def save_usdc(path: Path, vertices: np.ndarray, faces: np.ndarray) -> None:
    mesh = mesh_from_arrays(vertices, faces)
    save_mesh_atomic(
        mesh,
        path,
        {
            "scene": {"up_axis": "Y", "meters_per_unit": 1.0},
            "pipelines": {"mesh_postprocess": {"appearance": {"color_srgb": [0.70, 0.73, 0.77]}}},
        },
        overwrite=True,
    )


def process_scene(
    source: Path,
    destination: Path,
    voxel_size: float,
    truncation_voxels: float,
) -> dict:
    render_path, inference_path = source / "render.npz", source / "da3.npz"
    with np.load(render_path) as render, np.load(inference_path) as inference:
        if inference["render_sha256"].item() != _file_sha256(render_path):
            raise ValueError(f"The render archive changed after DA3 inference: {source}")
        ed, alpha = render["ed"], render["alpha"]
        da3 = inference["depth"]
        confidence = inference["confidence"]
        extrinsics, intrinsics = render["extrinsics"], render["intrinsics"]
        np.testing.assert_allclose(inference["extrinsics"], extrinsics[:, :3], atol=1e-5, rtol=0)
        np.testing.assert_allclose(inference["intrinsics"], intrinsics, atol=1e-4, rtol=0)
        near, far, center = float(render["near"]), float(render["far"]), render["center"]
        bounds_source = np.asarray(
            json.loads((source / "render.json").read_text())["bounds_in_source_xyz"]
        )

    if ed.shape != da3.shape or ed.shape != alpha.shape or confidence.shape != da3.shape:
        raise ValueError(f"ED, DA3, confidence and alpha must share one pixel grid: {source}")
    ed_in_range = np.isfinite(ed) & (ed >= near) & (ed < far)
    da3_in_range = np.isfinite(da3) & (da3 >= near) & (da3 < far)
    ed_valid = (alpha >= ALPHA_MIN) & ed_in_range
    ed_extended = (alpha >= FILL_ALPHA_MIN) & ed_in_range
    candidate = (alpha >= FILL_ALPHA_MIN) & (alpha < ALPHA_MIN) & da3_in_range

    confidence_thresholds = np.full(len(candidate), np.inf)
    for view, mask in enumerate(candidate):
        if mask.any():
            confidence_thresholds[view] = np.quantile(
                confidence[view][mask], CONFIDENCE_BOTTOM_PERCENTILE / 100
            )
    confidence_selected = candidate & (confidence >= confidence_thresholds[:, None, None])
    support = count_multiview_support(
        da3, da3_in_range & (alpha >= FILL_ALPHA_MIN), intrinsics, extrinsics
    )
    consistent_selected = confidence_selected & (support >= MIN_SUPPORTING_VIEWS)

    base_mesh = source_mesh(
        ed,
        ed_valid,
        extrinsics,
        intrinsics,
        far,
        center,
        bounds_source,
        voxel_size,
        truncation_voxels,
    )
    hybrid_variants = [
        ("ed-alpha-035", "ED alpha ≥ 0.35", ed, ed_extended, np.zeros_like(candidate)),
        ("da3-fill", "DA3 fill", da3, ed_valid | candidate, candidate),
        (
            "da3-confidence",
            "DA3 confidence fill",
            np.where(confidence_selected, da3, ed),
            ed_valid | confidence_selected,
            confidence_selected,
        ),
        (
            "da3-confidence-mv2",
            "DA3 confidence + 2 views",
            np.where(consistent_selected, da3, ed),
            ed_valid | consistent_selected,
            consistent_selected,
        ),
    ]

    destination.mkdir(parents=True, exist_ok=True)
    scene_report = {
        "render_archive_sha256": _file_sha256(render_path),
        "da3_archive_sha256": _file_sha256(inference_path),
        "alpha_threshold_ed": ALPHA_MIN,
        "alpha_threshold_fill": FILL_ALPHA_MIN,
        "confidence_bottom_percentile": CONFIDENCE_BOTTOM_PERCENTILE,
        "multiview_relative_depth_tolerance": MAX_RELATIVE_DEPTH_ERROR,
        "multiview_minimum_other_views": MIN_SUPPORTING_VIEWS,
        "candidate_pixels": int(candidate.sum()),
        "candidate_fraction_of_grid": float(candidate.mean()),
        "confidence_thresholds_by_view": confidence_thresholds.tolist(),
        "multiview_supported_candidate_pixels": int(consistent_selected.sum()),
        "methods": {},
    }
    for variant, label, depth, valid, selected in hybrid_variants:
        variant_dir = destination / variant
        variant_dir.mkdir(parents=True, exist_ok=True)
        base_vertices, base_faces, base_measurements = base_mesh
        save_usdc(variant_dir / "ED.usdc", base_vertices, base_faces)
        hybrid_vertices, hybrid_faces, hybrid_measurements = source_mesh(
            depth,
            valid,
            extrinsics,
            intrinsics,
            far,
            center,
            bounds_source,
            voxel_size,
            truncation_voxels,
        )
        save_usdc(variant_dir / "Hybrid.usdc", hybrid_vertices, hybrid_faces)
        render_preview(
            variant_dir / "mesh-comparison.png",
            base_vertices,
            base_faces,
            hybrid_vertices,
            hybrid_faces,
            bounds_source,
            len(extrinsics),
            method_names=("ED standard", label),
        )
        method_report = {
            "selected_da3_pixels": int(selected.sum()),
            "selected_da3_fraction_of_grid": float(selected.mean()),
            "hybrid_valid_pixels": int(valid.sum()),
            "ed_standard": base_measurements,
            "hybrid": hybrid_measurements,
        }
        write_report(variant_dir / "mesh-comparison.json", method_report)
        scene_report["methods"][variant] = method_report
        print(
            f"{source.name} / {variant}: ED {base_measurements['triangles']:,}, "
            f"Hybrid {hybrid_measurements['triangles']:,} faces, "
            f"{int(selected.sum()):,} DA3 pixels selected."
        )
    write_report(destination / "hybrid-results.json", scene_report)
    return scene_report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("scenes", nargs="*", default=["muggia", "council", "tucson", "gold-king"])
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--voxel-size", type=float, default=0.05)
    parser.add_argument("--truncation-voxels", type=float, default=4.0)
    args = parser.parse_args()
    if (
        not np.isfinite([args.voxel_size, args.truncation_voxels]).all()
        or min(args.voxel_size, args.truncation_voxels) <= 0
    ):
        parser.error("TSDF dimensions must be finite and positive.")
    for scene in args.scenes:
        process_scene(
            args.results / scene,
            args.output_dir / scene,
            args.voxel_size,
            args.truncation_voxels,
        )


if __name__ == "__main__":
    main()
