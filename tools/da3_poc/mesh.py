"""Fuse matched ED and DA3 depth views into raw TSDF mesh assets."""

import argparse
import gc
import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import open3d as o3d
from common import ALPHA_MIN
from matplotlib.colors import LightSource
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

from gs_tiled_depth.meshio import mesh_from_arrays, save_mesh_atomic
from gs_tiled_depth.plyio import _file_sha256
from gs_tiled_depth.stitched import _UP_Y_TO_Z
from gs_tiled_depth.tile_mesh import clip_tile


def write_report(path: Path, report: dict) -> None:
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


def fuse_depth(
    depth: np.ndarray,
    valid: np.ndarray,
    extrinsics: np.ndarray,
    intrinsics: np.ndarray,
    far: float,
    voxel_size: float,
    truncation_voxels: float,
) -> tuple[np.ndarray, np.ndarray, dict]:
    height, width = depth.shape[1:]
    color = o3d.geometry.Image(np.zeros((height, width, 3), dtype=np.uint8))
    volume = o3d.pipelines.integration.ScalableTSDFVolume(
        voxel_length=voxel_size,
        sdf_trunc=voxel_size * truncation_voxels,
        color_type=o3d.pipelines.integration.TSDFVolumeColorType.NoColor,
    )
    valid_pixels = 0
    integrate_started = time.perf_counter()
    for view_depth, view_valid, world_to_camera, intrinsic_matrix in zip(
        depth, valid, extrinsics, intrinsics, strict=True
    ):
        intrinsic = o3d.camera.PinholeCameraIntrinsic(
            width,
            height,
            float(intrinsic_matrix[0, 0]),
            float(intrinsic_matrix[1, 1]),
            float(intrinsic_matrix[0, 2]),
            float(intrinsic_matrix[1, 2]),
        )
        masked_depth = np.where(view_valid, view_depth, 0.0).astype(np.float32)
        rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
            color,
            o3d.geometry.Image(masked_depth),
            depth_scale=1.0,
            depth_trunc=far,
            convert_rgb_to_intensity=False,
        )
        volume.integrate(rgbd, intrinsic, world_to_camera)
        valid_pixels += int(np.count_nonzero(view_valid))
    integrate_seconds = time.perf_counter() - integrate_started
    extraction_started = time.perf_counter()
    mesh = volume.extract_triangle_mesh()
    extraction_seconds = time.perf_counter() - extraction_started
    if not mesh.has_triangles():
        raise ValueError("TSDF integration produced an empty mesh.")
    vertices = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.triangles, dtype=np.int64)
    result = {
        "views": int(len(depth)),
        "valid_depth_pixels": valid_pixels,
        "valid_depth_fraction": float(valid_pixels / depth.size),
        "integration_seconds": integrate_seconds,
        "extraction_seconds": extraction_seconds,
        "vertices_before_crop_clipping": int(len(vertices)),
        "triangles": int(len(faces)),
        "bounds_in_render_coordinates": np.stack(
            (vertices.min(axis=0), vertices.max(axis=0))
        ).tolist(),
        "surface_area_before_crop_clipping": float(mesh.get_surface_area()),
    }
    del volume, mesh, color
    gc.collect()
    return vertices, faces, result


def render_preview(
    path: Path,
    ed_vertices: np.ndarray,
    ed_faces: np.ndarray,
    da3_vertices: np.ndarray,
    da3_faces: np.ndarray,
    bounds_source: np.ndarray,
    camera_count: int,
    method_names: tuple[str, str] = ("ED", "DA3"),
) -> None:
    # Rotate source coordinates into the plotting frame without reflecting faces.
    ed_points = ed_vertices @ _UP_Y_TO_Z.T
    da3_points = da3_vertices @ _UP_Y_TO_Z.T
    bounds = bounds_source[:, [0, 2, 1]] * [1, -1, 1]
    minimum = bounds.min(axis=0)
    maximum = bounds.max(axis=0)
    center = (minimum + maximum) / 2
    span = np.maximum(maximum - minimum, 1e-5)
    minimum = center - span * 0.53
    maximum = center + span * 0.53
    color = (0.70, 0.73, 0.77, 1.0)
    light = LightSource(azdeg=315, altdeg=45)
    figure = plt.figure(figsize=(15, 9), layout="constrained")
    for row, (name, points, faces) in enumerate(
        ((method_names[0], ed_points, ed_faces), (method_names[1], da3_points, da3_faces))
    ):
        polygons = points[faces]
        for column, (elevation, azimuth, title) in enumerate(
            (
                (28, 55, "Oblique"),
                (8, 90, "Side"),
                (87, 90, "Top"),
            )
        ):
            axis = figure.add_subplot(2, 3, row * 3 + column + 1, projection="3d")
            axis.add_collection3d(
                Poly3DCollection(
                    polygons,
                    facecolors=color,
                    edgecolors=color,
                    linewidths=0,
                    antialiased=False,
                    shade=True,
                    lightsource=light,
                )
            )
            axis.set_xlim(float(minimum[0]), float(maximum[0]))
            axis.set_ylim(float(minimum[1]), float(maximum[1]))
            axis.set_zlim(float(minimum[2]), float(maximum[2]))
            axis.set_box_aspect(span)
            axis.view_init(elev=elevation, azim=azimuth)
            axis.set_axis_off()
            axis.set_title(f"{name} · {title} · {len(faces):,} faces")
    figure.suptitle(f"Raw TSDF meshes · same {camera_count} cameras · no postprocessing")
    figure.savefig(path, dpi=145)
    plt.close(figure)


def process_scene(
    source: Path,
    destination: Path,
    voxel_size: float,
    truncation_voxels: float,
    confidence_percentile: float | None,
) -> dict:
    render_path = source / "render.npz"
    inference_path = source / "da3.npz"
    with np.load(render_path) as render, np.load(inference_path) as inference:
        render_hash = _file_sha256(render_path)
        if inference["render_sha256"].item() != render_hash:
            raise ValueError(f"The rendered input changed since DA3 inference: {source}")
        ed = render["ed"]
        alpha = render["alpha"]
        da3 = inference["depth"]
        confidence = inference["confidence"] if "confidence" in inference.files else None
        extrinsics = render["extrinsics"]
        intrinsics = render["intrinsics"]
        da3_intrinsics = inference["intrinsics"]
        da3_extrinsics = inference["extrinsics"]
        near, far = float(render["near"]), float(render["far"])
        center = render["center"]
        bounds_source = np.asarray(
            json.loads((source / "render.json").read_text())["bounds_in_source_xyz"]
        )
        da3_hash = _file_sha256(inference_path)
    np.testing.assert_allclose(da3_extrinsics, extrinsics[:, :3], atol=1e-5, rtol=0)
    np.testing.assert_allclose(da3_intrinsics, intrinsics, atol=1e-4, rtol=0)
    if ed.shape != da3.shape or ed.shape != alpha.shape:
        raise ValueError(f"Depth and alpha must share the same pixel grid: {source}")
    ed_valid = (alpha >= ALPHA_MIN) & np.isfinite(ed) & (ed >= near) & (ed < far)
    da3_valid = (alpha >= ALPHA_MIN) & np.isfinite(da3) & (da3 >= near) & (da3 < far)
    confidence_filter = None
    if confidence_percentile is not None:
        if confidence is None or confidence.shape != da3.shape:
            raise ValueError(f"DA3 confidence is missing or has a different shape: {source}")
        thresholds = []
        for view, valid in enumerate(da3_valid):
            if not np.any(valid):
                raise ValueError(f"No valid DA3 depths for confidence filtering: {source}")
            thresholds.append(
                float(np.quantile(confidence[view][valid], confidence_percentile / 100))
            )
        thresholds = np.asarray(thresholds)[:, None, None]
        da3_valid &= confidence >= thresholds
        confidence_filter = {
            "retained_percentile_per_view": 100 - confidence_percentile,
            "thresholds_by_view": thresholds[:, 0, 0].tolist(),
        }
    common_camera_valid = ed_valid & da3_valid
    if not np.any(common_camera_valid):
        raise ValueError(f"No common valid depth samples: {source}")
    destination.mkdir(parents=True, exist_ok=True)
    results = {}
    meshes = {}
    for name, depths in (("ED", ed), ("DA3", da3)):
        vertices, faces, measurements = fuse_depth(
            depths,
            common_camera_valid,
            extrinsics,
            intrinsics,
            far,
            voxel_size,
            truncation_voxels,
        )
        # Undo the Y-up to Z-up render transform and move back to source coordinates.
        source_vertices = vertices @ _UP_Y_TO_Z + center
        uncut_bounds = np.stack((source_vertices.min(axis=0), source_vertices.max(axis=0)))
        source_vertices, faces = clip_tile(
            source_vertices, faces, bounds_source[0], bounds_source[1]
        )
        if not len(faces):
            raise ValueError(f"Clipping removed every {name} mesh face.")
        measurements["triangles_before_crop_clipping"] = measurements["triangles"]
        measurements["triangles"] = int(len(faces))
        measurements["bounds_before_crop_clipping_source_xyz"] = uncut_bounds.tolist()
        measurements["bounds_after_crop_clipping_source_xyz"] = np.stack(
            (source_vertices.min(axis=0), source_vertices.max(axis=0))
        ).tolist()
        mesh = mesh_from_arrays(source_vertices, faces)
        measurements["vertices"] = int(len(mesh.vertices))
        measurements["surface_area"] = float(mesh.area)
        mesh_path = destination / f"{name}.usdc"
        save_started = time.perf_counter()
        save_mesh_atomic(
            mesh,
            mesh_path,
            {
                "scene": {"up_axis": "Y", "meters_per_unit": 1.0},
                "pipelines": {
                    "mesh_postprocess": {"appearance": {"color_srgb": [0.70, 0.73, 0.77]}}
                },
            },
            overwrite=True,
        )
        measurements["save_seconds"] = time.perf_counter() - save_started
        measurements["output"] = str(mesh_path)
        results[name.lower()] = measurements
        meshes[name.lower()] = source_vertices, faces
        del mesh, vertices, source_vertices, faces
        gc.collect()
    render_preview(
        destination / "mesh-comparison.png",
        *meshes["ed"],
        *meshes["da3"],
        bounds_source,
        len(extrinsics),
    )
    report = {
        "render_archive_sha256": render_hash,
        "da3_archive_sha256": da3_hash,
        "cameras": len(extrinsics),
        "resolution": list(ed.shape[1:]),
        "crop_bounds_source_xyz": bounds_source.tolist(),
        "near_far": [near, far],
        "alpha_threshold": ALPHA_MIN,
        "da3_confidence_filter": confidence_filter,
        "valid_depth_pixels_before_intersection": {
            "ed": int(ed_valid.sum()),
            "da3": int(da3_valid.sum()),
        },
        "common_valid_depth_pixels": int(common_camera_valid.sum()),
        "depth_grid_pixels": int(common_camera_valid.size),
        "same_cameras_and_tsdf": True,
        "voxel_size_source_units": voxel_size,
        "truncation_voxels": truncation_voxels,
        "postprocessing": "disabled; open tile-core clipping only",
        "methods": results,
    }
    write_report(destination / "mesh-comparison.json", report)
    print(
        f"{source.name}: ED {results['ed']['triangles']:,} faces, "
        f"DA3 {results['da3']['triangles']:,} faces."
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("scenes", nargs="*", default=["council", "tucson", "muggia", "gold-king"])
    parser.add_argument("--voxel-size", type=float, default=0.05)
    parser.add_argument("--truncation-voxels", type=float, default=4.0)
    parser.add_argument(
        "--confidence-percentile",
        type=float,
        help="Discard this bottom percentile of valid DA3 confidence scores per view.",
    )
    parser.add_argument("--output-dir", type=Path, help="Directory for scene meshes and reports.")
    args = parser.parse_args()
    dimensions = np.array([args.voxel_size, args.truncation_voxels])
    if not np.isfinite(dimensions).all() or (dimensions <= 0).any():
        parser.error("TSDF dimensions must be finite and positive.")
    if args.confidence_percentile is not None and not 0 <= args.confidence_percentile < 100:
        parser.error("--confidence-percentile must be in [0, 100).")
    output = args.output_dir if args.output_dir is not None else args.results / "mesh"
    for scene in args.scenes:
        process_scene(
            args.results / scene,
            output / scene,
            args.voxel_size,
            args.truncation_voxels,
            args.confidence_percentile,
        )


if __name__ == "__main__":
    main()
