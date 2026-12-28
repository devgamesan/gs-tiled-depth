"""Fuse saved optical-Z maps without loading Gaussians or CUDA."""

import argparse
from pathlib import Path
from zipfile import BadZipFile

import numpy as np
import open3d as o3d

from gs_tiled_depth.config import load_config
from gs_tiled_depth.meshio import mesh_from_arrays, save_mesh


def _read_npz(path):
    try:
        with np.load(path, allow_pickle=False) as data:
            return dict(data)
    except (OSError, TypeError, ValueError, EOFError, BadZipFile) as exc:
        raise ValueError(
            f"Cannot read depth capture {path}; recapture with save_maps enabled"
        ) from exc


def _scalar(params, key):
    value = np.asarray(params[key])
    if (
        value.shape != ()
        or not (np.issubdtype(value.dtype, np.integer) or np.issubdtype(value.dtype, np.floating))
        or not np.isfinite(value)
    ):
        raise ValueError(f"Invalid scalar metadata: {key}")
    return value.item()


def _count(params, key):
    value = _scalar(params, key)
    if not isinstance(value, int) or value < 0:
        raise ValueError(f"Invalid frame count metadata: {key}")
    return value


def _array(params, key, shape):
    value = np.asarray(params[key], dtype=np.float64)
    if value.shape != shape or not np.isfinite(value).all():
        raise ValueError(f"Invalid array metadata: {key}")
    return value


def _validate_params(params):
    if "format_version" not in params or _count(params, "format_version") != 1:
        raise ValueError("Legacy or unsupported depth capture; recapture with save_maps enabled")
    if str(params["backend"]) != "open3d_scalable":
        raise ValueError("Replay requires open3d_scalable maps")
    _count(params, "views")
    actual_views = _count(params, "actual_views")
    if _count(params, "orbit_views") > actual_views:
        raise ValueError("Initial orbit frame count exceeds actual frame count")
    for key in ("voxel_size", "truncation_voxels", "normalization_scale"):
        if _scalar(params, key) <= 0:
            raise ValueError(f"Expected positive metadata: {key}")
    _array(params, "normalization_center", (3,))
    transform = _array(params, "coordinate_transform", (3, 3))
    if not np.allclose(transform @ transform.T, np.eye(3)):
        raise ValueError("Invalid coordinate transform metadata")
    return actual_views


def _validate_frame(frame):
    depth = frame["depth"]
    alpha = frame["alpha"]
    valid = frame["valid"]
    if (
        depth.ndim != 2
        or not all(depth.shape)
        or depth.dtype != np.float32
        or alpha.shape != depth.shape
        or not np.issubdtype(alpha.dtype, np.floating)
        or valid.shape != depth.shape
        or valid.dtype != np.bool_
    ):
        raise ValueError("Invalid depth, alpha or valid array shape or dtype")
    near, far = _scalar(frame, "near"), _scalar(frame, "far")
    if not 0 < near < far:
        raise ValueError("Invalid near/far clipping range")
    if (
        not np.array_equal(depth > 0, valid)
        or not np.isfinite(depth).all()
        or np.any(depth[~valid] != 0)
        or np.any(depth[valid] < near)
        or np.any(depth[valid] > far)
    ):
        raise ValueError("Invalid masked depth or depth outside clipping range")
    k = _array(frame, "intrinsic_matrix", (3, 3))
    if (
        k[0, 0] <= 0
        or k[1, 1] <= 0
        or k[0, 1] != 0
        or k[1, 0] != 0
        or not np.allclose(k[2], [0, 0, 1])
    ):
        raise ValueError("Invalid pinhole intrinsics")
    pose = _array(frame, "pose", (4, 4))
    if not np.allclose(pose[3], [0, 0, 0, 1]) or not np.allclose(
        pose[:3, :3] @ pose[:3, :3].T, np.eye(3)
    ):
        raise ValueError("Invalid camera pose")


def load_tile_artifacts(folder):
    """Load a completed ordered capture; never infer frame counts from filenames."""
    folder = Path(folder)
    params = _read_npz(folder / "params.npz")
    try:
        count = _validate_params(params)
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(
            f"Invalid depth capture {folder}: {exc}; recapture with save_maps enabled"
        ) from exc
    actual_names = {path.name for path in folder.glob("view_*.npz")}
    if len(actual_names) != count:
        raise ValueError(
            f"Incomplete or stale frame set in {folder}: expected {count}, found {len(actual_names)}; "
            "recapture with save_maps enabled"
        )
    names = {f"view_{i:03d}.npz" for i in range(count)}
    if names != actual_names:
        raise ValueError(
            f"Incomplete or stale frame set in {folder}: "
            f"missing={sorted(names - actual_names)}, unexpected={sorted(actual_names - names)}; "
            "recapture with save_maps enabled"
        )
    frames = []
    for i in range(count):
        path = folder / f"view_{i:03d}.npz"
        frame = _read_npz(path)
        try:
            _validate_frame(frame)
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(
                f"Invalid depth frame {path}: {exc}; recapture with save_maps enabled"
            ) from exc
        frames.append(frame)
    return params, frames


def fuse_frames(params, frames, keep_masks=None, *, truncation=None):
    """Replay normalized optical-Z maps using the live scalable fusion convention."""
    if truncation is None:
        truncation = float(params["truncation_voxels"])
    if not np.isfinite(truncation) or truncation <= 0:
        raise ValueError("Truncation must be finite and positive")
    v = float(params["voxel_size"])
    api = o3d.pipelines.integration
    volume = api.ScalableTSDFVolume(
        voxel_length=v, sdf_trunc=v * truncation, color_type=api.TSDFVolumeColorType.NoColor
    )
    for i, frame in enumerate(frames):
        d = frame["depth"]
        if keep_masks is not None:
            d = np.where(keep_masks[i], d, 0.0).astype(np.float32, copy=False)
        k = frame["intrinsic_matrix"]
        h, w = d.shape
        intrinsic = o3d.camera.PinholeCameraIntrinsic(
            w, h, k[0, 0], k[1, 1], k[0, 2] - 0.5, k[1, 2] - 0.5
        )
        image = o3d.geometry.Image
        rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
            image(np.zeros((h, w, 3), np.uint8)),
            image(np.ascontiguousarray(d)),
            depth_scale=1.0,
            depth_trunc=float(frame["far"]),
            convert_rgb_to_intensity=False,
        )
        volume.integrate(rgbd, intrinsic, frame["pose"])
    mesh = volume.extract_triangle_mesh()
    if not mesh.has_triangles():
        return np.empty((0, 3), dtype=np.float64), np.empty((0, 3), dtype=np.int64)
    return np.asarray(mesh.vertices, dtype=np.float64), np.asarray(mesh.triangles, dtype=np.int64)


def replay(folder, truncation=None):
    params, frames = load_tile_artifacts(folder)
    vertices, faces = fuse_frames(params, frames, truncation=truncation)
    vertices = (vertices / params["normalization_scale"] + params["normalization_center"]) @ params[
        "coordinate_transform"
    ]
    return mesh_from_arrays(vertices, faces)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("config", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--truncation", type=float)
    a = parser.parse_args()
    mesh = replay(a.folder, a.truncation)
    if not len(mesh.faces):
        parser.error("Depth replay produced no mesh faces")
    save_mesh(mesh, a.output, load_config(a.config))
