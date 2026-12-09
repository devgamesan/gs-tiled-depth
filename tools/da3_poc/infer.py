"""Run the pinned DA3-Small model on the saved eight-view 504 px tile."""

import argparse
import time
from pathlib import Path

import numpy as np
import torch
from common import RESOLUTION, VIEWS, finish_profile, start_profile, write_report
from depth_anything_3.api import DepthAnything3
from pose_scale import align_poses_umeyama, camera_to_world

from gs_tiled_depth.plyio import _file_sha256

SOURCE_REVISION = "3d835ec1a5802d64a8b8b15f817a1ab54809bfe4"
WEIGHTS_REVISION = "e08cab65ca0ec38e7826075418411ab90cab4da3"
WEIGHTS_SHA256 = "364492e38a3a06d221ac75da7f6621ada3f2361cd24fde11ba79091e9f40efcf"


class MeasuredDepthAnything3(DepthAnything3):
    def _align_to_input_extrinsics_intrinsics(
        self, extrinsics, intrinsics, prediction, align_to_input_ext_scale=True
    ):
        # DA3 overwrites the raw poses when scale alignment is enabled.
        self.raw_extrinsics = prediction.extrinsics.copy()
        return super()._align_to_input_extrinsics_intrinsics(
            extrinsics, intrinsics, prediction, align_to_input_ext_scale
        )


def infer(output: Path, checkpoint: Path, device: torch.device, verify_scale: bool) -> None:
    profiler, started = start_profile(output, device)
    if _file_sha256(checkpoint / "model.safetensors") != WEIGHTS_SHA256:
        raise ValueError("The DA3-Small checkpoint does not match the pinned weights.")
    render_path = output / "render.npz"
    render_sha256 = _file_sha256(render_path)
    with np.load(render_path) as frames:
        rgb = frames["rgb"]
        intrinsics = frames["intrinsics"]
        extrinsics = frames["extrinsics"]
    if rgb.shape != (VIEWS, RESOLUTION, RESOLUTION, 3) or rgb.dtype != np.uint8:
        raise ValueError("Expected eight 504x504 uint8 RGB views.")
    load_started = time.perf_counter()
    model = MeasuredDepthAnything3.from_pretrained(str(checkpoint.resolve())).to(device).eval()
    torch.cuda.synchronize(device)
    load_seconds = time.perf_counter() - load_started

    def run(known_poses):
        return model.inference(
            list(rgb),
            extrinsics=known_poses,
            intrinsics=intrinsics,
            align_to_input_ext_scale=True,
            infer_gs=False,
            process_res=RESOLUTION,
        )

    allocation_after_load = torch.cuda.max_memory_allocated(device)
    reservation_after_load = torch.cuda.max_memory_reserved(device)
    torch.cuda.reset_peak_memory_stats(device)
    inference_started = time.perf_counter()
    prediction = run(extrinsics)
    infer_seconds = time.perf_counter() - inference_started
    raw_extrinsics = model.raw_extrinsics
    if prediction.depth.shape != rgb.shape[:-1]:
        raise ValueError("DA3 depth shape differs from the rendered grid.")
    np.testing.assert_allclose(prediction.intrinsics, intrinsics, atol=1e-4, rtol=0)
    np.testing.assert_allclose(prediction.extrinsics, extrinsics[:, :3], atol=1e-5, rtol=0)
    pixel_error = np.abs(prediction.processed_images.astype(np.int16) - rgb).max()
    if pixel_error > 1:
        raise ValueError("DA3 changed the input pixels before inference.")
    # Fit predicted poses to known poses for a diagnostic. The API fits the reverse
    # direction when dividing the predicted depth by its scale.
    _, _, scale, _ = align_poses_umeyama(raw_extrinsics, extrinsics, return_aligned=True)
    _, _, _, aligned = align_poses_umeyama(extrinsics, raw_extrinsics, return_aligned=True)
    known = camera_to_world(extrinsics)
    fitted = camera_to_world(aligned)
    center_error = np.linalg.norm(fitted[:, :3, 3] - known[:, :3, 3], axis=1)
    relative_rotation = known[:, :3, :3].transpose(0, 2, 1) @ fitted[:, :3, :3]
    rotation_error = np.rad2deg(
        np.arccos(np.clip((np.trace(relative_rotation, axis1=1, axis2=2) - 1) / 2, -1, 1))
    )
    arrays = {
        "depth": prediction.depth,
        "intrinsics": prediction.intrinsics,
        "extrinsics": prediction.extrinsics,
        "raw_extrinsics": raw_extrinsics,
        "render_sha256": render_sha256,
    }
    confidence_stats = None
    if prediction.conf is not None:
        arrays["confidence"] = prediction.conf
        finite_conf = prediction.conf[np.isfinite(prediction.conf)]
        if finite_conf.size:
            confidence_stats = np.quantile(finite_conf, [0.05, 0.5, 0.95]).tolist()
    np.savez_compressed(output / "da3.npz", **arrays)
    resources = finish_profile(profiler, started, device)
    resources["torch_peak_allocated_bytes"] = max(
        allocation_after_load, resources["torch_peak_allocated_bytes"]
    )
    resources["torch_peak_reserved_bytes"] = max(
        reservation_after_load, resources["torch_peak_reserved_bytes"]
    )
    scale_check = None
    if verify_scale:
        scaled_poses = extrinsics.copy()
        scaled_poses[:, :3, 3] *= 2
        scaled = run(scaled_poses).depth
        valid = np.isfinite(prediction.depth) & np.isfinite(scaled) & (prediction.depth > 0)
        relative_error = np.abs(scaled[valid] / (2 * prediction.depth[valid]) - 1)
        scale_check = {
            "input_baseline_multiplier": 2.0,
            "relative_error_p50_p95": np.quantile(relative_error, [0.5, 0.95]).tolist(),
        }
    write_report(
        output / "da3.json",
        {
            "model": "depth-anything/DA3-SMALL",
            "source_revision": SOURCE_REVISION,
            "weights_revision": WEIGHTS_REVISION,
            "weights_sha256": WEIGHTS_SHA256,
            "license": "Apache-2.0",
            "align_to_input_ext_scale": True,
            "infer_gs": False,
            "process_res": RESOLUTION,
            "confidence_p05_p50_p95": confidence_stats,
            "max_rgb_preprocess_error_8bit": int(pixel_error),
            "input_to_predicted_pose_scale": scale,
            "raw_pose_aligned_center_error_p50_p95": np.quantile(
                center_error, [0.5, 0.95]
            ).tolist(),
            "raw_pose_aligned_rotation_error_degrees_p50_p95": np.quantile(
                rotation_error, [0.5, 0.95]
            ).tolist(),
            "scale_check": scale_check,
            "model_load_seconds": load_seconds,
            "inference_seconds": infer_seconds,
            "resources": resources,
        },
    )
    print(f"DA3 inference took {infer_seconds:.3f} seconds for {output}.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--verify-scale", action="store_true")
    args = parser.parse_args()
    infer(args.output, args.checkpoint, torch.device(args.device), args.verify_scale)


if __name__ == "__main__":
    main()
