"""NumPy Umeyama alignment for DA3's eight-view, non-RANSAC path."""

import numpy as np


def camera_to_world(extrinsics: np.ndarray) -> np.ndarray:
    poses = np.broadcast_to(np.eye(4), (len(extrinsics), 4, 4)).copy()
    rotations = extrinsics[:, :3, :3].transpose(0, 2, 1)
    poses[:, :3, :3] = rotations
    poses[:, :3, 3] = -(rotations @ extrinsics[:, :3, 3, None])[..., 0]
    return poses


def align_poses_umeyama(
    ext_ref: np.ndarray,
    ext_est: np.ndarray,
    return_aligned: bool = False,
    ransac: bool = False,
    random_state: int | None = None,
) -> tuple:
    """Fit a positive similarity mapping estimated camera centers to reference centers."""
    if ransac:
        raise ValueError("This PoC implements only DA3's non-RANSAC alignment.")
    reference = camera_to_world(ext_ref)[:, :3, 3]
    estimated_poses = camera_to_world(ext_est)
    estimate = estimated_poses[:, :3, 3]
    reference_origin = reference.mean(axis=0)
    estimate_origin = estimate.mean(axis=0)
    target = reference - reference_origin
    source = estimate - estimate_origin
    variance = np.square(source).sum()
    if not np.isfinite(target).all() or not np.isfinite(source).all() or variance <= 0:
        raise ValueError("Camera centers must be finite and non-coincident.")
    left, singular, right = np.linalg.svd(target.T @ source)
    if singular[1] <= singular[0] * 1e-12:
        raise ValueError("Camera centers must span at least two axes for scale alignment.")
    signs = np.array([1.0, 1.0, np.linalg.det(left @ right)])
    rotation = (left * signs) @ right
    scale = float(singular @ signs / variance)
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Invalid fitted camera scale.")
    translation = reference_origin - scale * (rotation @ estimate_origin)
    if return_aligned:
        estimated_poses[:, :3, :3] = rotation @ estimated_poses[:, :3, :3]
        estimated_poses[:, :3, 3] = scale * (estimate @ rotation.T) + translation
        return rotation, translation, scale, camera_to_world(estimated_poses)
    return rotation, translation, scale
