"""NumPy Sim(3) alignment for DA3's known-pose depth scale calibration."""

import numpy as np


def camera_to_world(extrinsics: np.ndarray) -> np.ndarray:
    poses = np.broadcast_to(np.eye(4), (len(extrinsics), 4, 4)).copy()
    rotations = extrinsics[:, :3, :3].transpose(0, 2, 1)
    poses[:, :3, :3] = rotations
    poses[:, :3, 3] = -(rotations @ extrinsics[:, :3, 3, None])[..., 0]
    return poses


def _fit_similarity(reference_poses: np.ndarray, estimated_poses: np.ndarray) -> tuple:
    reference = reference_poses[:, :3, 3]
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
    return rotation, translation, scale


def _apply_similarity(
    poses: np.ndarray, rotation: np.ndarray, translation: np.ndarray, scale: float
):
    aligned = poses.copy()
    aligned[:, :3, :3] = rotation @ poses[:, :3, :3]
    aligned[:, :3, 3] = (rotation @ (scale * poses[:, :3, 3].T)).T + translation
    return aligned


def _ransac_similarity(
    reference_poses: np.ndarray,
    estimated_poses: np.ndarray,
    sub_n: int | None,
    inlier_threshold: float | None,
    max_iterations: int,
    random_state: int | None,
) -> tuple:
    view_count = len(reference_poses)
    sample_size = max(3, (view_count + 1) // 2) if sub_n is None else max(3, min(sub_n, view_count))
    rng = np.random.default_rng(random_state)
    initial = _fit_similarity(reference_poses, estimated_poses)
    initial_aligned = _apply_similarity(estimated_poses, *initial)
    reference_centers = reference_poses[:, :3, 3]
    if inlier_threshold is None:
        nearest = np.linalg.norm(
            initial_aligned[:, None, :3, 3] - reference_centers[None], axis=-1
        ).min(axis=1)
        inlier_threshold = float(np.median(nearest))

    best_model = initial
    best_inliers = None
    best_score = (-1, np.inf)
    for _ in range(max_iterations):
        sample = rng.choice(view_count, size=sample_size, replace=False)
        try:
            model = _fit_similarity(reference_poses[sample], estimated_poses[sample])
        except (ValueError, np.linalg.LinAlgError):
            continue
        aligned = _apply_similarity(estimated_poses, *model)
        errors = np.linalg.norm(aligned[:, :3, 3] - reference_centers, axis=1)
        inliers = errors <= inlier_threshold
        count = int(inliers.sum())
        mean_error = float(errors[inliers].mean()) if count else np.inf
        if (count, -mean_error) > (best_score[0], -best_score[1]):
            best_score = (count, mean_error)
            best_model = model
            best_inliers = inliers

    if best_inliers is not None and best_inliers.sum() >= 3:
        return _fit_similarity(reference_poses[best_inliers], estimated_poses[best_inliers])
    return best_model


def align_poses_umeyama(
    ext_ref: np.ndarray,
    ext_est: np.ndarray,
    return_aligned: bool = False,
    ransac: bool = False,
    sub_n: int | None = None,
    inlier_thresh: float | None = None,
    ransac_max_iters: int = 10,
    random_state: int | None = None,
) -> tuple:
    """Fit a positive Sim(3) mapping, with DA3's optional camera-center RANSAC."""
    reference_poses = camera_to_world(ext_ref)
    estimated_poses = camera_to_world(ext_est)
    if ransac:
        rotation, translation, scale = _ransac_similarity(
            reference_poses,
            estimated_poses,
            sub_n,
            inlier_thresh,
            ransac_max_iters,
            random_state,
        )
    else:
        rotation, translation, scale = _fit_similarity(reference_poses, estimated_poses)
    if return_aligned:
        aligned_poses = _apply_similarity(estimated_poses, rotation, translation, scale)
        aligned_extrinsics = np.linalg.inv(aligned_poses)
        return rotation, translation, scale, aligned_extrinsics
    return rotation, translation, scale
