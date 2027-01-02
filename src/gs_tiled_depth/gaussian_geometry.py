"""Gaussian coordinates, rotations, opacity, and spatial support."""

from __future__ import annotations

import math

import numpy as np

INPUT_UP_AXES = ("Y", "Z", "-Y", "-Z")
OUTPUT_UP_AXES = ("Y", "Z")
_UP_AXIS_TO_Z_DEGREES = {
    "Z": 0.0,
    "Y": 90.0,
    "-Z": 180.0,
    "-Y": -90.0,
}
_ROTATION_X_MATRICES = {
    0.0: np.eye(3, dtype=np.float64),
    90.0: np.asarray(
        (
            (1.0, 0.0, 0.0),
            (0.0, 0.0, -1.0),
            (0.0, 1.0, 0.0),
        ),
        dtype=np.float64,
    ),
    -90.0: np.asarray(
        (
            (1.0, 0.0, 0.0),
            (0.0, 0.0, 1.0),
            (0.0, -1.0, 0.0),
        ),
        dtype=np.float64,
    ),
    180.0: np.asarray(
        (
            (1.0, 0.0, 0.0),
            (0.0, -1.0, 0.0),
            (0.0, 0.0, -1.0),
        ),
        dtype=np.float64,
    ),
}

_UP_Y_TO_Z = _ROTATION_X_MATRICES[90.0]
_UP_Y_TO_Z_QUATERNION = np.asarray((math.sqrt(0.5), math.sqrt(0.5), 0.0, 0.0))


def _validate_input_up_axis(up_axis: str) -> str:
    if up_axis not in _UP_AXIS_TO_Z_DEGREES:
        raise ValueError(f"up_axis must be Y, Z, -Y, or -Z, got {up_axis!r}")
    return up_axis


def positive_up_axis(up_axis: str) -> str:
    """Return the positive axis token ('Y' or 'Z') matching a signed up axis."""
    _validate_input_up_axis(up_axis)
    return up_axis.lstrip("-")


def axis_rotation_x_degrees(source_up_axis: str, target_up_axis: str) -> float:
    """Return the right-handed X-axis rotation in degrees mapping source to target up axis."""
    src_deg = _UP_AXIS_TO_Z_DEGREES[_validate_input_up_axis(source_up_axis)]
    dst_deg = _UP_AXIS_TO_Z_DEGREES[_validate_input_up_axis(target_up_axis)]
    delta = (src_deg - dst_deg + 180.0) % 360.0 - 180.0
    if delta == -180.0:
        return 180.0
    return 0.0 if delta == 0.0 else float(delta)


def axis_rotation_matrix(source_up_axis: str, target_up_axis: str) -> np.ndarray:
    """Return the exact proper rotation matrix mapping source_up_axis to target_up_axis."""
    return _ROTATION_X_MATRICES[axis_rotation_x_degrees(source_up_axis, target_up_axis)]


def up_axis_to_z_matrix(up_axis: str) -> np.ndarray:
    """Return the exact proper rotation matrix mapping up_axis to +Z."""
    return axis_rotation_matrix(up_axis, "Z")


def _sigmoid(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float32)
    return 1.0 / (1.0 + np.exp(-np.clip(values, -80, 80)))


def _activated_opacity(
    columns: dict[str, np.ndarray],
    indices: np.ndarray | slice | None = None,
) -> np.ndarray:
    """Return activated opacity in [0, 1] from logit ``opacity`` or clipped ``opacity_linear``."""
    if "opacity" in columns:
        values = columns["opacity"] if indices is None else columns["opacity"][indices]
        return _sigmoid(values)
    if "opacity_linear" in columns:
        values = columns["opacity_linear"]
        if indices is not None:
            values = values[indices]
        return np.clip(values, 0.0, 1.0).astype(np.float32, copy=False)
    raise ValueError("Gaussian columns provide neither 'opacity' nor 'opacity_linear'")


def _normalize_scene_bounds(minimum, maximum, up_axis: str):
    rotation = up_axis_to_z_matrix(up_axis)
    p1 = rotation @ np.asarray(minimum, dtype=np.float64)
    p2 = rotation @ np.asarray(maximum, dtype=np.float64)
    rotated_minimum = np.minimum(p1, p2)
    rotated_maximum = np.maximum(p1, p2)
    if not (np.isfinite(rotated_minimum).all() and np.isfinite(rotated_maximum).all()):
        raise ValueError("scene bounds must be finite")
    if np.any(rotated_maximum < rotated_minimum):
        raise ValueError("scene bounds are inverted")
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        longest_span = float(np.max(rotated_maximum - rotated_minimum))
        if not math.isfinite(longest_span) or longest_span <= 0.0:
            raise ValueError("scene bounds have no finite positive spatial extent")
        scene_center = (rotated_minimum + rotated_maximum) / 2.0
        if not np.isfinite(scene_center).all():
            raise ValueError("scene normalization center is non-finite")
        scale = 2.0 / longest_span
        if not math.isfinite(scale) or scale <= 0.0:
            raise ValueError("scene normalization scale is non-finite")
        normalized_minimum = (rotated_minimum - scene_center) * scale
        normalized_maximum = (rotated_maximum - scene_center) * scale
        if not (np.isfinite(normalized_minimum).all() and np.isfinite(normalized_maximum).all()):
            raise ValueError("normalized scene bounds are non-finite")
    return scene_center, scale, normalized_minimum, normalized_maximum


def _selection_positions(data, indices, transform, center, scale, dimensions):
    # Keep support endpoints in double precision through the half-open tile tests.
    # Rounding before adding the extent can drop splats crossing a halo by less than one ULP.
    count = data.count if indices is None else len(indices)
    result = np.empty((count, dimensions), dtype=np.float64)
    for start in range(0, count, 1_000_000):
        chunk = slice(start, start + 1_000_000)
        source = chunk if indices is None else indices[chunk]
        positions = data.positions_at(source).astype(np.float64, copy=False)
        result[chunk] = ((positions @ transform.T - center) * scale)[:, :dimensions]
    return result


def _gaussian_support_half_extents(data, indices, normalization_scale, up_axis):
    """Return opacity-aware normalized-space support bounds for selected Gaussians."""
    count = data.count if indices is None else len(indices)
    half_extents = np.empty((count, 3), dtype=np.float64)
    eligible = np.empty(count, dtype=bool)
    for chunk_start in range(0, count, 1_000_000):
        chunk_stop = min(chunk_start + 1_000_000, count)
        source_indices = (
            slice(chunk_start, chunk_stop) if indices is None else indices[chunk_start:chunk_stop]
        )
        scales = np.column_stack(
            [data.columns[f"scale_{axis}"][source_indices] for axis in range(3)]
        ).astype(np.float64)
        scales = np.exp(scales) * normalization_scale
        if not np.isfinite(scales).all():
            raise ValueError("Gaussian scales produce non-finite support extents")
        quaternions = _transformed_quaternions(data, source_indices, up_axis).astype(np.float64)
        opacity = _activated_opacity(data.columns, source_indices).astype(np.float64)
        extents, visible = _covariance_support_half_extents(scales, quaternions, opacity)
        if not np.isfinite(extents).all():
            raise ValueError("Gaussian scales produce non-finite support extents")
        half_extents[chunk_start:chunk_stop] = extents
        eligible[chunk_start:chunk_stop] = visible
    return half_extents, eligible


def _transformed_quaternions(data, indices, up_axis: str) -> np.ndarray:
    _validate_input_up_axis(up_axis)
    source = np.column_stack([data.columns[f"rot_{axis}"][indices] for axis in range(4)]).astype(
        np.float64
    )
    source /= np.maximum(np.linalg.norm(source, axis=1, keepdims=True), 1e-8)
    if up_axis == "Z":
        return source.astype(np.float32, copy=False)
    w, x, y, z = source.T
    if up_axis == "-Z":
        transformed = np.column_stack((-x, w, -z, y))
    else:
        scale = math.sqrt(0.5)
        if up_axis == "Y":
            transformed = np.column_stack(
                (scale * (w - x), scale * (w + x), scale * (y - z), scale * (y + z))
            )
        else:  # "-Y"
            transformed = np.column_stack(
                (scale * (w + x), scale * (x - w), scale * (y + z), scale * (z - y))
            )
    transformed /= np.maximum(np.linalg.norm(transformed, axis=1, keepdims=True), 1e-8)
    return transformed.astype(np.float32, copy=False)


def _covariance_support_half_extents(scales, quaternions, opacity):
    alpha_threshold = 1.0 / 255.0
    w, x, y, z = quaternions.T
    rotation = np.empty((len(quaternions), 3, 3), dtype=np.float64)
    rotation[:, 0, 0] = 1.0 - 2.0 * (y * y + z * z)
    rotation[:, 0, 1] = 2.0 * (x * y - z * w)
    rotation[:, 0, 2] = 2.0 * (x * z + y * w)
    rotation[:, 1, 0] = 2.0 * (x * y + z * w)
    rotation[:, 1, 1] = 1.0 - 2.0 * (x * x + z * z)
    rotation[:, 1, 2] = 2.0 * (y * z - x * w)
    rotation[:, 2, 0] = 2.0 * (x * z - y * w)
    rotation[:, 2, 1] = 2.0 * (y * z + x * w)
    rotation[:, 2, 2] = 1.0 - 2.0 * (x * x + y * y)
    covariance_diagonal = np.sum(rotation**2 * scales[:, None, :] ** 2, axis=2)
    visible = opacity >= alpha_threshold
    sigma_extent = np.zeros(len(opacity), dtype=np.float64)
    sigma_extent[visible] = np.minimum(
        3.33,
        np.sqrt(2.0 * np.log(opacity[visible] / alpha_threshold)),
    )
    return np.sqrt(np.maximum(covariance_diagonal, 0.0)) * sigma_extent[:, None], visible
