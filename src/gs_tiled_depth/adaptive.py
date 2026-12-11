"""Sparse shared TSDF integration and extraction on a common integer lattice."""

from __future__ import annotations

import itertools
import math
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from .console import log

# Each block spans eight base voxels at all resolutions. Coordinates use x-fast layout
# to match the Open3D attribute buffer. Signed block coordinates are packed into int64.
_BLOCK = 8
_KEY_OFFSET = 1 << 20
_KEY_MASK = 2 * _KEY_OFFSET - 1
_NEIGHBORS = np.asarray(list(itertools.product((-1, 0, 1), repeat=3)), dtype=np.int32)
_FACE_NEIGHBORS = _NEIGHBORS[np.abs(_NEIGHBORS).sum(axis=1) == 1]


def _pack(coords):
    coords = np.asarray(coords, dtype=np.int64) + _KEY_OFFSET
    if np.any((coords < 0) | (coords > _KEY_MASK)):
        raise ValueError("Adaptive TSDF volume exceeds the supported grid coordinate range")
    return (coords[..., 0] << 42) | (coords[..., 1] << 21) | coords[..., 2]


def _unpack(keys):
    keys = np.asarray(keys, dtype=np.int64)
    return (
        np.stack((keys >> 42, (keys >> 21) & _KEY_MASK, keys & _KEY_MASK), axis=-1) - _KEY_OFFSET
    ).astype(np.int32)


def _offsets(size):
    z, y, x = np.indices((size, size, size), dtype=np.float32)
    return np.column_stack((x.ravel(), y.ravel(), z.ravel()))


def _world_points(rows, cols, depth, intrinsic, camera):
    rays = (
        np.column_stack(
            (
                (cols - intrinsic[0, 2]) / intrinsic[0, 0],
                (rows - intrinsic[1, 2]) / intrinsic[1, 1],
                np.ones(len(rows), dtype=np.float32),
            )
        )
        @ camera[:3, :3].T
    )
    return rays * depth[:, None] + camera[:3, 3], rays


def _independent_views(directions, count):
    distinct = []
    for direction in directions:
        if all(np.dot(direction, other) < 0.966 for other in distinct):
            distinct.append(direction)
    return len(distinct) >= count


def _on_same_plane(first, second, max_distance, min_cosine):
    center, normal = first
    other_center, other_normal = second
    difference = other_center - center
    return (
        abs(normal @ other_normal) >= min_cosine
        and abs(normal @ difference) <= max_distance
        and abs(other_normal @ difference) <= max_distance
    )


class AdaptiveGrid:
    def __init__(self, voxel, truncation, settings, device, scratch):
        self.voxel = voxel
        self.truncation = truncation
        self.block_width = _BLOCK * voxel
        self.settings = settings
        self.device = torch.device(device)
        self.scratch = Path(scratch)
        self.views = []
        self.holdout = []
        self.planes = defaultdict(list)
        self.features = defaultdict(list)
        self.resolution = {}

    def add_view(self, depth, intrinsic, extrinsic, core_depth, *, held_out=False):
        """Record a rendered view and sparse blocks touched by its truncation band."""
        camera = np.linalg.inv(extrinsic).astype(np.float32)
        intrinsic = np.asarray(intrinsic, dtype=np.float32)
        extrinsic = np.asarray(extrinsic, dtype=np.float32)
        if held_out:
            rows, cols = np.nonzero(core_depth[::12, ::12])
            if len(rows):
                points, rays = _world_points(
                    rows * 12, cols * 12, core_depth[rows * 12, cols * 12], intrinsic, camera
                )
                self.holdout.append(
                    (
                        camera[:3, 3].copy(),
                        points,
                        rays,
                        np.column_stack((rows, cols)),
                        ((core_depth.shape[0] + 11) // 12, (core_depth.shape[1] + 11) // 12),
                    )
                )
            return
        rows, cols = np.nonzero(core_depth)
        if not len(rows):
            return
        rows, cols = rows[::2], cols[::2]
        observed = core_depth[rows, cols]
        points, rays = _world_points(rows, cols, observed, intrinsic, camera)
        count = max(2, math.ceil(4 * self.truncation / self.block_width) + 1)
        # One voxel of padding covers nearest-pixel reprojection and block corners.
        extent = self.truncation + self.voxel
        keys = np.unique(
            np.concatenate(
                [
                    np.unique(_pack(np.floor((points + rays * delta) / self.block_width)))
                    for delta in np.linspace(-extent, extent, count, dtype=np.float32)
                ]
            )
        )
        self._store_view(core_depth, intrinsic, extrinsic, keys)
        if self.settings["enabled"]:
            self._classify_view(depth, core_depth, intrinsic, camera)

    def _store_view(self, depth, intrinsic, extrinsic, keys):
        path = self.scratch / f"view-{len(self.views):05d}.npy"
        np.save(path, depth, allow_pickle=False)
        self.views.append((path, intrinsic, extrinsic, keys))

    def _classify_view(self, depth, core_depth, intrinsic, camera):
        sampled = core_depth[::4, ::4]
        row, col = np.nonzero(sampled)
        rows, cols = row * 4, col * 4
        points, _ = _world_points(rows, cols, depth[rows, cols], intrinsic, camera)
        self._record_planes(points, camera[:3, 3])

        # Detect foreground depth steps independently of the plane-fit percentiles.
        # Use the unmasked image for neighbors so tile ownership does not create edges.
        for axis in (0, 1):
            image = depth if axis == 0 else depth.T
            owned = core_depth if axis == 0 else core_depth.T
            near, far = image[1:-2], image[2:-1]
            before, after = image[:-3], image[3:]
            jump = far - near
            threshold = 0.75 * self.voxel
            expected_first = np.where(before > 0, np.abs(near - before), 0)
            expected_second = np.where(after > 0, np.abs(after - far), 0)
            first = (owned[1:-2] > 0) & (
                (far == 0) | ((jump > threshold) & (jump > 2.5 * expected_first))
            )
            second = (owned[2:-1] > 0) & (
                (near == 0) | ((-jump > threshold) & (-jump > 2.5 * expected_second))
            )
            for mask, shift in ((first, 1), (second, 2)):
                along, across = np.nonzero(mask)
                along += shift
                rows, cols = (along, across) if axis == 0 else (across, along)
                if len(rows):
                    edge_points, _ = _world_points(rows, cols, depth[rows, cols], intrinsic, camera)
                    self._record_features(edge_points, camera[:3, 3])

    def _record_features(self, points, eye):
        keys, counts = np.unique(
            _pack(np.floor(points / self.block_width + 1e-5)), return_counts=True
        )
        keys = keys[counts >= 3]
        for key, center in zip(keys, (_unpack(keys) + 0.5) * self.block_width, strict=True):
            direction = eye - center
            self.features[int(key)].append(direction / max(np.linalg.norm(direction), 1e-10))

    def _record_planes(self, points, eye):
        if len(points) < 12:
            return
        keys = _pack(np.floor(points / self.block_width + 1e-5))
        order = np.argsort(keys, kind="stable")
        unique, starts, counts = np.unique(keys[order], return_counts=True, return_index=True)
        ordered = points[order]
        centers = np.add.reduceat(ordered, starts, axis=0) / counts[:, None]
        group = np.repeat(np.arange(len(unique)), counts)
        centered = ordered - centers[group]
        products = centered[:, :, None] * centered[:, None, :]
        covariance = np.add.reduceat(products, starts, axis=0) / counts[:, None, None]
        eigenvalues, vectors = np.linalg.eigh(covariance)
        normals = vectors[:, :, 0]
        residuals = np.abs(np.einsum("ij,ij->i", centered, normals[group]))
        residual_order = np.lexsort((residuals, group))
        p95 = residuals[residual_order[starts + np.ceil(0.95 * counts).astype(int) - 1]]
        max_dist = self.settings["max_plane_distance_p95_voxels"] * self.voxel
        min_cosine = math.cos(math.radians(self.settings["max_normal_angle_p95_degrees"]))
        vertical = np.abs(normals[:, 2])
        candidates = (
            (counts >= 12)
            & (eigenvalues[:, 1] >= (self.voxel * 0.5) ** 2)
            & ((vertical >= min_cosine) | (vertical <= math.sqrt(1 - min_cosine**2)))
            & (p95 <= max_dist)
        )
        directions = eye - centers[candidates]
        directions /= np.maximum(np.linalg.norm(directions, axis=1, keepdims=True), 1e-10)
        for key, center, normal, direction, distance in zip(
            unique[candidates],
            centers[candidates],
            normals[candidates],
            directions,
            p95[candidates],
            strict=True,
        ):
            self.planes[int(key)].append((center, normal, direction, float(distance)))

    def _separate_surfaces(self, records, reference, min_cosine):
        center, normal = reference[:2]
        aligned = sorted(
            (
                (float((record[0] - center) @ normal), index)
                for index, record in enumerate(records)
                if abs(record[1] @ normal) >= min_cosine
            ),
        )
        if len(aligned) < 4:
            return False
        offsets = np.asarray([item[0] for item in aligned])
        for split in np.flatnonzero(np.diff(offsets) >= 0.5 * self.voxel) + 1:
            if min(split, len(aligned) - split) < 2:
                continue
            if _independent_views(
                (records[index][2] for _, index in aligned[:split]), 2
            ) and _independent_views((records[index][2] for _, index in aligned[split:]), 2):
                return True
        return False

    def _assign_levels(self, keys):
        if not self.settings["enabled"]:
            return {int(key): 1 for key in keys}
        resolution = {int(key): 1 for key in keys}
        min_cosine = math.cos(math.radians(self.settings["max_normal_angle_p95_degrees"]))
        max_dist = self.settings["max_plane_distance_p95_voxels"] * self.voxel
        planes = {}
        feature_keys = {
            key for key, directions in self.features.items() if _independent_views(directions, 2)
        }
        for key, records in self.planes.items():
            if key not in resolution or len(records) < self.settings["min_supporting_views"]:
                continue
            reference = min(records, key=lambda record: record[3])
            # Distinct nearly parallel surfaces can remain hidden from the pixel-edge detector.
            if self._separate_surfaces(records, reference, min_cosine):
                feature_keys.add(key)
                continue
            # All accepted fits contribute to the angle and plane-distance percentiles.
            distances = [
                abs((record[0] - reference[0]) @ reference[1]) + record[3] for record in records
            ]
            cosines = [abs(record[1] @ reference[1]) for record in records]
            supporting = [
                record[2]
                for record, distance, cosine in zip(records, distances, cosines, strict=True)
                if distance <= max_dist and cosine >= min_cosine
            ]
            if (
                np.percentile(distances, 95) <= max_dist
                and np.percentile(cosines, 5) >= min_cosine
                and _independent_views(supporting, self.settings["min_supporting_views"])
            ):
                planes[key] = reference[:2]

        for key in feature_keys & resolution.keys():
            resolution[key] = 0
        # A block-width neighborhood is a conservative buffer around the observed
        # feature and the outside edge of a plane, including unobserved space.
        margin = self.settings["feature_margin_coarse_voxels"] * 2 * self.voxel
        radius = max(1, math.ceil(margin / self.block_width))
        offsets = np.asarray(list(itertools.product(range(-radius, radius + 1), repeat=3)))
        remaining = set(planes)
        for seed in sorted(remaining):
            if seed not in remaining:
                continue
            remaining.remove(seed)
            patch = {seed}
            frontier = [seed]
            while frontier:
                key = frontier.pop()
                for neighbor in _pack(_unpack(key) + _NEIGHBORS):
                    neighbor = int(neighbor)
                    if neighbor in remaining and _on_same_plane(
                        planes[key], planes[neighbor], max_dist, min_cosine
                    ):
                        remaining.remove(neighbor)
                        patch.add(neighbor)
                        frontier.append(neighbor)
            dominant_axis = int(np.argmax(np.abs(planes[seed][1])))
            members = sorted(patch)
            coords = _unpack(members)
            projected = np.delete(coords, dominant_axis, axis=1)
            area = len(np.unique(projected, axis=0)) * self.block_width**2
            if area < self.settings["min_plane_area"] * (self.voxel / self.input_voxel) ** 2:
                continue
            planar_offsets = offsets[offsets[:, dominant_axis] == 0]
            footprint = {tuple(point) for point in projected}
            for key, coord in zip(members, coords, strict=True):
                # Test the projected footprint, not empty cells above and below a plane.
                neighbors = np.delete(coord + planar_offsets, dominant_axis, axis=1)
                blocked = any(int(other) in feature_keys for other in _pack(coord + offsets))
                if (
                    resolution[key]
                    and not blocked
                    and all(tuple(p) in footprint for p in neighbors)
                ):
                    resolution[key] = 2
        return resolution

    def finish(self, input_voxel, profiler=None):
        self.input_voxel = input_voxel
        observed_keys = [view[3] for view in self.views if len(view[3])]
        if not observed_keys:
            return np.empty((0, 3)), np.empty((0, 3), dtype=np.int64), {}
        keys = np.unique(np.concatenate(observed_keys))
        started = time.perf_counter()
        self.resolution = self._assign_levels(keys)
        self.planes.clear()
        self.features.clear()
        if profiler is not None:
            profiler.record("adaptive_resolution_selection", time.perf_counter() - started)
            profiler.set_stage("tsdf_integration")
        started = time.perf_counter()
        values, weights, indices = self._integrate(keys)
        if profiler is not None:
            profiler.record("tsdf_integration", time.perf_counter() - started)
            profiler.set_stage("mesh_extraction")
        started = time.perf_counter()
        vertices, faces = self._extract(values, weights, indices)
        if profiler is not None:
            profiler.record("mesh_extraction", time.perf_counter() - started)
        metrics = {"levels": {}}
        for level, (block_values, block_weights) in enumerate(zip(values, weights, strict=True)):
            size = self._native_size(level)
            # Positive end planes are interpolation support and are accounted for separately.
            occupied = np.count_nonzero(block_weights[:, :-1, :-1, :-1])
            metrics["levels"][str(level)] = {
                "voxel_size": input_voxel * (0.5, 1.0, 2.0)[level],
                "blocks": len(block_values),
                "occupied_voxels": int(occupied),
                "allocated_samples": len(block_values) * (size + 1) ** 3,
            }
        np.savez_compressed(
            self.scratch / "resolution.npz",
            blocks=_unpack(keys),
            levels=np.asarray([self.resolution[int(key)] for key in keys], dtype=np.uint8),
            block_width=np.asarray(self.block_width),
        )
        return vertices, faces, metrics

    def save_holdout(self, path, scale, transform, origin):
        if not self.holdout:
            return
        eyes, points, rays, pixels, shapes = zip(*self.holdout, strict=True)
        counts = np.asarray([len(view) for view in points])
        points = np.concatenate(points)
        keys = _pack(np.floor(points / self.block_width))
        levels = np.asarray([self.resolution.get(int(key), 1) for key in keys], dtype=np.uint8)
        np.savez_compressed(
            path,
            eyes=(np.asarray(eyes) / scale) @ transform + origin,
            points=(points / scale) @ transform + origin,
            directions=np.concatenate(rays) @ transform,
            counts=counts,
            levels=levels,
            pixels=np.concatenate(pixels),
            shapes=np.asarray(shapes),
        )

    @staticmethod
    def _native_size(level):
        return (16, 8, 4)[level]

    def _integrate(self, keys):
        levels = np.asarray([self.resolution[int(key)] for key in keys], dtype=np.int8)
        local_indices = np.empty(len(keys), dtype=np.int64)
        values, weights, indices = [], [], {}
        sample_bytes = sum(
            int(np.count_nonzero(levels == level)) * (self._native_size(level) + 1) ** 3 * 8
            for level in range(3)
        )
        for level in range(3):
            selected = keys[levels == level]
            local_indices[levels == level] = np.arange(len(selected))
            indices.update({int(key): (level, i) for i, key in enumerate(selected)})
            size = self._native_size(level) + 1
            shape = (len(selected), size, size, size)
            if len(selected) and sample_bytes > 2 * 1024**3:
                values.append(
                    np.memmap(
                        self.scratch / f"level-{level}-distance.bin",
                        mode="w+",
                        dtype=np.float32,
                        shape=shape,
                    )
                )
                weights.append(
                    np.memmap(
                        self.scratch / f"level-{level}-weight.bin",
                        mode="w+",
                        dtype=np.float32,
                        shape=shape,
                    )
                )
            else:
                values.append(np.zeros(shape, dtype=np.float32))
                weights.append(np.zeros(shape, dtype=np.float32))
        offsets = [
            torch.as_tensor(_offsets(self._native_size(level) + 1), device=self.device)
            * (self.block_width / self._native_size(level))
            for level in range(3)
        ]
        log(f"[tsdf] integrating {len(keys):,} adaptive blocks from {len(self.views):,} views")
        for path, intrinsic, extrinsic, view_keys in self.views:
            rows = np.searchsorted(keys, view_keys)
            depth = torch.as_tensor(np.load(path, allow_pickle=False), device=self.device)
            camera = torch.as_tensor(extrinsic, device=self.device)
            for level in range(3):
                selection = rows[levels[rows] == level]
                groups = local_indices[selection]
                coordinates = _unpack(keys[selection])
                batch_size = max(1, 400_000 // len(offsets[level]))
                for start in range(0, len(groups), batch_size):
                    group = groups[start : start + batch_size]
                    origins = (
                        torch.as_tensor(
                            coordinates[start : start + batch_size],
                            dtype=torch.float32,
                            device=self.device,
                        )
                        * self.block_width
                    )
                    points = origins[:, None] + offsets[level][None, :]
                    projection = points @ camera[:3, :3].T + camera[:3, 3]
                    z = projection[..., 2].clamp_min(1e-8)
                    col = torch.round(
                        projection[..., 0] / z * intrinsic[0, 0] + intrinsic[0, 2]
                    ).long()
                    row = torch.round(
                        projection[..., 1] / z * intrinsic[1, 1] + intrinsic[1, 2]
                    ).long()
                    height, width = depth.shape
                    visible = (
                        (projection[..., 2] > 0)
                        & (row >= 0)
                        & (row < height)
                        & (col >= 0)
                        & (col < width)
                    )
                    observed = depth[row.clamp(0, height - 1), col.clamp(0, width - 1)]
                    sdf = observed - z
                    valid = visible & (observed > 0) & (sdf.abs() <= self.truncation)
                    size = self._native_size(level) + 1
                    shape = (-1, size, size, size)
                    # A smooth, compact distance weight reduces interference from adjacent surfaces.
                    weight = torch.where(
                        valid, torch.exp(-2 * sdf.square() / self.truncation**2), 0
                    )
                    values[level][group] += (weight * sdf).cpu().numpy().reshape(shape)
                    weights[level][group] += weight.cpu().numpy().reshape(shape)
        return values, weights, indices

    def _extract(self, values, weights, indices):
        import open3d as o3d

        if not indices:
            return np.empty((0, 3)), np.empty((0, 3), dtype=np.int64)
        logical_size = _BLOCK * (2 if self.settings["enabled"] else 1)
        logical_voxel = self.block_width / logical_size
        device = o3d.core.Device(
            f"CUDA:{self.device.index or 0}" if self.device.type == "cuda" else "CPU:0"
        )
        coordinates = _unpack(list(indices))
        groups = defaultdict(list)
        chunk_size = 6
        for coord in coordinates:
            groups[tuple(coord // chunk_size)].append(coord)

        merge_parts = []
        vertex_path = self.scratch / "vertices.bin"
        face_path = self.scratch / "faces.bin"
        vertex_count = face_count = 0
        log(f"[tsdf] extracting {len(groups):,} shared mesh chunks")
        # An Open3D block stores samples for [lower, upper). Include neighboring
        # sample blocks so every owned edge and face can be extracted at the boundary.
        chunk_width = chunk_size * self.block_width
        with vertex_path.open("wb") as vertex_file, face_path.open("wb") as face_file:
            for chunk_index, (chunk, owned) in enumerate(groups.items(), 1):
                if chunk_index % 256 == 0:
                    log(f"[tsdf] extracted {chunk_index:,}/{len(groups):,} mesh chunks")
                owned = np.asarray(owned)
                halo = np.unique(_pack(owned[:, None] + _NEIGHBORS[None, :]).ravel())
                selected = [int(key) for key in halo if key in indices]
                block_coordinates = _unpack(selected)
                grid = o3d.t.geometry.VoxelBlockGrid(
                    ("tsdf", "weight"),
                    (o3d.core.float32,) * 2,
                    ((1,),) * 2,
                    logical_voxel,
                    logical_size,
                    len(selected),
                    device,
                )
                coordinates_tensor = o3d.core.Tensor(block_coordinates, o3d.core.int32, device)
                hashmap = grid.hashmap()
                hashmap.activate(coordinates_tensor)
                slots, _ = hashmap.find(coordinates_tensor)
                samples, support = self._logical_blocks(
                    selected, values, weights, indices, logical_size
                )
                grid.attribute("tsdf")[slots.to(o3d.core.int64)] = o3d.core.Tensor(
                    samples[..., None], device=device
                )
                grid.attribute("weight")[slots.to(o3d.core.int64)] = o3d.core.Tensor(
                    support[..., None], device=device
                )
                try:
                    mesh = grid.extract_triangle_mesh(weight_threshold=0.5)
                except RuntimeError as error:
                    # Open3D CUDA can reject the empty color tensor when no cells cross zero.
                    if "Tensor has shape {0}" not in str(error):
                        raise
                    continue
                if mesh.is_empty():
                    continue
                vertices = mesh.vertex.positions.cpu().numpy()
                faces = mesh.triangle.indices.cpu().numpy()
                centroids = vertices[faces].mean(axis=1, dtype=np.float64)
                owners = (
                    np.floor(centroids / self.block_width + 1e-8).astype(np.int32) // chunk_size
                )
                faces = faces[np.all(owners == chunk, axis=1)]
                if not len(faces):
                    continue
                used, local = np.unique(faces, return_inverse=True)
                part = vertices[used]
                lattice_position = part.astype(np.float64) / logical_voxel
                chunk_position = lattice_position / (chunk_width / logical_voxel)
                on_chunk_plane = np.any(
                    np.abs(chunk_position - np.rint(chunk_position))
                    <= 2e-4 * logical_voxel / chunk_width,
                    axis=1,
                )
                on_lattice_vertex = (
                    np.max(np.abs(lattice_position - np.rint(lattice_position)), axis=1) <= 2e-4
                )
                merge_parts.append(
                    np.flatnonzero(on_chunk_plane | on_lattice_vertex) + vertex_count
                )
                if vertex_count + len(used) > np.iinfo(np.int32).max:
                    raise ValueError("Adaptive TSDF mesh exceeds the supported vertex index range")
                part.tofile(vertex_file)
                (local.reshape(-1, 3) + vertex_count).astype(np.int32).tofile(face_file)
                vertex_count += len(used)
                face_count += len(faces)
        if not face_count:
            return np.empty((0, 3)), np.empty((0, 3), dtype=np.int64)
        vertices = np.memmap(vertex_path, mode="r", dtype=np.float32, shape=(vertex_count, 3))
        faces = np.memmap(face_path, mode="r+", dtype=np.int32, shape=(face_count, 3))
        vertices, faces = _merge_grid_edges(
            vertices, faces, logical_voxel, np.concatenate(merge_parts)
        )
        return vertices, faces

    def _logical_blocks(self, selected, values, weights, indices, logical_size):
        shape = (len(selected), logical_size, logical_size, logical_size)
        samples = np.zeros(shape, dtype=np.float32)
        support = np.zeros(shape, dtype=np.float32)
        for level in range(3):
            pairs = [
                (slot, index)
                for slot, key in enumerate(selected)
                for selected_level, index in [indices[key]]
                if selected_level == level
            ]
            if not pairs:
                continue
            slots, native = np.asarray(pairs).T
            native_size = self._native_size(level)
            value = values[level][native]
            weight = weights[level][native]
            valid = weight > 0
            mean = np.divide(value, weight, out=np.zeros_like(value), where=valid)
            if logical_size == native_size:
                samples[slots] = mean[:, :-1, :-1, :-1]
                support[slots] = valid[:, :-1, :-1, :-1]
                continue
            # Trilinear interpolation keeps the sign and treats unknown corners as
            # unknown. The half-open logical block gives each sample a single owner.
            position = np.arange(logical_size, dtype=np.float32) * native_size / logical_size
            lower = position.astype(int)
            fraction = position - lower
            interpolated = np.zeros((len(slots), *shape[1:]), dtype=np.float32)
            complete = np.ones(interpolated.shape, dtype=bool)
            for z, y, x in itertools.product((0, 1), repeat=3):
                blend = (
                    (fraction if z else 1 - fraction)[:, None, None]
                    * (fraction if y else 1 - fraction)[None, :, None]
                    * (fraction if x else 1 - fraction)[None, None, :]
                )
                corner = np.ix_(np.arange(len(slots)), lower + z, lower + y, lower + x)
                interpolated += mean[corner] * blend
                complete &= valid[corner] | (blend == 0)
            samples[slots] = interpolated
            support[slots] = complete
        # Give exact zero a consistent sign so adjacent chunks agree on grid vertices.
        samples[(support > 0) & (samples == 0)] = np.finfo(np.float32).eps * self.voxel
        return samples, support

    def transition_boundary_length(self, vertices, boundary_edges):
        if not self.settings["enabled"] or not len(boundary_edges):
            return 0.0
        endpoints = vertices[boundary_edges]
        coords = np.floor(endpoints.mean(axis=1) / self.block_width).astype(np.int32)
        keys = _pack(coords)
        resolution = np.asarray([self.resolution.get(int(key), -1) for key in keys])
        transition = np.zeros(len(endpoints), dtype=bool)
        for offset in _FACE_NEIGHBORS:
            axis = int(np.flatnonzero(offset)[0])
            plane = (coords[:, axis] + (offset[axis] == 1)) * self.block_width
            near = np.abs(endpoints[:, :, axis] - plane[:, None]).max(axis=1) <= self.voxel
            selected = np.flatnonzero(near & (resolution >= 0))
            neighbors = np.asarray(
                [self.resolution.get(int(key), -1) for key in _pack(coords[selected] + offset)]
            )
            transition[selected] |= (neighbors >= 0) & (neighbors != resolution[selected])
        return float(
            np.linalg.norm(endpoints[transition, 1] - endpoints[transition, 0], axis=1).sum()
        )


def _merge_grid_edges(vertices, faces, voxel, merge_indices):
    # Open3D shares the edges within each chunk. Only chunk boundaries and
    # crossings at exact lattice vertices can have duplicate positions.
    scaled = vertices[merge_indices].astype(np.float64) / voxel
    rounded = np.rint(scaled)
    axis = np.argmax(np.abs(scaled - rounded), axis=1)
    row = np.arange(len(scaled))
    edges = rounded.astype(np.int32)
    edges[row, axis] = np.floor(scaled[row, axis]).astype(np.int32)
    # The same crossing belongs to a lattice edge regardless of extraction chunk.
    lattice_vertex = np.max(np.abs(scaled - rounded), axis=1) <= 2e-4
    edges[lattice_vertex] = rounded[lattice_vertex].astype(np.int32)
    axis[lattice_vertex] = 3
    keys = np.column_stack((edges, axis.astype(np.int32)))
    _, first, inverse = np.unique(keys, axis=0, return_index=True, return_inverse=True)
    retain = np.ones(len(vertices), dtype=bool)
    retain[merge_indices] = False
    retain[merge_indices[first]] = True
    mapping = np.cumsum(retain, dtype=np.int32) - 1
    mapping[merge_indices] = mapping[merge_indices[first[inverse]]]
    written = 0
    for start in range(0, len(faces), 1_000_000):
        remapped = mapping[faces[start : start + 1_000_000]]
        valid = (
            (remapped[:, 0] != remapped[:, 1])
            & (remapped[:, 0] != remapped[:, 2])
            & (remapped[:, 1] != remapped[:, 2])
        )
        selected = remapped[valid]
        faces[written : written + len(selected)] = selected
        written += len(selected)
    return vertices[retain], faces[:written]
