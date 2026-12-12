"""Replay saved virtual depths to evaluate 2:1 TSDF grids in input units."""

import argparse
import itertools
import json
import math
import resource
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
import yaml

from gs_tiled_depth.meshio import mesh_from_arrays, save_mesh_atomic
from gs_tiled_depth.stitched import _UP_Y_TO_Z
from gs_tiled_depth.tile_mesh import _boundary_edges

VOXEL = 0.05
WIDTH = 8 * VOXEL
TRUNCATION = 0.20
COSINE = math.cos(math.radians(12))
_MIN_MESH_SUPPORT = 0.65
_KEY_OFFSET = 1 << 20
_KEY_MASK = 2 * _KEY_OFFSET - 1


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


def _world_points(rows, cols, depth, intrinsic, camera):
    rays = (
        np.column_stack(
            (
                (cols + 0.5 - intrinsic[0, 2]) / intrinsic[0, 0],
                (rows + 0.5 - intrinsic[1, 2]) / intrinsic[1, 1],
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


def view(path):
    with np.load(path) as data:
        scale = float(data["normalization_scale"])
        depth = data["depth"] / scale
        k = data["intrinsic"]
        t = data["world_to_camera"].copy()
        t[:3, 3] /= scale
        lower, upper = data["core_lower"] / scale, data["core_upper"] / scale
    camera = np.linalg.inv(t)
    rows, cols = np.nonzero(depth)
    points, _ = _world_points(rows, cols, depth[rows, cols], k, camera)
    xyz = points[:, : len(lower)]
    keep = ((xyz >= lower) & (xyz < upper)).all(1)
    core = depth.copy()
    core[rows[~keep], cols[~keep]] = 0
    return depth, core, k, camera


class Classifier:
    def __init__(self):
        self.planes = defaultdict(list)
        self.features = defaultdict(list)
        self.stats = Counter()

    def _classify_view(self, depth, core_depth, intrinsic, camera):
        sampled = core_depth[::2, ::2]
        row, col = np.nonzero(sampled)
        rows, cols = row * 2, col * 2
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
            threshold = 0.75 * VOXEL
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
        keys, counts = np.unique(_pack(np.floor(points / 0.1 + 1e-5)), return_counts=True)
        keys = keys[counts >= 3]
        for key, center in zip(keys, (_unpack(keys) + 0.5) * 0.1, strict=True):
            direction = eye - center
            self.features[int(key)].append(direction / max(np.linalg.norm(direction), 1e-10))

    def _record_planes(self, points, eye):
        if len(points) < 12:
            return
        keys = _pack(np.floor(points / WIDTH + 1e-5))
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
        max_dist = 0.5 * VOXEL
        min_cosine = COSINE
        vertical = np.abs(normals[:, 2])
        candidates = (
            (counts >= 12)
            & (eigenvalues[:, 1] >= (VOXEL * 0.5) ** 2)
            & ((vertical >= min_cosine) | (vertical <= math.sqrt(1 - min_cosine**2)))
            & (p95 <= max_dist)
        )
        self.stats["view_fits_rejected"] += int((~candidates).sum())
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
        for split in np.flatnonzero(np.diff(offsets) >= 0.5 * VOXEL) + 1:
            if min(split, len(aligned) - split) < 2:
                continue
            if _independent_views(
                (records[index][2] for _, index in aligned[:split]), 2
            ) and _independent_views((records[index][2] for _, index in aligned[split:]), 2):
                return True
        return False

    def select(self):
        planes = {}
        for key, records in self.planes.items():
            if len(records) < 3:
                self.stats["too_few_views"] += 1
                continue
            # Prefer the best-fitting plane with support from three directions.
            records = sorted(records, key=lambda r: (r[3], *r[2]))
            if self._separate_surfaces(records, records[0], COSINE):
                self.stats["separate_surfaces"] += 1
                continue
            for record in records:
                support = [
                    r[2] for r in records if _on_same_plane(record[:2], r[:2], 0.025, COSINE)
                ]
                if _independent_views(support, 3):
                    planes[key] = record[:2]
                    break
            else:
                self.stats["inconsistent_views"] += 1
        self.stats["supported"] = len(planes)
        # Distance from a 0.10 feature bin center to the nearest block face.
        blocked = set()
        feature = [k for k, v in self.features.items() if _independent_views(v, 2)]
        for point in _unpack(feature):
            lo = (point - 2) // 4
            hi = (point + 2) // 4
            blocked.update(
                itertools.product(*(range(a, b + 1) for a, b in zip(lo, hi, strict=True)))
            )
        remaining = set(planes)
        coarse = set()
        offsets = np.array(list(itertools.product((-1, 0, 1), repeat=3)))
        for seed in sorted(planes):
            if seed not in remaining:
                continue
            remaining.remove(seed)
            patch = [seed]
            for key in patch:
                for other in _pack(_unpack(key) + offsets):
                    if other in remaining and _on_same_plane(
                        planes[key], planes[other], 0.025, COSINE
                    ):
                        remaining.remove(other)
                        patch.append(other)
            axis = np.argmax(abs(planes[seed][1]))
            coords = _unpack(patch)
            projected = np.delete(coords, axis, 1)
            footprint = set(map(tuple, projected))
            if len(footprint) * WIDTH**2 < 1:
                self.stats["small_patch"] += len(patch)
                continue
            for key, coord, (x, y) in zip(patch, coords, projected, strict=True):
                if tuple(coord) in blocked:
                    self.stats["feature_margin"] += 1
                elif not all(
                    n in footprint for n in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1))
                ):
                    self.stats["patch_edge"] += 1
                else:
                    coarse.add(key)
        self.stats["coarse"] = len(coarse)
        return np.array(sorted(coarse), dtype=np.int64), np.array(feature, dtype=np.int64)


def prepare(root, paths):
    classifier = Classifier()
    cache = root / "replay"
    if not paths:
        raise ValueError("No saved views found in baseline_artifacts")
    # Never mix views from different reconstructions.
    cache.mkdir()
    surface = []
    elapsed = 0
    for i, path in enumerate(paths):
        depth, core, k, camera = view(path)
        if not core.any():
            continue
        if int(path.stem.split("_")[1]) % 8 == 7:
            continue
        rows, cols = np.nonzero(core)
        points, rays = _world_points(rows, cols, core[rows, cols], k, camera)
        touched = np.unique(_pack(np.floor(points / WIDTH)))
        surface.append(touched)
        keys = np.unique(
            np.concatenate(
                [touched]
                + [_pack(np.floor((points + rays * d) / WIDTH)) for d in (-TRUNCATION, TRUNCATION)]
            )
        )
        np.savez(cache / f"{i:06d}.npz", depth=core, k=k, t=np.linalg.inv(camera), keys=keys)
        start = time.perf_counter()
        classifier._classify_view(depth, core, k, camera)
        elapsed += time.perf_counter() - start
        if i % 100 == 0:
            print("View", i, flush=True)
    start = time.perf_counter()
    coarse, features = classifier.select()
    elapsed += time.perf_counter() - start
    if not surface:
        raise ValueError("No observed surface in training views")
    surface = np.unique(np.concatenate(surface))
    stats = dict(
        classifier.stats,
        surface_blocks=len(surface),
        coarse_fraction=len(coarse) / len(surface),
        classification_seconds=elapsed,
    )
    print(stats, flush=True)
    (root / "classification.json").write_text(json.dumps(stats, indent=2))
    np.savez(root / "selection.npz", coarse=coarse, features=features, surface=surface)


def _layout(step, size=8):
    # A node belongs to the block on its positive side. Keep the three
    # lower faces at fine spacing to serve adjacent fine cells.
    xyz = np.indices((size,) * 3).reshape(3, -1).T
    mask = (xyz % step == 0).all(1) | (xyz == 0).any(1)
    lookup = np.full(size**3, -1, dtype=np.int32)
    lookup[mask] = np.arange(mask.sum())
    return xyz[mask], lookup


def fuse(paths, blocks, steps, device, size=8):
    layouts = [_layout(s, size)[0] for s in (1, 2)]
    starts = np.r_[0, np.cumsum(np.where(steps == 1, len(layouts[0]), len(layouts[1])))]
    sums = torch.zeros(int(starts[-1]), device=device)
    weights = torch.zeros_like(sums)
    offsets = [torch.tensor(x, device=device, dtype=torch.float32) for x in layouts]
    for path in paths:
        with np.load(path) as data:
            ids = np.searchsorted(blocks, data["keys"])
            depth = torch.as_tensor(data["depth"], device=device, dtype=torch.float32)
            k = data["k"]
            t = torch.as_tensor(data["t"], device=device, dtype=torch.float32)
        h, w = depth.shape
        for step, local in enumerate(offsets, 1):
            subset = ids[steps[ids] == step]
            for i in range(0, len(subset), (32768 // size)):
                group = subset[i : i + (32768 // size)]
                origins = torch.as_tensor(_unpack(blocks[group]) * size, device=device)
                xyz = (origins[:, None] + local) * (WIDTH / size)
                camera = xyz @ t[:3, :3].T + t[:3, 3]
                z = camera[..., 2].clamp_min(1e-8)
                u = (camera[..., 0] / z * k[0, 0] + k[0, 2]).floor().long()
                v = (camera[..., 1] / z * k[1, 1] + k[1, 2]).floor().long()
                observed = depth[v.clamp(0, h - 1), u.clamp(0, w - 1)]
                sdf = observed - z
                valid = (
                    (camera[..., 2] > 0)
                    & (u >= 0)
                    & (v >= 0)
                    & (u < w)
                    & (v < h)
                    & (observed > 0)
                    & (sdf.abs() <= TRUNCATION)
                )
                index = torch.as_tensor(starts[group], device=device)[:, None] + torch.arange(
                    len(local), device=device
                )
                weight = torch.where(valid, torch.exp(-0.5 * (sdf / VOXEL).square()), 0.0)
                sums[index] += weight * sdf
                weights[index] += weight
    occupied = int(torch.count_nonzero(weights))
    sums /= weights
    # A coarse edge can straddle the surface with one endpoint two fine
    # voxels away. Require weak support there, strong support at one end.
    sums[weights < 0.15] = torch.nan
    return sums, weights >= _MIN_MESH_SUPPORT, starts, occupied


def _stencil(step, size):
    """Endpoints and cyclic incident unit cells for each native edge."""
    nodes = np.indices((size // step + 1,) * 3).reshape(3, -1).T * step
    edges = []
    for axis in range(3):
        a = nodes[nodes[:, axis] < size]
        b = a + np.eye(3, dtype=int)[axis] * step
        ring = np.roll([[0, -1, -1], [0, 0, -1], [0, 0, 0], [0, -1, 0]], axis, axis=1)
        edges.append((a, b, a[:, None, :] + ring))
    return nodes, tuple(np.concatenate([e[i] for e in edges]) for i in range(3))


def _local(x, size):
    return (x % size) @ np.array([size**2, size, 1])


def _neighbor(x, size):
    return (x // size + 1) @ np.array([9, 3, 1])


def crossings(blocks, steps, values, starts, strong, size=8):
    """Emit each minimal sign-changing edge once, owned by its first finest block."""
    device = values.device

    def tensor(x):
        return torch.as_tensor(x, device=device)

    neighbors = np.indices((3, 3, 3)).reshape(3, -1).T - 1
    lookup = tensor(np.stack([_layout(s, size)[1] for s in (1, 2)]))
    bases = tensor(starts[:-1])
    levels = tensor(steps.astype(np.int64))
    for step in (1, 2):
        subset = np.flatnonzero(steps == step)
        if not len(subset):
            continue
        nodes, (a, b, cells) = _stencil(step, size)
        side = size // step + 1
        ia, ib = [tensor((x // step) @ np.array([side**2, side, 1])) for x in (a, b)]
        corners = tensor(_neighbor(nodes, size))
        local = tensor(_local(nodes, size))
        around = tensor(_neighbor(cells, size))
        cell_offsets = tensor(np.stack([_local(cells // s * s, size) for s in (1, 2)]))
        first, delta = tensor(a), tensor(b - a)
        for start in range(0, len(subset), (16384 // size)):
            ids = subset[start : start + (16384 // size)]
            origin = _unpack(blocks[ids])
            keys = _pack(origin[:, None] + neighbors)
            pos = np.searchsorted(blocks, keys).clip(max=len(blocks) - 1)
            table = tensor(np.where(blocks[pos] == keys, pos, -1))
            owners = table[:, corners]
            offsets = lookup[levels[owners] - 1, local]
            sample = bases[owners] + offsets
            grid = values[sample]
            grid[(owners < 0) | (offsets < 0)] = torch.nan
            left, right = grid[:, ia], grid[:, ib]
            supported = strong[sample]
            changes = ((left < 0) & (right >= 0)) | ((right < 0) & (left >= 0))
            row, edge = torch.where(changes & (supported[:, ia] | supported[:, ib]))
            incident = table[row[:, None], around[edge]]
            sizes = levels[incident]
            owner = torch.where(sizes == step, incident, len(blocks)).amin(1)
            keep = (incident.amin(1) >= 0) & (sizes.amin(1) == step) & (owner == tensor(ids)[row])
            row, edge, incident, sizes = row[keep], edge[keep], incident[keep], sizes[keep]
            if not len(edge):
                continue
            indices = (
                incident * size**3
                + cell_offsets[sizes - 1, edge[:, None], torch.arange(4, device=device)]
            )
            f, g = left[row, edge], right[row, edge]
            points = tensor(origin)[row] * size + first[edge] + delta[edge] * (f / (f - g))[:, None]
            indices = torch.where((f < 0)[:, None], indices, indices.flip(1))
            yield indices.cpu().numpy(), points.cpu().numpy()


def contour(blocks, steps, values, starts, strong, size=8):
    # Mass-point dual contouring: each crossing contributes to the incident
    # cells. A coarse cell can occupy two consecutive slots at a transition.
    parts = list(crossings(blocks, steps, values, starts, strong, size))
    if not parts:
        raise ValueError("No supported surface crossings")
    quads = np.concatenate([p[0] for p in parts])
    points = np.concatenate([p[1] for p in parts])
    del parts
    keys, index = np.unique(quads.ravel(), return_inverse=True)
    index = index.reshape(-1, 4)
    del quads
    vertices = np.zeros((len(keys), 3))
    weights = np.zeros(len(keys))
    for i in range(4):
        keep = index[:, i] != index[:, i - 1]
        idx = index[keep, i]
        weights += np.bincount(idx, minlength=len(keys))
        for axis in range(3):
            vertices[:, axis] += np.bincount(idx, points[keep, axis], minlength=len(keys))
    vertices /= weights[:, None]
    # Partial observations can leave adjacent cells with only one identical
    # crossing. Keep dual vertices strictly inside their own cells.
    for i in range(0, len(keys), 500000):
        part = keys[i : i + 500000]
        base = (
            _unpack(blocks[part // size**3]) * size + (part[:, None] // [size**2, size, 1]) % size
        )
        width = steps[part // size**3, None]
        chunk = vertices[i : i + len(part)]
        np.clip(chunk, base + 0.001, base + width - 0.001, out=chunk)
    vertices *= WIDTH / size
    faces = np.concatenate((index[:, [0, 1, 2]], index[:, [0, 2, 3]]))
    faces = faces[(faces != np.roll(faces, 1, axis=1)).all(1)]
    return vertices, faces


def _config(root):
    return yaml.safe_load((root.parent / "configs" / f"{root.name}.yaml").read_text())


def reconstruct(root, kind, device):
    if (root / f"{kind}.usdc").exists():
        raise FileExistsError(root / f"{kind}.usdc")
    start = time.perf_counter()
    paths = sorted((root / "replay").glob("*.npz"))
    touched = []
    for path in paths:
        with np.load(path) as data:
            touched.append(data["keys"])
    blocks = np.unique(np.concatenate(touched))
    del touched
    with np.load(root / "selection.npz") as data:
        coarse = data["coarse"]
        surface = data["surface"]
    steps = np.ones(len(blocks), dtype=np.int8)
    # The replay cache uses physical 0.40 blocks. Doubling the lattice
    # resolution keeps the same keys, camera samples and TSDF weights.
    size = 8
    if kind == "detail":
        from scipy.spatial import cKDTree

        with np.load(root / "selection.npz") as selection:
            features = selection["features"]
        if not len(features):
            raise ValueError("No corroborated features")
        size = 16
        candidates = (_unpack(features) + 0.5) * 0.1
        # Include a 0.10 margin around supported features, including tile boundaries.
        distance = cKDTree(candidates).query((_unpack(blocks) + 0.5) * WIDTH, p=np.inf)[0]
        steps[:] = np.where(distance <= WIDTH / 2 + 0.1, 1, 2)
        np.save(root / "detail_blocks.npy", blocks[steps == 1])
        print("Refined blocks", np.count_nonzero(steps == 1), flush=True)
    elif kind == "adaptive":
        if not len(coarse):
            raise ValueError("No coarse blocks selected")
        steps[np.isin(blocks, coarse)] = 2
    values, strong, starts, occupied = fuse(paths, blocks, steps, device, size)
    fused = time.perf_counter()
    print("Fused", occupied, fused - start, flush=True)
    vertices, faces = contour(blocks, steps, values, starts, strong, size)
    elapsed = time.perf_counter() - start
    stats = dict(
        occupied=occupied,
        allocated=len(values),
        faces=len(faces),
        vertices=len(vertices),
        fuse_seconds=fused - start,
        replay_seconds=elapsed,
        peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
        peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(device),
    )
    print(stats, flush=True)
    config = _config(root)
    transform = _UP_Y_TO_Z if config["scene"]["up_axis"] == "Y" else np.eye(3)
    with np.load(next((root / "baseline_artifacts").glob("*/view*.npz"))) as data:
        center = data["normalization_center"]
    if kind == "adaptive":
        import trimesh

        colors = np.where(np.isin(surface, coarse)[:, None], [255, 145, 30], [55, 145, 255])
        cloud = trimesh.points.PointCloud(
            ((_unpack(surface) + 0.5) * WIDTH + center) @ transform, colors=colors
        )
        cloud.export(str(root / "resolution_map.ply"))
    mesh = mesh_from_arrays((vertices + center) @ transform, faces)
    save_mesh_atomic(mesh, root / f"{kind}.usdc", config)
    (root / f"{kind}.json").write_text(json.dumps(stats, indent=2))


def transition_open_length(v, edges, coarse):
    """Open edges within one fine voxel of a level change, including natural boundaries."""
    length = 0.0
    for chunk in np.array_split(edges, 1 + len(edges) // 150000):
        pts = v[chunk]
        coord = np.floor(pts.mean(1) / WIDTH).astype(int)
        a = np.isin(_pack(coord), coarse)
        mask = np.zeros(len(chunk), bool)
        for delta in np.vstack([np.eye(3, dtype=int), -np.eye(3, dtype=int)]):
            axis = np.argmax(abs(delta))
            near = (
                np.max(
                    abs(pts[:, :, axis] - (coord[:, axis, None] + int(delta[axis] > 0)) * WIDTH), 1
                )
                <= VOXEL
            )
            mask[near] |= a[near] != np.isin(_pack(coord[near] + delta), coarse)
        length += np.linalg.norm(pts[mask, 0] - pts[mask, 1], axis=1).sum(dtype=float)
    return length


def evaluate(root, kind, *, quality=False):
    import open3d as o
    from pxr import Usd, UsdGeom
    from scipy.spatial import cKDTree

    p = root / f"{kind}.usdc"
    stage = Usd.Stage.Open(str(p))
    mesh = UsdGeom.Mesh.Get(stage, "/MeshAsset/Mesh")
    matrix = np.asarray(UsdGeom.XformCache().GetLocalToWorldTransform(mesh.GetPrim()))
    v = np.asarray(mesh.GetPointsAttr().Get(), dtype=np.float32)
    f = np.asarray(mesh.GetFaceVertexIndicesAttr().Get(), dtype=np.int32).reshape(-1, 3)
    if not len(f) or f.max() >= len(v) or f.min() < 0 or not np.isfinite(v).all():
        raise ValueError("Invalid USD geometry")
    print("Read back", kind, len(v), len(f), flush=True)
    paths = sorted((root / "baseline_artifacts").glob("*/view*.npz"))
    with np.load(paths[0]) as data:
        center = data["normalization_center"]
    rot = _UP_Y_TO_Z if _config(root)["scene"]["up_axis"] == "Y" else np.eye(3)
    v = ((v @ matrix[:3, :3] + matrix[3, :3]) @ rot.T - center).astype(np.float32)
    out = dict(readback=True, bytes=p.stat().st_size, faces=len(f))
    if kind != "baseline":
        with np.load(root / "selection.npz") as selection:
            features = selection["features"]
            coarse = selection["coarse"]
        if quality:
            # The same interfaces are used for all four quality variants.
            coarse = np.load(root / "detail_blocks.npy")
        edges, top = _boundary_edges(f, return_topology=True)
        out.update(top)
        out["transition_open_length"] = transition_open_length(v, edges, coarse)

        del edges
        scene = o.t.geometry.RaycastingScene()
        scene.add_triangles(o.core.Tensor(v), o.core.Tensor(f.astype(np.uint32)))
        feat = cKDTree((_unpack(features) + 0.5) * 0.1)
        obs = []
        for path in paths:
            if int(path.stem.split("_")[1]) % 8 != 7:
                continue
            _, d, k, c = view(path)
            row, col = np.nonzero(d[::8, ::8])
            row *= 8
            col *= 8
            xyz, rays = _world_points(row, col, d[row, col], k, c)
            keep = feat.query(xyz, distance_upper_bound=0.2)[0] < 0.2
            if keep.any():
                obs.append(
                    np.column_stack(
                        (
                            xyz[keep],
                            np.broadcast_to(c[:3, 3], xyz[keep].shape),
                            rays[keep],
                            d[row[keep], col[keep]],
                        )
                    )
                )
        if not obs:
            raise ValueError("No held-out observations near features")
        points = np.concatenate(obs).astype(np.float32)
        dist = scene.compute_distance(o.core.Tensor(points[:, :3].copy())).numpy()
        hit = scene.cast_rays(o.core.Tensor(points[:, 3:9].copy()))["t_hit"].numpy()
        error = abs(hit - points[:, 9]) * np.linalg.norm(points[:, 6:9], axis=1)
        out.update(
            samples=len(dist),
            feature_surface_p95=float(np.percentile(dist, 95)),
            first_hit_p95=float(np.percentile(error[np.isfinite(hit)], 95))
            if np.isfinite(hit).any()
            else None,
            hit_rate=float(np.isfinite(hit).mean()),
        )
    print(out)
    (root / f"{kind}-quality.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument(
        "stage", choices=["prepare", "fixed", "adaptive", "detail", "evaluate", "quality"]
    )
    args = parser.parse_args()
    if args.stage == "prepare":
        prepare(args.root, sorted((args.root / "baseline_artifacts").glob("*/view*.npz")))
    elif args.stage == "quality":
        for kind in ("fixed", "fixed_floor", "detail", "detail_floor"):
            evaluate(args.root, kind, quality=True)
    elif args.stage == "evaluate":
        for kind in ("baseline", "fixed", "adaptive"):
            evaluate(args.root, kind)
    else:
        reconstruct(args.root, args.stage, "cuda:0")
