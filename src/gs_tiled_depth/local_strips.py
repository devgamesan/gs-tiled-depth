"""Build each shared strip once, keeping depth and mesh data off the heap."""

import shutil
from pathlib import Path

import numpy as np

from .local_grid import STRIP_VOXELS, fuse_pair
from .tile_mesh import clip_tile


def _crosses_face(mesh, axis, plane, lower, upper):
    # Halo geometry outside the actual shared face cannot justify replacement.
    vertices, faces = mesh
    coordinates = vertices[faces, axis]
    crossing = (coordinates.min(axis=1) < plane) & (coordinates.max(axis=1) > plane)
    if not crossing.any():
        return False
    # Limit the crossing triangles to the face footprint. Both endpoints of
    # the intersection segment can lie outside even when it passes through.
    low = np.array(lower, dtype=float)
    high = np.array(upper, dtype=float)
    low[axis], high[axis] = -np.inf, np.inf
    indices, local = np.unique(faces[crossing], return_inverse=True)
    points, triangles = clip_tile(vertices[indices], local.reshape(-1, 3), low, high)
    x = points[triangles, axis]
    return bool(np.any((x.min(axis=1) < plane) & (x.max(axis=1) > plane)))


def _replace_strip(mesh, shared, axis, cut, side):
    low = np.full(axis + 1, -np.inf)
    high = np.full(axis + 1, np.inf)
    inner_low, inner_high = low.copy(), high.copy()
    if side > 0:
        high[axis] = inner_low[axis] = cut
    else:
        low[axis] = inner_high[axis] = cut
    outside, faces = clip_tile(*mesh, low, high)
    inside, patch = clip_tile(*shared, inner_low, inner_high)
    return np.vstack((outside, inside)), np.vstack((faces, patch + len(outside)))


class LocalStrips:
    """Render on demand, including neighbors of a missing tile on partial resume."""

    def __init__(self, root: Path, keys, tiles, voxel, truncation):
        self.root = root
        self.keys = set(keys)
        self.tiles = tiles
        self.voxel = voxel
        self.truncation = truncation

    def _folder(self, key):
        return self.root / ("tile_" + "_".join(map(str, key)))

    def discard(self, key):
        """Release prefetched frames and incoming strips even on checkpoint hits."""
        folder = self._folder(key)
        if folder.exists():
            shutil.rmtree(folder)

    def _render_once(self, key, render):
        folder = self._folder(key)
        path = folder / "mesh.npz"
        if not path.exists():
            folder.mkdir(exist_ok=True)
            vertices, faces, pixels = render(key, folder)
            np.savez(path, vertices=vertices, faces=faces, pixels=pixels)
        return folder

    def build(self, key, render):
        folder = self._render_once(key, render)
        with np.load(folder / "mesh.npz") as raw:
            mesh = raw["vertices"], raw["faces"]
            pixels = int(raw["pixels"])
        # Replace lower-numbered axes last so intersections have one owner.
        for axis in reversed(range(len(key))):
            for side in (-1, 1):
                other = list(key)
                other[axis] += side
                neighbor = tuple(other)
                if neighbor not in self.keys:
                    continue
                left, right = sorted((key, neighbor))
                plane = self.tiles[left][1][axis]
                path = self._folder(right) / f"strip_{axis}.npz"
                if path.exists():
                    with np.load(path) as data:
                        shared = data["vertices"], data["faces"]
                    path.unlink()
                else:
                    shared = fuse_pair(
                        self._render_once(left, render),
                        self._render_once(right, render),
                        axis,
                        plane,
                        self.voxel,
                        self.truncation,
                    )
                    lower, upper = self.tiles[left][:2]
                    if shared is None or not _crosses_face(shared, axis, plane, lower, upper):
                        shared = np.empty((0, 3)), np.empty((0, 3), dtype=np.int64)
                    if key == left:
                        np.savez(path, vertices=shared[0], faces=shared[1])
                    else:
                        # The left tile was resumed, so its frames were rendered
                        # solely for this missing pair.
                        self.discard(left)
                if len(shared[1]):
                    cut = plane - side * STRIP_VOXELS * self.voxel
                    mesh = _replace_strip(mesh, shared, axis, cut, side)
        # Every incident pair now has a cached strip or has already been consumed.
        self.discard(key)
        return *mesh, pixels
