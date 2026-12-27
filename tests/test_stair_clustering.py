from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

from gs_tiled_depth.stair_flattening import _cluster_seed_faces


def _reference_cluster_seed_faces(points: np.ndarray, radius: float) -> list[np.ndarray]:
    n = len(points)
    if n == 0:
        return []
    parent = np.arange(n, dtype=np.int64)

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = int(parent[x])
        return x

    tree = cKDTree(points)
    for a, b in tree.query_pairs(radius):
        ra, rb = find(int(a)), find(int(b))
        if ra != rb:
            parent[rb] = ra

    groups: dict[int, list[int]] = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(i)
    return [np.sort(np.asarray(v, dtype=np.int64)) for v in groups.values()]


def _canonical(clusters: list[np.ndarray]) -> list[tuple[int, ...]]:
    return sorted(tuple(c.tolist()) for c in clusters)


def test_cluster_seed_faces_matches_query_pairs_reference() -> None:
    rng = np.random.default_rng(42)
    c1 = rng.normal(loc=(0.0, 0.0, 0.0), scale=0.4, size=(120, 3))
    c2 = rng.normal(loc=(4.0, 0.0, 0.0), scale=0.35, size=(100, 3))
    c3 = rng.normal(loc=(0.0, 3.0, 2.0), scale=0.5, size=(80, 3))
    # Points spaced right near the radius threshold.
    radius = 0.85
    boundary = np.array(
        [
            [10.0, 0.0, 0.0],
            [10.0 + radius, 0.0, 0.0],
            [10.0 + 2 * radius + 1e-6, 0.0, 0.0],
            [10.0 + 2 * radius + 1e-6, radius - 1e-6, 0.0],
            [10.0, 0.0, 0.0],
        ],
        dtype=np.float64,
    )
    pts = np.vstack((c1, c2, c3, boundary))
    # Shuffle order to verify invariance.
    perm = rng.permutation(len(pts))
    pts = pts[perm]

    got = _cluster_seed_faces(pts, radius)
    ref = _reference_cluster_seed_faces(pts, radius)
    assert _canonical(got) == _canonical(ref)


def test_cluster_seed_faces_edge_cases() -> None:
    assert _cluster_seed_faces(np.empty((0, 3), dtype=np.float64), 0.85) == []

    single = np.array([[1.0, 2.0, 3.0]], dtype=np.float64)
    assert _canonical(_cluster_seed_faces(single, 0.85)) == [(0,)]

    dups = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
        ],
        dtype=np.float64,
    )
    assert _canonical(_cluster_seed_faces(dups, 0.0)) == [(0, 2), (1, 3), (4,)]
    assert _canonical(_cluster_seed_faces(dups, -1.0)) == [(0,), (1,), (2,), (3,), (4,)]


def test_cluster_seed_faces_dense_grid_single_cluster() -> None:
    # 20 x 20 x 50 = 20,000 dense points; cKDTree.query_pairs(0.85) would emit tens of millions of pairs.
    xs = np.linspace(0.0, 1.0, 20)
    ys = np.linspace(0.0, 1.0, 20)
    zs = np.linspace(0.0, 2.5, 50)
    gx, gy, gz = np.meshgrid(xs, ys, zs, indexing="ij")
    pts = np.column_stack((gx.ravel(), gy.ravel(), gz.ravel()))

    clusters = _cluster_seed_faces(pts, 0.85)
    assert len(clusters) == 1
    assert np.array_equal(clusters[0], np.arange(len(pts), dtype=np.int64))
