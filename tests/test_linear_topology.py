from __future__ import annotations

import numpy as np
import trimesh

from gs_tiled_depth import mesh_smoothing, mesh_topology
from gs_tiled_depth._smoothing import build_smoothing_graph_linear, packed_neighbors


def _make_test_meshes() -> list[tuple[np.ndarray, np.ndarray]]:
    meshes = []
    # 1. Open grid (single boundary loop, flat)
    grid = trimesh.creation.box(extents=(1.0, 1.0, 1.0))
    open_faces = grid.faces[:-2]
    meshes.append(
        (np.asarray(grid.vertices, dtype=np.float64), np.asarray(open_faces, dtype=np.int64))
    )

    # 2. Icosphere with two holes (two boundary loops + curved surface)
    sphere = trimesh.creation.icosphere(subdivisions=2, radius=1.0)
    keep = np.ones(len(sphere.faces), dtype=bool)
    keep[[0, 10]] = False
    meshes.append(
        (
            np.asarray(sphere.vertices, dtype=np.float64),
            np.asarray(sphere.faces[keep], dtype=np.int64),
        )
    )

    # 3. Non-manifold T-junction edge (3 faces sharing an edge)
    v = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, -1.0, 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    f = np.array([[0, 1, 2], [1, 0, 3], [0, 1, 4]], dtype=np.int64)
    meshes.append((v, f))

    # 4. Disconnected triangles with unreferenced vertices
    v2 = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [9.0, 9.0, 9.0],  # unreferenced
            [2.0, 0.0, 0.0],
            [3.0, 0.0, 0.0],
            [2.0, 1.0, 0.0],
        ],
        dtype=np.float64,
    )
    f2 = np.array([[0, 1, 2], [4, 5, 6]], dtype=np.int64)
    meshes.append((v2, f2))
    return meshes


def _canonical_loops(loops: list[list[int]]) -> list[tuple[int, ...]]:
    out = []
    for lp in loops:
        k = lp.index(min(lp))
        out.append(tuple(lp[k:] + lp[:k]))
    return sorted(out)


def _reference_boundary_loops(
    faces: np.ndarray, boundary_faces: np.ndarray | None = None
) -> list[list[int]]:
    # Reference path using sorted packed edge keys.
    sorted_keys, edge_order = mesh_topology._sorted_edge_keys_and_indices(faces)
    singleton = np.ones(len(sorted_keys), dtype=bool)
    singleton[1:] &= sorted_keys[1:] != sorted_keys[:-1]
    singleton[:-1] &= sorted_keys[:-1] != sorted_keys[1:]
    boundary_ids = np.sort(edge_order[singleton])
    face_count = len(faces)
    face_ids = boundary_ids % face_count
    edge_kinds = boundary_ids // face_count
    boundary_edges = np.empty((len(boundary_ids), 2), dtype=faces.dtype)
    for edge_kind, pair in enumerate(((0, 1), (1, 2), (2, 0))):
        selected = edge_kinds == edge_kind
        boundary_edges[selected] = faces[face_ids[selected]][:, pair]
    if boundary_faces is not None:
        boundary_faces[boundary_edges[:, 0]] = face_ids
    outgoing: dict[int, int] = {}
    incoming: dict[int, int] = {}
    invalid: set[int] = set()
    for start, end in boundary_edges:
        s, e = int(start), int(end)
        if s in outgoing or e in incoming:
            invalid.update((s, e))
        outgoing[s] = e
        incoming[e] = s
    invalid.update(set(outgoing) ^ set(incoming))
    loops = []
    visited: set[int] = set()
    for first in outgoing:
        if first in visited or first in invalid:
            continue
        loop = []
        current = first
        while current not in visited and current not in invalid:
            visited.add(current)
            loop.append(current)
            current = outgoing.get(current, -1)
            if current == first:
                if len(loop) >= 3:
                    loops.append(loop)
                break
            if current < 0 or len(loop) > len(boundary_edges):
                break
    return loops


def test_boundary_directed_edges_linear_matches_reference() -> None:
    for vertices, faces in _make_test_meshes():
        bf_ref = np.full(len(vertices), -1, dtype=np.int64)
        bf_got = np.full(len(vertices), -1, dtype=np.int64)
        ref_loops = _reference_boundary_loops(faces, bf_ref)
        got_loops = mesh_topology._boundary_loops(faces, bf_got)
        assert _canonical_loops(got_loops) == _canonical_loops(ref_loops)
        # Every vertex participating in a returned loop maps to the exact same incident face.
        for lp in got_loops:
            for vi in lp:
                assert bf_got[vi] == bf_ref[vi]


def test_build_smoothing_graph_linear_matches_packed() -> None:
    for vertices, faces in _make_test_meshes():
        for preserve_boundary in (True, False):
            v_count = len(vertices)
            fixed_ref = np.zeros(v_count, dtype=bool)
            keys, order = mesh_topology._sorted_edge_keys_and_indices(faces)
            mesh_smoothing._pin_packed_creases(vertices, faces, keys, order, fixed_ref)
            indptr_ref, indices_ref = packed_neighbors(keys, v_count, fixed_ref, preserve_boundary)

            fixed_got = np.zeros(v_count, dtype=bool)
            indptr_got, indices_got = build_smoothing_graph_linear(
                vertices, faces, v_count, fixed_got, preserve_boundary
            )

            assert np.array_equal(fixed_got, fixed_ref)
            assert np.array_equal(indptr_got, indptr_ref)
            assert np.array_equal(indices_got, indices_ref)


def _reference_unique_face_keep_mask(faces: np.ndarray) -> np.ndarray:
    if len(faces) == 0:
        return np.zeros(0, dtype=bool)
    ordered = np.sort(faces, axis=1)
    _, unique_indices = np.unique(ordered, axis=0, return_index=True)
    keep = np.zeros(len(faces), dtype=bool)
    keep[unique_indices] = True
    return keep


def test_unique_face_keep_mask_linear_matches_reference() -> None:
    # Empty and single face
    assert np.array_equal(
        mesh_topology._unique_face_keep_mask(np.empty((0, 3), dtype=np.int64), 0),
        np.zeros(0, dtype=bool),
    )
    single = np.array([[2, 0, 1]], dtype=np.int64)
    assert np.array_equal(
        mesh_topology._unique_face_keep_mask(single, 3),
        np.ones(1, dtype=bool),
    )

    # Permuted duplicates + degenerate duplicates + distinct faces
    faces = np.array(
        [
            [0, 1, 2],
            [2, 0, 1],
            [1, 0, 2],
            [2, 2, 5],
            [5, 2, 2],
            [3, 4, 5],
            [4, 5, 3],
            [1, 3, 5],
        ],
        dtype=np.int64,
    )
    ref = _reference_unique_face_keep_mask(faces)
    got = mesh_topology._unique_face_keep_mask(faces, 6)
    assert np.array_equal(got, ref)

    # High-valence star vertex (> 64 faces sharing vertex 0 with duplicates) to exercise Shellsort branch.
    rng = np.random.default_rng(123)
    star_rows = []
    for k in range(1, 70):
        star_rows.append([0, k, k + 1])
    # Insert shuffled duplicates of several star faces and some extra unique faces.
    for idx in rng.choice(len(star_rows), size=20, replace=False):
        perm = rng.permutation(star_rows[idx]).tolist()
        star_rows.append(perm)
    star_faces = np.asarray(star_rows, dtype=np.int64)
    v_count = int(star_faces.max()) + 1
    assert np.array_equal(
        mesh_topology._unique_face_keep_mask(star_faces, v_count),
        _reference_unique_face_keep_mask(star_faces),
    )
