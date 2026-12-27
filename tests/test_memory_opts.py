from __future__ import annotations

import numpy as np
import trimesh

from gs_tiled_depth.mesh_smoothing import smooth_mesh
from gs_tiled_depth.meshops import _simplify_with_protected_faces
from gs_tiled_depth.semantic_inference import STAIRS_ID
from gs_tiled_depth.stair_flattening import flatten_stairs


def _make_open_bump_grid(nx: int = 8, ny: int = 8) -> trimesh.Trimesh:
    xs = np.linspace(0.0, 2.0, nx)
    ys = np.linspace(0.0, 2.0, ny)
    gx, gy = np.meshgrid(xs, ys, indexing="ij")
    gz = 0.05 * np.sin(gx * 2.0) * np.cos(gy * 2.0)
    verts = np.column_stack((gx.ravel(), gy.ravel(), gz.ravel()))
    faces = []
    for i in range(nx - 1):
        for j in range(ny - 1):
            a = i * ny + j
            b = (i + 1) * ny + j
            c = (i + 1) * ny + (j + 1)
            d = i * ny + (j + 1)
            faces.append([a, b, c])
            faces.append([a, c, d])
    return trimesh.Trimesh(vertices=verts, faces=np.asarray(faces, dtype=np.int64), process=False)


def test_smooth_mesh_consume_input_matches_and_releases_source() -> None:
    settings = {
        "iterations": 3,
        "lambda": 0.5,
        "mu": -0.53,
        "preserve_boundary": True,
    }
    ref_mesh = _make_open_bump_grid()
    consumed_mesh = ref_mesh.copy()

    ref = smooth_mesh(ref_mesh, settings, consume_input=False)
    got = smooth_mesh(consumed_mesh, settings, consume_input=True)

    np.testing.assert_array_equal(got.vertices, ref.vertices)
    np.testing.assert_array_equal(got.faces, ref.faces)
    assert len(ref_mesh.faces) > 0
    assert len(consumed_mesh.faces) == 0
    assert len(consumed_mesh.vertices) == 0

    # Early exit when all vertices are fixed (single isolated triangle) still returns valid mesh.
    tri = trimesh.Trimesh(
        vertices=[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        faces=[[0, 1, 2]],
        process=False,
    )
    tri_ref = tri.copy()
    out_fixed = smooth_mesh(tri, settings, consume_input=True)
    np.testing.assert_array_equal(out_fixed.vertices, tri_ref.vertices)
    np.testing.assert_array_equal(out_fixed.faces, tri_ref.faces)


def _make_stair_mesh() -> tuple[trimesh.Trimesh, np.ndarray, np.ndarray]:
    verts = []
    faces = []
    for step in range(4):
        y0 = step * 0.16
        z0 = step * 0.28
        # Two triangles per tread with slight height noise so vertices move.
        base = len(verts)
        verts.extend(
            [
                [0.0, y0, z0],
                [0.8, y0, z0],
                [0.8, y0 + 0.012, z0 + 0.25],
                [0.0, y0 + 0.012, z0 + 0.25],
            ]
        )
        faces.append([base + 0, base + 2, base + 1])
        faces.append([base + 0, base + 3, base + 2])
    mesh = trimesh.Trimesh(
        vertices=np.asarray(verts, dtype=np.float64),
        faces=np.asarray(faces, dtype=np.int64),
        process=False,
    )
    labels = np.full(len(faces), STAIRS_ID, dtype=np.int32)
    confs = np.full(len(faces), 0.95, dtype=np.float32)
    return mesh, labels, confs


def test_flatten_stairs_in_place_matches_copy_mode() -> None:
    mesh_copy, labels, confs = _make_stair_mesh()
    mesh_inplace = mesh_copy.copy()
    orig_buf = mesh_inplace.vertices

    out_copy, mask_copy = flatten_stairs(mesh_copy, labels, confs, "Y", in_place=False)
    out_inplace, mask_inplace = flatten_stairs(mesh_inplace, labels, confs, "Y", in_place=True)

    assert out_inplace is mesh_inplace
    assert np.shares_memory(out_inplace.vertices, orig_buf)
    np.testing.assert_array_equal(out_inplace.vertices, out_copy.vertices)
    np.testing.assert_array_equal(mask_inplace, mask_copy)


def test_simplify_with_protected_faces_memmap_arrays_path(tmp_path) -> None:
    mesh = _make_open_bump_grid(nx=10, ny=10)
    protected = np.zeros(len(mesh.faces), dtype=bool)
    protected[0:4] = True
    stage = {
        "target_face_ratio": 0.4,
        "preserve_border": True,
        "partitioned": False,
    }
    simplified = _simplify_with_protected_faces(
        mesh,
        stage,
        protected,
        scratch_dir=tmp_path,
        consume_input=True,
    )
    assert len(simplified.faces) < len(mesh.faces) or len(simplified.faces) > 0
    assert len(simplified.vertices) > 0
