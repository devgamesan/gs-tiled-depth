"""Tests for automatic straight-flight stair mesh replacement (Issue #245)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import trimesh

from gs_tiled_depth.config import load_config
from gs_tiled_depth.mesh_plane_flattening import flatten_mesh_planes
from gs_tiled_depth.mesh_topology import _FaceProtection, edge_topology_counts
from gs_tiled_depth.meshio import load_mesh, save_mesh_atomic
from gs_tiled_depth.stair_mesh_replacement import replace_stairs_with_mesh


def _make_grid_floor_y(
    size_x: float,
    size_z: float,
    step: float,
    height_fn,
) -> trimesh.Trimesh:
    nx = int(round(size_x / step)) + 1
    nz = int(round(size_z / step)) + 1
    xs = np.linspace(-size_x / 2, size_x / 2, nx)
    zs = np.linspace(-size_z / 2, size_z / 2, nz)
    gx, gz = np.meshgrid(xs, zs, indexing="xy")
    gy = height_fn(gx, gz)
    vertices = np.column_stack((gx.ravel(), gy.ravel(), gz.ravel()))
    cells = np.arange(gx.size).reshape(gx.shape)[:-1, :-1]
    faces = cells.reshape(-1, 1, 1) + np.array([[0, nx, 1], [1, nx, nx + 1]])
    return trimesh.Trimesh(vertices=vertices, faces=faces.reshape(-1, 3), process=False)


def _make_surface_staircase(
    *,
    steps: int = 6,
    rise: float = 0.16,
    run: float = 0.28,
    width: float = 1.6,
    base_y: float = 0.0,
    noise_amp: float = 0.0,
    include_floors: bool = True,
    open_underneath: bool = False,
    subdiv: int = 4,
    seed: int = 42,
) -> trimesh.Trimesh:
    """Build a realistic stair surface mesh (treads + risers) in Y-up coordinates."""
    rng = np.random.default_rng(seed)
    verts_list: list[np.ndarray] = []
    faces_list: list[np.ndarray] = []
    v_off = 0

    def add_quad_grid(
        p00: np.ndarray, p10: np.ndarray, p01: np.ndarray, p11: np.ndarray, nu: int, nv: int
    ) -> None:
        nonlocal v_off
        us = np.linspace(0.0, 1.0, nu + 1)
        vs = np.linspace(0.0, 1.0, nv + 1)
        uu, vv = np.meshgrid(us, vs, indexing="xy")
        pts = (
            (1 - uu)[..., None] * (1 - vv)[..., None] * p00
            + uu[..., None] * (1 - vv)[..., None] * p10
            + (1 - uu)[..., None] * vv[..., None] * p01
            + uu[..., None] * vv[..., None] * p11
        ).reshape(-1, 3)
        if noise_amp > 0.0:
            # Perturb vertical height lightly (simulating 2 cm TSDF noise).
            pts[:, 1] += rng.uniform(-noise_amp, noise_amp, size=len(pts))
        nx = nu + 1
        cells = np.arange(nx * (nv + 1)).reshape(nv + 1, nx)[:-1, :-1]
        fs = (cells.reshape(-1, 1, 1) + np.array([[0, 1, nx], [1, nx + 1, nx]])).reshape(-1, 3)
        verts_list.append(pts)
        faces_list.append(fs + v_off)
        v_off += len(pts)

    z0 = -width / 2
    z1 = width / 2
    for k in range(steps):
        x0 = k * run
        x1 = (k + 1) * run
        y_lo = base_y + k * rise
        y_hi = base_y + (k + 1) * rise
        # Riser facing -X (normal (-1, 0, 0)):
        # p00=(x0,y_lo,z0), p10=(x0,y_lo,z1), p01=(x0,y_hi,z0)
        # (p10-p00)=(0,0,+w), (p01-p00)=(0,+h,0) -> cross = (-w*h, 0, 0) -> -X.
        add_quad_grid(
            np.array([x0, y_lo, z0]),
            np.array([x0, y_lo, z1]),
            np.array([x0, y_hi, z0]),
            np.array([x0, y_hi, z1]),
            max(2, subdiv * 2),
            2,
        )
        # Tread facing +Y (normal (0, 1, 0)):
        # v0=(x0,y_hi,z0), v1=(x1,y_hi,z0), v2=(x0,y_hi,z1), v3=(x1,y_hi,z1)
        # (v1-v0)=(r,0,0), (v2-v0)=(0,0,w) -> cross = (0,-r*w,0) -> flip u/v!
        add_quad_grid(
            np.array([x0, y_hi, z1]),
            np.array([x1, y_hi, z1]),
            np.array([x0, y_hi, z0]),
            np.array([x1, y_hi, z0]),
            subdiv,
            max(2, subdiv * 2),
        )

    parts = [
        trimesh.Trimesh(vertices=np.vstack(verts_list), faces=np.vstack(faces_list), process=False)
    ]

    if include_floors:
        lower = _make_grid_floor_y(2.5, width + 1.0, 0.1, lambda x, z: base_y + 0.0 * x)
        lower.apply_translation((-1.25, 0.0, 0.0))
        parts.append(lower)
        upper = _make_grid_floor_y(
            2.5, width + 1.0, 0.1, lambda x, z: base_y + steps * rise + 0.0 * x
        )
        upper.apply_translation((steps * run + 1.25, 0.0, 0.0))
        parts.append(upper)

    if open_underneath:
        # Floor continuing under the upper part of the open staircase.
        under = _make_grid_floor_y(steps * run, width + 0.6, 0.1, lambda x, z: base_y + 0.0 * x)
        under.apply_translation((steps * run * 0.5, 0.0, 0.0))
        parts.append(under)

    return trimesh.util.concatenate(parts)


def _make_shelf() -> trimesh.Trimesh:
    """Multi-tier bookcase/shelf (stacked horizontal boards, should be rejected)."""
    parts = []
    for k in range(5):
        board = trimesh.creation.box(extents=(0.30, 0.03, 1.2))
        board.apply_translation((0.0, 0.15 + k * 0.18, 0.0))
        parts.append(board)
    return trimesh.util.concatenate(parts)


def _make_isolated_steps(count: int, rise: float = 0.16, run: float = 0.28) -> trimesh.Trimesh:
    return _make_surface_staircase(steps=count, rise=rise, run=run, width=1.4, include_floors=True)


def test_config_stairs_mode_validation_and_default(tmp_path: Path) -> None:
    sample_path = Path(__file__).resolve().parents[1] / "pipeline_config.indoor.sample.yaml"
    cfg = load_config(sample_path)
    assert (
        cfg["pipelines"]["mesh_postprocess"]["plane_flattening"].get("stairs_mode", "flatten")
        == "flatten"
    )

    text = sample_path.read_text(encoding="utf-8")
    valid_path = tmp_path / "stairs_replace.yaml"
    valid_path.write_text(
        text.replace("stairs_mode: flatten", "stairs_mode: replace"), encoding="utf-8"
    )
    loaded = load_config(valid_path)
    assert loaded["pipelines"]["mesh_postprocess"]["plane_flattening"]["stairs_mode"] == "replace"

    # stairs_mode: replace works even when semantic.enabled is false.
    no_sem_path = tmp_path / "stairs_replace_no_sem.yaml"
    no_sem_path.write_text(
        text.replace("stairs_mode: flatten", "stairs_mode: replace").replace(
            "semantic:\n        enabled: true", "semantic:\n        enabled: false"
        ),
        encoding="utf-8",
    )
    loaded_no_sem = load_config(no_sem_path)
    assert (
        loaded_no_sem["pipelines"]["mesh_postprocess"]["plane_flattening"]["stairs_mode"]
        == "replace"
    )

    bad_path = tmp_path / "stairs_bad.yaml"
    bad_path.write_text(
        text.replace("stairs_mode: flatten", "stairs_mode: spiral"), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="stairs_mode"):
        load_config(bad_path)


def test_replaces_straight_flight_with_clean_geometry() -> None:
    mesh = _make_surface_staircase(steps=6, rise=0.16, run=0.28, width=1.6, noise_amp=0.012)
    before_nm = edge_topology_counts(mesh.faces, len(mesh.vertices))["non_manifold_edges"]
    metrics: dict = {}
    protection = _FaceProtection(len(mesh.faces), None)
    out = replace_stairs_with_mesh(mesh, "Y", 0.02, metrics=metrics, face_protection=protection)

    assert metrics["detected"] is True
    assert metrics["flight_count"] == 1
    assert metrics["total_steps"] == 6
    flight = metrics["flights"][0]
    assert abs(flight["mean_rise"] - 0.16) < 0.02
    assert abs(flight["mean_run"] - 0.28) < 0.03
    assert abs(flight["width"] - 1.6) < 0.08
    assert metrics["removed_faces"] > metrics["added_faces"]
    assert len(protection.mask) == len(out.faces)
    kept = len(out.faces) - metrics["added_faces"]
    assert protection.mask[kept:].all()
    assert not protection.mask[:kept].all()
    after_nm = edge_topology_counts(out.faces, len(out.vertices))["non_manifold_edges"]
    assert after_nm <= before_nm


def test_preserves_under_stair_clearance() -> None:
    mesh = _make_surface_staircase(
        steps=8, rise=0.17, run=0.28, width=1.4, base_y=0.0, open_underneath=True
    )
    metrics: dict = {}
    out = replace_stairs_with_mesh(mesh, "Y", 0.02, metrics=metrics)

    assert metrics["detected"] is True
    # Confirm floor under the top end of the stairs (x=1.8, y=0.0) is still present.
    centers = out.triangles_center
    under_faces = (
        (centers[:, 0] > 1.4)
        & (centers[:, 0] < 2.2)
        & (np.abs(centers[:, 2]) < 0.5)
        & (np.abs(centers[:, 1]) < 0.05)
    )
    assert int(under_faces.sum()) > 0
    # Confirm no stair faces intrude into mid-clearance space strictly below the soffit.
    intruding = (
        (centers[:, 0] > 1.5)
        & (centers[:, 0] < 2.1)
        & (np.abs(centers[:, 2]) < 0.5)
        & (centers[:, 1] > 0.15)
        & (centers[:, 1] < 0.65)
    )
    assert int(intruding.sum()) == 0


def test_rejects_non_stair_controls() -> None:
    # 1. Multi-tier shelf
    shelf_metrics: dict = {}
    replace_stairs_with_mesh(_make_shelf(), "Y", 0.02, metrics=shelf_metrics)
    assert shelf_metrics["flight_count"] == 0

    # 2. Isolated single step
    one_metrics: dict = {}
    replace_stairs_with_mesh(_make_isolated_steps(1), "Y", 0.02, metrics=one_metrics)
    assert one_metrics["flight_count"] == 0

    # 3. Two-step platform
    two_metrics: dict = {}
    replace_stairs_with_mesh(_make_isolated_steps(2), "Y", 0.02, metrics=two_metrics)
    assert two_metrics["flight_count"] == 0

    # 4. 10-degree ramp
    ramp = _make_grid_floor_y(4.0, 2.0, 0.05, lambda x, z: np.tan(np.deg2rad(10.0)) * x)
    ramp_metrics: dict = {}
    replace_stairs_with_mesh(ramp, "Y", 0.02, metrics=ramp_metrics)
    assert ramp_metrics["flight_count"] == 0


def test_z_up_and_usd_roundtrip(tmp_path: Path) -> None:
    mesh_y = _make_surface_staircase(steps=5, rise=0.16, run=0.28, width=1.4)
    # Convert Y-up (x, y, z) to Z-up (z, x, y) using inverse of order=[1, 2, 0].
    verts_z = mesh_y.vertices[:, [2, 0, 1]]
    mesh_z = trimesh.Trimesh(vertices=verts_z, faces=mesh_y.faces, process=False)

    metrics: dict = {}
    out = flatten_mesh_planes(
        mesh_z,
        {
            "floor": False,
            "stairs": True,
            "stairs_mode": "replace",
            "walls": False,
            "ceiling": False,
        },
        "Z",
        0.02,
        metrics=metrics,
    )
    sr = metrics["stair_mesh_replacement"]
    assert sr["detected"] is True
    assert sr["flight_count"] == 1
    assert sr["total_steps"] == 5

    out_path = tmp_path / "stairs_z.usdc"
    save_mesh_atomic(
        out,
        out_path,
        {
            "scene": {"up_axis": "Z", "meters_per_unit": 1.0},
            "pipelines": {"mesh_postprocess": {"appearance": {"color_srgb": [0.7, 0.7, 0.7]}}},
        },
        overwrite=True,
    )
    reloaded = load_mesh(out_path)
    assert len(reloaded.faces) == len(out.faces)
    np.testing.assert_allclose(reloaded.bounds, out.bounds, atol=1e-5)


def test_split_and_partially_occluded_step_remains_one_flight() -> None:
    """A flight with a handrail gap splitting one tread and one side-clipped tread stays intact."""
    mesh = _make_surface_staircase(steps=7, rise=0.165, run=0.28, width=2.1, noise_amp=0.008)
    centers = mesh.triangles_center
    normals = mesh.face_normals
    # Carve a 0.8 m lateral gap across the middle of step 3 (0-indexed) tread.
    step3_y = 4 * 0.165
    gap_mask = (
        (normals[:, 1] > 0.7)
        & (np.abs(centers[:, 1] - step3_y) < 0.04)
        & (np.abs(centers[:, 2]) < 0.40)
    )
    # Clip the right third of step 5 tread (partial lateral occlusion).
    step5_y = 6 * 0.165
    clip_mask = (
        (normals[:, 1] > 0.7) & (np.abs(centers[:, 1] - step5_y) < 0.04) & (centers[:, 2] > 0.35)
    )
    keep = ~(gap_mask | clip_mask)
    occluded = trimesh.Trimesh(vertices=mesh.vertices, faces=mesh.faces[keep], process=False)
    occluded.remove_unreferenced_vertices()

    metrics: dict = {}
    out = replace_stairs_with_mesh(occluded, "Y", 0.02, metrics=metrics)
    assert metrics["detected"] is True
    assert metrics["flight_count"] == 1
    assert metrics["total_steps"] == 7
    assert len(out.faces) < len(occluded.faces)


def test_reproject_semantic_safe_without_face_centroids() -> None:
    from gs_tiled_depth.mesh_plane_flattening import _reproject_semantic_safe

    src = _make_grid_floor_y(2.0, 2.0, 0.25, lambda x, z: 0.0 * x)
    dst = _make_grid_floor_y(2.0, 2.0, 0.5, lambda x, z: 0.0 * x)
    sem = {
        "labels": np.full(len(src.faces), 3, dtype=np.int32),
        "confidences": np.full(len(src.faces), 0.9, dtype=np.float32),
        "views": np.full(len(src.faces), 4, dtype=np.int32),
    }
    reproj = _reproject_semantic_safe(sem, src, dst, 0.05)
    assert reproj is not None
    assert len(reproj["labels"]) == len(dst.faces)
    assert np.all(reproj["labels"] == 3)
    assert np.allclose(reproj["confidences"], 0.9)
    assert np.all(reproj["views"] == 4)


def test_blend_seam_vertices_in_place_matches_copy() -> None:
    from gs_tiled_depth.stair_mesh_replacement import _blend_seam_vertices

    strip = _make_grid_floor_y(2.0, 1.0, 0.1, lambda x, z: np.full_like(x, 0.01))
    verts = np.asarray(strip.vertices, dtype=np.float64)
    faces = np.asarray(strip.faces, dtype=np.int64)
    records = [
        {
            "u_hat": np.array([1.0, 0.0], dtype=np.float64),
            "v_hat": np.array([0.0, 1.0], dtype=np.float64),
            "u_edges": np.array([0.0, 1.0], dtype=np.float64),
            "tread_y": np.array([0.0, 0.0], dtype=np.float64),
            "y_base": 0.0,
            "v_min": -0.5,
            "v_max": 0.5,
        }
    ]
    copied, cnt_copy, rb_copy = _blend_seam_vertices(
        verts, faces, records, 0.2, 0.05, in_place=False
    )
    ip_buf = verts.copy()
    moved_out: list[np.ndarray] = []
    inplace, cnt_ip, rb_ip = _blend_seam_vertices(
        ip_buf, faces, records, 0.2, 0.05, in_place=True, moved_vertices_out=moved_out
    )
    assert inplace is ip_buf
    assert cnt_ip == cnt_copy > 0
    assert rb_ip == rb_copy
    np.testing.assert_array_equal(inplace, copied)
    expected_moved = np.flatnonzero(np.max(np.abs(copied - verts), axis=1) > 1e-6)
    np.testing.assert_array_equal(np.sort(np.concatenate(moved_out)), expected_moved)


def test_stair_replacement_preserves_large_floor_triangle_spanning_footprint() -> None:
    from gs_tiled_depth.stair_mesh_replacement import replace_stairs_with_mesh

    base = _make_surface_staircase(steps=6, rise=0.17, run=0.28, width=1.2)
    # Add one large floor triangle whose centroid lies near the stair midpoint
    # while its vertices extend far outside the stair footprint.
    v_extra = np.array(
        [
            [-4.0, 0.5, -4.0],
            [6.0, 0.5, -4.0],
            [1.0, 0.5, 6.0],
        ],
        dtype=np.float64,
    )
    n_base = len(base.vertices)
    combined = trimesh.Trimesh(
        vertices=np.vstack((base.vertices, v_extra)),
        faces=np.vstack((base.faces, [[n_base, n_base + 1, n_base + 2]])),
        process=False,
    )
    metrics: dict = {}
    out = replace_stairs_with_mesh(combined, "Y", 0.03, metrics=metrics)
    # The large triangle's vertices must still exist unchanged in the output mesh.
    assert any(np.allclose(pt, v_extra[0]) for pt in out.vertices)
    assert any(np.allclose(pt, v_extra[1]) for pt in out.vertices)
    assert any(np.allclose(pt, v_extra[2]) for pt in out.vertices)


@pytest.mark.parametrize(
    ("stair_mode", "expect_veto"),
    [
        ("unknown", True),
        ("one_view", True),
        ("two_view", False),
    ],
)
def test_stair_semantic_veto_requires_min_views_for_stair_support(
    stair_mode: str, expect_veto: bool
) -> None:
    from gs_tiled_depth.semantic_inference import STAIRS_ID, UNKNOWN_ID, WALL_ID

    mesh = _make_surface_staircase(steps=6, rise=0.16, run=0.28, width=1.6)
    normals = mesh.face_normals
    tread_ids = np.flatnonzero(
        (normals[:, 1] > 0.9)
        & (mesh.triangles_center[:, 1] > 0.05)
        & (mesh.triangles_center[:, 1] < 0.95)
    )
    assert len(tread_ids) >= 20
    n_stairs = max(1, int(round(len(tread_ids) * 0.10)))

    labels = np.full(len(mesh.faces), UNKNOWN_ID, dtype=np.int32)
    confs = np.full(len(mesh.faces), 0.9, dtype=np.float32)
    views = np.full(len(mesh.faces), 2, dtype=np.int32)

    labels[tread_ids[n_stairs:]] = WALL_ID
    if stair_mode == "unknown":
        labels[tread_ids[:n_stairs]] = UNKNOWN_ID
    elif stair_mode == "one_view":
        labels[tread_ids[:n_stairs]] = STAIRS_ID
        views[tread_ids[:n_stairs]] = 1
    elif stair_mode == "two_view":
        labels[tread_ids[:n_stairs]] = STAIRS_ID
        views[tread_ids[:n_stairs]] = 2

    metrics: dict = {}
    replace_stairs_with_mesh(
        mesh,
        "Y",
        0.02,
        semantic_data={"labels": labels, "confidences": confs, "views": views},
        semantic_settings={"enabled": True, "min_confidence": 0.5, "min_views": 2},
        metrics=metrics,
    )
    if expect_veto:
        assert metrics["flight_count"] == 0
        assert metrics["rejection_reasons"].get("semantic_obstacle_veto", 0) >= 1
    else:
        assert metrics["flight_count"] == 1
        assert metrics["rejection_reasons"].get("semantic_obstacle_veto", 0) == 0


@pytest.mark.parametrize(("stair_count", "expect_veto"), [(4, True), (5, False)])
def test_stair_semantic_veto_five_percent_boundary(stair_count: int, expect_veto: bool) -> None:
    from gs_tiled_depth.semantic_inference import STAIRS_ID, UNKNOWN_ID, WALL_ID

    # Build a staircase with equal-area treads and select strictly below 5% vs at least 5%
    # stair-labeled area across all 6 treads (x in (0, 6 * 0.28)).
    mesh = _make_surface_staircase(steps=6, rise=0.16, run=0.28, width=1.6, subdiv=4)
    normals = mesh.face_normals
    centers = mesh.triangles_center
    tread_ids = np.flatnonzero(
        (normals[:, 1] > 0.9) & (centers[:, 0] > 0.0) & (centers[:, 0] < 6 * 0.28)
    )
    areas = mesh.area_faces
    selected_count = int(round(len(tread_ids) * (stair_count / 100.0)))
    if stair_count == 5:
        while areas[tread_ids[:selected_count]].sum() < 0.05 * areas[tread_ids].sum():
            selected_count += 1
    else:
        while areas[tread_ids[:selected_count]].sum() >= 0.05 * areas[tread_ids].sum():
            selected_count -= 1

    labels = np.full(len(mesh.faces), UNKNOWN_ID, dtype=np.int32)
    confs = np.full(len(mesh.faces), 0.9, dtype=np.float32)
    views = np.full(len(mesh.faces), 2, dtype=np.int32)
    labels[tread_ids[selected_count:]] = WALL_ID
    labels[tread_ids[:selected_count]] = STAIRS_ID

    metrics: dict = {}
    replace_stairs_with_mesh(
        mesh,
        "Y",
        0.02,
        semantic_data={"labels": labels, "confidences": confs, "views": views},
        semantic_settings={"enabled": True, "min_confidence": 0.5, "min_views": 2},
        metrics=metrics,
    )
    if expect_veto:
        assert metrics["flight_count"] == 0
        assert metrics["rejection_reasons"].get("semantic_obstacle_veto", 0) >= 1
    else:
        assert metrics["flight_count"] == 1
        assert metrics["rejection_reasons"].get("semantic_obstacle_veto", 0) == 0


def test_stair_semantic_veto_keeps_unsupported_flight_unchanged() -> None:
    from gs_tiled_depth.semantic_inference import UNKNOWN_ID, WALL_ID

    mesh = _make_surface_staircase(steps=6, rise=0.16, run=0.28, width=1.6)
    original_verts = mesh.vertices.copy()
    original_faces = mesh.faces.copy()
    labels = np.full(len(mesh.faces), UNKNOWN_ID, dtype=np.int32)
    treads = np.flatnonzero(mesh.face_normals[:, 1] > 0.9)
    labels[treads] = WALL_ID
    confs = np.full(len(mesh.faces), 0.9, dtype=np.float32)
    views = np.full(len(mesh.faces), 2, dtype=np.int32)
    metrics: dict = {}
    out = replace_stairs_with_mesh(
        mesh,
        "Y",
        0.02,
        semantic_data={"labels": labels, "confidences": confs, "views": views},
        semantic_settings={"enabled": True, "min_confidence": 0.5, "min_views": 2},
        metrics=metrics,
    )
    assert metrics["flight_count"] == 0
    np.testing.assert_array_equal(out.vertices, original_verts)
    np.testing.assert_array_equal(out.faces, original_faces)
