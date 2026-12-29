import numpy as np
import pytest
import trimesh

from gs_tiled_depth import mesh_simplification
from gs_tiled_depth._simplification import topology, topology_with_boundary


def _grid():
    y, x = np.mgrid[:33, :33]
    vertices = np.column_stack((x.ravel(), y.ravel(), np.zeros(x.size)))
    cells = np.arange(x.size).reshape(x.shape)[:-1, :-1].ravel()
    faces = (cells[:, None, None] + np.array([[0, 1, 34], [0, 34, 33]])).reshape(-1, 3)
    return trimesh.Trimesh(vertices=vertices, faces=faces, process=False)


def _border(mesh):
    edges = mesh.edges_sorted
    pairs, counts = np.unique(edges, return_counts=True, axis=0)
    return {tuple(sorted(map(tuple, pair))) for pair in mesh.vertices[pairs[counts == 1]]}


@pytest.mark.parametrize("partitioned_setting", [None, True])
def test_partition_preserves_external_edges_and_closes_cut(
    monkeypatch, tmp_path, partitioned_setting
):
    mesh = _grid()
    border = _border(mesh)
    count = len(mesh.faces)
    monkeypatch.setattr(mesh_simplification, "_PARTITION_MIN_FACES", count)
    attempt = mesh_simplification._simplify_attempt
    sizes = []

    def capture(vertices, faces, *args, **kwargs):
        sizes.append(len(faces))
        return attempt(vertices, faces, *args, **kwargs)

    monkeypatch.setattr(mesh_simplification, "_simplify_attempt", capture)
    metrics = {}
    settings = {"target_face_ratio": 0.25}
    if partitioned_setting is not None:
        settings["partitioned"] = partitioned_setting
    result = mesh_simplification.simplify_mesh(
        mesh,
        settings,
        scratch_dir=tmp_path,
        metrics=metrics,
    )
    assert sizes and max(sizes) < count
    assert len(result.faces) < count
    assert metrics["input_faces"] == count
    assert metrics["output_faces"] == len(result.faces)
    assert _border(result) == border
    assert topology(np.asarray(result.faces), len(result.vertices))[1:] == (len(border), 0, False)
    assert result.area == pytest.approx(32**2)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize(
    "reason", ["disabled", "no_scratch", "below_threshold", "unprotected", "rejected"]
)
def test_global_simplification_paths(reason, monkeypatch, tmp_path):
    mesh = _grid()
    count = len(mesh.faces)
    monkeypatch.setattr(
        mesh_simplification, "_PARTITION_MIN_FACES", count + int(reason == "below_threshold")
    )
    sizes = []
    attempt = mesh_simplification._simplify_attempt

    def reject_partition(vertices, faces, *args, **kwargs):
        sizes.append(len(faces))
        if len(faces) < count:
            return None, faces, 0, "boundary vertex positions"
        return attempt(vertices, faces, *args, **kwargs)

    monkeypatch.setattr(mesh_simplification, "_simplify_attempt", reject_partition)
    settings = {"target_face_ratio": 0.25, "preserve_border": reason != "unprotected"}
    if reason != "omitted":
        settings["partitioned"] = reason != "disabled"
    result = mesh_simplification.simplify_mesh(
        mesh,
        settings,
        scratch_dir=None if reason == "no_scratch" else tmp_path,
    )
    assert (sizes[0] < count) == (reason == "rejected")
    assert sizes[-1] == count
    assert len(result.faces) < count
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("damage", ["moved", "rewired", "duplicate"])
def test_partition_rejects_changed_boundary_or_duplicate(damage):
    from gs_tiled_depth._partition import _validate

    vertices = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], dtype=float)
    faces = np.array([[0, 1, 2], [0, 2, 3]])
    before = topology_with_boundary(faces, 4)
    points = vertices.copy()
    if damage == "moved":
        points[0, 0] += 0.01
    elif damage == "rewired":
        # The same four boundary vertices and edge count, connected differently.
        faces = np.array([[0, 2, 1], [0, 1, 3]])
    else:
        faces = np.vstack((faces, faces[0, ::-1]))
    assert _validate(vertices, before, points, faces) is None


def test_partition_keeps_vertex_only_connections(monkeypatch):
    from gs_tiled_depth import _partition

    # Two closed tetrahedra sharing only vertex zero have no boundary to pin.
    points = np.vstack((np.zeros(3), np.eye(3), -np.eye(3)))
    faces = np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]])
    both = np.vstack((faces, np.where(faces == 0, 0, faces + 3)))
    monkeypatch.setattr(_partition, "_split", lambda v, f: np.arange(len(f)) >= 4)
    messages = []
    before = topology_with_boundary(both, len(points))
    assert _partition.simplify_partitioned(points, both, 4, {}, messages.append, before) is None
    assert any("shared vertex" in message for message in messages)


def test_conservative_partition_respects_higher_target(monkeypatch):
    from gs_tiled_depth import _partition

    mesh = _grid()
    requested = []

    def capture(points, faces, target, *args):
        requested.append(target)
        return None, faces, 0, "test rejection"

    monkeypatch.setattr(mesh_simplification, "_simplify_attempt", capture)
    _partition._part(
        np.asarray(mesh.vertices),
        np.asarray(mesh.faces),
        np.ones(len(mesh.faces), dtype=bool),
        np.ones(len(mesh.vertices), dtype=bool),
        0.8,
        True,
        len(mesh.vertices),
        np.zeros(len(mesh.vertices), dtype=bool),
        lambda _: None,
    )
    assert requested == [int(len(mesh.faces) * 0.8)]


def test_unreachable_global_target_is_conservative_in_both_halves(monkeypatch):
    from gs_tiled_depth import _partition

    mesh = _grid()
    count = len(mesh.faces)
    calls = []
    native = mesh_simplification._simplify_attempt

    def observe(vertices, faces, target, *args):
        calls.append((len(faces), target, args[-1]))
        return native(vertices, faces, target, *args)

    # Only the global mesh exceeds its target. Each half would otherwise
    # independently attempt the aggressive pass.
    monkeypatch.setattr(
        _partition, "protected_face_count", lambda f, b: len(f) // 2 if len(f) == count else 0
    )
    monkeypatch.setattr(mesh_simplification, "_simplify_attempt", observe)
    result = _partition.simplify_partitioned(
        np.asarray(mesh.vertices),
        np.asarray(mesh.faces),
        count // 4,
        {},
        lambda _: None,
        topology_with_boundary(np.asarray(mesh.faces), len(mesh.vertices)),
    )
    assert result is not None
    assert len(calls) == 2
    for size, target, aggressiveness in calls:
        assert target == round(size * 0.54)
        assert aggressiveness == 4


def test_rejected_partition_reuses_full_input_topology(monkeypatch, tmp_path):
    from gs_tiled_depth import _partition, _simplification

    mesh = _grid()
    count = len(mesh.faces)
    monkeypatch.setattr(mesh_simplification, "_PARTITION_MIN_FACES", count)
    calls = []

    def reject(vertices, faces, requested, metrics, log, before, **_kwargs):
        assert len(before[1]) == border_count
        return None

    def record(faces, vertex_count):
        calls.append(len(faces))
        return topology(faces, vertex_count)

    border_count = len(_border(mesh))
    monkeypatch.setattr(_partition, "simplify_partitioned", reject)
    monkeypatch.setattr(_simplification, "topology", record)
    metrics = {}
    result = mesh_simplification.simplify_mesh(
        mesh,
        {"target_face_ratio": 0.25, "partitioned": True},
        scratch_dir=tmp_path,
        metrics=metrics,
    )
    assert len(result.faces) < count
    assert calls and count not in calls
    assert metrics["input_boundary_edges"] == border_count


def test_edge_incidence_does_not_wrap_at_256():
    faces = np.tile(np.array([[0, 1, 2]], dtype=np.int32), (257, 1))
    assert topology(faces, 3)[1:] == (0, 3, True)
    mask, edges, non_manifold, duplicate = topology_with_boundary(faces, 3)
    assert not mask.any() and not len(edges)
    assert non_manifold == 3 and duplicate


def test_recursive_partitioning_preserves_boundary_and_topology(monkeypatch, tmp_path):
    from gs_tiled_depth import _partition

    mesh = _grid()
    border = _border(mesh)
    count = len(mesh.faces)
    monkeypatch.setattr(mesh_simplification, "_PARTITION_MIN_FACES", count)
    monkeypatch.setattr(_partition, "_MAX_PART_FACES", count // 4)
    attempt = mesh_simplification._simplify_attempt
    sizes = []

    def capture(vertices, faces, *args, **kwargs):
        sizes.append(len(faces))
        return attempt(vertices, faces, *args, **kwargs)

    monkeypatch.setattr(mesh_simplification, "_simplify_attempt", capture)
    metrics = {}
    result = mesh_simplification.simplify_mesh(
        mesh,
        {"target_face_ratio": 0.25, "partitioned": True},
        scratch_dir=tmp_path,
        metrics=metrics,
    )
    assert len(sizes) >= 4
    assert max(sizes) < count // 2
    assert len(result.faces) < count
    assert _border(result) == border
    assert topology(np.asarray(result.faces), len(result.vertices))[1:] == (len(border), 0, False)
    assert result.area == pytest.approx(32**2)
    assert not list(tmp_path.iterdir())


def test_simplify_partitioned_scratch_spill_matches_in_memory(tmp_path):
    from gs_tiled_depth import _partition
    from gs_tiled_depth._simplification import topology_with_boundary

    mesh = _grid()
    verts = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int32)
    requested = len(faces) // 4
    before = topology_with_boundary(faces, len(verts))
    m_mem: dict = {}
    pts_mem, tris_mem = _partition.simplify_partitioned(
        verts, faces, requested, m_mem, lambda _msg: None, before
    )
    m_disk: dict = {}
    pts_disk, tris_disk = _partition.simplify_partitioned(
        verts, faces, requested, m_disk, lambda _msg: None, before, scratch_dir=tmp_path
    )
    np.testing.assert_array_equal(pts_disk, pts_mem)
    np.testing.assert_array_equal(tris_disk, tris_mem)
    assert m_disk["output_faces"] == m_mem["output_faces"]
    assert not list(tmp_path.iterdir())
