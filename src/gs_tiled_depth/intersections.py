"""Constrained projection of shared mesh edges onto detected plane intersections."""

import numpy as np


def _fan_planes(links):
    """Accept one consistently oriented fan, with one contiguous sector per plane."""
    outgoing = {}
    incoming = set()
    for a, b, label in links:
        if label < 0 or a == b or a in outgoing or b in incoming:
            return None
        outgoing[a] = b, label
        incoming.add(b)
    starts = outgoing.keys() - incoming
    if len(starts) > 1:
        return None
    current = next(iter(starts or outgoing))
    sectors = []
    while current in outgoing:
        current, label = outgoing.pop(current)
        if not sectors or sectors[-1] != label:
            sectors.append(label)
    if outgoing:
        return None
    if not starts and sectors[-1] == sectors[0]:
        sectors.pop()
    if len(sectors) in (2, 3) and len(set(sectors)) == len(sectors):
        return tuple(sorted(sectors))
    return None


def _junctions(faces, regions, size):
    labels = np.full(len(faces), -1, dtype=np.int32)
    seen = np.zeros(size, dtype=bool)
    candidate = np.zeros(size, dtype=bool)
    for label, (ids, _, _) in enumerate(regions):
        if not len(ids):
            continue
        ids = np.asarray(ids)
        labels[ids] = np.where(labels[ids] == -1, label, -2)
        vertices = faces[ids].ravel()
        candidate[vertices] |= seen[vertices]
        seen[vertices] = True

    # Materialize the oriented links only for vertices touching multiple planes.
    incident = candidate[faces]
    fans = {}
    for i in range(3):
        selected = np.flatnonzero(incident[:, i])
        for face, label in zip(faces[selected], labels[selected], strict=True):
            fans.setdefault(face[i], []).append((face[(i + 1) % 3], face[(i + 2) % 3], label))
    groups = {}
    for vertex, fan in fans.items():
        planes = _fan_planes(fan)
        if planes:
            groups.setdefault(planes, []).append(vertex)
    return groups, len(fans), faces[incident.any(axis=1)]


def _guard(vertices, result, faces, origin):
    """Recheck neighboring triangles whenever an unsafe displacement is withdrawn."""
    from .mesh_geometry import _face_geometry_arrays, _unsafe_plane_faces

    ids, inverse = np.unique(faces, return_inverse=True)
    local = inverse.reshape(-1, 3)
    original = vertices[ids]
    proposed = result[ids]
    source = _face_geometry_arrays(original, local)
    rounded = _face_geometry_arrays((original + origin).astype(np.float32).astype(float), local)
    while True:
        unsafe = _unsafe_plane_faces(*source, proposed, local)
        exported = (proposed + origin).astype(np.float32).astype(float)
        unsafe |= _unsafe_plane_faces(*rounded, exported, local)
        moved = np.any(proposed != original, axis=1)
        affected = unsafe & moved[local].any(axis=1)
        if not affected.any():
            break
        reset = local[affected].ravel()
        proposed[reset] = original[reset]
    result[ids] = proposed


def align_intersections(vertices, faces, regions, voxel_size, *, origin=None):
    """Project shared vertices onto intersection lines and three-plane corners.

    Plane equations are normal @ point + offset = 0 in the centered mesh frame.
    No connectivity changes, interpolation across openings or new vertices.
    """
    result = np.array(vertices, dtype=float, copy=True)
    groups, count, incident = _junctions(faces, regions, len(vertices))
    corners = []
    changed = []
    rejected = count
    for planes, ids in groups.items():
        matrix = np.array([regions[i][1] for i in planes], dtype=float)
        offsets = np.array([regions[i][2] for i in planes], dtype=float)
        if not np.isfinite(matrix).all() or np.linalg.svd(matrix, compute_uv=False)[-1] < 0.25:
            continue
        # The minimum-norm correction has no component along a shared line.
        change = -(vertices[ids] @ matrix.T + offsets) @ np.linalg.pinv(matrix).T
        safe = np.linalg.norm(change, axis=1) <= 0.5 * voxel_size
        accepted = np.asarray(ids)[safe]
        result[accepted] += change[safe]
        changed.extend(accepted[np.any(result[accepted] != vertices[accepted], axis=1)])
        rejected -= len(accepted)
        if len(planes) == 3:
            corners.extend(accepted)
    if changed:
        _guard(vertices, result, incident, 0.0 if origin is None else origin)
    displacement = np.linalg.norm(result[changed] - vertices[changed], axis=1)
    rejected += len(changed) - np.count_nonzero(displacement)
    return result, dict(
        candidate_vertices=count,
        moved_vertices=int(np.count_nonzero(displacement)),
        rejected_vertices=int(rejected),
        corner_vertices=int(np.count_nonzero(np.any(result[corners] != vertices[corners], axis=1))),
        maximum_displacement=float(displacement.max(initial=0)),
    )
