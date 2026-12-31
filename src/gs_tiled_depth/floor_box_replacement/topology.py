"""Grid-loop tracing and component topology helpers for floor box replacement."""

from __future__ import annotations

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

from ..mesh_topology import _face_adjacency_pairs


def _trace_grid_loops(comp_mask: np.ndarray) -> list[list[tuple[int, int]]]:
    """Trace simple directed boundary loops around a 4-connected boolean mask."""
    mask = np.asarray(comp_mask, dtype=bool)
    if not mask.size or not np.any(mask):
        return []
    padded = np.pad(mask, 1, mode="constant", constant_values=False)
    outgoing: dict[tuple[int, int], list[tuple[int, int]]] = {}

    def _add_edges(rs: np.ndarray, cs: np.ndarray, dr0: int, dc0: int, dr1: int, dc1: int) -> None:
        if not len(rs):
            return
        for r_val, c_val in zip(rs.tolist(), cs.tolist(), strict=True):
            a = (r_val + dr0, c_val + dc0)
            b = (r_val + dr1, c_val + dc1)
            outgoing.setdefault(a, []).append(b)

    # Vectorized boundary-edge extraction (only O(perimeter) entries touch Python).
    lr, lc = np.nonzero(mask & ~padded[1:-1, :-2])
    _add_edges(lr, lc, 0, 0, 1, 0)
    br, bc = np.nonzero(mask & ~padded[2:, 1:-1])
    _add_edges(br, bc, 1, 0, 1, 1)
    rr, rc = np.nonzero(mask & ~padded[1:-1, 2:])
    _add_edges(rr, rc, 1, 1, 0, 1)
    tr, tc = np.nonzero(mask & ~padded[:-2, 1:-1])
    _add_edges(tr, tc, 0, 1, 0, 0)

    loops: list[list[tuple[int, int]]] = []
    while outgoing:
        start = next(iter(outgoing))
        nxt_list = outgoing[start]
        curr = nxt_list.pop(0)
        if not nxt_list:
            del outgoing[start]
        loop = [start]
        prev = start
        while curr != start:
            loop.append(curr)
            candidates = outgoing.get(curr)
            if not candidates:
                return []
            if len(candidates) == 1:
                nxt = candidates.pop(0)
                del outgoing[curr]
            else:
                dr = curr[0] - prev[0]
                dc = curr[1] - prev[1]
                # Prefer sharpest left turn so the interior stays on the left.
                prefs = [(-dc, dr), (dr, dc), (dc, -dr)]
                chosen_idx = 0
                for pdr, pdc in prefs:
                    target = (curr[0] + pdr, curr[1] + pdc)
                    if target in candidates:
                        chosen_idx = candidates.index(target)
                        break
                nxt = candidates.pop(chosen_idx)
                if not candidates:
                    del outgoing[curr]
            prev = curr
            curr = nxt
        # Remove collinear intermediate grid vertices.
        simplified: list[tuple[int, int]] = []
        n = len(loop)
        for i in range(n):
            p_prev = loop[(i - 1) % n]
            p_curr = loop[i]
            p_next = loop[(i + 1) % n]
            d1r, d1c = p_curr[0] - p_prev[0], p_curr[1] - p_prev[1]
            d2r, d2c = p_next[0] - p_curr[0], p_next[1] - p_curr[1]
            if d1r * d2c - d1c * d2r != 0:
                simplified.append(p_curr)
        if len(simplified) >= 3:
            loops.append(simplified)
    return loops


def _loop_signed_area(loop: list[tuple[int, int]]) -> float:
    n = len(loop)
    total = 0.0
    for i in range(n):
        x0, y0 = loop[i]
        x1, y1 = loop[(i + 1) % n]
        total += x0 * y1 - x1 * y0
    return 0.5 * total


def _point_in_orthogonal_loop(pt: tuple[float, float], loop: list[tuple[int, int]]) -> bool:
    """Return True if point pt lies strictly inside an orthogonal loop."""
    px, py = pt
    inside = False
    n = len(loop)
    for i in range(n):
        x0, y0 = loop[i]
        x1, y1 = loop[(i + 1) % n]
        if (y0 > py) != (y1 > py):
            ix = x0 + (py - y0) * (x1 - x0) / (y1 - y0)
            if px < ix:
                inside = not inside
    return inside


def _hole_interior_probe(hole: list[tuple[int, int]]) -> tuple[float, float]:
    """Return a point strictly inside a clockwise orthogonal hole loop (never on a pinch corner)."""
    x0, y0 = hole[0]
    x1, y1 = hole[1]
    dx = x1 - x0
    dy = y1 - y0
    sx = 1.0 if dx > 0 else (-1.0 if dx < 0 else 0.0)
    sy = 1.0 if dy > 0 else (-1.0 if dy < 0 else 0.0)
    return (0.5 * (x0 + x1) + 0.25 * sy, 0.5 * (y0 + y1) - 0.25 * sx)


def _region_connected_components(
    vertices: np.ndarray, faces: np.ndarray, face_ids: np.ndarray
) -> list[np.ndarray]:
    if not len(face_ids):
        return []
    pairs = _face_adjacency_pairs(faces[face_ids], len(vertices))
    if not len(pairs):
        return [face_ids]
    graph = csr_matrix(
        (np.ones(len(pairs), dtype=bool), (pairs[:, 0], pairs[:, 1])),
        shape=(len(face_ids), len(face_ids)),
    )
    _, labels = connected_components(graph, directed=False)
    order = np.argsort(labels, kind="stable")
    counts = np.bincount(labels)
    bounds = np.r_[0, np.cumsum(counts)]
    return [face_ids[order[bounds[i] : bounds[i + 1]]] for i in range(len(counts))]


def _remove_checkerboard_pinches(occupied: np.ndarray, support: np.ndarray) -> np.ndarray:
    """Clear the lower-support cell in any 2x2 checkerboard pinch so vertices stay manifold."""
    nu, nv = occupied.shape
    if nu < 2 or nv < 2:
        return occupied
    out = occupied.copy()
    for _ in range(16):
        a = out[:-1, :-1]
        b = out[1:, :-1]
        c = out[:-1, 1:]
        d = out[1:, 1:]
        diag1 = a & d & ~b & ~c
        diag2 = b & c & ~a & ~d
        if not (np.any(diag1) or np.any(diag2)):
            break
        rs1, cs1 = np.nonzero(diag1)
        for r, k in zip(rs1.tolist(), cs1.tolist(), strict=True):
            if out[r, k] and out[r + 1, k + 1]:
                if support[r, k] <= support[r + 1, k + 1]:
                    out[r, k] = False
                else:
                    out[r + 1, k + 1] = False
        rs2, cs2 = np.nonzero(diag2)
        for r, k in zip(rs2.tolist(), cs2.tolist(), strict=True):
            if out[r + 1, k] and out[r, k + 1]:
                if support[r + 1, k] <= support[r, k + 1]:
                    out[r + 1, k] = False
                else:
                    out[r, k + 1] = False
    return out
