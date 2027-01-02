"""Chunked T-junction detection for triangle meshes."""

from __future__ import annotations

import gc
import math
from typing import Any

import numpy as np
from scipy.spatial import cKDTree

from ..mesh_topology import _FACE_BATCH_SIZE, _UINT32_MAX
from .manifold import _default_validation_workers

_T_JUNCTION_PARAM_EPS = 0.02


def _detect_t_junctions_chunked(
    vertices: np.ndarray,
    faces: np.ndarray,
    valid_face_mask: np.ndarray,
    *,
    tolerance: float,
    chunk_face_budget: int,
) -> list[dict[str, Any]]:
    """Detect T-junctions where a vertex lies strictly inside a non-incident edge."""
    valid_ids = np.flatnonzero(valid_face_mask)
    if not len(valid_ids) or tolerance <= 0.0:
        return []

    vcount = len(vertices)
    valid_faces = faces[valid_ids]
    n_valid = len(valid_faces)
    idx_dtype = np.int32 if max(vcount, len(faces)) <= np.iinfo(np.int32).max else np.int64
    u_arr = np.empty(n_valid * 3, dtype=idx_dtype)
    v_arr = np.empty(n_valid * 3, dtype=idx_dtype)
    f_arr = np.empty(n_valid * 3, dtype=idx_dtype)
    for edge_idx, (c0, c1) in enumerate(((0, 1), (1, 2), (2, 0))):
        sl = slice(edge_idx * n_valid, (edge_idx + 1) * n_valid)
        a = valid_faces[:, c0].astype(idx_dtype, copy=False)
        b = valid_faces[:, c1].astype(idx_dtype, copy=False)
        forward = a < b
        u_arr[sl] = np.where(forward, a, b)
        v_arr[sl] = np.where(forward, b, a)
        f_arr[sl] = valid_ids
    del valid_faces, valid_ids

    if vcount <= _UINT32_MAX:
        keys = (u_arr.astype(np.uint64) << np.uint64(32)) | v_arr.astype(np.uint64)
        order = np.argsort(keys, kind="quicksort")
        keys_s = keys[order]
        del keys
        starts = np.flatnonzero(np.r_[True, keys_s[1:] != keys_s[:-1]])
        del keys_s
    else:
        order = np.lexsort((v_arr, u_arr))
        u_s = u_arr[order]
        v_s = v_arr[order]
        diff = (u_s[1:] != u_s[:-1]) | (v_s[1:] != v_s[:-1])
        starts = np.flatnonzero(np.r_[True, diff])
        del u_s, v_s, diff

    n_half = len(u_arr)
    start_order = order[starts]
    edges_u = u_arr[start_order]
    edges_v = v_arr[start_order]
    del start_order, u_arr, v_arr
    f_s = f_arr[order]
    del f_arr, order

    counts = np.diff(np.r_[starts, n_half])

    boundary_edge_idx = np.flatnonzero(counts == 1)
    if not len(boundary_edge_idx):
        return []
    cand_verts = np.unique(np.concatenate((edges_u[boundary_edge_idx], edges_v[boundary_edge_idx])))
    del boundary_edge_idx
    cand_pts = np.ascontiguousarray(vertices[cand_verts], dtype=np.float64)
    vertex_tree = cKDTree(cand_pts)

    budget = max(1, int(chunk_face_budget))
    found: dict[tuple[int, int, int], dict[str, Any]] = {}
    workers = _default_validation_workers()

    for start in range(0, len(edges_u), budget):
        stop = min(start + budget, len(edges_u))
        sub_u = edges_u[start:stop]
        sub_v = edges_v[start:stop]
        sub_a = vertices[sub_u]
        sub_b = vertices[sub_v]
        sub_vec = sub_b - sub_a
        sub_len_sq = np.sum(sub_vec * sub_vec, axis=1)
        sub_len = np.sqrt(np.maximum(sub_len_sq, 0.0))
        eligible = np.flatnonzero(sub_len > 2.0 * tolerance)
        if not len(eligible):
            continue
        sub_mid = 0.5 * (sub_a[eligible] + sub_b[eligible])
        sub_radii = 0.5 * sub_len[eligible] + tolerance
        hits_list = vertex_tree.query_ball_point(sub_mid, r=sub_radii, workers=workers)
        for rel_i, hits in enumerate(hits_list):
            if not hits:
                continue
            local_ei = int(eligible[rel_i])
            ei = start + local_ei
            a = int(sub_u[local_ei])
            b = int(sub_v[local_ei])
            rs = int(starts[ei])
            rc = int(counts[ei])
            # Incident face vertices of this edge (typically 1–2 faces).
            inc_fids = f_s[rs : rs + rc]
            pa = sub_a[local_ei]
            ab = sub_vec[local_ei]
            len_sq = float(sub_len_sq[local_ei])
            for hi in hits:
                vid = int(cand_verts[hi])
                if vid == a or vid == b:
                    continue
                shares_face = False
                for fid in inc_fids:
                    if (
                        int(faces[fid, 0]) == vid
                        or int(faces[fid, 1]) == vid
                        or int(faces[fid, 2]) == vid
                    ):
                        shares_face = True
                        break
                if shares_face:
                    continue
                pv = cand_pts[hi]
                edge_len = math.sqrt(len_sq)
                t = float(np.dot(pv - pa, ab) / len_sq)
                if t * edge_len <= tolerance or (1.0 - t) * edge_len <= tolerance:
                    continue
                closest = pa + t * ab
                dist = float(np.linalg.norm(pv - closest))
                if dist <= tolerance:
                    key = (vid, a, b)
                    if key not in found or dist < found[key]["distance"]:
                        found[key] = {
                            "vertex": vid,
                            "edge": (a, b),
                            "faces": [int(x) for x in inc_fids],
                            "t": t,
                            "distance": dist,
                            "point": [float(pv[0]), float(pv[1]), float(pv[2])],
                        }

    del edges_u, edges_v, starts, counts, f_s, cand_verts, cand_pts, vertex_tree
    if n_valid >= _FACE_BATCH_SIZE:
        from ..mesh_simplification import _trim_free_heap_pages

        gc.collect()
        _trim_free_heap_pages()
    return [found[k] for k in sorted(found)]
