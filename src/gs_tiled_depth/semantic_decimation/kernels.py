"""Numba collapse-replay and surface-distance geometry kernels."""

from __future__ import annotations

import numpy as np
from numba import njit

from .._replay import _safe, _used_indices

_MAX_EXACT_MERGED_VERTICES = 128


@njit(cache=True, nogil=True)
def _count_degenerate_faces_numba(vertices, faces):
    """Count degenerate faces matching mesh_validation.py's exact criterion."""
    count = 0
    for i in range(len(faces)):
        a = faces[i, 0]
        b = faces[i, 1]
        c = faces[i, 2]
        if a == b or b == c or c == a:
            count += 1
            continue
        ax, ay, az = vertices[a, 0], vertices[a, 1], vertices[a, 2]
        bx, by, bz = vertices[b, 0], vertices[b, 1], vertices[b, 2]
        cx, cy, cz = vertices[c, 0], vertices[c, 1], vertices[c, 2]
        if not (
            np.isfinite(ax)
            and np.isfinite(ay)
            and np.isfinite(az)
            and np.isfinite(bx)
            and np.isfinite(by)
            and np.isfinite(bz)
            and np.isfinite(cx)
            and np.isfinite(cy)
            and np.isfinite(cz)
        ):
            count += 1
            continue
        ux, uy, uz = bx - ax, by - ay, bz - az
        vx, vy, vz = cx - ax, cy - ay, cz - az
        nx = uy * vz - uz * vy
        ny = uz * vx - ux * vz
        nz = ux * vy - uy * vx
        area = 0.5 * np.sqrt(nx * nx + ny * ny + nz * nz)
        if not np.isfinite(area) or area <= 1e-12:
            count += 1
    return count


@njit(cache=True, nogil=True)
def _point_triangle_distance(px, py, pz, ax, ay, az, bx, by, bz, cx, cy, cz):
    """Exact Euclidean distance from point P to triangle ABC (Ericson algorithm)."""
    abx, aby, abz = bx - ax, by - ay, bz - az
    acx, acy, acz = cx - ax, cy - ay, cz - az
    apx, apy, apz = px - ax, py - ay, pz - az

    d1 = abx * apx + aby * apy + abz * apz
    d2 = acx * apx + acy * apy + acz * apz
    if d1 <= 0.0 and d2 <= 0.0:
        return np.sqrt(apx * apx + apy * apy + apz * apz)

    bpx, bpy, bpz = px - bx, py - by, pz - bz
    d3 = abx * bpx + aby * bpy + abz * bpz
    d4 = acx * bpx + acy * bpy + acz * bpz
    if d3 >= 0.0 and d4 <= d3:
        return np.sqrt(bpx * bpx + bpy * bpy + bpz * bpz)

    vc = d1 * d4 - d3 * d2
    if vc <= 0.0 and d1 >= 0.0 and d3 <= 0.0:
        v = d1 / (d1 - d3)
        dx = apx - v * abx
        dy = apy - v * aby
        dz = apz - v * abz
        return np.sqrt(dx * dx + dy * dy + dz * dz)

    cpx, cpy, cpz = px - cx, py - cy, pz - cz
    d5 = abx * cpx + aby * cpy + abz * cpz
    d6 = acx * cpx + acy * cpy + acz * cpz
    if d6 >= 0.0 and d5 <= d6:
        return np.sqrt(cpx * cpx + cpy * cpy + cpz * cpz)

    vb = d5 * d2 - d1 * d6
    if vb <= 0.0 and d2 >= 0.0 and d6 <= 0.0:
        w = d2 / (d2 - d6)
        dx = apx - w * acx
        dy = apy - w * acy
        dz = apz - w * acz
        return np.sqrt(dx * dx + dy * dy + dz * dz)

    va = d3 * d6 - d5 * d4
    if va <= 0.0 and (d4 - d3) >= 0.0 and (d5 - d6) >= 0.0:
        w = (d4 - d3) / ((d4 - d3) + (d5 - d6))
        dx = bpx - w * (cx - bx)
        dy = bpy - w * (cy - by)
        dz = bpz - w * (cz - bz)
        return np.sqrt(dx * dx + dy * dy + dz * dz)

    denom = va + vb + vc
    if denom <= 1e-30:
        return np.sqrt(apx * apx + apy * apy + apz * apz)
    inv_denom = 1.0 / denom
    v = vb * inv_denom
    w = vc * inv_denom
    dx = apx - abx * v - acx * w
    dy = apy - aby * v - acy * w
    dz = apz - abz * v - acz * w
    return np.sqrt(dx * dx + dy * dy + dz * dz)


@njit(cache=True, nogil=True)
def _min_dist_to_old_ring(px, py, pz, faces, head, links, positions, vertex, other):
    best = 1e300
    slot = head[vertex]
    while slot >= 0:
        i, j = divmod(slot, 3)
        slot = links[slot]
        a, b = faces[i, (j + 1) % 3], faces[i, (j + 2) % 3]
        if a == b or a == vertex or b == vertex:
            continue
        d = _point_triangle_distance(
            px,
            py,
            pz,
            positions[vertex, 0],
            positions[vertex, 1],
            positions[vertex, 2],
            positions[a, 0],
            positions[a, 1],
            positions[a, 2],
            positions[b, 0],
            positions[b, 1],
            positions[b, 2],
        )
        if d <= 1e-12:
            return 0.0
        if d < best:
            best = d
    slot = head[other]
    while slot >= 0:
        i, j = divmod(slot, 3)
        slot = links[slot]
        a, b = faces[i, (j + 1) % 3], faces[i, (j + 2) % 3]
        if a == b or a == other or b == other or a == vertex or b == vertex:
            continue
        d = _point_triangle_distance(
            px,
            py,
            pz,
            positions[other, 0],
            positions[other, 1],
            positions[other, 2],
            positions[a, 0],
            positions[a, 1],
            positions[a, 2],
            positions[b, 0],
            positions[b, 1],
            positions[b, 2],
        )
        if d <= 1e-12:
            return 0.0
        if d < best:
            best = d
    return best


@njit(cache=True, nogil=True)
def _min_dist_to_new_ring(px, py, pz, faces, head, links, positions, keep, drop, cx, cy, cz):
    best = 1e300
    for pass_idx in range(2):
        vertex = keep if pass_idx == 0 else drop
        other = drop if pass_idx == 0 else keep
        slot = head[vertex]
        while slot >= 0:
            i, j = divmod(slot, 3)
            slot = links[slot]
            a, b = faces[i, (j + 1) % 3], faces[i, (j + 2) % 3]
            if a == b or a == vertex or b == vertex or a == other or b == other:
                continue
            d = _point_triangle_distance(
                px,
                py,
                pz,
                cx,
                cy,
                cz,
                positions[a, 0],
                positions[a, 1],
                positions[a, 2],
                positions[b, 0],
                positions[b, 1],
                positions[b, 2],
            )
            if d <= 1e-12:
                return 0.0
            if d < best:
                best = d
    return best


@njit(cache=True, nogil=True)
def _preserves_surface_xyz(faces, head, links, positions, vertex, other, px, py, pz):
    """Reject inverted surviving triangles without allocating a coordinate array."""
    slot = head[vertex]
    while slot >= 0:
        i, j = divmod(slot, 3)
        slot = links[slot]
        a, b = faces[i, (j + 1) % 3], faces[i, (j + 2) % 3]
        if a == b or vertex == a or vertex == b:
            continue
        ux = positions[a, 0] - positions[vertex, 0]
        uy = positions[a, 1] - positions[vertex, 1]
        uz = positions[a, 2] - positions[vertex, 2]
        vx = positions[b, 0] - positions[vertex, 0]
        vy = positions[b, 1] - positions[vertex, 1]
        vz = positions[b, 2] - positions[vertex, 2]
        nx, ny, nz = uy * vz - uz * vy, uz * vx - ux * vz, ux * vy - uy * vx
        dx = px - positions[vertex, 0]
        dy = py - positions[vertex, 1]
        dz = pz - positions[vertex, 2]
        norm2 = nx * nx + ny * ny + nz * nz
        if a != other and b != other and norm2 > 0:
            ux, uy, uz = ux - dx, uy - dy, uz - dz
            vx, vy, vz = vx - dx, vy - dy, vz - dz
            if nx * (uy * vz - uz * vy) + ny * (uz * vx - ux * vz) + nz * (ux * vy - uy * vx) <= 0:
                return False
    return True


@njit(cache=True, nogil=True)
def _checks_normal_deviation(
    faces, head, links, positions, orig_normals, vertex, other, cx, cy, cz, cos_max_dev
):
    slot = head[vertex]
    while slot >= 0:
        i, j = divmod(slot, 3)
        slot = links[slot]
        a, b = faces[i, (j + 1) % 3], faces[i, (j + 2) % 3]
        if a == b or a == vertex or b == vertex or a == other or b == other:
            continue
        ux = positions[a, 0] - cx
        uy = positions[a, 1] - cy
        uz = positions[a, 2] - cz
        vx = positions[b, 0] - cx
        vy = positions[b, 1] - cy
        vz = positions[b, 2] - cz
        nx = uy * vz - uz * vy
        ny = uz * vx - ux * vz
        nz = ux * vy - uy * vx
        nlen = np.sqrt(nx * nx + ny * ny + nz * nz)
        if nlen <= 1e-18:
            return False
        dot = (nx * orig_normals[i, 0] + ny * orig_normals[i, 1] + nz * orig_normals[i, 2]) / nlen
        if dot < cos_max_dev:
            return False
    return True


@njit(cache=True, nogil=True)
def _is_collinear_drop(positions, keep, drop, other_n, max_perp_dist, cos_min_angle):
    """Return True if drop lies strictly between keep and other_n along a straight segment."""
    if other_n < 0 or other_n == keep or other_n == drop:
        return False
    abx = positions[other_n, 0] - positions[keep, 0]
    aby = positions[other_n, 1] - positions[keep, 1]
    abz = positions[other_n, 2] - positions[keep, 2]
    ab2 = abx * abx + aby * aby + abz * abz
    if ab2 <= 1e-24:
        return False
    apx = positions[drop, 0] - positions[keep, 0]
    apy = positions[drop, 1] - positions[keep, 1]
    apz = positions[drop, 2] - positions[keep, 2]
    t = (apx * abx + apy * aby + apz * abz) / ab2
    if t <= 0.0 or t >= 1.0:
        return False
    rx = apx - t * abx
    ry = apy - t * aby
    rz = apz - t * abz
    if rx * rx + ry * ry + rz * rz > max_perp_dist * max_perp_dist:
        return False
    pbx = positions[other_n, 0] - positions[drop, 0]
    pby = positions[other_n, 1] - positions[drop, 1]
    pbz = positions[other_n, 2] - positions[drop, 2]
    ap_len = np.sqrt(apx * apx + apy * apy + apz * apz)
    pb_len = np.sqrt(pbx * pbx + pby * pby + pbz * pbz)
    if ap_len <= 1e-12 or pb_len <= 1e-12:
        return False
    cos_ang = (apx * pbx + apy * pby + apz * pbz) / (ap_len * pb_len)
    return cos_ang >= cos_min_angle


@njit(cache=True, nogil=True)
def _evaluate_candidate(
    faces,
    head,
    links,
    positions,
    orig_positions,
    orig_normals,
    keep,
    drop,
    cx,
    cy,
    cz,
    fwd_bound_k,
    fwd_bound_d,
    bwd_bound_k,
    bwd_bound_d,
    max_init_err_merged,
    merged_head,
    merged_next,
    merged_count,
    budget,
    cos_max_dev,
):
    """Evaluate a collapse candidate; return (ok, new_fwd, new_bwd, step_err)."""
    if not _preserves_surface_xyz(faces, head, links, positions, keep, drop, cx, cy, cz):
        return False, 1e300, 1e300, 1e300
    if not _preserves_surface_xyz(faces, head, links, positions, drop, keep, cx, cy, cz):
        return False, 1e300, 1e300, 1e300
    if not _checks_normal_deviation(
        faces, head, links, positions, orig_normals, keep, drop, cx, cy, cz, cos_max_dev
    ):
        return False, 1e300, 1e300, 1e300
    if not _checks_normal_deviation(
        faces, head, links, positions, orig_normals, drop, keep, cx, cy, cz, cos_max_dev
    ):
        return False, 1e300, 1e300, 1e300

    base_fwd = fwd_bound_k if fwd_bound_k >= fwd_bound_d else fwd_bound_d
    rem_fwd = budget - base_fwd
    fwd = _min_dist_to_old_ring(cx, cy, cz, faces, head, links, positions, keep, drop)
    if fwd > rem_fwd:
        return False, base_fwd + fwd, 1e300, fwd

    # Check chord deviation of new surviving 1-ring triangle centroids and edge midpoints
    # against the current 1-ring so long edges spanning curved bumps are caught before rollback.
    chord_err = 0.0
    has_surviving = False
    for pass_idx in range(2):
        vertex = keep if pass_idx == 0 else drop
        other = drop if pass_idx == 0 else keep
        slot = head[vertex]
        while slot >= 0:
            i, j = divmod(slot, 3)
            slot = links[slot]
            a, b = faces[i, (j + 1) % 3], faces[i, (j + 2) % 3]
            if a == b or a == vertex or b == vertex or a == other or b == other:
                continue
            has_surviving = True
            tx = (cx + positions[a, 0] + positions[b, 0]) / 3.0
            ty = (cy + positions[a, 1] + positions[b, 1]) / 3.0
            tz = (cz + positions[a, 2] + positions[b, 2]) / 3.0
            d_tri = _min_dist_to_old_ring(tx, ty, tz, faces, head, links, positions, keep, drop)
            if d_tri > rem_fwd:
                return False, base_fwd + d_tri, 1e300, d_tri
            if d_tri > chord_err:
                chord_err = d_tri
            ex = 0.5 * (cx + positions[a, 0])
            ey = 0.5 * (cy + positions[a, 1])
            ez = 0.5 * (cz + positions[a, 2])
            d_e = _min_dist_to_old_ring(ex, ey, ez, faces, head, links, positions, keep, drop)
            if d_e > rem_fwd:
                return False, base_fwd + d_e, 1e300, d_e
            if d_e > chord_err:
                chord_err = d_e

    if not has_surviving:
        return False, 1e300, 1e300, 1e300

    fwd_step = fwd if fwd >= chord_err else chord_err
    new_fwd = base_fwd + fwd_step
    if new_fwd > budget:
        return False, new_fwd, 1e300, fwd_step

    total_merged = merged_count[keep] + merged_count[drop]
    if total_merged <= _MAX_EXACT_MERGED_VERTICES:
        bwd_exact = 0.0
        for pass_idx in range(2):
            cur = merged_head[keep] if pass_idx == 0 else merged_head[drop]
            while cur >= 0:
                d = _min_dist_to_new_ring(
                    orig_positions[cur, 0],
                    orig_positions[cur, 1],
                    orig_positions[cur, 2],
                    faces,
                    head,
                    links,
                    positions,
                    keep,
                    drop,
                    cx,
                    cy,
                    cz,
                )
                if d > bwd_exact:
                    bwd_exact = d
                if bwd_exact + max_init_err_merged > budget:
                    return False, new_fwd, bwd_exact + max_init_err_merged, max(fwd_step, bwd_exact)
                cur = merged_next[cur]
        new_bwd = bwd_exact + max_init_err_merged
    else:
        step_k = _min_dist_to_new_ring(
            positions[keep, 0],
            positions[keep, 1],
            positions[keep, 2],
            faces,
            head,
            links,
            positions,
            keep,
            drop,
            cx,
            cy,
            cz,
        )
        step_d = _min_dist_to_new_ring(
            positions[drop, 0],
            positions[drop, 1],
            positions[drop, 2],
            faces,
            head,
            links,
            positions,
            keep,
            drop,
            cx,
            cy,
            cz,
        )
        if step_k >= 1e299 or step_d >= 1e299:
            return False, 1e300, 1e300, 1e300
        bwd_exact = step_k if step_k >= step_d else step_d
        new_bwd = (bwd_bound_k if bwd_bound_k >= bwd_bound_d else bwd_bound_d) + bwd_exact

    if new_bwd > budget:
        return False, new_fwd, new_bwd, max(fwd_step, bwd_exact)
    return True, new_fwd, new_bwd, max(fwd_step, bwd_exact)


@njit(cache=True, nogil=True)
def _replay_tolerance_numba(
    original_faces,
    orig_positions,
    orig_normals,
    vertex_tol,
    hard_locked_in,
    collinear_1d_in,
    col_n0_in,
    col_n1_in,
    v_kind,
    v_kind_union,
    collapses,
    order,
    native_points,
    has_native,
    cos_max_dev,
    min_face_count,
    collinear_max_dist_units,
    cos_collinear_angle,
    init_fwd_bound,
    init_bwd_bound,
    init_base_err,
):
    """Replay QEM collapses with 1D collinear, one-sided, and tightened error bounds."""
    vcount = len(orig_positions)
    fcount = len(original_faces)
    positions = orig_positions.copy()
    faces = original_faces.copy()
    tol = vertex_tol.copy()
    hard_locked = hard_locked_in.copy()
    collinear_1d = collinear_1d_in.copy()
    col_n0 = col_n0_in.copy()
    col_n1 = col_n1_in.copy()
    dirty = np.zeros(vcount, dtype=np.bool_)
    fwd_bound = init_fwd_bound.copy()
    bwd_bound = init_bwd_bound.copy()
    max_init_err = init_base_err.copy()

    merged_head = np.arange(vcount, dtype=np.int32)
    merged_tail = np.arange(vcount, dtype=np.int32)
    merged_next = np.full(vcount, -1, dtype=np.int32)
    merged_count = np.ones(vcount, dtype=np.int32)

    last = np.full(vcount, -1, dtype=np.int32)
    for i in range(len(collapses)):
        k = collapses[i, 0]
        if 0 <= k < vcount:
            last[k] = i
    native = np.full(vcount, -1, dtype=np.int32)
    if has_native:
        for i in range(len(order)):
            native[order[i]] = i

    head = np.full(vcount, -1, dtype=np.int32)
    links = np.empty(faces.size, dtype=np.int32)
    for slot in range(faces.size):
        v = faces[slot // 3, slot % 3]
        links[slot] = head[v]
        head[v] = slot

    marks = np.full(vcount, -1, dtype=np.int32)
    face_alive = np.ones(fcount, dtype=np.bool_)
    alive_faces = fcount
    accepted = 0
    accepted_collinear_1d = 0
    accepted_one_sided = 0
    rejected_protected = 0
    rejected_topology = 0
    rejected_error = 0

    for stamp in range(len(collapses)):
        if alive_faces <= min_face_count:
            break
        keep = collapses[stamp, 0]
        drop = collapses[stamp, 1]
        if keep == drop or keep < 0 or drop < 0 or keep >= vcount or drop >= vcount:
            continue
        if head[keep] < 0 or head[drop] < 0:
            continue

        # Swap symmetrically when drop is constrained and keep is less constrained,
        # so hard-locked vertices (including local_shared) and 1D curves are never lost.
        swapped = False
        if (hard_locked[drop] or collinear_1d[drop]) and (
            not hard_locked[keep] and not collinear_1d[keep]
        ):
            keep, drop = drop, keep
            swapped = True
        elif hard_locked[drop] and collinear_1d[keep]:
            if (drop == col_n0[keep] or drop == col_n1[keep]) and (
                (v_kind_union[drop] & v_kind[keep]) == v_kind[keep]
            ):
                keep, drop = drop, keep
                swapped = True

        if hard_locked[drop]:
            rejected_protected += 1
            continue

        keep_constrained = hard_locked[keep] or collinear_1d[keep]
        drop_col = collinear_1d[drop]
        mode = 0  # 0: free-free, 1: one-sided interior->constrained, 2: collinear 1D
        col_other = -1

        budget = tol[keep] if tol[keep] < tol[drop] else tol[drop]
        if budget <= 0.0:
            rejected_protected += 1
            continue

        if drop_col:
            # Case 3: 1D collinear collapse along drop's curve onto neighbor keep.
            if keep == col_n0[drop]:
                col_other = col_n1[drop]
            elif keep == col_n1[drop]:
                col_other = col_n0[drop]
            else:
                rejected_protected += 1
                continue
            if (v_kind_union[keep] & v_kind[drop]) != v_kind[drop]:
                rejected_protected += 1
                continue
            # Prevent collapsing a 3-edge 1D loop into a 2-edge loop.
            if collinear_1d[keep] and (col_other == col_n0[keep] or col_other == col_n1[keep]):
                rejected_protected += 1
                continue
            if (
                col_other >= 0
                and collinear_1d[col_other]
                and (col_n0[col_other] == keep or col_n1[col_other] == keep)
            ):
                rejected_protected += 1
                continue
            max_perp = budget * 0.1
            if collinear_max_dist_units < max_perp:
                max_perp = collinear_max_dist_units
            if not _is_collinear_drop(
                positions, keep, drop, col_other, max_perp, cos_collinear_angle
            ):
                rejected_protected += 1
                continue
            mode = 2
        elif keep_constrained:
            # Case 2: one-sided collapse of free interior drop onto constrained keep.
            mode = 1

        if not _safe(faces, head, links, keep, drop, marks, stamp):
            rejected_topology += 1
            continue

        max_init_merged = (
            max_init_err[keep] if max_init_err[keep] >= max_init_err[drop] else max_init_err[drop]
        )

        best_ok = False
        best_cx = 0.0
        best_cy = 0.0
        best_cz = 0.0
        best_fwd = 1e300
        best_bwd = 1e300
        best_step = 1e300

        if mode > 0:
            # Keep stays strictly fixed at its current position.
            cx, cy, cz = positions[keep, 0], positions[keep, 1], positions[keep, 2]
            ok, nf, nb, se = _evaluate_candidate(
                faces,
                head,
                links,
                positions,
                orig_positions,
                orig_normals,
                keep,
                drop,
                cx,
                cy,
                cz,
                fwd_bound[keep],
                fwd_bound[drop],
                bwd_bound[keep],
                bwd_bound[drop],
                max_init_merged,
                merged_head,
                merged_next,
                merged_count,
                budget,
                cos_max_dev,
            )
            if ok:
                best_ok = True
                best_cx, best_cy, best_cz = cx, cy, cz
                best_fwd, best_bwd, best_step = nf, nb, se
        else:
            # Case 1: free-free collapse; try native final QEM position first when clean.
            if (
                not swapped
                and has_native
                and last[keep] == stamp
                and native[keep] >= 0
                and not dirty[keep]
                and not dirty[drop]
            ):
                nx = native_points[native[keep], 0]
                ny = native_points[native[keep], 1]
                nz = native_points[native[keep], 2]
                ok, nf, nb, se = _evaluate_candidate(
                    faces,
                    head,
                    links,
                    positions,
                    orig_positions,
                    orig_normals,
                    keep,
                    drop,
                    nx,
                    ny,
                    nz,
                    fwd_bound[keep],
                    fwd_bound[drop],
                    bwd_bound[keep],
                    bwd_bound[drop],
                    max_init_merged,
                    merged_head,
                    merged_next,
                    merged_count,
                    budget,
                    cos_max_dev,
                )
                if ok:
                    best_ok = True
                    best_cx, best_cy, best_cz = nx, ny, nz
                    best_fwd, best_bwd, best_step = nf, nb, se

            if not best_ok:
                mx = 0.5 * (positions[keep, 0] + positions[drop, 0])
                my = 0.5 * (positions[keep, 1] + positions[drop, 1])
                mz = 0.5 * (positions[keep, 2] + positions[drop, 2])
                for ci in range(3):
                    if ci == 0:
                        cx, cy, cz = positions[keep, 0], positions[keep, 1], positions[keep, 2]
                    elif ci == 1:
                        cx, cy, cz = positions[drop, 0], positions[drop, 1], positions[drop, 2]
                    else:
                        cx, cy, cz = mx, my, mz
                    ok, nf, nb, se = _evaluate_candidate(
                        faces,
                        head,
                        links,
                        positions,
                        orig_positions,
                        orig_normals,
                        keep,
                        drop,
                        cx,
                        cy,
                        cz,
                        fwd_bound[keep],
                        fwd_bound[drop],
                        bwd_bound[keep],
                        bwd_bound[drop],
                        max_init_merged,
                        merged_head,
                        merged_next,
                        merged_count,
                        budget,
                        cos_max_dev,
                    )
                    best_bound = best_fwd if best_fwd >= best_bwd else best_bwd
                    cur_bound = nf if nf >= nb else nb
                    if ok and (
                        not best_ok
                        or se < best_step
                        or (se == best_step and cur_bound < best_bound)
                    ):
                        best_ok = True
                        best_cx, best_cy, best_cz = cx, cy, cz
                        best_fwd, best_bwd, best_step = nf, nb, se
                        best_bound = cur_bound
                        if best_step <= 0.1 * budget and best_bound <= 0.5 * budget:
                            break

        if not best_ok:
            if mode == 0:
                dirty[keep] = True
            dirty[drop] = True
            rejected_error += 1
            continue

        # Commit collapse.
        positions[keep, 0] = best_cx
        positions[keep, 1] = best_cy
        positions[keep, 2] = best_cz
        tol[keep] = budget
        fwd_bound[keep] = best_fwd
        bwd_bound[keep] = best_bwd
        max_init_err[keep] = max_init_merged

        # Update 1D neighbor links when collapsing a collinear vertex.
        if mode == 2:
            collinear_1d[drop] = False
            if col_other >= 0 and collinear_1d[col_other]:
                if col_n0[col_other] == drop:
                    col_n0[col_other] = keep
                elif col_n1[col_other] == drop:
                    col_n1[col_other] = keep
                if (
                    col_n0[col_other] == col_n1[col_other]
                    or col_n0[col_other] == col_other
                    or col_n1[col_other] == col_other
                ):
                    collinear_1d[col_other] = False
                    hard_locked[col_other] = True
            if collinear_1d[keep]:
                if col_n0[keep] == drop:
                    col_n0[keep] = col_other
                elif col_n1[keep] == drop:
                    col_n1[keep] = col_other
                if col_n0[keep] == col_n1[keep] or col_n0[keep] == keep or col_n1[keep] == keep:
                    collinear_1d[keep] = False
                    hard_locked[keep] = True
            accepted_collinear_1d += 1
        elif mode == 1:
            accepted_one_sided += 1

        # Splice merged original-vertex lists.
        merged_next[merged_tail[keep]] = merged_head[drop]
        merged_tail[keep] = merged_tail[drop]
        merged_count[keep] += merged_count[drop]

        # Count removed faces once (ignore already-collapsed degenerate faces).
        slot = head[drop]
        while slot >= 0:
            following = links[slot]
            i, j = divmod(slot, 3)
            a, b = faces[i, (j + 1) % 3], faces[i, (j + 2) % 3]
            if face_alive[i] and (a == keep or b == keep):
                face_alive[i] = False
                alive_faces -= 1
            faces[i, j] = keep
            links[slot] = head[keep]
            head[keep] = slot
            slot = following
        head[drop] = -1
        accepted += 1

    # Compact surviving faces while keeping original face IDs for per-class error reporting.
    used = np.zeros(vcount, dtype=np.bool_)
    surviving_count = 0
    for i in range(fcount):
        a, b, c = faces[i, 0], faces[i, 1], faces[i, 2]
        if a != b and b != c and c != a:
            used[a] = True
            used[b] = True
            used[c] = True
            surviving_count += 1

    comp_order = _used_indices(used, np.int32)
    remap = np.full(vcount, -1, dtype=np.int32)
    for i in range(len(comp_order)):
        remap[comp_order[i]] = i

    out_faces = np.empty((surviving_count, 3), dtype=np.int32)
    surv_orig_ids = np.empty(surviving_count, dtype=np.int32)
    out_idx = 0
    for i in range(fcount):
        a, b, c = faces[i, 0], faces[i, 1], faces[i, 2]
        if a != b and b != c and c != a:
            out_faces[out_idx, 0] = remap[a]
            out_faces[out_idx, 1] = remap[b]
            out_faces[out_idx, 2] = remap[c]
            surv_orig_ids[out_idx] = i
            out_idx += 1

    out_vertices = positions[comp_order]
    out_bounds = np.empty(len(comp_order), dtype=np.float64)
    max_bound = 0.0
    for i in range(len(comp_order)):
        vi = comp_order[i]
        bval = fwd_bound[vi] if fwd_bound[vi] >= bwd_bound[vi] else bwd_bound[vi]
        out_bounds[i] = bval
        if bval > max_bound:
            max_bound = bval

    return (
        out_vertices,
        out_faces,
        surv_orig_ids,
        comp_order,
        out_bounds,
        max_init_err[comp_order],
        max_bound,
        accepted,
        accepted_collinear_1d,
        accepted_one_sided,
        rejected_protected,
        rejected_topology,
        rejected_error,
    )
