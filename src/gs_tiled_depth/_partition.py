"""Reduce peak QEM memory by simplifying flat spatial partitions sequentially."""

import gc
import tempfile
from pathlib import Path

import numpy as np
from numba import njit

from ._replay import _used_indices, protected_face_count
from ._simplification import topology_with_boundary
from .console import Progress

_MAX_PART_FACES = 20_000_000
_MAX_PARTITIONS = 16
_MAX_PARTITION_DEPTH = 2
_BATCH_SIZE = 250_000


def _pick_split_axis_and_cut(
    centers: np.ndarray, *, shift: int = 0, round_idx: int = 0
) -> tuple[int, float]:
    extents = np.ptp(centers, axis=0)
    axis = int(extents.argmax())
    if shift == 0:
        return axis, float(np.median(centers[:, axis]))
    alt = (axis + shift) % 3
    if extents[alt] > 1e-9:
        axis = alt
    quantile = 0.35 if round_idx % 2 == 0 else 0.65
    return axis, float(np.quantile(centers[:, axis], quantile))


def _split(vertices, faces, *, shift: int = 0):
    # Sample centroids to avoid sorting or gathering the full mesh.
    centers = vertices[faces[::101] if len(faces) >= 1010 else faces].mean(axis=1)
    axis, cut = _pick_split_axis_and_cut(centers, shift=shift, round_idx=0)
    side = np.empty(len(faces), dtype=bool)
    for start in range(0, len(faces), _BATCH_SIZE):
        batch = faces[start : start + _BATCH_SIZE]
        side[start : start + len(batch)] = vertices[batch, axis].mean(axis=1) > cut
    return side


def _target_part_count(face_count: int) -> int:
    if face_count <= _MAX_PART_FACES:
        return 2
    needed = (face_count + _MAX_PART_FACES - 1) // _MAX_PART_FACES
    cap = _MAX_PARTITIONS if face_count <= 320_000_000 else 32
    count = 2
    while count < needed and count < cap:
        count *= 2
    return count


def _sample_bucket_centers(
    vertices,
    faces,
    part_id,
    active_buckets,
    max_samples=4096,
    *,
    shift: int = 0,
    round_idx: int = 0,
):
    counts = np.bincount(part_id, minlength=max(active_buckets) + 1)
    samples = {b: [] for b in active_buckets}
    strides = {b: max(1, int(counts[b]) // max_samples) for b in active_buckets}
    seen = {b: 0 for b in active_buckets}
    for start in range(0, len(faces), _BATCH_SIZE):
        stop = min(start + _BATCH_SIZE, len(faces))
        batch_pid = part_id[start:stop]
        batch_faces = faces[start:stop]
        for b in active_buckets:
            if len(samples[b]) >= max_samples:
                continue
            sel = np.flatnonzero(batch_pid == b)
            if not len(sel):
                continue
            stride = strides[b]
            offset = (stride - (seen[b] % stride)) % stride
            seen[b] += len(sel)
            picked = sel[offset::stride]
            if len(picked):
                remaining = max_samples - len(samples[b])
                if len(picked) > remaining:
                    picked = picked[:remaining]
                samples[b].append(vertices[batch_faces[picked]].mean(axis=1))
    result = {}
    for b, chunks in samples.items():
        if chunks:
            centers = np.vstack(chunks)
            axis, cut = _pick_split_axis_and_cut(centers, shift=shift, round_idx=round_idx)
            result[b] = (axis, cut)
    return result


def _assign_partitions(vertices, faces, target_parts: int, *, shift: int = 0) -> np.ndarray:
    """Assign faces to up to ``target_parts`` flat spatial buckets using uint8 IDs."""
    n_faces = len(faces)
    part_id = np.zeros(n_faces, dtype=np.uint8)
    side = _split(vertices, faces) if shift == 0 else _split(vertices, faces, shift=shift)
    if not side.any() or side.all():
        return part_id
    part_id[side] = 1
    del side
    next_id = 2
    round_idx = 1
    while next_id < target_parts:
        active = list(range(next_id))
        splits = (
            _sample_bucket_centers(vertices, faces, part_id, active)
            if shift == 0
            else _sample_bucket_centers(
                vertices, faces, part_id, active, shift=shift, round_idx=round_idx
            )
        )
        round_idx += 1
        if not splits:
            break
        # Pre-assign new IDs for buckets that have a valid split.
        new_ids = {}
        for b in active:
            if next_id >= target_parts:
                break
            if b in splits:
                new_ids[b] = next_id
                next_id += 1
        if not new_ids:
            break
        high_counts = {b: 0 for b in new_ids}
        low_counts = {b: 0 for b in new_ids}
        for start in range(0, n_faces, _BATCH_SIZE):
            stop = min(start + _BATCH_SIZE, n_faces)
            batch_pid = part_id[start:stop]
            batch_faces = faces[start:stop]
            for b, child_id in new_ids.items():
                sel = np.flatnonzero(batch_pid == b)
                if not len(sel):
                    continue
                axis, cut = splits[b]
                high = vertices[batch_faces[sel], axis].mean(axis=1) > cut
                n_high = int(np.count_nonzero(high))
                high_counts[b] += n_high
                low_counts[b] += len(sel) - n_high
                if n_high:
                    batch_pid[sel[high]] = child_id
        # Collapse any degenerate split back into its parent bucket.
        for b, child_id in new_ids.items():
            if high_counts[b] == 0 or low_counts[b] == 0:
                part_id[part_id == child_id] = b
    return part_id


@njit(cache=True)
def _shared_vertices(faces, part_id, vertex_count):
    owner = np.full(vertex_count, np.uint8(255), dtype=np.uint8)
    for i in range(len(faces)):
        pid = part_id[i]
        for k in range(3):
            v = faces[i, k]
            prev = owner[v]
            if prev == 255:
                owner[v] = pid
            elif prev != pid:
                owner[v] = 254
    return owner == 254


def _validate(vertices, before, points, triangles, *, boundary_points=None):
    boundary, edges, non_manifold, _ = before
    after, keys, count, duplicate = topology_with_boundary(triangles, len(points))
    if duplicate or count > non_manifold or not np.array_equal(edges, keys):
        return None
    expected = vertices[boundary] if boundary_points is None else boundary_points
    if not np.array_equal(expected, points[after]):
        return None
    return after


def _simplify_local_part(vertices, ids, faces, ratio, conservative, offset, shared, log):
    from .mesh_simplification import _simplify_attempt

    local = vertices[ids]
    before = topology_with_boundary(faces, len(local))
    boundary, edges, non_manifold, _ = before
    # A vertex-only connection can belong to both halves without lying on
    # an open edge. QEM cannot protect that connection with border pins.
    if np.any(shared[ids] & ~boundary):
        log("[simplification] shared vertex outside the protected boundary")
        return None
    minimum = protected_face_count(faces, boundary)
    target = max(4, int(len(faces) * ratio))
    agg = 7
    if conservative or minimum > target:
        target = max(target, round(len(faces) * 0.54), minimum)
        agg = 4
    if target >= len(faces):
        return vertices[:0], ids[faces], len(faces), 0

    points, triangles, restored, reason = _simplify_attempt(
        local,
        faces,
        target,
        True,
        {"boundary_edges": len(edges), "non_manifold_edges": non_manifold},
        boundary,
        local[boundary],
        agg,
    )
    if reason is not None or points is None:
        log(f"[simplification] rejected partition: {reason}")
        return None
    after = _validate(local, before, points, triangles)
    if after is None:
        return None
    inner, remapped = _remap_boundary(points, triangles, after, ids[boundary], offset)
    return inner, remapped, target, restored


def _part(vertices, source, mask, used, ratio, conservative, offset, shared, log, depth=0):
    ids = _used_indices(used, np.int32)
    mapping = np.cumsum(used, dtype=np.int32)
    mapping -= 1
    faces = np.empty((np.count_nonzero(mask), 3), dtype=np.int32)
    cursor = 0
    for start in range(0, len(source), _BATCH_SIZE):
        batch = slice(start, start + _BATCH_SIZE)
        selected = source[batch][mask[batch]]
        faces[cursor : cursor + len(selected)] = mapping[selected]
        cursor += len(selected)
    del selected, mapping, mask
    return _simplify_local_part(vertices, ids, faces, ratio, conservative, offset, shared, log)


def _extract_part(source, part_id, pid, vertex_count, progress: Progress):
    used = np.zeros(vertex_count, dtype=bool)
    face_count = 0
    for start in range(0, len(source), _BATCH_SIZE):
        stop = min(start + _BATCH_SIZE, len(source))
        progress.update(start, 2 * len(source))
        sel = part_id[start:stop] == pid
        if sel.any():
            selected = source[start:stop][sel]
            used[selected] = True
            face_count += len(selected)
    if not face_count:
        return None, None
    ids = _used_indices(used, np.int32)
    mapping = np.cumsum(used, dtype=np.int32)
    mapping -= 1
    del used
    faces = np.empty((face_count, 3), dtype=np.int32)
    cursor = 0
    for start in range(0, len(source), _BATCH_SIZE):
        stop = min(start + _BATCH_SIZE, len(source))
        progress.update(len(source) + start, 2 * len(source))
        sel = part_id[start:stop] == pid
        if sel.any():
            selected = source[start:stop][sel]
            next_cursor = cursor + len(selected)
            faces[cursor:next_cursor] = mapping[selected]
            cursor = next_cursor
    del mapping
    return ids, faces


def _remap_boundary(points, triangles, after, boundary_ids, offset):
    # All parts share the original IDs on the cut. Never weld by proximity.
    inner = points[~after]
    # Temporary IDs include unused originals until all parts are merged.
    dtype = np.int32 if offset + len(inner) <= np.iinfo(np.int32).max else np.int64
    remap = np.empty(len(points), dtype=dtype)
    remap[after] = boundary_ids
    remap[~after] = np.arange(offset, offset + len(inner), dtype=dtype)
    return inner, remap[triangles]


def _merge_many(vertices, parts):
    """Gather only referenced points in original, then part order."""
    sources = (vertices, *(part[0] for part in parts))
    used = np.zeros(sum(map(len, sources)), dtype=bool)
    for part in parts:
        used[part[1]] = True
    count = np.count_nonzero(used)
    if count > np.iinfo(np.int32).max:
        return None
    points = np.empty((count, 3), dtype=np.result_type(*sources))
    start = cursor = 0
    for source in sources:
        for i in range(0, len(source), _BATCH_SIZE):
            batch = source[i : i + _BATCH_SIZE]
            mask = used[start : start + len(batch)]
            stop = cursor + np.count_nonzero(mask)
            points[cursor:stop] = batch[mask]
            start += len(batch)
            cursor = stop
    # Only store the IDs that survive compaction, in the same order as points.
    dtype = np.int32 if len(used) <= np.iinfo(np.int32).max else np.int64
    retained = _used_indices(used, dtype)
    del used
    triangles = np.empty((sum(len(part[1]) for part in parts), 3), dtype=np.int32)
    cursor = 0
    for part in parts:
        faces = part[1]
        for i in range(0, len(faces), _BATCH_SIZE):
            batch = faces[i : i + _BATCH_SIZE]
            triangles[cursor : cursor + len(batch)] = np.searchsorted(retained, batch)
            cursor += len(batch)
    return points, triangles


def _merge(vertices, left, right):
    """Gather only referenced points in original, left, right order."""
    return _merge_many(vertices, (left, right))


def _merge_many_spilled(vertices, total_len, part_specs):
    """Merge spilled (path, shape, dtype) partitions while keeping only one loaded at a time."""
    used = np.zeros(total_len, dtype=bool)
    total_faces = 0
    for spec in part_specs:
        faces = np.load(spec["faces_path"], mmap_mode="r")
        used[faces] = True
        total_faces += len(faces)
        del faces
    count = np.count_nonzero(used)
    if count > np.iinfo(np.int32).max:
        return None
    result_dtype = np.result_type(vertices.dtype, *(spec["inner_dtype"] for spec in part_specs))
    points = np.empty((count, 3), dtype=result_dtype)
    start = cursor = 0
    for i in range(0, len(vertices), _BATCH_SIZE):
        batch = vertices[i : i + _BATCH_SIZE]
        mask = used[start : start + len(batch)]
        stop = cursor + np.count_nonzero(mask)
        points[cursor:stop] = batch[mask]
        start += len(batch)
        cursor = stop
    for spec in part_specs:
        source = np.load(spec["inner_path"], mmap_mode="r")
        for i in range(0, len(source), _BATCH_SIZE):
            batch = source[i : i + _BATCH_SIZE]
            mask = used[start : start + len(batch)]
            stop = cursor + np.count_nonzero(mask)
            points[cursor:stop] = batch[mask]
            start += len(batch)
            cursor = stop
        del source
    dtype = np.int32 if len(used) <= np.iinfo(np.int32).max else np.int64
    retained = _used_indices(used, dtype)
    del used
    triangles = np.empty((total_faces, 3), dtype=np.int32)
    cursor = 0
    for spec in part_specs:
        faces = np.load(spec["faces_path"], mmap_mode="r")
        for i in range(0, len(faces), _BATCH_SIZE):
            batch = faces[i : i + _BATCH_SIZE]
            triangles[cursor : cursor + len(batch)] = np.searchsorted(retained, batch)
            cursor += len(batch)
        del faces
    del retained
    return points, triangles


def simplify_partitioned(
    vertices, faces, requested, metrics, log, before, depth=0, *, scratch_dir=None
):
    """Try flat boundary-preserving QEM partitions, returning None for a full-mesh retry."""
    from .mesh_simplification import _trim_free_heap_pages

    if len(faces) < 4 or max(len(vertices), len(faces)) > np.iinfo(np.int32).max:
        return None
    target_parts = _target_part_count(len(faces))
    part_id = _assign_partitions(vertices, faces, target_parts)
    active_ids = np.unique(part_id)
    if len(active_ids) < 2:
        return None
    boundary, edges, non_manifold, _ = before
    minimum = protected_face_count(faces, boundary)
    if minimum == len(faces):
        return None
    ratio = requested / len(faces)
    conservative = minimum > requested
    shared = _shared_vertices(faces, part_id, len(vertices))
    log(
        f"[simplification] simplifying {len(active_ids)} spatial partitions "
        f"(max_part_faces={int(np.bincount(part_id).max()):,})"
    )
    parts = []
    part_specs = []
    total_out_faces = 0
    target = 0
    restored = 0
    offset = len(vertices)
    spill_ctx = (
        tempfile.TemporaryDirectory(prefix=".partition-spill-", dir=scratch_dir)
        if scratch_dir is not None
        else None
    )
    try:
        spill_root = Path(spill_ctx.name) if spill_ctx is not None else None
        for index, pid in enumerate(active_ids, start=1):
            label = f"[simplification] partition {index}/{len(active_ids)}"
            log(f"{label} extracting faces")
            progress = Progress(f"{label} scanning faces", emit=log)
            ids, local_faces = _extract_part(faces, part_id, int(pid), len(vertices), progress)
            if ids is None or local_faces is None:
                continue
            log(f"{label} simplifying {len(local_faces):,} faces")
            part = _simplify_local_part(
                vertices, ids, local_faces, ratio, conservative, offset, shared, log
            )
            del ids, local_faces
            if part is None:
                gc.collect()
                _trim_free_heap_pages()
                return None
            inner, remapped, p_target, p_restored = part
            target += p_target
            restored += p_restored
            total_out_faces += len(remapped)
            offset += len(inner)
            if spill_root is not None:
                inner_path = spill_root / f"inner_{index}.npy"
                faces_path = spill_root / f"faces_{index}.npy"
                np.save(inner_path, inner)
                np.save(faces_path, remapped)
                part_specs.append(
                    {
                        "inner_path": inner_path,
                        "faces_path": faces_path,
                        "inner_dtype": inner.dtype,
                    }
                )
                del inner, remapped, part
            else:
                parts.append(part)
            gc.collect()
            _trim_free_heap_pages()
        del part_id, shared
        if total_out_faces >= len(faces):
            return None
        log("[simplification] merging partitions")
        if spill_root is not None:
            merged = _merge_many_spilled(vertices, offset, part_specs)
            part_specs.clear()
        else:
            merged = _merge_many(vertices, parts)
            parts.clear()
    finally:
        if spill_ctx is not None:
            spill_ctx.cleanup()
    if merged is None:
        return None
    points, triangles = merged
    del merged
    if _validate(vertices, before, points, triangles) is None:
        return None
    if metrics is not None:
        metrics.update(
            input_faces=len(faces),
            input_boundary_edges=len(edges),
            input_non_manifold_edges=non_manifold,
            preserve_border=True,
            requested_target_face_count=requested,
            applied_target_face_count=target,
            output_faces=len(triangles),
            retention=len(triangles) / len(faces),
            kept_input=False,
            attempts=[
                dict(
                    target_face_count=target,
                    result_faces=len(triangles),
                    restored_vertices=restored,
                    rejected=None,
                )
            ],
        )
    return points, triangles
