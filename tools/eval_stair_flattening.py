"""Isolated PoC for semantic-seeded, geometry-verified stair-tread flattening.

Takes a reconstructed mesh (`.ply` or `.usdc`) and its aligned #152 face-level
semantic sidecar (`sidecar_faces.npz`), detects distinct stair flights from
upward-facing `stairs`-labeled seed faces, verifies regular step rises, grows
each tread safely across adjacent horizontal faces (stopping at risers,
obstacles, an area cap, and a seed XZ distance cap), flattens each tread
toward its area-weighted median height with displacement clamping and stepwise
normal-flip backoff.

With `--run-production`, also compares two production-equivalent pipelines
(skipping `hole_filling`, which requires Gaussian evidence):
  - prod_before: cleaning -> smoothing -> simplification -> plane_flattening
  - prod_after:  cleaning -> smoothing -> stair_flattening -> simplification -> plane_flattening
"""

from __future__ import annotations

import argparse
import hashlib
import json
import resource
import time
from collections import deque
from pathlib import Path

import numpy as np
import open3d as o3d
import trimesh
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree

from gs_tiled_depth.config import load_config
from gs_tiled_depth.meshio import load_mesh, mesh_from_arrays, save_mesh
from gs_tiled_depth.meshops import clean_mesh, flatten_mesh_planes, simplify_mesh, smooth_mesh
from gs_tiled_depth.tile_mesh import _boundary_edges

STAIRS_ID = 3
OBSTACLE_ID = 4
BACKOFF_FACTORS = (1.0, 0.85, 0.70, 0.50, 0.30, 0.15, 0.0)

STEP_PALETTE = np.asarray(
    [
        [230, 25, 75],
        [60, 180, 75],
        [255, 225, 25],
        [0, 130, 200],
        [245, 130, 48],
        [145, 30, 180],
        [70, 240, 240],
        [240, 50, 230],
    ],
    dtype=np.uint8,
)


def _peak_rss_mib() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _weighted_median(values: np.ndarray, weights: np.ndarray) -> float:
    order = np.argsort(values)
    v_sorted = values[order]
    w_sorted = weights[order]
    cdf = np.cumsum(w_sorted)
    cutoff = 0.5 * float(cdf[-1])
    return float(v_sorted[np.searchsorted(cdf, cutoff)])


def _cluster_seed_faces(points: np.ndarray, radius: float) -> list[np.ndarray]:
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
    return [np.asarray(v, dtype=np.int64) for v in groups.values()]


def _detect_height_peaks(
    heights: np.ndarray,
    weights: np.ndarray,
    *,
    bin_size: float = 0.01,
    smooth_sigma_bins: float = 1.5,
    min_peak_area: float = 0.015,
    min_rise: float = 0.09,
) -> list[tuple[float, float]]:
    if not len(heights):
        return []
    lo = float(np.floor(heights.min() / bin_size) * bin_size) - 3 * bin_size
    hi = float(np.ceil(heights.max() / bin_size) * bin_size) + 4 * bin_size
    bins = np.arange(lo, hi, bin_size)
    if len(bins) < 4:
        return []
    hist, edges = np.histogram(heights, bins=bins, weights=weights)
    smooth = gaussian_filter1d(hist.astype(np.float64), sigma=smooth_sigma_bins)
    centers = 0.5 * (edges[:-1] + edges[1:])

    cand = []
    for i in range(1, len(smooth) - 1):
        if smooth[i] >= smooth[i - 1] and smooth[i] >= smooth[i + 1]:
            window_area = float(hist[max(0, i - 1) : min(len(hist), i + 2)].sum())
            if window_area >= min_peak_area:
                cand.append((float(centers[i]), window_area, float(smooth[i])))

    cand.sort(key=lambda x: x[2], reverse=True)
    selected: list[tuple[float, float]] = []
    for y_val, w_area, _ in cand:
        if all(abs(y_val - sy) >= min_rise for sy, _ in selected):
            selected.append((y_val, w_area))
    selected.sort(key=lambda x: x[0])
    return selected


def _verify_regular_flight(
    peaks: list[tuple[float, float]],
    *,
    min_steps: int = 3,
    min_rise: float = 0.09,
    max_rise: float = 0.28,
) -> list[tuple[float, float]]:
    if len(peaks) < min_steps:
        return []
    best: list[tuple[float, float]] = []
    cur: list[tuple[float, float]] = [peaks[0]]
    for prev, nxt in zip(peaks[:-1], peaks[1:], strict=True):
        rise = nxt[0] - prev[0]
        if min_rise <= rise <= max_rise:
            cur.append(nxt)
        else:
            if len(cur) > len(best):
                best = cur
            cur = [nxt]
    if len(cur) > len(best):
        best = cur
    return best if len(best) >= min_steps else []


def _build_face_adjacency_list(mesh: trimesh.Trimesh) -> list[list[int]]:
    adj: list[list[int]] = [[] for _ in range(len(mesh.faces))]
    for a, b in mesh.face_adjacency:
        ia, ib = int(a), int(b)
        adj[ia].append(ib)
        adj[ib].append(ia)
    return adj


def _grow_tread(
    seed_faces: np.ndarray,
    y_peak: float,
    adj: list[list[int]],
    centroids: np.ndarray,
    normals: np.ndarray,
    areas: np.ndarray,
    labels: np.ndarray,
    claimed: np.ndarray,
    *,
    band_half: float,
    grow_ny_min: float,
    max_tread_area: float,
    max_seed_xy_dist: float,
) -> np.ndarray:
    queue: deque[int] = deque()
    tread: list[int] = []
    visited = set()
    total_area = 0.0
    step_seeds: list[int] = []

    for fi in seed_faces:
        idx = int(fi)
        if claimed[idx] or idx in visited:
            continue
        if abs(float(centroids[idx, 1]) - y_peak) <= band_half and float(normals[idx, 1]) >= 0.70:
            visited.add(idx)
            queue.append(idx)
            step_seeds.append(idx)

    if not step_seeds:
        return np.empty(0, dtype=np.int64)
    seed_tree = cKDTree(centroids[step_seeds][:, [0, 2]]) if max_seed_xy_dist > 0 else None

    while queue:
        idx = queue.popleft()
        face_area = float(areas[idx])
        if total_area + face_area > max_tread_area:
            break
        tread.append(idx)
        total_area += face_area
        for nb in adj[idx]:
            if nb in visited or claimed[nb]:
                continue
            if int(labels[nb]) == OBSTACLE_ID:
                continue
            if (
                float(normals[nb, 1]) >= grow_ny_min
                and abs(float(centroids[nb, 1]) - y_peak) <= band_half
            ):
                if seed_tree is not None:
                    d_xz, _ = seed_tree.query(centroids[nb, [0, 2]])
                    if float(d_xz) > max_seed_xy_dist:
                        continue
                visited.add(nb)
                queue.append(nb)

    return np.asarray(tread, dtype=np.int64)


def _face_normals_and_areas(
    vertices: np.ndarray, faces: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    tris = vertices[faces]
    cross = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    twice_area = np.linalg.norm(cross, axis=1)
    areas = 0.5 * twice_area
    normals = np.divide(cross, np.maximum(twice_area[:, None], 1e-30))
    return normals, areas


def _tread_stats(vertices: np.ndarray, faces: np.ndarray, tread_faces: np.ndarray) -> dict:
    tris = vertices[faces[tread_faces]]
    ys = tris[:, :, 1].mean(axis=1)
    normals, areas = _face_normals_and_areas(vertices, faces[tread_faces])
    w = areas / max(float(areas.sum()), 1e-12)
    y_med = _weighted_median(ys, areas)
    vert_ys = vertices[np.unique(faces[tread_faces]), 1]
    res = np.abs(vert_ys - y_med)
    dots = np.clip(normals[:, 1], -1.0, 1.0)
    angles = np.degrees(np.arccos(dots))
    return {
        "target_y": float(y_med),
        "area": float(areas.sum()),
        "faces": int(len(tread_faces)),
        "vert_rms": float(np.sqrt(np.mean((vert_ys - y_med) ** 2))),
        "vert_p95": float(np.percentile(res, 95)),
        "angle_deg_mean": float(np.sum(angles * w)),
        "angle_deg_p95": float(np.percentile(angles, 95)),
    }


def _probe_tread_on_mesh(
    scene: o3d.t.geometry.RaycastingScene,
    sample_pts_xz: np.ndarray,
    y_ref: float,
    band: float = 0.08,
) -> dict:
    """Measure surface flatness on an arbitrary (e.g. simplified) mesh via downward rays."""
    if not len(sample_pts_xz):
        return {"hit_frac": 0.0, "rms": None, "p95": None, "angle_deg_mean": None}
    n = len(sample_pts_xz)
    rays = np.zeros((n, 6), dtype=np.float32)
    rays[:, 0] = sample_pts_xz[:, 0]
    rays[:, 1] = y_ref + band
    rays[:, 2] = sample_pts_xz[:, 1]
    rays[:, 4] = -1.0
    out = scene.cast_rays(o3d.core.Tensor(rays))
    t = out["t_hit"].numpy().astype(np.float64)
    nrms = out["primitive_normals"].numpy().astype(np.float64)
    y_hit = (y_ref + band) - t
    ok = np.isfinite(y_hit) & (y_hit >= y_ref - band)
    if int(ok.sum()) < 3:
        return {
            "hit_frac": float(ok.mean()),
            "rms": None,
            "p95": None,
            "angle_deg_mean": None,
        }
    yh = y_hit[ok]
    y_med = float(np.median(yh))
    res = np.abs(yh - y_med)
    ang = np.degrees(np.arccos(np.clip(np.abs(nrms[ok, 1]), 0.0, 1.0)))
    return {
        "hit_frac": float(ok.mean()),
        "median_y": y_med,
        "rms": float(np.sqrt(np.mean((yh - y_med) ** 2))),
        "p95": float(np.percentile(res, 95)),
        "angle_deg_mean": float(ang.mean()),
    }


def _export_flight_crop(
    mesh: trimesh.Trimesh,
    lo: np.ndarray,
    hi: np.ndarray,
    out_path: Path,
    config: dict,
) -> None:
    fc = np.asarray(mesh.triangles_center)
    keep = np.all((fc >= lo) & (fc <= hi), axis=1)
    idxs = np.flatnonzero(keep)
    if not len(idxs):
        return
    sub = mesh.submesh([idxs], append=True)
    save_mesh(sub, out_path, config)


def _transfer_labels_to_mesh(
    target_mesh: trimesh.Trimesh,
    src_centroids: np.ndarray,
    src_labels: np.ndarray,
    src_confs: np.ndarray,
    max_dist: float = 0.08,
) -> tuple[np.ndarray, np.ndarray]:
    tgt_c = np.asarray(target_mesh.triangles_center, dtype=np.float64)
    dists, idxs = cKDTree(src_centroids).query(tgt_c)
    labels = src_labels[idxs].copy()
    confs = src_confs[idxs].copy()
    far = dists > max_dist
    labels[far] = 0
    confs[far] = 0.0
    return labels, confs


def _flatten_stairs(
    mesh: trimesh.Trimesh,
    labels: np.ndarray,
    confs: np.ndarray,
    args: argparse.Namespace,
) -> tuple[trimesh.Trimesh, list[dict], dict, np.ndarray]:
    """Detect regular stair flights and flatten treads with stepwise flip backoff."""
    vertices_orig = np.asarray(mesh.vertices, dtype=np.float64).copy()
    faces = np.asarray(mesh.faces, dtype=np.int64).copy()
    centroids = np.asarray(mesh.triangles_center, dtype=np.float64)
    normals_orig, areas_orig = _face_normals_and_areas(vertices_orig, faces)

    seed_mask = (
        (labels == STAIRS_ID) & (confs >= args.min_conf) & (normals_orig[:, 1] >= args.seed_ny_min)
    )
    seed_indices = np.flatnonzero(seed_mask)
    claimed = np.zeros(len(faces), dtype=bool)
    tread_face_color_ids = np.full(len(faces), -1, dtype=np.int64)
    vertices_new = vertices_orig.copy()
    verified_flights: list[dict] = []

    if not len(seed_indices):
        return (
            mesh,
            [],
            {
                "seed_faces": 0,
                "tread_faces": 0,
                "moved_vertices": 0,
                "candidate_vertices": 0,
                "interior_vertices": 0,
                "backoff_vertices": 0,
                "rolled_back_vertices": 0,
                "disp_p95": 0.0,
                "disp_max": 0.0,
                "flipped_faces": 0,
                "new_degenerate_faces": 0,
            },
            tread_face_color_ids,
        )

    adj = _build_face_adjacency_list(mesh)
    clusters = _cluster_seed_faces(centroids[seed_indices], args.cluster_radius)
    clusters.sort(key=lambda cl: float(centroids[seed_indices[cl], 1].min()))

    vert_target_sum = np.zeros(len(vertices_orig), dtype=np.float64)
    vert_target_w = np.zeros(len(vertices_orig), dtype=np.float64)

    for ci, local_cl in enumerate(clusters):
        cl_faces = seed_indices[local_cl]
        peaks = _detect_height_peaks(
            centroids[cl_faces, 1],
            areas_orig[cl_faces],
            min_peak_area=args.min_peak_area,
            min_rise=args.min_rise,
        )
        verified_peaks = _verify_regular_flight(
            peaks,
            min_steps=args.min_steps,
            min_rise=args.min_rise,
            max_rise=args.max_rise,
        )
        if not verified_peaks:
            continue

        flight_treads = []
        for si, (y_peak, _) in enumerate(verified_peaks):
            tread_faces = _grow_tread(
                cl_faces,
                y_peak,
                adj,
                centroids,
                normals_orig,
                areas_orig,
                labels,
                claimed,
                band_half=args.band_half,
                grow_ny_min=args.grow_ny_min,
                max_tread_area=args.max_tread_area,
                max_seed_xy_dist=args.max_seed_xy_dist,
            )
            if len(tread_faces) < 3:
                continue
            claimed[tread_faces] = True
            tread_face_color_ids[tread_faces] = si % len(STEP_PALETTE)
            t_verts = faces[tread_faces]
            t_y_target = _weighted_median(centroids[tread_faces, 1], areas_orig[tread_faces])
            t_area_per_face = areas_orig[tread_faces] / 3.0
            for corner in range(3):
                np.add.at(vert_target_sum, t_verts[:, corner], t_y_target * t_area_per_face)
                np.add.at(vert_target_w, t_verts[:, corner], t_area_per_face)
            flight_treads.append(
                {"step": si, "peak_y": y_peak, "target_y": t_y_target, "faces": tread_faces}
            )

        if len(flight_treads) >= args.min_steps:
            verified_flights.append({"cluster": ci, "treads": flight_treads})

    if not verified_flights:
        return (
            mesh,
            [],
            {
                "seed_faces": int(len(seed_indices)),
                "tread_faces": 0,
                "moved_vertices": 0,
                "candidate_vertices": 0,
                "interior_vertices": 0,
                "backoff_vertices": 0,
                "rolled_back_vertices": 0,
                "disp_p95": 0.0,
                "disp_max": 0.0,
                "flipped_faces": 0,
                "new_degenerate_faces": 0,
            },
            tread_face_color_ids,
        )

    has_non_tread = np.zeros(len(vertices_orig), dtype=bool)
    has_non_tread[faces[~claimed].ravel()] = True
    moved_verts = np.flatnonzero(vert_target_w > 0)
    vert_is_interior = ~has_non_tread[moved_verts]

    # Desired clamped delta per moved vertex.
    desired_delta = np.zeros(len(vertices_orig), dtype=np.float64)
    for vi, is_int in zip(moved_verts, vert_is_interior, strict=True):
        target_y = vert_target_sum[vi] / vert_target_w[vi]
        weight = 1.0 if is_int else args.boundary_weight
        desired_delta[vi] = float(
            np.clip((target_y - vertices_orig[vi, 1]) * weight, -args.max_disp, args.max_disp)
        )

    # Stepwise backoff: instead of zeroing offending vertices immediately, step them down.
    factor_idx = np.zeros(len(vertices_orig), dtype=np.int8)
    moved_set = np.zeros(len(vertices_orig), dtype=bool)
    moved_set[moved_verts] = True
    touch_faces = np.flatnonzero(moved_set[faces].any(axis=1))
    vertices_new[moved_verts, 1] = vertices_orig[moved_verts, 1] + desired_delta[moved_verts]

    max_step_idx = len(BACKOFF_FACTORS) - 1
    for _ in range(max_step_idx * 4):
        n_after, a_after = _face_normals_and_areas(vertices_new, faces[touch_faces])
        dots = np.sum(normals_orig[touch_faces] * n_after, axis=1)
        bad_local = (dots <= args.min_normal_dot) | (a_after <= 1e-12)
        if not np.any(bad_local):
            break
        bad_verts = np.unique(faces[touch_faces[bad_local]])
        changed = False
        for iv in bad_verts:
            if moved_set[iv] and factor_idx[iv] < max_step_idx:
                factor_idx[iv] += 1
                f = BACKOFF_FACTORS[int(factor_idx[iv])]
                vertices_new[iv, 1] = vertices_orig[iv, 1] + desired_delta[iv] * f
                changed = True
        if not changed:
            break

    n_after_t, a_after_t = _face_normals_and_areas(vertices_new, faces[touch_faces])
    dots_t = np.sum(normals_orig[touch_faces] * n_after_t, axis=1)
    flipped_faces = int(np.count_nonzero(dots_t <= 0.0))
    new_degen_faces = int(
        np.count_nonzero((a_after_t <= 1e-12) & (areas_orig[touch_faces] > 1e-12))
    )
    disps = np.abs(vertices_new[moved_verts, 1] - vertices_orig[moved_verts, 1])
    backoff_verts = int(np.count_nonzero(factor_idx[moved_verts] > 0))
    rolled_back_verts = int(np.count_nonzero(factor_idx[moved_verts] == max_step_idx))

    flights_out = []
    for f_idx, fl in enumerate(verified_flights):
        tread_reports = []
        all_f_ids = np.concatenate([t["faces"] for t in fl["treads"]])
        f_lo = centroids[all_f_ids].min(axis=0) - args.crop_margin
        f_hi = centroids[all_f_ids].max(axis=0) + args.crop_margin
        before_targets = []
        after_targets = []
        for t in fl["treads"]:
            sb = _tread_stats(vertices_orig, faces, t["faces"])
            sa = _tread_stats(vertices_new, faces, t["faces"])
            before_targets.append(sb["target_y"])
            after_targets.append(sa["target_y"])
            tread_reports.append(
                {
                    "step": t["step"],
                    "peak_y": t["peak_y"],
                    "sample_xz": centroids[t["faces"]][:, [0, 2]].tolist(),
                    "before": sb,
                    "after": sa,
                }
            )
        rises_before = [
            round(b - a, 4) for a, b in zip(before_targets[:-1], before_targets[1:], strict=True)
        ]
        rises_after = [
            round(b - a, 4) for a, b in zip(after_targets[:-1], after_targets[1:], strict=True)
        ]
        flights_out.append(
            {
                "flight": f_idx,
                "cluster": fl["cluster"],
                "step_count": len(fl["treads"]),
                "bbox_min": f_lo.tolist(),
                "bbox_max": f_hi.tolist(),
                "rises_before": rises_before,
                "rises_after": rises_after,
                "treads": tread_reports,
            }
        )

    safety = {
        "seed_faces": int(len(seed_indices)),
        "tread_faces": int(claimed.sum()),
        "moved_vertices": int(np.count_nonzero(disps > 0)),
        "candidate_vertices": int(len(moved_verts)),
        "interior_vertices": int(vert_is_interior.sum()),
        "backoff_vertices": backoff_verts,
        "rolled_back_vertices": rolled_back_verts,
        "disp_p95": float(np.percentile(disps, 95)) if len(disps) else 0.0,
        "disp_max": float(disps.max()) if len(disps) else 0.0,
        "flipped_faces": flipped_faces,
        "new_degenerate_faces": new_degen_faces,
    }
    return mesh_from_arrays(vertices_new, faces), flights_out, safety, tread_face_color_ids


def _ray_scene(mesh: trimesh.Trimesh) -> o3d.t.geometry.RaycastingScene:
    tm = o3d.t.geometry.TriangleMesh(
        o3d.core.Tensor(np.asarray(mesh.vertices, dtype=np.float32)),
        o3d.core.Tensor(np.asarray(mesh.faces, dtype=np.int32)),
    )
    sc = o3d.t.geometry.RaycastingScene()
    sc.add_triangles(tm)
    return sc


def _strip_samples(flights: list[dict]) -> list[dict]:
    cleaned = []
    for fl in flights:
        c_fl = dict(fl)
        c_fl["treads"] = [{k: v for k, v in t.items() if k != "sample_xz"} for t in fl["treads"]]
        cleaned.append(c_fl)
    return cleaned


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mesh_path", type=Path)
    parser.add_argument("sidecar_npz", type=Path)
    parser.add_argument("config_path", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--min-conf", type=float, default=0.35)
    parser.add_argument("--seed-ny-min", type=float, default=0.70)
    parser.add_argument("--grow-ny-min", type=float, default=0.75)
    parser.add_argument("--cluster-radius", type=float, default=0.85)
    parser.add_argument("--band-half", type=float, default=0.045)
    parser.add_argument("--min-rise", type=float, default=0.09)
    parser.add_argument("--max-rise", type=float, default=0.28)
    parser.add_argument("--min-steps", type=int, default=3)
    parser.add_argument("--min-peak-area", type=float, default=0.015)
    parser.add_argument("--max-tread-area", type=float, default=1.5)
    parser.add_argument("--max-seed-xy-dist", type=float, default=0.45)
    parser.add_argument("--max-disp", type=float, default=0.06)
    parser.add_argument("--boundary-weight", type=float, default=1.0)
    parser.add_argument("--min-normal-dot", type=float, default=0.05)
    parser.add_argument("--crop-margin", type=float, default=0.35)
    parser.add_argument("--run-production", action="store_true")
    args = parser.parse_args()

    t0 = time.perf_counter()
    config = load_config(args.config_path)
    mesh = load_mesh(args.mesh_path)
    if not isinstance(mesh, trimesh.Trimesh):
        raise ValueError(f"Expected Trimesh from {args.mesh_path}")
    with np.load(args.sidecar_npz) as sc:
        labels = np.asarray(sc["multi_label"], dtype=np.int64)
        confs = np.asarray(sc["multi_conf"], dtype=np.float32)
        src_centroids = np.asarray(sc["face_centroids"], dtype=np.float64)
    if len(labels) != len(mesh.faces):
        raise ValueError(
            f"Sidecar face count ({len(labels)}) != mesh face count ({len(mesh.faces)})"
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    mesh_after, flights, safety, color_ids = _flatten_stairs(mesh, labels, confs, args)

    _, topo_before = _boundary_edges(np.asarray(mesh.faces), return_topology=True)
    _, topo_after = _boundary_edges(np.asarray(mesh_after.faces), return_topology=True)
    save_mesh(mesh, args.output_dir / "mesh_before.usdc", config)
    save_mesh(mesh_after, args.output_dir / "mesh_after.usdc", config)
    for fl in flights:
        lo, hi = np.asarray(fl["bbox_min"]), np.asarray(fl["bbox_max"])
        _export_flight_crop(
            mesh, lo, hi, args.output_dir / f"flight_{fl['flight']}_before.usdc", config
        )
        _export_flight_crop(
            mesh_after, lo, hi, args.output_dir / f"flight_{fl['flight']}_after.usdc", config
        )

    face_colors = np.full((len(mesh.faces), 4), [190, 190, 190, 255], dtype=np.uint8)
    hit = color_ids >= 0
    if np.any(hit):
        face_colors[hit, :3] = STEP_PALETTE[color_ids[hit]]
    trimesh.Trimesh(
        vertices=np.asarray(mesh_after.vertices),
        faces=np.asarray(mesh_after.faces),
        face_colors=face_colors,
        process=False,
    ).export(args.output_dir / "treads_debug.ply")

    print(
        f"[baseline crisp] flights={len(flights)} tread_faces={safety['tread_faces']:,} "
        f"moved={safety['moved_vertices']:,} backoff={safety['backoff_vertices']} "
        f"full_rollback={safety['rolled_back_vertices']} "
        f"flipped={safety['flipped_faces']} new_degen={safety['new_degenerate_faces']}"
    )
    for fl in flights:
        print(f"  Flight {fl['flight']} ({fl['step_count']} steps):")
        for t in fl["treads"]:
            b, a = t["before"], t["after"]
            print(
                f"    step {t['step']:2d} (y={a['target_y']:6.3f}, area={a['area']:.2f}): "
                f"rms {b['vert_rms'] * 100:.2f}→{a['vert_rms'] * 100:.2f}cm "
                f"p95 {b['vert_p95'] * 100:.2f}→{a['vert_p95'] * 100:.2f}cm "
                f"ang {b['angle_deg_mean']:.1f}°→{a['angle_deg_mean']:.1f}°"
            )

    prod_report = None
    if args.run_production:
        tp = time.perf_counter()
        post = config["pipelines"]["mesh_postprocess"]
        up_axis = config["scene"]["up_axis"]
        voxel_size = float(config["pipelines"]["reconstruction"]["tsdf"]["voxel_size"])

        # Common prefix: cleaning -> smoothing (hole_filling skipped: needs Gaussian evidence).
        base_cs = smooth_mesh(clean_mesh(mesh.copy(), post["cleaning"]), post["smoothing"])

        # Branch A: current production control (simplification -> plane_flattening).
        prod_before = flatten_mesh_planes(
            simplify_mesh(base_cs.copy(), post["simplification"]),
            post["plane_flattening"],
            up_axis,
            voxel_size,
        )

        # Branch B: crisp stair flattening inserted BEFORE simplification -> plane_flattening.
        lbl_cs, conf_cs = _transfer_labels_to_mesh(base_cs, src_centroids, labels, confs)
        base_cs_stair, flights_cs, safety_cs, color_ids_cs = _flatten_stairs(
            base_cs, lbl_cs, conf_cs, args
        )
        prod_after_pre_pf = simplify_mesh(base_cs_stair.copy(), post["simplification"])
        prod_after = flatten_mesh_planes(
            prod_after_pre_pf.copy(),
            post["plane_flattening"],
            up_axis,
            voxel_size,
        )

        # Branch C: protect flattened tread + 1-ring riser faces during simplification.
        prot_faces = color_ids_cs >= 0
        if np.any(prot_faces):
            cs_faces = np.asarray(base_cs_stair.faces)
            prot_verts = np.zeros(len(base_cs_stair.vertices), dtype=bool)
            prot_verts[cs_faces[prot_faces].ravel()] = True
            prot_1ring = prot_faces | prot_verts[cs_faces].any(axis=1)
            prot_sub = base_cs_stair.submesh([np.flatnonzero(prot_1ring)], append=True)
            other_sub = base_cs_stair.submesh([np.flatnonzero(~prot_1ring)], append=True)
            other_simp = simplify_mesh(
                other_sub, {**post["simplification"], "preserve_border": True}
            )
            merged_c = trimesh.util.concatenate([other_simp, prot_sub])
            merged_c.merge_vertices(digits_vertex=8)
            prod_protected = flatten_mesh_planes(
                merged_c,
                post["plane_flattening"],
                up_axis,
                voxel_size,
            )
            protected_face_count = int(prot_1ring.sum())
        else:
            prod_protected = prod_after
            protected_face_count = 0

        save_mesh(prod_before, args.output_dir / "prod_before.usdc", config)
        save_mesh(prod_after, args.output_dir / "prod_after.usdc", config)
        save_mesh(prod_protected, args.output_dir / "prod_protected_after.usdc", config)
        _, topo_pb = _boundary_edges(np.asarray(prod_before.faces), return_topology=True)
        _, topo_pa = _boundary_edges(np.asarray(prod_after.faces), return_topology=True)
        _, topo_pp = _boundary_edges(np.asarray(prod_protected.faces), return_topology=True)

        sc_pb = _ray_scene(prod_before)
        sc_pa = _ray_scene(prod_after)
        sc_pp = _ray_scene(prod_protected)
        sc_pre_pf = _ray_scene(prod_after_pre_pf)

        prod_flights = []
        print(
            f"[production sim] prod_before faces={len(prod_before.faces):,} nm={topo_pb['non_manifold_edges']} bnd={topo_pb['boundary_edges']:,} | "
            f"prod_after faces={len(prod_after.faces):,} nm={topo_pa['non_manifold_edges']} | "
            f"prod_protected faces={len(prod_protected.faces):,} (+{len(prod_protected.faces) - len(prod_before.faces):,}, protected={protected_face_count:,}) "
            f"nm={topo_pp['non_manifold_edges']} bnd={topo_pp['boundary_edges']:,}"
        )
        for fl in flights_cs:
            lo, hi = np.asarray(fl["bbox_min"]), np.asarray(fl["bbox_max"])
            _export_flight_crop(
                prod_before,
                lo,
                hi,
                args.output_dir / f"prod_flight_{fl['flight']}_before.usdc",
                config,
            )
            _export_flight_crop(
                prod_after,
                lo,
                hi,
                args.output_dir / f"prod_flight_{fl['flight']}_after.usdc",
                config,
            )
            _export_flight_crop(
                prod_protected,
                lo,
                hi,
                args.output_dir / f"prod_protected_flight_{fl['flight']}_after.usdc",
                config,
            )
            tread_cmp = []
            for t in fl["treads"]:
                pts_xz = np.asarray(t["sample_xz"], dtype=np.float64)
                y_ref = t["after"]["target_y"]
                mb = _probe_tread_on_mesh(sc_pb, pts_xz, y_ref)
                ma_pre = _probe_tread_on_mesh(sc_pre_pf, pts_xz, y_ref)
                ma = _probe_tread_on_mesh(sc_pa, pts_xz, y_ref)
                mp = _probe_tread_on_mesh(sc_pp, pts_xz, y_ref)
                tread_cmp.append(
                    {
                        "step": t["step"],
                        "y_ref": y_ref,
                        "prod_before": mb,
                        "pre_pf": ma_pre,
                        "prod_after": ma,
                        "prod_protected": mp,
                    }
                )
            pf_moved = sum(
                1
                for tc in tread_cmp
                if tc["pre_pf"]["rms"] is not None
                and tc["prod_after"]["rms"] is not None
                and abs(tc["prod_after"]["rms"] - tc["pre_pf"]["rms"]) > 0.002
            )
            print(
                f"  Prod Flight {fl['flight']} ({len(tread_cmp)} steps, plane_flattening shifted={pf_moved}):"
            )
            for tc in tread_cmp:
                b, a, p = tc["prod_before"], tc["prod_after"], tc["prod_protected"]
                if b["rms"] is not None and a["rms"] is not None and p["rms"] is not None:
                    print(
                        f"    step {tc['step']:2d} (y={tc['y_ref']:6.3f}): "
                        f"rms {b['rms'] * 100:.2f}→{a['rms'] * 100:.2f}→{p['rms'] * 100:.2f}cm | "
                        f"p95 {b['p95'] * 100:.2f}→{p['p95'] * 100:.2f}cm | "
                        f"ang {b['angle_deg_mean']:.1f}°→{a['angle_deg_mean']:.1f}°→{p['angle_deg_mean']:.1f}°"
                    )
            prod_flights.append(
                {"flight": fl["flight"], "pf_changed_steps": pf_moved, "treads": tread_cmp}
            )

        prod_report = {
            "note": "hole_filling skipped (requires Gaussian evidence); compares prod_before, prod_after (unprotected), and prod_protected (tread + 1-ring protected during simplification)",
            "prod_before_faces": int(len(prod_before.faces)),
            "prod_after_faces": int(len(prod_after.faces)),
            "prod_protected_faces": int(len(prod_protected.faces)),
            "protected_1ring_faces": protected_face_count,
            "prod_before_topology": topo_pb,
            "prod_after_topology": topo_pa,
            "prod_protected_topology": topo_pp,
            "stair_safety": safety_cs,
            "flights": prod_flights,
            "elapsed_seconds": time.perf_counter() - tp,
        }

    report = {
        "mesh_path": str(args.mesh_path),
        "mesh_sha256": _sha256(args.mesh_path),
        "sidecar_npz": str(args.sidecar_npz),
        "sidecar_sha256": _sha256(args.sidecar_npz),
        "settings": {
            "max_disp": args.max_disp,
            "boundary_weight": args.boundary_weight,
            "min_normal_dot": args.min_normal_dot,
            "max_tread_area": args.max_tread_area,
            "max_seed_xy_dist": args.max_seed_xy_dist,
            "backoff_factors": list(BACKOFF_FACTORS),
        },
        "topology_before": topo_before,
        "topology_after": topo_after,
        "safety": safety,
        "flights": _strip_samples(flights),
        "production": prod_report,
        "elapsed_seconds": time.perf_counter() - t0,
        "peak_rss_mib": _peak_rss_mib(),
    }
    (args.output_dir / "report.json").write_text(json.dumps(report, indent=2))
    print(f"Done in {report['elapsed_seconds']:.2f}s (peak RSS {report['peak_rss_mib']:.1f} MiB)")


if __name__ == "__main__":
    main()
