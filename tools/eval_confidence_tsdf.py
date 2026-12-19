"""Evaluate targeted 4-state multiview confidence filtering on saved virtual depth maps.

Replays per-tile `params.npz` + `view_XXX.npz` artifacts produced with
`pipelines.reconstruction.virtual_depth.save_maps: true` without loading Gaussians
or CUDA, clips tiles to their cores, welds seams, and compares:
  - control: unmodified Open3D ScalableTSDFVolume replay
  - 2a_conflict: pre-fusion rejection of pixels contradicted by >= N solid
    ray-through views (d_j > z_j + free_margin)
  - 2a_conflict_alpha: same, also counting very low-alpha (empty) rays as free space
  - 2a_halo: pre-fusion rejection of steep depth-discontinuity halo pixels with
    weak alpha or ray-through conflict
  - 2b_ray_face: post-reconstruction removal of mesh faces contradicted by
    free-space rays with zero supporting surface views
  - 2b_ray_component: post-reconstruction removal of small connected components
    whose faces are predominantly contradicted by free-space rays

Unknown/occluded observations are always preserved to avoid the blanket-support
coverage loss observed in #33 and #81.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import resource
import time
from pathlib import Path

import numpy as np
import open3d as o3d
import trimesh
from scipy import ndimage

from gs_tiled_depth.config import load_config
from gs_tiled_depth.meshio import mesh_from_arrays, save_mesh
from gs_tiled_depth.tile_mesh import clip_tile, join_tiles_from_loader
from gs_tiled_depth.tiling import _tile_grid, _tile_grid_3d

STATE_UNKNOWN = 0
STATE_OBSERVED = 1
STATE_CONFLICT = 2
STATE_HALO = 3


def _peak_rss_mib() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_tile_artifacts(tile_dir: Path) -> tuple[dict, list[dict]]:
    with np.load(tile_dir / "params.npz") as data:
        params = {k: data[k] for k in data.files}
    if str(params["backend"]) != "open3d_scalable":
        raise ValueError(f"Expected open3d_scalable artifacts in {tile_dir}")
    n_views = int(params["views"])
    frames = []
    for i in range(n_views):
        with np.load(tile_dir / f"view_{i:03d}.npz") as f:
            frames.append(
                {
                    "depth": np.asarray(f["depth"], dtype=np.float32),
                    "alpha": np.asarray(f["alpha"], dtype=np.float32),
                    "valid": np.asarray(f["valid"], dtype=bool),
                    "pose": np.asarray(f["pose"], dtype=np.float64),
                }
            )
    return params, frames


def _compute_tile_clip_bounds(
    report: dict, config: dict, params: dict, tile_key: tuple[int, ...]
) -> tuple[np.ndarray, np.ndarray]:
    """Recompute exact normalized clip_lower / clip_upper matching stitched.py."""
    from gs_tiled_depth.gaussian_geometry import _normalize_scene_bounds

    tiling = config["pipelines"]["reconstruction"]["tiling"]
    up_axis = config["scene"]["up_axis"]
    voxel_size = float(config["pipelines"]["reconstruction"]["tsdf"]["voxel_size"])
    tile_size = float(tiling["tile_size"])
    anchor_center = tiling.get("grid_anchor_center")
    anchor_size = tiling.get("grid_anchor_size")
    bounds = report.get("retained_bounds") or report.get("input_bounds")
    if bounds is None:
        raise ValueError("report.json missing retained_bounds/input_bounds for tile clipping")
    scene_min = np.asarray(bounds["minimum"], dtype=np.float64)
    scene_max = np.asarray(bounds["maximum"], dtype=np.float64)
    norm_center, norm_scale, norm_min, norm_max = _normalize_scene_bounds(
        scene_min, scene_max, up_axis
    )
    coord_tx = np.asarray(params["coordinate_transform"], dtype=np.float64)
    norm_tile_size = tile_size * norm_scale
    norm_voxel_size = voxel_size * norm_scale
    if anchor_center is not None and anchor_size is not None:
        norm_anchor_center = (
            coord_tx @ np.asarray(anchor_center, dtype=np.float64) - norm_center
        ) * norm_scale
        norm_anchor_size = (
            np.abs(coord_tx) @ np.asarray(anchor_size, dtype=np.float64)
        ) * norm_scale
    else:
        norm_anchor_center = None
        norm_anchor_size = None

    use_3d = tiling.get("mode", "2d") == "3d"
    if use_3d:
        v_tile_size = float(tiling["vertical_tile_size"])
        v_origin = float(tiling.get("vertical_grid_origin", 0.0))
        norm_v_origin = (v_origin - norm_center[2]) * norm_scale
        if norm_anchor_center is None or norm_anchor_size is None:
            h_origin = np.floor(norm_min[:2] / norm_tile_size) * norm_tile_size
        else:
            h_origin = (
                np.round(
                    (norm_anchor_center[:2] - np.asarray((0.0, norm_anchor_size[1] / 2.0)))
                    / norm_voxel_size
                )
                * norm_voxel_size
            )
        grid = _tile_grid_3d(
            norm_min,
            norm_max,
            norm_tile_size,
            v_tile_size * norm_scale,
            h_origin,
            norm_v_origin,
        )
    else:
        grid = _tile_grid(
            norm_min,
            norm_max,
            norm_tile_size,
            norm_voxel_size,
            norm_anchor_center,
            norm_anchor_size,
        )

    if tile_key in grid:
        _, _, clip_lower, clip_upper = grid[tile_key]
        return np.asarray(clip_lower, dtype=np.float64), np.asarray(clip_upper, dtype=np.float64)
    raise KeyError(f"Tile {tile_key} not found in recomputed grid (have {len(grid)} tiles)")


def _project_and_classify_views(
    params: dict,
    frames: list[dict],
    *,
    trunc_voxels: float,
    free_margin_voxels: float,
    alpha_free_max: float | None,
    halo_voxels: float,
    min_conflict_views: int,
    conflict_ratio: float,
) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray], list[np.ndarray]]:
    """Compute per-pixel 4-state evidence across views within a single tile.

    Returns (states, support_counts, conflict_counts, is_halo) lists per view.
    """
    k = np.asarray(params["intrinsic_matrix"], dtype=np.float64)
    fx, fy, cx, cy = k[0, 0], k[1, 1], k[0, 2], k[1, 2]
    v = float(params["voxel_size"])
    trunc_dist = trunc_voxels * v
    free_margin = free_margin_voxels * v
    halo_jump = halo_voxels * v
    n = len(frames)

    h, w = frames[0]["depth"].shape
    # Precompute 3x3 min/max depths for conservative ray-through & halo tests.
    depth_min_nbr = []
    depth_max_nbr = []
    is_halo_list = []
    for fr in frames:
        d = fr["depth"]
        val = fr["valid"] & (d > 0)
        d_hi = np.where(val, d, -np.inf)
        d_lo = np.where(val, d, np.inf)
        max_n = ndimage.maximum_filter(d_hi, size=3)
        min_n = ndimage.minimum_filter(d_lo, size=3)
        # Neighbor valid count for discontinuity detection.
        jump = (max_n - min_n) > halo_jump
        both_valid = np.isfinite(max_n) & np.isfinite(min_n) & (max_n > 0)
        is_halo = val & both_valid & jump
        depth_max_nbr.append(max_n)
        depth_min_nbr.append(min_n)
        is_halo_list.append(is_halo)

    c2w_list = [np.linalg.inv(fr["pose"]) for fr in frames]
    states_list = []
    support_list = []
    conflict_list = []

    for i in range(n):
        d_i = frames[i]["depth"]
        val_i = frames[i]["valid"] & (d_i > 0)
        ys, xs = np.nonzero(val_i)
        support = np.zeros((h, w), dtype=np.uint16)
        conflict = np.zeros((h, w), dtype=np.uint16)
        if len(ys):
            z = d_i[ys, xs].astype(np.float64)
            cam_i = np.column_stack(((xs - cx) * z / fx, (ys - cy) * z / fy, z, np.ones(len(z))))
            world = cam_i @ c2w_list[i].T
            sup_v = np.zeros(len(z), dtype=np.uint16)
            con_v = np.zeros(len(z), dtype=np.uint16)
            for j in range(n):
                if j == i:
                    continue
                cam_j = world @ frames[j]["pose"].T
                zj = cam_j[:, 2]
                in_front = zj > 1e-4
                if not np.any(in_front):
                    continue
                idx = np.flatnonzero(in_front)
                zj_v = zj[idx]
                u = np.rint(cam_j[idx, 0] * fx / zj_v + cx).astype(np.int64)
                r = np.rint(cam_j[idx, 1] * fy / zj_v + cy).astype(np.int64)
                inside = (u >= 0) & (u < w) & (r >= 0) & (r < h)
                if not np.any(inside):
                    continue
                idx = idx[inside]
                zj_v = zj_v[inside]
                u = u[inside]
                r = r[inside]

                dj = frames[j]["depth"][r, u]
                dj_min = depth_min_nbr[j][r, u]
                has_dj = dj > 0

                # Observed surface agreement (within truncation).
                agreed = has_dj & (np.abs(zj_v - dj) <= trunc_dist)
                sup_v[idx[agreed]] += 1

                # Conservative ray-through contradiction: even the nearest valid
                # neighbor depth in view j is strictly behind the point by > free_margin.
                behind_min = np.isfinite(dj_min) & (dj_min > zj_v + free_margin)
                ray_through = has_dj & behind_min
                if alpha_free_max is not None:
                    empty_ray = (~has_dj) & (frames[j]["alpha"][r, u] <= alpha_free_max)
                    # Only count empty_ray if all 3x3 neighbors are also empty (avoid thin-edge carving).
                    no_nbr = ~np.isfinite(depth_min_nbr[j][r, u])
                    ray_through = ray_through | (empty_ray & no_nbr)
                con_v[idx[ray_through]] += 1

            support[ys, xs] = sup_v
            conflict[ys, xs] = con_v

        state = np.full((h, w), STATE_UNKNOWN, dtype=np.uint8)
        state[val_i & (support >= 1)] = STATE_OBSERVED
        is_conflict = (
            val_i
            & (conflict >= min_conflict_views)
            & (conflict.astype(np.float32) > support.astype(np.float32) * conflict_ratio)
        )
        state[is_conflict] = STATE_CONFLICT
        is_halo_bad = is_halo_list[i] & ((frames[i]["alpha"] < 0.8) | (conflict >= 1))
        # Do not override already strong multi-view supported surfaces with halo
        # unless conflict exists.
        halo_only = is_halo_bad & (state != STATE_CONFLICT) & ((support == 0) | (conflict >= 1))
        state[halo_only] = STATE_HALO

        states_list.append(state)
        support_list.append(support)
        conflict_list.append(conflict)

    return states_list, support_list, conflict_list, is_halo_list


def _fuse_tile(
    params: dict,
    frames: list[dict],
    keep_masks: list[np.ndarray] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    k = np.asarray(params["intrinsic_matrix"], dtype=np.float64)
    v = float(params["voxel_size"])
    trunc_voxels = float(params["truncation_voxels"])
    far = float(params["far"])
    api = o3d.pipelines.integration
    volume = api.ScalableTSDFVolume(
        voxel_length=v, sdf_trunc=v * trunc_voxels, color_type=api.TSDFVolumeColorType.NoColor
    )
    h, w = frames[0]["depth"].shape
    intrinsic = o3d.camera.PinholeCameraIntrinsic(w, h, k[0, 0], k[1, 1], k[0, 2], k[1, 2])
    blank = o3d.geometry.Image(np.zeros((h, w, 3), dtype=np.uint8))
    for i, fr in enumerate(frames):
        d = fr["depth"]
        if keep_masks is not None:
            d = np.where(keep_masks[i], d, 0.0).astype(np.float32, copy=False)
        rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
            blank,
            o3d.geometry.Image(np.ascontiguousarray(d)),
            depth_scale=1.0,
            depth_trunc=far,
            convert_rgb_to_intensity=False,
        )
        volume.integrate(rgbd, intrinsic, fr["pose"])
    mesh = volume.extract_triangle_mesh()
    if not mesh.has_triangles():
        return np.empty((0, 3), dtype=np.float64), np.empty((0, 3), dtype=np.int64)
    return np.asarray(mesh.vertices, dtype=np.float64), np.asarray(mesh.triangles, dtype=np.int64)


def _to_input_coords(vertices: np.ndarray, params: dict) -> np.ndarray:
    if not len(vertices):
        return vertices
    scale = float(params["normalization_scale"])
    center = np.asarray(params["normalization_center"], dtype=np.float64)
    coord_tx = np.asarray(params["coordinate_transform"], dtype=np.float64)
    return (vertices / scale + center) @ coord_tx


def _to_norm_coords(vertices: np.ndarray, params: dict) -> np.ndarray:
    if not len(vertices):
        return vertices
    scale = float(params["normalization_scale"])
    center = np.asarray(params["normalization_center"], dtype=np.float64)
    coord_tx = np.asarray(params["coordinate_transform"], dtype=np.float64)
    return (vertices @ coord_tx.T - center) * scale


def _ray_filter_mesh_faces(
    vertices_in: np.ndarray,
    faces: np.ndarray,
    tile_artifacts: list[tuple[dict, list[dict]]],
    *,
    trunc_voxels: float,
    free_margin_voxels: float,
    alpha_free_max: float | None,
    min_conflict_views: int,
    component_max_area: float | None = None,
    component_conflict_frac: float = 0.5,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Post-reconstruction ray-corroborated floater filtering (Axis 2B)."""
    if not len(faces):
        return vertices_in, faces, {"removed_faces": 0, "input_faces": 0, "kept_faces": 0}
    centroids_in = vertices_in[faces].mean(axis=1)
    # Use first tile's normalization (identical across all tiles in a run).
    p0 = tile_artifacts[0][0]
    centroids_norm = _to_norm_coords(centroids_in, p0)
    v = float(p0["voxel_size"])
    trunc_dist = trunc_voxels * v
    free_margin = free_margin_voxels * v

    n_faces = len(faces)
    sup = np.zeros(n_faces, dtype=np.uint16)
    con = np.zeros(n_faces, dtype=np.uint16)

    for params, frames in tile_artifacts:
        k = np.asarray(params["intrinsic_matrix"], dtype=np.float64)
        fx, fy, cx, cy = k[0, 0], k[1, 1], k[0, 2], k[1, 2]
        h, w = frames[0]["depth"].shape
        for fr in frames:
            d = fr["depth"]
            val = fr["valid"] & (d > 0)
            d_lo = ndimage.minimum_filter(np.where(val, d, np.inf), size=3)
            cam = centroids_norm @ fr["pose"][:3, :3].T + fr["pose"][:3, 3]
            zj = cam[:, 2]
            in_front = zj > 1e-4
            if not np.any(in_front):
                continue
            idx = np.flatnonzero(in_front)
            zj_v = zj[idx]
            u = np.rint(cam[idx, 0] * fx / zj_v + cx).astype(np.int64)
            r = np.rint(cam[idx, 1] * fy / zj_v + cy).astype(np.int64)
            inside = (u >= 0) & (u < w) & (r >= 0) & (r < h)
            if not np.any(inside):
                continue
            idx = idx[inside]
            zj_v = zj_v[inside]
            u = u[inside]
            r = r[inside]
            dj = d[r, u]
            dj_min = d_lo[r, u]
            has_dj = dj > 0
            agreed = has_dj & (np.abs(zj_v - dj) <= trunc_dist)
            sup[idx[agreed]] += 1
            ray_through = has_dj & np.isfinite(dj_min) & (dj_min > zj_v + free_margin)
            if alpha_free_max is not None:
                empty_ray = (
                    (~has_dj) & (fr["alpha"][r, u] <= alpha_free_max) & (~np.isfinite(dj_min))
                )
                ray_through = ray_through | empty_ray
            con[idx[ray_through]] += 1

    # A face is contradicted only when NO view supports it and >= min_conflict views shoot through it.
    bad_face = (sup == 0) & (con >= min_conflict_views)

    if component_max_area is not None:
        mesh = trimesh.Trimesh(vertices=vertices_in, faces=faces, process=False)
        comps = trimesh.graph.connected_components(
            mesh.face_adjacency, nodes=np.arange(n_faces), min_len=1
        )
        face_areas = mesh.area_faces
        remove_mask = np.zeros(n_faces, dtype=bool)
        removed_comps = 0
        for comp in comps:
            comp_area = float(face_areas[comp].sum())
            if (
                comp_area <= component_max_area
                and float(bad_face[comp].mean()) >= component_conflict_frac
            ):
                remove_mask[comp] = True
                removed_comps += 1
        keep_mask = ~remove_mask
    else:
        keep_mask = ~bad_face
        removed_comps = None

    new_faces = faces[keep_mask]
    cleaned = trimesh.Trimesh(vertices=vertices_in, faces=new_faces, process=False)
    cleaned.remove_unreferenced_vertices()
    stats = {
        "input_faces": int(n_faces),
        "kept_faces": int(len(cleaned.faces)),
        "removed_faces": int(n_faces - len(cleaned.faces)),
        "contradicted_faces": int(bad_face.sum()),
        "supported_faces": int((sup >= 1).sum()),
        "unknown_faces": int(((sup == 0) & (con < min_conflict_views)).sum()),
        "removed_components": removed_comps,
    }
    return (
        np.asarray(cleaned.vertices, dtype=np.float64),
        np.asarray(cleaned.faces, dtype=np.int64),
        stats,
    )


def _weld_and_convert(
    tile_meshes_norm: list[tuple[tuple[int, ...], np.ndarray, np.ndarray]],
    clip_bounds: dict[tuple[int, ...], tuple[np.ndarray, np.ndarray]],
    params0: dict,
    config: dict,
    work_dir: Path,
) -> tuple[np.ndarray, np.ndarray]:
    work_dir.mkdir(parents=True, exist_ok=True)
    tiling = config["pipelines"]["reconstruction"]["tiling"]
    v = float(params0["voxel_size"])
    tile_paths = {}
    for key, verts, faces in tile_meshes_norm:
        if len(faces):
            cl, cu = clip_bounds[key]
            verts, faces = clip_tile(verts, faces, cl, cu)
        p = work_dir / f"tile_{'_'.join(map(str, key))}.npz"
        np.savez(p, vertices=verts, faces=faces)
        tile_paths[key] = p

    def loader(key):
        with np.load(tile_paths[key]) as d:
            cl, cu = clip_bounds[key]
            return d["vertices"], d["faces"], cl, cu

    if len(tile_meshes_norm) == 1:
        verts_norm, faces, _, _ = loader(tile_meshes_norm[0][0])
    else:
        verts_norm, faces, _ = join_tiles_from_loader(
            list(tile_paths.keys()),
            loader,
            v,
            match_tolerance_voxels=float(tiling["weld_match_tolerance_voxels"]),
            plane_tolerance_voxels=float(tiling["seam_plane_tolerance_voxels"]),
        )
    return _to_input_coords(verts_norm, params0), faces


def _export_variant(
    out_dir: Path,
    name: str,
    vertices_in: np.ndarray,
    faces: np.ndarray,
    config: dict,
    meta: dict,
) -> None:
    vdir = out_dir / name
    vdir.mkdir(parents=True, exist_ok=True)
    mesh = mesh_from_arrays(vertices_in, faces)
    stitched_path = vdir / "stitched.ply"
    usd_path = vdir / "mesh.usdc"
    mesh.export(stitched_path)
    save_mesh(mesh, usd_path, config)
    report = {
        "variant": name,
        "faces": int(len(faces)),
        "vertices": int(len(vertices_in)),
        "peak_rss_mib": _peak_rss_mib(),
        "stitched_sha256": _sha256(stitched_path),
        "usd_sha256": _sha256(usd_path),
        **meta,
    }
    (vdir / "report.json").write_text(json.dumps(report, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "replay_case_dir", type=Path, help="Case dir with report.json and mesh_artifacts/"
    )
    parser.add_argument("config_path", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--trunc-voxels", type=float, default=4.0)
    parser.add_argument("--free-margin-voxels", type=float, default=4.5)
    parser.add_argument("--alpha-free-max", type=float, default=0.15)
    parser.add_argument("--halo-voxels", type=float, default=6.0)
    parser.add_argument("--min-conflict-views", type=int, default=2)
    parser.add_argument("--conflict-ratio", type=float, default=2.0)
    parser.add_argument("--component-max-area", type=float, default=0.5)
    args = parser.parse_args()

    t0 = time.perf_counter()
    config = load_config(args.config_path)
    rep = json.loads((args.replay_case_dir / "report.json").read_text())
    artifact_root = args.replay_case_dir / "mesh_artifacts"
    tile_keys = [tuple(t["tile"]) for t in rep["tiles"]]

    # Load tile artifacts and compute clip bounds.
    tile_artifacts: list[tuple[tuple[int, ...], dict, list[dict]]] = []
    clip_bounds: dict[tuple[int, ...], tuple[np.ndarray, np.ndarray]] = {}
    for key in tile_keys:
        tdir = artifact_root / f"tile_{'_'.join(map(str, key))}"
        params, frames = _load_tile_artifacts(tdir)
        tile_artifacts.append((key, params, frames))
        clip_bounds[key] = _compute_tile_clip_bounds(rep, config, params, key)

    params0 = tile_artifacts[0][1]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary: dict[str, dict] = {"input_tiles": [list(k) for k in tile_keys], "variants": {}}

    # 1. Control replay (exact open3d_scalable baseline)
    tc = time.perf_counter()
    control_tiles = []
    for key, params, frames in tile_artifacts:
        vn, fn = _fuse_tile(params, frames, keep_masks=None)
        control_tiles.append((key, vn, fn))
    ctrl_v, ctrl_f = _weld_and_convert(
        control_tiles, clip_bounds, params0, config, args.output_dir / "_work_control"
    )
    ctrl_sec = time.perf_counter() - tc
    _export_variant(
        args.output_dir,
        "control",
        ctrl_v,
        ctrl_f,
        config,
        {"elapsed_seconds": ctrl_sec, "mode": "control"},
    )
    summary["variants"]["control"] = {"faces": len(ctrl_f), "elapsed_seconds": ctrl_sec}
    print(f"[control] faces={len(ctrl_f):,} time={ctrl_sec:.2f}s", flush=True)

    # 2. Classify pixels once for strict (solid ray-through) and once for solid+alpha-empty.
    for vname, alpha_max, reject_states in (
        ("2a_conflict", None, (STATE_CONFLICT,)),
        ("2a_conflict_alpha", args.alpha_free_max, (STATE_CONFLICT,)),
        ("2a_halo", None, (STATE_HALO,)),
        ("2a_conflict_and_halo", None, (STATE_CONFLICT, STATE_HALO)),
    ):
        tv = time.perf_counter()
        tiles_out = []
        state_totals = {STATE_UNKNOWN: 0, STATE_OBSERVED: 0, STATE_CONFLICT: 0, STATE_HALO: 0}
        kept_pixels = 0
        valid_pixels = 0
        for key, params, frames in tile_artifacts:
            states, _, _, _ = _project_and_classify_views(
                params,
                frames,
                trunc_voxels=args.trunc_voxels,
                free_margin_voxels=args.free_margin_voxels,
                alpha_free_max=alpha_max,
                halo_voxels=args.halo_voxels,
                min_conflict_views=args.min_conflict_views,
                conflict_ratio=args.conflict_ratio,
            )
            keep_masks = []
            for fr, st in zip(frames, states, strict=True):
                val = fr["valid"] & (fr["depth"] > 0)
                valid_pixels += int(val.sum())
                for s_id in state_totals:
                    state_totals[s_id] += int((val & (st == s_id)).sum())
                km = val & ~np.isin(st, reject_states)
                kept_pixels += int(km.sum())
                keep_masks.append(km)
            vn, fn = _fuse_tile(params, frames, keep_masks=keep_masks)
            tiles_out.append((key, vn, fn))
        v_in, f_out = _weld_and_convert(
            tiles_out, clip_bounds, params0, config, args.output_dir / f"_work_{vname}"
        )
        elapsed = time.perf_counter() - tv
        meta = {
            "elapsed_seconds": elapsed,
            "mode": "2a_pre_fusion",
            "valid_pixels": valid_pixels,
            "kept_pixels": kept_pixels,
            "rejected_frac": 1.0 - (kept_pixels / max(valid_pixels, 1)),
            "state_counts": {
                "unknown": state_totals[STATE_UNKNOWN],
                "observed": state_totals[STATE_OBSERVED],
                "conflict": state_totals[STATE_CONFLICT],
                "halo": state_totals[STATE_HALO],
            },
            "alpha_free_max": alpha_max,
            "free_margin_voxels": args.free_margin_voxels,
            "halo_voxels": args.halo_voxels,
            "min_conflict_views": args.min_conflict_views,
            "conflict_ratio": args.conflict_ratio,
        }
        _export_variant(args.output_dir, vname, v_in, f_out, config, meta)
        summary["variants"][vname] = {
            "faces": len(f_out),
            "rejected_frac": meta["rejected_frac"],
            "elapsed_seconds": elapsed,
        }
        print(
            f"[{vname}] faces={len(f_out):,} rejected={meta['rejected_frac'] * 100:.2f}% "
            f"states={meta['state_counts']} time={elapsed:.2f}s",
            flush=True,
        )

    # 3. Post-reconstruction targeted mesh filtering (Axis 2B)
    raw_artifacts = [(p, fr) for _, p, fr in tile_artifacts]
    for vname, alpha_max, comp_area in (
        ("2b_ray_face", None, None),
        ("2b_ray_face_alpha", args.alpha_free_max, None),
        ("2b_ray_component", args.alpha_free_max, args.component_max_area),
    ):
        tv = time.perf_counter()
        vf, ff, fstats = _ray_filter_mesh_faces(
            ctrl_v,
            ctrl_f,
            raw_artifacts,
            trunc_voxels=args.trunc_voxels,
            free_margin_voxels=args.free_margin_voxels,
            alpha_free_max=alpha_max,
            min_conflict_views=args.min_conflict_views,
            component_max_area=comp_area,
        )
        elapsed = time.perf_counter() - tv
        meta = {
            "elapsed_seconds": elapsed,
            "mode": "2b_post_filter",
            "alpha_free_max": alpha_max,
            "component_max_area": comp_area,
            **fstats,
        }
        _export_variant(args.output_dir, vname, vf, ff, config, meta)
        summary["variants"][vname] = {
            "faces": len(ff),
            "removed_faces": fstats["removed_faces"],
            "elapsed_seconds": elapsed,
        }
        print(
            f"[{vname}] faces={len(ff):,} removed={fstats['removed_faces']:,} "
            f"supported={fstats['supported_faces']:,} contradicted={fstats['contradicted_faces']:,} "
            f"time={elapsed:.2f}s",
            flush=True,
        )

    summary["total_seconds"] = time.perf_counter() - t0
    summary["peak_rss_mib"] = _peak_rss_mib()
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"Done in {summary['total_seconds']:.2f}s (peak RSS {summary['peak_rss_mib']:.1f} MiB)")


if __name__ == "__main__":
    main()
