"""Planar surface detection and correction."""

from __future__ import annotations

import numpy as np
import trimesh
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

from .console import Progress
from .console import log as log_message
from .mesh_geometry import _face_centers_and_geometry, _face_geometry_arrays
from .mesh_topology import _face_adjacency_pairs, _FaceProtection
from .surface_geometry import correct_surface, join_fragments


def _plane_hypotheses(
    centers: np.ndarray,
    normals: np.ndarray,
    areas: np.ndarray,
    up: np.ndarray,
    enabled: list[str],
    voxel_size: float,
) -> list[tuple[str, np.ndarray, float]]:
    heights = centers @ up
    hypotheses: list[tuple[str, np.ndarray, float]] = []
    if "ceiling" in enabled:
        horizontal = np.abs(normals @ up) >= np.cos(np.deg2rad(30))
        lower, upper = np.quantile(heights, [0.005, 0.995])
        bins = np.arange(lower, max(upper, lower + 3 * voxel_size) + voxel_size, voxel_size)
        if len(bins) >= 4:
            # Search both overlapping height bands so lower ceilings remain detectable.
            candidate_heights: list[float] = []
            for side in (
                heights <= np.quantile(heights, 0.85),
                heights >= np.quantile(heights, 0.15),
            ):
                side_mask = horizontal & side & (areas > 0)
                if not np.any(side_mask):
                    continue
                side_histogram, _ = np.histogram(
                    heights[side_mask], bins=bins, weights=areas[side_mask]
                )
                scores = np.convolve(side_histogram.astype(np.float64), np.ones(3), mode="same")
                if len(scores) != len(side_histogram):
                    continue
                padded = np.pad(scores, (1, 1))
                peaks = np.flatnonzero(
                    (padded[1:-1] >= padded[:-2])
                    & (padded[1:-1] >= padded[2:])
                    & (scores >= scores.max(initial=0.0) * 0.02)
                )
                if not len(peaks):
                    continue
                selected: list[tuple[float, float]] = []
                for index in peaks[np.argsort(scores[peaks])[::-1]]:
                    if len(selected) >= 6:
                        break
                    first_bin = max(0, int(index) - 1)
                    last_boundary = min(len(side_histogram), int(index) + 2)
                    upper_bound = (
                        heights <= bins[last_boundary]
                        if last_boundary == len(side_histogram)
                        else heights < bins[last_boundary]
                    )
                    supported = side_mask & (heights >= bins[first_bin]) & upper_bound
                    if not np.any(supported):
                        continue
                    height = float(np.average(heights[supported], weights=areas[supported]))
                    if any(abs(height - previous) <= 3 * voxel_size for previous, _ in selected):
                        continue
                    selected.append((height, float(scores[index])))
                for height, _ in selected:
                    if not any(
                        abs(previous - height) <= 3 * voxel_size for previous in candidate_heights
                    ):
                        candidate_heights.append(height)
            for height in candidate_heights:
                hypotheses.append(("ceiling", up.copy(), -height))
    if "walls" in enabled:
        vertical_indices = np.flatnonzero(
            (np.abs(normals @ up) < np.sin(np.deg2rad(25))) & (areas > 0)
        )
        if len(vertical_indices):
            # Two points and the up direction define a vertical plane.
            # Constrain hypotheses before scoring so horizontal surfaces
            # cannot consume the wall search budget.
            rng = np.random.default_rng(73)
            weights = areas[vertical_indices]
            sample = rng.choice(vertical_indices, size=8192, p=weights / weights.sum())
            points, directions = centers[sample], normals[sample]
            for _ in range(12):
                if len(points) < 32:
                    break
                first, second = points[rng.integers(len(points), size=(2, 512))]
                candidates = np.cross(second - first, up)
                length = np.linalg.norm(candidates, axis=1)
                best = 0
                inliers = None
                for i in np.flatnonzero(length > 2 * voxel_size):
                    normal = candidates[i] / length[i]
                    offset = -float(first[i] @ normal)
                    close = np.abs(points @ normal + offset) <= 0.9 * voxel_size
                    count = np.count_nonzero(close)
                    if count <= best:
                        continue
                    close &= np.abs(directions @ normal) >= np.cos(np.deg2rad(30))
                    count = np.count_nonzero(close)
                    if count > best:
                        best = count
                        model = ("walls", normal, offset)
                        inliers = close
                if inliers is None or best < 12:
                    break
                hypotheses.append(model)
                points, directions = points[~inliers], directions[~inliers]
    return hypotheses


def _plane_components(
    vertices: np.ndarray,
    triangles: np.ndarray,
    centers: np.ndarray,
    normals: np.ndarray,
    areas: np.ndarray,
    normal: np.ndarray,
    offset: float,
    voxel_size: float,
) -> list[np.ndarray]:
    alignment = np.abs(normals @ normal)
    eligible = (
        (alignment >= np.cos(np.deg2rad(48)))
        & (np.abs(centers @ normal + offset) <= 2.4 * voxel_size)
        & (areas > 0)
    )
    faces = np.flatnonzero(eligible)
    if not len(faces):
        return []
    linked_faces = _face_adjacency_pairs(triangles[faces], len(vertices))
    graph = csr_matrix(
        (
            np.ones(len(linked_faces), dtype=np.uint8),
            (linked_faces[:, 0], linked_faces[:, 1]),
        ),
        shape=(len(faces), len(faces)),
    )
    _, labels = connected_components(graph, directed=False)
    labels = join_fragments(triangles[faces], vertices, labels, voxel_size, normal=normal)
    component_areas = np.bincount(labels, weights=areas[faces])
    counts = np.bincount(labels)
    order = np.argsort(labels, kind="stable")
    bounds = np.r_[0, np.cumsum(counts)]
    regions = []
    for component in np.argsort(component_areas)[::-1]:
        if counts[component] >= 50 and component_areas[component] >= 64 * voxel_size**2:
            regions.append(faces[order[bounds[component] : bounds[component + 1]]])
    return regions


def _refit_plane(
    centers: np.ndarray,
    areas: np.ndarray,
    normal: np.ndarray,
    kind: str,
    up: np.ndarray,
    voxel_size: float,
) -> tuple[np.ndarray, float]:
    fitted_normal = normal.copy()
    offset = -float(np.average(centers @ fitted_normal, weights=areas))
    for _ in range(5):
        residual = np.abs(centers @ fitted_normal + offset)
        weights = areas * np.minimum(1.0, voxel_size / np.maximum(residual, 1e-30))
        center = np.average(centers, axis=0, weights=weights)
        local = centers - center
        _, vectors = np.linalg.eigh((local * weights[:, None]).T @ local)
        candidate = vectors[:, 0]
        if candidate @ normal < 0:
            candidate = -candidate
        is_horizontal = abs(candidate @ up) >= np.cos(np.deg2rad(10))
        is_vertical = abs(candidate @ up) <= np.sin(np.deg2rad(15))
        if (kind == "ceiling" and is_horizontal) or (kind == "walls" and is_vertical):
            fitted_normal = candidate
        offset = -float(center @ fitted_normal)
    return fitted_normal, offset


def _plane_quality_metrics(
    vertices: np.ndarray,
    faces: np.ndarray,
    patch: np.ndarray,
    normal: np.ndarray,
    offset: float,
    sample_faces: np.ndarray,
) -> dict[str, float]:
    triangles = vertices[faces[patch[sample_faces]]]
    _, face_normals = _face_geometry_arrays(
        triangles.reshape(-1, 3),
        np.arange(len(triangles) * 3, dtype=np.int64).reshape(-1, 3),
    )
    centers = triangles.mean(axis=1)
    distances = np.abs(centers @ normal + offset)
    angles = np.degrees(np.arccos(np.clip(np.abs(face_normals @ normal), 0.0, 1.0)))
    return {
        "distance_p50": float(np.percentile(distances, 50)),
        "distance_p95": float(np.percentile(distances, 95)),
        "normal_angle_p95_degrees": float(np.percentile(angles, 95)),
    }


def _detect_plane_regions(
    vertices: np.ndarray,
    faces: np.ndarray,
    up: np.ndarray,
    enabled: list[str],
    voxel_size: float,
    orientation_sign: float,
    *,
    semantic_data: dict | None = None,
    semantic_settings: dict | None = None,
    vetoed_ceilings: list[int] | None = None,
) -> list[tuple[str, np.ndarray, np.ndarray, float, np.ndarray]]:
    centers, areas, normals = _face_centers_and_geometry(vertices, faces)
    regions = []
    accepted_faces = np.zeros(len(faces), dtype=bool)
    use_ceiling_veto = (
        semantic_data is not None
        and semantic_settings is not None
        and semantic_settings.get("ceiling_veto", True)
    )
    if use_ceiling_veto:
        from .semantic_inference import semantic_breakdown
    for kind, candidate_normal, candidate_offset in _plane_hypotheses(
        centers, normals, areas, up, enabled, voxel_size
    ):
        patches = _plane_components(
            vertices,
            faces,
            centers,
            normals,
            areas,
            candidate_normal,
            candidate_offset,
            voxel_size,
        )
        for patch in patches:
            # Refine within this group only. Re-scanning the full scene per
            # island scales poorly and can pull in already assigned triangles.
            patch = patch[~accepted_faces[patch]]
            if len(patch) < 50 or areas[patch].sum() < 64 * voxel_size**2:
                continue
            normal, offset = _refit_plane(
                centers[patch], areas[patch], candidate_normal, kind, up, voxel_size
            )
            patch = patch[np.abs(centers[patch] @ normal + offset) <= 2 * voxel_size]
            if len(patch) < 50 or areas[patch].sum() < 64 * voxel_size**2:
                continue
            if kind == "ceiling":
                if use_ceiling_veto and semantic_data is not None and semantic_settings is not None:
                    sem = semantic_breakdown(
                        np.unique(patch),
                        areas,
                        semantic_data["labels"],
                        semantic_data["confidences"],
                        semantic_data["views"],
                        float(semantic_settings["min_confidence"]),
                        int(semantic_settings["min_views"]),
                    )
                    if sem["known_frac"] >= 0.15 and sem["floor_frac_of_known"] >= 0.5:
                        if vetoed_ceilings is not None:
                            vetoed_ceilings[0] += 1
                        continue
                vertical_normal = orientation_sign * (normals[patch] @ up)
                horizontal_faces = np.abs(vertical_normal) >= np.cos(np.deg2rad(30))
                upward_area = areas[patch][horizontal_faces & (vertical_normal > 0)].sum()
                downward_area = areas[patch][horizontal_faces & (vertical_normal < 0)].sum()
                directional_area = upward_area + downward_area
                if directional_area <= 0 or downward_area < 0.8 * directional_area:
                    continue
            normal, offset = _refit_plane(
                centers[patch], areas[patch], normal, kind, up, voxel_size
            )
            accepted_faces[patch] = True
            regions.append((kind, patch, normal, offset, areas[patch]))
    return regions


def replace_floor(mesh, up_axis, voxel_size, metrics=None, *, evidence=None):
    summary = {}
    result = flatten_mesh_planes(
        mesh,
        dict(floor=True, walls=False, ceiling=False),
        up_axis,
        voxel_size,
        metrics=summary,
        evidence=evidence,
        log=lambda _: None,
    )
    if metrics is not None:
        metrics.update(summary["floor_replacement"])
        metrics.update(summary.get("gap_filling", {}))
        metrics["merged_faces"] = summary["merged_faces"]
    return result


def _correct_floor(
    mesh,
    up_axis,
    voxel_size,
    metrics,
    regions,
    source_origin,
    terrain,
    *,
    log,
    semantic_data=None,
    semantic_settings=None,
    detected_floors=None,
):
    """Replace supported floor planes in a centered, right-handed Y-up frame."""
    from .floor_detection import detect_floors
    from .floor_geometry import replace_patches

    if up_axis not in ("Y", "Z"):
        raise ValueError("scene.up_axis must be Y or Z")
    if not np.isfinite(voxel_size) or voxel_size <= 0:
        raise ValueError("voxel_size must be finite and > 0")
    if metrics is None:
        metrics = {}
    metrics.update(
        detected=False,
        planes=[],
        replaced_area=0.0,
        filled_area=0.0,
        replaced_patches=0,
        vetoed_candidates=0,
        vetoed_faces=0,
    )
    if not len(mesh.faces):
        return mesh
    order = [1, 2, 0] if up_axis == "Z" else [0, 1, 2]
    origin = np.asarray(mesh.bounds).mean(axis=0)
    vertices = (np.asarray(mesh.vertices) - origin)[:, order]
    faces = np.asarray(mesh.faces)
    restore = np.argsort(order)
    points = vertices
    use_floor_veto = (
        semantic_data is not None
        and semantic_settings is not None
        and semantic_settings.get("floor_veto", True)
    )
    non_floor_face_mask = None
    areas = None
    min_conf = 0.5
    min_views = 2
    if use_floor_veto:
        from .semantic_inference import OBSTACLE_ID, STAIRS_ID, WALL_ID, semantic_breakdown

        min_conf = float(semantic_settings["min_confidence"])
        min_views = int(semantic_settings["min_views"])
        areas, _ = _face_geometry_arrays(vertices, faces)
        non_floor_face_mask = (
            np.isin(semantic_data["labels"], (OBSTACLE_ID, WALL_ID, STAIRS_ID))
            & (semantic_data["confidences"] >= min_conf)
            & (semantic_data["views"] >= min_views)
        )
    log(f"[plane_flattening] detecting floors across {len(faces):,} faces")
    progress = Progress("[plane_flattening] processing floor candidates", emit=log)
    for index, (mask, normal, offset, groups) in enumerate(
        detect_floors(vertices, faces, voxel_size, include_groups=True), start=1
    ):
        progress.heartbeat(f"candidate {index:,}")
        use_mask = mask
        if use_floor_veto and areas is not None and non_floor_face_mask is not None:
            surviving_groups: list[np.ndarray] = []
            for group_ids in groups:
                sem = semantic_breakdown(
                    np.unique(group_ids),
                    areas,
                    semantic_data["labels"],
                    semantic_data["confidences"],
                    semantic_data["views"],
                    min_conf,
                    min_views,
                    veto_stairs=True,
                )
                if (
                    sem["known_frac"] >= 0.15
                    and sem["non_floor_frac_of_known"] >= 0.5
                    and sem["floor_frac_of_known"] < 0.2
                ):
                    metrics["vetoed_candidates"] += 1
                    continue
                surviving_groups.append(group_ids)
            if not surviving_groups:
                continue
            if len(surviving_groups) == len(groups):
                surviving_mask = mask
            else:
                surviving_mask = np.zeros(len(faces), dtype=bool)
                for group_ids in surviving_groups:
                    surviving_mask[group_ids] = True
            veto_faces = surviving_mask & non_floor_face_mask
            metrics["vetoed_faces"] += int(veto_faces.sum())
            use_mask = surviving_mask & ~veto_faces
            if not np.any(use_mask):
                metrics["vetoed_candidates"] += 1
                continue
        fitted = []
        points, _, summary = replace_patches(
            points,
            faces,
            use_mask,
            normal,
            offset,
            voxel_size,
            origin=(origin + source_origin)[order],
            terrain_regions=fitted,
        )
        metrics["detected"] = True
        if normal is None:
            metrics["terrain"] = dict(
                candidate_faces=int(use_mask.sum()), local_planes=len(fitted), **summary
            )
            for rows, n, d in fitted:
                terrain.append((rows, n[restore], d - origin @ n[restore]))
            if detected_floors is not None:
                detected_floors.append((use_mask.copy(), None, None))
        else:
            axis_normal = normal[restore]
            world_offset = float(offset - origin @ axis_normal)
            metrics["planes"].append(
                dict(
                    normal=axis_normal.tolist(),
                    offset=world_offset,
                    candidate_faces=int(use_mask.sum()),
                    **summary,
                )
            )
            if detected_floors is not None:
                detected_floors.append((use_mask.copy(), axis_normal.copy(), world_offset))
        for key, value in summary.items():
            metrics[key] = metrics.get(key, 0) + value
        if normal is not None and summary["replaced_patches"]:
            regions.append(
                (np.flatnonzero(use_mask), axis_normal, float(offset - origin @ axis_normal))
            )
    if metrics["replaced_patches"]:
        mesh = trimesh.Trimesh(vertices=points[:, restore] + origin, faces=faces, process=False)
    return mesh


def _reproject_semantic_safe(
    semantic_data: dict | None,
    src_mesh: trimesh.Trimesh | None,
    dst_mesh: trimesh.Trimesh,
    voxel_size: float,
    *,
    device: str | None = None,
    transfer_backend: str = "auto",
) -> dict | None:
    if semantic_data is None:
        return None
    n_src = len(semantic_data["labels"])
    if src_mesh is not None and dst_mesh.faces is src_mesh.faces and len(dst_mesh.faces) == n_src:
        return semantic_data
    if "voxel_field" in semantic_data or (
        "face_centroids" in semantic_data and "probs" in semantic_data
    ):
        from .semantic_inference import reproject_semantic_labels

        return reproject_semantic_labels(
            semantic_data,
            dst_mesh,
            voxel_size,
            device=device,
            transfer_backend=transfer_backend,
        )
    if src_mesh is not None and len(src_mesh.faces) == n_src and len(dst_mesh.faces):
        from scipy.spatial import cKDTree

        src_centroids = src_mesh.triangles_center.astype(np.float32, copy=False)
        dst_centroids = dst_mesh.triangles_center.astype(np.float32, copy=False)
        tree = cKDTree(src_centroids)
        _, idxs = tree.query(dst_centroids, k=1, distance_upper_bound=3.0 * voxel_size)
        valid = idxs < n_src
        labels = np.zeros(len(dst_mesh.faces), dtype=np.asarray(semantic_data["labels"]).dtype)
        confs = np.zeros(len(dst_mesh.faces), dtype=np.asarray(semantic_data["confidences"]).dtype)
        views = np.zeros(len(dst_mesh.faces), dtype=np.asarray(semantic_data["views"]).dtype)
        labels[valid] = semantic_data["labels"][idxs[valid]]
        confs[valid] = semantic_data["confidences"][idxs[valid]]
        views[valid] = semantic_data["views"][idxs[valid]]
        return {"labels": labels, "confidences": confs, "views": views}
    return None


def flatten_mesh_planes(
    mesh: trimesh.Trimesh,
    settings: dict,
    up_axis: str,
    voxel_size: float,
    *,
    log=log_message,
    metrics: dict | None = None,
    evidence: dict | None = None,
    source_origin: np.ndarray | None = None,
    semantic_data: dict | None = None,
    semantic_settings: dict | None = None,
    face_protection: _FaceProtection | None = None,
    device: str | None = None,
) -> trimesh.Trimesh:
    """Correct surfaces, reconcile their junctions and retriangulate planar interiors."""
    from .gaussian_geometry import axis_rotation_matrix, positive_up_axis
    from .intersections import align_intersections
    from .planar_remesh import rebuild_planes
    from .surface_gaps import fill_observed_gaps

    working_up_axis = positive_up_axis(up_axis)
    if up_axis != working_up_axis:
        rotation = axis_rotation_matrix(up_axis, working_up_axis)
        rotated_mesh = trimesh.Trimesh(
            vertices=np.asarray(mesh.vertices, dtype=np.float64) @ rotation.T,
            faces=np.asarray(mesh.faces, dtype=np.int64).copy(),
            process=False,
        )
        rotated_evidence = None
        if evidence is not None:
            rotated_evidence = {
                **evidence,
                "positions": np.asarray(evidence["positions"], dtype=np.float64) @ rotation.T,
            }
        rotated_origin = (
            rotation @ np.asarray(source_origin, dtype=np.float64)
            if source_origin is not None
            else None
        )
        if metrics is None:
            metrics = {}
        result = flatten_mesh_planes(
            rotated_mesh,
            settings,
            working_up_axis,
            voxel_size,
            log=log,
            metrics=metrics,
            evidence=rotated_evidence,
            source_origin=rotated_origin,
            semantic_data=semantic_data,
            semantic_settings=semantic_settings,
            face_protection=face_protection,
            device=device,
        )
        result.vertices = np.asarray(result.vertices, dtype=np.float64) @ rotation
        floor_metrics = metrics.get("floor_replacement")
        if isinstance(floor_metrics, dict):
            for plane in floor_metrics.get("planes", ()):
                if "normal" in plane:
                    plane["normal"] = (
                        rotation.T @ np.asarray(plane["normal"], dtype=np.float64)
                    ).tolist()
        return result

    if metrics is None:
        metrics = {}
    regions = []
    if source_origin is None:
        source_origin = np.zeros(3)
    use_floor_box = bool(settings["floor"]) and settings.get("floor_mode", "planar") == "box"
    use_stair_replace = (
        bool(settings.get("stairs", False)) and settings.get("stairs_mode", "flatten") == "replace"
    )
    semantic_src_mesh = mesh if semantic_data is not None else None
    wall_input = (
        mesh.vertices
        if face_protection is not None and (settings["walls"] or settings["ceiling"])
        else None
    )
    mesh = _flatten_walls_and_ceilings(
        mesh,
        settings,
        up_axis,
        voxel_size,
        log,
        metrics,
        regions,
        source_origin,
        semantic_data=semantic_data,
        semantic_settings=semantic_settings,
    )
    if face_protection is not None and wall_input is not None and mesh.vertices is not wall_input:
        face_protection.protect_moved_faces(mesh.faces, wall_input, mesh.vertices)
    del wall_input
    floor_start = len(regions)
    terrain = []
    stage1_floors: list[tuple[np.ndarray, np.ndarray | None, float | None]] = []
    if settings["floor"]:
        floor = {}
        box_input = mesh.vertices if face_protection is not None and use_floor_box else None
        mesh = _correct_floor(
            mesh,
            up_axis,
            voxel_size,
            floor,
            regions,
            source_origin,
            terrain,
            log=log,
            semantic_data=semantic_data,
            semantic_settings=semantic_settings,
            detected_floors=stage1_floors if use_floor_box else None,
        )
        if face_protection is not None and box_input is not None and mesh.vertices is not box_input:
            face_protection.protect_moved_faces(mesh.faces, box_input, mesh.vertices)
        del box_input
        metrics["floor_replacement"] = floor
        log(
            f"[floor_replacement] detected={floor['detected']} replaced_area={floor['replaced_area']:.6g}"
            + (
                f" vetoed_candidates={floor['vetoed_candidates']} vetoed_faces={floor['vetoed_faces']}"
                if semantic_data is not None
                else ""
            )
        )
    face_cand_ids: np.ndarray | None = None
    stage1_planes: list[tuple[np.ndarray | None, float | None]] | None = None
    if use_floor_box and stage1_floors:
        face_cand_ids = np.full(len(mesh.faces), -1, dtype=np.int32)
        stage1_planes = []
        for idx, (cand_mask, n_world, d_world) in enumerate(stage1_floors):
            face_cand_ids[cand_mask] = idx
            stage1_planes.append((n_world, d_world))
        stage1_floors.clear()
    if regions or terrain:
        vertices = np.asarray(mesh.vertices)
        faces = np.asarray(mesh.faces)
        origin = np.asarray(mesh.bounds).mean(axis=0)
        local = [(ids, n, float(d + origin @ n)) for ids, n, d in regions]
        log(f"[plane_flattening] aligning intersections across {len(local):,} planes")
        local_vertices = vertices - origin
        aligned, metrics["intersections"] = align_intersections(
            local_vertices, faces, local, voxel_size, origin=origin + source_origin
        )
        if metrics["intersections"]["moved_vertices"]:
            if face_protection is not None:
                face_protection.protect_moved_faces(faces, local_vertices, aligned)
            vertices = aligned + origin
        del local_vertices
        faces, metrics["gap_filling"] = fill_observed_gaps(
            vertices,
            faces,
            regions,
            voxel_size,
            evidence,
            source_origin=source_origin,
            bridge_regions=regions[floor_start:] + terrain,
            log=log,
        )
        if face_protection is not None and len(faces) > len(mesh.faces):
            face_protection.add_faces(len(faces) - len(mesh.faces))
        if face_cand_ids is not None and len(faces) > len(face_cand_ids):
            face_cand_ids = np.concatenate(
                [face_cand_ids, np.full(len(faces) - len(face_cand_ids), -1, dtype=np.int32)]
            )
        # Local fits guide triangulation only. Adjacent tiles are not physical junctions.
        local.extend((ids, n, float(d + origin @ n)) for ids, n, d in terrain)
        log(f"[plane_flattening] rebuilding plane meshes across {len(local):,} regions")
        triangles, metrics["remesh"] = rebuild_planes(
            vertices - origin,
            faces,
            local,
            voxel_size,
            origin + source_origin,
            bridge_faces=metrics["gap_filling"]["bridge_faces"],
            face_labels=(
                face_cand_ids
                if face_cand_ids is not None and len(face_cand_ids) == len(faces)
                else None
            ),
            face_protection=face_protection,
        )
        remapped_labels = metrics["remesh"].pop("_remapped_face_labels", None)
        if remapped_labels is not None:
            face_cand_ids = remapped_labels
        metrics["merged_faces"] = len(faces) - len(triangles)
        metrics["faces_after_merge"] = len(triangles)
        log(
            f"[plane_flattening] rebuilt={metrics['remesh']['rebuilt']} "
            f"filled_loops={metrics['gap_filling']['filled_loops']} "
            f"faces={len(mesh.faces):,}->{len(triangles):,}"
        )
        if (
            metrics["intersections"]["moved_vertices"]
            or triangles is not faces
            or len(faces) != len(mesh.faces)
        ):
            mesh = trimesh.Trimesh(vertices=vertices, faces=triangles, process=False)
            if metrics["merged_faces"]:
                mesh.remove_unreferenced_vertices()
    if use_floor_box:
        import gc

        from .floor_box_replacement import replace_floor_with_boxes
        from .mesh_simplification import _trim_free_heap_pages

        gc.collect()
        _trim_free_heap_pages()
        transfer_backend = str((semantic_settings or {}).get("transfer_backend", "auto"))
        box_semantic = _reproject_semantic_safe(
            semantic_data,
            semantic_src_mesh,
            mesh,
            voxel_size,
            device=device,
            transfer_backend=transfer_backend,
        )
        if not use_stair_replace:
            del semantic_src_mesh
            semantic_src_mesh = None
        predetected_face_cand_ids = None
        predetected_planes = None
        predetected_vetoed = False
        if stage1_planes and face_cand_ids is not None and len(face_cand_ids) == len(mesh.faces):
            predetected_face_cand_ids = face_cand_ids
            predetected_planes = stage1_planes
            predetected_vetoed = True
        floor_box: dict = {}
        mesh = replace_floor_with_boxes(
            mesh,
            up_axis,
            voxel_size,
            semantic_data=box_semantic,
            semantic_settings=semantic_settings if box_semantic is not None else None,
            source_origin=source_origin,
            predetected_face_cand_ids=predetected_face_cand_ids,
            predetected_planes=predetected_planes,
            predetected_vetoed=predetected_vetoed,
            metrics=floor_box,
            log=log,
            face_protection=face_protection,
        )
        del (
            box_semantic,
            predetected_face_cand_ids,
            predetected_planes,
            face_cand_ids,
            stage1_planes,
        )
        face_cand_ids = None
        stage1_planes = None
        gc.collect()
        _trim_free_heap_pages()
        metrics["floor_box_replacement"] = floor_box
        log(
            f"[floor_box] detected={floor_box['detected']} "
            f"slabs={floor_box.get('slab_count', floor_box['box_count'])} "
            f"boxes={floor_box['box_count']} replaced_area={floor_box['replaced_area']:.6g} "
            f"blended_vertices={floor_box.get('blended_vertices', 0)} "
            f"reused_stage1={floor_box.get('reused_stage1_detection', False)} "
            f"net_face_delta={floor_box['net_face_delta']}"
        )
    if use_stair_replace:
        import gc

        from .mesh_simplification import _trim_free_heap_pages
        from .stair_mesh_replacement import replace_stairs_with_mesh

        transfer_backend = str((semantic_settings or {}).get("transfer_backend", "auto"))
        stair_semantic = _reproject_semantic_safe(
            semantic_data,
            semantic_src_mesh,
            mesh,
            voxel_size,
            device=device,
            transfer_backend=transfer_backend,
        )
        del semantic_src_mesh
        semantic_src_mesh = None
        gc.collect()
        _trim_free_heap_pages()
        stair_replace: dict = {}
        mesh = replace_stairs_with_mesh(
            mesh,
            up_axis,
            voxel_size,
            semantic_data=stair_semantic,
            semantic_settings=semantic_settings if stair_semantic is not None else None,
            source_origin=source_origin,
            metrics=stair_replace,
            log=log,
            face_protection=face_protection,
        )
        del stair_semantic
        gc.collect()
        _trim_free_heap_pages()
        metrics["stair_mesh_replacement"] = stair_replace
        log(
            f"[stair_replace] detected={stair_replace['detected']} "
            f"flights={stair_replace['flight_count']} "
            f"total_steps={stair_replace['total_steps']} "
            f"blended_vertices={stair_replace['blended_vertices']} "
            f"net_face_delta={stair_replace['net_face_delta']}"
        )
    semantic_src_mesh = None
    return mesh


def _flatten_walls_and_ceilings(
    mesh,
    settings,
    up_axis,
    voxel_size,
    log,
    metrics,
    accepted,
    source_origin,
    *,
    semantic_data=None,
    semantic_settings=None,
):
    enabled = [name for name in ("walls", "ceiling") if settings[name]]
    summary = {
        "planes": {"walls": 0, "ceiling": 0},
        "vetoed_ceilings": 0,
        "moved_vertices": 0,
        "new_degenerate_faces": 0,
        "flipped_faces": 0,
        "rejected_patches": {"geometry": 0, "float32": 0},
        "faces_before_merge": len(mesh.faces),
        "faces_after_merge": len(mesh.faces),
        "merged_faces": 0,
    }
    if not enabled or not len(mesh.faces):
        if metrics is not None:
            metrics.update(summary)
        return mesh
    if up_axis not in {"Y", "Z"}:
        raise ValueError("scene.up_axis must be Y or Z")
    if not np.isfinite(voxel_size) or voxel_size <= 0:
        raise ValueError("voxel_size must be finite and > 0")
    permutation = [0, 2, 1] if up_axis == "Z" else [0, 1, 2]
    restore = np.argsort(permutation)
    vertices = np.asarray(mesh.vertices, dtype=np.float64)[:, permutation].copy()
    faces = np.asarray(mesh.faces, dtype=np.int64)
    origin = (vertices.max(axis=0) + vertices.min(axis=0)) * 0.5
    vertices -= origin
    up = np.eye(3)[1]
    orientation_sign = -1.0 if up_axis == "Z" else 1.0
    vetoed_ceilings = [0]
    log(f"[plane_flattening] detecting {', '.join(enabled)} across {len(faces):,} faces")
    regions = _detect_plane_regions(
        vertices,
        faces,
        up,
        enabled,
        voxel_size,
        orientation_sign,
        semantic_data=semantic_data,
        semantic_settings=semantic_settings,
        vetoed_ceilings=vetoed_ceilings,
    )
    summary["vetoed_ceilings"] = vetoed_ceilings[0]
    updated = vertices.copy()
    usage = np.bincount(faces.ravel(), minlength=len(vertices))
    log(f"[plane_flattening] correcting {len(regions):,} regions")
    progress = Progress("[plane_flattening] regions processed", emit=log)
    for region_index, (kind, patch, normal, offset, areas) in enumerate(regions):
        progress.update(region_index, len(regions))
        summary["planes"][kind] += 1
        patch_faces = faces[patch]
        vertex_ids, inverse = np.unique(patch_faces, return_inverse=True)
        local_faces = inverse.reshape(-1, 3)
        edges = np.concatenate(
            (local_faces[:, [0, 1]], local_faces[:, [1, 2]], local_faces[:, [2, 0]])
        )
        unique_edges, multiplicity = np.unique(np.sort(edges, axis=1), axis=0, return_counts=True)
        anchors = np.zeros(len(vertex_ids), dtype=bool)
        anchors[unique_edges[multiplicity != 2].ravel()] = True
        anchors |= usage[vertex_ids] != np.bincount(local_faces.ravel())
        points = updated[vertex_ids]
        target = np.clip(-(points @ normal + offset), -2 * voxel_size, 2 * voxel_size)
        corrected, protected, failure = correct_surface(
            points,
            local_faces,
            anchors,
            normal,
            target,
            voxel_size,
            origin + source_origin[permutation],
            summary,
        )
        if failure:
            summary["rejected_patches"][failure] += 1
            continue
        delta = corrected - points
        source_area, source_normals = _face_geometry_arrays(points, local_faces)
        sample_count = min(50_000, len(patch))
        sample_faces = np.random.default_rng(73 + region_index).choice(
            len(patch),
            size=sample_count,
            replace=False,
            p=areas / areas.sum(),
        )
        quality_before = _plane_quality_metrics(
            vertices, faces, patch, normal, offset, sample_faces
        )
        updated[vertex_ids] = corrected
        after_area, after_normals = _face_geometry_arrays(corrected, local_faces)
        summary["new_degenerate_faces"] += int(
            np.count_nonzero((after_area <= 1e-12) & (source_area > 1e-12))
        )
        summary["flipped_faces"] += int(
            np.count_nonzero(np.sum(after_normals * source_normals, axis=1) < 0)
        )
        summary["moved_vertices"] += int(np.count_nonzero(np.linalg.norm(delta, axis=1) > 1e-9))
        quality_after = _plane_quality_metrics(updated, faces, patch, normal, offset, sample_faces)
        accepted.append((patch, normal[restore], float(offset - origin @ normal)))
        summary.setdefault("regions", []).append(  # ty: ignore[no-matching-overload]
            {
                "surface": kind,
                "faces": int(len(patch)),
                "area": float(areas.sum()),
                "maximum_displacement": float(np.linalg.norm(delta, axis=1).max(initial=0)),
                "quality_before": quality_before,
                "quality_after": quality_after,
            }
        )
    if summary["moved_vertices"]:
        mesh.vertices = (updated + origin)[:, restore]
    summary["outside_faces_changed"] = 0
    if metrics is not None:
        metrics.update(summary)
    log(
        "[plane_flattening] "
        f"planes={summary['planes']} moved_vertices={summary['moved_vertices']:,} "
    )
    return mesh
