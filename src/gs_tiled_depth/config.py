"""YAML configuration loading and validation."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
import yaml.resolver  # noqa: F401 -- imported explicitly so yaml.resolver is statically visible

from .gaussian_geometry import INPUT_UP_AXES, OUTPUT_UP_AXES

MIN_TSDF_TRUNCATION_VOXELS = 2.0
MAX_TENSOR_TSDF_TRUNCATION_VOXELS = 24.0
MAX_FVDB_TSDF_TRUNCATION_VOXELS = 15.0


class UniqueKeyLoader(yaml.SafeLoader):
    """YAML loader that rejects duplicate mapping keys."""


def _construct_mapping(loader: UniqueKeyLoader, node: yaml.MappingNode, deep: bool = False):
    mapping: dict[Any, Any] = {}
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node, deep=deep)
        if key in mapping:
            raise ValueError(f"duplicate YAML key: {key}")
        mapping[key] = loader.construct_object(value_node, deep=deep)
    return mapping


UniqueKeyLoader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _construct_mapping)


def _expect_mapping(value: Any, name: str, allowed: set[str]) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"{name} must be a mapping")
    unknown = set(value) - allowed
    if unknown:
        raise ValueError(f"unknown setting {name}.{sorted(unknown)[0]}")
    return value


def _finite_number(
    value: Any,
    name: str,
    minimum: float,
    *,
    minimum_inclusive: bool = True,
    maximum: float | None = None,
    maximum_inclusive: bool = True,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number")
    result = float(value)
    if not (result == result and abs(result) != float("inf")):
        raise ValueError(f"{name} must be a finite number")
    too_low = result < minimum if minimum_inclusive else result <= minimum
    too_high = maximum is not None and (
        result > maximum if maximum_inclusive else result >= maximum
    )
    if too_low or too_high:
        left = "≥" if minimum_inclusive else ">"
        right = "≤" if maximum_inclusive else "<"
        bound = f"{name} must be {left} {minimum}"
        if maximum is not None:
            bound += f" and {right} {maximum}"
        raise ValueError(bound)
    return result


def _boolean(value: Any, name: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be true or false")
    return value


def _integer(value: Any, name: str, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an integer ≥ {minimum}")
    return value


def load_config(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as stream:
        config = yaml.load(stream, Loader=UniqueKeyLoader)
    if not isinstance(config, dict):
        raise ValueError("configuration root must be a mapping")
    _validate(config)
    return config


def output_up_axis(config: dict[str, Any]) -> str:
    """Return the configured mesh output up axis ('Y' or 'Z'), defaulting to 'Z'."""
    output = config.get("output")
    if output is None:
        return "Z"
    if not isinstance(output, dict):
        raise ValueError("output must be a mapping")
    value = output.get("up_axis", "Z")
    if value not in OUTPUT_UP_AXES:
        raise ValueError("output.up_axis must be Y or Z")
    return str(value)


def _validate(config: dict[str, Any]) -> None:
    root = _expect_mapping(config, "config", {"scene", "output", "pipelines"})
    scene = _expect_mapping(root.get("scene"), "scene", {"up_axis", "meters_per_unit"})
    if scene.get("up_axis") not in INPUT_UP_AXES:
        raise ValueError("scene.up_axis must be Y, Z, -Y, or -Z")
    _finite_number(
        scene.get("meters_per_unit"), "scene.meters_per_unit", 0.0, minimum_inclusive=False
    )

    output = root.setdefault("output", {})
    _expect_mapping(output, "output", {"up_axis"})
    output.setdefault("up_axis", "Z")
    if output["up_axis"] not in OUTPUT_UP_AXES:
        raise ValueError("output.up_axis must be Y or Z")

    pipelines = _expect_mapping(
        root.get("pipelines"), "pipelines", {"reconstruction", "mesh_postprocess"}
    )
    reconstruction = _expect_mapping(
        pipelines.get("reconstruction"),
        "pipelines.reconstruction",
        {
            "floater_removal",
            "tiling",
            "tile_simplification",
            "virtual_depth",
            "tsdf",
        },
    )
    mesh = _expect_mapping(
        pipelines.get("mesh_postprocess"),
        "pipelines.mesh_postprocess",
        {
            "cleaning",
            "hole_filling",
            "smoothing",
            "plane_flattening",
            "simplification",
            "remeshing",
            "local_shrinkwrap",
            "topology_validation",
            "appearance",
        },
    )

    plane_flattening = mesh.setdefault("plane_flattening", {})
    _expect_mapping(
        plane_flattening,
        "mesh_postprocess.plane_flattening",
        {"floor", "floor_mode", "stairs", "stairs_mode", "walls", "ceiling", "semantic"},
    )
    for key in ("floor", "stairs", "walls", "ceiling"):
        plane_flattening.setdefault(key, key == "floor")
        _boolean(plane_flattening[key], f"plane_flattening.{key}")
    if "floor_mode" in plane_flattening and plane_flattening["floor_mode"] not in {"planar", "box"}:
        raise ValueError("plane_flattening.floor_mode must be planar or box")
    if "stairs_mode" in plane_flattening and plane_flattening["stairs_mode"] not in {
        "flatten",
        "replace",
    }:
        raise ValueError("plane_flattening.stairs_mode must be flatten or replace")

    semantic = plane_flattening.setdefault("semantic", {})
    _expect_mapping(
        semantic,
        "mesh_postprocess.plane_flattening.semantic",
        {
            "enabled",
            "model",
            "camera_mode",
            "transfer_backend",
            "raycast_backend",
            "floor_veto",
            "ceiling_veto",
            "min_confidence",
            "min_views",
        },
    )
    semantic.setdefault("enabled", False)
    semantic.setdefault("model", "tue-mps/coco_panoptic_eomt_small_640_2x")
    semantic.setdefault("camera_mode", "combined")
    transfer_backend = semantic.setdefault("transfer_backend", "auto")
    raycast_backend = semantic.setdefault("raycast_backend", "auto")
    semantic.setdefault("floor_veto", True)
    semantic.setdefault("ceiling_veto", True)
    semantic.setdefault("min_confidence", 0.5)
    semantic.setdefault("min_views", 2)
    for key in ("enabled", "floor_veto", "ceiling_veto"):
        _boolean(semantic[key], f"plane_flattening.semantic.{key}")
    if not isinstance(semantic["model"], str) or not semantic["model"].strip():
        raise ValueError("plane_flattening.semantic.model must be a non-empty string")
    if semantic["camera_mode"] not in {"combined", "auto_surface", "indoor_freespace"}:
        raise ValueError(
            "plane_flattening.semantic.camera_mode must be combined, auto_surface, or indoor_freespace"
        )
    if not isinstance(transfer_backend, str) or transfer_backend not in {"auto", "cpu", "cuda"}:
        raise ValueError("plane_flattening.semantic.transfer_backend must be auto, cpu, or cuda")
    if not isinstance(raycast_backend, str) or raycast_backend not in {"auto", "cpu", "cuda"}:
        raise ValueError("plane_flattening.semantic.raycast_backend must be auto, cpu, or cuda")
    _finite_number(
        semantic["min_confidence"], "plane_flattening.semantic.min_confidence", 0.0, maximum=1.0
    )
    _integer(semantic["min_views"], "plane_flattening.semantic.min_views", 1)
    if (
        plane_flattening["stairs"]
        and plane_flattening.get("stairs_mode", "flatten") == "flatten"
        and not semantic["enabled"]
    ):
        raise ValueError("plane_flattening.stairs requires plane_flattening.semantic.enabled")

    floater = _expect_mapping(
        reconstruction.get("floater_removal"),
        "floater_removal",
        {
            "enabled",
            "low_opacity_enabled",
            "isolated_scale_enabled",
            "opacity_max",
            "neighbor_radius_voxels",
            "min_neighbors",
            "isolated_scale_threshold_voxels",
            "isolated_scale_neighbor_radius_voxels",
            "isolated_scale_min_neighbors",
        },
    )
    tiling = _expect_mapping(
        reconstruction.get("tiling"),
        "tiling",
        {
            "mode",
            "tile_size",
            "overlap",
            "vertical_tile_size",
            "vertical_overlap",
            "vertical_grid_origin",
            "grid_anchor_center",
            "grid_anchor_size",
            "weld_match_tolerance_voxels",
            "seam_plane_tolerance_voxels",
        },
    )
    tile_simplification = reconstruction.get("tile_simplification")
    if tile_simplification is not None:
        tile_simplification = _expect_mapping(
            tile_simplification,
            "tile_simplification",
            {"enabled", "target_face_ratio", "preserve_border"},
        )
        _boolean(tile_simplification.get("enabled"), "tile_simplification.enabled")
        _finite_number(
            tile_simplification.get("target_face_ratio"),
            "tile_simplification.target_face_ratio",
            0,
            minimum_inclusive=False,
            maximum=1,
        )
        _boolean(
            tile_simplification.get("preserve_border", True),
            "tile_simplification.preserve_border",
        )
    depth = _expect_mapping(
        reconstruction.get("virtual_depth"),
        "virtual_depth",
        {
            "method",
            "median_backend",
            "stereo",
            "camera_layout",
            "nbv",
            "save_maps",
            "views",
            "resolution",
            "vertical_fov_degrees",
            "camera_margin",
            "clip_radius_factor",
            "min_alpha",
        },
    )
    camera_layout = depth.setdefault("camera_layout", "nbv")
    if not isinstance(camera_layout, str) or camera_layout not in {"nbv", "orbit"}:
        raise ValueError("virtual_depth.camera_layout must be nbv or orbit")
    nbv = depth.get("nbv")
    if nbv is not None:
        _expect_mapping(
            nbv,
            "virtual_depth.nbv",
            {
                "orbit_views",
                "max_positions",
                "interior_fov_degrees",
                "interior_near_units",
                "target_coverage",
                "min_gain",
                "patience",
                "preview_shortlist_size",
                "preview_resolution",
            },
        )
        if "orbit_views" in nbv:
            _integer(nbv["orbit_views"], "virtual_depth.nbv.orbit_views", 0)
        if "max_positions" in nbv:
            _integer(nbv["max_positions"], "virtual_depth.nbv.max_positions", 1)
        if "interior_fov_degrees" in nbv:
            _finite_number(
                nbv["interior_fov_degrees"],
                "virtual_depth.nbv.interior_fov_degrees",
                0,
                minimum_inclusive=False,
                maximum=179,
                maximum_inclusive=False,
            )
        if "interior_near_units" in nbv:
            _finite_number(
                nbv["interior_near_units"],
                "virtual_depth.nbv.interior_near_units",
                0,
                minimum_inclusive=False,
            )
        if "target_coverage" in nbv:
            _finite_number(
                nbv["target_coverage"],
                "virtual_depth.nbv.target_coverage",
                0,
                minimum_inclusive=False,
                maximum=1.0,
            )
        if "min_gain" in nbv:
            _finite_number(nbv["min_gain"], "virtual_depth.nbv.min_gain", 0, maximum=1.0)
        if "patience" in nbv:
            _integer(nbv["patience"], "virtual_depth.nbv.patience", 1)
        if "preview_shortlist_size" in nbv:
            _integer(nbv["preview_shortlist_size"], "virtual_depth.nbv.preview_shortlist_size", 0)
        if "preview_resolution" in nbv:
            _integer(nbv["preview_resolution"], "virtual_depth.nbv.preview_resolution", 32)
    default_method = "median" if camera_layout == "nbv" else "expected"
    method = depth.setdefault("method", default_method)
    if not isinstance(method, str) or method not in {"expected", "median", "stereo", "hybrid"}:
        raise ValueError("virtual_depth.method must be expected, median, stereo, or hybrid")
    median_backend = depth.setdefault("median_backend", "warp")
    if not isinstance(median_backend, str) or median_backend not in {"torch", "warp"}:
        raise ValueError("virtual_depth.median_backend must be torch or warp")
    stereo = depth.get("stereo")
    if stereo is not None:
        _expect_mapping(
            stereo,
            "virtual_depth.stereo",
            {
                "model",
                "weights_path",
                "baseline_ratio",
                "baseline_units",
                "reprojection_threshold",
                "min_disparity",
                "min_alpha",
                "hybrid_spread_voxels",
                "hybrid_fill_invalid_median",
                "hybrid_max_depth_diff_ratio",
                "inference_max_size",
                "hybrid_min_uncertain_ratio",
            },
        )
        if "model" in stereo:
            if not isinstance(stereo["model"], str) or stereo["model"] not in {
                "fast_foundation_stereo",
                "foundation_stereo_s",
            }:
                raise ValueError(
                    "virtual_depth.stereo.model must be fast_foundation_stereo or foundation_stereo_s"
                )
        if "weights_path" in stereo and stereo["weights_path"] is not None:
            if not isinstance(stereo["weights_path"], str) or not stereo["weights_path"].strip():
                raise ValueError(
                    "virtual_depth.stereo.weights_path must be a non-empty string or null"
                )
        if "baseline_ratio" in stereo:
            _finite_number(
                stereo["baseline_ratio"],
                "virtual_depth.stereo.baseline_ratio",
                0.0,
                minimum_inclusive=False,
                maximum=1.0,
            )
        if "baseline_units" in stereo and stereo["baseline_units"] is not None:
            _finite_number(
                stereo["baseline_units"],
                "virtual_depth.stereo.baseline_units",
                0.0,
                minimum_inclusive=False,
            )
        if "reprojection_threshold" in stereo:
            _finite_number(
                stereo["reprojection_threshold"],
                "virtual_depth.stereo.reprojection_threshold",
                0.0,
                minimum_inclusive=False,
            )
        if "min_disparity" in stereo:
            _finite_number(
                stereo["min_disparity"],
                "virtual_depth.stereo.min_disparity",
                0.0,
                minimum_inclusive=False,
            )
        if "min_alpha" in stereo and stereo["min_alpha"] is not None:
            _finite_number(
                stereo["min_alpha"],
                "virtual_depth.stereo.min_alpha",
                0.0,
                maximum=1.0,
            )
        if "hybrid_spread_voxels" in stereo:
            _finite_number(
                stereo["hybrid_spread_voxels"],
                "virtual_depth.stereo.hybrid_spread_voxels",
                0.0,
                minimum_inclusive=False,
            )
        if "hybrid_fill_invalid_median" in stereo:
            _boolean(
                stereo["hybrid_fill_invalid_median"],
                "virtual_depth.stereo.hybrid_fill_invalid_median",
            )
        if (
            "hybrid_max_depth_diff_ratio" in stereo
            and stereo["hybrid_max_depth_diff_ratio"] is not None
        ):
            _finite_number(
                stereo["hybrid_max_depth_diff_ratio"],
                "virtual_depth.stereo.hybrid_max_depth_diff_ratio",
                0.0,
                minimum_inclusive=False,
            )
        if "inference_max_size" in stereo and stereo["inference_max_size"] is not None:
            _integer(
                stereo["inference_max_size"],
                "virtual_depth.stereo.inference_max_size",
                32,
            )
        if "hybrid_min_uncertain_ratio" in stereo:
            _finite_number(
                stereo["hybrid_min_uncertain_ratio"],
                "virtual_depth.stereo.hybrid_min_uncertain_ratio",
                0.0,
                maximum=1.0,
            )
    tsdf = _expect_mapping(
        reconstruction.get("tsdf"),
        "tsdf",
        {
            "voxel_size",
            "truncation_voxels",
            "backend",
            "open3d_tensor",
            "fvdb_sparse",
        },
    )
    open3d_tensor = _expect_mapping(
        tsdf.get("open3d_tensor", {}),
        "tsdf.open3d_tensor",
        {"block_count", "weight_threshold", "vram_budget_mib"},
    )
    fvdb_sparse = _expect_mapping(
        tsdf.get("fvdb_sparse", {}),
        "tsdf.fvdb_sparse",
        {"weight_threshold", "vram_budget_mib"},
    )
    _boolean(floater.get("enabled"), "floater_removal.enabled")
    _boolean(floater.setdefault("low_opacity_enabled", True), "floater_removal.low_opacity_enabled")
    _boolean(
        floater.setdefault("isolated_scale_enabled", True), "floater_removal.isolated_scale_enabled"
    )
    _finite_number(
        floater.setdefault("opacity_max", 0.1), "floater_removal.opacity_max", 0, maximum=1
    )
    _finite_number(
        floater.setdefault("neighbor_radius_voxels", 3),
        "floater_removal.neighbor_radius_voxels",
        0,
        minimum_inclusive=False,
    )
    _integer(floater.setdefault("min_neighbors", 3), "floater_removal.min_neighbors", 1)
    _finite_number(
        floater.setdefault("isolated_scale_threshold_voxels", 4),
        "floater_removal.isolated_scale_threshold_voxels",
        0,
        minimum_inclusive=False,
    )
    _finite_number(
        floater.setdefault("isolated_scale_neighbor_radius_voxels", 12),
        "floater_removal.isolated_scale_neighbor_radius_voxels",
        0,
        minimum_inclusive=False,
    )
    _integer(
        floater.setdefault("isolated_scale_min_neighbors", 1),
        "floater_removal.isolated_scale_min_neighbors",
        1,
    )
    _finite_number(tiling.get("tile_size"), "tiling.tile_size", 0, minimum_inclusive=False)
    _finite_number(tiling.get("overlap"), "tiling.overlap", 0)
    mode = tiling.get("mode", "2d")
    if not isinstance(mode, str) or mode not in {"2d", "3d"}:
        raise ValueError("tiling.mode must be 2d or 3d")
    vertical_tile_size = tiling.get("vertical_tile_size")
    if mode == "3d" and vertical_tile_size is None:
        raise ValueError("tiling.vertical_tile_size is required when tiling.mode is 3d")
    if vertical_tile_size is not None:
        _finite_number(
            vertical_tile_size,
            "tiling.vertical_tile_size",
            0,
            minimum_inclusive=False,
        )
    _boolean(depth.get("save_maps", False), "virtual_depth.save_maps")
    _finite_number(tiling.get("vertical_overlap", 0.0), "tiling.vertical_overlap", 0)
    _finite_number(
        tiling.get("vertical_grid_origin", 0.0),
        "tiling.vertical_grid_origin",
        -float("inf"),
    )
    anchor_values = {}
    for key in ("grid_anchor_center", "grid_anchor_size"):
        vector = tiling.get(key)
        anchor_values[key] = vector
        if vector is not None:
            if not isinstance(vector, list) or len(vector) != 3:
                raise ValueError(f"tiling.{key} must contain three numbers")
            for index, component in enumerate(vector):
                minimum = 0 if key == "grid_anchor_size" else -float("inf")
                _finite_number(
                    component,
                    f"tiling.{key}[{index}]",
                    minimum,
                    minimum_inclusive=False,
                )
    if (anchor_values["grid_anchor_center"] is None) != (anchor_values["grid_anchor_size"] is None):
        raise ValueError("tiling.grid_anchor_center and grid_anchor_size must be set together")
    _finite_number(
        tiling.setdefault("weld_match_tolerance_voxels", 0.25),
        "tiling.weld_match_tolerance_voxels",
        0,
        minimum_inclusive=False,
    )
    _finite_number(
        tiling.setdefault("seam_plane_tolerance_voxels", 0.0001),
        "tiling.seam_plane_tolerance_voxels",
        0,
        minimum_inclusive=False,
    )
    _integer(depth.get("views"), "virtual_depth.views", 4)
    resolution = depth.get("resolution")
    if not isinstance(resolution, list) or len(resolution) != 2:
        raise ValueError("virtual_depth.resolution must contain [width, height]")
    _integer(resolution[0], "virtual_depth.resolution[0]", 32)
    _integer(resolution[1], "virtual_depth.resolution[1]", 32)
    _finite_number(
        depth.setdefault("vertical_fov_degrees", 60),
        "virtual_depth.vertical_fov_degrees",
        0,
        minimum_inclusive=False,
        maximum=179,
        maximum_inclusive=False,
    )
    _finite_number(depth.setdefault("camera_margin", 1.35), "virtual_depth.camera_margin", 1)
    _finite_number(
        depth.setdefault("clip_radius_factor", 1.15),
        "virtual_depth.clip_radius_factor",
        0,
        minimum_inclusive=False,
    )
    _finite_number(depth.get("min_alpha"), "virtual_depth.min_alpha", 0, maximum=1)
    _finite_number(tsdf.get("voxel_size"), "tsdf.voxel_size", 0, minimum_inclusive=False)
    backend = tsdf.get("backend", "open3d_scalable")
    if not isinstance(backend, str) or backend not in {
        "open3d_scalable",
        "open3d_tensor",
        "shared_grid",
        "fvdb_sparse",
    }:
        raise ValueError(
            "tsdf.backend must be open3d_scalable, open3d_tensor, shared_grid, or fvdb_sparse"
        )
    max_truncation = (
        MAX_TENSOR_TSDF_TRUNCATION_VOXELS
        if backend == "open3d_tensor"
        else MAX_FVDB_TSDF_TRUNCATION_VOXELS
        if backend == "fvdb_sparse"
        else None
    )
    _finite_number(
        tsdf.setdefault("truncation_voxels", 4.0),
        "tsdf.truncation_voxels",
        MIN_TSDF_TRUNCATION_VOXELS,
        maximum=max_truncation,
    )
    if "block_count" in open3d_tensor:
        _integer(open3d_tensor["block_count"], "tsdf.open3d_tensor.block_count", 1)
    if "weight_threshold" in open3d_tensor:
        _finite_number(open3d_tensor["weight_threshold"], "tsdf.open3d_tensor.weight_threshold", 0)
    if "vram_budget_mib" in open3d_tensor:
        _integer(open3d_tensor["vram_budget_mib"], "tsdf.open3d_tensor.vram_budget_mib", 1)
    if "weight_threshold" in fvdb_sparse:
        _finite_number(fvdb_sparse["weight_threshold"], "tsdf.fvdb_sparse.weight_threshold", 0)
    if "vram_budget_mib" in fvdb_sparse:
        _integer(fvdb_sparse["vram_budget_mib"], "tsdf.fvdb_sparse.vram_budget_mib", 1)

    for key, allowed in {
        "cleaning": {"enabled", "min_component_area", "min_triangle_area"},
        "hole_filling": {
            "enabled",
            "max_boundary_edges",
            "max_diameter",
            "geometric_fill_max_diameter",
        },
        "smoothing": {"enabled", "backend", "iterations", "lambda", "mu", "preserve_boundary"},
        "plane_flattening": {
            "floor",
            "floor_mode",
            "stairs",
            "stairs_mode",
            "walls",
            "ceiling",
            "semantic",
        },
        "simplification": {
            "enabled",
            "mode",
            "target_face_ratio",
            "target_face_count",
            "preserve_border",
            "partitioned",
            "tolerance",
        },
        "appearance": {"color_srgb"},
    }.items():
        _expect_mapping(mesh.get(key), f"mesh_postprocess.{key}", allowed)
    for key in ("cleaning", "hole_filling", "smoothing", "simplification"):
        _boolean(mesh[key].get("enabled"), f"mesh_postprocess.{key}.enabled")
    smoothing = mesh["smoothing"]
    backend_setting = smoothing.setdefault("backend", "auto")
    if not isinstance(backend_setting, str) or backend_setting not in {"auto", "cpu", "cuda"}:
        raise ValueError("smoothing.backend must be auto, cpu, or cuda")
    _boolean(smoothing.setdefault("preserve_boundary", True), "smoothing.preserve_boundary")
    if backend == "shared_grid":
        tile_simplification = reconstruction.get("tile_simplification", {})
        if tile_simplification.get("enabled", False):
            raise ValueError("tsdf.backend shared_grid does not support tile simplification")
        if mesh["hole_filling"].get("enabled"):
            raise ValueError("tsdf.backend shared_grid does not support hole_filling")
        if smoothing["enabled"] and not smoothing["preserve_boundary"]:
            raise ValueError(
                "tsdf.backend shared_grid requires smoothing.preserve_boundary when smoothing"
            )
    cleaning = mesh["cleaning"]
    _finite_number(cleaning.get("min_component_area"), "cleaning.min_component_area", 0)
    _finite_number(cleaning.setdefault("min_triangle_area", 0.0), "cleaning.min_triangle_area", 0)
    holes = mesh["hole_filling"]
    _integer(holes.setdefault("max_boundary_edges", 32), "hole_filling.max_boundary_edges", 3)
    _finite_number(
        holes.get("max_diameter"), "hole_filling.max_diameter", 0, minimum_inclusive=False
    )
    _finite_number(
        holes.get("geometric_fill_max_diameter", 0), "hole_filling.geometric_fill_max_diameter", 0
    )
    _integer(smoothing.get("iterations"), "smoothing.iterations", 1)
    lam = _finite_number(
        smoothing.setdefault("lambda", 0.5),
        "smoothing.lambda",
        0,
        minimum_inclusive=False,
        maximum=1,
        maximum_inclusive=False,
    )
    _finite_number(
        smoothing.setdefault("mu", -0.53), "smoothing.mu", -1, maximum=-lam, maximum_inclusive=False
    )
    simplification = mesh["simplification"]
    mode = simplification.setdefault("mode", "ratio")
    if not isinstance(mode, str) or mode not in {"ratio", "tolerance"}:
        raise ValueError("simplification.mode must be ratio or tolerance")
    _boolean(simplification.setdefault("partitioned", True), "simplification.partitioned")
    if "preserve_border" in simplification:
        _boolean(simplification["preserve_border"], "simplification.preserve_border")
    if backend == "shared_grid" and simplification["enabled"]:
        preserve_border = simplification.setdefault("preserve_border", True)
        if not preserve_border:
            raise ValueError("tsdf.backend shared_grid requires simplification.preserve_border")
    _finite_number(
        simplification.get("target_face_ratio"),
        "simplification.target_face_ratio",
        0,
        minimum_inclusive=False,
        maximum=1,
    )
    target_count = simplification.get("target_face_count")
    if target_count is not None:
        _integer(target_count, "simplification.target_face_count", 1)

    from .semantic_decimation import (
        DEFAULT_CLASS_TOLERANCES_M,
        default_tolerance_decimation_settings,
    )

    tol_defaults = default_tolerance_decimation_settings()
    tol_cfg = simplification.setdefault("tolerance", {})
    _expect_mapping(tol_cfg, "mesh_postprocess.simplification.tolerance", set(tol_defaults))
    for key, default_value in tol_defaults.items():
        if key == "class_tolerances_m":
            tol_cfg.setdefault(key, dict(DEFAULT_CLASS_TOLERANCES_M))
        else:
            tol_cfg.setdefault(key, default_value)
    _finite_number(
        tol_cfg["global_max_error_m"],
        "simplification.tolerance.global_max_error_m",
        0.0,
        minimum_inclusive=False,
    )
    class_tols = _expect_mapping(
        tol_cfg["class_tolerances_m"],
        "simplification.tolerance.class_tolerances_m",
        set(DEFAULT_CLASS_TOLERANCES_M),
    )
    for cls_name in DEFAULT_CLASS_TOLERANCES_M:
        if cls_name not in class_tols:
            raise ValueError(f"simplification.tolerance.class_tolerances_m.{cls_name} is required")
        _finite_number(
            class_tols[cls_name],
            f"simplification.tolerance.class_tolerances_m.{cls_name}",
            0.0,
            minimum_inclusive=False,
        )
    _finite_number(
        tol_cfg["feature_angle_degrees"],
        "simplification.tolerance.feature_angle_degrees",
        0.0,
        minimum_inclusive=False,
        maximum=180.0,
    )
    _finite_number(
        tol_cfg["max_normal_deviation_degrees"],
        "simplification.tolerance.max_normal_deviation_degrees",
        0.0,
        minimum_inclusive=False,
        maximum=180.0,
    )
    _finite_number(
        tol_cfg["thin_obstacle_thickness_m"],
        "simplification.tolerance.thin_obstacle_thickness_m",
        0.0,
    )
    _finite_number(
        tol_cfg["min_confidence"],
        "simplification.tolerance.min_confidence",
        0.0,
        maximum=1.0,
    )
    _integer(tol_cfg["min_views"], "simplification.tolerance.min_views", 1)
    _integer(tol_cfg["patch_target_faces"], "simplification.tolerance.patch_target_faces", 100)
    _integer(
        tol_cfg["validation_samples_per_patch"],
        "simplification.tolerance.validation_samples_per_patch",
        64,
    )
    _boolean(
        tol_cfg["check_self_intersections"], "simplification.tolerance.check_self_intersections"
    )
    _boolean(tol_cfg["post_plane_flattening"], "simplification.tolerance.post_plane_flattening")

    remeshing_defaults = {
        "enabled": False,
        "min_edge_length": 0.02,
        "max_edge_length": 0.10,
        "feature_angle_degrees": 45.0,
        "max_displacement": 0.01,
        "max_surface_error": 0.01,
        "max_triangle_growth_ratio": 1.20,
        "iterations": 2,
    }
    remeshing = mesh.setdefault("remeshing", {})
    _expect_mapping(remeshing, "mesh_postprocess.remeshing", set(remeshing_defaults))
    for key, default_value in remeshing_defaults.items():
        remeshing.setdefault(key, default_value)
    _boolean(remeshing["enabled"], "remeshing.enabled")
    min_edge_length = _finite_number(
        remeshing["min_edge_length"], "remeshing.min_edge_length", 0, minimum_inclusive=False
    )
    _finite_number(remeshing["max_edge_length"], "remeshing.max_edge_length", min_edge_length)
    _finite_number(
        remeshing["feature_angle_degrees"],
        "remeshing.feature_angle_degrees",
        0,
        minimum_inclusive=False,
        maximum=180,
    )
    _finite_number(remeshing["max_displacement"], "remeshing.max_displacement", 0)
    _finite_number(remeshing["max_surface_error"], "remeshing.max_surface_error", 0)
    _finite_number(remeshing["max_triangle_growth_ratio"], "remeshing.max_triangle_growth_ratio", 1)
    _integer(remeshing["iterations"], "remeshing.iterations", 1)

    from .local_shrinkwrap import default_local_shrinkwrap_settings

    shrinkwrap_defaults = default_local_shrinkwrap_settings()
    local_shrinkwrap = mesh.setdefault("local_shrinkwrap", {})
    _expect_mapping(
        local_shrinkwrap,
        "mesh_postprocess.local_shrinkwrap",
        set(shrinkwrap_defaults),
    )
    for key, default_value in shrinkwrap_defaults.items():
        if isinstance(default_value, list):
            local_shrinkwrap.setdefault(key, list(default_value))
        else:
            local_shrinkwrap.setdefault(key, default_value)
    for key in (
        "enabled",
        "auto_propose_candidates",
        "remove_internal_faces",
        "protect_structural",
        "conservative_without_evidence",
    ):
        _boolean(local_shrinkwrap[key], f"local_shrinkwrap.{key}")
    if local_shrinkwrap["method"] not in {"occupancy_closing", "local_sdf"}:
        raise ValueError("local_shrinkwrap.method must be occupancy_closing or local_sdf")
    if local_shrinkwrap["sign_rule"] not in {"consensus", "flood_fill", "normal", "raycast"}:
        raise ValueError(
            "local_shrinkwrap.sign_rule must be consensus, flood_fill, normal, or raycast"
        )
    _finite_number(
        local_shrinkwrap["min_sign_agreement"],
        "local_shrinkwrap.min_sign_agreement",
        0.0,
        maximum=1.0,
    )
    if not isinstance(local_shrinkwrap["regions"], list):
        raise ValueError("local_shrinkwrap.regions must be a list")
    for idx, region in enumerate(local_shrinkwrap["regions"]):
        _expect_mapping(region, f"local_shrinkwrap.regions[{idx}]", {"min", "max"})
        rmin = region.get("min")
        rmax = region.get("max")
        if not isinstance(rmin, list) or len(rmin) != 3:
            raise ValueError(f"local_shrinkwrap.regions[{idx}].min must contain [x, y, z]")
        if not isinstance(rmax, list) or len(rmax) != 3:
            raise ValueError(f"local_shrinkwrap.regions[{idx}].max must contain [x, y, z]")
        for axis in range(3):
            lo = _finite_number(
                rmin[axis],
                f"local_shrinkwrap.regions[{idx}].min[{axis}]",
                float("-inf"),
            )
            hi = _finite_number(
                rmax[axis],
                f"local_shrinkwrap.regions[{idx}].max[{axis}]",
                float("-inf"),
            )
            if lo >= hi:
                raise ValueError(
                    f"local_shrinkwrap.regions[{idx}].min[{axis}] must be < max[{axis}]"
                )
    if not isinstance(local_shrinkwrap["component_ids"], list):
        raise ValueError("local_shrinkwrap.component_ids must be a list")
    for idx, cid in enumerate(local_shrinkwrap["component_ids"]):
        _integer(cid, f"local_shrinkwrap.component_ids[{idx}]", 0)
    for key in (
        "voxel_size_scale",
        "max_region_extent",
        "max_displacement",
        "max_surface_error",
        "boundary_weld_tolerance_voxels",
        "max_unverified_opening_diameter",
        "max_candidate_loop_diameter",
    ):
        _finite_number(
            local_shrinkwrap[key],
            f"local_shrinkwrap.{key}",
            0.0,
            minimum_inclusive=False,
        )
    _finite_number(
        local_shrinkwrap["free_space_clearance"],
        "local_shrinkwrap.free_space_clearance",
        0.0,
    )
    _integer(local_shrinkwrap["closing_radius_voxels"], "local_shrinkwrap.closing_radius_voxels", 0)
    _integer(local_shrinkwrap["overlap_voxels"], "local_shrinkwrap.overlap_voxels", 1)
    _integer(local_shrinkwrap["max_active_voxels"], "local_shrinkwrap.max_active_voxels", 64)
    _integer(local_shrinkwrap["max_regions"], "local_shrinkwrap.max_regions", 1)
    _integer(
        local_shrinkwrap["max_candidate_loop_edges"],
        "local_shrinkwrap.max_candidate_loop_edges",
        3,
    )

    from .mesh_validation import default_topology_validation_settings

    topology_defaults = default_topology_validation_settings()
    topology_validation = mesh.setdefault("topology_validation", {})
    _expect_mapping(
        topology_validation,
        "mesh_postprocess.topology_validation",
        set(topology_defaults),
    )
    for key, default_value in topology_defaults.items():
        topology_validation.setdefault(key, default_value)
    for key in (
        "enabled",
        "check_self_intersections",
        "check_t_junctions",
        "repair_non_manifold",
        "repair_t_junctions",
        "repair_self_intersections",
        "repair_winding",
        "merge_coincident_vertices",
        "validate_usd_readback",
    ):
        _boolean(topology_validation[key], f"topology_validation.{key}")
    if topology_validation["mode"] not in {"validate", "repair"}:
        raise ValueError("topology_validation.mode must be validate or repair")
    for key in (
        "vertex_merge_tolerance_voxels",
        "t_junction_tolerance_voxels",
        "small_loop_max_diameter",
    ):
        _finite_number(
            topology_validation[key],
            f"topology_validation.{key}",
            0.0,
            minimum_inclusive=False,
        )
    _finite_number(
        topology_validation["max_t_junction_face_growth_ratio"],
        "topology_validation.max_t_junction_face_growth_ratio",
        0.0,
    )
    _finite_number(
        topology_validation["small_component_max_area"],
        "topology_validation.small_component_max_area",
        0.0,
    )
    _integer(
        topology_validation["small_loop_max_edges"],
        "topology_validation.small_loop_max_edges",
        3,
    )
    _integer(
        topology_validation["chunk_face_budget"],
        "topology_validation.chunk_face_budget",
        1,
    )
    _integer(
        topology_validation["max_reported_locations"],
        "topology_validation.max_reported_locations",
        1,
    )

    color = mesh["appearance"].get("color_srgb")
    if not isinstance(color, list) or len(color) != 3:
        raise ValueError("appearance.color_srgb must contain [red, green, blue]")
    for index, component in enumerate(color):
        _finite_number(component, f"appearance.color_srgb[{index}]", 0, maximum=1)
