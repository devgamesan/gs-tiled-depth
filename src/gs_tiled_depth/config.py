"""YAML configuration loading and validation."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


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


SAMPLE_DEFAULTS: dict[str, Any] = {
    "scene": {"up_axis": "Y", "meters_per_unit": 1.0},
    "pipelines": {
        "reconstruction": {
            "floater_removal": {
                "enabled": False,
                "low_opacity_enabled": True,
                "isolated_scale_enabled": True,
                "opacity_max": 0.1,
                "neighbor_radius_voxels": 3.0,
                "min_neighbors": 3,
                "isolated_scale_threshold_voxels": 4.0,
                "isolated_scale_neighbor_radius_voxels": 12.0,
                "isolated_scale_min_neighbors": 1,
            },
            "gaussian_thinning": {
                "enabled": False,
                "cell_size_voxels": 1.0,
                "max_per_cell": 8,
                "priority": "opacity",
            },
            "tiling": {
                "mode": "2d",
                "tile_size": 10.0,
                "overlap": 1.0,
                "vertical_tile_size": 5.0,
                "vertical_overlap": 1.0,
                "vertical_grid_origin": 0.0,
                "support_sigma": 3.0,
                "grid_anchor_center": None,
                "grid_anchor_size": None,
                "weld_match_tolerance_voxels": 0.25,
                "seam_plane_tolerance_voxels": 0.0001,
            },
            "virtual_depth": {
                "views": 16,
                "resolution": [768, 768],
                "vertical_fov_degrees": 60.0,
                "elevation_degrees": [15.0, 35.0, 55.0, 75.0],
                "camera_margin": 1.35,
                "clip_radius_factor": 1.15,
                "min_alpha": 0.5,
            },
            "tsdf": {
                "voxel_size": 0.0390625,
                "truncation_voxels": 4.0,
                "min_observations": 1,
            },
            "voxel_filter": {
                "enabled": False,
                "sigma_voxels": 0.65,
                "radius_voxels": 2,
            },
        },
        "mesh_postprocess": {
            "cleaning": {
                "enabled": False,
                "min_component_area": 0.0,
                "min_triangle_area": 0.0,
            },
            "hole_filling": {
                "enabled": False,
                "max_boundary_edges": 64,
                "max_diameter": 0.2,
            },
            "smoothing": {
                "enabled": False,
                "iterations": 5,
                "lambda": 0.5,
                "mu": -0.53,
                "preserve_boundary": True,
            },
            "simplification": {
                "enabled": False,
                "target_face_ratio": 0.5,
                "target_face_count": None,
            },
            "appearance": {"color_srgb": [0.72, 0.72, 0.72]},
        },
    },
}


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


def _validate(config: dict[str, Any]) -> None:
    root = _expect_mapping(config, "config", {"scene", "pipelines"})
    scene = _expect_mapping(root.get("scene"), "scene", {"up_axis", "meters_per_unit"})
    if scene.get("up_axis") not in {"Y", "Z"}:
        raise ValueError("scene.up_axis must be Y or Z")
    _finite_number(
        scene.get("meters_per_unit"), "scene.meters_per_unit", 0.0, minimum_inclusive=False
    )

    pipelines = _expect_mapping(
        root.get("pipelines"), "pipelines", {"reconstruction", "mesh_postprocess"}
    )
    reconstruction = _expect_mapping(
        pipelines.get("reconstruction"),
        "pipelines.reconstruction",
        {
            "floater_removal",
            "gaussian_thinning",
            "tiling",
            "virtual_depth",
            "tsdf",
            "voxel_filter",
        },
    )
    mesh = _expect_mapping(
        pipelines.get("mesh_postprocess"),
        "pipelines.mesh_postprocess",
        {"cleaning", "hole_filling", "smoothing", "simplification", "appearance"},
    )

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
    thinning = _expect_mapping(
        reconstruction.get("gaussian_thinning"),
        "gaussian_thinning",
        {"enabled", "cell_size_voxels", "max_per_cell", "priority"},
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
            "support_sigma",
            "grid_anchor_center",
            "grid_anchor_size",
            "weld_match_tolerance_voxels",
            "seam_plane_tolerance_voxels",
        },
    )
    depth = _expect_mapping(
        reconstruction.get("virtual_depth"),
        "virtual_depth",
        {
            "views",
            "resolution",
            "vertical_fov_degrees",
            "elevation_degrees",
            "camera_margin",
            "clip_radius_factor",
            "min_alpha",
        },
    )
    tsdf = _expect_mapping(
        reconstruction.get("tsdf"), "tsdf", {"voxel_size", "truncation_voxels", "min_observations"}
    )
    voxel = _expect_mapping(
        reconstruction.get("voxel_filter"),
        "voxel_filter",
        {"enabled", "sigma_voxels", "radius_voxels"},
    )

    for section in (floater, thinning, voxel):
        _boolean(section.get("enabled"), "enabled")
    _boolean(floater.get("low_opacity_enabled", True), "floater_removal.low_opacity_enabled")
    _boolean(floater.get("isolated_scale_enabled", True), "floater_removal.isolated_scale_enabled")
    _finite_number(floater.get("opacity_max"), "floater_removal.opacity_max", 0, maximum=1)
    _finite_number(
        floater.get("neighbor_radius_voxels"),
        "floater_removal.neighbor_radius_voxels",
        0,
        minimum_inclusive=False,
    )
    _integer(floater.get("min_neighbors"), "floater_removal.min_neighbors", 1)
    _finite_number(
        floater.get("isolated_scale_threshold_voxels", 4.0),
        "floater_removal.isolated_scale_threshold_voxels",
        0,
        minimum_inclusive=False,
    )
    _finite_number(
        floater.get("isolated_scale_neighbor_radius_voxels", 12.0),
        "floater_removal.isolated_scale_neighbor_radius_voxels",
        0,
        minimum_inclusive=False,
    )
    _integer(
        floater.get("isolated_scale_min_neighbors", 1),
        "floater_removal.isolated_scale_min_neighbors",
        1,
    )
    _finite_number(
        thinning.get("cell_size_voxels"),
        "gaussian_thinning.cell_size_voxels",
        0,
        minimum_inclusive=False,
    )
    _integer(thinning.get("max_per_cell"), "gaussian_thinning.max_per_cell", 1)
    if thinning.get("priority") not in {"opacity", "opacity_scale_volume"}:
        raise ValueError("gaussian_thinning.priority must be opacity or opacity_scale_volume")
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
    _finite_number(tiling.get("vertical_overlap", 0.0), "tiling.vertical_overlap", 0)
    _finite_number(
        tiling.get("vertical_grid_origin", 0.0),
        "tiling.vertical_grid_origin",
        -float("inf"),
    )
    _finite_number(tiling.get("support_sigma"), "tiling.support_sigma", 0, minimum_inclusive=False)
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
        tiling.get("weld_match_tolerance_voxels", 0.25),
        "tiling.weld_match_tolerance_voxels",
        0,
        minimum_inclusive=False,
    )
    _finite_number(
        tiling.get("seam_plane_tolerance_voxels", 0.0001),
        "tiling.seam_plane_tolerance_voxels",
        0,
        minimum_inclusive=False,
    )
    views = _integer(depth.get("views"), "virtual_depth.views", 4)
    resolution = depth.get("resolution")
    if not isinstance(resolution, list) or len(resolution) != 2:
        raise ValueError("virtual_depth.resolution must contain [width, height]")
    _integer(resolution[0], "virtual_depth.resolution[0]", 32)
    _integer(resolution[1], "virtual_depth.resolution[1]", 32)
    _finite_number(
        depth.get("vertical_fov_degrees"),
        "virtual_depth.vertical_fov_degrees",
        0,
        minimum_inclusive=False,
        maximum=179,
        maximum_inclusive=False,
    )
    elevations = depth.get("elevation_degrees")
    if (
        not isinstance(elevations, list)
        or not elevations
        or len(set(elevations)) != len(elevations)
    ):
        raise ValueError(
            "virtual_depth.elevation_degrees must be a nonempty list without duplicates"
        )
    if views < len(elevations):
        raise ValueError("virtual_depth.views must be at least the number of elevations")
    for index, elevation in enumerate(elevations):
        _finite_number(
            elevation,
            f"virtual_depth.elevation_degrees[{index}]",
            -90,
            minimum_inclusive=False,
            maximum=90,
            maximum_inclusive=False,
        )
    _finite_number(depth.get("camera_margin"), "virtual_depth.camera_margin", 1)
    _finite_number(
        depth.get("clip_radius_factor", 1.15),
        "virtual_depth.clip_radius_factor",
        0,
        minimum_inclusive=False,
    )
    _finite_number(depth.get("min_alpha"), "virtual_depth.min_alpha", 0, maximum=1)
    _finite_number(tsdf.get("voxel_size"), "tsdf.voxel_size", 0, minimum_inclusive=False)
    _finite_number(
        tsdf.get("truncation_voxels"), "tsdf.truncation_voxels", 0, minimum_inclusive=False
    )
    _integer(tsdf.get("min_observations"), "tsdf.min_observations", 1)
    _finite_number(
        voxel.get("sigma_voxels"), "voxel_filter.sigma_voxels", 0, minimum_inclusive=False
    )
    _integer(voxel.get("radius_voxels"), "voxel_filter.radius_voxels", 1)

    for key, allowed in {
        "cleaning": {"enabled", "min_component_area", "min_triangle_area"},
        "hole_filling": {"enabled", "max_boundary_edges", "max_diameter"},
        "smoothing": {"enabled", "iterations", "lambda", "mu", "preserve_boundary"},
        "simplification": {"enabled", "target_face_ratio", "target_face_count"},
        "appearance": {"color_srgb"},
    }.items():
        _expect_mapping(mesh.get(key), f"mesh_postprocess.{key}", allowed)
    for key in ("cleaning", "hole_filling", "smoothing", "simplification"):
        _boolean(mesh[key].get("enabled"), f"mesh_postprocess.{key}.enabled")
    cleaning = mesh["cleaning"]
    _finite_number(cleaning.get("min_component_area"), "cleaning.min_component_area", 0)
    _finite_number(cleaning.get("min_triangle_area"), "cleaning.min_triangle_area", 0)
    holes = mesh["hole_filling"]
    _integer(holes.get("max_boundary_edges"), "hole_filling.max_boundary_edges", 3)
    _finite_number(
        holes.get("max_diameter"), "hole_filling.max_diameter", 0, minimum_inclusive=False
    )
    smoothing = mesh["smoothing"]
    _integer(smoothing.get("iterations"), "smoothing.iterations", 1)
    lam = _finite_number(
        smoothing.get("lambda"),
        "smoothing.lambda",
        0,
        minimum_inclusive=False,
        maximum=1,
        maximum_inclusive=False,
    )
    _finite_number(smoothing.get("mu"), "smoothing.mu", -1, maximum=-lam, maximum_inclusive=False)
    _boolean(smoothing.get("preserve_boundary"), "smoothing.preserve_boundary")
    simplification = mesh["simplification"]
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
    color = mesh["appearance"].get("color_srgb")
    if not isinstance(color, list) or len(color) != 3:
        raise ValueError("appearance.color_srgb must contain [red, green, blue]")
    for index, component in enumerate(color):
        _finite_number(component, f"appearance.color_srgb[{index}]", 0, maximum=1)


def sample_config_path() -> Path:
    packaged_sample = Path(__file__).with_name("pipeline_config.sample.en.yaml")
    if packaged_sample.is_file():
        return packaged_sample
    return Path(__file__).parents[2] / "pipeline_config.sample.en.yaml"
