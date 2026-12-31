"""Coarse semantic class constants and label-mapping helpers."""

from __future__ import annotations

import re

import numpy as np

CLASS_NAMES = ("unknown", "floor_ground", "wall_ceiling", "stairs", "obstacle")
UNKNOWN_ID = 0
FLOOR_ID = 1
WALL_ID = 2
STAIRS_ID = 3
OBSTACLE_ID = 4

_UNKNOWN_TOKENS = {"sky", "water", "sea", "river", "lake", "waterfall", "clouds", "fog", "void"}
_STAIRS_TOKENS = {"stairs", "stairway", "staircase", "step", "steps", "escalator"}
_FLOOR_EXACT_OR_TOKENS = {
    "floor",
    "flooring",
    "road",
    "route",
    "pavement",
    "sidewalk",
    "dirt",
    "ground",
    "earth",
    "grass",
    "gravel",
    "playingfield",
    "rug",
    "carpet",
    "mat",
    "path",
    "runway",
    "sand",
    "field",
    "snow",
    "land",
    "floor-wood",
    "floor-other-merged",
    "pavement-merged",
    "dirt-merged",
    "grass-merged",
    "rug-merged",
    "platform",
    "court",
    "railroad",
}
_FLOOR_EXCLUDE = {"lamp", "mirror", "flower", "pot", "door", "matress", "mattress", "clock", "vase"}
_WALL_TOKENS = {
    "wall",
    "ceiling",
    "building",
    "house",
    "roof",
    "bridge",
    "fence",
    "railing",
    "banister",
    "column",
    "pillar",
    "window",
    "windowpane",
    "door",
    "skyscraper",
    "hovel",
    "tower",
    "booth",
    "awning",
    "curtain",
    "blind",
    "glass",
    "mirror",
    "gate",
    "arch",
    "cabinet",
    "wardrobe",
    "partition",
    "wall-brick",
    "wall-stone",
    "wall-tile",
    "wall-wood",
    "wall-other-merged",
    "ceiling-merged",
    "building-other-merged",
    "fence-merged",
}


def map_label_to_coarse(label: str) -> int:
    """Map a fine COCO Panoptic or ADE20K class label to a coarse collision class."""
    normalized = label.strip().lower()
    aliases = [part.strip() for part in normalized.split(",")]
    for alias in aliases:
        tokens = set(re.split(r"[\s\-_/]+", alias))
        if alias in _UNKNOWN_TOKENS or tokens & _UNKNOWN_TOKENS:
            if (
                alias in _UNKNOWN_TOKENS
                or ("water" in tokens and "can" not in tokens and "bottle" not in tokens)
                or "sky" in tokens
            ):
                return UNKNOWN_ID
        if alias in _STAIRS_TOKENS or tokens & _STAIRS_TOKENS:
            if "door" not in tokens:
                return STAIRS_ID
    for alias in aliases:
        tokens = set(re.split(r"[\s\-_/]+", alias))
        if alias in _FLOOR_EXACT_OR_TOKENS:
            return FLOOR_ID
        if (tokens & _FLOOR_EXACT_OR_TOKENS) and not (tokens & _FLOOR_EXCLUDE):
            if (
                "floor" in tokens
                or "road" in tokens
                or "sidewalk" in tokens
                or "pavement" in tokens
            ):
                return FLOOR_ID
            if (
                "dirt" in tokens
                or "grass" in tokens
                or "gravel" in tokens
                or "rug" in tokens
                or "carpet" in tokens
            ):
                return FLOOR_ID
            if "ground" in tokens and "playground" not in tokens:
                return FLOOR_ID
            if "earth" in tokens and "earthenware" not in tokens:
                return FLOOR_ID
            if "sand" in tokens and "sandwich" not in tokens:
                return FLOOR_ID
            if "path" in tokens or "runway" in tokens or "field" in tokens:
                return FLOOR_ID
    for alias in aliases:
        tokens = set(re.split(r"[\s\-_/]+", alias))
        if alias in _WALL_TOKENS or tokens & {
            "wall",
            "ceiling",
            "building",
            "house",
            "roof",
            "bridge",
            "fence",
            "railing",
            "column",
            "pillar",
            "window",
            "windowpane",
            "door",
            "skyscraper",
            "tower",
            "curtain",
            "blind",
        }:
            if tokens & {
                "cabinet",
                "wardrobe",
                "shelf",
                "bookcase",
                "desk",
                "table",
                "chair",
                "bed",
                "sofa",
                "counter",
            }:
                return OBSTACLE_ID
            return WALL_ID
    return OBSTACLE_ID


def build_coarse_mapping(id2label: dict[int, str]) -> tuple[np.ndarray, dict[str, list[str]]]:
    """Build a lookup table mapping fine model class IDs to coarse class IDs."""
    num_classes = max(int(k) for k in id2label) + 1
    lut = np.full(num_classes, UNKNOWN_ID, dtype=np.int32)
    grouped: dict[str, list[str]] = {name: [] for name in CLASS_NAMES}
    for idx, label in sorted((int(k), v) for k, v in id2label.items()):
        coarse = map_label_to_coarse(label)
        lut[idx] = coarse
        grouped[CLASS_NAMES[coarse]].append(f"{idx}:{label}")
    return lut, grouped
