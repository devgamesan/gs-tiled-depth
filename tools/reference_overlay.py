"""Reopen a Y-up collision mesh and project source-space probes onto fixed views."""

import argparse
import json
import os
from itertools import product
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from pxr import Usd, UsdGeom

from gs_tiled_depth.meshio import load_mesh, usd_scene_settings

COLORS = {
    "occupied": (255, 89, 69),
    "free": (49, 226, 150),
    "unknown": (255, 202, 68),
    "path": (90, 177, 255),
}


def bounds(values):
    box = np.asarray(values, dtype=float)
    if box.shape != (2, 3) or not np.isfinite(box).all() or not (box[1] > box[0]).all():
        raise ValueError("Expected finite, strictly ordered XYZ bounds")
    return box


def annotations(data):
    corners = np.array(list(product([0, 1], repeat=3)))
    edges = [(i, i ^ bit) for i in range(8) for bit in (1, 2, 4) if not i & bit]
    for region in data["regions"]:
        low, high = bounds(region["bounds"])
        if region["label"] not in ("occupied", "free", "unknown"):
            raise ValueError("Invalid region label")
        yield region["id"], region["label"], (low + corners * (high - low))[edges]
    for path in data["paths"]:
        points = np.asarray(path["points"], dtype=float)
        if (
            points.ndim != 2
            or points.shape[1] != 3
            or len(points) < 2
            or not np.isfinite(points).all()
            or np.any(np.all(np.diff(points, axis=0) == 0, axis=1))
        ):
            raise ValueError("Expected at least two finite XYZ points with nonzero segments")
        yield path["id"], "path", points[None, :, :]


def preview(mesh, lines, target):
    # Keep the framing identical across candidates, even for missing surfaces.
    points = np.concatenate([segments.reshape(-1, 3) for _, _, segments in lines])
    center = (points.min(axis=0) + points.max(axis=0)) / 2
    span = np.ptp(points, axis=0).max() * 1.2
    size = 540
    image = Image.new("RGB", (3 * size, size + 38), "#101721")
    vertices = np.asarray(mesh.vertices)
    faces = mesh.faces[
        np.all(np.abs(vertices[mesh.faces].mean(axis=1) - center) <= span / 2, axis=1)
    ]
    for panel, (a, b) in enumerate(((0, 2), (0, 1), (2, 1))):
        view = Image.new("RGB", (size, size), "#101721")
        draw = ImageDraw.Draw(view)

        def project(xyz, a=a, b=b):
            return ((xyz - center)[..., [a, b]] * [1, -1] / span + 0.5) * size

        for triangle in project(vertices)[faces].tolist():
            draw.polygon(list(map(tuple, triangle)), outline="#637587")
        for _, label, segments in lines:
            for segment in project(segments).tolist():
                draw.line(list(map(tuple, segment)), fill=COLORS[label], width=2)
        draw.text((12, 10), f"+{'XYZ'[a]} right   +{'XYZ'[b]} up   {span:.3f} u", fill="white")
        image.paste(view, (panel * size, 0))
    draw = ImageDraw.Draw(image)
    for i, (name, color) in enumerate(COLORS.items()):
        draw.text((20 + 130 * i, size + 10), name, fill=color)
    image.save(target)


def overlay(data, source, target):
    if source.suffix != ".usdc" or target.suffix != ".usda":
        raise ValueError("Expected a USDC input and a USDA output")
    if usd_scene_settings(source) != {"up_axis": "Y", "meters_per_unit": 1.0}:
        raise ValueError("Expected Y-up mesh with metersPerUnit 1")
    mesh = load_mesh(source)
    bounds(data["bounds"])
    lines = list(annotations(data))
    if not lines or len({name for name, _, _ in lines}) != len(lines):
        raise ValueError("Provide annotations with unique IDs")
    stage = Usd.Stage.CreateNew(str(target))
    UsdGeom.SetStageUpAxis(stage, "Y")
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    stage.GetRootLayer().subLayerPaths.append(os.path.relpath(source, target.parent))
    for index, (name, label, segments) in enumerate(lines):
        curve = UsdGeom.BasisCurves.Define(stage, f"/Probes/Item_{index}")
        curve.GetPrim().SetDisplayName(name)
        curve.CreateTypeAttr("linear")
        curve.CreateCurveVertexCountsAttr([segments.shape[1]] * len(segments))
        curve.CreatePointsAttr(segments.reshape(-1, 3).tolist())
        curve.CreateWidthsAttr([0.005])
        curve.SetWidthsInterpolation("constant")
        curve.CreateDisplayColorAttr([(np.array(COLORS[label]) / 255).tolist()])
    stage.GetRootLayer().Save()
    del curve, stage
    reopened = load_mesh(target)
    if not np.array_equal(reopened.faces, mesh.faces) or not np.array_equal(
        reopened.vertices, mesh.vertices
    ):
        raise ValueError("Mesh changed after composing the overlay")
    stage = Usd.Stage.Open(str(target))
    verified = []
    for index, (name, label, segments) in enumerate(lines):
        curve = UsdGeom.BasisCurves.Get(stage, f"/Probes/Item_{index}")
        points = np.asarray(curve.GetPointsAttr().Get()).reshape(segments.shape)
        tolerance = 2 * np.finfo(np.float32).eps * max(1, np.abs(segments).max())
        if np.max(np.abs(points - segments)) > tolerance:
            raise ValueError(f"Overlay round trip failed for {name}")
        verified.append((name, label, points))
    preview(reopened, verified, target.with_suffix(".png"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("annotations", type=Path)
    parser.add_argument("mesh", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    overlay(json.loads(args.annotations.read_text()), args.mesh, args.output)
