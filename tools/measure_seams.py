"""Measure a captured X interface in source units, including reloaded USD geometry."""

import argparse
import json
from pathlib import Path

import numpy as np
import trimesh
from scipy.spatial import cKDTree

from gs_tiled_depth.meshio import load_mesh
from gs_tiled_depth.tile_mesh import _boundary_edges, _seam_normals


def measure(mesh, plane, width, previous=None):
    points = np.asarray(mesh.vertices)
    edges, stats = _boundary_edges(mesh.faces, return_topology=True)
    ends = points[edges]
    band = abs(ends[:, :, 0].mean(axis=1) - plane) <= width
    lengths = np.linalg.norm(ends[:, 1] - ends[:, 0], axis=1)
    stats.update(band_edges=int(band.sum()), band_length=float(lengths[band].sum()))
    epsilon = width * 1e-4
    on_plane = np.all(abs(ends[:, :, 0] - plane) <= epsilon, axis=1)
    stats["interface_edges"] = int(on_plane.sum())
    stats["interface_length"] = float(lengths[on_plane].sum())
    seam_points = points[np.unique(edges[on_plane])]
    tree = cKDTree(seam_points)
    junctions = set()
    for a, b in ends[on_plane]:
        length = np.linalg.norm(b - a)
        if length <= 2 * epsilon:
            continue
        direction = (b - a) / length
        for idx in tree.query_ball_point((a + b) / 2, length / 2):
            delta = seam_points[idx] - a
            along = delta @ direction
            if (
                epsilon < along < length - epsilon
                and np.linalg.norm(delta - along * direction) <= epsilon
            ):
                junctions.add(idx)
    stats["t_junction_vertices"] = len(junctions)
    ids = np.unique(edges[band])
    if len(ids):
        normals = _seam_normals(points, np.asarray(mesh.faces), ids)
        pairs = cKDTree(points[ids]).query_pairs(width / 4, output_type="ndarray")
        stats["opposing_pairs"] = int(
            (np.sum(normals[pairs[:, 0]] * normals[pairs[:, 1]], axis=1) < 0).sum()
        )
    if previous is not None and len(previous):
        distance = cKDTree(points).query(previous)[0]
        stats["vertex_distance_p95"] = float(np.percentile(distance, 95))
    return stats, points[ids]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("plane", type=float)
    args = parser.parse_args()
    report = json.loads((args.root / "report.json").read_text())
    width = report["reconstruction_settings"]["voxel_size"]
    result = {}
    previous = None
    for stage, parts in report["stages"].items():
        meshes = [load_mesh(args.root / p["file"]) for p in parts if p["file"]]
        if meshes:
            result[stage], previous = measure(
                trimesh.util.concatenate(meshes), args.plane, width, previous
            )
        else:
            previous = None
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
