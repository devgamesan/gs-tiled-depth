"""Measure captured Y-up stages in input units and compare with held-out Gaussian views."""

import argparse
import json
from pathlib import Path

import numpy as np
import open3d as o3d
import torch
import trimesh
import yaml
from PIL import Image
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from gs_tiled_depth.meshio import load_mesh, usd_scene_settings
from gs_tiled_depth.plyio import read_gaussian_ply
from gs_tiled_depth.stitched import _render_depth_view, _sigmoid, _transformed_quaternions
from gs_tiled_depth.tile_mesh import _boundary_edges

if __package__:
    from .compare_mesh_quality import _sample_region, _scene_for_mesh, _surface_measurements
else:
    from compare_mesh_quality import _sample_region, _scene_for_mesh, _surface_measurements

SIZE = 256


def cameras(center, radius):
    # All rays use optical-axis depth. Clip both renderers to the same slab.
    k = np.array([[SIZE, 0, SIZE / 2], [0, SIZE, SIZE / 2], [0, 0, 1.0]])
    y, x = np.mgrid[:SIZE, :SIZE] + 0.5
    pixels = np.stack((x, y, np.ones_like(x)), axis=-1)
    for offset in ([1, 0.35, 0.4], [-0.4, 0.45, 1], [0.2, 1, -0.3]):
        forward = -np.array(offset) / np.linalg.norm(offset)
        eye = center - 2 * radius * forward
        right = np.cross(forward, [0, 1, 0])
        right /= np.linalg.norm(right)
        rotation = np.stack([right, np.cross(forward, right), forward])
        view = np.eye(4)
        view[:3, :3] = rotation
        view[:3, 3] = -rotation @ eye
        directions = pixels @ np.linalg.inv(k).T @ rotation
        rays = np.concatenate([eye + radius * directions, directions], axis=-1)
        yield k, view, o3d.core.Tensor(rays.astype(np.float32))


def held_out(report, views, radius, alpha):
    from gsplat import rasterization

    data = read_gaussian_ply(Path(report["input"]))
    if data.source_sha256 != report["input_sha256"]:
        raise ValueError("Gaussian input hash mismatch")

    def gpu(x):
        return torch.as_tensor(np.ascontiguousarray(x), dtype=torch.float32, device="cuda")

    xyz = gpu(data.positions)
    quat = gpu(_transformed_quaternions(data, slice(None), "Z"))
    scales = gpu(np.exp(np.column_stack([data.columns[f"scale_{i}"] for i in range(3)])))
    opacity = gpu(_sigmoid(data.columns["opacity"]))
    result = []
    for k, view, _ in views:
        depth, mask, _ = _render_depth_view(
            rasterization,
            xyz,
            quat,
            scales,
            opacity,
            torch.zeros_like(xyz),
            gpu(view),
            gpu(k[None]),
            SIZE,
            SIZE,
            radius,
            3 * radius,
            "expected",
        )
        result.append(torch.where(mask >= alpha, depth, torch.inf).cpu().numpy())
    return np.stack(result)


def geometry(mesh, center, radius, views):
    points = np.asarray(mesh.vertices)
    faces = np.asarray(mesh.faces)
    boundary, counts = _boundary_edges(faces, return_topology=True)
    endpoints = points[boundary]
    length = np.linalg.norm(endpoints[:, 0] - endpoints[:, 1], axis=1)
    local = np.max(abs(endpoints.mean(axis=1) - center), axis=1) < radius
    edges = mesh.edges
    graph = coo_matrix((np.ones(len(edges), dtype=bool), edges.T), shape=(len(points),) * 2)
    components = connected_components(graph, directed=False, return_labels=False) - int(
        (~mesh.referenced_vertices).sum()
    )
    scene = _scene_for_mesh(mesh)
    depth = np.stack([scene.cast_rays(rays)["t_hit"].numpy() for _, _, rays in views])
    depth = np.where(depth <= 2 * radius, depth + radius, np.inf)
    samples = _sample_region(mesh, 20000)
    stats = dict(
        counts,
        faces=len(faces),
        components=int(components),
        open_length=float(length.sum()),
        feature_open_length=float(length[local].sum()),
    )
    return stats, (scene, samples, depth)


def view_metrics(ref, depth, voxel):
    hit = np.isfinite(depth)
    valid = np.isfinite(ref)
    common = hit & valid
    error = np.abs(np.subtract(depth, ref, where=common, out=np.zeros_like(depth)))

    def ratio(a, b):
        return float(a.sum() / b.sum()) if b.any() else None

    return {
        "iou": ratio(common, hit | valid),
        "coverage": ratio(common & (error <= voxel), valid),
        "depth_p95": float(np.percentile(error[common], 95)) if common.any() else None,
    }


def compare(before, after, voxel):
    result = view_metrics(before[2], after[2], voxel)
    for name, source, target in (("forward", before, after), ("reverse", after, before)):
        distances, _ = _surface_measurements(target[0], *source[1])
        result[name] = np.percentile(distances, [50, 95, 99]).tolist()
    return result


def fixed_settings(report):
    settings = report["reconstruction_settings"].copy()
    settings.pop("tile_simplification", None)
    return settings


def postprocess_changes(name, before, after):
    if name in ("smoothing", "plane_flattening"):
        if not np.array_equal(before.faces, after.faces):
            raise ValueError("Disable plane merging for face correspondence")
        displacement = np.linalg.norm(after.vertices - before.vertices, axis=1)
        valid = before.area_faces > 1e-12
        collapsed = after.area_faces <= 1e-12
        dot = np.einsum("ij,ij->i", before.face_normals, after.face_normals)
        return dict(
            displacement_p95_max=np.percentile(displacement, [95, 100]).tolist(),
            flips=int(np.sum(valid & ~collapsed & (dot <= 0))),
            new_degenerate=int(np.sum(valid & collapsed)),
        )
    if name == "cleaning":
        # Cleaning preserves coordinates. Track discarded connected surfaces by face.
        def face_keys(mesh):
            triangles = np.ascontiguousarray(mesh.triangles)
            return (
                triangles.reshape(-1, 9).view(np.dtype((np.void, 9 * triangles.itemsize))).ravel()
            )

        removed = ~np.isin(face_keys(before), face_keys(after))
        if not removed.any():
            return dict(removed_components=[])
        groups = trimesh.graph.connected_components(
            before.face_adjacency, nodes=np.flatnonzero(removed), min_len=1
        )
        return dict(
            removed_components=[
                dict(
                    area=float(before.area_faces[group].sum()),
                    bounds=np.array(
                        [
                            before.triangles[group].min(axis=(0, 1)),
                            before.triangles[group].max(axis=(0, 1)),
                        ]
                    ).tolist(),
                )
                for group in groups
            ]
        )
    if name == "hole_filling":
        added = slice(len(before.faces), None)
        return dict(
            added_area=float(after.area_faces[added].sum()),
            fill_centers=after.triangles_center[added].tolist(),
        )
    return {}


def analyze(root, center, radius):
    config = yaml.safe_load((root / "baseline/config.yaml").read_text())
    if config["scene"]["up_axis"] != "Y":
        raise ValueError("Expected Y-up input")
    settings = config["pipelines"]["reconstruction"]
    voxel = settings["tsdf"]["voxel_size"]
    if not np.isfinite(center).all() or not np.isfinite(radius) or radius <= 0:
        raise ValueError("Use a finite center and positive radius")
    views = list(cameras(center, radius))
    base = json.loads((root / "baseline/report.json").read_text())
    _, baseline = geometry(load_mesh(root / "baseline/stitched.ply"), center, radius, views)
    reference = held_out(base, views, radius, settings["virtual_depth"]["min_alpha"])
    np.savez(
        root / "views.npz",
        depth=reference,
        center=center,
        radius=radius,
        view=[v[1] for v in views],
        intrinsics=views[0][0],
    )
    reports = sorted(root.glob("*/report.json"))
    for path in reports:
        report = json.loads(path.read_text())
        for key in ("input_sha256", "scene_settings", "virtual_depth_method", "tsdf_settings"):
            if report[key] != base[key]:
                raise ValueError(f"Inconsistent {key} in {path}")
        if fixed_settings(report) != fixed_settings(base):
            raise ValueError(f"Inconsistent reconstruction settings in {path}")
        previous_faces = 0
        previous = None
        previous_mesh = None
        metrics = {}
        for name, parts in report["stages"].items():
            meshes = [load_mesh(path.parent / p["file"]) for p in parts if p["file"]]
            if not meshes:
                metrics[name] = {"faces": 0}
                previous = None
                continue
            mesh = trimesh.util.concatenate(meshes)
            stats, current = geometry(mesh, center, radius, views)
            stats["held_out"] = view_metrics(reference, current[2], voxel)
            stats["views"] = [
                view_metrics(a, b, voxel) for a, b in zip(reference, current[2], strict=True)
            ]
            if previous is not None:
                stats.update(postprocess_changes(name, previous_mesh, mesh))
                if name == "export":
                    scene = usd_scene_settings(path.parent / parts[0]["file"])
                    if scene != report["scene_settings"] or not np.array_equal(
                        previous_mesh.faces, mesh.faces
                    ):
                        raise ValueError("USD scene or face mismatch")
                    ids = np.linspace(
                        0, len(mesh.vertices) - 1, min(4096, len(mesh.vertices)), dtype=int
                    )
                    error = np.abs(mesh.vertices[ids] - previous_mesh.vertices[ids]).max()
                    bounds_error = np.abs(mesh.bounds - previous_mesh.bounds).max()
                    tolerance = (
                        2 * np.finfo(np.float32).eps * max(1.0, np.abs(previous_mesh.bounds).max())
                    )
                    if max(error, bounds_error) > tolerance:
                        raise ValueError("USD world coordinates differ from final stage")
                    stats.update(
                        scene=scene,
                        bounds=mesh.bounds.tolist(),
                        sample_error=float(error),
                        bounds_error=float(bounds_error),
                    )
                stats["previous"] = compare(previous, current, voxel)
                stats["retention"] = stats["faces"] / previous_faces
            stats["baseline"] = compare(baseline, current, voxel)
            metrics[name] = stats
            previous_mesh = mesh
            previous = current
            previous_faces = stats["faces"]
            # Red is missing, cyan is extra. Depth disagreement is yellow.
            a = np.isfinite(reference)
            b = np.isfinite(current[2])
            rgb = np.stack([a, b, b], axis=-1).astype(np.uint8) * 255
            common = a & b
            delta = np.zeros_like(reference)
            np.subtract(reference, current[2], where=common, out=delta)
            rgb[abs(delta) > voxel] = [255, 200, 0]
            Image.fromarray(np.hstack(rgb)).save(path.parent / f"{name}.png")
        (path.parent / "metrics.json").write_text(json.dumps(metrics, indent=2, allow_nan=False))
        print(f"Measured {path.parent.name}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--center", type=float, nargs=3, required=True)
    parser.add_argument("--radius", type=float, required=True)
    args = parser.parse_args()
    analyze(args.root, np.array(args.center), args.radius)
