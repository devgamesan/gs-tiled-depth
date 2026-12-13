"""Probe #120 occupied and free regions and paths on fixed captures."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import open3d as o3d
from scipy import ndimage

from gs_tiled_depth.meshio import load_mesh, usd_scene_settings

if __package__:
    from .compare_mesh_quality import _scene_for_mesh, _sweep_clearance
    from .measure_surfaces import STEP, contrast, support
    from .reference_overlay import annotations, bounds
else:
    from compare_mesh_quality import _scene_for_mesh, _sweep_clearance
    from measure_surfaces import STEP, contrast, support
    from reference_overlay import annotations, bounds

SCENES = ("tucson", "trogir", "muggia")
FILES = ("stitched.ply", "mesh.usdc")
VOXEL = 0.05
LENGTH = 2 * float(np.finfo(np.float32).eps) * 80
COUNT = 1
# Muggia annotates one probe per annotated level instead of per region id.
LEVEL_REGIONS = ("lower_approach", *(f"tread_{i}" for i in range(1, 11)), "upper_landing")


def probe_band(ref, scene, region_id):
    """Frozen probe path Y interval for an occupied region."""
    name = f"{region_id}-probe"
    if scene == "muggia":
        name = f"level_{LEVEL_REGIONS.index(region_id)}_probe"
    points = np.asarray(next(p["points"] for p in ref["paths"] if p["id"] == name), float)
    return sorted(point[1] for point in points)


def cells(lo, hi):
    # Whole cells, centered in the frozen annotation, for free-space columns.
    size = np.floor((hi - lo)[[0, 2]] / STEP).astype(int)
    origin = ((hi + lo)[[0, 2]] - size * STEP) / 2
    x, z = np.meshgrid(
        *(a + (np.arange(n) + 0.5) * STEP for a, n in zip(origin, size, strict=True))
    )
    return x, z


def column_probe(mesh, x, z, low, high):
    if not x.size:
        return np.zeros(x.shape), np.full(x.shape, -1, int)
    rays = np.zeros((*x.shape, 6), np.float32)
    rays[..., 0], rays[..., 1], rays[..., 2], rays[..., 4] = x, high, z, -1
    result = _scene_for_mesh(mesh).cast_rays(o3d.core.Tensor(rays))
    depth = result["t_hit"].numpy().astype(float)
    y = high - depth
    inside = np.isfinite(y) & (y >= low)
    y[~inside] = np.nan
    faces = np.where(inside, result["primitive_ids"].numpy().astype(int), -1)
    return y, faces


def segment_hit(scene, start, end):
    origin = np.asarray(start, dtype=np.float32)
    offset = np.asarray(end, dtype=np.float32) - origin
    length = float(np.linalg.norm(offset))
    if length == 0:
        raise ValueError("Expected a nonzero probe segment")
    direction = offset / length
    rays = np.concatenate((origin, direction)).reshape(1, 6)
    result = scene.cast_rays(o3d.core.Tensor(rays))
    depth = float(result["t_hit"].numpy()[0])
    if not math.isfinite(depth) or depth > length:
        return None, None
    return depth, int(result["primitive_ids"].numpy()[0])


def face_components(mesh):
    import trimesh

    labels = np.full(len(mesh.faces), -1, int)
    groups = trimesh.graph.connected_components(
        mesh.face_adjacency, nodes=np.arange(len(mesh.faces)), min_len=1
    )
    for index, group in enumerate(groups):
        labels[np.asarray(group, int)] = index
    return labels


def component_box(mesh, labels, index):
    faces = np.flatnonzero(labels == index)
    vertices = np.asarray(mesh.vertices)[np.unique(np.asarray(mesh.faces)[faces])]
    return np.vstack((vertices.min(axis=0), vertices.max(axis=0)))


def classify(aabb, box):
    inside = (aabb[0] >= box[0]).all() and (aabb[1] <= box[1]).all()
    return "debris" if inside else "obstacle"


def occupied_metrics(y, observed, low, high):
    if not observed.any():
        return dict(
            hits=None,
            misses=None,
            retention=None,
            box_hits=None,
            gap_area=None,
            gap_clusters=None,
            max_gap_area=None,
        )
    hit_mask = observed & np.isfinite(y)
    misses = observed & ~np.isfinite(y)
    hits = int(hit_mask.sum())
    labels, clusters = ndimage.label(misses)
    areas = np.bincount(labels.ravel())[1:] * STEP**2 if clusters else np.array([])
    return dict(
        hits=hits,
        misses=int(misses.sum()),
        retention=hits / int(observed.sum()),
        box_hits=int((hit_mask & (y >= low) & (y <= high)).sum()),
        gap_area=float(misses.sum() * STEP**2),
        gap_clusters=int(clusters),
        max_gap_area=float(areas.max()) if clusters else 0.0,
    )


def free_metrics(y, faces, box, mesh):
    probes = int(y.size)
    hit_mask = np.isfinite(y)
    false_hits = int(hit_mask.sum())
    debris = obstacle = debris_components = 0
    if false_hits:
        labels = face_components(mesh)
        unique_faces, counts = np.unique(faces[hit_mask], return_counts=True)
        kinds = [classify(component_box(mesh, labels, labels[face]), box) for face in unique_faces]
        debris = int(sum(c for c, kind in zip(counts, kinds, strict=True) if kind == "debris"))
        obstacle = false_hits - debris
        debris_components = len(
            {labels[f] for f, kind in zip(unique_faces, kinds, strict=True) if kind == "debris"}
        )
    return dict(
        probes=probes,
        false_hits=false_hits,
        false_hit_rate=false_hits / probes if probes else None,
        debris_hits=debris,
        obstacle_hits=obstacle,
        debris_components=debris_components,
    )


def path_metrics(mesh, points, expected):
    if expected not in ("hit", "clear"):
        raise ValueError(f"Invalid expected outcome {expected}")
    points = np.asarray(points, dtype=float)
    scene = _scene_for_mesh(mesh)
    box = np.vstack((points.min(axis=0), points.max(axis=0)))
    segments = len(points) - 1
    hits = 0
    kinds = []
    clearances = []
    labels = None
    for start, end in zip(points[:-1], points[1:], strict=True):
        depth, face = segment_hit(scene, start, end)
        if expected == "clear":
            clearances.append(_sweep_clearance(scene, start, end, VOXEL))
            if depth is None:
                continue
            hits += 1
            if labels is None:
                labels = face_components(mesh)
            kinds.append(classify(component_box(mesh, labels, labels[face]), box))
        elif depth is not None:
            hits += 1
    if expected == "clear":
        min_clearance = min(clearances) if clearances else None
        return dict(
            segments=segments,
            hits=hits,
            missed=0,
            false_hits=hits,
            debris_hits=kinds.count("debris"),
            obstacle_hits=kinds.count("obstacle"),
            min_clearance=min_clearance,
            blocked=hits > 0 or (min_clearance is not None and min_clearance <= 0),
        )
    return dict(
        segments=segments,
        hits=hits,
        missed=segments - hits,
        false_hits=0,
        debris_hits=0,
        obstacle_hits=0,
        min_clearance=None,
        blocked=None,
    )


def validate(root, ref):
    report = json.loads((root / "report.json").read_text())
    if sorted(t["tile"] for t in report["tiles"]) != sorted(ref["tiles"]):
        raise ValueError(f"Tile mismatch in {root}")
    if report["input_sha256"] != ref["input_sha256"] or usd_scene_settings(root / FILES[1]) != {
        "up_axis": "Y",
        "meters_per_unit": 1.0,
    }:
        raise ValueError(f"Input or frame mismatch in {root}")
    meshes = [load_mesh(root / name) for name in FILES]
    stages = [
        entry["file"]
        for key, entries in report["stages"].items()
        if key != "export"
        for entry in entries
        if entry["file"]
    ]
    final = load_mesh(root / stages[-1])
    if (
        not np.array_equal(final.faces, meshes[1].faces)
        or final.vertices.shape != meshes[1].vertices.shape
    ):
        raise ValueError(f"Topology mismatch in {root}")
    error = float(np.max(np.abs(final.vertices - meshes[1].vertices)))
    if not np.isfinite(error) or error > 2 * np.finfo(np.float32).eps * max(
        1, np.abs(final.bounds).max()
    ):
        raise ValueError(f"Export error in {root}")
    return report["commit"], report["config_sha256"], error, meshes


def measure(root, scene, views_path):
    ref = json.loads((Path(__file__).parent / "references" / f"{scene}.json").read_text())
    if hashlib.sha256(views_path.read_bytes()).hexdigest() != ref["views"]["sha256"]:
        raise ValueError(f"Expected frozen #120 views for {scene}")
    list(annotations(ref))  # Validate labels, bounds and paths.
    probes = {}
    with np.load(views_path) as views:
        for region in ref["regions"]:
            box = bounds(region["bounds"])
            if region["label"] == "unknown":
                probes[region["id"]] = dict(label="unknown")
            elif region["label"] == "occupied":
                x, z, mask = support(views, box[0], box[1])
                low_p, high_p = probe_band(ref, scene, region["id"])
                # A horizontal probe path marks a vertical face that downward
                # columns cannot see; path rows carry that region instead.
                columns = bool(high_p > low_p)
                probes[region["id"]] = dict(
                    label="occupied",
                    box=box,
                    x=x,
                    z=z,
                    observed=mask,
                    cells=int(mask.sum()),
                    low=min(box[0][1], low_p),
                    high=max(box[1][1], high_p),
                    columns=columns,
                )
            else:
                x, z = cells(box[0], box[1])
                probes[region["id"]] = dict(
                    label="free", box=box, x=x, z=z, observed=None, cells=int(x.size)
                )
    paths = {
        path["id"]: dict(expected=path["expected"], points=np.asarray(path["points"], float))
        for path in ref["paths"]
    }
    runs = {}
    configs = {}
    commits = {}
    errors = {}
    for run in sorted((root / scene).glob("run-*")):
        fields = {}
        for case in ("baseline", "production"):
            commit, config, error, meshes = validate(run / case, ref)
            if configs.setdefault(case, config) != config:
                raise ValueError(f"Configuration changed in {scene}/{run.name}/{case}")
            commits[f"{run.name}/{case}"] = commit
            errors[f"{run.name}/{case}"] = error
            for file, mesh in zip(FILES, meshes, strict=True):
                entry = {}
                for id, probe in probes.items():
                    if probe["label"] == "unknown" or not probe.get("columns", True):
                        continue
                    if probe["label"] == "occupied":
                        y, _ = column_probe(
                            mesh, probe["x"], probe["z"], probe["low"], probe["high"]
                        )
                        metrics = occupied_metrics(
                            y, probe["observed"], probe["box"][0][1], probe["box"][1][1]
                        )
                    else:
                        y, faces = column_probe(
                            mesh, probe["x"], probe["z"], probe["box"][0][1], probe["box"][1][1]
                        )
                        metrics = free_metrics(y, faces, probe["box"], mesh)
                    for name, value in metrics.items():
                        entry[f"region:{id}/{name}"] = value
                for id, path in paths.items():
                    metrics = path_metrics(mesh, path["points"], path["expected"])
                    for name, value in metrics.items():
                        entry[f"path:{id}/{name}"] = value
                fields[f"{case}/{file}"] = entry
        runs[run.name] = fields
    if not runs:
        raise ValueError(f"No run-* directories under {root / scene}")
    return dict(
        n_runs=len(runs),
        configs=configs,
        commits=commits,
        export_error=errors,
        regions={
            id: dict(label=p["label"], cells=p.get("cells", 0), columns=p.get("columns", True))
            for id, p in probes.items()
        },
        paths={
            id: dict(expected=p["expected"], segments=len(p["points"]) - 1)
            for id, p in paths.items()
        },
        runs=runs,
        limitations=ref["limitations"],
    )


def medians(item, file, key, case):
    values = [run[f"{case}/{file}"][key] for run in item["runs"].values()]
    if any(value is None for value in values):
        return None
    return float(np.median(values))


def verdict_cells(item, file, key, precision):
    values = [medians(item, file, key, case) for case in ("baseline", "production")]
    if any(value is None for value in values):
        return "—|—|unknown|"
    result = contrast(item["runs"], file, key, precision) if item["n_runs"] == 3 else None
    if result is None:
        return f"{values[0]:.6g}|{values[1]:.6g}|—|unknown|"
    return f"{values[0]:.6g}|{values[1]:.6g}|{result['band']:.5g}|{result['verdict']}|"


def blocked_runs(item, file, key, case):
    return sum(bool(run[f"{case}/{file}"][key]) for run in item["runs"].values())


def summary(data):
    lines = [
        "# Occupancy and clearance probes",
        "",
        "Fixed source coordinates in u. Differences describe sampled geometry only.",
        "Physical scale and surface identity are unverified.",
    ]
    for scene, item in data.items():
        error = max(item["export_error"].values())
        commits = ", ".join(sorted(set(item["commits"].values())))
        lines.extend(
            [
                "",
                f"## {scene}",
                "",
                f"{item['n_runs']} runs. Capture commits {commits}.",
                f"Maximum export error {error:.5g} u.",
                "",
                item["limitations"],
                "",
                "### Regions",
                "",
                "|File|Region|Denominator|Metric|Baseline median|Production median|Band|Production vs baseline|",
                "|---|---|---|---|---:|---:|---:|---|",
            ]
        )
        for id, meta in item["regions"].items():
            if meta["label"] == "unknown":
                lines.append(f"|—|{id}|—|excluded|—|—|—|unknown|")
                continue
            if not meta["cells"]:
                kind = "observed" if meta["label"] == "occupied" else "probe"
                lines.append(f"|—|{id}|0 {kind} cells|no {kind} cells|—|—|—|unknown|")
                continue
            kind = "observed" if meta["label"] == "occupied" else "probe"
            denominator = f"{meta['cells']} {kind} cells"
            if not meta.get("columns", True):
                lines.append(
                    f"|—|{id}|{denominator}|column probe not applicable (horizontal probe path)|—|—|—|unknown|"
                )
                continue
            for file in FILES:
                key = f"region:{id}"
                if meta["label"] == "occupied":
                    retention = "/".join(
                        f"{medians(item, file, f'{key}/retention', case):.3g}"
                        for case in ("baseline", "production")
                    )
                    areas = "/".join(
                        f"{medians(item, file, f'{key}/max_gap_area', case):.3g}"
                        for case in ("baseline", "production")
                    )
                    lines.append(
                        f"|{file}|{id}|{denominator}|misses (retention {retention})|"
                        + verdict_cells(item, file, f"{key}/misses", COUNT)
                    )
                    lines.append(
                        f"|{file}|{id}|{denominator}|box hits|"
                        + verdict_cells(item, file, f"{key}/box_hits", COUNT)
                    )
                    lines.append(
                        f"|{file}|{id}|{denominator}|gap area u²|"
                        + verdict_cells(item, file, f"{key}/gap_area", STEP**2)
                    )
                    lines.append(
                        f"|{file}|{id}|{denominator}|gap clusters (max {areas} u²)|"
                        + verdict_cells(item, file, f"{key}/gap_clusters", COUNT)
                    )
                else:
                    kinds = "/".join(
                        f"{medians(item, file, f'{key}/debris_hits', case):.3g}"
                        + f"/{medians(item, file, f'{key}/obstacle_hits', case):.3g}"
                        for case in ("baseline", "production")
                    )
                    lines.append(
                        f"|{file}|{id}|{denominator}|false hits (debris/obstacle {kinds})|"
                        + verdict_cells(item, file, f"{key}/false_hits", COUNT)
                    )
        lines.extend(
            [
                "",
                "### Paths",
                "",
                "|File|Path|Expected|Denominator|Metric|Baseline median|Production median|Band|Production vs baseline|",
                "|---|---|---|---|---|---:|---:|---:|---|",
            ]
        )
        for id, meta in item["paths"].items():
            denominator = f"{meta['segments']} segments"
            for file in FILES:
                key = f"path:{id}"
                if meta["expected"] == "hit":
                    missed = "/".join(
                        f"{medians(item, file, f'{key}/missed', case):.3g}"
                        for case in ("baseline", "production")
                    )
                    lines.append(
                        f"|{file}|{id}|hit|{denominator}|segment hits (missed {missed})|"
                        + verdict_cells(item, file, f"{key}/hits", COUNT)
                    )
                else:
                    kinds = "/".join(
                        f"{medians(item, file, f'{key}/debris_hits', case):.3g}"
                        + f"/{medians(item, file, f'{key}/obstacle_hits', case):.3g}"
                        for case in ("baseline", "production")
                    )
                    blocks = "/".join(
                        f"{blocked_runs(item, file, f'{key}/blocked', case)}/{item['n_runs']}"
                        for case in ("baseline", "production")
                    )
                    lines.append(
                        f"|{file}|{id}|clear|{denominator}|false hits (debris/obstacle {kinds})|"
                        + verdict_cells(item, file, f"{key}/false_hits", COUNT)
                    )
                    lines.append(
                        f"|{file}|{id}|clear|{denominator}|min clearance u (blocked {blocks})|"
                        + verdict_cells(item, file, f"{key}/min_clearance", LENGTH)
                    )
        unknowns = unknown_lines(item)
        if unknowns:
            lines.extend(["", "### Unknowns", ""])
            lines.extend(f"- {line}" for line in unknowns)
    return "\n".join(lines) + "\n"


def unknown_lines(item):
    lines = [
        "Debris and obstacle labels are candidate classifications from component extent, not physical anchoring.",
        "Expected clearance is not annotated. Reported values are observed minima with one voxel sweep radius.",
        "Wall gaps: unknown. No wall-labeled regions. Occupied-region misses are missing-surface candidates. Unobserved cells are undetermined (opening versus missing surface).",
    ]
    for id, meta in item["regions"].items():
        if meta["label"] == "unknown":
            lines.append(f"Region {id} is unobserved and excluded from scoring.")
        elif not meta["cells"]:
            kind = "observed" if meta["label"] == "occupied" else "probe"
            lines.append(f"Region {id} has no {kind} cells.")
        elif not meta.get("columns", True):
            lines.append(
                f"Region {id} has a horizontal probe path (vertical face); path rows carry its measurement."
            )
    if item["n_runs"] != 3:
        lines.append(f"Only {item['n_runs']} run(s). No repeatable direction is claimed.")
    return lines


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("views_root", type=Path)
    args = parser.parse_args()
    data = {s: measure(args.root, s, args.views_root / s / "views.npz") for s in SCENES}
    (args.root / "RESULTS.md").write_text(summary(data))
    (args.root / "metrics.json").write_text(json.dumps(data, allow_nan=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
