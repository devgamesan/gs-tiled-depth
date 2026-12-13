"""Score frozen #121/#122 measurements across nominal spatial scales."""

import argparse
import hashlib
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np
from scipy import ndimage

if __package__:
    from .compare_mesh_quality import _scene_for_mesh, _sweep_clearance
    from .measure_occupancy import (
        FILES,
        LEVEL_REGIONS,
        SCENES,
        cells,
        classify,
        column_probe,
        component_box,
        face_components,
        free_metrics,
        occupied_metrics,
        probe_band,
        segment_hit,
        validate,
    )
    from .measure_surfaces import PATCHES, STEP, sample, support
    from .reference_overlay import annotations, bounds
    from .surface_stats import stats
else:
    from compare_mesh_quality import _scene_for_mesh, _sweep_clearance
    from measure_occupancy import (
        FILES,
        LEVEL_REGIONS,
        SCENES,
        cells,
        classify,
        column_probe,
        component_box,
        face_components,
        free_metrics,
        occupied_metrics,
        probe_band,
        segment_hit,
        validate,
    )
    from measure_surfaces import PATCHES, STEP, sample, support
    from reference_overlay import annotations, bounds
    from surface_stats import stats

# Nominal scales in source units under the working assumption 1 u = 1 m.
SCALES = (0.01, 0.02, 0.05, 0.10, 0.20, 0.50, 1.00)
# Sampling grid of the frozen probes. A ray grid at STEP spacing only guarantees
# detection of features at least 2 * STEP across.
DETECT = 2 * STEP
# Reference-stated localization floor (one reconstruction voxel, 0.05 u).
LOCALIZATION = 0.05
EPS = 1e-9


def scale_label(scale):
    return f"{scale * 100:g} cm"


def occupied_verdicts(size, observed, hits, max_support_distance, scales=SCALES):
    """Per-scale retained/lost/unverified letters for an occupied region.

    Retained at s means every observed cell has surface support (a probe hit)
    within s/2, so a support sphere of diameter s always finds the feature.
    """
    row = {}
    for s in scales:
        if s > size + EPS:
            continue
        if observed == 0 or s < DETECT - EPS:
            row[s] = "U"
        elif hits == 0 or max_support_distance is None or max_support_distance > s / 2 + EPS:
            row[s] = "L"
        else:
            row[s] = "R"
    return row


def free_verdicts(size, extents, scales=SCALES):
    """Per-scale letters for a free region: spurious when a false component reaches s."""
    row = {}
    for s in scales:
        if s > size + EPS:
            continue
        if s < DETECT - EPS:
            row[s] = "U"
        elif any(extent >= s - EPS for extent in extents):
            row[s] = "S"
        else:
            row[s] = "R"
    return row


def hit_path_verdicts(size, segments, hits, scales=SCALES):
    row = {}
    for s in scales:
        if s <= size + EPS:
            row[s] = "R" if hits == segments else "L"
    return row


def clear_path_verdicts(size, hits, clearances, scales=SCALES):
    """C = a sphere of diameter s passes, B = blocked at that sphere size.

    Only scales with a measured clearance receive a verdict.
    """
    row = {}
    for s in scales:
        if s > size + EPS or s not in clearances:
            continue
        if hits > 0 or clearances[s] <= 0:
            row[s] = "B"
        else:
            row[s] = "C"
    return row


def rise_verdicts(size, measured, source, scales=SCALES, localization=LOCALIZATION):
    """Rise rows need localization-scale agreement, so s below twice the floor is U."""
    row = {}
    for s in scales:
        if s > size + EPS:
            continue
        if measured is None or s < 2 * localization - EPS:
            row[s] = "U"
        elif abs(measured - source) <= max(localization, s / 2) + EPS:
            row[s] = "R"
        else:
            row[s] = "L"
    return row


def patch_verdicts(size, p95, jump, scales=SCALES):
    """Surface patch: retained when flat within s/2 and (at a seam) jump below s."""
    row = {}
    for s in scales:
        if s > size + EPS:
            continue
        if s < DETECT - EPS:
            row[s] = "U"
        elif jump is not None and jump >= s - EPS:
            row[s] = "L"
        elif p95 is not None and p95 <= s / 2 + EPS:
            row[s] = "R"
        else:
            row[s] = "L"
    return row


def mode_verdict(letters):
    """Majority letter over runs; a three-way split stays unresolved."""
    counts = Counter(letters)
    letter, n = counts.most_common(1)[0]
    if n == len(letters):
        return letter
    return letter if n >= 2 else "?"


def max_support_distance(y, observed):
    """Largest chessboard distance in u from any observed cell to the nearest hit.

    None when no cell hits (support distance is unbounded).
    """
    hits = observed & np.isfinite(y)
    misses = observed & ~np.isfinite(y)
    if not misses.any():
        return 0.0
    if not hits.any():
        return None
    distance = ndimage.distance_transform_cdt(~hits, metric="chessboard")
    return float(distance[misses].max()) * STEP


def false_component_extents(y, faces, box, mesh):
    """Extent and candidate kind of every face component probed in a free region."""
    hit_mask = np.isfinite(y)
    if not hit_mask.any():
        return []
    labels = face_components(mesh)
    out = []
    for label in sorted({labels[face] for face in np.unique(faces[hit_mask])}):
        aabb = component_box(mesh, labels, label)
        out.append(dict(extent=float(np.max(aabb[1] - aabb[0])), kind=classify(aabb, box)))
    return out


def path_clearance(scene3d, points, radius):
    return min(
        _sweep_clearance(scene3d, start, end, radius)
        for start, end in zip(points[:-1], points[1:], strict=True)
    )


def path_hits(scene3d, points):
    depths = [
        segment_hit(scene3d, start, end)[0]
        for start, end in zip(points[:-1], points[1:], strict=True)
    ]
    return sum(1 for depth in depths if depth is not None)


def gpu_uuid(root):
    files = sorted(root.glob("mesh.usdc.profile-*.jsonl"))
    if not files:
        return None
    with files[0].open() as handle:
        for line in handle:
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue
            if event.get("gpu_uuid"):
                return event["gpu_uuid"]
    return None


def capture_resources(root, commit):
    report = json.loads((root / "report.json").read_text())
    return dict(
        commit=commit,
        gpu_uuid=gpu_uuid(root),
        elapsed_seconds=float(report["elapsed_seconds"]),
        cpu_peak_rss_bytes=int(report["cpu_peak_rss_bytes"]),
        gpu_peak_memory_bytes=int(report["gpu_peak_memory_bytes"]),
        voxel_size=float(report["reconstruction_settings"]["voxel_size"]),
        meters_per_unit=float(report["scene_settings"]["meters_per_unit"]),
    )


def mesh_measurements(probes, paths, patch, rises, mesh):
    """Probe one mesh once at native resolution and derive every scale verdict."""
    scene3d = _scene_for_mesh(mesh)
    entry = {}
    columns = {}
    for region_id, probe in probes.items():
        key = f"region:{region_id}"
        if probe["kind"] == "unknown":
            entry[key] = dict(row={})
            continue
        if probe["kind"] == "occupied":
            if not probe["columns"]:
                entry[key] = dict(row={}, note="horizontal probe path; path row carries it")
                continue
            if probe["observed_n"] == 0:
                entry[key] = dict(row={}, note="no observed cells")
                continue
            y, _ = column_probe(mesh, probe["x"], probe["z"], probe["low"], probe["high"])
            columns[region_id] = y
            metrics = occupied_metrics(y, probe["observed"], probe["box_low"], probe["box_high"])
            max_dist = max_support_distance(y, probe["observed"])
            row = occupied_verdicts(probe["size"], probe["observed_n"], metrics["hits"], max_dist)
            entry[key] = dict(
                row=row,
                hits=metrics["hits"],
                observed=probe["observed_n"],
                retention=metrics["retention"],
                box_hits=metrics["box_hits"],
                max_support_distance=max_dist,
                gap_area=metrics["gap_area"],
            )
            continue
        y, faces = column_probe(
            mesh, probe["x"], probe["z"], probe["box"][0][1], probe["box"][1][1]
        )
        metrics = free_metrics(y, faces, probe["box"], mesh)
        components = false_component_extents(y, faces, probe["box"], mesh)
        row = free_verdicts(probe["size"], [c["extent"] for c in components])
        entry[key] = dict(
            row=row,
            probes=int(y.size),
            false_hits=metrics["false_hits"],
            debris_hits=metrics["debris_hits"],
            obstacle_hits=metrics["obstacle_hits"],
            components=components,
        )
    for path_id, path in paths.items():
        points = path["points"]
        hits = path_hits(scene3d, points)
        segments = path["segments"]
        if path["expected"] == "hit":
            row = hit_path_verdicts(path["size"], segments, hits)
            entry[f"path:{path_id}"] = dict(row=row, hits=hits, segments=segments)
            continue
        clearances = {}
        for s in SCALES:
            if s <= path["size"] + EPS:
                clearances[s] = path_clearance(scene3d, points, s / 2)
        row = clear_path_verdicts(path["size"], hits, clearances)
        entry[f"path:{path_id}"] = dict(row=row, hits=hits, segments=segments, clearance=clearances)
    if patch is not None:
        y, normals = sample(mesh, patch["x"], patch["z"], patch["low"], patch["high"])
        valid = np.isfinite(y)
        fitted = stats(patch["x"], patch["z"], y, normals, valid, patch["seam"])
        box_hits = int((valid & (y >= patch["box_low"]) & (y <= patch["box_high"])).sum())
        row = patch_verdicts(patch["size"], fitted["p95"], fitted["jump"])
        entry[f"patch:{patch['id']}"] = dict(
            row=row,
            hits=int(valid.sum()),
            cells=int(valid.size),
            box_hits=box_hits,
            rms=fitted["rms"],
            p95=fitted["p95"],
            jump=fitted["jump"],
            normal_deg=fitted["normal_deg"],
        )
    if rises:
        levels = {}
        for region_id in LEVEL_REGIONS:
            y = columns.get(region_id)
            if y is None:
                values = np.array([], float)
            else:
                values = y[np.isfinite(y)]
            levels[region_id] = float(np.median(values)) if values.size else None
        for i in range(len(LEVEL_REGIONS) - 1):
            a, b = levels[LEVEL_REGIONS[i]], levels[LEVEL_REGIONS[i + 1]]
            measured = b - a if a is not None and b is not None else None
            row = rise_verdicts(rises[i]["size"], measured, rises[i]["source"])
            entry[f"rise:{LEVEL_REGIONS[i]}->{LEVEL_REGIONS[i + 1]}"] = dict(
                row=row,
                measured=measured,
                source=rises[i]["source"],
                level_low=levels[LEVEL_REGIONS[i]],
                level_high=levels[LEVEL_REGIONS[i + 1]],
            )
        flight = rises["flight"]
        low, high = levels[LEVEL_REGIONS[0]], levels[LEVEL_REGIONS[-1]]
        measured = high - low if low is not None and high is not None else None
        row = rise_verdicts(flight["size"], measured, flight["source"])
        entry["rise:flight"] = dict(
            row=row, measured=measured, source=flight["source"], level_low=low, level_high=high
        )
    return entry


def measure_scene(scene, root, views_path):
    ref = json.loads((Path(__file__).parent / "references" / f"{scene}.json").read_text())
    if hashlib.sha256(views_path.read_bytes()).hexdigest() != ref["views"]["sha256"]:
        raise ValueError(f"Expected frozen #120 views for {scene}")
    list(annotations(ref))
    probes = {}
    with np.load(views_path) as views:
        for region in ref["regions"]:
            box = bounds(region["bounds"])
            size = float(np.max(box[1] - box[0]))
            label = region["label"]
            if label == "unknown":
                probes[region["id"]] = dict(kind="unknown", size=size)
                continue
            if label == "occupied":
                x, z, observed = support(views, box[0], box[1])
                low_p, high_p = probe_band(ref, scene, region["id"])
                probes[region["id"]] = dict(
                    kind="occupied",
                    size=size,
                    x=x,
                    z=z,
                    observed=observed,
                    observed_n=int(observed.sum()),
                    low=min(box[0][1], low_p),
                    high=max(box[1][1], high_p),
                    box_low=box[0][1],
                    box_high=box[1][1],
                    columns=bool(high_p > low_p),
                )
            else:
                x, z = cells(box[0], box[1])
                probes[region["id"]] = dict(
                    kind="free", size=size, box=box, x=x, z=z, observed_n=int(x.size)
                )
    free_size = max(
        (probe["size"] for probe in probes.values() if probe["kind"] == "free"), default=0.0
    )
    paths = {}
    for path in ref["paths"]:
        points = np.asarray(path["points"], float)
        size = float(np.linalg.norm(np.diff(points, axis=0), axis=1).sum())
        if path["expected"] == "clear" and free_size:
            # Spheres wider than the largest annotated free region exceed the
            # annotated corridor; larger scales are not evaluated.
            size = min(size, free_size)
        paths[path["id"]] = dict(
            expected=path["expected"], points=points, segments=len(points) - 1, size=size
        )
    patch = None
    if scene in PATCHES:
        patch_id, seam = PATCHES[scene]
        region = next(r for r in ref["regions"] if r["id"] == patch_id)
        lo, hi = bounds(region["bounds"])
        probe_points = np.asarray(
            next(p["points"] for p in ref["paths"] if p["id"] == patch_id + "-probe"), float
        )
        with np.load(views_path) as views:
            x, z, _ = support(views, lo, hi)
        patch = dict(
            id=patch_id,
            seam=seam,
            x=x,
            z=z,
            low=float(np.min(probe_points[:, 1])),
            high=float(np.max(probe_points[:, 1])),
            box_low=lo[1],
            box_high=hi[1],
            size=float(np.max(hi - lo)),
        )
    rises = None
    profile = ref.get("profile")
    if profile:
        rises = {i: dict(source=float(r), size=float(r)) for i, r in enumerate(profile["rise"])}
        total = float(profile["level_y"][-1] - profile["level_y"][0])
        rises["flight"] = dict(source=total, size=total)

    runs = {}
    configs = {}
    commits = {}
    errors = {}
    resources = {}
    for run in sorted((root / scene).glob("run-*")):
        fields = {}
        for case in ("baseline", "production"):
            commit, config, error, meshes = validate(run / case, ref)
            if configs.setdefault(case, config) != config:
                raise ValueError(f"Configuration changed in {scene}/{run.name}/{case}")
            commits[f"{run.name}/{case}"] = commit
            errors[f"{run.name}/{case}"] = error
            resources[f"{run.name}/{case}"] = capture_resources(run / case, commit)
            for file, mesh in zip(FILES, meshes, strict=True):
                fields[f"{case}/{file}"] = mesh_measurements(probes, paths, patch, rises, mesh)
        runs[run.name] = fields
    if not runs:
        raise ValueError(f"No run-* directories under {root / scene}")

    features = {}
    for file in FILES:
        features[file] = {case: aggregate(runs, file, case) for case in ("baseline", "production")}
    return dict(
        n_runs=len(runs),
        commits=commits,
        configs=configs,
        export_error=errors,
        resources=resources,
        probes={
            region_id: dict(
                kind=probe["kind"],
                size=probe["size"],
                cells=probe.get("observed_n", 0),
                columns=probe.get("columns", True),
            )
            for region_id, probe in probes.items()
        },
        paths={
            path_id: dict(expected=path["expected"], segments=path["segments"], size=path["size"])
            for path_id, path in paths.items()
        },
        features=features,
        runs=runs,
        limitations=ref["limitations"],
    )


def aggregate(runs, file, case):
    """Collapse per-run verdict rows into per-case matrix rows and metric medians."""
    first = next(iter(runs.values()))[f"{case}/{file}"]
    out = {}
    for name in first:
        entries = [run[f"{case}/{file}"][name] for run in runs.values()]
        row = {}
        for s in SCALES:
            letters = [entry["row"][s] for entry in entries if s in entry.get("row", {})]
            if letters:
                row[s] = mode_verdict(letters)
        metrics = {}
        for key in (
            "hits",
            "observed",
            "retention",
            "box_hits",
            "max_support_distance",
            "false_hits",
            "debris_hits",
            "obstacle_hits",
            "rms",
            "p95",
            "jump",
            "measured",
            "source",
        ):
            values = [entry.get(key) for entry in entries]
            if any(value is None for value in values):
                metrics[key] = None
            elif all(isinstance(value, (int, float)) for value in values):
                metrics[key] = float(np.median(values))
        clearance = {}
        for s in SCALES:
            values = [
                entry["clearance"][s]
                for entry in entries
                if s in entry.get("clearance", {}) and entry["clearance"][s] is not None
            ]
            if values:
                clearance[s] = float(np.median(values))
        entry_out = dict(row=row)
        if clearance:
            entry_out["clearance"] = clearance
        entry_out["metrics"] = metrics
        if entries[0].get("note"):
            entry_out["note"] = entries[0]["note"]
        out[name] = entry_out
    return out


def feature_label(name):
    if name.startswith("region:"):
        return name.split(":", 1)[1]
    if name.startswith("path:"):
        return name.split(":", 1)[1]
    if name.startswith("patch:"):
        return name.split(":", 1)[1]
    if name.startswith("rise:"):
        return name.split(":", 1)[1]
    return name


def feature_kind(name, scene_data):
    if name.startswith("region:"):
        return scene_data["probes"][name.split(":", 1)[1]]["kind"]
    if name.startswith("path:"):
        path = scene_data["paths"][name.split(":", 1)[1]]
        return f"{path['expected']} path"
    if name.startswith("patch:"):
        return "surface patch"
    if name.startswith("rise:"):
        return "stair rise"
    return "feature"


def feature_size(name, scene_data):
    if name.startswith("region:"):
        return scene_data["probes"][name.split(":", 1)[1]]["size"]
    if name.startswith("path:"):
        return scene_data["paths"][name.split(":", 1)[1]]["size"]
    return None


def matrix_lines(name, file_features, scene_data):
    keys = [scale_label(s) for s in SCALES]
    lines = [
        f"### Scale matrix — {name}",
        "",
        "Cells pair baseline/production majorities over the runs:",
        "R retained, L lost, S spurious, U unverified (below sampling resolution or localization),",
        "C clear, B blocked, ? split runs, — not applicable at this scale.",
        "",
        "|Feature|Kind|Size u|" + "|".join(keys) + "|",
        "|---|---|---:|" + "---:|" * len(keys),
    ]
    for key, entry in file_features["production"].items():
        label = feature_label(key)
        kind = feature_kind(key, scene_data)
        size = feature_size(key, scene_data)
        if not entry["row"]:
            note = entry.get("note", "not evaluated")
            lines.append(f"|{label}|{kind}|—|{note}|" + "—|" * len(keys))
            continue
        size_text = "—" if size is None else f"{size:.3g}"
        cells = []
        for s in SCALES:
            base = file_features["baseline"][key]["row"].get(s, "—")
            prod = entry["row"].get(s, "—")
            cells.append("—" if base == "—" and prod == "—" else f"{base}/{prod}")
        lines.append(f"|{label}|{kind}|{size_text}|" + "|".join(cells) + "|")
    return lines


def detail_lines(scene_data):
    """Per-feature metric medians for the final exported mesh."""
    lines = [
        "### Detail — mesh.usdc medians over runs",
        "",
        "|Feature|Metric|Baseline|Production|",
        "|---|---|---:|---:|",
    ]
    for key, base in scene_data["features"][FILES[1]]["baseline"].items():
        prod = scene_data["features"][FILES[1]]["production"][key]
        label = feature_label(key)
        kind = feature_kind(key, scene_data)
        metrics_base, metrics_prod = base["metrics"], prod["metrics"]
        if kind == "unknown":
            continue
        if not any(value is not None for value in metrics_base.values()):
            if base.get("note"):
                lines.append(f"|{label}|note|{base['note']}|—|")
            continue
        rows = []
        if kind == "occupied":
            rows.append(("retention", "retention"))
            rows.append(("max_support_distance", "max support distance u"))
            rows.append(("box_hits", "box hits"))
        elif kind == "free":
            rows.append(("false_hits", "false hits"))
            rows.append(("debris_hits", "debris hits"))
            rows.append(("obstacle_hits", "obstacle hits"))
        elif kind == "hit path":
            rows.append(("hits", "segment hits"))
        elif kind == "surface patch":
            rows.append(("rms", "rms u"))
            rows.append(("p95", "p95 u"))
            rows.append(("jump", "jump u"))
            rows.append(("box_hits", "box hits"))
        elif kind == "stair rise":
            rows.append(("measured", "measured u"))
            rows.append(("source", "source u"))
        else:
            clearance_base = base.get("clearance", {}).get(0.05)
            clearance_prod = prod.get("clearance", {}).get(0.05)
            if clearance_base is not None:
                lines.append(
                    f"|{label}|clearance at 5 cm u|{clearance_base:.4g}|{clearance_prod:.4g}|"
                )
            rows.append(("hits", "segment hits"))
        for metric_key, metric_label in rows:
            value_base = metrics_base.get(metric_key)
            value_prod = metrics_prod.get(metric_key)
            text_base = "—" if value_base is None else f"{value_base:.4g}"
            text_prod = "—" if value_prod is None else f"{value_prod:.4g}"
            lines.append(f"|{label}|{metric_label}|{text_base}|{text_prod}|")
        if base.get("note"):
            lines.append(f"|{label}|note|{base['note']}|—|")
    return lines


def resource_lines(scene_data):
    lines = [
        "### Capture resource costs",
        "",
        "|Case|Elapsed s|CPU peak RSS GiB|GPU peak MiB|Voxel u|meters per unit|",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for case in ("baseline", "production"):
        entries = [v for k, v in scene_data["resources"].items() if k.endswith("/" + case)]
        elapsed = float(np.median([e["elapsed_seconds"] for e in entries]))
        rss = float(np.median([e["cpu_peak_rss_bytes"] for e in entries]))
        gpu = float(np.median([e["gpu_peak_memory_bytes"] for e in entries]))
        voxel = entries[0]["voxel_size"]
        mpu = entries[0]["meters_per_unit"]
        lines.append(
            f"|{case}|{elapsed:.4g}|{rss / 2**30:.3g}|{gpu / 2**20:.3g}|{voxel:.3g}|{mpu:.3g}|"
        )
    commits = ", ".join(sorted(set(scene_data["commits"].values())))
    uuids = ", ".join(
        sorted({v["gpu_uuid"] for v in scene_data["resources"].values() if v["gpu_uuid"]})
    )
    lines += ["", f"Capture commits {commits}. GPU {uuids}."]
    return lines


def resolution_lines():
    lines = [
        "## Sampling resolution and demonstrated accuracy",
        "",
        "|Scale|Voxels|Grid cells|Evaluable claims|",
        "|---|---:|---:|---|",
        "|1 cm|0.2|0.8|Grid-probed rows are unverified: features this small can sit between rays. Clearance sweeps are exact mesh properties.|",
        "|2 cm|0.4|1.6|Grid-probed rows stay unverified: only features at least 2 grid cells (2.5 cm) across are guaranteed detected.|",
        "|5 cm|1|4|First evaluable grid row; equals the reconstruction voxel and the reference localization floor.|",
        "|10 cm|2|8|Position and rise agreement at the localization floor.|",
        "|20 cm|4|16|Position and rise agreement to 0.1 u.|",
        "|50 cm|10|40|Macro geometry annotated at this size (none).|",
        "|100 cm|20|80|Macro geometry annotated at this size (Muggia flight total rise only).|",
        "",
        "Voxels use tsdf.voxel_size = 0.05 u; grid cells use the frozen 0.0125 u probe grid.",
        "Paired measurement precision floors are about 1.9e-5 u, so percentiles of the sampled",
        "residuals are demonstrated accuracy far below the sampling resolution: a small residual",
        "does not certify feature retention finer than the grid. Scales below one voxel describe",
        "mesh artifacts that the reconstruction cannot generally produce deliberately.",
    ]
    return lines


def units_lines():
    return [
        "## Source units",
        "",
        "Working assumption: 1 u = 1 m (USD metersPerUnit 1.0 as configured, not surveyed).",
        "Evidence: the Muggia stair profile measures rises of 0.157-0.211 u (median 0.177) and",
        "runs of 0.25-0.32 u, which match standard stair dimensions only under this assumption;",
        "annotated extents (0.33 u obstacle, 0.43 u vertical relief) and scene bounds are",
        "plausible building dimensions. The reference JSONs keep the caveat that physical scale",
        "is unverified; every cm label below inherits that uncertainty.",
    ]


def summary(data, tool_seconds):
    lines = [
        "# Scale matrix for collision features",
        "",
        f"Nominal scales {', '.join(scale_label(s) for s in SCALES)} interpreted as source",
        "units under the units assumption below. Fixed source coordinates in u. Verdicts",
        "describe the captured meshes only; source identity and physical scale stay unverified.",
        "",
    ]
    lines += units_lines()
    lines += [""] + resolution_lines()
    for scene, scene_data in data.items():
        lines += [
            "",
            f"## {scene}",
            "",
            f"{scene_data['n_runs']} runs. Maximum export error "
            f"{max(scene_data['export_error'].values()):.5g} u.",
            "",
            scene_data["limitations"],
            "",
        ]
        lines += resource_lines(scene_data)
        for file in FILES:
            lines += [""] + matrix_lines(f"{file}", scene_data["features"][file], scene_data)
        lines += [""] + detail_lines(scene_data)
        unknowns = unknown_lines(scene_data)
        if unknowns:
            lines += ["", "### Unknowns", ""] + [f"- {line}" for line in unknowns]
    lines += [
        "",
        "## Method",
        "",
        "Occupied regions: downward column probes over whole 0.0125 u cells observed by the",
        "frozen views, hits within the union of the region box and the frozen probe path band.",
        "Retained at s: hits present and every observed cell lies within s/2 of a hit, so a",
        "support sphere of diameter s always finds the feature (the detail table reports the",
        "maximum support distance and the hit retention). Lost at s: no hits or support further",
        "than s/2 somewhere. Scales below 2 grid cells (2.5 cm) are unverified for grid probes",
        "because a feature that small can sit between ray centers.",
        "",
        "Free regions: probes over every whole cell; any hit is false geometry, classified by",
        "its face-connected component extent. Spurious at s: a false component of extent >= s.",
        "",
        "Hit paths: all segments must hit; the verdict applies up to the feature size.",
        "Clear paths: swept spheres of diameter s (radius s/2); C passes, B blocked. Scales are",
        "bounded by the largest annotated free region because wider spheres exceed the corridor.",
        "",
        "Stair rises (Muggia): adjacent level surface medians from column probes against the",
        "frozen profile; retained when within max(0.05 u localization, s/2). Scales below 10 cm",
        "are unverified because the localization floor is 0.05 u. The flight row is the total",
        "rise and carries the 100 cm column.",
        "",
        "Surface patches (#121): downward rays over the patch grid; retained at s when the",
        "residual P95 stays within s/2 and (Tucson) the seam jump stays below s.",
        "",
        f"Scale tool runtime {tool_seconds:.1f} s CPU (mesh loading and ray probes; no GPU).",
        "",
    ]
    return "\n".join(lines) + "\n"


def unknown_lines(scene_data):
    lines = [
        "Debris and obstacle labels are candidate classifications from component extent, not physical anchoring.",
        "Expected clearance is not annotated; blocked verdicts at spheres wider than the annotated corridor are geometry capacity, not spurious defects.",
        "Occupied-region misses are missing-surface candidates; unobserved cells are undetermined (opening versus missing surface).",
    ]
    for region_id, probe in scene_data["probes"].items():
        if probe["kind"] == "unknown":
            lines.append(f"Region {region_id} is unobserved and excluded from scoring.")
        elif not probe["columns"]:
            lines.append(
                f"Region {region_id} has a horizontal probe path (vertical face); path rows carry its measurement."
            )
    return lines


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("views_root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    started = time.perf_counter()
    args.output.mkdir(parents=True, exist_ok=True)
    data = {
        scene: measure_scene(scene, args.root, args.views_root / scene / "views.npz")
        for scene in SCENES
    }
    tool_seconds = time.perf_counter() - started
    (args.output / "RESULTS.md").write_text(summary(data, tool_seconds))
    payload = dict(
        scales=list(SCALES),
        detect=DETECT,
        localization=LOCALIZATION,
        tool_seconds=tool_seconds,
        scenes=data,
    )
    (args.output / "metrics.json").write_text(json.dumps(payload, allow_nan=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
