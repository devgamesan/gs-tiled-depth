"""Measure feature retention on exact geometric surfaces in metres (Z-up)."""

import numpy as np
import trimesh
from trial_floor import flatten, floor_grid

from gs_tiled_depth.meshops import flatten_mesh_planes, simplify_mesh


def surface(height, opening=False):
    i, j = np.indices((241, 161))
    x, y = (i - 120) * 0.025, (j - 80) * 0.025
    vertices = np.stack((x, y, height(x)), axis=-1).reshape(-1, 3)
    a = np.arange(x.size).reshape(x.shape)[:-1, :-1].ravel()
    faces = np.vstack([a[:, None] + offset for offset in ([0, 161, 162], [0, 162, 1])])
    if opening:
        centers = vertices[faces].mean(1)
        faces = faces[np.max(abs(centers[:, :2]), axis=1) > 0.4]
    mesh = trimesh.Trimesh(vertices, faces, process=False)
    mesh.remove_unreferenced_vertices()
    return mesh


def probe():
    for name, height in {
        "ramp": lambda x: x * 0.06,
        "stairs": lambda x: 0.15 * ((x > -0.6).astype(float) + (x > 0.6)),
        "threshold": lambda x: 0.04 * (abs(x) < 0.1),
        "groove": lambda x: -0.035 * (abs(x) < 0.1),
        "thin ridge": lambda x: 0.08 * (abs(x) < 0.03),
        "opening": lambda x: x * 0,
        "levels": lambda x: 2.8 * (x > 0),
    }.items():
        mesh = surface(height, name == "opening")
        v, f = mesh.vertices, mesh.faces
        before = v.copy()
        replaced = flatten_mesh_planes(
            mesh.copy(), dict(floor=True, walls=False, ceiling=False, merge=False), "Z", 0.05
        )
        # Floor replacement can change connectivity. Sample at the original XY positions.
        import open3d as o3d

        scene = o3d.t.geometry.RaycastingScene()
        scene.add_triangles(
            o3d.core.Tensor(replaced.vertices.astype(np.float32)),
            o3d.core.Tensor(replaced.faces.astype(np.uint32)),
        )
        rays = np.zeros((len(v), 6), dtype=np.float32)
        rays[:, :2] = v[:, :2]
        rays[:, 2] = 4
        rays[:, 5] = -1
        heights = 4 - scene.cast_rays(o3d.core.Tensor(rays))["t_hit"].numpy()
        flatten(v, f, floor_grid(v, f))
        interior = (abs(v[:, 1]) < 1) & (abs(v[:, 0]) < 2)
        used = np.intersect1d(np.flatnonzero(interior), np.unique(f))
        print(
            name,
            "height range fixed/replace/field, max field displacement (m)",
            np.ptp(before[used, 2]),
            np.ptp(heights[used][np.isfinite(heights[used])]),
            np.ptp(v[used, 2]),
            abs(v[used, 2] - before[used, 2]).max(),
        )


def combinations():
    floor = surface(lambda x: 0.04 * (abs(x) < 0.1), True)
    wall = trimesh.creation.box([0.05, 4, 3])
    # Give wall RANSAC enough vertical triangles to detect both sides.
    for _ in range(4):
        wall = wall.subdivide()
    wall.apply_translation([1, 0, 1.5])
    ceiling = surface(lambda x: x * 0)
    ceiling.invert()
    ceiling.apply_translation([0, 0, 3])
    mesh = trimesh.util.concatenate([floor, wall, ceiling])
    start = len(floor.vertices)
    end = start + len(wall.vertices)
    before = mesh.vertices.copy()
    flatten(mesh.vertices, mesh.faces, floor_grid(mesh.vertices, mesh.faces))
    print(
        "wall and ceiling max displacement (m)",
        abs(mesh.vertices[start:end] - before[start:end]).max(),
        abs(mesh.vertices[end:] - before[end:]).max(),
    )
    for merge in [False, True]:
        result = flatten_mesh_planes(
            mesh.copy(), dict(floor=False, walls=True, ceiling=True, merge=merge), "Z", 0.05
        )
        for simplified in (False, True):
            if simplified:
                result = simplify_mesh(result, dict(target_face_ratio=0.5))
            vertices = result.vertices
            threshold = (abs(vertices[:, 0]) < 0.1) & (vertices[:, 2] < 0.1)
            floor_faces = result.triangles[result.triangles[:, :, 2].max(1) < 0.1]
            print(
                "merge",
                merge,
                "simplified",
                simplified,
                "faces",
                len(result.faces),
                "degenerate",
                int((result.area_faces == 0).sum()),
                "threshold height (m)",
                vertices[threshold, 2].max(),
                "opening center covered",
                bool(
                    trimesh.triangles.points_to_barycentric(
                        floor_faces * [1, 1, 0], np.zeros((len(floor_faces), 3))
                    )
                    .min(axis=1)
                    .max()
                    >= 0
                ),
            )


if __name__ == "__main__":
    probe()
    combinations()
