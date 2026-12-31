"""Maximal-rectangle extraction and merging helpers for floor box replacement."""

from __future__ import annotations

import numpy as np


def _largest_rectangle(
    grid: np.ndarray, *, min_width_cells: int = 1
) -> tuple[int, int, int, int, int]:
    """Return (area_cells, r0, c0, r1, c1) for the largest all-True rectangle."""
    rows, cols = grid.shape
    heights = np.zeros(cols, dtype=np.int64)
    best_area = 0
    best_rect = (0, 0, 0, 0)
    min_w = max(1, int(min_width_cells))
    for r in range(rows):
        row = grid[r]
        heights = np.where(row, heights + 1, 0)
        stack: list[tuple[int, int]] = []
        for c in range(cols + 1):
            h = int(heights[c]) if c < cols else 0
            start = c
            while stack and stack[-1][1] > h:
                sc, sh = stack.pop()
                width = c - sc
                if sh >= min_w and width >= min_w:
                    area = sh * width
                    if area > best_area:
                        best_area = area
                        best_rect = (r - sh + 1, sc, r + 1, c)
                start = sc
            if h > 0 and (not stack or stack[-1][1] < h):
                stack.append((start, h))
    return best_area, best_rect[0], best_rect[1], best_rect[2], best_rect[3]


def _extract_maximal_rectangles(
    mask: np.ndarray,
    cell_size: float,
    min_box_area: float,
    max_boxes: int,
    *,
    min_box_width: float = 0.0,
) -> list[tuple[int, int, int, int]]:
    """Greedily partition a boolean grid into disjoint rectangles inside mask."""
    remaining = mask.copy()
    min_cells = max(1, int(np.ceil(min_box_area / (cell_size * cell_size))))
    min_width_cells = (
        max(1, int(np.ceil((min_box_width - 1e-9) / cell_size))) if min_box_width > 0 else 1
    )
    rects: list[tuple[int, int, int, int]] = []
    for _ in range(max_boxes):
        area_cells, r0, c0, r1, c1 = _largest_rectangle(remaining, min_width_cells=min_width_cells)
        if area_cells < min_cells:
            break
        rects.append((r0, c0, r1, c1))
        remaining[r0:r1, c0:c1] = False
    return rects


def _triangles_fully_inside_mask(
    tri_u: np.ndarray,
    tri_v: np.ndarray,
    rect_mask: np.ndarray,
    u_min: float,
    v_min: float,
    cell_size: float,
    nu: int,
    nv: int,
) -> np.ndarray:
    """Return True for triangles whose vertices, edge midpoints, and centroid lie in rect_mask."""
    if not len(tri_u):
        return np.zeros(0, dtype=bool)
    u_upper = u_min + nu * cell_size
    v_upper = v_min + nv * cell_size
    mid_u = 0.5 * (tri_u + tri_u[:, [1, 2, 0]])
    mid_v = 0.5 * (tri_v + tri_v[:, [1, 2, 0]])
    cent_u = tri_u.mean(axis=1, keepdims=True)
    cent_v = tri_v.mean(axis=1, keepdims=True)
    pu = np.concatenate((tri_u, mid_u, cent_u), axis=1)
    pv = np.concatenate((tri_v, mid_v, cent_v), axis=1)
    iu = np.floor((pu - u_min) / cell_size).astype(np.int64)
    iv = np.floor((pv - v_min) / cell_size).astype(np.int64)
    iu = np.where((pu >= u_upper - 1e-6) & (pu <= u_upper + 1e-6), nu - 1, iu)
    iv = np.where((pv >= v_upper - 1e-6) & (pv <= v_upper + 1e-6), nv - 1, iv)
    in_b = (iu >= 0) & (iu < nu) & (iv >= 0) & (iv < nv)
    return in_b.all(axis=1) & rect_mask[np.clip(iu, 0, nu - 1), np.clip(iv, 0, nv - 1)].all(axis=1)


def _merge_adjacent_rectangles(
    rects: list[tuple[int, int, int, int]],
) -> list[tuple[int, int, int, int]]:
    """Merge pairs of disjoint rectangles that share an exact full edge."""
    merged = list(rects)
    changed = True
    while changed:
        changed = False
        n = len(merged)
        for i in range(n):
            r0a, c0a, r1a, c1a = merged[i]
            for j in range(i + 1, n):
                r0b, c0b, r1b, c1b = merged[j]
                if r0a == r0b and r1a == r1b and (c1a == c0b or c1b == c0a):
                    merged[i] = (r0a, min(c0a, c0b), r1a, max(c1a, c1b))
                    merged.pop(j)
                    changed = True
                    break
                if c0a == c0b and c1a == c1b and (r1a == r0b or r1b == r0a):
                    merged[i] = (min(r0a, r0b), c0a, max(r1a, r1b), c1a)
                    merged.pop(j)
                    changed = True
                    break
            if changed:
                break
    return merged
