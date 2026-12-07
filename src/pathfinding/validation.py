"""Independent path validation used by the benchmark.

The benchmark must never trust ``SearchResult.success``: an algorithm can
return a path that is not legal under the movement model.  These helpers
recompute the cost and check every step (grid algorithms) or every segment
(Theta*, any-angle) from scratch.
"""

from __future__ import annotations

import math
from typing import Iterable

from pathfinding.los import has_line_of_sight

Point = tuple[int, int]
DIAGONAL = math.sqrt(2.0)
_INF = float("inf")


def _endpoints_ok(path: Iterable[Point], start: Point, goal: Point) -> bool:
    pts = list(path)
    return bool(pts) and pts[0] == start and pts[-1] == goal


def validate_grid_path(
    grid,
    path: Iterable[Point],
    start: Point,
    goal: Point,
    *,
    allow_corner_cutting: bool = False,
) -> tuple[bool, str, float]:
    """Check a cell-to-cell path (A*, JPS, ACO).

    Returns ``(ok, reason, recomputed_cost)``.  On failure the cost is
    ``inf`` so callers cannot accidentally report it.
    """
    pts = list(path)
    if not _endpoints_ok(pts, start, goal):
        return False, "path does not start/end at the scenario endpoints", _INF
    if not all(grid.is_walkable(x, y) for x, y in pts):
        return False, "path contains an obstacle or out-of-bounds cell", _INF

    total = 0.0
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        dx, dy = x1 - x0, y1 - y0
        if max(abs(dx), abs(dy)) != 1:
            return False, f"non-unit step {(x0, y0)} -> {(x1, y1)}", _INF
        if dx and dy and not allow_corner_cutting:
            if not grid.is_walkable(x0 + dx, y0) or not grid.is_walkable(x0, y0 + dy):
                return False, f"corner cutting at {(x0, y0)} -> {(x1, y1)}", _INF
        total += DIAGONAL if dx and dy else 1.0
    return True, "", total


def validate_any_angle_path(
    grid,
    path: Iterable[Point],
    start: Point,
    goal: Point,
) -> tuple[bool, str, float]:
    """Check a Theta* path: every waypoint free, every segment has LOS."""
    pts = list(path)
    if not _endpoints_ok(pts, start, goal):
        return False, "path does not start/end at the scenario endpoints", _INF
    if not all(grid.is_walkable(x, y) for x, y in pts):
        return False, "path contains an obstacle or out-of-bounds cell", _INF

    total = 0.0
    for a, b in zip(pts, pts[1:]):
        if not has_line_of_sight(grid, a, b):
            return False, f"segment {a} -> {b} has no line of sight", _INF
        total += math.dist(a, b)
    return True, "", total


def validate_result(
    grid,
    result,
    *,
    algorithm: str,
    start: Point,
    goal: Point,
    allow_corner_cutting: bool = False,
) -> tuple[bool, str, float]:
    """Validate a ``SearchResult``; failures count as not successful.

    A returned failure (``success=False``) is treated as valid: there is no
    path to check.  The benchmark separately records ``success``.
    """
    if not result.success:
        return True, "", _INF

    if algorithm == "thetastar":
        ok, reason, cost = validate_any_angle_path(grid, result.path, start, goal)
    else:
        ok, reason, cost = validate_grid_path(
            grid,
            result.path,
            start,
            goal,
            allow_corner_cutting=allow_corner_cutting,
        )
    if not ok:
        return False, reason, cost

    tolerance = 1e-6 * max(1.0, abs(cost))
    if abs(cost - result.cost) > tolerance:
        return False, f"reported cost {result.cost} != recomputed {cost}", cost
    return True, "", cost
