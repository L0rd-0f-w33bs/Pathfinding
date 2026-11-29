"""Line-of-Sight (LOS) for Theta*.

Design: SUPERCOVER LINE (see README section 6).

Definition: ``supercover_cells(a, b)`` returns every cell that the segment
between the centres of ``a`` and ``b`` passes through or touches.

Validity rules (conservative):
    1. Both endpoints must be walkable.
    2. The segment must not pass through any obstacle cell.
    3. If the segment touches the corner of an obstacle cell, LOS is INVALID
       (avoids slipping through blocked corner gaps).
    4. If the segment only crosses the junction of four walkable cells, LOS is
       VALID (this happens for every unit diagonal step, see warning below).

IMPLEMENTATION WARNING (easy to get wrong):
    If you write "touching any cell corner -> invalid", then EVERY unit
    diagonal step is rejected, because a diagonal always crosses the junction
    of four cells. Theta* would then degrade to 4-connected and lose any-angle
    behaviour. The check must be whether that corner belongs to an OBSTACLE
    cell, not whether a corner exists.

Status: SKELETON - not implemented yet.
"""

from __future__ import annotations

from typing import Iterable, Protocol

Point = tuple[int, int]


class LOSChecker(Protocol):
    """Interface allowing Theta* to swap LOS implementations (ablations)."""

    def __call__(self, grid, a: Point, b: Point) -> bool: ...


def supercover_cells(a: Point, b: Point) -> list[Point]:
    """Return every cell the segment a-b passes through or touches.

    TODO(core): implement the supercover line (Amanatides & Woo with
    tie-breaking).
        - Handle horizontal, vertical and exact 45-degree segments.
        - Handle segments crossing a 4-cell junction (tie): include all four.
        - Identical points -> return [a].

    Raises:
        NotImplementedError: not implemented yet.
    """
    raise NotImplementedError("supercover_cells: TODO (README section 6.1)")


def has_line_of_sight(grid, a: Point, b: Point) -> bool:
    """Check LOS between two cells using the conservative rules above.

    TODO(core):
        - Call ``supercover_cells(a, b)``.
        - Discard out-of-bounds cells.
        - Return False if any cell is not walkable.
        - Apply the obstacle-corner rule (3) and the four-free-cells rule (4).

    Raises:
        NotImplementedError: not implemented yet.
    """
    raise NotImplementedError("has_line_of_sight: TODO (README section 6.2)")


def make_los_checker(strategy: str = "supercover") -> LOSChecker:
    """Factory selecting the LOS implementation (ablation: supercover vs bresenham)."""
    if strategy == "supercover":
        return has_line_of_sight
    if strategy == "bresenham":
        return _bresenham_los
    raise ValueError(f"Unsupported LOS strategy: {strategy!r}")


def _bresenham_los(grid, a: Point, b: Point) -> bool:
    """Bresenham variant - ablation only, less strict than supercover.

    TODO(core): implement if the supercover vs bresenham comparison is needed.
    """
    raise NotImplementedError("_bresenham_los: TODO (optional ablation)")


def validate_path_los(grid, path: Iterable[Point]) -> bool:
    """Check that every segment of a path has LOS (testing / verification)."""
    pts = list(path)
    return all(has_line_of_sight(grid, pts[i], pts[i + 1]) for i in range(len(pts) - 1))
