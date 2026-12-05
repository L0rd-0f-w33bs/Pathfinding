"""Line-of-Sight (LOS) for Theta*.

Design: SUPERCOVER LINE (see README section 7.2).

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
"""

from __future__ import annotations

from typing import Iterable, Iterator, Protocol

Point = tuple[int, int]


class LOSChecker(Protocol):
    """Interface allowing Theta* to swap LOS implementations (ablations)."""

    def __call__(self, grid, a: Point, b: Point) -> bool: ...


def _supercover(a: Point, b: Point) -> Iterator[Point]:
    """Walk the cells crossed by the segment from centre(a) to centre(b).

    The walk is done with integer arithmetic only. A step happens when the
    segment crosses a cell border; the border times are (i + 0.5) / nx for the
    x axis and (j + 0.5) / ny for the y axis. Multiplying by 2 * nx * ny turns
    each comparison into the integer tests below.

    If both crossing times are equal, the segment goes exactly through a grid
    corner and touches four cells, so the two side cells are emitted as well
    as the diagonal one.
    """
    x0, y0 = a
    x1, y1 = b

    if a == b:
        yield a
        return

    dx = x1 - x0
    dy = y1 - y0
    nx = abs(dx)
    ny = abs(dy)
    sx = 1 if dx > 0 else -1
    sy = 1 if dy > 0 else -1

    x, y = x0, y0
    yield (x, y)

    i = 0
    j = 0
    while i < nx or j < ny:
        if j >= ny or (i < nx and (2 * i + 1) * ny < (2 * j + 1) * nx):
            # Cross a vertical border: only the next x cell is entered.
            x += sx
            i += 1
            yield (x, y)
        elif i >= nx or (2 * j + 1) * nx < (2 * i + 1) * ny:
            # Cross a horizontal border: only the next y cell is entered.
            y += sy
            j += 1
            yield (x, y)
        else:
            # Exact corner: the segment touches the two side cells before it
            # enters the diagonal cell.
            side_x = (x + sx, y)
            side_y = (x, y + sy)
            x += sx
            y += sy
            i += 1
            j += 1
            yield side_x
            yield side_y
            yield (x, y)


def supercover_cells(a: Point, b: Point) -> list[Point]:
    """Return every cell the segment a-b passes through or touches."""
    return list(_supercover(a, b))


def has_line_of_sight(grid, a: Point, b: Point) -> bool:
    """Check LOS between two cells using the conservative rules above."""
    if not grid.is_walkable(*a) or not grid.is_walkable(*b):
        return False

    for x, y in _supercover(a, b):
        if not grid.is_walkable(x, y):
            return False

    return True


def make_los_checker(strategy: str = "supercover") -> LOSChecker:
    """Factory selecting the LOS implementation (ablation: supercover vs bresenham)."""
    if strategy == "supercover":
        return has_line_of_sight
    if strategy == "bresenham":
        return _bresenham_los
    raise ValueError(f"Unsupported LOS strategy: {strategy!r}")


def _bresenham_los(grid, a: Point, b: Point) -> bool:
    """Bresenham variant - ablation only, less strict than supercover.

    It only checks the cells whose centre the line passes through, so it can
    slip between two obstacles that touch at a corner.
    """
    x, y = a
    x1, y1 = b
    dx = abs(x1 - x)
    dy = abs(y1 - y)
    sx = 1 if x < x1 else -1
    sy = 1 if y < y1 else -1
    err = dx - dy

    while True:
        if not grid.is_walkable(x, y):
            return False
        if x == x1 and y == y1:
            return True

        err2 = 2 * err
        if err2 > -dy:
            err -= dy
            x += sx
        if err2 < dx:
            err += dx
            y += sy


def validate_path_los(grid, path: Iterable[Point]) -> bool:
    """Check that every segment of a path has LOS (testing / verification)."""
    pts = list(path)
    return all(has_line_of_sight(grid, pts[i], pts[i + 1]) for i in range(len(pts) - 1))
