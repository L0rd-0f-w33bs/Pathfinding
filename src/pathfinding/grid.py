"""2D grid loaded from the MovingAI ``.map`` format.

``.map`` format:
    type octile
    height <H>
    width <W>
    map
    <H rows of W characters each>

Characters:
    '.'  walkable
    'G'  walkable (ground)
    'S'  walkable (swamp; treated as cost 1 for now, see ``is_walkable``)
    '@'  obstacle
    'T'  tree / obstacle
    'O'  obstacle (out-of-bounds marker in some benchmark sets)

Note: coordinates in a ``.scen`` file are (x, y) = (column, row), 0-based.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

from pathfinding.movement import is_diagonal

BLOCKED_CHARS: frozenset[str] = frozenset({"@", "T", "O"})
WALKABLE_CHARS: frozenset[str] = frozenset({".", "G", "S"})


@dataclass(frozen=True, slots=True)
class Grid:
    """Immutable grid map.

    Attributes:
        width: number of columns (x axis).
        height: number of rows (y axis).
        cells: tuple of ``height`` strings, each ``width`` characters long.
        name: map name (usually the ``.map`` filename) for logging.
    """

    width: int
    height: int
    cells: tuple[str, ...]
    name: str = ""

    def __post_init__(self) -> None:
        if self.width <= 0 or self.height <= 0:
            raise ValueError(f"Invalid grid size: {self.width}x{self.height}")
        if len(self.cells) != self.height:
            raise ValueError(
                f"Row count mismatch: got {len(self.cells)}, expected {self.height}"
            )
        for y, row in enumerate(self.cells):
            if len(row) != self.width:
                raise ValueError(
                    f"Row {y} has length {len(row)}, expected {self.width} "
                    f"(grid {self.name!r})"
                )

    # ------------------------------------------------------------------ query
    def in_bounds(self, x: int, y: int) -> bool:
        return 0 <= x < self.width and 0 <= y < self.height

    def char_at(self, x: int, y: int) -> str:
        if not self.in_bounds(x, y):
            raise IndexError(f"Coordinate out of grid: ({x}, {y})")
        return self.cells[y][x]

    def is_walkable(self, x: int, y: int) -> bool:
        """Whether the cell is traversable. Out-of-bounds counts as blocked."""
        if not self.in_bounds(x, y):
            return False
        return self.cells[y][x] not in BLOCKED_CHARS

    def neighbors(
        self,
        x: int,
        y: int,
        *,
        allow_corner_cutting: bool = False,
    ) -> Iterator[tuple[int, int, float]]:
        """Yield legal neighbours with move costs.

        Args:
            x, y: current cell.
            allow_corner_cutting: when ``False`` (default, per README), a
                diagonal step is legal only when both orthogonal neighbours
                are walkable.

        Yields:
            (nx, ny, cost) where cost is 1.0 (orthogonal) or sqrt(2)
            (diagonal).
        """
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nx, ny = x + dx, y + dy
            if self.is_walkable(nx, ny):
                yield nx, ny, 1.0

        for dx, dy in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
            nx, ny = x + dx, y + dy
            if not self.is_walkable(nx, ny):
                continue
            if not allow_corner_cutting:
                # No corner cutting: both orthogonal neighbours must be free.
                if not self.is_walkable(x + dx, y) or not self.is_walkable(x, y + dy):
                    continue
            yield nx, ny, 1.4142135623730951

    # ------------------------------------------------------------- utilities
    def is_diagonal_step(self, dx: int, dy: int) -> bool:
        return is_diagonal(dx, dy)

    def free_cells(self) -> Iterator[tuple[int, int]]:
        for y, row in enumerate(self.cells):
            for x, ch in enumerate(row):
                if ch not in BLOCKED_CHARS:
                    yield x, y

    def to_ascii(self, start=None, goal=None, path=None) -> str:
        """Render the grid as ASCII for debugging (S = start, G = goal, * = path)."""
        marks = {}
        if start:
            marks[tuple(start)] = "S"
        if goal:
            marks[tuple(goal)] = "G"
        for p in path or ():
            marks.setdefault(tuple(p), "*")
        return "\n".join(
            "".join(marks.get((x, y), ch) for x, ch in enumerate(row))
            for y, row in enumerate(self.cells)
        )


def parse_movingai_map(text: str, name: str = "") -> Grid:
    """Parse MovingAI ``.map`` text into a ``Grid``."""
    tokens = text.split()
    try:
        idx = 0
        if tokens[idx] != "type":
            raise ValueError("missing 'type' header")
        map_type = tokens[idx + 1]
        idx += 2
        if map_type not in {"octile", "8-connected", "grid"}:
            # Every map used in this project is 'octile'.
            raise ValueError(f"unsupported map type: {map_type!r}")
        if tokens[idx] != "height":
            raise ValueError("missing 'height'")
        height = int(tokens[idx + 1])
        idx += 2
        if tokens[idx] != "width":
            raise ValueError("missing 'width'")
        width = int(tokens[idx + 1])
        idx += 2
        if tokens[idx] != "map":
            raise ValueError("missing 'map' row marker")
        idx += 1
        rows = tokens[idx : idx + height]
    except (IndexError, ValueError) as exc:
        raise ValueError(f"Invalid .map file ({name}): {exc}") from exc

    if len(rows) != height:
        raise ValueError(
            f".map file {name!r} declares {height} rows but has {len(rows)}"
        )
    for y, row in enumerate(rows):
        if len(row) != width:
            raise ValueError(
                f".map file {name!r}: row {y} has length {len(row)}, "
                f"declared width={width}"
            )
    return Grid(width=width, height=height, cells=tuple(rows), name=name)


def load_movingai_map(path: str | Path) -> Grid:
    """Load a ``.map`` file from disk."""
    path = Path(path)
    return parse_movingai_map(path.read_text(encoding="utf-8"), name=path.name)
