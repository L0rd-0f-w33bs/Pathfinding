"""Load MovingAI scenario files (``.scen``).

Format:
    version 1
    <bucket> <map> <width> <height> <sx> <sy> <gx> <gy> <optimal_distance>

``optimal_distance`` is the optimal path cost under the movement model used in
this project (8-connected, diagonal = sqrt(2), NO corner cutting). It was
verified to match A* exactly (see README section 4.3), so it is a usable
ground truth.

WARNING: the ``bucket`` column is NOT a unique key. The current dataset has
duplicated buckets (e.g. 197 appears twice in 16room_000). Use
``Scenario.key`` or ``Scenario.index`` as the key, never ``bucket``.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Iterator


@dataclass(frozen=True, slots=True)
class Scenario:
    """A single (start, goal) instance on a specific map."""

    bucket: int
    map_name: str
    width: int
    height: int
    start: tuple[int, int]
    goal: tuple[int, int]
    optimal_distance: float
    index: int  # 0-based row position in the file; the unique key
    source: str = ""  # .scen filename

    @property
    def key(self) -> tuple[str, tuple[int, int], tuple[int, int]]:
        """Content-based unique key (independent of bucket)."""
        return (self.map_name, self.start, self.goal)

    @property
    def label(self) -> str:
        return f"{self.map_name}[{self.index}]"

    def validate(self, *, grid=None) -> None:
        """Check scenario validity; raises ``ValueError`` on failure."""
        sx, sy = self.start
        gx, gy = self.goal
        if self.width <= 0 or self.height <= 0:
            raise ValueError(f"{self.label}: invalid size")
        if not (0 <= sx < self.width and 0 <= sy < self.height):
            raise ValueError(f"{self.label}: start {(sx, sy)} outside grid")
        if not (0 <= gx < self.width and 0 <= gy < self.height):
            raise ValueError(f"{self.label}: goal {(gx, gy)} outside grid")
        if grid is not None:
            if (grid.width, grid.height) != (self.width, self.height):
                raise ValueError(
                    f"{self.label}: scenario size {self.width}x{self.height} "
                    f"does not match map {grid.width}x{grid.height}"
                )
            for name, (x, y) in (("start", self.start), ("goal", self.goal)):
                if not grid.is_walkable(x, y):
                    raise ValueError(
                        f"{self.label}: {name} {(x, y)} is inside an obstacle"
                    )


def parse_scenarios(text: str, source: str = "") -> list[Scenario]:
    """Parse ``.scen`` text."""
    lines = [ln for ln in text.splitlines() if ln.strip()]
    if not lines:
        raise ValueError(f"Empty .scen file: {source!r}")
    if not lines[0].startswith("version"):
        raise ValueError(f".scen file missing 'version' line: {source!r}")

    scenarios: list[Scenario] = []
    for i, line in enumerate(lines[1:]):
        parts = line.split("\t") if "\t" in line else line.split()
        if len(parts) != 9:
            raise ValueError(
                f"{source!r} line {i + 2}: expected 9 columns, got {len(parts)}: "
                f"{line!r}"
            )
        bucket, map_name, w, h, sx, sy, gx, gy, dist = parts
        sc = Scenario(
            bucket=int(bucket),
            map_name=map_name,
            width=int(w),
            height=int(h),
            start=(int(sx), int(sy)),
            goal=(int(gx), int(gy)),
            optimal_distance=float(dist),
            index=i,
            source=source,
        )
        if sc.width <= 0 or sc.height <= 0:
            raise ValueError(f"{source!r} line {i + 2}: non-positive size")
        # start == goal is a legal edge case (zero-length path), not an error.
        scenarios.append(sc)
    return scenarios


def load_scenarios(path: str | Path) -> list[Scenario]:
    """Load a ``.scen`` file from disk."""
    path = Path(path)
    return parse_scenarios(path.read_text(encoding="utf-8"), source=path.name)


def group_by_map(scenarios: Iterable[Scenario]) -> dict[str, list[Scenario]]:
    groups: dict[str, list[Scenario]] = {}
    for sc in scenarios:
        groups.setdefault(sc.map_name, []).append(sc)
    return groups


def iter_valid_endpoints(
    scenarios: Iterable[Scenario], grid
) -> Iterator[tuple[Scenario, bool, bool]]:
    """Yield (scenario, start_free, goal_free) for data validation."""
    for sc in scenarios:
        yield sc, grid.is_walkable(*sc.start), grid.is_walkable(*sc.goal)
