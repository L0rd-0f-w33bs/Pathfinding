"""Common interface for every pathfinding algorithm.

``SearchAlgorithm.solve`` is the single entry point. Every implementation must:
    - Return a ``SearchResult`` (never raise when no path exists).
    - Count only search time in ``runtime_ms`` (no I/O, no map loading).
    - Follow the same convention: ``expanded`` = number of nodes popped from
      the open set and actually expanded.
"""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Iterable

Point = tuple[int, int]


@dataclass
class SearchResult:
    """Result of a single run."""

    algorithm: str
    success: bool
    path: list[Point] = field(default_factory=list)
    cost: float = float("inf")
    #: Nodes popped and expanded. ``None`` means the metric is not applicable
    #: (for ACO there is no node-expansion counter; report "n/a").
    expanded: int | None = 0
    generated: int = 0
    evaluations: int = 0
    runtime_ms: float = 0.0
    extra: dict = field(default_factory=dict)

    @property
    def path_len(self) -> int:
        return len(self.path)


class SearchAlgorithm(ABC):
    """Base class for A*, Theta*, JPS and ACO."""

    name: str = "abstract"
    #: True for stochastic algorithms (need >= 30 runs per scenario).
    stochastic: bool = False

    def __init__(self, *, allow_corner_cutting: bool = False) -> None:
        self.allow_corner_cutting = allow_corner_cutting

    # --------------------------------------------------------------- interface
    @abstractmethod
    def solve(self, grid, start: Point, goal: Point) -> SearchResult:
        """Find a path from ``start`` to ``goal`` on ``grid``."""
        raise NotImplementedError

    # ------------------------------------------------------------------ helpers
    def for_run(self, run: int) -> "SearchAlgorithm":
        """Return the algorithm configured for run number ``run``.

        Deterministic algorithms return ``self``; stochastic algorithms
        override this to derive a per-run seed (README section 9.1).
        """
        return self

    def check_endpoints(self, grid, start: Point, goal: Point) -> str | None:
        """Return an error message for invalid input, otherwise ``None``."""
        for label, (x, y) in (("start", start), ("goal", goal)):
            if not grid.in_bounds(x, y):
                return f"{label} {(x, y)} is outside the grid"
            if not grid.is_walkable(x, y):
                return f"{label} {(x, y)} is inside an obstacle"
        return None

    def make_result(
        self,
        *,
        success: bool,
        path: Iterable[Point] = (),
        cost: float = float("inf"),
        expanded: int | None = 0,
        generated: int = 0,
        evaluations: int = 0,
        runtime_ms: float = 0.0,
        **extra,
    ) -> SearchResult:
        return SearchResult(
            algorithm=self.name,
            success=success,
            path=list(path),
            cost=cost,
            expanded=expanded,
            generated=generated,
            evaluations=evaluations,
            runtime_ms=runtime_ms,
            extra=dict(extra),
        )

    @staticmethod
    def reconstruct_path(parent: dict[Point, Point | None], start: Point, goal: Point) -> list[Point]:
        """Walk parent pointers back from goal to start."""
        path: list[Point] = []
        node: Point | None = goal
        while node is not None:
            path.append(node)
            if node == start:
                break
            node = parent.get(node)
        else:
            return []
        path.reverse()
        return path if path and path[0] == start else []


class Timer:
    """Wall-clock timer in milliseconds for the search phase only (no I/O)."""

    def __enter__(self) -> "Timer":
        self._t0 = time.perf_counter()
        self.elapsed_ms = 0.0
        return self

    def __exit__(self, *exc) -> None:
        self.elapsed_ms = (time.perf_counter() - self._t0) * 1000.0
