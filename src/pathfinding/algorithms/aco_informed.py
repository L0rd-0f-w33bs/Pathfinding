"""Informed ACO - hybrid A*/ACO variant (optional extension, README section 1).

Motivation
----------
`AntColony` uses the heuristic prescribed by the model:
``eta = 1 / (1 + octile distance to goal)``. On a 512x512 map the distance is
in the hundreds, so two neighbouring cells differ by ~1/500 = 0.2 %: the
heuristic is nearly flat and a colony behaves like a random walk until a first
path happens to be found. Measured on the project data, that happens only on
very short scenarios (see ``docs/aco-worklog-quoctuan.md``).

This module keeps the same ACO machinery and only replaces the heuristic by an
**excess-cost** form, through the same "distance to goal" quantity the project
already uses::

    delta(i, j) = c(i, j) + h(j) - h(i)          # >= 0 for a consistent h
    eta(i, j)   = 1 / (1 + delta(i, j))

A move that lies on an optimal path has ``delta = 0`` and ``eta = 1``; any
detour is penalised immediately, **independently of the map size**. Two
potentials are available:

``potential="dijkstra"`` (default)
    ``h`` = exact cost-to-go (Dijkstra from the goal, the quantity A* uses).
    This is the "hybrid A*-ACO" direction listed as a suggested extension:
    A* supplies the potential, ACO still samples paths, keeps pheromone and
    stays anytime. Cost: one Dijkstra per scenario (cached across seeds).

``potential="octile"``
    ``h`` = octile distance to the goal (the cheap heuristic of README 3.5,
    used as a potential instead of an absolute inverse). No preprocessing;
    useful to show that the *form* of the heuristic, not the choice of ``h``,
    is what makes the difference.

What this variant is *not*: it is not a new optimal algorithm. Pheromone and
randomisation can still choose ``delta > 0`` moves, so the returned path is
only near-optimal; the gap must be measured against A* like any other ACO run.
The purpose of the comparison is to separate the contribution of the
**heuristic** from the contribution of the **colony mechanism** (No Free Lunch).

Integration
-----------
The class is intentionally **not** registered in ``ALGORITHMS``: the agreed
specification keeps four algorithms. Use it directly::

    from pathfinding.algorithms.aco_informed import InformedAntColony
    res = InformedAntColony().solve(grid, start, goal)
    res = InformedAntColony(potential="octile").solve(grid, start, goal)

``result.algorithm`` reports ``aco-informed-dijkstra`` / ``aco-informed-octile``
so benchmark rows stay distinguishable.
"""

from __future__ import annotations

import heapq
from array import array
from collections import OrderedDict
from dataclasses import replace

from pathfinding.algorithms.aco import ACParams, AntColony
from pathfinding.algorithms.base import Point, SearchResult
from pathfinding.heuristics import octile

_INF = float("inf")
_POTENTIALS = ("dijkstra", "octile")
#: Number of cached potentials (each one is 8 bytes x number of cells).
_CACHE_SIZE = 24
_potential_cache: "OrderedDict[tuple, array]" = OrderedDict()


def _cell_index(grid, p: Point) -> int:
    return p[1] * grid.width + p[0]


def cost_to_goal(grid, goal: Point, *, allow_corner_cutting: bool = False) -> array:
    """Shortest-path cost from every cell to ``goal`` (Dijkstra).

    Returns an ``array('d')`` of ``width * height`` values; unreachable cells
    keep ``inf``. The graph is the grid itself (no corner cutting by default),
    i.e. exactly the space A* searches.
    """
    n = grid.width * grid.height
    dist = array("d", [_INF]) * n
    gx, gy = goal
    if not grid.is_walkable(gx, gy):
        return dist

    dist[gy * grid.width + gx] = 0.0
    heap: list[tuple[float, int, int]] = [(0.0, gx, gy)]
    width = grid.width
    while heap:
        d, x, y = heapq.heappop(heap)
        if d > dist[y * width + x]:
            continue
        for nx, ny, step in grid.neighbors(
            x, y, allow_corner_cutting=allow_corner_cutting
        ):
            nd = d + step
            nidx = ny * width + nx
            if nd < dist[nidx] - 1e-12:
                dist[nidx] = nd
                heapq.heappush(heap, (nd, nx, ny))
    return dist


def _cached_potential(grid, goal: Point, *, allow_corner_cutting: bool) -> array:
    key = (grid.name, grid.width, grid.height, goal, allow_corner_cutting)
    cached = _potential_cache.get(key)
    if cached is not None:
        _potential_cache.move_to_end(key)
        return cached
    pot = cost_to_goal(grid, goal, allow_corner_cutting=allow_corner_cutting)
    _potential_cache[key] = pot
    if len(_potential_cache) > _CACHE_SIZE:
        _potential_cache.popitem(last=False)
    return pot


class InformedAntColony(AntColony):
    """ACO with an excess-cost heuristic (Dijkstra potential or octile)."""

    name = "aco-informed"

    def __init__(
        self,
        params: ACParams | None = None,
        *,
        potential: str = "dijkstra",
        allow_corner_cutting: bool = False,
    ) -> None:
        super().__init__(params, allow_corner_cutting=allow_corner_cutting)
        if potential not in _POTENTIALS:
            raise ValueError(
                f"Unsupported potential: {potential!r}. Choose one of {_POTENTIALS}"
            )
        self.potential_kind = potential
        self.name = f"aco-informed-{potential}"
        self._potential: array | None = None

    def for_run(self, run: int) -> "InformedAntColony":
        return InformedAntColony(
            replace(self.params, seed=run),
            potential=self.potential_kind,
            allow_corner_cutting=self.allow_corner_cutting,
        )

    def solve(self, grid, start: Point, goal: Point) -> SearchResult:
        """Build the potential (if any), then run the standard ACO loop."""
        error = self.check_endpoints(grid, start, goal)
        if error is not None:
            return self.make_result(success=False, error=error)

        if self.potential_kind == "octile":
            self._potential = None
            return super().solve(grid, start, goal)

        potential = _cached_potential(
            grid, goal, allow_corner_cutting=self.allow_corner_cutting
        )
        self._potential = potential
        try:
            if potential[_cell_index(grid, start)] == _INF:
                # Provably unreachable: no ant can ever succeed.
                return self.make_result(
                    success=False,
                    evaluations=0,
                    runtime_ms=0.0,
                    iterations=0,
                    constructions=0,
                    reachable=False,
                )
            return super().solve(grid, start, goal)
        finally:
            self._potential = None

    # -------------------------------------------------------------- internals
    def _eta(
        self, grid, current: Point, nxt: Point, step_cost: float, goal: Point
    ) -> float:
        """``1 / (1 + c(i,j) + h(j) - h(i))``, the excess-cost heuristic."""
        if self._potential is not None:
            width = grid.width
            h_next = self._potential[nxt[1] * width + nxt[0]]
            h_cur = self._potential[current[1] * width + current[0]]
            if h_next == _INF or h_cur == _INF:
                return 0.0
        else:  # cheap potential: octile distance to the goal
            h_next = octile(goal[0] - nxt[0], goal[1] - nxt[1])
            h_cur = octile(goal[0] - current[0], goal[1] - current[1])

        delta = step_cost + h_next - h_cur
        if delta < 0.0:  # floating-point noise on a consistent potential
            delta = 0.0
        return 1.0 / (1.0 + delta)
