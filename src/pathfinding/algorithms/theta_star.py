"""Theta* - any-angle path planning on grids.

Data structures:
    open        : heapq
    g_score     : dict[Point, float]
    parent      : dict[Point, Point]
    closed      : set[Point]
    los(grid, a, b) -> bool        # see pathfinding.los

Pseudocode (Nash et al., JAIR 2010):
    while open:
        s <- pop_min(open)
        if s == goal: return reconstruct(s)
        if s in closed: continue
        closed.add(s); expanded += 1
        for s' in neighbors(s):
            if s' in closed: continue
            # PATH 2 (any-angle)
            if los(parent[s], s'):
                if g[parent[s]] + c(parent[s], s') < g[s']:
                    g[s']  <- g[parent[s]] + c(parent[s], s')
                    parent[s'] <- parent[s]
                    push(s')
            # PATH 1 (continue from s)
            if g[s] + c(s, s') < g[s']:
                g[s']  <- g[s] + c(s, s')
                parent[s'] <- s
                push(s')

Analysis required for the report:
    - Heuristic: Euclidean (admissible for the any-angle search space).
    - Theta* is NOT guaranteed optimal; provide a concrete counterexample
      (e.g. when the LOS test is more conservative than the grid move rules,
      or due to expansion order).
    - LOS cost: every parent update calls LOS => direct runtime impact.
    - Completeness: yes, on a finite graph with positive edge costs.
"""

from __future__ import annotations

import heapq
import math
from typing import Callable

from pathfinding.algorithms.base import Point, SearchAlgorithm, SearchResult, Timer
from pathfinding.heuristics import euclidean
from pathfinding.los import make_los_checker

# Two g-values closer than this are treated as equal. It keeps floating
# point noise from re-inserting the same node again and again.
EPS = 1e-9


class ThetaStar(SearchAlgorithm):
    """Theta* with a supercover LOS check."""

    name = "thetastar"

    def __init__(
        self,
        *,
        los_strategy: str = "supercover",
        allow_corner_cutting: bool = False,
    ) -> None:
        super().__init__(allow_corner_cutting=allow_corner_cutting)
        # Theta* is defined in the any-angle search space, where the straight-
        # line (Euclidean) distance is the admissible lower bound on path
        # cost. Grid heuristics such as octile can overestimate an any-angle
        # path, so this algorithm intentionally has no heuristic override.
        self.heuristic_name = "euclidean"
        self.heuristic = euclidean
        self.los: Callable = make_los_checker(los_strategy)

        # State of the search in progress. ``update_vertex`` reads and writes
        # these, so it can be tested on its own.
        self._grid = None
        self._g: dict[Point, float] = {}
        self._parent: dict[Point, Point] = {}
        self.los_calls = 0

    def h(self, x: int, y: int, goal: Point) -> float:
        return self.heuristic(x - goal[0], y - goal[1])

    def solve(self, grid, start: Point, goal: Point) -> SearchResult:
        """Find an any-angle path from ``start`` to ``goal``."""
        error = self.check_endpoints(grid, start, goal)
        if error is not None:
            return self.make_result(success=False, error=error)

        if start == goal:
            return self.make_result(success=True, path=[start], cost=0.0)

        self._grid = grid
        self._g = {start: 0.0}
        self._parent = {start: start}
        self.los_calls = 0

        # Heap entries are (f, -g, counter, point). The counter keeps the
        # tuple comparison from reaching the point itself, and -g prefers
        # deeper nodes when two f-values are equal.
        open_heap: list[tuple[float, float, int, Point]] = []
        counter = 0
        heapq.heappush(
            open_heap, (self.h(start[0], start[1], goal), 0.0, counter, start)
        )
        counter += 1

        closed: set[Point] = set()
        expanded = 0
        generated = 1

        with Timer() as timer:
            while open_heap:
                _, neg_g, _, s = heapq.heappop(open_heap)

                if s in closed:
                    continue
                if -neg_g > self._g[s] + EPS:
                    # An older, worse entry for s; a better one was pushed
                    # after it.
                    continue

                if s == goal:
                    break

                closed.add(s)
                expanded += 1

                for nx, ny, _step_cost in grid.neighbors(
                    s[0], s[1], allow_corner_cutting=self.allow_corner_cutting
                ):
                    nxt = (nx, ny)
                    if nxt in closed:
                        continue

                    if nxt not in self._g:
                        generated += 1

                    if self.update_vertex(s, nxt):
                        g_new = self._g[nxt]
                        heapq.heappush(
                            open_heap,
                            (
                                g_new + self.h(nxt[0], nxt[1], goal),
                                -g_new,
                                counter,
                                nxt,
                            ),
                        )
                        counter += 1

        runtime_ms = timer.elapsed_ms

        if goal not in self._g:
            return self.make_result(
                success=False,
                expanded=expanded,
                generated=generated,
                runtime_ms=runtime_ms,
                los_calls=self.los_calls,
            )

        path = self.reconstruct_path(self._parent, start, goal)
        if not path:
            return self.make_result(
                success=False,
                expanded=expanded,
                generated=generated,
                runtime_ms=runtime_ms,
                los_calls=self.los_calls,
            )

        return self.make_result(
            success=True,
            path=path,
            cost=self._g[goal],
            expanded=expanded,
            generated=generated,
            runtime_ms=runtime_ms,
            los_calls=self.los_calls,
        )

    # -------------------------------------------------------------- internals
    def update_vertex(self, s: Point, s_prime: Point) -> bool:
        """Recompute g[s'] via PATH1/PATH2; return True if it decreased.

        It expects a search started by ``solve``: the g-values, the parents
        and the grid are read from ``self``.
        """
        g = self._g
        parent = self._parent
        best = g.get(s_prime, math.inf)
        improved = False

        # PATH 2: keep the direction of s's parent if the straight segment
        # is free. This is the any-angle shortcut.
        p = parent[s]
        self.los_calls += 1
        if self.los(self._grid, p, s_prime):
            new_g = g[p] + math.dist(p, s_prime)
            if new_g + EPS < best:
                g[s_prime] = new_g
                parent[s_prime] = p
                best = new_g
                improved = True

        # PATH 1: normal A* move from s to s'.
        new_g = g[s] + math.dist(s, s_prime)
        if new_g + EPS < best:
            g[s_prime] = new_g
            parent[s_prime] = s
            improved = True

        return improved
