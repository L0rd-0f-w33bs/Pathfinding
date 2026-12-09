"""A* on an 8-connected grid with the octile heuristic.

Movement model (README section 3):
    - orthogonal cost 1, diagonal cost sqrt(2);
    - corner cutting is forbidden by default;
    - coordinates are (x, y) = (column, row).

Search structures:
    open        : min-heap of ``(f, tie, counter, g_at_push, point)``
    g_score     : dict[point, best known g]
    parent      : dict[point, predecessor]
    closed      : set[point] already expanded

The heap stores ``g_at_push`` so an entry can be discarded when a better path
to the same point was found after it was pushed (lazy deletion; no decrease-key).
``counter`` is a monotonically increasing tie-breaker so heap tuples never need
to compare coordinate tuples.

Optimality:
    Octile is admissible and consistent for this movement model:
        h(n) <= h*(n),
        h(u) <= c(u, v) + h(v) for every legal edge.
    Therefore the first time the goal is popped, its g-value is optimal and
    each node is expanded at most once. The implementation also exposes
    ``tie_break="h"`` (lower h first, fewer expansions on ties) and
    ``tie_break="none"`` for an ablation.

Metrics:
    - ``expanded``: nodes popped and expanded (the goal pop is not counted);
    - ``generated``: heap insertions, including the initial start entry;
    - ``max_open``: largest heap size observed.

Complexity:
    O(|E| log |V|) time with a binary heap, O(|V|) memory for g/parent/closed
    (plus the heap). On a 512x512 MovingAI map this is the baseline used by
    the benchmark and by the Theta*/JPS comparisons.
"""

from __future__ import annotations

import heapq

from pathfinding.algorithms.base import Point, SearchAlgorithm, SearchResult, Timer
from pathfinding.heuristics import get_heuristic

EPS = 1e-12
INF = float("inf")


class AStar(SearchAlgorithm):
    """Classic A* (best-first on f = g + h)."""

    name = "astar"

    def __init__(
        self,
        *,
        heuristic: str = "octile",
        allow_corner_cutting: bool = False,
        tie_break: str = "h",  # "h" | "none"
    ) -> None:
        super().__init__(allow_corner_cutting=allow_corner_cutting)
        if tie_break not in {"h", "none"}:
            raise ValueError("tie_break must be 'h' or 'none'")
        self.heuristic_name = heuristic
        self.heuristic = get_heuristic(heuristic)
        self.tie_break = tie_break

    def h(self, x: int, y: int, goal: Point) -> float:
        return self.heuristic(x - goal[0], y - goal[1])

    def solve(self, grid, start: Point, goal: Point) -> SearchResult:
        """Find an optimal grid path from ``start`` to ``goal``.

        Returns ``success=False`` (never raises) when an endpoint is invalid
        or no path exists. ``runtime_ms`` covers the search loop only.
        """
        error = self.check_endpoints(grid, start, goal)
        if error is not None:
            return self.make_result(success=False, runtime_ms=0.0, error=error)

        if start == goal:
            return self.make_result(
                success=True,
                path=[start],
                cost=0.0,
                runtime_ms=0.0,
            )

        g_score: dict[Point, float] = {start: 0.0}
        parent: dict[Point, Point | None] = {start: None}
        closed: set[Point] = set()

        counter = 1
        expanded = 0
        generated = 1  # the start entry
        max_open = 1

        h_start = self.h(start[0], start[1], goal)
        open_heap: list[tuple[float, float, int, float, Point]] = [
            (h_start, h_start, 0, 0.0, start)
        ]

        success = False
        path: list[Point] = []
        cost = INF

        with Timer() as timer:
            while open_heap:
                _f, _tie, _seq, g_at_push, node = heapq.heappop(open_heap)
                current_g = g_score.get(node, INF)

                # Lazy deletion: a better entry for this point exists.
                if g_at_push > current_g + EPS:
                    continue
                if node in closed:
                    continue

                if node == goal:
                    path = self.reconstruct_path(parent, start, goal)
                    if path:
                        success = True
                        cost = current_g
                    break

                closed.add(node)
                expanded += 1

                x, y = node
                for nx, ny, step in grid.neighbors(
                    x, y, allow_corner_cutting=self.allow_corner_cutting
                ):
                    neighbor = (nx, ny)
                    if neighbor in closed:
                        continue

                    tentative_g = current_g + step
                    if tentative_g + EPS < g_score.get(neighbor, INF):
                        g_score[neighbor] = tentative_g
                        parent[neighbor] = node

                        h_value = self.h(nx, ny, goal)
                        f_value = tentative_g + h_value
                        tie = h_value if self.tie_break == "h" else 0.0
                        heapq.heappush(
                            open_heap,
                            (f_value, tie, counter, tentative_g, neighbor),
                        )
                        counter += 1
                        generated += 1

                if len(open_heap) > max_open:
                    max_open = len(open_heap)

        return self.make_result(
            success=success,
            path=path,
            cost=cost,
            expanded=expanded,
            generated=generated,
            runtime_ms=timer.elapsed_ms,
            max_open=max_open,
            heuristic=self.heuristic_name,
            tie_break=self.tie_break,
        )
