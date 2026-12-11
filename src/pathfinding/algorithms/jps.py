"""JPS - Jump Point Search (Harabor & Grastien, AAAI 2011 / JAIR 2014).

JPS speeds up A* on uniform-cost 8-connected grids by eliminating path
symmetry. Instead of expanding every neighbor cell, it prunes symmetric
neighbors and "jumps" along straight (cardinal or diagonal) directions until
it hits a jump point (a cell with a forced neighbor, a diagonal cell whose
cardinal sub-jump finds a jump point, or the goal).

Movement model (README section 3):
    - orthogonal cost 1, diagonal cost sqrt(2);
    - corner cutting is FORBIDDEN (strict no-corner-cutting JPS rules);
    - coordinates are (x, y) = (column, row).

Strict no-corner-cutting pruning rules:
    - Diagonal arrival (dx, dy): 3 natural neighbors (dx, 0), (0, dy), and
      (dx, dy) [the diagonal step requires both orthogonal cells free].
      There are ZERO forced neighbors on diagonal arrival when corner cutting
      is forbidden.
    - Cardinal arrival, e.g. horizontal (dx, 0): 1 natural neighbor (dx, 0).
      For s in (-1, 1), if (x - dx, y + s) is blocked and (x, y + s) is free,
      then (x, y + s) is a forced orthogonal neighbor; if (x + dx, y) and
      (x + dx, y + s) are also free, (x + dx, y + s) is a forced diagonal
      neighbor. Vertical (0, dy) is symmetric.
"""

from __future__ import annotations

import heapq

from pathfinding.algorithms.base import Point, SearchAlgorithm, SearchResult, Timer
from pathfinding.grid import BLOCKED_CHARS
from pathfinding.heuristics import get_heuristic
from pathfinding.movement import SQRT2

EPS = 1e-12
INF = float("inf")


def _sign(delta: int) -> int:
    if delta > 0:
        return 1
    if delta < 0:
        return -1
    return 0


class JPS(SearchAlgorithm):
    """Jump Point Search (8-connected, octile heuristic, no corner cutting)."""

    name = "jps"

    def __init__(
        self,
        *,
        heuristic: str = "octile",
        tie_break: str = "h",
        use_jump_cache: bool = False,
    ) -> None:
        super().__init__(allow_corner_cutting=False)  # JPS assumes no cutting
        if tie_break not in {"h", "none"}:
            raise ValueError("tie_break must be 'h' or 'none'")
        self.heuristic_name = heuristic
        self.heuristic = get_heuristic(heuristic)
        self.tie_break = tie_break
        self.use_jump_cache = use_jump_cache

        self._jump_calls: int = 0
        self._cells_scanned: int = 0
        self._jump_cache: dict[tuple[int, int, int, int], Point | None] = {}

    def h(self, x: int, y: int, goal: Point) -> float:
        return self.heuristic(x - goal[0], y - goal[1])

    def solve(self, grid, start: Point, goal: Point) -> SearchResult:
        """Find an optimal grid path from ``start`` to ``goal`` using JPS."""
        error = self.check_endpoints(grid, start, goal)
        if error is not None:
            return self.make_result(success=False, runtime_ms=0.0, error=error)

        if start == goal:
            return self.make_result(
                success=True,
                path=[start],
                cost=0.0,
                expanded=0,
                generated=0,
                runtime_ms=0.0,
                max_open=0,
                jump_points=1,
                jump_calls=0,
                cells_scanned=0,
                heuristic=self.heuristic_name,
                tie_break=self.tie_break,
                use_jump_cache=self.use_jump_cache,
            )

        self._jump_calls = 0
        self._cells_scanned = 0
        self._jump_cache = {}

        g_score: dict[Point, float] = {start: 0.0}
        parent: dict[Point, Point | None] = {start: None}
        closed: set[Point] = set()

        h_start = self.h(start[0], start[1], goal)
        tie_start = h_start if self.tie_break == "h" else 0.0
        open_heap: list[tuple[float, float, int, float, Point]] = [
            (h_start, tie_start, 0, 0.0, start)
        ]
        counter = 1
        expanded = 0
        generated = 1
        max_open = 1

        success = False
        jp_path: list[Point] = []
        cost = INF

        with Timer() as timer:
            while open_heap:
                _f, _tie, _seq, g_at_push, node = heapq.heappop(open_heap)
                current_g = g_score.get(node, INF)

                # Lazy deletion: a strictly better path to node was already found.
                if g_at_push > current_g + EPS:
                    continue
                if node in closed:
                    continue

                if node == goal:
                    jp_path = self.reconstruct_path(parent, start, goal)
                    if jp_path:
                        success = True
                        cost = current_g
                    break

                closed.add(node)
                expanded += 1

                p = parent[node]
                if p is None:
                    in_dx, in_dy = 0, 0
                else:
                    in_dx = _sign(node[0] - p[0])
                    in_dy = _sign(node[1] - p[1])

                for nxt in self._pruned_successors(grid, node, in_dx, in_dy):
                    dir_x = nxt[0] - node[0]
                    dir_y = nxt[1] - node[1]
                    jp = self._jump(grid, node, dir_x, dir_y, goal)
                    if jp is None or jp in closed:
                        continue

                    if dir_x != 0 and dir_y != 0:
                        dist = abs(jp[0] - node[0]) * SQRT2
                    else:
                        dist = float(abs(jp[0] - node[0]) + abs(jp[1] - node[1]))

                    tentative_g = current_g + dist
                    if tentative_g + EPS < g_score.get(jp, INF):
                        g_score[jp] = tentative_g
                        parent[jp] = node

                        h_value = self.h(jp[0], jp[1], goal)
                        f_value = tentative_g + h_value
                        tie = h_value if self.tie_break == "h" else 0.0
                        heapq.heappush(
                            open_heap,
                            (f_value, tie, counter, tentative_g, jp),
                        )
                        counter += 1
                        generated += 1

                if len(open_heap) > max_open:
                    max_open = len(open_heap)

        full_path = self._expand_jump_path(jp_path) if success else []
        return self.make_result(
            success=success,
            path=full_path,
            cost=cost,
            expanded=expanded,
            generated=generated,
            runtime_ms=timer.elapsed_ms,
            max_open=max_open,
            jump_points=len(jp_path),
            jump_calls=self._jump_calls,
            cells_scanned=self._cells_scanned,
            heuristic=self.heuristic_name,
            tie_break=self.tie_break,
            use_jump_cache=self.use_jump_cache,
        )

    # -------------------------------------------------------------- internals
    @staticmethod
    def _is_walkable(cells: tuple[str, ...], w: int, h: int, x: int, y: int) -> bool:
        return 0 <= x < w and 0 <= y < h and cells[y][x] not in BLOCKED_CHARS

    @staticmethod
    def _has_cardinal_forced_neighbor(
        cells: tuple[str, ...],
        w: int,
        h: int,
        x: int,
        y: int,
        dx: int,
        dy: int,
    ) -> bool:
        """Return True if (x, y) arrived from (x - dx, y - dy) has a forced neighbor."""
        blocked = BLOCKED_CHARS
        if dx != 0:
            prev_x = x - dx
            if 0 <= prev_x < w:
                if y + 1 < h and cells[y + 1][prev_x] in blocked and cells[y + 1][x] not in blocked:
                    return True
                if y - 1 >= 0 and cells[y - 1][prev_x] in blocked and cells[y - 1][x] not in blocked:
                    return True
            else:
                if y + 1 < h and cells[y + 1][x] not in blocked:
                    return True
                if y - 1 >= 0 and cells[y - 1][x] not in blocked:
                    return True
            return False

        prev_y = y - dy
        if 0 <= prev_y < h:
            if x + 1 < w and cells[prev_y][x + 1] in blocked and cells[y][x + 1] not in blocked:
                return True
            if x - 1 >= 0 and cells[prev_y][x - 1] in blocked and cells[y][x - 1] not in blocked:
                return True
        else:
            if x + 1 < w and cells[y][x + 1] not in blocked:
                return True
            if x - 1 >= 0 and cells[y][x - 1] not in blocked:
                return True
        return False

    def _pruned_successors(self, grid, node: Point, dx: int, dy: int) -> list[Point]:
        """Generate legal successor directions after JPS pruning (no corner cutting)."""
        x, y = node
        if dx == 0 and dy == 0:
            return [
                (nx, ny)
                for nx, ny, _ in grid.neighbors(x, y, allow_corner_cutting=False)
            ]

        cells = grid.cells
        w = grid.width
        h = grid.height
        blocked = BLOCKED_CHARS
        successors: list[Point] = []

        if dx != 0 and dy != 0:
            # Diagonal arrival: 3 natural neighbors, 0 forced neighbors.
            fx_ok = 0 <= x + dx < w and cells[y][x + dx] not in blocked
            fy_ok = 0 <= y + dy < h and cells[y + dy][x] not in blocked
            if fx_ok:
                successors.append((x + dx, y))
            if fy_ok:
                successors.append((x, y + dy))
            if fx_ok and fy_ok and cells[y + dy][x + dx] not in blocked:
                successors.append((x + dx, y + dy))
            return successors

        if dx != 0:
            # Horizontal arrival: natural forward + symmetric forced neighbors.
            fx_ok = 0 <= x + dx < w and cells[y][x + dx] not in blocked
            if fx_ok:
                successors.append((x + dx, y))
            prev_x = x - dx
            for s in (-1, 1):
                ny = y + s
                if not (0 <= ny < h) or cells[ny][x] in blocked:
                    continue
                prev_blocked = not (0 <= prev_x < w) or cells[ny][prev_x] in blocked
                if prev_blocked:
                    successors.append((x, ny))
                    if fx_ok and cells[ny][x + dx] not in blocked:
                        successors.append((x + dx, ny))
            return successors

        # Vertical arrival (dy != 0): natural forward + symmetric forced neighbors.
        fy_ok = 0 <= y + dy < h and cells[y + dy][x] not in blocked
        if fy_ok:
            successors.append((x, y + dy))
        prev_y = y - dy
        for s in (-1, 1):
            nx = x + s
            if not (0 <= nx < w) or cells[y][nx] in blocked:
                continue
            prev_blocked = not (0 <= prev_y < h) or cells[prev_y][nx] in blocked
            if prev_blocked:
                successors.append((nx, y))
                if fy_ok and cells[y + dy][nx] not in blocked:
                    successors.append((nx, y + dy))
        return successors

    def _jump(self, grid, node: Point, dx: int, dy: int, goal: Point) -> Point | None:
        """Iteratively jump from ``node`` along ``(dx, dy)`` to a jump point or goal."""
        self._jump_calls += 1
        key = (node[0], node[1], dx, dy)
        if self.use_jump_cache and key in self._jump_cache:
            return self._jump_cache[key]

        cells = grid.cells
        w = grid.width
        h = grid.height
        if dx == 0 or dy == 0:
            res = self._jump_cardinal(cells, w, h, node[0], node[1], dx, dy, goal)
        else:
            res = self._jump_diagonal(cells, w, h, node[0], node[1], dx, dy, goal)

        if self.use_jump_cache:
            self._jump_cache[key] = res
        return res

    def _jump_cardinal(
        self,
        cells: tuple[str, ...],
        w: int,
        h: int,
        x: int,
        y: int,
        dx: int,
        dy: int,
        goal: Point,
    ) -> Point | None:
        """Scan straight along cardinal (dx, dy) until obstacle, goal, or forced neighbor."""
        if self.use_jump_cache:
            key = (x, y, dx, dy)
            if key in self._jump_cache:
                return self._jump_cache[key]

        blocked = BLOCKED_CHARS
        gx, gy = goal
        scanned = 0
        cx, cy = x + dx, y + dy
        result: Point | None = None

        if dx != 0:
            while 0 <= cx < w and cells[cy][cx] not in blocked:
                scanned += 1
                if cx == gx and cy == gy:
                    result = (cx, cy)
                    break
                prev_x = cx - dx
                if 0 <= prev_x < w:
                    if (cy + 1 < h and cells[cy + 1][prev_x] in blocked and cells[cy + 1][cx] not in blocked) or (
                        cy - 1 >= 0 and cells[cy - 1][prev_x] in blocked and cells[cy - 1][cx] not in blocked
                    ):
                        result = (cx, cy)
                        break
                else:
                    if (cy + 1 < h and cells[cy + 1][cx] not in blocked) or (
                        cy - 1 >= 0 and cells[cy - 1][cx] not in blocked
                    ):
                        result = (cx, cy)
                        break
                cx += dx
        else:
            while 0 <= cy < h and cells[cy][cx] not in blocked:
                scanned += 1
                if cx == gx and cy == gy:
                    result = (cx, cy)
                    break
                prev_y = cy - dy
                if 0 <= prev_y < h:
                    if (cx + 1 < w and cells[prev_y][cx + 1] in blocked and cells[cy][cx + 1] not in blocked) or (
                        cx - 1 >= 0 and cells[prev_y][cx - 1] in blocked and cells[cy][cx - 1] not in blocked
                    ):
                        result = (cx, cy)
                        break
                else:
                    if (cx + 1 < w and cells[cy][cx + 1] not in blocked) or (
                        cx - 1 >= 0 and cells[cy][cx - 1] not in blocked
                    ):
                        result = (cx, cy)
                        break
                cy += dy

        self._cells_scanned += scanned
        if self.use_jump_cache:
            self._jump_cache[(x, y, dx, dy)] = result
        return result

    def _jump_diagonal(
        self,
        cells: tuple[str, ...],
        w: int,
        h: int,
        x: int,
        y: int,
        dx: int,
        dy: int,
        goal: Point,
    ) -> Point | None:
        """Scan diagonally along (dx, dy) obeying strict no-corner-cutting."""
        blocked = BLOCKED_CHARS
        gx, gy = goal
        cx, cy = x, y

        while True:
            nx = cx + dx
            ny = cy + dy
            if not (0 <= nx < w and 0 <= ny < h):
                return None
            # Strict no corner cutting: target and both orthogonal neighbors must be free.
            if (
                cells[ny][nx] in blocked
                or cells[cy][nx] in blocked
                or cells[ny][cx] in blocked
            ):
                return None

            self._cells_scanned += 1
            if nx == gx and ny == gy:
                return (nx, ny)

            # Diagonal jump point condition: at least one cardinal sub-jump succeeds.
            if (
                self._jump_cardinal(cells, w, h, nx, ny, dx, 0, goal) is not None
                or self._jump_cardinal(cells, w, h, nx, ny, 0, dy, goal) is not None
            ):
                return (nx, ny)

            cx, cy = nx, ny

    @staticmethod
    def _expand_jump_path(jump_path: list[Point]) -> list[Point]:
        """Expand collinear jump segments into unit 8-connected steps."""
        if len(jump_path) <= 1:
            return list(jump_path)

        full: list[Point] = [jump_path[0]]
        for (ax, ay), (bx, by) in zip(jump_path, jump_path[1:]):
            dx = _sign(bx - ax)
            dy = _sign(by - ay)
            cx, cy = ax, ay
            while (cx, cy) != (bx, by):
                cx += dx
                cy += dy
                full.append((cx, cy))
        return full
