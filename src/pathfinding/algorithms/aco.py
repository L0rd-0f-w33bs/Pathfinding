"""ACO - Ant Colony Optimization for grid pathfinding.

Model (README section 7.4):
    - Each ant builds one path from start to goal, moving in 8 directions.
    - Pheromone is deposited on edges (current_cell -> neighbour).
    - Heuristic information eta = 1 / (1 + distance_to_goal).
    - Edge selection probability:
          p(i -> j) ~ tau[i][j]^alpha * eta[i][j]^beta
      normalised over legal neighbours not already in the current path.
    - Evaporation: tau <- (1 - rho) * tau.
    - Deposit: tau[best] <- tau[best] + Q / cost(best) (or the ACS variant).
    - Stopping: max_iterations or time_budget_ms.

Metric counting:
    - ``evaluations`` = number of complete paths built by an ant (failed
      constructions are not counted).
    - There is no meaningful ``nodes expanded``; report "n/a".

Design constraints (important):
    - Prevent cycles: never revisit a cell already on the current path (or
      cap the path length).
    - Handle dead ends: if no legal neighbour remains, the ant fails.
    - If the next move cannot reach the goal, truncate and mark the ant as
      failed instead of returning an invalid path.
    - Only return a path when every move is legal under the movement model.

Suggested parameters (tune on the TUNE split only, never on the report split):
    n_ants=30, alpha=1.0, beta=2.0..3.0, rho=0.1, Q=100, max_iterations=200.

Implementation notes (how the spec above is realised):
    * Pheromone is stored on **directed** edges ``(cell -> neighbour)`` because
      the value of leaving a cell depends on the direction of travel.
    * The table is **sparse**: only edges touched by a deposit are stored. An
      untouched edge keeps the initial value ``tau0 = 1``.
    * Evaporation is applied **lazily**. Storing ``tau_scaled = tau / (1-rho)^t``
      makes the multiplicative decay a global factor, so one iteration costs
      ``O(touched edges)`` instead of ``O(number of edges)`` on a 512x512 map
      (262k cells, ~1.8M edges). Reading an edge gives
      ``tau = tau_scaled * (1-rho)^t``, which is exactly the value the eager
      update would produce; see ``_tau`` / ``_evaporate`` / ``_deposit``.
    * ``_eta`` is a protected hook. ``AntColony`` uses the formula from the
      model above; :class:`pathfinding.algorithms.aco_informed.InformedAntColony`
      overrides it with a cost-to-go potential (README extension: hybrid A*-ACO).
    * Ants that exceed ``step_limit`` are marked failed (the spec allows capping
      the path length). The limit is ``4 * (width + height) + 64`` (capped by
      the number of cells): a **map-scale** bound, because in a maze the
      optimal path can be many times longer than the straight-line distance.
      It is reported in ``extra["step_limit"]``.
"""

from __future__ import annotations

import math
import random
import time
from dataclasses import dataclass, replace

from pathfinding.algorithms.base import Point, SearchAlgorithm, SearchResult, Timer
from pathfinding.heuristics import octile
from pathfinding.movement import move_cost

#: Initial pheromone of an edge that has never received a deposit.
TAU0: float = 1.0
#: Smallest decay factor kept explicitly; below it tau is treated as zero.
_DECAY_FLOOR: float = 1e-300
#: g-values closer than this are treated as equal.
EPS: float = 1e-12


@dataclass(frozen=True)
class ACParams:
    """ACO parameters. The seed is fixed for reproducibility."""

    n_ants: int = 30
    alpha: float = 1.0
    beta: float = 2.5
    rho: float = 0.1
    q: float = 100.0
    max_iterations: int = 200
    time_budget_ms: float | None = None
    seed: int = 0

    def __post_init__(self) -> None:
        if self.n_ants <= 0:
            raise ValueError("n_ants must be > 0")
        if not 0.0 < self.rho <= 1.0:
            raise ValueError("rho must be in (0, 1]")
        if self.alpha < 0 or self.beta < 0:
            raise ValueError("alpha/beta must be >= 0")
        if self.max_iterations <= 0:
            raise ValueError("max_iterations must be > 0")
        if self.time_budget_ms is not None and self.time_budget_ms <= 0:
            raise ValueError("time_budget_ms must be > 0 or None")


class AntColony(SearchAlgorithm):
    """ACO for single-agent grid pathfinding."""

    name = "aco"
    stochastic = True

    def __init__(
        self,
        params: ACParams | None = None,
        *,
        allow_corner_cutting: bool = False,
    ) -> None:
        super().__init__(allow_corner_cutting=allow_corner_cutting)
        self.params = params or ACParams()

        # Search state, reset at the beginning of every ``solve`` call so the
        # same instance can be reused (``benchmark`` calls ``for_run``, but the
        # CLI may call ``solve`` repeatedly).
        self._n_cells: int = 0
        self._width: int = 0
        self._tau_scaled: dict[int, float] = {}
        self._decay: float = 1.0
        self._inv_decay: float = 1.0
        self._clock: int = 0
        self._step_limit: int = 0

    def for_run(self, run: int) -> "AntColony":
        """Return a fresh colony with ``seed=run``.

        The benchmark uses this so the 30 runs are 30 independent samples
        instead of the same seed repeated 30 times.
        """
        return AntColony(
            replace(self.params, seed=run),
            allow_corner_cutting=self.allow_corner_cutting,
        )

    def make_result(self, **kwargs) -> SearchResult:
        """Build a result with ``expanded=None`` (ACO has no node-expansion metric).

        README section 7.4: ACO reports "n/a" for nodes expanded, never 0,
        so the value cannot be mistaken for a real count when compared with
        A*/Theta*/JPS.
        """
        kwargs.setdefault("expanded", None)
        return super().make_result(**kwargs)

    # ------------------------------------------------------------------ public
    def solve(self, grid, start: Point, goal: Point) -> SearchResult:
        """Run ACO and return the best path found.

        Returns ``success=False`` (never raises) when no complete path was
        built within the iteration/time budget.
        """
        error = self.check_endpoints(grid, start, goal)
        if error is not None:
            return self.make_result(success=False, error=error)

        if start == goal:
            return self.make_result(success=True, path=[start], cost=0.0)

        params = self.params
        rng = random.Random(params.seed)
        self._reset(grid, start, goal)

        deadline = (
            None
            if params.time_budget_ms is None
            else time.perf_counter() + params.time_budget_ms / 1000.0
        )

        best_path: list[Point] = []
        best_cost = math.inf
        history: list[float] = []
        evaluations = 0
        constructions = 0
        first_solution_iteration: int | None = None
        iterations_done = 0

        with Timer() as timer:
            for iteration in range(params.max_iterations):
                if deadline is not None and time.perf_counter() >= deadline:
                    break

                for _ in range(params.n_ants):
                    if deadline is not None and time.perf_counter() >= deadline:
                        break
                    constructions += 1
                    path = self._construct_path(grid, start, goal, rng)
                    if path is None:
                        continue
                    evaluations += 1
                    cost = _path_cost(path)
                    if cost < best_cost - EPS:
                        best_cost = cost
                        best_path = path
                        if first_solution_iteration is None:
                            first_solution_iteration = iteration

                self._evaporate()
                if best_path:
                    # README 7.4: deposit only along the best-so-far path.
                    self._deposit(best_path, best_cost)
                history.append(best_cost)
                iterations_done = iteration + 1

        runtime_ms = timer.elapsed_ms
        extra = {
            "iterations": iterations_done,
            "constructions": constructions,
            "first_solution_iteration": first_solution_iteration,
            "step_limit": self._step_limit,
            "tau_edges": len(self._tau_scaled),
            "history": history,
        }
        if not best_path:
            return self.make_result(
                success=False,
                evaluations=evaluations,
                runtime_ms=runtime_ms,
                **extra,
            )
        return self.make_result(
            success=True,
            path=best_path,
            cost=best_cost,
            evaluations=evaluations,
            runtime_ms=runtime_ms,
            **extra,
        )

    # -------------------------------------------------------------- internals
    def _reset(self, grid, start: Point, goal: Point) -> None:
        """Clear pheromone and derive the per-ant step limit.

        The limit is a **map-scale** bound, ``4 * (width + height) + 64``, and
        not a multiple of the straight-line distance: in a maze the optimal
        path can be 5-10x longer than the octile distance to the goal, so a
        distance-based cap would truncate legal (and even optimal) paths and
        make the colony fail for the wrong reason.
        """
        self._n_cells = grid.width * grid.height
        self._width = grid.width
        self._tau_scaled = {}
        self._decay = 1.0
        self._inv_decay = 1.0
        self._clock = 0
        self._step_limit = min(
            self._n_cells, 4 * (grid.width + grid.height) + 64
        )

    def _construct_path(
        self, grid, start: Point, goal: Point, rng
    ) -> list[Point] | None:
        """Build one ant path; ``None`` if the ant fails.

        The ant stops successfully on the goal, and fails when it enters a
        cell with no legal unvisited neighbour or when it exceeds the step
        limit (the spec allows capping the path length).
        """
        path: list[Point] = [start]
        visited: set[Point] = {start}
        current = start
        limit = self._step_limit

        while current != goal:
            if len(path) > limit:
                return None
            nxt = self._select_next(grid, current, visited, goal, rng)
            if nxt is None:
                return None
            path.append(nxt)
            visited.add(nxt)
            current = nxt
        return path

    def _select_next(
        self, grid, current: Point, visited: set[Point], goal: Point, rng
    ) -> Point | None:
        """Pick the next cell from pheromone x heuristic (roulette wheel).

        Returns ``None`` when no legal neighbour remains (dead end).
        """
        candidates: list[Point] = []
        weights: list[float] = []
        total = 0.0

        for nx, ny, step_cost in grid.neighbors(
            current[0], current[1],
            allow_corner_cutting=self.allow_corner_cutting,
        ):
            nxt = (nx, ny)
            if nxt in visited:
                continue
            eta = self._eta(grid, current, nxt, step_cost, goal)
            if eta <= 0.0:
                continue
            tau = self._tau(current, nxt)
            weight = self._weight(tau, eta)
            if weight <= 0.0 or not math.isfinite(weight):
                continue
            candidates.append(nxt)
            weights.append(weight)
            total += weight

        if not candidates:
            return None
        if total <= 0.0:
            return rng.choice(candidates)

        threshold = rng.random() * total
        cumulative = 0.0
        for nxt, weight in zip(candidates, weights):
            cumulative += weight
            if threshold <= cumulative:
                return nxt
        return candidates[-1]

    def _weight(self, tau: float, eta: float) -> float:
        """``tau^alpha * eta^beta`` with cheap special cases for 0 and 1."""
        alpha, beta = self.params.alpha, self.params.beta
        if alpha == 1.0:
            tau_term = tau
        elif alpha == 0.0:
            tau_term = 1.0
        else:
            tau_term = tau**alpha
        if beta == 1.0:
            eta_term = eta
        elif beta == 0.0:
            eta_term = 1.0
        else:
            eta_term = eta**beta
        return tau_term * eta_term

    def _eta(
        self, grid, current: Point, nxt: Point, step_cost: float, goal: Point
    ) -> float:
        """Heuristic information of the edge ``current -> nxt``.

        Model (README 7.4): ``eta = 1 / (1 + distance_to_goal)`` where the
        distance is the octile distance from the candidate cell to the goal
        (the same admissible metric A* uses). Overridden by the informed
        variant; kept as a hook so the ablation touches no other code.
        """
        return 1.0 / (1.0 + octile(goal[0] - nxt[0], goal[1] - nxt[1]))

    # ------------------------------------------------------------ pheromone
    def _edge_key(self, a: Point, b: Point) -> int:
        """Pack a directed edge into one integer key (compact and fast)."""
        return (a[1] * self._width + a[0]) * self._n_cells + (b[1] * self._width + b[0])

    def _tau(self, a: Point, b: Point) -> float:
        """Current pheromone of edge ``a -> b`` (lazy evaporation applied)."""
        scaled = self._tau_scaled.get(self._edge_key(a, b), TAU0)
        return scaled * self._decay

    def _evaporate(self) -> None:
        """Advance one evaporation step.

        ``tau_scaled[e] = tau[e] / (1-rho)^t``; decaying every edge is
        therefore just moving the clock, which keeps the cost per iteration
        proportional to the number of touched edges instead of the number of
        edges in the map.
        """
        self._clock += 1
        factor = (1.0 - self.params.rho) ** self._clock
        if factor < _DECAY_FLOOR:
            factor = _DECAY_FLOOR
        self._decay = factor
        self._inv_decay = 1.0 / factor

    def _deposit(self, path: list[Point], cost: float) -> None:
        """Add ``q / cost`` to every edge of ``path``."""
        if not path or not math.isfinite(cost) or cost <= 0.0:
            return
        amount = self.params.q / cost
        delta = amount * self._inv_decay
        n_cells = self._n_cells
        width = self._width
        tau = self._tau_scaled
        for a, b in zip(path, path[1:]):
            key = (a[1] * width + a[0]) * n_cells + (b[1] * width + b[0])
            tau[key] = tau.get(key, TAU0) + delta


def _path_cost(path: list[Point]) -> float:
    """Length of a cell-to-cell path under the movement model."""
    total = 0.0
    for (x0, y0), (x1, y1) in zip(path, path[1:]):
        total += move_cost(x1 - x0, y1 - y0)
    return total
