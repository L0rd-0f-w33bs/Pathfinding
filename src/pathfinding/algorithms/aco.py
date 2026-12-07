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

Status: SKELETON.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

from pathfinding.algorithms.base import Point, SearchAlgorithm, SearchResult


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

    def for_run(self, run: int) -> "AntColony":
        """Return a fresh colony with ``seed=run``.

        The benchmark uses this so the 30 runs are 30 independent samples
        instead of the same seed repeated 30 times.
        """
        return AntColony(
            replace(self.params, seed=run),
            allow_corner_cutting=self.allow_corner_cutting,
        )

    def solve(self, grid, start: Point, goal: Point) -> SearchResult:
        """Run ACO and return the best path found.

        TODO(core):
            1. Initialise pheromone tau (sparse dict of edges or a matrix).
            2. Each iteration: every ant builds a path
               (``_construct_path``), score it, update the best.
            3. Evaporate + deposit pheromone (``_evaporate``, ``_deposit``).
            4. Stop on ``max_iterations`` or ``time_budget_ms``.
            5. Return the best path; if none is valid, success=False.
        """
        raise NotImplementedError("AntColony.solve: TODO (README section 7.4)")

    # -------------------------------------------------------------- internals
    def _construct_path(self, grid, start: Point, goal: Point, rng) -> list[Point] | None:
        """Build one ant path; None if the ant fails.

        TODO(core): roulette-wheel selection, cycle prevention, dead-end handling.
        """
        raise NotImplementedError("AntColony._construct_path: TODO")

    def _select_next(self, grid, current: Point, visited: set[Point], goal: Point, rng):
        """Pick the next cell from pheromone x heuristic.

        TODO(core): return None when no legal neighbour remains.
        """
        raise NotImplementedError("AntColony._select_next: TODO")

    def _evaporate(self) -> None:
        """tau <- (1 - rho) * tau. TODO(core)."""
        raise NotImplementedError("AntColony._evaporate: TODO")

    def _deposit(self, path: list[Point], cost: float) -> None:
        """Add pheromone along every edge of the path. TODO(core)."""
        raise NotImplementedError("AntColony._deposit: TODO")
