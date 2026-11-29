"""Algorithm package.

Every algorithm follows ``SearchAlgorithm.solve(grid, start, goal)`` and
returns a ``SearchResult``.
"""

from pathfinding.algorithms.base import SearchAlgorithm, SearchResult, Timer
from pathfinding.algorithms.astar import AStar
from pathfinding.algorithms.theta_star import ThetaStar
from pathfinding.algorithms.jps import JPS
from pathfinding.algorithms.aco import ACParams, AntColony

ALGORITHMS: dict[str, type[SearchAlgorithm]] = {
    "astar": AStar,
    "thetastar": ThetaStar,
    "jps": JPS,
    "aco": AntColony,
}


def make_algorithm(name: str, **kwargs) -> SearchAlgorithm:
    """Factory creating an algorithm by name (used by CLI/benchmark)."""
    try:
        cls = ALGORITHMS[name]
    except KeyError:
        raise ValueError(
            f"Unsupported algorithm: {name!r}. Choose one of {sorted(ALGORITHMS)}"
        ) from None
    return cls(**kwargs)


__all__ = [
    "ALGORITHMS",
    "ACParams",
    "AntColony",
    "AStar",
    "JPS",
    "SearchAlgorithm",
    "SearchResult",
    "ThetaStar",
    "Timer",
    "make_algorithm",
]
