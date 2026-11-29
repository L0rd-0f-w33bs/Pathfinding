"""Project skeleton for grid pathfinding (Advanced Algorithms - Topic 4).

Benchmarked algorithms:
    - A*       (8-connected, octile, no corner cutting)
    - Theta*   (any-angle, Line-of-Sight via supercover)
    - JPS      (Jump Point Search)
    - ACO      (Ant Colony Optimization)

Status: SKELETON. Data loading, movement model, heuristics and interfaces are
ready; the search core is not implemented yet.
"""

from pathfinding.grid import Grid, load_movingai_map
from pathfinding.scenario import Scenario, load_scenarios

__all__ = ["Grid", "load_movingai_map", "Scenario", "load_scenarios"]
__version__ = "0.1.0"
