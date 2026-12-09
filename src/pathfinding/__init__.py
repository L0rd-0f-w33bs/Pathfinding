"""Grid pathfinding project (Advanced Algorithms - Topic 4).

Benchmarked algorithms:
    - A*       (8-connected, octile, no corner cutting)      implemented
    - Theta*   (any-angle, Line-of-Sight via supercover)     implemented
    - JPS      (Jump Point Search)                           skeleton
    - ACO      (Ant Colony Optimization)                     skeleton

Status: A* and Theta* are implemented; JPS and ACO are still skeletons.
"""

from pathfinding.grid import Grid, load_movingai_map
from pathfinding.scenario import Scenario, load_scenarios

__all__ = ["Grid", "load_movingai_map", "Scenario", "load_scenarios"]
__version__ = "0.1.0"
