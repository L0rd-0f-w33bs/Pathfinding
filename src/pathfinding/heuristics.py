"""Heuristic functions for A*, JPS and Theta*.

Every function takes (dx, dy) = absolute coordinate difference and returns
a float.

Properties:
    - ``octile`` is the standard heuristic for an 8-connected grid with
      orthogonal cost 1 and diagonal cost sqrt(2). It is admissible and
      consistent.
    - ``euclidean`` is never greater than ``octile``, so it is still
      admissible on a grid, but weaker (expands more nodes). Theta* uses
      Euclidean distance because any-angle path cost is measured that way.
"""

from __future__ import annotations

import math

from pathfinding.movement import SQRT2


def octile(dx: int, dy: int) -> float:
    """Octile distance: max(dx, dy) + (sqrt(2) - 1) * min(dx, dy)."""
    dx, dy = abs(dx), abs(dy)
    return max(dx, dy) + (SQRT2 - 1.0) * min(dx, dy)


def euclidean(dx: int, dy: int) -> float:
    """Euclidean distance."""
    return math.hypot(dx, dy)


def manhattan(dx: int, dy: int) -> float:
    """Manhattan distance (reference / testing only)."""
    return abs(dx) + abs(dy)


HEURISTICS = {
    "octile": octile,
    "euclidean": euclidean,
    "manhattan": manhattan,
    "zero": lambda dx, dy: 0.0,  # Dijkstra baseline
}


def get_heuristic(name: str):
    try:
        return HEURISTICS[name]
    except KeyError:
        raise ValueError(
            f"Unsupported heuristic: {name!r}. Choose one of {sorted(HEURISTICS)}"
        ) from None
