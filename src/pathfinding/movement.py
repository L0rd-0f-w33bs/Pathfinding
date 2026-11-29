"""8-connected grid movement model.

Conventions shared by every algorithm (see README section 3):

    - 4 orthogonal moves cost 1.
    - 4 diagonal moves cost sqrt(2).
    - Corner cutting is NOT allowed: a diagonal step (dx, dy) is legal only
      when both orthogonal neighbours (x + dx, y) and (x, y + dy) are walkable.

Coordinates: (x, y) = (column, row). The origin (0, 0) is the top-left corner
of the map.
"""

from __future__ import annotations

import math

SQRT2: float = math.sqrt(2)

# (dx, dy, cost)
ORTHOGONAL_MOVES: tuple[tuple[int, int, float], ...] = (
    (1, 0, 1.0),
    (-1, 0, 1.0),
    (0, 1, 1.0),
    (0, -1, 1.0),
)

DIAGONAL_MOVES: tuple[tuple[int, int, float], ...] = (
    (1, 1, SQRT2),
    (1, -1, SQRT2),
    (-1, 1, SQRT2),
    (-1, -1, SQRT2),
)

ALL_MOVES: tuple[tuple[int, int, float], ...] = ORTHOGONAL_MOVES + DIAGONAL_MOVES


def move_cost(dx: int, dy: int) -> float:
    """Cost of a single move. Returns inf-free error for malformed steps."""
    if dx == 0 and dy == 0:
        return 0.0
    if abs(dx) > 1 or abs(dy) > 1:
        raise ValueError(f"Invalid move: ({dx}, {dy})")
    return SQRT2 if (dx != 0 and dy != 0) else 1.0


def is_diagonal(dx: int, dy: int) -> bool:
    return dx != 0 and dy != 0
