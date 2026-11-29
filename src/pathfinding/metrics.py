"""Evaluation metrics.

Metric set used in the report (README section 8):
    1. path_length / cost
    2. runtime_ms
    3. nodes_expanded
    4. evaluations
    5. success_rate
    6. optimality_gap  (against A* on the same scenario)
"""

from __future__ import annotations

import statistics
from dataclasses import dataclass, field
from typing import Iterable, Sequence


def optimality_gap(cost: float, reference: float) -> float:
    """(cost - reference) / reference. Returns 0.0 when cost == reference.

    ``reference`` is usually the A* cost (optimal baseline). Do not use the
    ``optimal_distance`` column directly as the reference for Theta*, since the
    any-angle search space differs from the grid search space.
    """
    if reference <= 0:
        raise ValueError("reference must be > 0")
    return (cost - reference) / reference


def success_rate(results: Sequence[object], *, attr: str = "success") -> float:
    """Success percentage over a list of results."""
    if not results:
        return 0.0
    ok = sum(1 for r in results if getattr(r, attr))
    return 100.0 * ok / len(results)


@dataclass
class MetricSummary:
    """Descriptive statistics for one result group (median + IQR, README section 9)."""

    name: str
    n: int
    median: float
    iqr: float
    mean: float
    minimum: float
    maximum: float

    @classmethod
    def from_values(cls, name: str, values: Iterable[float]) -> "MetricSummary":
        vals = sorted(float(v) for v in values)
        if not vals:
            return cls(name, 0, float("nan"), float("nan"), float("nan"),
                       float("nan"), float("nan"))
        if len(vals) == 1:
            return cls(name, 1, vals[0], 0.0, vals[0], vals[0], vals[0])
        q1, _, q3 = statistics.quantiles(vals, n=4, method="inclusive")
        return cls(
            name=name,
            n=len(vals),
            median=statistics.median(vals),
            iqr=q3 - q1,
            mean=statistics.fmean(vals),
            minimum=vals[0],
            maximum=vals[-1],
        )


def summarize_runs(name: str, values: Iterable[float]) -> MetricSummary:
    """Aggregate 30+ runs of one scenario (median + IQR)."""
    return MetricSummary.from_values(name, values)


@dataclass
class BenchmarkRecord:
    """One result row: one run of one algorithm on one scenario."""

    algorithm: str
    map_name: str
    scenario_index: int
    start: tuple[int, int]
    goal: tuple[int, int]
    success: bool
    cost: float
    reference_cost: float
    gap: float
    runtime_ms: float
    expanded: int
    evaluations: int
    path_len: int
    extra: dict = field(default_factory=dict)

    def as_row(self) -> dict:
        return {
            "algorithm": self.algorithm,
            "map": self.map_name,
            "scenario_index": self.scenario_index,
            "start_x": self.start[0],
            "start_y": self.start[1],
            "goal_x": self.goal[0],
            "goal_y": self.goal[1],
            "success": int(self.success),
            "cost": round(self.cost, 6),
            "reference_cost": round(self.reference_cost, 6),
            "gap": round(self.gap, 6),
            "runtime_ms": round(self.runtime_ms, 4),
            "expanded": self.expanded,
            "evaluations": self.evaluations,
            "path_len": self.path_len,
        }
