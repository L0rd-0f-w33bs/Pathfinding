"""Evaluation metrics and paired/unpaired rank tests.

Metric set used in the report (README section 8):
    1. path_length / cost
    2. runtime_ms
    3. nodes_expanded
    4. evaluations
    5. success_rate
    6. optimality_gap  (against A* on the same scenario)

The rank tests are implemented with the standard library only (no SciPy),
using the normal approximation with tie correction and a continuity
correction; the method name is stored in ``RankTestResult.method`` so the
report can state it explicitly.
"""

from __future__ import annotations

import math
import statistics
from collections import Counter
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
    expanded: int | None
    evaluations: int
    path_len: int
    family: str = ""
    run: int = 0
    seed: int | None = None
    bucket: int = 0
    valid: bool = True
    timeout: bool = False
    los_calls: int = 0
    extra: dict = field(default_factory=dict)

    def as_row(self) -> dict:
        """Flat CSV row.  Extra fields (run/seed/bucket/family/valid/timeout)
        are exported so 30 ACO seeds can be told apart after the run.
        """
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
            "expanded": "" if self.expanded is None else self.expanded,
            "evaluations": self.evaluations,
            "path_len": self.path_len,
            "run": self.run,
            "seed": "" if self.seed is None else self.seed,
            "bucket": self.bucket,
            "family": self.family,
            "valid": int(self.valid),
            "timeout": int(self.timeout),
            "los_calls": self.los_calls,
        }


# --------------------------------------------------------------------- tests
@dataclass
class RankTestResult:
    """Result of a non-parametric rank test."""

    statistic: float
    p_value: float
    n: int
    method: str


def _normal_cdf(z: float) -> float:
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def _rankdata(values: Sequence[float]) -> list[float]:
    """1-based ranks with average ranks for ties."""
    order = sorted(range(len(values)), key=lambda i: values[i])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        avg = (i + j + 2) / 2.0  # ranks are 1-based
        for k in range(i, j + 1):
            ranks[order[k]] = avg
        i = j + 1
    return ranks


def _tie_sum(values: Sequence[float]) -> float:
    return float(sum(t**3 - t for t in Counter(values).values()))


def wilcoxon_signed_rank(
    x: Sequence[float], y: Sequence[float]
) -> RankTestResult:
    """Two-sided Wilcoxon signed-rank test for paired samples.

    Normal approximation with tie correction and continuity correction.
    Zero differences are discarded (standard Wilcoxon handling).
    """
    if len(x) != len(y):
        raise ValueError("x and y must have the same length")
    diffs = [float(a) - float(b) for a, b in zip(x, y)]
    diffs = [d for d in diffs if d != 0.0]
    n = len(diffs)
    if n == 0:
        return RankTestResult(0.0, 1.0, 0, "wilcoxon-normal-approx")

    ranks = _rankdata([abs(d) for d in diffs])
    w_plus = sum(r for r, d in zip(ranks, diffs) if d > 0)
    w_minus = sum(r for r, d in zip(ranks, diffs) if d < 0)
    w = min(w_plus, w_minus)

    mean = n * (n + 1) / 4.0
    var = n * (n + 1) * (2 * n + 1) / 24.0 - _tie_sum([abs(d) for d in diffs]) / 48.0
    if var <= 0.0:
        return RankTestResult(w, 1.0, n, "wilcoxon-normal-approx")

    z = (abs(w - mean) - 0.5) / math.sqrt(var)
    p = 2.0 * (1.0 - _normal_cdf(z))
    return RankTestResult(w, min(1.0, max(0.0, p)), n, "wilcoxon-normal-approx")


def mann_whitney_u(x: Sequence[float], y: Sequence[float]) -> RankTestResult:
    """Two-sided Mann-Whitney U test for two independent samples.

    Normal approximation with tie correction and continuity correction.
    """
    n1, n2 = len(x), len(y)
    if n1 == 0 or n2 == 0:
        raise ValueError("both samples must be non-empty")

    combined = [float(v) for v in x] + [float(v) for v in y]
    ranks = _rankdata(combined)
    r1 = sum(ranks[:n1])
    u1 = r1 - n1 * (n1 + 1) / 2.0
    u2 = n1 * n2 - u1
    u = min(u1, u2)

    n = n1 + n2
    mean = n1 * n2 / 2.0
    tie = _tie_sum(combined)
    var = n1 * n2 / 12.0 * ((n + 1) - tie / (n * (n - 1)))
    if var <= 0.0:
        return RankTestResult(u, 1.0, n, "mann-whitney-normal-approx")

    z = (abs(u - mean) - 0.5) / math.sqrt(var)
    p = 2.0 * (1.0 - _normal_cdf(z))
    return RankTestResult(u, min(1.0, max(0.0, p)), n, "mann-whitney-normal-approx")
