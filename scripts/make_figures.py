#!/usr/bin/env python3
"""Generate report figures as SVG using only the Python standard library.

All figures read the curated CSV files in ``results/final/``.  The output
directory defaults to ``docs/figures/`` and also receives a small ``index.html``
gallery for convenient local browsing.

Usage:
    PYTHONPATH=src python3 scripts/make_figures.py
    python3 scripts/make_figures.py --out-dir results/figures
"""

from __future__ import annotations

import argparse
import csv
import html
import math
import statistics
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FINAL = ROOT / "results" / "final"

INK = "#111827"
MUTED = "#6b7280"
GRID = "#e5e7eb"
AXIS = "#9ca3af"
BG = "#ffffff"
FONT = "Arial, Helvetica, sans-serif"

COLORS = {
    "astar": "#2563eb",
    "thetastar": "#dc2626",
    "jps": "#16a34a",
    "aco": "#9ca3af",
    "aco-informed-dijkstra": "#7c3aed",
    "aco-informed-octile": "#f59e0b",
    "dijkstra_b25": "#a78bfa",
}
LABELS = {
    "astar": "A*",
    "thetastar": "Theta*",
    "jps": "JPS",
    "aco": "ACO naive",
    "aco-informed-dijkstra": "Dijkstra",
    "aco-informed-octile": "Octile",
}


def esc(value) -> str:
    return html.escape(str(value), quote=True)


def read_csv(name: str) -> list[dict]:
    with (FINAL / name).open(newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def med(values):
    vals = [float(v) for v in values if v not in (None, "")]
    return statistics.median(vals) if vals else None


def iqr(values):
    vals = sorted(float(v) for v in values if v not in (None, ""))
    if len(vals) < 4:
        return None
    q1, _, q3 = statistics.quantiles(vals, n=4, method="inclusive")
    return q3 - q1


def fmt_num(v, digits: int = 3) -> str:
    if v is None:
        return "n/a"
    v = float(v)
    if v == 0:
        return "0"
    if abs(v) >= 1000:
        return f"{v / 1000:.1f}k"
    if abs(v) >= 100:
        return f"{v:.0f}"
    if abs(v) >= 10:
        return f"{v:.1f}"
    if abs(v) >= 1:
        return f"{v:.{min(digits, 2)}f}".rstrip("0").rstrip(".")
    if abs(v) >= 0.001:
        return f"{v:.4f}".rstrip("0").rstrip(".")
    return f"{v:.1e}"


def fmt_tick(v: float) -> str:
    if v == 0:
        return "0"
    if abs(v) >= 1000:
        return f"{v / 1000:g}k"
    if abs(v) >= 1:
        return f"{v:g}"
    if abs(v) >= 0.001:
        return f"{v:g}"
    return f"{v:.0e}"


def linear_axis(vmin: float, vmax: float, n: int = 5) -> list[float]:
    if vmax <= vmin:
        vmax = vmin + 1.0
    raw = (vmax - vmin) / n
    mag = 10 ** math.floor(math.log10(raw))
    norm = raw / mag
    if norm <= 1:
        step = mag
    elif norm <= 2:
        step = 2 * mag
    elif norm <= 5:
        step = 5 * mag
    else:
        step = 10 * mag
    start = math.floor(vmin / step) * step
    end = math.ceil(vmax / step) * step
    ticks = []
    t = start
    while t <= end + step * 1e-9:
        ticks.append(round(t, 12))
        t += step
    return ticks


def log_axis(vmin: float, vmax: float) -> tuple[float, float, list[float]]:
    lo = math.floor(math.log10(vmin))
    hi = math.ceil(math.log10(vmax))
    if hi <= lo:
        hi = lo + 1
    stride = 1 if (hi - lo) <= 5 else math.ceil((hi - lo) / 5)
    ticks = [10.0 ** e for e in range(lo, hi + 1, stride)]
    if ticks[0] > vmin:
        ticks.insert(0, 10.0 ** lo)
    if ticks[-1] < vmax:
        ticks.append(10.0 ** hi)
    return ticks[0], ticks[-1], ticks


def text(x, y, s, *, size=12, fill=INK, anchor="middle", weight="normal", rotate=None, extra="") -> str:
    transform = f' transform="rotate({rotate[0]} {x} {y})"' if rotate else ""
    return (
        f'<text x="{x:.1f}" y="{y:.1f}" font-family="{FONT}" font-size="{size}" '
        f'fill="{fill}" text-anchor="{anchor}" font-weight="{weight}"{transform} {extra}>'
        f"{esc(s)}</text>"
    )


def line(x1, y1, x2, y2, stroke, width=1, dash=None) -> str:
    extra = f' stroke-dasharray="{dash}"' if dash else ""
    return (
        f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" '
        f'stroke="{stroke}" stroke-width="{width}"{extra}/>'
    )


def rect(x, y, w, h, fill, *, rx=0, stroke="none", width=0) -> str:
    return (
        f'<rect x="{x:.1f}" y="{y:.1f}" width="{max(0.0, w):.1f}" height="{max(0.0, h):.1f}" '
        f'fill="{fill}" rx="{rx}" stroke="{stroke}" stroke-width="{width}"/>'
    )


def circle(x, y, r, fill, *, stroke="none", width=0, opacity=1.0) -> str:
    return (
        f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r}" fill="{fill}" '
        f'opacity="{opacity}" stroke="{stroke}" stroke-width="{width}"/>'
    )


def polyline(points, stroke, width=2, *, fill="none", dash=None, opacity=1.0) -> str:
    if not points:
        return ""
    extra = f' stroke-dasharray="{dash}"' if dash else ""
    pts = " ".join(f"{x:.1f},{y:.1f}" for x, y in points)
    return (
        f'<polyline points="{pts}" fill="{fill}" stroke="{stroke}" '
        f'stroke-width="{width}" stroke-linejoin="round" stroke-linecap="round" '
        f'opacity="{opacity}"{extra}/>'
    )


def polygon(points, fill, opacity=0.18) -> str:
    if not points:
        return ""
    pts = " ".join(f"{x:.1f},{y:.1f}" for x, y in points)
    return f'<polygon points="{pts}" fill="{fill}" opacity="{opacity}"/>'


def legend(series, width, y=60) -> str:
    items = [(s["name"], s["color"]) for s in series]
    char_w = 6.2
    total = sum(18 + len(name) * char_w for name, _ in items)
    x = max(10.0, (width - total) / 2.0)
    parts = []
    for name, color in items:
        parts.append(rect(x, y - 9, 10, 10, color, rx=2))
        parts.append(text(x + 15, y, name, size=10, fill=MUTED, anchor="start"))
        x += 18 + len(name) * char_w
    return "".join(parts)


def panel_frame(w, h, title, *, ylabel="", plot_left=74, plot_right=22, plot_top=92, plot_bottom=58):
    left, right, top, bottom = plot_left, plot_right, plot_top, plot_bottom
    plot_w = w - left - right
    plot_h = h - top - bottom
    parts = [text(w / 2, 28, title, size=16, weight="bold", anchor="middle")]
    if ylabel:
        parts.append(
            text(
                20,
                top + plot_h / 2,
                ylabel,
                size=11,
                fill=MUTED,
                anchor="middle",
                rotate=(-90, 20, top + plot_h / 2),
            )
        )
    return left, top, plot_w, plot_h, parts


def grouped_bar_panel(
    w,
    h,
    title,
    categories,
    series,
    *,
    logy=False,
    ylabel="",
    category_colors=None,
    show_legend=True,
    value_suffix="",
    y_max=None,
):
    left, top, plot_w, plot_h, parts = panel_frame(w, h, title, ylabel=ylabel)
    bottom = top + plot_h
    right = left + plot_w
    all_values = [float(v) for s in series for v in s["values"] if v is not None]
    if not all_values:
        return "".join(parts)
    if logy:
        positives = [v for v in all_values if v > 0]
        y_min, y_max, yticks = log_axis(min(positives), max(positives))
        yscale = (lambda v: bottom - (math.log10(v) - math.log10(y_min))
                  / (math.log10(y_max) - math.log10(y_min)) * plot_h)
    else:
        yticks = linear_axis(0.0, y_max if y_max is not None else max(all_values) * 1.08)
        y_min, y_max = yticks[0], yticks[-1]
        yscale = lambda v: bottom - (v - y_min) / (y_max - y_min) * plot_h
    for t in yticks:
        y = yscale(t)
        parts.append(line(left, y, right, y, GRID, 1))
        parts.append(text(left - 8, y + 4, fmt_tick(t), size=11, fill=MUTED, anchor="end"))
    parts.append(line(left, top, left, bottom, AXIS, 1))
    parts.append(line(left, bottom, right, bottom, AXIS, 1))

    ncat = len(categories)
    nser = len(series)
    group_w = plot_w / ncat
    bar_group_w = group_w * 0.72
    bar_w = bar_group_w / nser
    for i, category in enumerate(categories):
        gx = left + i * group_w + (group_w - bar_group_w) / 2
        for j, s in enumerate(series):
            value = s["values"][i]
            bx = gx + j * bar_w
            if value is None:
                parts.append(text(bx + bar_w / 2, bottom - 6, "n/a", size=9, fill=MUTED))
                continue
            y = yscale(float(value))
            color = category_colors[i] if (category_colors and nser == 1) else s["color"]
            parts.append(rect(bx + 2, y, bar_w - 4, bottom - y, color, rx=2))
            parts.append(
                text(
                    bx + bar_w / 2,
                    y - 5,
                    fmt_num(value) + value_suffix,
                    size=9,
                    fill=INK,
                )
            )
        parts.append(text(left + i * group_w + group_w / 2, bottom + 20, category, size=12))
    if show_legend and nser > 1:
        parts.append(legend(series, w))
    return "".join(parts)


def line_panel(
    w,
    h,
    title,
    xs,
    series,
    *,
    logx=False,
    logy=False,
    xlabel="",
    ylabel="",
    xticks=None,
    show_legend=True,
    reference_y=None,
    reference_label="",
    note="",
):
    left, top, plot_w, plot_h, parts = panel_frame(w, h, title, ylabel=ylabel)
    bottom = top + plot_h
    right = left + plot_w
    if xticks is None:
        if logx:
            x_min, x_max, xticks_vals = log_axis(min(xs), max(xs))
            tick_pairs = [(v, fmt_tick(v)) for v in xticks_vals]
        else:
            ticks = linear_axis(min(xs), max(xs))
            tick_pairs = [(v, fmt_tick(v)) for v in ticks]
            x_min, x_max = ticks[0], ticks[-1]
    else:
        tick_pairs = sorted(xticks)
        x_min, x_max = tick_pairs[0][0], tick_pairs[-1][0]
    if x_max == x_min:
        x_max = x_min + 1
    if logx:
        xscale = (lambda v: left + (math.log10(v) - math.log10(x_min))
                  / (math.log10(x_max) - math.log10(x_min)) * plot_w)
    else:
        xscale = lambda v: left + (v - x_min) / (x_max - x_min) * plot_w

    all_y = []
    for s in series:
        for key in ("ys", "lower", "upper"):
            all_y.extend(v for v in s.get(key, []) if v is not None)
    if reference_y is not None:
        all_y.append(reference_y)
    all_y = [float(v) for v in all_y]
    if logy:
        positives = [v for v in all_y if v > 0]
        y_min, y_max, yticks = log_axis(min(positives), max(positives))
        yscale = (lambda v: bottom - (math.log10(v) - math.log10(y_min))
                  / (math.log10(y_max) - math.log10(y_min)) * plot_h)
    else:
        yticks = linear_axis(min(all_y), max(all_y), 5)
        y_min, y_max = yticks[0], yticks[-1]
        yscale = lambda v: bottom - (v - y_min) / (y_max - y_min) * plot_h

    for t in yticks:
        y = yscale(t)
        parts.append(line(left, y, right, y, GRID, 1))
        parts.append(text(left - 8, y + 4, fmt_tick(t), size=11, fill=MUTED, anchor="end"))
    for x, label in tick_pairs:
        px = xscale(x)
        parts.append(line(px, top, px, bottom, "#f3f4f6", 1))
        parts.append(text(px, bottom + 20, label, size=11, fill=MUTED))
    parts.append(line(left, top, left, bottom, AXIS, 1))
    parts.append(line(left, bottom, right, bottom, AXIS, 1))

    if reference_y is not None:
        ry = yscale(reference_y)
        parts.append(line(left, ry, right, ry, "#6b7280", 1.2, dash="6 5"))
        if reference_label:
            parts.append(text(right - 4, ry - 6, reference_label, size=10, fill=MUTED, anchor="end"))

    for s in series:
        lower = s.get("lower")
        upper = s.get("upper")
        if lower and upper:
            segment = []
            for i, xv in enumerate(xs):
                lo, hi = lower[i], upper[i]
                if lo is None or hi is None:
                    if segment:
                        parts.append(polygon(segment, s["color"]))
                        segment = []
                    continue
                segment.append((xscale(xv), yscale(hi)))
            if segment:
                # close the band with the lower edge
                seg_lower = []
                for xv, lo in zip(xs, lower):
                    if lo is not None:
                        seg_lower.append((xscale(xv), yscale(lo)))
                parts.append(polygon(segment + list(reversed(seg_lower)), s["color"]))
        current = []
        for xv, yv in zip(xs, s["ys"]):
            if yv is None:
                if current:
                    parts.append(polyline(current, s["color"], 2.5))
                    current = []
                continue
            current.append((xscale(xv), yscale(yv)))
        if current:
            parts.append(polyline(current, s["color"], 2.5))
        for xv, yv in zip(xs, s["ys"]):
            if yv is not None:
                parts.append(circle(xscale(xv), yscale(yv), 3.2, s["color"]))
    if show_legend and len(series) > 1:
        parts.append(legend(series, w))
    if xlabel:
        parts.append(text(w / 2, h - 22, xlabel, size=11, fill=MUTED))
    if note:
        parts.append(text(w / 2, h - 6, note, size=10, fill=MUTED))
    return "".join(parts)


def scatter_panel(w, h, title, series, *, xlabel="", ylabel="", note=""):
    left, top, plot_w, plot_h, parts = panel_frame(w, h, title, ylabel=ylabel)
    bottom = top + plot_h
    right = left + plot_w
    xs = [p[0] for s in series for p in s["points"]]
    ys = [p[1] for s in series for p in s["points"]]
    x_min, x_max, xticks = log_axis(min(xs), max(xs))
    y_min, y_max, yticks = log_axis(min(ys), max(ys))
    xscale = (lambda v: left + (math.log10(v) - math.log10(x_min))
              / (math.log10(x_max) - math.log10(x_min)) * plot_w)
    yscale = (lambda v: bottom - (math.log10(v) - math.log10(y_min))
              / (math.log10(y_max) - math.log10(y_min)) * plot_h)
    for t in yticks:
        y = yscale(t)
        parts.append(line(left, y, right, y, GRID, 1))
        parts.append(text(left - 8, y + 4, fmt_tick(t), size=11, fill=MUTED, anchor="end"))
    for t in xticks:
        x = xscale(t)
        parts.append(line(x, top, x, bottom, "#f3f4f6", 1))
        parts.append(text(x, bottom + 20, fmt_tick(t), size=11, fill=MUTED))
    parts.append(line(left, top, left, bottom, AXIS, 1))
    parts.append(line(left, bottom, right, bottom, AXIS, 1))
    for s in series:
        for x, y in s["points"]:
            parts.append(circle(xscale(x), yscale(y), 3.4, s["color"], opacity=0.72))
    if len(series) > 1:
        parts.append(legend(series, w))
    if xlabel:
        parts.append(text(w / 2, h - 24, xlabel, size=11, fill=MUTED))
    if note:
        parts.append(text(w / 2, h - 7, note, size=10, fill=MUTED))
    return "".join(parts)


def svg_document(width, height, body: str) -> str:
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}">\n'
        f'<rect width="100%" height="100%" fill="{BG}"/>\n{body}\n</svg>\n'
    )


def two_panels(left_panel: str, right_panel: str, panel_w: int, panel_h: int, gap=20) -> str:
    width = panel_w * 2 + gap
    body = (
        f'<g transform="translate(0,0)">{left_panel}</g>'
        f'<g transform="translate({panel_w + gap},0)">{right_panel}</g>'
    )
    return svg_document(width, panel_h, body)


def figure_main():
    rows = read_csv("main.csv")
    fams = ["room", "maze"]
    algos = ["astar", "thetastar", "jps"]
    rt_series, exp_series = [], []
    for name in algos:
        rt_vals, exp_vals = [], []
        for fam in fams:
            subset = [r for r in rows if r["algorithm"] == name and r["family"] == fam and r["success"] == "1"]
            rt_vals.append(med(r["runtime_ms"] for r in subset))
            exp_vals.append(med(r["expanded"] for r in subset))
        rt_series.append({"name": LABELS[name], "color": COLORS[name], "values": rt_vals})
        exp_series.append({"name": LABELS[name], "color": COLORS[name], "values": exp_vals})
    p1 = grouped_bar_panel(560, 560, "Median runtime by family (log scale)", fams, rt_series,
                           logy=True, ylabel="runtime (ms)")
    p2 = grouped_bar_panel(560, 560, "Median expanded nodes by family (log scale)", fams, exp_series,
                           logy=True, ylabel="expanded nodes")
    return two_panels(p1, p2, 560, 560)


def _aco_sources():
    return [
        ("ACO naive", "aco", read_csv("main.csv"), COLORS["aco"]),
        ("Dijkstra β=2.5", "aco-informed-dijkstra", read_csv("aco_informed_dijkstra_beta2.5.csv"), COLORS["dijkstra_b25"]),
        ("Dijkstra β=8", "aco-informed-dijkstra", read_csv("aco_informed_dijkstra_beta8.csv"), COLORS["aco-informed-dijkstra"]),
        ("Octile β=8", "aco-informed-octile", read_csv("aco_informed_octile_beta8.csv"), COLORS["aco-informed-octile"]),
    ]


def figure_aco_quality():
    fams = ["room", "maze"]
    sources = _aco_sources()
    succ_series, gap_series = [], []
    for label, algo, rows, color in sources:
        succ, gaps = [], []
        for fam in fams:
            subset = [r for r in rows if r["algorithm"] == algo and r["family"] == fam]
            ok = [r for r in subset if r["success"] == "1"]
            succ.append(100.0 * len(ok) / len(subset) if subset else None)
            gap_values = [r["gap"] for r in ok if r["gap"] not in ("", "nan")]
            gaps.append(med(gap_values) if gap_values else None)
        succ_series.append({"name": label, "color": color, "values": succ})
        gap_series.append({"name": label, "color": color, "values": gaps})
    p1 = grouped_bar_panel(560, 560, "ACO success rate by family", fams, succ_series,
                           ylabel="success (%)", value_suffix="%", y_max=100)
    p2 = grouped_bar_panel(560, 560, "ACO median optimality gap (log scale)", fams, gap_series,
                           logy=True, ylabel="gap (x A* cost)")
    return two_panels(p1, p2, 560, 560)


def figure_aco_beta_sweep():
    rows = read_csv("aco_sweep_beta.csv")
    configs = [r for r in rows if r["variant"] == "aco-informed-dijkstra"]
    betas = [float(r["config"].split("=", 1)[1]) for r in configs]
    success = [float(r["succ_pct"]) for r in configs]
    gap = [float(r["med_gap"]) for r in configs]
    xticks = [(b, f"{b:g}") for b in betas]
    p1 = line_panel(560, 560, "beta sweep on TUNE: success rate", betas,
                    [{"name": "success", "color": COLORS["aco-informed-dijkstra"], "ys": success}],
                    xticks=xticks, show_legend=False, ylabel="success (%)")
    p2 = line_panel(560, 560, "beta sweep on TUNE: median gap (log scale)", betas,
                    [{"name": "median gap", "color": COLORS["aco-informed-dijkstra"], "ys": gap}],
                    logy=True, xticks=xticks, show_legend=False, ylabel="gap (x A* cost)")
    return two_panels(p1, p2, 560, 560)


def figure_aco_convergence():
    rows = read_csv("aco_curves_16room_000_0.csv")
    by_variant = defaultdict(lambda: defaultdict(list))
    for r in rows:
        if not r["best_cost"]:
            continue
        by_variant[r["variant"]][int(r["run"])].append((int(r["iteration"]), float(r["best_cost"])))
    informed = by_variant.get("aco-informed-dijkstra", {})
    if not informed:
        return svg_document(900, 500, text(450, 250, "No informed convergence data", size=16))
    max_iter = max(i for trace in informed.values() for i, _ in trace)
    xs = list(range(max_iter + 1))
    ys, lows, highs = [], [], []
    for i in xs:
        values = [c for trace in informed.values()
                  for it, c in trace if it == i]
        if not values:
            ys.append(None); lows.append(None); highs.append(None)
            continue
        ys.append(statistics.median(values))
        if len(values) >= 2:
            q1, _, q3 = statistics.quantiles(sorted(values), n=4, method="inclusive")
            lows.append(q1); highs.append(q3)
        else:
            lows.append(values[0]); highs.append(values[0])
    optimal = float(next(r["optimal"] for r in rows if r["optimal"]))
    xticks = [(i, str(i)) for i in range(0, max_iter + 1, max(1, max_iter // 7))]
    panel = line_panel(
        980, 600, "ACO convergence on 16room_000 (scenario 0, 10 seeds)",
        xs,
        [{
            "name": "Informed Dijkstra: median (band = IQR)",
            "color": COLORS["aco-informed-dijkstra"],
            "ys": ys, "lower": lows, "upper": highs,
        }],
        xticks=xticks, xlabel="iteration", ylabel="best-so-far cost",
        show_legend=False, reference_y=optimal,
        reference_label=f"A* optimal = {optimal:.2f}",
        note="Naive ACO: 0/10 runs found a complete path; no curve to draw.",
    )
    return svg_document(980, 600, panel)


def figure_jps_scaling():
    rows = read_csv("jps_vs_astar.csv")
    runtime_points = {"astar": [], "jps": []}
    expanded_points = {"astar": [], "jps": []}
    for r in rows:
        if r["valid"] != "1":
            continue
        algo = r["algorithm"]
        if algo not in runtime_points:
            continue
        x = float(r["optimal_distance"])
        rt = float(r["runtime_ms"])
        ex = float(r["expanded"])
        if x > 0 and rt > 0:
            runtime_points[algo].append((x, rt))
        if x > 0 and ex > 0:
            expanded_points[algo].append((x, ex))
    p1 = scatter_panel(560, 560, "Runtime vs optimal path length (log-log)",
                       [{"name": LABELS[a], "color": COLORS[a], "points": runtime_points[a]}
                        for a in ("astar", "jps")],
                       xlabel="optimal path cost (A*)", ylabel="runtime (ms)")
    p2 = scatter_panel(560, 560, "Expanded nodes vs optimal path length (log-log)",
                       [{"name": LABELS[a], "color": COLORS[a], "points": expanded_points[a]}
                        for a in ("astar", "jps")],
                       xlabel="optimal path cost (A*)", ylabel="expanded nodes")
    return two_panels(p1, p2, 560, 560)


def figure_density_scaling():
    rows = read_csv("density_scaling.csv")
    densities = sorted({float(r["density_target"]) for r in rows})
    xticks = [(d, f"{d:g}") for d in densities]
    algos = ["astar", "thetastar", "jps"]
    rt_series, exp_series = [], []
    for algo in algos:
        rt_vals, exp_vals = [], []
        for density in densities:
            subset = [r for r in rows if float(r["density_target"]) == density
                      and r["algorithm"] == algo and r["success"] == "1"]
            rt_vals.append(med(r["runtime_ms"] for r in subset))
            exp_vals.append(med(r["expanded"] for r in subset))
        rt_series.append({"name": LABELS[algo], "color": COLORS[algo], "ys": rt_vals})
        exp_series.append({"name": LABELS[algo], "color": COLORS[algo], "ys": exp_vals})
    p1 = line_panel(560, 560, "Runtime vs obstacle density (log-log)", densities,
                    rt_series, logx=True, logy=True, xticks=xticks,
                    ylabel="runtime (ms)")
    p2 = line_panel(560, 560, "Expanded nodes vs obstacle density (log-log)", densities,
                    exp_series, logx=True, logy=True, xticks=xticks,
                    ylabel="expanded nodes")
    return two_panels(p1, p2, 560, 560)


def figure_peak_memory():
    rows = read_csv("memory_probe.csv")
    algos = ["astar", "thetastar", "jps", "aco", "aco-informed-dijkstra", "aco-informed-octile"]
    labels = ["A*", "Theta*", "JPS", "ACO", "ACO-Dij", "ACO-Oct"]
    peak_vals, added_vals = [], []
    for algo in algos:
        subset = [r for r in rows if r["algorithm"] == algo]
        peak_vals.append(med(r["peak_rss_mb"] for r in subset))
        added_vals.append(med(r["added_peak_mb"] for r in subset))
    p1 = grouped_bar_panel(560, 560, "Peak RSS per algorithm (median of 7 maps)", labels,
                           [{"name": "peak", "color": COLORS["astar"], "values": peak_vals}],
                           ylabel="peak RSS (MiB)", category_colors=[COLORS[a] for a in algos],
                           show_legend=False)
    p2 = grouped_bar_panel(560, 560, "Added peak memory vs baseline", labels,
                           [{"name": "added", "color": COLORS["thetastar"], "values": added_vals}],
                           ylabel="added peak (MiB)", category_colors=[COLORS[a] for a in algos],
                           show_legend=False)
    return two_panels(p1, p2, 560, 560)


def figure_theta_counterexample():
    width, height = 900, 700
    cell = 120
    ox, oy = 270, 150
    rows = ["@..", "...", "..."]
    colors = {".": "#f9fafb", "@": "#d1d5db"}
    parts = [text(width / 2, 40, "Theta* counterexample: conservative supercover LOS", size=18, weight="bold")]
    for y, row in enumerate(rows):
        for x, ch in enumerate(row):
            parts.append(rect(ox + x * cell, oy + y * cell, cell, cell, colors[ch], stroke="#9ca3af", width=1.5))
            if ch == "@":
                parts.append(text(ox + (x + 0.5) * cell, oy + (y + 0.5) * cell + 7, "obstacle", size=13, fill="#374151"))
    def center(x, y):
        return (ox + (x + 0.5) * cell, oy + (y + 0.5) * cell)
    s = center(1, 0); g = center(0, 1); via = center(1, 1); corner = (ox + cell, oy + cell)
    parts.append(polyline([s, via, g], "#2563eb", 5))
    for p in (s, via, g):
        parts.append(circle(p[0], p[1], 7, "#2563eb"))
    parts.append(line(s[0], s[1], g[0], g[1], "#dc2626", 3, dash="9 7"))
    parts.append(circle(corner[0], corner[1], 5, "#dc2626"))
    parts.append(text(s[0], s[1] - 24, "S (1,0)", size=14, weight="bold"))
    parts.append(text(g[0], g[1] - 24, "G (0,1)", size=14, weight="bold"))
    parts.append(text(s[0] + 80, oy - 25, "blue: supercover path, cost = 2.0", size=13, fill="#1d4ed8", anchor="start"))
    parts.append(text(ox + cell + 20, oy + cell * 2 - 10, "red dashed: Bresenham shortcut √2 (cuts the corner of obstacle (0,0))",
                      size=13, fill="#b91c1c", anchor="start"))
    parts.append(text(width / 2, height - 30,
                      "Under no-corner-cutting, the straight shortcut is illegal; Theta* takes the two-step route.",
                      size=13, fill=MUTED))
    return svg_document(width, height, "".join(parts))


def build_figures(out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    figures = {
        "main_runtime_expanded.svg": figure_main(),
        "aco_quality.svg": figure_aco_quality(),
        "aco_beta_sweep.svg": figure_aco_beta_sweep(),
        "aco_convergence.svg": figure_aco_convergence(),
        "jps_scaling.svg": figure_jps_scaling(),
        "density_scaling.svg": figure_density_scaling(),
        "peak_memory.svg": figure_peak_memory(),
        "theta_counterexample.svg": figure_theta_counterexample(),
    }
    for name, content in figures.items():
        (out_dir / name).write_text(content, encoding="utf-8")
    captions = {
        "main_runtime_expanded.svg": "Main benchmark: median runtime and expanded nodes by map family.",
        "aco_quality.svg": "ACO variants: success rate and median optimality gap.",
        "aco_beta_sweep.svg": "ACO beta sweep on the TUNE split.",
        "aco_convergence.svg": "ACO convergence on 16room_000 (scenario 0).",
        "jps_scaling.svg": "JPS vs A*: log-log scaling against optimal path length.",
        "density_scaling.svg": "A*/Theta*/JPS runtime and expanded nodes vs obstacle density.",
        "peak_memory.svg": "Peak RSS and added peak memory per algorithm.",
        "theta_counterexample.svg": "Theta* conservative-LOS counterexample (3x3 grid).",
    }
    rows = []
    for name, caption in captions.items():
        rows.append(
            f'<figure><a href="{name}"><img src="{name}" alt="{esc(caption)}"></a>'
            f'<figcaption><code>{esc(name)}</code> — {esc(caption)}</figcaption></figure>'
        )
    gallery = (
        "<!doctype html><html lang=\"vi\"><head><meta charset=\"utf-8\">"
        "<title>Pathfinding report figures</title>"
        "<style>body{font-family:Arial,sans-serif;margin:2rem;background:#f9fafb;color:#111827}"
        "figure{background:white;border:1px solid #e5e7eb;border-radius:8px;padding:1rem;margin:1.5rem auto;max-width:1100px}"
        "img{max-width:100%;height:auto}figcaption{margin-top:.5rem;color:#4b5563}"
        "code{background:#f3f4f6;padding:.1rem .3rem;border-radius:4px}</style></head><body>"
        "<h1>Pathfinding — report figures</h1>"
        + "".join(rows)
        + "</body></html>"
    )
    (out_dir / "index.html").write_text(gallery, encoding="utf-8")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Generate SVG report figures")
    parser.add_argument("--out-dir", default=str(ROOT / "docs" / "figures"))
    args = parser.parse_args(argv)
    out_dir = Path(args.out_dir)
    build_figures(out_dir)
    print(f"Written {len(list(out_dir.glob('*.svg')))} SVG figures to {out_dir}")
    print(f"Open: {out_dir / 'index.html'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
