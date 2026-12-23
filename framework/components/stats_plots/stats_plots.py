"""T24: Statistical Tests & Publication Plots (BOTH V8 AND Alternate).

Implements:
  - Paired Wilcoxon signed-rank test with Holm-Bonferroni family-wise correction
  - Non-parametric Cliff's delta effect size (`negligible`, `small`, `medium`, `large`)
  - V8 Publication Plots:
      1. `violation_vs_alpha.png`: Violation % vs conformal miscoverage level alpha
      2. `violation_vs_certified_pareto.png`: Violation % vs % CERTIFIED Pareto frontier
  - Alternate Publication Plot:
      3. `latency_vs_safety_pareto.png`: End-to-End / Filter Latency (ms) vs Safety Violation %
"""

from __future__ import annotations

import os
from typing import Dict, List, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import wilcoxon


def cliffs_delta(x: Sequence[float], y: Sequence[float]) -> Tuple[float, str]:
    """Compute non-parametric Cliff's delta in [-1, 1] and Romano et al. magnitude label."""
    a = np.asarray(x, dtype=np.float64)
    b = np.asarray(y, dtype=np.float64)
    if a.size == 0 or b.size == 0:
        return 0.0, "negligible"
    diff = a[:, None] - b[None, :]
    gt = float(np.sum(diff > 0))
    lt = float(np.sum(diff < 0))
    delta = (gt - lt) / float(a.size * b.size)
    ad = abs(delta)
    if ad < 0.147:
        mag = "negligible"
    elif ad < 0.33:
        mag = "small"
    elif ad < 0.474:
        mag = "medium"
    else:
        mag = "large"
    return round(delta, 4), mag


def holm_bonferroni_wilcoxon(
    ours_values: Sequence[float],
    baseline_map: Dict[str, Sequence[float]],
    alternative: str = "less",
) -> List[dict]:
    """Run paired Wilcoxon tests (`Ours` vs each baseline) with Holm-Bonferroni correction."""
    ours = np.asarray(ours_values, dtype=np.float64)
    raw_rows = []
    for bname, bvals in baseline_map.items():
        base = np.asarray(bvals, dtype=np.float64)
        diff = ours - base
        if np.allclose(diff, 0.0):
            stat, pval = 0.0, 1.0
        else:
            res = wilcoxon(ours, base, alternative=alternative, zero_method="wilcox")
            stat, pval = float(res.statistic), float(res.pvalue)
        delta, mag = cliffs_delta(ours, base)
        raw_rows.append({
            "baseline": bname,
            "ours_mean": round(float(np.mean(ours)), 4),
            "baseline_mean": round(float(np.mean(base)), 4),
            "wilcoxon_stat": round(stat, 4),
            "p_raw": pval,
            "cliffs_delta": delta,
            "effect_magnitude": mag,
        })

    # Holm-Bonferroni step-down adjustment
    m = len(raw_rows)
    order = sorted(range(m), key=lambda i: raw_rows[i]["p_raw"])
    running_max = 0.0
    for rank, idx in enumerate(order):
        adj = min(1.0, raw_rows[idx]["p_raw"] * (m - rank))
        running_max = max(running_max, adj)
        raw_rows[idx]["p_holm"] = round(running_max, 6)
        raw_rows[idx]["p_raw"] = round(raw_rows[idx]["p_raw"], 6)
        raw_rows[idx]["significant_005"] = bool(running_max < 0.05)

    return raw_rows


def plot_violation_vs_alpha(
    alphas: Sequence[float],
    violation_pcts: Sequence[float],
    ci_lows: Sequence[float],
    ci_highs: Sequence[float],
    out_path: str,
) -> str:
    """V8 Plot 1: Empirical Violation % vs conformal alpha level."""
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    fig, ax = plt.subplots(figsize=(6.0, 4.0), dpi=180)
    a = np.asarray(alphas, dtype=np.float64)
    v = np.asarray(violation_pcts, dtype=np.float64)
    lo = np.asarray(ci_lows, dtype=np.float64)
    hi = np.asarray(ci_highs, dtype=np.float64)
    ax.plot(a, v, marker="o", linewidth=2.0, color="#1f77b4", label="Empirical Violation %")
    ax.fill_between(a, lo, hi, alpha=0.22, color="#1f77b4", label="95% Bootstrap CI")
    ax.plot(a, a * 100.0, linestyle="--", color="#d62728", label="Theoretical Bound ($\\alpha \\times 100\\%$)")
    ax.set_xlabel("Conformal Miscoverage Level $\\alpha$")
    ax.set_ylabel("Organ Violation Rate (%)")
    ax.set_title("Conformal Safety: Empirical Violation vs. $\\alpha$")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_violation_vs_certified_pareto(
    points: Sequence[dict],
    out_path: str,
) -> str:
    """V8 Plot 2: All-Frame Violation % vs % CERTIFIED Pareto across methods."""
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    fig, ax = plt.subplots(figsize=(6.6, 4.4), dpi=180)
    # Method-specific offsets to prevent label collisions in clustered Pareto corners
    label_layout = {
        "B1": ((7, 5), "left"),
        "B2": ((7, -11), "left"),
        "B3b": ((-7, 6), "right"),
        "EXT-1b": ((-7, 9), "right"),
        "Ours": ((-8, -13), "right"),
        "B3a": ((7, 6), "left"),
        "EXT-1a": ((-7, 5), "right"),
    }
    for pt in points:
        x = float(pt["certified_pct"])
        y = float(pt["violation_pct"])
        label = str(pt["method"])
        color = "#2ca02c" if label == "Ours" else ("#ff7f0e" if "EXT" in label else "#1f77b4")
        marker = "*" if label == "Ours" else "o"
        size = 180 if label == "Ours" else 75
        ax.scatter([x], [y], s=size, color=color, marker=marker, zorder=5 if label == "Ours" else 4)
        offset, ha = label_layout.get(label, ((5, 4), "left"))
        weight = "bold" if label == "Ours" else "normal"
        ax.annotate(
            label,
            (x, y),
            xytext=offset,
            textcoords="offset points",
            fontsize=8.5,
            fontweight=weight,
            ha=ha,
            color="#1b5e20" if label == "Ours" else "#111111",
        )
    ax.margins(x=0.10, y=0.10)
    ax.set_xlabel("Certified Autonomy Fraction (% CERTIFIED) $\\uparrow$")
    ax.set_ylabel("All-Frame Organ Violation (%) $\\downarrow$")
    ax.set_title("Pareto Frontier: Safety Violation vs. Certified Autonomy")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_latency_vs_safety_pareto(
    points: Sequence[dict],
    out_path: str,
) -> str:
    """Alternate Plot 3: End-to-End / System Latency (ms) vs Safety Violation % Pareto."""
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    fig, ax = plt.subplots(figsize=(6.8, 4.4), dpi=180)

    # Group by series so separate curves (e.g. Uncalibrated vs Ours) are never joined by a bogus chord
    grouped: Dict[str, List[Tuple[float, float, str]]] = {}
    for p in points:
        x = float(p["latency_ms"])
        y = float(p["violation_pct"])
        lbl = str(p["label"])
        series = str(
            p.get("series")
            or ("Ours (Conformal)" if "Ours" in lbl else ("Uncalibrated (q_seg=0)" if "Uncal" in lbl else "Baseline"))
        )
        grouped.setdefault(series, []).append((x, y, lbl))

    for series_name, pts in grouped.items():
        pts_sorted = sorted(pts, key=lambda t: t[0])
        xs = [t[0] for t in pts_sorted]
        ys = [t[1] for t in pts_sorted]
        is_ours = "Ours" in series_name
        color = "#2ca02c" if is_ours else "#d62728"
        marker = "o" if is_ours else "s"
        ax.plot(xs, ys, linestyle="-", color=color, alpha=0.75, linewidth=1.8, marker=marker, markersize=7, label=series_name, zorder=4)
        for idx, (x, y, lbl) in enumerate(pts_sorted):
            # Right-align the rightmost point to avoid clipping at the figure edge
            is_last = idx == len(pts_sorted) - 1 and len(pts_sorted) > 1
            offset = (-6, 7) if is_last else (6, 6)
            ha = "right" if is_last else "left"
            ax.annotate(lbl, (x, y), xytext=offset, textcoords="offset points", fontsize=7.8, ha=ha)

    ax.margins(x=0.10, y=0.15)
    ax.set_xlabel("Pipeline Reaction Latency $\\Delta t_{\\mathrm{sys}}$ (ms) $\\downarrow$")
    ax.set_ylabel("Organ Violation Rate (%) $\\downarrow$")
    ax.set_title("Latency-Coupled Safety Pareto ($\\epsilon_{\\mathrm{dyn}}(\\Delta t_{\\mathrm{sys}})$)")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="center right", framealpha=0.9)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    return out_path
