#!/usr/bin/env python3
"""Learning curves of HCMAGRL against the deep reinforcement learning baselines
(fig_convergence_rl) and against its ablated variants
(fig_convergence_ablation), at equal weights, against environment transitions.

The methods ran different numbers of rollout workers per episode (four or six
for HCMAGRL, four for the ablated variants, one for the baselines), so the
horizontal axis counts environment transitions rather than episodes. Each run
is divided by the budget of its comparison family on its instance, the largest
number of transitions that every method of the family reaches, so the line at
1 marks where the family is compared at equal budget.

The statistics come from figures/data/budget_curves.csv, which
scripts/build_data.py writes. A run's value at a point is the mean of its
trailing 36 trajectories, divided by the reference of the scalarized objective
of its instance (the best evaluated single-objective makespan or cost of any
method). The thin line is the median over the 27 instances at every point of
the grid, the thick line its centred moving average over nine points (about a
seventh of a decade) and the band the smoothed interquartile range. Every line
is solid (see scifig_style). The insets of the ablation figure enlarge the
last decade before the budget, where the variants differ by a few percent.
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.ticker import FixedLocator, FormatStrFormatter, NullLocator

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scifig_style import FULL_MM, data_dir, save, style, use_scifig  # noqa: E402

OURS = "HCMAGRL"
RL = [OURS, "DDQN", "EDQN", "SAC", "D-DRL"]
ABLATION = [OURS, "w/o EdgeAttn", "w/o Hierarchy", "w/o Heterogeneity", "w/o Graph"]
MS, COST = "makespan", "cost"
X_TICKS = [0.001, 0.01, 0.1, 1, 10]
COST_TICKS = [1, 1.5, 2, 3, 4, 6, 8, 12]
# Insets of the ablation figure: x range, y limits and y ticks per objective.
ZOOM_X = (0.1, 1.3)
ZOOM = {MS: ((1.05, 1.27), [1.1, 1.15, 1.2, 1.25]),
        COST: ((1.05, 1.75), [1.1, 1.2, 1.3, 1.4, 1.5, 1.6, 1.7])}


def curves(ax, df, methods, metric):
    """Median over the instances with its interquartile band, ours on top."""
    order = [m for m in methods if m != OURS] + [OURS]
    for k, m in enumerate(order):
        d = df[(df.method == m) & (df.metric == metric)].sort_values("x")
        st = style(m)
        ax.fill_between(d.x, d.q25_smooth, d.q75_smooth, color=st["color"], alpha=0.10, lw=0,
                        zorder=1)
        ax.plot(d.x, d["median"], color=st["color"], lw=0.4, alpha=0.45, zorder=2)
        ax.plot(d.x, d.median_smooth, color=st["color"], ls="-", lw=1.25, zorder=3 + k, label=m,
                marker=st["marker"], markersize=2.8, markeredgewidth=0.4,
                markeredgecolor="white", markevery=(0.04 + 0.017 * k, 0.11))


def budget_axis(ax, xmax):
    """Logarithmic transitions axis with the family budget and the reference marked."""
    ax.axhline(1.0, color="black", lw=0.5, zorder=0)
    ax.axvline(1.0, color="#555555", lw=0.6, zorder=0)
    ax.set_xscale("log")
    ax.set_xlim(1e-3, xmax)
    ax.xaxis.set_major_locator(FixedLocator([t for t in X_TICKS if t <= xmax]))
    ax.xaxis.set_major_formatter(FormatStrFormatter("%g"))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xlabel("Environment transitions / family budget")


def inset(ax, df, methods, metric):
    """The approach to the budget enlarged, medians only."""
    ylim, yticks = ZOOM[metric]
    ins = ax.inset_axes([0.40, 0.42, 0.56, 0.52])
    order = [m for m in methods if m != OURS] + [OURS]
    for k, m in enumerate(order):
        d = df[(df.method == m) & (df.metric == metric)].sort_values("x")
        c = style(m)["color"]
        ins.plot(d.x, d["median"], color=c, lw=0.35, alpha=0.40, zorder=2)
        ins.plot(d.x, d.median_smooth, color=c, lw=1.1, zorder=3 + k)
    ins.axvline(1.0, color="#555555", lw=0.6, zorder=0)
    ins.set_xscale("log")
    ins.set(xlim=ZOOM_X, ylim=ylim)
    ins.xaxis.set_major_locator(FixedLocator([0.1, 0.2, 0.5, 1]))
    ins.xaxis.set_major_formatter(FormatStrFormatter("%g"))
    ins.xaxis.set_minor_locator(NullLocator())
    ins.set_yticks(yticks)
    ins.yaxis.set_major_formatter(FormatStrFormatter("%g"))
    ins.tick_params(labelsize=6, length=1.8, pad=1.5)
    ins.set_facecolor("white")
    ins.grid(True, lw=0.3, alpha=0.7)
    ax.indicate_inset_zoom(ins, edgecolor="#555555", lw=0.5, alpha=0.9)


def figure(df, methods, stem, xmax, ms_ylim, cost_ylim, zoom=False):
    use_scifig(FULL_MM, FULL_MM * 0.40)
    fig, (a, b) = plt.subplots(1, 2, constrained_layout=True)

    curves(a, df, methods, MS)
    budget_axis(a, xmax)
    a.set_ylim(*ms_ylim)
    a.set_ylabel("Makespan / reference makespan")
    a.set_title("(a) Makespan", loc="left")

    curves(b, df, methods, COST)
    budget_axis(b, xmax)
    b.set_yscale("log")
    b.yaxis.set_major_locator(FixedLocator(COST_TICKS))
    b.yaxis.set_major_formatter(FormatStrFormatter("%g"))
    b.yaxis.set_minor_locator(NullLocator())
    b.set_ylim(*cost_ylim)
    b.set_ylabel("Reconfiguration cost / reference cost")
    b.set_title("(b) Reconfiguration cost", loc="left")

    if zoom:
        inset(a, df, methods, MS)
        inset(b, df, methods, COST)
    handles, labels = a.get_legend_handles_labels()
    idx = [labels.index(m) for m in methods]
    fig.legend([handles[i] for i in idx], [labels[i] for i in idx], loc="outside lower center",
               ncol=len(methods), handlelength=2.4, columnspacing=1.5)
    save(fig, stem)


def main():
    df = pd.read_csv(data_dir() / "budget_curves.csv")
    figure(df[df.family == "baseline"], RL, "fig_convergence_rl", xmax=10,
           ms_ylim=(0.95, 2.6), cost_ylim=(0.9, 13))
    figure(df[df.family == "ablation"], ABLATION, "fig_convergence_ablation", xmax=2,
           ms_ylim=(0.95, 2.6), cost_ylim=(0.9, 13), zoom=True)


if __name__ == "__main__":
    main()
