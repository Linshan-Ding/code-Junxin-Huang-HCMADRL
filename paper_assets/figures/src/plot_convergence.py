#!/usr/bin/env python3
"""Learning curves of HCMAGRL against the deep reinforcement learning baselines
and against its ablated variants, at equal weights, in two views.

fig_convergence_rl, fig_convergence_ablation (Figures 7 and 8)
    Per training episode, from figures/data/convergence.csv. Makespan and cost
    are divided by the common references of their instance, the best evaluated
    makespan at alpha_t = 1 and the best evaluated cost at alpha_t = 0 of any
    of the nine methods, so each curve keeps the level its method starts from.
    Per episode the thin line is the median over the 27 instances, the thick
    line its 21-episode centred moving average and the band the interquartile
    range. An episode is not a unit of equal interaction, since a run of
    HCMAGRL collects four or six trajectories per episode, an ablated variant
    four and a baseline one. The vertical lines mark the median episodes at
    which HCMAGRL reaches the family budget at equal weights, read from
    budget_aligned.csv as make_tables.py reads them: with six workers (left)
    and four (right) against the baselines, and with six against the ablated
    variants, since with four, as the variants run, HCMAGRL reaches that budget
    only in the last episodes of training. The insets of the ablation figure
    enlarge episodes 100 to 500, where the variants differ by a few percent.

fig_convergence_rl_budget, fig_convergence_ablation_budget (Appendix C)
    The same runs against environment transitions divided by the family
    budget, from figures/data/budget_curves.csv, which scripts/build_data.py
    writes. A run's value at a point is the mean of its trailing 36
    trajectories over the same common references. The thin line is the median
    over the 27 instances at every point of the grid, the thick line its
    centred moving average over nine points (about a seventh of a decade) and
    the band the smoothed interquartile range. The vertical line at 1 marks
    the family budget. The insets of the ablation figure enlarge the last
    decade before the budget.

Every line is solid (see scifig_style).
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.ticker import FixedLocator, FormatStrFormatter, NullLocator

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scifig_style import (FULL_MM, data_dir, episode_axis, learning_curves,  # noqa: E402
                          save, style, use_scifig)

OURS = "HCMAGRL"
RL = [OURS, "DDQN", "EDQN", "SAC", "D-DRL"]
ABLATION = [OURS, "w/o EdgeAttn", "w/o Hierarchy", "w/o Heterogeneity", "w/o Graph"]
COST_TICKS = [1, 1.5, 2, 3, 4, 6, 8, 12, 16]
LINE = dict(color="#555555", lw=0.6, zorder=0)

# Per-episode view: y limits of the panels and of the ablation insets.
MS_EP, COST_EP = "makespan_mean", "cost_mean"
YLIM_EP = {MS_EP: (0.95, 2.85), COST_EP: (0.9, 17)}
ZOOM_EPISODES = (100, 500)
ZOOM_EP = {MS_EP: ((1.04, 1.25), [1.05, 1.1, 1.15, 1.2]),
           COST_EP: ((1.04, 1.5), [1.1, 1.2, 1.3, 1.4])}

# Transitions view: x ticks, y limits of the panels and of the ablation insets.
MS_TR, COST_TR = "makespan", "cost"
X_TICKS = [0.001, 0.01, 0.1, 1, 10]
YLIM_TR = {MS_TR: (0.95, 2.6), COST_TR: (0.9, 13)}
ZOOM_X = (0.1, 1.3)
ZOOM_TR = {MS_TR: ((1.05, 1.27), [1.1, 1.15, 1.2, 1.25]),
           COST_TR: ((1.05, 1.75), [1.1, 1.2, 1.3, 1.4, 1.5, 1.6, 1.7])}


def budget_episodes(bud: pd.DataFrame, family: str) -> dict[int, float]:
    """Median episode, over the instances at equal weights, at which HCMAGRL
    reaches the family budget, by its number of rollout workers."""
    f = bud[(bud.alignment == "family") & (bud.window == 36) & (bud.method == OURS)
            & (bud.family == family) & (bud.alpha_t == 0.5)]
    return {w: float(f[f.workers == w].episode.median()) for w in (6, 4)}


def cost_axis(ax, ylim) -> None:
    ax.set_yscale("log")
    ax.yaxis.set_major_locator(FixedLocator(COST_TICKS))
    ax.yaxis.set_major_formatter(FormatStrFormatter("%g"))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.set_ylim(*ylim)


def finish(fig, a, methods, stem) -> None:
    handles, labels = a.get_legend_handles_labels()
    idx = [labels.index(m) for m in methods]
    fig.legend([handles[i] for i in idx], [labels[i] for i in idx], loc="outside lower center",
               ncol=len(methods), handlelength=2.4, columnspacing=1.5)
    save(fig, stem)


def style_inset(ins, ax, yticks) -> None:
    ins.set_yticks(yticks)
    ins.yaxis.set_major_formatter(FormatStrFormatter("%g"))
    ins.tick_params(labelsize=6, length=1.8, pad=1.5)
    ins.set_facecolor("white")
    ins.grid(True, lw=0.3, alpha=0.7)
    ax.indicate_inset_zoom(ins, edgecolor="#555555", lw=0.5, alpha=0.9)


# ---------------------------------------------------------------- per episode
def episode_inset(ax, df, methods, metric, budget_eps) -> None:
    """Late training enlarged, thin and thick lines only."""
    ylim, yticks = ZOOM_EP[metric]
    ins = ax.inset_axes([0.40, 0.42, 0.56, 0.52])
    order = [m for m in methods if m != OURS] + [OURS]
    for k, m in enumerate(order):
        d = df[(df.method == m) & (df.metric == metric)].sort_values("episode")
        c = style(m)["color"]
        ins.plot(d.episode, d["median"], color=c, lw=0.35, alpha=0.40, zorder=2)
        ins.plot(d.episode, d.median_smooth, color=c, lw=1.1, zorder=3 + k)
    for ep in budget_eps:
        ins.axvline(ep, **LINE)
    ins.set(xlim=ZOOM_EPISODES, ylim=ylim)
    ins.set_xticks([200, 300, 400, 500])
    style_inset(ins, ax, yticks)


def episode_figure(df, methods, stem, budget_eps, zoom=False) -> None:
    use_scifig(FULL_MM, FULL_MM * 0.40)
    fig, (a, b) = plt.subplots(1, 2, constrained_layout=True)
    n = int(df.episode.max())
    for ax, metric in ((a, MS_EP), (b, COST_EP)):
        learning_curves(ax, df, methods, metric)
        episode_axis(ax, n)
        for ep in budget_eps:
            ax.axvline(ep, **LINE)
    a.set_ylim(*YLIM_EP[MS_EP])
    a.set_ylabel("Makespan / reference makespan")
    a.set_title("(a) Makespan", loc="left")
    cost_axis(b, YLIM_EP[COST_EP])
    b.set_ylabel("Reconfiguration cost / reference cost")
    b.set_title("(b) Reconfiguration cost", loc="left")
    if zoom:
        episode_inset(a, df, methods, MS_EP, budget_eps)
        episode_inset(b, df, methods, COST_EP, budget_eps)
    finish(fig, a, methods, stem)


# ---------------------------------------------------------- per transitions
def transition_curves(ax, df, methods, metric) -> None:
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


def log_axis(ax, lo, hi, ticks) -> None:
    ax.set_xscale("log")
    ax.set_xlim(lo, hi)
    ax.xaxis.set_major_locator(FixedLocator([t for t in ticks if lo <= t <= hi]))
    ax.xaxis.set_major_formatter(FormatStrFormatter("%g"))
    ax.xaxis.set_minor_locator(NullLocator())


def budget_axis(ax, xmax) -> None:
    """Logarithmic transitions axis with the family budget and the reference marked."""
    ax.axhline(1.0, color="black", lw=0.5, zorder=0)
    ax.axvline(1.0, **LINE)
    log_axis(ax, 1e-3, xmax, X_TICKS)
    ax.set_xlabel("Environment transitions / family budget")


def transition_inset(ax, df, methods, metric) -> None:
    """The approach to the budget enlarged, medians only."""
    ylim, yticks = ZOOM_TR[metric]
    ins = ax.inset_axes([0.40, 0.42, 0.56, 0.52])
    order = [m for m in methods if m != OURS] + [OURS]
    for k, m in enumerate(order):
        d = df[(df.method == m) & (df.metric == metric)].sort_values("x")
        c = style(m)["color"]
        ins.plot(d.x, d["median"], color=c, lw=0.35, alpha=0.40, zorder=2)
        ins.plot(d.x, d.median_smooth, color=c, lw=1.1, zorder=3 + k)
    ins.axvline(1.0, **LINE)
    log_axis(ins, *ZOOM_X, [0.1, 0.2, 0.5, 1])
    ins.set_ylim(*ylim)
    style_inset(ins, ax, yticks)


def transition_figure(df, methods, stem, xmax, zoom=False) -> None:
    use_scifig(FULL_MM, FULL_MM * 0.40)
    fig, (a, b) = plt.subplots(1, 2, constrained_layout=True)
    for ax, metric in ((a, MS_TR), (b, COST_TR)):
        transition_curves(ax, df, methods, metric)
        budget_axis(ax, xmax)
    a.set_ylim(*YLIM_TR[MS_TR])
    a.set_ylabel("Makespan / reference makespan")
    a.set_title("(a) Makespan", loc="left")
    cost_axis(b, YLIM_TR[COST_TR])
    b.set_ylabel("Reconfiguration cost / reference cost")
    b.set_title("(b) Reconfiguration cost", loc="left")
    if zoom:
        transition_inset(a, df, methods, MS_TR)
        transition_inset(b, df, methods, COST_TR)
    finish(fig, a, methods, stem)


def main():
    conv = pd.read_csv(data_dir() / "convergence.csv")
    conv = conv[conv.weight == "balanced"]
    bud = pd.read_csv(data_dir() / "budget_aligned.csv")
    base, abl = budget_episodes(bud, "baseline"), budget_episodes(bud, "ablation")
    assert abl[4] >= 490, "the caption of Figure 8 places this budget at the end of training"
    episode_figure(conv, RL, "fig_convergence_rl", [base[6], base[4]])
    episode_figure(conv, ABLATION, "fig_convergence_ablation", [abl[6]], zoom=True)

    curves = pd.read_csv(data_dir() / "budget_curves.csv")
    transition_figure(curves[curves.family == "baseline"], RL, "fig_convergence_rl_budget",
                      xmax=10)
    transition_figure(curves[curves.family == "ablation"], ABLATION,
                      "fig_convergence_ablation_budget", xmax=2, zoom=True)


if __name__ == "__main__":
    main()
