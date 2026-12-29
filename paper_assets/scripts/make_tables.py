#!/usr/bin/env python3
"""Generate every results table and every inline result macro from the CSVs in
figures/data/.

Nothing in the manuscript body types an experimental number by hand: the body
either \\input's a file from tables/ or calls a macro from macros/results.tex.
Re-running this script after a change to the experiments updates both.

Usage:  python3 scripts/make_tables.py
"""
from __future__ import annotations

import math
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "figures" / "data"
def paper_root() -> Path:
    """Where the manuscript lives.

    The paper repository carries only what a compile needs -- sources, class
    files, the figure PDFs -- so this toolchain lives in the code repository
    beside the raw results and writes its products across. Override with
    $HCMAGRL_PAPER; the default is the sibling checkout.
    """
    return Path(os.environ.get(
        "HCMAGRL_PAPER",
        Path(__file__).resolve().parents[3] / "Junxin_Huang_HCMAGRL_RMS_FRT"))


PAPER = paper_root()
TABLES = PAPER / "tables"
MACROS = PAPER / "macros"

# The data key of the proposed method, the working name under which the runs
# were made. The tables print the name of the paper, HMAGRL (TEX below).
OURS = "HCMAGRL"
ABLATION = ["w/o EdgeAttn", "w/o Hierarchy", "w/o Heterogeneity", "w/o Graph"]
RL = ["DDQN", "EDQN", "SAC", "D-DRL"]
ORDER = [OURS] + ABLATION + RL

# Method label -> LaTeX label used in the tables.
TEX = {
    OURS: r"\textbf{HMAGRL}",
    "w/o EdgeAttn": r"HMAGRL$-$A",
    "w/o Hierarchy": r"HMAGRL$-$H",
    "w/o Heterogeneity": r"HMAGRL$-$T",
    "w/o Graph": r"HMAGRL$-$G",
    "DDQN": "DDQN", "EDQN": "EDQN", "SAC": "SAC", "D-DRL": "D-DRL",
}
# Macro-safe names (LaTeX control sequences may only contain letters).
SLUG = {
    OURS: "Ours", "w/o EdgeAttn": "NoAttn", "w/o Hierarchy": "NoHier",
    "w/o Heterogeneity": "NoHet", "w/o Graph": "NoGraph",
    "DDQN": "DDQN", "EDQN": "EDQN", "SAC": "SAC", "D-DRL": "DDRL",
}

macros: dict[str, str] = {}


def put(name: str, value: str) -> None:
    macros[name] = value


def thousands(n: int) -> str:
    """24300 -> 24\\,300, as the paper sets numbers of five digits or more."""
    return f"{n:,}".replace(",", "\\,") if n >= 10_000 else str(n)


def sci(x: float) -> str:
    """4.97e-14 -> $5\\times10^{-14}$."""
    exp = math.floor(math.log10(x))
    mant = round(x / 10 ** exp)
    if mant == 10:
        mant, exp = 1, exp + 1
    return f"${mant}\\times10^{{{exp}}}$"


def stars(p: float) -> str:
    return "$^{***}$" if p < 1e-3 else "$^{**}$" if p < 1e-2 else "$^{*}$" if p < 0.05 else ""


def p_digits(p: float) -> str:
    """Three decimals, or four below 0.01, so that a value never rounds across a star."""
    return f"{p:.4f}" if p < 1e-2 else f"{p:.3f}"


def fmt_p(p: float) -> str:
    return r"$<$0.001" if p < 1e-3 else p_digits(p)


def p_relation(p: float) -> str:
    """A test result as it reads in a sentence or a table header: '$p < 0.001$' or '$p = 0.002$'."""
    return "$p < 0.001$" if p < 1e-3 else f"$p = {p_digits(p)}$"


def write(path: Path, body: str) -> None:
    # The paper repository carries no comments, so a generated table has no header.
    path.write_text(body)
    print(f"  {path.relative_to(PAPER)}")


# --------------------------------------------------------------------------
def table_instances(inst: pd.DataFrame) -> None:
    rows = []
    for _, r in inst.iterrows():
        name = r.instance_id.replace("_", "\\_")
        rows.append(
            f"{r.cid} & {name} & {r.M} & {r.A} & {r.R} & "
            f"{r.J} & {r.op_types} & {r.n_jobs} & {r.n_operations} & "
            f"{r.avg_elig_machines:.2f} & {r.avg_elig_modules:.2f} & "
            f"{r.avg_reconfig_time:.1f} & {r.avg_fuzzy_spread:.1f} & "
            f"{r.avg_reconfig_cost:.1f} \\\\")
    body = (r"""\begin{tabular}{llrrrrrrrrrrrr}
\toprule
 &  & \multicolumn{4}{c}{Dimensions} & \multicolumn{3}{c}{Workload} &
 \multicolumn{2}{c}{Flexibility} & \multicolumn{3}{c}{Reconfiguration} \\
\cmidrule(lr){3-6}\cmidrule(lr){7-9}\cmidrule(lr){10-11}\cmidrule(lr){12-14}
ID & Instance & $M$ & $A$ & $R$ & $J$ & $|\mathcal{O}|$ & jobs & ops &
 cells & mod. & $\bar{t}$ & $\overline{u-\ell}$ & $\bar{c}$ \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}""")
    write(TABLES / "instances.tex", body)
    put("NumInstances", str(len(inst)))
    put("MinOps", str(int(inst.n_operations.min())))
    put("MaxOps", str(int(inst.n_operations.max())))
    put("MinJobs", str(int(inst.n_jobs.min())))
    put("MaxJobs", str(int(inst.n_jobs.max())))
    put("MeanFuzzySpread", f"{inst.avg_fuzzy_spread.mean():.1f}")
    put("MeanReconfigTime", f"{inst.avg_reconfig_time.mean():.1f}")


# --------------------------------------------------------------------------
def table_main(cells: pd.DataFrame, pair: pd.DataFrame) -> None:
    cells = cells.copy()
    cells["M"] = cells.instance_id.str.extract(r"M(\d+)_").astype(int)
    out = []
    for m in ORDER:
        d = cells[cells.method == m]
        cs = []
        for M in (4, 8, 12):
            g = d[d.M == M]
            cs += [f"{g.makespan_mean.mean():.1f}", f"{g.cost_mean.mean():.1f}"]
        cs += [f"{d.makespan_mean.mean():.1f}", f"{d.cost_mean.mean():.1f}"]
        out.append((m, cs))

    # Bold the best value in each column.
    best = []
    for c in range(8):
        vals = [float(cs[c]) for _, cs in out]
        best.append(min(vals))
    rows = []
    for m, cs in out:
        cells_tex = []
        for c, v in enumerate(cs):
            cells_tex.append(rf"\textbf{{{v}}}" if float(v) == best[c] else v)
        rows.append(f"{TEX[m]} & " + " & ".join(cells_tex) + r" \\")
    rows.insert(1, r"\addlinespace")
    rows.insert(6, r"\addlinespace")

    body = (r"""\begin{tabular}{lrrrrrrrr}
\toprule
 & \multicolumn{2}{c}{$M=4$} & \multicolumn{2}{c}{$M=8$} &
 \multicolumn{2}{c}{$M=12$} & \multicolumn{2}{c}{All instances} \\
\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(lr){8-9}
Method & $C_{\max}$ & $Z$ & $C_{\max}$ & $Z$ & $C_{\max}$ & $Z$ & $C_{\max}$ & $Z$ \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}""")
    write(TABLES / "main_results.tex", body)

    for m in ORDER:
        d = cells[cells.method == m]
        put(f"Makespan{SLUG[m]}", f"{d.makespan_mean.mean():.1f}")
        put(f"Cost{SLUG[m]}", f"{d.cost_mean.mean():.1f}")

    # Section 5.2.2 and Appendix C state these orderings of the table
    ms = {m: cells[cells.method == m].makespan_mean.mean() for m in ORDER}
    cost = {m: cells[cells.method == m].cost_mean.mean() for m in ORDER}
    group = {(m, M): cells[(cells.method == m) & (cells.M == M)] for m in ORDER for M in (4, 8, 12)}
    assert ms[OURS] == min(ms.values()), "HMAGRL has the shortest overall makespan"
    shortest = {M: min(ORDER, key=lambda m: group[m, M].makespan_mean.mean()) for M in (4, 8, 12)}
    assert shortest[4] == OURS and shortest[12] == OURS and shortest[8] != OURS, shortest
    for M in (4, 8, 12):
        for m in RL:
            assert group[OURS, M].makespan_mean.mean() < group[m, M].makespan_mean.mean()
            assert group[OURS, M].cost_mean.mean() < group[m, M].cost_mean.mean()
    assert min(RL, key=ms.get) == "EDQN", "EDQN has the shortest makespan of the baselines"
    assert max(RL, key=ms.get) == "DDQN" and max(RL, key=cost.get) == "DDQN"
    assert min(ORDER, key=cost.get) == "w/o Hierarchy", "the flat variant has the lowest cost"
    assert max([OURS] + ABLATION, key=ms.get) == "w/o Hierarchy"
    listed = [OURS, "w/o Graph", "w/o Heterogeneity", "w/o EdgeAttn", "w/o Hierarchy",
              "EDQN", "D-DRL", "SAC", "DDQN"]
    assert sorted(ORDER, key=ms.get) == listed, "Appendix C lists the methods by makespan"


def tradeoff_macros(cells: pd.DataFrame) -> None:
    """How the objectives respond to the weight (Figure 9, Section 5.2.4).

    As in the figure, each instance is divided by its own value at
    alpha_t = 0.5 and the ratios are averaged over the instances.
    """
    rel = {}
    for m in ORDER:
        p = cells[cells.method == m].pivot_table(index="instance_id", columns="alpha_t",
                                                 values=["makespan_mean", "cost_mean"])
        rel[m] = (p["makespan_mean"].div(p["makespan_mean"][0.5], axis=0).mean(),
                  p["cost_mean"].div(p["cost_mean"][0.5], axis=0).mean())
    ms, cost = rel[OURS]
    assert (np.diff(ms.to_numpy()) < 0).all(), "the makespan of HMAGRL falls with alpha_t"
    assert cost[0.0] > cost[0.25] and (np.diff(cost.loc[0.25:].to_numpy()) > 0).all(), \
        "the cost of HMAGRL rises from alpha_t = 0.25 on and is higher at 0 than at 0.25"
    drop = {m: 1.0 - rel[m][0][1.0] / rel[m][0][0.0] for m in [OURS] + ABLATION}
    dev = max((rel[m][0] - 1.0).abs().max() for m in RL)
    assert min(drop[m] for m in ABLATION) > 0.1 and dev < 0.05
    put("TradeoffMsDropOurs", f"{100 * drop[OURS]:.0f}\\%")
    put("TradeoffMsDropVariantMin", f"{100 * min(drop[m] for m in ABLATION):.0f}\\%")
    put("TradeoffBaseMsDev", f"{100 * dev:.0f}\\%")


# --------------------------------------------------------------------------
def gap_macros(pair: pd.DataFrame) -> None:
    """Mean relative gaps of HMAGRL over the 135 settings at 500 episodes,
    which Table main_results reports per cell count and Section 5.2.2 quotes."""
    for _, r in pair.iterrows():
        tag = {"makespan": "Ms", "cost": "Cost"}[r.metric]
        put(f"Gap{tag}{SLUG[r.method_b]}", f"{abs(r.rel_gap_pct):.1f}\\%")
        assert r.rel_gap_pct < 0 or r.method_b in ABLATION, f"{r.method_b} beats HMAGRL on {r.metric}"
    put("NCells", str(int(pair.n_pairs.iloc[0])))


# --------------------------------------------------------------------------
# The scalarized objective with the instance as the unit (Section 5.2.5)
# --------------------------------------------------------------------------
# tag, alignment, window: the three alignments of the main table and the
# shorter window that the appendix checks them with
ALIGNMENTS = (("Eval", "evaluation", 0), ("Budget", "family", 36), ("Traj", "trajectories", 36))
SHORT = (("BudgetShort", "family", 24), ("TrajShort", "trajectories", 24))
ALIGN_HEAD = {"Eval": "500 episodes, evaluation", "Budget": "Family budget, training",
              "Traj": "480 trajectories, training", "BudgetShort": "Family budget",
              "TrajShort": "480 trajectories"}
FAMILIES = (("baseline", RL, "Reinforcement learning baselines"),
            ("ablation", ABLATION, "Ablated variants"))
ALPHA = 0.05


def holm(p: np.ndarray) -> np.ndarray:
    """Holm step-down adjustment of a family of p-values."""
    order, adj, run = np.argsort(p), np.empty(len(p)), 0.0
    for k, i in enumerate(order):
        run = max(run, (len(p) - k) * p[i])
        adj[i] = min(1.0, run)
    return adj


def family_test(bud: pd.DataFrame, alignment: str, window: int, family: str,
                weights: tuple | None = None) -> dict:
    """HMAGRL against the other four methods of a family, one block per instance.

    The statistic of an instance is the mean over its weights of
    log(F_HMAGRL / F_X), negative when HMAGRL is better. Restricted to the
    weights 0 and 1 it is the log ratio of the raw objective, which needs no
    reference. Exact Wilcoxon signed-rank tests are Holm-corrected over the
    four comparisons, and the Friedman test ranks the five methods within
    each instance.
    """
    members = [OURS] + dict((f, m) for f, m, _ in FAMILIES)[family]
    s = bud[bud.alignment == alignment]
    if alignment != "evaluation":
        s = s[s.window == window]
    if alignment == "family":
        s = s[s.family == family]
    s = s[s.method.isin(members)]
    if weights is not None:
        s = s[s.alpha_t.isin(weights)]
    logf = np.log(s.pivot_table(index=["instance_id", "alpha_t"], columns="method", values="F"))
    block = logf.groupby(level=0).mean()[members]
    assert len(block) == 27 and block.notna().all().all()
    out = {"methods": {}, "n": len(block)}
    raw = []
    for m in members[1:]:
        d = block[OURS] - block[m]
        raw.append(stats.wilcoxon(d, method="exact").pvalue)
        out["methods"][m] = {"better": int((d < 0).sum()),
                             "delta": 100.0 * (np.exp(np.median(d)) - 1.0), "p": raw[-1]}
    for m, pa in zip(members[1:], holm(np.array(raw))):
        out["methods"][m]["p_holm"] = pa
        out["methods"][m]["separated"] = pa < ALPHA
    chi2, pf = stats.friedmanchisquare(*[block[m] for m in members])
    out["friedman"], out["friedman_p"] = chi2, pf
    out["ranks"] = block.rank(axis=1).mean().to_dict()
    # settings in which one method dominates the other on both objectives
    for m in members[1:]:
        a = s[s.method == OURS].set_index(["instance_id", "alpha_t"])
        b = s[s.method == m].set_index(["instance_id", "alpha_t"]).loc[a.index]
        dom = ((a.makespan <= b.makespan) & (a.cost <= b.cost)
               & ((a.makespan < b.makespan) | (a.cost < b.cost)))
        lost = ((b.makespan <= a.makespan) & (b.cost <= a.cost)
                & ((b.makespan < a.makespan) | (b.cost < a.cost)))
        out["methods"][m].update(dominates=int(dom.sum()), dominated=int(lost.sum()),
                                 ms_better=int((a.makespan < b.makespan).sum()),
                                 cost_better=int((a.cost < b.cost).sum()), settings=len(a))
    return out


def budget_tables(bud: pd.DataFrame) -> None:
    res = {(tag, fam): family_test(bud, al, w, fam)
           for tag, al, w in ALIGNMENTS + SHORT for fam, _, _ in FAMILIES}
    single = {(tag, fam): family_test(bud, al, w, fam, weights=(0.0, 1.0))
              for tag, al, w in ALIGNMENTS for fam, _, _ in FAMILIES}

    def cells(r: dict) -> str:
        return f"${r['delta']:+.1f}$ & {r['better']} & {fmt_p(r['p_holm'])}{stars(r['p_holm'])}"

    # ---- statistics.tex: the three alignments
    rows = []
    for fam, members, label in reversed(FAMILIES):
        rows.append(rf"\multicolumn{{10}}{{l}}{{\textit{{{label}}}}} \\")
        for m in members:
            rows.append(f"\\quad {TEX[m]} & "
                        + " & ".join(cells(res[tag, fam]["methods"][m]) for tag, _, _ in ALIGNMENTS)
                        + r" \\")
        rows.append(r"\addlinespace")
    head = " & ".join(rf"\multicolumn{{3}}{{c}}{{{ALIGN_HEAD[t]}}}" for t, _, _ in ALIGNMENTS)
    body = (r"""\begin{tabular}{lrrrrrrrrr}
\toprule
 & """ + head + r""" \\
\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(lr){8-10}
HMAGRL versus & $\Delta$ (\%) & Better & $p$ & $\Delta$ (\%) & Better & $p$ &
 $\Delta$ (\%) & Better & $p$ \\
\midrule
""" + "\n".join(rows[:-1]) + r"""
\bottomrule
\multicolumn{10}{l}{\footnotesize For each instance, the ratio of the $F$ of HMAGRL to that
 of the compared method is averaged geometrically} \\
\multicolumn{10}{l}{\footnotesize over the five weights. $\Delta$ is the median of this mean
 over the 27 instances, minus one, so negative values} \\
\multicolumn{10}{l}{\footnotesize favor HMAGRL. Better counts the instances out of 27 in
 which HMAGRL has the lower $F$. The $p$ values come} \\
\multicolumn{10}{l}{\footnotesize from exact Wilcoxon signed-rank tests, Holm-corrected
 within each family. $^{*}p<0.05$, $^{**}p<0.01$, $^{***}p<0.001$.} \\
\end{tabular}""")
    write(TABLES / "statistics.tex", body)

    # ---- ranks.tex: Friedman over the instance blocks
    rows = []
    for fam, members, label in FAMILIES:
        rows.append(rf"\multicolumn{{4}}{{l}}{{\textit{{{label}}}}} \\")
        best = {tag: min(res[tag, fam]["ranks"].values()) for tag, _, _ in ALIGNMENTS}
        for m in [OURS] + members:
            vals = []
            for tag, _, _ in ALIGNMENTS:
                r = res[tag, fam]["ranks"][m]
                vals.append(rf"\textbf{{{r:.2f}}}" if r == best[tag] else f"{r:.2f}")
            rows.append(f"\\quad {TEX[m]} & " + " & ".join(vals) + r" \\")
        rows.append(r"\quad Friedman $\chi^2$ & "
                    + " & ".join(f"{res[t, fam]['friedman']:.1f}" for t, _, _ in ALIGNMENTS) + r" \\")
        rows.append(r"\addlinespace")
    assert all(res[t, f]["friedman_p"] < 1e-3 for t, _, _ in ALIGNMENTS for f, _, _ in FAMILIES)
    body = (r"""\begin{tabular}{lrrr}
\toprule
Method & """ + " & ".join(ALIGN_HEAD[t].split(",")[0] for t, _, _ in ALIGNMENTS) + r""" \\
\midrule
""" + "\n".join(rows[:-1]) + r"""
\bottomrule
\multicolumn{4}{l}{\footnotesize Average rank of $F$ within each family over the 27
 instance} \\
\multicolumn{4}{l}{\footnotesize blocks, lower is better. Every Friedman test has
 $p < 0.001$.} \\
\end{tabular}""")
    write(TABLES / "ranks.tex", body)

    # ---- budget_sensitivity.tex: shorter window and reference-free settings
    def short(r: dict) -> str:
        return f"{r['better']} & {fmt_p(r['p_holm'])}{stars(r['p_holm'])}"

    rows = []
    for fam, members, label in reversed(FAMILIES):
        rows.append(rf"\multicolumn{{11}}{{l}}{{\textit{{{label}}}}} \\")
        for m in members:
            rows.append(f"\\quad {TEX[m]} & "
                        + " & ".join(short(res[t, fam]["methods"][m]) for t, _, _ in SHORT) + " & "
                        + " & ".join(short(single[t, fam]["methods"][m]) for t, _, _ in ALIGNMENTS)
                        + r" \\")
        rows.append(r"\addlinespace")
    body = (r"""\begin{tabular}{lrrrrrrrrrr}
\toprule
 & \multicolumn{4}{c}{Window of 24 trajectories} &
 \multicolumn{6}{c}{Weights $\alpha_t \in \{0, 1\}$ only} \\
\cmidrule(lr){2-5}\cmidrule(lr){6-11}
 & \multicolumn{2}{c}{Family budget} & \multicolumn{2}{c}{480 trajectories} &
 \multicolumn{2}{c}{500 episodes} & \multicolumn{2}{c}{Family budget} &
 \multicolumn{2}{c}{480 trajectories} \\
\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(lr){8-9}\cmidrule(lr){10-11}
HMAGRL versus & Better & $p$ & Better & $p$ & Better & $p$ & Better & $p$ & Better & $p$ \\
\midrule
""" + "\n".join(rows[:-1]) + r"""
\bottomrule
\multicolumn{11}{l}{\footnotesize Better and $p$ as in Table~\ref{tab:stats}. With
 $\alpha_t \in \{0, 1\}$ the ratio of $F$ is the ratio of the raw objective.} \\
\end{tabular}""")
    write(TABLES / "budget_sensitivity.tex", body)

    # ---- macros, with the orderings the text states
    for (tag, fam), r in res.items():
        T = tag
        put(f"FriedmanChi{T}{fam.capitalize()}", f"{r['friedman']:.1f}")
        for m, x in r["methods"].items():
            put(f"Better{T}{SLUG[m]}", str(x["better"]))
            put(f"Delta{T}{SLUG[m]}", f"{abs(x['delta']):.1f}\\%")
            put(f"PHolm{T}{SLUG[m]}", p_relation(x["p_holm"]))
            put(f"Dominates{T}{SLUG[m]}", str(x["dominates"]))
            put(f"Dominated{T}{SLUG[m]}", str(x["dominated"]))
            put(f"MsBetter{T}{SLUG[m]}", str(x["ms_better"]))
            put(f"CostBetter{T}{SLUG[m]}", str(x["cost_better"]))
    for (tag, fam), r in single.items():
        for m, x in r["methods"].items():
            put(f"SingleBetter{tag}{SLUG[m]}", str(x["better"]))
            put(f"SinglePHolm{tag}{SLUG[m]}", p_relation(x["p_holm"]))
    # single-objective settings alone (Section 5.2.5): the baselines stay separated,
    # the flat variant leads at equal budget, the typed graph only at 500 episodes
    for tag, _, _ in ALIGNMENTS:
        sb, sa = single[tag, "baseline"]["methods"], single[tag, "ablation"]["methods"]
        assert all(x["separated"] and x["better"] > 27 / 2 for x in sb.values()), tag
        assert not sa["w/o EdgeAttn"]["separated"] and not sa["w/o Graph"]["separated"]
        assert bool(sa["w/o Heterogeneity"]["separated"]) == (tag == "Eval"), tag
        if tag != "Eval":
            assert sa["w/o Hierarchy"]["separated"] and sa["w/o Hierarchy"]["better"] < 27 / 2
    for tag, _, _ in ALIGNMENTS:
        base = res[tag, "baseline"]["methods"]
        put(f"Better{tag}BaseMin", str(min(x["better"] for x in base.values())))
        put(f"Delta{tag}BaseMin", f"{min(abs(x['delta']) for x in base.values()):.1f}\\%")
        put(f"Delta{tag}BaseMax", f"{max(abs(x['delta']) for x in base.values()):.1f}\\%")
        put(f"Dominates{tag}BaseMin", str(min(x["dominates"] for x in base.values())))
        put(f"Dominated{tag}BaseMax", str(max(x["dominated"] for x in base.values())))
        assert all(x["delta"] < 0 and x["p_holm"] < 1e-3 for x in base.values()), tag
    assert min(x["better"] for x in res["Eval", "baseline"]["methods"].values()) == 27
    put("NSettings", str(res["Eval", "baseline"]["methods"]["DDQN"]["settings"]))
    put("AlignTrajectories", "480")
    put("BudgetWindow", str(dict((t, w) for t, _, w in ALIGNMENTS)["Budget"]))
    put("BudgetWindowShort", str(dict((t, w) for t, _, w in SHORT)["BudgetShort"]))
    # the full model leads the ablation family at 500 episodes, the flat variant
    # at both equal-budget alignments
    lead = {t: min(res[t, "ablation"]["ranks"], key=res[t, "ablation"]["ranks"].get)
            for t, _, _ in ALIGNMENTS}
    assert lead == {"Eval": OURS, "Budget": "w/o Hierarchy", "Traj": "w/o Hierarchy"}, lead

    sep = {t: {m for f, _, _ in FAMILIES for m, x in res[t, f]["methods"].items() if x["separated"]}
           for t, _, _ in ALIGNMENTS + SHORT}
    abl = set(ABLATION)
    # the typed graph is separated everywhere, edge attention at 500 episodes and
    # at the family budget only, the hierarchy and message passing nowhere
    assert sep["Eval"] & abl == {"w/o Heterogeneity", "w/o EdgeAttn"}, sep["Eval"]
    assert sep["Budget"] & abl == {"w/o Heterogeneity", "w/o EdgeAttn"}, sep["Budget"]
    assert sep["Traj"] & abl == {"w/o Heterogeneity"}, sep["Traj"]
    assert sep["BudgetShort"] == sep["Budget"] and sep["TrajShort"] == sep["Traj"]
    for t in ("Budget", "Traj"):
        flat = res[t, "ablation"]["methods"]["w/o Hierarchy"]
        assert flat["delta"] > 0 and flat["better"] < 27 / 2, "the flat variant is ahead on F"
        assert flat["ms_better"] > flat["settings"] / 2 > flat["cost_better"], "makespan for cost"
    for t, _, _ in ALIGNMENTS:
        het = res[t, "ablation"]["methods"]["w/o Heterogeneity"]
        assert het["dominates"] > het["dominated"]
    assert all(res[t, f]["ranks"][OURS] == min(res[t, f]["ranks"].values())
               for t in ("Eval", "Budget", "Traj") for f in ("baseline",))
    put("FlatBetterBudget", str(27 - res["Budget", "ablation"]["methods"]["w/o Hierarchy"]["better"]))
    put("FlatBetterTraj", str(27 - res["Traj", "ablation"]["methods"]["w/o Hierarchy"]["better"]))

    # weight by weight at the family budget, the flat variant leads only where
    # cost is the sole objective (Section 5.2.3)
    s = bud[(bud.alignment == "family") & (bud.family == "ablation") & (bud.window == 36)]
    f = s.pivot_table(index=["instance_id", "alpha_t"], columns="method", values="F")
    ours_better = (f[OURS] < f["w/o Hierarchy"]).groupby(level=1).sum()
    flat_cost_only = 27 - int(ours_better[0.0])
    others = ours_better.drop(0.0)
    assert flat_cost_only > 27 / 2 and others.min() > 27 / 2, ours_better.to_dict()
    put("FlatCostOnlyBudget", str(flat_cost_only))
    put("HierOtherBudgetMin", str(int(others.min())))
    put("HierOtherBudgetMax", str(int(others.max())))

    # ---- all nine methods pooled, at the two alignments they share (Appendix C)
    variants = [OURS] + ABLATION
    for tag, al, w in (("Eval", "evaluation", 0), ("Traj", "trajectories", 36)):
        s9 = bud[bud.alignment == al] if al == "evaluation" else bud[(bud.alignment == al)
                                                                     & (bud.window == w)]
        block = np.log(s9.pivot_table(index=["instance_id", "alpha_t"], columns="method",
                                      values="F")).groupby(level=0).mean()
        chi2, pf = stats.friedmanchisquare(*[block[m] for m in ORDER])
        assert pf < 1e-3
        ranks = block.rank(axis=1).mean()
        assert max(ranks[m] for m in variants) < min(ranks[m] for m in RL), "families overlap"
        put(f"FriedmanChiAll{tag}", f"{chi2:.1f}")
        put(f"RankAll{tag}VariantMin", f"{min(ranks[m] for m in variants):.2f}")
        put(f"RankAll{tag}VariantMax", f"{max(ranks[m] for m in variants):.2f}")
        put(f"RankAll{tag}BaseMin", f"{min(ranks[m] for m in RL):.2f}")
        put(f"RankAll{tag}BaseMax", f"{max(ranks[m] for m in RL):.2f}")

    # ---- when the methods reach the family budgets, at equal weights as in
    #      Figures 7 and 8, whose vertical lines plot_convergence.py draws from
    #      the same rows
    f = bud[(bud.alignment == "family") & (bud.window == 36) & (bud.method == OURS)]
    equal = bud[(bud.alignment == "family") & (bud.window == 36) & (bud.alpha_t == 0.5)]
    ours = equal[equal.method == OURS]
    for fam, tag in (("baseline", "Base"), ("ablation", "Abl")):
        for workers, wtag in ((6, "Six"), (4, "Four")):
            ep = ours[(ours.family == fam) & (ours.workers == workers)].episode.median()
            assert ep == round(ep), "a budget line of Figure 7 or 8 falls between two episodes"
            put(f"BudgetEpOurs{tag}{wtag}", f"{ep:.0f}")
    # the caption of Figure 8 says that with four workers this comes only at the end
    assert ours[(ours.family == "ablation") & (ours.workers == 4)].episode.median() >= 490
    base = equal[(equal.family == "baseline") & equal.method.isin(RL)].groupby("method").episode.median()
    put("BudgetEpBaseMin", f"{base.min():.0f}")
    put("BudgetEpBaseMax", f"{base.max():.0f}")
    put("TrajEpisodesSix", str(480 // 6))
    put("TrajEpisodesFour", str(480 // 4))

    # ---- calibration of the training rollouts against the evaluation at 500 episodes
    ev = bud[bud.alignment == "evaluation"].set_index(["method", "instance_id", "alpha_t"]).F
    tr = bud[(bud.alignment == "training") & (bud.window == 36)].set_index(
        ["method", "instance_id", "alpha_t"]).F
    cal = (100.0 * (tr / ev.loc[tr.index] - 1.0)).groupby(level=0).median()

    def pct(x: float) -> str:
        return f"${x:.1f}\\%$" if x < 0 else f"{x:.1f}\\%"

    put("CalibOurs", pct(cal[OURS]))
    put("CalibBaseMin", pct(cal[RL].min()))
    put("CalibBaseMax", pct(cal[RL].max()))
    put("CalibAblMin", pct(cal[ABLATION].min()))
    put("CalibAblMax", pct(cal[ABLATION].max()))
    smallest_gap = min(abs(x["delta"]) for x in res["Eval", "baseline"]["methods"].values())
    assert cal.abs().max() < smallest_gap / 2, "calibration error comparable with the gaps"
    # Within the ablation family the calibration is not small (Section 5.1.3). Read on
    # the training values instead of the evaluation at 500 episodes, every comparison
    # keeps its direction, but the median gap moves by as much as the gaps themselves.
    abl_gaps = [abs(x["delta"]) for x in res["Budget", "ablation"]["methods"].values()]
    assert max(abs(cal[m] - cal[OURS]) for m in ABLATION) > min(abl_gaps)
    shift = {}
    for fam, members, _ in FAMILIES:
        trained = family_test(bud, "training", 36, fam)["methods"]
        for m in members:
            e, t = res["Eval", fam]["methods"][m], trained[m]
            assert np.sign(e["delta"]) == np.sign(t["delta"]), m
            assert (e["better"] > 27 / 2) == (t["better"] > 27 / 2), m
            shift[m] = abs(t["delta"] - e["delta"])
    shift_abl = max(shift[m] for m in ABLATION)
    assert min(abl_gaps) <= shift_abl <= max(abl_gaps), (shift_abl, abl_gaps)
    put("ShiftAblMax", f"{shift_abl:.1f}")

    # ---- the instances on which the evaluation is already matched in trajectories
    four = sorted(f[(f.family == "ablation") & (f.workers == 4)].instance_id.unique())
    assert four == sorted(i for i in bud.instance_id.unique()
                          if i.startswith("M4_") or i.startswith("M8_A6_")), four
    ev = bud[bud.alignment == "evaluation"]
    logf = np.log(ev.pivot_table(index=["instance_id", "alpha_t"], columns="method", values="F"))
    block = logf.groupby(level=0).mean().loc[four]
    better = [int((block[OURS] < block[m]).sum()) for m in ABLATION]
    put("MatchedInstances", str(len(four)))
    put("MatchedBetterMin", str(min(better)))
    put("MatchedBetterMax", str(max(better)))
    assert all(b > len(four) / 2 for b in better)
    # evaluated values at matched trajectories favor the typed graph most (Section 5.2.3)
    het = better[ABLATION.index("w/o Heterogeneity")]
    assert het == max(better), better
    put("MatchedBetterNoHet", str(het))


def table_indicators(ind: pd.DataFrame, win: pd.DataFrame) -> None:
    for group, members in (("rl", [OURS] + RL), ("ablation", [OURS] + ABLATION)):
        rows = []
        for ind_name in ("IGD", "Spread", "HV"):
            sub = ind[(ind.group == group) & (ind.indicator == ind_name)]
            means = {m: sub[sub.method == m]["value"].mean() for m in members}
            wins = {m: win[(win.group == group) & (win.indicator == ind_name)
                           & (win.method == m)]["win_rate"].iloc[0] for m in members}
            target = max if ind_name == "HV" else min
            bestv = target(means.values())
            cs = []
            for m in members:
                v = f"{means[m]:.3f}"
                cs.append(rf"\textbf{{{v}}}" if means[m] == bestv else v)
            rows.append(f"{ind_name} (mean) & " + " & ".join(cs) + r" \\")
            bw = max(wins.values())
            cs = []
            for m in members:
                v = f"{wins[m]:.1f}"
                cs.append(rf"\textbf{{{v}}}" if wins[m] == bw else v)
            rows.append(r"\quad win rate (\%) & " + " & ".join(cs) + r" \\")
            rows.append(r"\addlinespace")
            for m in members:
                put(f"{ind_name}Win{SLUG[m]}{group.capitalize()}", f"{wins[m]:.1f}\\%")
        head = " & ".join(TEX[m] for m in members)
        body = (r"\begin{tabular}{l" + "r" * len(members) + r"""}
\toprule
Indicator & """ + head + r""" \\
\midrule
""" + "\n".join(rows[:-1]) + r"""
\bottomrule
\multicolumn{""" + str(len(members) + 1) + r"""}{l}{\footnotesize Means over the
 27 instances. IGD and Spread are minimized, HV is maximized.} \\
\end{tabular}""")
        write(TABLES / f"indicators_{group}.tex", body)


# --------------------------------------------------------------------------
def table_benchmark(bm: pd.DataFrame) -> None:
    """Instance sizes are the rows: with 12 sizes and 5 algorithms under two
    budgets, the transposed layout is the only one that fits the text width."""
    sizes = bm[bm.criterion == "evaluations"]["size"].unique().tolist()
    algos = ["SADE", "MSELS", "IGA", "DABC", OURS]
    crits = ("evaluations", "runtime")
    tab = {(c, a): bm[(bm.criterion == c) & (bm.algorithm == a)]
                     .set_index("size")["makespan"] for c in crits for a in algos}

    rows = []
    for s in sizes + ["Average"]:
        cells = []
        for c in crits:
            vals = {a: (tab[(c, a)].reindex(sizes).mean() if s == "Average"
                        else tab[(c, a)].get(s, np.nan)) for a in algos}
            best = min(vals.values())
            for a in algos:
                t = f"{vals[a]:.1f}"
                cells.append(rf"\textbf{{{t}}}" if vals[a] == best else t)
        label = s if s == "Average" else s.replace("x", r"$\times$")
        if s == "Average":
            rows.append(r"\midrule")
            label = r"\textit{Average}"
        rows.append(f"{label} & " + " & ".join(cells) + r" \\")

    head = " & ".join(TEX.get(a, a) for a in algos)
    body = (r"\begin{tabular}{l" + "r" * (2 * len(algos)) + r"""}
\toprule
 & \multicolumn{5}{c}{Termination: $m\,n\times 1000$ evaluations}
 & \multicolumn{5}{c}{Termination: $m\,n\times 8$\,s} \\
\cmidrule(lr){2-6}\cmidrule(lr){7-11}
Size $m\times n$ & """ + head + " & " + head + r""" \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\multicolumn{11}{l}{\footnotesize Makespan on the public RMSSP benchmark. The
 metaheuristic results are those of their source under its two termination} \\
\multicolumn{11}{l}{\footnotesize criteria, and HMAGRL is a single set of
 results compared against both. Best value per block in bold.} \\
\end{tabular}""")
    write(TABLES / "benchmark.tex", body)

    ours = bm[(bm.criterion == "evaluations") & (bm.algorithm == OURS)]["makespan"].mean()
    for a in ("DABC", "IGA", "SADE", "MSELS"):
        for crit, tag in (("evaluations", "Ev"), ("runtime", "Rt")):
            v = bm[(bm.criterion == crit) & (bm.algorithm == a)]["makespan"].mean()
            put(f"Bench{tag}{a}", f"{v:.1f}")
            # Reported as a magnitude; the direction is stated in words.
            put(f"BenchGap{tag}{a}", f"{abs(100 * (ours - v) / v):.1f}\\%")
    put("BenchOurs", f"{ours:.1f}")
    # Section 5.3: under the evaluation limit DABC leads on every size with ten
    # jobs and HMAGRL on every size with twenty
    ev = {a: tab[("evaluations", a)] for a in ("DABC", OURS)}
    for s in sizes:
        n = int(s.split("x")[1])
        if n == 10:
            assert ev["DABC"][s] < ev[OURS][s], s
        if n == 20:
            assert ev[OURS][s] < ev["DABC"][s], s


# --------------------------------------------------------------------------
def table_runtime(rt: pd.DataFrame) -> None:
    rows = []
    for m in ORDER:
        d = rt[rt.method == m]
        if d.empty:
            continue
        cs = [f"{d[d.M == M].sec_per_episode.mean():.2f}" for M in (4, 8, 12)]
        rows.append(f"{TEX[m]} & " + " & ".join(cs) +
                    f" & {d.sec_per_episode.mean():.2f} \\\\")
    body = (r"""\begin{tabular}{lrrrr}
\toprule
Method & $M=4$ & $M=8$ & $M=12$ & Mean \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\multicolumn{5}{l}{\footnotesize Wall-clock seconds per training episode,
 averaged over the nine instances} \\
\multicolumn{5}{l}{\footnotesize of each size group at $\alpha_t=\alpha_c=0.5$.} \\
\end{tabular}""")
    write(TABLES / "runtime.tex", body)
    for m in ORDER:
        d = rt[rt.method == m]
        if not d.empty:
            put(f"Sec{SLUG[m]}", f"{d.sec_per_episode.mean():.2f}")


# --------------------------------------------------------------------------
# Dominance counts behind the two front figures
# --------------------------------------------------------------------------
PARETO_RL_CIDS = ["C11", "C18", "C21", "C23", "C24", "C25"]
PARETO_ABL_CIDS = ["C3", "C5", "C17", "C19", "C20", "C21"]


def pareto_macros(pts: pd.DataFrame) -> None:
    """How the plotted fronts stand against ours, counted rather than eyeballed."""
    f = pts[pts.nondominated]

    def dominated(a, b):
        """Rows of b that some row of a dominates."""
        return sum(bool(np.any(np.all(a <= p, axis=1) & np.any(a < p, axis=1)))
                   for p in b)

    for tag, rivals, cids in (("Rl", RL, PARETO_RL_CIDS),
                              ("Abl", ABLATION, PARETO_ABL_CIDS)):
        beaten = total = lost = mine = 0
        for c in cids:
            ours = f[(f.cid == c) & (f.method == OURS)][["makespan", "cost"]].to_numpy()
            them = f[(f.cid == c) & (f.method.isin(rivals))][["makespan", "cost"]].to_numpy()
            total += len(them)
            mine += len(ours)
            beaten += dominated(ours, them)
            lost += dominated(them, ours)
        put(f"FrontBeaten{tag}", str(beaten))
        put(f"FrontTotal{tag}", str(total))
        put(f"FrontLost{tag}", str(lost))
        put(f"FrontOurs{tag}", str(mine))

    # The lower cost of the flat variant is a shift of its averages, not of its
    # front (Section 5.2.4): its lowest evaluated cost undercuts that of the full
    # model on a minority of the instances.
    lo = pts.groupby(["instance_id", "method"]).cost.min().unstack()
    below = int((lo["w/o Hierarchy"] < lo[OURS]).sum())
    assert len(lo) == 27 and below < len(lo) / 2, below
    put("FlatMinCostBelow", str(below))
    # one of those instances is C20, which the caption of the ablation grid names
    by_cid = pts.groupby(["cid", "method"]).cost.min().unstack()
    assert by_cid.loc["C20", "w/o Hierarchy"] < by_cid.loc["C20", OURS]


# --------------------------------------------------------------------------
FINAL_EPISODES = 50   # the window of a run's final value, as in build_data.py
SETTLE_TOL = 0.05     # a curve has settled once it stays within 5% of its final level


def convergence_macros(conv: pd.DataFrame, curves: pd.DataFrame) -> None:
    """The numbers that the text quotes from the learning curves.

    Equal weights only, as in the figures. Figures 7 and 8 plot per training
    episode the median over the instances of value / common reference
    (convergence.csv). The final level of such a curve is the mean of that
    median over the last FINAL_EPISODES episodes, and HMAGRL has crossed the
    baselines at the first episode after which its smoothed median stays below
    all of theirs on both objectives. The figures of Appendix C plot the same
    runs against environment transitions divided by the family budget
    (budget_curves.csv). There the level of a curve at the budget is its value
    at x = 1, and the crossing is read in the same way. The decision epochs
    per episode of Section 5.2.6 come from convergence.csv as well. The text
    states these orderings, so the script stops if a rerun overturns one of
    them.
    """
    b = conv[conv.weight == "balanced"]
    ms_e, cost_e = "makespan_mean", "cost_mean"

    def episodes(m, metric, col="median"):
        return b[(b.method == m) & (b.metric == metric)].sort_values("episode")[col].to_numpy()

    def final(m, metric):
        return episodes(m, metric)[-FINAL_EPISODES:].mean()

    def curve(fam, m, metric, col="median"):
        d = curves[(curves.family == fam) & (curves.method == m) & (curves.metric == metric)]
        d = d.sort_values("x")
        return d.x.to_numpy(), d[col].to_numpy()

    def at_budget(fam, m, metric):
        x, y = curve(fam, m, metric)
        i = int(np.argmin(np.abs(np.log(x))))
        assert abs(np.log(x[i])) < 1e-9, f"{m} has no value at the budget"
        return y[i]

    # ---- per training episode, Figures 7 and 8
    for metric, tag in ((ms_e, "Ms"), (cost_e, "Cost")):
        start = {m: episodes(m, metric)[0] for m in [OURS] + RL}
        assert start[OURS] > max(start[m] for m in RL), "weakest start"
        put(f"ConvStart{tag}Ours", f"{start[OURS]:.2f}")
        fin = {m: final(m, metric) for m in [OURS] + RL}
        assert fin[OURS] < min(fin[m] for m in RL), metric
        put(f"ConvFinal{tag}Ours", f"{fin[OURS]:.2f}")
        put(f"ConvFinal{tag}BaseMin", f"{min(fin[m] for m in RL):.2f}")
        put(f"ConvFinal{tag}BaseMax", f"{max(fin[m] for m in RL):.2f}")
        # D-DRL and SAC start closest to their final levels
        move = {m: abs(start[m] - fin[m]) for m in RL}
        assert max(move["D-DRL"], move["SAC"]) < min(move["DDQN"], move["EDQN"]), "move least"
        var = [final(m, metric) for m in ABLATION]
        put(f"ConvFinal{tag}AblMin", f"{min(var):.2f}")
        put(f"ConvFinal{tag}AblMax", f"{max(var):.2f}")
    assert final("SAC", cost_e) == max(final(m, cost_e) for m in RL), "SAC ends costliest"
    # against the variants the full model ends with the shortest makespan, and
    # its cost lies strictly inside the range of theirs, also as printed
    ms_var = [final(m, ms_e) for m in ABLATION]
    cost_var = [final(m, cost_e) for m in ABLATION]
    assert f"{final(OURS, ms_e):.2f}" < f"{min(ms_var):.2f}", "shortest final makespan"
    assert f"{min(cost_var):.2f}" < f"{final(OURS, cost_e):.2f}" < f"{max(cost_var):.2f}"

    below = np.ones(len(episodes(OURS, ms_e)), dtype=bool)
    for metric in (ms_e, cost_e):
        rivals = np.min([episodes(m, metric, "median_smooth") for m in RL], axis=0)
        below &= episodes(OURS, metric, "median_smooth") < rivals
    off = np.flatnonzero(~below)
    assert off.size < len(below) and (off.size == 0 or off[-1] < len(below) - FINAL_EPISODES)
    put("ConvCrossEp", str(1 if off.size == 0 else int(off[-1]) + 2))

    # ---- against environment transitions, Appendix C
    ms, cost = "makespan", "cost"
    for metric, tag, metric_e in ((ms, "Ms", ms_e), (cost, "Cost", cost_e)):
        lv = {m: at_budget("baseline", m, metric) for m in [OURS] + RL}
        assert lv[OURS] < min(lv[m] for m in RL), metric
        put(f"ConvBase{tag}Ours", f"{lv[OURS]:.2f}")
        put(f"ConvBase{tag}Min", f"{min(lv[m] for m in RL):.2f}")
        put(f"ConvBase{tag}Max", f"{max(lv[m] for m in RL):.2f}")
        # HMAGRL keeps improving after the baseline budget, in both views
        assert curve("baseline", OURS, metric)[1][-1] < lv[OURS]
        assert final(OURS, metric_e) < lv[OURS]
        av = {m: at_budget("ablation", m, metric) for m in [OURS] + ABLATION}
        for m in [OURS] + ABLATION:
            put(f"ConvAbl{tag}{SLUG[m]}", f"{av[m]:.2f}")
    av_ms = {m: at_budget("ablation", m, ms) for m in [OURS] + ABLATION}
    av_cost = {m: at_budget("ablation", m, cost) for m in [OURS] + ABLATION}
    assert av_ms["w/o Hierarchy"] == max(av_ms.values()), "flat variant has the longest makespan"
    assert av_ms[OURS] == min(av_ms.values()), "HMAGRL has the shortest makespan"
    assert av_cost["w/o Heterogeneity"] == max(av_cost.values()), "homogeneous graph costs most"
    assert abs(av_cost["w/o Hierarchy"] - av_cost[OURS]) < 0.02, "flat variant costs about as much"

    x, _ = curve("baseline", OURS, ms)
    inside = x <= 1.0 + 1e-9
    below = np.ones(inside.sum(), dtype=bool)
    for metric in (ms, cost):
        xo, yo = curve("baseline", OURS, metric, "median_smooth")
        yo = yo[xo <= 1.0 + 1e-9]
        rivals = []
        for m in RL:
            xm, ym = curve("baseline", m, metric, "median_smooth")
            rivals.append(np.interp(np.log(xo[xo <= 1.0 + 1e-9]), np.log(xm), ym))
        below &= yo < np.min(rivals, axis=0)
    off = np.flatnonzero(~below)
    assert off.size < len(below) and below[-1]
    cross = x[inside][0 if off.size == 0 else off[-1] + 1]
    assert cross < 0.5
    put("ConvCrossBudget", f"{100 * cross:.0f}\\%")

    # decision epochs per episode, Section 5.2.6 (per-episode logs)
    b = conv[conv.weight == "balanced"]
    st = b[(b.method == OURS) & (b.metric == "steps_mean")].sort_values("episode")
    raw, smooth = st["median"].to_numpy(), st.median_smooth.to_numpy()
    last = raw[-FINAL_EPISODES:].mean()
    off = np.flatnonzero(np.abs(smooth / last - 1.0) > SETTLE_TOL)
    put("ConvStepsReductionOurs", f"{100 * (1.0 - last / raw[0]):.0f}\\%")
    put("ConvSettleStepsOurs", str(1 if off.size == 0 else int(off[-1]) + 2))
    assert raw[0] - (1 + SETTLE_TOL) * last > 0.5 * (raw[0] - last), "most of the cut early"


def model_check_macros(chk: pd.DataFrame, ident: pd.DataFrame) -> None:
    """The model of Section 3.4 and the proposition of Section 4.2.4 checked on
    the recorded schedules and returns (scripts/verify_model_accounting.py)."""
    main = chk[chk.study == "main"]
    case = chk[chk.study == "case formal"]
    assert len(main) == 135 and main.violations.eq(0).all(), "a main-study schedule violates the model"
    assert case.violations.eq(0).all(), "a schedule of the case violates the model"
    assert (main.over_bound <= 0).all() and (case.over_bound <= 0).all(), \
        "a schedule needs more intervals than the cell can process jobs"
    assert ((main.makespan - main.makespan_recorded).abs() <= 1e-6).all()
    assert ((main.cost - main.cost_recorded).abs() <= 1e-6).all()
    put("ModelCheckSchedules", str(len(main)))
    put("ModelCheckOperations", thousands(int(main.n_operations.sum())))
    put("ModelCheckChanges", thousands(int(main.n_changes.sum())))
    put("ModelCheckEmptyIntervals", str(int((main.n_empty_intervals > 0).sum())))
    put("ModelCheckFirstMountShare", f"{100 * (main.cost_first_mounts / main.cost).median():.0f}\\%")
    ours = ident[ident.method == OURS].iloc[0]
    assert ours.max_residual_mixed < 1e-9 and ident.max_residual_single.max() < 1e-9
    assert ident.max_residual_mixed.max() < 1e-9 and ident.unfinished.eq(0).all()
    put("IdentityTrajectoriesOurs", thousands(int(ours.trajectories)))
    put("IdentityTrajectoriesAll", thousands(int(ident.trajectories.sum())))
    put("IdentityRunsAll", thousands(int(ident.runs.sum())))
    put("IdentityResidualOurs", sci(float(ours.max_residual_mixed)))
    put("IdentityResidualBound",
        f"$10^{{{math.ceil(math.log10(float(ident.max_residual_mixed.max())))}}}$")


# --------------------------------------------------------------------------
def main() -> None:
    TABLES.mkdir(exist_ok=True)
    MACROS.mkdir(exist_ok=True)
    print("tables:")
    inst = pd.read_csv(DATA / "instances.csv")
    cells = pd.read_csv(DATA / "eval_cells.csv")
    pair = pd.read_csv(DATA / "stats_pairwise.csv")
    bud = pd.read_csv(DATA / "budget_aligned.csv")
    curves = pd.read_csv(DATA / "budget_curves.csv")
    ind = pd.read_csv(DATA / "indicators.csv")
    win = pd.read_csv(DATA / "indicator_winrate.csv")
    bm = pd.read_csv(DATA / "benchmark_rmssp.csv")
    rt = pd.read_csv(DATA / "runtime.csv")
    pts = pd.read_csv(DATA / "pareto_points.csv")
    conv = pd.read_csv(DATA / "convergence.csv")
    chk = pd.read_csv(DATA / "model_check.csv")
    ident = pd.read_csv(DATA / "return_identity.csv")

    table_instances(inst)
    table_main(cells, pair)
    tradeoff_macros(cells)
    gap_macros(pair)
    budget_tables(bud)
    table_indicators(ind, win)
    table_benchmark(bm)
    table_runtime(rt)
    pareto_macros(pts)
    convergence_macros(conv, curves)
    model_check_macros(chk, ident)

    lines = []
    for name in sorted(macros):
        assert re.fullmatch(r"[A-Za-z]+", name), name
        lines.append(f"\\newcommand{{\\{name}}}{{{macros[name]}\\xspace}}")
    (MACROS / "results.tex").write_text("\n".join(lines) + "\n")
    print(f"\nmacros: {len(macros)} definitions -> macros/results.tex")


if __name__ == "__main__":
    main()
