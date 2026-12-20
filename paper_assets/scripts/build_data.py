#!/usr/bin/env python3
"""Aggregate the raw experiment tree of the code repository into the small, tidy
CSVs that this LaTeX project ships and that every figure/table script reads.

These aggregates live here, in the code repository, next to the raw results they
come from -- the paper repository carries only what a compile needs, and a
compile never reads a CSV. They are provenance, not build input: this script
documents where every number in the manuscript comes from and regenerates them
byte-for-byte.

Source repository (override with $HCMAGRL_CODE):
    /home/user/code-Junxin-Huang-HCMADRL

Outputs (all under figures/data/):
    convergence.csv           learning curves per training episode: median and
                              quartiles over instances, raw and smoothed, of makespan
                              and cost over the common references of their instance
                              and of decision epochs over the best final value
    convergence_reference.csv the reference of every instance and the method holding it
    eval_cells.csv            per (method, instance, weight) mean/std over 20 seeds
    pareto_points.csv         every evaluation, with the non-dominated ones flagged
    stats_pairwise.csv        mean makespan and cost gaps of HCMAGRL over the 135 settings
    indicators.csv            IGD / Spread / HV per instance (from HCMADRL.xlsx)
    indicator_winrate.csv     per-indicator win rates (from HCMADRL.xlsx)
    benchmark_rmssp.csv       RMSSP makespan vs metaheuristic baselines
    runtime.csv               mean seconds per training episode by method and size
    instances.csv             the 27 generated instances and their dimensions
    budget_aligned.csv        makespan, cost and F of every method, instance and weight
                              at 500 episodes (evaluation and training rollouts), at the
                              budget of its comparison family and at 480 trajectories
    budget_curves.csv         learning curves against environment transitions, divided
                              by the budget of the comparison family
"""
from __future__ import annotations

import ast
import os
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

CODE = Path(os.environ.get("HCMAGRL_CODE", "/home/user/code-Junxin-Huang-HCMADRL"))
OUT = Path(__file__).resolve().parent.parent / "figures" / "data"

# Directory name in result/ -> name used throughout the paper.
METHODS = {
    "HCMADRL": "HCMAGRL",
    "No_Attn": "w/o EdgeAttn",
    "Flat_DRL": "w/o Hierarchy",
    "HomoGNN": "w/o Heterogeneity",
    "MLP_Encoder": "w/o Graph",
    "DDQN": "DDQN",
    "EDQN": "EDQN",
    "SAC": "SAC",
    "TD3": "D-DRL",
}
OURS = "HCMAGRL"
ABLATION = [OURS, "w/o EdgeAttn", "w/o Hierarchy", "w/o Heterogeneity", "w/o Graph"]
RL_BASELINES = [OURS, "DDQN", "EDQN", "SAC", "D-DRL"]

# config.py:26-32 -- fixes the C1..C27 labelling used by HCMADRL.xlsx.
INSTANCE_ORDER = [
    "M4_A3_R4_J2", "M4_A3_R6_J3", "M4_A3_R8_J4", "M4_A4_R4_J2", "M4_A4_R6_J3",
    "M4_A4_R8_J4", "M4_A5_R4_J2", "M4_A5_R6_J3", "M4_A5_R8_J4", "M8_A6_R4_J2",
    "M8_A6_R6_J3", "M8_A6_R8_J4", "M8_A8_R4_J2", "M8_A8_R6_J3", "M8_A8_R8_J4",
    "M8_A10_R4_J2", "M8_A10_R6_J3", "M8_A10_R8_J4", "M12_A9_R4_J2", "M12_A9_R6_J3",
    "M12_A9_R8_J4", "M12_A12_R4_J2", "M12_A12_R6_J3", "M12_A12_R8_J4",
    "M12_A15_R4_J2", "M12_A15_R6_J3", "M12_A15_R8_J4",
]
CID = {name: f"C{i + 1}" for i, name in enumerate(INSTANCE_ORDER)}

def parse_instance(name: str) -> dict:
    m = re.fullmatch(r"M(\d+)_A(\d+)_R(\d+)_J(\d+)", name)
    if not m:
        raise ValueError(f"unparseable instance name: {name}")
    M, A, R, J = (int(x) for x in m.groups())
    return {"instance_id": name, "M": M, "A": A, "R": R, "J": J, "op_types": R * J}


# --------------------------------------------------------------------------
# 1. Convergence curves
# --------------------------------------------------------------------------
FINAL_EPISODES = 50   # a run's final value is the mean of its last 50 episodes
SMOOTH_HALF = 10      # 21-episode centred moving average of the median
BAND_HALF = 2         # 5-episode centred moving average of the quartiles


def centred_ma(x: np.ndarray, half: int) -> np.ndarray:
    """Centred moving average over 2*half+1 points.

    Near the ends the window shrinks symmetrically, so the first and the last
    point are not pulled toward the interior and the curve does not lag.
    """
    c = np.concatenate([[0.0], np.cumsum(x)])
    n = len(x)
    out = np.empty(n)
    for i in range(n):
        h = min(half, i, n - 1 - i)
        out[i] = (c[i + h + 1] - c[i - h]) / (2 * h + 1)
    return out


def common_references(ev: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """The pair of references that every comparison of F uses on an instance:
    the best evaluated mean makespan at alpha_t = 1 and the best evaluated mean
    cost at alpha_t = 0 of any of the nine methods (rows of eval_cells.csv)."""
    ref_ms = ev[ev.alpha_t == 1.0].groupby("instance_id").makespan_mean.min()
    ref_cost = ev[ev.alpha_t == 0.0].groupby("instance_id").cost_mean.min()
    return ref_ms, ref_cost


def build_convergence() -> None:
    """Learning curves per training episode.

    Makespan and cost are divided by the common references of their instance
    (common_references), the pair under which the paper compares F, so the
    curves share one scale with the tables and keep the level each method
    starts from. Decision epochs have no evaluated reference, so they are
    divided by the best final value that any of the nine methods reaches on
    the instance at that weight, the mean of its last FINAL_EPISODES episodes.
    Dividing a run by its own first episode, as an earlier version did, pins
    every curve to 1 at the start and hides that an untrained HCMAGRL starts
    far above the baselines. It needs eval_cells.csv, so build_eval() runs
    first.

    Per episode the CSV holds the median and the quartiles over the instances,
    unsmoothed, together with their centred moving averages. The figures and
    the result macros read these columns, so the smoothing is defined once.
    A per-episode value in a log is itself a mean over the rollout workers of
    the run, read from its config_snapshot.yaml: four or six for HCMAGRL (four
    on the twelve M4 and M8_A6 instances), four for the ablated variants, one
    for the baselines. An episode is therefore not a unit of equal experience,
    which build_budget() addresses.
    """
    ev = pd.read_csv(OUT / "eval_cells.csv")
    common, holders = dict(zip(("makespan_mean", "cost_mean"), common_references(ev))), {}
    for col, alpha in (("makespan_mean", 1.0), ("cost_mean", 0.0)):
        d = ev[ev.alpha_t == alpha]
        holders[col] = d.loc[d.groupby("instance_id")[col].idxmin()].set_index("instance_id").method
    rows, refs = [], []
    for weight, wdir in (("balanced", "wt0.5_wc0.5"), ("makespan", "wt1_wc0")):
        logs = {}
        for src, label in METHODS.items():
            for inst in INSTANCE_ORDER:
                p = CODE / "result" / src / f"{src}_{wdir}_{inst}" / "log.csv"
                if p.exists():
                    logs[label, inst] = pd.read_csv(p)
        insts = [i for i in INSTANCE_ORDER if all((m, i) in logs for m in METHODS.values())]
        if not insts:
            continue
        for col in ("makespan_mean", "cost_mean", "steps_mean"):
            if col in common:
                best, who, basis = common[col], holders[col], "evaluation"
            else:
                final = {(m, i): logs[m, i][col].iloc[-FINAL_EPISODES:].mean()
                         for m in METHODS.values() for i in insts}
                who = {i: min(METHODS.values(), key=lambda m: final[m, i]) for i in insts}
                best, basis = {i: final[who[i], i] for i in insts}, "final training value"
            for i in insts:
                refs.append({"weight": weight, "metric": col, "instance_id": i,
                             "reference": best[i], "method": who[i], "basis": basis})
            for m in METHODS.values():
                arr = np.vstack([logs[m, i][col].to_numpy(dtype=float) / best[i] for i in insts])
                med = np.median(arr, axis=0)
                q25, q75 = np.percentile(arr, 25, axis=0), np.percentile(arr, 75, axis=0)
                smooth = centred_ma(med, SMOOTH_HALF)
                q25s, q75s = centred_ma(q25, BAND_HALF), centred_ma(q75, BAND_HALF)
                for ep in range(arr.shape[1]):
                    rows.append({"method": m, "weight": weight, "metric": col, "episode": ep + 1,
                                 "median": med[ep], "q25": q25[ep], "q75": q75[ep],
                                 "median_smooth": smooth[ep], "q25_smooth": q25s[ep],
                                 "q75_smooth": q75s[ep], "n_instances": len(insts)})
    df = pd.DataFrame(rows)
    # six significant digits keep every quoted ratio exact at half the file size
    df.to_csv(OUT / "convergence.csv", index=False, float_format="%.6g")
    pd.DataFrame(refs).to_csv(OUT / "convergence_reference.csv", index=False, float_format="%.6g")
    print(f"  convergence.csv          {len(df):>6} rows")
    print(f"  convergence_reference.csv {len(refs):>5} rows")


# --------------------------------------------------------------------------
# 2. Evaluation cells and scalarized scores
# --------------------------------------------------------------------------
def build_eval() -> pd.DataFrame:
    d = pd.read_csv(CODE / "result" / "eval" / "eval_detail.csv")
    d["method"] = d["method"].map(METHODS)
    cells = (d.groupby(["method", "instance_id", "alpha_t", "alpha_c"])
               .agg(makespan_mean=("makespan", "mean"), makespan_std=("makespan", "std"),
                    cost_mean=("cost", "mean"), cost_std=("cost", "std"),
                    n_seeds=("seed", "nunique"))
               .reset_index())
    cells["cid"] = cells["instance_id"].map(CID)
    cells.to_csv(OUT / "eval_cells.csv", index=False)
    print(f"  eval_cells.csv           {len(cells):>6} rows")

    return cells


def nondominated(points: np.ndarray) -> np.ndarray:
    """Mask of the non-dominated rows of an (n, 2) array, both objectives minimized.

    A point is dominated when another point is no worse on both objectives and
    strictly better on at least one. n is 100 here, so the quadratic sweep costs
    nothing and stays readable.
    """
    keep = np.ones(len(points), dtype=bool)
    for i, p in enumerate(points):
        if not keep[i]:
            continue
        beaten = np.all(points <= p, axis=1) & np.any(points < p, axis=1)
        if beaten.any():
            keep[i] = False
    return keep


def build_pareto() -> None:
    """Every evaluation behind the weight sweep, with its non-dominated ones flagged.

    The indicator workbook scores the five weight-swept operating points; the
    front figures need the evaluations underneath them, because a front drawn
    from five means collapses to one or two points on most instances. Each
    (method, instance) therefore contributes all 5 x 20 = 100 evaluations and
    the front is the non-dominated subset of those.
    """
    d = pd.read_csv(CODE / "result" / "eval" / "eval_detail.csv")
    d["method"] = d["method"].map(METHODS)
    d["cid"] = d["instance_id"].map(CID)
    d = d[["method", "cid", "instance_id", "alpha_t", "seed", "makespan", "cost"]]

    flags = np.zeros(len(d), dtype=bool)
    for _, idx in d.groupby(["method", "instance_id"], sort=False).indices.items():
        flags[idx] = nondominated(d.iloc[idx][["makespan", "cost"]].to_numpy())
    d["nondominated"] = flags

    d.to_csv(OUT / "pareto_points.csv", index=False)
    sizes = d[d.nondominated].groupby(["method", "instance_id"]).size()
    print(f"  pareto_points.csv        {len(d):>6} rows "
          f"(front size {sizes.min()}-{sizes.max()}, median {sizes.median():.0f})")


# --------------------------------------------------------------------------
# 3. Mean gaps of the raw objectives at 500 episodes
# --------------------------------------------------------------------------
def build_stats(cells: pd.DataFrame) -> None:
    """Mean makespan and cost gaps of HCMAGRL over the 135 settings.

    These are the descriptive gaps of Table main_results. The tests of
    Section 5.2.5 treat the instance as the unit and use the scalarized
    objective, so make_tables.py computes them from budget_aligned.csv.
    """
    key = ["instance_id", "alpha_t"]
    rows = []
    for metric in ("makespan", "cost"):
        table = cells.pivot_table(index=key, columns="method", values=f"{metric}_mean")
        a = table[OURS]
        for other in table.columns:
            if other == OURS:
                continue
            b = table[other]
            rows.append({"metric": metric, "method_a": OURS, "method_b": other,
                         "mean_a": a.mean(), "mean_b": b.mean(),
                         "rel_gap_pct": 100.0 * (a.mean() - b.mean()) / b.mean(),
                         "n_pairs": len(a)})
    pairwise = pd.DataFrame(rows)
    pairwise.to_csv(OUT / "stats_pairwise.csv", index=False)
    print(f"  stats_pairwise.csv       {len(pairwise):>6} rows")


# --------------------------------------------------------------------------
# 4. Multi-objective indicators from HCMADRL.xlsx
# --------------------------------------------------------------------------
def build_indicators() -> None:
    import openpyxl
    wb = openpyxl.load_workbook(CODE / "result" / "HCMADRL.xlsx", data_only=True)
    blocks = {"IGD": 2, "Spread": 8, "HV": 14}  # 1-based first data column
    rows, wins = [], []
    for sheet, group in (("RL", "rl"), ("Ablation", "ablation")):
        ws = wb[sheet]
        for ind, c0 in blocks.items():
            names = [ws.cell(2, c).value for c in range(c0, c0 + 5)]
            for r in range(3, 30):  # C1..C27
                cid = ws.cell(r, 1).value
                for off, nm in enumerate(names):
                    rows.append({
                        "group": group, "indicator": ind, "cid": cid,
                        "method": METHODS.get(nm, nm), "value": ws.cell(r, c0 + off).value,
                    })
        wnames = [ws.cell(33, c).value for c in range(2, 7)]
        for r, ind in ((34, "IGD"), (35, "Spread"), (36, "HV")):
            for off, nm in enumerate(wnames):
                raw = ws.cell(r, 2 + off).value
                wins.append({
                    "group": group, "indicator": ind,
                    "method": METHODS.get(nm, nm),
                    "win_rate": float(str(raw).rstrip("%")),
                })
    pd.DataFrame(rows).to_csv(OUT / "indicators.csv", index=False)
    pd.DataFrame(wins).to_csv(OUT / "indicator_winrate.csv", index=False)
    print(f"  indicators.csv           {len(rows):>6} rows")
    print(f"  indicator_winrate.csv    {len(wins):>6} rows")


# --------------------------------------------------------------------------
# 5. Public RMSSP benchmark vs metaheuristics
# --------------------------------------------------------------------------
def build_benchmark() -> None:
    import openpyxl
    ws = openpyxl.load_workbook(CODE / "result" / "HCMADRL.xlsx", data_only=True)["VS DABC"]
    sizes = [str(ws.cell(2, c).value).replace("×", "x") for c in range(2, 14)]
    rows = []
    for criterion, r0 in (("evaluations", 3), ("runtime", 12)):
        for r in range(r0, r0 + 5):
            algo = str(ws.cell(r, 1).value).split("(")[0].strip()
            algo = OURS if algo == "HGNN" else algo
            for off, size in enumerate(sizes):
                rows.append({
                    "criterion": criterion, "algorithm": algo, "size": size,
                    "makespan": float(ws.cell(r, 2 + off).value),
                })
    # case0..case4: the five independent runs behind our own averaged row.
    for r in range(19, 24):
        case = ws.cell(r, 1).value
        for off, size in enumerate(sizes):
            rows.append({
                "criterion": "cases", "algorithm": f"{OURS}-{case}", "size": size,
                "makespan": float(ws.cell(r, 2 + off).value),
            })
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "benchmark_rmssp.csv", index=False)
    print(f"  benchmark_rmssp.csv      {len(df):>6} rows")


# --------------------------------------------------------------------------
# 6. Training cost per episode
# --------------------------------------------------------------------------
def build_runtime() -> None:
    rows = []
    for src, label in METHODS.items():
        for inst in INSTANCE_ORDER:
            p = CODE / "result" / src / f"{src}_wt0.5_wc0.5_{inst}" / "log.csv"
            if not p.exists():
                continue
            d = pd.read_csv(p)
            meta = parse_instance(inst)
            rows.append({"method": label, **meta,
                         "sec_per_episode": float(d["runtime_sec"].mean()),
                         "steps_mean": float(d["steps_mean"].mean())})
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "runtime.csv", index=False)
    print(f"  runtime.csv              {len(df):>6} rows")


# --------------------------------------------------------------------------
# 7. Instance specifications
# --------------------------------------------------------------------------
def build_instances() -> None:
    rows = []
    for name in INSTANCE_ORDER:
        d = CODE / "data" / name
        meta = parse_instance(name)
        meta["cid"] = CID[name]
        based = pd.read_csv(d / "based_data.csv")
        order = pd.read_csv(d / "order_data.csv")
        proc = pd.read_csv(d / "process_data.csv")
        mod = pd.read_csv(d / "module_data.csv")
        counts = ast.literal_eval(str(order["kind_number"].iloc[0]))
        meta["n_jobs"] = int(np.sum(counts))
        meta["n_operations"] = int(np.sum(counts) * meta["J"])
        meta["n_orders"] = int(based["order_count"].iloc[0])
        # Mean routing flexibility: eligible machines / modules per operation.
        meta["avg_elig_machines"] = float(np.mean(
            [len(ast.literal_eval(str(x))) for x in proc["machine_selectable"]]))
        meta["avg_elig_modules"] = float(np.mean(
            [len(ast.literal_eval(str(x))) for x in proc["module_selectable"]]))
        # Triangular fuzzy reconfiguration times: defuzzified value and spread.
        defuzz, spread = [], []
        for col in ("time_add_fuzzy", "time_rem_fuzzy"):
            for x in mod[col]:
                l, m, u = ast.literal_eval(str(x))
                defuzz.append((l + 4 * m + u) / 6.0)
                spread.append(u - l)
        meta["avg_reconfig_time"] = float(np.mean(defuzz))
        meta["avg_fuzzy_spread"] = float(np.mean(spread))
        meta["avg_reconfig_cost"] = float(np.mean(
            list(mod["cost_add"]) + list(mod["cost_rem"])))
        rows.append(meta)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "instances.csv", index=False)
    print(f"  instances.csv            {len(df):>6} rows")


# --------------------------------------------------------------------------
# 8. Equal-budget re-analysis of the training rollouts
# --------------------------------------------------------------------------
WEIGHTS = (1.0, 0.75, 0.5, 0.25, 0.0)
WINDOWS = (36, 24)        # trailing trajectories, whole episodes for 1, 4 and 6 workers
ALIGN_TRAJECTORIES = 480  # episode 80, 120 and 480 for 6, 4 and 1 workers
FAMILIES = {"ablation": ABLATION, "baseline": RL_BASELINES}
CURVE_GRID = np.logspace(-3, 1, 241)   # transitions divided by the family budget
CURVE_SMOOTH_HALF = 4                  # 9 grid points, about a seventh of a decade


def fw(w: float) -> str:
    """Weight as it appears in run names: 1, 0, 0.25 (run_weight_sweep.py:format_weight)."""
    return str(int(round(w))) if abs(w - round(w)) < 1e-9 else f"{w:.2f}".rstrip("0").rstrip(".")


def rollout_workers(run: Path) -> int:
    m = re.search(r"^\s*num_workers:\s*(\d+)", (run / "config_snapshot.yaml").read_text(), re.M)
    if not m:
        raise ValueError(f"no num_workers in {run}/config_snapshot.yaml")
    return int(m.group(1))


def trajectories(src: str, inst: str, w: float) -> tuple[pd.DataFrame, int]:
    """Every trajectory of one run in the order it was collected.

    worker_details.csv holds one row per (episode, worker) with the makespan,
    the cost and the number of environment transitions of the trajectory.
    """
    run = CODE / "result" / src / f"{src}_wt{fw(w)}_wc{fw(1 - w)}_{inst}"
    d = (pd.read_csv(run / "worker_details.csv")
           .sort_values(["global_episode", "worker_id"], kind="stable").reset_index(drop=True))
    W = rollout_workers(run)
    sizes = d.groupby("global_episode").size()
    assert sizes.eq(W).all() and sizes.index.max() == 500, f"{run}: incomplete log"
    assert d["done"].astype(bool).all(), f"{run}: unfinished trajectory"
    d["transitions"] = d["steps"].cumsum()
    return d, W


def window(d: pd.DataFrame, W: int, last_episode: int, width: int) -> tuple[float, float, int]:
    """Mean makespan and cost of the trailing `width` trajectories that end with
    episode `last_episode`, or of all trajectories so far when fewer exist."""
    sel = d[(d.global_episode > last_episode - width // W) & (d.global_episode <= last_episode)]
    return float(sel.makespan.mean()), float(sel.cost.mean()), len(sel)


def build_budget() -> None:
    """Compare the methods at equal environment interaction.

    The methods ran different numbers of rollout workers per episode, so at
    500 episodes HCMAGRL has collected four or six times the trajectories of a
    baseline. Two alignments re-read the training logs at an equal budget.

    family        the budget, counted in environment transitions, is the
                  largest that every method of the comparison family reaches
                  in the setting (the smallest of their totals), and each
                  method is read at the last episode that ends within it
    trajectories  every method is read after 480 trajectories, the last
                  episode at which all nine methods have collected as many

    The value at an alignment is the mean of the trailing WINDOWS trajectories,
    so every method is averaged over the same number of rollouts. The training
    rollouts are stochastic and an evaluation exists only at 500 episodes, so
    the CSV also holds the training value at episode 500 for calibration.

    F uses one pair of references per instance for every method: the best
    evaluated mean makespan at alpha_t = 1 and the best evaluated mean cost at
    alpha_t = 0 of any method.
    """
    ev = pd.read_csv(OUT / "eval_cells.csv")
    ref_ms, ref_cost = common_references(ev)

    rows = [{"alignment": "evaluation", "family": "all", "window": 0, "method": r.method,
             "instance_id": r.instance_id, "alpha_t": r.alpha_t, "workers": np.nan,
             "episode": 500, "budget": np.nan, "trajectories": np.nan,
             "makespan": r.makespan_mean, "cost": r.cost_mean} for r in ev.itertuples()]
    curves = []
    logs = {(label, inst, w): trajectories(src, inst, w)
            for src, label in METHODS.items() for inst in INSTANCE_ORDER for w in WEIGHTS}
    for inst in INSTANCE_ORDER:
        for w in WEIGHTS:
            ends = {m: d.groupby("global_episode").transitions.max()
                    for (m, i, ww), (d, W) in logs.items() if i == inst and ww == w}
            for width in WINDOWS:
                for m in METHODS.values():
                    d, W = logs[m, inst, w]
                    for alignment, episode in (("training", 500),
                                               ("trajectories", ALIGN_TRAJECTORIES // W)):
                        ms, cost, n = window(d, W, episode, width)
                        rows.append({"alignment": alignment, "family": "all", "window": width,
                                     "method": m, "instance_id": inst, "alpha_t": w,
                                     "workers": W, "episode": episode,
                                     "budget": float(ends[m].loc[episode]),
                                     "trajectories": episode * W, "makespan": ms, "cost": cost})
                for fam, members in FAMILIES.items():
                    budget = min(float(ends[m].iloc[-1]) for m in members)
                    for m in members:
                        d, W = logs[m, inst, w]
                        episode = int(ends[m][ends[m] <= budget].index.max())
                        ms, cost, n = window(d, W, episode, width)
                        rows.append({"alignment": "family", "family": fam, "window": width,
                                     "method": m, "instance_id": inst, "alpha_t": w,
                                     "workers": W, "episode": episode, "budget": budget,
                                     "trajectories": episode * W, "makespan": ms, "cost": cost})
                        if width == WINDOWS[0] and w == 0.5:
                            curves += budget_curve(d, W, budget, width, m, fam, inst,
                                                   ref_ms[inst], ref_cost[inst])
    df = pd.DataFrame(rows)
    df["F"] = (df.alpha_t * df.makespan / df.instance_id.map(ref_ms)
               + (1 - df.alpha_t) * df.cost / df.instance_id.map(ref_cost))
    df.to_csv(OUT / "budget_aligned.csv", index=False, float_format="%.8g")
    print(f"  budget_aligned.csv       {len(df):>6} rows")

    c = pd.DataFrame(curves)
    out = []
    for (fam, m, metric), g in c.groupby(["family", "method", "metric"], sort=False):
        wide = g.pivot(index="x", columns="instance_id", values="value")
        wide = wide[wide.notna().all(axis=1)]          # every instance has a value
        med = wide.median(axis=1).to_numpy()
        q25, q75 = wide.quantile(0.25, axis=1).to_numpy(), wide.quantile(0.75, axis=1).to_numpy()
        out.append(pd.DataFrame({"family": fam, "method": m, "metric": metric, "x": wide.index,
                                 "median": med, "q25": q25, "q75": q75,
                                 "median_smooth": centred_ma(med, CURVE_SMOOTH_HALF),
                                 "q25_smooth": centred_ma(q25, BAND_HALF),
                                 "q75_smooth": centred_ma(q75, BAND_HALF),
                                 "n_instances": wide.shape[1]}))
    curves = pd.concat(out, ignore_index=True)
    curves.to_csv(OUT / "budget_curves.csv", index=False, float_format="%.6g")
    print(f"  budget_curves.csv        {len(curves):>6} rows")


def budget_curve(d, W, budget, width, method, family, inst, ref_ms, ref_cost) -> list[dict]:
    """The trailing-window means of one run at every point of CURVE_GRID.

    The point x of the grid is x times the family budget of the setting. A run
    contributes at x once its first episode has ended within x times the
    budget and until its own total is reached.
    """
    ends = d.groupby("global_episode").transitions.max()
    out = []
    for x in CURVE_GRID:
        done = ends[ends <= x * budget]
        if done.empty or x * budget > ends.iloc[-1] * (1 + 1e-12):
            continue
        ms, cost, _ = window(d, W, int(done.index.max()), width)
        out.append({"family": family, "method": method, "instance_id": inst, "x": x,
                    "metric": "makespan", "value": ms / ref_ms})
        out.append({"family": family, "method": method, "instance_id": inst, "x": x,
                    "metric": "cost", "value": cost / ref_cost})
    return out


def main() -> int:
    if not CODE.exists():
        print(f"error: code repository not found at {CODE}", file=sys.stderr)
        print("set $HCMAGRL_CODE to override", file=sys.stderr)
        return 1
    OUT.mkdir(parents=True, exist_ok=True)
    print(f"source: {CODE}\ntarget: {OUT}\n")
    build_instances()
    cells = build_eval()
    build_convergence()
    build_pareto()
    build_stats(cells)
    build_indicators()
    build_benchmark()
    build_runtime()
    build_budget()
    print("\ndone.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
