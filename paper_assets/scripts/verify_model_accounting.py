#!/usr/bin/env python3
"""Check the corrected model of Section 3.4 against the schedules the simulator recorded.

    cd paper_assets && python3 scripts/verify_model_accounting.py

No policy is run and torch is not needed. Three sources are checked.

1. Main-study schedules. Each of the 135 HCMAGRL checkpoints (9 methods x 135
   runs were removed from the working tree in commit c2c632c and are read from
   its parent with `git show`) stores the schedule of the trajectory that
   train_visdom.py kept: the best worker of the first iteration with the largest
   mean return. The pickle is read with an unpickler that stubs tensor storages
   and refuses every other global, so the policy weights are never built. Each
   schedule is mapped onto the variables of the model (configuration intervals
   with their modules, start and end times, the operations each interval hosts)
   and every constraint is checked. The makespan and the cost recomputed from
   the model must equal what the simulator recorded for that trajectory.
2. The return identity of the proposition in Section 4.2.4, on every recorded
   trajectory of worker_details.csv. HCMAGRL took its reference values by the
   rule of run_weight_sweep.py:extract_best_metric, so its check needs no fit.
   The other methods took theirs elsewhere (the ablations from a separate
   pre-training, the baselines by an unrecorded rule), so their two references
   are fitted per run and the largest residual is reported.
3. The motor-assembly case: the seven smoke runs, which record every event with
   its cost, and the two formal-run schedules of the audited Gantt chart, whose
   two-stage objectives must match Table 8. The paper prints neither the chart
   nor this check.

Outputs (figures/data/):
    model_check.csv      one row per checked schedule
    return_identity.csv  one row per method

The script stops with a non-zero exit on any violation or mismatch.
"""
from __future__ import annotations

import collections
import io
import json
import math
import os
import pickle
import re
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DATA = ROOT / "figures" / "data"
CODE = Path(os.environ.get("HCMAGRL_CODE", ROOT.parent)).resolve()
PAPER = Path(os.environ.get("HCMAGRL_PAPER", CODE.parent / "Junxin_Huang_HCMAGRL_RMS_FRT")).resolve()
sys.path.insert(0, str(CODE))
sys.path.insert(0, str(HERE))

from MO_DFRMS_instance_read import Data  # noqa: E402  the reader the simulator uses
from build_data import INSTANCE_ORDER, METHODS  # noqa: E402

CHECKPOINTS = "c2c632c^"  # the commit before the checkpoints left the working tree
WEIGHTS = (1.0, 0.75, 0.5, 0.25, 0.0)
TOL = 1e-6                # times and costs, in the units of the instance
IDENTITY_TOL = 1e-9       # |return + F| on a single trajectory


def fw(w: float) -> str:
    """Weight as it appears in file names: 1, 0, 0.25 (run_weight_sweep.py:format_weight)."""
    return str(int(round(w))) if abs(w - round(w)) < 1e-9 else f"{w:.2f}".rstrip("0").rstrip(".")


def gm(t) -> float:
    """Graded mean integration representation (l + 4m + u) / 6."""
    lo, mid, hi = t
    return (lo + 4 * mid + hi) / 6.0


# --------------------------------------------------------------------------
# Reading a checkpoint without torch
# --------------------------------------------------------------------------
def _tensor_stub(*args, **kwargs):
    return None


class TraceUnpickler(pickle.Unpickler):
    """Builds the plain Python parts of a torch checkpoint and nothing else."""

    def persistent_load(self, pid):
        return None

    def find_class(self, module, name):
        if (module, name) == ("collections", "OrderedDict"):
            return collections.OrderedDict
        if module == "torch" or module.startswith("torch."):
            return _tensor_stub
        raise pickle.UnpicklingError(f"refused global {module}.{name}")


def load_checkpoint(rel_path: str) -> dict:
    blob = subprocess.run(["git", "-C", str(CODE), "show", f"{CHECKPOINTS}:{rel_path}"],
                          check=True, capture_output=True).stdout
    with zipfile.ZipFile(io.BytesIO(blob)) as z:
        name = next(n for n in z.namelist() if n.endswith("/data.pkl"))
        return TraceUnpickler(io.BytesIO(z.read(name))).load()


def kept_trajectory(ck: dict) -> tuple[int, int, dict]:
    """The trajectory whose schedule train_visdom.py:606-618 stored.

    The first iteration whose mean return over the workers is strictly the
    largest so far wins, and within it the worker ranked by (done, return).
    """
    best, best_ep = -math.inf, None
    for ep, v in enumerate(ck["all_upper_lower_reward_sum"]):
        if v > best:
            best, best_ep = v, ep
    workers = ck["all_worker_metrics"][best_ep]
    wi = max(range(len(workers)), key=lambda i: (bool(workers[i].get("done", False)),
                                                  float(workers[i].get("upper_lower_reward_sum", -math.inf))))
    return best_ep, wi, workers[wi]


# --------------------------------------------------------------------------
# The corrected model, checked on one schedule
# --------------------------------------------------------------------------
def check_schedule(inst: Data, changes: dict, ops: dict, scale: float = 1.0,
                   job_ids: bool = True, atomic: bool = True, tol: float = TOL) -> dict:
    """Map a recorded schedule onto the model and check every constraint.

    changes[m]  list of (new module, start, end, old module or None)
    ops[m]      list of (r, j, n, start, end, module); n may be None if job_ids is False
    scale       instance time units per schedule time unit (the case stores times x 1000)

    atomic      the simulator books a switch as one span of exactly tau; the case
                books the removal and the installation as two spans that may
                be separated by idle time, so there the model's B >= E + tau
                is checked as an inequality and the spans by the caller

    Interval 0 of every cell carries the empty module and has zero length. A
    change opens interval k >= 1 at its end time B and the next change closes it
    at its start time E (the last interval closes at its last completion).

    The model indexes the intervals of cell m by 0..K_m. K_m equal to the
    number of jobs the cell can process keeps an optimal schedule, and
    over_bound reports by how much the schedule exceeds that value on its
    worst cell (zero or less means it fits). The horizon of the model is the
    sum of the longest processing time of every job and of K_m longest switches
    of every cell, with K_m raised to the schedule's own count where needed,
    and the makespan must not exceed it.
    """
    TOL = tol  # noqa: N806  the tolerance of this call
    bad = []
    t_add = {a: tuple(v / scale for v in inst.time_add_dict[a]) for a in inst.module_tuple}
    t_rem = {a: tuple(v / scale for v in inst.time_rem_dict[a]) for a in inst.module_tuple}
    p = {a: {o: v / scale for o, v in inst.time_arj_dict[a].items()} for a in inst.module_tuple}
    serves = {a: set(inst.kind_task_a_dict[a]) for a in inst.module_tuple}

    def tau(old, new):
        return gm(t_add[new]) + (0.0 if old is None else gm(t_rem[old]))

    def zeta(old, new):
        return inst.cost_add_dict[new] + (0.0 if old is None else inst.cost_rem_dict[old])

    jobs_on = {m: sum(inst.sum_kind_task_count[r]
                      for (r, j) in set().union(*(serves[a] for a in inst.machine_module_dict[m])))
               for m in inst.machine_tuple}
    longest_switch = {m: max(tau(old, new) for new in inst.machine_module_dict[m]
                             for old in (None, *inst.machine_module_dict[m]) if old != new)
                      for m in inst.machine_tuple}
    longest_p = sum(inst.sum_kind_task_count[r] * max(p[a][(r, j)] for a in inst.module_tuple
                                                      if (r, j) in serves[a])
                    for r in inst.kind_tuple for j in inst.task_r_dict[r])
    over_bound = max(len(changes.get(m, [])) - jobs_on[m] for m in inst.machine_tuple)
    horizon = longest_p + sum(max(jobs_on[m], len(changes.get(m, []))) * longest_switch[m]
                              for m in inst.machine_tuple)

    cost = first_mounts = 0.0
    n_changes = n_first = n_empty = 0
    completion = {}
    for m in inst.machine_tuple:
        ch = sorted(changes.get(m, []), key=lambda c: c[1])
        jobs = sorted(ops.get(m, []), key=lambda o: o[3])
        if not ch:
            if jobs:
                bad.append(f"cell {m}: operations on an empty cell")
            continue
        if ch[0][3] is not None:
            bad.append(f"cell {m}: first change starts from module {ch[0][3]}, not from the empty cell")
        for k, (new, s, e, old) in enumerate(ch):
            n_changes += 1
            if new not in inst.machine_module_dict[m]:
                bad.append(f"cell {m}: module {new} cannot be hosted")
            if new == old:
                bad.append(f"cell {m}: a change that keeps module {new}")
            if k and old != ch[k - 1][0]:
                bad.append(f"cell {m}: change {k} starts from {old}, the cell carries {ch[k - 1][0]}")
            short = (e - s) - tau(old, new)
            if short < -TOL or (atomic and short > TOL):
                bad.append(f"cell {m}: change {k} lasts {e - s}, the model gives {tau(old, new)}")
            if k and s < ch[k - 1][2] - TOL:
                bad.append(f"cell {m}: change {k} starts before change {k - 1} ends")
            cost += zeta(old, new)
            if old is None:
                n_first += 1
                first_mounts += zeta(old, new)
        # intervals k = 1..K: [B_k, E_k] with B_k the end of change k
        starts = [c[1] for c in ch[1:]] + [math.inf]
        hosted = [[] for _ in ch]
        for (r, j, n, s, e, a) in jobs:
            k = max((i for i, c in enumerate(ch) if c[2] <= s + TOL), default=None)
            if k is None:
                bad.append(f"cell {m}: operation {(r, j, n)} starts before the first mount ends")
                continue
            if e > starts[k] + TOL:
                bad.append(f"cell {m}: operation {(r, j, n)} runs into the next change")
            if a != ch[k][0]:
                bad.append(f"cell {m}: operation {(r, j, n)} recorded under {a}, interval carries {ch[k][0]}")
            if (r, j) not in serves[ch[k][0]]:
                bad.append(f"cell {m}: module {ch[k][0]} cannot perform {(r, j)}")
            elif abs((e - s) - p[ch[k][0]][(r, j)]) > TOL:
                bad.append(f"cell {m}: operation {(r, j, n)} lasts {e - s}, p = {p[ch[k][0]][(r, j)]}")
            hosted[k].append((s, e))
            completion.setdefault((r, j), []).append((n, s, e))
        for k, h in enumerate(hosted):
            n_empty += not h
            h.sort()
            for (s0, e0), (s1, e1) in zip(h, h[1:]):
                if s1 < e0 - TOL:
                    bad.append(f"cell {m}: two operations overlap in interval {k + 1}")

    # assignment: every job of every operation type exactly once
    need = {}
    for r in inst.kind_tuple:
        n_r = inst.sum_kind_task_count[r]
        for j in inst.task_r_dict[r]:
            need[(r, j)] = n_r
    for o, n_r in need.items():
        got = completion.get(o, [])
        if len(got) != n_r:
            bad.append(f"operation type {o}: {len(got)} of {n_r} jobs processed")
        if job_ids and sorted(x[0] for x in got) != list(range(n_r)):
            bad.append(f"operation type {o}: job indices are not 0..{n_r - 1}")
    # precedence along each routing
    for r in inst.kind_tuple:
        tasks = sorted(inst.task_r_dict[r])
        for j0, j1 in zip(tasks, tasks[1:]):
            a, b = completion.get((r, j0), []), completion.get((r, j1), [])
            if job_ids:
                done = {n: e for n, _, e in a}
                for n, s, _ in b:
                    if s < done.get(n, math.inf) - TOL:
                        bad.append(f"job {(r, n)}: stage {j1} starts before stage {j0} completes")
            else:
                # interchangeable jobs: a precedence-feasible matching exists iff
                # the k-th completion at stage j0 precedes the k-th start at j1
                for e, s in zip(sorted(x[2] for x in a), sorted(x[1] for x in b)):
                    if s < e - TOL:
                        bad.append(f"type {r}: stage {j1} starts before enough jobs finish {j0}")
                        break
    makespan = max((e for v in completion.values() for _, _, e in v), default=0.0)
    if makespan > horizon + TOL:
        bad.append(f"makespan {makespan} exceeds the horizon {horizon}")
    return {"makespan": makespan, "cost": cost, "cost_first_mounts": first_mounts,
            "n_operations": sum(len(v) for v in completion.values()), "n_changes": n_changes,
            "n_first_mounts": n_first, "n_empty_intervals": n_empty,
            "over_bound": over_bound, "horizon": horizon, "violations": bad}


# --------------------------------------------------------------------------
# 1. The 135 main-study schedules
# --------------------------------------------------------------------------
def main_study() -> list[dict]:
    rows, mirror = [], 0.0
    for inst_name in INSTANCE_ORDER:
        inst = Data(path=str(CODE / "data"), file_name=inst_name)
        for w in WEIGHTS:
            stem = f"{fw(w)}makespan_{fw(1 - w)}cost_{inst_name}"
            ck = load_checkpoint(f"results/HCMADRL/{stem}.pt")
            ep, wi, rec = kept_trajectory(ck)
            changes = {int(m): [(int(a), float(s), float(e), None if o is None else int(o))
                                for a, s, e, o in v] for m, v in ck["module_change_dict"].items()}
            ops = {int(m): [(int(r), int(j), int(n), float(s), float(e), int(a))
                            for r, j, n, s, e, a in v] for m, v in ck["schedule_dict"].items()}
            res = check_schedule(inst, changes, ops)
            for key in ("makespan", "cost"):
                if abs(res[key] - float(rec[key])) > TOL:
                    res["violations"].append(f"{key}: model {res[key]}, recorded {rec[key]}")
            # worker_details.csv is the export of these metrics; confirm it
            wd = pd.read_csv(CODE / "result" / "HCMADRL" /
                             f"HCMADRL_wt{fw(w)}_wc{fw(1 - w)}_{inst_name}" / "worker_details.csv")
            flat = [x for e in ck["all_worker_metrics"] for x in e]
            mirror = max(mirror, float(np.max(np.abs(
                wd[["makespan", "cost", "upper_reward_sum"]].to_numpy()
                - np.array([[x["makespan"], x["cost"], x["upper_reward_sum"]] for x in flat])))))
            rows.append({"study": "main", "method": "HCMAGRL", "instance_id": inst_name,
                         "alpha_t": w, "episode": ep + 1, "worker": wi,
                         "makespan_recorded": float(rec["makespan"]), "cost_recorded": float(rec["cost"]),
                         **{k: v for k, v in res.items() if k != "violations"},
                         "violations": len(res["violations"]),
                         "first_violation": res["violations"][0] if res["violations"] else ""})
        print(f"  {inst_name:<16} {sum(r['violations'] for r in rows[-5:])} violations")
    if mirror > TOL:
        raise SystemExit(f"[FAIL] worker_details.csv differs from the checkpoints by {mirror}")
    print(f"  worker_details.csv matches the checkpoint metrics (max deviation {mirror:.1e})")
    return rows


# --------------------------------------------------------------------------
# 2. The return identity on every recorded trajectory
# --------------------------------------------------------------------------
def return_identity() -> list[dict]:
    out = []
    for src, label in METHODS.items():
        runs = {}
        for inst_name in INSTANCE_ORDER:
            for w in WEIGHTS:
                runs[inst_name, w] = pd.read_csv(CODE / "result" / src /
                                                 f"{src}_wt{fw(w)}_wc{fw(1 - w)}_{inst_name}" / "worker_details.csv")
        n_traj = sum(len(d) for d in runs.values())
        unfinished = int(sum((~d["done"].astype(bool)).sum() for d in runs.values()))
        single = 0.0
        for (inst_name, w), d in runs.items():
            if w in (1.0, 0.0):
                obj = d["makespan"] if w == 1.0 else d["cost"]
                single = max(single, float(np.max(np.abs(d["upper_reward_sum"] + obj))))
        mixed, rule = 0.0, "fitted per run"
        for (inst_name, w), d in runs.items():
            if w in (1.0, 0.0):
                continue
            d = d[d["done"].astype(bool)]
            X = np.c_[w * d["makespan"], (1 - w) * d["cost"]]
            y = -d["upper_reward_sum"].to_numpy()
            if label == "HCMAGRL":
                rule = "run_weight_sweep.py:extract_best_metric"
                a, c = runs[inst_name, 1.0], runs[inst_name, 0.0]
                inv = np.array([1.0 / a[a["done"].astype(bool)]["makespan"].min(),
                                1.0 / c[c["done"].astype(bool)]["cost"].min()])
            else:
                inv = np.linalg.lstsq(X, y, rcond=None)[0]
            mixed = max(mixed, float(np.max(np.abs(X @ inv - y))))
        out.append({"method": label, "references": rule, "runs": len(runs), "trajectories": n_traj,
                    "unfinished": unfinished, "max_residual_single": single, "max_residual_mixed": mixed})
        print(f"  {label:<18} {n_traj:>8} trajectories  single {single:.1e}  mixed {mixed:.1e}  ({rule})")
    return out


# --------------------------------------------------------------------------
# 3. The motor-assembly case
# --------------------------------------------------------------------------
CASE = CODE / "data" / "industrial_motor"


def span_check(inst: Data, ev: dict, scale: float, tol: float = TOL) -> list[str]:
    """An installation lasts gm(t+) and costs c+, a removal gm(t-) and c-."""
    a, kind = ev.get("module"), ev["kind"]
    if kind not in ("install", "remove") or a is None:
        return []
    t = (inst.time_add_dict if kind == "install" else inst.time_rem_dict)[a]
    c = (inst.cost_add_dict if kind == "install" else inst.cost_rem_dict)[a]
    out = []
    if abs((ev["end"] - ev["start"]) - gm(t) / scale) > tol:
        out.append(f"{kind} of module {a} lasts {ev['end'] - ev['start']}, gm gives {gm(t) / scale}")
    if "cost" in ev and abs(ev["cost"] - c) > TOL:
        out.append(f"{kind} of module {a} costs {ev['cost']}, the data give {c}")
    return out


def case_smoke() -> list[dict]:
    """The smoke runs record every event with its module, job and cost."""
    inst = Data(path=str(CASE / "instances"), file_name="MOTOR_SMOKE")
    scale = float(json.loads((CASE / "derived.json").read_text())["time_scale"])
    rows = []
    for f in sorted((CODE / "result" / "industrial_motor" / "smoke" / "evaluations").glob("*.json")):
        rec = json.loads(f.read_text())
        changes, ops, carried, booked = {}, {}, {}, 0.0
        pending, span_errors = {}, []
        for ev in sorted(rec["events"], key=lambda e: (e["start"], e["index"])):
            m = ev["machine"]
            booked += ev["cost"]
            span_errors += span_check(inst, ev, scale)
            if ev["kind"] == "remove":
                pending[m] = (ev["module"], ev["start"])
            elif ev["kind"] == "install":
                old, s = pending.pop(m, (None, ev["start"]))
                if old is not None and old != carried.get(m):
                    raise SystemExit(f"[FAIL] {f.name}: removal of {old} from a cell carrying {carried.get(m)}")
                changes.setdefault(m, []).append((ev["module"], s, ev["end"], old))
                carried[m] = ev["module"]
            elif ev["kind"] == "process":
                ops.setdefault(m, []).append((ev["product"], ev["stage"], ev["job"], ev["start"],
                                              ev["end"], ev["module"]))
        res = check_schedule(inst, changes, ops, scale=scale, atomic=False)
        res["violations"] += span_errors
        for key in ("makespan", "cost"):
            if abs(res[key] - float(rec[key])) > TOL:
                res["violations"].append(f"{key}: model {res[key]}, recorded {rec[key]}")
        if abs(booked - float(rec["cost"])) > TOL:
            res["violations"].append(f"event costs sum to {booked}, recorded {rec['cost']}")
        rows.append({"study": "case smoke", "method": rec["method"], "instance_id": "MOTOR_SMOKE",
                     "alpha_t": rec["weight"], "episode": np.nan, "worker": np.nan,
                     "makespan_recorded": float(rec["makespan"]), "cost_recorded": float(rec["cost"]),
                     **{k: v for k, v in res.items() if k != "violations"},
                     "violations": len(res["violations"]),
                     "first_violation": res["violations"][0] if res["violations"] else ""})
    return rows


def case_plotted() -> list[dict]:
    """The two formal-run schedules of the audited Gantt chart (HCMAGRL seed 42 and
    the two-stage construction), recovered from the chart's vector paths.

    The spans carry no module and no job, so the module of an installation is
    the one that serves the next product on its station, that of a removal the
    one that served the previous product, and precedence is checked by the
    matching criterion for interchangeable jobs. The recovered times are exact
    to the drawing precision, hence the looser tolerance. The two-stage
    objectives must equal its row of Table 8.
    """
    inst = Data(path=str(CASE / "instances"), file_name="MOTOR_FULL")
    scale = float(json.loads((CASE / "derived.json").read_text())["time_scale"])
    module_of = {}
    for m in inst.machine_tuple:
        for a in inst.machine_module_dict[m]:
            for (r, j) in inst.kind_task_a_dict[a]:
                module_of[m, r] = (a, j)
    plotted = json.loads((DATA / "industrial" / "plotted.json").read_text())
    table = (PAPER / "tables" / "industrial_results.tex").read_text()
    two_stage = re.search(r"^Two-stage & [^&]+& ([\d.]+) & ([\d.]+) &", table, re.M)
    if not two_stage:
        raise SystemExit("[FAIL] no Two-stage row in tables/industrial_results.tex")
    recorded = {"TwoStage": (float(two_stage.group(1)), float(two_stage.group(2)))}
    tol = 1e-3
    rows = []
    for method, events in plotted["schedules"].items():
        by_cell = {}
        for ev in events:
            by_cell.setdefault(ev["machine"], []).append(ev)
        changes, ops, errors = {}, {}, []
        for m, evs in by_cell.items():
            evs.sort(key=lambda e: e["start"])
            carried, pending = None, None
            for i, ev in enumerate(evs):
                if ev["kind"] == "process":
                    a, j = module_of[m, ev["product"]]
                    ops.setdefault(m, []).append((ev["product"], j, None, ev["start"], ev["end"], a))
                    continue
                if ev["kind"] == "remove":
                    pending = (carried, ev["start"])
                    errors += span_check(inst, {**ev, "module": carried}, scale, tol)
                    continue
                nxt = next(e for e in evs[i + 1:] if e["kind"] == "process")
                new = module_of[m, nxt["product"]][0]
                errors += span_check(inst, {**ev, "module": new}, scale, tol)
                old, s = pending if pending else (None, ev["start"])
                changes.setdefault(m, []).append((new, s, ev["end"], old))
                carried, pending = new, None
        res = check_schedule(inst, changes, ops, scale=scale, job_ids=False, atomic=False, tol=tol)
        res["violations"] += errors
        rec = recorded.get(method, (np.nan, np.nan))
        for key, val in zip(("makespan", "cost"), rec):
            if not np.isnan(val) and abs(res[key] - val) > tol:
                res["violations"].append(f"{key}: model {res[key]}, Table 8 {val}")
        rows.append({"study": "case formal", "method": method, "instance_id": "MOTOR_FULL",
                     "alpha_t": 0.5, "episode": np.nan, "worker": np.nan,
                     "makespan_recorded": rec[0], "cost_recorded": rec[1],
                     **{k: v for k, v in res.items() if k != "violations"},
                     "violations": len(res["violations"]),
                     "first_violation": res["violations"][0] if res["violations"] else ""})
    return rows


def main() -> int:
    print("1. main-study schedules (HCMAGRL checkpoints in git history)")
    rows = main_study()
    print("2. return identity on worker_details.csv")
    ident = return_identity()
    print("3. motor-assembly case")
    rows += case_smoke() + case_plotted()
    df = pd.DataFrame(rows)
    df.to_csv(DATA / "model_check.csv", index=False, float_format="%.10g")
    pd.DataFrame(ident).to_csv(DATA / "return_identity.csv", index=False, float_format="%.3g")
    print(f"  model_check.csv          {len(df):>6} rows")
    print(f"  return_identity.csv      {len(ident):>6} rows")
    failed = df[df.violations > 0]
    for _, r in failed.iterrows():
        print(f"  [FAIL] {r.study} {r.method} {r.instance_id} {r.alpha_t}: {r.first_violation}")
    worst = max(r["max_residual_mixed"] for r in ident if r["method"] == "HCMAGRL")
    if worst > IDENTITY_TOL:
        print(f"  [FAIL] HCMAGRL return identity off by {worst}")
    single = max(r["max_residual_single"] for r in ident)
    if single > IDENTITY_TOL:
        print(f"  [FAIL] single-objective returns off by {single}")
    if len(failed) or worst > IDENTITY_TOL or single > IDENTITY_TOL:
        return 1
    print("\nevery schedule satisfies the corrected model and reproduces its recorded objectives")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
