"""
lower_bound_gap.py -- Optimality-gap evidence against a computable lower bound.

For Q||Cmax (uniformly related machines) a valid lower bound is

    LB = max_{1<=k<=M}  (sum of the k largest task sizes) / (sum of the k largest VM speeds)

Proof sketch: in any schedule the k largest tasks occupy at most k machines whose
aggregate speed is at most the sum of the k largest speeds; the machine with the
largest load therefore satisfies C_max >= P_k / S_k.

This script evaluates LB on the exact instances used in the experiments (the
stored task files and the VM profiles actually used) and reports the relative
gap of each algorithm's makespan to LB. No new algorithm runs are performed.
"""
import csv
from pathlib import Path

import numpy as np

ROOT = Path(".")
CASES = {
    "fixed": (ROOT / "fixed_results" / "stats", ROOT / "fixed_results" / "datasets_used", "M50"),
    "variable": (ROOT / "variable_results" / "stats", ROOT / "variable_results" / "datasets_used", "vm"),
}
ALGOS = ["BRKGA", "EMPA", "GBO", "PSO_PGA", "GA_GWO", "LH_PSO"]
SIZES = list(range(100, 1001, 100))


def lower_bound(tasks, speeds):
    p = np.sort(np.asarray(tasks, dtype=float))[::-1]
    s = np.sort(np.asarray(speeds, dtype=float))[::-1]
    m = len(s)
    best = 0.0
    for k in range(1, m + 1):
        best = max(best, p[:k].sum() / s[:k].sum())
    return best


def load_case(scen):
    stats_dir, ds_dir, tag = CASES[scen]
    out = {}
    for n in SIZES:
        tasks = np.loadtxt(ROOT / "GoCJ" / f"GoCJ_Dataset_{n}.txt").ravel()
        if scen == "fixed":
            vm_file = ds_dir / f"vm_powers_N{n}_M50.txt"
        else:
            vm_file = ds_dir / f"vm_powers_N{n}_M{int(0.1*n)}.txt"
        if not vm_file.exists():
            cand = sorted(ds_dir.glob(f"vm_powers_N{n}*"))
            vm_file = cand[0]
        speeds = np.loadtxt(vm_file).ravel()
        with open(stats_dir / f"runs_score_F24_N{n}.csv") as f:
            rows = list(csv.DictReader(f))
        runs = {k: np.array([float(r[k]) for r in rows]) for k in rows[0]}
        out[n] = dict(tasks=tasks, speeds=speeds, runs=runs,
                      lb=lower_bound(tasks, speeds))
    return out


def fmt(x):
    return f"{x:.1f}"


lines = []
print(f"{'scen':9s} {'N':>5s} {'LB':>8s} " + " ".join(f"{a[:7]:>8s}" for a in ALGOS))
for scen in CASES:
    data = load_case(scen)
    for n, d in data.items():
        lb = d["lb"]
        gaps = {}
        for a in ALGOS:
            mean_c = d["runs"][a].mean()
            gaps[a] = 100.0 * (mean_c - lb) / lb
        print(f"{scen:9s} {n:5d} {lb:8.1f} " +
              " ".join(f"{gaps[a]:8.1f}" for a in ALGOS))
        row = f"{scen} & {n} & {fmt(lb)} & " + " & ".join(
            f"{gaps[a]:.1f}" for a in ALGOS) + r" \\"
        lines.append(row)

Path("table_lbgap_rows.tex").write_text("\n".join(lines) + "\n")

# Also report the best-of-20 gap for BRKGA (the solution actually returned).
print("\nBRKGA best-of-20 gap to LB:")
for scen in CASES:
    data = load_case(scen)
    for n, d in data.items():
        lb = d["lb"]
        print(f"  {scen:9s} N={n:5d}  LB={lb:8.1f}  best={d['runs']['BRKGA'].min():8.1f}"
              f"  gap={100*(d['runs']['BRKGA'].min()-lb)/lb:5.1f}%")
