"""
paired_stats.py -- Effect sizes, confidence intervals for paired differences,
and multiple-comparison corrections for the BRKGA vs. baseline comparisons.

Inputs : per-run makespan CSVs already produced by the main experiments
         (fixed_results/stats/runs_score_F24_N*.csv and the variable-VM twin).
Outputs: paired_tests_all.csv      -- every (scenario, N, baseline) cell
         table_paired_N1000.tex    -- manuscript table at N=1000
         table_effectsize_range.tex-- manuscript table of effect-size ranges

All statistics are computed from the stored 20-run raw results; no new runs.
"""
import csv
import math
from pathlib import Path

import numpy as np
from scipy import stats

BASE = Path(".")
SCEN = {
    "fixed": BASE / "fixed_results" / "stats",
    "variable": BASE / "variable_results" / "stats",
}
ALGOS = ["EMPA", "GBO", "PSO_PGA", "GA_GWO", "LH_PSO"]
NICE = {"PSO_PGA": "PSO-PGA", "GA_GWO": "GA-GWO", "LH_PSO": "LH-PSO"}
SIZES = list(range(100, 1001, 100))


def load(d, n):
    with open(d / f"runs_score_F24_N{n}.csv") as f:
        rows = list(csv.DictReader(f))
    return {k: np.array([float(r[k]) for r in rows]) for k in rows[0]}


def holm(pvals):
    """Holm step-down, returns adjusted p-values in the original order."""
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m)
    running = 0.0
    for rank, idx in enumerate(order):
        val = (m - rank) * pvals[idx]
        running = max(running, val)
        adj[idx] = min(1.0, running)
    return adj


def rank_biserial(diff):
    """Matched-pairs rank-biserial correlation (positive => BRKGA smaller)."""
    diff = np.asarray(diff, dtype=float)
    diff = diff[diff != 0]
    if diff.size == 0:
        return 0.0
    r = stats.rankdata(np.abs(diff))
    pos = r[diff > 0].sum()
    neg = r[diff < 0].sum()
    return float((pos - neg) / r.sum())


records = []
for scen, d in SCEN.items():
    for n in SIZES:
        data = load(d, n)
        base = data["BRKGA"]
        p_raw = []
        cells = []
        for a in ALGOS:
            other = data[a]
            diff = other - base          # positive => BRKGA achieves smaller makespan
            nz = diff[diff != 0]
            if nz.size:
                w = stats.wilcoxon(other, base, alternative="greater",
                                   zero_method="wilcox", correction=True)
                p = float(w.pvalue)
                z = float(stats.norm.isf(p)) if p > 0 else 8.0
            else:
                p, z = 1.0, 0.0
            r_eff = min(1.0, z / math.sqrt(len(diff)))
            rb = rank_biserial(diff)
            mean_d = float(diff.mean())
            se = float(diff.std(ddof=1) / math.sqrt(len(diff)))
            tcrit = float(stats.t.ppf(0.975, len(diff) - 1))
            lo, hi = mean_d - tcrit * se, mean_d + tcrit * se
            pir = 100.0 * (other.mean() - base.mean()) / other.mean()
            cells.append(dict(algo=a, p=p, z=z, r=r_eff, rb=rb, mean_d=mean_d,
                              lo=lo, hi=hi, pir=pir))
            p_raw.append(p)
        adj = holm(np.array(p_raw))
        for c, pa in zip(cells, adj):
            c.update(scenario=scen, n=n, p_holm=float(pa))
            records.append(c)

with open("paired_tests_all.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["scenario", "n", "algo", "mean_d", "lo",
                                      "hi", "pir", "p", "p_holm", "z", "r", "rb"])
    w.writeheader()
    for rec in records:
        w.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v)
                    for k, v in rec.items()})

# ---------------------------------------------------------------- Table: N=1000
def fmt_p(p):
    if p < 1e-4:
        return "$<$0.0001"
    return f"{p:.4f}"


lines = []
for scen in ("fixed", "variable"):
    for rec in [x for x in records if x["scenario"] == scen and x["n"] == 1000]:
        name = NICE.get(rec["algo"], rec["algo"])
        lines.append(
            f"{scen} & {name} & {rec['pir']:.2f} & "
            f"{rec['mean_d']:.1f} [{rec['lo']:.1f}, {rec['hi']:.1f}] & "
            f"{fmt_p(rec['p'])} & {fmt_p(rec['p_holm'])} & "
            f"{rec['r']:.2f} & {rec['rb']:.2f} \\\\"
        )
Path("table_paired_N1000_rows.tex").write_text("\n".join(lines) + "\n")

# ------------------------------------------------- Table: effect-size ranges
lines = []
for scen in ("fixed", "variable"):
    for a in ALGOS:
        rs = [x for x in records if x["scenario"] == scen and x["algo"] == a]
        rmin = min(x["r"] for x in rs)
        rmax = max(x["r"] for x in rs)
        sig = sum(1 for x in rs if x["p_holm"] < 0.05)
        name = NICE.get(a, a)
        lines.append(f"{scen} & {name} & {rmin:.2f}--{rmax:.2f} & {sig}/10 \\\\")
Path("table_effectsize_range_rows.tex").write_text("\n".join(lines) + "\n")

# --------------------------------------------------------------- console view
print(f"{'scen':9s} {'N':>5s} {'algo':8s} {'PIR%':>7s} {'diff':>9s} "
      f"{'95% CI':>20s} {'p':>9s} {'p_holm':>9s} {'r':>5s} {'rb':>6s}")
for rec in records:
    print(f"{rec['scenario']:9s} {rec['n']:5d} {rec['algo']:8s} "
          f"{rec['pir']:7.2f} {rec['mean_d']:9.1f} "
          f"[{rec['lo']:8.1f},{rec['hi']:8.1f}] {rec['p']:9.2e} "
          f"{rec['p_holm']:9.2e} {rec['r']:5.2f} {rec['rb']:6.2f}")
