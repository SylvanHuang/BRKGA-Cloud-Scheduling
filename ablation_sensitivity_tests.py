"""
ablation_sensitivity_tests.py -- Paired tests for the sensitivity and ablation
experiments, computed from the per-run data written by
run_ablation_sensitivity_stats.m (ablation_sensitivity/runs_all.csv).

For every alternative configuration we test H0: no difference from the baseline
configuration, using the two-sided Wilcoxon signed-rank test on the 20 matched
pairs (same seeds), Holm-adjust within each sweep family, and report:
  * mean paired difference (alt - baseline) with its 95% CI in seconds and in %
    of the baseline mean,
  * the rank-biserial effect size,
  * an equivalence verdict: the configuration is called "indistinguishable" only
    if the test does not reject at alpha=0.05 AND the whole CI lies inside
    +/-1% of the baseline makespan.
"""
import csv
from pathlib import Path

import numpy as np
from scipy import stats

HERE = Path(__file__).resolve().parent
RUNS = HERE / "ablation_sensitivity" / "runs_all.csv"
MARGIN_PCT = 1.0

rows = list(csv.DictReader(open(RUNS)))
runs = {}
for r in rows:
    runs.setdefault(r["config"], {})[int(r["run"])] = float(r["makespan"])
runs = {k: np.array([v[i] for i in sorted(v)]) for k, v in runs.items()}

base = runs["BASE"]
base_mean = base.mean()
FAMILIES = {
    "ablation": [("NOELITE", "Single-elite ($p_e\\!\\to\\!0$)"),
                 ("NOMUT", "Single-mutant ($p_m\\!\\to\\!0$)"),
                 ("RHO050", "Unbiased crossover ($\\rho_e{=}0.50$)")],
    "pe": [("PE005", "$p_e=0.05$"), ("PE015", "$p_e=0.15$"),
           ("PE020", "$p_e=0.20$"), ("PE025", "$p_e=0.25$")],
    "pm": [("PM005", "$p_m=0.05$"), ("PM010", "$p_m=0.10$"),
           ("PM020", "$p_m=0.20$"), ("PM025", "$p_m=0.25$"),
           ("PM030", "$p_m=0.30$")],
    "rho": [("RHO060", "$\\rho_e=0.60$"), ("RHO080", "$\\rho_e=0.80$"),
            ("RHO090", "$\\rho_e=0.90$")],
}


def holm(p):
    m = len(p)
    order = np.argsort(p)
    out = np.empty(m)
    run = 0.0
    for rank, idx in enumerate(order):
        run = max(run, (m - rank) * p[idx])
        out[idx] = min(1.0, run)
    return out


def rank_biserial(d):
    d = d[d != 0]
    if d.size == 0:
        return 0.0
    r = stats.rankdata(np.abs(d))
    return float((r[d > 0].sum() - r[d < 0].sum()) / r.sum())


records = []
print(f"baseline mean = {base_mean:.2f} s, sd = {base.std(ddof=1):.2f} s\n")
print(f"{'family':9s} {'config':8s} {'mean':>8s} {'sd':>7s} {'diff':>8s} "
      f"{'95% CI':>18s} {'%':>6s} {'p':>9s} {'p_holm':>9s} {'rb':>6s} verdict")
for fam, items in FAMILIES.items():
    ps = []
    cells = []
    for cid, label in items:
        v = runs[cid]
        d = v - base
        p = stats.wilcoxon(v, base, zero_method="wilcox",
                           correction=True).pvalue
        se = d.std(ddof=1) / np.sqrt(len(d))
        tc = stats.t.ppf(0.975, len(d) - 1)
        # minimum detectable difference for the paired design (80% power)
        t_alpha = stats.t.ppf(0.975, len(d) - 1)
        t_beta = stats.t.ppf(0.80, len(d) - 1)
        mdd = (t_alpha + t_beta) * d.std(ddof=1) / np.sqrt(len(d))
        cells.append(dict(family=fam, config=cid, label=label, mean=v.mean(),
                          sd=v.std(ddof=1), diff=d.mean(), sd_diff=d.std(ddof=1),
                          lo=d.mean() - tc * se, hi=d.mean() + tc * se,
                          pct=100 * d.mean() / base_mean, p=p,
                          mdd=mdd, mdd_pct=100 * mdd / base_mean,
                          rb=rank_biserial(d)))
        ps.append(p)
    for c, pa in zip(cells, holm(np.array(ps))):
        margin = MARGIN_PCT / 100 * base_mean
        c["p_holm"] = float(pa)
        c["equiv"] = (pa >= 0.05) and (c["lo"] > -margin) and (c["hi"] < margin)
        records.append(c)
        print(f"{fam:9s} {c['config']:8s} {c['mean']:8.2f} {c['sd']:7.2f} "
              f"{c['diff']:8.2f} [{c['lo']:7.2f},{c['hi']:7.2f}] "
              f"{c['pct']:6.2f} {c['p']:9.2e} {c['p_holm']:9.2e} "
              f"{c['rb']:6.2f} "
              f"{'indistinguishable' if c['equiv'] else ('worse' if c['diff'] > 0 else 'better')}")

with open(HERE / "ablation_sensitivity" / "paired_tests.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["family", "config", "label", "mean", "sd",
                                      "diff", "sd_diff", "lo", "hi", "pct", "p",
                                      "p_holm", "mdd", "mdd_pct", "rb", "equiv"])
    w.writeheader()
    for c in records:
        w.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v)
                    for k, v in c.items()})

# --------------------------------------------------------------- summary output
print()
for c in records:
    print(f"{c['config']:8s} mean={c['mean']:7.2f} sd={c['sd']:6.2f} "
          f"diff={c['diff']:+7.2f} [{c['lo']:+7.2f},{c['hi']:+7.2f}] "
          f"{c['pct']:+5.2f}% p={c['p']:.2e} pH={c['p_holm']:.2e} "
          f"rb={c['rb']:+.2f} mdd={c['mdd']:.1f} "
          f"{'equiv' if c['equiv'] else 'diff'}")
print("\nwrote paired_tests.csv")
