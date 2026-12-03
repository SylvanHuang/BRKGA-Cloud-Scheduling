"""
make_figures.py -- Regenerate the result figures with uncertainty indicators.

Produces (EPS + PNG, into ../论文/fig/):
  conv_F24_1000.eps            convergence at N=1000, fixed M=50, 95% CI band
  conv_F24_task1000_vm100.eps  convergence at N=1000, M=100, 95% CI band
  DI_F24.eps / RU_F24.eps / runtime_F24.eps            fixed scenario, 95% CI bars
  DI_F24_vm10.eps / RU_F24_vm10.eps / runtime_F24_vm10.eps  variable scenario

All panels are computed from the stored 20-run raw results; no new runs.
"""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy.io as sio
from scipy import stats

ROOT = Path(".").resolve()
OUT = ROOT.parent / "论文" / "fig"
OUT.mkdir(exist_ok=True)

ALGOS = ["BRKGA", "EMPA", "GBO", "PSO_PGA", "GA_GWO", "LH_PSO"]
LABEL = {"BRKGA": "BRKGA", "EMPA": "EMPA", "GBO": "GBO",
         "PSO_PGA": "PSO-PGA", "GA_GWO": "GA-GWO", "LH_PSO": "LH-PSO"}
# Okabe-Ito colour-blind-safe palette
COLOR = {"BRKGA": "#000000", "EMPA": "#D55E00", "GBO": "#0072B2",
         "PSO_PGA": "#009E73", "GA_GWO": "#CC79A7", "LH_PSO": "#E69F00"}
MARKER = {"BRKGA": "o", "EMPA": "s", "GBO": "^", "PSO_PGA": "d",
          "GA_GWO": "v", "LH_PSO": "<"}
SIZES = list(range(100, 1001, 100))

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 8,
    "axes.labelsize": 8,
    "axes.titlesize": 8,
    "legend.fontsize": 6,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "ps.fonttype": 42,
    "axes.linewidth": 0.7,
    "figure.dpi": 300,
})


def tcrit(n=20):
    return stats.t.ppf(0.975, n - 1)


def read_runs(path):
    with open(path) as f:
        rows = list(csv.DictReader(f))
    return {k: np.array([float(r[k]) for r in rows]) for k in rows[0]}


def raw(scen, n, algo):
    if scen == "fixed":
        p = ROOT / "fixed_results" / "raw_runs" / f"raw_F24_N{n}_{algo}.mat"
    else:
        p = ROOT / "variable_results" / "raw_runs" / f"raw_F24_N{n}_M{int(0.1*n)}_{algo}.mat"
    return sio.loadmat(p)


def save(fig, name):
    fig.tight_layout(pad=0.3)
    fig.savefig(OUT / f"{name}.eps", format="eps", bbox_inches="tight")
    fig.savefig(OUT / f"{name}.png", dpi=400, bbox_inches="tight")
    plt.close(fig)
    print("wrote", name)


def tint(hex_color, f=0.78):
    """Lighten a colour towards white (EPS has no alpha channel)."""
    hex_color = hex_color.lstrip("#")
    r, g, b = (int(hex_color[i:i + 2], 16) for i in (0, 2, 4))
    return "#%02x%02x%02x" % tuple(int(c + (255 - c) * f) for c in (r, g, b))


# ---------------------------------------------------------------- convergence
def conv_figure(scen, n, name, title):
    fig, ax = plt.subplots(figsize=(3.4, 2.2))
    it = np.arange(1, 1001)
    for a in ALGOS:
        d = raw(scen, n, a)
        c = d["curves"]
        m = c.mean(axis=0)
        half = tcrit() * c.std(axis=0, ddof=1) / np.sqrt(c.shape[0])
        ax.fill_between(it, m - half, m + half, color=tint(COLOR[a]),
                        linewidth=0, zorder=1)
        ax.plot(it, m, color=COLOR[a], linewidth=1.0, label=LABEL[a], zorder=2)
    ax.set_yscale("log")
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Makespan (s)")
    ax.set_xlim(0, 1000)
    ax.grid(True, which="major", linewidth=0.3, alpha=0.5)
    ax.legend(loc="upper right", ncol=2, frameon=False, handlelength=1.4,
              columnspacing=0.9)
    ax.set_title(title)
    save(fig, name)


# ------------------------------------------------------------ DI / RU / time
def metric_figure(scen, key, name, ylabel, title, pct=False):
    fig, ax = plt.subplots(figsize=(3.4, 2.2))
    x = np.array(SIZES)
    for a in ALGOS:
        means, halves = [], []
        for n in SIZES:
            if key == "runtime":
                v = raw(scen, n, a)["run_times"].ravel()
            else:
                d = "fixed_results" if scen == "fixed" else "variable_results"
                v = read_runs(ROOT / d / "stats" / f"runs_{key}_F24_N{n}.csv")[a]
            means.append(v.mean())
            halves.append(tcrit() * v.std(ddof=1) / np.sqrt(len(v)))
        ax.errorbar(x, means, yerr=halves, color=COLOR[a], marker=MARKER[a],
                    markersize=2.6, linewidth=0.9, elinewidth=0.7, capsize=1.6,
                    label=LABEL[a])
    ax.set_xlabel("Number of tasks")
    ax.set_ylabel(ylabel)
    ax.set_xticks(x)
    ax.set_xticklabels([str(v) for v in x], rotation=45)
    ax.grid(True, linewidth=0.3, alpha=0.5)
    if key == "runtime":
        ax.set_yscale("log")
        lo, hi = ax.get_ylim()
        ax.set_ylim(lo / 1.6, hi * 2.6)
    else:
        lo, hi = ax.get_ylim()
        ax.set_ylim(lo, hi * 1.32)
    ax.legend(loc="upper left", ncol=3, frameon=False, handlelength=1.3,
              columnspacing=0.8, handletextpad=0.4)
    ax.set_title(title)
    save(fig, name)


if __name__ == "__main__":
    conv_figure("fixed", 1000, "conv_F24_1000",
                "Fixed VMs (M=50), N=1000")
    conv_figure("variable", 1000, "conv_F24_task1000_vm100",
                "Variable VMs (M=100), N=1000")

    metric_figure("fixed", "DI", "DI_F24", "Degree of imbalance",
                  "Fixed VMs (M=50)")
    metric_figure("fixed", "RU", "RU_F24", "Resource utilization (%)",
                  "Fixed VMs (M=50)")
    metric_figure("fixed", "runtime", "runtime_F24", "Runtime (s)",
                  "Fixed VMs (M=50)")

    metric_figure("variable", "DI", "DI_F24_vm10", "Degree of imbalance",
                  "Variable VMs (M=0.1N)")
    metric_figure("variable", "RU", "RU_F24_vm10", "Resource utilization (%)",
                  "Variable VMs (M=0.1N)")
    metric_figure("variable", "runtime", "runtime_F24_vm10", "Runtime (s)",
                  "Variable VMs (M=0.1N)")
