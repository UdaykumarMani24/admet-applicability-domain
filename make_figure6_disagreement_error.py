#!/usr/bin/env python3
"""
make_figure6_disagreement_error.py -- Figure 6, disagreement against the
error actually observed.

Neither pre-specified hypothesis tested this relationship: H2 related
disagreement to domain position, H3 related error to domain position.
The link between the two was inferred until it was measured, and
measuring it reversed the manuscript's original claim. This draws it.

Design note. A raw scatter of 8,415 points at rho = 0.45 renders as a
cloud and understates a relationship that is real but moderate, so the
panel shows both: a density background, which keeps the spread honest,
and decile medians with interquartile bars over it, which make the
trend legible. Neither is a smoother; both are the data.

EXPLORATORY. Not covered by any pre-specified decision rule. The caption
must say so.

Usage:
    python3 make_figure6_disagreement_error.py
    python3 make_figure6_disagreement_error.py --boot 2000
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from compare_signals import load
from analyse_mw_strata import control_descriptors, partial_spearman, spearman

BOOT_SEED = 20261202
N_BINS = 10

UNITS = {
    "Solubility_AqSolDB": "absolute error  (log mol/L)",
    "AMES": "absolute error  (probability distance)",
}


def spearman_ci(x, y, rng, n_boot):
    n = len(x)
    vals = np.empty(n_boot)
    for b in range(n_boot):
        i = rng.integers(0, n, n)
        vals[b] = spearman(x[i], y[i])
    lo, hi = np.nanpercentile(vals, [2.5, 97.5])
    return float(lo), float(hi)


def panel(ax, name, dis, ae, mw, rng, n_boot):
    rho = spearman(dis, ae)
    lo, hi = spearman_ci(dis, ae, rng, n_boot)
    pr = partial_spearman(dis, ae, mw)

    # density background: honest about the spread the medians hide
    hb = ax.hexbin(dis, ae, gridsize=46, bins="log", mincnt=1,
                   cmap="Blues", linewidths=0, zorder=1)

    # decile medians with interquartile bars
    edges = np.quantile(dis, np.linspace(0, 1, N_BINS + 1))
    edges[-1] += 1e-12
    xs, med, q1, q3 = [], [], [], []
    for i in range(N_BINS):
        m = (dis >= edges[i]) & (dis < edges[i + 1])
        if m.sum() < 15:
            continue
        xs.append(float(np.median(dis[m])))
        med.append(float(np.median(ae[m])))
        q1.append(float(np.percentile(ae[m], 25)))
        q3.append(float(np.percentile(ae[m], 75)))
    xs = np.array(xs); med = np.array(med)
    ax.errorbar(xs, med,
                yerr=[med - np.array(q1), np.array(q3) - med],
                fmt="o-", color="#d95f02", ecolor="#d95f02", elinewidth=1.0,
                capsize=2.5, markersize=4.2, linewidth=1.8, zorder=4,
                label="decile median (bars: IQR)")

    ax.set_xlabel("inter-model disagreement  (SD across the panel)",
                  fontsize=10)
    ax.set_ylabel(UNITS.get(name, "absolute error"), fontsize=10)
    ax.set_title(name, fontsize=11.5)
    ax.tick_params(labelsize=9)
    ax.grid(alpha=0.18, linewidth=0.6, zorder=0)

    # clip the y axis at the 99th percentile so a handful of extreme
    # errors do not flatten the visible range; say so in the caption
    ax.set_ylim(0, float(np.percentile(ae, 99)))
    ax.set_xlim(left=0)

    txt = ("n = %s\nSpearman rho = %+.3f [%+.3f, %+.3f]\n"
           "partial, controlling MW = %+.3f"
           % ("{:,}".format(len(ae)), rho, lo, hi, pr))
    ax.text(0.035, 0.965, txt, transform=ax.transAxes, va="top", ha="left",
            fontsize=8.6, family="monospace", zorder=5,
            bbox=dict(boxstyle="round,pad=0.42", facecolor="white",
                      edgecolor="#bbbbbb", linewidth=0.6, alpha=0.93))
    ax.legend(loc="lower right", fontsize=8.4, frameon=True, framealpha=0.93)
    return hb


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", type=Path, default=Path("results"))
    ap.add_argument("--out", default="results/figure6_disagreement_error")
    ap.add_argument("--boot", type=int, default=2000)
    args = ap.parse_args()

    files = sorted(args.results.glob("h3_errors_*.csv"))
    if not files:
        raise SystemExit("no h3_errors_*.csv in %s -- run run_h3.py first"
                         % args.results)

    rng = np.random.default_rng(BOOT_SEED)
    fig, axes = plt.subplots(1, len(files), figsize=(5.8 * len(files), 5.2),
                             squeeze=False)

    last = None
    for ax, f in zip(axes[0], files):
        name = f.name.replace("h3_errors_", "").replace(".csv", "")
        d = load(f)
        mw, _lp = control_descriptors(d["smiles"])
        keep = np.isfinite(mw) & np.isfinite(d["ae"]) & np.isfinite(d["disagreement"])
        dis, ae, mw = d["disagreement"][keep], d["ae"][keep], mw[keep]
        print("%-22s n = %d" % (name, len(ae)))
        last = panel(ax, name, dis, ae, mw, rng, args.boot)

    cb = fig.colorbar(last, ax=axes[0].tolist(), fraction=0.030, pad=0.02)
    cb.set_label("compounds per bin (log scale)", fontsize=9)
    cb.ax.tick_params(labelsize=8)

    fig.savefig("%s.png" % args.out, dpi=300, bbox_inches="tight",
                facecolor="white")
    fig.savefig("%s.pdf" % args.out, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("\nwrote %s.png / .pdf" % args.out)
    print("y axis is clipped at the 99th percentile of error in each panel; "
          "this is\nstated in the caption and affects display only, not any "
          "statistic shown.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
