#!/usr/bin/env python3
"""
make_figure7_roc.py -- Figure 7, reliability signals compared on one task.

Table 6 reports AUROC for five candidate signals. In a table the key
result is easy to miss: for solubility, descriptor leverage, inter-model
disagreement and plain molecular weight sit almost on top of one another,
while the three-way domain verdict and nearest-neighbour dissimilarity
trail well behind. This draws it.

Signals, all oriented so that HIGHER predicts WORSE:

    disagreement    standard deviation across the four panel predictions
    leverage        h, descriptor-space outlyingness
    dissimilarity   -1 x mean Tanimoto to the five nearest reference drugs
    domain verdict  inside = 0, edge = 1, outside = 2
    molecular weight  the null baseline, drawn dashed

Target: the top decile of panel median absolute error, which is the
headline row of Table 6. Pass --targets both to add the top quartile as
a second row of panels.

Every value is computed from results/h3_errors_*.csv. Nothing is entered
by hand, and the AUROC printed in each legend is the same statistic
compare_signals.py reports, computed by the same verified function.

EXPLORATORY. This figure visualises an analysis that is not covered by
any pre-specified decision rule, and its caption must say so.

Usage:
    python3 make_figure7_roc.py
    python3 make_figure7_roc.py --targets both --boot 2000
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from compare_signals import VERDICT_SCORE, auroc, load
from analyse_mw_strata import control_descriptors

BOOT_SEED = 20261202

STYLE = {
    "disagreement":     {"color": "#1f77b4", "ls": "-",  "lw": 1.9, "z": 5},
    "leverage":         {"color": "#d95f02", "ls": "-",  "lw": 1.9, "z": 5},
    "dissimilarity":    {"color": "#7570b3", "ls": "-",  "lw": 1.4, "z": 4},
    "domain verdict":   {"color": "#1b9e77", "ls": "-",  "lw": 1.4, "z": 4},
    "molecular weight": {"color": "#111111", "ls": "--", "lw": 1.7, "z": 6},
}
ORDER = ["disagreement", "leverage", "molecular weight",
         "domain verdict", "dissimilarity"]


def roc_curve(score, positive):
    """FPR and TPR at every distinct threshold, ties handled together."""
    score = np.asarray(score, dtype=float)
    pos = np.asarray(positive, dtype=bool)
    order = np.argsort(-score, kind="mergesort")
    s, y = score[order], pos[order]

    # one step per group of tied scores, so a signal with few distinct
    # values (the three-way verdict) is not flattered by ordering within
    # its ties
    distinct = np.where(np.diff(s))[0]
    idx = np.r_[distinct, len(s) - 1]
    tp = np.cumsum(y)[idx]
    fp = np.cumsum(~y)[idx]
    tpr = np.r_[0.0, tp / max(1, tp[-1])]
    fpr = np.r_[0.0, fp / max(1, fp[-1])]
    return fpr, tpr


def boot_ci(score, positive, rng, n_boot):
    n = len(positive)
    vals = np.empty(n_boot)
    for b in range(n_boot):
        i = rng.integers(0, n, n)
        p = positive[i]
        vals[b] = np.nan if (p.all() or not p.any()) else auroc(score[i], p)
    lo, hi = np.nanpercentile(vals, [2.5, 97.5])
    return float(lo), float(hi)


def signals_for(d, mw):
    return {
        "disagreement": d["disagreement"],
        "leverage": d["h"],
        "dissimilarity": -d["sim"],
        "domain verdict": np.array([VERDICT_SCORE[v] for v in d["verdict"]]),
        "molecular weight": mw,
    }


def panel(ax, d, mw, quantile, title, rng, n_boot):
    thr = float(np.quantile(d["ae"], 1.0 - quantile))
    pos = d["ae"] >= thr
    sig = signals_for(d, mw)

    ax.plot([0, 1], [0, 1], color="#999999", lw=0.9, ls=":", zorder=1)
    for name in ORDER:
        sc = sig[name]
        fpr, tpr = roc_curve(sc, pos)
        a = auroc(sc, pos)
        lo, hi = boot_ci(sc, pos, rng, n_boot)
        st = STYLE[name]
        ax.plot(fpr, tpr, color=st["color"], ls=st["ls"], lw=st["lw"],
                zorder=st["z"],
                label="%-16s %.3f [%.3f, %.3f]" % (name, a, lo, hi))

    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.set_aspect("equal")
    ax.set_xlabel("false positive rate", fontsize=10)
    ax.set_ylabel("true positive rate", fontsize=10)
    ax.set_title("%s\ntop %.0f%% of error  (n = %d of %d)"
                 % (title, quantile * 100, int(pos.sum()), len(pos)),
                 fontsize=11)
    ax.tick_params(labelsize=9)
    ax.grid(alpha=0.2, linewidth=0.6)
    leg = ax.legend(loc="lower right", frameon=True,
                    framealpha=0.95, borderpad=0.6,
                    title="AUROC [95% CI]", title_fontsize=8.4,
                    prop={"family": "monospace", "size": 8.0})
    leg.get_frame().set_linewidth(0.5)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", type=Path, default=Path("results"))
    ap.add_argument("--out", default="results/figure7_signal_roc")
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--targets", choices=["decile", "both"], default="decile")
    args = ap.parse_args()

    files = sorted(args.results.glob("h3_errors_*.csv"))
    if not files:
        raise SystemExit("no h3_errors_*.csv in %s -- run run_h3.py first"
                         % args.results)

    loaded = []
    for f in files:
        name = f.name.replace("h3_errors_", "").replace(".csv", "")
        d = load(f)
        mw, _lp = control_descriptors(d["smiles"])
        keep = np.isfinite(mw) & np.isfinite(d["ae"]) & np.isfinite(d["h"])
        if not keep.all():
            for k in ("ae", "h", "sim", "disagreement"):
                d[k] = d[k][keep]
            d["verdict"] = [v for v, m in zip(d["verdict"], keep) if m]
            mw = mw[keep]
        loaded.append((name, d, mw))
        print("%-22s n = %d   models = %s"
              % (name, len(d["ae"]), ", ".join(d["models"])))

    quants = [0.10] if args.targets == "decile" else [0.10, 0.25]
    rng = np.random.default_rng(BOOT_SEED)

    nrow, ncol = len(quants), len(loaded)
    fig, axes = plt.subplots(nrow, ncol, figsize=(5.4 * ncol, 5.6 * nrow),
                             squeeze=False)
    for r, q in enumerate(quants):
        for c, (name, d, mw) in enumerate(loaded):
            panel(axes[r][c], d, mw, q, name, rng, args.boot)

    fig.tight_layout(pad=1.1)
    fig.savefig("%s.png" % args.out, dpi=300, bbox_inches="tight",
                facecolor="white")
    fig.savefig("%s.pdf" % args.out, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("\nwrote %s.png / .pdf" % args.out)
    print("molecular weight is drawn dashed and black: it is the null "
          "baseline, and\nwhere it keeps pace with the other curves that is "
          "the finding, not a flaw.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
