#!/usr/bin/env python3
"""
compare_signals.py -- EXPLORATORY. Not pre-registered.

A formal head-to-head between the candidate reliability signals.

Why this exists
---------------
Appendix G compared disagreement with domain position using a rank
correlation for one and a bin ratio for the other. Those are different
quantities on different scales, so the comparison was not fair even
though the direction was clear. This puts every signal on one task:

    how well does signal S identify the compounds that are, in fact,
    predicted worst?

Signals compared, all oriented so that HIGHER means EXPECTED WORSE:

    disagreement   standard deviation across the four panel predictions
    leverage       h, descriptor-space outlyingness
    dissimilarity  -1 x mean Tanimoto to the five nearest reference drugs
    domain_verdict the protocol's three-way class, scored inside=0,
                   edge=1, outside=2
    molecular_wt   molecular weight, as a null baseline -- any signal that
                   does not beat this is not measuring domain position

Targets: the top decile and the top quartile of panel median absolute
error, per endpoint.

Metrics
-------
AUROC         probability that a randomly chosen high-error compound is
              ranked above a randomly chosen other compound. 0.5 is
              uninformative. Computed from the Mann-Whitney statistic.
Precision     among the n compounds the signal ranks worst (n = the
              number of true high-error compounds), the fraction that
              really are high-error. This is what a user experiences when
              they act on a flag.
Lift          that precision divided by the base rate.

Confidence intervals and the paired difference between disagreement and
each other signal come from a paired bootstrap over compounds, so the
comparison accounts for both signals being measured on the same set.

STATUS: exploratory. No decision rule covers this, none is created, and
it cannot alter the H1, H2 or H3 verdicts. It is a fair restatement of a
comparison the manuscript already makes informally.

Usage:
    python3 compare_signals.py
    python3 compare_signals.py --only Solubility_AqSolDB --boot 2000
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

from analyse_mw_strata import control_descriptors, rankdata

N_BOOT = 2000
BOOT_SEED = 20261202
MODELS = ["rf_morgan", "hgb_desc", "et_maccs", "admet_ai"]
VERDICT_SCORE = {"inside": 0.0, "edge": 1.0, "outside": 2.0}


def auroc(score, positive):
    """AUROC from the Mann-Whitney U statistic, ties handled by mid-ranks."""
    pos = np.asarray(positive, dtype=bool)
    n1 = int(pos.sum())
    n0 = int((~pos).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = rankdata(score)
    return float((r[pos].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def precision_at_n(score, positive):
    """Precision among the n worst-ranked compounds, n = number positive."""
    pos = np.asarray(positive, dtype=bool)
    n1 = int(pos.sum())
    if n1 == 0:
        return float("nan")
    order = np.argsort(-score, kind="mergesort")
    return float(pos[order[:n1]].mean())


def load(path: Path):
    rows = list(csv.DictReader(path.open(newline="", encoding="utf-8")))
    models = [m for m in MODELS if ("pred_%s" % m) in rows[0]]
    pred = np.column_stack([[float(r["pred_%s" % m]) for r in rows]
                            for m in models])
    return {
        "smiles": [r["smiles"] for r in rows],
        "ae": np.array([float(r["panel_median_ae"]) for r in rows]),
        "h": np.array([float(r["h_drugbank"]) for r in rows]),
        "sim": np.array([float(r["knn_sim_drugbank"]) for r in rows]),
        "verdict": [r["verdict_drugbank"] for r in rows],
        "disagreement": pred.std(axis=1, ddof=1),
        "models": models,
    }


def run(endpoint, d, mw, rng, n_boot, quantile):
    thr = float(np.quantile(d["ae"], 1.0 - quantile))
    pos = d["ae"] >= thr
    base = float(pos.mean())

    signals = {
        "disagreement": d["disagreement"],
        "leverage": d["h"],
        "dissimilarity": -d["sim"],
        "domain_verdict": np.array([VERDICT_SCORE[v] for v in d["verdict"]]),
        "molecular_wt": mw,
    }

    print("\n  target: top %.0f%% of panel median absolute error "
          "(threshold %.4f, n = %d of %d, base rate %.3f)"
          % (quantile * 100, thr, int(pos.sum()), len(pos), base))
    print("  %-16s %18s %12s %8s" % ("signal", "AUROC [95% CI]",
                                     "precision", "lift"))

    point = {}
    for name, sc in signals.items():
        point[name] = {"auroc": auroc(sc, pos),
                       "precision": precision_at_n(sc, pos)}

    # paired bootstrap over compounds
    n = len(pos)
    boots = {k: np.empty(n_boot) for k in signals}
    diffs = {k: np.empty(n_boot) for k in signals if k != "disagreement"}
    for b in range(n_boot):
        idx = rng.integers(0, n, n)
        p = pos[idx]
        if p.all() or not p.any():
            for k in boots:
                boots[k][b] = np.nan
            for k in diffs:
                diffs[k][b] = np.nan
            continue
        a_dis = auroc(signals["disagreement"][idx], p)
        for k, sc in signals.items():
            a = auroc(sc[idx], p)
            boots[k][b] = a
            if k != "disagreement":
                diffs[k][b] = a_dis - a

    out = {"threshold": thr, "n_positive": int(pos.sum()),
           "base_rate": base, "signals": {}}
    for name in signals:
        lo, hi = np.nanpercentile(boots[name], [2.5, 97.5])
        pr = point[name]["precision"]
        print("  %-16s %6.3f [%.3f, %.3f] %12.3f %8.2f"
              % (name, point[name]["auroc"], lo, hi, pr, pr / base))
        out["signals"][name] = {**point[name],
                                "auroc_ci95": [float(lo), float(hi)],
                                "lift": float(pr / base)}

    print("\n  paired difference in AUROC, disagreement minus each signal:")
    for name, arr in diffs.items():
        lo, hi = np.nanpercentile(arr, [2.5, 97.5])
        med = float(np.nanmedian(arr))
        verdict = ("disagreement better" if lo > 0 else
                   "other better" if hi < 0 else "not distinguishable")
        print("    vs %-16s %+0.3f [%+.3f, %+.3f]   %s"
              % (name, med, lo, hi, verdict))
        out["signals"][name]["auroc_diff_vs_disagreement"] = {
            "median": med, "ci95": [float(lo), float(hi)], "verdict": verdict}

    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", type=Path, default=Path("results"))
    ap.add_argument("--only", action="append", default=[])
    ap.add_argument("--boot", type=int, default=N_BOOT)
    args = ap.parse_args()

    files = sorted(args.results.glob("h3_errors_*.csv"))
    if args.only:
        files = [f for f in files if any(o in f.name for o in args.only)]
    if not files:
        sys.exit("no h3_errors_*.csv in %s" % args.results)

    print("=" * 74)
    print("FORMAL SIGNAL COMPARISON -- EXPLORATORY, NOT PRE-REGISTERED")
    print("Every signal is scored on the same task: ranking the compounds")
    print("that are actually predicted worst. Molecular weight is included")
    print("as a null baseline; a domain measure that does not beat it is not")
    print("measuring domain position.")
    print("=" * 74)

    rng = np.random.default_rng(BOOT_SEED)
    payload = {"status": "EXPLORATORY -- not pre-registered",
               "bootstrap": {"n": args.boot, "seed": BOOT_SEED,
                             "type": "paired over compounds"},
               "endpoints": {}}

    for f in files:
        endpoint = f.name.replace("h3_errors_", "").replace(".csv", "")
        d = load(f)
        mw, _logp = control_descriptors(d["smiles"])
        keep = np.isfinite(mw) & np.isfinite(d["ae"]) & np.isfinite(d["h"])
        if not keep.all():
            for k in ("ae", "h", "sim", "disagreement"):
                d[k] = d[k][keep]
            d["verdict"] = [v for v, m in zip(d["verdict"], keep) if m]
            mw = mw[keep]

        print("\n" + "=" * 74)
        print("%s   n = %d   models = %s"
              % (endpoint, len(d["ae"]), ", ".join(d["models"])))
        print("=" * 74)

        payload["endpoints"][endpoint] = {
            "n": int(len(d["ae"])),
            "top_decile": run(endpoint, d, mw, rng, args.boot, 0.10),
            "top_quartile": run(endpoint, d, mw, rng, args.boot, 0.25),
        }

    out = args.results / "signal_comparison.json"
    out.write_text(json.dumps(payload, indent=2, default=float),
                   encoding="utf-8")
    print("\nwrote %s" % out)
    print("\nHow to read this: an AUROC of 0.5 means the signal carries no")
    print("information about which predictions are worst. Precision is the")
    print("fraction of genuinely bad predictions among those a user would")
    print("flag if they acted on the signal; lift is that over chance.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
