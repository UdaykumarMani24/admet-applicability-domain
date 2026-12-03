#!/usr/bin/env python3
"""
analyse_mw_strata.py -- EXPLORATORY. Not pre-registered.

The question
------------
Appendix D found that similarity carried the DISAGREEMENT signal while
leverage's partial correlation went negative once molecular weight was
controlled. Appendix E found the reverse ordering for ERROR: leverage
tertiles gave a ratio of 1.395 and similarity tertiles 1.151.

If that reversal is real it is the most interesting result in the study,
because it would mean inter-model disagreement and distance-based
unreliability are different phenomena -- and that using the first as a
proxy for the second, which is standard practice and the premise of H2,
is unsound.

It may also be nothing. Leverage correlates with molecular weight at
0.62-0.69 (Appendix A), and larger molecules are harder to predict for
reasons that have nothing to do with domain position. This script
separates the two readings.

Three tests, all on the H3 error files, no new predictions
----------------------------------------------------------
1. Size alone. Spearman correlation of absolute error with molecular
   weight. If this is large, size is doing work of its own.

2. Partial correlations. Spearman of error against leverage and against
   similarity, each controlling molecular weight by rank residualisation
   -- the same control Appendix D applied to disagreement, so the two
   appendices can be read side by side.

3. Within-stratum ratios. The error ratio recomputed inside molecular
   weight quartiles, where size is roughly constant by construction. If
   the leverage ratio collapses toward 1.0 within strata while the
   similarity ratio holds, leverage's apparent advantage was size. If
   both hold, the reversal is real.

EXPLORATORY STATUS. No decision rule in section 9 covers this analysis
and none is invented here. It cannot support, refute or qualify H2 or
H3, and it must be labelled exploratory wherever it appears. Its only
legitimate use is to decide whether the leverage-versus-similarity
reversal may be stated as a finding or must be left as an observation.

Usage
-----
    python3 analyse_mw_strata.py
    python3 analyse_mw_strata.py --only Solubility_AqSolDB

Outputs
-------
    results/h3_mw_strata.json
    results/figure4_mw_strata.png / .pdf   (exploratory, so titled as such)
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from run_h3 import ratio_with_ci, tertile_bins

N_BOOT = 10000
BOOT_SEED = 20261202
N_STRATA = 4


def spearman(x, y):
    """Spearman rho without a scipy dependency."""
    rx = rankdata(x)
    ry = rankdata(y)
    rx = rx - rx.mean()
    ry = ry - ry.mean()
    den = np.sqrt((rx ** 2).sum() * (ry ** 2).sum())
    return float((rx * ry).sum() / den) if den else float("nan")


def rankdata(a):
    """Average ranks, ties shared."""
    a = np.asarray(a, dtype=float)
    order = np.argsort(a, kind="mergesort")
    ranks = np.empty(len(a), dtype=float)
    sorted_a = a[order]
    i = 0
    while i < len(a):
        j = i
        while j + 1 < len(a) and sorted_a[j + 1] == sorted_a[i]:
            j += 1
        ranks[order[i:j + 1]] = 0.5 * (i + j) + 1.0
        i = j + 1
    return ranks


def partial_spearman(x, y, *controls):
    """Spearman of x and y controlling one or more variables, by
    residualising the ranks on the ranked controls by least squares."""
    rx, ry = rankdata(x), rankdata(y)
    Z = np.column_stack([rankdata(c) for c in controls])
    Z = np.column_stack([np.ones(len(rx)), Z])

    def resid(v):
        beta, *_ = np.linalg.lstsq(Z, v, rcond=None)
        return v - Z @ beta

    ex, ey = resid(rx), resid(ry)
    den = np.sqrt((ex ** 2).sum() * (ey ** 2).sum())
    return float((ex * ey).sum() / den) if den else float("nan")


def control_descriptors(smiles):
    """Molecular weight and cLogP. Both are needed: leverage is computed
    over a descriptor set that includes cLogP, and for a solubility
    endpoint extreme lipophilicity predicts error for mechanistic reasons
    that have nothing to do with applicability domain."""
    from rdkit import Chem, RDLogger
    from rdkit.Chem import Descriptors
    RDLogger.DisableLog("rdApp.*")
    mw = np.full(len(smiles), np.nan)
    logp = np.full(len(smiles), np.nan)
    for i, smi in enumerate(smiles):
        mol = Chem.MolFromSmiles(smi)
        if mol is not None:
            mw[i] = Descriptors.MolWt(mol)
            logp[i] = Descriptors.MolLogP(mol)
    return mw, logp


def stratum_summary(strata, key):
    """Sign consistency across strata. A mean of ratios averages 1.32 and
    0.74 into something near 1.0 and reports a stable effect where the
    effect actually reverses, so the mean is reported but never used to
    decide anything."""
    rs = [s[key] for s in strata if s[key].get("ratio") is not None]
    if not rs:
        return None
    ratios = [r["ratio"] for r in rs]
    above = sum(1 for r in rs if r["ci95"][0] > 1.0)
    below = sum(1 for r in rs if r["ci95"][1] < 1.0)
    return {
        "n_strata": len(rs), "ratios": ratios,
        "min": float(min(ratios)), "max": float(max(ratios)),
        "mean_for_reference_only": float(np.mean(ratios)),
        "strata_ci_above_1": above, "strata_ci_below_1": below,
        "strata_ci_spanning_1": len(rs) - above - below,
        "all_above_1": above == len(rs),
        "sign_unstable": above > 0 and below > 0,
    }


def load_errors(path: Path):
    smiles, ae, h, sim = [], [], [], []
    with path.open(newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            smiles.append(row["smiles"])
            ae.append(float(row["panel_median_ae"]))
            h.append(float(row["h_drugbank"]))
            sim.append(float(row["knn_sim_drugbank"]))
    return (smiles, np.asarray(ae), np.asarray(h), np.asarray(sim))


def run_endpoint(path: Path, rng):
    print("\n" + "=" * 70)
    print("%s   [EXPLORATORY]" % path.name)
    print("=" * 70)

    smiles, ae, h, sim = load_errors(path)
    mw, logp = control_descriptors(smiles)
    ok = (np.isfinite(ae) & np.isfinite(h) & np.isfinite(sim)
          & np.isfinite(mw) & np.isfinite(logp))
    ae, h, sim, mw, logp = ae[ok], h[ok], sim[ok], mw[ok], logp[ok]
    print("compounds: %d" % len(ae))
    print("MW: median %.1f   range %.1f to %.1f"
          % (np.median(mw), mw.min(), mw.max()))
    print("cLogP: median %.2f   range %.2f to %.2f"
          % (np.median(logp), logp.min(), logp.max()))

    # ---- 1. size alone -----------------------------------------------------
    r_mw = spearman(mw, ae)
    r_h_mw = spearman(mw, h)
    r_sim_mw = spearman(mw, sim)
    print("\n1. SIZE ALONE")
    print("   error vs MW        rho = %+.4f" % r_mw)
    print("   leverage vs MW     rho = %+.4f" % r_h_mw)
    print("   similarity vs MW   rho = %+.4f" % r_sim_mw)

    # ---- 2. partial correlations ------------------------------------------
    r_h = spearman(h, ae)
    r_sim = spearman(sim, ae)
    p_h = partial_spearman(h, ae, mw)
    p_sim = partial_spearman(sim, ae, mw)
    q_h = partial_spearman(h, ae, mw, logp)
    q_sim = partial_spearman(sim, ae, mw, logp)
    print("\n2. ERROR AGAINST DOMAIN POSITION, CONTROLLED")
    print("   %-12s %10s %14s %18s" % ("", "rho", "partial(MW)",
                                       "partial(MW,cLogP)"))
    print("   %-12s %+10.4f %+14.4f %+18.4f   (expect +)"
          % ("leverage", r_h, p_h, q_h))
    print("   %-12s %+10.4f %+14.4f %+18.4f   (expect -)"
          % ("similarity", r_sim, p_sim, q_sim))
    for name, raw, par, par2 in (("leverage", r_h, p_h, q_h),
                                 ("similarity", r_sim, p_sim, q_sim)):
        if abs(raw) > 0.02 and abs(par) < 0.5 * abs(raw):
            print("   %s: MW control more than halves it -- size is doing "
                  "most of the work" % name)
        if abs(par) > 0.02 and abs(par2) < 0.5 * abs(par):
            print("   %s: cLogP control more than halves what MW left -- "
                  "lipophilicity, not domain position" % name)

    # ---- 3. within-stratum ratios -----------------------------------------
    edges = np.nanpercentile(mw, np.linspace(0, 100, N_STRATA + 1))
    edges[0] -= 1e-9
    print("\n3. ERROR RATIO WITHIN MW STRATA  (size roughly constant)")
    print("   %-18s %6s  %-22s %-22s" % ("MW stratum", "n",
                                         "leverage ratio", "similarity ratio"))
    strata = []
    for s in range(N_STRATA):
        m = (mw > edges[s]) & (mw <= edges[s + 1])
        if m.sum() < 60:
            print("   %-18s %6d  too few compounds"
                  % ("%.0f-%.0f" % (edges[s], edges[s + 1]), int(m.sum())))
            continue
        lev = ratio_with_ci(ae[m], tertile_bins(h[m], invert=False), rng,
                            n_boot=N_BOOT)
        smn = ratio_with_ci(ae[m], tertile_bins(sim[m], invert=True), rng,
                            n_boot=N_BOOT)

        def fmt(r):
            if r.get("ratio") is None:
                return r.get("note", "n/a")
            return "%.3f [%.3f, %.3f]" % (r["ratio"], r["ci95"][0], r["ci95"][1])

        print("   %-18s %6d  %-22s %-22s"
              % ("%.0f-%.0f" % (edges[s], edges[s + 1]), int(m.sum()),
                 fmt(lev), fmt(smn)))
        strata.append({
            "mw_low": float(edges[s]), "mw_high": float(edges[s + 1]),
            "n": int(m.sum()), "median_mw": float(np.median(mw[m])),
            "leverage": lev, "similarity": smn,
        })

    # pooled, for reference: the unstratified ratios Appendix E reported
    pooled_lev = ratio_with_ci(ae, tertile_bins(h, invert=False), rng, N_BOOT)
    pooled_sim = ratio_with_ci(ae, tertile_bins(sim, invert=True), rng, N_BOOT)

    sl = stratum_summary(strata, "leverage")
    ss = stratum_summary(strata, "similarity")

    print("\n   pooled (Appendix E)   leverage %.3f   similarity %.3f"
          % (pooled_lev["ratio"] or float("nan"),
             pooled_sim["ratio"] or float("nan")))

    def describe(name, s):
        if s is None:
            print("   %-12s no usable strata" % name)
            return
        print("   %-12s range %.3f to %.3f over %d strata   "
              "CI above 1: %d   below 1: %d   spanning 1: %d"
              % (name, s["min"], s["max"], s["n_strata"],
                 s["strata_ci_above_1"], s["strata_ci_below_1"],
                 s["strata_ci_spanning_1"]))
        if s["sign_unstable"]:
            print("   %-12s SIGN UNSTABLE: significant in both directions "
                  "across strata" % "")

    describe("leverage", sl)
    describe("similarity", ss)

    print("\n   READING: ", end="")
    if sl and ss and sl["all_above_1"] and ss["sign_unstable"]:
        print("leverage holds in EVERY stratum; similarity reverses sign.\n"
              "   Error tracks leverage independently of size, while the "
              "similarity-\n   error relationship is not a single "
              "relationship at all. The contrast\n   with Appendix D may be "
              "stated, labelled exploratory, and the similarity\n   ratio "
              "must be reported per stratum, never pooled.")
    elif sl and ss and sl["all_above_1"] and not ss["all_above_1"]:
        print("leverage holds in every stratum; similarity does not hold.\n"
              "   The contrast with Appendix D may be stated, labelled "
              "exploratory.")
    elif sl and ss and sl["sign_unstable"] and ss["sign_unstable"]:
        print("both measures reverse sign across strata.\n"
              "   Neither pooled ratio describes a single relationship. "
              "Report the\n   strata and make no claim about ordering.")
    elif sl and sl["strata_ci_spanning_1"] == sl["n_strata"]:
        print("no stratum shows an effect for leverage.\n"
              "   The pooled leverage ratio was size. The reversal may NOT "
              "be stated.")
    else:
        print("mixed. Report the strata as they stand and make no claim "
              "about\n   which measure leads.")

    return {
        "n": int(len(ae)),
        "mw": {"median": float(np.median(mw)), "min": float(mw.min()),
               "max": float(mw.max())},
        "clogp": {"median": float(np.median(logp)), "min": float(logp.min()),
                  "max": float(logp.max())},
        "size_alone": {"error_vs_mw": r_mw, "leverage_vs_mw": r_h_mw,
                       "similarity_vs_mw": r_sim_mw},
        "correlations": {
            "leverage": {"rho": r_h, "partial_mw": p_h,
                         "partial_mw_clogp": q_h},
            "similarity": {"rho": r_sim, "partial_mw": p_sim,
                           "partial_mw_clogp": q_sim},
        },
        "pooled": {"leverage": pooled_lev, "similarity": pooled_sim},
        "within_strata": strata,
        "stratum_summary": {"leverage": sl, "similarity": ss},
    }, (strata, pooled_lev, pooled_sim)


def figure4(panels, out_base):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n = len(panels)
    fig, axes = plt.subplots(1, n, figsize=(5.4 * n, 4.2), squeeze=False)
    # one colour per measure, shared by its points and its pooled line, so
    # the legend cannot imply a series that is not there
    colour = {"leverage": "#1f77b4", "similarity": "#d95f02"}

    for ax, (name, (strata, p_lev, p_sim)) in zip(axes[0], panels.items()):
        xs = [s["median_mw"] for s in strata]
        for key, label in (("leverage", "leverage tertiles"),
                           ("similarity", "similarity tertiles")):
            ys = [s[key]["ratio"] for s in strata]
            los = [s[key]["ci95"][0] for s in strata]
            his = [s[key]["ci95"][1] for s in strata]
            ax.errorbar(xs, ys,
                        yerr=[np.subtract(ys, los), np.subtract(his, ys)],
                        marker="o", capsize=3, label=label, linewidth=1.6,
                        color=colour[key])
        for key, style in (("leverage", "--"), ("similarity", ":")):
            r = (p_lev if key == "leverage" else p_sim).get("ratio")
            if r:
                ax.axhline(r, linestyle=style, linewidth=1,
                           color=colour[key], label="%s, pooled" % key)
        ax.axhline(1.0, color="black", linewidth=0.8)
        ax.set_xlabel("molecular weight (stratum median, Da)")
        ax.set_ylabel("error ratio, outside / inside")
        ax.set_title("%s\nexploratory: not pre-specified" % name, fontsize=11)
        ax.legend(fontsize=8, frameon=False)
        ax.grid(alpha=0.25)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig("%s.%s" % (out_base, ext), dpi=200)
    plt.close(fig)
    print("\nwrote %s.png / .pdf" % out_base)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", type=Path, default=Path("results"))
    ap.add_argument("--only", action="append", default=[])
    args = ap.parse_args()

    files = sorted(args.results.glob("h3_errors_*.csv"))
    if args.only:
        files = [f for f in files
                 if any(o in f.name for o in args.only)]
    if not files:
        sys.exit("no h3_errors_*.csv in %s -- run run_h3.py first" % args.results)

    print("=" * 70)
    print("EXPLORATORY ANALYSIS -- NOT PRE-REGISTERED")
    print("No section 9 decision rule applies. This cannot support, refute")
    print("or qualify H2 or H3. It decides only whether the leverage-versus-")
    print("similarity reversal may be stated as a finding.")
    print("=" * 70)

    rng = np.random.default_rng(BOOT_SEED)
    out, panels = {}, {}
    for f in files:
        name = f.name.replace("h3_errors_", "").replace(".csv", "")
        out[name], panels[name] = run_endpoint(f, rng)

    payload = {
        "generated": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "status": "EXPLORATORY -- not pre-registered, no decision rule applies",
        "bootstrap": {"n": N_BOOT, "seed": BOOT_SEED},
        "n_strata": N_STRATA,
        "endpoints": out,
    }
    p = args.results / "h3_mw_strata.json"
    p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print("\nwrote %s" % p)

    figure4(panels, str(args.results / "figure4_mw_strata"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
