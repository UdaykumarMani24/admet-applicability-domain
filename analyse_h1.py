#!/usr/bin/env python3
"""
analyse_h1.py -- test H1 and produce Figure 1.

H1 (pre-specified): natural-product chemistry sits further from the centre of
drug-like descriptor space than approved drugs do.

    direction: phytochemical leverage h > approved-drug h
               phytochemical 5-NN similarity < approved-drug 5-NN similarity
    measure:   Cliff's delta with bootstrap CI, plus the fraction of each set
               beyond the calibrated thresholds
    decision:  supported if |delta| >= 0.33 on BOTH measures with CI excluding 0
               refuted   if |delta| <  0.15 on both, or CI spans 0
               otherwise reported as weak or mixed

Everything here needs only the domain metrics from domain_pipeline.py. No
predictor is involved, so H1 can be completed before stage 2 exists.

Three things beyond the headline test, because a reviewer will ask for all three:

  1. Compounds present in BOTH the reference and a query set are excluded, so
     the groups are disjoint. Their count is reported.
  2. A SIZE-MATCHED analysis. Natural products are heavier than drugs, and
     molecular weight is one of the six descriptors, so leverage could be
     measuring size and nothing else. Each reference drug is matched to a
     phytochemical within +/- 25 Da and +/- 0.5 cLogP, and the test is repeated
     on the matched pairs. If the effect dies here, the honest finding is
     "natural products are bigger", which is already known.
  3. Spearman correlation between h and molecular weight within each set, which
     quantifies that confound directly.

Usage
-----
    python3 analyse_h1.py --results results/
    python3 analyse_h1.py --results results/ --boot 5000 --seed 20261130

Outputs
-------
    results/h1_results.json     every number, for the paper
    results/figure1_domain.png  Figure 1 (also .pdf, vector, for submission)
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

try:
    from scipy.stats import mannwhitneyu, spearmanr, wilcoxon
except ImportError:
    sys.exit("scipy is required: pip install scipy")

# Categorical slots 1 and 2 of the validated reference palette. Checked with
# the palette validator on the all-pairs list: CVD dE 26.6, normal-vision 35.2.
C_DRUG = "#257de0"      # blue
C_PHYTO = "#f47230"     # orange
INK = "#191919"
MUTED = "#666666"
GRID = "#d5dbe3"

DESCRIPTORS = ["MW", "cLogP", "TPSA", "HBD", "HBA", "RotB"]

PRETTY = {
    "imppat": "IMPPAT",
    "coconut": "COCONUT",
    "coconut_sample": "COCONUT (sampled)",
    "drugbank_approved": "Approved drugs",
    "approved drugs": "Approved drugs",
}


def pretty(name: str) -> str:
    """Panel label: known databases keep their capitalisation, others title-case."""
    return PRETTY.get(name.lower(), name.replace("_", " ").strip().title())


# ----------------------------------------------------------------------------

def load_domain(path: Path) -> dict[str, np.ndarray]:
    """Read a *_domain.csv written by domain_pipeline.py."""
    cols: dict[str, list] = {}
    with path.open(newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            for k, v in row.items():
                cols.setdefault(k, []).append(v)
    out: dict[str, np.ndarray] = {}
    for k, v in cols.items():
        if k in ("h", "h_over_hstar", "knn_sim_k5", "nearest_ref_sim", *DESCRIPTORS):
            out[k] = np.asarray(v, dtype=np.float64)
        else:
            out[k] = np.asarray(v, dtype=object)
    return out


def cliffs_delta(x: np.ndarray, y: np.ndarray) -> float:
    """Cliff's delta via the Mann-Whitney U statistic.

    delta = 2U/(n1 n2) - 1, which is exact including ties. Positive means x
    tends to exceed y.
    """
    n1, n2 = len(x), len(y)
    if n1 == 0 or n2 == 0:
        return float("nan")
    u = mannwhitneyu(x, y, alternative="two-sided", method="asymptotic").statistic
    return 2.0 * u / (n1 * n2) - 1.0


def delta_with_ci(x: np.ndarray, y: np.ndarray, boot: int, rng: np.random.Generator):
    """Cliff's delta plus a percentile bootstrap CI and the Mann-Whitney p."""
    point = cliffs_delta(x, y)
    p = float(mannwhitneyu(x, y, alternative="two-sided", method="asymptotic").pvalue)
    if boot <= 0:
        return point, (float("nan"), float("nan")), p
    n1, n2 = len(x), len(y)
    draws = np.empty(boot, dtype=np.float64)
    for b in range(boot):
        xi = x[rng.integers(0, n1, n1)]
        yi = y[rng.integers(0, n2, n2)]
        draws[b] = cliffs_delta(xi, yi)
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return point, (float(lo), float(hi)), p


def holm(pvals: list[float]) -> list[float]:
    """Holm-Bonferroni adjusted p-values, order preserved."""
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m, dtype=np.float64)
    running = 0.0
    for rank, idx in enumerate(order):
        val = (m - rank) * pvals[idx]
        running = max(running, val)
        adj[idx] = min(1.0, running)
    return adj.tolist()


def interpret(delta: float, ci: tuple[float, float]) -> str:
    """Apply the protocol's pre-specified decision rule for H1."""
    a = abs(delta)
    spans_zero = ci[0] <= 0.0 <= ci[1]
    if a >= 0.33 and not spans_zero:
        return "supported"
    if a < 0.15 or spans_zero:
        return "refuted"
    return "weak"


def magnitude(delta: float) -> str:
    a = abs(delta)
    return "negligible" if a < 0.147 else "small" if a < 0.33 else "medium" if a < 0.474 else "large"


# ----------------------------------------------------------------------------

def size_match(ref: dict, qry: dict, rng: np.random.Generator,
               mw_tol: float = 25.0, logp_tol: float = 0.5):
    """Match each reference drug to one query compound on MW and cLogP.

    Greedy and without replacement, over a shuffled drug order so the result
    depends only on the seed. Returns (ref_idx, qry_idx) arrays.
    """
    q_mw, q_lp = qry["MW"], qry["cLogP"]
    order = np.argsort(q_mw)
    mw_sorted = q_mw[order]
    used = np.zeros(len(q_mw), dtype=bool)

    ref_hits, qry_hits = [], []
    for ri in rng.permutation(len(ref["MW"])):
        mw, lp = ref["MW"][ri], ref["cLogP"][ri]
        lo = np.searchsorted(mw_sorted, mw - mw_tol, side="left")
        hi = np.searchsorted(mw_sorted, mw + mw_tol, side="right")
        if hi <= lo:
            continue
        cand = order[lo:hi]
        cand = cand[~used[cand]]
        if cand.size == 0:
            continue
        cand = cand[np.abs(q_lp[cand] - lp) <= logp_tol]
        if cand.size == 0:
            continue
        pick = int(rng.choice(cand))
        used[pick] = True
        ref_hits.append(int(ri))
        qry_hits.append(pick)
    return np.asarray(ref_hits, dtype=int), np.asarray(qry_hits, dtype=int)


def verdict_counts(v: np.ndarray) -> dict[str, float]:
    total = len(v)
    out = {k: int((v == k).sum()) for k in ("inside", "edge", "outside")}
    out["n"] = total
    out["pct_outside"] = round(100.0 * out["outside"] / total, 2) if total else 0.0
    return out


# ----------------------------------------------------------------------------

def make_figure(sets: list[tuple[str, dict]], hstar: float, sim_star: float,
                out_png: Path, out_pdf: Path) -> None:
    """Figure 1: small multiples, one panel per set, shared axes.

    Small multiples rather than overlaid clouds: ~18,000 points per query set
    would overplot into a solid mass, and two overlapping density clouds cannot
    be read. Density is a single-hue sequential ramp, light to dark.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap, LogNorm

    n = len(sets)
    fig, axes = plt.subplots(1, n, figsize=(4.0 * n, 4.2), sharex=True, sharey=True)
    if n == 1:
        axes = [axes]

    ramp = LinearSegmentedColormap.from_list("seq", ["#eef3fb", C_DRUG, "#10325c"])

    all_x = np.concatenate([np.log10(np.clip(d["h_over_hstar"], 1e-4, None)) for _, d in sets])
    xlo, xhi = np.percentile(all_x, [0.1, 99.9])
    xlo, xhi = min(xlo, -1.2), max(xhi, 1.2)

    # Density, not counts. The reference set is ~7x smaller than either query
    # set, so a shared count scale renders it pale and sparse -- a difference
    # of sample size that reads as a difference of chemistry, against the
    # argument the figure is making. Each point contributes 100/n, so a bin's
    # value is the percentage of ITS OWN set, and the three panels compare.
    meshes = []
    for ax, (label, d) in zip(axes, sets):
        x = np.log10(np.clip(d["h_over_hstar"], 1e-4, None))
        y = d["knn_sim_k5"]
        share = np.full(len(x), 100.0 / len(x))
        m = ax.hexbin(x, y, C=share, reduce_C_function=np.sum, gridsize=46,
                      cmap=ramp, extent=(xlo, xhi, 0.0, 1.0),
                      linewidths=0.0, mincnt=1)
        meshes.append(m)

        ax.axvline(0.0, color=MUTED, lw=1.1, ls="--", zorder=3)
        ax.axhline(sim_star, color=MUTED, lw=1.1, ls="--", zorder=3)

        pct = 100.0 * (d["verdict"] == "outside").sum() / len(d["verdict"])
        ax.set_title(f"{pretty(label)}\nn = {len(y):,} | {pct:.1f}% outside",
                     fontsize=10.5, color=INK, pad=8)
        ax.set_xlabel(f"leverage  $h/h^*$   (dashed: $h^*$)", fontsize=9.5, color=INK)
        ax.tick_params(labelsize=8.5, colors=MUTED, length=3)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color(GRID)
        ax.set_xlim(xlo, xhi)
        ax.set_ylim(0.0, 1.0)
        ticks = [t for t in (-1, 0, 1, 2) if xlo <= t <= xhi]
        ax.set_xticks(ticks)
        ax.set_xticklabels([f"$10^{{{t}}}$" for t in ticks])

    # Thresholds are named in the axis labels rather than annotated in the
    # plot: in-plot text either collides with the panel titles or lands on
    # dense data, and which it does depends on the dataset.
    axes[0].set_ylabel(f"mean Tanimoto to 5 nearest drugs\n"
                       f"(dashed: $sim^*$ = {sim_star:.3f})",
                       fontsize=9.5, color=INK)

    # One shared scale across panels, set after the fact so every panel's
    # densities are known.
    vmax = max(float(np.nanmax(m.get_array())) for m in meshes)
    vmin = min(100.0 / len(d["knn_sim_k5"]) for _, d in sets)
    for m in meshes:
        m.set_norm(LogNorm(vmin=vmin, vmax=vmax))

    cb = fig.colorbar(meshes[-1], ax=axes, fraction=0.022, pad=0.015)
    cb.set_label("% of set per bin", fontsize=9, color=INK)
    cb.ax.tick_params(labelsize=8, colors=MUTED, length=3)
    cb.outline.set_visible(False)

    # No suptitle: journals want the figure bare and the interpretation in the
    # caption, and an editorial headline baked into the image reads as a slide.
    fig.savefig(out_png, dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(out_pdf, bbox_inches="tight", facecolor="white")
    plt.close(fig)


# ----------------------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", type=Path, default=Path("results"))
    ap.add_argument("--reference", default="reference_domain.csv")
    ap.add_argument("--boot", type=int, default=2000, help="bootstrap resamples")
    ap.add_argument("--seed", type=int, default=20261130)
    ap.add_argument("--no-figure", action="store_true")
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    calib = json.loads((args.results / "calibration.json").read_text())
    hstar, sim_star = calib["hstar"], calib["sim_star"]

    ref_path = args.results / args.reference
    if not ref_path.exists():
        sys.exit(f"{ref_path} not found -- run domain_pipeline.py first")
    ref = load_domain(ref_path)

    queries = sorted(p for p in args.results.glob("*_domain.csv") if p.name != args.reference)
    if not queries:
        sys.exit(f"no query *_domain.csv files in {args.results}")

    ref_keys = set(ref["inchikey"].tolist())
    report: dict = {
        "generated": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "seed": args.seed,
        "bootstrap_resamples": args.boot,
        "hstar": hstar,
        "sim_star": sim_star,
        "reference": {
            "file": ref_path.name,
            "n": len(ref["h"]),
            "verdicts": verdict_counts(ref["verdict"]),
            "spearman_h_vs_MW": None,
        },
        "query_sets": {},
    }

    rh = spearmanr(ref["h"], ref["MW"])
    report["reference"]["spearman_h_vs_MW"] = {"rho": float(rh.statistic), "p": float(rh.pvalue)}

    print("=" * 74)
    print("H1: natural-product chemistry vs approved-drug descriptor space")
    print("=" * 74)
    print(f"\nreference  {ref_path.name}  n = {len(ref['h']):,}")
    v = verdict_counts(ref["verdict"])
    print(f"           {v['pct_outside']:.1f}% outside   (this is the baseline)")
    print(f"           Spearman h vs MW  rho = {rh.statistic:.3f}")

    fig_sets = [("Approved drugs", ref)]
    raw_p: list[float] = []
    p_index: list[tuple[str, str]] = []

    for qpath in queries:
        name = qpath.name.replace("_domain.csv", "")
        q = load_domain(qpath)

        keep = np.array([k not in ref_keys for k in q["inchikey"]], dtype=bool)
        n_overlap = int((~keep).sum())
        qd = {k: v[keep] for k, v in q.items()}

        d_h, ci_h, p_h = delta_with_ci(qd["h"], ref["h"], args.boot, rng)
        d_s, ci_s, p_s = delta_with_ci(qd["knn_sim_k5"], ref["knn_sim_k5"], args.boot, rng)
        raw_p += [p_h, p_s]
        p_index += [(name, "h"), (name, "knn_sim")]

        ri, qi = size_match(ref, qd, rng)
        matched: dict = {"n_pairs": int(len(ri))}
        if len(ri) >= 30:
            md, mci, mp = delta_with_ci(qd["h"][qi], ref["h"][ri], max(500, args.boot // 4), rng)
            try:
                w = wilcoxon(qd["h"][qi], ref["h"][ri])
                wp = float(w.pvalue)
            except ValueError:
                wp = float("nan")
            # Similarity must be matched too: it is the measure carrying the
            # effect, and matching only leverage would leave the obvious
            # reviewer question unanswered.
            sd, sci, _sp = delta_with_ci(qd["knn_sim_k5"][qi], ref["knn_sim_k5"][ri],
                                         max(500, args.boot // 4), rng)
            matched.update({
                "cliffs_delta_h": md,
                "ci95": list(mci),
                "wilcoxon_p": wp,
                "verdict": interpret(md, mci),
                "cliffs_delta_sim": sd,
                "ci95_sim": list(sci),
                "verdict_sim": interpret(sd, sci),
                "pct_outside_query": round(100.0 * (qd["verdict"][qi] == "outside").mean(), 2),
                "pct_outside_reference": round(100.0 * (ref["verdict"][ri] == "outside").mean(), 2),
                "mean_MW_query": float(qd["MW"][qi].mean()),
                "mean_MW_reference": float(ref["MW"][ri].mean()),
            })

        sp = spearmanr(qd["h"], qd["MW"])
        vq = verdict_counts(qd["verdict"])

        report["query_sets"][name] = {
            "file": qpath.name,
            "n_raw": len(q["h"]),
            "n_overlap_with_reference_excluded": n_overlap,
            "n_analysed": len(qd["h"]),
            "verdicts": vq,
            "enrichment_vs_reference": round(vq["pct_outside"] / v["pct_outside"], 2) if v["pct_outside"] else None,
            "leverage": {"cliffs_delta": d_h, "ci95": list(ci_h), "p_raw": p_h,
                         "magnitude": magnitude(d_h), "verdict": interpret(d_h, ci_h)},
            "similarity": {"cliffs_delta": d_s, "ci95": list(ci_s), "p_raw": p_s,
                           "magnitude": magnitude(d_s), "verdict": interpret(d_s, ci_s)},
            "size_matched": matched,
            "spearman_h_vs_MW": {"rho": float(sp.statistic), "p": float(sp.pvalue)},
            "median_MW": {"query": float(np.median(qd["MW"])), "reference": float(np.median(ref["MW"]))},
        }

        print(f"\n{'-' * 74}\n{name}   n = {len(qd['h']):,}"
              f"   ({n_overlap} also in reference, excluded)")
        print(f"  {vq['pct_outside']:.1f}% outside"
              f"   = {vq['pct_outside'] / v['pct_outside']:.1f}x the reference rate"
              if v["pct_outside"] else "")
        print(f"  leverage    delta = {d_h:+.3f}  CI [{ci_h[0]:+.3f}, {ci_h[1]:+.3f}]"
              f"  {magnitude(d_h)}")
        print(f"  similarity  delta = {d_s:+.3f}  CI [{ci_s[0]:+.3f}, {ci_s[1]:+.3f}]"
              f"  {magnitude(d_s)}")
        print(f"  median MW   query {np.median(qd['MW']):.0f} Da"
              f"  vs reference {np.median(ref['MW']):.0f} Da")
        print(f"  Spearman h vs MW  rho = {sp.statistic:.3f}")
        if "cliffs_delta_h" in matched:
            print(f"  SIZE-MATCHED ({matched['n_pairs']:,} pairs, MW +/-25 Da, cLogP +/-0.5)")
            print(f"    leverage    delta = {matched['cliffs_delta_h']:+.3f}"
                  f"  CI [{matched['ci95'][0]:+.3f}, {matched['ci95'][1]:+.3f}]"
                  f"  -> {matched['verdict']}")
            print(f"    similarity  delta = {matched['cliffs_delta_sim']:+.3f}"
                  f"  CI [{matched['ci95_sim'][0]:+.3f}, {matched['ci95_sim'][1]:+.3f}]"
                  f"  -> {matched['verdict_sim']}")
            print(f"    outside: query {matched['pct_outside_query']:.1f}%"
                  f"  vs reference {matched['pct_outside_reference']:.1f}%")
        else:
            print("  SIZE-MATCHED: too few pairs to test")

        fig_sets.append((name, qd))

    adj = holm(raw_p)
    for (name, metric), a in zip(p_index, adj):
        key = "leverage" if metric == "h" else "similarity"
        report["query_sets"][name][key]["p_holm"] = a

    # Overall H1 call: supported only where BOTH measures are supported, in the
    # pre-specified direction, for the primary query set.
    overall = {}
    for name, blk in report["query_sets"].items():
        both = (blk["leverage"]["verdict"] == "supported"
                and blk["similarity"]["verdict"] == "supported"
                and blk["leverage"]["cliffs_delta"] > 0
                and blk["similarity"]["cliffs_delta"] < 0)
        overall[name] = {
            "h1": "supported" if both else "weak_or_mixed",
            "leverage": blk["leverage"]["verdict"],
            "similarity": blk["similarity"]["verdict"],
            "size_matched_leverage": blk["size_matched"].get("verdict"),
            "size_matched_similarity": blk["size_matched"].get("verdict_sim"),
        }
    report["h1_decision"] = overall

    print(f"\n{'=' * 74}\nH1 decision (pre-specified rules, protocol section 9)")
    for name, o in overall.items():
        print(f"  {name}")
        print(f"      overall            {o['h1']}")
        print(f"      leverage           {o['leverage']:<12} size-matched: {o['size_matched_leverage']}")
        print(f"      similarity         {o['similarity']:<12} size-matched: {o['size_matched_similarity']}")
    print("=" * 74)

    (args.results / "h1_results.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nwrote {args.results / 'h1_results.json'}")

    if not args.no_figure:
        png = args.results / "figure1_domain.png"
        pdf = args.results / "figure1_domain.pdf"
        make_figure(fig_sets, hstar, sim_star, png, pdf)
        print(f"wrote {png}")
        print(f"wrote {pdf}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
