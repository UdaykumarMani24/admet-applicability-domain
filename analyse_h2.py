#!/usr/bin/env python3
"""
analyse_h2.py -- test H2 and produce Figure 2.

H2 (pre-specified): inter-model disagreement increases with distance from the
applicability domain.

    direction: positive association between leverage h and disagreement
               negative association between 5-NN similarity and disagreement
    measure:   Spearman rho per endpoint, pooled across endpoints
    decision:  supported if median rho >= 0.20 in the stated direction,
               significant after Benjamini-Hochberg, AND the trend across
               deciles is monotone
               refuted   if median rho < 0.10, or the trend is non-monotone
               with no CI excluding zero

Confound control. Natural products differ from drugs in size, and molecular
weight is one of the six descriptors behind leverage. Three checks:

  1. Partial Spearman correlation controlling for molecular weight.
  2. Spearman within each molecular-weight tertile, so the association cannot
     be an artefact of one weight range.
  3. A sensitivity run excluding a named model (--exclude), specified before
     the result was seen: et_maccs is the weakest predictor (R^2 0.295 on
     solubility) and a weak model inflates disagreement for reasons unrelated
     to domain position.

Usage
-----
    python3 analyse_h2.py --results results/
    python3 analyse_h2.py --results results/ --exclude et_maccs

Outputs
-------
    h2_results.json              every number, both primary and sensitivity
    figure2_disagreement.png     median disagreement by decile (and .pdf)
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
    from scipy.stats import rankdata, spearmanr
except ImportError:
    sys.exit("scipy is required: pip install scipy")

C_MAIN = "#257de0"     # categorical slot 1
C_ALT = "#f47230"      # categorical slot 2; validated all-pairs with slot 1
INK = "#191919"
MUTED = "#666666"
GRID = "#d5dbe3"

N_BINS = 10

# Minimum skill for an endpoint to enter the primary H2 analysis. Fixed after
# the full run's model performance was known but BEFORE any H2 correlation was
# computed: test-set R^2 and AUROC are properties of the models, independent of
# the hypothesis, so this is pre-specification rather than selection on the
# result. Protocol check C5 only catches near-constant predictors; it does not
# catch a model that predicts freely and badly, whose disagreement is noise.
MIN_R2 = 0.30
MIN_AUROC = 0.70
MIN_MODELS_PASSING = 2


# ----------------------------------------------------------------------------

def read_csv(path: Path) -> dict[str, list[str]]:
    cols: dict[str, list[str]] = {}
    with path.open(newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            for k, v in row.items():
                cols.setdefault(k, []).append(v)
    return cols


def partial_spearman(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> float:
    """Spearman correlation of x and y controlling for z.

    Rank-transform all three, regress out z linearly, correlate the residuals.
    That is the standard rank partial correlation.
    """
    rx, ry, rz = rankdata(x), rankdata(y), rankdata(z)
    rz1 = np.column_stack([np.ones_like(rz), rz])
    bx = np.linalg.lstsq(rz1, rx, rcond=None)[0]
    by = np.linalg.lstsq(rz1, ry, rcond=None)[0]
    ex, ey = rx - rz1 @ bx, ry - rz1 @ by
    denom = np.sqrt((ex ** 2).sum() * (ey ** 2).sum())
    return float((ex * ey).sum() / denom) if denom else float("nan")


def skill_check(perf: dict, task: str) -> dict:
    """Does this endpoint's panel have enough predictive skill to be informative?"""
    key, floor = (("r2", MIN_R2) if task == "regression" else ("auroc", MIN_AUROC))
    scores = {m: v[key] for m, v in perf.items() if isinstance(v, dict) and key in v}
    passing = [m for m, s in scores.items() if s >= floor]
    return {"metric": key, "floor": floor, "scores": scores,
            "n_passing": len(passing), "required": MIN_MODELS_PASSING,
            "pass": len(passing) >= MIN_MODELS_PASSING}


def benjamini_hochberg(p: list[float]) -> list[float]:
    m = len(p)
    order = np.argsort(p)
    adj = np.empty(m)
    prev = 1.0
    for rank, idx in enumerate(reversed(order)):
        k = m - rank
        prev = min(prev, m * p[idx] / k)
        adj[idx] = prev
    return adj.tolist()


def binned_medians(xvals: np.ndarray, yvals: np.ndarray, n_bins: int,
                   rng: np.random.Generator, boot: int = 1000):
    """Median y per quantile bin of x, with a percentile bootstrap CI.

    A monotone trend across bins is stronger evidence than a single rho, and it
    also exposes a non-monotone relationship that a correlation would hide.
    """
    edges = np.quantile(xvals, np.linspace(0, 1, n_bins + 1))
    edges[-1] = np.nextafter(edges[-1], np.inf)
    idx = np.clip(np.searchsorted(edges, xvals, side="right") - 1, 0, n_bins - 1)

    out = []
    for b in range(n_bins):
        sel = yvals[idx == b]
        if sel.size < 5:
            out.append({"bin": b + 1, "n": int(sel.size), "median": None,
                        "ci": [None, None], "x_centre": None})
            continue
        draws = np.median(sel[rng.integers(0, sel.size, (boot, sel.size))], axis=1)
        lo, hi = np.percentile(draws, [2.5, 97.5])
        out.append({"bin": b + 1, "n": int(sel.size),
                    "median": float(np.median(sel)),
                    "ci": [float(lo), float(hi)],
                    "x_centre": float(np.median(xvals[idx == b]))})
    return out


def monotone_rho(bins: list[dict]) -> float:
    """Spearman between bin index and bin median: how monotone the trend is."""
    pts = [(b["bin"], b["median"]) for b in bins if b["median"] is not None]
    if len(pts) < 4:
        return float("nan")
    a, c = zip(*pts)
    return float(spearmanr(a, c).statistic)


def recompute_disagreement(cols: dict, exclude: list[str], task: str):
    """Rebuild disagreement from the per-model prediction columns.

    Lets a model be dropped for the sensitivity run without re-running the
    panel. Mirrors run_predictors.py section 7 exactly.
    """
    names = [k[5:] for k in cols if k.startswith("pred_")]
    keep = [n for n in names if n not in exclude]
    if len(keep) < 3:
        raise SystemExit(f"only {len(keep)} models left after excluding {exclude}; "
                         f"need at least 3 for a disagreement measure")
    P = np.column_stack([np.asarray(cols[f"pred_{n}"], dtype=float) for n in keep])
    return P.std(axis=1, ddof=1), keep


# ----------------------------------------------------------------------------

def analyse_endpoint(name: str, pred: dict, domain: dict, exclude: list[str],
                     rng: np.random.Generator) -> dict:
    task = "classification" if "vote_entropy" in pred else "regression"

    dis, models = recompute_disagreement(pred, exclude, task)
    ids = pred["id"]
    sets = np.asarray(pred["set"], dtype=object)

    # Map domain metrics onto the predicted compounds.
    dm = {i: k for k, i in enumerate(domain["id"])}
    rows = [dm.get(i) for i in ids]
    have = np.array([r is not None for r in rows])
    ridx = np.array([r if r is not None else 0 for r in rows])

    h = np.asarray(domain["h"], dtype=float)[ridx]
    sim = np.asarray(domain["knn_sim_k5"], dtype=float)[ridx]
    mw = np.asarray(domain["MW"], dtype=float)[ridx]
    verdict = np.asarray(domain["verdict"], dtype=object)[ridx]

    # Two reference frames, analysed identically.
    #
    #   drugbank  the pre-specified domain, calibrated on approved drugs
    #   endpoint  the domain of THIS endpoint's own training set, added by
    #             amendment after the pilot showed the DrugBank reference does
    #             not describe a model trained on a few hundred compounds
    frames = {"drugbank": (h, sim)}
    if "h_endpoint" in pred and "knn_sim_endpoint" in pred:
        frames["endpoint"] = (np.asarray(pred["h_endpoint"], dtype=float),
                              np.asarray(pred["knn_sim_endpoint"], dtype=float))

    base_good = have & np.isfinite(dis) & np.isfinite(h) & np.isfinite(sim)
    for fh, fs in frames.values():
        base_good = base_good & np.isfinite(fh) & np.isfinite(fs)

    dis, mw, verdict, sets = (a[base_good] for a in (dis, mw, verdict, sets))
    frames = {k: (a[base_good], b[base_good]) for k, (a, b) in frames.items()}

    ref_med = float(np.median(dis[sets == "reference"]))
    ratio = dis / ref_med if ref_med > 0 else dis

    res: dict = {"task": task, "models_used": models, "n": int(dis.size),
                 "reference_median_disagreement": ref_med, "frames": {}}

    tert = np.quantile(mw, [1 / 3, 2 / 3])
    for frame, (fh, fs) in frames.items():
        metrics = {}
        for label, xv, expect in (("leverage", fh, "+"), ("similarity", fs, "-")):
            sp = spearmanr(xv, dis)
            by_tertile = []
            for lo, hi in ((-np.inf, tert[0]), (tert[0], tert[1]), (tert[1], np.inf)):
                m = (mw > lo) & (mw <= hi)
                by_tertile.append(float(spearmanr(xv[m], dis[m]).statistic)
                                  if m.sum() > 30 else None)
            bins = binned_medians(xv, ratio, N_BINS, rng)
            metrics[label] = {
                "expected_sign": expect,
                "spearman_rho": float(sp.statistic),
                "p_raw": float(sp.pvalue),
                "partial_rho_controlling_MW": partial_spearman(xv, dis, mw),
                "rho_by_MW_tertile": by_tertile,
                "monotone_rho_across_bins": monotone_rho(bins),
                "bins": bins,
            }
        res["frames"][frame] = {"metrics": metrics}

    res["by_verdict"] = {
        v: {"n": int((verdict == v).sum()),
            "median_ratio": float(np.median(ratio[verdict == v]))
            if (verdict == v).sum() else None}
        for v in ("inside", "edge", "outside")
    }
    return res


def decide(frame_block: dict) -> dict:
    """Protocol section 9 decision rule for H2.

    NOTE, and it is reported with every result: this rule requires rho,
    significance and monotonicity, but NOT the partial correlation controlling
    molecular weight. A confounded association can therefore pass. The gap was
    found after the pilot and is disclosed rather than corrected, because
    rewriting a decision rule after seeing the result it governs would make an
    unregistered analysis look registered. Read the verdict next to
    partial_rho_controlling_MW, never alone.
    """
    out = {}
    for label, m in frame_block["metrics"].items():
        rho = m["spearman_rho"]
        signed = rho if m["expected_sign"] == "+" else -rho
        mono = m["monotone_rho_across_bins"]
        mono_ok = (mono > 0.6) if m["expected_sign"] == "+" else (mono < -0.6)
        if signed >= 0.20 and m.get("p_bh", 1) < 0.05 and mono_ok:
            v = "supported"
        elif signed < 0.10 or not mono_ok:
            v = "refuted"
        else:
            v = "weak"
        out[label] = v
    return out


# ----------------------------------------------------------------------------

def make_figure(results: dict, cells: dict, out_png: Path, out_pdf: Path) -> None:
    """Summary dot plot: one row per endpoint, grouped by 2x2 cell.

    With eight endpoints, decile curves would need 32 panels. The question the
    full run asks is whether the association follows the 2x2 cell, so the
    figure puts every endpoint's rho on one axis, grouped by cell, with the
    partial correlation beside it. A reader sees at a glance whether the
    pattern tracks task type and training-set size.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    order, labels, seps, groups = [], [], [], []
    for cell in ("regression/rich", "regression/poor",
                 "classification/rich", "classification/poor", None):
        members = [e for e in results if cells.get(e) == cell]
        if not members:
            continue
        if order:
            seps.append(len(order) - 0.5)
        start = len(order)
        for e in sorted(members):
            order.append(e)
            labels.append(e)
        groups.append((cell or "uncategorised", start))

    frames = ["drugbank"] + (["endpoint"] if any(
        "endpoint" in results[e]["frames"] for e in results) else [])
    style = {"drugbank": (C_MAIN, "o"), "endpoint": (C_ALT, "s")}

    fig, axes = plt.subplots(1, 2, figsize=(11.0, 0.52 * len(order) + 2.6),
                             sharey=True)
    for ax, metric in zip(axes, ("leverage", "similarity")):
        ax.axvline(0.0, color=MUTED, lw=1.0, zorder=1)
        ax.axvline(0.20, color=GRID, lw=1.0, ls="--", zorder=1)
        ax.axvline(-0.20, color=GRID, lw=1.0, ls="--", zorder=1)
        for s in seps:
            ax.axhline(s, color=GRID, lw=0.9, zorder=1)
        for k, frame in enumerate(frames):
            off = (k - (len(frames) - 1) / 2) * 0.22
            col, mk = style[frame]
            xs, ys, px = [], [], []
            for i, ep in enumerate(order):
                fb = results[ep]["frames"].get(frame)
                if not fb:
                    continue
                m = fb["metrics"][metric]
                xs.append(m["spearman_rho"])
                px.append(m["partial_rho_controlling_MW"])
                ys.append(i - off)
            ax.scatter(xs, ys, s=46, color=col, marker=mk, zorder=4,
                       edgecolors="white", linewidths=0.8)
            ax.scatter(px, ys, s=26, facecolors="none", edgecolors=col,
                       marker=mk, zorder=3, linewidths=1.2)
            for x, p, y in zip(xs, px, ys):
                ax.plot([x, p], [y, y], color=col, lw=1.0, alpha=0.55, zorder=2)
        ax.set_yticks(range(len(order)))
        ax.set_yticklabels(labels, fontsize=8.5, color=INK)
        # Top-down reading order: first cell at the top, not inverted into it.
        ax.set_ylim(len(order) - 0.5, -0.9)
        if metric == "leverage":
            for cell, start in groups:
                ax.text(0.012, start - 0.62, cell, transform=ax.get_yaxis_transform(),
                        fontsize=8, color=MUTED, style="italic",
                        ha="left", va="center")
        ax.set_xlabel(f"Spearman rho, disagreement vs {metric}", fontsize=9.5, color=INK)
        ax.set_title(f"{metric}   (expected {'+' if metric == 'leverage' else '-'})",
                     fontsize=10, color=INK, pad=8)
        ax.tick_params(labelsize=8, colors=MUTED, length=3)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color(GRID)

    handles = [Line2D([], [], color=style[f][0], marker=style[f][1], ls="",
                      markersize=7, label=f"{f} domain, raw") for f in frames]
    handles += [Line2D([], [], color=MUTED, marker="o", ls="", markersize=6,
                       markerfacecolor="none", label="partial, controlling MW")]
    axes[0].legend(handles=handles, fontsize=8, frameon=False,
                   loc="lower left", bbox_to_anchor=(0, 1.08), ncol=3)

    fig.tight_layout()
    fig.savefig(out_png, dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(out_pdf, bbox_inches="tight", facecolor="white")
    plt.close(fig)


# ----------------------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", type=Path, default=Path("results"))
    ap.add_argument("--predictions", type=Path, default=None)
    ap.add_argument("--exclude", action="append", default=[],
                    help="model to drop (sensitivity run); repeatable")
    ap.add_argument("--seed", type=int, default=20261130)
    ap.add_argument("--no-skill-filter", action="store_true",
                    help="keep endpoints whose panel has no predictive skill "
                         "(sensitivity run)")
    ap.add_argument("--no-figure", action="store_true")
    args = ap.parse_args()

    pred_dir = args.predictions or (args.results / "predictions")
    pred_files = sorted(pred_dir.glob("predictions_*.csv"))
    if not pred_files:
        sys.exit(f"no predictions_*.csv in {pred_dir} -- run run_predictors.py first")

    rng = np.random.default_rng(args.seed)

    # One domain table covering every predicted compound.
    domain: dict[str, list[str]] = {}
    for f in sorted(args.results.glob("*_domain.csv")):
        d = read_csv(f)
        for k, v in d.items():
            domain.setdefault(k, []).extend(v)

    print("=" * 74)
    print("H2: does inter-model disagreement increase outside the domain?")
    if args.exclude:
        print(f"SENSITIVITY RUN -- excluding {', '.join(args.exclude)}")
    print("=" * 74)

    # Skill filter first: an endpoint dropped here must not contribute to the
    # multiple-comparison correction, which applies to the tests reported.
    cells, skill = {}, {}
    summary_path = pred_dir / "panel_summary.json"
    if summary_path.exists():
        ps = json.loads(summary_path.read_text())
        for k, v in ps.get("endpoints", {}).items():
            cells[k] = v.get("cell")
            skill[k] = skill_check(v.get("test_performance", {}), v.get("task", ""))

    if skill:
        print(f"\nPanel skill (primary analysis needs {MIN_MODELS_PASSING} models "
              f"at R2 >= {MIN_R2} or AUROC >= {MIN_AUROC}):")
        for f in pred_files:
            ep = f.name.replace("predictions_", "").replace(".csv", "")
            s = skill.get(ep)
            if not s:
                continue
            vals = "  ".join(f"{m}={v:+.3f}" for m, v in s["scores"].items())
            print(f"  {'PASS' if s['pass'] else 'FAIL'}  {ep:<22} {vals}")
        failing = {f for f in pred_files
                   if skill.get(f.name.replace("predictions_", "").replace(".csv", ""))
                   and not skill[f.name.replace("predictions_", "").replace(".csv", "")]["pass"]}
        if failing and not args.no_skill_filter:
            names = sorted(f.name.replace("predictions_", "").replace(".csv", "")
                           for f in failing)
            print(f"\n  excluded from the primary analysis: {', '.join(names)}")
            print("  (--no-skill-filter includes them as a sensitivity run)")
            pred_files = [f for f in pred_files if f not in failing]
            if not pred_files:
                sys.exit("every endpoint failed the skill bar; nothing to analyse")
        elif failing:
            print("\n  SKILL FILTER OFF -- weak endpoints retained; their "
                  "disagreement is close to noise")

    results: dict = {}
    for f in pred_files:
        ep = f.name.replace("predictions_", "").replace(".csv", "")
        results[ep] = analyse_endpoint(ep, read_csv(f), domain, args.exclude, rng)

    # Benjamini-Hochberg across every endpoint x frame x metric test.
    flat = [(ep, fr, lab) for ep in results
            for fr in results[ep]["frames"]
            for lab in results[ep]["frames"][fr]["metrics"]]
    praw = [results[ep]["frames"][fr]["metrics"][lab]["p_raw"] for ep, fr, lab in flat]
    for (ep, fr, lab), p in zip(flat, benjamini_hochberg(praw)):
        results[ep]["frames"][fr]["metrics"][lab]["p_bh"] = p

    for ep, blk in results.items():
        blk["panel_skill"] = skill.get(ep)
        blk["cell"] = cells.get(ep)
        print(f"\n{'-' * 74}\n{ep}   n = {blk['n']:,}   cell: {blk['cell'] or 'n/a'}")
        print(f"  models: {', '.join(blk['models_used'])}")
        for fr, fb in blk["frames"].items():
            fb["decision"] = decide(fb)
            print(f"  [{fr} domain]")
            for lab, m in fb["metrics"].items():
                print(f"    {lab:<11} rho = {m['spearman_rho']:+.3f}  "
                      f"(expect {m['expected_sign']})   "
                      f"partial(MW) = {m['partial_rho_controlling_MW']:+.3f}   "
                      f"p_BH = {m['p_bh']:.1e}   -> {fb['decision'][lab]}")
        bv = blk["by_verdict"]
        line = "   ".join(f"{v}: {bv[v]['median_ratio']:.2f}x (n={bv[v]['n']:,})"
                          for v in ("inside", "edge", "outside")
                          if bv[v]["median_ratio"] is not None)
        print(f"  disagreement by DrugBank verdict -- {line}")

    summary = {
        "generated": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "seed": args.seed,
        "excluded_models": args.exclude,
        "n_bins": N_BINS,
        "endpoints": results,
    }
    suffix = "_sensitivity" if args.exclude else ""
    out_json = args.results / f"h2_results{suffix}.json"
    out_json.write_text(json.dumps(summary, indent=2, default=float), encoding="utf-8")

    print(f"\n{'=' * 74}\nH2 decision (protocol section 9)")
    print("Read each verdict beside its partial correlation: the rule does not")
    print("include the MW control, a gap disclosed in the amendment log.")
    for cell in ("regression/rich", "regression/poor",
                 "classification/rich", "classification/poor", None):
        members = sorted(e for e in results if results[e].get("cell") == cell)
        if not members:
            continue
        print(f"\n  {cell or 'uncategorised'}")
        for ep in members:
            for fr, fb in results[ep]["frames"].items():
                v = "  ".join(f"{lab}={fb['decision'][lab]}" for lab in fb["metrics"])
                print(f"      {ep:<22} [{fr:<8}] {v}")
    print("=" * 74)
    print(f"\nwrote {out_json}")

    if not args.no_figure:
        png = args.results / f"figure2_disagreement{suffix}.png"
        pdf = args.results / f"figure2_disagreement{suffix}.pdf"
        make_figure(results, cells, png, pdf)
        print(f"wrote {png}")
        print(f"wrote {pdf}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
