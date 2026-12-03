#!/usr/bin/env python3
"""
analyse_followups.py -- EXPLORATORY. Not pre-registered.

Five analyses prompted by external review of the manuscript draft. None is
covered by a section 9 decision rule, none creates one, and none can change
the H1, H2 or H3 verdicts. Every result is labelled exploratory.

A1  DISAGREEMENT AGAINST ERROR, DIRECTLY.
    The manuscript asserts that disagreement does not track error. No
    analysis in the study tested that. H2 related disagreement to domain
    position; H3 related error to domain position; the link between the
    two was inferred. This computes it: panel disagreement and panel
    absolute error for the same compounds, with measured values.
    If this is not run, the claim must be struck from the abstract.

A2  THE "OUTSIDE" CATEGORY IS COMPOSITE.
    A compound is outside only if it fails both thresholds, so the bin
    mixes descriptor-extreme and structurally-unfamiliar compounds. This
    splits all four quadrants and reports error in each.

A3  hERG PREDICTED PROBABILITY BY DOMAIN POSITION.
    The manuscript interprets the hERG inversion as models converging on
    low blockade probability for unfamiliar input, and labels it an
    interpretation. This tests the observable part of it.

A4  SIMILARITY THRESHOLD SENSITIVITY.
    sim* is the 5th percentile of the reference distribution, which is
    permissive. This recomputes the error ratio with similarity-only bins
    at several percentiles. The pre-specified threshold is NOT changed;
    this shows what a stricter one would have given.

A5  NEAR-ANALOGUE LEAKAGE.
    Leakage was removed by exact InChYKey connectivity block, so close
    analogues of training compounds remain. This measures how close, and
    recomputes the error ratio among compounds with no close training
    analogue.

Usage:
    python3 analyse_followups.py
    python3 analyse_followups.py --only A1 --only A5

Writes results/followups.json and prints everything.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

import domain_pipeline as dp
from run_predictors import ENDPOINTS, load_tdc
from run_h3 import knn_mean, ratio_with_ci, tertile_bins, space_fps
from analyse_mw_strata import (control_descriptors, partial_spearman,
                               spearman, stratum_summary)

N_BOOT = 10000
BOOT_SEED = 20261202
MODELS = ["rf_morgan", "hgb_desc", "et_maccs", "admet_ai"]


def banner(text):
    print("\n" + "=" * 70)
    print(text)
    print("=" * 70)


def load_errors(path: Path):
    rows = list(csv.DictReader(path.open(newline="", encoding="utf-8")))
    if not rows:
        sys.exit("empty: %s" % path)
    models = [m for m in MODELS if ("pred_%s" % m) in rows[0]]
    out = {
        "smiles": [r["smiles"] for r in rows],
        "measured": np.array([float(r["measured"]) for r in rows]),
        "ae": np.array([float(r["panel_median_ae"]) for r in rows]),
        "h": np.array([float(r["h_drugbank"]) for r in rows]),
        "sim": np.array([float(r["knn_sim_drugbank"]) for r in rows]),
        "verdict": np.array([r["verdict_drugbank"] for r in rows], dtype=object),
        "models": models,
        "pred": np.column_stack([[float(r["pred_%s" % m]) for r in rows]
                                 for m in models]),
    }
    return out


# ----------------------------------------------------------------- A1

def a1_disagreement_vs_error(name, d, mw, logp, rng):
    banner("A1  %s -- disagreement against error, directly  [EXPLORATORY]" % name)

    dis = d["pred"].std(axis=1, ddof=1)
    ae = d["ae"]

    r = spearman(dis, ae)
    r_mw = partial_spearman(dis, ae, mw)
    r_mw_lp = partial_spearman(dis, ae, mw, logp)

    print("  panel disagreement (SD over %d models) vs panel median absolute error"
          % d["pred"].shape[1])
    print("    rho = %+.4f   partial(MW) = %+.4f   partial(MW,cLogP) = %+.4f"
          % (r, r_mw, r_mw_lp))

    # error ratio between the top and bottom disagreement tertiles
    bins = tertile_bins(dis, invert=False)   # high disagreement = "outside"
    res = ratio_with_ci(ae, bins, rng, n_boot=N_BOOT)
    if res.get("ratio") is not None:
        print("    error ratio, high-disagreement tertile over low: %.3f "
              "[%.3f, %.3f]" % (res["ratio"], res["ci95"][0], res["ci95"][1]))
        print("    median AE: low %.4f   mid %.4f   high %.4f"
              % (res["median_inside"], res["median_edge"] or float("nan"),
                 res["median_outside"]))

    # per model: does a model's own spread from the panel predict its own error?
    per_model = {}
    for j, m in enumerate(d["models"]):
        own_ae = np.abs(d["pred"][:, j] - d["measured"])
        per_model[m] = spearman(dis, own_ae)
    print("    disagreement vs each model's own absolute error:")
    for m, v in per_model.items():
        print("      %-12s rho = %+.4f" % (m, v))

    print("\n  READING: ", end="")
    if r >= 0.20:
        print("disagreement tracks error. The manuscript's claim that it does\n"
              "  not is WRONG and must be reversed.")
    elif r >= 0.10:
        print("disagreement tracks error weakly. The claim must be softened to\n"
              "  a weak positive association, not an absence of one.")
    elif r > -0.05:
        print("disagreement carries essentially no information about error on\n"
              "  these compounds. The claim is supported, now by direct\n"
              "  measurement rather than inference.")
    else:
        print("disagreement is INVERSELY related to error: the panel agrees\n"
              "  more where it is more wrong. Stronger than the current claim.")

    return {"spearman": r, "partial_mw": r_mw, "partial_mw_clogp": r_mw_lp,
            "tertile_ratio": res, "per_model_rho": per_model,
            "n": int(len(ae))}


# ----------------------------------------------------------------- A2

def a2_quadrants(name, d, hstar, sim_star, rng):
    banner("A2  %s -- the four domain quadrants  [EXPLORATORY]" % name)

    h_out = d["h"] > hstar
    s_out = d["sim"] < sim_star
    label = np.empty(len(h_out), dtype=object)
    label[~h_out & ~s_out] = "inside_both"
    label[h_out & ~s_out] = "leverage_only"
    label[~h_out & s_out] = "similarity_only"
    label[h_out & s_out] = "outside_both"

    print("  %-18s %7s %12s %14s" % ("quadrant", "n", "median AE", "vs inside"))
    base = np.median(d["ae"][label == "inside_both"]) if (label == "inside_both").any() else np.nan
    out = {}
    for q in ("inside_both", "leverage_only", "similarity_only", "outside_both"):
        m = label == q
        if not m.any():
            print("  %-18s %7d" % (q, 0))
            out[q] = {"n": 0}
            continue
        med = float(np.median(d["ae"][m]))
        print("  %-18s %7d %12.4f %14s"
              % (q, int(m.sum()), med,
                 "-" if q == "inside_both" else "%.3f" % (med / base)))
        out[q] = {"n": int(m.sum()), "median_ae": med,
                  "ratio_to_inside": None if q == "inside_both"
                                     else float(med / base)}

    print("\n  The pre-specified 'outside' bin is outside_both only; "
          "compounds\n  failing one threshold are 'edge'. This shows what the "
          "edge bin mixes.")
    return out


# ----------------------------------------------------------------- A3

def a3_herg_probabilities(pred_dir: Path):
    banner("A3  hERG predicted probability by domain position  [EXPLORATORY]")

    path = pred_dir / "predictions_hERG.csv"
    if not path.exists():
        print("  %s not found -- skipped" % path)
        return None

    rows = list(csv.DictReader(path.open(newline="", encoding="utf-8")))
    models = [m for m in MODELS if ("pred_%s" % m) in rows[0]]
    vcol = "verdict_endpoint" if "verdict_endpoint" in rows[0] else None

    # domain verdict in the DrugBank frame is not in this file; use the
    # endpoint frame, which is what the hERG discussion concerns anyway
    if vcol is None:
        print("  no verdict column in %s -- skipped" % path)
        return None

    out = {}
    print("  endpoint-frame domain verdict, predicted probability of blockade")
    print("  %-12s %-9s %7s %8s %8s %8s %10s"
          % ("model", "verdict", "n", "median", "q25", "q75", "frac<0.1"))
    for m in models:
        out[m] = {}
        for v in ("inside", "edge", "outside"):
            vals = np.array([float(r["pred_%s" % m]) for r in rows
                             if r[vcol] == v])
            if not len(vals):
                continue
            q25, q50, q75 = np.percentile(vals, [25, 50, 75])
            frac = float((vals < 0.1).mean())
            print("  %-12s %-9s %7d %8.4f %8.4f %8.4f %10.3f"
                  % (m, v, len(vals), q50, q25, q75, frac))
            out[m][v] = {"n": int(len(vals)), "median": float(q50),
                         "q25": float(q25), "q75": float(q75),
                         "frac_below_0.1": frac}
        print()

    print("  If outside-domain predictions cluster near zero with a narrow\n"
          "  interquartile range, the 'shared absence of information' reading\n"
          "  is supported. If they are spread out, it is not.")
    return out


# ----------------------------------------------------------------- A4

def a4_threshold_sensitivity(name, d, ref_sim, rng):
    banner("A4  %s -- similarity threshold sensitivity  [EXPLORATORY]" % name)
    print("  The pre-specified sim* is the 5th percentile and is NOT changed.")
    print("  This shows what a stricter threshold would have given.\n")

    print("  %-10s %10s %9s %9s %22s"
          % ("percentile", "threshold", "n inside", "n outside", "error ratio"))
    out = {}
    for pct in (5, 10, 25, 50):
        thr = float(np.percentile(ref_sim, pct))
        bins = np.where(d["sim"] < thr, "outside", "inside").astype(object)
        res = ratio_with_ci(d["ae"], bins, rng, n_boot=N_BOOT)
        if res.get("ratio") is None:
            print("  %-10s %10.4f %9d %9d  %s"
                  % ("%dth" % pct, thr, res.get("n_inside", 0),
                     res.get("n_outside", 0), res.get("note")))
        else:
            print("  %-10s %10.4f %9d %9d  %.3f [%.3f, %.3f]"
                  % ("%dth" % pct, thr, res["n_inside"], res["n_outside"],
                     res["ratio"], res["ci95"][0], res["ci95"][1]))
        out["p%d" % pct] = {"threshold": thr, **res}

    print("\n  A ratio that grows with a stricter threshold means the flag is\n"
          "  informative but calibrated too loosely. A flat ratio means the\n"
          "  threshold is not what limits it.")
    return out


# ----------------------------------------------------------------- A5

def a5_near_analogues(name, endpoint, d, tdc_path, rng):
    banner("A5  %s -- near-analogue leakage  [EXPLORATORY]" % name)
    print("  Leakage was removed by exact InChIKey connectivity block. This\n"
          "  measures how structurally close the survivors still are to the\n"
          "  training set.\n")

    split = load_tdc(endpoint, ENDPOINTS[endpoint], tdc_path)
    train_fps = []
    for smi in split["train"]["Drug"]:
        mol, _why, _ch = dp.standardise(smi)
        if mol is not None:
            train_fps.append(dp._FPGEN.GetFingerprint(mol))
    print("  training fingerprints: %d" % len(train_fps))

    from rdkit import DataStructs
    maxsim = np.full(len(d["smiles"]), np.nan)
    for i, smi in enumerate(d["smiles"]):
        mol, _why, _ch = dp.standardise(smi)
        if mol is None:
            continue
        fp = dp._FPGEN.GetFingerprint(mol)
        maxsim[i] = max(DataStructs.BulkTanimotoSimilarity(fp, train_fps))

    ok = np.isfinite(maxsim)
    q = np.percentile(maxsim[ok], [10, 25, 50, 75, 90])
    print("  max Tanimoto to any training compound:")
    print("    p10 %.3f   p25 %.3f   median %.3f   p75 %.3f   p90 %.3f"
          % tuple(q))
    for cut in (0.4, 0.5, 0.7, 0.85):
        print("    fraction with max similarity >= %.2f : %.3f"
              % (cut, float((maxsim[ok] >= cut).mean())))

    out = {"max_sim_percentiles": {k: float(v) for k, v in
                                   zip(["p10", "p25", "p50", "p75", "p90"], q)},
           "fraction_above": {str(c): float((maxsim[ok] >= c).mean())
                              for c in (0.4, 0.5, 0.7, 0.85)}}

    # error ratio among compounds with no close training analogue
    for cut in (0.5, 0.4):
        m = ok & (maxsim < cut)
        if m.sum() < 60:
            print("\n  max similarity < %.2f : only %d compounds, skipped"
                  % (cut, int(m.sum())))
            continue
        sub = {"ae": d["ae"][m], "verdict": d["verdict"][m]}
        res = ratio_with_ci(sub["ae"], sub["verdict"], rng, n_boot=N_BOOT)
        print("\n  restricted to max similarity < %.2f  (n = %d)"
              % (cut, int(m.sum())))
        if res.get("ratio") is None:
            print("    %s" % res.get("note"))
        else:
            print("    median AE inside %.4f  outside %.4f  ratio %.3f "
                  "[%.3f, %.3f]"
                  % (res["median_inside"], res["median_outside"],
                     res["ratio"], res["ci95"][0], res["ci95"][1]))
        out["ratio_maxsim_below_%.2f" % cut] = res

    print("\n  A median max-similarity well above 0.5 means the external set\n"
          "  is largely analogues of training compounds, and the in-domain\n"
          "  error reported in the manuscript is optimistic.")
    return out


# -----------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", type=Path, default=Path("results"))
    ap.add_argument("--predictions", type=Path,
                    default=Path("results/predictions_full"))
    ap.add_argument("--reference", type=Path,
                    default=Path("results/reference_domain.csv"))
    ap.add_argument("--calibration", type=Path,
                    default=Path("results/calibration.json"))
    ap.add_argument("--tdc-path", type=Path, default=Path("data/raw/tdc"))
    ap.add_argument("--only", action="append", default=[])
    args = ap.parse_args()

    want = set(a.upper() for a in args.only) or {"A1", "A2", "A3", "A4", "A5"}
    rng = np.random.default_rng(BOOT_SEED)

    cal = json.loads(args.calibration.read_text(encoding="utf-8"))
    hstar = float(cal["hstar"])
    sim_star = float(cal["sim_star"])
    print("thresholds from calibration.json: h* = %.6f   sim* = %.4f"
          % (hstar, sim_star))

    # reference similarity distribution, for A4
    ref_sim = None
    if "A4" in want:
        rows = list(csv.DictReader(args.reference.open(newline="",
                                                       encoding="utf-8")))
        simcols = [c for c in rows[0] if "sim" in c.lower()]
        if not simcols:
            print("no similarity column in %s; columns are %s"
                  % (args.reference, list(rows[0])))
            want.discard("A4")
        else:
            col = simcols[0]
            print("reference similarity column: %r" % col)
            ref_sim = np.array([float(r[col]) for r in rows if r[col] != ""])

    payload = {"status": "EXPLORATORY -- not pre-registered",
               "bootstrap": {"n": N_BOOT, "seed": BOOT_SEED},
               "thresholds": {"hstar": hstar, "sim_star": sim_star},
               "endpoints": {}}

    if "A3" in want:
        payload["A3_herg_probabilities"] = a3_herg_probabilities(args.predictions)

    for path in sorted(args.results.glob("h3_errors_*.csv")):
        endpoint = path.name.replace("h3_errors_", "").replace(".csv", "")
        d = load_errors(path)
        mw, logp = control_descriptors(d["smiles"])
        keep = np.isfinite(mw) & np.isfinite(logp)
        if not keep.all():
            for k in ("measured", "ae", "h", "sim", "verdict"):
                d[k] = d[k][keep]
            d["pred"] = d["pred"][keep]
            d["smiles"] = [s for s, m in zip(d["smiles"], keep) if m]
            mw, logp = mw[keep], logp[keep]

        e = {}
        if "A1" in want:
            e["A1"] = a1_disagreement_vs_error(endpoint, d, mw, logp, rng)
        if "A2" in want:
            e["A2"] = a2_quadrants(endpoint, d, hstar, sim_star, rng)
        if "A4" in want and ref_sim is not None:
            e["A4"] = a4_threshold_sensitivity(endpoint, d, ref_sim, rng)
        if "A5" in want:
            e["A5"] = a5_near_analogues(endpoint, endpoint, d, args.tdc_path, rng)
        payload["endpoints"][endpoint] = e

    out = args.results / "followups.json"
    out.write_text(json.dumps(payload, indent=2, default=float),
                   encoding="utf-8")
    print("\nwrote %s" % out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
