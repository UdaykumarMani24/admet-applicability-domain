#!/usr/bin/env python3
"""
run_h3.py -- phase 3: does prediction ERROR rise outside the applicability
domain?

H2 asked whether the panel DISAGREES more outside the domain. Disagreement
is a proxy. H3 asks the question the study was built for: on compounds with
measured values the models have never seen, is the prediction actually worse
outside the domain than inside it?

Registered rule (protocol section 9):
    supported   median absolute error ratio (outside / inside) >= 1.5,
                CI excluding 1.0, in at least half the endpoints tested
    refuted     ratio CI includes 1.0 in most endpoints
    otherwise   reported endpoint by endpoint with no pooled claim

DISCLOSED GAP, logged before this script was first run: "at least half the
endpoints" was written expecting a panel. PharmaBench supplies external
measured data for two of the eight endpoints, so one endpoint clearing 1.5
satisfies the rule. The rule is applied exactly as written and the
per-endpoint ratios are printed beside the verdict, so a reader can see
whether a "supported" verdict rests on a single endpoint.

Implementation rules fixed before the first run
-----------------------------------------------
R7  Absolute error for a classification endpoint is |y - p| against the
    predicted probability, so the metric is defined identically for AMES
    and for solubility.

R8  Leave-one-out similarity. An external compound that is itself in the
    DrugBank reference set would otherwise be its own nearest neighbour,
    inflating its similarity exactly as the Appendix A bug did. Dropping
    those compounds was rejected: they all sit inside the domain, so
    dropping them would thin the inside bin and bias the ratio. Instead
    knn_mean() recomputes the 5-NN mean with the matching reference record
    excluded -- and is first PROVEN to reproduce ReferenceSpace.knn_sim to
    1e-9 on compounds absent from the reference set. If that proof fails
    the script aborts.

R9  Primary error per compound is the MEDIAN of the panel's absolute
    errors. Per-model ratios are reported alongside. Fixing the panel
    median as primary before the run removes the option of selecting a
    favourable model afterwards.

R10 CI by 10,000 bootstrap resamples drawn within bins (stratified),
    percentile interval. Primary bins are the protocol's own three-way
    verdict in the DrugBank frame -- the same binning Appendix D reported
    disagreement over. The endpoint frame, and tertiles of similarity and
    of leverage, are reported as secondary.

Nothing here reads the H2 results.

Usage
-----
    python3 run_h3.py
    python3 run_h3.py --only Solubility_AqSolDB
    python3 run_h3.py --skip-admet-ai        # three in-house models

Outputs
-------
    results/h3_results.json
    results/h3_errors_<endpoint>.csv     per compound: predictions, errors,
                                         domain position, bin
    results/figure3_error_by_domain.png / .pdf
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

import domain_pipeline as dp
from run_predictors import (
    ENDPOINTS,
    build_models,
    endpoint_domain_space,
    evaluate,
    featurise,
    load_tdc,
)

KNN_K = 5
N_BOOT = 10000
RATIO_SUPPORTED = 1.5
BOOT_SEED = 20261202


# ----------------------------------------------------------------------------
# R8: leave-one-out 5-NN similarity, proven equivalent before use
# ----------------------------------------------------------------------------

def knn_mean(fp, ref_fps, k=KNN_K, skip=None):
    """Mean Tanimoto to the k nearest reference compounds, optionally
    excluding one reference index (the compound itself)."""
    from rdkit import DataStructs
    sims = DataStructs.BulkTanimotoSimilarity(fp, ref_fps)
    if skip is not None:
        sims = sims[:skip] + sims[skip + 1:]
    sims.sort(reverse=True)
    return float(np.mean(sims[:k]))


def prove_knn_equivalence(space, fps, n_probe=200, tol=1e-9):
    """knn_mean must reproduce ReferenceSpace.knn_sim exactly on compounds
    that are NOT in the reference set. Without this, the leave-one-out
    values would rest on an unverified reimplementation."""
    probe = [f for f in fps if f is not None][:n_probe]
    if not probe:
        sys.exit("C6: no fingerprints available to verify knn_mean")
    theirs = np.asarray(space.knn_sim(probe), dtype=float)
    mine = np.array([knn_mean(f, space_fps(space)) for f in probe])
    worst = float(np.max(np.abs(theirs - mine)))
    ok = worst < tol
    print("  C6 knn_mean equivalence: max |diff| = %.3e over %d compounds  %s"
          % (worst, len(probe), "PASS" if ok else "FAIL"), file=sys.stderr)
    if not ok:
        sys.exit("C6 FAILED: knn_mean does not reproduce ReferenceSpace."
                 "knn_sim, so leave-one-out similarity cannot be trusted. "
                 "Stopping rather than reporting it.")
    return worst


_REC_ATTRS = ("records", "recs", "_records", "_recs", "data")


def space_records(space):
    """ReferenceSpace's record list. The attribute name is not used anywhere
    in run_predictors.py, so it is probed rather than assumed."""
    for name in _REC_ATTRS:
        val = getattr(space, name, None)
        if isinstance(val, (list, tuple)) and val and hasattr(val[0], "fp"):
            return list(val)
    public = sorted(n for n in dir(space) if not n.startswith("__"))
    sys.exit("cannot find the record list on ReferenceSpace.\n"
             "attributes are:\n  " + "\n  ".join(public) + "\n"
             "add the right name to _REC_ATTRS at the top of run_h3.py.")


def space_fps(space):
    """The reference fingerprints, in record order."""
    return [r.fp for r in space_records(space)]


# ----------------------------------------------------------------------------

def load_reference_space(path: Path):
    """Rebuild the DrugBank reference space from stage 1's output."""
    smiles = []
    with path.open(newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            smiles.append(row["smiles_std"])
    space = endpoint_domain_space(smiles)
    if space is None:
        sys.exit("could not rebuild the reference space from %s" % path)
    return space, len(smiles)


def check_calibration(space, cal_path: Path):
    """The rebuilt space must carry stage 1's calibrated thresholds. Scans
    calibration.json for a leaf matching hstar rather than assuming its
    schema."""
    if not cal_path.exists():
        print("  C7 calibration: %s not found, cannot verify" % cal_path,
              file=sys.stderr)
        return {"checked": False}

    data = json.loads(cal_path.read_text(encoding="utf-8"))
    found = {"hstar": False, "sim_star": False}

    def walk(node):
        if isinstance(node, dict):
            for v in node.values():
                walk(v)
        elif isinstance(node, list):
            for v in node:
                walk(v)
        elif isinstance(node, (int, float)) and not isinstance(node, bool):
            if abs(float(node) - space.hstar) < 1e-6:
                found["hstar"] = True
            if abs(float(node) - space.sim_star) < 1e-4:
                found["sim_star"] = True

    walk(data)
    both = found["hstar"] and found["sim_star"]
    print("  C7 calibration match: h*=%.6f %s   sim*=%.4f %s"
          % (space.hstar, "found" if found["hstar"] else "NOT FOUND",
             space.sim_star, "found" if found["sim_star"] else "NOT FOUND"),
          file=sys.stderr)
    if not both:
        print("  WARNING: the rebuilt reference space does not reproduce "
              "stage 1's thresholds. Bins may not match Appendix A/D.",
              file=sys.stderr)
    return {"checked": True, "hstar": space.hstar,
            "sim_star": space.sim_star, "matches_stage1": bool(both)}


def load_external(path: Path):
    ids, smiles, values = [], [], []
    with path.open(newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            ids.append(row["external_id"])
            smiles.append(row["smiles"])
            values.append(float(row["value"]))
    return ids, smiles, np.asarray(values, dtype=float)


# ----------------------------------------------------------------------------
# the ratio and its interval
# ----------------------------------------------------------------------------

def ratio_with_ci(err, bins, rng, n_boot=N_BOOT):
    """Median absolute error ratio, outside bin over inside bin, with a
    stratified bootstrap percentile interval."""
    inside = err[bins == "inside"]
    outside = err[bins == "outside"]
    edge = err[bins == "edge"]
    if len(inside) < 10 or len(outside) < 10:
        return {"n_inside": int(len(inside)), "n_outside": int(len(outside)),
                "ratio": None, "note": "too few compounds in a bin"}

    m_in = float(np.median(inside))
    m_out = float(np.median(outside))
    point = m_out / m_in if m_in > 0 else None

    boots = np.empty(n_boot)
    for b in range(n_boot):
        bi = np.median(rng.choice(inside, len(inside), replace=True))
        bo = np.median(rng.choice(outside, len(outside), replace=True))
        boots[b] = bo / bi if bi > 0 else np.nan
    lo, hi = np.nanpercentile(boots, [2.5, 97.5])

    return {
        "n_inside": int(len(inside)), "n_edge": int(len(edge)),
        "n_outside": int(len(outside)),
        "median_inside": m_in, "median_edge": float(np.median(edge)) if len(edge) else None,
        "median_outside": m_out,
        "ratio": point, "ci95": [float(lo), float(hi)],
        "ci_excludes_1": bool(lo > 1.0 or hi < 1.0),
    }


def tertile_bins(values, invert=False):
    """Low/mid/high tertiles, relabelled so 'outside' is always the far bin."""
    q1, q2 = np.nanpercentile(values, [33.3333, 66.6667])
    out = np.full(len(values), "edge", dtype=object)
    if invert:   # similarity: LOW similarity is far from the domain
        out[values <= q1] = "outside"
        out[values > q2] = "inside"
    else:        # leverage: HIGH leverage is far from the domain
        out[values > q2] = "outside"
        out[values <= q1] = "inside"
    return out


# ----------------------------------------------------------------------------

def run_endpoint(endpoint, cfg, ext_path, space, args, rng):
    task = cfg["task"]
    print("\n" + "=" * 70, file=sys.stderr)
    print("%s  (%s, %s)" % (endpoint, task, cfg.get("cell")), file=sys.stderr)
    print("=" * 70, file=sys.stderr)

    ids, smiles, y = load_external(ext_path)
    print("external measured compounds: %d" % len(ids), file=sys.stderr)

    # ---- fit the in-house panel on the same TDC split as stage 2 ------------
    split = load_tdc(endpoint, cfg, args.tdc_path)
    tr, te = split["train"], split["test"]
    trM, trK, trD, trOK = featurise(tr["Drug"].tolist())
    teM, teK, teD, teOK = featurise(te["Drug"].tolist())
    ytr = tr["Y"].to_numpy()[trOK]
    yte = te["Y"].to_numpy()[teOK]
    transform = cfg.get("transform")
    if transform == "log10":
        ytr, yte = (np.log10(np.clip(a, 0.01, None)) for a in (ytr, yte))
    feats_tr = {"morgan": trM[trOK], "maccs": trK[trOK], "desc": trD[trOK]}
    feats_te = {"morgan": teM[teOK], "maccs": teK[teOK], "desc": teD[teOK]}

    exM, exK, exD, exOK = featurise(smiles)
    feats_ex = {"morgan": exM, "maccs": exK, "desc": exD}

    preds, perf = {}, {}
    for mname, (est, feat) in build_models(task, args.seed).items():
        est.fit(feats_tr[feat], ytr)
        yhat_te = (est.predict(feats_te[feat]) if task == "regression"
                   else est.predict_proba(feats_te[feat])[:, 1])
        perf[mname] = evaluate(task, yte, yhat_te)
        print("  %-12s %s (TDC test)" % (mname, "  ".join(
            "%s=%.3f" % (k, v) for k, v in perf[mname].items())), file=sys.stderr)
        preds[mname] = (est.predict(feats_ex[feat]) if task == "regression"
                        else est.predict_proba(feats_ex[feat])[:, 1])

    if not args.skip_admet_ai:
        try:
            from admet_ai import ADMETModel
            print("  loading ADMET-AI ...", file=sys.stderr)
            out = ADMETModel().predict(smiles=smiles)
            if out.shape[0] != len(smiles):
                raise RuntimeError("ADMET-AI returned %d rows for %d inputs"
                                   % (out.shape[0], len(smiles)))
            if endpoint in out.columns:
                col = out[endpoint].to_numpy()
                if transform == "log10":
                    col = np.log10(np.clip(col, 0.01, None))
                preds["admet_ai"] = col
                print("  admet_ai: ok", file=sys.stderr)
            else:
                print("  admet_ai: no column %r" % endpoint, file=sys.stderr)
        except Exception as e:                       # noqa: BLE001
            print("  ADMET-AI unavailable (%s: %s)" % (type(e).__name__, e),
                  file=sys.stderr)

    model_names = list(preds)
    P = np.column_stack([preds[m] for m in model_names])

    # ---- R7 / R9: absolute error, panel median as primary -------------------
    AE = np.abs(P - y[:, None])
    panel_ae = np.median(AE, axis=1)

    # ---- domain position ---------------------------------------------------
    desc, fps, dom_ok = dp_domain(smiles)

    worst = prove_knn_equivalence(space, [f for f, k in zip(fps, dom_ok) if k])

    # R8: leave-one-out where the compound is itself in the reference set
    ref_keys = {r.inchikey: i for i, r in enumerate(space_records(space))}
    ext_keys = external_keys(smiles)
    n_self = 0
    sim = np.full(len(smiles), np.nan)
    ref_fps = space_fps(space)
    for i, fp in enumerate(fps):
        if fp is None:
            continue
        j = ref_keys.get(ext_keys[i])
        if j is not None:
            n_self += 1
            sim[i] = knn_mean(fp, ref_fps, skip=j)
        else:
            sim[i] = knn_mean(fp, ref_fps)
    print("  R8 self-matches excluded from their own kNN: %d" % n_self,
          file=sys.stderr)

    h = np.full(len(smiles), np.nan)
    good = np.asarray(dom_ok, dtype=bool)
    if good.any():
        h[good] = np.asarray(space.leverage(desc[good]), dtype=float)

    verdict = np.array(
        [space.verdict(float(a), float(b)) if np.isfinite(a) and np.isfinite(b)
         else "unknown" for a, b in zip(h, sim)], dtype=object)

    # endpoint frame
    ep_space = endpoint_domain_space(tr["Drug"].tolist())
    ep_verdict = np.full(len(smiles), "unknown", dtype=object)
    ep_h = np.full(len(smiles), np.nan)
    ep_sim = np.full(len(smiles), np.nan)
    if ep_space is not None:
        ep_h[good] = np.asarray(ep_space.leverage(desc[good]), dtype=float)
        ep_fps = space_fps(ep_space)
        for i, fp in enumerate(fps):
            if fp is not None:
                ep_sim[i] = knn_mean(fp, ep_fps)
        ep_verdict = np.array(
            [ep_space.verdict(float(a), float(b))
             if np.isfinite(a) and np.isfinite(b) else "unknown"
             for a, b in zip(ep_h, ep_sim)], dtype=object)

    usable = np.isfinite(panel_ae) & (verdict != "unknown")
    print("  usable compounds: %d of %d" % (int(usable.sum()), len(ids)),
          file=sys.stderr)

    # ---- the registered test ----------------------------------------------
    primary = ratio_with_ci(panel_ae[usable], verdict[usable], rng)
    print("\n  PRIMARY (panel median AE, DrugBank verdict bins)", file=sys.stderr)
    if primary.get("ratio") is None:
        print("    %s" % primary.get("note"), file=sys.stderr)
    else:
        print("    inside %.4f (n=%d)   edge %s   outside %.4f (n=%d)"
              % (primary["median_inside"], primary["n_inside"],
                 ("%.4f" % primary["median_edge"]) if primary["median_edge"] else "n/a",
                 primary["median_outside"], primary["n_outside"]), file=sys.stderr)
        print("    ratio = %.3f   95%% CI [%.3f, %.3f]   excludes 1.0: %s"
              % (primary["ratio"], primary["ci95"][0], primary["ci95"][1],
                 primary["ci_excludes_1"]), file=sys.stderr)

    secondary = {
        "endpoint_frame": ratio_with_ci(panel_ae[usable], ep_verdict[usable], rng),
        "similarity_tertiles": ratio_with_ci(
            panel_ae[usable], tertile_bins(sim[usable], invert=True), rng),
        "leverage_tertiles": ratio_with_ci(
            panel_ae[usable], tertile_bins(h[usable], invert=False), rng),
    }
    print("\n  SECONDARY", file=sys.stderr)
    for name, res in secondary.items():
        if res.get("ratio") is None:
            print("    %-22s %s" % (name, res.get("note")), file=sys.stderr)
        else:
            print("    %-22s ratio %.3f  CI [%.3f, %.3f]"
                  % (name, res["ratio"], res["ci95"][0], res["ci95"][1]),
                  file=sys.stderr)

    per_model = {}
    for j, m in enumerate(model_names):
        per_model[m] = ratio_with_ci(AE[usable, j], verdict[usable], rng)
    print("\n  PER MODEL (panel median is primary; these are reported, not "
          "selected from)", file=sys.stderr)
    for m, res in per_model.items():
        if res.get("ratio") is None:
            print("    %-12s %s" % (m, res.get("note")), file=sys.stderr)
        else:
            print("    %-12s ratio %.3f  CI [%.3f, %.3f]"
                  % (m, res["ratio"], res["ci95"][0], res["ci95"][1]),
                  file=sys.stderr)

    # ---- per compound output ----------------------------------------------
    out_csv = args.results / ("h3_errors_%s.csv" % endpoint)
    with out_csv.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["external_id", "smiles", "measured",
                    *["pred_%s" % m for m in model_names],
                    *["ae_%s" % m for m in model_names],
                    "panel_median_ae", "h_drugbank", "knn_sim_drugbank",
                    "verdict_drugbank", "h_endpoint", "knn_sim_endpoint",
                    "verdict_endpoint"])
        for i in range(len(ids)):
            if not usable[i]:
                continue
            w.writerow([ids[i], smiles[i], "%.6f" % y[i],
                        *["%.6f" % P[i, j] for j in range(P.shape[1])],
                        *["%.6f" % AE[i, j] for j in range(P.shape[1])],
                        "%.6f" % panel_ae[i], "%.8f" % h[i], "%.4f" % sim[i],
                        verdict[i],
                        "%.8f" % ep_h[i] if np.isfinite(ep_h[i]) else "",
                        "%.4f" % ep_sim[i] if np.isfinite(ep_sim[i]) else "",
                        ep_verdict[i]])
    print("\n  wrote %s" % out_csv, file=sys.stderr)

    return {
        "task": task, "cell": cfg.get("cell"), "units": cfg.get("units"),
        "external_file": str(ext_path),
        "n_external": len(ids), "n_usable": int(usable.sum()),
        "n_self_matches_loo": n_self,
        "models": model_names,
        "tdc_test_performance": perf,
        "C6_knn_max_diff": worst,
        "primary": primary,
        "secondary": secondary,
        "per_model": per_model,
    }, (panel_ae, verdict, usable, model_names)


def dp_domain(smiles):
    """Protocol descriptors and domain fingerprints, via domain_pipeline."""
    desc = np.zeros((len(smiles), len(dp.DESCRIPTORS)), dtype=np.float64)
    fps = [None] * len(smiles)
    ok = np.zeros(len(smiles), dtype=bool)
    for i, smi in enumerate(smiles):
        mol, _why, _ch = dp.standardise(smi)
        if mol is None:
            continue
        desc[i] = dp.descriptors(mol)
        fps[i] = dp._FPGEN.GetFingerprint(mol)
        ok[i] = True
    return desc, fps, ok


def external_keys(smiles):
    keys = []
    for smi in smiles:
        mol, key, _ch = dp.standardise(smi)
        keys.append(key if mol is not None else None)
    return keys


# ----------------------------------------------------------------------------

def figure3(panels, out_base):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n = len(panels)
    fig, axes = plt.subplots(1, n, figsize=(5.2 * n, 4.2), squeeze=False)
    order = ["inside", "edge", "outside"]

    for ax, (endpoint, (ae, verdict, usable, _m)) in zip(axes[0], panels.items()):
        pairs = [(b, ae[usable][verdict[usable] == b]) for b in order]
        pairs = [(b, d) for b, d in pairs if len(d)]
        data = [d for _b, d in pairs]
        labels = ["%s\nn=%d" % (b, len(d)) for b, d in pairs]

        # matplotlib renamed boxplot's `labels` to `tick_labels` in 3.9.
        try:
            ax.boxplot(data, tick_labels=labels, showfliers=False,
                       widths=0.55, medianprops={"linewidth": 2})
        except TypeError:
            ax.boxplot(data, labels=labels, showfliers=False,
                       widths=0.55, medianprops={"linewidth": 2})

        # one colour for every median marker: three colours would imply
        # three categories, and the bins are one ordered variable
        for i, d in enumerate(data, start=1):
            ax.scatter([i], [np.median(d)], zorder=3, s=20, color="#1f77b4")
        ax.set_title(endpoint, fontsize=11)
        ax.set_ylabel("absolute error (panel median)")
        ax.set_xlabel("applicability domain, DrugBank reference")
        ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig("%s.%s" % (out_base, ext), dpi=200)
    plt.close(fig)
    print("wrote %s.png / .pdf" % out_base, file=sys.stderr)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--reference", type=Path,
                    default=Path("results/reference_domain.csv"))
    ap.add_argument("--processed", type=Path, default=Path("data/processed"))
    ap.add_argument("--results", type=Path, default=Path("results"))
    ap.add_argument("--tdc-path", type=Path, default=Path("data/raw/tdc"))
    ap.add_argument("--calibration", type=Path,
                    default=Path("results/calibration.json"))
    ap.add_argument("--seed", type=int, default=20261130,
                    help="model seed; must match run_predictors.py")
    ap.add_argument("--skip-admet-ai", action="store_true")
    ap.add_argument("--only", action="append", default=[])
    args = ap.parse_args()

    args.results.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(BOOT_SEED)

    available = {}
    for endpoint in ENDPOINTS:
        p = args.processed / ("external_%s.csv" % endpoint)
        if p.exists():
            available[endpoint] = p
    if args.only:
        available = {k: v for k, v in available.items() if k in args.only}
    if not available:
        sys.exit("no external_*.csv found in %s -- run prepare_external.py first"
                 % args.processed)

    print("endpoints with external measured data: %s"
          % ", ".join(sorted(available)), file=sys.stderr)
    print("absent from H3: %s"
          % ", ".join(sorted(set(ENDPOINTS) - set(available))), file=sys.stderr)

    print("\nrebuilding the DrugBank reference space ...", file=sys.stderr)
    space, n_in = load_reference_space(args.reference)
    print("  %d compounds in, %d records after de-duplication"
          % (n_in, space.n), file=sys.stderr)
    cal = check_calibration(space, args.calibration)

    results, panels = {}, {}
    for endpoint in sorted(available):
        res, panel = run_endpoint(endpoint, ENDPOINTS[endpoint],
                                   available[endpoint], space, args, rng)
        results[endpoint] = res
        panels[endpoint] = panel

    # ---- registered decision ----------------------------------------------
    tested = [e for e, r in results.items() if r["primary"].get("ratio") is not None]
    passing = [e for e in tested
               if results[e]["primary"]["ratio"] >= RATIO_SUPPORTED
               and results[e]["primary"]["ci_excludes_1"]]
    ci_includes_1 = [e for e in tested
                     if not results[e]["primary"]["ci_excludes_1"]]

    if tested and len(passing) >= (len(tested) + 1) // 2:
        decision = "supported"
    elif tested and len(ci_includes_1) > len(tested) / 2:
        decision = "refuted"
    else:
        decision = "reported_per_endpoint_no_pooled_claim"

    print("\n" + "=" * 70, file=sys.stderr)
    print("H3 decision (protocol section 9)", file=sys.stderr)
    print("=" * 70, file=sys.stderr)
    for e in sorted(tested):
        p = results[e]["primary"]
        print("  %-22s ratio %.3f  CI [%.3f, %.3f]  n_in=%d n_out=%d"
              % (e, p["ratio"], p["ci95"][0], p["ci95"][1],
                 p["n_inside"], p["n_outside"]), file=sys.stderr)
    print("\n  endpoints tested: %d   clearing ratio>=%.1f with CI excluding 1.0: %d"
          % (len(tested), RATIO_SUPPORTED, len(passing)), file=sys.stderr)
    print("  VERDICT: %s" % decision.upper(), file=sys.stderr)
    print("\n  Disclosed: the rule's \"at least half the endpoints\" was written\n"
          "  for a panel. With %d endpoints tested, %d suffices, so read the\n"
          "  verdict beside the per-endpoint ratios above."
          % (len(tested), (len(tested) + 1) // 2), file=sys.stderr)
    print("=" * 70, file=sys.stderr)

    payload = {
        "generated": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "model_seed": args.seed,
        "bootstrap": {"n": N_BOOT, "seed": BOOT_SEED, "interval": "percentile 95"},
        "rules": {
            "R7": "classification AE = |y - p|",
            "R8": "leave-one-out kNN for reference self-matches, "
                  "verified against ReferenceSpace.knn_sim (check C6)",
            "R9": "primary error = panel median absolute error",
            "R10": "primary bins = protocol three-way verdict, DrugBank frame",
        },
        "reference_space": {"n_records": space.n, **cal},
        "decision": decision,
        "endpoints_tested": tested,
        "endpoints_passing": passing,
        "disclosed_gap": ("section 9's 'at least half the endpoints' was "
                          "written for a panel; %d endpoints were available, "
                          "so %d passing satisfies it. Rule applied as "
                          "written; per-endpoint ratios reported."
                          % (len(tested), (len(tested) + 1) // 2)),
        "results": results,
    }
    out = args.results / "h3_results.json"
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print("\nwrote %s" % out, file=sys.stderr)

    if panels:
        figure3(panels, str(args.results / "figure3_error_by_domain"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
