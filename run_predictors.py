#!/usr/bin/env python3
"""
run_predictors.py -- stage 2: run the predictor panel and compute disagreement.

Pilot mode by default: two endpoints, a sample of query compounds, enough to
answer the protocol's second gate (does disagreement track domain position?)
before committing to the full run.

The panel
---------
Four predictors with deliberately different inductive biases, because models
that differ in how they generalise are the ones that diverge where there is no
training data -- which is exactly what H2 asks about.

    rf_morgan    random forest on Morgan fingerprints (r=2, 2048 bits)
    hgb_desc     histogram gradient boosting on RDKit descriptors
    et_maccs     extra trees on MACCS structural keys (167 bits)
    admet_ai     Chemprop-RDKit graph neural network (published, pre-trained)

The first three are trained here on the TDC scaffold split, seed 1, the same
benchmark split ADMET-AI was trained against.

HONEST LIMITATION, which must appear in the paper: all four panel members draw
on TDC data, so they are not independent. Shared training data inflates
agreement, which means measured disagreement UNDERSTATES true uncertainty. The
predictor correlation matrix is written to the summary so a reader can see how
independent the panel really is. Disagreement here is a lower bound on error,
never an estimate of it.

Usage
-----
    python3 run_predictors.py \
        --reference results/reference_domain.csv \
        --query     results/imppat_domain.csv \
        --sample 3000 --seed 20261130 \
        --out results/predictions/

    # full run, every query compound
    python3 run_predictors.py ... --sample 0

Outputs
-------
    predictions_<endpoint>.csv   per compound: every model's prediction,
                                 disagreement, and disagreement ratio
    panel_summary.json           model performance, check C5, predictor
                                 correlations, versions, seeds
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

# The eight endpoints fixed in Appendix C of the protocol before the full run.
# A 2x2 of task type against training-set size, with each cell deliberately
# mixing a physicochemical/PK endpoint and a toxicological one so that
# intrinsic difficulty is not confounded with the cell.
ENDPOINTS = {
    # regression, data-rich
    "Solubility_AqSolDB": {"tdc_class": "ADME", "task": "regression",
                           "units": "log mol/L", "cell": "regression/rich"},
    "LD50_Zhu": {"tdc_class": "Tox", "task": "regression",
                 "units": "log(1/(mol/kg))", "cell": "regression/rich"},
    # regression, data-poor
    "Caco2_Wang": {"tdc_class": "ADME", "task": "regression",
                   "units": "log cm/s", "cell": "regression/poor"},
    # TDC gives half-life in raw hours, spanning orders of magnitude. Modelled
    # untransformed, a handful of long-half-life drugs dominate the squared
    # error and every model scores a negative R^2. The target and ADMET-AI's
    # predictions are both log10-transformed so the panel shares one scale and
    # disagreement is measured where the quantity is actually distributed.
    "Half_Life_Obach": {"tdc_class": "ADME", "task": "regression",
                        "units": "log10 hours", "cell": "regression/poor",
                        "transform": "log10"},
    # classification, data-rich
    "CYP3A4_Veith": {"tdc_class": "ADME", "task": "classification",
                     "units": "probability of inhibition", "cell": "classification/rich"},
    "AMES": {"tdc_class": "Tox", "task": "classification",
             "units": "probability of mutagenicity", "cell": "classification/rich"},
    # classification, data-poor
    "hERG": {"tdc_class": "Tox", "task": "classification",
             "units": "probability of blockade", "cell": "classification/poor"},
    "DILI": {"tdc_class": "Tox", "task": "classification",
             "units": "probability of liver injury", "cell": "classification/poor"},
}

TDC_SPLIT = {"method": "scaffold", "seed": 1}

DESCRIPTOR_NAMES = [
    "MolWt", "MolLogP", "TPSA", "NumHDonors", "NumHAcceptors",
    "NumRotatableBonds", "RingCount", "NumAromaticRings", "FractionCSP3",
    "HeavyAtomCount", "NHOHCount", "NOCount", "NumSaturatedRings",
    "NumAliphaticRings", "BertzCT", "BalabanJ", "HallKierAlpha", "Kappa1",
    "Kappa2", "Chi0v", "Chi1v", "LabuteASA",
]


# ----------------------------------------------------------------------------
# Featurisation
# ----------------------------------------------------------------------------

# ----------------------------------------------------------------------------
# Endpoint-specific applicability domain
#
# Appendix B found that the DrugBank-referenced domain does not describe a
# model trained on 458 compounds: the hERG panel was uncertain about every
# compound, so there was no contrast for H2 to detect. The amendment adds a
# second domain measured against each endpoint's OWN training set -- is a model
# uncertain about compounds unlike what IT was trained on?
#
# Imported from domain_pipeline so the mathematics is identical to stage 1:
# one definition of leverage, one of similarity, one calibration rule.
# ----------------------------------------------------------------------------

def _domain_module():
    import domain_pipeline as dp
    return dp


def domain_features(smiles: list[str]):
    """Six protocol descriptors and the domain fingerprint, per compound."""
    dp = _domain_module()
    desc = np.zeros((len(smiles), len(dp.DESCRIPTORS)), dtype=np.float64)
    fps: list = [None] * len(smiles)
    ok = np.zeros(len(smiles), dtype=bool)
    for i, smi in enumerate(smiles):
        mol, _why, _ch = dp.standardise(smi)
        if mol is None:
            continue
        desc[i] = dp.descriptors(mol)
        fps[i] = dp._FPGEN.GetFingerprint(mol)
        ok[i] = True
    return desc, fps, ok


def endpoint_domain_space(train_smiles: list[str]):
    """Build a ReferenceSpace from an endpoint's own TDC training compounds."""
    dp = _domain_module()
    recs, seen = [], set()
    for i, smi in enumerate(train_smiles):
        mol, key, _ch = dp.standardise(smi)
        if mol is None or key in seen:
            continue
        seen.add(key)
        recs.append(dp.Record(ident=f"tdc_{i}", smiles_in=smi,
                              smiles_std=smi, inchikey=key,
                              desc=dp.descriptors(mol),
                              fp=dp._FPGEN.GetFingerprint(mol)))
    if len(recs) <= len(dp.DESCRIPTORS) + 1:
        return None
    return dp.ReferenceSpace(recs)


def _rdkit():
    from rdkit import Chem, RDLogger
    from rdkit.Chem import Descriptors, MACCSkeys, rdFingerprintGenerator
    RDLogger.DisableLog("rdApp.*")
    return Chem, Descriptors, MACCSkeys, rdFingerprintGenerator


def featurise(smiles: list[str]):
    """Return (morgan, maccs, descriptors, ok_mask) for a list of SMILES."""
    Chem, Descriptors, MACCSkeys, rdfg = _rdkit()
    gen = rdfg.GetMorganGenerator(radius=2, fpSize=2048, includeChirality=False)
    desc_fns = {n: f for n, f in Descriptors.descList if n in set(DESCRIPTOR_NAMES)}
    order = [n for n in DESCRIPTOR_NAMES if n in desc_fns]

    morgan = np.zeros((len(smiles), 2048), dtype=np.uint8)
    maccs = np.zeros((len(smiles), 167), dtype=np.uint8)
    desc = np.zeros((len(smiles), len(order)), dtype=np.float64)
    ok = np.zeros(len(smiles), dtype=bool)

    for i, smi in enumerate(smiles):
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            continue
        try:
            fp = gen.GetFingerprint(mol)
            for b in fp.GetOnBits():
                morgan[i, b] = 1
            mk = MACCSkeys.GenMACCSKeys(mol)
            for b in mk.GetOnBits():
                maccs[i, b] = 1
            desc[i] = [desc_fns[n](mol) for n in order]
            ok[i] = True
        except Exception:
            continue

    desc = np.nan_to_num(desc, nan=0.0, posinf=0.0, neginf=0.0)
    return morgan, maccs, desc, ok


# ----------------------------------------------------------------------------
# The three in-house models
# ----------------------------------------------------------------------------

def build_models(task: str, seed: int):
    from sklearn.ensemble import (ExtraTreesClassifier, ExtraTreesRegressor,
                                  HistGradientBoostingClassifier,
                                  HistGradientBoostingRegressor,
                                  RandomForestClassifier, RandomForestRegressor)
    reg = task == "regression"
    return {
        "rf_morgan": (
            (RandomForestRegressor if reg else RandomForestClassifier)(
                n_estimators=300, n_jobs=-1, random_state=seed, min_samples_leaf=2),
            "morgan"),
        "hgb_desc": (
            (HistGradientBoostingRegressor if reg else HistGradientBoostingClassifier)(
                max_iter=300, random_state=seed),
            "desc"),
        "et_maccs": (
            (ExtraTreesRegressor if reg else ExtraTreesClassifier)(
                n_estimators=400, n_jobs=-1, random_state=seed, min_samples_leaf=2),
            "maccs"),
    }


def evaluate(task: str, y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    from sklearn.metrics import (average_precision_score, mean_absolute_error,
                                 r2_score, roc_auc_score)
    if task == "regression":
        return {"r2": float(r2_score(y_true, y_pred)),
                "mae": float(mean_absolute_error(y_true, y_pred)),
                "rmse": float(np.sqrt(np.mean((y_true - y_pred) ** 2)))}
    return {"auroc": float(roc_auc_score(y_true, y_pred)),
            "auprc": float(average_precision_score(y_true, y_pred))}


# ----------------------------------------------------------------------------

def load_tdc(endpoint: str, cfg: dict, path: Path):
    from tdc.single_pred import ADME, Tox
    cls = {"ADME": ADME, "Tox": Tox}[cfg["tdc_class"]]
    data = cls(name=endpoint, path=str(path))
    return data.get_split(method=TDC_SPLIT["method"], seed=TDC_SPLIT["seed"])


def load_domain_smiles(path: Path):
    ids, smiles = [], []
    with path.open(newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            ids.append(row["id"])
            smiles.append(row["smiles_std"])
    return ids, smiles


def disagreement(task: str, preds: np.ndarray) -> dict[str, np.ndarray]:
    """preds: (n_compounds, n_models). Protocol section 7."""
    out = {
        "disagreement_sd": preds.std(axis=1, ddof=1),
        "disagreement_range": preds.max(axis=1) - preds.min(axis=1),
    }
    if task == "classification":
        votes = (preds >= 0.5).mean(axis=1)
        p = np.clip(votes, 1e-12, 1 - 1e-12)
        out["vote_entropy"] = -(p * np.log(p) + (1 - p) * np.log(1 - p)) / np.log(2)
    return out


# ----------------------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--reference", type=Path, default=Path("results/reference_domain.csv"))
    ap.add_argument("--query", type=Path, action="append", default=[])
    ap.add_argument("--tdc-path", type=Path, default=Path("data/raw/tdc"))
    ap.add_argument("--out", type=Path, default=Path("results/predictions"))
    ap.add_argument("--sample", type=int, default=3000,
                    help="query compounds to sample; 0 means all")
    ap.add_argument("--seed", type=int, default=20261130)
    ap.add_argument("--skip-admet-ai", action="store_true",
                    help="run only the three in-house models")
    ap.add_argument("--skip-endpoint-domain", action="store_true",
                    help="omit the per-endpoint applicability domain (faster)")
    ap.add_argument("--only", action="append", default=[],
                    help="restrict to named endpoints; repeatable")
    args = ap.parse_args()

    if not args.query:
        args.query = [Path("results/imppat_domain.csv")]
    args.out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    # ---- assemble the compound set -----------------------------------------
    sets: list[tuple[str, list[str], list[str]]] = []
    rid, rsmi = load_domain_smiles(args.reference)
    sets.append(("reference", rid, rsmi))
    print(f"reference  {len(rid):,} compounds", file=sys.stderr)

    for q in args.query:
        qid, qsmi = load_domain_smiles(q)
        name = q.name.replace("_domain.csv", "")
        if args.sample and args.sample < len(qid):
            pick = rng.choice(len(qid), args.sample, replace=False)
            pick.sort()
            qid = [qid[i] for i in pick]
            qsmi = [qsmi[i] for i in pick]
            print(f"{name}  sampled {len(qid):,} of {len(pick):,} (seed {args.seed})",
                  file=sys.stderr)
        else:
            print(f"{name}  {len(qid):,} compounds (all)", file=sys.stderr)
        sets.append((name, qid, qsmi))

    all_ids = [i for _, ids, _ in sets for i in ids]
    all_smi = [s for _, _, smi in sets for s in smi]
    all_set = [n for n, ids, _ in sets for n in [n] * len(ids)]

    print(f"\nfeaturising {len(all_smi):,} compounds ...", file=sys.stderr)
    X = {}
    X["morgan"], X["maccs"], X["desc"], ok = featurise(all_smi)
    print(f"  {int(ok.sum()):,} featurised, {int((~ok).sum()):,} failed", file=sys.stderr)

    dom_desc = dom_fps = None
    if not args.skip_endpoint_domain:
        print("computing domain descriptors and fingerprints ...", file=sys.stderr)
        dom_desc, dom_fps, dom_ok = domain_features(all_smi)
        print(f"  {int(dom_ok.sum()):,} ready", file=sys.stderr)

    # ---- ADMET-AI ----------------------------------------------------------
    admet_preds = None
    if not args.skip_admet_ai:
        try:
            from admet_ai import ADMETModel
            print("\nloading ADMET-AI ...", file=sys.stderr)
            model = ADMETModel()
            print(f"predicting {len(all_smi):,} compounds (slow on CPU) ...", file=sys.stderr)
            admet_preds = model.predict(smiles=all_smi)
            # predict() returns one row per input, in input order, indexed by
            # SMILES. Duplicate SMILES make the index non-unique, so alignment
            # relies on order -- assert it rather than trust it.
            if admet_preds.shape[0] != len(all_smi):
                raise RuntimeError(
                    f"ADMET-AI returned {admet_preds.shape[0]} rows for "
                    f"{len(all_smi)} inputs; cannot align by position")
            print(f"  returned {admet_preds.shape[0]:,} rows, "
                  f"{admet_preds.shape[1]} endpoints", file=sys.stderr)
        except Exception as e:
            print(f"\nADMET-AI unavailable ({type(e).__name__}: {e})", file=sys.stderr)
            print("continuing with the three in-house models; the panel is weaker.",
                  file=sys.stderr)

    summary: dict = {
        "generated": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "seed": args.seed,
        "sample": args.sample,
        "tdc_split": TDC_SPLIT,
        "endpoints": {},
        "panel_note": ("All panel members draw on TDC data and are therefore not "
                       "independent. Measured disagreement understates true "
                       "uncertainty and is a lower bound on error."),
    }

    # ---- per endpoint ------------------------------------------------------
    chosen = {k: v for k, v in ENDPOINTS.items()
              if not args.only or k in args.only}
    if args.only and not chosen:
        sys.exit(f"--only matched nothing; available: {list(ENDPOINTS)}")

    for endpoint, cfg in chosen.items():
        task = cfg["task"]
        print(f"\n{'=' * 70}\n{endpoint}  ({task})\n{'=' * 70}", file=sys.stderr)

        split = load_tdc(endpoint, cfg, args.tdc_path)
        tr, te = split["train"], split["test"]
        print(f"TDC split: train {len(tr):,}  test {len(te):,}", file=sys.stderr)

        trM, trK, trD, trOK = featurise(tr["Drug"].tolist())
        teM, teK, teD, teOK = featurise(te["Drug"].tolist())
        ytr = tr["Y"].to_numpy()[trOK]
        yte = te["Y"].to_numpy()[teOK]
        transform = cfg.get("transform")
        if transform == "log10":
            ytr, yte = (np.log10(np.clip(a, 0.01, None)) for a in (ytr, yte))
            print(f"target log10-transformed ({cfg['units']})", file=sys.stderr)
        feats_tr = {"morgan": trM[trOK], "maccs": trK[trOK], "desc": trD[trOK]}
        feats_te = {"morgan": teM[teOK], "maccs": teK[teOK], "desc": teD[teOK]}

        cols: dict[str, np.ndarray] = {}
        perf: dict[str, dict] = {}

        for mname, (est, feat) in build_models(task, args.seed).items():
            est.fit(feats_tr[feat], ytr)
            yhat = (est.predict(feats_te[feat]) if task == "regression"
                    else est.predict_proba(feats_te[feat])[:, 1])
            perf[mname] = evaluate(task, yte, yhat)
            print(f"  {mname:<12} " + "  ".join(f"{k}={v:.3f}" for k, v in perf[mname].items()),
                  file=sys.stderr)
            cols[mname] = (est.predict(X[feat]) if task == "regression"
                           else est.predict_proba(X[feat])[:, 1])

        if admet_preds is not None and endpoint in admet_preds.columns:
            col = admet_preds[endpoint].to_numpy()
            if transform == "log10":
                # Must match the in-house models' scale, or the spread across
                # the panel is a unit mismatch rather than a disagreement.
                col = np.log10(np.clip(col, 0.01, None))
            cols["admet_ai"] = col
            perf["admet_ai"] = {"note": "pre-trained; not evaluated here"}
        elif admet_preds is not None:
            print(f"  admet_ai: no column named {endpoint!r}; "
                  f"available e.g. {list(admet_preds.columns)[:5]}", file=sys.stderr)

        model_names = list(cols.keys())
        P = np.column_stack([cols[m] for m in model_names])
        P[~ok] = np.nan

        dis = disagreement(task, P)

        # Ratio to the reference set's own median disagreement (section 7),
        # so the number reads as "this panel disagrees N times as much about
        # this compound as it typically does about an approved drug".
        is_ref = np.array([s == "reference" for s in all_set])
        ref_med = float(np.nanmedian(dis["disagreement_sd"][is_ref]))
        ratio = dis["disagreement_sd"] / ref_med if ref_med > 0 else np.full(len(P), np.nan)

        # ---- check C5: no predictor may be near-constant -------------------
        label_sd = float(np.std(ytr, ddof=1))
        c5 = {}
        for j, m in enumerate(model_names):
            psd = float(np.nanstd(P[:, j], ddof=1))
            c5[m] = {"prediction_sd": psd, "training_label_sd": label_sd,
                     "ratio": psd / label_sd if label_sd else None,
                     "pass": bool(label_sd and psd / label_sd >= 0.10)}
        failed = [m for m, v in c5.items() if not v["pass"]]
        print(f"  C5 predictor variance: "
              f"{'PASS' if not failed else 'FAIL ' + ','.join(failed)}", file=sys.stderr)

        # ---- predictor correlation (section 7 honesty requirement) ---------
        good = ~np.isnan(P).any(axis=1)
        corr = np.corrcoef(P[good].T) if good.sum() > 2 and P.shape[1] > 1 else np.array([[1.0]])

        # ---- domain measured against THIS endpoint's training set ----------
        ep_dom = None
        if dom_desc is not None:
            space = endpoint_domain_space(tr["Drug"].tolist())
            if space is None:
                print("  endpoint domain: too few training compounds", file=sys.stderr)
            else:
                eh = space.leverage(dom_desc)
                esim = space.knn_sim(dom_fps)
                ever = np.array([space.verdict(float(a), float(b))
                                 for a, b in zip(eh, esim)], dtype=object)
                mean_h = float(space.ref_h.mean())
                expect = len(space.mean) / space.n
                ep_dom = {"h": eh, "sim": esim, "verdict": ever,
                          "hstar": space.hstar, "sim_star": space.sim_star,
                          "n_train_space": space.n,
                          "C1_mean_h": mean_h, "C1_expected": expect,
                          "C1_pass": bool(abs(mean_h - expect) / expect < 1e-6)}
                frac_out = float((ever == "outside").mean())
                print(f"  endpoint domain: n={space.n:,}  h*={space.hstar:.6f}  "
                      f"sim*={space.sim_star:.4f}  {frac_out:.1%} outside  "
                      f"C1 {'PASS' if ep_dom['C1_pass'] else 'FAIL'}", file=sys.stderr)

        out_csv = args.out / f"predictions_{endpoint}.csv"
        with out_csv.open("w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            extra = ["vote_entropy"] if task == "classification" else []
            ep_cols = (["h_endpoint", "h_over_hstar_endpoint",
                        "knn_sim_endpoint", "verdict_endpoint"] if ep_dom else [])
            w.writerow(["id", "set", *[f"pred_{m}" for m in model_names],
                        "disagreement_sd", "disagreement_range",
                        *extra, "disagreement_ratio", *ep_cols])
            for i in range(len(all_ids)):
                if not ok[i]:
                    continue
                ep_vals = ([f"{ep_dom['h'][i]:.8f}",
                            f"{ep_dom['h'][i] / ep_dom['hstar']:.4f}",
                            f"{ep_dom['sim'][i]:.4f}",
                            ep_dom["verdict"][i]] if ep_dom else [])
                w.writerow([
                    all_ids[i], all_set[i],
                    *[f"{P[i, j]:.6f}" for j in range(P.shape[1])],
                    f"{dis['disagreement_sd'][i]:.6f}",
                    f"{dis['disagreement_range'][i]:.6f}",
                    *([f"{dis['vote_entropy'][i]:.6f}"] if extra else []),
                    f"{ratio[i]:.4f}", *ep_vals,
                ])
        print(f"  wrote {out_csv}", file=sys.stderr)

        summary["endpoints"][endpoint] = {
            "task": task,
            "cell": cfg.get("cell"),
            "units": cfg["units"],
            "transform": transform,
            "endpoint_domain": ({k: v for k, v in ep_dom.items()
                                 if k not in ("h", "sim", "verdict")}
                                if ep_dom else None),
            "models": model_names,
            "tdc_train_n": int(trOK.sum()),
            "tdc_test_n": int(teOK.sum()),
            "test_performance": perf,
            "reference_median_disagreement": ref_med,
            "check_C5": c5,
            "predictor_correlation": {"models": model_names,
                                      "matrix": corr.round(4).tolist()},
        }

    (args.out / "panel_summary.json").write_text(json.dumps(summary, indent=2),
                                                 encoding="utf-8")
    print(f"\nwrote {args.out / 'panel_summary.json'}", file=sys.stderr)
    print("\nnext: analyse_h2.py to test whether disagreement tracks domain position",
          file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
