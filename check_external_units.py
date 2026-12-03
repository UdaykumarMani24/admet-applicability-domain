#!/usr/bin/env python3
"""
check_external_units.py -- settle the unit question before building H3.

PharmaBench's water-solubility values have median +4.11 and run -9.22 to
+10.14. TDC's Solubility_AqSolDB is log10(mol/L), median near -3. Those
are not the same scale, and an error metric computed across them would be
meaningless.

This script does not guess. It finds the compounds present in BOTH sets
(same InChIKey first block), and compares their values directly:

  slope ~ +1, r ~ +1   same scale, no transform needed
  slope ~ -1, r ~ -1   PharmaBench is the negated log, flip the sign
  anything else        the two sets are not measuring the same quantity,
                       and the endpoint cannot be used for H3

Those overlapping compounds are the ones the leakage filter deletes, so
calibrating on them costs nothing and contaminates nothing: none of them
survive into the H3 test set.

For AMES it reports the label agreement rate on the overlap instead.
Agreement near 1.0 means the polarity matches; near 0.0 means the labels
are inverted; near 0.5 means they are not the same assay call.

It also reports the size of the overlap, which previews how hard the
leakage filter will cut.

Writes nothing except results/external_units_check.json. Reads nothing
from the H2 results. Pure ASCII.

Usage:
  python3 check_external_units.py
  python3 check_external_units.py --only Solubility_AqSolDB
"""

import argparse
import json
import os
import sys
from collections import defaultdict

import pandas as pd

from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")

from prepare_external import (
    ENDPOINTS,
    inchikey_block,
    resolve_standardiser,
    sniff_delimiter,
    standardise_one,
)

PAIRS = {
    "Solubility_AqSolDB": {
        "file": "data/raw/pharmabench/data/final_datasets/water_sol_reg_final_data.csv",
        "smiles_column": "Smiles_unify",
        "value_column": "value",
    },
    "AMES": {
        "file": "data/raw/pharmabench/data/final_datasets/ames_cls_final_data.csv",
        "smiles_column": "Smiles_unify",
        "value_column": "value",
    },
}


def keyed_values(smiles_iter, value_iter, std_fn, task):
    """InChYKey first block -> list of values, standardised the same way
    as everything else in this project."""
    out = defaultdict(list)
    n_bad = 0
    for smi, val in zip(smiles_iter, value_iter):
        if not isinstance(smi, str) or not smi.strip():
            n_bad += 1
            continue
        try:
            value = float(val)
        except (TypeError, ValueError):
            n_bad += 1
            continue
        if value != value:
            n_bad += 1
            continue
        mol, _reason = standardise_one(std_fn, smi)
        if mol is None:
            n_bad += 1
            continue
        blk, _full = inchikey_block(mol)
        if blk is None:
            n_bad += 1
            continue
        out[blk].append(value)
    return out, n_bad


def load_tdc(endpoint, tdc_dir):
    spec = ENDPOINTS[endpoint]
    if spec["tdc_class"] == "ADME":
        from tdc.single_pred import ADME as Loader
    else:
        from tdc.single_pred import Tox as Loader
    data = Loader(name=endpoint, path=tdc_dir)
    return data.get_data()


def ols_slope(xs, ys):
    n = len(xs)
    mx = sum(xs) / n
    my = sum(ys) / n
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    sxx = sum((x - mx) ** 2 for x in xs)
    return sxy / sxx if sxx else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tdc-dir", default="data/raw/tdc")
    ap.add_argument("--results", default="results")
    ap.add_argument("--only", action="append")
    args = ap.parse_args()

    std_fn = resolve_standardiser()
    wanted = args.only or sorted(PAIRS)
    report = {}

    for endpoint in wanted:
        if endpoint not in PAIRS:
            sys.exit("no pair defined for %s" % endpoint)
        cfg = PAIRS[endpoint]
        task = ENDPOINTS[endpoint]["task"]

        print("\n" + "=" * 70)
        print("%s  (%s)" % (endpoint, task))
        print("=" * 70)

        if not os.path.exists(cfg["file"]):
            sys.exit("missing %s" % cfg["file"])

        ext = pd.read_csv(cfg["file"], sep=sniff_delimiter(cfg["file"]),
                          low_memory=False)
        if "property" in ext.columns:
            props = sorted(set(str(p) for p in ext["property"].dropna()))
            print("  external 'property' column values: %s"
                  % ", ".join(props[:8]) + (" ..." if len(props) > 8 else ""))

        ext_keys, ext_bad = keyed_values(ext[cfg["smiles_column"]],
                                         ext[cfg["value_column"]],
                                         std_fn, task)
        print("  external: %d rows -> %d compounds (%d unusable)"
              % (len(ext), len(ext_keys), ext_bad))

        tdc = load_tdc(endpoint, args.tdc_dir)
        tdc_keys, tdc_bad = keyed_values(tdc["Drug"], tdc["Y"], std_fn, task)
        print("  TDC:      %d rows -> %d compounds (%d unusable)"
              % (len(tdc), len(tdc_keys), tdc_bad))

        shared = sorted(set(ext_keys) & set(tdc_keys))
        print("  overlap:  %d compounds  (%.1f%% of the external set)"
              % (len(shared), 100.0 * len(shared) / max(1, len(ext_keys))))
        print("  external compounds NOT in TDC: %d  <- the H3 ceiling"
              % (len(ext_keys) - len(shared)))

        entry = {
            "external_file": cfg["file"],
            "external_compounds": len(ext_keys),
            "tdc_compounds": len(tdc_keys),
            "overlap": len(shared),
            "external_not_in_tdc": len(ext_keys) - len(shared),
        }

        if len(shared) < 20:
            print("  too few shared compounds to calibrate units")
            entry["verdict"] = "cannot_calibrate"
            report[endpoint] = entry
            continue

        if task == "regression":
            xs = [float(pd.Series(ext_keys[k]).median()) for k in shared]
            ys = [float(pd.Series(tdc_keys[k]).median()) for k in shared]
            s = pd.Series(xs)
            t = pd.Series(ys)
            pearson = float(s.corr(t))
            spearman = float(s.corr(t, method="spearman"))
            slope = ols_slope(xs, ys)
            intercept = (sum(ys) / len(ys)) - slope * (sum(xs) / len(xs))

            # a correlation of +1 with a non-zero intercept is a UNIT
            # OFFSET, not agreement. Checking slope alone would pass a
            # set that is out by orders of magnitude, so the residual
            # offset is measured explicitly.
            offsets = pd.Series([y - x for x, y in zip(xs, ys)])
            off_med = float(offsets.median())
            off_iqr = float(offsets.quantile(0.75) - offsets.quantile(0.25))

            print("  external median %.3f   TDC median %.3f"
                  % (s.median(), t.median()))
            print("  pearson r = %+.4f   spearman = %+.4f" % (pearson, spearman))
            print("  OLS slope = %+.4f   intercept = %+.4f" % (slope, intercept))
            print("  offset (TDC - external): median %+.4f   IQR %.4f"
                  % (off_med, off_iqr))
            print("\n  first 10 shared compounds (external -> TDC -> diff):")
            for k, x, y in list(zip(shared, xs, ys))[:10]:
                print("    %-16s %+9.3f  %+9.3f  %+8.3f" % (k, x, y, y - x))

            TOL = 0.25
            if pearson >= 0.9 and 0.75 < slope < 1.25:
                if abs(intercept) <= TOL and abs(off_med) <= TOL:
                    verdict = "identity"
                    note = "same scale; transform = none"
                else:
                    verdict = "shift"
                    note = ("same scale, constant offset %.4f; "
                            "transform = shift with offset %.4f"
                            % (off_med, off_med))
            elif pearson <= -0.9 and -1.25 < slope < -0.75:
                verdict = "negate"
                note = ("negated log, intercept %.4f; transform = affine "
                        "with scale -1 offset %.4f" % (intercept, intercept))
            else:
                verdict = "incomparable"
                note = ("values do not map onto each other; this endpoint "
                        "cannot be used for H3")

            if verdict in ("shift", "negate") and off_iqr > 1.0:
                note += ("  WARNING: offset IQR %.3f is wide -- the offset "
                         "is not a clean unit conversion" % off_iqr)

            entry.update({"pearson": pearson, "spearman": spearman,
                          "slope": slope, "intercept": intercept,
                          "offset_median": off_med, "offset_iqr": off_iqr,
                          "verdict": verdict, "note": note})
            print("\n  VERDICT: %s -- %s" % (verdict.upper(), note))

        else:
            agree = 0
            for k in shared:
                e = 1.0 if pd.Series(ext_keys[k]).mean() >= 0.5 else 0.0
                t = 1.0 if pd.Series(tdc_keys[k]).mean() >= 0.5 else 0.0
                agree += int(e == t)
            rate = agree / len(shared)
            print("  label agreement on overlap: %.4f  (%d/%d)"
                  % (rate, agree, len(shared)))
            if rate >= 0.85:
                verdict, note = "identity", "same polarity; no transform"
            elif rate <= 0.15:
                verdict, note = "invert", "labels are inverted; flip them"
            else:
                verdict, note = ("incomparable",
                                 "labels disagree too often to be the same "
                                 "assay call; cannot be used for H3")
            entry.update({"label_agreement": rate, "verdict": verdict,
                          "note": note})
            print("\n  VERDICT: %s -- %s" % (verdict.upper(), note))

        report[endpoint] = entry

    os.makedirs(args.results, exist_ok=True)
    out = os.path.join(args.results, "external_units_check.json")
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)
    print("\nwrote %s" % out)


if __name__ == "__main__":
    main()
