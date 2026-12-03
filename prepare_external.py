#!/usr/bin/env python3
"""
prepare_external.py -- phase 3 (H3) external measured data.

H3 asks whether prediction ERROR rises outside the applicability domain.
That needs measured values the predictors have never seen. This script
turns a downloaded external benchmark into that test set, and it does
only three things, in this order:

  Stage A  --inventory   look at the files, report what is in them.
                         Changes nothing. Run this first.

  Stage B  --build       standardise, aggregate replicates, remove every
                         compound that appears in the TDC training split
                         the panel was fitted on, write one CSV per
                         endpoint with a provenance sidecar.

It deliberately does NOT predict anything and does NOT compute domain
features. Keeping acquisition separate from analysis is what lets you
look at this output without looking at a result.

Standardisation is imported from domain_pipeline, never reimplemented:
if external compounds were standardised by different rules their
InChIKeys and fingerprints would not be comparable with the reference
set, and the whole comparison would be void.

Pre-specified rules, fixed here before any H3 prediction is run
(record in AMENDMENTS.md as an amendment made before results seen):

  R1  Identity for de-duplication and for leakage is the FIRST BLOCK of
      the InChIKey (14 characters, the connectivity layer). This treats
      stereoisomers, salts and tautomer-variant records as the same
      compound. Rationale: a predictor trained on one enantiomer has
      seen the scaffold, so counting the other as unseen would
      understate leakage.

  R2  Replicate measurements of one compound are combined by MEDIAN
      (regression) or MAJORITY (classification).

  R3  A regression compound whose replicates span more than
      SPREAD_LIMIT units is REJECTED, not averaged. Measurement spread
      wider than the effect we are testing cannot adjudicate it.
      A classification compound with a tied vote is rejected.

  R4  An endpoint with fewer than MIN_EXTERNAL surviving compounds is
      dropped from H3 and reported as dropped, not analysed at reduced
      power.

  R5  Leakage removal is applied against TRAIN + VALID of the scaffold
      split, seed 1 -- the exact split run_predictors.py fitted on.
      Test-split compounds are also removed: the in-house models never
      saw them, but ADMET-AI's published weights may have.

Usage
-----
  # one-time: get the data (on the server, from the project root)
  mkdir -p data/raw/pharmabench
  cd data/raw/pharmabench
  git clone --depth 1 https://github.com/mindrank-ai/PharmaBench.git .
  cd /opt/admet-audit

  # stage A
  python3 prepare_external.py --inventory data/raw/pharmabench

  # write the mapping file from the inventory, then stage B
  python3 prepare_external.py --build --map external_map.json

Mapping file format (one entry per endpoint you can match):

  {
    "Solubility_AqSolDB": {
      "file": "data/raw/pharmabench/data/final_datasets/water_sol_reg_final_data.csv",
      "smiles_column": "Smiles_unify",
      "value_column": "value",
      "units": "log10 nmol/L in the source; log10 mol/L after transform",
      "transform": {"scale": 1.0, "offset": -9.0},
      "spread_limit": 1.0,
      "note": "free text, goes into the provenance sidecar"
    },
    "AMES": {
      "file": "data/raw/pharmabench/data/final_datasets/ames_cls_final_data.csv",
      "smiles_column": "Smiles_unify",
      "value_column": "value",
      "transform": {"invert_labels": false}
    }
  }

Rule R6: a regression endpoint MUST carry an explicit "transform" with
"scale" and "offset", applied as  value -> scale * value + offset, and a
classification endpoint MUST carry an explicit "invert_labels". There is
no default. A correlation of +1 between two sets can still hide an offset
of nine orders of magnitude (PharmaBench solubility is nanomolar, TDC's
is molar), so the scale relationship has to be stated rather than
assumed. Establish it with check_external_units.py, which measures the
slope, the intercept and the residual offset on the compounds the leakage
filter is about to delete.

Only endpoints present in the mapping file are built. An endpoint with
no external counterpart is simply absent from H3, which is a reportable
limitation, not a failure.
"""

import argparse
import hashlib
import json
import os
import sys
import time
from collections import defaultdict

import pandas as pd

from rdkit import Chem, RDLogger
from rdkit.Chem.inchi import MolToInchiKey

RDLogger.DisableLog("rdApp.*")


# ----------------------------------------------------------------------
# the panel, as fixed in Appendix C. tdc_class decides which loader to
# use; task decides the aggregation rule.
# ----------------------------------------------------------------------

ENDPOINTS = {
    "Solubility_AqSolDB": {"tdc_class": "ADME", "task": "regression"},
    "LD50_Zhu":           {"tdc_class": "Tox",  "task": "regression"},
    "Caco2_Wang":         {"tdc_class": "ADME", "task": "regression"},
    "Half_Life_Obach":    {"tdc_class": "ADME", "task": "regression"},
    "CYP3A4_Veith":       {"tdc_class": "ADME", "task": "classification"},
    "AMES":               {"tdc_class": "Tox",  "task": "classification"},
    "hERG":               {"tdc_class": "Tox",  "task": "classification"},
    "DILI":               {"tdc_class": "Tox",  "task": "classification"},
}

DEFAULT_SPREAD_LIMIT = 1.0   # R3, in the endpoint's own units
MIN_EXTERNAL = 100           # R4
SPLIT_METHOD = "scaffold"    # R5, matching run_predictors.py
SPLIT_SEED = 1


# ----------------------------------------------------------------------
# standardisation, borrowed from domain_pipeline
# ----------------------------------------------------------------------

_STD_CANDIDATES = [
    "standardise",
    "standardize",
    "standardise_smiles",
    "standardize_smiles",
    "standardise_record",
    "standardise_mol",
    "prepare_mol",
    "clean_mol",
    "to_mol",
]


def resolve_standardiser():
    """Find domain_pipeline's standardiser rather than reimplementing it."""
    try:
        import domain_pipeline
    except ImportError:
        sys.exit("cannot import domain_pipeline -- run this from the project root")

    for name in _STD_CANDIDATES:
        fn = getattr(domain_pipeline, name, None)
        if callable(fn):
            print("standardiser: domain_pipeline.%s" % name)
            return fn

    public = sorted(n for n in dir(domain_pipeline) if not n.startswith("_"))
    sys.exit(
        "could not find the standardiser in domain_pipeline.\n"
        "public names are:\n  " + "\n  ".join(public) + "\n"
        "add the right one to _STD_CANDIDATES at the top of this file."
    )


def standardise_one(fn, smiles):
    """
    Call domain_pipeline's standardiser and normalise its return shape.

    Accepts a function returning a Mol, a SMILES string, or a tuple
    whose first element is one of those (the (mol, reason, flag) shape).
    Returns (mol, reason) with mol None on rejection.
    """
    try:
        out = fn(smiles)
    except Exception as exc:                      # noqa: BLE001
        return None, "standardiser_error:%s" % type(exc).__name__

    reason = "rejected"
    if isinstance(out, tuple):
        if len(out) >= 2 and isinstance(out[1], str):
            reason = out[1]
        out = out[0] if out else None

    if out is None:
        return None, reason
    if isinstance(out, str):
        mol = Chem.MolFromSmiles(out)
        return (mol, "ok") if mol is not None else (None, "unparsable_after_std")
    return out, "ok"


def inchikey_block(mol):
    """R1: first block of the InChIKey, or None if it cannot be computed."""
    try:
        key = MolToInchiKey(mol)
    except Exception:                             # noqa: BLE001
        return None, None
    if not key or "-" not in key:
        return None, None
    return key.split("-")[0], key


# ----------------------------------------------------------------------
# stage A: inventory
# ----------------------------------------------------------------------

SMILES_HINTS = ("smiles", "canonical_smiles", "standardized_smiles",
                "std_smiles", "structure", "mol")
VALUE_HINTS = ("value", "label", "y", "target", "logs", "logd", "exp",
               "measured", "activity", "result")


def guess_column(columns, hints):
    low = {c: c.lower().strip() for c in columns}
    for c, lc in low.items():
        if lc in hints:
            return c
    for c, lc in low.items():
        if any(h in lc for h in hints):
            return c
    return None


def sniff_delimiter(path):
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        head = fh.readline()
    counts = {d: head.count(d) for d in (",", "\t", ";", "|")}
    best = max(counts, key=counts.get)
    return best if counts[best] > 0 else ","


def inventory(root, out_path):
    rows = []
    for dirpath, _dirnames, filenames in os.walk(root):
        for fn in sorted(filenames):
            if not fn.lower().endswith((".csv", ".tsv", ".txt")):
                continue
            path = os.path.join(dirpath, fn)
            delim = sniff_delimiter(path)
            try:
                df = pd.read_csv(path, sep=delim, nrows=5000,
                                 low_memory=False)
            except Exception as exc:              # noqa: BLE001
                rows.append({"file": path, "error": str(exc)[:200]})
                print("  SKIP  %s  (%s)" % (path, type(exc).__name__))
                continue

            with open(path, "rb") as fh:
                n_lines = sum(1 for _ in fh) - 1

            smi = guess_column(df.columns, SMILES_HINTS)
            val = guess_column([c for c in df.columns if c != smi],
                               VALUE_HINTS)
            entry = {
                "file": path,
                "delimiter": "tab" if delim == "\t" else delim,
                "rows": n_lines,
                "columns": list(df.columns),
                "guess_smiles_column": smi,
                "guess_value_column": val,
            }
            if val is not None:
                col = df[val]
                uniq = col.dropna().unique()
                entry["value_unique_count"] = int(len(uniq))
                entry["value_looks_binary"] = bool(
                    len(uniq) <= 2 and set(pd.Series(uniq).astype(str))
                    <= {"0", "1", "0.0", "1.0", "True", "False"}
                )
                if not entry["value_looks_binary"]:
                    num = pd.to_numeric(col, errors="coerce").dropna()
                    if len(num):
                        entry["value_min"] = float(num.min())
                        entry["value_max"] = float(num.max())
                        entry["value_median"] = float(num.median())
            rows.append(entry)
            print("  %-58s rows=%-8s smiles=%-16s value=%s"
                  % (path[-58:], n_lines, smi, val))

    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump({"root": root, "scanned_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ",
                                                              time.gmtime()),
                   "files": rows}, fh, indent=2)
    print("\nwrote %s" % out_path)
    print("%d file(s) scanned. Write external_map.json from this, then "
          "re-run with --build." % len(rows))


# ----------------------------------------------------------------------
# stage B: leakage keys from TDC
# ----------------------------------------------------------------------

def tdc_training_keys(endpoint, tdc_dir, std_fn):
    """
    Every InChIKey first block in the TDC dataset for this endpoint,
    split exactly as run_predictors.py split it. Returns
    (keys_train_valid, keys_test).
    """
    spec = ENDPOINTS[endpoint]
    if spec["tdc_class"] == "ADME":
        from tdc.single_pred import ADME as Loader
    else:
        from tdc.single_pred import Tox as Loader

    data = Loader(name=endpoint, path=tdc_dir)
    split = data.get_split(method=SPLIT_METHOD, seed=SPLIT_SEED)

    def keys_of(df):
        out = set()
        for smi in df["Drug"]:
            mol, _reason = standardise_one(std_fn, smi)
            if mol is None:
                continue
            blk, _full = inchikey_block(mol)
            if blk:
                out.add(blk)
        return out

    train_valid = keys_of(split["train"]) | keys_of(split["valid"])
    test = keys_of(split["test"])
    return train_valid, test


# ----------------------------------------------------------------------
# stage B: build one endpoint
# ----------------------------------------------------------------------

def build_endpoint(endpoint, cfg, std_fn, tdc_dir, out_dir):
    task = ENDPOINTS[endpoint]["task"]
    path = cfg["file"]
    smi_col = cfg["smiles_column"]
    val_col = cfg["value_column"]
    spread_limit = float(cfg.get("spread_limit", DEFAULT_SPREAD_LIMIT))

    # R6: the scale relationship must be stated, never defaulted.
    tf = cfg.get("transform")
    if task == "regression":
        if not isinstance(tf, dict) or "scale" not in tf or "offset" not in tf:
            sys.exit("  %s is a regression endpoint and needs an explicit\n"
                     "  \"transform\": {\"scale\": s, \"offset\": o} in the map "
                     "file (rule R6).\n"
                     "  Run check_external_units.py to establish it."
                     % endpoint)
        scale = float(tf["scale"])
        offset = float(tf["offset"])
        invert = False
        print("\n" + "-" * 70)
        print("%s  (%s)" % (endpoint, task))
        print("  transform: value -> %+.4f * value %+.4f" % (scale, offset))
    else:
        if not isinstance(tf, dict) or "invert_labels" not in tf:
            sys.exit("  %s is a classification endpoint and needs an explicit\n"
                     "  \"transform\": {\"invert_labels\": true|false} in the "
                     "map file (rule R6)." % endpoint)
        scale, offset = 1.0, 0.0
        invert = bool(tf["invert_labels"])
        print("\n" + "-" * 70)
        print("%s  (%s)" % (endpoint, task))
        print("  transform: invert_labels = %s" % invert)
    print("  source: %s" % path)

    delim = sniff_delimiter(path)
    df = pd.read_csv(path, sep=delim, low_memory=False)
    for col in (smi_col, val_col):
        if col not in df.columns:
            sys.exit("  column %r not in %s -- columns are %s"
                     % (col, path, list(df.columns)))

    raw_n = len(df)
    tally = defaultdict(int)
    groups = defaultdict(list)   # inchikey block -> [(value, smiles, full_key)]

    for smi, val in zip(df[smi_col], df[val_col]):
        if not isinstance(smi, str) or not smi.strip():
            tally["no_smiles"] += 1
            continue
        try:
            value = float(val)
        except (TypeError, ValueError):
            tally["no_value"] += 1
            continue
        if value != value:                        # NaN
            tally["no_value"] += 1
            continue
        if task == "classification":
            if value not in (0.0, 1.0):
                tally["non_binary_label"] += 1
                continue
            if invert:
                value = 1.0 - value
        else:
            value = scale * value + offset

        mol, reason = standardise_one(std_fn, smi)
        if mol is None:
            tally["std_%s" % reason] += 1
            continue
        blk, full = inchikey_block(mol)
        if blk is None:
            tally["no_inchikey"] += 1
            continue
        groups[blk].append((value, Chem.MolToSmiles(mol), full))

    print("  %d raw rows -> %d distinct compounds" % (raw_n, len(groups)))
    for k in sorted(tally):
        print("    rejected %-28s %d" % (k, tally[k]))

    # R2 / R3: aggregate replicates
    records = []
    n_spread = n_tie = 0
    for blk, obs in groups.items():
        values = [v for v, _s, _f in obs]
        smiles = obs[0][1]
        full = obs[0][2]
        if task == "regression":
            if len(values) > 1 and (max(values) - min(values)) > spread_limit:
                n_spread += 1
                continue
            value = float(pd.Series(values).median())
        else:
            ones = sum(1 for v in values if v == 1.0)
            zeros = len(values) - ones
            if ones == zeros:
                n_tie += 1
                continue
            value = 1.0 if ones > zeros else 0.0
        records.append({
            "inchikey_block": blk,
            "inchikey": full,
            "smiles": smiles,
            "value": value,
            "n_replicates": len(values),
            "replicate_spread": (max(values) - min(values)) if len(values) > 1 else 0.0,
        })

    if n_spread:
        print("    rejected replicate_spread>%.3g        %d" % (spread_limit, n_spread))
    if n_tie:
        print("    rejected tied_classification_vote    %d" % n_tie)

    # R5: leakage
    print("  loading TDC split for leakage keys ...")
    train_valid, test = tdc_training_keys(endpoint, tdc_dir, std_fn)
    print("    TDC train+valid: %d keys   test: %d keys"
          % (len(train_valid), len(test)))

    kept, hit_tv, hit_te = [], 0, 0
    for rec in records:
        if rec["inchikey_block"] in train_valid:
            hit_tv += 1
            continue
        if rec["inchikey_block"] in test:
            hit_te += 1
            continue
        kept.append(rec)

    print("    removed in TDC train/valid           %d" % hit_tv)
    print("    removed in TDC test                  %d" % hit_te)
    print("  surviving external compounds: %d" % len(kept))

    if len(kept) < MIN_EXTERNAL:
        print("  DROPPED from H3: below MIN_EXTERNAL=%d (rule R4)" % MIN_EXTERNAL)
        status = "dropped_insufficient_n"
    else:
        status = "built"

    out_csv = os.path.join(out_dir, "external_%s.csv" % endpoint)
    out = pd.DataFrame(kept)
    if len(out):
        out = out.sort_values("inchikey_block").reset_index(drop=True)
        out.insert(0, "external_id", ["EXT_%s_%05d" % (endpoint[:4].upper(), i)
                                      for i in range(len(out))])
    out.to_csv(out_csv, index=False)

    with open(path, "rb") as fh:
        src_sha = hashlib.sha256(fh.read()).hexdigest()

    prov = {
        "endpoint": endpoint,
        "task": task,
        "status": status,
        "built_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "source_file": path,
        "source_sha256": src_sha,
        "source_rows": raw_n,
        "smiles_column": smi_col,
        "value_column": val_col,
        "units": cfg.get("units"),
        "note": cfg.get("note"),
        "transform": {"scale": scale, "offset": offset,
                      "invert_labels": invert},
        "rules": {
            "identity": "inchikey_first_block",
            "aggregation": "median" if task == "regression" else "majority",
            "spread_limit": spread_limit if task == "regression" else None,
            "leakage_split": "%s seed %d, train+valid+test removed"
                             % (SPLIT_METHOD, SPLIT_SEED),
            "min_external": MIN_EXTERNAL,
        },
        "counts": {
            "distinct_compounds": len(groups),
            "rejected": dict(tally),
            "rejected_replicate_spread": n_spread,
            "rejected_tied_vote": n_tie,
            "removed_tdc_train_valid": hit_tv,
            "removed_tdc_test": hit_te,
            "surviving": len(kept),
        },
    }
    with open(out_csv + ".provenance.json", "w", encoding="utf-8") as fh:
        json.dump(prov, fh, indent=2)

    print("  wrote %s" % out_csv)
    return prov


# ----------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--inventory", metavar="DIR",
                    help="stage A: scan DIR and report what the files contain")
    ap.add_argument("--build", action="store_true",
                    help="stage B: build the external sets named in --map")
    ap.add_argument("--map", metavar="JSON", default="external_map.json")
    ap.add_argument("--out", metavar="DIR", default="data/processed")
    ap.add_argument("--tdc-dir", metavar="DIR", default="data/raw/tdc")
    ap.add_argument("--results", metavar="DIR", default="results")
    ap.add_argument("--only", metavar="ENDPOINT", action="append",
                    help="build only this endpoint (repeatable)")
    args = ap.parse_args()

    if not args.inventory and not args.build:
        ap.error("give --inventory DIR or --build")

    if args.inventory:
        os.makedirs(args.results, exist_ok=True)
        out_path = os.path.join(args.results, "external_inventory.json")
        print("=" * 70)
        print("stage A: inventory of %s" % args.inventory)
        print("=" * 70)
        inventory(args.inventory, out_path)
        return

    std_fn = resolve_standardiser()

    with open(args.map, "r", encoding="utf-8") as fh:
        mapping = json.load(fh)

    unknown = [e for e in mapping if e not in ENDPOINTS]
    if unknown:
        sys.exit("unknown endpoint(s) in %s: %s\nvalid names: %s"
                 % (args.map, ", ".join(unknown), ", ".join(sorted(ENDPOINTS))))

    wanted = args.only or sorted(mapping)
    os.makedirs(args.out, exist_ok=True)

    print("=" * 70)
    print("stage B: build external sets")
    print("mapped endpoints: %s" % ", ".join(sorted(mapping)))
    missing = sorted(set(ENDPOINTS) - set(mapping))
    if missing:
        print("no external counterpart (absent from H3): %s" % ", ".join(missing))
    print("=" * 70)

    summary = {}
    for endpoint in wanted:
        if endpoint not in mapping:
            print("\n%s not in %s -- skipped" % (endpoint, args.map))
            continue
        summary[endpoint] = build_endpoint(endpoint, mapping[endpoint],
                                           std_fn, args.tdc_dir, args.out)

    sum_path = os.path.join(args.results, "external_summary.json")
    existing = {}
    if os.path.exists(sum_path):
        with open(sum_path, "r", encoding="utf-8") as fh:
            existing = json.load(fh)
    existing.update(summary)
    with open(sum_path, "w", encoding="utf-8") as fh:
        json.dump(existing, fh, indent=2)

    print("\n" + "=" * 70)
    print("built: %s" % ", ".join(sorted(k for k, v in summary.items()
                                         if v["status"] == "built")) or "none")
    dropped = sorted(k for k, v in summary.items() if v["status"] != "built")
    if dropped:
        print("dropped: %s" % ", ".join(dropped))
    print("wrote %s" % sum_path)
    print("=" * 70)


if __name__ == "__main__":
    main()
