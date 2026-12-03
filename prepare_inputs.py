#!/usr/bin/env python3
"""
prepare_inputs.py -- turn raw database downloads into the two-column CSVs that
domain_pipeline.py expects.

This script extracts and samples. It does NOT standardise structures: that
belongs to domain_pipeline.py, so there is exactly one place where
standardisation decisions live.

Every run writes a provenance sidecar (<output>.provenance.json) recording the
source file, its SHA-256, the row counts, the sample size and the random seed.
Protocol section 12 requires this; a sample whose seed was not recorded cannot
be regenerated.

Reading
-------
CSV  : any delimited file with a header. Parsed with Python's csv module, so
       quoted fields containing commas or embedded newlines are handled. Do not
       use cut/awk on these files -- COCONUT's iupac_name and name fields will
       break them silently.
SDF  : any SD file. Properties are read from the tag block, so DrugBank's
       DRUG_GROUPS / DATABASE_ID tags can be used for filtering and naming.

Examples
--------
    # COCONUT: sample 20,000 of ~740,000 with a recorded seed
    python3 prepare_inputs.py \
        --input data/raw/coconut_csv_lite-11-2026.csv \
        --smiles-col canonical_smiles --id-col identifier \
        --sample 20000 --seed 20261130 \
        --out data/processed/coconut_sample.csv

    # IMPPAT: take everything, no sampling
    python3 prepare_inputs.py \
        --input data/raw/imppat_phytochemicals.csv \
        --smiles-col SMILES --id-col Identifier \
        --out data/processed/imppat.csv

    # DrugBank: SDF, keep only approved small molecules
    python3 prepare_inputs.py \
        --input data/raw/drugbank_structures.sdf \
        --id-prop DATABASE_ID \
        --require DRUG_GROUPS=approved \
        --out data/processed/drugbank_approved.csv

    # see what columns or SDF tags a file has, then stop
    python3 prepare_inputs.py --input somefile.csv --inspect
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import sys
from datetime import datetime, timezone
from pathlib import Path

# COCONUT's iupac_name field can be enormous; the default 128 KB field limit
# raises _csv.Error on a handful of rows.
csv.field_size_limit(min(sys.maxsize, 2**31 - 1))


def sha256(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while block := fh.read(chunk):
            h.update(block)
    return h.hexdigest()


# ----------------------------------------------------------------------------
# Readers -- each yields (identifier, smiles) and never loads the whole file
# ----------------------------------------------------------------------------

def guess_delimiter(path: Path, override: str | None = None) -> str:
    """Tab for .tsv/.tab, comma otherwise, unless told explicitly.

    IMPPAT ships tab-separated files with a .tsv extension; COCONUT ships
    comma-separated .csv. Guessing from the extension is predictable and shows
    up in the provenance record, which sniffing would not.
    """
    if override:
        return {"tab": "\t", "\\t": "\t", "comma": ",", "semicolon": ";"}.get(
            override, override
        )
    return "\t" if path.suffix.lower() in (".tsv", ".tab", ".txt") else ","


def read_csv_rows(path: Path, smiles_col: str, id_col: str | None, delim: str = ","):
    with path.open(newline="", encoding="utf-8", errors="replace") as fh:
        reader = csv.DictReader(fh, delimiter=delim)
        if reader.fieldnames is None:
            raise SystemExit(f"{path}: no header row")
        if smiles_col not in reader.fieldnames:
            raise SystemExit(
                f"{path}: no column {smiles_col!r}.\nColumns: {reader.fieldnames}"
            )
        if id_col and id_col not in reader.fieldnames:
            raise SystemExit(
                f"{path}: no column {id_col!r}.\nColumns: {reader.fieldnames}"
            )
        for i, row in enumerate(reader):
            smi = (row.get(smiles_col) or "").strip()
            if not smi:
                continue
            ident = (row.get(id_col) or "").strip() if id_col else ""
            yield (ident or f"{path.stem}_{i}"), smi


def _sdf_records(path: Path):
    """Yield (mol_title, {tag: value}, smiles_or_None) for each SD record.

    Parsed directly rather than through RDKit so this script keeps no chemistry
    dependency: it only moves text. Structures are parsed later, once, by
    domain_pipeline.py.
    """
    title, props, tag = "", {}, None
    lines: list[str] = []
    in_props = False
    with path.open(encoding="utf-8", errors="replace") as fh:
        for raw in fh:
            line = raw.rstrip("\n").rstrip("\r")
            if line.startswith("$$$$"):
                yield title, props, None
                title, props, tag, lines, in_props = "", {}, None, [], False
                continue
            if not in_props:
                lines.append(line)
                if len(lines) == 1:
                    title = line.strip()
                if line.startswith("M  END"):
                    in_props = True
                continue
            if line.startswith("> "):
                tag = line.split("<", 1)[-1].split(">", 1)[0] if "<" in line else None
            elif line.strip() == "":
                tag = None
            elif tag:
                props[tag] = (props.get(tag, "") + " " + line.strip()).strip()
    if title or props:
        yield title, props, None


def read_sdf_rows(path: Path, smiles_prop: str | None, id_prop: str | None,
                  require: list[tuple[str, str]]):
    kept = 0
    for i, (title, props, _) in enumerate(_sdf_records(path)):
        ok = True
        for key, val in require:
            if val.lower() not in (props.get(key, "")).lower():
                ok = False
                break
        if not ok:
            continue
        smi = (props.get(smiles_prop, "") if smiles_prop else "").strip()
        if not smi:
            # Most SD files carry a SMILES tag; DrugBank's is SMILES.
            for cand in ("SMILES", "smiles", "CANONICAL_SMILES", "Canonical SMILES"):
                if props.get(cand):
                    smi = props[cand].strip()
                    break
        if not smi:
            continue
        ident = (props.get(id_prop, "") if id_prop else "").strip() or title or f"{path.stem}_{i}"
        kept += 1
        yield ident, smi


def inspect(path: Path, delim: str = ",") -> int:
    """Print the available columns or SDF tags and exit."""
    if path.suffix.lower() in (".sdf", ".sd", ".mol"):
        tags: dict[str, str] = {}
        for n, (title, props, _) in enumerate(_sdf_records(path)):
            for k, v in props.items():
                tags.setdefault(k, v[:60])
            if n >= 50:
                break
        print(f"{path} -- SDF tags found in the first 50 records:\n")
        for k, v in sorted(tags.items()):
            print(f"  {k:<32} e.g. {v}")
    else:
        with path.open(newline="", encoding="utf-8", errors="replace") as fh:
            reader = csv.reader(fh, delimiter=delim)
            header = next(reader, [])
            first = next(reader, [])
        shown = {"\t": "tab", ",": "comma", ";": "semicolon"}.get(delim, repr(delim))
        print(f"{path} -- {len(header)} columns, {shown}-separated:\n")
        for i, name in enumerate(header, 1):
            sample = first[i - 1][:50] if i - 1 < len(first) else ""
            print(f"  {i:>3}  {name:<34} e.g. {sample}")
    return 0


# ----------------------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--input", type=Path, required=True)
    ap.add_argument("--out", type=Path, help="output CSV (id,smiles)")
    ap.add_argument("--inspect", action="store_true", help="list columns/tags and exit")

    ap.add_argument("--smiles-col", help="CSV/TSV: column holding SMILES")
    ap.add_argument("--id-col", help="CSV/TSV: column holding the identifier")
    ap.add_argument("--delimiter", help="field separator: tab, comma, semicolon or a "
                                        "literal character. Default: tab for .tsv/.tab/.txt, "
                                        "comma otherwise")
    ap.add_argument("--smiles-prop", help="SDF: tag holding SMILES (auto-detected if omitted)")
    ap.add_argument("--id-prop", help="SDF: tag holding the identifier")
    ap.add_argument("--require", action="append", default=[], metavar="TAG=SUBSTRING",
                    help="SDF: keep only records whose TAG contains SUBSTRING "
                         "(case-insensitive); repeatable")

    ap.add_argument("--sample", type=int, help="take this many rows at random")
    ap.add_argument("--seed", type=int, help="random seed; REQUIRED with --sample")
    args = ap.parse_args()

    if not args.input.exists():
        raise SystemExit(f"{args.input}: not found")
    delim = guess_delimiter(args.input, args.delimiter)
    if args.inspect:
        return inspect(args.input, delim)
    if not args.out:
        raise SystemExit("--out is required (or use --inspect)")
    if args.sample and args.seed is None:
        raise SystemExit(
            "--sample needs --seed. An unseeded sample cannot be regenerated, "
            "which breaks protocol section 12."
        )

    is_sdf = args.input.suffix.lower() in (".sdf", ".sd", ".mol")
    if is_sdf:
        require = []
        for item in args.require:
            if "=" not in item:
                raise SystemExit(f"--require needs TAG=SUBSTRING, got {item!r}")
            k, v = item.split("=", 1)
            require.append((k, v))
        rows = read_sdf_rows(args.input, args.smiles_prop, args.id_prop, require)
    else:
        if not args.smiles_col:
            raise SystemExit("--smiles-col is required for CSV input (try --inspect)")
        rows = read_csv_rows(args.input, args.smiles_col, args.id_col, delim)

    print(f"reading {args.input} ...", file=sys.stderr)

    # Reservoir sampling: memory stays flat whatever the file size, and the
    # result depends only on the seed and the input order.
    seen = 0
    if args.sample:
        rng = random.Random(args.seed)
        reservoir: list[tuple[str, str]] = []
        for row in rows:
            seen += 1
            if len(reservoir) < args.sample:
                reservoir.append(row)
            else:
                j = rng.randrange(seen)
                if j < args.sample:
                    reservoir[j] = row
            if seen % 100_000 == 0:
                print(f"  {seen:,} rows read", file=sys.stderr)
        selected = reservoir
    else:
        selected = []
        for row in rows:
            seen += 1
            selected.append(row)
            if seen % 100_000 == 0:
                print(f"  {seen:,} rows read", file=sys.stderr)

    if not selected:
        raise SystemExit("no rows with a SMILES value were found -- check your column names")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["id", "smiles"])
        writer.writerows(selected)

    provenance = {
        "generated": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source_file": str(args.input),
        "source_sha256": sha256(args.input),
        "source_bytes": args.input.stat().st_size,
        "rows_with_smiles": seen,
        "rows_written": len(selected),
        "sampled": bool(args.sample),
        "sample_size": args.sample,
        "seed": args.seed,
        "sampling_method": "reservoir" if args.sample else None,
        "columns": {
            "smiles": args.smiles_col or args.smiles_prop or "auto",
            "id": args.id_col or args.id_prop,
        },
        "delimiter": None if is_sdf else ("tab" if delim == "\t" else delim),
        "sdf_filters": args.require if is_sdf else None,
    }
    side = args.out.with_suffix(args.out.suffix + ".provenance.json")
    side.write_text(json.dumps(provenance, indent=2), encoding="utf-8")

    print(f"\nread    {seen:,} rows with a SMILES value", file=sys.stderr)
    print(f"wrote   {len(selected):,} rows -> {args.out}", file=sys.stderr)
    if args.sample:
        print(f"sample  {args.sample:,} by reservoir, seed {args.seed}", file=sys.stderr)
    print(f"        provenance -> {side}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
