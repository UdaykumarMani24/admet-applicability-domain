#!/usr/bin/env python3
"""
domain_pipeline.py -- structure standardisation and applicability-domain metrics.

Stage 1 of the ADMET audit protocol. It takes a reference set (approved drugs)
and one or more query sets (phytochemicals), standardises every structure by the
same ordered procedure, builds the reference descriptor space, and reports
leverage and k-nearest-neighbour similarity for every compound.

Thresholds are CALIBRATED FROM THE REFERENCE SET, never chosen by hand:

    h*     = 3(p + 1) / n                 standard QSAR leverage cutoff
    sim*   = 5th percentile of the reference set's own leave-one-out
             mean 5-NN Tanimoto similarity

Control checks C1-C4 of the protocol run automatically and the script refuses to
write results if C1 or C2 fail, because those are correctness checks on the code
rather than on the data.

C1  mean leverage over the reference set == p/n       (catches the scaling bug)
C2  fingerprint pack/unpack round trip is lossless    (catches bit-order bugs)
C3  <= 10% of reference compounds classified "outside" (calibration sanity)
C4  known drug-phytochemicals classify "inside"        (domain metric sanity)

Usage
-----
    # verify the implementation on built-in demo structures
    python3 domain_pipeline.py --selftest

    # real run
    python3 domain_pipeline.py \
        --reference data/raw/drugbank_approved.csv \
        --query     data/raw/imppat.csv \
        --query     data/raw/coconut_sample.csv \
        --smiles-col smiles --id-col id \
        --out results/

Input CSVs need a SMILES column and an id column.

Outputs
-------
    calibration.json    reference mean/sd, inverse Gram matrix, thresholds,
                        percentiles, control-check results, fingerprint
                        self-test vector (for the Domain Check web app)
    <set>_domain.csv    per compound: descriptors, h, similarity, verdict
    rejections.csv      counts lost at each standardisation step, per set
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

import numpy as np

from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import Crippen, Descriptors, rdFingerprintGenerator, rdMolDescriptors
from rdkit.Chem.MolStandardize import rdMolStandardize

RDLogger.DisableLog("rdApp.*")

# ----------------------------------------------------------------------------
# Fixed parameters. Changing any of these invalidates a calibration file, so
# they are recorded in calibration.json and checked on load.
# ----------------------------------------------------------------------------

DESCRIPTORS = ["MW", "cLogP", "TPSA", "HBD", "HBA", "RotB"]
P = len(DESCRIPTORS)

FP_RADIUS = 2
FP_BITS = 2048
FP_BYTES = FP_BITS // 8
FP_CHIRALITY = False          # see protocol section 4: stated limitation

MASS_MIN, MASS_MAX = 100.0, 900.0
KNN_K = 5
SIM_PERCENTILE = 5.0          # sim* = this percentile of reference LOO k-NN

# H, B, C, N, O, F, Si, P, S, Cl, Se, Br, I -- no metals
ALLOWED_Z = {1, 5, 6, 7, 8, 9, 14, 15, 16, 17, 34, 35, 53}

REJECT_STEPS = [
    "unparseable",
    "fragment_empty",
    "disallowed_element",
    "mass_out_of_range",
    "duplicate_inchikey",
]

_FPGEN = rdFingerprintGenerator.GetMorganGenerator(
    radius=FP_RADIUS, fpSize=FP_BITS, includeChirality=FP_CHIRALITY
)
_NORMALIZER = rdMolStandardize.Normalizer()
_UNCHARGER = rdMolStandardize.Uncharger()


# ----------------------------------------------------------------------------
# Standardisation -- protocol section 4, applied in this exact order
# ----------------------------------------------------------------------------

@dataclass
class Record:
    ident: str
    smiles_in: str
    smiles_std: str = ""
    inchikey: str = ""
    desc: np.ndarray | None = None
    fp: object = None
    changed_by_fragment: bool = False


@dataclass
class SetResult:
    name: str
    records: list[Record] = field(default_factory=list)
    rejected: Counter = field(default_factory=Counter)
    n_in: int = 0

    @property
    def n_out(self) -> int:
        return len(self.records)


def _has_disallowed(frag) -> bool:
    return any(a.GetAtomicNum() not in ALLOWED_Z for a in frag.GetAtoms())


def standardise(smiles: str):
    """Return (mol, inchikey, changed_by_fragment) or (None, reason, False).

    Fragment selection is done by hand rather than with RDKit's
    LargestFragmentChooser, because that chooser prefers "organic" fragments
    and will quietly pick the ammonia out of N.N.Cl[Pt]Cl, turning a platinum
    coordination complex into a one-atom molecule. The rule here instead is:

      * a disallowed element alone in its own fragment is a counter-ion,
        so the fragment is discarded and the organic part is kept;
      * a disallowed element inside a multi-atom fragment is a coordination
        complex, so the whole record is rejected -- its properties are not
        represented by any single ligand, and ADMET models trained on organic
        chemistry cannot speak to it.
    """
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None, "unparseable", False

    try:
        frags = Chem.GetMolFrags(mol, asMols=True, sanitizeFrags=True)
    except Exception:
        return None, "unparseable", False
    if not frags:
        return None, "fragment_empty", False

    for frag in frags:
        if _has_disallowed(frag) and frag.GetNumAtoms() > 1:
            return None, "disallowed_element", False

    organic = [f for f in frags if not _has_disallowed(f)]
    if not organic:
        return None, "disallowed_element", False

    mol = max(organic, key=lambda f: (f.GetNumHeavyAtoms(), Descriptors.MolWt(f)))
    changed = len(frags) > 1

    try:
        mol = _NORMALIZER.normalize(mol)
        mol = _UNCHARGER.uncharge(mol)
    except Exception:
        return None, "unparseable", False

    if _has_disallowed(mol):          # belt and braces after normalisation
        return None, "disallowed_element", changed

    mw = Descriptors.MolWt(mol)
    if not (MASS_MIN <= mw <= MASS_MAX):
        return None, "mass_out_of_range", changed

    try:
        key = Chem.MolToInchiKey(mol)
    except Exception:
        key = ""
    if not key:
        # InChI generation can fail on exotic valences; fall back to canonical
        # SMILES so deduplication still happens, and flag it in the id.
        key = "SMI:" + Chem.MolToSmiles(mol)

    return mol, key, changed


def descriptors(mol) -> np.ndarray:
    """The six descriptors, in DESCRIPTORS order.

    Donor/acceptor counts use the Lipinski definitions (CalcNumHBD/HBA).
    RDKit offers several definitions and they disagree, so this is stated
    explicitly in the protocol.
    """
    return np.array(
        [
            Descriptors.MolWt(mol),
            Crippen.MolLogP(mol),
            rdMolDescriptors.CalcTPSA(mol),
            float(rdMolDescriptors.CalcNumHBD(mol)),
            float(rdMolDescriptors.CalcNumHBA(mol)),
            float(rdMolDescriptors.CalcNumRotatableBonds(mol)),
        ],
        dtype=np.float64,
    )


def build_set(name: str, rows, seen_keys: set[str] | None = None) -> SetResult:
    """Standardise a set of (id, smiles) rows, counting every rejection."""
    out = SetResult(name=name)
    local_keys: set[str] = set()
    for ident, smiles in rows:
        out.n_in += 1
        mol, key_or_reason, changed = standardise(smiles)
        if mol is None:
            out.rejected[key_or_reason] += 1
            continue
        key = key_or_reason
        if key in local_keys or (seen_keys is not None and key in seen_keys):
            out.rejected["duplicate_inchikey"] += 1
            continue
        local_keys.add(key)
        out.records.append(
            Record(
                ident=ident,
                smiles_in=smiles,
                smiles_std=Chem.MolToSmiles(mol),
                inchikey=key,
                desc=descriptors(mol),
                fp=_FPGEN.GetFingerprint(mol),
                changed_by_fragment=changed,
            )
        )
    return out


# ----------------------------------------------------------------------------
# Fingerprint packing -- C2 exists because this is where silent errors live
# ----------------------------------------------------------------------------

def pack_fp(fp) -> bytes:
    """Pack an RDKit bit vector into bytes, LEAST-significant-bit first.

    Bit i of the fingerprint lands in bit (i & 7) of byte (i >> 3). This is the
    convention the Domain Check JavaScript assumes. If you change it here you
    must change it there, and C2 is what tells you that you forgot.
    """
    buf = bytearray(FP_BYTES)
    for i in fp.GetOnBits():
        buf[i >> 3] |= 1 << (i & 7)
    return bytes(buf)


def unpack_fp(raw: bytes):
    """Inverse of pack_fp, returning an RDKit ExplicitBitVect."""
    bv = DataStructs.ExplicitBitVect(FP_BITS)
    for byte_i, byte in enumerate(raw):
        if not byte:
            continue
        for bit in range(8):
            if byte & (1 << bit):
                bv.SetBit(byte_i * 8 + bit)
    return bv


# ----------------------------------------------------------------------------
# Reference space -- protocol section 5
# ----------------------------------------------------------------------------

class ReferenceSpace:
    """Descriptor space and similarity baseline defined by the reference set."""

    def __init__(self, records: list[Record]):
        if len(records) <= P + 1:
            raise ValueError(f"need more than {P + 1} reference compounds, got {len(records)}")

        self.records = records
        self.n = len(records)
        X = np.vstack([r.desc for r in records])

        self.mean = X.mean(axis=0)
        self.sd = X.std(axis=0, ddof=1)
        if np.any(self.sd == 0):
            raise ValueError("a descriptor has zero variance in the reference set")

        Z = (X - self.mean) / self.sd

        # Leverage uses the Gram matrix of the STANDARDISED reference matrix.
        #
        #   h = z^T (Z^T Z)^-1 z
        #
        # Because Z is standardised, Z^T Z = (n-1) R, so h = d_M^2 / (n-1).
        # Using R^-1 here instead would inflate h by a factor of (n-1) and make
        # h* meaningless. C1 (mean h == p/n) is the check that this is right.
        G = Z.T @ Z
        self.cond = float(np.linalg.cond(G))
        self.G_inv = np.linalg.pinv(G, rcond=1e-12)

        self.hstar = 3.0 * (P + 1) / self.n

        self.ref_h = self.leverage(X)
        self.h_pct = {str(q): float(np.percentile(self.ref_h, q)) for q in (50, 90, 95, 99)}
        self.desc_pct = {
            name: {
                "5": float(np.percentile(X[:, i], 5)),
                "50": float(np.percentile(X[:, i], 50)),
                "95": float(np.percentile(X[:, i], 95)),
            }
            for i, name in enumerate(DESCRIPTORS)
        }

        self.ref_fps = [r.fp for r in records]
        self.ref_sim_loo = self._knn_sim(self.ref_fps, exclude_self=True)
        self.sim_star = float(np.percentile(self.ref_sim_loo, SIM_PERCENTILE))
        self.sim_pct10 = float(np.percentile(self.ref_sim_loo, 10))

    def leverage(self, X: np.ndarray) -> np.ndarray:
        """h for each row of raw descriptor matrix X."""
        Z = (np.atleast_2d(X) - self.mean) / self.sd
        return np.einsum("ij,jk,ik->i", Z, self.G_inv, Z)

    def _knn_sim(self, fps, exclude_self: bool) -> np.ndarray:
        """Mean Tanimoto to the k nearest reference compounds.

        One nearest neighbour is noisy; the protocol fixes k = 5.
        """
        out = np.empty(len(fps), dtype=np.float64)
        for i, fp in enumerate(fps):
            sims = np.asarray(DataStructs.BulkTanimotoSimilarity(fp, self.ref_fps))
            if exclude_self:
                sims[i] = -1.0
            k = min(KNN_K, len(sims) - (1 if exclude_self else 0))
            top = np.partition(sims, -k)[-k:]
            out[i] = float(top.mean())
        return out

    def knn_sim(self, fps) -> np.ndarray:
        return self._knn_sim(fps, exclude_self=False)

    def nearest_name(self, fp, skip: int | None = None) -> tuple[str, float]:
        """Nearest reference compound. `skip` excludes one index: pass a
        reference compound's own position, or it is its own nearest neighbour
        at Tanimoto 1.0."""
        sims = np.asarray(DataStructs.BulkTanimotoSimilarity(fp, self.ref_fps))
        if skip is not None:
            sims[skip] = -1.0
        j = int(np.argmax(sims))
        return self.records[j].ident, float(sims[j])

    def verdict(self, h: float, sim: float) -> str:
        if h > self.hstar or sim < self.sim_star:
            return "outside"
        if h > self.h_pct["95"] or sim < self.sim_pct10:
            return "edge"
        return "inside"


# ----------------------------------------------------------------------------
# Control checks -- protocol section 11
# ----------------------------------------------------------------------------

# Phytochemicals that are themselves approved drugs. If the domain metric is
# working, these classify "inside": being natural is not the same as being
# outside drug space. Used by C4.
KNOWN_DRUG_PHYTOCHEMICALS = {
    "morphine": "CN1CC[C@]23c4c5ccc(O)c4O[C@H]2[C@@H](O)C=C[C@H]3[C@H]1C5",
    "atropine": "CN1[C@H]2CC[C@@H]1C[C@@H](C2)OC(=O)C(CO)c1ccccc1",
    "quinine": "COc1ccc2nccc([C@@H](O)[C@@H]3C[C@@H]4CCN3C[C@@H]4C=C)c2c1",
    "caffeine": "CN1C=NC2=C1C(=O)N(C)C(=O)N2C",
    "colchicine": "COc1cc2CC[C@H](NC(C)=O)c3cc(=O)c(OC)ccc3-c2c(OC)c1OC",
}


def run_checks(space: ReferenceSpace) -> dict:
    checks: dict[str, dict] = {}

    # C1 -- mean leverage must equal p/n. This is the scaling check.
    expected = P / space.n
    observed = float(space.ref_h.mean())
    rel_err = abs(observed - expected) / expected
    checks["C1_mean_leverage"] = {
        "expected": expected,
        "observed": observed,
        "relative_error": rel_err,
        "pass": bool(rel_err < 1e-6),
        "note": "mean h over the reference set must equal p/n",
    }

    # C2 -- fingerprint pack/unpack round trip must be lossless.
    probe = space.records[0]
    restored = unpack_fp(pack_fp(probe.fp))
    rt = float(DataStructs.TanimotoSimilarity(probe.fp, restored))
    checks["C2_fingerprint_roundtrip"] = {
        "probe_id": probe.ident,
        "tanimoto": rt,
        "pass": bool(abs(rt - 1.0) < 1e-12),
        "note": "catches bit-order mismatch between writer and reader",
    }

    # C3 -- the reference set must not exclude itself.
    ref_sim = space.ref_sim_loo
    verdicts = [space.verdict(h, s) for h, s in zip(space.ref_h, ref_sim)]
    frac_out = verdicts.count("outside") / len(verdicts)
    checks["C3_reference_self_exclusion"] = {
        "fraction_outside": frac_out,
        "limit": 0.10,
        "pass": bool(frac_out <= 0.10),
        "breakdown": dict(Counter(verdicts)),
        "note": "<=10% of approved drugs may fall outside their own domain",
    }

    # C4 -- known drug-phytochemicals should classify inside.
    c4: dict[str, dict] = {}
    for name, smi in KNOWN_DRUG_PHYTOCHEMICALS.items():
        mol, key_or_reason, _ = standardise(smi)
        if mol is None:
            c4[name] = {"error": key_or_reason}
            continue
        h = float(space.leverage(descriptors(mol))[0])
        sim = float(space.knn_sim([_FPGEN.GetFingerprint(mol)])[0])
        c4[name] = {"h": h, "knn_sim": sim, "verdict": space.verdict(h, sim)}
    ok = [v for v in c4.values() if v.get("verdict") in ("inside", "edge")]
    checks["C4_known_drug_phytochemicals"] = {
        "compounds": c4,
        "n_inside_or_edge": len(ok),
        "n_total": len(c4),
        "pass": bool(len(ok) >= len(c4) - 1),
        "note": "these are approved drugs of plant origin; they must not read as foreign",
    }

    # C5 needs predictor outputs and runs in the panel stage, not here.
    checks["C5_predictor_variance"] = {
        "pass": None,
        "note": "runs in run_predictors.py once panel outputs exist",
    }
    return checks


# ----------------------------------------------------------------------------
# I/O
# ----------------------------------------------------------------------------

def read_rows(path: Path, smiles_col: str, id_col: str):
    with path.open(newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        if reader.fieldnames is None:
            raise SystemExit(f"{path}: no header row")
        for col in (smiles_col, id_col):
            if col not in reader.fieldnames:
                raise SystemExit(
                    f"{path}: column {col!r} not found; columns are {reader.fieldnames}"
                )
        for i, row in enumerate(reader):
            smi = (row.get(smiles_col) or "").strip()
            ident = (row.get(id_col) or f"{path.stem}_{i}").strip()
            if smi:
                yield ident, smi


def write_domain_csv(path: Path, space: ReferenceSpace, result: SetResult,
                     is_reference: bool = False) -> list[str]:
    """Write per-compound domain metrics.

    For the reference set itself, similarity MUST be leave-one-out: a reference
    compound is in the reference set, so including it makes it its own nearest
    neighbour at Tanimoto 1.0, inflates its 5-NN score, and understates how
    many approved drugs fall outside their own domain. That baseline is the
    comparator for every H1 claim, so getting it wrong overstates the effect.
    """
    X = np.vstack([r.desc for r in result.records])
    h = space.leverage(X)
    sim = space.ref_sim_loo if is_reference else space.knn_sim([r.fp for r in result.records])
    verdicts = []
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(
            ["id", "inchikey", "smiles_std", *DESCRIPTORS,
             "h", "h_over_hstar", "knn_sim_k5", "nearest_ref_id", "nearest_ref_sim",
             "verdict", "salt_or_mixture_stripped"]
        )
        for i, rec in enumerate(result.records):
            v = space.verdict(float(h[i]), float(sim[i]))
            verdicts.append(v)
            nn_id, nn_sim = space.nearest_name(rec.fp, skip=i if is_reference else None)
            writer.writerow(
                [rec.ident, rec.inchikey, rec.smiles_std,
                 *[f"{x:.4f}" for x in rec.desc],
                 f"{h[i]:.8f}", f"{h[i] / space.hstar:.4f}", f"{sim[i]:.4f}",
                 nn_id, f"{nn_sim:.4f}", v, int(rec.changed_by_fragment)]
            )
    return verdicts


def write_rejections(path: Path, sets: list[SetResult]) -> None:
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["set", "input", *REJECT_STEPS, "retained"])
        for s in sets:
            writer.writerow(
                [s.name, s.n_in, *[s.rejected.get(k, 0) for k in REJECT_STEPS], s.n_out]
            )


def calibration_dict(space: ReferenceSpace, checks: dict) -> dict:
    probe = space.records[0]
    return {
        "built": date.today().isoformat(),
        "n_reference": space.n,
        "features": DESCRIPTORS,
        "p": P,
        "mean": space.mean.tolist(),
        "sd": space.sd.tolist(),
        "G_inv": space.G_inv.tolist(),
        "gram_condition_number": space.cond,
        "hstar": space.hstar,
        "h_ref_pct": space.h_pct,
        "sim_star": space.sim_star,
        "sim_ref_pct10": space.sim_pct10,
        "ref_pct": space.desc_pct,
        "fp": {
            "radius": FP_RADIUS,
            "nBits": FP_BITS,
            "bytes_per_mol": FP_BYTES,
            "include_chirality": FP_CHIRALITY,
            "bit_order": "lsb_first",
            # Self-test vector for the Domain Check web app: fingerprint this
            # SMILES in the browser, pack it, and it must equal these bytes.
            "selftest": {
                "smiles": probe.smiles_std,
                "packed_hex": pack_fp(probe.fp).hex(),
                "expected_tanimoto": 1.0,
            },
        },
        "checks": checks,
        "parameters": {
            "mass_window": [MASS_MIN, MASS_MAX],
            "knn_k": KNN_K,
            "sim_percentile": SIM_PERCENTILE,
        },
    }


# ----------------------------------------------------------------------------
# Self-test -- illustrative structures only, NOT the study reference set
# ----------------------------------------------------------------------------

DEMO_REFERENCE = [
    ("aspirin", "CC(=O)Oc1ccccc1C(=O)O"),
    ("ibuprofen", "CC(C)Cc1ccc(cc1)C(C)C(=O)O"),
    ("paracetamol", "CC(=O)Nc1ccc(O)cc1"),
    ("naproxen", "COc1ccc2cc(ccc2c1)C(C)C(=O)O"),
    ("diclofenac", "OC(=O)Cc1ccccc1Nc1c(Cl)cccc1Cl"),
    ("metformin", "CN(C)C(=N)NC(N)=N"),
    ("atenolol", "CC(C)NCC(O)COc1ccc(CC(N)=O)cc1"),
    ("propranolol", "CC(C)NCC(O)COc1cccc2ccccc12"),
    ("warfarin", "CC(=O)CC(c1ccccc1)c1c(O)c2ccccc2oc1=O"),
    ("furosemide", "NS(=O)(=O)c1cc(C(=O)O)c(NCc2ccco2)cc1Cl"),
    ("omeprazole", "COc1ccc2[nH]c(S(=O)Cc3ncc(C)c(OC)c3C)nc2c1"),
    ("simvastatin", "CCC(C)(C)C(=O)OC1CC(C)C=C2C=CC(C)C(CCC3CC(O)CC(=O)O3)C12"),
    ("amoxicillin", "CC1(C)SC2C(NC(=O)C(N)c3ccc(O)cc3)C(=O)N2C1C(=O)O"),
    ("ciprofloxacin", "OC(=O)c1cn(C2CC2)c2cc(N3CCNCC3)c(F)cc2c1=O"),
    ("fluconazole", "OC(Cn1cncn1)(Cn1cncn1)c1ccc(F)cc1F"),
    ("diazepam", "CN1c2ccc(Cl)cc2C(=NCC1=O)c1ccccc1"),
    ("lidocaine", "CCN(CC)CC(=O)Nc1c(C)cccc1C"),
    ("ranitidine", "CNC(=CS(=O)(=O)C)NCCSCc1ccc(CN(C)C)o1"),
    ("salbutamol", "CC(C)(C)NCC(O)c1ccc(O)c(CO)c1"),
    ("prednisolone", "CC12CC(O)C3C(CCC4=CC(=O)C=CC34C)C1CCC2(O)C(=O)CO"),
    ("verapamil", "COc1ccc(CCN(C)CCCC(C#N)(C(C)C)c2ccc(OC)c(OC)c2)cc1OC"),
    ("loratadine", "CCOC(=O)N1CCC(=C2c3ccc(Cl)cc3CCc3cccnc32)CC1"),
    ("captopril", "CC(CS)C(=O)N1CCCC1C(=O)O"),
    ("levothyroxine", "NC(Cc1cc(I)c(Oc2cc(I)c(O)c(I)c2)c(I)c1)C(=O)O"),
    ("tamoxifen", "CCC(=C(c1ccccc1)c1ccc(OCCN(C)C)cc1)c1ccccc1"),
    ("metronidazole", "Cc1ncc([N+](=O)[O-])n1CCO"),
    ("hydrochlorothiazide", "NS(=O)(=O)c1cc2c(cc1Cl)NCNS2(=O)=O"),
    ("allopurinol", "O=c1[nH]cnc2[nH]ncc12"),
    ("sildenafil", "CCCc1nn(C)c2c1nc([nH]c2=O)-c1cc(ccc1OCC)S(=O)(=O)N1CCN(C)CC1"),
    ("clopidogrel", "COC(=O)C(c1ccccc1Cl)N1CCc2sccc2C1"),
    ("gliclazide", "Cc1ccc(cc1)S(=O)(=O)NC(=O)NN1CC2CCCC2C1"),
    ("nifedipine", "COC(=O)C1=C(C)NC(C)=C(C(=O)OC)C1c1ccccc1[N+](=O)[O-]"),
    ("chloroquine", "CCN(CC)CCCC(C)Nc1ccnc2cc(Cl)ccc12"),
    ("isoniazid", "NNC(=O)c1ccncc1"),
    ("theophylline", "Cn1c(=O)c2[nH]cnc2n(C)c1=O"),
]

DEMO_QUERY = [
    ("quercetin", "O=c1c(O)c(-c2ccc(O)c(O)c2)oc2cc(O)cc(O)c12"),
    ("piperine", "O=C(/C=C/C=C/c1ccc2OCOc2c1)N1CCCCC1"),
    ("curcumin", "COc1cc(/C=C/C(=O)CC(=O)/C=C/c2ccc(O)c(OC)c2)ccc1O"),
    ("rutin", "C[C@@H]1O[C@@H](OC[C@H]2O[C@@H](Oc3c(-c4ccc(O)c(O)c4)oc4cc(O)cc(O)c4c3=O)[C@H](O)[C@@H](O)[C@@H]2O)[C@H](O)[C@H](O)[C@H]1O"),
    ("withaferin_a", "CC1=C(C)C(=O)O[C@@H]1[C@H](C)[C@H]1CC[C@H]2[C@@H]3CC=C4C[C@H](O)[C@H]5O[C@]5(C)[C@]4(C)[C@H]3CC[C@]12C"),
    ("berberine", "COc1ccc2cc3[n+](cc2c1OC)CCc1cc2OCOc2cc1-3"),
    ("gallic_acid", "OC(=O)c1cc(O)c(O)c(O)c1"),
    ("eugenol", "C=CCc1ccc(O)c(OC)c1"),
]


def selftest() -> int:
    print("Self-test on built-in demo structures.")
    print("These are illustrative only and are NOT the study reference set.\n")

    ref = build_set("demo_reference", DEMO_REFERENCE)
    print(f"reference: {ref.n_in} in, {ref.n_out} retained, rejected {dict(ref.rejected)}")

    space = ReferenceSpace(ref.records)
    print(f"  n={space.n}  p={P}  h*={space.hstar:.6f}  sim*={space.sim_star:.4f}")
    print(f"  Gram condition number: {space.cond:.1f}")

    checks = run_checks(space)
    print("\ncontrol checks")
    hard_fail = False
    for name, res in checks.items():
        status = {True: "PASS", False: "FAIL", None: "n/a "}[res["pass"]]
        print(f"  [{status}] {name}")
        if name == "C1_mean_leverage":
            print(f"          expected {res['expected']:.8f}, observed {res['observed']:.8f}")
        if name == "C2_fingerprint_roundtrip":
            print(f"          tanimoto {res['tanimoto']:.6f}")
        if name == "C3_reference_self_exclusion":
            print(f"          outside {res['fraction_outside']:.1%}, {res['breakdown']}")
        if name == "C4_known_drug_phytochemicals":
            for cname, c in res["compounds"].items():
                if "error" in c:
                    print(f"          {cname}: ERROR {c['error']}")
                else:
                    print(f"          {cname}: h/h*={c['h'] / space.hstar:5.2f}"
                          f"  sim={c['knn_sim']:.3f}  {c['verdict']}")
        if res["pass"] is False and name in ("C1_mean_leverage", "C2_fingerprint_roundtrip"):
            hard_fail = True

    query = build_set("demo_query", DEMO_QUERY)
    X = np.vstack([r.desc for r in query.records])
    h = space.leverage(X)
    sim = space.knn_sim([r.fp for r in query.records])
    print(f"\ndemo query set ({query.n_out} compounds)")
    print(f"  {'compound':<16}{'h/h*':>8}{'5-NN sim':>10}  verdict")
    for rec, hi, si in zip(query.records, h, sim):
        print(f"  {rec.ident:<16}{hi / space.hstar:8.2f}{si:10.3f}  {space.verdict(float(hi), float(si))}")

    print("\nC1 and C2 are correctness checks on this code; C3 and C4 are")
    print("calibration checks and are expected to be weak on a 35-compound demo.")
    return 1 if hard_fail else 0


# ----------------------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--selftest", action="store_true", help="verify the implementation and exit")
    ap.add_argument("--reference", type=Path, help="CSV of reference (approved drug) structures")
    ap.add_argument("--query", type=Path, action="append", default=[], help="CSV of query structures; repeatable")
    ap.add_argument("--smiles-col", default="smiles")
    ap.add_argument("--id-col", default="id")
    ap.add_argument("--out", type=Path, default=Path("results"))
    args = ap.parse_args()

    if args.selftest:
        return selftest()
    if not args.reference:
        ap.error("--reference is required (or use --selftest)")

    args.out.mkdir(parents=True, exist_ok=True)

    ref = build_set("reference", read_rows(args.reference, args.smiles_col, args.id_col))
    print(f"reference: {ref.n_in} in, {ref.n_out} retained", file=sys.stderr)
    space = ReferenceSpace(ref.records)

    checks = run_checks(space)
    for name in ("C1_mean_leverage", "C2_fingerprint_roundtrip"):
        if checks[name]["pass"] is False:
            print(f"\n{name} FAILED -- refusing to write results.", file=sys.stderr)
            print(json.dumps(checks[name], indent=2), file=sys.stderr)
            return 1
    for name in ("C3_reference_self_exclusion", "C4_known_drug_phytochemicals"):
        if checks[name]["pass"] is False:
            print(f"WARNING: {name} failed -- calibration needs revisiting "
                  f"before any hypothesis is tested (protocol section 11).", file=sys.stderr)

    ref_keys = {r.inchikey for r in ref.records}
    all_sets = [ref]
    ref_verdicts = write_domain_csv(args.out / "reference_domain.csv", space, ref,
                                    is_reference=True)
    print(f"reference verdicts (leave-one-out): {dict(Counter(ref_verdicts))}", file=sys.stderr)

    for qpath in args.query:
        q = build_set(qpath.stem, read_rows(qpath, args.smiles_col, args.id_col))
        # Compounds present in the reference set are flagged, not dropped: they
        # are the positive control of protocol section 3.
        overlap = sum(1 for r in q.records if r.inchikey in ref_keys)
        verdicts = write_domain_csv(args.out / f"{q.name}_domain.csv", space, q)
        all_sets.append(q)
        print(f"{q.name}: {q.n_in} in, {q.n_out} retained, {overlap} also in reference, "
              f"{dict(Counter(verdicts))}", file=sys.stderr)

    write_rejections(args.out / "rejections.csv", all_sets)
    (args.out / "calibration.json").write_text(
        json.dumps(calibration_dict(space, checks), indent=2), encoding="utf-8"
    )
    print(f"\nwrote {args.out}/", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
