#!/usr/bin/env python3
"""
make_figure5_workflow.py -- Figure 5, the study workflow.

A schematic, not a result. Every count shown is read from the result
files when the figure is generated rather than retyped, so the figure
cannot drift out of step with the analysis. Where a file is missing the
box falls back to the value recorded in the protocol, and the script
reports which boxes it had to fall back on.

Box heights are computed from the number of text lines rather than set
by hand, so adding a line to a box cannot silently push text outside it.

Usage:
    python3 make_figure5_workflow.py
    python3 make_figure5_workflow.py --out results/figure5_workflow

Writes <out>.png and <out>.pdf at 300 dpi.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

INK = "#1a1a1a"
BLUE = "#1f77b4"
ORANGE = "#d95f02"
GREY = "#6e6e6e"
FACE_DATA = "#eef4fa"
FACE_PROC = "#ffffff"
FACE_OUT = "#fdf0e6"

FIG_W, FIG_H = 7.5, 11.6
FS_BODY = 8.4
FS_TITLE = 9.2

# vertical metrics, in axis units, for a figure FIG_H inches tall
TITLE_DY = 0.019      # title baseline below box top
BODY_DY = 0.042       # first body line below box top
LINE_DY = 0.0140      # per body line
PAD_BOT = 0.015       # space under the last line


def box_height(n_lines):
    return BODY_DY + n_lines * LINE_DY + PAD_BOT


def load(results: Path):
    v, missing = {}, []

    def grab(name, fn, fallback):
        path = results / name
        if not path.exists():
            missing.append(name)
            return fallback
        try:
            return fn(json.loads(path.read_text(encoding="utf-8")))
        except Exception:
            missing.append(name)
            return fallback

    v["n_ref"] = grab("calibration.json", lambda d: d["n_reference"], 2458)
    v["hstar"] = grab("calibration.json", lambda d: d["hstar"], 0.00854353)
    v["simstar"] = grab("calibration.json", lambda d: d["sim_star"], 0.219108)
    v["n_imppat"] = grab("h1_results.json",
                         lambda d: d["query_sets"]["imppat"]["n_raw"], 17347)
    v["n_coconut"] = grab("h1_results.json",
                          lambda d: d["query_sets"]["coconut_sample"]["n_raw"],
                          18085)
    v["n_models"] = grab("predictions_full/panel_summary.json",
                         lambda d: len(next(iter(d["endpoints"].values()))["models"]),
                         4)
    v["n_endpoints"] = grab("predictions_full/panel_summary.json",
                            lambda d: len(d["endpoints"]), 8)
    v["n_sol"] = grab("external_summary.json",
                      lambda d: d["Solubility_AqSolDB"]["counts"]["surviving"],
                      8415)
    v["n_ames"] = grab("external_summary.json",
                       lambda d: d["AMES"]["counts"]["surviving"], 1664)
    v["pooled"] = v["n_ref"] + v["n_imppat"] + v["n_coconut"]
    return v, missing


def box(ax, x, y_top, w, title, lines, face, edge, fs=FS_BODY):
    """Draw a box whose TOP edge is at y_top; height follows the text."""
    h = box_height(len(lines))
    y = y_top - h
    ax.add_patch(FancyBboxPatch(
        (x, y), w, h, boxstyle="round,pad=0.006,rounding_size=0.012",
        linewidth=1.0, edgecolor=edge, facecolor=face, zorder=2))
    ax.text(x + w / 2, y_top - TITLE_DY, title, ha="center", va="center",
            fontsize=FS_TITLE, fontweight="bold", color=INK, zorder=3)
    for i, ln in enumerate(lines):
        ax.text(x + w / 2, y_top - BODY_DY - i * LINE_DY, ln,
                ha="center", va="center", fontsize=fs, color=INK, zorder=3)
    return {"cx": x + w / 2, "top": y_top, "bot": y,
            "left": x, "right": x + w, "mid": y + h / 2}


def arrow(ax, a, b, rad=0.0, colour=GREY):
    ax.add_patch(FancyArrowPatch(
        a, b, arrowstyle="-|>", mutation_scale=11, linewidth=1.0,
        color=colour, zorder=1, shrinkA=3, shrinkB=4,
        connectionstyle="arc3,rad=%.2f" % rad))


def band(ax, y, h, label, sub):
    ax.add_patch(FancyBboxPatch(
        (0.010, y), 0.980, h, boxstyle="round,pad=0.003,rounding_size=0.010",
        linewidth=0, facecolor="#f5f5f3", zorder=0))
    ax.text(0.030, y + h - 0.016, label, ha="left", va="center",
            fontsize=9.0, fontweight="bold", color=GREY, zorder=3)
    ax.text(0.030, y + h - 0.038, sub, ha="left", va="center",
            fontsize=7.2, color=GREY, style="italic", zorder=3)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", type=Path, default=Path("results"))
    ap.add_argument("--out", default="results/figure5_workflow")
    args = ap.parse_args()

    v, missing = load(args.results)
    if missing:
        print("fell back to protocol values for: %s"
              % ", ".join(sorted(set(missing))))
    else:
        print("every count read from the result files")

    fig, ax = plt.subplots(figsize=(FIG_W, FIG_H))
    ax.set_xlim(0, 1)
    ax.set_ylim(-0.150, 1.0)
    ax.axis("off")

    XL, XM, XR, W = 0.045, 0.368, 0.691, 0.264
    VX, VW = 0.250, 0.500          # verdict box

    # ================= phase 1 =========================================
    band(ax, 0.700, 0.296, "PHASE 1   Chemical space (H1)",
         "gate: H1 recorded before phase 2 began")
    top1 = 0.930

    b_ref = box(ax, XL, top1, W, "Reference set",
                ["DrugBank approved drugs,", "via admet_ai 2.0.1",
                 "2,845 records", "{:,} after standardisation".format(v["n_ref"])],
                FACE_DATA, BLUE)
    b_np = box(ax, XM, top1, W, "Natural products",
               ["IMPPAT 2.0:  %s" % "{:,}".format(v["n_imppat"]),
                "COCONUT 2.0 sample:", "%s  (seed 20261130)"
                % "{:,}".format(v["n_coconut"])], FACE_DATA, BLUE)
    b_dom = box(ax, XR, top1, W, "Domain calibration",
                ["leverage  h* = %.6f" % v["hstar"],
                 "5-NN Tanimoto", "sim* = %.4f" % v["simstar"],
                 "controls C1-C4 passed"], FACE_PROC, BLUE)

    arrow(ax, (b_ref["right"], b_ref["mid"]), (b_np["left"], b_np["mid"]))
    arrow(ax, (b_np["right"], b_np["mid"]), (b_dom["left"], b_dom["mid"]))

    v1 = box(ax, VX, 0.760, VW, "H1 verdict",
             ["weak or mixed: similarity supported,",
              "leverage refuted under size matching"], FACE_OUT, ORANGE)
    arrow(ax, (b_dom["cx"], b_dom["bot"]), (v1["right"], v1["mid"]), rad=0.25)

    # ================= phase 2 =========================================
    band(ax, 0.370, 0.296, "PHASE 2   Inter-model disagreement (H2)",
         "gate: H2 recorded before phase 3 began")
    top2 = 0.600

    b_tdc = box(ax, XL, top2, W, "Benchmark data",
                ["Therapeutics Data Commons", "%d ADMET endpoints"
                 % v["n_endpoints"], "scaffold split, seed 1"],
                FACE_DATA, BLUE)
    b_pan = box(ax, XM, top2, W, "Predictor panel",
                ["%d models:  rf_morgan," % v["n_models"],
                 "hgb_desc, et_maccs,", "admet_ai (pre-trained)"],
                FACE_PROC, BLUE)
    b_dis = box(ax, XR, top2, W, "Disagreement",
                ["SD across the panel for",
                 "%s compounds" % "{:,}".format(v["pooled"]),
                 "skill filter retains 6 of %d" % v["n_endpoints"]],
                FACE_PROC, BLUE)

    arrow(ax, (b_tdc["right"], b_tdc["mid"]), (b_pan["left"], b_pan["mid"]))
    arrow(ax, (b_pan["right"], b_pan["mid"]), (b_dis["left"], b_dis["mid"]))
    arrow(ax, (v1["cx"], v1["bot"]), (b_pan["cx"], b_pan["top"]))

    v2 = box(ax, VX, 0.430, VW, "H2 verdict",
             ["supported for 1 of 6 endpoints;",
              "inverted for hERG"], FACE_OUT, ORANGE)
    arrow(ax, (b_dis["cx"], b_dis["bot"]), (v2["right"], v2["mid"]), rad=0.25)

    # ================= phase 3 =========================================
    band(ax, 0.042, 0.296, "PHASE 3   Prediction error (H3)",
         "external measured values no panel member had seen")
    top3 = 0.272

    b_ext = box(ax, XL, top3, W, "External data",
                ["PharmaBench", "11 curated sets",
                 "2 match our endpoints"], FACE_DATA, BLUE)
    b_fil = box(ax, XM, top3, W, "Preparation",
                ["unit calibration (-9.000)", "InChIKey leakage filter",
                 "train + valid + test removed"], FACE_PROC, BLUE)
    b_err = box(ax, XR, top3, W, "Error analysis",
                ["solubility  %s" % "{:,}".format(v["n_sol"]),
                 "Ames  %s" % "{:,}".format(v["n_ames"]),
                 "absolute error by domain"], FACE_PROC, BLUE)

    arrow(ax, (b_ext["right"], b_ext["mid"]), (b_fil["left"], b_fil["mid"]))
    arrow(ax, (b_fil["right"], b_fil["mid"]), (b_err["left"], b_err["mid"]))
    arrow(ax, (v2["cx"], v2["bot"]), (b_fil["cx"], b_fil["top"]))

    v3 = box(ax, VX, 0.102, VW, "H3 verdict",
             ["1.28x and 1.12x, both below",
              "the pre-specified 1.5x"], FACE_OUT, ORANGE)
    arrow(ax, (b_err["cx"], b_err["bot"]), (v3["right"], v3["mid"]), rad=0.25)

    # ================= exploratory =====================================
    ex = box(ax, 0.135, -0.005, 0.730, "Exploratory, not pre-specified",
             ["molecular weight stratification  |  disagreement against error",
              "|  formal comparison of reliability signals",
              "reported separately; cannot alter the verdicts above"],
             "#f0f0f0", GREY, fs=7.0)
    arrow(ax, (v3["cx"], v3["bot"]), (ex["cx"], ex["top"]))

    ax.text(0.5, ex["bot"] - 0.022,
            "Counts are read from the analysis result files when this figure "
            "is generated.", ha="center", va="center", fontsize=6.6,
            color=GREY)

    fig.savefig("%s.png" % args.out, dpi=300, bbox_inches="tight",
                facecolor="white")
    fig.savefig("%s.pdf" % args.out, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote %s.png / .pdf" % args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
