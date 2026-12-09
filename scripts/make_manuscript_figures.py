#!/usr/bin/env python3
"""Manuscript figures (Clinical Neurophysiology submission).

Main text (function -> figure): fig1_schematic -> Fig. 1 (framework, z first); fig_study_workflow -> Fig. 2 (the study at a
glance: regions, indices, aggregation, thresholding, clusters, rule, side call, results); fig4_enhanced -> Fig. 3 (z-first
regional index per patient); fig5_sens_spec -> Fig. 4 (sensitivity / specificity / localization); fig3_cases -> Fig. 5
(representative cases).  fig2_calibration (symmetric-registration calibration) is supplementary Fig. S7 since 2026-12-09;
the other figS_* functions and fig5_external_cohort (Fig. S1) are supplementary.  File names keep their old numbers.

Outputs to manuscript/figures/.
"""
from __future__ import annotations

import importlib.util
import json
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import nibabel as nib
import numpy as np
import pandas as pd
from scipy import ndimage

BASE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE))
from src.thresholding import get_structure_3d  # noqa: E402
from ez_ground_truth import EZ_GROUND_TRUTH  # noqa: E402

_spec = importlib.util.spec_from_file_location("ci", BASE / "06_clinical_interpretation.py")
ci = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ci)

FIG = BASE / "manuscript/figures"
FIG.mkdir(exist_ok=True, parents=True)
PAT = BASE / "results_zscore/asymmetry/patients"
T1 = BASE / "symreg/templates/T1_sym.nii.gz"

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9})


# --------------------------------------------------------------------------
def fig1_schematic():
    """Framework overview: inputs -> common preprocessing -> regional and voxel-wise pipelines, both z first (each side
    referenced to the controls, then the sides compared) -> side call scored on controls -> outputs -> reference.
    The pre-specified analyses that compare the sides first (LI scores, z_AI clusters) are not drawn: see figS_workflow."""
    plt.rcParams.update({"font.family": ["Liberation Sans", "DejaVu Sans"],
                         "mathtext.fontset": "custom", "mathtext.rm": "Liberation Sans",
                         "mathtext.it": "Liberation Sans:italic", "mathtext.bf": "Liberation Sans:bold"})
    fig = plt.figure(figsize=(7.2, 5.5))
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 100); ax.set_ylim(0, 100); ax.axis("off")
    EC, INK, MUTED = "#4a4a4a", "#1f1f1f", "#555555"

    def box(x, y, w, h, title, lines, fc, hc, fs=7.4, tfs=8.0, align="left", pad=1.6):
        ax.add_patch(mpatches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.2",
                                             fc=fc, ec=EC, lw=0.8, zorder=2))
        if title:
            th = 5.2
            ax.add_patch(mpatches.FancyBboxPatch((x, y + h - th), w, th, boxstyle="round,pad=0,rounding_size=1.2",
                                                 fc=hc, ec="none", zorder=3, clip_on=False))
            ax.add_patch(mpatches.Rectangle((x, y + h - th), w, th / 2, fc=hc, ec="none", zorder=3))
            ax.text(x + pad, y + h - th / 2, title, ha="left", va="center", fontsize=tfs,
                    fontweight="bold", color=INK, zorder=4)
            top = y + h - th
        else:
            top = y + h
        body = "\n".join(lines)
        if align == "left":
            ax.text(x + pad, (top + y) / 2, body, ha="left", va="center", fontsize=fs, color=INK,
                    linespacing=1.45, zorder=4)
        else:
            ax.text(x + w / 2, (top + y) / 2, body, ha="center", va="center", fontsize=fs, color=INK,
                    linespacing=1.45, zorder=4)

    def arrow(x0, y0, x1, y1, text=None, tx=None, ty=None):
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0), zorder=1,
                    arrowprops=dict(arrowstyle="-|>", lw=0.9, color=EC, shrinkA=0, shrinkB=0,
                                    mutation_scale=8))
        if text:
            ax.text(tx, ty, text, fontsize=6.6, color=MUTED, ha="center", va="center",
                    bbox=dict(fc="white", ec="none", pad=0.6), zorder=5)

    def line(x0, y0, x1, y1):
        ax.plot([x0, x1], [y0, y1], color=EC, lw=0.9, zorder=1, solid_capstyle="round")

    BLUE, BLUE_H = "#e4edf7", "#c6d8ec"
    AMBER, AMBER_H = "#fbf1dc", "#f1dcad"
    TEAL, TEAL_H = "#e1f0ec", "#b9dcd2"
    GREEN, GREEN_H = "#e8f1df", "#c7ddb4"
    ROSE, ROSE_H = "#f9e6e0", "#efc5b8"
    GREY, GREY_H = "#f3f3f3", "#dcdcdc"
    VIOLET, VIOLET_H = "#ece6f4", "#cbbce4"

    # ---- row 1: inputs and common processing ------------------------------
    box(2, 86, 27, 13, "Patients  (n = 17)",
        ["drug-resistant focal epilepsy", "13 unilateral MDT hypothesis (8 L, 5 R)",
         "multi-PLD pCASL 2.5 mm + T1w, 3 T"], BLUE, BLUE_H)
    box(71, 86, 27, 13, "Healthy controls  (n = 180)",
        ["HCP Lifespan multi-PLD pCASL", "three age bands, 60 each",
         "20–39, 40–59, 60–79 years"], BLUE, BLUE_H)
    box(33.5, 86, 33, 13, "Identical processing",
        ["HCP-ASL: calibrated CBF (mL/100 g/min)", "FSL flirt + fnirt to a left–right",
         "symmetric T1 template (0.8 mm)"], AMBER, AMBER_H)
    arrow(29, 92.5, 33.5, 92.5); arrow(71, 92.5, 66.5, 92.5)

    # split to the two pipelines
    line(50, 86, 50, 81); line(24, 81, 76, 81)
    arrow(24, 81, 24, 77.5); arrow(76, 81, 76, 77.5)

    # ---- row 2: the two pipelines, both z first ------------------------------
    box(2, 46.5, 45, 31, "Regional pipeline (z first)",
        ["37 homologous region pairs: hippocampus, amygdala,",
         "thalamus and 34 Desikan–Killiany cortical regions;",
         "mean CBF per region $i$ and side $s$",
         "each side vs controls:  $z_{s,i}$ = (CBF$_{s,i}$ − μ$_{s,i}$) / σ$_{s,i}$ ,  $P_{s,i}$ = Φ($z_{s,i}$)",
         "then the two sides:  AI$_{z,i}$ = ($P_{L,i}$ − $P_{R,i}$) / ($P_{L,i}$ + $P_{R,i}$)",
         "against the controls' AI$_z$:  $z_{\\mathrm{AI}_z,i}$ = (AI$_{z,i}$ − μ$_{\\mathrm{AI}_z,i}$) / σ$_{\\mathrm{AI}_z,i}$",
         "index:  $\\bar{z}_{\\mathrm{AI}_z}$ = mean of $z_{\\mathrm{AI}_z,i}$ over the 37 pairs"],
        TEAL, TEAL_H, fs=7.1)
    box(53, 46.5, 45, 31, "Voxel-wise pipeline (z first)",
        ["CBF smoothed (8 mm) on a mirror-symmetric grid;",
         "$v$ = voxel, $\\bar{v}$ = its mirror; gray matter of the 37 pairs",
         "each voxel vs controls:  $z$($v$) = [CBF($v$) − μ($v$)] / σ($v$),  $P$($v$) = Φ($z$($v$))",
         "then voxel and mirror:  AI$_z$($v$) = [$P$($v$) − $P$($\\bar{v}$)] / [$P$($v$) + $P$($\\bar{v}$)]",
         "against the controls' AI$_z$:  $z_{\\mathrm{AI}_z}$($v$) = [AI$_z$($v$) − μ$_{\\mathrm{AI}_z}$($v$)] / σ$_{\\mathrm{AI}_z}$($v$)",
         "mass per hemisphere $h$:  $M_h$ = Σ |$z_{\\mathrm{AI}_z}$($v$)| over $z_{\\mathrm{AI}_z}$($v$) ≤ −2",
         "index:  LI$_M$ = ($M_R$ − $M_L$) / ($M_L$ + $M_R$)"],
        GREEN, GREEN_H, fs=7.1)

    # ---- row 3: one decision for both pipelines -----------------------------
    line(24, 46.5, 24, 43.2); line(76, 46.5, 76, 43.2); line(24, 43.2, 76, 43.2); arrow(50, 43.2, 50, 40.2)
    box(2, 26.2, 96, 14, "Side call, scored on controls",
        ["side = sign of the index (negative: left lower);  calibrated call only if |index| ≥ 95th percentile of leave-one-out controls",
         "sequential rule (external cohort): hippocampal volume asymmetry (FSL FIRST) decides when it exceeds its control range,",
         "the regional index otherwise"],
        VIOLET, VIOLET_H, fs=7.1)

    # ---- row 4: outputs ----------------------------------------------------
    line(50, 26.2, 50, 23.4); line(24, 23.4, 76, 23.4); arrow(24, 23.4, 24, 20.6); arrow(76, 23.4, 76, 20.6)
    box(2, 11.2, 45, 9.4, None,
        ["Lateralization per patient: side, calibrated call or no call;",
         "agreement, balanced accuracy, AUC with bootstrap CI"],
        "white", GREY_H, align="center", fs=7.3)
    box(53, 11.2, 45, 9.4, None,
        ["Direction and location: each side's own $z$ gives hypo- ($z$ ≤ −2)",
         "or hyperperfusion ($z$ ≥ 2); regions ranked by control percentile"],
        "white", GREY_H, align="center", fs=7.3)

    # ---- row 5: reference standard ------------------------------------------
    line(24, 11.2, 24, 9.7); line(76, 11.2, 76, 9.7); line(24, 9.7, 76, 9.7); arrow(50, 9.7, 50, 7.4)
    box(4, 0.6, 92, 6.8, None,
        ["Reference standard: multidisciplinary-team (MDT) side in 13 unilateral patients (8 L, 5 R), compared with the majority side;",
         "external test: 99 Chalfont patients (93 unilateral) with 66 same-scanner controls"],
        GREY, GREY_H, align="center", fs=6.9)

    fig.savefig(FIG / "fig1_pipeline_overview.png", dpi=300, bbox_inches="tight", pad_inches=0.04)
    fig.savefig(FIG / "fig1_pipeline_overview.pdf", bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)


def fig_study_workflow():
    """Study at a glance, for a reader new to the topic: question -> data -> common space -> the two routes with every component
    (regions, asymmetry indices, aggregation, control reference | asymmetry map, thresholding, clusters and tiers, direction and
    rule) -> side call checked on controls -> scoring -> findings.  Same drawing style as fig1_schematic.  Every result is read
    from the output tables (multimetric_comparison.csv, first_chalfont/results_zfirst.csv, the thresholding summary and
    ai_definitions/index_cascade.csv); only the cohort sizes are constants."""
    plt.rcParams.update({"font.family": ["Liberation Sans", "DejaVu Sans"],
                         "mathtext.fontset": "custom", "mathtext.rm": "Liberation Sans",
                         "mathtext.it": "Liberation Sans:italic", "mathtext.bf": "Liberation Sans:bold"})
    H_IN = 8.8
    fig = plt.figure(figsize=(7.2, H_IN))
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 100); ax.set_ylim(0, 100); ax.axis("off")
    EC, INK, MUTED = "#4a4a4a", "#1f1f1f", "#555555"
    TH, LN, PADY = 3.3, 1.62, 1.35                     # title bar, one text line, vertical padding (axis units)

    def box(x, ytop, w, title, lines, fc, hc, fs=7.0, tfs=7.9, align="left", badge=None, h=None):
        h = h or ((TH if title else 0) + LN * len(lines) + PADY); y = ytop - h
        ax.add_patch(mpatches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.0", fc=fc, ec=EC, lw=0.8, zorder=2))
        top = ytop
        if title:
            ax.add_patch(mpatches.FancyBboxPatch((x, ytop - TH), w, TH, boxstyle="round,pad=0,rounding_size=1.0", fc=hc, ec="none", zorder=3))
            ax.add_patch(mpatches.Rectangle((x, ytop - TH), w, TH / 2, fc=hc, ec="none", zorder=3))
            tx = x + 1.5
            if badge:
                bw = 2.9 if len(badge) == 1 else 4.3
                ax.add_patch(mpatches.FancyBboxPatch((x + 1.0, ytop - TH + 0.55), bw, TH - 1.1, boxstyle="round,pad=0,rounding_size=0.8",
                                                     fc=INK, ec="none", zorder=4))
                ax.text(x + 1.0 + bw / 2, ytop - TH / 2 - 0.03, badge, ha="center", va="center", fontsize=6.9, fontweight="bold", color="white", zorder=5)
                tx = x + 1.0 + bw + 1.1
            ax.text(tx, ytop - TH / 2, title, ha="left", va="center", fontsize=tfs, fontweight="bold", color=INK, zorder=4)
            top = ytop - TH
        if align == "left":
            ax.text(x + 1.5, (top + y) / 2, "\n".join(lines), ha="left", va="center", fontsize=fs, color=INK, linespacing=1.45, zorder=4)
        else:
            ax.text(x + w / 2, (top + y) / 2, "\n".join(lines), ha="center", va="center", fontsize=fs, color=INK, linespacing=1.45, zorder=4)
        return y

    def arrow(x0, y0, x1, y1):
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0), zorder=1,
                    arrowprops=dict(arrowstyle="-|>", lw=0.9, color=EC, shrinkA=0, shrinkB=0, mutation_scale=8))

    def line(x0, y0, x1, y1):
        ax.plot([x0, x1], [y0, y1], color=EC, lw=0.9, zorder=1, solid_capstyle="round")

    BLUE, BLUE_H = "#e4edf7", "#c6d8ec"
    AMBER, AMBER_H = "#fbf1dc", "#f1dcad"
    TEAL, TEAL_H = "#e1f0ec", "#b9dcd2"
    GREEN, GREEN_H = "#e8f1df", "#c7ddb4"
    ROSE, ROSE_H = "#f9e6e0", "#efc5b8"
    GREY, GREY_H = "#f3f3f3", "#dcdcdc"
    VIOLET, VIOLET_H = "#ece6f4", "#cbbce4"

    # ---- numbers, read from the outputs ------------------------------------------------------------------------------------
    mm = pd.read_csv(BASE / "ez_analysis_mdt/v2/chalfont/multimetric_comparison.csv").set_index("method")
    zf, rule, maj = mm.loc["z-first all-37 index, sign (always calls)"], mm.loc["voxel rule, clinical tier (any call)"], mm.loc["always majority side"]
    ctl_called = float(mm.loc["voxel rule, strong+moderate calls only", "control_fp_rate"]); n = int(zf["n"])
    sq = pd.read_csv(BASE / "ez_analysis_mdt/audit/first_chalfont/results_zfirst.csv").set_index("rule").loc["sequential, then sign of regional z-bar (always calls)"]
    cov = pd.read_csv(BASE / "results_zscore/asymmetry/summary/all_patients_method_summary.csv")
    cov = cov[~cov.method.str.startswith("M10")].groupby("method").coverage_pct.mean()          # M10 = random baseline
    C = pd.read_csv(BASE / "ez_analysis_mdt/audit/ai_definitions/index_cascade.csv")
    top3 = C[(C.carried == "top 3 + LI") & (C["index"] != "laterality_index") & C.stage.str[0].isin(list("2345")) & (C.dataset == "chalfont")]
    spread = int((top3.gained_vs_li - top3.lost_vs_li).abs().max()); p_min = float(top3.p_vs_li.min())

    # ---- the question -------------------------------------------------------------------------------------------------------
    y = box(2, 99.7, 96, None,
            ["Question: in drug-resistant focal epilepsy, does the left–right difference in brain blood flow on ASL MRI point to",
             "the hemisphere that generates the seizures, once it is judged against the same difference in healthy people?"],
            GREY, GREY_H, align="center", fs=7.3)
    arrow(50, y, 50, y - 1.7)

    # ---- 1-2: data and common space ------------------------------------------------------------------------------------------
    r1 = y - 1.7
    box(2, r1, 29.5, "Patients", ["in-house: 17 (13 with a one-sided focus)", "external: 99 (93 one-sided), other scanner",
                                  "blood-flow map (CBF, ASL) + T1 MRI"], BLUE, BLUE_H, fs=6.8, badge="1")
    yb = box(35.2, r1, 29.6, "One symmetric space", ["every brain warped to a left–right", "symmetric template: voxel $v$ and its",
                                                     "mirror $\\bar{v}$ are the same place on both sides"], AMBER, AMBER_H, fs=6.8, badge="2")
    box(68.5, r1, 29.5, "Healthy controls", ["in-house: 180 from the HCP, other scanners", "external: 66 on the patients' scanner",
                                             "they define how asymmetric a normal brain is"], BLUE, BLUE_H, fs=6.8, badge="1")
    ym = (r1 + yb) / 2
    arrow(31.5, ym, 35.2, ym); arrow(68.5, ym, 64.8, ym)
    line(50, yb, 50, yb - 1.3); line(25.25, yb - 1.3, 74.75, yb - 1.3)
    lane_top = yb - 5.3
    arrow(25.25, yb - 1.3, 25.25, lane_top + 2.3); arrow(74.75, yb - 1.3, 74.75, lane_top + 2.3)
    ax.text(25.25, lane_top + 1.15, "A  Regional route: one value per brain region", ha="center", va="center", fontsize=7.9, fontweight="bold", color="#1d5c4d")
    ax.text(74.75, lane_top + 1.15, "B  Voxel-wise route: a map of the whole brain", ha="center", va="center", fontsize=7.9, fontweight="bold", color="#3f6b1f")

    # ---- 3: the two routes, four components each -------------------------------------------------------------------------------
    GAP = 1.75
    def lane(x, steps, fc, hc):
        yy = lane_top
        for k, (badge, title, lines) in enumerate(steps):
            yy2 = box(x, yy, 46.5, title, lines, fc, hc, fs=6.8, badge=badge)
            if k < len(steps) - 1:
                arrow(x + 23.25, yy2, x + 23.25, yy2 - GAP)
            yy = yy2 - GAP
        return yy2
    ya = lane(2, [
        ("A1", "Regions", ["37 left–right pairs: hippocampus, amygdala, thalamus and",
                           "34 cortical regions (Desikan–Killiany atlas);",
                           "mean blood flow $L_i$ and $R_i$ of pair $i$"]),
        ("A2", "Asymmetry index", ["15 formulas; principal:  LI$_i$ = ($L_i$ − $R_i$) / ($L_i$ + $R_i$)",
                                   "the 3 best-ranked ($L_i$ − $R_i$ ;  $L_i$ / $R_i$ ;  Glass's Δ) were carried",
                                   f"through every later step: results within {spread} of {n} patients of LI"]),
        ("A3", "Aggregation", ["37 values → one score per patient; 9 scores, e.g.",
                               "$S$ = Σ LI$_i$ |LI$_i$| / Σ |LI$_i$|  over all, temporal or mesial pairs;",
                               "its sign names the side with the lower blood flow"]),
        ("A4", "Reference to controls", ["is this asymmetry larger than in healthy people?",
                                         "$z$ of every region against the controls, then the index",
                                         "$\\bar{z}_{\\mathrm{AI}_z}$ = mean over the 37 pairs (z first, Fig. 1)"]),
    ], TEAL, TEAL_H)
    yb2 = lane(51.5, [
        ("B1", "Asymmetry map", ["AI($v$) = 200 [CBF($v$) − CBF($\\bar{v}$)] / [CBF($v$) + CBF($\\bar{v}$)]",
                                 "$z_{\\mathrm{AI}}$($v$) = [AI($v$) − μ($v$)] / σ($v$),  μ and σ from the controls",
                                 "of the patient's age band"]),
        ("B2", "Thresholding", ["which voxels count as abnormal? 13 methods: fixed |$z$|,",
                                "FDR, Bonferroni, TFCE, random field, permutation, mixture,",
                                f"Otsu, quality masks; they keep {cov.min():.1f}–{cov.max():.0f} % of the map"]),
        ("B3", "Clusters and tiers", ["connected voxels (≥ 50) at |$z_{\\mathrm{AI}}$| ≥ 1.96; a cluster and its",
                                      "mirror image count once; research, clinical and surgical",
                                      "tiers keep clusters with a peak |$z_{\\mathrm{AI}}$| ≥ 3, 4 and 5"]),
        ("B4", "Direction and decision rule", ["each side's own $z$ against controls: hypo-, hyperperfused,",
                                               "mixed or subtle; rule: temporal clusters first, the side with",
                                               "more cluster volume → strong, moderate or weak call"]),
    ], GREEN, GREEN_H)
    assert abs(ya - yb2) < 0.2, (ya, yb2)                     # the two lanes end at the same height

    # ---- 4: side call, checked on controls --------------------------------------------------------------------------------------
    line(25.25, ya, 25.25, ya - 1.4); line(74.75, ya, 74.75, ya - 1.4); line(25.25, ya - 1.4, 74.75, ya - 1.4); arrow(50, ya - 1.4, 50, ya - 2.9)
    y4 = box(2, ya - 2.9, 96, "Call a side, and check the call on healthy controls",
             ["side = sign of the statistic (the side with the lower blood flow is the suspected one); a confident call only beyond the",
              "range of 95 % of the controls; every rule is also run on each control, where any call is a false positive;",
              "hippocampal volume (T1, FSL FIRST) can be read first and the perfusion index used when it is normal (sequential rule)"],
             VIOLET, VIOLET_H, fs=6.9, badge="3")
    arrow(50, y4, 50, y4 - 1.7)
    y5 = box(2, y4 - 1.7, 96, "Score against the reference side",
             ["reference = side agreed by the epilepsy team (in-house; invasive recording or histology in 5) or the clinical consensus and",
              "resection (external); counts of agreement, balanced accuracy and the 'always the majority side' baseline, with confidence intervals"],
             GREY, GREY_H, fs=6.9, badge="4")
    arrow(50, y5, 50, y5 - 1.7)
    box(2, y5 - 1.7, 96, "What came out (external cohort)",
        [f"A, control-referenced regional index: correct side in {int(zf['correct_calls'])} of {n} (balanced accuracy {zf['balanced_acc']:.2f}); "
         f"with hippocampal volume first {int(sq['correct'])} of {n} ({sq['balanced']:.2f})",
         f"B, cluster rule: correct side in {int(rule['correct_calls'])} of {n} ({rule['balanced_acc']:.2f}), no better than the majority side "
         f"({int(maj['correct_calls'])} of {n}); it calls a side in {100 * ctl_called:.0f} % of healthy controls",
         "why: averaging over a region and controls from the same scanner lower the noise; 13 in-house patients cannot separate the methods"],
        ROSE, ROSE_H, fs=6.9, badge="5")
    print(f"fig_study_workflow: z-first {int(zf['correct_calls'])}/{n} ({zf['balanced_acc']:.2f}), sequential {int(sq['correct'])}/{n} ({sq['balanced']:.2f}), "
          f"rule {int(rule['correct_calls'])}/{n} ({rule['balanced_acc']:.2f}), majority {int(maj['correct_calls'])}, controls called {ctl_called:.2f}, "
          f"coverage {cov.min():.1f}-{cov.max():.1f} %, top-3 spread {spread} (min p {p_min:.2f}), bottom y = {y5 - 1.7 - (TH + 3 * LN + PADY):.1f}")
    fig.savefig(FIG / "fig_study_workflow.png", dpi=300, bbox_inches="tight", pad_inches=0.04)
    fig.savefig(FIG / "fig_study_workflow.pdf", bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)


# --------------------------------------------------------------------------
def fig2_calibration():
    rows = []
    # Output of `python symreg/check_full_calibration.py > manuscript/figures/calibration_source.txt`
    txt = (BASE / "manuscript/figures/calibration_source.txt")
    if not txt.exists():
        import subprocess
        txt.write_text(subprocess.run([sys.executable, str(BASE / "symreg/check_full_calibration.py")],
                                      capture_output=True, text=True, check=True).stdout)
    text = txt.read_text()
    for line in text.splitlines():
        parts = line.split()
        if len(parts) >= 4 and parts[0].startswith("P0") and parts[2].endswith("%"):
            rows.append((parts[0], float(parts[2].rstrip("%")), float(parts[3].rstrip("%"))))
    df = pd.DataFrame(rows, columns=["patient", "sym", "orig"]).sort_values("patient")
    txt.write_text(text)
    x = np.arange(len(df))
    fig, ax = plt.subplots(figsize=(7.2, 3.2))
    ax.bar(x - 0.2, df.orig, 0.4, color="#b0b0b0", label="Standard MNI space (naive mirror)")
    ax.bar(x + 0.2, df.sym, 0.4, color="#2b6ca3", label="Symmetric-template space")
    ax.axhline(5, color="k", ls=":", lw=0.8)
    ax.axhline(6.9, color="#2b6ca3", ls="--", lw=0.8)
    ax.text(len(df) - 0.4, 2.2, "nominal two-tailed 5 %", ha="right", fontsize=7)
    ax.text(len(df) - 0.4, 22.5, "control leave-one-out: 6.9 %", ha="right", fontsize=7, color="#2b6ca3")
    ax.set_xticks(x); ax.set_xticklabels(df.patient, rotation=60, fontsize=7.5)
    ax.set_ylabel("Grey-matter voxels with |zAI| >= 1.96 (%)")
    ax.set_ylim(0, 55)
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIG / "fig2_calibration.png", dpi=300)
    fig.savefig(FIG / "fig2_calibration.pdf")
    plt.close(fig)
    print(df.to_string(index=False), "\nmean orig %.1f  sym %.1f" % (df.orig.mean(), df.sym.mean()))


# --------------------------------------------------------------------------
def cluster_class_volume(pid: str, peak=4.0, size=100, root: Path | None = None):
    """Rebuild (class volume, z volume) for in-scope clusters at the tier, one member per mirrored
    pair (the member in the hemisphere assigned by the direction rule). class: 1 = hypo, 2 = hyper,
    3 = subtle/mixed; z = z_AI at those voxels (signed). root = .../results_zscore/asymmetry/patients."""
    d = (root or PAT) / pid
    rep = pd.read_csv(d / f"{pid}_asymmetry_cluster_report.csv")
    normed = rep["primary_region"].apply(ci._normalize_region)
    rep["canon"] = normed.apply(lambda t: t[1])
    rep["in_scope"] = rep["canon"].apply(lambda n: bool(n) and n in ci.CLINICAL_NAMES)
    struct = get_structure_3d()
    zmap = nib.load(str(d / f"{pid}_asymmetry_zscore.nii.gz")).get_fdata(dtype=np.float32)
    out = None; zout = np.zeros(zmap.shape, np.float32)
    for direction, fname in (("left-dominant", "left_dominant"), ("right-dominant", "right_dominant")):
        img = nib.load(str(d / f"{pid}_asymmetry_{fname}.nii.gz"))
        mask = img.get_fdata() > 0
        lab, n = ndimage.label(mask, structure=struct)
        if out is None:
            out = np.zeros(mask.shape, np.uint8)
        sub = rep[rep.direction == direction].set_index("cluster_id")
        sizes = ndimage.sum(mask, lab, range(1, n + 1))
        cid = 0
        for i, sz in enumerate(sizes, 1):
            if sz < 50:
                continue
            cid += 1
            if cid not in sub.index:
                continue
            r = sub.loc[cid]
            if abs(r.peak_z) < peak or sz < size or not r.in_scope:
                continue
            if str(r.cluster_hemi) != str(r.ez_side_pred):
                continue
            cls = {"hypo": 1, "hyper": 2}.get(r.direction_class, 3)
            m = lab == i
            out[m] = cls; zout[m] = zmap[m]
    return out, zout, rep


def case_montage(cases, out_name, root: Path | None = None, z_mm=(-24, -12, 0, 12, 30), y_mm=-20,
                 zmax=8.0, title=None):
    """Lightbox montage in the style of PET/ASL z-map papers: axial slices at fixed MNI z (mm) plus one
    coronal slice through the hippocampi, T1 background, the signed z_AI of surviving clinical-tier
    clusters shown as a continuous colour (cool = hypoperfused side, warm = hyperperfused side,
    gray = subtle), colour bars, L/R markers, neurological orientation (image left = left hemisphere).
    cases: list of (patient_id, row_label)."""
    plt.rcParams.update({"font.family": ["Liberation Sans", "DejaVu Sans"]})
    img = nib.load(str(T1)); aff = img.affine; t1 = img.get_fdata(); t1 = t1 / np.percentile(t1[t1 > 0], 99)
    inv = np.linalg.inv(aff)
    def idx(xyz):
        return np.round(inv @ np.array([*xyz, 1]))[:3].astype(int)
    zi = [int(idx((0, 0, z))[2]) for z in z_mm]; yi = int(idx((0, y_mm, 0))[1])
    n = len(cases); ncol = len(z_mm) + 1
    fig = plt.figure(figsize=(7.2, 1.42 * n + 0.75))
    gs = fig.add_gridspec(n, ncol, left=0.075, right=0.90, top=0.95 if title is None else 0.92, bottom=0.07, wspace=0.03, hspace=0.06)
    cool = plt.get_cmap("Blues"); warm = plt.get_cmap("Reds"); UP = 3
    def rgba_of(cls2d, z2d):
        rgba = np.zeros(cls2d.shape + (4,))
        a = np.clip((np.abs(z2d) - 3.0) / (zmax - 3.0), 0.25, 1.0)      # colour intensity from |z| 3 .. zmax
        m1, m2, m3 = cls2d == 1, cls2d == 2, cls2d == 3
        rgba[m1] = cool(0.45 + 0.55 * a[m1]); rgba[m2] = warm(0.45 + 0.55 * a[m2]); rgba[m3] = (0.6, 0.6, 0.6, 1)
        rgba[..., 3] = (cls2d > 0).astype(float)
        return rgba
    for r, (pid, label) in enumerate(cases):
        vol, zv, _ = cluster_class_volume(pid, root=root)
        for c in range(ncol):
            ax = fig.add_subplot(gs[r, c])
            if c < len(z_mm):
                bg = t1[::-1, :, zi[c]].T; cl = vol[::-1, :, zi[c]].T; zz = zv[::-1, :, zi[c]].T
            else:
                bg = t1[::-1, yi, :].T; cl = vol[::-1, yi, :].T; zz = zv[::-1, yi, :].T
            # upsample the slices (3x) so that the embedded images are sharp in the PDF/PNG:
            # bilinear for the anatomy, nearest for the cluster labels and their z values
            bg = ndimage.zoom(bg, UP, order=1); cl = ndimage.zoom(cl, UP, order=0); zz = ndimage.zoom(zz, UP, order=0)
            ax.imshow(bg, cmap="gray", origin="lower", vmin=0, vmax=1, interpolation="bilinear")
            ax.imshow(rgba_of(cl, zz), origin="lower", interpolation="nearest")
            ax.set_facecolor("black"); ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values(): sp.set_visible(False)
            if r == 0:
                ax.set_title(f"z = {z_mm[c]:+d} mm" if c < len(z_mm) else f"y = {y_mm:+d} mm", fontsize=6.5, pad=2)
            ax.text(0.03, 0.04, "L", color="white", fontsize=6, transform=ax.transAxes, ha="left", va="bottom")
            ax.text(0.97, 0.04, "R", color="white", fontsize=6, transform=ax.transAxes, ha="right", va="bottom")
            if c == 0:
                ax.text(-0.06, 0.5, label, transform=ax.transAxes, rotation=90, ha="right", va="center", fontsize=6.3)
    # colour bars
    import matplotlib as mpl
    cax1 = fig.add_axes([0.915, 0.55, 0.012, 0.32]); cax2 = fig.add_axes([0.915, 0.12, 0.012, 0.32])
    mpl.colorbar.ColorbarBase(cax1, cmap=mpl.colors.ListedColormap(warm(np.linspace(0.45, 1.0, 64))), norm=mpl.colors.Normalize(3, zmax), orientation="vertical")
    mpl.colorbar.ColorbarBase(cax2, cmap=mpl.colors.ListedColormap(cool(np.linspace(0.45, 1.0, 64))), norm=mpl.colors.Normalize(3, zmax), orientation="vertical")
    cax1.set_title("hyper\n$|z_{\\mathrm{AI}}|$", fontsize=5.8, pad=3); cax2.set_title("hypo\n$|z_{\\mathrm{AI}}|$", fontsize=5.8, pad=3)
    for cax in (cax1, cax2):
        cax.tick_params(labelsize=5.5, length=2)
    fig.text(0.5, 0.015, "Neurological convention (image left = left hemisphere); clinical tier (peak $|z_{\\mathrm{AI}}| \\geq 4$, $\\geq$ 100 voxels, 37 region pairs); one member per mirrored pair, drawn in the hemisphere assigned by the direction rule; gray = subtle",
             ha="center", fontsize=5.8, color="#444444")
    if title:
        fig.suptitle(title, fontsize=8, y=0.985)
    fig.savefig(FIG / f"{out_name}.png", dpi=400, bbox_inches="tight")
    fig.savefig(FIG / f"{out_name}.pdf", bbox_inches="tight", dpi=400)
    plt.close(fig)


def fig3_cases(cases):
    """Fig. 3: four representative in-house cases (kept for the main text)."""
    case_montage(cases, "fig3_representative_cases")


def figS2_chalfont_cases(n_concordant=4):
    """Fig. S2: external cohort, patients called by the regional temporal statistic at the calibrated 5 % control FP
    threshold: the n_concordant strongest concordant calls (largest |z̄_temporal|) and every discordant call. Row labels:
    pathology, clinical lobe and side, z̄_temporal and the voxel-wise rule's call. Data: misdetected/chalfont/cases.csv
    (93 unilateral; regional_z_stat, regional_z_cal), maps from external_chalfont/results_zscore/asymmetry/patients."""
    c = pd.read_csv(BASE / "ez_analysis_mdt/misdetected/chalfont/cases.csv")
    c = c[c.ref.isin(["L", "R"]) & c.regional_z_cal.isin(["L", "R"])].copy()
    c["ok"] = c.regional_z_cal == c.ref; c["absz"] = c.regional_z_stat.abs()
    c = c.sort_values(["ok", "absz"], ascending=[False, False])
    rows = pd.concat([c[c.ok].head(n_concordant), c[~c.ok]])
    def path(d):
        d = re.sub(r" \[histology\]| \(suspected\)", "", str(d))
        return {"MRI-negative": "MRI-neg.", "gliosis/ischaemic damage": "gliosis"}.get(d, d)
    cases = [(r.id, f"{r.id}: {path(r.diagnosis)}, {r.ref_lobe} {r.ref}\n$\\bar{{z}}_{{temp}}$ {r.regional_z_stat:+.1f}; call {r.rule_strength}")
             for r in rows.itertuples()]
    wrong = ", ".join(rows[~rows.ok].id)
    case_montage(cases, "figS2_chalfont_cases", root=BASE / "external_chalfont/results_zscore/asymmetry/patients",
                 title=f"External cohort: calibrated regional calls, the {n_concordant} strongest concordant and the discordant ({wrong})")


# --------------------------------------------------------------------------
def fig4_enhanced(stat="Z_all37"):
    """Fig. 4: calibrated regional statistic per patient, by reference side, for the Chalfont and in-house
    cohorts, with the leave-one-out control distribution and the calibrated call threshold (95th percentile
    of |statistic| in controls). Default (2026-12-09): the z-first index Z_all37 (each side's z against the
    controls, percentile ratio, mean over the 37 pairs); stat="R_temporal" draws the LI-first temporal
    statistic of the earlier version. Data: ez_analysis_mdt/v2/<dataset>/."""
    xlab = {"Z_all37": "z-first regional index  $\\bar{z}_{\\mathrm{AI}_z}$  (control SD units)",
            "R_temporal": "regional temporal statistic  $\\bar{z}_{\\mathrm{temporal}}$  (control SD units)"}[stat]
    plt.rcParams.update({"font.family": ["Liberation Sans", "DejaVu Sans"]})
    V2 = BASE / "ez_analysis_mdt/v2"
    COL = {"L": "#2b6cb0", "R": "#c05621"}; MARK = {"L": "o", "R": "s"}
    INK, MUTED = "#1f1f1f", "#6b6b6b"
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.3), gridspec_kw={"width_ratios": [2.4, 1]})
    for ax, (ds, title) in zip(axes, [("chalfont", "Chalfont: 93 unilateral patients, 66 same-scanner controls"),
                                      ("inhouse", "In-house: 13 patients, HCP controls")]):
        pat = pd.read_csv(V2 / ds / "R_patients.csv"); loo = pd.read_csv(V2 / ds / "R_loo_controls.csv")
        summ = pd.read_csv(V2 / ds / "summary.csv").set_index("statistic")
        thr = float(np.nanpercentile(np.abs(loo[stat]), 95))
        pat = pat[pat.ez.isin(["L", "R"])]
        rng = np.random.default_rng(0)
        rows = [("controls\n(leave-one-out)", loo[stat].values, None),
                ("reference R", pat[pat.ez == "R"][stat].values, "R"),
                ("reference L", pat[pat.ez == "L"][stat].values, "L")]
        for y, (lab, vals, side) in enumerate(rows):
            jit = rng.uniform(-0.18, 0.18, len(vals))
            if side is None:
                ax.scatter(vals, y + jit, s=9, color="#9a9a9a", alpha=0.7, linewidths=0, zorder=2)
            else:
                ax.scatter(vals, y + jit, s=16, color=COL[side], marker=MARK[side], alpha=0.85,
                           linewidths=0.4, edgecolors="white", zorder=3)
                ok = (vals < 0) if side == "L" else (vals > 0)
                called = np.abs(vals) >= thr; okc = ok & called
                ax.text(5.05, y, f"{ok.sum()}/{len(vals)} by sign\n{okc.sum()}/{called.sum()} called",
                        fontsize=6.3, color=INK, va="center", ha="left")
        ax.axvline(0, color="#bdbdbd", lw=0.8, zorder=1)
        for t in (-thr, thr):
            ax.axvline(t, color=INK, lw=0.8, ls=(0, (3, 2)), zorder=1)
        ax.axvspan(-thr, thr, color="#f0f0f0", zorder=0)
        ax.set_yticks(range(3)); ax.set_yticklabels([r[0] for r in rows], fontsize=7)
        ax.set_xlim(-5, 5); ax.set_ylim(-0.6, 2.6)
        ax.set_xlabel(xlab, fontsize=7)
        ax.set_title(title, fontsize=7.2, loc="left", color=INK, pad=4)
        ax.tick_params(labelsize=6.5, length=2, color="#9a9a9a")
        for sp in ("top", "right"): ax.spines[sp].set_visible(False)
        for sp in ("left", "bottom"): ax.spines[sp].set_color("#9a9a9a")
        ax.text(-thr - 0.1, 2.55, f"call threshold \u00b1{thr:.2f}\n(95th pct. of controls)", fontsize=6, color=MUTED, ha="right", va="top")
        if ds == "chalfont":
            ax.text(-4.9, -0.5, "\u2190 left lower (predicts left EZ)", fontsize=6, color=MUTED, ha="left")
            ax.text(4.9, -0.5, "right lower (predicts right EZ) \u2192", fontsize=6, color=MUTED, ha="right")
        else:
            ax.text(-4.9, -0.5, "\u2190 left lower", fontsize=6, color=MUTED, ha="left")
            ax.text(4.9, -0.5, "right lower \u2192", fontsize=6, color=MUTED, ha="right")
    h = [plt.Line2D([], [], marker="o", color=COL["L"], ls="", ms=4, label="reference side left"),
         plt.Line2D([], [], marker="s", color=COL["R"], ls="", ms=4, label="reference side right"),
         plt.Line2D([], [], marker="o", color="#9a9a9a", ls="", ms=3, label="healthy control")]
    fig.legend(handles=h, fontsize=6.3, frameon=False, loc="lower center", bbox_to_anchor=(0.5, -0.01), ncol=3, handletextpad=0.3, columnspacing=1.4)
    plt.tight_layout(w_pad=1.5, rect=(0, 0.05, 1, 1))
    fig.savefig(FIG / "fig4_enhanced_estimator.png", dpi=300, bbox_inches="tight")
    fig.savefig(FIG / "fig4_enhanced_estimator.pdf", bbox_inches="tight")
    plt.close(fig)


# --------------------------------------------------------------------------
def figS_zfirst_forms():
    """Fig. S (index forms): the three ways of turning two control-referenced z-scores (z_L, z_R) into an asymmetry index,
    over the (z_L, z_R) plane. (a) the direct ratio reverses its sign wherever z_L + z_R < 0 (hatched) and diverges on
    the line z_L = -z_R; (b) |z| in the denominator restores the sign but saturates at +-1 in two whole quadrants;
    (c) the percentile ratio (P = Phi(z)) is bounded, has the sign of z_L - z_R everywhere, and is largest when both
    sides lie low. Blue = left lower (predicts a left EZ)."""
    from scipy.stats import norm
    plt.rcParams.update({"font.family": ["Liberation Sans", "DejaVu Sans"], "mathtext.fontset": "dejavusans"})
    INK, MUTED = "#1f1f1f", "#6b6b6b"
    g = np.linspace(-3, 3, 601); ZL, ZR = np.meshgrid(g, g, indexing="xy")
    with np.errstate(divide="ignore", invalid="ignore"):
        forms = [("a  Direct ratio", r"$\frac{z_L - z_R}{z_L + z_R}$", (ZL - ZR) / (ZL + ZR), "sign reversed where $z_L + z_R < 0$"),
                 ("b  Absolute-value ratio", r"$\frac{z_L - z_R}{|z_L| + |z_R|}$", (ZL - ZR) / (np.abs(ZL) + np.abs(ZR)), r"$\pm 1$ whenever the sides differ in sign"),
                 ("c  Percentile ratio (adopted)", r"$\mathrm{AI}_z = \frac{P_L - P_R}{P_L + P_R},\ P = \Phi(z)$",
                  (norm.cdf(ZL) - norm.cdf(ZR)) / (norm.cdf(ZL) + norm.cdf(ZR)), "bounded; sign of $z_L - z_R$")]
    fig, axes = plt.subplots(1, 3, figsize=(11.4, 4.25), gridspec_kw=dict(wspace=0.16))
    for ax, (title, formula, V, note) in zip(axes, forms):
        im = ax.imshow(np.clip(V, -1, 1), origin="lower", extent=(-3, 3, -3, 3), cmap="RdBu_r", vmin=-1, vmax=1, interpolation="bilinear")
        ax.plot([-3, 3], [-3, 3], color=INK, lw=0.9)                                   # z_L = z_R: no asymmetry
        if title.startswith("a"):
            ax.plot([-3, 3], [3, -3], color=INK, lw=0.9, ls=(0, (3, 2)))                # z_L = -z_R: denominator zero
            ax.fill([-3, 3, -3], [-3, -3, 3], facecolor="none", edgecolor=INK, hatch="////", lw=0, alpha=0.35)
        ex = (-2.0, -0.1); val = {"a": (ex[0] - ex[1]) / (ex[0] + ex[1]), "b": (ex[0] - ex[1]) / (abs(ex[0]) + abs(ex[1])),
                                  "c": (norm.cdf(ex[0]) - norm.cdf(ex[1])) / (norm.cdf(ex[0]) + norm.cdf(ex[1]))}[title[0]]
        ax.plot(*ex, "o", ms=6.5, mfc="white", mec=INK, mew=1.3)
        ax.annotate(f"$z_L=-2,\\ z_R=-0.1$\nindex = {val:+.2f}", ex, xytext=(-0.35, -2.25), fontsize=8.5, color=INK,
                    arrowprops=dict(arrowstyle="-", color=INK, lw=0.8), bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=MUTED, lw=0.6))
        ax.set_title(title, loc="left", fontsize=10.5, fontweight="bold", color=INK, pad=44)
        ax.text(0.0, 1.085, formula, transform=ax.transAxes, fontsize=12.5, color=INK, va="bottom")
        ax.text(0.0, 1.02, note, transform=ax.transAxes, fontsize=8.5, color=MUTED, va="bottom")
        ax.set_xlabel("$z_L$  (left side against the controls)", fontsize=9); ax.set_xticks(range(-3, 4)); ax.set_yticks(range(-3, 4)); ax.tick_params(labelsize=8)
        if not title.startswith("a"):   # in (a) the colour does not follow the side, which is the point of the panel
            ax.text(-2.85, 2.6, "left lower", color="white", fontsize=8.5, fontweight="bold"); ax.text(1.35, -2.85, "right lower", color="white", fontsize=8.5, fontweight="bold")
        else:
            ax.text(-2.85, 2.6, "left lower", color="white", fontsize=8.5, fontweight="bold"); ax.text(1.35, -0.75, "right lower", color="white", fontsize=8.5, fontweight="bold")
            ax.text(-2.9, 0.55, "left lower,\nread as right", color="white", fontsize=8, fontweight="bold")
            ax.text(-2.88, -2.88, "hatched: sign reversed", color=INK, fontsize=8, fontweight="bold", bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.8))
    axes[0].set_ylabel("$z_R$  (right side against the controls)", fontsize=9)
    cb = fig.colorbar(im, ax=axes, fraction=0.018, pad=0.015); cb.set_label("index (clipped to $\\pm 1$)", fontsize=8.5); cb.ax.tick_params(labelsize=8)
    fig.savefig(FIG / "figS_zfirst_forms.pdf", bbox_inches="tight"); fig.savefig(FIG / "figS_zfirst_forms.png", dpi=300, bbox_inches="tight"); plt.close(fig)
    out = BASE / "visual_analysis/zfirst"; out.mkdir(parents=True, exist_ok=True)
    import shutil; shutil.copy(FIG / "figS_zfirst_forms.png", out / "zfirst_forms.png")
    print("  figS_zfirst_forms")


def figS_zfirst_steps(pid="D018", pair="hippocampus"):
    """Fig. S (z-first index, step by step) for one external patient: (a) each side of one region pair against the 66
    controls -> z_L, z_R -> control percentiles P -> AI_z; (b) AI_z of every pair, standardized against the controls'
    AI_z, and their mean = the z-first index; (c) the index of all 93 unilateral patients and the leave-one-out controls
    with the calibrated no-call zone. Data: v2_features/chalfont (scripts/v2/analyze_v2.py), ez_analysis_mdt/v2/chalfont."""
    from scipy.stats import norm
    sys.path.insert(0, str(BASE / "scripts/v2")); import analyze_v2 as A
    from importlib import import_module
    names = import_module("02_compute_zai").REGION_NAMES; pname = {n: names[l].split("-", 1)[1] for l, _, n in A.PAIRS}
    plt.rcParams.update({"font.family": ["Liberation Sans", "DejaVu Sans"], "mathtext.fontset": "dejavusans"})
    INK, MUTED, LC, RC = "#1f1f1f", "#6b6b6b", "#2b6cb0", "#c05621"
    V2 = BASE / "ez_analysis_mdt/v2/chalfont"; feat = BASE / "v2_features/chalfont"
    pat = pd.read_csv(V2 / "R_patients.csv"); loo = pd.read_csv(V2 / "R_loo_controls.csv"); cids = list(loo.id)
    ctrl = pd.DataFrame([A.side_vector(A.load_roi(feat, c)) for c in cids], index=cids)
    x = pd.Series(A.side_vector(A.load_roi(feat, pid))); z = A.zscore_frame(ctrl, x)
    ai = A.z_first_index(ctrl, x); cai = pd.DataFrame([A.z_first_index(ctrl, ctrl.loc[c], loo_index=c) for c in cids], index=cids)
    zz = A.zscore_frame(cai, ai); zbar = float(zz.mean()); thr = float(np.percentile(loo.Z_all37.abs(), 95))
    assert abs(zbar - float(pat.set_index("id").Z_all37[pid])) < 1e-6
    fig = plt.figure(figsize=(13.2, 4.5)); gs = fig.add_gridspec(1, 3, width_ratios=[1.0, 1.25, 1.25], wspace=0.32)
    a = fig.add_subplot(gs[0]); rng = np.random.default_rng(0)
    for y, (s, col) in enumerate((("R", RC), ("L", LC))):
        k = f"{pair}_{s}"; a.scatter(ctrl[k], y + rng.uniform(-0.16, 0.16, len(ctrl)), s=13, color="#9a9a9a", alpha=0.75, linewidths=0)
        m, sd = ctrl[k].mean(), ctrl[k].std(); a.plot([m - sd, m + sd], [y - 0.3] * 2, color=MUTED, lw=1.4); a.plot(m, y - 0.3, "|", color=MUTED, ms=9)
        a.plot(x[k], y, "D", ms=9, color=col, mec="white", mew=0.8, zorder=5)
        a.text(0.98, y + 0.36, f"$z_{s} = {z[k]:+.2f}$,   $P_{s} = \\Phi(z_{s}) = {norm.cdf(z[k]):.3f}$", transform=a.get_yaxis_transform(), fontsize=9, color=col, ha="right")
    a.set_yticks([0, 1]); a.set_yticklabels(["right", "left"], fontsize=9); a.set_ylim(-0.65, 1.75); a.tick_params(axis="x", labelsize=8)
    a.set_xlabel(f"CBF of the {pname[pair].lower()} (grey: 66 controls, mean $\\pm$ SD)", fontsize=8.5)
    a.set_title(f"a  Each side against the controls ({pid})", loc="left", fontsize=10.5, fontweight="bold", color=INK)
    a.text(0.5, -0.17, f"$\\mathrm{{AI}}_z = \\frac{{P_L - P_R}}{{P_L + P_R}} = {ai[pair]:+.2f}$", transform=a.transAxes, fontsize=12, color=INK, ha="center", va="top")
    for sp in ("top", "right"): a.spines[sp].set_visible(False)
    b = fig.add_subplot(gs[1]); o = zz.sort_values(); yy = np.arange(len(o))
    b.barh(yy, o.values, color=[LC if v < 0 else RC for v in o.values], height=0.72, alpha=0.9)
    b.axvline(0, color=INK, lw=0.8); b.axvline(zbar, color=INK, lw=1.4, ls=(0, (4, 2)))
    b.text(zbar - 0.08, len(o) - 0.3, f"mean over 37 pairs\n$\\bar{{z}}_{{\\mathrm{{AI}}_z}} = {zbar:+.2f}$", fontsize=9, color=INK, ha="right", va="top")
    b.set_yticks(yy); b.set_yticklabels([pname[k].lower() for k in o.index], fontsize=5.6); b.set_ylim(-0.7, len(o) - 0.3); b.tick_params(axis="x", labelsize=8)
    b.set_xlabel("standardized $\\mathrm{AI}_z$ of each pair (negative = left lower)", fontsize=8.5)
    b.set_title("b  One value per pair, then the mean", loc="left", fontsize=10.5, fontweight="bold", color=INK)
    for sp in ("top", "right"): b.spines[sp].set_visible(False)
    c = fig.add_subplot(gs[2]); u = pat[pat.ez.isin(["L", "R"])]
    rows = [("controls\n(leave-one-out)", loo.Z_all37.values, None), ("reference R", u[u.ez == "R"].Z_all37.values, "R"), ("reference L", u[u.ez == "L"].Z_all37.values, "L")]
    c.axvspan(-thr, thr, color="#f0f0f0", zorder=0); c.axvline(0, color="#bdbdbd", lw=0.8, zorder=1)
    for tt in (-thr, thr): c.axvline(tt, color=INK, lw=0.8, ls=(0, (3, 2)), zorder=1)
    for y, (lab, vals, side) in enumerate(rows):
        jit = rng.uniform(-0.18, 0.18, len(vals))
        if side is None:
            c.scatter(vals, y + jit, s=11, color="#9a9a9a", alpha=0.7, linewidths=0, zorder=2)
        else:
            col = LC if side == "L" else RC; ok = (vals < 0) if side == "L" else (vals > 0); called = np.abs(vals) >= thr
            c.scatter(vals, y + jit, s=20, color=col, marker="o" if side == "L" else "s", alpha=0.85, linewidths=0.4, edgecolors="white", zorder=3)
            c.text(4.15, y, f"{ok.sum()}/{len(vals)} by sign\n{(ok & called).sum()}/{called.sum()} called", fontsize=7.5, color=INK, va="center")
    c.plot(zbar, 2.33, "D", ms=9, color=LC, mec=INK, mew=1.0, zorder=6); c.annotate(pid, (zbar, 2.33), xytext=(zbar - 0.2, 2.52), fontsize=8, ha="right", color=INK)
    c.text(0, -0.52, "no-call zone", fontsize=7.5, color=MUTED, ha="center")
    c.set_yticks(range(3)); c.set_yticklabels([r[0] for r in rows], fontsize=8); c.set_xlim(-4, 4); c.set_ylim(-0.65, 2.7); c.tick_params(axis="x", labelsize=8)
    c.set_xlabel("z-first regional index  $\\bar{z}_{\\mathrm{AI}_z}$  (negative = left lower)", fontsize=8.5)
    c.set_title(f"c  Sign = side; call only beyond $\\pm${thr:.2f}", loc="left", fontsize=10.5, fontweight="bold", color=INK)
    for sp in ("top", "right"): c.spines[sp].set_visible(False)
    fig.savefig(FIG / "figS_zfirst_steps.pdf", bbox_inches="tight"); fig.savefig(FIG / "figS_zfirst_steps.png", dpi=300, bbox_inches="tight"); plt.close(fig)
    out = BASE / "visual_analysis/zfirst"; out.mkdir(parents=True, exist_ok=True)
    import shutil; shutil.copy(FIG / "figS_zfirst_steps.png", out / "zfirst_steps.png")
    print(f"  figS_zfirst_steps  {pid}: z_L {z[pair + '_L']:+.2f}, z_R {z[pair + '_R']:+.2f}, AI_z {ai[pair]:+.3f}, zbar {zbar:+.3f}, thr {thr:.3f}")


def fig5_external_cohort():
    """Fig. 5: the external (Chalfont) cohort and pipeline, in the style of Fig. 1."""
    plt.rcParams.update({"font.family": ["Liberation Sans", "DejaVu Sans"],
                         "mathtext.fontset": "custom", "mathtext.rm": "Liberation Sans",
                         "mathtext.it": "Liberation Sans:italic", "mathtext.bf": "Liberation Sans:bold"})
    fig = plt.figure(figsize=(7.2, 5.9))
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 100); ax.set_ylim(0, 100); ax.axis("off")
    EC, INK, MUTED = "#4a4a4a", "#1f1f1f", "#555555"

    def box(x, y, w, h, title, lines, fc, hc, fs=6.8, tfs=7.6, align="left", pad=1.5):
        ax.add_patch(mpatches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.2", fc=fc, ec=EC, lw=0.8, zorder=2))
        top = y + h
        if title:
            th = 5.0
            ax.add_patch(mpatches.FancyBboxPatch((x, y + h - th), w, th, boxstyle="round,pad=0,rounding_size=1.2", fc=hc, ec="none", zorder=3))
            ax.add_patch(mpatches.Rectangle((x, y + h - th), w, th / 2, fc=hc, ec="none", zorder=3))
            ax.text(x + pad, y + h - th / 2, title, ha="left", va="center", fontsize=tfs, fontweight="bold", color=INK, zorder=4)
            top = y + h - th
        body = "\n".join(lines)
        if align == "left":
            ax.text(x + pad, (top + y) / 2, body, ha="left", va="center", fontsize=fs, color=INK, linespacing=1.4, zorder=4)
        else:
            ax.text(x + w / 2, (top + y) / 2, body, ha="center", va="center", fontsize=fs, color=INK, linespacing=1.4, zorder=4)

    def arrow(x0, y0, x1, y1):
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0), zorder=1,
                    arrowprops=dict(arrowstyle="-|>", lw=0.9, color=EC, shrinkA=0, shrinkB=0, mutation_scale=8))

    def line(x0, y0, x1, y1):
        ax.plot([x0, x1], [y0, y1], color=EC, lw=0.9, zorder=1, solid_capstyle="round")

    BLUE, BLUE_H = "#e4edf7", "#c6d8ec"; AMBER, AMBER_H = "#fbf1dc", "#f1dcad"
    TEAL, TEAL_H = "#e1f0ec", "#b9dcd2"; GREEN, GREEN_H = "#e8f1df", "#c7ddb4"
    ROSE, ROSE_H = "#f9e6e0", "#efc5b8"; GREY, GREY_H = "#f3f3f3", "#dcdcdc"

    # ---- row 1: source and acquisition ------------------------------------------------
    box(2, 86, 46, 12.5, "Source: Chalfont Centre for Epilepsy (UCL), retrospective",
        ["3 T GE scanner, same scanner for patients and controls",
         "multi-delay enhanced ASL (eASL): transit-time-corrected CBF (primary),",
         "uncorrected flow (sensitivity); 1.875 \u00d7 1.875 \u00d7 4 mm; MPRAGE T1"], BLUE, BLUE_H)
    box(52, 86, 46, 12.5, "Complete imaging available",
        ["controls 70  |  patients with a discrete MRI lesion 47  |  MRI-negative 53",
         "clinical lateralization from resection, lesion + MDT conclusion,",
         "or presurgical hypothesis; no postoperative outcome"], BLUE, BLUE_H)

    # ---- row 2: QC ---------------------------------------------------------------------
    arrow(25, 86, 25, 82); arrow(75, 86, 75, 82)
    box(2, 66.5, 46, 15.5, "Pre-specified quality rule (before any result was read)",
        ["gray/white ratio \u2265 1.2; GM CBF 15\u2013100 mL/100 g/min; saturation \u2264 1 %;",
         "controls only: left/right GM ratio 0.80\u20131.25",
         "excluded: 3 controls (+1 retest duplicate), 1 patient (technical)",
         "flagged, kept: 2 patients with global L/R imbalance; 3 registration flags"], AMBER, AMBER_H)
    box(52, 66.5, 46, 15.5, "Analyzed cohort",
        ["66 controls: 41 \u00b1 13 y (19\u201366; n = 63); 12 women / 13 men (n = 25)",
         "99 patients: 35 \u00b1 9 y (19\u201360; n = 85); 31 women / 37 men (n = 68)",
         "lesional 47 (hippocampal sclerosis 22) / MRI-negative 52",
         "side L 43 / R 50 / bilateral 6;  temporal 51, frontal 22, other 26",
         "reference: resected 12 / lesion + MDT 35 / clinical hypothesis 52"], GREEN, GREEN_H)

    # ---- row 3: processing --------------------------------------------------------------
    line(25, 66.5, 25, 62.5); line(75, 66.5, 75, 62.5); line(25, 62.5, 75, 62.5); arrow(50, 62.5, 50, 59.5)
    box(2, 46.5, 96, 13, "Identical processing to the in-house pipeline",
        ["ASL \u2192 T1 rigid (FSL flirt)  \u2192  T1 \u2192 left\u2013right symmetric template (flirt + fnirt, 0.8 mm)  \u2192  CBF resampled once",
         "no FreeSurfer: gray matter and the 37 region pairs from a fixed template atlas (voxel-wise mode of the 180 HCP control parcellations)",
         "normative reference: the 66 controls pooled, as pre-specified (age bands of 27\u201329 tested as a sensitivity analysis); every control also scored leave-one-out"], AMBER, AMBER_H)

    # ---- row 4: analyses --------------------------------------------------------------
    arrow(24, 46.5, 24, 42.5); arrow(76, 46.5, 76, 42.5)
    box(2, 22.5, 46, 20, "A   Pre-specified primary endpoint (as implemented)",
        ["voxel-wise $z_{\\mathrm{AI}}$ clusters, production rule, clinical tier, 37-region scope",
         "metric: balanced accuracy vs. majority baseline (0.54), Wilson CI;",
         "bilateral / no call = disagreement",
         "secondary: control false-positive rate of strong/moderate calls",
         "sensitivity: rule \u00d7 tier \u00d7 scope grid, uncorrected flow, QC strata"], TEAL, TEAL_H)
    box(52, 22.5, 46, 20, "B   Control-referenced estimators (post hoc, both cohorts)",
        ["z-first index: side $z$ vs controls → $P$ = Φ($z$) → AI$_z$ = ($P_L$ − $P_R$)/($P_L$ + $P_R$)",
         "→ $\\bar{z}_{\\mathrm{AI}_z}$ over the 37 atlas pairs; LI-first $\\bar{z}_S$ for comparison",
         "8-mm smoothed voxel-wise $z_{\\mathrm{AI}}$ (2.4-mm mirror grid), hypoperfused z-mass",
         "hippocampal volume asymmetry (FSL FIRST) read first: sequential rule",
         "call threshold = 95th percentile of leave-one-out controls (5 % FP)"], GREEN, GREEN_H, fs=6.6)

    # ---- row 5: outputs (read from the Chalfont outputs; in-house values from symreg/PIPELINE_B_FACTS.md) ----
    mm = pd.read_csv(BASE / "ez_analysis_mdt/v2/chalfont/multimetric_comparison.csv").set_index("method")
    cal = json.loads((BASE / "external_chalfont/results_zscore/calibration/calibration_summary.json").read_text())
    rule, strong = mm.loc["voxel rule, clinical tier (any call)"], mm.loc["voxel rule, strong calls only"]
    reg, regc = mm.loc["regional temporal z, sign (always calls)"], mm.loc["regional temporal z, calibrated call (5% FP)"]
    zf, zfc = mm.loc["z-first all-37 index, sign (always calls)"], mm.loc["z-first all-37 index, calibrated call (5% FP)"]
    n = int(rule["n"])
    line(24, 22.5, 24, 18.5); line(76, 22.5, 76, 18.5); line(24, 18.5, 76, 18.5); arrow(50, 18.5, 50, 15.5)
    box(6, 2, 88, 13.5, "Results used in this article",
        [f"z-first regional index {int(zf['correct_calls'])} of {n} (balanced accuracy {zf['balanced_acc']:.2f}, AUC {zf['auc']:.2f}), calibrated calls "
         f"{int(zfc['correct_calls'])} of {int(zfc['n_calls'])};  LI-first temporal statistic {int(reg['correct_calls'])} of {n} ({reg['balanced_acc']:.2f}),",
         f"{int(regc['correct_calls'])} of {int(regc['n_calls'])};  primary rule {int(rule['correct_calls'])} of {n} ({rule['balanced_acc']:.2f}; strong calls "
         f"{int(strong['correct_calls'])} of {int(strong['n_calls'])});  calibration: {cal['control_loo_mean_pct']:.1f} % of gray "
         f"matter beyond |$z_{{\\mathrm{{AI}}}}$| \u2265 1.96 in controls, {cal['patient_mean_pct']:.1f} % in patients",
         "(in-house: 6.9 % / 12.6 %);  an antisymmetric multivariate classifier gave no further gain"], GREY, GREY_H)

    fig.savefig(FIG / "fig5_external_cohort.png", dpi=300, bbox_inches="tight", pad_inches=0.04)
    fig.savefig(FIG / "fig5_external_cohort.pdf", bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)


# --------------------------------------------------------------------------
def figS_workflow():
    """Supplementary workflow figure: every script, its inputs and outputs, in execution order."""
    plt.rcParams.update({"font.family": ["Liberation Sans", "DejaVu Sans"]})
    fig = plt.figure(figsize=(7.2, 9.6))
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 100); ax.set_ylim(0, 100); ax.axis("off")
    EC, INK = "#4a4a4a", "#1f1f1f"
    def box(x, y, w, h, title, lines, fc, hc, fs=5.5, tfs=6.4, pad=1.2):
        ax.add_patch(mpatches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.0", fc=fc, ec=EC, lw=0.7, zorder=2))
        top = y + h
        if title:
            th = 3.2
            ax.add_patch(mpatches.FancyBboxPatch((x, y + h - th), w, th, boxstyle="round,pad=0,rounding_size=1.0", fc=hc, ec="none", zorder=3))
            ax.add_patch(mpatches.Rectangle((x, y + h - th), w, th / 2, fc=hc, ec="none", zorder=3))
            ax.text(x + pad, y + h - th / 2, title, ha="left", va="center", fontsize=tfs, fontweight="bold", color=INK, zorder=4)
            top = y + h - th
        ax.text(x + pad, (top + y) / 2, "\n".join(lines), ha="left", va="center", fontsize=fs, color=INK, linespacing=1.35, zorder=4)
    def arrow(x0, y0, x1, y1):
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0), zorder=1, arrowprops=dict(arrowstyle="-|>", lw=0.8, color=EC, shrinkA=0, shrinkB=0, mutation_scale=7))
    def line(x0, y0, x1, y1):
        ax.plot([x0, x1], [y0, y1], color=EC, lw=0.8, zorder=1)
    BLUE, BLUE_H = "#e4edf7", "#c6d8ec"; AMBER, AMBER_H = "#fbf1dc", "#f1dcad"; TEAL, TEAL_H = "#e1f0ec", "#b9dcd2"
    GREEN, GREEN_H = "#e8f1df", "#c7ddb4"; ROSE, ROSE_H = "#f9e6e0", "#efc5b8"; GREY, GREY_H = "#f3f3f3", "#dcdcdc"; VIOLET, VIOLET_H = "#ece6f4", "#d2c6e6"
    box(2, 90, 47, 9.5, "Inputs, in-house",
        ["Dataset/<P>/: T1w, aparc+aseg, HCP-ASL CBF (MNI, 0.8 mm)",
         "DatasetControls/FM_*/<HC>/: 180 HCP controls, 3 age bands",
         "ez_ground_truth.py (MDT side, certainty); clinical_spreadsheet.xlsx"], BLUE, BLUE_H)
    box(51, 90, 47, 9.5, "Inputs, external (Chalfont)",
        ["<chalfont>/{controls,discrete,negative}/<ID>/: MPRAGE, eASL Flow,",
         "   transit-corrected Flow, GIF parcellation (read-only)",
         "scripts/chalfont/stage_chalfont.py -> metadata/subjects.csv, groups.json"], BLUE, BLUE_H)
    arrow(25, 90, 25, 85.5); arrow(75, 90, 75, 85.5)
    box(2, 75, 47, 10.5, "Symmetric-template registration (symreg/)",
        ["build_sym_template.py -> templates/T1_sym.nii.gz (flip-symmetric T1)",
         "make_jobs.py | xargs -P 8 reg_subject.sh: flirt + fnirt, 197 subjects",
         "-> sym_perf/<ID>_perf_sym.nii.gz, <ID>_aparc_sym.nii.gz"], AMBER, AMBER_H)
    box(51, 75, 47, 10.5, "Registration and QC (scripts/chalfont/)",
        ["asl_quality.py -> qc/asl_quality_perf.csv, metadata/qc_exclusions.json",
         "build_template_atlas.py -> atlas/consensus_parcellation_sym.nii.gz",
         "run_registration.sh / reg_chalfont_subject.sh: ASL->T1 rigid, T1->T1_sym"], AMBER, AMBER_H)
    line(25, 75, 25, 70.5); line(75, 75, 75, 70.5); line(25, 70.5, 75, 70.5); arrow(50, 70.5, 50, 67.5)
    box(2, 47.5, 96, 20, "Pipeline B, voxel-wise  (symreg/run_sym_pipeline.sh | scripts/chalfont/run_chalfont_pipeline.sh; --dataset via dataset_config.py)",
        ["01_build_control_normative.py --sym [--rebuild-group]: control CBF mean/SD per band (Welford), consensus parcellation,",
         "   patient CBF z  ->  results_zscore/groups/<band>/, results_zscore/patients/<ID>/",
         "02_compute_zai.py --sym --group <band>: AI = 200 [CBF(v) - CBF(v_bar)] / [CBF(v) + CBF(v_bar)]; control mean/SD of AI (5 % floor);",
         "   z_AI; clusters at 1.96 / 50 voxels; direction class from per-side CBF z  ->  results_zscore/asymmetry/{groups,patients}/",
         "   (--pseudo-controls: each control scored leave-one-out)",
         "03_clinical_maps.py --sym: gray-matter maps, 37-ROI scope, voxel threshold 3 / 50  ->  results_zscore/clinical/<ID>/",
         "06_clinical_interpretation.py --all: tiers (peak >= 4, extent >= 100 at 1.96), production rule, call strength",
         "   ->  results_zscore/clinical/cohort_concordance.csv and per-patient reports",
         "scripts/clinical_stratified_analysis.py: rule x tier x scope grid  ->  ez_analysis_mdt/clinical_*.csv",
         "scripts/rerun_thresholding_methods.py --sym: methods M1-M13  ->  asymmetry/summary/all_patients_method_summary.csv",
         "Chalfont: scripts/chalfont/calibration_loo.py, collect_summaries.py, evaluate_lateralization.py  ->  lateralization/eval_*.csv"],
        GREEN, GREEN_H, fs=5.2)
    arrow(20, 47.5, 20, 43); arrow(66, 47.5, 66, 43)
    box(2, 27, 37, 16, "Pipeline A, regional (original space)",
        ["scripts/build_comprehensive_asymmetry.py:",
         "   37 ROI means, 15 indices  ->  results_analysis/<P>/",
         "05_roi_discrimination.py: 9 aggregation scores,",
         "   ROC vs MDT  ->  ez_analysis_mdt/",
         "scripts/regional_loocv.py, aggregation_separability.py,",
         "   per_index_discrimination.py"], TEAL, TEAL_H)
    box(41, 27, 57, 16, "Control-referenced regional estimators, v2 (post hoc; scripts/v2/)",
        ["prep_subject_features.py --dataset {inhouse,chalfont}: ROI means (own parcellation",
         "   or atlas), 8-mm smoothed CBF on a mirror-symmetric 2.4-mm grid  ->  v2_features/",
         "analyze_v2.py: z-first index (side z -> percentile P -> AI_z = (P_L - P_R)/(P_L + P_R) -> z-bar_AIz);",
         "   LI-first z-bar_S; smoothed z_AI, z-mass LI_M; leave-one-out calibration (95th pct)  ->  ez_analysis_mdt/v2/",
         "multimetric_comparison.py: call rate, PPV, sensitivities, AUC, LR+, kappa, FP, strata",
         "advanced_lateralization.py (spike): covariate model, antisymmetric classifier, lobes"], VIOLET, VIOLET_H, fs=5.2)
    line(20, 27, 20, 22.5); line(66, 27, 66, 22.5); line(20, 22.5, 66, 22.5); arrow(43, 22.5, 43, 19.5)
    box(2, 8, 47, 11.5, "Audit (scripts/audit/, docs/audit/)",
        ["voxel_noise_budget.py [fwhm]: control SD of AI by region and scale",
         "ai_definitions.py: index forms, z first (region, 8-mm voxel); --cascade top indices; --age reference",
         "volume_ai_chalfont.py: FIRST volumes, sequential rule;  multimetric_comparison.py --cross",
         "symreg/check_full_calibration.py: GM % |z_AI| >= 1.96 per patient",
         "perfusion_z_lateralization.py: analysis 3 on its own, lobe and region localization  ->  perfz/",
         "interactive_viewer.py --misses: every call per patient;  docs/audit/METHODS_AUDIT_2026-10-20.md"], ROSE, ROSE_H, fs=5.2)
    box(51, 8, 47, 11.5, "Manuscript outputs (scripts/make_manuscript_figures.py)",
        ["Fig. 1 framework; Fig. 2 study at a glance; Fig. 3 z-first index (v2 CSVs);",
         "   Fig. 4 sensitivity / specificity / localization; Fig. 5 cases",
         "supplementary figures; tables from the CSVs above",
         "manuscript/Manuscript_Complete.tex  ->  tectonic  ->  PDF"], GREY, GREY_H)
    line(25, 8, 25, 4.5); line(75, 8, 75, 4.5); line(25, 4.5, 75, 4.5); arrow(50, 4.5, 50, 3.6)
    box(8, 0.4, 84, 3.2, None,
        ["Run control: scripts/run_capped.sh <name> <MemoryMax> <log> -- <cmd>;  tests: python -m pytest -q tests;  code: github.com/aminjalali-research/AsymmetryAnalysis"],
        GREY, GREY_H, fs=5.2)
    fig.savefig(FIG / "figS_workflow.png", dpi=300, bbox_inches="tight", pad_inches=0.04)
    fig.savefig(FIG / "figS_workflow.pdf", bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)


def fig5_sens_spec():
    """Main-text Fig. 4 (file fig5_sens_spec): per cohort, (left) patients called on the correct side against healthy controls
    called over every threshold, (middle) share of calls on the correct side against the share of patients called, (right)
    lobe-level localization against the always-temporal answer.  The control-referenced (z-first) regional index is the bold
    curve; its calibrated operating point is read from ez_analysis_mdt/v2/<dataset>/summary.csv.  Redrawn 2026-12-09 in the
    colours of Figs. 1-2 (teal = regional, green = voxel-wise).  Data: ez_analysis_mdt/audit/sens_spec/<dataset>_curves.csv,
    ez_analysis_mdt/perfz/<dataset>/localization.csv, ez_analysis_mdt/v2/chalfont/advanced_localization_li.csv."""
    plt.rcParams.update({"font.family": ["Liberation Sans", "DejaVu Sans"]})
    SS = BASE / "ez_analysis_mdt/audit/sens_spec"; PZ = BASE / "ez_analysis_mdt/perfz"
    INK, MUTED, RULE = "#1f1f1f", "#6b6b6b", "#9a9a9a"
    TEAL, GREEN, SLATE, OCHRE, BAR = "#1b7f72", "#5a9a3c", "#6f86a6", "#b7791f", "#c9c9c9"
    # (curve key, legend label, colour, line width, dash): the principal statistic first and drawn last (on top)
    STATS = [("z-first regional index (all 37)", "Z-first regional index", TEAL, 2.2, "-"),
             ("smoothed z-mass LI (all GM)", "Voxel-wise mass", GREEN, 1.1, "-"),
             ("regional temporal z-bar", "LI-first regional statistic, temporal", SLATE, 1.1, "-"),
             ("perfusion z, temporal mean difference (analysis 3)", "Perfusion z-score", OCHRE, 1.1, (0, (4, 1.5)))]
    def _thesis(ds):       # thesis count rule: right / wrong / no call from the misdetected-cases table, controls called from the rule's own output
        m = pd.read_csv(BASE / f"ez_analysis_mdt/misdetected/{ds}/method_summary.csv").set_index("method").loc["thesis"]
        T = pd.read_csv(BASE / f"ez_analysis_mdt/audit/thesis_roi_rule/{ds}.csv"); c = T[T.kind == "control"]["roi_count_LI"]
        called = int(m.right + m.wrong)
        return dict(sens=m.right / m.n, fp=float(c.notna().mean()), call=called / m.n, acc=m.right / called)     # fp: controls with a region flagged
    def _calibrated(ds):   # the calibrated call of the z-first index as run (95th percentile of leave-one-out controls)
        s = pd.read_csv(BASE / f"ez_analysis_mdt/v2/{ds}/summary.csv").set_index("statistic").loc["Z_all37"]
        return dict(fp=float(s.control_fp_call_rate), sens=s.agree / s.n, call=s.n_called / s.n, acc=(s.agree / s.n_called if s.n_called else np.nan), correct=int(s.agree), called=int(s.n_called))
    fig, axes = plt.subplots(2, 3, figsize=(7.2, 5.3), gridspec_kw={"width_ratios": [1.0, 1.0, 1.05]})
    rows = [("chalfont", "External cohort: 93 patients, 66 controls from the same scanner"), ("inhouse", "In-house cohort: 13 patients, 180 controls scanned elsewhere")]
    for r, (ds, title) in enumerate(rows):
        C = pd.read_csv(SS / f"{ds}_curves.csv"); th = _thesis(ds); cal = _calibrated(ds)
        # ---- left: correct-side calls against controls called
        ax = axes[r, 0]
        ax.fill_between([0, 1], [0, 1], [0, 0], color="#f4f4f4", lw=0)                      # below the diagonal: more controls than patients called
        ax.plot([0, 1], [0, 1], color=RULE, lw=0.7, ls=(0, (3, 2)))
        ax.text(0.80, 0.83, "equal rates", fontsize=5.4, color=MUTED, ha="right", va="bottom", rotation=45, rotation_mode="anchor")
        for key, lab, col, lw, ls in STATS[::-1]:
            c = C[C.statistic == key].sort_values("spec")
            if len(c):
                ax.plot(1 - c.spec, c.sens, color=col, lw=lw, ls=ls, label=lab, drawstyle="steps-post", solid_capstyle="butt")
        ax.scatter([th["fp"]], [th["sens"]], marker="D", s=20, color="#4d4d4d", zorder=6, label="Thesis rule (no controls)")
        ax.scatter([cal["fp"]], [cal["sens"]], s=26, color=TEAL, edgecolor="white", linewidth=0.8, zorder=7, clip_on=False)
        note = (f"calibrated call:\n{cal['correct']} of {cal['called']} correct,\n{100 * cal['fp']:.0f}% of controls called")
        ax.annotate(note, (cal["fp"], cal["sens"]), (0.40, 0.13), fontsize=5.8, color=INK, va="center", ha="left", linespacing=1.25,
                    arrowprops=dict(arrowstyle="-", color=TEAL, lw=0.7, shrinkA=2, shrinkB=3, relpos=(0.0, 0.5)))
        ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_aspect("equal")
        ax.set_xlabel("healthy controls called", fontsize=6.6); ax.set_ylabel("patients called on the correct side", fontsize=6.6)
        ax.set_title("calls against false positives", fontsize=6.8, loc="left", color=MUTED, pad=3)
        # ---- middle: precision against coverage
        ax = axes[r, 1]
        ax.axhline(0.5, color=RULE, lw=0.7, ls=(0, (3, 2))); ax.text(0.99, 0.485, "chance", fontsize=5.4, color=MUTED, ha="right", va="top")
        for key, lab, col, lw, ls in STATS[::-1]:
            c = C[C.statistic == key].sort_values("call_rate")
            if len(c):
                ax.plot(c.call_rate, c.side_acc, color=col, lw=lw, ls=ls, drawstyle="steps-post", solid_capstyle="butt")
        ax.scatter([th["call"]], [th["acc"]], marker="D", s=20, color="#4d4d4d", zorder=6)
        if cal["called"] and cal["acc"] >= 0.3:               # in-house: the single calibrated call was wrong (below the axis range)
            ax.scatter([cal["call"]], [cal["acc"]], s=26, color=TEAL, edgecolor="white", linewidth=0.8, zorder=7)
        ax.set_xlim(0, 1); ax.set_ylim(0.3, 1.02); ax.set_xlabel("patients called", fontsize=6.6); ax.set_ylabel("calls on the correct side", fontsize=6.6)
        ax.set_title("precision against coverage", fontsize=6.8, loc="left", color=MUTED, pad=3)
        # ---- right: lobe-level localization, horizontal bars against the always-temporal answer
        ax = axes[r, 2]
        L = pd.read_csv(PZ / ds / "localization.csv"); L = L[L.basis == "true side"]
        bars = [("Perfusion z-score\nmap", int(L[L.method == "#3 raw"].iloc[0]["hits"]), OCHRE), ("Asymmetry z-score\nmap", int(L[L.method == "#4 |zAI|>=1.96"].iloc[0]["hits"]), GREEN)]
        if ds == "chalfont":
            A = pd.read_csv(BASE / "ez_analysis_mdt/v2/chalfont/advanced_localization_li.csv"); A = A[A.ez_lobe.isin(["temporal", "frontal", "parietal", "occipital"])]
            # side from the antisymmetric multivariate classifier, lobe from its covariate-adjusted z_LI
            bars.append(("Multivariate\nclassifier", int((A.ez_lobe == A.pred_lobe).sum()), SLATE))
        n = int(L.iloc[0]["n"]); base = int(str(L.iloc[0]["majority_lobe"]).split()[1].split("/")[0])
        bars = [("Always temporal\n(no imaging)", base, BAR)] + sorted(bars, key=lambda b_: -b_[1])
        y = 3 - np.arange(len(bars))                             # first bar at the top in both rows
        ax.barh(y, [b_[1] / n for b_ in bars], color=[b_[2] for b_ in bars], height=0.62)
        ax.axvline(base / n, color=RULE, lw=0.7, ls=(0, (3, 2)), zorder=0)
        for yy, (lab, h, col) in zip(y, bars):
            ax.text(h / n + 0.02, yy, f"{h} of {n}", va="center", ha="left", fontsize=6.2, color=INK, zorder=5,
                    bbox=dict(facecolor="white", edgecolor="none", pad=0.8))
        ax.set_yticks(y); ax.set_yticklabels([b_[0] for b_ in bars], fontsize=6.0); ax.set_xlim(0, 1.12); ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
        ax.set_ylim(-0.6, 3.6)                                   # same bar height in both rows (three or four bars)
        ax.set_xlabel("patients with the clinical lobe named", fontsize=6.6)
        ax.set_title(f"lobe-level localization ({n} single-lobe patients)", fontsize=6.8, loc="left", color=MUTED, pad=3)
        for a in axes[r]:
            a.tick_params(labelsize=6, length=2, color=RULE)
            for sp in ("top", "right"): a.spines[sp].set_visible(False)
            for sp in ("left", "bottom"): a.spines[sp].set_color(RULE)
        axes[r, 2].tick_params(axis="y", length=0)
    h, l = axes[0, 0].get_legend_handles_labels(); order = [l.index(s[1]) for s in STATS] + [len(l) - 1]
    fig.legend([h[i] for i in order], [l[i] for i in order], fontsize=6.2, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=2,
               handletextpad=0.6, columnspacing=1.6, handlelength=2.4)
    plt.tight_layout(h_pad=3.0, w_pad=1.3, rect=(0, 0.085, 1, 0.965))
    for r, (ds, title) in enumerate(rows):                       # row headers and panel letters, placed after the layout is fixed
        x0 = axes[r, 0].get_position().x0; y1 = axes[r, 0].get_position().y1
        fig.text(x0 - 0.055, y1 + 0.052, title, fontsize=7.6, fontweight="bold", color=INK, ha="left", va="bottom")
        for k in range(3):
            pos = axes[r, k].get_position()
            fig.text(pos.x0 - (0.055 if k < 2 else 0.115), pos.y1 + 0.012, "abcdef"[3 * r + k], fontsize=8, fontweight="bold", color=INK, ha="left", va="bottom")
    fig.savefig(FIG / "fig5_sens_spec.png", dpi=300, bbox_inches="tight")
    fig.savefig(FIG / "fig5_sens_spec.pdf", bbox_inches="tight")
    plt.close(fig)


def figS_lesion_reference():
    """Fig. S (lesion reference): hand-drawn lesion masks of the external cohort as the voxel-level reference.
    (a) CBF asymmetry between the lesion and its mirror, as a z against the same mask in the 66 controls, by pathology;
    (b) detection at the lesion against the same place in controls; (c) whether the outputs name the lesion's region.
    Data: ez_analysis_mdt/perfz/chalfont/lesion_reference.csv (scripts/audit/perfusion_z_lateralization.py --lesions)."""
    plt.rcParams.update({"font.family": ["Liberation Sans", "DejaVu Sans"]})
    L = pd.read_csv(BASE / "ez_analysis_mdt/perfz/chalfont/lesion_reference.csv"); L = L[L.label_matches_mask == 1]; n = len(L)
    INK, MUTED, HYPO, HYPER, MID, CTL = "#1f1f1f", "#6b6b6b", "#2b6cb0", "#c0392b", "#9aa5b1", "#c9ced6"
    order = [g for g in ("HS", "tumour", "FCD", "cavernoma", "gliosis", "other lesion") if (L.path_group == g).any()]
    fig, ax = plt.subplots(1, 3, figsize=(15.5, 4.5), gridspec_kw=dict(width_ratios=[1.45, 1, 1], wspace=0.95))
    a = ax[0]; a.axhspan(-1.96, 1.96, color="#eef1f5", zorder=0); a.axhline(0, color=MUTED, lw=0.6)
    rng = np.random.default_rng(0)
    for k, g in enumerate(order):
        d = L[L.path_group == g]; x = k + rng.uniform(-0.17, 0.17, len(d)); col = d.dir_lesion.map({"hypo": HYPO, "hyper": HYPER}).fillna(MID)
        a.scatter(x, d.ai_lesion_z.clip(-8, 8), c=list(col), s=34, edgecolor="white", linewidth=0.6, zorder=3)
        for xx, zz in zip(x, d.ai_lesion_z):
            if abs(zz) > 8: a.annotate(f"{zz:+.0f}", (xx, np.sign(zz) * 8), xytext=(5, 0), textcoords="offset points", fontsize=7.5, color=MUTED, va="center")
        a.text(k, -9.4, f"{int((d.ai_lesion_z < 0).sum())}/{len(d)} lower", ha="center", fontsize=8, color=INK)
    a.set_xticks(range(len(order))); a.set_xticklabels([f"{g}\n(n = {(L.path_group == g).sum()})" for g in order], fontsize=8.5)
    a.set_ylim(-10.3, 8.8); a.set_ylabel("lesion vs mirror CBF asymmetry\n(z against the same mask in 66 controls)")
    a.text(-0.4, 7.6, "lesion higher than its mirror (hyper)", fontsize=8, color=HYPER); a.text(-0.4, -7.9, "lesion lower than its mirror (hypo)", fontsize=8, color=HYPO)
    a.text(len(order) - 0.45, 1.3, "control range", ha="right", fontsize=7.5, color=MUTED)
    a.set_title(f"a  Direction at the drawn lesion: lower in {int((L.ai_lesion_z < 0).sum())} of {n},\n    beyond the control range hypo {int((L.dir_lesion == 'hypo').sum())}, hyper {int((L.dir_lesion == 'hyper').sum())}", loc="left", fontsize=9.5, color=INK)
    b = ax[1]
    items = [("flagged share of the lesion\nabove the control 95th pct.", L.zai_frac_beyond_controls.mean(), 0.05), ("largest cluster pair\nat the lesion", (L.rank_pair_at_lesion == 1).mean(), L.ctrl_top1.mean()),
             ("one of the 3 largest pairs\nat the lesion", (L.rank_pair_at_lesion <= 3).mean(), L.ctrl_top3.mean()), ("any cluster\ninside the lesion", L.zai_hit.mean(), L.ctrl_hit.mean())]
    y = np.arange(len(items))[::-1]
    b.barh(y + 0.19, [v for _, v, _ in items], 0.36, color=HYPO, label="patients, own lesion"); b.barh(y - 0.19, [c for _, _, c in items], 0.36, color=CTL, label="controls, same place")
    for yy, (_, v, c) in zip(y, items):
        b.text(v + 0.02, yy + 0.19, f"{int(round(v * n))}/{n}", va="center", fontsize=8.5, color=INK); b.text(c + 0.02, yy - 0.19, f"{100 * c:.0f} %", va="center", fontsize=8.5, color=MUTED)
    b.set_yticks(y); b.set_yticklabels([t for t, _, _ in items], fontsize=8.5); b.set_xlim(0, 1.3); b.set_xlabel("proportion"); b.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.45, -0.17), ncol=2)
    b.set_title("b  Asymmetry z-map at the lesion\n    against the same place in controls", loc="left", fontsize=9.5, color=INK)
    c = ax[2]
    base = L.ref_top.map(lambda t: t.split("-", 1)[-1]).value_counts(); always = L.ref_regions.map(lambda s_: base.index[0] in [x.split("-", 1)[-1] for x in s_.split(";")]).mean()
    it = [("report: largest cluster's region", L.hit4_top1.mean(), HYPO), ("asymmetry z: most-flagged region", L.share4_top1.mean(), HYPO), ("asymmetry z: 3 most-flagged regions", L.share4_hit3.mean(), HYPO),
          ("perfusion z: 3 most-hypoperfused", L.share3_hit3.mean(), "#3a8f6b"), (f"always '{base.index[0].lower()}'", always, CTL)]
    y = np.arange(len(it))[::-1]; c.barh(y, [v for _, v, _ in it], 0.55, color=[k for _, _, k in it])
    for yy, (_, v, _) in zip(y, it): c.text(v + 0.02, yy, f"{int(round(v * n))}/{n}", va="center", fontsize=8.5, color=INK)
    c.axvline(3 / 37, color=MUTED, lw=0.8, ls=":"); c.text(3 / 37 + 0.015, -0.47, "chance for 3 of 37 regions", fontsize=7.5, color=MUTED)
    c.set_yticks(y); c.set_yticklabels([t for t, _, _ in it], fontsize=8.5); c.set_xlim(0, 1.0); c.set_xlabel("lesion region named (proportion)")
    c.set_title("c  Does the output name the lesion's region?\n    below the most frequent region", loc="left", fontsize=9.5, color=INK)
    for x in ax:
        for sp in ("top", "right"): x.spines[sp].set_visible(False)
        x.tick_params(colors=INK)
    fig.savefig(FIG / "figS_lesion_reference.pdf", bbox_inches="tight"); fig.savefig(FIG / "figS_lesion_reference.png", dpi=300, bbox_inches="tight"); plt.close(fig)
    print("  figS_lesion_reference: n =", n)


def figS_region_localization():
    """Fig. S (region-level localization): does each analysis name a region of the reference (drawn lesion, or the structure named
    in the record) among its top 1 / top 3 of the 37 region pairs? Black ticks: the same ranking on the leave-one-out controls
    (external cohort) or chance (in-house). Data: ez_analysis_mdt/perfz/<dataset>/region_localization.csv
    (scripts/audit/perfusion_z_lateralization.py --regions)."""
    plt.rcParams.update({"font.family": ["Liberation Sans", "DejaVu Sans"]})
    C = pd.read_csv(BASE / "ez_analysis_mdt/perfz/chalfont/region_localization.csv"); I = pd.read_csv(BASE / "ez_analysis_mdt/perfz/inhouse/region_localization.csv")
    INK, MUTED, DARK, LIGHT, GREY = "#1f1f1f", "#6b6b6b", "#2b6cb0", "#9cc0e4", "#c9ced6"
    names = {"report": "report: largest clusters", "share4_z": "asymmetry z: share vs controls", "share3": "perfusion z: hypoperfused share",
             "share3_z": "perfusion z: share, Gaussian z", "li_side": "regional z$_{LI}$, towards the side",
             "hypohyper_pct": "calibrated, hypo or hyper", "hypo_pct": "calibrated perfusion (fix 1 + 2)", "hypo_pct_atrophy": "calibrated + atrophy first (fix 3)", "baseline": "always 'hippocampus'"}
    FIX = {"hypo_pct": "#1a7f4b", "hypo_pct_atrophy": "#1a7f4b", "hypohyper_pct": "#7fb89a"}
    fig, ax = plt.subplots(1, 3, figsize=(15.5, 5.0), gridspec_kw=dict(width_ratios=[1.25, 1.25, 1], wspace=0.12), sharey=True)
    def panel(a, T, tier, title, null):
        d = T[T.reference == tier].set_index("key"); allk = list(names); keys = [k for k in allk if k in d.index]; y = [len(allk) - 1 - allk.index(k) for k in keys]; n = int(d.n.iloc[0])
        for yy, k in zip(y, keys):
            r = d.loc[k]; base = k == "baseline"
            dark, light = ("#8d949e", GREY) if base else (FIX[k], "#b9dcc7") if k in FIX else (DARK, LIGHT)
            a.barh(yy, r.top3 / n, 0.62, color=light); a.barh(yy, r.top1 / n, 0.62, color=dark)
            a.text(r.top3 / n + 0.015, yy, f"{int(r.top1)} | {int(r.top3)}", va="center", fontsize=8.5, color=INK)
            v = r.control_top3 if null == "control" and np.isfinite(r.control_top3) else r.chance_top3
            if not base: a.plot([v, v], [yy - 0.36, yy + 0.36], color=INK, lw=1.6)
        a.set_yticks(range(len(allk))); a.set_yticklabels([names[k] for k in allk[::-1]], fontsize=8.5); a.set_ylim(-0.6, len(allk) - 0.4); a.set_xlim(0, 0.82)
        for k in allk:
            if k not in keys: a.text(0.01, len(allk) - 1 - allk.index(k), "no native volumes" if k == "hypo_pct_atrophy" else "no control asymmetry maps" if k == "share4_z" else "not computed", va="center", fontsize=7.5, color=MUTED)
        a.set_xlabel("patients with a reference region named (proportion)")
        a.set_title(f"{title} (n = {n})", loc="left", fontsize=9.5, color=INK)
        for sp in ("top", "right"): a.spines[sp].set_visible(False)
    panel(ax[0], C, "all with a region reference", "a  External: all region references", "control")
    panel(ax[1], C, "test (record references)", "b  External, held-out test: record references", "control")
    panel(ax[2], I, "all with a region reference", "c  In-house: structure named in the record", "chance")
    h = [mpatches.Patch(color=DARK, label="top 1"), mpatches.Patch(color=LIGHT, label="top 3 (labels: top 1 | top 3)"), mpatches.Patch(color="#1a7f4b", label="calibrated rankings (this revision)"), plt.Line2D([0], [0], color=INK, lw=1.6, label="top 3 in controls at the same regions (a, b) or by chance (c)")]
    fig.legend(handles=h, loc="lower center", ncol=4, frameon=False, fontsize=8.5, bbox_to_anchor=(0.5, -0.07))
    fig.savefig(FIG / "figS_region_localization.pdf", bbox_inches="tight"); fig.savefig(FIG / "figS_region_localization.png", dpi=300, bbox_inches="tight"); plt.close(fig)
    print("  figS_region_localization")


def figS_cross_cohort():
    """Fig. S (method by cohort): balanced accuracy (no call = not right) with patient-bootstrap 95 % CIs for every method on the
    in-house (n = 13) and external (n = 93) cohorts, the always-majority baseline (0.5), and (b) the external cohort by
    pathology. Data: ez_analysis_mdt/v2/cross_cohort/methods.csv (scripts/v2/multimetric_comparison.py --cross)."""
    plt.rcParams.update({"font.family": ["Liberation Sans", "DejaVu Sans"]})
    M = pd.read_csv(BASE / "ez_analysis_mdt/v2/cross_cohort/methods.csv")
    INK, MUTED, IN, CH = "#1f1f1f", "#6b6b6b", "#c0504d", "#2b6cb0"
    short = {"rule": "Cluster rule", "voxel_mass": "Voxel-wise mass", "perfz": "Perfusion z-score",
             "regional_li": "Regional laterality index, fitted cut-off", "regional_z": "LI-first regional statistic, temporal",
             "regional_z_cal": "LI-first regional statistic, calibrated", "regional_z_flow": "LI-first regional statistic, uncorrected flow",
             "hipp_volume": "Hippocampal volume", "hipp_volume_cal": "Hippocampal volume, calibrated",
             "sequential": "Sequential rule: volume, then LI-first statistic (flow)", "thesis": "Thesis rule",
             "thesis_roi": "Thesis regional reading", "thesis_visual": "Thesis visual reading",
             "zfirst": "Z-first regional index", "zfirst_flow": "Z-first regional index, uncorrected flow", "zfirst_cal": "Z-first regional index, calibrated",
             "sequential_zfirst": "Sequential rule: volume, then z-first index"}
    order = ["sequential_zfirst", "sequential", "zfirst", "zfirst_flow", "regional_z_flow", "hipp_volume", "regional_z", "voxel_mass", "perfz", "rule",
             "regional_li", "thesis_roi", "thesis_visual", "thesis", "hipp_volume_cal", "zfirst_cal", "regional_z_cal"]
    order = [k for k in order if k in set(M.method)]
    M = M.set_index("method").loc[order]
    fig, ax = plt.subplots(1, 2, figsize=(14.5, 5.6 * len(order) / 13), gridspec_kw=dict(width_ratios=[1.6, 1], wspace=0.06), sharey=True)
    a = ax[0]; y = np.arange(len(order))[::-1]
    a.axvline(0.5, color=MUTED, lw=1, ls="--", zorder=0)
    for d, col, dy in (("inhouse", IN, 0.17), ("chalfont", CH, -0.17)):
        for yy, (k, r) in zip(y, M.iterrows()):
            if r.get(f"{d}_status") != "evaluated":
                continue
            a.plot([r[f"{d}_bal_lo"], r[f"{d}_bal_hi"]], [yy + dy] * 2, color=col, lw=1.6, alpha=0.8)
            sig = r[f"{d}_p_vs_majority"] < 0.05
            a.plot(r[f"{d}_bal"], yy + dy, "o", ms=6.5, color=col, mfc=col if sig else "white", mew=1.6)
            n = int(r[f"{d}_n"]); a.text(1.02, yy + dy, f"{int(r[f'{d}_right'])}/{n}" + (f", {int(r[f'{d}_no_call'])} n.c." if r[f"{d}_no_call"] else ""),
                                          color=col, fontsize=7.5, va="center")
    a.set_yticks(y); a.set_yticklabels([short[k] for k in order], fontsize=9); a.set_xlim(0, 1.27); a.set_xticks(np.arange(0, 1.01, 0.2))
    a.set_xlabel("balanced accuracy (no call counted as not right), patient-bootstrap 95 % CI", fontsize=9)
    a.set_title("a  Every method on both cohorts", loc="left", fontsize=11, fontweight="bold", color=INK)
    for s in ("top", "right"): a.spines[s].set_visible(False)
    b = ax[1]; groups = [("HS", "#1a7f4b"), ("other_lesion", "#9c6ade"), ("MRI_negative", "#d08c2b")]
    for j, (g, col) in enumerate(groups):
        for yy, (k, r) in zip(y, M.iterrows()):
            v = r.get(f"chalfont_{g}")
            if isinstance(v, str):
                kk, nn = map(int, v.split("/")); b.barh(yy + 0.27 - 0.27 * j, kk / nn, height=0.25, color=col, alpha=0.85)
                b.text(kk / nn + 0.01, yy + 0.27 - 0.27 * j, v, fontsize=6.5, va="center", color=col)
    b.axvline(0.5, color=MUTED, lw=1, ls="--", zorder=0); b.set_xlim(0, 1.12)
    b.set_xlabel("share right in the external cohort (no call = not right)", fontsize=9)
    b.set_title("b  External cohort by pathology", loc="left", fontsize=11, fontweight="bold", color=INK)
    for s in ("top", "right"): b.spines[s].set_visible(False)
    h = [plt.Line2D([0], [0], marker="o", color=IN, lw=1.6, label="in-house, n = 13 (majority 8/13; 12/13 needed for p < 0.05)"),
         plt.Line2D([0], [0], marker="o", color=CH, lw=1.6, label="external, n = 93 (majority 50/93; 59/93 needed)"),
         plt.Line2D([0], [0], marker="o", color=INK, mfc="white", lw=0, label="open: not above the majority baseline; filled: p < 0.05; n.c. = no call"),
         mpatches.Patch(color="#1a7f4b", label="HS (25)"), mpatches.Patch(color="#9c6ade", label="other lesion (21)"), mpatches.Patch(color="#d08c2b", label="MRI-negative (47)")]
    fig.legend(handles=h, loc="lower center", ncol=3, frameon=False, fontsize=8.3, bbox_to_anchor=(0.5, -0.08))
    fig.savefig(FIG / "figS_cross_cohort.pdf", bbox_inches="tight"); fig.savefig(FIG / "figS_cross_cohort.png", dpi=300, bbox_inches="tight"); plt.close(fig)
    out = BASE / "visual_analysis/cross_cohort"; out.mkdir(parents=True, exist_ok=True)
    import shutil; shutil.copy(FIG / "figS_cross_cohort.png", out / "cross_cohort.png")
    print("  figS_cross_cohort")


def figS_viewer_captures():
    """Fig. S (viewer captures): real FSLeyes windows of the interactive viewer for one in-house (P016) and one external
    (D030) patient, the same three menu options per row: 13 = #4 zAI, 16 = #3 perfusion z, 22 = regional z_LI.
    The captures are the unmodified windows saved by `python interactive_viewer.py --subject <ID> --tour`
    (visual_analysis/viewer_tour/<ID>/NN_<option>_fsleyes.png, 1728 x 972 px); each is only cropped below the FSLeyes menu
    bar and toolbars (CROP), keeping the three ortho views, the overlay list and the location panel. The PDF embeds the
    pixels unresampled (interpolation 'none'); the PNG is antialiased to 300 dpi. Row headers and panel subtitles are read
    from the terminal text of the same tour (NN_<option>.txt)."""
    from PIL import Image
    plt.rcParams.update({"font.family": ["Liberation Sans", "DejaVu Sans"]})
    TOUR = BASE / "visual_analysis/viewer_tour"
    CROP = (0, 152, 1728, 951)   # (left, upper, right, lower) window px: rows 0-151 = menu bar + 2 toolbar rows, 951-971 = status bar
    INK, MUTED, EDGE = "#1f1f1f", "#6b6b6b", "#9aa5b1"
    cols = [("13_view_zai_asymmetry_map", "#4 zAI vs controls (voxel vs mirror)", "shown at |zAI| \u2265 1.96"),
            ("16_view_zscore_control_map", "#3 perfusion z vs controls", "one-sided against the controls, shown at |z| \u2265 1.96"),
            ("22_view_regional_normative", "regional z$_{LI}$ vs controls (37 region pairs)",
             "one value per region pair, shown at |z$_{LI}$| \u2265 1")]
    rows = [("a", "P016", "in-house", "right mesial TLE"), ("b", "D030", "external", "left HS + FCD, resected")]
    fig, ax = plt.subplots(2, 3, figsize=(15.5, 6.7))
    fig.subplots_adjust(left=0.01, right=0.99, top=0.86, bottom=0.01, wspace=0.03, hspace=0.45)
    imgs = []
    for r, (row, pid, cohort, dx) in enumerate(rows):
        head = re.search(r"reference (\w+)\s+rule \w+ \(([^)]+)\)", (TOUR / pid / "24_view_all_layers.txt").read_text())
        ref, rule = head.groups() if head else ("?", "?")
        ax[r, 0].annotate(f"{row}  {pid}: {cohort} cohort, {dx} (reference side {ref}); voxel rule {rule}", (0, 1),
                          xycoords="axes fraction", xytext=(0, 45), textcoords="offset points", ha="left", va="bottom",
                          fontsize=11.5, fontweight="bold", color=INK)
        for c, (stem, title, shown) in enumerate(cols):
            im = Image.open(TOUR / pid / f"{stem}_fsleyes.png").convert("RGB")
            if im.size != (1728, 972):
                raise ValueError(f"{pid} {stem}: window {im.size}; CROP assumes 1728 x 972")
            a = ax[r, c]
            imgs.append(a.imshow(np.asarray(im.crop(CROP)), interpolation="none"))
            m = re.search(r"Opened at voxel \((\d+), (\d+), (\d+)\): strongest clinical-tier cluster (\d+): ([^,]+), (\w+), "
                          r"peak zAI ([+-]?[\d.]+)", (TOUR / pid / f"{stem}.txt").read_text())
            sub = (f"option {int(stem[:2])}; cursor: centroid of the strongest clinical-tier cluster\n{m[5]}, {m[6]} class, peak zAI "
                   + f"{float(m[7]):.2f}".replace("-", "\u2212") + f"; {shown}") if m else \
                  f"option {int(stem[:2])}; cursor: image centre (FSLeyes default)\n{shown}"
            a.annotate(f"{row}{c + 1}  {title}", (0, 1), xycoords="axes fraction", xytext=(0, 30), textcoords="offset points",
                       ha="left", va="baseline", fontsize=10.5, fontweight="bold", color=INK)
            a.annotate(sub, (0, 1), xycoords="axes fraction", xytext=(0, 5), textcoords="offset points", ha="left", va="baseline",
                       fontsize=8.5, color=MUTED)
            a.set_xticks([]); a.set_yticks([])
            for sp in a.spines.values():
                sp.set_color(EDGE); sp.set_linewidth(0.6)
    fig.savefig(FIG / "figS_viewer_captures.pdf", bbox_inches="tight")
    for i in imgs:
        i.set_interpolation("antialiased")
    fig.savefig(FIG / "figS_viewer_captures.png", dpi=300, bbox_inches="tight"); plt.close(fig)
    print("  figS_viewer_captures: P016, D030 x options 13, 16, 22")


def figS_region_atlas():
    """Fig. S (where the asymmetry occurs): (a) EZ-side-normalized region map on the symmetric template, external cohort (n = 93):
    each region pair painted with the share of patients whose region is hypoperfused beyond the 95th percentile of the controls,
    ipsilateral to the EZ on the left of the image and contralateral on the right; (b) ipsilateral vs contralateral share per region
    (regions ordered by the difference; control rate dashed; * exact McNemar p < 0.05); (c) the difference by pathology.
    Data: ez_analysis_mdt/perfz/<dataset>/region_atlas.csv (scripts/audit/perfusion_z_lateralization.py --atlas)."""
    import nibabel as nib
    from matplotlib.colors import LinearSegmentedColormap
    plt.rcParams.update({"font.family": ["Liberation Sans", "DejaVu Sans"]})
    A = pd.read_csv(BASE / "ez_analysis_mdt/perfz/chalfont/region_atlas.csv")
    I = pd.read_csv(BASE / "ez_analysis_mdt/perfz/inhouse/region_atlas.csv")
    a = A[A.stratum == "all"].set_index("key")
    sys.path.insert(0, str(BASE / "scripts/v2")); from analyze_v2 import PAIRS
    parc = np.asanyarray(nib.load(str(BASE / "external_chalfont/atlas/consensus_parcellation_sym.nii.gz")).dataobj).astype(np.int32)
    t1 = np.asanyarray(nib.load(str(BASE / "symreg/templates/T1_sym.nii.gz")).dataobj).astype(np.float32)
    aff = nib.load(str(BASE / "symreg/templates/T1_sym.nii.gz")).affine
    val = np.full(parc.shape, np.nan, np.float32)
    for l, r, k in PAIRS:          # left label carries the ipsilateral share, right label the contralateral share
        val[parc == l] = a.at[k, "ipsi_hypo_pct"]; val[parc == r] = a.at[k, "contra_hypo_pct"]
    flip_x = aff[0, 0] < 0          # index 0 = right: reverse axis 0 so the left hemisphere is on the left (neurological view)
    def sl(vol, axis, idx):
        s = np.take(vol, idx, axis=axis)
        if axis != 0 and flip_x: s = s[::-1, :]
        return np.rot90(s)
    cmap = LinearSegmentedColormap.from_list("hypo", ["#f7fbff", "#9ecae1", "#2171b5", "#08306b"]); cmap.set_bad(alpha=0)
    def vox(mm):  # world mm -> voxel index along each axis
        return np.round(np.linalg.inv(aff) @ np.array([*mm, 1]))[:3].astype(int)
    cuts = [("axial z = -20 mm", 2, vox((0, 0, -20))[2]), ("axial z = +2 mm", 2, vox((0, 0, 2))[2]),
            ("coronal y = -20 mm", 1, vox((0, -20, 0))[1]), ("coronal y = +30 mm", 1, vox((0, 30, 0))[1])]
    fig = plt.figure(figsize=(15.5, 9.2))
    gs = fig.add_gridspec(2, 4, height_ratios=[1, 1.25], hspace=0.28, wspace=0.08)
    for j, (title, ax_, idx) in enumerate(cuts):
        ax = fig.add_subplot(gs[0, j])
        ax.imshow(sl(t1, ax_, idx), cmap="gray", vmin=0, vmax=np.percentile(t1[t1 > 0], 99.5))
        im = ax.imshow(np.ma.masked_invalid(sl(val, ax_, idx)), cmap=cmap, vmin=0, vmax=25, alpha=0.88)
        ax.set_title(title, fontsize=9.5); ax.axis("off")
        ax.text(0.02, 0.02, "ipsilateral\n(EZ side)", transform=ax.transAxes, fontsize=8, color="white", va="bottom")
        ax.text(0.98, 0.02, "contra-\nlateral", transform=ax.transAxes, fontsize=8, color="white", va="bottom", ha="right")
        if j == 0:
            ax.text(-0.02, 1.13, "a  Where the region is hypoperfused beyond controls (external, n = 93; EZ side always on the left)",
                    transform=ax.transAxes, fontsize=11, fontweight="bold")
    cb = fig.colorbar(im, ax=fig.axes[:4], fraction=0.015, pad=0.01); cb.set_label("% of patients (controls: about 6 %)", fontsize=8.5)
    # ---- b: ipsi vs contra per region, ordered by the difference
    sub = gs[1, :].subgridspec(1, 2, width_ratios=[3.0, 1.15], wspace=0.30)
    ab = fig.add_subplot(sub[0, 0])
    o = a.sort_values("excess_hypo_pct", ascending=False)
    x = np.arange(len(o))
    ab.bar(x - 0.2, o.ipsi_hypo_pct, 0.4, color="#2171b5", label="ipsilateral to the EZ")
    ab.bar(x + 0.2, o.contra_hypo_pct, 0.4, color="#bdbdbd", label="contralateral")
    ab.plot(x, o.control_hypo_pct, "k--", lw=1, label="controls (leave-one-out)")
    for xi, (k, r) in zip(x, o.iterrows()):
        if r.p_mcnemar_hypo < 0.05:
            ab.text(xi, max(r.ipsi_hypo_pct, r.contra_hypo_pct) + 0.6, "*", ha="center", fontsize=13, fontweight="bold")
    ab.set_xticks(x); ab.set_xticklabels(o.region, rotation=70, fontsize=8, ha="right")
    for t, (k, r) in zip(ab.get_xticklabels(), o.iterrows()):
        t.set_color({"temporal": "#b2182b", "frontal": "#2166ac", "insula_cingulate": "#1a7f4b", "thalamus": "#7b3294"}.get(r.lobe, "#555555"))
    ab.set_ylabel("% of patients beyond the control 95th percentile", fontsize=9)
    ab.set_title("b  Hypoperfusion beyond controls by region, ipsilateral vs contralateral (external, n = 93; * McNemar p < 0.05)",
                 loc="left", fontsize=10, fontweight="bold")
    ab.legend(frameon=False, fontsize=8.5, loc="upper right", ncol=1)
    for s in ("top", "right"): ab.spines[s].set_visible(False)
    # ---- c: difference by stratum (top regions)
    ac = fig.add_subplot(sub[0, 1])
    top = list(o.index[:10]) + ["thalamus", "amygdala"]
    strata = [("all", A, "external\nall (93)"), ("HS", A, "HS\n(25)"), ("other lesion", A, "other\nlesion (21)"), ("MRI-negative", A, "MRI-neg.\n(47)"), ("all", I, "in-house\n(13)")]
    M = np.array([[T[(T.stratum == st)].set_index("key").at[k, "excess_hypo_pct"] for st, T, _ in strata] for k in top])
    P = np.array([[T[(T.stratum == st)].set_index("key").at[k, "p_mcnemar_hypo"] for st, T, _ in strata] for k in top])
    imc = ac.imshow(M, cmap="RdBu", vmin=-25, vmax=25, aspect="auto")
    for i_ in range(M.shape[0]):
        for j_ in range(M.shape[1]):
            ac.text(j_, i_, f"{M[i_, j_]:+.0f}" + ("*" if P[i_, j_] < 0.05 else ""), ha="center", va="center", fontsize=7.5,
                    color="white" if abs(M[i_, j_]) > 15 else "black")
    ac.set_yticks(range(len(top))); ac.set_yticklabels([a.at[k, "region"] for k in top], fontsize=8)
    ac.set_xticks(range(len(strata))); ac.set_xticklabels([s[2] for s in strata], fontsize=7.5)
    ac.set_title("c  Ipsi- minus contralateral (% points)", loc="left", fontsize=10, fontweight="bold")
    fig.savefig(FIG / "figS_region_atlas.pdf", bbox_inches="tight"); fig.savefig(FIG / "figS_region_atlas.png", dpi=300, bbox_inches="tight"); plt.close(fig)
    out = BASE / "visual_analysis/region_atlas"; out.mkdir(parents=True, exist_ok=True)
    import shutil; shutil.copy(FIG / "figS_region_atlas.png", out / "region_atlas.png")
    print("  figS_region_atlas")


if __name__ == "__main__":
    fig1_schematic()
    fig_study_workflow()
    figS_workflow()
    fig4_enhanced()
    fig5_external_cohort()
    fig5_sens_spec()
    fig2_calibration()
    fig3_cases([("P029", "left TLE\nhyperperfusion, concordant"),
                ("P016", "right TLE, MRI-negative\nhypoperfusion, concordant"),
                ("P027", "right TLE\nhypoperfusion, discordant"),
                ("P015", "left TLE\nhyperperfusion, discordant")])
    figS2_chalfont_cases()
    figS_lesion_reference()
    figS_region_localization()
    figS_cross_cohort()
    figS_viewer_captures()
    figS_region_atlas()
    figS_zfirst_forms()
    figS_zfirst_steps()
    print("done")
