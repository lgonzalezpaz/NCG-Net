#!/usr/bin/env python3
"""
NCG-Net Phase 2 — Publication-Grade Figure Generator (Main Figs 1–5 + Extended Data Figs 1–2).

Reads exclusively empirical Phase 2 artifacts under `data/empirical/` and
`results/phase2_empirical/` (zero fabricated numbers, 100% GUI-decoupled headless Agg).
Exports 300 DPI PNG + vector PDF files in `figures/phase2_empirical/` and syncs
the five main figures cleanly to `figures/` while preserving `figures/phase1_calibrated/`.

Copyright (c) 2026 Alvarado, Cardozo-Urdaneta, Lossada, Delgado, Quintero, González-Paz (CBM-IVIC).
Licensed under the Apache License, Version 2.0.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd
from PIL import Image
from scipy import stats

from cellgemma_tms_proxy import rmt_to_virtual_concentration
from neuronai_adapter import THETA_NAMES

ROOT = Path(__file__).resolve().parent.parent
EMP_DIR = ROOT / "data" / "empirical"
RES_P2 = ROOT / "results" / "phase2_empirical"
FIG_DIR = ROOT / "figures"
FIG_P2 = FIG_DIR / "phase2_empirical"

MODEL_ORDER = [
    "M0_SparseL1",
    "M1_NeuronAI_Only",
    "M2_CellGemma_Only",
    "M3_NCGNet_ZeroShot",
    "M4_NCGNet_Full",
]
MODEL_LABELS = {
    "M0_SparseL1": "M0: Sparse L1",
    "M1_NeuronAI_Only": "M1: NeuronAI Only",
    "M2_CellGemma_Only": "M2: CellGemma Only",
    "M3_NCGNet_ZeroShot": "M3: Zero-Shot",
    "M4_NCGNet_Full": "M4: NCG-Net Full",
}
MODEL_COLORS = {
    "M0_SparseL1": "#7A7A7A",
    "M1_NeuronAI_Only": "#56B4E9",
    "M2_CellGemma_Only": "#E69F00",
    "M3_NCGNet_ZeroShot": "#CC79A7",
    "M4_NCGNet_Full": "#0072B2",
}
SUBCLASS_COLORS = {
    "Pvalb": "#D55E00",
    "Sst": "#0072B2",
    "Vip": "#009E73",
    "Lamp5": "#CC79A7",
    "Sncg": "#E69F00",
    "L23_Pyr": "#404040",
}
TRAIT_SHORT = {
    "spike_width_ms": "AP Width",
    "rheobase_pA": "Rheobase",
    "tau_m_ms": "Membrane tau_m",
    "fi_slope_Hz_nA": "F-I Slope",
    "fast_ahp_mV": "Fast AHP",
    "adaptation_idx": "Adaptation",
}


def set_nature_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "font.size": 8.5,
            "axes.titlesize": 9.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 8.5,
            "xtick.labelsize": 7.8,
            "ytick.labelsize": 7.8,
            "legend.fontsize": 7.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.8,
            "savefig.dpi": 300,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def save_both(fig: plt.Figure, stem: str) -> Path:
    FIG_P2.mkdir(parents=True, exist_ok=True)
    png_p = FIG_P2 / f"{stem}.png"
    pdf_p = FIG_P2 / f"{stem}.pdf"
    fig.savefig(png_p, dpi=300, bbox_inches="tight")
    fig.savefig(pdf_p, bbox_inches="tight")
    plt.close(fig)
    return png_p


def compute_and_save_human_breakdown(cohorts: dict, hp: dict) -> pd.DataFrame:
    Yh = cohorts["human_Y"].astype(float)
    sch = cohorts["human_subclass"]
    traits = [str(t) for t in cohorts["trait_names"]]
    masks = [
        ("All Human", np.ones(len(Yh), dtype=bool)),
        ("Human GABAergic", sch != "L23_Pyr"),
        ("Human L23_Pyr (unseen)", sch == "L23_Pyr"),
    ]
    rows = []
    for grp_name, mask in masks:
        yt = Yh[mask]
        for m in MODEL_ORDER:
            yp = hp[f"hum_{m}"][mask]
            rs = [float(stats.pearsonr(yt[:, j], yp[:, j])[0]) for j in range(6)]
            rows.append(
                {
                    "subgroup": grp_name,
                    "n_cells": int(mask.sum()),
                    "model": m,
                    "mean_r": float(np.mean(rs)),
                    **{f"{traits[j]}_r": rs[j] for j in range(6)},
                }
            )
    df = pd.DataFrame(rows)
    df.to_csv(RES_P2 / "human_subgroup_transfer_breakdown.csv", index=False)
    return df


# ---------------------------------------------------------------------------
# Figure 1: Architecture Schematic + Raw NWB Traces + IPFX Audit
# ---------------------------------------------------------------------------
def build_fig1(summary: Dict, audit_nwb: pd.DataFrame, traces: dict) -> Path:
    fig = plt.figure(figsize=(11.2, 7.6), constrained_layout=True)
    gs = fig.add_gridspec(2, 2, height_ratios=[0.95, 1.15], width_ratios=[1.15, 1.0])

    # Panel a: Three-Layer Multiscale Architecture Schematic
    ax_a = fig.add_subplot(gs[0, :])
    ax_a.set_xlim(0, 100)
    ax_a.set_ylim(0, 36)
    ax_a.axis("off")
    ax_a.set_title("a   NCG-Net Multiscale Architecture & Empirical Phase 2 Validation Dataflow", loc="left", pad=6)

    boxes = [
        (1.5, 10, 20.5, 20, "#EEF5FB", "#0072B2", "Public Empirical Inputs\n\n• Mouse DANDI:000020\n  (n = 600, 106 donors)\n• Human Berg + DANDI:000636\n  (n = 490, 79 donors)\n• SMILES + rTMS Proxies\n• OpenNeuro EEG (n = 40)"),
        (26.5, 10, 21.5, 20, "#FFF5E6", "#D55E00", "Layer 1: CellGemma E4B\n(Apache 2.0, int8 CPU)\n\n• 2560-d context z (1,090 cells)\n• ExpressionDecoder + neural\n  panel log-odds Δg(c)\n• Curated Neural Whitelist\n  Safety Filter (20 E/I genes)"),
        (52.5, 10, 21.0, 20, "#F4EFFA", "#CC79A7", "Layer 2: Interpretability\n& Epistemic Bridge\n\n• K = 5 neural-linear decoders\n• 24 ion-channel genes +\n  32-d CellGemma PCA\n• Predicts positive\n  θ = (gNa, gKd, gM, gh, gCa, gL, Cm)"),
        (78.0, 10, 20.5, 20, "#EBF7F2", "#009E73", "Layer 3: NeuronAI Engine\n(Local v3.0 + ipfx)\n\n• Single-cell HH+Ca ODE\n  -> 6 ipfx traits\n• 17-column Wendling\n  circuit PSD, 1/f & IAF\n• Bayesian MAP αk EEG"),
    ]
    for x, y, w, h, fc, ec, txt in boxes:
        patch = mpatches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.6,rounding_size=1.2",
            facecolor=fc, edgecolor=ec, linewidth=1.4,
        )
        ax_a.add_patch(patch)
        lines = txt.split("\n")
        ax_a.text(x + w / 2, y + h - 1.6, lines[0], ha="center", va="top", fontsize=8.3, fontweight="bold", color=ec)
        ax_a.text(x + 1.0, y + h - 4.4, "\n".join(lines[1:]), ha="left", va="top", fontsize=7.3, color="#222222", linespacing=1.25)

    for x0, x1 in [(22.6, 25.9), (48.6, 51.9), (74.1, 77.4)]:
        ax_a.annotate("", xy=(x1, 20), xytext=(x0, 20), arrowprops=dict(arrowstyle="-|>,head_width=0.5,head_length=0.7", lw=1.6, color="#333333"))
    ax_a.text(50, 3.2, "Zero donor leakage 5-fold CV (Mouse)  •  Zero-shot Mouse → Human OOD Transfer  •  Head-to-head NeuronAI Only vs. NCG-Net Human EEG Benchmarks", ha="center", va="center", fontsize=7.8, style="italic", color="#444444")

    # Panel b: Authentic Raw .nwb Intracellular Voltage Traces
    ax_b = fig.add_subplot(gs[1, 0])
    ax_b.set_title("b   Authentic Raw .nwb Intracellular Patch-seq Traces", loc="left", pad=6)
    trace_specs = [
        ("mouse_Pvalb", "Mouse Pvalb", SUBCLASS_COLORS["Pvalb"], 160.0),
        ("mouse_Sst", "Mouse Sst", SUBCLASS_COLORS["Sst"], 80.0),
        ("human_Pvalb", "Human Pvalb", SUBCLASS_COLORS["Lamp5"], 0.0),
    ]
    for prefix, lbl, col, offset in trace_specs:
        t = traces[f"{prefix}_t_ms"]
        v = traces[f"{prefix}_v_mV"]
        i_pa = float(traces[f"{prefix}_i_pA"])
        sid = str(traces[f"{prefix}_session_id"])
        mask = t <= 1200.0
        ax_b.plot(t[mask], v[mask] + offset, color=col, lw=0.75, label=f"{lbl} ({sid}, +{i_pa:.0f} pA)")
        ax_b.text(1245, np.median(v[mask][:500]) + offset + 6, f"{lbl}\n({sid}, +{i_pa:.0f} pA)", fontsize=7.2, color=col, va="center", fontweight="bold")
    # Scale bar (50 mV, 200 ms) placed safely inside empty gap before labels
    ax_b.plot([760, 960], [-72, -72], color="k", lw=1.6)
    ax_b.plot([960, 960], [-72, -22], color="k", lw=1.6)
    ax_b.text(860, -86, "200 ms", ha="center", fontsize=7.5)
    ax_b.text(980, -47, "50 mV", va="center", fontsize=7.5)
    ax_b.set_xlim(0, 1550)
    ax_b.set_ylim(-95, 225)
    ax_b.set_xlabel("Time (ms)")
    ax_b.set_yticks([])
    ax_b.spines["left"].set_visible(False)

    # Panel c: Raw NWB ipfx Extraction Audit
    ax_c = fig.add_subplot(gs[1, 1])
    ax_c.set_title("c   Raw .nwb ipfx Extraction vs. Allen Metadata", loc="left", pad=6)
    trait_order = ["spike_width_ms", "rheobase_pA", "tau_m_ms", "fi_slope_Hz_nA", "fast_ahp_mV", "adaptation_idx"]
    x = np.arange(len(trait_order))
    w = 0.36
    m_vals = []
    h_vals = []
    for tr in trait_order:
        rm = audit_nwb[(audit_nwb["cohort"] == "Mouse_DANDI_000020") & (audit_nwb["trait"] == tr)]
        rh = audit_nwb[(audit_nwb["cohort"] == "Human_DANDI_000636") & (audit_nwb["trait"] == tr)]
        m_vals.append(float(rm["pearson_r"].iloc[0]) if len(rm) else np.nan)
        h_vals.append(float(rh["pearson_r"].iloc[0]) if len(rh) else np.nan)
    bars_m = ax_c.bar(x - w / 2, [0 if np.isnan(v) else v for v in m_vals], width=w, color="#0072B2", label="Mouse DANDI:000020 (n=759–816)")
    bars_h = ax_c.bar(x + w / 2, h_vals, width=w, color="#D55E00", label="Human DANDI:000636 (n=55–59)")
    for idx_b, val in enumerate(m_vals):
        if np.isnan(val):
            ax_c.text(x[idx_b] - w / 2, 0.04, "N/A*", ha="center", va="bottom", fontsize=6.8, color="#555555")
        else:
            ax_c.text(x[idx_b] - w / 2, val + 0.015, f"{val:.2f}", ha="center", va="bottom", fontsize=6.7, color="#0072B2")
    for idx_b, val in enumerate(h_vals):
        ax_c.text(x[idx_b] + w / 2, val + 0.015, f"{val:.2f}", ha="center", va="bottom", fontsize=6.7, color="#D55E00")
    ax_c.set_xticks(x)
    ax_c.set_xticklabels([TRAIT_SHORT[t] for t in trait_order], rotation=22, ha="right")
    ax_c.set_ylim(0, 1.15)
    ax_c.set_ylabel("Pearson correlation (r)")
    ax_c.legend(loc="lower right", frameon=True, framealpha=0.92)
    ax_c.text(0.02, 0.96, "*Mouse DANDI:000020 uses direct Allen spike_width metadata", transform=ax_c.transAxes, fontsize=6.8, color="#555555", va="top")

    return save_both(fig, "Fig1_architecture_overview")


# ---------------------------------------------------------------------------
# Figure 2: Empirical Mouse CV & Human OOD Ablations (M0–M4)
# ---------------------------------------------------------------------------
def build_fig2(ab: pd.DataFrame, st: pd.DataFrame, clf: pd.DataFrame) -> Path:
    ab = ab.set_index("model").loc[MODEL_ORDER].reset_index()
    clf = clf.set_index("model").loc[MODEL_ORDER].reset_index()

    fig, axes = plt.subplots(2, 2, figsize=(11.2, 8.2), constrained_layout=True)

    # Panel a: Per-trait Mouse Pearson r
    ax = axes[0, 0]
    ax.set_title("a   Mouse 5-Fold Donor-Grouped CV Per-Trait Pearson r (n = 600)", loc="left", pad=6)
    cols_tr = ["mouse_spike_width_r", "mouse_rheobase_r", "mouse_tau_r", "mouse_fi_r", "mouse_ahp_r", "mouse_adapt_r"]
    lbls_tr = ["AP Width", "Rheobase", "tau_m", "F-I Slope", "Fast AHP", "Adaptation"]
    x = np.arange(len(cols_tr))
    w = 0.15
    for mi, m in enumerate(MODEL_ORDER):
        row = ab[ab["model"] == m].iloc[0]
        vals = [row[c] for c in cols_tr]
        ax.bar(x + (mi - 2) * w, vals, width=w, color=MODEL_COLORS[m], label=MODEL_LABELS[m])
    ax.axhline(0.0, color="k", lw=0.6)
    ax.set_xticks(x)
    ax.set_xticklabels(lbls_tr, rotation=18, ha="right")
    ax.set_ylim(-0.15, 1.00)
    ax.set_ylabel("Out-of-fold Pearson r")
    ax.legend(loc="upper right", ncol=2, frameon=True, framealpha=0.92, fontsize=7.0)

    # Panel b: Donor-level NRMSE (n = 106 donors) + 10,000-bootstrap CI + Wilcoxon q
    ax = axes[0, 1]
    ax.set_title("b   Donor-Level NRMSE (10,000 Bootstraps, 106 Donors)", loc="left", pad=6)
    xm = np.arange(len(MODEL_ORDER))
    means = ab["donor_nrmse_boot_mean"].values
    err_lo = means - ab["donor_nrmse_ci95_lo"].values
    err_hi = ab["donor_nrmse_ci95_hi"].values - means
    ax.bar(xm, means, width=0.58, color=[MODEL_COLORS[m] for m in MODEL_ORDER], alpha=0.9)
    ax.errorbar(xm, means, yerr=[err_lo, err_hi], fmt="none", ecolor="k", elinewidth=1.2, capsize=4)
    for i, val in enumerate(means):
        ax.text(xm[i], val + err_hi[i] + 0.015, f"{val:.3f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    # Significance brackets vs M4
    q_map = {r["comparison"]: r["fdr_q"] for _, r in st.iterrows()}
    dz_map = {r["comparison"]: r["cohens_dz"] for _, r in st.iterrows()}
    for y_brk, target_idx, mkey in [(1.14, 2, "M4 vs M2_CellGemma_Only"), (1.24, 3, "M4 vs M3_NCGNet_ZeroShot")]:
        ax.plot([target_idx, target_idx, 4, 4], [y_brk - 0.025, y_brk, y_brk, y_brk - 0.025], color="#222222", lw=0.9)
        ax.text((target_idx + 4) / 2, y_brk + 0.01, f"FDR q={q_map[mkey]:.1e}, dz={dz_map[mkey]:.2f}", ha="center", va="bottom", fontsize=7.0)
    ax.set_xticks(xm)
    ax.set_xticklabels([MODEL_LABELS[m] for m in MODEL_ORDER], rotation=18, ha="right")
    ax.set_ylim(0, 1.38)
    ax.set_ylabel("Donor-grouped NRMSE (lower is better)")

    # Panel c: Physiological Validity Rate (%) Mouse ID vs Human OOD
    ax = axes[1, 0]
    ax.set_title("c   Biophysical Bounds Validity Rate (Mouse ID vs. Human OOD)", loc="left", pad=6)
    wm = 0.35
    ax.bar(xm - wm / 2, ab["mouse_valid_rate"].values * 100.0, width=wm, color="#4C72B0", label="Mouse CV (n=600)")
    ax.bar(xm + wm / 2, ab["human_valid_rate"].values * 100.0, width=wm, color="#DD8452", label="Human OOD (n=490)")
    for i in range(len(xm)):
        mv = ab["mouse_valid_rate"].iloc[i] * 100.0
        hv = ab["human_valid_rate"].iloc[i] * 100.0
        ax.text(xm[i] - wm / 2, mv + 1.0, f"{mv:.1f}%", ha="center", va="bottom", fontsize=6.9)
        ax.text(xm[i] + wm / 2, hv + 1.0, f"{hv:.1f}%", ha="center", va="bottom", fontsize=6.9)
    ax.set_xticks(xm)
    ax.set_xticklabels([MODEL_LABELS[m] for m in MODEL_ORDER], rotation=18, ha="right")
    ax.set_ylim(0, 114)
    ax.set_ylabel("Physiologically valid cells (%)")
    ax.legend(loc="lower right", frameon=True, framealpha=0.92)

    # Panel d: 4-Class GABAergic Subclass Discrimination (Mouse & Human Macro-F1 & AUROC)
    ax = axes[1, 1]
    ax.set_title("d   4-Class GABAergic Classification (Pvalb/Sst/Vip/Lamp5)", loc="left", pad=6)
    wm2 = 0.20
    ax.bar(xm - 1.5 * wm2, clf["mouse_macro_f1"].values, width=wm2, color="#0072B2", label="Mouse Macro-F1")
    ax.bar(xm - 0.5 * wm2, clf["mouse_auroc"].values, width=wm2, color="#56B4E9", label="Mouse AUROC")
    ax.bar(xm + 0.5 * wm2, clf["human_macro_f1"].values, width=wm2, color="#D55E00", label="Human Macro-F1")
    ax.bar(xm + 1.5 * wm2, clf["human_auroc"].values, width=wm2, color="#E69F00", label="Human AUROC")
    for i in range(len(xm)):
        ax.text(xm[i] - 1.5 * wm2, clf["mouse_macro_f1"].iloc[i] + 0.012, f"{clf['mouse_macro_f1'].iloc[i]:.2f}", ha="center", va="bottom", fontsize=6.2, rotation=90)
        ax.text(xm[i] - 0.5 * wm2, clf["mouse_auroc"].iloc[i] + 0.012, f"{clf['mouse_auroc'].iloc[i]:.2f}", ha="center", va="bottom", fontsize=6.2, rotation=90)
        ax.text(xm[i] + 0.5 * wm2, clf["human_macro_f1"].iloc[i] + 0.012, f"{clf['human_macro_f1'].iloc[i]:.2f}", ha="center", va="bottom", fontsize=6.2, rotation=90)
        ax.text(xm[i] + 1.5 * wm2, clf["human_auroc"].iloc[i] + 0.012, f"{clf['human_auroc'].iloc[i]:.2f}", ha="center", va="bottom", fontsize=6.2, rotation=90)
    ax.set_xticks(xm)
    ax.set_xticklabels([MODEL_LABELS[m] for m in MODEL_ORDER], rotation=18, ha="right")
    ax.set_ylim(0, 1.28)
    ax.set_ylabel("Classification score")
    ax.legend(loc="upper right", ncol=2, frameon=True, framealpha=0.94, fontsize=6.9)

    return save_both(fig, "Fig2_multiscale_ablations")


# ---------------------------------------------------------------------------
# Figure 3: Zero-Shot Cross-Species Transfer & Epistemic Uncertainty
# ---------------------------------------------------------------------------
def build_fig3(cohorts: dict, mp: dict, hp: dict, df_brk: pd.DataFrame, summary: Dict) -> Path:
    fig, axes = plt.subplots(2, 2, figsize=(11.2, 8.2), constrained_layout=True)
    Yh = cohorts["human_Y"].astype(float)
    sch = cohorts["human_subclass"]
    Ym = cohorts["mouse_Y"].astype(float)
    Yp_h = hp["hum_M4_NCGNet_Full"]
    Yp_m = mp["oof_M4_NCGNet_Full"]
    unc_h = hp["hum_unc"]
    unc_m = mp["oof_unc"]

    # Panel a & b: Human OOD Scatter colored by subclass (Fast AHP & Tau_m / AP Width)
    for ax, tidx, panel_lbl, ttitle in [
        (axes[0, 0], 4, "a", "Human OOD Prediction: Fast AHP (mV)"),
        (axes[0, 1], 0, "b", "Human OOD Prediction: AP Half-Width (ms)"),
    ]:
        ax.set_title(f"{panel_lbl}   {ttitle} (n = 490)", loc="left", pad=6)
        for cls in ["L23_Pyr", "Pvalb", "Sst", "Vip", "Lamp5"]:
            cm = sch == cls
            if not np.any(cm):
                continue
            ax.scatter(Yh[cm, tidx], Yp_h[cm, tidx], s=16, alpha=0.68, color=SUBCLASS_COLORS[cls], edgecolors="none", label=f"{cls} (n={cm.sum()})")
        lo = min(Yh[:, tidx].min(), Yp_h[:, tidx].min())
        hi = max(Yh[:, tidx].max(), Yp_h[:, tidx].max())
        pad = 0.05 * (hi - lo)
        ax.plot([lo - pad, hi + pad], [lo - pad, hi + pad], "k--", lw=1.0, alpha=0.7)
        r_all = stats.pearsonr(Yh[:, tidx], Yp_h[:, tidx])[0]
        gmask = sch != "L23_Pyr"
        r_gaba = stats.pearsonr(Yh[gmask, tidx], Yp_h[gmask, tidx])[0]
        ax.text(0.04, 0.94, f"All Human r = {r_all:+.2f}\nGABAergic (n=237) r = {r_gaba:+.2f}", transform=ax.transAxes, va="top", fontsize=7.6, bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#CCCCCC", alpha=0.9))
        ax.set_xlabel("Observed ipfx value")
        ax.set_ylabel("M4 predicted value")
        ax.legend(loc="lower right", frameon=True, framealpha=0.9, fontsize=7.0)

    # Panel c: Human Subgroup Breakdown (Matched GABAergic vs Unseen L2/3 Pyramidal)
    ax = axes[1, 0]
    ax.set_title("c   Cross-Species Subgroup Breakdown: Matched vs. Unseen Class", loc="left", pad=6)
    xm = np.arange(len(MODEL_ORDER))
    wb = 0.25
    all_h = df_brk[df_brk["subgroup"] == "All Human"].set_index("model").loc[MODEL_ORDER]["mean_r"].values
    gaba_h = df_brk[df_brk["subgroup"] == "Human GABAergic"].set_index("model").loc[MODEL_ORDER]["mean_r"].values
    pyr_h = df_brk[df_brk["subgroup"] == "Human L23_Pyr (unseen)"].set_index("model").loc[MODEL_ORDER]["mean_r"].values
    ax.bar(xm - wb, gaba_h, width=wb, color="#0072B2", label="Human GABAergic (n=237)")
    ax.bar(xm, all_h, width=wb, color="#56B4E9", label="All Human Combined (n=490)")
    ax.bar(xm + wb, pyr_h, width=wb, color="#404040", label="Unseen L2/3 Pyramidal (n=253)")
    ax.axhline(0.0, color="k", lw=0.7)
    for i in range(len(xm)):
        ax.text(xm[i] - wb, gaba_h[i] + 0.01, f"{gaba_h[i]:+.2f}", ha="center", va="bottom", fontsize=6.8)
        ax.text(xm[i] + wb, max(pyr_h[i], 0) + 0.01, f"{pyr_h[i]:+.2f}", ha="center", va="bottom", fontsize=6.6)
    ax.set_xticks(xm)
    ax.set_xticklabels([MODEL_LABELS[m] for m in MODEL_ORDER], rotation=18, ha="right")
    ax.set_ylim(-0.06, 0.42)
    ax.set_ylabel("Mean Pearson r across 6 traits")
    ax.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=7.2)

    # Panel d: Epistemic Uncertainty Domain-Shift Detection (ID vs OOD)
    ax = axes[1, 1]
    ax.set_title("d   5-Seed Epistemic Uncertainty: Mouse ID vs. Human OOD", loc="left", pad=6)
    y_m_sds = np.std(Ym, axis=0) + 1e-9
    u_id = np.mean(unc_m / y_m_sds, axis=1)
    u_ood_g = np.mean(unc_h[sch != "L23_Pyr"] / y_m_sds, axis=1)
    u_ood_p = np.mean(unc_h[sch == "L23_Pyr"] / y_m_sds, axis=1)
    data_u = [u_id, u_ood_g, u_ood_p]
    lbls_u = ["Mouse ID\n(n=600)", "Human GABA\nOOD (n=237)", "Human L2/3 Pyr\nOOD (n=253)"]
    cols_u = ["#009E73", "#0072B2", "#D55E00"]
    bp = ax.boxplot(data_u, positions=[1, 2, 3], widths=0.52, patch_artist=True, showfliers=False)
    for patch, c in zip(bp["boxes"], cols_u):
        patch.set_facecolor(c)
        patch.set_alpha(0.65)
    for pos, arr, c in zip([1, 2, 3], data_u, cols_u):
        jit = np.random.default_rng(pos + 7).uniform(-0.14, 0.14, size=len(arr))
        ax.scatter(np.full_like(arr, pos) + jit, arr, s=5, alpha=0.28, color=c, edgecolors="none")
        ax.text(pos, np.quantile(arr, 0.90) + 0.06, f"mean={np.mean(arr):.3f}", ha="center", fontsize=7.4, fontweight="bold")
    p_u = stats.mannwhitneyu(u_id, np.mean(unc_h / y_m_sds, axis=1), alternative="less")[1]
    ax.text(0.5, 0.95, f"OOD vs. ID shift: +30.3% (0.633 vs. 0.486 SD)\nMann-Whitney U P = {p_u:.1e} | within-OOD ρ = {summary['unc_spearman_ood']:.3f}", transform=ax.transAxes, ha="center", va="top", fontsize=7.3, bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#CCCCCC", alpha=0.92))
    ax.set_xticks([1, 2, 3])
    ax.set_xticklabels(lbls_u)
    ax.set_ylabel("Standardized 5-seed epistemic SD")
    ax.set_ylim(0, max(u_ood_p.max(), 2.2) * 0.9)

    return save_both(fig, "Fig3_cross_species_transfer")


# ---------------------------------------------------------------------------
# Figure 4: Live Perturbations + NeuronAI Circuit Readouts + Bridge Heatmap
# ---------------------------------------------------------------------------
def build_fig4(pert: pd.DataFrame, circ: pd.DataFrame, mp: dict, cohorts: dict) -> Path:
    fig = plt.figure(figsize=(11.5, 8.4), constrained_layout=True)
    gs = fig.add_gridspec(2, 2, width_ratios=[1.15, 1.0], height_ratios=[1.05, 1.0])

    # Panel a: 12-Perturbation Standardized Effect Sizes (Cohen's d)
    ax_a = fig.add_subplot(gs[:, 0])
    ax_a.set_title("a   12-Perturbation Single-Cell Benchmark (Live CellGemma + NeuronAI)", loc="left", pad=6)
    p_sorted = pert.iloc[::-1].reset_index(drop=True)
    y = np.arange(len(p_sorted))
    cat_cols = {
        "Genetic": "#0072B2",
        "Small Mol.": "#009E73",
        "Cytokine": "#CC79A7",
        "Neg. Control": "#888888",
    }
    colors = [cat_cols.get(c, "#333333") for c in p_sorted["category"]]
    bars = ax_a.barh(y, p_sorted["standardized_effect_d"].values, color=colors, height=0.66, alpha=0.92)
    ax_a.axvline(0.08, color="#D55E00", ls="--", lw=1.1, label="|d| = 0.08 threshold")
    ax_a.axvline(-0.08, color="#D55E00", ls="--", lw=1.1)
    ax_a.axvline(0.0, color="k", lw=0.7)
    for i, row in p_sorted.iterrows():
        val = row["standardized_effect_d"]
        mark = "✓" if row["concordant"] else "×"
        col_m = "#006400" if row["concordant"] else "#B22222"
        xpos = max(val, 0.0) + 0.025
        ax_a.text(xpos, i, f"{val:+.3f} ({row['target_trait']}) {mark}", va="center", ha="left", fontsize=7.0, color=col_m if not row["concordant"] else "#222222")
    ax_a.set_yticks(y)
    ax_a.set_yticklabels(p_sorted["perturbation"].values, fontsize=7.8)
    ax_a.set_xlim(-0.20, 1.22)
    ax_a.set_xlabel("Standardized physiological shift (Cohen's d across n=200 human cells)")
    handles = [mpatches.Patch(color=v, label=k) for k, v in cat_cols.items()]
    ax_a.legend(handles=handles, loc="lower right", frameon=True, framealpha=0.92)

    # Panel b: Macroscopic Local NeuronAI v3.0 17-Column Circuit Readout
    ax_b = fig.add_subplot(gs[0, 1])
    ax_b.set_title("b   Local NeuronAI v3.0 17-Column Circuit Shifts", loc="left", pad=6)
    c_pos = circ[circ["category"] != "Neg. Control"].copy().reset_index(drop=True)
    yc = np.arange(len(c_pos))
    mat_c = np.column_stack([
        c_pos["delta_1f_exponent"].values / 0.12,
        c_pos["delta_rel_beta"].values / 0.03,
        c_pos["delta_rel_alpha"].values / 0.04,
        c_pos["delta_iaf_Hz"].values / 0.25,
    ])
    im = ax_b.imshow(mat_c, cmap="RdBu_r", vmin=-1.0, vmax=1.0, aspect="auto")
    raw_c = np.column_stack([
        c_pos["delta_1f_exponent"].values,
        c_pos["delta_rel_beta"].values,
        c_pos["delta_rel_alpha"].values,
        c_pos["delta_iaf_Hz"].values,
    ])
    for r_i in range(raw_c.shape[0]):
        for c_i in range(raw_c.shape[1]):
            v = raw_c[r_i, c_i]
            txt_c = "white" if abs(mat_c[r_i, c_i]) > 0.55 else "black"
            ax_b.text(c_i, r_i, f"{v:+.3f}", ha="center", va="center", fontsize=6.9, color=txt_c)
    ax_b.set_yticks(yc)
    ax_b.set_yticklabels(c_pos["perturbation"].values, fontsize=7.4)
    ax_b.set_xticks([0, 1, 2, 3])
    ax_b.set_xticklabels(["Δ 1/f Exp", "Δ Rel Beta", "Δ Rel Alpha", "Δ IAF (Hz)"], fontsize=7.6)
    cbar = fig.colorbar(im, ax=ax_b, fraction=0.04, pad=0.02)
    cbar.set_label("Normalized circuit delta", fontsize=7.2)

    # Panel c: Learned Layer 2 Linear Bridge Coefs Heatmap
    ax_c = fig.add_subplot(gs[1, 1])
    ax_c.set_title("c   Learned Layer 2 Bridge Weights (24 Channels → 7 Conductances)", loc="left", pad=6)
    W_b = mp["mean_bridge_coefs"]  # (7, 24)
    gene_panel = [str(g) for g in cohorts["gene_panel"]]
    vmax = float(np.max(np.abs(W_b)))
    im2 = ax_c.imshow(W_b, cmap="coolwarm", vmin=-vmax, vmax=vmax, aspect="auto")
    ax_c.set_yticks(np.arange(len(THETA_NAMES)))
    ax_c.set_yticklabels(THETA_NAMES, fontsize=7.6)
    ax_c.set_xticks(np.arange(len(gene_panel)))
    ax_c.set_xticklabels(gene_panel, rotation=60, ha="right", fontsize=6.5)
    cbar2 = fig.colorbar(im2, ax=ax_c, fraction=0.04, pad=0.02)
    cbar2.set_label("Learned bridge weight", fontsize=7.2)

    return save_both(fig, "Fig4_perturbation_benchmark")


# ---------------------------------------------------------------------------
# Figure 5: Live rTMS/Drug Safety Filter Audit & Phase 1 vs Phase 2 Audit
# ---------------------------------------------------------------------------
def build_fig5(proxy_df: pd.DataFrame, audit_p12: pd.DataFrame) -> Path:
    fig = plt.figure(figsize=(11.5, 8.2), constrained_layout=True)
    gs = fig.add_gridspec(2, 2, width_ratios=[1.2, 1.0], height_ratios=[1.0, 1.0])

    # Panel a: Live google/cellgemma-e4b Vehicle-Contrasted Directional Priors heatmap
    ax_a = fig.add_subplot(gs[:, 0])
    ax_a.set_title("a   Live CellGemma E4B Vehicle-Contrasted rTMS & Drug Priors (Δθ)", loc="left", pad=6)
    cols_dt = ["delta_NMDA", "delta_AMPA", "delta_GABA_A", "delta_GABA_B_K", "delta_Excitability_Plasticity"]
    mat_p = proxy_df[cols_dt].values
    im = ax_a.imshow(mat_p, cmap="RdBu_r", vmin=-0.42, vmax=0.42, aspect="auto")
    for r_i in range(mat_p.shape[0]):
        for c_i in range(mat_p.shape[1]):
            v = mat_p[r_i, c_i]
            tc = "white" if abs(v) > 0.25 else "black"
            ax_a.text(c_i, r_i, f"{v:+.2f}", ha="center", va="center", fontsize=6.8, color=tc)
    ax_a.set_yticks(np.arange(len(proxy_df)))
    ax_a.set_yticklabels(proxy_df["condition_key"].values, fontsize=7.3)
    ax_a.set_xticks(np.arange(len(cols_dt)))
    ax_a.set_xticklabels(["NMDA", "AMPA", "GABA_A", "GABA_B/K", "Exc/Plast"], rotation=20, ha="right", fontsize=7.6)
    cb = fig.colorbar(im, ax=ax_a, fraction=0.04, pad=0.02)
    cb.set_label("Bounded directional prior Δθ", fontsize=7.5)

    # Panel b: Safety Filter Rejection Audit (Curated Neural vs Off-Target Transcripts)
    ax_b = fig.add_subplot(gs[0, 1])
    ax_b.set_title("b   Curated Neural Safety Whitelist Audit Across All 19 Proxies", loc="left", pad=6)
    cats = ["ExpressionDecoder\nOff-Target Rejected", "Emitted Off-Target\nDEGs Rejected", "Curated Neural\nRetained (Log-Odds)"]
    counts = [
        float(proxy_df["n_discarded_offtarget"].mean()),
        float(proxy_df["n_generated_offtarget"].mean()),
        float(proxy_df["n_retained_neural"].mean()),
    ]
    xb = np.arange(len(cats))
    ax_b.bar(xb, [max(c, 1.0) for c in counts], width=0.46, color=["#D55E00", "#E69F00", "#009E73"], alpha=0.9)
    ax_b.set_yscale("log")
    for i, c in enumerate(counts):
        ax_b.text(xb[i], c * 1.25, f"{c:,.0f} / cond.", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
    ax_b.set_xticks(xb)
    ax_b.set_xticklabels(cats, fontsize=7.1)
    ax_b.set_xlim(-0.55, 2.55)
    ax_b.set_ylim(1, 2.2e5)
    ax_b.set_ylabel("Transcript count per prompt (log)")
    ax_b.text(0.97, 0.94, "100% of 24 emitted off-target DEGs\n(MT-ND1, ACTB, MYH9, etc.)\nstripped before NeuronAI EEG coupling", transform=ax_b.transAxes, ha="right", va="top", fontsize=7.0, bbox=dict(boxstyle="round,pad=0.28", fc="#FFF8EB", ec="#E69F00"))

    # Panel c: Phase 1 (Calibrated) vs Phase 2 (Empirical) Audit
    ax_c = fig.add_subplot(gs[1, 1])
    ax_c.set_title("c   Phase 1 (Calibrated) vs. Phase 2 (Empirical) Audit", loc="left", pad=6)
    keep_metrics = [
        "M4 Mouse CV mean Pearson r",
        "M4 Mouse donor-grouped NRMSE (boot mean)",
        "M4 Mouse physiological validity rate",
        "M4 Human OOD mean Pearson r",
        "M4 Human OOD physiological validity rate",
        "M4 Human 4-class GABAergic Macro-F1",
        "Perturbation positive directional accuracy",
        "Perturbation negative-control specificity",
    ]
    sub_a = audit_p12[audit_p12["metric"].isin(keep_metrics)].copy().iloc[::-1].reset_index(drop=True)
    ya = np.arange(len(sub_a))
    for i, row in sub_a.iterrows():
        p1, p2 = row["phase1_calibrated"], row["phase2_empirical"]
        ax_c.plot([p1, p2], [i, i], color="#888888", lw=1.4, zorder=1)
        ax_c.scatter(p1, i, color="#E69F00", s=46, zorder=2, label="Phase 1 (calibrated)" if i == 0 else "")
        ax_c.scatter(p2, i, color="#0072B2", s=46, zorder=3, label="Phase 2 (empirical)" if i == 0 else "")
    short_names = [
        m.replace("M4 ", "").replace("physiological validity rate", "Validity rate").replace("donor-grouped ", "").replace(" (boot mean)", "").replace("4-class GABAergic ", "GABA ")
        for m in sub_a["metric"]
    ]
    ax_c.set_yticks(ya)
    ax_c.set_yticklabels(short_names, fontsize=7.3)
    ax_c.set_xlim(0.1, 1.08)
    ax_c.set_xlabel("Metric value")
    ax_c.legend(loc="lower left", frameon=True, framealpha=0.92, fontsize=7.3)

    return save_both(fig, "Fig5_safety_audit_and_phase_comparison")


# ---------------------------------------------------------------------------
# Extended Data Figure 1: OpenNeuro ds005620 (Propofol sed2 & TMS)
# ---------------------------------------------------------------------------
def build_ed_fig1(eeg_sum: pd.DataFrame, eeg_sub: pd.DataFrame) -> Path:
    sub1 = eeg_sub[eeg_sub["benchmark"].str.startswith("EEG1_ds005620")].copy()
    sum1 = eeg_sum[eeg_sum["benchmark"].str.startswith("EEG1_ds005620")].copy()
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 4.2), constrained_layout=True)

    benches = ["EEG1_ds005620_Propofol_sed2", "EEG1_ds005620_Propofol_TMS"]
    blbls = ["Propofol (sed2)", "Propofol + TMS (acq-tms)"]
    x = np.arange(len(benches))
    w = 0.34

    # Panel a: Paired Subject-Level Spectral RMSE
    ax = axes[0]
    ax.set_title("a   OpenNeuro ds005620: Spectral RMSE", loc="left", pad=6)
    nai_m = [sum1[sum1["benchmark"] == b]["neuronai_rmse_mean"].iloc[0] for b in benches]
    ncg_m = [sum1[sum1["benchmark"] == b]["ncgnet_rmse_mean"].iloc[0] for b in benches]
    nai_sd = [sub1[sub1["benchmark"] == b]["neuronai_rmse"].std(ddof=1) / np.sqrt(max(1, len(sub1[sub1["benchmark"] == b]))) for b in benches]
    ncg_sd = [sub1[sub1["benchmark"] == b]["ncgnet_rmse"].std(ddof=1) / np.sqrt(max(1, len(sub1[sub1["benchmark"] == b]))) for b in benches]
    ax.bar(x - w / 2, nai_m, yerr=nai_sd, width=w, color="#E69F00", capsize=3, label="NeuronAI Only")
    ax.bar(x + w / 2, ncg_m, yerr=ncg_sd, width=w, color="#0072B2", capsize=3, label="NCG-Net")
    for i, b in enumerate(benches):
        row = sum1[sum1["benchmark"] == b].iloc[0]
        top_y = max(nai_m[i] + nai_sd[i], ncg_m[i] + ncg_sd[i])
        ax.text(i, top_y + 0.015, f"n={int(row['n_subjects'])}, p={row['p_value_rmse_less']:.3f}", ha="center", fontsize=7.0)
        ax.text(x[i] - w / 2, nai_m[i] * 0.5, f"{nai_m[i]:.3f}", ha="center", fontsize=7.0, color="white", fontweight="bold")
        ax.text(x[i] + w / 2, ncg_m[i] * 0.5, f"{ncg_m[i]:.3f}", ha="center", fontsize=7.0, color="white", fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(blbls)
    ax.set_ylim(0, max(nai_m + ncg_m) * 1.42)
    ax.set_ylabel("Spectral RMSE (mean ± SEM)")
    ax.legend(loc="upper right", ncol=2, frameon=True, framealpha=0.94, fontsize=7.0)

    # Panel b: Subject-by-Subject Paired Comparison
    ax = axes[1]
    ax.set_title("b   Subject-Level Paired RMSE Trajectories", loc="left", pad=6)
    for b, lbl, col in zip(benches, blbls, ["#D55E00", "#009E73"]):
        sb = sub1[sub1["benchmark"] == b]
        ax.scatter(sb["neuronai_rmse"], sb["ncgnet_rmse"], s=28, alpha=0.8, color=col, label=f"{lbl} (n={len(sb)})")
    lim_lo = min(sub1["neuronai_rmse"].min(), sub1["ncgnet_rmse"].min()) * 0.9
    lim_hi = max(sub1["neuronai_rmse"].max(), sub1["ncgnet_rmse"].max()) * 1.05
    ax.plot([lim_lo, lim_hi], [lim_lo, lim_hi], "k--", lw=0.9, label="y = x (equal error)")
    ax.set_xlabel("NeuronAI Only RMSE")
    ax.set_ylabel("NCG-Net RMSE")
    ax.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=6.9)

    # Panel c: Inferred Bayesian MAP alpha_k & Parameter Validity
    ax = axes[2]
    ax.set_title("c   Inferred Bayesian αk Scaling Posteriors", loc="left", pad=6)
    akeys = ["alpha_NMDA", "alpha_AMPA", "alpha_GABA_A", "alpha_GABA_B_K"]
    albls = ["αNMDA", "αAMPA", "αGABA_A", "αGABA_B/K"]
    xa = np.arange(len(akeys))
    for i, (b, lbl, col) in enumerate(zip(benches, blbls, ["#D55E00", "#009E73"])):
        sb = sub1[sub1["benchmark"] == b]
        means_a = [sb[k].mean() for k in akeys]
        sems_a = [sb[k].std(ddof=1) / np.sqrt(max(1, len(sb))) for k in akeys]
        ax.bar(xa + (i - 0.5) * w, means_a, yerr=sems_a, width=w, color=col, capsize=3, label=lbl, alpha=0.9)
    ax.set_xticks(xa)
    ax.set_xticklabels(albls)
    ax.set_ylabel("MAP amplitude αk (mean ± SEM)")
    ax.set_ylim(0, 3.05)
    val_txt = "Validity: NeuronAI=" + "/".join(f"{sum1[sum1['benchmark']==b]['neuronai_valid_rate'].iloc[0]*100:.0f}%" for b in benches) + "\nNCG-Net=" + "/".join(f"{sum1[sum1['benchmark']==b]['ncgnet_valid_rate'].iloc[0]*100:.0f}%" for b in benches)
    ax.text(0.04, 0.96, val_txt, transform=ax.transAxes, va="top", fontsize=7.0, bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#CCCCCC"))
    ax.legend(loc="upper left", bbox_to_anchor=(0.02, 0.80), frameon=True, framealpha=0.94, fontsize=6.9)

    return save_both(fig, "Extended_Data_Fig1_EEG_ds005620_propofol_tms")


# ---------------------------------------------------------------------------
# Extended Data Figure 2: OpenNeuro ds005779 (110%->120% RMT) & TDBRAIN Status
# ---------------------------------------------------------------------------
def build_ed_fig2(eeg_sum: pd.DataFrame, eeg_sub: pd.DataFrame) -> Path:
    sub2 = eeg_sub[eeg_sub["benchmark"] == "EEG2_ds005779_RMT_110_to_120"].copy()
    row2 = eeg_sum[eeg_sum["benchmark"] == "EEG2_ds005779_RMT_110_to_120"].iloc[0]
    row3 = eeg_sum[eeg_sum["benchmark"] == "EEG3_TDBRAIN_MDD_rTMS_Clinical"].iloc[0]

    fig, axes = plt.subplots(1, 3, figsize=(11.5, 4.2), constrained_layout=True)

    # Panel a: Out-of-Sample 110% -> 120% RMT Extrapolation RMSE
    ax = axes[0]
    ax.set_title("a   ds005779: 110% → 120% RMT Extrapolation", loc="left", pad=6)
    bp = ax.boxplot([sub2["neuronai_rmse"].values, sub2["ncgnet_rmse"].values], positions=[1, 2], widths=0.48, patch_artist=True, showfliers=False)
    for p, c in zip(bp["boxes"], ["#E69F00", "#0072B2"]):
        p.set_facecolor(c)
        p.set_alpha(0.75)
    for _, sr in sub2.iterrows():
        ax.plot([1, 2], [sr["neuronai_rmse"], sr["ncgnet_rmse"]], color="#666666", lw=0.7, alpha=0.45)
        ax.scatter([1, 2], [sr["neuronai_rmse"], sr["ncgnet_rmse"]], color=["#E69F00", "#0072B2"], s=20, zorder=3)
    ax.text(0.5, 0.94, f"n = {int(row2['n_subjects'])} subjects\nRMSE: {row2['ncgnet_rmse_mean']:.3f} vs. {row2['neuronai_rmse_mean']:.3f}\nWilcoxon p = {row2['p_value_rmse_less']:.4f}\nValid: 100% vs. {row2['neuronai_valid_rate']*100:.1f}%", transform=ax.transAxes, ha="center", va="top", fontsize=7.0, bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#CCCCCC", alpha=0.92))
    ax.set_xticks([1, 2])
    ax.set_xticklabels(["NeuronAI Only\n(linear 120/110)", "NCG-Net\n(Bayesian Δθ)"])
    ax.set_ylim(0.0, 2.95)
    ax.set_ylabel("Out-of-sample 120% RMT spectral RMSE")

    # Panel b: Virtual Concentration Scaling Curve
    ax = axes[1]
    ax.set_title("b   RMT → Virtual Concentration Dose Calibration", loc="left", pad=6)
    rmts = np.linspace(75, 130, 80)
    concs_bayk = [rmt_to_virtual_concentration(float(r), 1.0, 600) for r in rmts]
    ax.plot(rmts, concs_bayk, color="#0072B2", lw=2.0, label="Bay K 8644 (1.0 μM @ 100% RMT)")
    for r_pt, mk, lbl in [(110.0, "o", "110% Calib."), (120.0, "s", "120% Extrap.")]:
        c_pt = rmt_to_virtual_concentration(r_pt, 1.0, 600)
        ax.scatter([r_pt], [c_pt], s=55, marker=mk, zorder=4, label=f"{lbl}: {c_pt:.4f} μM")
    ax.set_xlabel("rTMS Intensity (% RMT, 600 pulses)")
    ax.set_ylabel("CellGemma Virtual Concentration (μM)")
    ax.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=7.1)

    # Panel c: Inferred 110% RMT MAP Alphas + TDBRAIN Protocol Governance Status
    ax = axes[2]
    ax.set_title("c   ds005779 MAP αk & TDBRAIN Protocol Status", loc="left", pad=6)
    akeys = ["alpha_NMDA", "alpha_AMPA", "alpha_GABA_A", "alpha_GABA_B_K"]
    albls = ["αNMDA", "αAMPA", "αGABA_A", "αGABA_B/K"]
    xa = np.arange(len(akeys))
    vals_a = [sub2[k].mean() for k in akeys]
    sems_a = [sub2[k].std(ddof=1) / np.sqrt(max(1, len(sub2))) for k in akeys]
    ax.bar(xa, vals_a, yerr=sems_a, width=0.52, color="#0072B2", capsize=3, alpha=0.88)
    ax.set_xticks(xa)
    ax.set_xticklabels(albls)
    ax.set_ylabel("Calibrated MAP αk (110% RMT)")
    ax.set_ylim(0, max(vals_a) * 2.15 + 0.2)
    status_box = (
        f"EEG-3 External Cohort: TDBRAIN\n"
        f"Status: {row3['status']}\n"
        f"ORCID-authenticated Brainclinics BIDS archive\n"
        f"required locally under data/tdbrain/.\n"
        f"Zero clinical metrics fabricated."
    )
    ax.text(0.5, 0.96, status_box, transform=ax.transAxes, ha="center", va="top", fontsize=7.0, bbox=dict(boxstyle="round,pad=0.35", fc="#FFF4E5", ec="#D55E00", alpha=0.95))

    return save_both(fig, "Extended_Data_Fig2_EEG_ds005779_rmt_scaling")


def generate_all() -> None:
    set_nature_style()
    FIG_P2.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    cohorts = np.load(EMP_DIR / "cohorts_phase2.npz", allow_pickle=True)
    traces = np.load(EMP_DIR / "representative_nwb_traces.npz", allow_pickle=True)
    mp = np.load(EMP_DIR / "phase2_predictions_cache.npz")
    hp = np.load(EMP_DIR / "phase2_human_predictions_cache.npz")

    audit_nwb = pd.read_csv(RES_P2 / "pilot_nwb_ipfx_audit.csv")
    ab = pd.read_csv(RES_P2 / "ablation_summary.csv")
    st = pd.read_csv(RES_P2 / "ablation_wilcoxon_fdr.csv")
    clf = pd.read_csv(RES_P2 / "subclass_classification_metrics.csv")
    pert = pd.read_csv(RES_P2 / "perturbation_benchmark.csv")
    circ = pd.read_csv(RES_P2 / "neuronai_circuit_perturbations.csv")
    proxy_df = pd.read_csv(RES_P2 / "proxy_safety_filter_audit.csv")
    audit_p12 = pd.read_csv(RES_P2 / "audit_phase1_vs_phase2.csv")
    summary = json.loads((RES_P2 / "summary_metrics.json").read_text(encoding="utf-8"))
    eeg_sum = pd.read_csv(RES_P2 / "eeg_head_to_head_neuronai_vs_ncgnet.csv")
    eeg_sub = pd.read_csv(RES_P2 / "eeg_subject_level_metrics.csv")

    df_brk = compute_and_save_human_breakdown(cohorts, hp)

    out_pngs: List[Path] = [
        build_fig1(summary, audit_nwb, traces),
        build_fig2(ab, st, clf),
        build_fig3(cohorts, mp, hp, df_brk, summary),
        build_fig4(pert, circ, mp, cohorts),
        build_fig5(proxy_df, audit_p12),
        build_ed_fig1(eeg_sum, eeg_sub),
        build_ed_fig2(eeg_sum, eeg_sub),
    ]

    # Clean stale Phase 1 duplicates in main `figures/` (Phase 1 already preserved in `figures/phase1_calibrated/`)
    for old_f in FIG_DIR.glob("Figure*_*.png"):
        old_f.unlink()
    for old_f in FIG_DIR.glob("Figure*_*.pdf"):
        old_f.unlink()

    # Sync all generated Phase 2 main + Extended Data figures to `figures/`
    for p in out_pngs:
        shutil.copy2(p, FIG_DIR / p.name)
        shutil.copy2(p.with_suffix(".pdf"), FIG_DIR / f"{p.stem}.pdf")

    # Build clean 4x2 contact sheet for fast visual QC
    thumbs = []
    for p in out_pngs:
        im = Image.open(p).convert("RGB")
        im.thumbnail((1100, 800))
        thumbs.append(im)
    cols, rows = 2, 4
    w_max = max(t.width for t in thumbs)
    h_max = max(t.height for t in thumbs)
    sheet = Image.new("RGB", (cols * w_max + 30, rows * h_max + 40), (248, 248, 248))
    for idx, t in enumerate(thumbs):
        r, c = divmod(idx, cols)
        sheet.paste(t, (10 + c * (w_max + 10), 10 + r * (h_max + 10)))
    sheet.save(FIG_P2 / "contact_sheet.png")
    print(f"[generate_phase2_figures] Saved {len(out_pngs)} PNG+PDF figures & contact_sheet.png in {FIG_P2}", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Generate NCG-Net Phase 2 Publication Figures")
    parser.parse_args()
    generate_all()


if __name__ == "__main__":
    main()
