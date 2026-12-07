#!/usr/bin/env python3
"""
NCG-Net Multiscale Interactive Web Dashboard (Streamlit).

Deployable free on Streamlit Community Cloud (GitHub/Zenodo launch button) or run locally.
Supports bundled real OpenNeuro CC0 human EEG samples AND manual EEG file uploads
(.edf, .bdf, .zip BrainVision, .set EEGLAB, .csv, .tsv, .npz, .npy), bilingual ES/EN UI,
Single-Cell HH+Ca Lab, CellGemma Safety Filter Audit, Phase 2 Figures, and 1-click .DOCX export.

Copyright (c) 2026 Alvarado, Cardozo-Urdaneta, Lossada, Delgado, Quintero, González-Paz (CBM-IVIC).
Licensed under the Apache License, Version 2.0.
NCG-Net is an independent academic framework not affiliated with or endorsed by Google DeepMind.
"""
from __future__ import annotations

import io
import json
from pathlib import Path
import sys
from typing import Any, Dict, Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from cellgemma_tms_proxy import TMS_PROXY_LIBRARY, rmt_to_virtual_concentration  # noqa: E402
from eeg_io import (  # noqa: E402
    analyze_eeg_neuronai_vs_ncgnet,
    extract_uploaded_eeg_spectrum,
    load_eeg_any,
    rank_candidate_electrodes,
)
from neuronai_adapter import (  # noqa: E402
    BASELINE_THETA,
    THETA_NAMES,
    TRAIT_NAMES,
    biophysical_forward_numpy,
    resolve_neuronai_root,
    simulate_hh_ca_batch,
)
from neuronai_eeg_bayesian_bridge import (  # noqa: E402
    FAMILIES,
    build_experimental_stimulation_guide,
    compute_hh_homeostatic_metrics,
)
from pharmacological_optimizer import (  # noqa: E402
    render_pharmacology_figure_png,
    run_cellgemma_pharmacological_search,
)

SAMPLES_DIR = ROOT / "examples" / "real_eeg_samples"
RES_P2 = ROOT / "results" / "phase2_empirical"
FIG_P2 = ROOT / "figures" / "phase2_empirical"

st.set_page_config(
    page_title="NCG-Net v1.1.0 | Multiscale Neurophysiology Explorer",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .block-container {padding-top: 1.25rem; padding-bottom: 1.5rem;}
    .ncg-banner {
        background: linear-gradient(95deg, #142841 0%, #1d4e89 65%, #1baf7a 100%);
        color: white; padding: 1.1rem 1.4rem; border-radius: 10px; margin-bottom: 0.75rem;
        box-shadow: 0 2px 8px rgba(15, 23, 42, 0.12);
    }
    .ncg-guide {
        background-color: #eef4fb; border-left: 4px solid #1d4e89;
        padding: 0.65rem 1.0rem; border-radius: 6px; font-size: 0.9rem; color: #142841;
        margin-bottom: 0.65rem;
    }
    .ncg-disclaimer {
        background-color: #fff8eb; border-left: 4px solid #eb6834;
        padding: 0.58rem 0.95rem; border-radius: 6px; font-size: 0.87rem; color: #5b280a;
        margin-bottom: 0.95rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(show_spinner=False)
def load_artifacts() -> Dict[str, Any]:
    priors = json.loads((RES_P2 / "cellgemma_tms_proxy_priors.json").read_text(encoding="utf-8"))
    manifest_p = SAMPLES_DIR / "MANIFEST_SAMPLES.csv"
    manifest = pd.read_csv(manifest_p) if manifest_p.exists() else pd.DataFrame()
    return {
        "priors": priors,
        "manifest": manifest,
        "proxy_audit": pd.read_csv(RES_P2 / "proxy_safety_filter_audit.csv"),
        "ablation": pd.read_csv(RES_P2 / "ablation_summary.csv"),
        "wilcoxon": pd.read_csv(RES_P2 / "ablation_wilcoxon_fdr.csv"),
        "audit_p12": pd.read_csv(RES_P2 / "audit_phase1_vs_phase2.csv"),
        "pert": pd.read_csv(RES_P2 / "perturbation_benchmark.csv"),
        "circuit": pd.read_csv(RES_P2 / "neuronai_circuit_perturbations.csv"),
        "eeg_bench": pd.read_csv(RES_P2 / "eeg_head_to_head_neuronai_vs_ncgnet.csv"),
    }


def _check_local_neuronai() -> bool:
    try:
        resolve_neuronai_root()
        return True
    except FileNotFoundError:
        return False


def _build_docx_report_bytes(
    target_name: str,
    base_name: str,
    proto_key: str,
    rmt_pct: float,
    line_freq_hz: float,
    loaded_t: Dict[str, Any],
    spec_t: Dict[str, Any],
    inv_res: Dict[str, Any],
    png_bytes: bytes,
    is_es: bool,
    cand_elec: Optional[Dict[str, Any]] = None,
    stim_guide: Optional[Dict[str, Any]] = None,
    pharm_res: Optional[Dict[str, Any]] = None,
    pharma_png_bytes: Optional[bytes] = None,
) -> Optional[bytes]:
    try:
        from docx import Document
        from docx.shared import Inches
    except ImportError:
        return None

    doc = Document()
    doc.add_heading(
        "NCG-Net v1.1.0 — Informe de Inversión Bayesiana y Perfil Sináptico EEG"
        if is_es
        else "NCG-Net v1.1.0 — Bayesian EEG Spectral & Synaptic Profile Report",
        level=0,
    )
    doc.add_paragraph(
        "Generador cuantitativo de hipótesis biofísicas para investigación neurocientífica y revisión por pares. "
        "No constituye diagnóstico médico ni recomendación terapéutica. Construido de forma independiente sobre "
        "el modelo de pesos abiertos google/cellgemma-e4b (Apache 2.0) y NeuronAI (v3.0; basado en Neuron ASD, DOI: 10.1007/s12021-026-09839-5)."
        if is_es
        else "Quantitative biophysical hypothesis generator for neuroscience research and peer review (not clinical guidance). "
        "Built independently upon open-weight google/cellgemma-e4b (Apache 2.0) and NeuronAI (v3.0; extending Neuron ASD, DOI: 10.1007/s12021-026-09839-5)."
    )

    meta_tbl = doc.add_table(rows=1, cols=2)
    meta_tbl.style = "Table Grid"
    meta_tbl.rows[0].cells[0].text = "Parámetro / Archivo" if is_es else "Parameter / File"
    meta_tbl.rows[0].cells[1].text = "Valor Registrado" if is_es else "Recorded Value"
    prof = inv_res.get("spectral_profile", {})
    prof_lbl = str(prof.get("label_es" if is_es else "label_en", "--"))
    prof_hint = str(prof.get("hint_es" if is_es else "hint_en", ""))
    ei_ncg = float(inv_res.get("ei_ratio_ncgnet", 1.0))
    ei_nai = float(inv_res.get("ei_ratio_neuronai", 1.0))
    hs = cand_elec.get("primary_hotspot") if isinstance(cand_elec, dict) else None
    hs_txt = (
        f"{hs['electrode']} ({hs['region_es' if is_es else 'region_en']}, chi={hs['chi']:.2f})"
        if hs
        else "--"
    )
    items = [
        ("Archivo EEG Analizado" if is_es else "Target EEG File", target_name),
        ("Línea Base Pareada" if is_es else "Paired Baseline", base_name or ("Alineación basal 1/f" if is_es else "1/f level-aligned")),
        ("Formato / Canales / Duración" if is_es else "Format / Channels / Duration", f"{loaded_t['source_format']} | {spec_t['n_channels']} ch | {spec_t['duration_sec']:.1f} s @ {spec_t['fs_out']:.0f} Hz"),
        ("Protocolo / % RMT" if is_es else "Protocol / % RMT", f"{proto_key} ({rmt_pct:.0f}% RMT, Notch {line_freq_hz:.0f} Hz)"),
        ("RMSE NCG-Net vs. NeuronAI Solo" if is_es else "RMSE NCG-Net vs. NeuronAI Only", f"{inv_res['rmse_ncgnet']:.4f} vs. {inv_res['rmse_neuronai']:.4f}"),
        ("Validez Fisiológica NCG-Net" if is_es else "NCG-Net Physiological Validity", "100% Valid" if inv_res["valid_ncgnet"] else "Clipped"),
        ("Exponente Aperiódico 1/f (chi)" if is_es else "1/f Aperiodic Exponent (chi)", f"{spec_t['features']['aperiodic_1f_exp']:.4f}"),
        ("Razón E/I Inferida (NCG-Net vs. NeuronAI)" if is_es else "Inferred E/I Ratio (NCG-Net vs. NeuronAI)", f"{ei_ncg:.4f} vs. {ei_nai:.4f}"),
        ("Perfil Espectral y Sugerencia de Investigación" if is_es else "Spectral Excitability Profile & Research Hint", f"{prof_lbl} — {prof_hint}".strip(" —")),
        ("Electrodo Candidato Principal (Exploratorio)" if is_es else "Top Exploratory Candidate Electrode", hs_txt),
    ]
    for k, v in items:
        row = meta_tbl.add_row().cells
        row[0].text = k
        row[1].text = v

    doc.add_heading("Ganancias Sinápticas Inferidas por Familia de Receptor" if is_es else "Inferred Synaptic Receptor Gains", level=1)
    rec_tbl = doc.add_table(rows=1, cols=5)
    rec_tbl.style = "Table Grid"
    headers = ["Familia" if is_es else "Family", "Delta_theta (CellGemma)", "Alpha_MAP", "g_post (NCG-Net)", "g_free (NeuronAI)"]
    for i, h in enumerate(headers):
        rec_tbl.rows[0].cells[i].text = h
    for f in FAMILIES:
        rc = rec_tbl.add_row().cells
        rc[0].text = str(f)
        rc[1].text = f"{inv_res['delta_theta'][f]:+.4f}"
        rc[2].text = f"{inv_res['alpha_map'][f]:.4f}"
        rc[3].text = f"{inv_res['g_ncgnet'][f]:.4f}"
        rc[4].text = f"{inv_res['g_neuronai'][f]:.4f}"

    doc.add_heading("Diagnóstico Espectral y Comparación Gráfica (300 DPI)" if is_es else "Spectral & Synaptic Diagnostic Figure (300 DPI)", level=1)
    doc.add_picture(io.BytesIO(png_bytes), width=Inches(6.4))
    if isinstance(pharm_res, dict) and pharm_res.get("top10"):
        doc.add_heading(
            "Perfil de Neuromodulación Farmacológica Sugerido por CellGemma (Top 10 — Solo Investigación)"
            if is_es
            else "CellGemma-Guided Neuromodulation & Top-10 Pharmacological Hypotheses (Research Only)",
            level=1,
        )
        doc.add_paragraph(str(pharm_res.get("disclaimer_es" if is_es else "disclaimer_en", "")))
        bs = pharm_res["best_single"]
        bc = pharm_res["best_combo"]
        rc_m = pharm_res["random_control"]
        sum_tbl = doc.add_table(rows=1, cols=5)
        sum_tbl.style = "Table Grid"
        sum_hdr = (
            ["Categoría", "Candidata / Referencia", "Verificada CRN %", "IC 95%", "Estabilidad / p vs Azar"]
            if is_es
            else ["Summary Tier", "Candidate / Reference", "Verified CRN %", "95% CI", "Stability / p vs Random"]
        )
        for idx, h in enumerate(sum_hdr):
            sum_tbl.rows[0].cells[idx].text = h
        for tup in [
            ("Mejor Diana Individual (k=1)" if is_es else "Best Single-Target (k=1)", bs["combination"], f"{bs['improvement_verified']:.2f}%", f"[{bs['ci_lo']:.1f}%, {bs['ci_hi']:.1f}%]", f"{bs['stability_es' if is_es else 'stability_en']} · CG {bs['cellgemma_coherence_pct']:.0f}%"),
            ("Mejor Combinación Multi-Diana (k<=3)" if is_es else "Best Multi-Target Combo (k<=3)", bc["combination"], f"{bc['improvement_verified']:.2f}%", f"[{bc['ci_lo']:.1f}%, {bc['ci_hi']:.1f}%]", f"{bc['stability_es' if is_es else 'stability_en']} · CG {bc['cellgemma_coherence_pct']:.0f}%"),
            ("Control Aleatorio Emparejado" if is_es else "Matched Random Control", rc_m["name_es" if is_es else "name_en"], f"{rc_m['improvement_verified']:.2f}%", f"[{rc_m['ci_lo']:.1f}%, {rc_m['ci_hi']:.1f}%]", f"p = {pharm_res['p_vs_random']:.4f}"),
        ]:
            rc_s = sum_tbl.add_row().cells
            for idx, val in enumerate(tup):
                rc_s[idx].text = str(val)

        t10_tbl = doc.add_table(rows=1, cols=7)
        t10_tbl.style = "Table Grid"
        t10_hdr = (
            ["#", "Combinación", "CRN % [IC 95%]", "Coherencia CellGemma", "Firma Cercana", "Equivalente Manual", "Hipótesis Farmacológica"]
            if is_es
            else ["#", "Combination", "CRN % [95% CI]", "CellGemma Coherence", "Closest Signature", "Manual Equivalent", "Pharmacological Hypothesis"]
        )
        for idx, h in enumerate(t10_hdr):
            t10_tbl.rows[0].cells[idx].text = h
        for r in pharm_res["top10"]:
            rc_row = t10_tbl.add_row().cells
            rc_row[0].text = f"#{r['rank']}"
            rc_row[1].text = str(r["combination"])
            rc_row[2].text = f"{r['improvement_verified']:.1f}% [{r['ci_lo']:.1f}, {r['ci_hi']:.1f}]"
            rc_row[3].text = f"{r['cellgemma_coherence_pct']:.1f}% ({r['target_genes']})"
            rc_row[4].text = str(r["closest_cellgemma_signature"])
            rc_row[5].text = str(r["manual_equivalent_es" if is_es else "manual_equivalent_en"])
            rc_row[6].text = str(r["hypothesis_es" if is_es else "hypothesis_en"])
        if pharma_png_bytes:
            doc.add_picture(io.BytesIO(pharma_png_bytes), width=Inches(6.4))

    if isinstance(stim_guide, dict) and stim_guide.get("protocols"):
        doc.add_heading(
            "Guía de Referencia Experimental en Estimulación Transcraneal (Solo Investigación)"
            if is_es
            else "Literature-Grounded Experimental Stimulation Reference (Research Only)",
            level=1,
        )
        doc.add_paragraph(str(stim_guide.get("validation_scope_es" if is_es else "validation_scope_en", "")))
        sg_tbl = doc.add_table(rows=1, cols=4)
        sg_tbl.style = "Table Grid"
        sg_hdr = (
            ["Modalidad", "Parámetros Canónicos", "Analogía Biofísica", "Referencia (DOI)"]
            if is_es
            else ["Modality", "Canonical Parameters", "Biophysical Analogy", "Reference (DOI)"]
        )
        for idx, h in enumerate(sg_hdr):
            sg_tbl.rows[0].cells[idx].text = h
        for pr in stim_guide["protocols"]:
            rc = sg_tbl.add_row().cells
            rc[0].text = str(pr["modality_es" if is_es else "modality_en"])
            rc[1].text = str(pr["params_es" if is_es else "params_en"])
            rc[2].text = str(pr["analogy_es" if is_es else "analogy_en"])
            rc[3].text = str(pr["reference"])
    out_buf = io.BytesIO()
    doc.save(out_buf)
    return out_buf.getvalue()


def main() -> None:
    arts = load_artifacts()
    priors = arts["priors"]
    manifest: pd.DataFrame = arts["manifest"]

    with st.sidebar:
        lang = st.radio("🌐 Language / Idioma", ["English", "Español"], index=0, horizontal=True)
        is_es = lang == "Español"
        st.divider()
        st.header("1. Entrada EEG y Protocolo" if is_es else "1. EEG Input & Protocol")

        mode_labels = (
            ["Grabación Real OpenNeuro (CC0)", "Subir Archivo EEG Propio"]
            if is_es
            else ["Bundled Real OpenNeuro Sample (CC0)", "Upload Custom EEG File"]
        )
        source_mode = st.radio(
            "Origen de señal EEG" if is_es else "Select EEG Data Source",
            mode_labels,
            index=0,
        )
        is_bundled = source_mode == mode_labels[0]

        target_bytes: Optional[bytes] = None
        target_name: str = ""
        base_bytes: Optional[bytes] = None
        base_name: str = ""
        default_line_hz = 50.0
        default_proto_idx = 0
        default_rmt = 100
        fs_fallback = 250.0

        if is_bundled:
            sample_files = sorted(SAMPLES_DIR.glob("*.edf"))
            names = [p.name for p in sample_files]
            if not names:
                st.error("No bundled .edf samples found in examples/real_eeg_samples/.")
                return
            chosen_name = st.selectbox(
                "Grabación EEG Humana Real (.edf)" if is_es else "Real Human EEG Recording (.edf)",
                names,
                index=min(2, len(names) - 1),
            )
            target_name = chosen_name
            target_bytes = (SAMPLES_DIR / chosen_name).read_bytes()

            if "ds005779" in chosen_name:
                default_line_hz = 60.0
                base_cand = "ds005779_sub-01_resting.edf"
                default_proto_idx = 0
                default_rmt = 120 if "120RMT" in chosen_name else (110 if "110RMT" in chosen_name else 100)
            else:
                default_line_hz = 50.0
                base_cand = "ds005620_sub-1016_awake_rest.edf"
                default_proto_idx = 4 if "tms" in chosen_name else 5

            use_paired_base = st.checkbox(
                "Comparar vs. reposo del mismo sujeto" if is_es else "Compare against same-subject resting baseline",
                value=(chosen_name != base_cand),
            )
            if use_paired_base and (SAMPLES_DIR / base_cand).exists():
                base_name = base_cand
                base_bytes = (SAMPLES_DIR / base_cand).read_bytes()

            if len(manifest) > 0 and chosen_name in manifest["filename"].values:
                row_m = manifest[manifest["filename"] == chosen_name].iloc[0]
                st.caption(
                    f"Dataset: `{row_m['dataset']}` ({row_m['license']}) • "
                    f"{'Sujeto' if is_es else 'Subject'} `{row_m['subject']}` • "
                    f"{row_m['condition']} • DOI: `{row_m['doi']}`"
                )
            st.download_button(
                "⬇️ Descargar este .edf de prueba" if is_es else "⬇️ Download this .edf test sample",
                data=target_bytes,
                file_name=chosen_name,
                mime="application/octet-stream",
            )
        else:
            up_target = st.file_uploader(
                "Subir EEG objetivo (.edf, .bdf, .zip BrainVision, .set, .csv, .tsv, .npz)"
                if is_es
                else "Upload Target EEG (.edf, .bdf, .zip BrainVision, .set, .csv, .tsv, .npz)",
                type=["edf", "bdf", "zip", "set", "csv", "tsv", "txt", "npz", "npy"],
            )
            up_base = st.file_uploader(
                "Línea base en reposo opcional (para cambio pareado)"
                if is_es
                else "Optional Resting Baseline EEG (for paired condition shift)",
                type=["edf", "bdf", "zip", "set", "csv", "tsv", "txt", "npz", "npy"],
                key="base_uploader",
            )
            fs_fallback = float(
                st.number_input(
                    "Frecuencia Hz (solo CSV/NPY sin cabecera)" if is_es else "Sampling rate Hz (headerless CSV/NPY only)",
                    min_value=50.0,
                    max_value=5000.0,
                    value=250.0,
                    step=50.0,
                )
            )
            if up_target is not None:
                target_bytes = up_target.getvalue()
                target_name = up_target.name
            if up_base is not None:
                base_bytes = up_base.getvalue()
                base_name = up_base.name

        line_freq_hz = float(
            st.radio(
                "Filtro de red eléctrica (Notch Hz)" if is_es else "Mains Line Notch (Hz)",
                [50.0, 60.0],
                index=0 if default_line_hz == 50.0 else 1,
                horizontal=True,
            )
        )

        st.divider()
        protocol_options = {
            "iTBS (LTP-like) • Bay K 8644 Proxy": "iTBS_BayK8644",
            "iTBS (cAMP/CREB) • Forskolin Proxy": "iTBS_Forskolin",
            "cTBS (LTD-like) • Nifedipine Proxy": "cTBS_Nifedipine",
            "cTBS (T/L-Ca2+) • Mibefradil Proxy": "cTBS_Mibefradil",
            "Propofol (5 uM) + TMS (100% RMT)": "Propofol_5uM_plus_TMS_100RMT",
            "Propofol Alone (5 uM GABA_A/B)": "Propofol_5uM",
            "Sertraline + iTBS (120% RMT)": "Sertraline_plus_iTBS_120RMT",
        }
        proto_lbl = st.selectbox(
            "Prior Molecular / rTMS (CellGemma)" if is_es else "CellGemma Molecular / rTMS Prior",
            list(protocol_options.keys()),
            index=default_proto_idx,
        )
        proto_key = protocol_options[proto_lbl]
        if proto_key in ("iTBS_BayK8644", "iTBS_Forskolin", "cTBS_Nifedipine", "cTBS_Mibefradil"):
            rmt_pct = float(
                st.slider(
                    "Intensidad de estimulación (% RMT)" if is_es else "Stimulation Intensity (% RMT)",
                    80,
                    120,
                    default_rmt,
                    step=5,
                )
            )
        else:
            rmt_pct = 120.0 if "120RMT" in proto_key else (100.0 if "100RMT" in proto_key else 0.0)

        run_mcmc = st.checkbox(
            "Ejecutar MCMC Bayesiano (IC 95%)" if is_es else "Run Bayesian Metropolis-Hastings MCMC (95% CrI)",
            value=False,
        )
        st.caption(
            (f"Motor NeuronAI v3.0: {'Detectado localmente' if _check_local_neuronai() else 'Modo autónomo en la nube'}")
            if is_es
            else (f"Local NeuronAI v3.0 Engine: {'Detected' if _check_local_neuronai() else 'Stand-alone cloud mode (HH+Ca + Bayesian Core active)'}")
        )

    st.markdown(
        f"""
        <div class="ncg-banner">
            <h2 style="margin:0; font-size:1.55rem;">NCG-Net Multiscale Explorer (v1.1.0)</h2>
            <p style="margin:0.25rem 0 0 0; opacity:0.94; font-size:0.94rem;">
                {'Acoplando el modelo abierto <b>CellGemma E4B</b> (Apache 2.0) con <b>NeuronAI (v3.0)</b> e inversión espectral Bayesiana de EEG humano'
                 if is_es else
                 'Coupling open-weight <b>CellGemma E4B</b> (Apache 2.0) molecular perturbation priors with <b>NeuronAI (v3.0)</b> single-cell excitability &amp; Bayesian EEG spectral inversion'}
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown(
        f"""
        <div class="ncg-guide">
            <b>{'Guía Rápida en 3 Pasos:' if is_es else '3-Step Reviewer Quick Start:'}</b>
            {'1) Elige una grabación CC0 o sube tu EEG en la barra izquierda → 2) Selecciona el protocolo CellGemma / % RMT → 3) Inspecciona el ajuste espectral y descarga tu informe (.DOCX, .CSV, .JSON, .PNG 300 DPI).'
             if is_es else
             '1) Pick a real CC0 recording or upload your own EEG in the sidebar → 2) Choose the CellGemma rTMS/drug prior → 3) Inspect spectral fits & download your full report (.DOCX, .CSV, .JSON, 300-DPI .PNG).'}
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown(
        f"""
        <div class="ncg-disclaimer">
            <b>{'Generador de Hipótesis de Investigación:' if is_es else 'Research-Only Hypothesis Generator:'}</b>
            {'Predicciones biofísicas cuantitativas in silico para investigación y revisión por pares (no uso clínico). Independiente de Google DeepMind (sobre Apache 2.0 google/cellgemma-e4b y Neuron ASD DOI: 10.1007/s12021-026-09839-5).'
             if is_es else
             'Quantitative in silico biophysical predictions for computational neuroscience research and peer review—not clinical diagnostics. Built independently upon Apache 2.0 google/cellgemma-e4b (not affiliated with Google DeepMind) and NeuronAI (extending Neuron ASD, DOI: 10.1007/s12021-026-09839-5).'}
        </div>
        """,
        unsafe_allow_html=True,
    )

    last_eeg_bridge: Optional[Dict[str, Any]] = None
    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "1. Laboratorio EEG e Inversión" if is_es else "1. EEG Lab & Bayesian Inversion",
            "2. Simulador Hodgkin-Huxley" if is_es else "2. Single-Cell Hodgkin-Huxley Simulator",
            "3. Filtro Seguridad CellGemma" if is_es else "3. CellGemma rTMS Safety Filter",
            "4. Auditoría Fase 2 y Figuras" if is_es else "4. Phase 2 Empirical Audit & Figures",
        ]
    )

    with tab1:
        if target_bytes is None:
            st.info(
                "Sube un archivo EEG en la barra lateral (o cambia a una grabación OpenNeuro CC0 incluida) para iniciar."
                if is_es
                else "Upload a custom EEG recording in the sidebar (or switch to a bundled OpenNeuro CC0 `.edf` sample) to begin analysis."
            )
        else:
            try:
                loaded_t = load_eeg_any(target_bytes, filename=target_name, fs_override_hz=fs_fallback)
                spec_t = extract_uploaded_eeg_spectrum(loaded_t["data_uv"], loaded_t["fs_hz"], line_freq_hz=line_freq_hz, ch_names=loaded_t["ch_names"])

                spec_b = None
                if base_bytes is not None:
                    loaded_b = load_eeg_any(base_bytes, filename=base_name, fs_override_hz=fs_fallback)
                    spec_b = extract_uploaded_eeg_spectrum(loaded_b["data_uv"], loaded_b["fs_hz"], line_freq_hz=line_freq_hz, ch_names=loaded_b["ch_names"])

                inv_res = analyze_eeg_neuronai_vs_ncgnet(
                    target_feats=spec_t["features"],
                    priors_dict=priors,
                    protocol_base=proto_key,
                    rmt_pct=rmt_pct,
                    baseline_feats=spec_b["features"] if spec_b is not None else None,
                    run_mcmc_flag=run_mcmc,
                    n_mcmc=750,
                )
                cand_elec = rank_candidate_electrodes(spec_t, inv_res["spectral_profile"], spec_baseline=spec_b, top_k=5)

                prof = inv_res["spectral_profile"]
                stim_guide = build_experimental_stimulation_guide(
                    inv_res["hh_bridge_preset"],
                    prof,
                    candidate_electrodes=cand_elec,
                )
                pharm_res = run_cellgemma_pharmacological_search(inv_res, prof, res_dir=RES_P2)
                pharma_png = render_pharmacology_figure_png(pharm_res, lang="es" if is_es else "en")
                last_eeg_bridge = {
                    "target_name": target_name,
                    "protocol_key": proto_key,
                    "ei_ratio": float(inv_res["ei_ratio_ncgnet"]),
                    "profile": prof,
                    "preset": inv_res["hh_bridge_preset"],
                    "candidate_electrodes": cand_elec,
                    "stim_guide": stim_guide,
                    "pharmacological_profile": pharm_res,
                }
                prof_lbl = prof["label_es"] if is_es else prof["label_en"]
                prof_hint = prof["hint_es"] if is_es else prof["hint_en"]
                ei_val = float(inv_res["ei_ratio_ncgnet"])
                chi_val = float(spec_t["features"]["aperiodic_1f_exp"])

                c1, c2, c3, c4, c5 = st.columns(5)
                c1.metric(
                    "RMSE Espectral NCG-Net" if is_es else "NCG-Net Spectral RMSE",
                    f"{inv_res['rmse_ncgnet']:.3f}",
                    delta=f"{inv_res['rmse_ncgnet'] - inv_res['rmse_neuronai']:+.3f} vs NeuronAI",
                    delta_color="inverse",
                )
                c2.metric(
                    "RMSE NeuronAI Solo" if is_es else "NeuronAI Only RMSE",
                    f"{inv_res['rmse_neuronai']:.3f}",
                    delta="Ganancias libres" if is_es else "Unconstrained gains",
                )
                c3.metric(
                    "Validez Biofísica" if is_es else "Bounds Validity",
                    f"{'100% Válido' if is_es else '100% Valid'}" if inv_res["valid_ncgnet"] else "Clipped",
                    delta=f"{loaded_t['source_format']} ({spec_t['n_channels']} ch)",
                )
                c4.metric(
                    "Exponente 1/f χ" if is_es else "Observed 1/f Exponent χ",
                    f"{chi_val:.2f}",
                    delta=f"{spec_t['duration_sec']:.1f} s @ {spec_t['fs_out']:.0f} Hz",
                )
                c5.metric(
                    "Razón E/I y Perfil" if is_es else "E/I Ratio & Profile",
                    f"{ei_val:.2f}",
                    delta=prof_lbl,
                    delta_color="off",
                )

                bg_map = {"hyper": "#fef2f2", "balanced": "#ecfdf5", "hypo": "#eff6ff"}
                fg_map = {"hyper": "#991b1b", "balanced": "#166534", "hypo": "#1e40af"}
                pkey = str(prof["profile_key"])
                st.markdown(
                    f"""
                    <div style="background:{bg_map.get(pkey, '#ecfdf5')}; border-left:4px solid {prof['color']}; color:{fg_map.get(pkey, '#166534')}; padding:0.62rem 0.95rem; border-radius:6px; margin:0.35rem 0 0.9rem 0; font-size:0.9rem;">
                        {(f"Perfil Espectral y E/I Automático: <b>{prof_lbl}</b> (E/I NCG-Net = {ei_val:.2f} | 1/f χ = {chi_val:.2f}) — Sugerencia de investigación: {prof_hint}."
                          if is_es else
                          f"Automatic E/I &amp; Spectral Profile: <b>{prof_lbl}</b> (NCG-Net E/I = {ei_val:.2f} | 1/f χ = {chi_val:.2f}) — Research hypothesis hint: {prof_hint}.")}
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                col_l, col_r = st.columns(2)
                with col_l:
                    st.subheader("Vista Previa de Trazos EEG (4 Canales, 5 s)" if is_es else "Uploaded EEG Time-Series Preview (First 4 Channels, 5 s)")
                    fig_ts, ax_ts = plt.subplots(figsize=(6.2, 3.6))
                    eeg_p = spec_t["eeg_proc"]
                    n_show_ch = min(4, eeg_p.shape[0])
                    n_show_s = min(eeg_p.shape[1], int(5.0 * spec_t["fs_out"]))
                    t_ax = np.arange(n_show_s) / spec_t["fs_out"]
                    ch_names = loaded_t["ch_names"]
                    scale_uv = max(25.0, float(np.percentile(np.abs(eeg_p[:n_show_ch, :n_show_s]), 98)) * 2.1)
                    for ci in range(n_show_ch):
                        ax_ts.plot(t_ax, eeg_p[ci, :n_show_s] + (n_show_ch - 1 - ci) * scale_uv, lw=0.75, color="#1d4e89")
                        ax_ts.text(-0.1, (n_show_ch - 1 - ci) * scale_uv, str(ch_names[ci])[:8], ha="right", va="center", fontsize=8)
                    ax_ts.set_yticks([])
                    ax_ts.set_xlim(-0.55, 5.05)
                    ax_ts.set_xlabel("Tiempo (s)" if is_es else "Time (s)")
                    ax_ts.set_title(f"{target_name} ({spec_t['n_channels']} EEG ch, 1-45 Hz)")
                    ax_ts.spines["top"].set_visible(False)
                    ax_ts.spines["right"].set_visible(False)
                    ax_ts.spines["left"].set_visible(False)
                    st.pyplot(fig_ts, clear_figure=True)
                    plt.close(fig_ts)

                    st.markdown("**Potencias Relativas de Banda (1–45 Hz)**" if is_es else "**Extracted Relative Band Powers (1–45 Hz)**")
                    st.dataframe(pd.DataFrame([spec_t["rel_bands"]]).style.format("{:.3f}"), width="stretch", hide_index=True)

                with col_r:
                    st.subheader("Ajuste PSD y Ganancias E/I Inferidas" if is_es else "Head-to-Head PSD Fit & Inferred E/I Receptor Scaling")
                    fig_sp, (ax_p, ax_g) = plt.subplots(1, 2, figsize=(7.4, 3.6), constrained_layout=True)
                    ax_p.semilogy(spec_t["freqs"], spec_t["psd_norm"], color="#111827", lw=1.8, label="EEG Obs." if is_es else "Observed EEG")
                    ax_p.semilogy(inv_res["freqs"], inv_res["psd_basal_norm"], color="#94a3b8", ls=":", lw=1.2, label="NeuronAI Basal" if is_es else "Basal NeuronAI")
                    ax_p.semilogy(inv_res["freqs"], inv_res["psd_neuronai_norm"], color="#eb6834", ls="--", lw=1.5, label="NeuronAI Solo" if is_es else "NeuronAI Only")
                    ax_p.semilogy(inv_res["freqs"], inv_res["psd_ncgnet_norm"], color="#1d4e89", lw=1.8, label="NCG-Net (MAP)")
                    ax_p.set_xlabel("Frecuencia (Hz)" if is_es else "Frequency (Hz)")
                    ax_p.set_ylabel("PSD Normalizada (1/Hz)" if is_es else "Normalized PSD (1/Hz)")
                    ax_p.set_title("Welch PSD vs. Modelo" if is_es else "Welch PSD vs. Model Predictions")
                    ax_p.spines["top"].set_visible(False)
                    ax_p.spines["right"].set_visible(False)
                    ax_p.legend(fontsize=7.2, frameon=True)

                    xf = np.arange(len(FAMILIES))
                    wf = 0.35
                    ax_g.bar(xf - wf / 2, [inv_res["g_neuronai"][f] for f in FAMILIES], width=wf, color="#eb6834", label="NeuronAI Solo" if is_es else "NeuronAI Only")
                    ax_g.bar(xf + wf / 2, [inv_res["g_ncgnet"][f] for f in FAMILIES], width=wf, color="#1d4e89", label="NCG-Net (g_post)")
                    ax_g.axhline(1.0, color="k", ls=":", lw=0.9)
                    ax_g.set_xticks(xf)
                    ax_g.set_xticklabels(["NMDA", "AMPA", "GABA_A", "GABA_B/K"], rotation=15)
                    ax_g.set_ylabel("Ganancia Relativa" if is_es else "Relative receptor gain")
                    ax_g.set_title("Ganancias Sinápticas" if is_es else "Post-Modulation Synaptic Gains")
                    ax_g.spines["top"].set_visible(False)
                    ax_g.spines["right"].set_visible(False)
                    ax_g.legend(fontsize=7.2, frameon=True)
                    st.pyplot(fig_sp)

                    png_buf = io.BytesIO()
                    fig_sp.savefig(png_buf, format="png", dpi=300, bbox_inches="tight")
                    plt.close(fig_sp)
                    png_bytes = png_buf.getvalue()

                    summary_tbl = pd.DataFrame([
                        {
                            "Family": f,
                            "CellGemma_DeltaTheta": inv_res["delta_theta"][f],
                            "NCGNet_Alpha_MAP": inv_res["alpha_map"][f],
                            "NCGNet_g_post": inv_res["g_ncgnet"][f],
                            "NeuronAI_g_free": inv_res["g_neuronai"][f],
                            **({"MCMC_CrI95_Lo": inv_res["mcmc_summary"][f]["cri95_lo"], "MCMC_CrI95_Hi": inv_res["mcmc_summary"][f]["cri95_hi"]} if inv_res["mcmc_summary"] else {}),
                        }
                        for f in FAMILIES
                    ])
                    st.dataframe(summary_tbl.style.format({c: "{:.3f}" for c in summary_tbl.columns if c != "Family"}), width="stretch", hide_index=True)

                    stem = Path(target_name).stem
                    json_payload = {
                        "target_file": target_name,
                        "baseline_file": base_name or None,
                        "protocol": proto_key,
                        "rmt_pct": rmt_pct,
                        "rmse_ncgnet": inv_res["rmse_ncgnet"],
                        "rmse_neuronai": inv_res["rmse_neuronai"],
                        "ei_ratio_ncgnet": inv_res["ei_ratio_ncgnet"],
                        "ei_ratio_neuronai": inv_res["ei_ratio_neuronai"],
                        "spectral_profile": inv_res["spectral_profile"],
                        "candidate_electrodes": cand_elec,
                        "experimental_stimulation_guide": stim_guide,
                        "pharmacological_profile": pharm_res,
                        "alpha_map": inv_res["alpha_map"],
                        "g_ncgnet": inv_res["g_ncgnet"],
                        "g_neuronai": inv_res["g_neuronai"],
                        "delta_theta": inv_res["delta_theta"],
                    }
                    docx_bytes = _build_docx_report_bytes(
                        target_name, base_name, proto_key, rmt_pct, line_freq_hz,
                        loaded_t, spec_t, inv_res, png_bytes, is_es,
                        cand_elec=cand_elec, stim_guide=stim_guide, pharm_res=pharm_res, pharma_png_bytes=pharma_png,
                    )

                    dl1, dl2, dl3, dl4 = st.columns(4)
                    if docx_bytes is not None:
                        dl1.download_button(
                            "📄 Informe .DOCX" if is_es else "📄 Word (.DOCX)",
                            docx_bytes,
                            file_name=f"{stem}_ncgnet_report.docx",
                            mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                        )
                    dl2.download_button(
                        "📊 CSV",
                        summary_tbl.to_csv(index=False).encode("utf-8"),
                        file_name=f"{stem}_ncgnet_report.csv",
                        mime="text/csv",
                    )
                    dl3.download_button(
                        "🧬 JSON",
                        json.dumps(json_payload, indent=2).encode("utf-8"),
                        file_name=f"{stem}_ncgnet_report.json",
                        mime="application/json",
                    )
                    dl4.download_button(
                        "🖼️ PNG 300-DPI",
                        png_bytes,
                        file_name=f"{stem}_ncgnet_spectrum.png",
                        mime="image/png",
                    )

                if cand_elec and cand_elec.get("top_candidates"):
                    st.markdown("---")
                    st.subheader(
                        "🎯 Electrodos Candidatos para Modulación (Mapa Topográfico Exploratorio)"
                        if is_es
                        else "🎯 Exploratory Candidate Target Electrodes (Scalp Hotspot Map)"
                    )
                    el_df = pd.DataFrame([
                        {
                            "Rank": f"#{r['rank']}",
                            "Electrode": r["electrode"],
                            "Cortical_Region": r["region_es"] if is_es else r["region_en"],
                            "chi_1f": r["chi"],
                            "Delta_chi": r["delta_chi"],
                            "Slow_%": r["slow_pct"],
                            "Fast_%": r["fast_pct"],
                            "Exploratory_Direction": r["direction_es"] if is_es else r["direction_en"],
                        }
                        for r in cand_elec["top_candidates"]
                    ])
                    st.dataframe(
                        el_df.style.format({"chi_1f": "{:.2f}", "Delta_chi": "{:+.2f}", "Slow_%": "{:.1f}%", "Fast_%": "{:.1f}%"}),
                        width="stretch",
                        hide_index=True,
                    )
                    st.caption(cand_elec["note_es"] if is_es else cand_elec["note_en"])

                if isinstance(pharm_res, dict) and pharm_res.get("top10"):
                    st.markdown("---")
                    st.subheader(
                        "🧬 Perfil de Neuromodulación Farmacológica Sugerido por CellGemma (Solo Investigación)"
                        if is_es
                        else "🧬 CellGemma-Guided Neuromodulation & Top-10 Pharmacological Hypotheses (Research Only)"
                    )
                    st.warning(pharm_res["disclaimer_es"] if is_es else pharm_res["disclaimer_en"])
                    if pharm_res.get("is_already_balanced"):
                        st.info(
                            "ℹ️ Perfil Balanceado detectado: el balance E/I basal está próximo al equilibrio normativo; los porcentajes muestran sensibilidad exploratoria y no implican déficit corrector obligatorio."
                            if is_es
                            else "ℹ️ Balanced profile detected: baseline cortical E/I is near normative equilibrium; reductions reflect exploratory sensitivity rather than an obligatory corrective deficit."
                        )

                    bs = pharm_res["best_single"]
                    bc = pharm_res["best_combo"]
                    rc = pharm_res["random_control"]
                    pk1, pk2, pk3 = st.columns(3)
                    pk1.markdown(
                        f"""<div style="background:#fff; border:1px solid #d8e0ea; border-top:4px solid #eb6834; border-radius:9px; padding:0.75rem 0.9rem;">
                        <div style="font-size:0.76rem; font-weight:700; color:#52606d; text-transform:uppercase;">{'Mejor Diana Individual (k=1)' if is_es else 'Best Single-Target (k=1)'}</div>
                        <div style="font-size:1.02rem; font-weight:700; color:#142841; margin:2px 0;">{bs['combination']}</div>
                        <div style="font-size:1.45rem; font-weight:800; color:#142841;">{bs['improvement_verified']:.1f}% <span style="font-size:0.75rem; background:#ecfdf5; color:#166534; padding:2px 8px; border-radius:99px;">{bs['stability_es' if is_es else 'stability_en']}</span></div>
                        <div style="font-size:0.79rem; color:#475569; margin-top:4px;">{'IC 95%' if is_es else '95% CI'}: [{bs['ci_lo']:.1f}, {bs['ci_hi']:.1f}]% · {bs['pct_streams_improved']:.0f}% &gt;0 · CellGemma {bs['cellgemma_coherence_pct']:.0f}%<br><i>{bs['manual_equivalent_es' if is_es else 'manual_equivalent_en']}</i></div>
                        </div>""",
                        unsafe_allow_html=True,
                    )
                    pk2.markdown(
                        f"""<div style="background:#fff; border:1px solid #d8e0ea; border-top:4px solid #1baf7a; border-radius:9px; padding:0.75rem 0.9rem;">
                        <div style="font-size:0.76rem; font-weight:700; color:#52606d; text-transform:uppercase;">{'Mejor Combinación Multi-Diana (k≤3)' if is_es else 'Best Multi-Target Combination (k≤3)'}</div>
                        <div style="font-size:1.02rem; font-weight:700; color:#142841; margin:2px 0;">{bc['combination']}</div>
                        <div style="font-size:1.45rem; font-weight:800; color:#142841;">{bc['improvement_verified']:.1f}% <span style="font-size:0.75rem; background:#ecfdf5; color:#166534; padding:2px 8px; border-radius:99px;">{bc['stability_es' if is_es else 'stability_en']}</span></div>
                        <div style="font-size:0.79rem; color:#475569; margin-top:4px;">{'IC 95%' if is_es else '95% CI'}: [{bc['ci_lo']:.1f}, {bc['ci_hi']:.1f}]% · {bc['pct_streams_improved']:.0f}% &gt;0 · CellGemma {bc['cellgemma_coherence_pct']:.0f}%<br><i>{bc['manual_equivalent_es' if is_es else 'manual_equivalent_en']}</i></div>
                        </div>""",
                        unsafe_allow_html=True,
                    )
                    p_str = "< 0.004" if pharm_res["p_vs_random"] <= 0.004 else f"= {pharm_res['p_vs_random']:.3f}"
                    pk3.markdown(
                        f"""<div style="background:#fff; border:1px solid #d8e0ea; border-top:4px solid #64748b; border-radius:9px; padding:0.75rem 0.9rem;">
                        <div style="font-size:0.76rem; font-weight:700; color:#52606d; text-transform:uppercase;">{'Control Aleatorio Emparejado' if is_es else 'Matched Random Control'}</div>
                        <div style="font-size:0.96rem; font-weight:700; color:#142841; margin:2px 0;">{rc['name_es' if is_es else 'name_en']}</div>
                        <div style="font-size:1.45rem; font-weight:800; color:#142841;">{rc['improvement_verified']:.1f}%</div>
                        <div style="font-size:0.79rem; color:#475569; margin-top:4px;">{'IC 95%' if is_es else '95% CI'}: [{rc['ci_lo']:.1f}, {rc['ci_hi']:.1f}]% · {rc['pct_streams_improved']:.0f}% &gt;0<br>p {p_str} vs. Best Combo ({pharm_res['gain_vs_random_pct']:+.1f}%)</div>
                        </div>""",
                        unsafe_allow_html=True,
                    )

                    st.write("")
                    if pharm_res["combo_beats_single"]:
                        st.success(
                            f"✅ Sinergia Multi-Diana Confirmada (entre {pharm_res['n_combinations_evaluated']} combinaciones): "
                            f"**{bc['combination']}** supera a la Mejor Diana Individual (**{bs['combination']}**) por "
                            f"**{bc['improvement_verified'] - bs['improvement_verified']:.1f}%** (> suelo de ruido ±{pharm_res['noise_floor_pct']:.1f}%), "
                            f"con coherencia **CellGemma E4B = {bc['cellgemma_coherence_pct']:.1f}%** (`{bc['closest_cellgemma_signature']}`)."
                            if is_es else
                            f"✅ Verified Multi-Target Synergy (across {pharm_res['n_combinations_evaluated']} evaluated supports): "
                            f"**{bc['combination']}** beats Best Single-Target (**{bs['combination']}**) by "
                            f"**{bc['improvement_verified'] - bs['improvement_verified']:.1f}%** (above ±{pharm_res['noise_floor_pct']:.1f}% noise floor), "
                            f"with **CellGemma E4B coherence = {bc['cellgemma_coherence_pct']:.1f}%** (`{bc['closest_cellgemma_signature']}`)."
                        )
                    else:
                        st.info(
                            f"ℹ️ Diana Individual Comparable (control anti-sobreajuste): **{bc['combination']}** no supera con holgura sobre el suelo de ruido (±{pharm_res['noise_floor_pct']:.1f}%) a **{bs['combination']}**; prioriza hipótesis parsimoniosas (k=1–2)."
                            if is_es else
                            f"ℹ️ Single-Target Comparable (overfitting guard): **{bc['combination']}** does not robustly exceed **{bs['combination']}** beyond the ±{pharm_res['noise_floor_pct']:.1f}% noise floor; parsimonious k=1–2 hypotheses remain competitive."
                        )

                    st.image(pharma_png, width="stretch")

                    st.markdown(
                        "#### 📋 Tabla Top 10 Combinaciones, Equivalentes Manuales e Hipótesis Farmacológicas"
                        if is_es
                        else "#### 📋 Top 10 Combinations, Manual Equivalents & Pharmacological Hypotheses"
                    )
                    top10_df = pd.DataFrame([
                        {
                            "#": r["rank"],
                            ("Combinación" if is_es else "Combination"): r["combination"],
                            ("Genes" if is_es else "Target Genes"): r["target_genes"],
                            ("Modelo %" if is_es else "Model %"): r["improvement_model"],
                            ("Verificada CRN %" if is_es else "Verified CRN %"): r["improvement_verified"],
                            ("IC 95%" if is_es else "95% CI"): f"[{r['ci_lo']:.1f}, {r['ci_hi']:.1f}]%",
                            ("Coherencia CG %" if is_es else "CellGemma %"): r["cellgemma_coherence_pct"],
                            ("Firma CellGemma" if is_es else "Closest CellGemma Signature"): r["closest_cellgemma_signature"],
                            ("Estabilidad" if is_es else "Stability"): r["stability_es" if is_es else "stability_en"],
                            ("Equivalente Manual" if is_es else "Manual Equivalent"): r["manual_equivalent_es" if is_es else "manual_equivalent_en"],
                            ("Hipótesis Farmacológica" if is_es else "Pharmacological Hypothesis"): r["hypothesis_es" if is_es else "hypothesis_en"],
                        }
                        for r in pharm_res["top10"]
                    ])
                    st.dataframe(top10_df, width="stretch", hide_index=True)
                    st.caption(
                        "Nota operativa (NeuronAI + CellGemma): si las candidatas del Top-5 difieren en menos de 1–2% con IC 95% solapados, interprétalas como hipótesis biológicas equivalentes priorizando mayor Coherencia CellGemma."
                        if is_es else
                        "Operational note (NeuronAI + CellGemma): when Top-5 candidates differ by < 1–2% with overlapping 95% CIs, interpret them as an equivalent hypothesis cluster and prioritize higher CellGemma coherence."
                    )
                    st.download_button(
                        "⬇️ Exportar Top 10 (.CSV)" if is_es else "⬇️ Download Top 10 (.CSV)",
                        data=top10_df.to_csv(index=False).encode("utf-8-sig"),
                        file_name=f"{stem}_ncgnet_top10_pharma.csv",
                        mime="text/csv",
                        key="dl_top10_csv",
                    )

            except Exception as exc:
                st.error(f"Could not parse or analyze uploaded EEG: {exc}")

    with tab2:
        st.subheader("Simulador Unicelular Cortical Hodgkin-Huxley + Ca2+ / AHP" if is_es else "Single-Compartment Cortical Hodgkin-Huxley + Ca2+ / AHP Lab")
        presets = (
            {
                "Arquetipo Cortical Basal": np.array([1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]),
                "Interneurona Rápida Pvalb (Fast-Spiking)": np.array([1.25, 1.85, 0.25, 0.85, 0.90, 1.35, 0.85]),
                "Interneurona Adaptativa Sst": np.array([0.95, 0.95, 1.90, 1.15, 1.10, 0.85, 0.95]),
                "Neurona Piramidal Humana L2/3": np.array([1.05, 0.80, 1.35, 1.95, 1.20, 0.70, 1.45]),
            }
            if is_es
            else {
                "Cortical Baseline Archetype": np.array([1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]),
                "Fast-Spiking Pvalb Interneuron": np.array([1.25, 1.85, 0.25, 0.85, 0.90, 1.35, 0.85]),
                "Adapting Sst Interneuron": np.array([0.95, 0.95, 1.90, 1.15, 1.10, 0.85, 0.95]),
                "Human L2/3 Pyramidal Neuron": np.array([1.05, 0.80, 1.35, 1.95, 1.20, 0.70, 1.45]),
            }
        )
        preset_keys = list(presets.keys())
        hh_modes = (
            [
                "🔗 Enlazado al Perfil EEG (Pestaña 1)",
                "⚡ Probar Contra-Modulación (Reequilibrio)",
                "🎛️ Exploración Manual (Basal 1.00×)",
            ]
            if is_es
            else [
                "🔗 Link to Tab 1 EEG Profile",
                "⚡ Test Rebalancing Counter-Modulation",
                "🎛️ Manual Exploration (Basal 1.00×)",
            ]
        )
        default_hh_mode_idx = 0 if last_eeg_bridge is not None else 2
        hh_mode_lbl = st.radio(
            "Modo de Puente Mecanístico (Paso 2 → Paso 3)" if is_es else "Mechanistic Bridge Mode (Tab 1 → Tab 2)",
            hh_modes,
            index=default_hh_mode_idx,
            horizontal=True,
        )
        hh_mode_idx = hh_modes.index(hh_mode_lbl)

        if last_eeg_bridge is not None and hh_mode_idx in (0, 1):
            bp = last_eeg_bridge["preset"]
            active_cfg = bp["counter_modulation"] if hh_mode_idx == 1 else bp
            prof_b = last_eeg_bridge["profile"]
            prof_b_lbl = prof_b["label_es"] if is_es else prof_b["label_en"]
            rat_txt = bp["rationale_es"] if is_es else bp["rationale_en"]
            ce_b = last_eeg_bridge.get("candidate_electrodes", {})
            hs_b = ce_b.get("primary_hotspot") if isinstance(ce_b, dict) else None
            hs_tag = (
                f" · 📍 {'Electrodo foco #1' if is_es else 'Hotspot #1'}: <b>{hs_b['electrode']}</b> ({hs_b['region_es' if is_es else 'region_en']})"
                if hs_b
                else ""
            )
            act_txt = (
                f"{bp['counter_type_es']} ({bp['counter_delta_es']}) — Revisa las métricas de Beneficio Homeostático abajo."
                if (hh_mode_idx == 1 and is_es)
                else (
                    f"{bp['counter_type_en']} ({bp['counter_delta_en']}) — Check the Homeostatic Benefit metrics below."
                    if hh_mode_idx == 1
                    else (bp["next_action_es"] if is_es else bp["next_action_en"])
                )
            )
            bg_b = {"hyper": "#fef2f2", "balanced": "#ecfdf5", "hypo": "#eff6ff"}.get(str(prof_b["profile_key"]), "#ecfdf5")
            fg_b = {"hyper": "#991b1b", "balanced": "#166534", "hypo": "#1e40af"}.get(str(prof_b["profile_key"]), "#166534")
            st.markdown(
                f"""
                <div style="background:{bg_b}; border-left:4px solid {prof_b['color']}; color:{fg_b}; padding:0.65rem 0.95rem; border-radius:6px; margin-bottom:0.8rem; font-size:0.89rem;">
                    <b>{last_eeg_bridge['target_name']}</b> · E/I = {last_eeg_bridge['ei_ratio']:.2f} (<b>{prof_b_lbl}</b>){hs_tag}<br>
                    {rat_txt}<br>
                    <b>👉 {'Siguiente paso:' if is_es else 'What to inspect:'}</b> {act_txt}
                </div>
                """,
                unsafe_allow_html=True,
            )
            default_arch_idx = 3  # Human L2/3 Pyramidal Neuron
            d_iinj = int(round(float(active_cfg["i_inj_pa"])))
            d_gna = float(active_cfg["g_na_fold"])
            d_gkd = float(active_cfg["g_kd_fold"])
            d_gm = float(active_cfg["g_m_fold"])
            d_gh = float(active_cfg["g_h_fold"])
            d_gca = float(active_cfg["g_ca_fold"])
            w_sfx = f"{hh_mode_idx}_{last_eeg_bridge['target_name']}_{last_eeg_bridge['protocol_key']}"
        else:
            default_arch_idx = 1 if last_eeg_bridge is None else 3
            d_iinj, d_gna, d_gkd, d_gm, d_gh, d_gca = 120, 1.0, 1.0, 1.0, 1.0, 1.0
            w_sfx = f"manual_{hh_mode_idx}"

        sc1, sc2 = st.columns([1.0, 2.0])
        with sc1:
            preset_name = st.selectbox(
                "Arquetipo Cortical" if is_es else "Cortical Subclass Archetype",
                preset_keys,
                index=default_arch_idx,
                key=f"hh_arch_{w_sfx}",
            )
            pmul = presets[preset_name]
            i_inj = float(st.slider("Corriente Inyectada (pA)" if is_es else "Step Current Injection (pA)", 40, 240, d_iinj, step=10, key=f"hh_i_{w_sfx}"))
            g_na_m = float(st.slider("g_Na (SCN1A/2A) fold", 0.3, 2.2, d_gna, 0.05, key=f"hh_na_{w_sfx}"))
            g_kd_m = float(st.slider("g_Kd (KCNC1/2) fold", 0.3, 2.4, d_gkd, 0.05, key=f"hh_kd_{w_sfx}"))
            g_m_m = float(st.slider("g_M (KCNQ2/3) fold", 0.1, 2.6, d_gm, 0.05, key=f"hh_m_{w_sfx}"))
            g_h_m = float(st.slider("g_h (HCN1/2) fold", 0.2, 2.6, d_gh, 0.05, key=f"hh_h_{w_sfx}"))
            g_ca_m = float(st.slider("g_Ca (CACNA1A) fold", 0.2, 2.2, d_gca, 0.05, key=f"hh_ca_{w_sfx}"))

        theta_basal = BASELINE_THETA * pmul
        v_basal = simulate_hh_ca_batch(theta_basal[None, :], i_inj_pa=120.0, dt=0.05, t_total=320.0)[0]
        traits_basal = biophysical_forward_numpy(theta_basal[None, :])[0]

        theta_cur = BASELINE_THETA * pmul * np.array([g_na_m, g_kd_m, g_m_m, g_h_m, g_ca_m, 1.0, 1.0])
        v_trace = simulate_hh_ca_batch(theta_cur[None, :], i_inj_pa=i_inj, dt=0.05, t_total=320.0)[0]
        traits_pred = biophysical_forward_numpy(theta_cur[None, :])[0]

        sp_base = int(np.sum((v_basal[:-1] < 0.0) & (v_basal[1:] >= 0.0)))
        sp_mod = int(np.sum((v_trace[:-1] < 0.0) & (v_trace[1:] >= 0.0)))

        traits_eeg = None
        sp_eeg = None
        if last_eeg_bridge is not None and preset_name == preset_keys[3]:
            ep = last_eeg_bridge["preset"]
            th_e = BASELINE_THETA * pmul * np.array([ep["g_na_fold"], ep["g_kd_fold"], ep["g_m_fold"], ep["g_h_fold"], ep["g_ca_fold"], 1.0, 1.0])
            v_eeg = simulate_hh_ca_batch(th_e[None, :], i_inj_pa=float(ep["i_inj_pa"]), dt=0.05, t_total=320.0)[0]
            traits_eeg = biophysical_forward_numpy(th_e[None, :])[0]
            sp_eeg = int(np.sum((v_eeg[:-1] < 0.0) & (v_eeg[1:] >= 0.0)))

        hm = compute_hh_homeostatic_metrics(traits_pred, sp_mod, traits_basal, sp_base, traits_eeg=traits_eeg, spikes_eeg=sp_eeg)
        hk1, hk2, hk3 = st.columns(3)
        hk1.metric(
            "Alineación Homeostática" if is_es else "Homeostatic Alignment",
            f"{hm['alignment_pct']:.1f}%",
            delta=hm["status_es"] if is_es else hm["status_en"],
            delta_color="off",
        )
        if hm["recovery_benefit_pct"] is not None:
            ben_val = float(hm["recovery_benefit_pct"])
            if abs(ben_val) < 0.5 and hm.get("eeg_alignment_pct") is not None and hm["eeg_alignment_pct"] < 92.0:
                ben_delta = "Estado EEG sin modular — prueba Contra-Modulación" if is_es else "Untreated EEG state — switch to Counter-Modulation"
            else:
                ben_delta = f"{hm['delta_alignment_pct']:+.1f}% vs EEG" if hm["delta_alignment_pct"] is not None else None
        else:
            ben_delta = None
        hk2.metric(
            "Beneficio Neto (vs. EEG)" if is_es else "Net Benefit (vs. EEG)",
            f"{hm['recovery_benefit_pct']:+.1f}%" if hm["recovery_benefit_pct"] is not None else "--",
            delta=ben_delta,
        )
        hk3.metric(
            "Espigas (Actual / Basal)" if is_es else "Spikes (Current / Basal)",
            f"{sp_mod} / {sp_base}",
            delta=f"EEG={sp_eeg} APs" if sp_eeg is not None else None,
            delta_color="off",
        )

        with sc2:
            t_ms = np.arange(len(v_trace)) * 0.05
            fig_hh, ax_hh = plt.subplots(figsize=(7.0, 3.2))
            ax_hh.plot(
                t_ms,
                v_basal,
                color="#94a3b8",
                ls="--",
                lw=1.1,
                label=f"Referencia Basal (+120 pA · {sp_base} espigas)" if is_es else f"Basal Reference (+120 pA · {sp_base} spikes)",
            )
            ax_hh.plot(
                t_ms,
                v_trace,
                color="#1d4e89",
                lw=1.35,
                label=f"Neurona Actual (+{i_inj:.0f} pA · {sp_mod} espigas)" if is_es else f"Current Neuron (+{i_inj:.0f} pA · {sp_mod} spikes)",
            )
            ax_hh.set_xlabel("Tiempo (ms)" if is_es else "Time (ms)")
            ax_hh.set_ylabel("Potencial V (mV)" if is_es else "Membrane Potential V (mV)")
            ax_hh.set_title(
                f"{preset_name} (+{i_inj:.0f} pA) · {'Espigas' if is_es else 'Spikes'}: {sp_mod} vs. Basal {sp_base}"
            )
            ax_hh.legend(fontsize=7.6, frameon=True, loc="upper right")
            ax_hh.spines["top"].set_visible(False)
            ax_hh.spines["right"].set_visible(False)
            st.pyplot(fig_hh, clear_figure=True)
            plt.close(fig_hh)

            tr_df = pd.DataFrame({"Biophysical Parameter": list(THETA_NAMES), "Value": theta_cur})
            ph_df = pd.DataFrame({
                "ipfx Trait": list(TRAIT_NAMES),
                "Basal": traits_basal,
                "Current": traits_pred,
                "Delta": traits_pred - traits_basal,
            })
            tc1, tc2 = st.columns([0.9, 1.3])
            tc1.dataframe(tr_df.style.format({"Value": "{:.3f}"}), width="stretch", hide_index=True)
            tc2.dataframe(ph_df.style.format({"Basal": "{:.2f}", "Current": "{:.2f}", "Delta": "{:+.2f}"}), width="stretch", hide_index=True)

        with st.expander("📖 Glosario: Parámetros HH+Ca²⁺, Rasgos ipfx y Contra-Modulación" if is_es else "📖 Glossary: HH+Ca²⁺ Parameters, ipfx Traits & Counter-Modulation"):
            g_hh = pd.DataFrame(
                [
                    ("I_inj (pA)", "Corriente despolarizante inyectada (empuje E/I sináptico neto)." if is_es else "Injected depolarizing current (proxy for net E/I drive)."),
                    ("g_Na (SCN1A/2A)", "Conductancia rápida de sodio; controla subida del PA y umbral." if is_es else "Fast Na+ conductance; controls AP upstroke and threshold."),
                    ("g_Kd (KCNC1/2)", "Conductancia retardada de potasio; repolariza cada espiga." if is_es else "Delayed-rectifier K+ conductance; repolarizes each spike."),
                    ("g_M (KCNQ2/3)", "Freno lento de potasio tipo M (GABA_B/K+); su alza suprime espigas." if is_es else "Slow M-type K+ brake (GABA_B/K+); raising it suppresses bursts."),
                    ("g_h (HCN1/2)", "Corriente hiperpolarizante HCN abundante en piramidales L2/3." if is_es else "Hyperpolarization-activated sag current enriched in L2/3 pyramids."),
                    ("g_Ca (CACNA1A)", "Entrada de Ca2+ de alto umbral y post-hiperpolarización AHP." if is_es else "High-voltage Ca2+ influx coupled to Ca2+-dependent AHP."),
                    ("g_L & C_m", "Conductancia de fuga y capacitancia pasiva (fijan tau_m)." if is_es else "Passive leak conductance & capacitance (set tau_m)."),
                ],
                columns=["Parámetro" if is_es else "Parameter", "Descripción" if is_es else "Meaning"],
            )
            g_ip = pd.DataFrame(
                [
                    ("spike_width_ms", "Ancho del potencial de acción a mitad de amplitud." if is_es else "Action potential half-width (ms)."),
                    ("rheobase_pA", "Corriente mínima para el primer disparo (sube en hipo-excitación)." if is_es else "Minimum current to fire first spike (rises in hypo-excitability)."),
                    ("tau_m_ms", "Constante de tiempo pasiva de membrana." if is_es else "Passive membrane charging time constant."),
                    ("fi_slope_Hz_nA", "Ganancia de disparo (Hz por nA): mide excitabilidad intrínseca." if is_es else "Firing frequency-current gain slope (Hz/nA)."),
                    ("fast_ahp_mV", "Post-hiperpolarización rápida tras el potencial de acción." if is_es else "Fast afterhyperpolarization trough."),
                    ("adaptation_idx", "Adaptación/enlentecimiento del disparo durante el pulso." if is_es else "Spike-frequency slowing across the step pulse."),
                    ("Counter-Modulation", "Empuje compensatorio opuesto al EEG: inhibe si es Hiper, excita si es Hipo." if is_es else "Proportional opposing push toward equilibrium (inhibitory for Hyper, excitatory for Hypo)."),
                    ("Net Benefit %", "Reducción porcentual de desviación respecto al Basal frente al EEG (~65–92% recuperación; 0% en estado Balanceado)." if is_es else "Error reduction toward Basal relative to untreated EEG (~65–92% recovery; 0% if already Balanced)."),
                ],
                columns=["Rasgo / Métrica" if is_es else "Trait / Metric", "Descripción" if is_es else "Definition"],
            )
            gc1, gc2 = st.columns(2)
            gc1.dataframe(g_hh, width="stretch", hide_index=True)
            gc2.dataframe(g_ip, width="stretch", hide_index=True)

        if last_eeg_bridge is not None and isinstance(last_eeg_bridge.get("stim_guide"), dict):
            sg = last_eeg_bridge["stim_guide"]
            st.markdown("---")
            st.subheader(
                "🧭 Guía de Referencia Experimental en Estimulación Transcraneal (Solo Investigación)"
                if is_es
                else "🧭 Literature-Grounded Experimental Stimulation Reference (Research Only)"
            )
            st.warning(sg["validation_scope_es"] if is_es else sg["validation_scope_en"])
            hs_reg = sg["hotspot_region_es"] if is_es else sg["hotspot_region_en"]
            st.markdown(
                f"**{sg['direction_es'] if is_es else sg['direction_en']}** · "
                f"{sg['severity_es'] if is_es else sg['severity_en']} · "
                f"{'Foco #1' if is_es else 'Hotspot #1'}: `{sg['hotspot_electrode']}` ({hs_reg})"
            )
            sg_df = pd.DataFrame([
                {
                    ("Modalidad" if is_es else "Modality"): p["modality_es" if is_es else "modality_en"],
                    ("Parámetros de Literatura" if is_es else "Canonical Literature Parameters"): p["params_es" if is_es else "params_en"],
                    ("Analogía Paso 3" if is_es else "Step 3 Biophysical Analogy"): p["analogy_es" if is_es else "analogy_en"],
                    ("Referencia (DOI)" if is_es else "Peer-Reviewed Reference (DOI)"): p["reference"],
                }
                for p in sg["protocols"]
            ])
            st.dataframe(sg_df, width="stretch", hide_index=True)
            st.caption(sg["closed_loop_tip_es"] if is_es else sg["closed_loop_tip_en"])

    with tab3:
        st.subheader("Auditoría del Filtro de Seguridad Neuronal (google/cellgemma-e4b)" if is_es else "Live google/cellgemma-e4b Chemical-Proxy Safety Whitelist Audit")
        p_audit: pd.DataFrame = arts["proxy_audit"]
        st.dataframe(
            p_audit[["condition_key", "compound", "virtual_conc_uM", "n_raw_genes", "n_retained_neural", "n_generated_offtarget", "delta_NMDA", "delta_AMPA", "delta_GABA_A", "delta_GABA_B_K", "delta_Excitability_Plasticity"]].style.format(
                {"virtual_conc_uM": "{:.4f}", "delta_NMDA": "{:+.3f}", "delta_AMPA": "{:+.3f}", "delta_GABA_A": "{:+.3f}", "delta_GABA_B_K": "{:+.3f}", "delta_Excitability_Plasticity": "{:+.3f}"}
            ),
            width="stretch",
            hide_index=True,
        )
        fig_d, ax_d = plt.subplots(figsize=(7.2, 3.0))
        rmts_grid = np.linspace(75, 125, 60)
        for pid, p_obj in TMS_PROXY_LIBRARY.items():
            cs = [rmt_to_virtual_concentration(float(r), p_obj.base_conc_uM_at_100rmt, 600) for r in rmts_grid]
            ax_d.plot(rmts_grid, cs, lw=1.8, label=f"{p_obj.compound_name} ({pid})")
        ax_d.set_xlabel("Intensidad rTMS (% RMT, 600 pulsos)" if is_es else "rTMS Intensity (% RMT, 600 pulses)")
        ax_d.set_ylabel("Concentración Virtual (uM)" if is_es else "CellGemma Virtual Concentration (uM)")
        ax_d.set_title("Calibración Dosis-Respuesta rTMS -> SMILES" if is_es else "Log-Linear rTMS Intensity -> SMILES Concentration Calibration")
        ax_d.spines["top"].set_visible(False)
        ax_d.spines["right"].set_visible(False)
        ax_d.legend(fontsize=8)
        st.pyplot(fig_d, clear_figure=True)
        plt.close(fig_d)

    with tab4:
        st.subheader("Resultados Empíricos Fase 2 (Patch-seq y EEG Humano)" if is_es else "Empirical Phase 2 Patch-seq & Human EEG Benchmark Results")
        tbl_map = (
            {
                "Auditoría Fase 1 vs. Fase 2 (audit_phase1_vs_phase2.csv)": arts["audit_p12"],
                "Ablación M0-M4 Patch-seq (ablation_summary.csv)": arts["ablation"],
                "Wilcoxon Pareado + BH-FDR vs M4 (ablation_wilcoxon_fdr.csv)": arts["wilcoxon"],
                "EEG OpenNeuro: NeuronAI vs. NCG-Net (eeg_head_to_head_neuronai_vs_ncgnet.csv)": arts["eeg_bench"],
                "Benchmark de 12 Perturbaciones (perturbation_benchmark.csv)": arts["pert"],
                "Circuito NeuronAI 17 Columnas (neuronai_circuit_perturbations.csv)": arts["circuit"],
            }
            if is_es
            else {
                "Phase 1 vs. Phase 2 Audit (audit_phase1_vs_phase2.csv)": arts["audit_p12"],
                "Patch-seq M0-M4 Ablation Summary (ablation_summary.csv)": arts["ablation"],
                "Paired Wilcoxon + BH-FDR vs M4 (ablation_wilcoxon_fdr.csv)": arts["wilcoxon"],
                "OpenNeuro EEG Head-to-Head vs. NeuronAI Only (eeg_head_to_head_neuronai_vs_ncgnet.csv)": arts["eeg_bench"],
                "12-Perturbation Benchmark (perturbation_benchmark.csv)": arts["pert"],
                "Local NeuronAI 17-Column Circuit Readouts (neuronai_circuit_perturbations.csv)": arts["circuit"],
            }
        )
        t_sel = st.selectbox("Seleccionar Tabla Empírica" if is_es else "Select Empirical Table", list(tbl_map.keys()))
        st.dataframe(tbl_map[t_sel], width="stretch", hide_index=True)

        png_files = sorted([p for p in FIG_P2.glob("*.png") if p.name != "contact_sheet.png"])
        if png_files:
            fig_pick = st.selectbox("Inspeccionar Figura de Publicación (300 DPI)" if is_es else "Inspect 300-DPI Publication Figure", [p.name for p in png_files])
            st.image(str(FIG_P2 / fig_pick), caption=fig_pick, width="stretch")


if __name__ == "__main__":
    main()
