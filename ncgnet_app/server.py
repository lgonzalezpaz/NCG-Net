#!/usr/bin/env python3
"""
Local zero-dependency HTTP server backend for the NeuronAI-style
NCG-Net v1.1.0 Guided Desktop & Offline Web Application.

Uses Python's built-in `http.server.ThreadingHTTPServer` alongside the
GUI-decoupled scientific modules in `src/`.

Research-Only Hypothesis Generator — not clinical diagnostic or therapeutic guidance.
"""

from __future__ import annotations

import base64
from datetime import datetime
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import mimetypes
import os
from pathlib import Path
import re
import sys
import threading
from typing import Any, Dict, List, Optional
import urllib.parse

import matplotlib

matplotlib.use("Agg", force=True)
from matplotlib.backends.backend_agg import FigureCanvasAgg  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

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

STATIC_DIR = Path(__file__).resolve().parent / "static"
RES_P2 = ROOT / "results" / "phase2_empirical"
FIG_P2 = ROOT / "figures" / "phase2_empirical"
SAMPLES_DIR = ROOT / "examples" / "real_eeg_samples"
DEFAULT_EXPORTS_DIR = ROOT / "NCG_Net_Reports"

_PLOT_LOCK = threading.Lock()
_STATE_LOCK = threading.Lock()

PROTOCOL_CATALOG: List[Dict[str, Any]] = [
    {
        "key": "iTBS_BayK8644",
        "label_es": "rTMS Excitatoria (10–20 Hz / iTBS) · Proxy Bay K 8644",
        "label_en": "Excitatory rTMS (10–20 Hz / iTBS) · Bay K 8644 Proxy",
        "default_rmt": 110,
        "adjustable_rmt": True,
    },
    {
        "key": "iTBS_Forskolin",
        "label_es": "rTMS Excitatoria (iTBS cAMP/CREB) · Proxy Forskolin",
        "label_en": "Excitatory rTMS (iTBS cAMP/CREB) · Forskolin Proxy",
        "default_rmt": 110,
        "adjustable_rmt": True,
    },
    {
        "key": "cTBS_Nifedipine",
        "label_es": "rTMS Inhibitoria (1 Hz / cTBS) · Proxy Nifedipine",
        "label_en": "Inhibitory rTMS (1 Hz / cTBS) · Nifedipine Proxy",
        "default_rmt": 100,
        "adjustable_rmt": True,
    },
    {
        "key": "cTBS_Mibefradil",
        "label_es": "rTMS Inhibitoria (cTBS T/L-Ca2+) · Proxy Mibefradil",
        "label_en": "Inhibitory rTMS (cTBS T/L-Ca2+) · Mibefradil Proxy",
        "default_rmt": 100,
        "adjustable_rmt": True,
    },
    {
        "key": "Propofol_5uM_plus_TMS_100RMT",
        "label_es": "Propofol (5 uM GABA_A/B) + TMS (100% RMT)",
        "label_en": "Propofol (5 uM GABA_A/B) + TMS (100% RMT)",
        "default_rmt": 100,
        "adjustable_rmt": False,
    },
    {
        "key": "Propofol_5uM",
        "label_es": "Propofol Solo (5 uM Agonista GABA)",
        "label_en": "Propofol Alone (5 uM GABA Agonist)",
        "default_rmt": 0,
        "adjustable_rmt": False,
    },
    {
        "key": "Sertraline_plus_iTBS_120RMT",
        "label_es": "Sertralina + iTBS (120% RMT)",
        "label_en": "Sertraline + iTBS (120% RMT)",
        "default_rmt": 120,
        "adjustable_rmt": False,
    },
]

ARCHETYPE_CATALOG: List[Dict[str, Any]] = [
    {
        "key": "baseline",
        "label_es": "Arquetipo Cortical Basal (Neurona de Referencia)",
        "label_en": "Cortical Baseline Archetype",
        "mul": [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
    },
    {
        "key": "pvalb",
        "label_es": "Interneurona Rápida Pvalb (Fast-Spiking GABAérgica)",
        "label_en": "Fast-Spiking Pvalb Interneuron",
        "mul": [1.25, 1.85, 0.25, 0.85, 0.90, 1.35, 0.85],
    },
    {
        "key": "sst",
        "label_es": "Interneurona Adaptativa Sst (Somatostatina)",
        "label_en": "Adapting Sst Interneuron",
        "mul": [0.95, 0.95, 1.90, 1.15, 1.10, 0.85, 0.95],
    },
    {
        "key": "human_l23",
        "label_es": "Neurona Piramidal Humana L2/3 (Corriente HCN elevada)",
        "label_en": "Human L2/3 Pyramidal Neuron",
        "mul": [1.05, 0.80, 1.35, 1.95, 1.20, 0.70, 1.45],
    },
]

AUDIT_TABLES: Dict[str, str] = {
    "audit_phase1_vs_phase2": "audit_phase1_vs_phase2.csv",
    "ablation_summary": "ablation_summary.csv",
    "ablation_wilcoxon_fdr": "ablation_wilcoxon_fdr.csv",
    "eeg_head_to_head_neuronai_vs_ncgnet": "eeg_head_to_head_neuronai_vs_ncgnet.csv",
    "perturbation_benchmark": "perturbation_benchmark.csv",
    "neuronai_circuit_perturbations": "neuronai_circuit_perturbations.csv",
    "proxy_safety_filter_audit": "proxy_safety_filter_audit.csv",
}


class NCGNetEngineState:
    """Thread-safe container caching priors and latest interactive analysis."""

    def __init__(self, exports_dir: Path = DEFAULT_EXPORTS_DIR) -> None:
        self.exports_dir = Path(exports_dir)
        self.exports_dir.mkdir(parents=True, exist_ok=True)
        self.priors: Dict[str, Any] = json.loads(
            (RES_P2 / "cellgemma_tms_proxy_priors.json").read_text(encoding="utf-8")
        )
        manifest_p = SAMPLES_DIR / "MANIFEST_SAMPLES.csv"
        self.manifest_df = pd.read_csv(manifest_p) if manifest_p.exists() else pd.DataFrame()
        self.last_analysis: Optional[Dict[str, Any]] = None

    def check_neuronai_detected(self) -> bool:
        try:
            resolve_neuronai_root()
            return True
        except FileNotFoundError:
            return False


def _df_to_json_records(df: pd.DataFrame, max_rows: int = 200) -> Dict[str, Any]:
    sub = df.head(max_rows).copy()
    cols = [str(c) for c in sub.columns]
    rows: List[List[Any]] = []
    for _, r in sub.iterrows():
        row_out = []
        for val in r.values:
            if isinstance(val, (float, np.floating)):
                fval = float(val)
                row_out.append(round(fval, 5) if np.isfinite(fval) else None)
            elif isinstance(val, (int, np.integer)):
                row_out.append(int(val))
            elif pd.isna(val):
                row_out.append(None)
            else:
                row_out.append(str(val))
        rows.append(row_out)
    return {"columns": cols, "rows": rows, "total_rows": int(len(df))}


def _render_eeg_figure_png(
    target_name: str,
    loaded_t: Dict[str, Any],
    spec_t: Dict[str, Any],
    inv: Dict[str, Any],
    lang: str = "en",
) -> bytes:
    with _PLOT_LOCK:
        fig = Figure(figsize=(10.2, 6.0), dpi=300)
        canvas = FigureCanvasAgg(fig)
        ax_ts = fig.add_subplot(2, 2, 1)
        ax_psd = fig.add_subplot(2, 2, 2)
        ax_gain = fig.add_subplot(2, 2, 3)
        ax_band = fig.add_subplot(2, 2, 4)

        is_es = str(lang).lower().startswith("es")
        eeg_p = spec_t["eeg_proc"]
        n_ch = min(4, eeg_p.shape[0])
        n_s = min(eeg_p.shape[1], int(5.0 * spec_t["fs_out"]))
        t_ax = np.arange(n_s) / spec_t["fs_out"]
        sep = max(25.0, float(np.percentile(np.abs(eeg_p[:n_ch, :n_s]), 98)) * 2.1)
        for ci in range(n_ch):
            ax_ts.plot(t_ax, eeg_p[ci, :n_s] + (n_ch - 1 - ci) * sep, lw=0.75, color="#1d4e89")
            ax_ts.text(-0.1, (n_ch - 1 - ci) * sep, str(loaded_t["ch_names"][ci])[:8], ha="right", va="center", fontsize=8)
        ax_ts.set_yticks([])
        ax_ts.set_xlim(-0.6, 5.05)
        ax_ts.set_xlabel("Tiempo (s)" if is_es else "Time (s)", fontsize=8.5)
        ax_ts.set_title(
            (f"Señal EEG: {target_name[:28]} (5 s, 1–45 Hz)" if is_es else f"EEG Trace: {target_name[:28]} (5 s, 1–45 Hz)"),
            fontsize=9.5,
            fontweight="bold",
        )

        ax_psd.semilogy(spec_t["freqs"], spec_t["psd_norm"], color="#111827", lw=1.8, label="EEG Observado" if is_es else "Observed EEG")
        ax_psd.semilogy(inv["freqs"], inv["psd_basal_norm"], color="#94a3b8", ls=":", lw=1.2, label="NeuronAI Basal" if is_es else "Basal NeuronAI")
        ax_psd.semilogy(inv["freqs"], inv["psd_neuronai_norm"], color="#eb6834", ls="--", lw=1.5, label="NeuronAI Solo" if is_es else "NeuronAI Only")
        ax_psd.semilogy(inv["freqs"], inv["psd_ncgnet_norm"], color="#1d4e89", lw=1.9, label="NCG-Net (MAP)")
        ax_psd.set_xlabel("Frecuencia (Hz)" if is_es else "Frequency (Hz)", fontsize=8.5)
        ax_psd.set_ylabel("PSD Normalizada (1/Hz)" if is_es else "Normalized PSD (1/Hz)", fontsize=8.5)
        ax_psd.set_title("Ajuste Espectral Welch vs. Modelo" if is_es else "Welch PSD vs. Model Predictions", fontsize=9.5, fontweight="bold")
        ax_psd.legend(fontsize=7.2, frameon=True)

        xf = np.arange(len(FAMILIES))
        ax_gain.bar(xf - 0.18, [inv["g_neuronai"][f] for f in FAMILIES], width=0.35, color="#eb6834", label="NeuronAI Solo" if is_es else "NeuronAI Only")
        ax_gain.bar(xf + 0.18, [inv["g_ncgnet"][f] for f in FAMILIES], width=0.35, color="#1d4e89", label="NCG-Net (g_post)")
        ax_gain.axhline(1.0, color="#334155", ls=":", lw=0.9)
        ax_gain.set_xticks(xf)
        ax_gain.set_xticklabels(["NMDA", "AMPA", "GABA_A", "GABA_B/K"], fontsize=8)
        ax_gain.set_ylabel("Ganancia Relativa" if is_es else "Relative Gain", fontsize=8.5)
        ax_gain.set_title("Ganancias Sinápticas Inferidas" if is_es else "Inferred Synaptic Receptor Gains", fontsize=9.5, fontweight="bold")
        ax_gain.legend(fontsize=7.2, frameon=True)

        rb_keys = list(spec_t["rel_bands"].keys())
        rb_vals = [spec_t["rel_bands"][k] for k in rb_keys]
        ax_band.barh([k.split(" ")[0].capitalize() for k in rb_keys], rb_vals, color="#1baf7a", alpha=0.9)
        ax_band.set_xlabel("Fracción Espectral (1–45 Hz)" if is_es else "Relative Spectral Power (1–45 Hz)", fontsize=8.5)
        ax_band.set_title(
            (f"Bandas Relativas (chi = {spec_t['features']['aperiodic_1f_exp']:.2f})" if is_es else f"Band Power Distribution (chi = {spec_t['features']['aperiodic_1f_exp']:.2f})"),
            fontsize=9.5,
            fontweight="bold",
        )

        for ax in (ax_ts, ax_psd, ax_gain, ax_band):
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
        ax_ts.spines["left"].set_visible(False)

        fig.tight_layout(pad=1.4)
        buf = io.BytesIO()
        canvas.print_png(buf)
        return buf.getvalue()


def _count_spikes(v_trace: np.ndarray) -> int:
    return int(np.sum((v_trace[:-1] < 0.0) & (v_trace[1:] >= 0.0)))


def _render_hh_figure_png(
    sub_label: str,
    i_inj_pa: float,
    v_trace: np.ndarray,
    lang: str = "en",
    v_basal: Optional[np.ndarray] = None,
) -> bytes:
    with _PLOT_LOCK:
        fig = Figure(figsize=(8.6, 3.3), dpi=220)
        canvas = FigureCanvasAgg(fig)
        ax = fig.add_subplot(1, 1, 1)
        t_ms = np.arange(len(v_trace)) * 0.05
        is_es = str(lang).lower().startswith("es")
        sp_mod = _count_spikes(v_trace)
        if v_basal is not None:
            sp_base = _count_spikes(v_basal)
            ax.plot(
                t_ms,
                v_basal,
                color="#94a3b8",
                ls="--",
                lw=1.1,
                label=f"Referencia Basal (+120 pA · {sp_base} espigas)" if is_es else f"Basal Reference (+120 pA · {sp_base} spikes)",
            )
            title_suffix = f" · {'Espigas' if is_es else 'Spikes'}: {sp_mod} vs. Basal {sp_base}"
        else:
            title_suffix = f" · {'Espigas' if is_es else 'Spikes'}: {sp_mod}"
        ax.plot(
            t_ms,
            v_trace,
            color="#1d4e89",
            lw=1.35,
            label=f"Neurona Actual (+{i_inj_pa:.0f} pA · {sp_mod} espigas)" if is_es else f"Current Neuron (+{i_inj_pa:.0f} pA · {sp_mod} spikes)",
        )
        ax.set_xlabel("Tiempo (ms)" if is_es else "Time (ms)", fontsize=9)
        ax.set_ylabel("Potencial V (mV)" if is_es else "Membrane Potential V (mV)", fontsize=9)
        ax.set_title(f"{sub_label} (+{i_inj_pa:.0f} pA){title_suffix}", fontsize=9.6, fontweight="bold")
        ax.legend(fontsize=7.8, frameon=True, loc="upper right")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        fig.tight_layout(pad=1.1)
        buf = io.BytesIO()
        canvas.print_png(buf)
        return buf.getvalue()


def run_eeg_request(state: NCGNetEngineState, payload: Dict[str, Any]) -> Dict[str, Any]:
    mode = str(payload.get("mode", "bundled"))
    line_hz = float(payload.get("line_freq_hz", 50.0))
    fs_fb = float(payload.get("fs_fallback_hz", 250.0))
    proto_key = str(payload.get("protocol_key", "Propofol_5uM_plus_TMS_100RMT"))
    rmt_pct = float(payload.get("rmt_pct", 100.0))
    run_mcmc = bool(payload.get("run_mcmc", False))
    lang = str(payload.get("lang", "en"))

    base_spec = None
    base_name: Optional[str] = None

    if mode == "bundled":
        sample_fn = Path(str(payload.get("sample_filename", "ds005620_sub-1016_propofol_tms.edf"))).name
        target_p = SAMPLES_DIR / sample_fn
        if not target_p.exists():
            raise FileNotFoundError(f"Bundled EEG sample not found: {sample_fn}")
        loaded_t = load_eeg_any(target_p)
        target_name = sample_fn
        if payload.get("use_paired_base", True):
            b_cand = "ds005779_sub-01_resting.edf" if "ds005779" in sample_fn else "ds005620_sub-1016_awake_rest.edf"
            if b_cand != sample_fn and (SAMPLES_DIR / b_cand).exists():
                loaded_b = load_eeg_any(SAMPLES_DIR / b_cand)
                base_spec = extract_uploaded_eeg_spectrum(loaded_b["data_uv"], loaded_b["fs_hz"], line_freq_hz=line_hz, ch_names=loaded_b["ch_names"])
                base_name = b_cand
    elif mode == "path":
        fp = Path(str(payload.get("file_path", "")))
        if not fp.exists() or not fp.is_file():
            raise FileNotFoundError(f"EEG file does not exist: {fp}")
        loaded_t = load_eeg_any(fp, fs_override_hz=fs_fb)
        target_name = fp.name
        bp_raw = str(payload.get("base_path") or "").strip()
        if bp_raw:
            bp = Path(bp_raw)
            if not bp.exists():
                raise FileNotFoundError(f"Baseline EEG file does not exist: {bp}")
            loaded_b = load_eeg_any(bp, fs_override_hz=fs_fb)
            base_spec = extract_uploaded_eeg_spectrum(loaded_b["data_uv"], loaded_b["fs_hz"], line_freq_hz=line_hz, ch_names=loaded_b["ch_names"])
            base_name = bp.name
    elif mode == "upload":
        raw_b64 = str(payload.get("file_b64", ""))
        if not raw_b64:
            raise ValueError("Missing uploaded EEG file bytes (file_b64).")
        raw_bytes = base64.b64decode(raw_b64)
        target_name = Path(str(payload.get("filename", "uploaded_eeg.edf"))).name
        loaded_t = load_eeg_any(raw_bytes, filename=target_name, fs_override_hz=fs_fb)
        base_b64 = str(payload.get("base_b64") or "")
        if base_b64:
            base_bytes = base64.b64decode(base_b64)
            base_name = Path(str(payload.get("base_name", "baseline_eeg.edf"))).name
            loaded_b = load_eeg_any(base_bytes, filename=base_name, fs_override_hz=fs_fb)
            base_spec = extract_uploaded_eeg_spectrum(loaded_b["data_uv"], loaded_b["fs_hz"], line_freq_hz=line_hz, ch_names=loaded_b["ch_names"])
    else:
        raise ValueError(f"Unsupported mode: {mode}")

    spec_t = extract_uploaded_eeg_spectrum(loaded_t["data_uv"], loaded_t["fs_hz"], line_freq_hz=line_hz, ch_names=loaded_t["ch_names"])
    inv = analyze_eeg_neuronai_vs_ncgnet(
        target_feats=spec_t["features"],
        priors_dict=state.priors,
        protocol_base=proto_key,
        rmt_pct=rmt_pct,
        baseline_feats=base_spec["features"] if base_spec is not None else None,
        run_mcmc_flag=run_mcmc,
        n_mcmc=700,
    )

    png_bytes = _render_eeg_figure_png(target_name, loaded_t, spec_t, inv, lang=lang)
    receptor_rows = []
    for fam in FAMILIES:
        cri_lo = inv["mcmc_summary"][fam]["cri95_lo"] if inv["mcmc_summary"] and fam in inv["mcmc_summary"] else None
        cri_hi = inv["mcmc_summary"][fam]["cri95_hi"] if inv["mcmc_summary"] and fam in inv["mcmc_summary"] else None
        receptor_rows.append(
            {
                "family": fam,
                "delta_theta": round(float(inv["delta_theta"][fam]), 5),
                "alpha_map": round(float(inv["alpha_map"][fam]), 5),
                "g_ncgnet": round(float(inv["g_ncgnet"][fam]), 5),
                "g_neuronai": round(float(inv["g_neuronai"][fam]), 5),
                "mcmc_cri95_lo": round(float(cri_lo), 5) if cri_lo is not None else None,
                "mcmc_cri95_hi": round(float(cri_hi), 5) if cri_hi is not None else None,
            }
        )

    cand_elec = rank_candidate_electrodes(spec_t, inv["spectral_profile"], spec_baseline=base_spec, top_k=5)
    stim_guide = build_experimental_stimulation_guide(
        inv["hh_bridge_preset"],
        inv["spectral_profile"],
        candidate_electrodes=cand_elec,
    )
    pharm_profile = run_cellgemma_pharmacological_search(
        inv,
        inv["spectral_profile"],
        res_dir=RES_P2,
    )
    with _PLOT_LOCK:
        pharma_png_bytes = render_pharmacology_figure_png(pharm_profile, lang=lang)

    out = {
        "target_file": target_name,
        "baseline_file": base_name,
        "protocol_key": proto_key,
        "rmt_pct": float(rmt_pct),
        "line_freq_hz": float(line_hz),
        "source_format": str(loaded_t["source_format"]),
        "n_channels": int(spec_t["n_channels"]),
        "fs_out": float(spec_t["fs_out"]),
        "duration_sec": round(float(spec_t["duration_sec"]), 2),
        "aperiodic_1f_exp": round(float(spec_t["features"]["aperiodic_1f_exp"]), 4),
        "rmse_ncgnet": round(float(inv["rmse_ncgnet"]), 4),
        "r2_ncgnet": round(float(inv["r2_ncgnet"]), 4),
        "rmse_neuronai": round(float(inv["rmse_neuronai"]), 4),
        "r2_neuronai": round(float(inv["r2_neuronai"]), 4),
        "valid_ncgnet": bool(inv["valid_ncgnet"]),
        "valid_neuronai": bool(inv["valid_neuronai"]),
        "ei_ratio_ncgnet": round(float(inv["ei_ratio_ncgnet"]), 4),
        "ei_ratio_neuronai": round(float(inv["ei_ratio_neuronai"]), 4),
        "spectral_profile": inv["spectral_profile"],
        "hh_bridge_preset": inv["hh_bridge_preset"],
        "candidate_electrodes": cand_elec,
        "experimental_stimulation_guide": stim_guide,
        "pharmacological_profile": pharm_profile,
        "virtual_conc_uM": round(float(inv["virtual_conc_uM"]), 4),
        "mcmc_acceptance": round(float(inv["mcmc_acceptance"]), 4) if inv["mcmc_acceptance"] is not None else None,
        "rel_bands": {k: round(float(v), 5) for k, v in spec_t["rel_bands"].items()},
        "receptor_rows": receptor_rows,
        "figure_png_b64": base64.b64encode(png_bytes).decode("ascii"),
        "pharma_figure_png_b64": base64.b64encode(pharma_png_bytes).decode("ascii"),
    }

    with _STATE_LOCK:
        state.last_analysis = {**out, "_png_bytes": png_bytes, "_pharma_png_bytes": pharma_png_bytes}
    return out


def run_hh_request(payload: Dict[str, Any], state: Optional[NCGNetEngineState] = None) -> Dict[str, Any]:
    arch_key = str(payload.get("archetype_key", "pvalb"))
    arch = next((a for a in ARCHETYPE_CATALOG if a["key"] == arch_key), ARCHETYPE_CATALOG[1])
    i_inj = float(payload.get("i_inj_pa", 120.0))
    mul = np.array(arch["mul"], dtype=float)
    mul[0] *= float(payload.get("g_na_fold", 1.0))
    mul[1] *= float(payload.get("g_kd_fold", 1.0))
    mul[2] *= float(payload.get("g_m_fold", 1.0))
    mul[3] *= float(payload.get("g_h_fold", 1.0))
    mul[4] *= float(payload.get("g_ca_fold", 1.0))

    theta = BASELINE_THETA * mul
    v_trace = simulate_hh_ca_batch(theta[None, :], i_inj_pa=i_inj, dt=0.05, t_total=320.0)[0]
    traits = biophysical_forward_numpy(theta[None, :])[0]

    theta_basal = BASELINE_THETA * np.array(arch["mul"], dtype=float)
    v_basal = simulate_hh_ca_batch(theta_basal[None, :], i_inj_pa=120.0, dt=0.05, t_total=320.0)[0]
    traits_basal = biophysical_forward_numpy(theta_basal[None, :])[0]
    sp_mod = _count_spikes(v_trace)
    sp_base = _count_spikes(v_basal)

    ref_preset = payload.get("eeg_ref_preset")
    if ref_preset is None and state is not None:
        with _STATE_LOCK:
            last = state.last_analysis
        if last and last.get("hh_bridge_preset") and arch["key"] == "human_l23":
            ref_preset = last["hh_bridge_preset"]

    traits_eeg = None
    sp_eeg = None
    if isinstance(ref_preset, dict) and arch["key"] == "human_l23":
        mul_e = np.array(arch["mul"], dtype=float)
        mul_e[0] *= float(ref_preset.get("g_na_fold", 1.0))
        mul_e[1] *= float(ref_preset.get("g_kd_fold", 1.0))
        mul_e[2] *= float(ref_preset.get("g_m_fold", 1.0))
        mul_e[3] *= float(ref_preset.get("g_h_fold", 1.0))
        mul_e[4] *= float(ref_preset.get("g_ca_fold", 1.0))
        theta_e = BASELINE_THETA * mul_e
        v_eeg = simulate_hh_ca_batch(theta_e[None, :], i_inj_pa=float(ref_preset.get("i_inj_pa", 120.0)), dt=0.05, t_total=320.0)[0]
        traits_eeg = biophysical_forward_numpy(theta_e[None, :])[0]
        sp_eeg = _count_spikes(v_eeg)

    hm = compute_hh_homeostatic_metrics(traits, sp_mod, traits_basal, sp_base, traits_eeg=traits_eeg, spikes_eeg=sp_eeg)

    lang = str(payload.get("lang", "en"))
    lbl = arch["label_es"] if lang.startswith("es") else arch["label_en"]
    png_bytes = _render_hh_figure_png(lbl, i_inj, v_trace, lang=lang, v_basal=v_basal)
    return {
        "archetype_key": arch["key"],
        "label": lbl,
        "i_inj_pa": i_inj,
        "spikes_mod": sp_mod,
        "spikes_basal": sp_base,
        "homeostatic_metrics": hm,
        "traits": [
            {
                "name": str(n),
                "basal": round(float(tb), 4),
                "value": round(float(val), 4),
                "delta": round(float(val - tb), 4),
            }
            for n, tb, val in zip(TRAIT_NAMES, traits_basal, traits)
        ],
        "conductances": [{"name": str(n), "value": round(float(val), 4)} for n, val in zip(THETA_NAMES, theta)],
        "figure_png_b64": base64.b64encode(png_bytes).decode("ascii"),
    }


def export_last_report(state: NCGNetEngineState, lang: str = "en") -> Dict[str, Any]:
    with _STATE_LOCK:
        last = dict(state.last_analysis) if state.last_analysis else None
    if not last:
        raise ValueError("No analysis has been executed yet.")

    state.exports_dir.mkdir(parents=True, exist_ok=True)
    stem = re.sub(r"[^A-Za-z0-9_.-]+", "_", Path(str(last["target_file"])).stem)[:40]
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    is_es = str(lang).lower().startswith("es")

    png_bytes: bytes = last["_png_bytes"]
    pharma_png_bytes: Optional[bytes] = last.get("_pharma_png_bytes")
    pharm = last.get("pharmacological_profile")
    if is_es:
        png_name = f"NCG_Net_Figura_{stem}_{stamp}.png"
        pharma_png_name = f"NCG_Net_FigFarmaco_{stem}_{stamp}.png"
        csv_name = f"NCG_Net_Tabla_{stem}_{stamp}.csv"
        top10_csv_name = f"NCG_Net_Top10_Farmaco_{stem}_{stamp}.csv"
        json_name = f"NCG_Net_Datos_{stem}_{stamp}.json"
        docx_name = f"NCG_Net_Informe_{stem}_{stamp}.docx"
    else:
        png_name = f"NCG_Net_Figure_{stem}_{stamp}.png"
        pharma_png_name = f"NCG_Net_PharmaFig_{stem}_{stamp}.png"
        csv_name = f"NCG_Net_Table_{stem}_{stamp}.csv"
        top10_csv_name = f"NCG_Net_Top10_Pharma_{stem}_{stamp}.csv"
        json_name = f"NCG_Net_Data_{stem}_{stamp}.json"
        docx_name = f"NCG_Net_Report_{stem}_{stamp}.docx"

    png_p = state.exports_dir / png_name
    pharma_png_p = state.exports_dir / pharma_png_name
    csv_p = state.exports_dir / csv_name
    top10_csv_p = state.exports_dir / top10_csv_name
    json_p = state.exports_dir / json_name
    docx_p = state.exports_dir / docx_name

    png_p.write_bytes(png_bytes)
    if pharma_png_bytes:
        pharma_png_p.write_bytes(pharma_png_bytes)

    df_rec = pd.DataFrame(last["receptor_rows"])
    df_rec.to_csv(csv_p, index=False)

    has_top10_csv = False
    if isinstance(pharm, dict) and pharm.get("top10"):
        top_df = pd.DataFrame([
            {
                "Rank": r["rank"],
                "Combination": r["combination"],
                "Model_Pct": r["improvement_model"],
                "Verified_CRN_Pct": r["improvement_verified"],
                "CI95_Lo": r["ci_lo"],
                "CI95_Hi": r["ci_hi"],
                "Streams_GT0_Pct": r["pct_streams_improved"],
                "CellGemma_Coherence_Pct": r["cellgemma_coherence_pct"],
                "Closest_CellGemma_Signature": r["closest_cellgemma_signature"],
                "Target_Genes": r["target_genes"],
                "Stability": r["stability_es" if is_es else "stability_en"],
                "Manual_Equivalent": r["manual_equivalent_es" if is_es else "manual_equivalent_en"],
                "Pharmacological_Hypothesis": r["hypothesis_es" if is_es else "hypothesis_en"],
            }
            for r in pharm["top10"]
        ])
        top_df.to_csv(top10_csv_p, index=False, encoding="utf-8-sig")
        has_top10_csv = True

    clean_json = {k: v for k, v in last.items() if not k.startswith("_") and k not in ("figure_png_b64", "pharma_figure_png_b64")}
    json_p.write_text(json.dumps(clean_json, indent=2, ensure_ascii=False), encoding="utf-8")

    saved_files = []
    try:
        from docx import Document
        from docx.shared import Inches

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
        meta_tbl.rows[0].cells[1].text = "Valor Registrado" if is_es else "Value"
        prof = last.get("spectral_profile", {})
        prof_lbl = str(prof.get("label_es" if is_es else "label_en", "--"))
        prof_hint = str(prof.get("hint_es" if is_es else "hint_en", ""))
        ei_ncg = float(last.get("ei_ratio_ncgnet", 1.0))
        ei_nai = float(last.get("ei_ratio_neuronai", 1.0))
        ce = last.get("candidate_electrodes", {})
        hs = ce.get("primary_hotspot") if isinstance(ce, dict) else None
        hs_txt = (
            f"{hs['electrode']} ({hs['region_es' if is_es else 'region_en']}, chi={hs['chi']:.2f})"
            if hs
            else "--"
        )
        meta_items = [
            ("Archivo EEG Analizado" if is_es else "Target EEG File", str(last["target_file"])),
            ("Línea Base Pareada" if is_es else "Paired Baseline", str(last["baseline_file"] or ("Alineación basal 1/f" if is_es else "1/f level-aligned"))),
            ("Formato / Canales / Duración" if is_es else "Format / Channels / Duration", f"{last['source_format']} | {last['n_channels']} ch | {last['duration_sec']} s @ {last['fs_out']} Hz"),
            ("Protocolo / % RMT" if is_es else "Protocol / % RMT", f"{last['protocol_key']} ({last['rmt_pct']}% RMT, Notch {last['line_freq_hz']} Hz)"),
            ("RMSE NCG-Net vs. NeuronAI Solo" if is_es else "RMSE NCG-Net vs. NeuronAI Only", f"{last['rmse_ncgnet']:.4f} vs. {last['rmse_neuronai']:.4f}"),
            ("Validez Fisiológica NCG-Net" if is_es else "NCG-Net Physiological Validity", "100% Valid" if last["valid_ncgnet"] else "Clipped"),
            ("Exponente Aperiódico 1/f (chi)" if is_es else "1/f Aperiodic Exponent (chi)", f"{last['aperiodic_1f_exp']:.4f}"),
            ("Razón E/I Inferida (NCG-Net vs. NeuronAI)" if is_es else "Inferred E/I Ratio (NCG-Net vs. NeuronAI)", f"{ei_ncg:.4f} vs. {ei_nai:.4f}"),
            ("Perfil Espectral y Sugerencia de Investigación" if is_es else "Spectral Excitability Profile & Research Hint", f"{prof_lbl} — {prof_hint}".strip(" —")),
            ("Electrodo Candidato Principal (Exploratorio)" if is_es else "Top Exploratory Candidate Electrode", hs_txt),
        ]
        for k, v in meta_items:
            row = meta_tbl.add_row().cells
            row[0].text = k
            row[1].text = v

        doc.add_heading("Ganancias Sinápticas Inferidas por Familia de Receptor" if is_es else "Inferred Synaptic Receptor Gains", level=1)
        rec_tbl = doc.add_table(rows=1, cols=5)
        rec_tbl.style = "Table Grid"
        headers = ["Familia" if is_es else "Family", "Delta_theta (CellGemma)", "Alpha_MAP", "g_post (NCG-Net)", "g_free (NeuronAI)"]
        for idx, h in enumerate(headers):
            rec_tbl.rows[0].cells[idx].text = h
        for rr in last["receptor_rows"]:
            rc = rec_tbl.add_row().cells
            rc[0].text = str(rr["family"])
            rc[1].text = f"{rr['delta_theta']:+.4f}"
            rc[2].text = f"{rr['alpha_map']:.4f}"
            rc[3].text = f"{rr['g_ncgnet']:.4f}"
            rc[4].text = f"{rr['g_neuronai']:.4f}"

        top_cands = ce.get("top_candidates", []) if isinstance(ce, dict) else []
        if top_cands:
            doc.add_heading(
                "Electrodos Candidatos de Modulación (Clasificación Espectral Exploratoria)"
                if is_es
                else "Exploratory Candidate Target Electrodes (Scalp Hotspot Ranking)",
                level=1,
            )
            doc.add_paragraph(str(ce.get("note_es" if is_es else "note_en", "")))
            el_tbl = doc.add_table(rows=1, cols=6)
            el_tbl.style = "Table Grid"
            el_hdr = (
                ["#", "Electrodo", "Región Cortical", "1/f chi", "Delta chi", "Dirección Exploratoria"]
                if is_es
                else ["Rank", "Electrode", "Cortical Region", "1/f chi", "Delta chi", "Exploratory Direction"]
            )
            for idx, h in enumerate(el_hdr):
                el_tbl.rows[0].cells[idx].text = h
            for row_e in top_cands:
                rc = el_tbl.add_row().cells
                rc[0].text = str(row_e["rank"])
                rc[1].text = str(row_e["electrode"])
                rc[2].text = str(row_e["region_es" if is_es else "region_en"])
                rc[3].text = f"{row_e['chi']:.2f}"
                rc[4].text = f"{row_e['delta_chi']:+.2f}"
                rc[5].text = str(row_e["direction_es" if is_es else "direction_en"])

        sg = last.get("experimental_stimulation_guide", {})
        if isinstance(sg, dict) and sg.get("protocols"):
            doc.add_heading(
                "Guía de Referencia Experimental en Estimulación Transcraneal (Solo Investigación)"
                if is_es
                else "Literature-Grounded Experimental Stimulation Reference (Research Only)",
                level=1,
            )
            doc.add_paragraph(str(sg.get("validation_scope_es" if is_es else "validation_scope_en", "")))
            doc.add_paragraph(
                f"{sg.get('direction_es' if is_es else 'direction_en', '')} · "
                f"{sg.get('severity_es' if is_es else 'severity_en', '')} · "
                f"{'Foco #1' if is_es else 'Hotspot #1'}: {sg.get('hotspot_electrode', 'Cz')} "
                f"({sg.get('hotspot_region_es' if is_es else 'hotspot_region_en', '')})"
            )
            sg_tbl = doc.add_table(rows=1, cols=4)
            sg_tbl.style = "Table Grid"
            sg_hdr = (
                ["Modalidad", "Parámetros Canónicos de Literatura", "Analogía Biofísica (Paso 3)", "Referencia Revisada por Pares (DOI)"]
                if is_es
                else ["Modality", "Canonical Literature Parameters", "Step 3 Biophysical Analogy", "Peer-Reviewed Reference (DOI)"]
            )
            for idx, h in enumerate(sg_hdr):
                sg_tbl.rows[0].cells[idx].text = h
            for pr in sg["protocols"]:
                rc = sg_tbl.add_row().cells
                rc[0].text = str(pr["modality_es" if is_es else "modality_en"])
                rc[1].text = str(pr["params_es" if is_es else "params_en"])
                rc[2].text = str(pr["analogy_es" if is_es else "analogy_en"])
                rc[3].text = str(pr["reference"])
            doc.add_paragraph(str(sg.get("closed_loop_tip_es" if is_es else "closed_loop_tip_en", "")))

        doc.add_heading("Diagnóstico Espectral y Comparación Gráfica (300 DPI)" if is_es else "Spectral & Synaptic Diagnostic Figure (300 DPI)", level=1)
        doc.add_picture(str(png_p), width=Inches(6.4))

        if isinstance(pharm, dict) and pharm.get("top10"):
            doc.add_heading(
                "Perfil de Neuromodulación Farmacológica Sugerido por CellGemma (Top 10 — Solo Investigación)"
                if is_es
                else "CellGemma-Guided Neuromodulation & Top-10 Pharmacological Hypotheses (Research Only)",
                level=1,
            )
            doc.add_paragraph(str(pharm.get("disclaimer_es" if is_es else "disclaimer_en", "")))
            sum_tbl = doc.add_table(rows=1, cols=5)
            sum_tbl.style = "Table Grid"
            sum_hdr = (
                ["Categoría", "Combinación / Referencia", "Verificada CRN %", "IC 95%", "Estabilidad / p vs Azar"]
                if is_es
                else ["Summary Tier", "Candidate / Reference", "Verified CRN %", "95% CI", "Stability / p vs Random"]
            )
            for idx, h in enumerate(sum_hdr):
                sum_tbl.rows[0].cells[idx].text = h
            bs = pharm["best_single"]
            bc = pharm["best_combo"]
            rc_m = pharm["random_control"]
            sum_rows = [
                (
                    "Mejor Diana Individual (k=1)" if is_es else "Best Single-Target (k=1)",
                    bs["combination"],
                    f"{bs['improvement_verified']:.2f}%",
                    f"[{bs['ci_lo']:.1f}%, {bs['ci_hi']:.1f}%]",
                    f"{bs['stability_es' if is_es else 'stability_en']} · CG {bs['cellgemma_coherence_pct']:.0f}%",
                ),
                (
                    "Mejor Combinación Multi-Diana (k<=3)" if is_es else "Best Multi-Target Combo (k<=3)",
                    bc["combination"],
                    f"{bc['improvement_verified']:.2f}%",
                    f"[{bc['ci_lo']:.1f}%, {bc['ci_hi']:.1f}%]",
                    f"{bc['stability_es' if is_es else 'stability_en']} · CG {bc['cellgemma_coherence_pct']:.0f}%",
                ),
                (
                    "Control Aleatorio Emparejado" if is_es else "Matched Random Control",
                    rc_m["name_es" if is_es else "name_en"],
                    f"{rc_m['improvement_verified']:.2f}%",
                    f"[{rc_m['ci_lo']:.1f}%, {rc_m['ci_hi']:.1f}%]",
                    f"p = {pharm['p_vs_random']:.4f}",
                ),
            ]
            for tup in sum_rows:
                row_c = sum_tbl.add_row().cells
                for idx, val in enumerate(tup):
                    row_c[idx].text = str(val)

            t10_tbl = doc.add_table(rows=1, cols=7)
            t10_tbl.style = "Table Grid"
            t10_hdr = (
                ["#", "Combinación", "CRN % [IC 95%]", "Coherencia CellGemma", "Firma Cercana", "Equivalente Manual", "Hipótesis Farmacológica"]
                if is_es
                else ["#", "Combination", "CRN % [95% CI]", "CellGemma Coherence", "Closest Signature", "Manual Equivalent", "Pharmacological Hypothesis"]
            )
            for idx, h in enumerate(t10_hdr):
                t10_tbl.rows[0].cells[idx].text = h
            for r in pharm["top10"]:
                rc_row = t10_tbl.add_row().cells
                rc_row[0].text = f"#{r['rank']}"
                rc_row[1].text = str(r["combination"])
                rc_row[2].text = f"{r['improvement_verified']:.1f}% [{r['ci_lo']:.1f}, {r['ci_hi']:.1f}]"
                rc_row[3].text = f"{r['cellgemma_coherence_pct']:.1f}% ({r['target_genes']})"
                rc_row[4].text = str(r["closest_cellgemma_signature"])
                rc_row[5].text = str(r["manual_equivalent_es" if is_es else "manual_equivalent_en"])
                rc_row[6].text = str(r["hypothesis_es" if is_es else "hypothesis_en"])

            if pharma_png_bytes and pharma_png_p.exists():
                doc.add_picture(str(pharma_png_p), width=Inches(6.4))

        doc.save(str(docx_p))
        saved_files.append({"kind": "DOCX", "filename": docx_name, "path": str(docx_p), "url": f"/api/download_export/{urllib.parse.quote(docx_name)}"})
    except Exception:
        # Fallback HTML report if python-docx is unavailable in an external slim environment
        html_name = f"NCG_Net_Informe_{stem}_{stamp}.html" if is_es else f"NCG_Net_Report_{stem}_{stamp}.html"
        html_p = state.exports_dir / html_name
        html_p.write_text(
            f"<html><body><h1>NCG-Net v1.1.0 Report: {last['target_file']}</h1>"
            f"<pre>{json.dumps(clean_json, indent=2)}</pre>"
            f"<img src='{png_name}' style='max-width:100%'></body></html>",
            encoding="utf-8",
        )
        saved_files.append({"kind": "HTML", "filename": html_name, "path": str(html_p), "url": f"/api/download_export/{urllib.parse.quote(html_name)}"})

    saved_files.extend([
        {"kind": "CSV", "filename": csv_name, "path": str(csv_p), "url": f"/api/download_export/{urllib.parse.quote(csv_name)}"},
        {"kind": "JSON", "filename": json_name, "path": str(json_p), "url": f"/api/download_export/{urllib.parse.quote(json_name)}"},
        {"kind": "PNG", "filename": png_name, "path": str(png_p), "url": f"/api/download_export/{urllib.parse.quote(png_name)}"},
    ])
    if has_top10_csv:
        saved_files.append({"kind": "TOP10_CSV", "filename": top10_csv_name, "path": str(top10_csv_p), "url": f"/api/download_export/{urllib.parse.quote(top10_csv_name)}"})
    if pharma_png_bytes and pharma_png_p.exists():
        saved_files.append({"kind": "PHARMA_PNG", "filename": pharma_png_name, "path": str(pharma_png_p), "url": f"/api/download_export/{urllib.parse.quote(pharma_png_name)}"})
    return {"exports_dir": str(state.exports_dir), "files": saved_files}


def _browse_file_dialog(title: str, lang: str = "en") -> Dict[str, Optional[str]]:
    import tkinter as tk
    from tkinter import filedialog

    is_es = str(lang).lower().startswith("es")
    root = tk.Tk()
    root.withdraw()
    try:
        root.attributes("-topmost", True)
    except Exception:
        pass
    try:
        sel = filedialog.askopenfilename(
            title=title,
            initialdir=str(SAMPLES_DIR if SAMPLES_DIR.exists() else ROOT),
            filetypes=[
                ("Archivos EEG compatibles" if is_es else "Supported EEG Files", "*.edf *.bdf *.zip *.vhdr *.set *.csv *.tsv *.txt *.npz *.npy"),
                ("EDF / BDF", "*.edf *.bdf"),
                ("BrainVision (.zip / .vhdr)", "*.zip *.vhdr"),
                ("EEGLAB (.set)", "*.set"),
                ("CSV / TSV / NPZ", "*.csv *.tsv *.txt *.npz *.npy"),
            ],
        )
        if sel:
            p = Path(sel)
            return {"selected_path": str(p), "filename": p.name}
        return {"selected_path": None, "filename": None}
    finally:
        root.destroy()


def create_server(host: str = "127.0.0.1", port: int = 8770, exports_dir: Optional[Path] = None) -> ThreadingHTTPServer:
    state = NCGNetEngineState(exports_dir=exports_dir or DEFAULT_EXPORTS_DIR)

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return  # silence verbose stdout request logs

        def _send_bytes(self, body: bytes, content_type: str, status: int = 200, extra_headers: Optional[Dict[str, str]] = None) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            if extra_headers:
                for k, v in extra_headers.items():
                    self.send_header(k, v)
            self.end_headers()
            self.wfile.write(body)

        def _send_json(self, obj: Any, status: int = 200) -> None:
            raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self._send_bytes(raw, "application/json; charset=utf-8", status=status)

        def _read_json_body(self) -> Dict[str, Any]:
            n = int(self.headers.get("Content-Length", "0") or "0")
            if n <= 0:
                return {}
            raw = self.rfile.read(n)
            return json.loads(raw.decode("utf-8"))

        def _safe_file(self, base_dir: Path, rel_path: str) -> Optional[Path]:
            clean = urllib.parse.unquote(rel_path).lstrip("/")
            cand = (base_dir / clean).resolve()
            base_res = base_dir.resolve()
            try:
                if not cand.is_relative_to(base_res):
                    return None
            except AttributeError:
                if str(base_res) not in str(cand):
                    return None
            return cand if cand.exists() and cand.is_file() else None

        def do_GET(self) -> None:  # noqa: N802
            parsed = urllib.parse.urlparse(self.path)
            path = parsed.path

            if path in ("/", "/index.html"):
                fp = STATIC_DIR / "index.html"
                return self._send_bytes(fp.read_bytes(), "text/html; charset=utf-8")

            if path.startswith("/static/"):
                fp = self._safe_file(STATIC_DIR, path[len("/static/") :])
                if not fp:
                    return self._send_json({"error": "Not found"}, status=HTTPStatus.NOT_FOUND)
                ctype, _ = mimetypes.guess_type(str(fp))
                if str(fp).endswith(".js"):
                    ctype = "application/javascript; charset=utf-8"
                elif str(fp).endswith(".css"):
                    ctype = "text/css; charset=utf-8"
                elif str(fp).endswith(".html"):
                    ctype = "text/html; charset=utf-8"
                return self._send_bytes(fp.read_bytes(), ctype or "application/octet-stream")

            if path == "/api/health":
                return self._send_json(
                    {
                        "status": "ok",
                        "version": "1.1.0",
                        "neuronai_detected": state.check_neuronai_detected(),
                        "exports_dir": str(state.exports_dir),
                    }
                )

            if path == "/api/catalog":
                tables = {}
                for k, fn in AUDIT_TABLES.items():
                    tp = RES_P2 / fn
                    if tp.exists():
                        tables[k] = _df_to_json_records(pd.read_csv(tp))
                figs = sorted([p.name for p in FIG_P2.glob("*.png") if p.name != "contact_sheet.png"])
                samples = _df_to_json_records(state.manifest_df) if len(state.manifest_df) > 0 else {"columns": [], "rows": []}
                return self._send_json(
                    {
                        "samples": samples,
                        "protocols": PROTOCOL_CATALOG,
                        "archetypes": ARCHETYPE_CATALOG,
                        "tables": tables,
                        "figures": figs,
                        "exports_dir": str(state.exports_dir),
                    }
                )

            if path.startswith("/api/figure/"):
                fp = self._safe_file(FIG_P2, path[len("/api/figure/") :])
                if not fp:
                    return self._send_json({"error": "Figure not found"}, status=HTTPStatus.NOT_FOUND)
                return self._send_bytes(fp.read_bytes(), "image/png")

            if path.startswith("/api/download_export/"):
                fp = self._safe_file(state.exports_dir, path[len("/api/download_export/") :])
                if not fp:
                    return self._send_json({"error": "Export file not found"}, status=HTTPStatus.NOT_FOUND)
                ctype, _ = mimetypes.guess_type(str(fp))
                return self._send_bytes(
                    fp.read_bytes(),
                    ctype or "application/octet-stream",
                    extra_headers={"Content-Disposition": f'attachment; filename="{fp.name}"'},
                )

            return self._send_json({"error": f"Unknown GET endpoint: {path}"}, status=HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:  # noqa: N802
            parsed = urllib.parse.urlparse(self.path)
            path = parsed.path
            try:
                body = self._read_json_body()
                if path == "/api/browse_eeg":
                    res = _browse_file_dialog(str(body.get("title", "Select EEG file")), lang=str(body.get("lang", "en")))
                    return self._send_json(res)
                if path == "/api/analyze_eeg":
                    res = run_eeg_request(state, body)
                    return self._send_json(res)
                if path == "/api/simulate_hh":
                    res = run_hh_request(body, state=state)
                    return self._send_json(res)
                if path == "/api/export_report":
                    res = export_last_report(state, lang=str(body.get("lang", "en")))
                    return self._send_json(res)
                if path == "/api/open_exports":
                    state.exports_dir.mkdir(parents=True, exist_ok=True)
                    if sys.platform == "win32":
                        os.startfile(str(state.exports_dir))
                    return self._send_json({"opened": True, "exports_dir": str(state.exports_dir)})
                return self._send_json({"error": f"Unknown POST endpoint: {path}"}, status=HTTPStatus.NOT_FOUND)
            except Exception as exc:
                return self._send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)

    return ThreadingHTTPServer((host, port), Handler)
