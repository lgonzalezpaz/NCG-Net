#!/usr/bin/env python3
"""
NCG-Net v1.1.0 — CellGemma-Guided Neuromodulation & Top-10 Pharmacological Hypotheses.

Couples:
  1. Exhaustive 129-combination sparse receptor screening (k in {1, 2, 3}) across 9
     biophysical–genomic targets anchored to CellGemma E4B's 20-gene neural safety
     whitelist (`GABRA1/2`, `GABBR1/2`, `KCNQ2/3`, `GRIA1-3`, `GRIN1/2A/2B`, `CACNA1C`, etc.).
  2. Residual-preserving homeostatic EEG spectral forward model (exact vectorized parity
     with `compute_eeg_psd_and_features`).
  3. CellGemma directional E/I sign constraints and empirical perturbation coherence scoring
     grounded in Phase 2 `cellgemma_tms_proxy_priors.json` & `cellgemma_live_perturbations.json`.
  4. Paired Common Random Numbers (CRN) confirmation, Bootstrap 95% CIs, and NeuronAI-style
     Matched Random Control (`k` & L2 norm matched) with permutation p-values.

Research-Only Hypothesis Generator — not for clinical diagnostics or treatment guidance.

Copyright (c) 2026 Alvarado, Cardozo-Urdaneta, Lossada, Delgado, Quintero, González-Paz (CBM-IVIC).
Licensed under the Apache License, Version 2.0.
"""

from __future__ import annotations

from functools import lru_cache
import hashlib
import io
from itertools import combinations
import json
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
import numpy as np
from scipy.optimize import minimize

from neuronai_eeg_bayesian_bridge import BasalNeuralMassParams, FAMILIES, compute_eeg_psd_and_features

# ---------------------------------------------------------------------------
# 1. 9-Target Biophysical–Genomic Control Catalog (NeuronAI Taxonomy + Genes)
# ---------------------------------------------------------------------------
PHARMACO_ORDER: Tuple[str, ...] = (
    "GABA_A",
    "GABA_B_K",
    "AMPA",
    "NMDA_2A",
    "NMDA_2B",
    "Ca_L_Channel",
    "DA_D1",
    "5HT_2A",
    "NE_Alpha2",
)

PHARMACO_CATALOG: Dict[str, Dict[str, Any]] = {
    "GABA_A": {
        "short": "GABA-A",
        "label_en": "GABA-A Receptor Complex",
        "label_es": "Receptor GABA-A",
        "genes": "GABRA1, GABRA2, GABRB2, GABRG2",
        "ei_sign": -1,
        "pos_class_en": "Benzodiazepine / GABA-A PAM (e.g., Diazepam, Lorazepam, Zolpidem)",
        "pos_class_es": "Benzodiazepina / PAM GABA-A (p. ej., Diazepam, Lorazepam, Zolpidem)",
        "neg_class_en": "GABA-A antagonist / NAM (e.g., Flumazenil)",
        "neg_class_es": "Antagonista / NAM GABA-A (p. ej., Flumazenil)",
        "pos_mech_en": "potentiates fast phasic Cl- inhibition and alpha–beta pacing",
        "pos_mech_es": "potencia la inhibición fásica rápida por Cl⁻ y el ritmo alfa–beta",
        "neg_mech_en": "attenuates excessive fast Cl- tonic/phasic inhibition",
        "neg_mech_es": "atenúa el exceso de inhibición rápida mediada por Cl⁻",
    },
    "GABA_B_K": {
        "short": "GABA-B / K+",
        "label_en": "GABA-B / Kv7 (KCNQ) Potassium Axis",
        "label_es": "Eje GABA-B / Potasio Kv7 (KCNQ)",
        "genes": "GABBR1, GABBR2, KCNQ2, KCNQ3",
        "ei_sign": -1,
        "pos_class_en": "GABA-B agonist / Kv7 opener (e.g., Baclofen, Retigabine)",
        "pos_class_es": "Agonista GABA-B / abridor Kv7 (p. ej., Baclofeno, Retigabina)",
        "neg_class_en": "GABA-B antagonist / M-current blocker (e.g., Saclofen)",
        "neg_class_es": "Antagonista GABA-B / modulador corriente M (p. ej., Saclofeno)",
        "pos_mech_en": "recruits slow K+/M-current adaptation to brake hyper-excitability",
        "pos_mech_es": "recluta corriente lenta K⁺/M para frenar la hiper-excitabilidad",
        "neg_mech_en": "releases excessive slow K+/GABA-B hyperpolarizing brake",
        "neg_mech_es": "libera el freno lento hiperpolarizante excesivo GABA-B/K⁺",
    },
    "AMPA": {
        "short": "AMPA",
        "label_en": "AMPA Glutamatergic Receptor",
        "label_es": "Receptor Glutamatérgico AMPA",
        "genes": "GRIA1, GRIA2, GRIA3",
        "ei_sign": +1,
        "pos_class_en": "AMPA PAM / Ampakine (e.g., CX516, Aniracetam)",
        "pos_class_es": "PAM AMPA / Ampaquina (p. ej., CX516, Aniracetam)",
        "neg_class_en": "AMPA antagonist / NAM (e.g., Perampanel)",
        "neg_class_es": "Antagonista / NAM AMPA (p. ej., Perampanel)",
        "pos_mech_en": "boosts fast cortical excitatory drive and flattens steep slowing",
        "pos_mech_es": "impulsa el tono excitatorio cortical rápido y revierte enlentecimiento",
        "neg_mech_en": "damps excessive fast pyramidal excitation",
        "neg_mech_es": "reduce el exceso de excitación glutamatérgica rápida piramidal",
    },
    "NMDA_2A": {
        "short": "NMDA GluN2A",
        "label_en": "NMDA Receptor (GluN2A Subunit)",
        "label_es": "Receptor NMDA (Subunidad GluN2A)",
        "genes": "GRIN1, GRIN2A",
        "ei_sign": +1,
        "pos_class_en": "NMDA GluN2A co-agonist / PAM (e.g., D-Cycloserine, Glycine site)",
        "pos_class_es": "Co-agonista / PAM NMDA GluN2A (p. ej., D-Cicloserina)",
        "neg_class_en": "Uncompetitive NMDA antagonist (e.g., Memantine, Ketamine)",
        "neg_class_es": "Antagonista NMDA no competitivo (p. ej., Memantina, Ketamina)",
        "pos_mech_en": "restores synaptic GluN2A associative drive and gamma synchrony",
        "pos_mech_es": "restaura transmisión sináptica GluN2A y sincronía gamma",
        "neg_mech_en": "tempers glutamatergic NMDA hyper-activation and high-frequency noise",
        "neg_mech_es": "modera la hiper-activación NMDA y el ruido de alta frecuencia",
    },
    "NMDA_2B": {
        "short": "NMDA GluN2B",
        "label_en": "NMDA Receptor (GluN2B Plasticity)",
        "label_es": "Receptor NMDA (Plasticidad GluN2B)",
        "genes": "GRIN2B",
        "ei_sign": +1,
        "pos_class_en": "Selective GluN2B PAM (experimental plasticity modulator)",
        "pos_class_es": "PAM selectivo GluN2B (modulador experimental de plasticidad)",
        "neg_class_en": "Selective GluN2B NAM (e.g., Ifenprodil, Traxoprodil)",
        "neg_class_es": "NAM selectivo GluN2B (p. ej., Ifenprodil, Traxoprodil)",
        "pos_mech_en": "supports slow NMDA plasticity kinetics in depressed circuits",
        "pos_mech_es": "favorece cinética lenta NMDA de plasticidad en circuitos deprimidos",
        "neg_mech_en": "trims prolonged GluN2B depolarization and excitotoxic drive",
        "neg_mech_es": "recorta despolarización prolongada mediada por GluN2B",
    },
    "Ca_L_Channel": {
        "short": "Ca-L / rTMS",
        "label_en": "L-Type Ca2+ / CellGemma rTMS Axis",
        "label_es": "Canal Ca²⁺ Tipo L / Eje rTMS CellGemma",
        "genes": "CACNA1C, CACNA1A, BDNF",
        "ei_sign": +1,
        "pos_class_en": "L-type Ca2+ activator / iTBS LTP-like proxy (Bay K 8644)",
        "pos_class_es": "Activador Ca²⁺ tipo L / proxy iTBS tipo LTP (Bay K 8644)",
        "neg_class_en": "Ca2+ channel blocker / cTBS LTD-like proxy (Nifedipine, Mibefradil)",
        "neg_class_es": "Bloqueador Ca²⁺ / proxy cTBS tipo LTD (Nifedipino, Mibefradil)",
        "pos_mech_en": "elevates BDNF/CACNA1C plasticity matching excitatory iTBS priors",
        "pos_mech_es": "eleva plasticidad BDNF/CACNA1C alineada a priors excitatorios iTBS",
        "neg_mech_en": "attenuates Ca2+-dependent bursting and mirrors inhibitory cTBS",
        "neg_mech_es": "atenúa descarga dependiente de Ca²⁺ y refleja cTBS inhibitoria",
    },
    "DA_D1": {
        "short": "DA D1",
        "label_en": "Dopaminergic D1 Receptor",
        "label_es": "Receptor Dopaminérgico D1",
        "genes": "DRD1, CAMK2A",
        "ei_sign": 0,
        "pos_class_en": "Dopaminergic D1 enhancer (e.g., Methylphenidate / D1 PAM)",
        "pos_class_es": "Potenciador dopaminérgico D1 (p. ej., Metilfenidato / PAM D1)",
        "neg_class_en": "D1 antagonist (experimental catecholamine dampener)",
        "neg_class_es": "Antagonista D1 (modulador catecolaminérgico experimental)",
        "pos_mech_en": "tunes prefrontal signal-to-noise ratio and beta–gamma gating",
        "pos_mech_es": "ajusta ganancia prefrontal y compuerta beta–gamma",
        "neg_mech_en": "lowers excessive dopaminergic gain on pyramidal ensembles",
        "neg_mech_es": "reduce exceso de ganancia dopaminérgica cortical",
    },
    "5HT_2A": {
        "short": "5-HT2A",
        "label_en": "Serotonergic 5-HT2A Receptor",
        "label_es": "Receptor Serotoninérgico 5-HT2A",
        "genes": "HTR2A",
        "ei_sign": 0,
        "pos_class_en": "5-HT2A agonist (experimental desynchronizer)",
        "pos_class_es": "Agonista 5-HT2A (desincronizador experimental)",
        "neg_class_en": "5-HT2A antagonist / inverse agonist (e.g., Ketanserin, Pimavanserin)",
        "neg_class_es": "Antagonista / agonista inverso 5-HT2A (p. ej., Ketanserina, Pimavanserina)",
        "pos_mech_en": "reduces hypersynchronous alpha arrest and flat slowing",
        "pos_mech_es": "reduce hipersincronía alfa y modula pendiente espectral",
        "neg_mech_en": "stabilizes cortical alpha rhythm and curbs pyramidal overdrive",
        "neg_mech_es": "estabiliza el ritmo alfa cortical y modera hiperactivación piramidal",
    },
    "NE_Alpha2": {
        "short": "NE Alpha-2A / HCN",
        "label_en": "Noradrenergic Alpha-2A / HCN Axis",
        "label_es": "Eje Noradrenérgico Alfa-2A / HCN",
        "genes": "ADRA2A, HCN1, KCNQ2",
        "ei_sign": 0,
        "pos_class_en": "Noradrenergic enhancer / NET inhibitor (e.g., Atomoxetine)",
        "pos_class_es": "Potenciador noradrenérgico / inhibidor NET (p. ej., Atomoxetina)",
        "neg_class_en": "Alpha-2A agonist / HCN stabilizer (e.g., Guanfacine, Clonidine)",
        "neg_class_es": "Agonista Alfa-2A / estabilizador HCN (p. ej., Guanfacina, Clonidina)",
        "pos_mech_en": "increases catecholaminergic arousal and attenuates KCNQ-HCN slowing",
        "pos_mech_es": "aumenta alerta catecolaminérgica y modula canales HCN/KCNQ",
        "neg_mech_en": "closes HCN leak to strengthen functional prefrontal gating",
        "neg_mech_es": "cierra fuga HCN fortaleciendo el control inhibitorio prefrontal",
    },
}

# Coupling matrix W_GAIN (9 x 4) mapping u in [-1, 1]^9 -> log-gain multipliers on
# [NMDA, AMPA, GABA_A, GABA_B_K], plus neuromodulatory alpha/gamma/tau modifiers.
W_GAIN = np.array(
    [
        [0.00, 0.00, 0.48, 0.06],   # GABA_A
        [0.00, 0.00, 0.08, 0.52],   # GABA_B_K
        [0.06, 0.52, 0.00, 0.00],   # AMPA
        [0.42, 0.08, 0.00, 0.00],   # NMDA_2A
        [0.36, 0.05, 0.00, -0.04],  # NMDA_2B
        [0.26, 0.28, -0.06, -0.06], # Ca_L_Channel (CellGemma rTMS proxy axis)
        [0.12, 0.10, 0.05, 0.00],   # DA_D1
        [0.08, 0.12, -0.05, 0.00],  # 5HT_2A
        [0.08, 0.12, 0.00, -0.14],  # NE_Alpha2
    ],
    dtype=float,
)

M_ALPHA = np.array([0.08, 0.04, -0.06, -0.04, -0.03, -0.04, -0.08, -0.18, 0.10], dtype=float)
M_GAMMA = np.array([-0.05, -0.06, 0.08, 0.10, 0.06, 0.09, 0.14, 0.10, 0.05], dtype=float)
M_TAU = np.array([0.04, 0.08, -0.03, 0.02, 0.10, 0.03, 0.00, 0.00, -0.08], dtype=float)

# Normalization weights matching cortical log-power & aperiodic E/I feature variability
FEAT_SCALE = np.array([0.22, 0.25, 0.22, 0.25, 0.35, 0.25], dtype=float)

_FREQS = np.linspace(1.0, 45.0, 177)
_M_TH = (_FREQS >= 4.0) & (_FREQS <= 8.0)
_M_AL = (_FREQS >= 8.0) & (_FREQS <= 13.0)
_M_BE = (_FREQS >= 13.0) & (_FREQS <= 30.0)
_M_GA = (_FREQS >= 30.0) & (_FREQS <= 45.0)
_M_AP = (_FREQS >= 5.0) & (_FREQS <= 40.0)
_X_AP = np.log10(_FREQS[_M_AP])
_X_AP_C = _X_AP - float(np.mean(_X_AP))
_X_AP_VAR = float(np.sum(_X_AP_C ** 2))
_ALPHA_SHAPE = np.exp(-0.5 * ((_FREQS - 10.2) / 1.8) ** 2)
_GAMMA_SHAPE = np.exp(-0.5 * ((_FREQS - 37.5) / 5.5) ** 2)
_W = 2.0 * np.pi * _FREQS
_S = 1j * _W
_BASAL = BasalNeuralMassParams()


# ---------------------------------------------------------------------------
# 2. Vectorized Forward Transfer Function (Exact Parity with Reference)
# ---------------------------------------------------------------------------
def _batch_eeg_features(
    g_batch: np.ndarray,
    basal: BasalNeuralMassParams = _BASAL,
    alpha_scale: Optional[np.ndarray] = None,
    gamma_scale: Optional[np.ndarray] = None,
    tau_scale: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute standardized 5-D spectral features + weighted synaptic E/I ratio
    for a batch of gains `(N, 4)` ordered `[NMDA, AMPA, GABA_A, GABA_B_K]`.

    Matches `compute_eeg_psd_and_features` to machine precision when
    `alpha_scale == gamma_scale == tau_scale == 1`.
    """
    g = np.asarray(g_batch, dtype=float)
    g_nm = g[:, 0:1]
    g_am = g[:, 1:2]
    g_ga = g[:, 2:3]
    g_gb = g[:, 3:4]

    h_e = basal.H_e * (0.55 * g_am + 0.45 * g_nm)
    h_i = basal.H_i * (0.65 * g_ga + 0.35 * g_gb)

    t_sc = np.ones((g.shape[0], 1), dtype=float) if tau_scale is None else np.asarray(tau_scale, dtype=float).reshape(-1, 1)
    a_e = 1.0 / (basal.tau_e * (0.75 + 0.25 * g_nm) * np.clip(t_sc, 0.70, 1.35))
    b_i = 1.0 / (basal.tau_i * (0.75 + 0.25 * g_gb))

    s_row = _S[None, :]
    S_e = (h_e * a_e) / ((s_row + a_e) ** 2)
    S_i = (h_i * b_i) / ((s_row + b_i) ** 2)

    c1, c2, c3, c4 = 1.0 * basal.C_conn, 0.8 * basal.C_conn, 0.25 * basal.C_conn, 0.25 * basal.C_conn
    sig_slope = 0.0045
    loop_exc = (sig_slope ** 2) * c1 * c2 * (S_e ** 2)
    loop_inh = (sig_slope ** 2) * c3 * c4 * (S_e * S_i)
    H_jr = S_e / (1.0 - loop_exc + loop_inh + 0.12)

    ei_ratio = (h_e[:, 0] / basal.H_e) / (h_i[:, 0] / basal.H_i + 1e-6)
    chi_ap = np.clip(2.05 - 0.55 * np.log(ei_ratio + 1e-6), 0.8, 3.5)[:, None]

    al_sc = np.ones((g.shape[0], 1), dtype=float) if alpha_scale is None else np.asarray(alpha_scale, dtype=float).reshape(-1, 1)
    ga_sc = np.ones((g.shape[0], 1), dtype=float) if gamma_scale is None else np.asarray(gamma_scale, dtype=float).reshape(-1, 1)

    alpha_bump = 1.8 * (g_ga ** 0.4) * np.clip(al_sc, 0.65, 1.45) * _ALPHA_SHAPE[None, :]
    gamma_bump = 0.45 * (g_nm ** 0.8) * (g_ga ** 0.3) * np.clip(ga_sc, 0.65, 1.45) * _GAMMA_SHAPE[None, :]
    aperiodic_bg = (basal.noise_sd ** 2) / ((_FREQS[None, :] + 1.5) ** chi_ap)

    psd = np.maximum((np.abs(H_jr) ** 2) * aperiodic_bg * (1.0 + alpha_bump + gamma_bump), 1e-12)

    df_grid = 0.25  # Uniform spacing of np.linspace(1.0, 45.0, 177)
    def _band_log(mask: np.ndarray) -> np.ndarray:
        sub = psd[:, mask]
        trap = (np.sum(sub, axis=1) - 0.5 * (sub[:, 0] + sub[:, -1])) * df_grid
        return np.log10(trap + 1e-12)

    log_psd_ap = np.log10(psd[:, _M_AP])
    y_c = log_psd_ap - np.mean(log_psd_ap, axis=1, keepdims=True)
    slope = (y_c @ _X_AP_C) / _X_AP_VAR

    feats = np.column_stack(
        [
            _band_log(_M_TH),
            _band_log(_M_AL),
            _band_log(_M_BE),
            _band_log(_M_GA),
            -slope,
        ]
    )
    return feats, ei_ratio


def _controls_to_gains(
    U: np.ndarray,
    g_base: np.ndarray,
    eff_gain: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Map control vectors `(N, 9)` into biophysical gains `(N, 4)` + modulation factors."""
    U_arr = np.asarray(U, dtype=float)
    gb = np.asarray(g_base, dtype=float)
    if gb.ndim == 1:
        gb = gb[None, :]
    if eff_gain is not None:
        U_eff = U_arr * np.asarray(eff_gain, dtype=float)
    else:
        U_eff = U_arr
    g_post = np.clip(gb * np.exp(U_eff @ W_GAIN), 0.15, 2.50)
    alpha_scale = np.exp(U_eff @ M_ALPHA)
    gamma_scale = np.exp(U_eff @ M_GAMMA)
    tau_scale = np.exp(U_eff @ M_TAU)
    return g_post, alpha_scale, gamma_scale, tau_scale


# ---------------------------------------------------------------------------
# 3. Real Phase 2 CellGemma Empirical Perturbation Bank & Coherence Scoring
# ---------------------------------------------------------------------------
def _default_res_dir() -> Path:
    return Path(__file__).resolve().parent.parent / "results" / "phase2_empirical"


def _project_tms_entry_to_u9(entry: Mapping[str, Any]) -> np.ndarray:
    dt = entry.get("delta_theta", {})
    ret = entry.get("retained_neural_genes", {})
    lo = entry.get("neural_log_odds", {})

    def _g(fam: str, gene: str, fallback: float) -> float:
        val = ret.get(fam, {}).get(gene)
        return float(val) if val is not None else float(fallback)

    u = np.zeros(len(PHARMACO_ORDER), dtype=float)
    u[0] = float(dt.get("GABA_A", 0.0))  # GABA_A
    u[1] = float(dt.get("GABA_B_K", 0.0))  # GABA_B_K
    u[2] = float(dt.get("AMPA", 0.0))  # AMPA
    u[3] = 0.60 * float(dt.get("NMDA", 0.0)) + 0.40 * _g("NMDA", "GRIN2A", 0.0)  # NMDA_2A
    u[4] = 0.55 * float(dt.get("NMDA", 0.0)) + 0.45 * _g("NMDA", "GRIN2B", 0.0)  # NMDA_2B
    u[5] = 0.65 * float(dt.get("Excitability_Plasticity", 0.0)) + 0.35 * _g("Excitability_Plasticity", "CACNA1C", 0.0)
    u[6] = 0.5 * float(dt.get("NMDA", 0.0)) + 0.3 * _g("Excitability_Plasticity", "BDNF", 0.0)
    u[7] = -0.35 * float(dt.get("GABA_A", 0.0)) + 0.25 * float(dt.get("AMPA", 0.0))
    u[8] = float(np.tanh(0.08 * float(lo.get("HCN1", 0.0)) - 0.08 * float(lo.get("KCNQ2", 0.0))))
    norm = float(np.linalg.norm(u))
    return (u / norm) if norm > 1e-9 else u


def _project_live_pert_to_u9(entry: Mapping[str, Any]) -> np.ndarray:
    lfc = entry.get("lfc_panel", {})
    lo = entry.get("neural_log_odds", {})

    def _v(gene: str) -> float:
        if gene in lo:
            return float(np.tanh(float(lo[gene]) / 14.0))
        if gene in lfc:
            return float(np.tanh(2.5 * float(lfc[gene])))
        return 0.0

    u = np.zeros(len(PHARMACO_ORDER), dtype=float)
    u[0] = 0.5 * (_v("GABRA1") + _v("GABRB2"))
    u[1] = 0.5 * (_v("KCNQ2") + _v("GABBR1"))
    u[2] = _v("GRIA2")
    u[3] = _v("GRIN2A") if "GRIN2A" in lo else _v("SCN1A")
    u[4] = _v("GRIN2B")
    u[5] = 0.5 * (_v("CACNA1C") + _v("CACNA1A"))
    u[6] = 0.5 * (_v("SCN1A") + _v("BDNF"))
    u[7] = -0.4 * _v("PVALB") + 0.4 * _v("SST")
    u[8] = 0.6 * _v("HCN1") - 0.4 * _v("KCNQ2")
    norm = float(np.linalg.norm(u))
    return (u / norm) if norm > 1e-9 else u


@lru_cache(maxsize=4)
def load_cellgemma_perturbation_bank(res_dir_str: str = "") -> Tuple[Tuple[str, np.ndarray], ...]:
    """Load real Phase 2 empirical CellGemma signatures (filtering negative controls)."""
    res_dir = Path(res_dir_str) if res_dir_str else _default_res_dir()
    bank: List[Tuple[str, np.ndarray]] = []

    p_tms = res_dir / "cellgemma_tms_proxy_priors.json"
    if p_tms.exists():
        data_tms = json.loads(p_tms.read_text(encoding="utf-8"))
        for k, entry in data_tms.items():
            vec = _project_tms_entry_to_u9(entry)
            if float(np.linalg.norm(vec)) > 1e-6:
                bank.append((str(k), vec))

    p_live = res_dir / "cellgemma_live_perturbations.json"
    if p_live.exists():
        data_live = json.loads(p_live.read_text(encoding="utf-8"))
        for k, entry in data_live.items():
            cat = str(entry.get("category", ""))
            if "Neg." in cat or "Negative" in cat or "Control" in k:
                continue
            vec = _project_live_pert_to_u9(entry)
            if float(np.linalg.norm(vec)) > 1e-6:
                bank.append((str(k), vec))

    if not bank:
        # Safe fallback unit vectors if empirical files are absent in isolated unit tests
        fb = np.array([1.0, 1.0, -1.0, -1.0, -0.8, -1.0, 0.0, 0.0, 0.0], dtype=float)
        bank.append(("CellGemma_Inhibitory_Prior", fb / np.linalg.norm(fb)))
        bank.append(("CellGemma_Excitatory_Prior", -fb / np.linalg.norm(fb)))

    return tuple(bank)


def _score_cellgemma_coherence_batch(
    U: np.ndarray,
    bank_mat: np.ndarray,
    bank_names: Sequence[str],
    profile_key: str,
) -> Tuple[np.ndarray, List[str]]:
    """Compute CellGemma empirical coherence % `[0, 100]` and closest signature per candidate."""
    U_arr = np.asarray(U, dtype=float)
    norms = np.linalg.norm(U_arr, axis=1, keepdims=True)
    U_unit = np.divide(U_arr, np.maximum(norms, 1e-9))

    # Signed empirical similarity to real CellGemma perturbation vectors (or homeostatic inverse)
    sims = U_unit @ bank_mat.T
    best_idx = np.argmax(np.abs(sims), axis=1)
    best_abs_cos = np.max(np.abs(sims), axis=1)
    closest_names = []
    for row_i, j in enumerate(best_idx):
        sign_tag = "" if sims[row_i, j] >= 0 else " (−axis)"
        closest_names.append(f"{bank_names[int(j)]}{sign_tag}")

    # Curated E/I directional safety consistency with CellGemma neural homeostatic rules
    ei_signs = np.array([PHARMACO_CATALOG[k]["ei_sign"] for k in PHARMACO_ORDER], dtype=float)
    active_mask = np.abs(U_arr) > 0.03
    if profile_key == "hyper":
        desired_dir = -ei_signs  # +GABA (-1* -1 = +1), -AMPA/NMDA/CaL
        valid = np.where((ei_signs[None, :] == 0) | ((U_arr * desired_dir[None, :]) >= -1e-6), 1.0, 0.0)
    elif profile_key == "hypo":
        desired_dir = ei_signs   # -GABA (-1), +AMPA/NMDA/CaL (+1)
        valid = np.where((ei_signs[None, :] == 0) | ((U_arr * desired_dir[None, :]) >= -1e-6), 1.0, 0.0)
    else:
        valid = np.ones_like(U_arr)

    n_act = np.maximum(np.sum(active_mask, axis=1), 1.0)
    dir_match = np.sum(np.where(active_mask, valid, 0.0), axis=1) / n_act

    # Non-zero norm guard
    has_action = np.where(norms[:, 0] > 1e-5, 1.0, 0.5)
    coherence_pct = np.clip((52.0 * dir_match + 48.0 * np.sqrt(np.clip(best_abs_cos, 0.0, 1.0))) * has_action, 0.0, 99.9)
    return coherence_pct, closest_names


# ---------------------------------------------------------------------------
# 4. Formatting Helpers (NeuronAI Clarity + Bilingual EN / ES)
# ---------------------------------------------------------------------------
def level_label(val: float, lang: str = "en") -> str:
    is_es = str(lang).lower().startswith("es")
    if val <= -0.60:
        return "Inhibidor fuerte" if is_es else "Strong inhibitor"
    if val <= -0.18:
        return "Inhibidor" if is_es else "Inhibitor"
    if val >= 0.60:
        return "Agonista fuerte" if is_es else "Strong agonist"
    if val >= 0.18:
        return "Agonista" if is_es else "Agonist"
    return "Modulación leve" if is_es else "Mild shift"


def format_manual_equivalent(u_vec: Sequence[float], active_idx: Sequence[int], lang: str = "en") -> str:
    parts = []
    for idx in active_idx:
        key = PHARMACO_ORDER[int(idx)]
        short = PHARMACO_CATALOG[key]["short"]
        v = float(u_vec[int(idx)])
        parts.append(f"{short} → {level_label(v, lang)} ({v:+.2f})")
    return "; ".join(parts) if parts else ("Sin modulación (Basal)" if str(lang).lower().startswith("es") else "No modulation (Basal)")


def format_combination_name(active_idx: Sequence[int]) -> str:
    return " + ".join(PHARMACO_CATALOG[PHARMACO_ORDER[int(i)]]["short"] for i in active_idx)


def format_pharmacological_hypothesis(u_vec: Sequence[float], active_idx: Sequence[int], lang: str = "en") -> Tuple[str, str]:
    is_es = str(lang).lower().startswith("es")
    classes = []
    mechs = []
    genes_all: List[str] = []
    for idx in active_idx:
        key = PHARMACO_ORDER[int(idx)]
        meta = PHARMACO_CATALOG[key]
        v = float(u_vec[int(idx)])
        cls_key = ("pos_class_es" if is_es else "pos_class_en") if v >= 0 else ("neg_class_es" if is_es else "neg_class_en")
        mech_key = ("pos_mech_es" if is_es else "pos_mech_en") if v >= 0 else ("neg_mech_es" if is_es else "neg_mech_en")
        classes.append(str(meta[cls_key]))
        mechs.append(f"{meta['short']}: {meta[mech_key]}")
        for g in str(meta["genes"]).split(","):
            gs = g.strip()
            if gs and gs not in genes_all:
                genes_all.append(gs)

    hyp = " + ".join(classes) if classes else "--"
    interp = " | ".join(mechs) if mechs else "--"
    return hyp, f"[{', '.join(genes_all[:6])}] {interp}"


def _classify_stability(mean_imp: float, ci_lo: float, pct_pos: float) -> Tuple[str, str, str]:
    if ci_lo > 2.0 and pct_pos >= 80.0:
        return "high", "High", "Alta"
    if ci_lo > 0.0 and pct_pos >= 65.0:
        return "moderate", "Moderate", "Moderada"
    if mean_imp > 0.0:
        return "uncertain", "Uncertain", "Incierta"
    return "none", "No benefit", "Sin beneficio"


# ---------------------------------------------------------------------------
# 5. Main Screening Engine: 129 Combos + CRN + Bootstrap 95% CI + Matched Random
# ---------------------------------------------------------------------------
def run_cellgemma_pharmacological_search(
    inv: Mapping[str, Any],
    spectral_profile: Mapping[str, Any],
    res_dir: Optional[Path] = None,
    max_k: int = 3,
    n_streams: int = 24,
    n_random: int = 250,
    n_boot: int = 800,
    seed: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Screen all 129 sparse combinations (k=1..3) over 9 CellGemma-anchored targets
    using NeuronAI's residual-preserving estimator, bounded L-BFGS-B refinement,
    paired CRN confirmation, Bootstrap 95% CIs, and NeuronAI-matched Random Control.
    """
    n_ctrl = len(PHARMACO_ORDER)
    y_rel_obs = np.asarray(inv["y_rel_obs"], dtype=float)
    g_base = np.array([float(inv["g_ncgnet"][f]) for f in FAMILIES], dtype=float)
    ei_syn = float(inv.get("ei_ratio_ncgnet", 1.0))

    profile_key = str(spectral_profile.get("profile_key", "balanced"))
    chi = float(spectral_profile.get("chi_aperiodic", 1.65))
    has_paired = bool(spectral_profile.get("has_paired_baseline", False))
    is_already_balanced = profile_key == "balanced"

    # Match Step 2 -> Step 3 effective E/I projection so unpaired hyper/hypo EEGs stay consistent
    if chi < 1.20:
        ei_chi = float(np.clip(1.18 + 0.18 * (1.20 - chi), 1.18, 1.42))
    elif chi > 2.15:
        ei_chi = float(np.clip(0.82 - 0.16 * (chi - 2.15), 0.64, 0.82))
    else:
        ei_chi = float(np.clip(1.0 + 0.10 * (1.675 - chi) / 0.475, 0.90, 1.10))

    if has_paired:
        ei_eff = ei_syn
    elif profile_key == "hyper":
        ei_eff = max(ei_syn, ei_chi)
    elif profile_key == "hypo":
        ei_eff = min(ei_syn, ei_chi)
    else:
        ei_eff = 1.0 + 0.45 * (ei_syn - 1.0)

    log_ei_obs = float(np.log(max(ei_eff, 0.15)))
    obs_vec = np.concatenate([y_rel_obs, [log_ei_obs]])
    d0 = float(np.linalg.norm(obs_vec / FEAT_SCALE))
    d0_safe = max(d0, 0.12)

    base_feats, ei_base_arr = _batch_eeg_features(g_base[None, :])
    f_base = base_feats[0]
    log_ei_base = float(np.log(max(float(ei_base_arr[0]), 0.15)))

    bank = load_cellgemma_perturbation_bank(str(res_dir) if res_dir else "")
    bank_names = [b[0] for b in bank]
    bank_mat = np.vstack([b[1] for b in bank])

    # CellGemma directional bounds per control axis
    bounds: List[Tuple[float, float]] = []
    for key in PHARMACO_ORDER:
        es = int(PHARMACO_CATALOG[key]["ei_sign"])
        if profile_key == "hyper":
            bounds.append((0.0, 1.0) if es < 0 else ((-1.0, 0.0) if es > 0 else (-0.80, 0.80)))
        elif profile_key == "hypo":
            bounds.append((-1.0, 0.0) if es < 0 else ((0.0, 1.0) if es > 0 else (-0.80, 0.80)))
        else:
            bounds.append((-0.75, 0.75))

    def _eval_batch_raw(
        U_batch: np.ndarray,
        obs_ref: Optional[np.ndarray] = None,
        gb_ref: Optional[np.ndarray] = None,
        fb_ref: Optional[np.ndarray] = None,
        leb_ref: Optional[float] = None,
        eff_gain: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        o_r = obs_vec if obs_ref is None else obs_ref
        g_r = g_base if gb_ref is None else gb_ref
        f_r = f_base if fb_ref is None else fb_ref
        l_r = log_ei_base if leb_ref is None else leb_ref

        g_post, al_sc, ga_sc, tau_sc = _controls_to_gains(U_batch, g_r, eff_gain=eff_gain)
        f_post, ei_post = _batch_eeg_features(g_post, alpha_scale=al_sc, gamma_scale=ga_sc, tau_scale=tau_sc)
        pred_5 = o_r[:5][None, :] + (f_post - f_r[None, :])
        pred_ei = (o_r[5] + (np.log(np.maximum(ei_post, 0.12)) - l_r))[:, None]
        pred_6 = np.hstack([pred_5, pred_ei])
        d_post = np.linalg.norm(pred_6 / FEAT_SCALE[None, :], axis=1)
        d0_r = max(float(np.linalg.norm(o_r / FEAT_SCALE)), 0.12)
        imp_pct = 100.0 * (d0_r - d_post) / d0_r
        return imp_pct, d_post / d0_r, pred_6

    # Enumerate all 129 supports (k = 1, 2, 3)
    supports: List[Tuple[int, ...]] = []
    for k in range(1, max_k + 1):
        supports.extend(combinations(range(n_ctrl), k))
    n_supports = len(supports)

    def _axis_grid(j: int, k: int) -> np.ndarray:
        lo, hi = bounds[j]
        if k == 1:
            if lo >= 0.0:
                return np.linspace(0.20, hi, 9)
            if hi <= 0.0:
                return np.linspace(lo, -0.20, 9)
            return np.array([-0.85, -0.60, -0.35, -0.18, 0.18, 0.35, 0.60, 0.85])
        if k == 2:
            if lo >= 0.0:
                return np.array([0.22, 0.48, 0.74, 1.00])
            if hi <= 0.0:
                return np.array([-1.00, -0.74, -0.48, -0.22])
            return np.array([-0.70, -0.32, 0.32, 0.70])
        if lo >= 0.0:
            return np.array([0.28, 0.62, 0.96])
        if hi <= 0.0:
            return np.array([-0.96, -0.62, -0.28])
        return np.array([-0.65, -0.28, 0.28, 0.65])

    # Build vectorized grid across all 129 supports
    grid_rows: List[np.ndarray] = []
    grid_supp_id: List[int] = []
    for s_idx, supp in enumerate(supports):
        k = len(supp)
        grids = [_axis_grid(j, k) for j in supp]
        mesh = np.meshgrid(*grids, indexing="ij")
        pts = np.column_stack([m.ravel() for m in mesh])
        block = np.zeros((pts.shape[0], n_ctrl), dtype=float)
        block[:, list(supp)] = pts
        grid_rows.append(block)
        grid_supp_id.extend([s_idx] * pts.shape[0])

    U_grid = np.vstack(grid_rows)
    supp_id_arr = np.array(grid_supp_id, dtype=int)
    imp_grid, d_norm_grid, _ = _eval_batch_raw(U_grid)
    coh_grid, _ = _score_cellgemma_coherence_batch(U_grid, bank_mat, bank_names, profile_key)
    u_norm2_grid = np.sum(U_grid ** 2, axis=1)
    # Regularized CellGemma + homeostatic objective (lower is better)
    obj_grid = d_norm_grid + 0.032 * u_norm2_grid + 0.075 * (1.0 - coh_grid / 100.0)

    # Best grid candidate for each of the 129 supports
    best_u_per_supp = np.zeros((n_supports, n_ctrl), dtype=float)
    best_obj_per_supp = np.full(n_supports, np.inf, dtype=float)
    best_imp_per_supp = np.zeros(n_supports, dtype=float)
    for idx in range(len(U_grid)):
        sid = supp_id_arr[idx]
        if obj_grid[idx] < best_obj_per_supp[sid]:
            best_obj_per_supp[sid] = float(obj_grid[idx])
            best_u_per_supp[sid] = U_grid[idx]
            best_imp_per_supp[sid] = float(imp_grid[idx])

    # Continuous L-BFGS-B refinement on Top-5 singles + Top-12 multi/overall supports
    single_ids = sorted([i for i, s in enumerate(supports) if len(s) == 1], key=lambda i: best_obj_per_supp[i])[:5]
    overall_ids = list(np.argsort(best_obj_per_supp)[:14])
    refine_ids = list(dict.fromkeys(single_ids + overall_ids))

    for sid in refine_ids:
        supp = supports[sid]
        x0 = best_u_per_supp[sid, list(supp)].copy()
        sub_bnds = []
        for idx_j, j in enumerate(supp):
            lo, hi = bounds[j]
            if lo >= 0.0:
                sub_bnds.append((0.12, hi))
            elif hi <= 0.0:
                sub_bnds.append((lo, -0.12))
            else:
                # Preserve active sign for neuromodulators so L-BFGS-B avoids near-zero ghost terms
                sub_bnds.append((0.12, hi) if x0[idx_j] >= 0.0 else (lo, -0.12))

        def _sub_obj(x_sub: np.ndarray) -> float:
            u_full = np.zeros((1, n_ctrl), dtype=float)
            u_full[0, list(supp)] = x_sub
            _, d_n, _ = _eval_batch_raw(u_full)
            coh, _ = _score_cellgemma_coherence_batch(u_full, bank_mat, bank_names, profile_key)
            return float(d_n[0] + 0.032 * np.sum(x_sub ** 2) + 0.075 * (1.0 - coh[0] / 100.0))

        opt = minimize(_sub_obj, x0, method="L-BFGS-B", bounds=sub_bnds, options={"maxiter": 40, "ftol": 1e-6})
        if np.all(np.isfinite(opt.x)):
            u_cand = np.zeros(n_ctrl, dtype=float)
            u_cand[list(supp)] = opt.x
            best_u_per_supp[sid] = u_cand
            best_obj_per_supp[sid] = float(opt.fun)
            imp_c, _, _ = _eval_batch_raw(u_cand[None, :])
            best_imp_per_supp[sid] = float(imp_c[0])

    # Rank all 129 candidates: primarily highest model improvement with mild CellGemma tie-breaker
    coh_all, closest_all = _score_cellgemma_coherence_batch(best_u_per_supp, bank_mat, bank_names, profile_key)
    rank_score = best_imp_per_supp - 3.0 * np.sum(best_u_per_supp ** 2, axis=1) + 0.08 * coh_all
    order_all = list(np.argsort(-rank_score))

    single_ranked = [i for i in order_all if len(supports[i]) == 1]
    best_single_sid = single_ranked[0]
    top10_sids = order_all[:10]

    # Paired CRN evaluation across n_streams realistic EEG+posterior noise realizations
    if seed is None:
        fp_bytes = np.round(obs_vec, 4).tobytes() + profile_key.encode("utf-8")
        seed = int.from_bytes(hashlib.blake2b(fp_bytes, digest_size=4).digest(), "little")
    rng = np.random.default_rng(seed)

    obs_jit_scale = max(1.0, 0.25 * d0) * 0.14
    crn_obs = obs_vec[None, :] + rng.normal(0.0, obs_jit_scale * FEAT_SCALE[None, :], size=(n_streams, 6))
    crn_gb = np.clip(g_base[None, :] * np.exp(rng.normal(0.0, 0.09, size=(n_streams, 4))), 0.15, 2.50)
    crn_eff = np.clip(rng.normal(1.0, 0.14, size=(n_streams, n_ctrl)), 0.55, 1.45)

    # Precompute CRN basal features once
    crn_fb, crn_ei_b = _batch_eeg_features(crn_gb)
    crn_leb = np.log(np.maximum(crn_ei_b, 0.15))

    def _eval_crn_batch(U_cand: np.ndarray) -> np.ndarray:
        """Return `(len(U_cand), n_streams)` matrix of CRN verified percentage improvements."""
        M = U_cand.shape[0]
        # Build (M * n_streams, 9) tiled array alongside matching CRN stream baselines
        U_tiled = np.repeat(U_cand, n_streams, axis=0)
        eff_tiled = np.tile(crn_eff, (M, 1))
        gb_tiled = np.tile(crn_gb, (M, 1))
        fb_tiled = np.tile(crn_fb, (M, 1))
        leb_tiled = np.tile(crn_leb, M)
        obs_tiled = np.tile(crn_obs, (M, 1))

        g_post, al_sc, ga_sc, tau_sc = _controls_to_gains(U_tiled, gb_tiled, eff_gain=eff_tiled)
        f_post, ei_post = _batch_eeg_features(g_post, alpha_scale=al_sc, gamma_scale=ga_sc, tau_scale=tau_sc)
        pred_5 = obs_tiled[:, :5] + (f_post - fb_tiled)
        pred_ei = (obs_tiled[:, 5] + (np.log(np.maximum(ei_post, 0.12)) - leb_tiled))[:, None]
        pred_6 = np.hstack([pred_5, pred_ei])
        d_post = np.linalg.norm(pred_6 / FEAT_SCALE[None, :], axis=1)
        d0_tile = np.maximum(np.linalg.norm(obs_tiled / FEAT_SCALE[None, :], axis=1), 0.12)
        imp = 100.0 * (d0_tile - d_post) / d0_tile
        return imp.reshape(M, n_streams)

    eval_sids = list(dict.fromkeys([best_single_sid] + top10_sids))
    U_eval = best_u_per_supp[eval_sids]
    crn_mat = _eval_crn_batch(U_eval)  # (M, n_streams)

    boot_idx = rng.integers(0, n_streams, size=(n_boot, n_streams))

    def _build_record(sid: int, row_mat: np.ndarray, rank_val: Optional[int]) -> Dict[str, Any]:
        u_v = best_u_per_supp[sid]
        supp = supports[sid]
        mean_imp = float(np.mean(row_mat))
        boot_means = np.mean(row_mat[boot_idx], axis=1)
        ci_lo = float(min(mean_imp, np.percentile(boot_means, 2.5)))
        ci_hi = float(max(mean_imp, np.percentile(boot_means, 97.5)))
        pct_pos = float(100.0 * np.mean(row_mat > 0.0))
        stab_key, stab_en, stab_es = _classify_stability(mean_imp, ci_lo, pct_pos)

        hyp_en, interp_en = format_pharmacological_hypothesis(u_v, supp, lang="en")
        hyp_es, interp_es = format_pharmacological_hypothesis(u_v, supp, lang="es")

        genes_list: List[str] = []
        for j in supp:
            for g in str(PHARMACO_CATALOG[PHARMACO_ORDER[j]]["genes"]).split(","):
                gs = g.strip()
                if gs and gs not in genes_list:
                    genes_list.append(gs)

        return {
            "rank": int(rank_val) if rank_val is not None else None,
            "combination": format_combination_name(supp),
            "targets": [PHARMACO_ORDER[j] for j in supp],
            "n_targets": int(len(supp)),
            "u_values": {PHARMACO_ORDER[j]: round(float(u_v[j]), 4) for j in supp},
            "improvement_model": round(float(best_imp_per_supp[sid]), 2),
            "improvement_verified": round(mean_imp, 2),
            "ci_lo": round(ci_lo, 2),
            "ci_hi": round(ci_hi, 2),
            "pct_streams_improved": round(pct_pos, 1),
            "cellgemma_coherence_pct": round(float(coh_all[sid]), 1),
            "closest_cellgemma_signature": str(closest_all[sid]),
            "target_genes": ", ".join(genes_list[:6]),
            "stability_key": stab_key,
            "stability_en": stab_en,
            "stability_es": stab_es,
            "manual_equivalent_en": format_manual_equivalent(u_v, supp, lang="en"),
            "manual_equivalent_es": format_manual_equivalent(u_v, supp, lang="es"),
            "hypothesis_en": hyp_en,
            "hypothesis_es": hyp_es,
            "interpretation_en": interp_en,
            "interpretation_es": interp_es,
        }

    sid_to_row = {sid: crn_mat[idx] for idx, sid in enumerate(eval_sids)}
    best_single = _build_record(best_single_sid, sid_to_row[best_single_sid], rank_val=None)
    top10_unsorted = [_build_record(sid, sid_to_row[sid], rank_val=None) for sid in top10_sids]
    # Order Top-10 strictly by CRN-verified benefit
    top10 = sorted(top10_unsorted, key=lambda r: r["improvement_verified"], reverse=True)
    for r_i, item in enumerate(top10, start=1):
        item["rank"] = r_i

    best_combo = dict(top10[0])
    # Retrieve best_combo vector and stream row cleanly
    best_combo_sid = top10_sids[int(np.argmax([r["improvement_verified"] for r in top10_unsorted]))]
    best_combo_streams = sid_to_row[best_combo_sid]
    u_best_combo = best_u_per_supp[best_combo_sid]
    k_match = max(1, int(best_combo["n_targets"]))
    norm_match = max(0.25, float(np.linalg.norm(u_best_combo)))

    # NeuronAI-style Matched Random Control (N = n_random draws matching k & Euclidean L2 norm)
    U_rand = np.zeros((n_random, n_ctrl), dtype=float)
    for ri in range(n_random):
        chosen = rng.choice(n_ctrl, size=k_match, replace=False)
        vec = rng.normal(0.0, 1.0, size=k_match)
        vn = float(np.linalg.norm(vec))
        if vn < 1e-8:
            vec = np.ones(k_match)
            vn = float(np.linalg.norm(vec))
        vec = np.clip((vec / vn) * norm_match, -1.0, 1.0)
        U_rand[ri, chosen] = vec

    rand_crn_mat = _eval_crn_batch(U_rand)  # (n_random, n_streams)
    rand_means = np.mean(rand_crn_mat, axis=1)
    rand_mean_val = float(np.mean(rand_means))
    rand_ci_lo = float(np.percentile(rand_means, 2.5))
    rand_ci_hi = float(np.percentile(rand_means, 97.5))
    rand_pct_pos = float(100.0 * np.mean(rand_means > 0.0))
    p_vs_random = float((np.sum(rand_means >= best_combo["improvement_verified"]) + 1) / (n_random + 1))

    noise_floor_pct = round(max(1.5, float(np.std(best_combo_streams) / np.sqrt(n_streams) * 1.96)), 2)
    combo_beats_single = bool(
        best_combo["n_targets"] > 1
        and (best_combo["improvement_verified"] - best_single["improvement_verified"]) > noise_floor_pct
        and best_combo["ci_lo"] >= best_single["improvement_verified"] - 0.5 * noise_floor_pct
    )

    _, rand_stab_en, rand_stab_es = _classify_stability(rand_mean_val, rand_ci_lo, rand_pct_pos)
    random_control = {
        "name_en": f"Matched Random Control (N={n_random}, k={k_match}, ‖u‖={norm_match:.2f})",
        "name_es": f"Control Aleatorio Emparejado (N={n_random}, k={k_match}, ‖u‖={norm_match:.2f})",
        "matched_k": k_match,
        "matched_norm": round(norm_match, 3),
        "n_random": int(n_random),
        "improvement_verified": round(rand_mean_val, 2),
        "ci_lo": round(rand_ci_lo, 2),
        "ci_hi": round(rand_ci_hi, 2),
        "pct_streams_improved": round(rand_pct_pos, 1),
        "stability_en": rand_stab_en,
        "stability_es": rand_stab_es,
    }

    gain_vs_random = round(best_combo["improvement_verified"] - rand_mean_val, 2)

    return {
        "is_already_balanced": bool(is_already_balanced),
        "profile_key": profile_key,
        "d0": round(d0, 4),
        "n_combinations_evaluated": int(n_supports),
        "n_crn_streams": int(n_streams),
        "n_random_controls": int(n_random),
        "n_boot": int(n_boot),
        "noise_floor_pct": noise_floor_pct,
        "combo_beats_single": combo_beats_single,
        "p_vs_random": round(p_vs_random, 4),
        "gain_vs_random_pct": gain_vs_random,
        "best_single": best_single,
        "best_combo": best_combo,
        "random_control": random_control,
        "top10": top10,
        "screen_ai": [round(float(r["improvement_verified"]), 2) for r in top10],
        "screen_random": [round(float(v), 2) for v in rand_means[:80]],
        "disclaimer_en": (
            "Research-Only Hypothesis Generator (in silico): ranks candidate receptor/pathway combinations "
            "using CellGemma E4B transcriptomic priors and NeuronAI spectral inversion. Not clinical or prescription guidance."
        ),
        "disclaimer_es": (
            "Generador de Hipótesis Solo para Investigación (in silico): prioriza combinaciones candidatas "
            "combinando priors transcriptómicos de CellGemma E4B e inversión espectral NeuronAI. No es guía clínica ni terapéutica."
        ),
    }


# ---------------------------------------------------------------------------
# 6. Thread-Safe 300-DPI 2-Panel Diagnostic Figure Renderer
# ---------------------------------------------------------------------------
def render_pharmacology_figure_png(pharm_res: Mapping[str, Any], lang: str = "en") -> bytes:
    """
    Render NeuronAI-style 2-panel 300-DPI diagnostic PNG:
      Left:  Top-10 Candidates Forest Plot (Verified CRN % + 95% CI & Model marker)
      Right: CellGemma-Guided AI (Top 10) vs. Matched Random Control Distribution
    """
    is_es = str(lang).lower().startswith("es")
    top10: List[Dict[str, Any]] = list(pharm_res.get("top10", []))
    bs = pharm_res.get("best_single", {})
    rand_vals = np.asarray(pharm_res.get("screen_random", [0.0]), dtype=float)
    ai_vals = np.asarray(pharm_res.get("screen_ai", [0.0]), dtype=float)
    p_val = float(pharm_res.get("p_vs_random", 1.0))
    gain_rand = float(pharm_res.get("gain_vs_random_pct", 0.0))

    fig = Figure(figsize=(11.4, 4.9), dpi=300)
    canvas = FigureCanvasAgg(fig)
    ax1 = fig.add_subplot(1, 2, 1)
    ax2 = fig.add_subplot(1, 2, 2)

    # Panel A: Top-10 Forest Plot (bars bottom-to-top -> rank #1 at top)
    rev = list(reversed(top10))
    y_pos = np.arange(len(rev))
    means = np.array([float(r["improvement_verified"]) for r in rev], dtype=float)
    models = np.array([float(r["improvement_model"]) for r in rev], dtype=float)
    ci_lo = np.array([float(r["ci_lo"]) for r in rev], dtype=float)
    ci_hi = np.array([float(r["ci_hi"]) for r in rev], dtype=float)
    xerr = np.vstack([np.maximum(0.0, means - ci_lo), np.maximum(0.0, ci_hi - means)])

    color_map = {"high": "#1baf7a", "moderate": "#d97706", "uncertain": "#64748b", "none": "#cbd5e1"}
    bar_cols = [color_map.get(str(r.get("stability_key", "uncertain")), "#64748b") for r in rev]

    ax1.barh(y_pos, means, height=0.58, color=bar_cols, alpha=0.86, edgecolor="#0f172a", linewidth=0.4)
    ax1.errorbar(means, y_pos, xerr=xerr, fmt="none", ecolor="#0f172a", elinewidth=1.25, capsize=3, zorder=4)
    ax1.scatter(models, y_pos, marker="D", s=26, facecolor="#ffffff", edgecolor="#1d4e89", linewidth=1.2, zorder=5, label="Modelo MAP" if is_es else "Model Fit")
    ax1.axvline(0.0, color="#334155", ls="--", lw=1.0)

    ylabels = [f"#{r['rank']} {r['combination']}" for r in rev]
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(ylabels, fontsize=7.6)

    x_max_raw = float(max(np.max(ci_hi), np.max(models), 12.0))
    x_min_raw = float(min(np.min(ci_lo), -2.0))
    span = max(x_max_raw - x_min_raw, 10.0)
    ax1.set_xlim(x_min_raw - 0.04 * span, x_max_raw + 0.42 * span)

    for yi, r in zip(y_pos, rev):
        x_txt = max(float(r["ci_hi"]), float(r["improvement_model"])) + 0.02 * span
        ax1.text(
            x_txt,
            yi,
            f"{r['improvement_verified']:.1f}% [{r['ci_lo']:.1f}, {r['ci_hi']:.1f}] · CG {r['cellgemma_coherence_pct']:.0f}%",
            va="center",
            ha="left",
            fontsize=6.9,
            color="#1e293b",
        )

    ax1.set_xlabel(
        "Reducción Espectral y E/I Verificada (%, CRN e IC 95%)" if is_es else "Verified Homeostatic Reduction (%, CRN + 95% CI)",
        fontsize=8.6,
    )
    ax1.set_title(
        "Top 10 Candidatas (con IC 95%)" if is_es else "Top 10 Candidates (with 95% CI)",
        fontsize=9.8,
        fontweight="bold",
        color="#142841",
    )
    ax1.legend(loc="lower right", fontsize=7.4, frameon=True)

    # Panel B: CellGemma-Guided AI (Top 10) vs Matched Random Control (NeuronAI Protocol)
    rng_jit = np.random.default_rng(7)
    bp = ax2.boxplot(
        [rand_vals, ai_vals],
        tick_labels=[
            "Control Aleatorio\nEmparejado" if is_es else "Matched Random\nControl",
            "IA CellGemma +\nNeuronAI (Top 10)" if is_es else "CellGemma + NeuronAI\nAI (Top 10)",
        ],
        widths=0.42,
        patch_artist=True,
        showfliers=False,
    )
    for box, col in zip(bp["boxes"], ["#cbd5e1", "#bfdbfe"]):
        box.set_facecolor(col)
        box.set_edgecolor("#1e293b")
    for med in bp["medians"]:
        med.set_color("#0f172a")
        med.set_linewidth(1.8)

    jit_r = rng_jit.uniform(-0.11, 0.11, size=len(rand_vals))
    jit_a = rng_jit.uniform(-0.11, 0.11, size=len(ai_vals))
    ax2.scatter(1.0 + jit_r, rand_vals, color="#64748b", alpha=0.55, s=18, zorder=3)
    ax2.scatter(2.0 + jit_a, ai_vals, color="#1d4e89", alpha=0.88, s=26, zorder=4)

    if bs and "improvement_verified" in bs:
        bs_val = float(bs["improvement_verified"])
        ax2.axhline(bs_val, color="#eb6834", ls="--", lw=1.25, label=f"Mejor Individual (k=1): {bs_val:.1f}%" if is_es else f"Best Single (k=1): {bs_val:.1f}%")
    ax2.axhline(0.0, color="#334155", ls=":", lw=0.9)

    p_str = "< 0.004" if p_val <= 0.004 else f"= {p_val:.3f}"
    ann_txt = (
        f"Mejor Combo vs. Azar: {gain_rand:+.1f}%\np {p_str} (permutación)"
        if is_es
        else f"Best Combo vs. Random: {gain_rand:+.1f}%\np {p_str} (permutation)"
    )
    ax2.text(
        0.04,
        0.95,
        ann_txt,
        transform=ax2.transAxes,
        va="top",
        ha="left",
        fontsize=8.0,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#eef4fb", edgecolor="#1d4e89", alpha=0.95),
    )

    ax2.set_ylabel(
        "Reducción Homeostática (%)" if is_es else "Homeostatic Error Reduction (%)",
        fontsize=8.6,
    )
    ax2.set_title(
        "Cribado Guiado IA vs. Control Aleatorio" if is_es else "AI-Guided Screening vs. Matched Random Control",
        fontsize=9.8,
        fontweight="bold",
        color="#142841",
    )
    ax2.legend(loc="lower right", fontsize=7.5, frameon=True)

    for ax in (ax1, ax2):
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    fig.tight_layout(pad=1.5)
    buf = io.BytesIO()
    canvas.print_png(buf)
    return buf.getvalue()
