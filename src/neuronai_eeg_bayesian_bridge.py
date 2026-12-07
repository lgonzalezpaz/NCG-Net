#!/usr/bin/env python3
"""
NCG-Net / NeuronAI — Patient-Specific Bayesian EEG Spectral Inversion Bridge.

Couples slow molecular directional priors from CellGemma (Delta_theta_k in (-1, +1))
with fast patient-specific EEG spectral assimilation in NeuronAI:

    1. Directionally constrained synaptic/conductance update:
           g_k^post = g_k^basal * (1 + alpha_k * Delta_theta_k),   alpha_k >= 0

    2. Linearized Jansen-Rit / E-I cortical neural mass transfer function generating:
       - Continuous EEG power spectral density PSD(f) over 1-45 Hz
       - Relative band powers: theta (4-8 Hz), alpha (8-13 Hz), beta (13-30 Hz), gamma (30-45 Hz)
       - Aperiodic 1/f spectral exponent chi (sensitive to E/I balance; Gao et al. 2017)

    3. Bayesian MAP + Metropolis-Hastings MCMC posterior inference of individual
       scaling factors alpha_k >= 0 against a patient's observed EEG spectrum.

Copyright (c) 2026 Alvarado, Cardozo-Urdaneta, Lossada, Delgado, Quintero, González-Paz (CBM-IVIC).
Licensed under the Apache License, Version 2.0.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Mapping, Optional, Sequence, Tuple
import numpy as np
from scipy.optimize import minimize


# ---------------------------------------------------------------------------
# 1. Cortical E/I Neural Mass Spectral Forward Model (NeuronAI Spectral Core)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class BasalNeuralMassParams:
    """Basal Jansen-Rit / E-I cortical population gains & time constants."""
    H_e: float = 3.25      # Basal excitatory synaptic gain (mV, AMPA/NMDA)
    H_i: float = 22.0      # Basal inhibitory synaptic gain (mV, GABA_A/B)
    tau_e: float = 0.010   # Excitatory synaptic time constant (s, 10 ms)
    tau_i: float = 0.020   # Inhibitory synaptic time constant (s, 20 ms)
    C_conn: float = 135.0  # Local cortical connectivity constant
    noise_sd: float = 1.0  # Subcortical input drive amplitude


def compute_eeg_psd_and_features(
    g_post: Mapping[str, float],
    basal: BasalNeuralMassParams = BasalNeuralMassParams(),
    freqs: np.ndarray | None = None,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, float]]:
    """
    Compute analytical cortical EEG power spectral density PSD(f) from modulated
    excitatory/inhibitory gains g_post = {'NMDA', 'AMPA', 'GABA_A', 'GABA_B_K'}.

    The transfer function follows the linearized Jansen-Rit / E-I feedback loop
    with an explicit aperiodic 1/f background modulated by the E/I gain ratio.
    """
    if freqs is None:
        freqs = np.linspace(1.0, 45.0, 177)  # 0.25 Hz resolution
    w = 2.0 * np.pi * freqs

    # Effective excitatory & inhibitory gains and time constants
    h_e = basal.H_e * (0.55 * g_post["AMPA"] + 0.45 * g_post["NMDA"])
    h_i = basal.H_i * (0.65 * g_post["GABA_A"] + 0.35 * g_post["GABA_B_K"])
    # NMDA slows effective excitatory decay; GABA_B/K+ slows inhibitory decay
    a_e = 1.0 / (basal.tau_e * (0.75 + 0.25 * g_post["NMDA"]))
    b_i = 1.0 / (basal.tau_i * (0.75 + 0.25 * g_post["GABA_B_K"]))

    # Synaptic alpha-function transfer kernels in Laplace domain s = i*w
    s = 1j * w
    S_e = (h_e * a_e) / ((s + a_e) ** 2)
    S_i = (h_i * b_i) / ((s + b_i) ** 2)

    # Linearized closed-loop cortical pyramidal response (damped for guaranteed stability)
    c1, c2, c3, c4 = 1.0 * basal.C_conn, 0.8 * basal.C_conn, 0.25 * basal.C_conn, 0.25 * basal.C_conn
    sig_slope = 0.0045  # Linearized sigmoid slope at operating point
    loop_exc = (sig_slope ** 2) * c1 * c2 * (S_e ** 2)
    loop_inh = (sig_slope ** 2) * c3 * c4 * (S_e * S_i)
    denom = 1.0 - loop_exc + loop_inh
    # Prevent numerical resonance pole blow-up
    H_jr = S_e / (denom + 0.12)

    # E/I balance ratio modulates aperiodic 1/f exponent (higher E/I -> flatter 1/f, higher gamma)
    ei_ratio = (h_e / basal.H_e) / (h_i / basal.H_i + 1e-6)
    chi_aperiodic = float(np.clip(2.05 - 0.55 * np.log(ei_ratio + 1e-6), 0.8, 3.5))

    # Alpha peak (~10 Hz) + Gamma resonance (~38 Hz) modulated by GABA_A & NMDA
    alpha_bump = 1.8 * (g_post["GABA_A"] ** 0.4) * np.exp(-0.5 * ((freqs - 10.2) / 1.8) ** 2)
    gamma_bump = 0.45 * (g_post["NMDA"] ** 0.8) * (g_post["GABA_A"] ** 0.3) * np.exp(-0.5 * ((freqs - 37.5) / 5.5) ** 2)
    aperiodic_bg = (basal.noise_sd ** 2) / ((freqs + 1.5) ** chi_aperiodic)

    psd = (np.abs(H_jr) ** 2) * aperiodic_bg * (1.0 + alpha_bump + gamma_bump)
    psd = np.maximum(psd, 1e-12)

    # Extract standardized spectral features for Bayesian EEG likelihood
    def band_log_power(f_lo: float, f_hi: float) -> float:
        m = (freqs >= f_lo) & (freqs <= f_hi)
        return float(np.log10(np.trapezoid(psd[m], freqs[m]) + 1e-12))

    # Empirical log-log slope over 5-40 Hz (aperiodic 1/f exponent estimate)
    m_ap = (freqs >= 5.0) & (freqs <= 40.0)
    slope, _ = np.polyfit(np.log10(freqs[m_ap]), np.log10(psd[m_ap]), 1)

    features = {
        "log_theta": band_log_power(4.0, 8.0),
        "log_alpha": band_log_power(8.0, 13.0),
        "log_beta": band_log_power(13.0, 30.0),
        "log_gamma": band_log_power(30.0, 45.0),
        "aperiodic_1f_exp": float(-slope),
    }
    return freqs, psd, features


def compute_synaptic_ei_ratio(g_post: Mapping[str, float]) -> float:
    """Compute weighted Excitation/Inhibition synaptic gain ratio from post-modulation gains."""
    e_eff = 0.55 * float(g_post["AMPA"]) + 0.45 * float(g_post["NMDA"])
    i_eff = 0.65 * float(g_post["GABA_A"]) + 0.35 * float(g_post["GABA_B_K"])
    return float(e_eff / max(i_eff, 1e-6))


def classify_eeg_excitability_profile(
    chi_aperiodic: float,
    ei_ratio_ncgnet: float,
    has_paired_baseline: bool = False,
) -> Dict[str, object]:
    """Classify inferred E/I ratio and 1/f spectral slope into a descriptive excitability phenotype."""
    chi = float(chi_aperiodic)
    ei = float(ei_ratio_ncgnet)
    if has_paired_baseline:
        if ei > 1.15 or (chi < 1.20 and ei >= 0.95):
            key = "hyper"
        elif ei < 0.85 or (chi > 2.15 and ei <= 1.05):
            key = "hypo"
        else:
            key = "balanced"
    else:
        if chi < 1.20 or (ei > 1.15 and chi <= 1.50):
            key = "hyper"
        elif chi > 2.15 or (ei < 0.85 and chi >= 1.90):
            key = "hypo"
        else:
            key = "balanced"

    meta = {
        "hyper": {
            "label_en": "Hyper-excitable",
            "label_es": "Hiper-excitable",
            "hint_en": "Explore inhibitory priors (e.g., cTBS / GABA)",
            "hint_es": "Explorar priors inhibitorios (p. ej., cTBS / GABA)",
            "color": "#dc2626",
        },
        "balanced": {
            "label_en": "Balanced",
            "label_es": "Balanceado",
            "hint_en": "Near-normative E/I (compare iTBS vs. cTBS)",
            "hint_es": "Balance E/I normativo (comparar iTBS vs. cTBS)",
            "color": "#1baf7a",
        },
        "hypo": {
            "label_en": "Hypo-excitable",
            "label_es": "Hipo-excitable",
            "hint_en": "Explore excitatory priors (e.g., iTBS 100–110% RMT)",
            "hint_es": "Explorar priors excitatorios (p. ej., iTBS 100–110% RMT)",
            "color": "#2563eb",
        },
    }[key]

    return {
        "profile_key": key,
        "ei_ratio_ncgnet": round(ei, 4),
        "chi_aperiodic": round(chi, 4),
        "has_paired_baseline": bool(has_paired_baseline),
        **meta,
    }


def map_eeg_profile_to_hh_preset(
    g_ncgnet: Mapping[str, float],
    spectral_profile: Mapping[str, object],
) -> Dict[str, object]:
    """
    Map inferred cortical synaptic gains (AMPA, NMDA, GABA_A, GABA_B_K) and E/I profile
    from Step 2 into biophysically grounded Human L2/3 Pyramidal HH+Ca2+ fold multipliers
    plus a candidate rebalancing counter-modulation preset for Step 3 exploration.

    Integrates both paired synaptic posterior gains and the 1/f aperiodic spectral exponent
    (chi) so single-EEG / unpaired recordings with clear spectral slowing or flattening
    project onto realistic depolarizing/inhibitory cellular shifts.
    """
    g_ampa = float(g_ncgnet["AMPA"])
    g_nmda = float(g_ncgnet["NMDA"])
    g_gabaa = float(g_ncgnet["GABA_A"])
    g_gababk = float(g_ncgnet["GABA_B_K"])

    e_syn = 0.55 * g_ampa + 0.45 * g_nmda
    i_syn = 0.65 * g_gabaa + 0.35 * g_gababk
    ei_syn = float(e_syn / max(i_syn, 1e-6))

    pkey = str(spectral_profile.get("profile_key", "balanced"))
    chi = float(spectral_profile.get("chi_aperiodic", 1.65))
    has_paired = bool(spectral_profile.get("has_paired_baseline", False))

    if chi < 1.20:
        ei_chi = float(np.clip(1.18 + 0.18 * (1.20 - chi), 1.18, 1.42))
    elif chi > 2.15:
        ei_chi = float(np.clip(0.82 - 0.16 * (chi - 2.15), 0.64, 0.82))
    else:
        ei_chi = float(np.clip(1.0 + 0.10 * (1.675 - chi) / 0.475, 0.90, 1.10))

    if pkey == "hypo":
        if has_paired and ei_syn < 0.88:
            e_eff, i_eff, g_bk_eff, g_nm_eff, g_am_eff, ei_eff = (
                e_syn,
                i_syn,
                g_gababk,
                g_nmda,
                g_ampa,
                ei_syn,
            )
        else:
            ei_eff = min(ei_syn, ei_chi)
            e_eff = min(e_syn, float(np.sqrt(ei_eff)))
            i_eff = max(i_syn, float(1.0 / np.sqrt(ei_eff)))
            g_bk_eff = max(g_gababk, 1.0 + 1.25 * (i_eff - 1.0))
            g_nm_eff = min(g_nmda, e_eff)
            g_am_eff = min(g_ampa, e_eff)
    elif pkey == "hyper":
        if has_paired and ei_syn > 1.12:
            ei_eff = 0.65 * ei_syn + 0.35 * max(ei_syn, ei_chi) if chi < 1.20 else ei_syn
            scale = float(np.sqrt(ei_eff / max(ei_syn, 1e-6)))
            e_eff = e_syn * scale
            i_eff = i_syn / scale
            g_bk_eff = g_gababk / scale
            g_nm_eff = g_nmda * scale
            g_am_eff = g_ampa * scale
        else:
            ei_eff = max(ei_syn, ei_chi)
            e_eff = max(e_syn, float(np.sqrt(ei_eff)))
            i_eff = min(i_syn, float(1.0 / np.sqrt(ei_eff)))
            g_bk_eff = min(g_gababk, 1.0 - 1.15 * (1.0 - i_eff))
            g_nm_eff = max(g_nmda, e_eff)
            g_am_eff = max(g_ampa, e_eff)
    else:
        damp = 1.0 if has_paired else 0.45
        e_eff = 1.0 + damp * (e_syn - 1.0)
        i_eff = 1.0 + damp * (i_syn - 1.0)
        g_bk_eff = 1.0 + damp * (g_gababk - 1.0)
        g_nm_eff = 1.0 + damp * (g_nmda - 1.0)
        g_am_eff = 1.0 + damp * (g_ampa - 1.0)
        ei_eff = float(e_eff / max(i_eff, 1e-6))

    def _q05(val: float, lo: float, hi: float) -> float:
        return round(round(float(np.clip(val, lo, hi)) / 0.05) * 0.05, 2)

    g_na_fold = _q05(1.0 + 0.55 * (e_eff - 1.0) - 0.25 * (i_eff - 1.0), 0.50, 1.80)
    g_kd_fold = _q05(1.0 + 0.35 * (i_eff - 1.0), 0.50, 1.90)
    g_m_fold = _q05(g_bk_eff / max(e_eff, 0.65), 0.35, 2.20)
    g_h_fold = _q05(1.0 + 0.25 * (g_nm_eff - 1.0), 0.50, 2.00)
    g_ca_fold = _q05(0.55 * g_nm_eff + 0.45 * g_am_eff, 0.40, 2.00)
    i_inj_pa = float(np.clip(round(120.0 * ei_eff / 10.0) * 10.0, 60.0, 220.0))

    if pkey == "hypo":
        i_inj_pa = min(i_inj_pa, 100.0)
        g_m_fold = max(g_m_fold, 1.25)
        g_na_fold = min(g_na_fold, 0.95)
    elif pkey == "hyper":
        i_inj_pa = max(i_inj_pa, 140.0)
        g_m_fold = min(g_m_fold, 0.85)
        g_na_fold = max(g_na_fold, 1.10)

    if pkey == "balanced":
        counter_cfg = {
            "archetype_key": "human_l23",
            "i_inj_pa": 120.0,
            "g_na_fold": 1.00,
            "g_kd_fold": 1.00,
            "g_m_fold": 1.00,
            "g_h_fold": 1.00,
            "g_ca_fold": 1.00,
        }
        ctype_en = "Basal Equilibrium Verification (No Unidirectional Shift)"
        ctype_es = "Verificación de Equilibrio Basal (Sin Empuje Unidireccional)"
    elif pkey == "hypo":
        res_g = 0.14
        counter_cfg = {
            "archetype_key": "human_l23",
            "i_inj_pa": 120.0,
            "g_na_fold": 1.00,
            "g_kd_fold": _q05(1.0 + res_g * (g_kd_fold - 1.0), 0.50, 1.90),
            "g_m_fold": max(1.05, min(1.05, _q05(1.0 + res_g * (g_m_fold - 1.0), 1.05, 1.10))),
            "g_h_fold": _q05(1.0 + res_g * (g_h_fold - 1.0), 0.50, 2.00),
            "g_ca_fold": _q05(1.0 + res_g * (g_ca_fold - 1.0), 0.40, 2.00),
        }
        ctype_en = "Excitatory Counter-Modulation (iTBS / AMPA-Na-like)"
        ctype_es = "Contra-Modulación Excitatoria (tipo iTBS / AMPA-Na)"
    else:
        res_g = 0.18
        c_na = (
            max(1.05, _q05(1.0 + res_g * (g_na_fold - 1.0), 1.05, 1.15))
            if g_na_fold >= 1.10
            else _q05(1.0 + res_g * (g_na_fold - 1.0), 0.50, 1.80)
        )
        c_m = min(0.95, _q05(1.0 + res_g * (g_m_fold - 1.0), 0.85, 0.95))
        counter_cfg = {
            "archetype_key": "human_l23",
            "i_inj_pa": 120.0,
            "g_na_fold": c_na,
            "g_kd_fold": _q05(1.0 + res_g * (g_kd_fold - 1.0), 0.50, 1.90),
            "g_m_fold": c_m,
            "g_h_fold": _q05(1.0 + res_g * (g_h_fold - 1.0), 0.50, 2.00),
            "g_ca_fold": _q05(1.0 + res_g * (g_ca_fold - 1.0), 0.40, 2.00),
        }
        ctype_en = "Inhibitory Counter-Modulation (cTBS / GABA-like)"
        ctype_es = "Contra-Modulación Inhibitoria (tipo cTBS / GABA)"

    cdelta_en = (
        f"ΔI_inj={counter_cfg['i_inj_pa'] - i_inj_pa:+.0f} pA, "
        f"Δg_M={counter_cfg['g_m_fold'] - g_m_fold:+.2f}×, "
        f"Δg_Na={counter_cfg['g_na_fold'] - g_na_fold:+.2f}×, "
        f"Δg_Kd={counter_cfg['g_kd_fold'] - g_kd_fold:+.2f}×"
    )
    cdelta_es = cdelta_en

    if pkey == "hypo":
        rat_en = (
            f"Hypo-excitable EEG shift (chi={chi:.2f}, E/I={ei_syn:.2f}, E/I_eff={ei_eff:.2f}; "
            f"GABA_B/K={g_gababk:.2f}, AMPA={g_ampa:.2f}) maps onto elevated slow inhibitory braking "
            f"(g_M={g_m_fold:.2f}x, g_Kd={g_kd_fold:.2f}x) and reduced synaptic depolarizing drive (I_inj={i_inj_pa:.0f} pA)."
        )
        rat_es = (
            f"El perfil hipo-excitable del EEG (chi={chi:.2f}, E/I={ei_syn:.2f}, E/I_ef={ei_eff:.2f}; "
            f"GABA_B/K={g_gababk:.2f}, AMPA={g_ampa:.2f}) se traduce en mayor freno inhibitorio lento "
            f"(g_M={g_m_fold:.2f}x, g_Kd={g_kd_fold:.2f}x) y menor corriente excitatoria (I_inj={i_inj_pa:.0f} pA)."
        )
        act_en = "Observe suppressed firing / higher rheobase vs. gray basal trace; click Counter-Modulation to test excitatory homeostatic recovery."
        act_es = "Observa la caída de espigas y aumento de reobase frente al trazo basal gris; pulsa Contra-Modulación Excitatoria para comprobar recuperación del disparo."
    elif pkey == "hyper":
        rat_en = (
            f"Hyper-excitable EEG shift (chi={chi:.2f}, E/I={ei_syn:.2f}, E/I_eff={ei_eff:.2f}; "
            f"AMPA={g_ampa:.2f}, NMDA={g_nmda:.2f}) maps onto elevated depolarizing drive "
            f"(I_inj={i_inj_pa:.0f} pA, g_Na={g_na_fold:.2f}x, g_Ca={g_ca_fold:.2f}x) and attenuated K+ adaptation (g_M={g_m_fold:.2f}x)."
        )
        rat_es = (
            f"El perfil hiper-excitable del EEG (chi={chi:.2f}, E/I={ei_syn:.2f}, E/I_ef={ei_eff:.2f}; "
            f"AMPA={g_ampa:.2f}, NMDA={g_nmda:.2f}) se traduce en mayor empuje despolarizante "
            f"(I_inj={i_inj_pa:.0f} pA, g_Na={g_na_fold:.2f}x, g_Ca={g_ca_fold:.2f}x) y menor freno M (g_M={g_m_fold:.2f}x)."
        )
        act_en = "Observe accelerated spiking / lower rheobase vs. gray basal trace; click Counter-Modulation to test inhibitory homeostatic stabilization."
        act_es = "Observa la aceleración del disparo y menor reobase frente al basal gris; pulsa Contra-Modulación Inhibitoria para verificar estabilización homeostática."
    else:
        rat_en = (
            f"Balanced EEG profile (chi={chi:.2f}, E/I={ei_syn:.2f}, E/I_eff={ei_eff:.2f}; "
            f"AMPA={g_ampa:.2f}, GABA_A={g_gabaa:.2f}) keeps L2/3 pyramidal conductances near basal 1.00x equilibrium "
            f"(I_inj={i_inj_pa:.0f} pA, g_Na={g_na_fold:.2f}x, g_M={g_m_fold:.2f}x)."
        )
        rat_es = (
            f"El perfil balanceado del EEG (chi={chi:.2f}, E/I={ei_syn:.2f}, E/I_ef={ei_eff:.2f}; "
            f"AMPA={g_ampa:.2f}, GABA_A={g_gabaa:.2f}) mantiene a la neurona piramidal L2/3 cerca de su equilibrio basal 1.00x "
            f"(I_inj={i_inj_pa:.0f} pA, g_Na={g_na_fold:.2f}x, g_M={g_m_fold:.2f}x)."
        )
        act_en = "Verify near-overlap with the gray basal trace; you can now explore bidirectional sensitivity across Human L2/3, Fast-Spiking Pvalb, or Sst subtypes."
        act_es = "Verifica la estabilidad frente a la curva basal gris; en estados balanceados puedes explorar sensibilidad bidireccional o comparar subtipos Pvalb / Sst / L2/3."

    return {
        "archetype_key": "human_l23",
        "i_inj_pa": i_inj_pa,
        "g_na_fold": g_na_fold,
        "g_kd_fold": g_kd_fold,
        "g_m_fold": g_m_fold,
        "g_h_fold": g_h_fold,
        "g_ca_fold": g_ca_fold,
        "profile_key": pkey,
        "ei_ratio_ncgnet": round(ei_syn, 4),
        "ei_effective": round(ei_eff, 4),
        "counter_modulation": counter_cfg,
        "counter_type_en": ctype_en,
        "counter_type_es": ctype_es,
        "counter_delta_en": cdelta_en,
        "counter_delta_es": cdelta_es,
        "rationale_en": rat_en,
        "rationale_es": rat_es,
        "next_action_en": act_en,
        "next_action_es": act_es,
    }


def compute_hh_homeostatic_metrics(
    traits_cur: Sequence[float],
    spikes_cur: int,
    traits_basal: Sequence[float],
    spikes_basal: int,
    traits_eeg: Optional[Sequence[float]] = None,
    spikes_eeg: Optional[int] = None,
) -> Dict[str, object]:
    """
    Compute cellular homeostatic alignment (%) to Basal reference and net modulation
    benefit (%) relative to the Step 2 EEG-inferred cellular state.
    """
    tb = np.asarray(traits_basal, dtype=float)

    def _dist(tr: Sequence[float], sp: int) -> float:
        d_tr = (np.asarray(tr, dtype=float) - tb) / np.maximum(np.abs(tb), 0.1)
        d_sp = (float(sp) - float(spikes_basal)) / max(float(spikes_basal), 1.0)
        return float(np.sqrt((float(np.sum(d_tr ** 2)) + d_sp ** 2) / 7.0))

    dist_cur = _dist(traits_cur, spikes_cur)
    alignment_pct = round(float(100.0 * np.exp(-2.2 * dist_cur)), 1)

    eeg_alignment_pct: Optional[float] = None
    delta_alignment_pct: Optional[float] = None
    recovery_benefit_pct: Optional[float] = None

    if traits_eeg is not None and spikes_eeg is not None:
        dist_eeg = _dist(traits_eeg, spikes_eeg)
        eeg_alignment_pct = round(float(100.0 * np.exp(-2.2 * dist_eeg)), 1)
        delta_alignment_pct = round(alignment_pct - eeg_alignment_pct, 1)
        recovery_benefit_pct = (
            round(float(np.clip(100.0 * (dist_eeg - dist_cur) / dist_eeg, -200.0, 100.0)), 1)
            if dist_eeg > 0.02
            else 0.0
        )
        if dist_eeg <= 0.02:
            if alignment_pct >= 90.0:
                s_key, s_en, s_es = "restored", "Already Near Basal Equilibrium", "EEG ya en Equilibrio Basal"
            else:
                s_key, s_en, s_es = "worsened", "Shifted Away From Balanced EEG", "Desplazado desde Estado Basal"
        elif alignment_pct >= 80.0 and recovery_benefit_pct >= 45.0:
            s_key, s_en, s_es = "restored", "Homeostatic Balance Restored", "Equilibrio Homeostático Restaurado"
        elif recovery_benefit_pct > 5.0:
            s_key, s_en, s_es = "improved", "Partial Shift Toward Basal", "Mejora Parcial hacia Basal"
        elif recovery_benefit_pct >= -5.0:
            s_key, s_en, s_es = "baseline_eeg", "Untreated EEG State (No Counter-Shift)", "Estado EEG Sin Contra-Modulación"
        else:
            s_key, s_en, s_es = "worsened", "Shifted Further From Basal", "Alejado del Equilibrio Basal"
    else:
        if alignment_pct >= 80.0:
            s_key, s_en, s_es = "restored", "Near Basal Equilibrium", "Cerca del Equilibrio Basal"
        elif alignment_pct >= 60.0:
            s_key, s_en, s_es = "improved", "Moderately Shifted vs. Basal", "Desplazamiento Moderado vs. Basal"
        else:
            s_key, s_en, s_es = "baseline_eeg", "Strongly Shifted vs. Basal", "Desviación Fuerte vs. Basal"

    return {
        "alignment_pct": alignment_pct,
        "eeg_alignment_pct": eeg_alignment_pct,
        "delta_alignment_pct": delta_alignment_pct,
        "recovery_benefit_pct": recovery_benefit_pct,
        "spikes_cur": int(spikes_cur),
        "spikes_basal": int(spikes_basal),
        "spikes_eeg": int(spikes_eeg) if spikes_eeg is not None else None,
        "status_key": s_key,
        "status_en": s_en,
        "status_es": s_es,
    }


def build_experimental_stimulation_guide(
    hh_bridge_preset: Mapping[str, object],
    spectral_profile: Mapping[str, object],
    candidate_electrodes: Optional[Mapping[str, object]] = None,
) -> Dict[str, object]:
    """
    Build a literature-grounded transcranial stimulation hypothesis guide translating
    Step 2/3 E/I direction, relative current shift (Delta I_inj), conductance shifts,
    and candidate scalp hotspot into canonical peer-reviewed TMS / tDCS research protocols.

    Strictly a research-only hypothesis generator — NOT prospectively validated in human
    closed-loop interventional trials and NOT a clinical dosing prescription.
    """
    pkey = str(spectral_profile.get("profile_key", hh_bridge_preset.get("profile_key", "balanced")))
    counter_cfg = hh_bridge_preset.get("counter_modulation", {}) or {}
    if not isinstance(counter_cfg, Mapping):
        counter_cfg = {}

    delta_i = round(float(counter_cfg.get("i_inj_pa", 120.0)) - float(hh_bridge_preset.get("i_inj_pa", 120.0)), 1)
    delta_gm = round(float(counter_cfg.get("g_m_fold", 1.0)) - float(hh_bridge_preset.get("g_m_fold", 1.0)), 2)
    delta_gna = round(float(counter_cfg.get("g_na_fold", 1.0)) - float(hh_bridge_preset.get("g_na_fold", 1.0)), 2)

    if pkey == "balanced":
        sev_key = "balanced"
        sev_en = "Balanced / Control (no unidirectional shift)"
        sev_es = "Equilibrio / Control (sin desviación unidireccional)"
    elif abs(delta_i) <= 20.0:
        sev_key = "mild"
        sev_en = "Mild shift (conservative starting parameters)"
        sev_es = "Desviación leve (iniciar con parámetros conservadores)"
    elif abs(delta_i) <= 40.0:
        sev_key = "moderate"
        sev_en = "Moderate shift (standard canonical literature parameters)"
        sev_es = "Desviación moderada (parámetros estándar de literatura)"
    else:
        sev_key = "marked"
        sev_en = "Marked shift (standard protocol; never exceed IFCN safety limits)"
        sev_es = "Desviación marcada (protocolo estándar; no exceder límites de seguridad IFCN)"

    hs = candidate_electrodes.get("primary_hotspot") if isinstance(candidate_electrodes, Mapping) else None
    if isinstance(hs, Mapping):
        hs_elec = str(hs.get("electrode", "Cz"))
        hs_reg_en = str(hs.get("region_en", "Top candidate cortical sensor"))
        hs_reg_es = str(hs.get("region_es", "Sensor cortical candidato"))
    else:
        hs_elec = "Cz"
        hs_reg_en = "Top candidate 10-20 sensor"
        hs_reg_es = "Sensor 10-20 candidato"

    if pkey == "hyper":
        dir_en = "Inhibitory / LTD-like Counter-Modulation Hypothesis"
        dir_es = "Hipótesis de Contra-Modulación Inhibitoria (tipo LTD / GABA)"
        protocols = [
            {
                "modality_en": "cTBS (TMS)",
                "modality_es": "cTBS (TMS continua)",
                "params_en": f"Target {hs_elec} ({hs_reg_en}): 3-pulse 50 Hz bursts repeated at 5 Hz continuously for 40 s (600 pulses) at 80% AMT (or 70–80% RMT).",
                "params_es": f"Dianar {hs_elec} ({hs_reg_es}): ráfagas de 3 pulsos a 50 Hz repetidas a 5 Hz sin pausas durante 40 s (600 pulsos) al 80% AMT (o 70–80% RMT).",
                "analogy_en": f"Induces GABAergic LTD-like suppression matching Δg_M={delta_gm:+.2f}× braking and lower excitability (Δg_Na={delta_gna:+.2f}×).",
                "analogy_es": f"Induce supresión tipo LTD mediada por GABA coherente con el freno Δg_M={delta_gm:+.2f}× y menor disparo (Δg_Na={delta_gna:+.2f}×).",
                "reference": "Huang et al., Neuron 45(2):201–206 (2005) [DOI: 10.1016/j.neuron.2004.12.033]; Rossi et al., Clin Neurophysiol 132(2):269–306 (2021) [DOI: 10.1016/j.clinph.2020.10.003]",
            },
            {
                "modality_en": "rTMS 1 Hz (TMS)",
                "modality_es": "rTMS 1 Hz (TMS baja frecuencia)",
                "params_en": f"Target {hs_elec} ({hs_reg_en}): Continuous 1 Hz single-pulse train (900–1200 pulses over 15–20 min) at 90–100% RMT.",
                "params_es": f"Dianar {hs_elec} ({hs_reg_es}): Tren continuo de 1 Hz (900–1200 pulsos en 15–20 min) al 90–100% RMT.",
                "analogy_en": "Gradually attenuates hyper-excitable cortical pyramidal output and elevated beta/gamma drive toward E/I homeostasis.",
                "analogy_es": "Atenúa de forma gradual la hiper-excitabilidad piramidal cortical y el exceso beta/gamma hacia el equilibrio E/I.",
                "reference": "Chen et al., Neurology 48(5):1398–1403 (1997) [DOI: 10.1212/wnl.48.5.1398]; Rossi et al., Clin Neurophysiol 132(2):269–306 (2021) [DOI: 10.1016/j.clinph.2020.10.003]",
            },
            {
                "modality_en": "Cathodal tDCS (tES)",
                "modality_es": "tDCS Catódica (tES)",
                "params_en": f"Cathode (−) over {hs_elec} (or HD-tDCS 4×1 center), return anode (+) contralateral; 1.0–1.5 mA (max 2.0 mA) for 15–20 min (30 s fade-in/out).",
                "params_es": f"Cátodo (−) sobre {hs_elec} (o centro HD-tDCS 4×1), ánodo (+) de retorno contralateral; 1.0–1.5 mA (máx. 2.0 mA) durante 15–20 min (rampas 30 s).",
                "analogy_en": f"Subthreshold somatic hyperpolarization of L2/3 pyramidal neurons — direct physical analog of negative ΔI_inj={delta_i:+.0f} pA.",
                "analogy_es": f"Hiperpolarización somática subumbral de piramidales L2/3 — análogo físico directo de ΔI_inj={delta_i:+.0f} pA.",
                "reference": "Nitsche & Paulus, J Physiol 527(3):633–639 (2000) [DOI: 10.1111/j.1469-7793.2000.t01-1-00633.x]; Antal et al., Clin Neurophysiol 128(9):1774–1809 (2017) [DOI: 10.1016/j.clinph.2017.06.001]",
            },
        ]
    elif pkey == "hypo":
        dir_en = "Excitatory / LTP-like Counter-Modulation Hypothesis"
        dir_es = "Hipótesis de Contra-Modulación Excitatoria (tipo LTP / AMPA-NMDA)"
        protocols = [
            {
                "modality_en": "iTBS (TMS)",
                "modality_es": "iTBS (TMS intermitente)",
                "params_en": f"Target {hs_elec} ({hs_reg_en}): 2 s trains (3-pulse 50 Hz bursts @ 5 Hz) every 10 s for ~190 s (600 pulses) at 80% AMT (or 80–110% RMT in research; avoid uncalibrated 120% RMT extrapolation).",
                "params_es": f"Dianar {hs_elec} ({hs_reg_es}): trenes de 2 s (50 Hz @ 5 Hz) cada 10 s durante ~190 s (600 pulsos) al 80% AMT (u 80–110% RMT en investigación; evitar extrapolación >110% RMT sin calibrar).",
                "analogy_en": f"LTP-like NMDA/AMPA facilitation counteracting slow-wave suppression and elevated g_M braking (Δg_M={delta_gm:+.2f}×).",
                "analogy_es": f"Facilitación tipo LTP (NMDA/AMPA) que contrarresta la supresión lenta y el exceso de freno M (Δg_M={delta_gm:+.2f}×).",
                "reference": "Huang et al., Neuron 45(2):201–206 (2005) [DOI: 10.1016/j.neuron.2004.12.033]; Rossi et al., Clin Neurophysiol 132(2):269–306 (2021) [DOI: 10.1016/j.clinph.2020.10.003]",
            },
            {
                "modality_en": "rTMS 10 Hz (TMS)",
                "modality_es": "rTMS 10 Hz (TMS alta frecuencia)",
                "params_en": f"Target {hs_elec} ({hs_reg_en}): 4 s trains at 10 Hz with safety inter-train intervals (e.g., 26 s OFF), 1500–3000 pulses at 100–110% RMT.",
                "params_es": f"Dianar {hs_elec} ({hs_reg_es}): trenes de 4 s a 10 Hz con pausas de seguridad (p. ej. 26 s OFF), 1500–3000 pulsos al 100–110% RMT.",
                "analogy_en": f"Facilitates depolarizing cortical drive (ΔI_inj={delta_i:+.0f} pA, Δg_Na={delta_gna:+.2f}×) and restores pyramidal spiking.",
                "analogy_es": f"Facilita el empuje despolarizante cortical (ΔI_inj={delta_i:+.0f} pA, Δg_Na={delta_gna:+.2f}×) y recupera el disparo piramidal.",
                "reference": "Pascual-Leone et al., Brain 117(4):847–858 (1994) [DOI: 10.1093/brain/117.4.847]; Rossi et al., Clin Neurophysiol 132(2):269–306 (2021) [DOI: 10.1016/j.clinph.2020.10.003]",
            },
            {
                "modality_en": "Anodal tDCS (tES)",
                "modality_es": "tDCS Anódica (tES)",
                "params_en": f"Anode (+) over {hs_elec} (or HD-tDCS 4×1 center), return cathode (−) contralateral; 1.0–2.0 mA for 15–20 min (30 s fade-in/out).",
                "params_es": f"Ánodo (+) sobre {hs_elec} (o centro HD-tDCS 4×1), cátodo (−) de retorno contralateral; 1.0–2.0 mA durante 15–20 min (rampas 30 s).",
                "analogy_en": f"Subthreshold somatic depolarization of L2/3 pyramidal neurons — direct physical analog of positive ΔI_inj={delta_i:+.0f} pA.",
                "analogy_es": f"Despolarización somática subumbral de piramidales L2/3 — análogo físico directo de ΔI_inj={delta_i:+.0f} pA.",
                "reference": "Nitsche & Paulus, J Physiol 527(3):633–639 (2000) [DOI: 10.1111/j.1469-7793.2000.t01-1-00633.x]; Antal et al., Clin Neurophysiol 128(9):1774–1809 (2017) [DOI: 10.1016/j.clinph.2017.06.001]",
            },
        ]
    else:
        dir_en = "Equilibrium Preserved (No Unidirectional Push Suggested)"
        dir_es = "Equilibrio Conservado (Sin Empuje Unidireccional Sugerido)"
        protocols = [
            {
                "modality_en": "Sham / Baseline Control",
                "modality_es": "Control / Sham en Equilibrio",
                "params_en": f"E/I and 1/f chi at {hs_elec} lie near normative balance; use as baseline reference or sham comparator arm without unidirectional drive.",
                "params_es": f"El balance E/I y la pendiente 1/f chi en {hs_elec} están cerca del equilibrio normativo; usar como control basal o brazo sham sin empuje unidireccional.",
                "analogy_en": "Basal cellular conductances are already near 1.00× equilibrium (Net Benefit = 0% by design).",
                "analogy_es": "Las conductancias basales ya se encuentran cerca de 1.00× (Beneficio Neto = 0% por diseño).",
                "reference": "Gao, Peterson & Voytek, NeuroImage 158:70–78 (2017) [DOI: 10.1016/j.neuroimage.2017.06.078]",
            },
            {
                "modality_en": "Bidirectional Probe (iTBS vs. cTBS)",
                "modality_es": "Sonda Bidireccional (iTBS vs. cTBS)",
                "params_en": f"Optional crossover exploration at {hs_elec}: compare canonical iTBS vs. cTBS (600 pulses @ 80% AMT) in Step 2 priors.",
                "params_es": f"Exploración cruzada opcional en {hs_elec}: comparar iTBS vs. cTBS canónicos (600 pulsos al 80% AMT) en los priors del Paso 2.",
                "analogy_en": "Quantifies individual excitability responsiveness rather than correcting an existing deficit.",
                "analogy_es": "Permite medir sensibilidad bidireccional del sujeto en lugar de corregir un déficit previo.",
                "reference": "Huang et al., Neuron 45(2):201–206 (2005) [DOI: 10.1016/j.neuron.2004.12.033]; Rossi et al., Clin Neurophysiol 132(2):269–306 (2021) [DOI: 10.1016/j.clinph.2020.10.003]",
            },
            {
                "modality_en": "Closed-Loop Pre/Post Paired Check",
                "modality_es": "Verificación Pareada Pre/Post",
                "params_en": "If studying a neuromodulatory challenge, load Post-EEG as Target and Pre-EEG as Paired Baseline in Step 1.",
                "params_es": "Si evalúas una intervención experimental, carga el EEG Post como objetivo y el EEG Pre como Línea Base Pareada en el Paso 1.",
                "analogy_en": "Verifies empirically whether cortical E/I balance remained preserved or shifted under the intervention.",
                "analogy_es": "Comprueba empíricamente si el balance E/I cortical se conservó o se desplazó tras el protocolo.",
                "reference": "NCG-Net Phase 2 Paired EEG Validation (ds005620 / ds005779); Gao et al., NeuroImage 2017 [DOI: 10.1016/j.neuroimage.2017.06.078]",
            },
        ]

    return {
        "profile_key": pkey,
        "severity_key": sev_key,
        "severity_en": sev_en,
        "severity_es": sev_es,
        "delta_i_inj_pa": delta_i,
        "delta_g_m_fold": delta_gm,
        "delta_g_na_fold": delta_gna,
        "direction_en": dir_en,
        "direction_es": dir_es,
        "hotspot_electrode": hs_elec,
        "hotspot_region_en": hs_reg_en,
        "hotspot_region_es": hs_reg_es,
        "protocols": protocols,
        "validation_scope_en": (
            "RESEARCH-ONLY HYPOTHESIS GENERATOR — NOT prospectively validated in human interventional trials and NOT a clinical dosing prescription. "
            "Protocol templates reflect peer-reviewed canonical TMS/tDCS literature + IFCN safety consensus combined with NCG-Net Phase 2 retrospective EEG validation "
            "(ds005620, ds005779 110% RMT). Physical dosing always requires individual RMT/AMT thresholding, MRI neuronavigation / E-field modeling, and ethics governance."
        ),
        "validation_scope_es": (
            "GENERADOR DE HIPÓTESIS SOLO PARA INVESTIGACIÓN — NO validado prospectivamente en ensayos clínicos en humanos ni constituye prescripción médica. "
            "Los parámetros resumen protocolos canónicos revisados por pares + guías de seguridad IFCN junto a la validación retrospectiva EEG de Fase 2 de NCG-Net "
            "(ds005620, ds005779 al 110% RMT). Cualquier aplicación física exige umbral motor individual (RMT/AMT), neuronavegación/modelado de campo eléctrico y aval ético."
        ),
        "closed_loop_tip_en": (
            "Empirical loop check: after any experimental TMS/tDCS session, load Post-EEG as Target and Pre-EEG as Paired Baseline in Step 1 "
            "to verify whether 1/f chi and E/I moved toward the predicted homeostatic range."
        ),
        "closed_loop_tip_es": (
            "Cómo comprobarlo empíricamente: tras una sesión experimental de TMS/tDCS, carga el EEG Post como Objetivo y el EEG Pre como Línea Base Pareada en el Paso 1 "
            "para verificar si 1/f chi y la razón E/I se movieron hacia el rango homeostático predicho."
        ),
    }


# ---------------------------------------------------------------------------
# 2. Directionally Constrained Conductance Update & Bayesian Inversion
# ---------------------------------------------------------------------------
FAMILIES = ("NMDA", "AMPA", "GABA_A", "GABA_B_K")
FEATURE_KEYS = ("log_theta", "log_alpha", "log_beta", "log_gamma", "aperiodic_1f_exp")


def apply_molecular_prior(
    alpha_vec: np.ndarray,
    delta_theta: Mapping[str, float],
    g_basal: Mapping[str, float] | None = None,
) -> Dict[str, float]:
    """
    Apply g_k^post = g_k^basal * (1 + alpha_k * Delta_theta_k) with alpha_k >= 0.
    Strictly preserves the sign dictated by CellGemma (Delta_theta_k) and enforces
    positive physiological conductances (>= 0.15 * g_basal).
    """
    if g_basal is None:
        g_basal = {k: 1.0 for k in FAMILIES}
    g_post: Dict[str, float] = {}
    for idx, fam in enumerate(FAMILIES):
        alpha_k = max(0.0, float(alpha_vec[idx]))
        dth_k = float(delta_theta.get(fam, 0.0))
        g_val = g_basal[fam] * (1.0 + alpha_k * dth_k)
        g_post[fam] = float(np.clip(g_val, 0.15 * g_basal[fam], 2.50 * g_basal[fam]))
    return g_post


class BayesianEEGInverter:
    """
    Infers patient-specific magnitude scaling parameters alpha_k >= 0 by matching
    NeuronAI's simulated EEG spectrum against an individual patient's observed EEG
    spectral features, subject to CellGemma's directional prior Delta_theta_k.
    """

    def __init__(
        self,
        delta_theta: Mapping[str, float],
        basal: BasalNeuralMassParams = BasalNeuralMassParams(),
        prior_scale: float = 0.60,
        obs_sigma: Sequence[float] = (0.04, 0.04, 0.04, 0.04, 0.06),
    ):
        self.delta_theta = dict(delta_theta)
        self.basal = basal
        self.prior_scale = float(prior_scale)
        self.obs_sigma = np.asarray(obs_sigma, dtype=float)

    def _feature_vector(self, alpha_vec: np.ndarray) -> np.ndarray:
        g_post = apply_molecular_prior(alpha_vec, self.delta_theta)
        _, _, feats = compute_eeg_psd_and_features(g_post, self.basal)
        return np.array([feats[k] for k in FEATURE_KEYS], dtype=float)

    def log_posterior(self, alpha_vec: np.ndarray, y_obs: np.ndarray) -> float:
        if np.any(alpha_vec < 0.0) or np.any(alpha_vec > 2.5):
            return -np.inf
        y_hat = self._feature_vector(alpha_vec)
        ll = -0.5 * np.sum(((y_obs - y_hat) / self.obs_sigma) ** 2)
        # Half-Normal prior on alpha_k >= 0
        lp = -0.5 * np.sum((alpha_vec / self.prior_scale) ** 2)
        return float(ll + lp)

    def fit_map(self, obs_features: Mapping[str, float]) -> Tuple[np.ndarray, Dict[str, float]]:
        y_obs = np.array([obs_features[k] for k in FEATURE_KEYS], dtype=float)
        res = minimize(
            lambda a: -self.log_posterior(a, y_obs),
            x0=np.full(len(FAMILIES), 0.35),
            method="L-BFGS-B",
            bounds=[(0.0, 2.5)] * len(FAMILIES),
        )
        alpha_map = res.x
        y_fit = self._feature_vector(alpha_map)
        ss_res = np.sum((y_obs - y_fit) ** 2)
        ss_tot = np.sum((y_obs - np.mean(y_obs)) ** 2) + 1e-12
        diagnostics = {
            "success": bool(res.success),
            "log_posterior_map": float(-res.fun),
            "spectral_r2": float(1.0 - ss_res / ss_tot),
            "spectral_rmse": float(np.sqrt(np.mean((y_obs - y_fit) ** 2))),
        }
        return alpha_map, diagnostics

    def sample_mcmc(
        self,
        obs_features: Mapping[str, float],
        alpha_init: np.ndarray,
        n_samples: int = 1600,
        burn_in: int = 400,
        step_sd: float = 0.045,
        seed: int = 2026,
    ) -> Dict[str, object]:
        """Random-walk Metropolis-Hastings sampler returning posterior mean & 95% CrI."""
        rng = np.random.default_rng(seed)
        y_obs = np.array([obs_features[k] for k in FEATURE_KEYS], dtype=float)
        curr = np.clip(alpha_init.copy(), 0.01, 2.4)
        curr_lp = self.log_posterior(curr, y_obs)
        chain = np.empty((n_samples, len(FAMILIES)), dtype=float)
        accepted = 0

        for step in range(n_samples + burn_in):
            prop = curr + rng.normal(0.0, step_sd, size=len(FAMILIES))
            prop_lp = self.log_posterior(prop, y_obs)
            if np.log(rng.random()) < (prop_lp - curr_lp):
                curr, curr_lp = prop, prop_lp
                if step >= burn_in:
                    accepted += 1
            if step >= burn_in:
                chain[step - burn_in] = curr

        summary = {}
        for idx, fam in enumerate(FAMILIES):
            s = chain[:, idx]
            summary[fam] = {
                "mean": float(np.mean(s)),
                "sd": float(np.std(s)),
                "cri95_lo": float(np.quantile(s, 0.025)),
                "cri95_hi": float(np.quantile(s, 0.975)),
            }
        return {
            "acceptance_rate": accepted / float(n_samples),
            "posterior_summary": summary,
            "chain": chain,
        }


if __name__ == "__main__":
    # End-to-end verification coupling CellGemma proxy directional bias -> NeuronAI EEG Bayesian inversion
    from cellgemma_tms_proxy import filter_and_compute_molecular_bias

    # 1. Slow molecular phase (CellGemma dual drug + iTBS Bay K 8644 proxy)
    mock_lfc = {
        "GRIN1": 0.45, "GRIN2A": 0.40, "GRIN2B": 0.62,
        "GRIA1": 0.55, "GRIA2": 0.35,
        "GABRA1": -0.30, "GABRB2": -0.25,
        "GABBR1": -0.15, "KCNQ2": -0.30,
        "CYP3A4": 2.10,  # Off-target gene automatically filtered out
    }
    delta_theta, _, dropped = filter_and_compute_molecular_bias(mock_lfc)

    # 2. Simulate an observed patient EEG spectrum with ground-truth individual alpha_k
    alpha_true = np.array([0.85, 0.60, 0.50, 0.35])
    g_true = apply_molecular_prior(alpha_true, delta_theta)
    _, _, obs_eeg_feats = compute_eeg_psd_and_features(g_true)
    # Add realistic empirical EEG measurement noise
    rng = np.random.default_rng(42)
    obs_eeg_noisy = {k: v + float(rng.normal(0.0, 0.015)) for k, v in obs_eeg_feats.items()}

    # 3. Run NeuronAI Bayesian inversion (MAP + MCMC)
    inverter = BayesianEEGInverter(delta_theta=delta_theta)
    alpha_map, diag = inverter.fit_map(obs_eeg_noisy)
    mcmc = inverter.sample_mcmc(obs_eeg_noisy, alpha_init=alpha_map, n_samples=1200, burn_in=300)

    print("Filtered off-target genes:", dropped)
    print("CellGemma directional prior Delta_theta:", {k: round(delta_theta[k], 3) for k in FAMILIES})
    print("MAP fit diagnostics:", {k: round(v, 4) if isinstance(v, float) else v for k, v in diag.items()})
    print(f"MCMC acceptance rate: {mcmc['acceptance_rate']:.2%}")
    for idx, fam in enumerate(FAMILIES):
        ps = mcmc["posterior_summary"][fam]
        print(
            f"  alpha_{fam:8s} | true={alpha_true[idx]:.2f} | MAP={alpha_map[idx]:.2f} | "
            f"MCMC={ps['mean']:.2f} (95% CrI: [{ps['cri95_lo']:.2f}, {ps['cri95_hi']:.2f}])"
        )
