#!/usr/bin/env python3
"""
NCG-Net Multiscale Biophysical Adapter (Layer 3 -> Local NeuronAI Engine).

Connects NCG-Net Layer 2 conductance parameters and CellGemma molecular priors
directly to:
  1. Single-compartment cortical Hodgkin-Huxley/Pospischil conductance dynamics
     (Na+, Kd, M, h, HVA Ca2+, Ca2+-dependent AHP, leak, C_m) with ipfx-standard
     electrophysiological feature extraction and a differentiable PyTorch forward head.
  2. The local in-house NeuronAI v3.0 17-column Wendling cortical neural mass
     simulator (expanding our previously published Neuron ASD platform,
     DOI: 10.1007/s12021-026-09839-5; `neuronai.model.simulate` +
     `neuronai.features.extract_features`), bridging single-cell ion-channel/synaptic
     conductances and E/I receptor gains to macroscopic EEG spectral and
     phase-synchrony phenotypes.

100% GUI-decoupled backend module designed for CLI, GitHub/Zenodo/Code Ocean, and
future desktop wrapper integration.

Copyright (c) 2026 Alvarado, Cardozo-Urdaneta, Lossada, Delgado, Quintero, González-Paz (CBM-IVIC).
Licensed under the Apache License, Version 2.0.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Dict, Mapping, Optional, Sequence, Tuple

import numpy as np

TRAIT_NAMES: Tuple[str, ...] = (
    "spike_width_ms",
    "rheobase_pA",
    "tau_m_ms",
    "fi_slope_Hz_nA",
    "fast_ahp_mV",
    "adaptation_idx",
)

THETA_NAMES: Tuple[str, ...] = ("g_Na", "g_Kd", "g_M", "g_h", "g_Ca", "g_L", "C_m")

PHYS_BOUNDS = np.array(
    [
        [0.15, 3.00],    # spike_width_ms
        [10.0, 650.0],   # rheobase_pA
        [2.00, 65.0],    # tau_m_ms
        [5.00, 850.0],   # fi_slope_Hz_nA
        [-35.0, 0.00],   # fast_ahp_mV
        [-0.15, 0.55],   # adaptation_idx
    ],
    dtype=float,
)

BASELINE_THETA = np.array([75.0, 26.0, 1.35, 0.50, 0.85, 0.16, 1.10], dtype=float)

_NEURONAI_MODULES: Optional[Tuple[object, object]] = None


# ---------------------------------------------------------------------------
# 1. Local NeuronAI Engine Discovery & Dynamic Import
# ---------------------------------------------------------------------------
def resolve_neuronai_root() -> Path:
    """Locate the local NeuronAI v3.0/v2.0 repository on disk."""
    candidates = []
    env_path = os.environ.get("NEURONAI_PATH")
    if env_path:
        candidates.append(Path(env_path))

    here = Path(__file__).resolve()
    desktop = Path.home() / "Desktop"
    candidates.extend(
        [
            here.parent.parent.parent / "NeuronAI" / "NeuronAI_ofline" / "NeuronAI_v3.0_offline",
            desktop / "NeuronAI" / "NeuronAI_ofline" / "NeuronAI_v3.0_offline",
            Path(r"C:\Users\CBM\Desktop\NeuronAI\NeuronAI_ofline\NeuronAI_v3.0_offline"),
            desktop / "NeuronAI" / "paper" / "v2.0.0" / "NeuronAI",
            Path(r"C:\Users\CBM\Desktop\NeuronAI\paper\v2.0.0\NeuronAI"),
        ]
    )
    for cand in candidates:
        if (cand / "neuronai" / "model.py").exists() and (cand / "neuronai" / "features.py").exists():
            return cand
    raise FileNotFoundError(
        "Could not locate local NeuronAI repository. Set NEURONAI_PATH to the directory "
        "containing `neuronai/model.py` and `neuronai/features.py`."
    )


def import_neuronai_engine():
    """Import and cache local `neuronai.model` and `neuronai.features` modules."""
    global _NEURONAI_MODULES
    if _NEURONAI_MODULES is not None:
        return _NEURONAI_MODULES
    root = resolve_neuronai_root()
    root_str = str(root)
    if root_str not in sys.path:
        sys.path.insert(0, root_str)
    import neuronai.model as nm  # type: ignore
    import neuronai.features as nf  # type: ignore

    _NEURONAI_MODULES = (nm, nf)
    return _NEURONAI_MODULES


# ---------------------------------------------------------------------------
# 2. Single-Compartment Cortical HH + Ca2+ / AHP Conductance Solver
# ---------------------------------------------------------------------------
def simulate_hh_ca_batch(
    theta: np.ndarray,
    i_inj_pa: np.ndarray | float,
    dt: float = 0.05,
    t_total: float = 320.0,
) -> np.ndarray:
    """
    Vectorized RK2 midpoint integrator for single-compartment cortical dynamics
    with Pospischil-scaled Na+, Kd, M, h, HVA Ca2+, and Ca2+-activated AHP currents.

    Args:
        theta: (B, 7) array -> [g_Na, g_Kd, g_M, g_h, g_Ca, g_L, C_m]
        i_inj_pa: scalar or (B,) step current injection in pA (active 40..290 ms)
    Returns:
        V_out: (B, n_steps) membrane potential traces in mV
    """
    theta_arr = np.atleast_2d(np.asarray(theta, dtype=np.float64))
    bsz = theta_arr.shape[0]
    i_arr = np.broadcast_to(np.asarray(i_inj_pa, dtype=np.float64), (bsz,))

    g_na = np.clip(theta_arr[:, 0], 15.0, 220.0)
    g_kd = np.clip(theta_arr[:, 1], 2.0, 110.0) * 0.55
    g_m = np.clip(theta_arr[:, 2], 0.01, 5.0) * 0.35
    g_h = np.clip(theta_arr[:, 3], 0.005, 3.0) * 0.12
    g_ca = np.clip(theta_arr[:, 4], 0.02, 3.5) * 0.30
    g_l = np.clip(theta_arr[:, 5], 0.02, 0.80) * 0.26
    c_m = np.clip(theta_arr[:, 6], 0.55, 3.20)

    n_steps = int(round(t_total / dt))
    V_out = np.empty((bsz, n_steps), dtype=np.float32)

    v = np.full(bsz, -70.0)
    m = np.full(bsz, 0.05)
    h = np.full(bsz, 0.60)
    n = np.full(bsz, 0.32)
    p = np.full(bsz, 0.05)
    q = np.full(bsz, 0.15)
    r_ca = np.full(bsz, 0.005)
    s_ca = np.full(bsz, 0.98)
    ca_i = np.full(bsz, 0.05)

    E_na, E_k, E_h, E_ca, E_l = 50.0, -85.0, -40.0, 120.0, -70.0
    area_cm2 = 2.8e-5
    i_density = (i_arr * 1e-6) / area_cm2
    t_on_idx, t_off_idx = int(round(40.0 / dt)), int(round(290.0 / dt))

    def rates(vv: np.ndarray):
        vc = np.clip(vv, -120.0, 80.0)
        vs = vc + 55.0
        dm = 13.0 - vs
        a_m = np.where(np.abs(dm) < 1e-4, 1.28, 0.32 * dm / np.expm1(np.clip(dm / 4.0, -50.0, 50.0)))
        bm = vs - 40.0
        b_m = np.where(np.abs(bm) < 1e-4, 1.40, 0.28 * bm / np.expm1(np.clip(bm / 5.0, -50.0, 50.0)))
        a_h = 0.128 * np.exp((17.0 - vs) / 18.0)
        b_h = 4.0 / (1.0 + np.exp((40.0 - vs) / 5.0))
        dn = 15.0 - vs
        a_n = np.where(np.abs(dn) < 1e-4, 0.16, 0.032 * dn / np.expm1(np.clip(dn / 5.0, -50.0, 50.0)))
        b_n = 0.5 * np.exp((10.0 - vs) / 40.0)
        p_inf = 1.0 / (1.0 + np.exp(-(vc + 35.0) / 10.0))
        tau_p = 140.0 / (3.3 * np.exp((vc + 35.0) / 20.0) + np.exp(-(vc + 35.0) / 20.0))
        q_inf = 1.0 / (1.0 + np.exp((vc + 78.0) / 7.5))
        tau_q = 45.0
        r_inf = 1.0 / (1.0 + np.exp(-(vc + 20.0) / 8.0))
        tau_r = 2.5
        s_inf = 1.0 / (1.0 + np.exp((vc + 35.0) / 10.0))
        tau_s = 35.0
        return a_m, b_m, a_h, b_h, a_n, b_n, p_inf, tau_p, q_inf, tau_q, r_inf, tau_r, s_inf, tau_s

    for idx in range(n_steps):
        V_out[:, idx] = v
        i_ext = i_density if (t_on_idx <= idx <= t_off_idx) else 0.0
        am, bm, ah, bh, an, bn, pinf, taup, qinf, tauq, rinf, taur, sinf, taus = rates(v)
        i_ca = g_ca * (r_ca ** 2) * s_ca * (v - E_ca)
        i_ahp = 0.45 * g_ca * (ca_i / (ca_i + 0.40)) * (v - E_k)
        i_ion = (
            g_na * (m ** 3) * h * (v - E_na)
            + g_kd * (n ** 4) * (v - E_k)
            + g_m * p * (v - E_k)
            + g_h * q * (v - E_h)
            + i_ca
            + i_ahp
            + g_l * (v - E_l)
        )
        vm = np.clip(v + 0.5 * dt * (i_ext - i_ion) / c_m, -130.0, 90.0)
        mm = np.clip(m + 0.5 * dt * (am * (1.0 - m) - bm * m), 0.0, 1.0)
        hm = np.clip(h + 0.5 * dt * (ah * (1.0 - h) - bh * h), 0.0, 1.0)
        nm = np.clip(n + 0.5 * dt * (an * (1.0 - n) - bn * n), 0.0, 1.0)
        pm = np.clip(p + 0.5 * dt * (pinf - p) / taup, 0.0, 1.0)
        qm = np.clip(q + 0.5 * dt * (qinf - q) / tauq, 0.0, 1.0)
        rm = np.clip(r_ca + 0.5 * dt * (rinf - r_ca) / taur, 0.0, 1.0)
        sm = np.clip(s_ca + 0.5 * dt * (sinf - s_ca) / taus, 0.0, 1.0)
        cam = np.maximum(0.0, ca_i + 0.5 * dt * (-0.0025 * i_ca - ca_i / 80.0))

        am2, bm2, ah2, bh2, an2, bn2, pinf2, taup2, qinf2, tauq2, rinf2, taur2, sinf2, taus2 = rates(vm)
        i_ca2 = g_ca * (rm ** 2) * sm * (vm - E_ca)
        i_ahp2 = 0.45 * g_ca * (cam / (cam + 0.40)) * (vm - E_k)
        i_ion2 = (
            g_na * (mm ** 3) * hm * (vm - E_na)
            + g_kd * (nm ** 4) * (vm - E_k)
            + g_m * pm * (vm - E_k)
            + g_h * qm * (vm - E_h)
            + i_ca2
            + i_ahp2
            + g_l * (vm - E_l)
        )
        v = np.clip(v + dt * (i_ext - i_ion2) / c_m, -130.0, 90.0)
        m = np.clip(m + dt * (am2 * (1.0 - mm) - bm2 * mm), 0.0, 1.0)
        h = np.clip(h + dt * (ah2 * (1.0 - hm) - bh2 * hm), 0.0, 1.0)
        n = np.clip(n + dt * (an2 * (1.0 - nm) - bn2 * nm), 0.0, 1.0)
        p = np.clip(p + dt * (pinf2 - pm) / taup2, 0.0, 1.0)
        q = np.clip(q + dt * (qinf2 - qm) / tauq2, 0.0, 1.0)
        r_ca = np.clip(r_ca + dt * (rinf2 - rm) / taur2, 0.0, 1.0)
        s_ca = np.clip(s_ca + dt * (sinf2 - sm) / taus2, 0.0, 1.0)
        ca_i = np.maximum(0.0, ca_i + dt * (-0.0025 * i_ca2 - cam / 80.0))
    return V_out


def extract_ode_ipfx_traits(
    theta_matrix: np.ndarray,
    currents_pa: Sequence[float] = (-50.0, 30.0, 60.0, 90.0, 120.0, 160.0, 200.0, 260.0, 340.0, 420.0),
    dt: float = 0.05,
) -> np.ndarray:
    """
    Run multi-step current-clamp ODE sweeps and extract the 6 ipfx traits:
      [spike_width_ms, rheobase_pA, tau_m_ms, fi_slope_Hz_nA, fast_ahp_mV, adaptation_idx].
    """
    from ipfx.feature_extractor import SpikeFeatureExtractor, SpikeTrainFeatureExtractor
    import ipfx.subthresh_features as sf

    theta_arr = np.atleast_2d(np.asarray(theta_matrix, dtype=np.float64))
    n_cells = theta_arr.shape[0]
    cur_arr = np.asarray(currents_pa, dtype=np.float64)
    n_c = len(cur_arr)

    V_all = simulate_hh_ca_batch(np.repeat(theta_arr, n_c, axis=0), np.tile(cur_arr, n_cells), dt=dt, t_total=320.0)
    t_sec = np.arange(V_all.shape[1]) * (dt * 1e-3)
    sfx = SpikeFeatureExtractor(filter=0.0, end=0.295)
    stfx = SpikeTrainFeatureExtractor(start=0.04, end=0.29)

    out = np.zeros((n_cells, 6), dtype=float)
    i_hyp = np.where((t_sec >= 0.04) & (t_sec <= 0.29), cur_arr[0], 0.0)

    for ci in range(n_cells):
        V_cell = V_all[ci * n_c : (ci + 1) * n_c]
        try:
            tau_s = sf.time_constant(
                t_sec, V_cell[0].astype(float), i_hyp, 0.04, 0.29, baseline_interval=0.035, min_snr=5.0
            )
            tau_ms = float(tau_s * 1000.0) if np.isfinite(tau_s) else 10.0
        except Exception:
            tau_ms = 10.0

        rates_hz = []
        rheo, sw_ms, fahp, adapt = np.nan, np.nan, np.nan, np.nan
        for j, cur in enumerate(cur_arr[1:], start=1):
            ic = np.where((t_sec >= 0.04) & (t_sec <= 0.29), cur, 0.0)
            sp = sfx.process(t_sec, V_cell[j].astype(float), ic)
            rates_hz.append(len(sp) / 0.25)
            if len(sp) > 0 and np.isnan(rheo):
                rheo = float(cur)
                if np.isfinite(sp["width"]).any():
                    sw_ms = float(np.nanmedian(sp["width"]) * 1000.0)
                if np.isfinite(sp["fast_trough_v"]).any():
                    fahp = float(np.nanmedian(sp["fast_trough_v"] - sp["threshold_v"]))
            if len(sp) >= 3 and np.isnan(adapt):
                st = stfx.process(t_sec, V_cell[j].astype(float), ic, sp)
                if np.isfinite(st["adapt"]):
                    adapt = float(st["adapt"])

        pos = [(c, r) for c, r in zip(cur_arr[1:], rates_hz) if r > 0]
        if len(pos) >= 2:
            fi = float(np.polyfit([p[0] / 1000.0 for p in pos], [p[1] for p in pos], 1)[0])
        elif len(pos) == 1:
            fi = float(pos[0][1] / (pos[0][0] / 1000.0))
        else:
            fi = 20.0

        out[ci, 0] = np.clip(sw_ms if np.isfinite(sw_ms) else 0.70, PHYS_BOUNDS[0, 0], PHYS_BOUNDS[0, 1])
        out[ci, 1] = np.clip(rheo if np.isfinite(rheo) else 320.0, PHYS_BOUNDS[1, 0], PHYS_BOUNDS[1, 1])
        out[ci, 2] = np.clip(tau_ms, PHYS_BOUNDS[2, 0], PHYS_BOUNDS[2, 1])
        out[ci, 3] = np.clip(fi, PHYS_BOUNDS[3, 0], PHYS_BOUNDS[3, 1])
        out[ci, 4] = np.clip(fahp if np.isfinite(fahp) else -15.0, PHYS_BOUNDS[4, 0], PHYS_BOUNDS[4, 1])
        out[ci, 5] = np.clip(adapt if np.isfinite(adapt) else 0.02, PHYS_BOUNDS[5, 0], PHYS_BOUNDS[5, 1])
    return out


# ---------------------------------------------------------------------------
# 3. Differentiable Biophysical Forward Operator (NumPy & PyTorch)
# ---------------------------------------------------------------------------
def biophysical_forward_numpy(theta: np.ndarray) -> np.ndarray:
    """
    Smooth mechanistic biophysical forward mapping from conductance vector
    theta = [g_Na, g_Kd, g_M, g_h, g_Ca, g_L, C_m] -> 6 ipfx traits.
    """
    th = np.atleast_2d(np.asarray(theta, dtype=np.float64))
    g_na = np.clip(th[:, 0], 15.0, 220.0)
    g_kd = np.clip(th[:, 1], 2.0, 110.0)
    g_m = np.clip(th[:, 2], 0.01, 5.0)
    g_h = np.clip(th[:, 3], 0.005, 3.0)
    g_ca = np.clip(th[:, 4], 0.02, 3.5)
    g_l = np.clip(th[:, 5], 0.02, 0.80)
    c_m = np.clip(th[:, 6], 0.55, 3.20)

    spike_width = 0.24 + 10.5 * (c_m ** 0.55) / (g_kd + 0.18 * g_na + 4.5) + 0.05 * g_ca
    rheobase = np.clip(
        28.0 + 360.0 * g_l * (c_m ** 0.45) + 38.0 * g_h + 24.0 * g_m - 0.35 * (g_na - 60.0),
        15.0,
        580.0,
    )
    tau_m = 2.4 * c_m / (g_l + 0.28 * g_h + 0.03)
    fi_slope = np.clip(45.0 + 3.4 * g_kd + 1.15 * g_na - 36.0 * g_m - 48.0 * (c_m - 1.0), 10.0, 750.0)
    fast_ahp = -5.5 - 0.19 * g_kd - 1.45 * g_ca - 0.65 * g_m
    adaptation = np.clip(0.01 + 0.068 * g_m + 0.018 * g_ca - 0.0005 * g_kd, -0.05, 0.48)
    return np.column_stack([spike_width, rheobase, tau_m, fi_slope, fast_ahp, adaptation])


try:
    import torch
    import torch.nn as nn

    class DifferentiableBiophysicalHead(nn.Module):
        """
        PyTorch differentiable biophysical forward layer Phi_NeuronAI(theta) with
        optional fold-calibrated affine readout scale/shift for empirical Patch-seq
        harmonization while strictly preserving mechanistic conductance signs.
        """

        def __init__(self, learnable_calibration: bool = True):
            super().__init__()
            self.register_buffer("theta_center", torch.tensor(BASELINE_THETA, dtype=torch.float32))
            if learnable_calibration:
                self.log_trait_scale = nn.Parameter(torch.zeros(6, dtype=torch.float32))
                self.trait_bias = nn.Parameter(torch.zeros(6, dtype=torch.float32))
            else:
                self.register_buffer("log_trait_scale", torch.zeros(6, dtype=torch.float32))
                self.register_buffer("trait_bias", torch.zeros(6, dtype=torch.float32))

        def raw_biophys(self, theta: torch.Tensor) -> torch.Tensor:
            g_na = torch.clamp(theta[:, 0], 15.0, 220.0)
            g_kd = torch.clamp(theta[:, 1], 2.0, 110.0)
            g_m = torch.clamp(theta[:, 2], 0.01, 5.0)
            g_h = torch.clamp(theta[:, 3], 0.005, 3.0)
            g_ca = torch.clamp(theta[:, 4], 0.02, 3.5)
            g_l = torch.clamp(theta[:, 5], 0.02, 0.80)
            c_m = torch.clamp(theta[:, 6], 0.55, 3.20)

            spike_width = 0.24 + 10.5 * torch.pow(c_m, 0.55) / (g_kd + 0.18 * g_na + 4.5) + 0.05 * g_ca
            rheobase = 28.0 + 360.0 * g_l * torch.pow(c_m, 0.45) + 38.0 * g_h + 24.0 * g_m - 0.35 * (g_na - 60.0)
            tau_m = 2.4 * c_m / (g_l + 0.28 * g_h + 0.03)
            fi_slope = 45.0 + 3.4 * g_kd + 1.15 * g_na - 36.0 * g_m - 48.0 * (c_m - 1.0)
            fast_ahp = -5.5 - 0.19 * g_kd - 1.45 * g_ca - 0.65 * g_m
            adaptation = 0.01 + 0.068 * g_m + 0.018 * g_ca - 0.0005 * g_kd
            return torch.stack([spike_width, rheobase, tau_m, fi_slope, fast_ahp, adaptation], dim=1)

        def forward(self, theta: torch.Tensor) -> torch.Tensor:
            raw = self.raw_biophys(theta)
            scale = torch.exp(torch.clamp(self.log_trait_scale, -1.2, 1.2))
            return raw * scale + self.trait_bias

except ImportError:  # pragma: no cover
    DifferentiableBiophysicalHead = None  # type: ignore


def run_neuronai_simulation(theta_matrix: np.ndarray, mode: str = "fast") -> np.ndarray:
    """
    Unified single-cell biophysical contract for NCG-Net Layer 3.
    Args:
        theta_matrix: (N, 7) -> [g_Na, g_Kd, g_M, g_h, g_Ca, g_L, C_m]
        mode: "fast" (closed-form mechanistic forward operator) or "ode" (full RK2 HH+Ca sweeps + ipfx)
    Returns:
        (N, 6) -> [spike_width_ms, rheobase_pA, tau_m_ms, fi_slope_Hz_nA, fast_ahp_mV, adaptation_idx]
    """
    if mode == "ode":
        return extract_ode_ipfx_traits(theta_matrix)
    if mode == "fast":
        return biophysical_forward_numpy(theta_matrix)
    raise ValueError(f"Unknown simulation mode '{mode}'. Use 'fast' or 'ode'.")


# ---------------------------------------------------------------------------
# 4. Macroscopic Cortical Column Bridge -> Local NeuronAI v3.0 Simulator
# ---------------------------------------------------------------------------
def map_conductances_to_wendling_theta(
    theta_matrix: np.ndarray,
    receptor_genes: Optional[Mapping[str, Sequence[float]] | np.ndarray] = None,
) -> Dict[str, np.ndarray]:
    """
    Map single-cell conductance states (N, 7) [g_Na, g_Kd, g_M, g_h, g_Ca, g_L, C_m]
    and optional synaptic receptor z-scores [GABRA1, GABRB2, GRIA2, GRIN2B] onto
    NeuronAI v3.0 17-column Wendling cortical network parameters.
    """
    nm, _ = import_neuronai_engine()
    th = np.atleast_2d(np.asarray(theta_matrix, dtype=float))
    bsz = th.shape[0]
    rel = np.clip(th / BASELINE_THETA[None, :], 0.30, 3.00)
    # rel cols: 0=g_Na, 1=g_Kd, 2=g_M, 3=g_h, 4=g_Ca, 5=g_L, 6=C_m

    g_ampa_mod = np.ones(bsz)
    g_nmda_mod = np.ones(bsz)
    g_gaba_mod = np.ones(bsz)
    if receptor_genes is not None:
        if isinstance(receptor_genes, Mapping):
            g_gaba_mod = np.exp(0.15 * (np.asarray(receptor_genes.get("GABRA1", 0.0)) + np.asarray(receptor_genes.get("GABRB2", 0.0))) / 2.0)
            g_ampa_mod = np.exp(0.15 * np.asarray(receptor_genes.get("GRIA2", 0.0)))
            g_nmda_mod = np.exp(0.18 * np.asarray(receptor_genes.get("GRIN2B", 0.0)))
        else:
            rg = np.atleast_2d(np.asarray(receptor_genes, dtype=float))
            g_gaba_mod = np.exp(0.15 * (rg[:, 0] + rg[:, 1]) / 2.0)
            g_ampa_mod = np.exp(0.15 * rg[:, 2])
            g_nmda_mod = np.exp(0.18 * rg[:, 3])

    base = nm.DEFAULT_THETA
    bounds = nm.FIT_BOUNDS

    # Fast-spiking g_Kd / g_Na boost fast PV GABA_A gain G; slow g_M modulates dendritic SST B;
    # g_L / C_m and excitability shift tonic thalamocortical drive p.
    G = np.clip(base["G"] * (rel[:, 1] ** 0.35) * (rel[:, 0] ** 0.15) * g_gaba_mod, *bounds["G"])
    B = np.clip(base["B"] * (rel[:, 2] ** 0.25) * g_gaba_mod, *bounds["B"])
    A = np.clip(base["A"] * (rel[:, 0] ** 0.12) / (rel[:, 6] ** 0.08) * g_ampa_mod, *bounds["A"])
    N = np.clip(base["N"] * (rel[:, 4] ** 0.30) * g_nmda_mod, *bounds["N"])
    f2B = np.clip(base["f2B"] * (rel[:, 4] ** 0.15) * g_nmda_mod, *bounds["f2B"])
    p = np.clip(base["p"] * ((rel[:, 0] / (rel[:, 5] ** 0.25 * rel[:, 6] ** 0.20)) ** 0.25), *bounds["p"])
    K = np.clip(base["K"] * (rel[:, 3] ** 0.15), *bounds["K"])
    sigma = np.full(bsz, base["sigma"], dtype=float)
    rho = np.clip(base["rho"] * (rel[:, 2] ** 0.10), *bounds["rho"])

    return {"A": A, "B": B, "G": G, "N": N, "f2B": f2B, "p": p, "K": K, "sigma": sigma, "rho": rho}


def map_ei_gains_to_wendling_theta(g_post: Mapping[str, float]) -> Dict[str, np.ndarray]:
    """
    Map NCG-Net Bayesian EEG E/I gains g_post = {'NMDA', 'AMPA', 'GABA_A', 'GABA_B_K'}
    onto NeuronAI v3.0 17-column Wendling parameters within validated physiological bounds.
    """
    nm, _ = import_neuronai_engine()
    base = nm.DEFAULT_THETA
    b = nm.FIT_BOUNDS
    return {
        "A": np.array([np.clip(base["A"] * float(g_post.get("AMPA", 1.0)), *b["A"])]),
        "B": np.array([np.clip(base["B"] * float(g_post.get("GABA_B_K", 1.0)), *b["B"])]),
        "G": np.array([np.clip(base["G"] * float(g_post.get("GABA_A", 1.0)), *b["G"])]),
        "N": np.array([np.clip(base["N"] * float(g_post.get("NMDA", 1.0)), *b["N"])]),
        "f2B": np.array([np.clip(base["f2B"] * (0.7 + 0.3 * float(g_post.get("NMDA", 1.0))), *b["f2B"])]),
        "p": np.array([np.clip(base["p"] * (0.5 * float(g_post.get("AMPA", 1.0)) + 0.5 * float(g_post.get("NMDA", 1.0))), *b["p"])]),
        "K": np.array([base["K"]]),
        "sigma": np.array([base["sigma"]]),
        "rho": np.array([base["rho"]]),
    }


def run_neuronai_circuit_simulation(
    theta_matrix: np.ndarray,
    receptor_genes: Optional[Mapping[str, Sequence[float]] | np.ndarray] = None,
    u_controls: Optional[np.ndarray] = None,
    duration: float = 8.0,
    transient: float = 1.5,
    seed: int = 2026,
) -> Dict[str, np.ndarray]:
    """
    Execute the local NeuronAI v3.0 17-column Wendling cortical simulator and extract
    all 9 unit-invariant EEG spectral/synchrony features + Welch band log-powers.
    """
    nm, nf = import_neuronai_engine()
    wendling_theta = map_conductances_to_wendling_theta(theta_matrix, receptor_genes=receptor_genes)
    bsz = wendling_theta["A"].shape[0]
    crn = np.zeros(bsz, dtype=int) if bsz > 1 else None
    sim_res = nm.simulate(
        wendling_theta,
        u=u_controls,
        duration=duration,
        transient=transient,
        seed=seed,
        crn_index=crn,
    )
    feats = nf.extract_features(sim_res.eeg, sim_res.fs)

    # Also compute log10 Welch power in theta/alpha/beta/gamma for EEG bridge alignment
    f_psd, P_psd = nf.psd(sim_res.eeg, sim_res.fs)
    Pm = P_psd.mean(axis=-2)
    for bname, (lo, hi) in [("theta", (4.0, 8.0)), ("alpha", (8.0, 13.0)), ("beta", (13.0, 30.0)), ("gamma", (30.0, 45.0))]:
        m = (f_psd >= lo) & (f_psd <= hi)
        if np.any(m):
            feats[f"log_{bname}"] = np.log10(np.trapezoid(Pm[..., m], f_psd[m], axis=-1) + 1e-20)
    feats["aperiodic_1f_exp"] = feats["exponent"]
    return {k: np.atleast_1d(np.asarray(v, dtype=float)) for k, v in feats.items()}
