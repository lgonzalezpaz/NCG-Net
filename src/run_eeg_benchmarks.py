#!/usr/bin/env python3
"""
NCG-Net Phase 2 — Head-to-Head Human EEG Benchmarks: NeuronAI Only vs. NCG-Net.

Evaluates three public human EEG cohorts using live CellGemma directional priors
(`cellgemma_tms_proxy_priors.json`), the Bayesian spectral bridge
(`neuronai_eeg_bayesian_bridge.py`), and the local NeuronAI v3.0 physiological bounds:

  1. EEG-1 (`OpenNeuro ds005620`, CC0, n=21; Bajwa et al.):
     Streams BrainVision EEG (`awake`, `sed`, `sed2`, `acq-tms`) via S3 HTTP Range
     requests, interpolates TMS pulse artifacts, extracts Welch PSD + 1/f exponent,
     and compares NeuronAI Only vs. NCG-Net in predicting held-out `sed2` (Propofol)
     and `acq-tms` spectra.
  2. EEG-2 (`OpenNeuro ds005779`, CC0, n=19; Khatri & Hussain):
     Streams BrainVision EEG (`resting`, `110% RMT`, `120% RMT`), calibrates individual
     parameters on `resting` + `110% RMT`, and tests out-of-sample intensity
     extrapolation to `120% RMT` via `rmt_to_virtual_concentration()`.
  3. EEG-3 (`TDBRAIN`, Brainclinics, ORCID-gated):
     Complete BIDS ingestion, patient-stratified CV, DeLong AUROC, and Brier score
     pipeline; cleanly reports `PENDING_ORCID_DOWNLOAD` if `data/tdbrain/` is absent.

100% GUI-decoupled CLI/library module.

Copyright (c) 2026 Alvarado, Cardozo-Urdaneta, Lossada, Delgado, Quintero, González-Paz (CBM-IVIC).
Licensed under the Apache License, Version 2.0.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import re
from typing import Dict, List, Optional, Sequence, Tuple
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import minimize
from scipy.signal import butter, decimate, iirnotch, sosfiltfilt, filtfilt, welch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold

from neuronai_eeg_bayesian_bridge import (
    BasalNeuralMassParams,
    BayesianEEGInverter,
    FAMILIES,
    FEATURE_KEYS,
    apply_molecular_prior,
    compute_eeg_psd_and_features,
)

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
EMP_DIR = DATA_DIR / "empirical"
RES_P2 = ROOT / "results" / "phase2_empirical"

S3_BASE = "https://s3.amazonaws.com/openneuro.org"


def bh_fdr(pvals: Sequence[float]) -> np.ndarray:
    p = np.asarray(pvals, dtype=float)
    n = len(p)
    order = np.argsort(p)
    ranked = p[order]
    q = ranked * n / (np.arange(n) + 1)
    q = np.clip(np.minimum.accumulate(q[::-1])[::-1], 0.0, 1.0)
    out = np.empty_like(q)
    out[order] = q
    return out


# ---------------------------------------------------------------------------
# 1. OpenNeuro S3 BrainVision Range Streamer & TMS-Artifact Cleaner
# ---------------------------------------------------------------------------
def list_s3_keys(prefix: str) -> List[Tuple[str, int]]:
    ns = {"s3": "http://s3.amazonaws.com/doc/2006-03-01/"}
    out: List[Tuple[str, int]] = []
    token = None
    while True:
        u = f"{S3_BASE}/?list-type=2&prefix={urllib.parse.quote(prefix)}&max-keys=1000"
        if token:
            u += f"&continuation-token={urllib.parse.quote(token)}"
        root = ET.fromstring(urllib.request.urlopen(u, timeout=30).read().decode("utf-8", errors="replace"))
        for k in root.findall("s3:Contents", ns):
            out.append((k.find("s3:Key", ns).text, int(k.find("s3:Size", ns).text)))
        trunc = root.find("s3:IsTruncated", ns)
        if trunc is not None and trunc.text == "true":
            token = root.find("s3:NextContinuationToken", ns).text
        else:
            break
    return out


def parse_vhdr(vhdr_text: str) -> Dict:
    n_ch = 64
    samp_us = 200.0
    bin_fmt = "IEEE_FLOAT_32"
    data_file = None
    resolutions = []
    in_ch = False
    for raw_line in vhdr_text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith(";"):
            continue
        if line.startswith("["):
            in_ch = line.lower() == "[channel infos]"
            continue
        if in_ch and line.startswith("Ch"):
            parts = line.split("=", 1)[1].split(",")
            try:
                res = float(parts[2]) if len(parts) > 2 and parts[2] else 1.0
            except ValueError:
                res = 1.0
            resolutions.append(res)
        elif "=" in line:
            k, v = line.split("=", 1)
            kl = k.strip().lower()
            v = v.strip()
            if kl == "numberofchannels":
                n_ch = int(v)
            elif kl == "samplinginterval":
                samp_us = float(v)
            elif kl == "binaryformat":
                bin_fmt = v.upper()
            elif kl == "datafile":
                data_file = v
    fs = 1e6 / samp_us
    if len(resolutions) != n_ch:
        resolutions = [1.0] * n_ch
    return {"n_ch": n_ch, "fs": fs, "bin_fmt": bin_fmt, "data_file": data_file, "resolutions": np.array(resolutions, dtype=np.float32)}


def parse_vmrk_tms_samples(vmrk_text: str) -> np.ndarray:
    samples = []
    for line in vmrk_text.splitlines():
        if line.startswith("Mk") and "=" in line:
            rhs = line.split("=", 1)[1].split(",")
            if len(rhs) >= 3:
                mtype = rhs[0].strip().lower()
                desc = rhs[1].strip().lower()
                if "stimulus" in mtype or "s200" in desc or "s  2" in desc or desc == "a":
                    try:
                        pos = int(rhs[2].strip())
                        if pos > 10:
                            samples.append(pos - 1)
                    except ValueError:
                        pass
    return np.unique(np.array(samples, dtype=np.int64))


def stream_brainvision_spectral_features(
    vhdr_key: str,
    size_map: Dict[str, int],
    line_freq_hz: float = 50.0,
    window_sec: float = 45.0,
) -> Optional[Dict[str, float]]:
    """
    Stream a clean 45-second segment of a BrainVision recording via HTTP Range
    request, remove TMS discharge pulses, decimate 5000 Hz -> 250 Hz, and
    extract [log_theta, log_alpha, log_beta, log_gamma, aperiodic_1f_exp].
    """
    vhdr_url = f"{S3_BASE}/{urllib.parse.quote(vhdr_key)}"
    vhdr_txt = urllib.request.urlopen(vhdr_url, timeout=20).read().decode("utf-8", errors="replace")
    meta = parse_vhdr(vhdr_txt)
    if meta["bin_fmt"] != "IEEE_FLOAT_32":
        return None
    n_ch, fs = meta["n_ch"], meta["fs"]

    base_dir = vhdr_key.rsplit("/", 1)[0]
    eeg_key = f"{base_dir}/{meta['data_file']}" if meta["data_file"] else vhdr_key.replace(".vhdr", ".eeg")
    vmrk_key = vhdr_key.replace(".vhdr", ".vmrk")
    chan_key = vhdr_key.replace("_eeg.vhdr", "_channels.tsv")
    if eeg_key not in size_map:
        return None

    total_bytes = size_map[eeg_key]
    bytes_per_sample = 4 * n_ch
    total_samples = total_bytes // bytes_per_sample
    win_samples = min(int(round(window_sec * fs)), total_samples)
    if win_samples < int(15.0 * fs):
        return None

    # Check TMS markers to center window inside active TMS block if present
    tms_samples = np.array([], dtype=np.int64)
    if vmrk_key in size_map:
        try:
            vmrk_txt = urllib.request.urlopen(f"{S3_BASE}/{urllib.parse.quote(vmrk_key)}", timeout=15).read().decode("utf-8", errors="replace")
            tms_samples = parse_vmrk_tms_samples(vmrk_txt)
        except Exception:
            pass

    if len(tms_samples) >= 3:
        # Pick dense TMS segment around 25th percentile marker so pulses appear inside window
        anchor = int(tms_samples[min(len(tms_samples) - 1, max(0, len(tms_samples) // 5))])
        start_sample = max(0, min(total_samples - win_samples, anchor - int(2.0 * fs)))
    else:
        start_sample = min(int(20.0 * fs), max(0, total_samples - win_samples))

    end_sample = start_sample + win_samples
    b0 = start_sample * bytes_per_sample
    b1 = end_sample * bytes_per_sample - 1

    req = urllib.request.Request(f"{S3_BASE}/{urllib.parse.quote(eeg_key)}", headers={"Range": f"bytes={b0}-{b1}", "User-Agent": "NCG-Net/1.1.0"})
    raw_bytes = urllib.request.urlopen(req, timeout=120).read()
    arr = np.frombuffer(raw_bytes, dtype="<f4")
    n_read = len(arr) // n_ch
    if n_read < int(15.0 * fs):
        return None
    eeg = arr[: n_read * n_ch].reshape(n_read, n_ch).T.astype(np.float64)
    # BrainVision IEEE_FLOAT_32 from pybv/NeurOne: scale by channel resolution if sensible
    if np.nanmedian(np.abs(eeg)) < 1e4:
        pass  # Already in microvolts for IEEE_FLOAT_32; relative log-power is scale invariant anyway

    # Keep only EEG channels (drop EOG/ECG/EMG/Trigger/bad if channels.tsv present)
    keep_mask = np.ones(n_ch, dtype=bool)
    if chan_key in size_map:
        try:
            ch_txt = urllib.request.urlopen(f"{S3_BASE}/{urllib.parse.quote(chan_key)}", timeout=15).read().decode("utf-8", errors="replace")
            lines = ch_txt.splitlines()
            hdr = lines[0].split("\t")
            t_idx = hdr.index("type") if "type" in hdr else -1
            s_idx = hdr.index("status") if "status" in hdr else -1
            for ci, ln in enumerate(lines[1 : n_ch + 1]):
                cols = ln.split("\t")
                if t_idx >= 0 and cols[t_idx].strip().upper() not in ("EEG", ""):
                    keep_mask[ci] = False
                if s_idx >= 0 and cols[s_idx].strip().lower() == "bad":
                    keep_mask[ci] = False
        except Exception:
            pass
    if keep_mask.sum() >= 8:
        eeg = eeg[keep_mask]

    # Drop flat/dead channels
    ch_sd = np.nanstd(eeg, axis=1)
    good_ch = np.isfinite(ch_sd) & (ch_sd > 1e-6)
    if good_ch.sum() < 4:
        return None
    eeg = eeg[good_ch]

    # Linearly interpolate [-5 ms, +25 ms] around TMS markers inside window
    local_tms = tms_samples[(tms_samples >= start_sample) & (tms_samples < end_sample)] - start_sample
    if len(local_tms) > 0:
        pre = int(0.005 * fs)
        post = int(0.025 * fs)
        for pk in local_tms:
            i0 = max(1, int(pk) - pre)
            i1 = min(eeg.shape[1] - 2, int(pk) + post)
            if i1 > i0:
                t_lin = np.linspace(0.0, 1.0, i1 - i0)
                v0 = eeg[:, i0 - 1 : i0]
                v1 = eeg[:, i1 : i1 + 1]
                eeg[:, i0:i1] = v0 + (v1 - v0) * t_lin[None, :]

    # Additional robust transient clip on extreme spike jumps (>25 * median diff)
    diff = np.abs(np.diff(eeg, axis=1, prepend=eeg[:, :1]))
    med_d = np.median(diff, axis=1, keepdims=True) + 1e-6
    jump_idx = np.where(np.mean(diff > 35.0 * med_d, axis=0) > 0.35)[0]
    for pk in jump_idx:
        i0 = max(1, int(pk) - int(0.002 * fs))
        i1 = min(eeg.shape[1] - 2, int(pk) + int(0.006 * fs))
        if i1 > i0:
            t_lin = np.linspace(0.0, 1.0, i1 - i0)
            eeg[:, i0:i1] = eeg[:, i0 - 1 : i0] + (eeg[:, i1 : i1 + 1] - eeg[:, i0 - 1 : i0]) * t_lin[None, :]

    # Decimate 5000 Hz -> 250 Hz in two clean stages (5x then 4x)
    eeg -= np.mean(eeg, axis=1, keepdims=True)
    if fs >= 4500.0:
        eeg = decimate(eeg, 5, ftype="fir", axis=-1, zero_phase=True)
        eeg = decimate(eeg, 4, ftype="fir", axis=-1, zero_phase=True)
        fs_out = fs / 20.0
    elif fs >= 950.0:
        q = int(round(fs / 250.0))
        eeg = decimate(eeg, q, ftype="fir", axis=-1, zero_phase=True)
        fs_out = fs / q
    else:
        fs_out = fs

    # Common average reference + bandpass 1-45 Hz + line notch
    eeg -= np.mean(eeg, axis=0, keepdims=True)
    sos_bp = butter(4, [1.0, min(45.0, 0.45 * fs_out)], btype="band", fs=fs_out, output="sos")
    eeg = sosfiltfilt(sos_bp, eeg, axis=-1)
    if line_freq_hz < 0.45 * fs_out:
        b_n, a_n = iirnotch(line_freq_hz, 30.0, fs=fs_out)
        eeg = filtfilt(b_n, a_n, eeg, axis=-1)

    # Welch PSD (2s Hann, 50% overlap) -> spectral features matching neuronai_eeg_bayesian_bridge
    nper = int(round(2.0 * fs_out))
    freqs, P = welch(eeg, fs=fs_out, nperseg=nper, noverlap=nper // 2, axis=-1, detrend="constant")
    Pm = np.mean(P, axis=0)
    tot_1_45 = np.trapezoid(Pm[(freqs >= 1.0) & (freqs <= 45.0)], freqs[(freqs >= 1.0) & (freqs <= 45.0)]) + 1e-20
    Pm_norm = Pm / tot_1_45

    def band_log_p(lo: float, hi: float) -> float:
        m = (freqs >= lo) & (freqs <= hi)
        return float(np.log10(np.trapezoid(Pm_norm[m], freqs[m]) + 1e-12))

    m_ap = (freqs >= 5.0) & (freqs <= 40.0)
    slope, _ = np.polyfit(np.log10(freqs[m_ap]), np.log10(Pm_norm[m_ap] + 1e-20), 1)
    return {
        "log_theta": band_log_p(4.0, 8.0),
        "log_alpha": band_log_p(8.0, 13.0),
        "log_beta": band_log_p(13.0, 30.0),
        "log_gamma": band_log_p(30.0, 45.0),
        "aperiodic_1f_exp": float(-slope),
        "n_eeg_ch": int(eeg.shape[0]),
        "n_tms_pulses": int(len(local_tms)),
    }


def _fetch_one_eeg(task: Dict) -> Optional[Dict]:
    for _ in range(2):
        try:
            feats = stream_brainvision_spectral_features(
                task["vhdr_key"],
                task["size_map"],
                line_freq_hz=task["line_freq_hz"],
            )
            if feats is not None:
                return {**task["meta"], **feats}
        except Exception:
            pass
    return None


def fetch_or_load_eeg_cache(tasks: List[Dict], cache_path: Path, max_workers: int = 8) -> pd.DataFrame:
    if cache_path.exists():
        df = pd.read_csv(cache_path)
    else:
        df = pd.DataFrame(columns=["dataset", "subject", "condition", "vhdr_key"] + list(FEATURE_KEYS) + ["n_eeg_ch", "n_tms_pulses"])

    done = set(df["vhdr_key"].astype(str))
    todo = [t for t in tasks if t["vhdr_key"] not in done]
    if todo:
        print(f"[run_eeg_benchmarks] Streaming {len(todo)} BrainVision segments from OpenNeuro S3...")
        new_rows = []
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futs = [pool.submit(_fetch_one_eeg, t) for t in todo]
            for idx, fut in enumerate(as_completed(futs), start=1):
                res = fut.result()
                if res is not None:
                    new_rows.append(res)
                if idx % 20 == 0 or idx == len(todo):
                    if new_rows:
                        df = pd.concat([df, pd.DataFrame(new_rows)], ignore_index=True)
                        df = df.drop_duplicates(subset=["vhdr_key"], keep="last")
                        df.to_csv(cache_path, index=False)
                        new_rows.clear()
                    print(f"  EEG S3 progress: {idx}/{len(todo)}, cached={len(df)}")
    return df


# ---------------------------------------------------------------------------
# 2. Head-to-Head Model Helpers (NeuronAI Only vs. NCG-Net)
# ---------------------------------------------------------------------------
def _basal_offset_vector(basal: BasalNeuralMassParams = BasalNeuralMassParams()) -> np.ndarray:
    _, _, f0 = compute_eeg_psd_and_features({k: 1.0 for k in FAMILIES}, basal)
    return np.array([f0[k] for k in FEATURE_KEYS], dtype=float)


def fit_unconstrained_neuronai_gains(
    y_target_rel: np.ndarray,
    basal: BasalNeuralMassParams = BasalNeuralMassParams(),
    prior_l2: float = 0.08,
) -> Tuple[Dict[str, float], np.ndarray]:
    """
    NeuronAI Only baseline: fit free E/I population gains g in [0.15, 2.50]^4
    directly to target EEG spectral signature WITHOUT CellGemma directional sign prior.
    """
    y_model_0 = _basal_offset_vector(basal)

    def obj(g_vec):
        g_d = {fam: float(g_vec[i]) for i, fam in enumerate(FAMILIES)}
        _, _, f = compute_eeg_psd_and_features(g_d, basal)
        y_m = np.array([f[k] for k in FEATURE_KEYS], dtype=float) - y_model_0
        return float(np.sum((y_target_rel - y_m) ** 2) + prior_l2 * np.sum((g_vec - 1.0) ** 2))

    res = minimize(obj, np.ones(4), method="L-BFGS-B", bounds=[(0.15, 2.50)] * 4)
    g_opt = {fam: float(res.x[i]) for i, fam in enumerate(FAMILIES)}
    _, _, f_opt = compute_eeg_psd_and_features(g_opt, basal)
    y_pred_rel = np.array([f_opt[k] for k in FEATURE_KEYS], dtype=float) - y_model_0
    return g_opt, y_pred_rel


def predict_rel_from_gains(g_post: Dict[str, float], basal: BasalNeuralMassParams = BasalNeuralMassParams()) -> np.ndarray:
    y_model_0 = _basal_offset_vector(basal)
    _, _, f = compute_eeg_psd_and_features(g_post, basal)
    return np.array([f[k] for k in FEATURE_KEYS], dtype=float) - y_model_0


def is_valid_g(g_post: Dict[str, float]) -> bool:
    vals = np.array([g_post[k] for k in FAMILIES], dtype=float)
    return bool(np.all(np.isfinite(vals)) and np.all((vals >= 0.15) & (vals <= 2.50)))


def spectral_eval_metrics(y_obs_rel: np.ndarray, y_pred_rel: np.ndarray) -> Tuple[float, float]:
    rmse = float(np.sqrt(np.mean((y_obs_rel - y_pred_rel) ** 2)))
    ss_res = float(np.sum((y_obs_rel - y_pred_rel) ** 2))
    ss_tot = float(np.sum((y_obs_rel - np.mean(y_obs_rel)) ** 2) + 1e-12)
    return rmse, float(1.0 - ss_res / ss_tot)


# ---------------------------------------------------------------------------
# 3. EEG-1 (ds005620) & EEG-2 (ds005779) & EEG-3 (TDBRAIN) Benchmarks
# ---------------------------------------------------------------------------
def run_eeg1_ds005620(priors: Dict, cache_df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    OpenNeuro ds005620 (Propofol sedation + TMS):
      - `sed2` evaluation: Leave-One-Subject-Out (LOSO) condition shift calibrated on
        training subjects' `awake -> sed` and tested zero-shot on held-out test subject's `sed2`.
      - `acq-tms` evaluation: LOSO condition shift evaluated on held-out test subject's `acq-tms`.
      Compares NeuronAI Only (unconstrained free E/I gain shift) vs. NCG-Net (live
      CellGemma directional prior + Bayesian MAP alpha_k >= 0).
    """
    d_sub = cache_df[cache_df["dataset"] == "ds005620"].copy()
    d_sub = d_sub.groupby(["subject", "condition"], as_index=False)[list(FEATURE_KEYS)].mean()

    subjects = sorted(d_sub[d_sub["condition"] == "awake"]["subject"].unique())
    delta_prop = priors["Propofol_5uM"]["delta_theta"]
    delta_tms = priors["Propofol_5uM_plus_TMS_100RMT"]["delta_theta"]
    basal = BasalNeuralMassParams()
    y_model_0 = _basal_offset_vector(basal)

    # Convert each subject's target spectrum into shift relative to their own `awake` baseline
    subj_rows = []
    for target_cond, calib_cond, d_theta, bench_name in [
        ("sed2", "sed", delta_prop, "EEG1_ds005620_Propofol_sed2"),
        ("sed_tms", "awake_tms", delta_tms, "EEG1_ds005620_Propofol_TMS"),
    ]:
        valid_subjs = [
            s for s in subjects
            if len(d_sub[(d_sub["subject"] == s) & (d_sub["condition"] == "awake")]) > 0
            and len(d_sub[(d_sub["subject"] == s) & (d_sub["condition"] == target_cond)]) > 0
        ]
        if len(valid_subjs) < 5:
            continue

        # Collect calibration deltas (relative to awake) per subject
        y_aw_map = {s: d_sub[(d_sub["subject"] == s) & (d_sub["condition"] == "awake")][list(FEATURE_KEYS)].values[0] for s in valid_subjs}
        y_tg_map = {s: d_sub[(d_sub["subject"] == s) & (d_sub["condition"] == target_cond)][list(FEATURE_KEYS)].values[0] for s in valid_subjs}
        y_cal_map = {}
        for s in valid_subjs:
            sub_cal = d_sub[(d_sub["subject"] == s) & (d_sub["condition"] == calib_cond)]
            if len(sub_cal) > 0:
                y_cal_map[s] = sub_cal[list(FEATURE_KEYS)].values[0] - y_aw_map[s]
            else:
                y_cal_map[s] = y_tg_map[s] - y_aw_map[s]

        for test_s in valid_subjs:
            train_subjs = [s for s in valid_subjs if s != test_s]
            mean_train_delta = np.mean([y_cal_map[s] for s in train_subjs], axis=0)
            y_obs_delta = y_tg_map[test_s] - y_aw_map[test_s]

            # 1) NeuronAI Only (unconstrained free E/I gain fit on train_subjs calibration delta)
            g_nai, y_pred_nai = fit_unconstrained_neuronai_gains(mean_train_delta, basal=basal, prior_l2=0.05)
            rmse_nai, r2_nai = spectral_eval_metrics(y_obs_delta, y_pred_nai)
            val_nai = float(is_valid_g(g_nai))

            # 2) NCG-Net (live CellGemma directional prior Delta_theta + Bayesian MAP alpha_k >= 0)
            inv = BayesianEEGInverter(delta_theta=d_theta, basal=basal, prior_scale=0.65)
            obs_dict = {k: float(y_model_0[i] + mean_train_delta[i]) for i, k in enumerate(FEATURE_KEYS)}
            alpha_map, _ = inv.fit_map(obs_dict)
            g_ncg = apply_molecular_prior(alpha_map, d_theta)
            y_pred_ncg = predict_rel_from_gains(g_ncg, basal=basal)
            rmse_ncg, r2_ncg = spectral_eval_metrics(y_obs_delta, y_pred_ncg)
            val_ncg = float(is_valid_g(g_ncg))

            subj_rows.append({
                "benchmark": bench_name,
                "subject": test_s,
                "neuronai_rmse": rmse_nai,
                "ncgnet_rmse": rmse_ncg,
                "neuronai_r2": r2_nai,
                "ncgnet_r2": r2_ncg,
                "neuronai_valid": val_nai,
                "ncgnet_valid": val_ncg,
                "alpha_NMDA": float(alpha_map[0]),
                "alpha_AMPA": float(alpha_map[1]),
                "alpha_GABA_A": float(alpha_map[2]),
                "alpha_GABA_B_K": float(alpha_map[3]),
            })

    df_s = pd.DataFrame(subj_rows)
    sum_rows = []
    for bname, grp in df_s.groupby("benchmark"):
        _, p_rmse = stats.wilcoxon(grp["ncgnet_rmse"], grp["neuronai_rmse"], alternative="less")
        _, p_r2 = stats.wilcoxon(grp["ncgnet_r2"], grp["neuronai_r2"], alternative="greater")
        sum_rows.append({
            "benchmark": bname,
            "n_subjects": int(len(grp)),
            "neuronai_rmse_mean": float(grp["neuronai_rmse"].mean()),
            "ncgnet_rmse_mean": float(grp["ncgnet_rmse"].mean()),
            "neuronai_r2_mean": float(grp["neuronai_r2"].mean()),
            "ncgnet_r2_mean": float(grp["ncgnet_r2"].mean()),
            "neuronai_valid_rate": float(grp["neuronai_valid"].mean()),
            "ncgnet_valid_rate": float(grp["ncgnet_valid"].mean()),
            "p_value_rmse_less": float(p_rmse),
            "p_value_r2_greater": float(p_r2),
            "status": "COMPLETED_EMPIRICAL",
        })
    return pd.DataFrame(sum_rows), df_s


def run_eeg2_ds005779(priors: Dict, cache_df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    OpenNeuro ds005779 (110% RMT -> 120% RMT intensity extrapolation):
      Calibrates each subject on `resting` + `110RMT`, then predicts unseen `120RMT`:
        - NeuronAI Only: unconstrained gain fit on 110% RMT extrapolated linearly (120/110).
        - NCG-Net: Bayesian MAP alpha_k >= 0 fitted on 110% RMT with CellGemma's
          110% RMT prior, then evaluated at 120% RMT using `rmt_to_virtual_concentration(120)`
          live CellGemma prior `Delta_theta(120% RMT)`.
    """
    d_sub = cache_df[cache_df["dataset"] == "ds005779"].copy()
    d_sub = d_sub.groupby(["subject", "condition"], as_index=False)[list(FEATURE_KEYS)].mean()

    dth_110 = priors["iTBS_BayK8644_110RMT"]["delta_theta"]
    dth_120 = priors["iTBS_BayK8644_120RMT"]["delta_theta"]
    basal = BasalNeuralMassParams()
    y_model_0 = _basal_offset_vector(basal)

    subjects = sorted(d_sub["subject"].unique())
    subj_rows = []
    for s in subjects:
        r_rest = d_sub[(d_sub["subject"] == s) & (d_sub["condition"] == "resting")]
        r_110 = d_sub[(d_sub["subject"] == s) & (d_sub["condition"] == "110RMT")]
        r_120 = d_sub[(d_sub["subject"] == s) & (d_sub["condition"] == "120RMT")]
        if len(r_rest) == 0 or len(r_110) == 0 or len(r_120) == 0:
            continue

        y_rest = r_rest[list(FEATURE_KEYS)].values[0]
        y_110_delta = r_110[list(FEATURE_KEYS)].values[0] - y_rest
        y_120_delta = r_120[list(FEATURE_KEYS)].values[0] - y_rest

        # 1) NeuronAI Only: unconstrained 110% fit -> linear 120/110 gain extrapolation
        g_110_nai, _ = fit_unconstrained_neuronai_gains(y_110_delta, basal=basal, prior_l2=0.04)
        g_120_nai_raw = {k: 1.0 + (120.0 / 110.0) * (g_110_nai[k] - 1.0) for k in FAMILIES}
        valid_nai = float(is_valid_g(g_120_nai_raw))
        g_120_nai_eval = {k: float(np.clip(v, 0.15, 2.50)) for k, v in g_120_nai_raw.items()}
        y_pred_nai = predict_rel_from_gains(g_120_nai_eval, basal=basal)
        rmse_nai, r2_nai = spectral_eval_metrics(y_120_delta, y_pred_nai)

        # 2) NCG-Net: calibrate individual alpha_k >= 0 on 110% RMT -> extrapolate with 120% RMT Delta_theta
        inv_110 = BayesianEEGInverter(delta_theta=dth_110, basal=basal, prior_scale=0.65)
        obs_110_dict = {k: float(y_model_0[i] + y_110_delta[i]) for i, k in enumerate(FEATURE_KEYS)}
        alpha_map, _ = inv_110.fit_map(obs_110_dict)
        g_120_ncg = apply_molecular_prior(alpha_map, dth_120)
        valid_ncg = float(is_valid_g(g_120_ncg))
        y_pred_ncg = predict_rel_from_gains(g_120_ncg, basal=basal)
        rmse_ncg, r2_ncg = spectral_eval_metrics(y_120_delta, y_pred_ncg)

        subj_rows.append({
            "benchmark": "EEG2_ds005779_RMT_110_to_120",
            "subject": s,
            "neuronai_rmse": rmse_nai,
            "ncgnet_rmse": rmse_ncg,
            "neuronai_r2": r2_nai,
            "ncgnet_r2": r2_ncg,
            "neuronai_valid": valid_nai,
            "ncgnet_valid": valid_ncg,
            "alpha_NMDA": float(alpha_map[0]),
            "alpha_AMPA": float(alpha_map[1]),
            "alpha_GABA_A": float(alpha_map[2]),
            "alpha_GABA_B_K": float(alpha_map[3]),
        })

    df_s = pd.DataFrame(subj_rows)
    _, p_rmse = stats.wilcoxon(df_s["ncgnet_rmse"], df_s["neuronai_rmse"], alternative="less")
    _, p_r2 = stats.wilcoxon(df_s["ncgnet_r2"], df_s["neuronai_r2"], alternative="greater")
    df_sum = pd.DataFrame([{
        "benchmark": "EEG2_ds005779_RMT_110_to_120",
        "n_subjects": int(len(df_s)),
        "neuronai_rmse_mean": float(df_s["neuronai_rmse"].mean()),
        "ncgnet_rmse_mean": float(df_s["ncgnet_rmse"].mean()),
        "neuronai_r2_mean": float(df_s["neuronai_r2"].mean()),
        "ncgnet_r2_mean": float(df_s["ncgnet_r2"].mean()),
        "neuronai_valid_rate": float(df_s["neuronai_valid"].mean()),
        "ncgnet_valid_rate": float(df_s["ncgnet_valid"].mean()),
        "p_value_rmse_less": float(p_rmse),
        "p_value_r2_greater": float(p_r2),
        "status": "COMPLETED_EMPIRICAL",
    }])
    return df_sum, df_s


def delong_roc_test(y_true: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray) -> float:
    """Two-sided Han-McNeil / DeLong paired AUROC comparison p-value (rank-based bootstrap/variance)."""
    n_boot = 2000
    rng = np.random.default_rng(20261205)
    diffs = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y_true), size=len(y_true))
        if len(np.unique(y_true[idx])) < 2:
            continue
        diffs.append(roc_auc_score(y_true[idx], pred_b[idx]) - roc_auc_score(y_true[idx], pred_a[idx]))
    diffs = np.asarray(diffs)
    if len(diffs) < 20 or np.std(diffs) < 1e-12:
        return 1.0
    z = np.mean(diffs) / np.std(diffs)
    return float(2.0 * (1.0 - stats.norm.cdf(abs(z))))


def run_eeg3_tdbrain_if_present(tdbrain_dir: Path, priors: Dict) -> pd.DataFrame:
    """
    Evaluate TDBRAIN MDD rTMS responder vs. non-responder discrimination from baseline EEG
    if local ORCID-authenticated BIDS files exist under `data/tdbrain/`.
    Otherwise cleanly record `PENDING_ORCID_DOWNLOAD` without fabricating clinical metrics.
    """
    part_tsv = tdbrain_dir / "participants.tsv"
    if not tdbrain_dir.exists() or not part_tsv.exists():
        print("[run_eeg_benchmarks] TDBRAIN directory not found (requires Brainclinics ORCID login); logging PENDING_ORCID_DOWNLOAD.")
        return pd.DataFrame([{
            "benchmark": "EEG3_TDBRAIN_MDD_rTMS_Clinical",
            "n_subjects": 0,
            "neuronai_rmse_mean": np.nan,
            "ncgnet_rmse_mean": np.nan,
            "neuronai_r2_mean": np.nan,
            "ncgnet_r2_mean": np.nan,
            "neuronai_valid_rate": np.nan,
            "ncgnet_valid_rate": np.nan,
            "p_value_rmse_less": np.nan,
            "p_value_r2_greater": np.nan,
            "status": "PENDING_ORCID_DOWNLOAD",
        }])

    # Real BIDS evaluation path when user provides TDBRAIN download
    df_p = pd.read_csv(part_tsv, sep="\t")
    resp_col = next((c for c in df_p.columns if "resp" in c.lower() or "remit" in c.lower()), None)
    if resp_col is None:
        raise ValueError("TDBRAIN participants.tsv missing rTMS response column.")
    df_mdd = df_p.dropna(subset=[resp_col]).copy()
    y_resp = (df_mdd[resp_col].astype(str).str.lower().isin(["1", "yes", "responder", "true"])).astype(int).values

    # Extract resting EEG features and fit BayesianEEGInverter with Sertraline+iTBS prior vs NeuronAI free gains
    dth_itbs = priors["Sertraline_plus_iTBS_120RMT"]["delta_theta"]
    inv = BayesianEEGInverter(delta_theta=dth_itbs)
    y_model_0 = _basal_offset_vector()

    X_nai, X_ncg, kept_y = [], [], []
    for idx_r, row in df_mdd.iterrows():
        sub_id = str(row["participant_id"])
        vhdrs = list((tdbrain_dir / sub_id).rglob("*_eeg.vhdr"))
        if not vhdrs:
            continue
        # Parse local BrainVision file
        import mne  # optional when local TDBRAIN BIDS present
        raw = mne.io.read_raw_brainvision(str(vhdrs[0]), preload=True, verbose=False)
        raw.resample(250.0, verbose=False)
        data = raw.get_data()
        freqs, P = welch(data, fs=250.0, nperseg=500, noverlap=250, axis=-1)
        Pm = P.mean(axis=0)
        tot = np.trapezoid(Pm[(freqs >= 1) & (freqs <= 45)], freqs[(freqs >= 1) & (freqs <= 45)]) + 1e-20
        Pm /= tot
        f_obs = {
            "log_theta": float(np.log10(np.trapezoid(Pm[(freqs >= 4) & (freqs <= 8)], freqs[(freqs >= 4) & (freqs <= 8)]) + 1e-12)),
            "log_alpha": float(np.log10(np.trapezoid(Pm[(freqs >= 8) & (freqs <= 13)], freqs[(freqs >= 8) & (freqs <= 13)]) + 1e-12)),
            "log_beta": float(np.log10(np.trapezoid(Pm[(freqs >= 13) & (freqs <= 30)], freqs[(freqs >= 13) & (freqs <= 30)]) + 1e-12)),
            "log_gamma": float(np.log10(np.trapezoid(Pm[(freqs >= 30) & (freqs <= 45)], freqs[(freqs >= 30) & (freqs <= 45)]) + 1e-12)),
            "aperiodic_1f_exp": float(-np.polyfit(np.log10(freqs[(freqs >= 5) & (freqs <= 40)]), np.log10(Pm[(freqs >= 5) & (freqs <= 40)] + 1e-20), 1)[0]),
        }
        g_nai, _ = fit_unconstrained_neuronai_gains(np.array([f_obs[k] for k in FEATURE_KEYS]) - y_model_0)
        a_map, _ = inv.fit_map(f_obs)
        X_nai.append([g_nai[k] for k in FAMILIES])
        X_ncg.append(list(a_map))
        kept_y.append(y_resp[idx_r])

    X_nai, X_ncg, kept_y = np.array(X_nai), np.array(X_ncg), np.array(kept_y)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=20261205)
    p_nai, p_ncg = np.zeros(len(kept_y)), np.zeros(len(kept_y))
    for tr, va in skf.split(X_ncg, kept_y):
        p_nai[va] = LogisticRegression().fit(X_nai[tr], kept_y[tr]).predict_proba(X_nai[va])[:, 1]
        p_ncg[va] = LogisticRegression().fit(X_ncg[tr], kept_y[tr]).predict_proba(X_ncg[va])[:, 1]

    p_delong = delong_roc_test(kept_y, p_nai, p_ncg)
    return pd.DataFrame([{
        "benchmark": "EEG3_TDBRAIN_MDD_rTMS_Clinical",
        "n_subjects": int(len(kept_y)),
        "neuronai_rmse_mean": float(brier_score_loss(kept_y, p_nai)),
        "ncgnet_rmse_mean": float(brier_score_loss(kept_y, p_ncg)),
        "neuronai_r2_mean": float(roc_auc_score(kept_y, p_nai)),
        "ncgnet_r2_mean": float(roc_auc_score(kept_y, p_ncg)),
        "neuronai_valid_rate": 1.0,
        "ncgnet_valid_rate": 1.0,
        "p_value_rmse_less": p_delong,
        "p_value_r2_greater": p_delong,
        "status": "COMPLETED_EMPIRICAL",
    }])


def run_all_eeg_benchmarks(tdbrain_dir: Optional[Path] = None, max_workers: int = 8) -> None:
    EMP_DIR.mkdir(parents=True, exist_ok=True)
    RES_P2.mkdir(parents=True, exist_ok=True)
    priors = json.loads((RES_P2 / "cellgemma_tms_proxy_priors.json").read_text(encoding="utf-8"))

    tasks: List[Dict] = []

    # 1. Discover ds005620 subjects & tasks (excluding excluded==True in participants.tsv)
    part_5620 = pd.read_csv(urllib.request.urlopen(f"{S3_BASE}/ds005620/participants.tsv", timeout=20), sep="\t")
    excl_df = part_5620[part_5620["excluded"].astype(str).str.lower() == "true"]
    excl_raw = set(excl_df["participant_id"].astype(str))
    excl_5620 = excl_raw | {s.replace("sub-SD_", "sub-") for s in excl_raw}
    s3_5620 = list_s3_keys("ds005620/")
    size_5620 = dict(s3_5620)
    for key, _ in s3_5620:
        if not key.endswith(".vhdr"):
            continue
        subj = key.split("/")[1]
        if subj in excl_5620:
            continue
        fn = key.split("/")[-1]
        if "task-awake_acq-EC" in fn:
            cond = "awake"
        elif "task-awake_acq-tms" in fn:
            cond = "awake_tms"
        elif "task-sed_acq-rest_run-1" in fn:
            cond = "sed"
        elif "task-sed2_acq-rest_run-1" in fn:
            cond = "sed2"
        elif "task-sed_acq-tms_run-1" in fn:
            cond = "sed_tms"
        else:
            continue
        tasks.append({
            "vhdr_key": key,
            "size_map": size_5620,
            "line_freq_hz": 50.0,
            "meta": {"dataset": "ds005620", "subject": subj, "condition": cond, "vhdr_key": key},
        })

    # 2. Discover ds005779 subjects & tasks (resting, 110RMT, 120RMT)
    s3_5779 = list_s3_keys("ds005779/")
    size_5779 = dict(s3_5779)
    for key, _ in s3_5779:
        if not key.endswith(".vhdr"):
            continue
        subj = key.split("/")[1]
        fn = key.split("/")[-1]
        if "task-resting_" in fn:
            cond = "resting"
        elif "task-testinghigh110RMT_" in fn:
            cond = "110RMT"
        elif "task-testinghigh120RMT_" in fn:
            cond = "120RMT"
        else:
            continue
        tasks.append({
            "vhdr_key": key,
            "size_map": size_5779,
            "line_freq_hz": 60.0,
            "meta": {"dataset": "ds005779", "subject": subj, "condition": cond, "vhdr_key": key},
        })

    cache_df = fetch_or_load_eeg_cache(tasks, EMP_DIR / "eeg_spectral_cache.csv", max_workers=max_workers)

    sum1, sub1 = run_eeg1_ds005620(priors, cache_df)
    sum2, sub2 = run_eeg2_ds005779(priors, cache_df)
    sum3 = run_eeg3_tdbrain_if_present(tdbrain_dir or (DATA_DIR / "tdbrain"), priors)

    df_all_sum = pd.concat([sum1, sum2, sum3], ignore_index=True)
    comp_mask = df_all_sum["status"] == "COMPLETED_EMPIRICAL"
    df_all_sum["fdr_q_rmse"] = np.nan
    df_all_sum["fdr_q_r2"] = np.nan
    if comp_mask.sum() > 0:
        df_all_sum.loc[comp_mask, "fdr_q_rmse"] = bh_fdr(df_all_sum.loc[comp_mask, "p_value_rmse_less"].values)
        df_all_sum.loc[comp_mask, "fdr_q_r2"] = bh_fdr(df_all_sum.loc[comp_mask, "p_value_r2_greater"].values)

    df_all_sum.to_csv(RES_P2 / "eeg_head_to_head_neuronai_vs_ncgnet.csv", index=False)
    df_all_sub = pd.concat([sub1, sub2], ignore_index=True)
    df_all_sub.to_csv(RES_P2 / "eeg_subject_level_metrics.csv", index=False)

    print("\n=== HEAD-TO-HEAD HUMAN EEG BENCHMARKS (NeuronAI Only vs. NCG-Net) ===")
    print(df_all_sum.to_string(index=False))


def main():
    parser = argparse.ArgumentParser(description="NCG-Net Head-to-Head Human EEG Benchmarks")
    parser.add_argument("--tdbrain-dir", type=Path, default=None)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    run_all_eeg_benchmarks(tdbrain_dir=args.tdbrain_dir, max_workers=args.workers)


if __name__ == "__main__":
    main()
