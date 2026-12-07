#!/usr/bin/env python3
"""
NCG-Net Universal EEG I/O, Spectral Extraction, and Real CC0 Sample Exporter.

100% GUI-decoupled pure Python/NumPy/SciPy module supporting manual upload and
parsing of:
  - European Data Format (.edf) & BioSemi Data Format (.bdf) [native pure-Python parser]
  - BrainVision (.zip archive containing .vhdr/.eeg/.vmrk, or .vhdr with adjacent .eeg)
  - EEGLAB single-file (.set via scipy.io.loadmat; fallback to mne if split .fdt)
  - Tabular matrices (.csv, .tsv, .txt) and NumPy archives (.npz, .npy)
  - Optional fallback to MNE-Python for additional clinical formats (.fif, .cnt, .gdf)

Also provides `--export-real-samples` to export 6 verified CC0 human EEG `.edf`
test files from OpenNeuro `ds005620` and `ds005779` into `examples/real_eeg_samples/`.

Copyright (c) 2026 Alvarado, Cardozo-Urdaneta, Lossada, Delgado, Quintero, González-Paz (CBM-IVIC).
Licensed under the Apache License, Version 2.0.
"""
from __future__ import annotations

import argparse
import io
import json
from pathlib import Path
import struct
import tempfile
from typing import Dict, List, Mapping, Optional, Sequence, Tuple, Union
import urllib.parse
import urllib.request
import zipfile

import numpy as np
import pandas as pd
from scipy import io as spio
from scipy.optimize import minimize
from scipy.signal import butter, decimate, detrend, filtfilt, iirnotch, resample_poly, sosfiltfilt, welch

from cellgemma_tms_proxy import rmt_to_virtual_concentration
from neuronai_eeg_bayesian_bridge import (
    BasalNeuralMassParams,
    BayesianEEGInverter,
    FAMILIES,
    FEATURE_KEYS,
    apply_molecular_prior,
    classify_eeg_excitability_profile,
    compute_eeg_psd_and_features,
    compute_synaptic_ei_ratio,
    map_eeg_profile_to_hh_preset,
)

ROOT = Path(__file__).resolve().parent.parent
SAMPLES_DIR = ROOT / "examples" / "real_eeg_samples"
RES_P2 = ROOT / "results" / "phase2_empirical"
S3_BASE = "https://s3.amazonaws.com/openneuro.org"


# ---------------------------------------------------------------------------
# 1. Pure-Python Standard 16-bit EDF Writer & EDF/BDF Binary Reader
# ---------------------------------------------------------------------------
def _pad_ascii(text: str, length: int) -> bytes:
    clean = str(text).encode("ascii", errors="replace")[:length]
    return clean.ljust(length, b" ")


def _format_edf_float(val: float, width: int = 8) -> str:
    """Format a floating-point number strictly within EDF's 8-ASCII-byte field."""
    if not np.isfinite(val):
        return "0"
    if abs(val) >= 1000.0 and abs(val) < 1e7:
        s = str(int(round(val)))
        if len(s) <= width:
            return s
    for fmt in ("{:.2f}", "{:.1f}", "{:.0f}", "{:.2g}", "{:.1e}", "{:.0e}"):
        s = fmt.format(val)
        if len(s) <= width:
            return s
    return "0"


def write_edf_16bit(
    out_path: Path,
    data_uv: np.ndarray,
    ch_names: Sequence[str],
    fs_hz: float = 250.0,
    subject_id: str = "X X X X",
    recording_info: str = "Startdate 01-JAN-2026 X X NCG-Net_CC0_Sample",
) -> Path:
    """Write a compliant 16-bit EDF file from a (n_ch, n_samples) array in microvolts."""
    arr = np.atleast_2d(np.asarray(data_uv, dtype=np.float64))
    n_ch, n_samp = arr.shape
    fs_int = int(round(fs_hz))
    n_rec = max(1, n_samp // fs_int)
    usable_samp = n_rec * fs_int
    if n_samp < usable_samp:
        pad = np.zeros((n_ch, usable_samp - n_samp), dtype=np.float64)
        arr = np.hstack([arr, pad])
    else:
        arr = arr[:, :usable_samp]

    header_bytes = 256 + n_ch * 256
    hdr = bytearray()
    hdr.extend(_pad_ascii("0", 8))
    hdr.extend(_pad_ascii(subject_id, 80))
    hdr.extend(_pad_ascii(recording_info, 80))
    hdr.extend(_pad_ascii("01.01.26", 8))
    hdr.extend(_pad_ascii("00.00.00", 8))
    hdr.extend(_pad_ascii(str(header_bytes), 8))
    hdr.extend(_pad_ascii("EDF+C"[:0], 44))  # classic continuous EDF
    hdr.extend(_pad_ascii(str(n_rec), 8))
    hdr.extend(_pad_ascii("1", 8))
    hdr.extend(_pad_ascii(str(n_ch), 4))

    phys_max_vals = []
    for c in range(n_ch):
        peak = float(np.nanmax(np.abs(arr[c])))
        pmax = max(100.0, round(peak * 1.08, 2))
        phys_max_vals.append(pmax)

    # Channel header blocks (transposed per EDF spec)
    for c in range(n_ch):
        hdr.extend(_pad_ascii(f"EEG {ch_names[c]}", 16))
    for _ in range(n_ch):
        hdr.extend(_pad_ascii("AgAgCl electrode", 80))
    for _ in range(n_ch):
        hdr.extend(_pad_ascii("uV", 8))
    for pmax in phys_max_vals:
        hdr.extend(_pad_ascii(_format_edf_float(-pmax, 8), 8))
    for pmax in phys_max_vals:
        hdr.extend(_pad_ascii(_format_edf_float(pmax, 8), 8))
    for _ in range(n_ch):
        hdr.extend(_pad_ascii("-32767", 8))
    for _ in range(n_ch):
        hdr.extend(_pad_ascii("32767", 8))
    for _ in range(n_ch):
        hdr.extend(_pad_ascii("BP:1-45Hz", 80))
    for _ in range(n_ch):
        hdr.extend(_pad_ascii(str(fs_int), 8))
    for _ in range(n_ch):
        hdr.extend(_pad_ascii("", 32))

    # Quantize & interleave records
    gains = np.array([32767.0 / p for p in phys_max_vals], dtype=np.float64)[:, None]
    q = np.clip(np.round(arr * gains), -32767, 32767).astype("<i2")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "wb") as f:
        f.write(hdr)
        for r in range(n_rec):
            s0, s1 = r * fs_int, (r + 1) * fs_int
            f.write(q[:, s0:s1].tobytes(order="C"))
    return out_path


def parse_edf_bdf_bytes(raw_bytes: bytes) -> Tuple[np.ndarray, float, List[str]]:
    """Parse classic EDF (16-bit) or BDF (24-bit) bytes in pure Python/NumPy."""
    if len(raw_bytes) < 512:
        raise ValueError("File is too small to be a valid EDF/BDF header.")
    is_bdf = raw_bytes[0] == 255 or b"BIOSEMI" in raw_bytes[192:236]
    hdr_bytes = int(raw_bytes[184:192].decode("ascii", errors="ignore").strip())
    n_rec = int(raw_bytes[236:244].decode("ascii", errors="ignore").strip())
    rec_dur = float(raw_bytes[244:252].decode("ascii", errors="ignore").strip())
    n_ch = int(raw_bytes[252:256].decode("ascii", errors="ignore").strip())

    pos = 256
    def read_field(width: int) -> List[str]:
        nonlocal pos
        vals = [raw_bytes[pos + i * width : pos + (i + 1) * width].decode("latin1").strip() for i in range(n_ch)]
        pos += n_ch * width
        return vals

    labels = read_field(16)
    _trans = read_field(80)
    phys_dims = read_field(8)
    phys_min = [float(x) for x in read_field(8)]
    phys_max = [float(x) for x in read_field(8)]
    dig_min = [float(x) for x in read_field(8)]
    dig_max = [float(x) for x in read_field(8)]
    _prefilt = read_field(80)
    ns_per_rec = [int(x) for x in read_field(8)]
    _res = read_field(32)

    bytes_per_samp = 3 if is_bdf else 2
    rec_samp_total = sum(ns_per_rec)
    rec_byte_len = rec_samp_total * bytes_per_samp
    if n_rec <= 0:
        n_rec = (len(raw_bytes) - hdr_bytes) // rec_byte_len

    # Identify valid physiological channels matching majority sampling rate
    keep_idxs = [
        i for i, lbl in enumerate(labels)
        if "annotation" not in lbl.lower() and ns_per_rec[i] > 0
    ]
    if not keep_idxs:
        raise ValueError("No physiological signal channels found in EDF/BDF.")

    target_ns = max(ns_per_rec[i] for i in keep_idxs)
    fs_hz = target_ns / max(rec_dur, 1e-6)
    eeg_idxs = [i for i in keep_idxs if ns_per_rec[i] == target_ns]

    offsets = []
    cur = 0
    for n_s in ns_per_rec:
        offsets.append((cur, cur + n_s * bytes_per_samp))
        cur += n_s * bytes_per_samp

    data_buf = memoryview(raw_bytes)[hdr_bytes:]
    avail_rec = min(n_rec, len(data_buf) // rec_byte_len)
    out = np.zeros((len(eeg_idxs), avail_rec * target_ns), dtype=np.float64)

    for r in range(avail_rec):
        r_off = r * rec_byte_len
        for out_i, ch_i in enumerate(eeg_idxs):
            b0, b1 = offsets[ch_i]
            chunk = data_buf[r_off + b0 : r_off + b1]
            if is_bdf:
                b_arr = np.frombuffer(chunk, dtype=np.uint8).reshape(-1, 3)
                vals = (
                    b_arr[:, 0].astype(np.int32)
                    | (b_arr[:, 1].astype(np.int32) << 8)
                    | (b_arr[:, 2].astype(np.int32) << 16)
                )
                vals = np.where(vals >= 0x800000, vals - 0x1000000, vals).astype(np.float64)
            else:
                vals = np.frombuffer(chunk, dtype="<i2").astype(np.float64)
            scale = (phys_max[ch_i] - phys_min[ch_i]) / max(dig_max[ch_i] - dig_min[ch_i], 1.0)
            uv = phys_min[ch_i] + (vals - dig_min[ch_i]) * scale
            if phys_dims[ch_i].strip().lower() == "v":
                uv *= 1e6
            elif phys_dims[ch_i].strip().lower() == "mv":
                uv *= 1e3
            out[out_i, r * target_ns : (r + 1) * target_ns] = uv

    clean_names = [labels[i].replace("EEG ", "").strip() or f"Ch{i+1}" for i in eeg_idxs]
    return out, float(fs_hz), clean_names


# ---------------------------------------------------------------------------
# 2. Universal EEG File Loader (.edf, .bdf, .zip, .vhdr, .set, .csv, .npz)
# ---------------------------------------------------------------------------
def _parse_brainvision_pair(vhdr_text: str, eeg_bytes: bytes) -> Tuple[np.ndarray, float, List[str]]:
    n_ch, samp_us, bin_fmt = 64, 200.0, "IEEE_FLOAT_32"
    ch_names: List[str] = []
    resolutions: List[float] = []
    in_ch = False
    for raw_ln in vhdr_text.splitlines():
        ln = raw_ln.strip()
        if not ln or ln.startswith(";"):
            continue
        if ln.startswith("["):
            in_ch = ln.lower() == "[channel infos]"
            continue
        if in_ch and ln.startswith("Ch"):
            parts = ln.split("=", 1)[1].split(",")
            ch_names.append(parts[0].strip() if parts[0].strip() else f"Ch{len(ch_names)+1}")
            try:
                resolutions.append(float(parts[2]) if len(parts) > 2 and parts[2] else 1.0)
            except ValueError:
                resolutions.append(1.0)
        elif "=" in ln:
            k, v = [x.strip() for x in ln.split("=", 1)]
            kl = k.lower()
            if kl == "numberofchannels":
                n_ch = int(v)
            elif kl == "samplinginterval":
                samp_us = float(v)
            elif kl == "binaryformat":
                bin_fmt = v.upper()

    fs_hz = 1e6 / samp_us
    if bin_fmt == "IEEE_FLOAT_32":
        arr = np.frombuffer(eeg_bytes, dtype="<f4").astype(np.float64)
        scale = np.ones(n_ch, dtype=np.float64)
    elif bin_fmt == "INT_16":
        arr = np.frombuffer(eeg_bytes, dtype="<i2").astype(np.float64)
        scale = np.array(resolutions if len(resolutions) == n_ch else [1.0] * n_ch, dtype=np.float64)
    elif bin_fmt == "INT_32":
        arr = np.frombuffer(eeg_bytes, dtype="<i4").astype(np.float64)
        scale = np.array(resolutions if len(resolutions) == n_ch else [1.0] * n_ch, dtype=np.float64)
    else:
        raise ValueError(f"Unsupported BrainVision BinaryFormat: {bin_fmt}")

    n_samp = len(arr) // n_ch
    data = (arr[: n_samp * n_ch].reshape(n_samp, n_ch).T) * scale[:, None]
    if len(ch_names) != n_ch:
        ch_names = [f"Ch{i+1}" for i in range(n_ch)]
    return data, float(fs_hz), ch_names


def load_eeg_any(
    source: Union[Path, str, bytes, io.BytesIO],
    filename: Optional[str] = None,
    fs_override_hz: float = 250.0,
) -> Dict[str, object]:
    """
    Load any common EEG recording format (from disk path or uploaded bytes) into
    a unified dictionary: {'data_uv', 'fs_hz', 'ch_names', 'source_format'}.
    """
    path_obj: Optional[Path] = None
    if isinstance(source, (Path, str)):
        path_obj = Path(source)
        filename = filename or path_obj.name
        raw_bytes = path_obj.read_bytes()
    elif isinstance(source, io.BytesIO):
        raw_bytes = source.getvalue()
        filename = filename or "uploaded_eeg.edf"
    else:
        raw_bytes = bytes(source)
        filename = filename or "uploaded_eeg.edf"

    ext = Path(filename).suffix.lower()

    if ext in (".edf", ".bdf"):
        data, fs_hz, ch_names = parse_edf_bdf_bytes(raw_bytes)
        return {"data_uv": data, "fs_hz": fs_hz, "ch_names": ch_names, "source_format": ext.upper().lstrip(".")}

    if ext == ".zip":
        with zipfile.ZipFile(io.BytesIO(raw_bytes), "r") as zf:
            names = [n for n in zf.namelist() if not n.endswith("/")]
            vhdrs = [n for n in names if n.lower().endswith(".vhdr")]
            edfs = [n for n in names if n.lower().endswith((".edf", ".bdf"))]
            csvs = [n for n in names if n.lower().endswith((".csv", ".tsv"))]
            if vhdrs:
                vhdr_name = vhdrs[0]
                vhdr_txt = zf.read(vhdr_name).decode("utf-8", errors="replace")
                stem = Path(vhdr_name).with_suffix("")
                eeg_cand = next((n for n in names if n.lower() == f"{stem}.eeg".lower() or n.lower().endswith(".eeg")), None)
                if not eeg_cand:
                    raise ValueError("Zip contains .vhdr but is missing companion .eeg binary file.")
                data, fs_hz, ch_names = _parse_brainvision_pair(vhdr_txt, zf.read(eeg_cand))
                return {"data_uv": data, "fs_hz": fs_hz, "ch_names": ch_names, "source_format": "BrainVision-ZIP"}
            if edfs:
                return load_eeg_any(zf.read(edfs[0]), filename=edfs[0], fs_override_hz=fs_override_hz)
            if csvs:
                return load_eeg_any(zf.read(csvs[0]), filename=csvs[0], fs_override_hz=fs_override_hz)
            raise ValueError("Zip archive does not contain recognized .vhdr/.eeg, .edf, .bdf, or .csv files.")

    if ext == ".vhdr" and path_obj is not None:
        vhdr_txt = raw_bytes.decode("utf-8", errors="replace")
        eeg_path = path_obj.with_suffix(".eeg")
        if not eeg_path.exists():
            raise FileNotFoundError(f"Companion .eeg file not found next to {path_obj.name}; upload both zipped together as .zip.")
        data, fs_hz, ch_names = _parse_brainvision_pair(vhdr_txt, eeg_path.read_bytes())
        return {"data_uv": data, "fs_hz": fs_hz, "ch_names": ch_names, "source_format": "BrainVision"}

    if ext == ".set":
        mat = spio.loadmat(io.BytesIO(raw_bytes), squeeze_me=True, struct_as_record=False)
        eeg_st = mat.get("EEG", None)
        if eeg_st is None:
            raise ValueError("Unrecognized EEGLAB .set structure (missing 'EEG' struct).")
        fs_hz = float(getattr(eeg_st, "srate", fs_override_hz))
        data_field = getattr(eeg_st, "data", None)
        if isinstance(data_field, str) and path_obj is not None and path_obj.with_suffix(".fdt").exists():
            n_ch = int(getattr(eeg_st, "nbchan"))
            raw_fdt = np.fromfile(path_obj.with_suffix(".fdt"), dtype="<f4").astype(np.float64)
            data = raw_fdt.reshape(-1, n_ch).T
        elif isinstance(data_field, np.ndarray):
            data = np.asarray(data_field, dtype=np.float64)
            if data.ndim == 3:
                data = data.reshape(data.shape[0], -1)
        else:
            raise ValueError("EEGLAB .set points to external .fdt data not present; bundle or export as .edf / single .set.")
        chans = getattr(eeg_st, "chanlocs", [])
        try:
            ch_names = [str(getattr(c, "labels", f"Ch{i+1}")) for i, c in enumerate(chans)]
        except Exception:
            ch_names = [f"Ch{i+1}" for i in range(data.shape[0])]
        return {"data_uv": data, "fs_hz": fs_hz, "ch_names": ch_names, "source_format": "EEGLAB-SET"}

    if ext in (".csv", ".tsv", ".txt"):
        sep = "\t" if ext == ".tsv" else None
        df = pd.read_csv(io.BytesIO(raw_bytes), sep=sep, engine="python")
        num_df = df.select_dtypes(include=[np.number])
        drop_cols = [c for c in num_df.columns if str(c).strip().lower() in ("time", "t", "timestamp", "sample", "index")]
        if drop_cols and num_df.shape[1] > len(drop_cols):
            # Infer fs from time column if numeric seconds
            tcol = num_df[drop_cols[0]].values
            if len(tcol) > 10 and np.all(np.diff(tcol[:10]) > 0):
                dt = float(np.median(np.diff(tcol[:100])))
                if 1e-4 < dt < 0.05:
                    fs_override_hz = round(1.0 / dt, 2)
            num_df = num_df.drop(columns=drop_cols)
        mat = num_df.values.astype(np.float64)
        if mat.shape[0] > mat.shape[1]:
            data = mat.T
            ch_names = [str(c) for c in num_df.columns]
        else:
            data = mat
            ch_names = [f"Ch{i+1}" for i in range(data.shape[0])]
        return {"data_uv": data, "fs_hz": float(fs_override_hz), "ch_names": ch_names, "source_format": ext.upper().lstrip(".")}

    if ext in (".npz", ".npy"):
        if ext == ".npy":
            arr = np.asarray(np.load(io.BytesIO(raw_bytes), allow_pickle=False), dtype=np.float64)
            arr = np.atleast_2d(arr)
            data = arr.T if arr.shape[0] > arr.shape[1] else arr
            return {"data_uv": data, "fs_hz": float(fs_override_hz), "ch_names": [f"Ch{i+1}" for i in range(data.shape[0])], "source_format": "NPY"}
        z = np.load(io.BytesIO(raw_bytes), allow_pickle=True)
        key = next((k for k in ("data", "eeg", "X", "signals") if k in z.files), z.files[0])
        arr = np.atleast_2d(np.asarray(z[key], dtype=np.float64))
        data = arr.T if arr.shape[0] > arr.shape[1] else arr
        fs_hz = float(z["fs_hz"]) if "fs_hz" in z.files else (float(z["fs"]) if "fs" in z.files else float(fs_override_hz))
        ch_names = [str(c) for c in z["ch_names"]] if "ch_names" in z.files else [f"Ch{i+1}" for i in range(data.shape[0])]
        return {"data_uv": data, "fs_hz": fs_hz, "ch_names": ch_names, "source_format": "NPZ"}

    # Fallback via MNE if installed (e.g., .fif, .cnt, .gdf)
    try:
        import mne  # type: ignore
        with tempfile.NamedTemporaryFile(suffix=ext, delete=False) as tf:
            tf.write(raw_bytes)
            tmp_p = Path(tf.name)
        try:
            raw = mne.io.read_raw(str(tmp_p), preload=True, verbose=False)
            data = raw.get_data() * 1e6
            return {"data_uv": data, "fs_hz": float(raw.info["sfreq"]), "ch_names": list(raw.ch_names), "source_format": f"MNE({ext})"}
        finally:
            tmp_p.unlink(missing_ok=True)
    except Exception as exc:
        raise ValueError(f"Unsupported EEG format '{ext}': {exc}") from exc


# ---------------------------------------------------------------------------
# 3. Standardized Spectral Preprocessing & Head-to-Head Inference Engine
# ---------------------------------------------------------------------------
def extract_uploaded_eeg_spectrum(
    eeg_uv: np.ndarray,
    fs_hz: float,
    line_freq_hz: float = 50.0,
    max_sec: float = 60.0,
    ch_names: Optional[Sequence[str]] = None,
) -> Dict[str, object]:
    """
    Preprocess multi-channel EEG (resampling to 250 Hz, 1-45 Hz bandpass, line notch,
    CAR if >=4 channels, Welch PSD) and return normalized PSD, per-channel spectra, & features.
    """
    arr = np.atleast_2d(np.asarray(eeg_uv, dtype=np.float64))
    max_samp = int(round(max_sec * fs_hz))
    if arr.shape[1] > max_samp:
        arr = arr[:, :max_samp]

    ch_sd = np.nanstd(arr, axis=1)
    good = np.isfinite(ch_sd) & (ch_sd > 1e-8)
    if good.sum() == 0:
        raise ValueError("Uploaded EEG contains no non-flat finite channels.")
    if ch_names is not None and len(ch_names) == arr.shape[0]:
        ch_names_good = [str(ch_names[i]).strip() or f"Ch{i+1}" for i, ok in enumerate(good) if ok]
    else:
        ch_names_good = [f"Ch{i+1}" for i in range(int(good.sum()))]
    arr = arr[good]
    arr = np.nan_to_num(arr, nan=0.0)
    arr -= np.mean(arr, axis=1, keepdims=True)

    # Resample to ~250 Hz cleanly
    if fs_hz >= 4500.0:
        arr = decimate(arr, 5, ftype="fir", axis=-1, zero_phase=True)
        arr = decimate(arr, 4, ftype="fir", axis=-1, zero_phase=True)
        fs_out = fs_hz / 20.0
    elif abs(fs_hz - 250.0) > 5.0 and fs_hz > 100.0:
        up = 250
        down = int(round(fs_hz))
        arr = resample_poly(arr, up, down, axis=-1)
        fs_out = 250.0
    else:
        fs_out = float(fs_hz)

    if arr.shape[0] >= 4:
        arr -= np.mean(arr, axis=0, keepdims=True)

    sos_bp = butter(4, [1.0, min(45.0, 0.45 * fs_out)], btype="band", fs=fs_out, output="sos")
    arr = sosfiltfilt(sos_bp, arr, axis=-1)
    if 0 < line_freq_hz < 0.45 * fs_out:
        b_n, a_n = iirnotch(line_freq_hz, 30.0, fs=fs_out)
        arr = filtfilt(b_n, a_n, arr, axis=-1)

    nper = max(128, min(arr.shape[1] // 2, int(round(2.0 * fs_out))))
    freqs_all, P = welch(arr, fs=fs_out, nperseg=nper, noverlap=nper // 2, axis=-1, detrend="constant")
    Pm = np.mean(P, axis=0)
    m_145 = (freqs_all >= 1.0) & (freqs_all <= 45.0)
    freqs = freqs_all[m_145]
    Pm = np.maximum(Pm[m_145], 1e-18)
    Pm_norm = Pm / (np.trapezoid(Pm, freqs) + 1e-20)

    def band_rel(lo: float, hi: float) -> float:
        m = (freqs >= lo) & (freqs <= hi)
        return float(np.trapezoid(Pm_norm[m], freqs[m]))

    def band_log(lo: float, hi: float) -> float:
        return float(np.log10(max(band_rel(lo, hi), 1e-12)))

    m_ap = (freqs >= 5.0) & (freqs <= 40.0)
    slope, _ = np.polyfit(np.log10(freqs[m_ap]), np.log10(Pm_norm[m_ap] + 1e-20), 1)
    feats = {
        "log_theta": band_log(4.0, 8.0),
        "log_alpha": band_log(8.0, 13.0),
        "log_beta": band_log(13.0, 30.0),
        "log_gamma": band_log(30.0, 45.0),
        "aperiodic_1f_exp": float(-slope),
    }
    rel_bands = {
        "delta (1-4 Hz)": band_rel(1.0, 4.0),
        "theta (4-8 Hz)": band_rel(4.0, 8.0),
        "alpha (8-13 Hz)": band_rel(8.0, 13.0),
        "beta (13-30 Hz)": band_rel(13.0, 30.0),
        "gamma (30-45 Hz)": band_rel(30.0, 45.0),
    }

    # Per-channel spectral biomarkers for exploratory spatial hotspot ranking
    P_145 = np.maximum(P[:, m_145], 1e-18)
    m_slow = (freqs >= 1.0) & (freqs <= 8.0)
    m_alpha = (freqs >= 8.0) & (freqs <= 13.0)
    m_fast = (freqs >= 13.0) & (freqs <= 45.0)
    log_f_ap = np.log10(freqs[m_ap])
    channel_spectra: List[Dict[str, object]] = []
    for ci, ch_lbl in enumerate(ch_names_good):
        pc = P_145[ci]
        pc_norm = pc / (np.trapezoid(pc, freqs) + 1e-20)
        sl_c, _ = np.polyfit(log_f_ap, np.log10(pc_norm[m_ap] + 1e-20), 1)
        channel_spectra.append({
            "electrode": str(ch_lbl),
            "chi": round(float(-sl_c), 4),
            "slow_frac": round(float(np.trapezoid(pc_norm[m_slow], freqs[m_slow])), 4),
            "alpha_frac": round(float(np.trapezoid(pc_norm[m_alpha], freqs[m_alpha])), 4),
            "fast_frac": round(float(np.trapezoid(pc_norm[m_fast], freqs[m_fast])), 4),
        })

    return {
        "eeg_proc": arr,
        "ch_names_good": ch_names_good,
        "fs_out": fs_out,
        "n_channels": int(arr.shape[0]),
        "duration_sec": float(arr.shape[1] / fs_out),
        "freqs": freqs,
        "psd_norm": Pm_norm,
        "features": feats,
        "rel_bands": rel_bands,
        "channel_spectra": channel_spectra,
    }


REGION_MAP_1020: Dict[str, Tuple[str, str]] = {
    "FP1": ("Left Prefrontal (DLPFC proxy)", "Prefrontal Izquierda (proxy DLPFC)"),
    "FP2": ("Right Prefrontal (DLPFC proxy)", "Prefrontal Derecha (proxy DLPFC)"),
    "FPZ": ("Medial Prefrontal", "Prefrontal Medial"),
    "AF3": ("Left Anterior Frontal", "Frontal Anterior Izquierda"),
    "AF4": ("Right Anterior Frontal", "Frontal Anterior Derecha"),
    "AF7": ("Left Frontolateral", "Frontolateral Izquierda"),
    "AF8": ("Right Frontolateral", "Frontolateral Derecha"),
    "F3": ("Left Dorsolateral Frontal (L-DLPFC)", "Frontal Dorsolateral Izquierda (DLPFC-Izq)"),
    "F4": ("Right Dorsolateral Frontal (R-DLPFC)", "Frontal Dorsolateral Derecha (DLPFC-Der)"),
    "FZ": ("Medial Frontal / SMA", "Frontal Medial / AMS"),
    "F7": ("Left Inferior Frontal", "Frontal Inferior Izquierda"),
    "F8": ("Right Inferior Frontal", "Frontal Inferior Derecha"),
    "FC1": ("Left Premotor", "Premotora Izquierda"),
    "FC2": ("Right Premotor", "Premotora Derecha"),
    "FC3": ("Left Premotor / Motor", "Premotora / Motora Izquierda"),
    "FC4": ("Right Premotor / Motor", "Premotora / Motora Derecha"),
    "FC5": ("Left Fronto-Central", "Frontocentral Izquierda"),
    "FC6": ("Right Fronto-Central", "Frontocentral Derecha"),
    "FCZ": ("Medial Premotor / SMA", "Premotora Medial / AMS"),
    "C3": ("Left Primary Motor (M1)", "Motora Primaria Izquierda (M1)"),
    "C4": ("Right Primary Motor (M1)", "Motora Primaria Derecha (M1)"),
    "CZ": ("Vertex / Bilateral Motor (M1)", "Vértex / Motora Bilateral (M1)"),
    "T3": ("Left Anterior Temporal", "Temporal Anterior Izquierda"),
    "T4": ("Right Anterior Temporal", "Temporal Anterior Derecha"),
    "T7": ("Left Temporal", "Temporal Izquierda"),
    "T8": ("Right Temporal", "Temporal Derecha"),
    "CP1": ("Left Centro-Parietal", "Centroparietal Izquierda"),
    "CP2": ("Right Centro-Parietal", "Centroparietal Derecha"),
    "CP5": ("Left Temporo-Parietal", "Temporoparietal Izquierda"),
    "CP6": ("Right Temporo-Parietal", "Temporoparietal Derecha"),
    "P3": ("Left Posterior Parietal", "Parietal Posterior Izquierda"),
    "P4": ("Right Posterior Parietal", "Parietal Posterior Derecha"),
    "PZ": ("Medial Parietal (Precuneus proxy)", "Parietal Medial (proxy Precúneo)"),
    "P7": ("Left Posterior Temporal (T5)", "Temporal Posterior Izquierda (T5)"),
    "T5": ("Left Posterior Temporal", "Temporal Posterior Izquierda"),
    "P8": ("Right Posterior Temporal (T6)", "Temporal Posterior Derecha (T6)"),
    "T6": ("Right Posterior Temporal", "Temporal Posterior Derecha"),
    "O1": ("Left Occipital", "Occipital Izquierda"),
    "O2": ("Right Occipital", "Occipital Derecha"),
    "OZ": ("Medial Occipital", "Occipital Medial"),
}


def _clean_electrode_region(label: str) -> Tuple[str, str]:
    key = label.upper().replace("EEG", "").replace("-REF", "").replace("-LE", "").replace("-AVG", "").strip()
    if key in REGION_MAP_1020:
        return REGION_MAP_1020[key]
    for k, reg in REGION_MAP_1020.items():
        if key.startswith(k):
            return reg
    return (f"Scalp Channel ({label})", f"Canal de Cuero Cabelludo ({label})")


def rank_candidate_electrodes(
    spec_target: Mapping[str, object],
    spectral_profile: Mapping[str, object],
    spec_baseline: Optional[Mapping[str, object]] = None,
    top_k: int = 5,
) -> Dict[str, object]:
    """
    Rank 10-20 scalp electrodes by focal aperiodic 1/f shift and fast/slow spectral excess
    matching the inferred global E/I excitability profile (exploratory Step 2 -> Step 3 bridge).
    """
    ch_list = list(spec_target.get("channel_spectra", []))
    pkey = str(spectral_profile.get("profile_key", "balanced"))
    has_base = spec_baseline is not None and len(spec_baseline.get("channel_spectra", [])) > 0
    base_map: Dict[str, float] = {}
    if has_base:
        for bch in spec_baseline["channel_spectra"]:
            base_map[str(bch["electrode"]).upper()] = float(bch["chi"])

    if pkey == "hyper":
        dir_en = "Exploratory Inhibitory Focus (cTBS / 1 Hz)"
        dir_es = "Foco Inhibitorio Exploratorio (cTBS / 1 Hz)"
    elif pkey == "hypo":
        dir_en = "Exploratory Excitatory Focus (iTBS 100–110% RMT)"
        dir_es = "Foco Excitatorio Exploratorio (iTBS 100–110% RMT)"
    else:
        dir_en = "Balanced Region (No Unidirectional Shift)"
        dir_es = "Región Balanceada (Sin Modulación Unidireccional)"

    enriched = []
    for item in ch_list:
        el = str(item["electrode"])
        chi_t = float(item["chi"])
        if has_base and el.upper() in base_map:
            d_chi = chi_t - base_map[el.upper()]
        else:
            d_chi = chi_t - 1.65  # Deviation from typical resting cortical ~1.65 slope
        reg_en, reg_es = _clean_electrode_region(el)
        enriched.append({
            "electrode": el,
            "region_en": reg_en,
            "region_es": reg_es,
            "chi": round(chi_t, 3),
            "delta_chi": round(float(d_chi), 3),
            "slow_pct": round(float(item["slow_frac"]) * 100.0, 1),
            "fast_pct": round(float(item["fast_frac"]) * 100.0, 1),
            "alpha_pct": round(float(item["alpha_frac"]) * 100.0, 1),
            "direction_en": dir_en,
            "direction_es": dir_es,
        })

    if pkey == "hyper":
        enriched.sort(key=lambda r: (r["delta_chi"] if has_base else r["chi"], -r["fast_pct"]))
    elif pkey == "hypo":
        enriched.sort(key=lambda r: (-r["delta_chi"] if has_base else -r["chi"], -r["slow_pct"]))
    else:
        enriched.sort(key=lambda r: (-abs(r["delta_chi"]), -r["alpha_pct"]))

    top = []
    for idx, row in enumerate(enriched[:max(1, min(top_k, len(enriched)))], start=1):
        row["rank"] = idx
        top.append(row)

    primary = top[0] if top else None
    note_en = (
        "Exploratory sensor-level spectral ranking only (not clinical coil navigation or source localization; TMS targeting requires MRI/neuronavigation)."
    )
    note_es = (
        "Clasificación espectral exploratoria por sensor (no constituye neuronavegación ni localización clínica; la estimulación TMS real requiere RM/neuronavegación)."
    )
    return {
        "top_candidates": top,
        "primary_hotspot": primary,
        "n_channels_ranked": len(enriched),
        "has_paired_baseline": bool(has_base),
        "note_en": note_en,
        "note_es": note_es,
    }


def interpolate_rmt_prior(
    priors_dict: Mapping[str, dict],
    protocol_base: str,
    rmt_pct: float = 100.0,
) -> Tuple[Dict[str, float], float]:
    """Return live CellGemma delta_theta (interpolating % RMT if protocol has 80/100/110/120 keys)."""
    if protocol_base in priors_dict:
        rec = priors_dict[protocol_base]
        return dict(rec["delta_theta"]), float(rec.get("virtual_conc_uM", 1.0))

    anchors = [80.0, 100.0, 110.0, 120.0]
    avail = [r for r in anchors if f"{protocol_base}_{int(r)}RMT" in priors_dict]
    if not avail:
        first_k = next(iter(priors_dict))
        return dict(priors_dict[first_k]["delta_theta"]), 1.0

    r_clamped = float(np.clip(rmt_pct, avail[0], avail[-1]))
    vecs = np.array([[priors_dict[f"{protocol_base}_{int(r)}RMT"]["delta_theta"][k] for k in ("NMDA", "AMPA", "GABA_A", "GABA_B_K", "Excitability_Plasticity")] for r in avail])
    out_dt = {}
    for j, k in enumerate(("NMDA", "AMPA", "GABA_A", "GABA_B_K", "Excitability_Plasticity")):
        out_dt[k] = float(np.interp(r_clamped, avail, vecs[:, j]))
    base_100 = float(priors_dict.get(f"{protocol_base}_100RMT", {}).get("virtual_conc_uM", 1.0))
    return out_dt, rmt_to_virtual_concentration(rmt_pct=rmt_pct, base_conc_uM=base_100, pulses=600)


def analyze_eeg_neuronai_vs_ncgnet(
    target_feats: Mapping[str, float],
    priors_dict: Mapping[str, dict],
    protocol_base: str,
    rmt_pct: float = 100.0,
    baseline_feats: Optional[Mapping[str, float]] = None,
    run_mcmc_flag: bool = False,
    n_mcmc: int = 800,
) -> Dict[str, object]:
    """
    Head-to-head NeuronAI Only (free E/I gain fit) vs. NCG-Net (live CellGemma prior
    + Bayesian MAP/MCMC alpha_k >= 0) evaluation on an uploaded or bundled EEG spectrum.
    """
    basal = BasalNeuralMassParams()
    f_grid, psd0, f0_dict = compute_eeg_psd_and_features({k: 1.0 for k in FAMILIES}, basal)
    y_model_0 = np.array([f0_dict[k] for k in FEATURE_KEYS], dtype=float)
    y_target = np.array([float(target_feats[k]) for k in FEATURE_KEYS], dtype=float)

    if baseline_feats is not None:
        y_base = np.array([float(baseline_feats[k]) for k in FEATURE_KEYS], dtype=float)
        y_rel = y_target - y_base
    else:
        # Preserve shape + 1/f exponent by aligning only aggregate 4-band log-power level
        offset = float(np.mean(y_target[:4]) - np.mean(y_model_0[:4]))
        y_aligned = y_target.copy()
        y_aligned[:4] -= offset
        y_rel = y_aligned - y_model_0

    # 1. NeuronAI Only: unconstrained free gains in [0.15, 2.50]^4
    def obj_nai(g_vec: np.ndarray) -> float:
        gd = {fam: float(g_vec[i]) for i, fam in enumerate(FAMILIES)}
        _, _, fm = compute_eeg_psd_and_features(gd, basal)
        ym = np.array([fm[k] for k in FEATURE_KEYS], dtype=float) - y_model_0
        return float(np.sum((y_rel - ym) ** 2) + 0.05 * np.sum((g_vec - 1.0) ** 2))

    res_nai = minimize(obj_nai, np.ones(4), method="L-BFGS-B", bounds=[(0.15, 2.50)] * 4)
    g_nai = {fam: float(res_nai.x[i]) for i, fam in enumerate(FAMILIES)}
    _, psd_nai, feat_nai = compute_eeg_psd_and_features(g_nai, basal)
    y_pred_nai = np.array([feat_nai[k] for k in FEATURE_KEYS], dtype=float) - y_model_0

    # 2. NCG-Net: live CellGemma directional prior + Bayesian MAP alpha_k >= 0
    delta_theta, virt_conc = interpolate_rmt_prior(priors_dict, protocol_base, rmt_pct=rmt_pct)
    inv = BayesianEEGInverter(delta_theta=delta_theta, basal=basal, prior_scale=0.65)
    obs_dict = {k: float(y_model_0[i] + y_rel[i]) for i, k in enumerate(FEATURE_KEYS)}
    alpha_map, diag_map = inv.fit_map(obs_dict)
    g_ncg = apply_molecular_prior(alpha_map, delta_theta)
    _, psd_ncg, feat_ncg = compute_eeg_psd_and_features(g_ncg, basal)
    y_pred_ncg = np.array([feat_ncg[k] for k in FEATURE_KEYS], dtype=float) - y_model_0

    mcmc_res = None
    if run_mcmc_flag:
        mcmc_res = inv.sample_mcmc(obs_dict, alpha_init=alpha_map, n_samples=n_mcmc, burn_in=250)

    def metrics(y_obs_v: np.ndarray, y_hat_v: np.ndarray) -> Tuple[float, float]:
        rmse = float(np.sqrt(np.mean((y_obs_v - y_hat_v) ** 2)))
        ss_r = float(np.sum((y_obs_v - y_hat_v) ** 2))
        ss_t = float(np.sum((y_obs_v - np.mean(y_obs_v)) ** 2) + 1e-12)
        return rmse, float(1.0 - ss_r / ss_t)

    rmse_nai, r2_nai = metrics(y_rel, y_pred_nai)
    rmse_ncg, r2_ncg = metrics(y_rel, y_pred_ncg)

    psd0_n = psd0 / (np.trapezoid(psd0, f_grid) + 1e-20)
    psd_nai_n = psd_nai / (np.trapezoid(psd_nai, f_grid) + 1e-20)
    psd_ncg_n = psd_ncg / (np.trapezoid(psd_ncg, f_grid) + 1e-20)

    ei_ncg = compute_synaptic_ei_ratio(g_ncg)
    ei_nai = compute_synaptic_ei_ratio(g_nai)
    spectral_profile = classify_eeg_excitability_profile(
        chi_aperiodic=float(target_feats["aperiodic_1f_exp"]),
        ei_ratio_ncgnet=ei_ncg,
        has_paired_baseline=(baseline_feats is not None),
    )
    hh_bridge_preset = map_eeg_profile_to_hh_preset(g_ncg, spectral_profile)

    return {
        "freqs": f_grid,
        "psd_basal_norm": psd0_n,
        "psd_neuronai_norm": psd_nai_n,
        "psd_ncgnet_norm": psd_ncg_n,
        "y_rel_obs": y_rel,
        "y_rel_neuronai": y_pred_nai,
        "y_rel_ncgnet": y_pred_ncg,
        "g_neuronai": g_nai,
        "g_ncgnet": g_ncg,
        "ei_ratio_ncgnet": ei_ncg,
        "ei_ratio_neuronai": ei_nai,
        "spectral_profile": spectral_profile,
        "hh_bridge_preset": hh_bridge_preset,
        "alpha_map": {fam: float(alpha_map[i]) for i, fam in enumerate(FAMILIES)},
        "delta_theta": delta_theta,
        "virtual_conc_uM": float(virt_conc),
        "rmse_neuronai": rmse_nai,
        "r2_neuronai": r2_nai,
        "rmse_ncgnet": rmse_ncg,
        "r2_ncgnet": r2_ncg,
        "valid_neuronai": all(0.15 <= v <= 2.50 for v in g_nai.values()),
        "valid_ncgnet": all(0.15 <= v <= 2.50 for v in g_ncg.values()),
        "mcmc_summary": mcmc_res["posterior_summary"] if mcmc_res else None,
        "mcmc_acceptance": mcmc_res["acceptance_rate"] if mcmc_res else None,
    }


# ---------------------------------------------------------------------------
# 4. Exporter for 6 Real OpenNeuro CC0 Test EEG Recordings (.edf)
# ---------------------------------------------------------------------------
def _stream_openneuro_segment_to_edf(
    vhdr_key: str,
    out_edf: Path,
    subject_label: str,
    condition_label: str,
    line_freq_hz: float,
    window_sec: float = 30.0,
    max_ch: int = 19,
) -> Dict[str, object]:
    from run_eeg_benchmarks import list_s3_keys, parse_vhdr, parse_vmrk_tms_samples

    dataset = vhdr_key.split("/")[0]
    prefix = "/".join(vhdr_key.split("/")[:2]) + "/"
    size_map = dict(list_s3_keys(prefix))
    vhdr_txt = urllib.request.urlopen(f"{S3_BASE}/{urllib.parse.quote(vhdr_key)}", timeout=30).read().decode("utf-8", errors="replace")
    meta = parse_vhdr(vhdr_txt)
    n_ch, fs = meta["n_ch"], meta["fs"]

    base_dir = vhdr_key.rsplit("/", 1)[0]
    eeg_key = f"{base_dir}/{meta['data_file']}" if meta["data_file"] else vhdr_key.replace(".vhdr", ".eeg")
    vmrk_key = vhdr_key.replace(".vhdr", ".vmrk")
    chan_key = vhdr_key.replace("_eeg.vhdr", "_channels.tsv")

    total_samples = size_map[eeg_key] // (4 * n_ch)
    win_samp = min(int(round(window_sec * fs)), total_samples)
    tms_samples = np.array([], dtype=np.int64)
    if vmrk_key in size_map:
        try:
            vmrk_txt = urllib.request.urlopen(f"{S3_BASE}/{urllib.parse.quote(vmrk_key)}", timeout=20).read().decode("utf-8", errors="replace")
            tms_samples = parse_vmrk_tms_samples(vmrk_txt)
        except Exception:
            pass

    if len(tms_samples) >= 3:
        anchor = int(tms_samples[min(len(tms_samples) - 1, max(0, len(tms_samples) // 5))])
        start_samp = max(0, min(total_samples - win_samp, anchor - int(2.0 * fs)))
    else:
        start_samp = min(int(20.0 * fs), max(0, total_samples - win_samp))
    end_samp = start_samp + win_samp
    b0, b1 = start_samp * 4 * n_ch, end_samp * 4 * n_ch - 1
    req = urllib.request.Request(f"{S3_BASE}/{urllib.parse.quote(eeg_key)}", headers={"Range": f"bytes={b0}-{b1}", "User-Agent": "NCG-Net/1.1.0"})
    raw_bytes = urllib.request.urlopen(req, timeout=120).read()
    arr = np.frombuffer(raw_bytes, dtype="<f4")
    n_read = len(arr) // n_ch
    eeg = arr[: n_read * n_ch].reshape(n_read, n_ch).T.astype(np.float64)

    ch_names = [f"Ch{i+1}" for i in range(n_ch)]
    keep_idx = list(range(n_ch))
    if chan_key in size_map:
        try:
            lines = urllib.request.urlopen(f"{S3_BASE}/{urllib.parse.quote(chan_key)}", timeout=20).read().decode("utf-8", errors="replace").splitlines()
            hdr = lines[0].split("\t")
            n_idx = hdr.index("name") if "name" in hdr else 0
            t_idx = hdr.index("type") if "type" in hdr else -1
            s_idx = hdr.index("status") if "status" in hdr else -1
            ch_names = []
            keep_idx = []
            for ci, ln in enumerate(lines[1 : n_ch + 1]):
                cols = ln.split("\t")
                ch_names.append(cols[n_idx].strip())
                ok_t = t_idx < 0 or cols[t_idx].strip().upper() in ("EEG", "")
                ok_s = s_idx < 0 or cols[s_idx].strip().lower() != "bad"
                if ok_t and ok_s:
                    keep_idx.append(ci)
        except Exception:
            pass

    # Prefer canonical 10-20 channels if available
    pref_1020 = ["Fp1", "Fp2", "F7", "F3", "Fz", "F4", "F8", "T7", "C3", "Cz", "C4", "T8", "P7", "P3", "Pz", "P4", "P8", "O1", "O2"]
    chosen = [i for i in keep_idx if ch_names[i] in pref_1020]
    if len(chosen) < 8:
        chosen = keep_idx[:max_ch]
    else:
        chosen = chosen[:max_ch]

    eeg = eeg[chosen]
    sel_names = [ch_names[i] for i in chosen]
    # Remove TMS discharge pulses cleanly before 250 Hz decimation
    local_tms = tms_samples[(tms_samples >= start_samp) & (tms_samples < end_samp)] - start_samp
    for pk in local_tms:
        i0, i1 = max(1, int(pk) - int(0.005 * fs)), min(eeg.shape[1] - 2, int(pk) + int(0.025 * fs))
        if i1 > i0:
            t_lin = np.linspace(0.0, 1.0, i1 - i0)
            eeg[:, i0:i1] = eeg[:, i0 - 1 : i0] + (eeg[:, i1 : i1 + 1] - eeg[:, i0 - 1 : i0]) * t_lin[None, :]

    eeg -= np.mean(eeg, axis=1, keepdims=True)
    eeg = detrend(eeg, type="linear", axis=-1)
    eeg = decimate(eeg, 5, ftype="fir", axis=-1, zero_phase=True)
    eeg = decimate(eeg, 4, ftype="fir", axis=-1, zero_phase=True)
    fs_out = fs / 20.0
    eeg = np.nan_to_num(eeg, nan=0.0)
    write_edf_16bit(out_edf, eeg, sel_names, fs_hz=fs_out, subject_id=subject_label, recording_info=f"Startdate 01-JAN-2026 X X {dataset}_{condition_label}")
    return {
        "filename": out_edf.name,
        "dataset": dataset,
        "doi": "10.18112/openneuro.ds005620.v1.0.0" if dataset == "ds005620" else "10.18112/openneuro.ds005779.v1.0.1",
        "license": "CC0",
        "subject": subject_label,
        "condition": condition_label,
        "n_channels": len(sel_names),
        "fs_hz": fs_out,
        "line_freq_hz": line_freq_hz,
        "duration_sec": round(eeg.shape[1] / fs_out, 1),
    }


def export_real_cc0_samples() -> Path:
    from run_eeg_benchmarks import list_s3_keys

    SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
    s5620 = [k for k, _ in list_s3_keys("ds005620/sub-1016/") if k.endswith(".vhdr")]
    s5779 = [k for k, _ in list_s3_keys("ds005779/sub-01/") if k.endswith(".vhdr")]

    specs = [
        (next(k for k in s5620 if "task-awake_acq-EC" in k), "ds005620_sub-1016_awake_rest.edf", "sub-1016", "awake_rest", 50.0),
        (next(k for k in s5620 if "task-sed2_acq-rest_run-1" in k), "ds005620_sub-1016_propofol_sed2.edf", "sub-1016", "propofol_sed2", 50.0),
        (next(k for k in s5620 if "task-sed_acq-tms_run-1" in k), "ds005620_sub-1016_propofol_tms.edf", "sub-1016", "propofol_tms", 50.0),
        (next(k for k in s5779 if "task-resting_" in k), "ds005779_sub-01_resting.edf", "sub-01", "resting", 60.0),
        (next(k for k in s5779 if "task-testinghigh110RMT_" in k), "ds005779_sub-01_tms_110RMT.edf", "sub-01", "tms_110RMT", 60.0),
        (next(k for k in s5779 if "task-testinghigh120RMT_" in k), "ds005779_sub-01_tms_120RMT.edf", "sub-01", "tms_120RMT", 60.0),
    ]
    rows = []
    for key, fname, subj, cond, lfreq in specs:
        out_p = SAMPLES_DIR / fname
        print(f"[eeg_io] Exporting real CC0 sample -> {out_p.name}...", flush=True)
        rows.append(_stream_openneuro_segment_to_edf(key, out_p, subj, cond, lfreq))
    man_p = SAMPLES_DIR / "MANIFEST_SAMPLES.csv"
    pd.DataFrame(rows).to_csv(man_p, index=False)
    print(f"[eeg_io] Exported {len(rows)} real CC0 .edf samples & manifest in {SAMPLES_DIR}", flush=True)
    return man_p


def main():
    parser = argparse.ArgumentParser(description="NCG-Net Universal EEG I/O & Sample Exporter")
    parser.add_argument("--export-real-samples", action="store_true", help="Stream and export 6 real OpenNeuro CC0 .edf samples")
    args = parser.parse_args()
    if args.export_real_samples:
        export_real_cc0_samples()


if __name__ == "__main__":
    main()
