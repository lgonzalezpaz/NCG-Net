#!/usr/bin/env python3
"""
NCG-Net Phase 2 — Real Allen Institute Patch-seq Downloader, Raw NWB ipfx Feature
Extractor, Ortholog Mapper, and Donor-Grouped Manifest Builder.

Sources (100% public, de-identified):
  1. Mouse visual cortex GABAergic (Gouwens et al., 2020):
     - DANDI:000020 v0.210913.1639 (.nwb electrophysiology traces)
     - NeMO Archive SMART-seq raw counts (20200513_Mouse_PatchSeq_Release_count.csv.tar)
       & metadata (20200625_patchseq_metadata_mouse.csv.tar)
  2. Human cortical GABAergic (Lee et al., 2023):
     - DANDI:000636 v0.241120.0510 (.nwb traces for pilot raw audit & Figure 1)
     - AllenInstitute/human_patchseq_gaba (LeeDalley_ephys_fx.csv, metadata, complete_patchseq_data_sets1/2.RData)
  3. Human cortical L2/3 pyramidal (Berg et al., 2021):
     - AllenInstitute/patchseq_human_L23 (human_mouse_ephys_all_0127.csv, consolidated metadata,
       ortholog_table_20191122.csv, input_patchseq_data_sets.RData)

100% GUI-decoupled CLI/library module.

Copyright (c) 2026 Alvarado, Cardozo-Urdaneta, Lossada, Delgado, Quintero, González-Paz (CBM-IVIC).
Licensed under the Apache License, Version 2.0.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import io
import json
from pathlib import Path
import tarfile
import time
from typing import Dict, List, Optional, Sequence, Tuple
import urllib.request

import h5py
from huggingface_hub import hf_hub_download
from ipfx.feature_extractor import SpikeFeatureExtractor, SpikeTrainFeatureExtractor
import ipfx.subthresh_features as sf
import numpy as np
import pandas as pd
import rdata
from scipy import stats
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
EMP_DIR = DATA_DIR / "empirical"
RAW_DIR = EMP_DIR / "raw"
RES_DIR = ROOT / "results" / "phase2_empirical"

TRAIT_NAMES = [
    "spike_width_ms",
    "rheobase_pA",
    "tau_m_ms",
    "fi_slope_Hz_nA",
    "fast_ahp_mV",
    "adaptation_idx",
]

GENE_PANEL = [
    "SCN1A", "SCN2A", "SCN8A", "SCN1B",
    "KCNC1", "KCNC2", "KCNA1", "KCND2",
    "KCNQ2", "KCNQ3", "KCNN2", "KCNMA1",
    "HCN1", "HCN2", "KCNK2",
    "CACNA1A", "CACNA1B", "CACNA1E",
    "GABRA1", "GABRB2", "GRIA2", "GRIN2B", "PVALB", "SST",
]

RAW_URLS = {
    "20200625_patchseq_metadata_mouse.csv.tar": "https://data.nemoarchive.org/other/AIBS/AIBS_patchseq/transcriptome/scell/SMARTseq/processed/analysis/20200611/20200625_patchseq_metadata_mouse.csv.tar",
    "20200513_Mouse_PatchSeq_Release_count.csv.tar": "https://data.nemoarchive.org/other/AIBS/AIBS_patchseq/transcriptome/scell/SMARTseq/processed/analysis/20200611/20200513_Mouse_PatchSeq_Release_count.csv.tar",
    "PatchSeq_EP_features.csv": "https://raw.githubusercontent.com/smilies-polito/NSS/public/data/PatchSeqDataset/PatchSeq_EP_features.csv",
    "LeeDalley_ephys_fx.csv": "https://raw.githubusercontent.com/AllenInstitute/human_patchseq_gaba/main/data/LeeDalley_ephys_fx.csv",
    "LeeDalley_manuscript_metadata_v2.csv": "https://raw.githubusercontent.com/AllenInstitute/human_patchseq_gaba/main/data/LeeDalley_manuscript_metadata_v2.csv",
    "DataS1_Donor_table.csv": "https://raw.githubusercontent.com/AllenInstitute/human_patchseq_gaba/main/data/DataS1_Donor_table.csv",
    "complete_patchseq_data_sets1.RData": "https://raw.githubusercontent.com/AllenInstitute/human_patchseq_gaba/main/data/complete_patchseq_data_sets1.RData",
    "complete_patchseq_data_sets2.RData": "https://raw.githubusercontent.com/AllenInstitute/human_patchseq_gaba/main/data/complete_patchseq_data_sets2.RData",
    "human_mouse_ephys_all_0127.csv": "https://raw.githubusercontent.com/AllenInstitute/patchseq_human_L23/master/data/human_mouse_ephys_all_0127.csv",
    "human_IVSCC_excitatory_L23_consolidated_0131.csv": "https://raw.githubusercontent.com/AllenInstitute/patchseq_human_L23/master/data/human_IVSCC_excitatory_L23_consolidated_0131.csv",
    "ortholog_table_20191122.csv": "https://raw.githubusercontent.com/AllenInstitute/patchseq_human_L23/master/data/ortholog_table_20191122.csv",
    "input_patchseq_data_sets.RData": "https://raw.githubusercontent.com/AllenInstitute/patchseq_human_L23/master/data/input_patchseq_data_sets.RData",
}


def ensure_raw_files() -> None:
    """Download public Patch-seq metadata, count archives, and RData files if missing."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    for fname, url in RAW_URLS.items():
        dest = RAW_DIR / fname
        if not dest.exists():
            print(f"[patchseq_loader] Downloading {fname} ...")
            req = urllib.request.Request(url, headers={"User-Agent": "NCG-Net/1.1.0"})
            with urllib.request.urlopen(req, timeout=300) as r, open(dest, "wb") as f:
                while chunk := r.read(1 << 20):
                    f.write(chunk)
    meta_csv = RAW_DIR / "20200625_patchseq_metadata_mouse" / "20200625_patchseq_metadata_mouse.csv"
    if not meta_csv.exists():
        with tarfile.open(RAW_DIR / "20200625_patchseq_metadata_mouse.csv.tar", "r:*") as tf:
            tf.extractall(RAW_DIR)


def get_cellgemma_gene_vocab() -> List[str]:
    """Extract the official ordered human protein-coding gene token list from google/cellgemma-e4b."""
    tok_path = hf_hub_download("google/cellgemma-e4b", "tokenizer.json")
    tok_data = json.loads(Path(tok_path).read_text(encoding="utf-8"))
    added = [t.get("content", "") for t in tok_data.get("added_tokens", [])]
    # Gene tokens sit immediately after '<turn|>' / base control tokens and end before '<unused_extra_0>'
    genes = []
    started = False
    for tok in added:
        if tok == "<unused_extra_0>":
            break
        if started and "<" not in tok and "|" not in tok:
            genes.append(tok.upper())
        if tok == "<|end_of_thought|>" or tok == "<turn|>":
            started = True
    # Fallback using decoders/tahoe/mean_delta_global.json if needed, or union check
    if len(genes) < 15000:
        genes = [t.upper() for t in added if "<" not in t and "|" not in t and not t.startswith("unused") and t.isascii()]
    # Deduplicate preserving order
    seen = set()
    uniq_genes = []
    for g in genes:
        if g and g not in seen:
            seen.add(g)
            uniq_genes.append(g)
    return uniq_genes


def fetch_dandi_asset_index(dandiset: str, version: str) -> pd.DataFrame:
    """Query DANDI Archive API and cache the asset path/id mapping."""
    cache_p = EMP_DIR / f"dandi_{dandiset}_assets.csv"
    if cache_p.exists():
        return pd.read_csv(cache_p)
    rows = []
    url = f"https://api.dandiarchive.org/api/dandisets/{dandiset}/versions/{version}/assets/?page_size=500"
    while url:
        req = urllib.request.Request(url, headers={"User-Agent": "NCG-Net/1.1.0"})
        data = json.loads(urllib.request.urlopen(req, timeout=30).read().decode())
        for a in data["results"]:
            path = a["path"]
            ses_id = None
            if "_ses-" in path:
                try:
                    ses_id = int(path.split("_ses-")[1].split("_")[0])
                except ValueError:
                    ses_id = None
            rows.append(
                {
                    "asset_id": a["asset_id"],
                    "path": path,
                    "size_bytes": a["size"],
                    "session_id": ses_id,
                    "url": f"https://api.dandiarchive.org/api/assets/{a['asset_id']}/download/",
                }
            )
        url = data.get("next")
    df = pd.DataFrame(rows)
    df.to_csv(cache_p, index=False)
    return df


def extract_6_traits_from_nwb_bytes(
    nwb_bytes: bytes,
    capture_trace: bool = False,
) -> Tuple[Optional[Dict[str, float]], Optional[Dict[str, np.ndarray]]]:
    """
    Parse an Allen Institute NWB2 intracellular electrophysiology file in memory
    using h5py + ipfx to extract all 6 standardized intrinsic traits:
      [spike_width_ms, rheobase_pA, tau_m_ms, fi_slope_Hz_nA, fast_ahp_mV, adaptation_idx].
    """
    bio = io.BytesIO(nwb_bytes)
    with h5py.File(bio, "r") as f:
        sid = f["general/session_id"][()]
        if isinstance(sid, bytes):
            sid = sid.decode()
        sub_taus: List[float] = []
        ls_steps = []
        for k in f["acquisition"].keys():
            g = f["acquisition"][k]
            nt = g.attrs.get("neurodata_type", "")
            if isinstance(nt, bytes):
                nt = nt.decode()
            if "CurrentClamp" not in nt:
                continue
            sdesc = g.attrs.get("stimulus_description", "")
            if isinstance(sdesc, bytes):
                sdesc = sdesc.decode()
            s_up = sdesc.upper()
            is_sub = "SUBTHRESH" in s_up
            is_ls = any(
                tok in s_up
                for tok in ("X3LP_RHEO", "X4PS_SUPRATHRESH", "C1LS", "RHEOBASE_FINDER", "LONG_SQUARE", "X2LP_SEARCH")
            )
            if not (is_sub or is_ls):
                continue
            sk = k.replace("_AD0", "_DA0")
            if sk not in f["stimulus/presentation"]:
                continue
            rate = float(g["starting_time"].attrs.get("rate", 50000.0))
            v_conv = float(g["data"].attrs.get("conversion", 1.0)) * 1000.0
            i_conv = float(f["stimulus/presentation"][sk]["data"].attrs.get("conversion", 1.0)) * 1e12
            i_raw = f["stimulus/presentation"][sk]["data"][:] * i_conv
            base_i = float(np.median(i_raw[: min(len(i_raw), int(0.03 * rate))]))
            nz = np.where(np.abs(i_raw - base_i) > 3.0)[0]
            if len(nz) < int(0.2 * rate):
                continue
            splits = np.where(np.diff(nz) > int(0.005 * rate))[0] + 1
            blocks = [b for b in np.split(nz, splits) if len(b) >= int(0.35 * rate)]
            if not blocks:
                continue
            v_raw = g["data"][:] * v_conv
            t = np.arange(len(v_raw), dtype=np.float64) / rate
            for blk in blocks:
                i_amp = float(np.median(i_raw[blk])) - base_i
                t0, t1 = float(t[blk[0]]), float(t[blk[-1]])
                if is_sub and i_amp < -10.0 and t0 > 0.08:
                    try:
                        tau_s = sf.time_constant(
                            t,
                            v_raw.astype(float),
                            i_raw.astype(float),
                            t0,
                            t1,
                            baseline_interval=min(0.1, t0 * 0.7),
                            min_snr=3.0,
                        )
                        if np.isfinite(tau_s) and 0.001 < tau_s < 0.15:
                            sub_taus.append(float(tau_s * 1000.0))
                    except Exception:
                        pass
                elif is_ls and i_amp > 5.0:
                    ls_steps.append((i_amp, t, v_raw.astype(float), i_raw.astype(float), t0, t1, sdesc))

        if not ls_steps:
            return None, None
        ls_steps.sort(key=lambda x: x[0])

        rheo, sw_ms, fahp, adapt = np.nan, np.nan, np.nan, np.nan
        rates = []
        rep_trace = None
        for amp, t, v, i, t0, t1, _ in ls_steps:
            dt = float(t[1] - t[0])
            filt_khz = min(10.0, 0.45 * (1.0 / dt) / 1000.0)
            sfx = SpikeFeatureExtractor(filter=filt_khz, start=t0, end=min(t[-1], t1 + 0.01))
            sp = sfx.process(t, v, i)
            dur = max(t1 - t0, 1e-3)
            n_sp = len(sp)
            rates.append((amp, n_sp / dur))
            if n_sp > 0 and np.isnan(rheo):
                rheo = amp
                if np.isfinite(sp["width"]).any():
                    sw_ms = float(np.nanmedian(sp["width"]) * 1000.0)
                if np.isfinite(sp["fast_trough_v"]).any():
                    fahp = float(np.nanmedian(sp["fast_trough_v"] - sp["threshold_v"]))
            if n_sp >= 4:
                stfx = SpikeTrainFeatureExtractor(start=t0, end=t1)
                st = stfx.process(t, v, i, sp)
                if np.isfinite(st["adapt"]) and np.isnan(adapt):
                    adapt = float(st["adapt"])
                if capture_trace and rep_trace is None:
                    # Crop [t0 - 0.10, t1 + 0.10] downsampled to ~10 kHz for clean Figure 1 plotting
                    m_win = (t >= max(0.0, t0 - 0.10)) & (t <= min(t[-1], t1 + 0.10))
                    stride = max(1, int(round((1.0 / dt) / 10000.0)))
                    rep_trace = {
                        "t_ms": ((t[m_win][::stride] - max(0.0, t0 - 0.10)) * 1000.0).astype(np.float32),
                        "v_mV": v[m_win][::stride].astype(np.float32),
                        "i_amp_pA": np.float32(amp),
                    }

        # Fallback adaptation from highest-firing sweep if <4 spikes on lower steps
        if np.isnan(adapt):
            for amp, t, v, i, t0, t1, _ in reversed(ls_steps):
                dt = float(t[1] - t[0])
                filt_khz = min(10.0, 0.45 * (1.0 / dt) / 1000.0)
                sfx = SpikeFeatureExtractor(filter=filt_khz, start=t0, end=min(t[-1], t1 + 0.01))
                sp = sfx.process(t, v, i)
                if len(sp) >= 3:
                    st = SpikeTrainFeatureExtractor(start=t0, end=t1).process(t, v, i, sp)
                    if np.isfinite(st["adapt"]):
                        adapt = float(st["adapt"])
                        break
                if capture_trace and rep_trace is None and len(sp) >= 1:
                    m_win = (t >= max(0.0, t0 - 0.10)) & (t <= min(t[-1], t1 + 0.10))
                    stride = max(1, int(round((1.0 / dt) / 10000.0)))
                    rep_trace = {
                        "t_ms": ((t[m_win][::stride] - max(0.0, t0 - 0.10)) * 1000.0).astype(np.float32),
                        "v_mV": v[m_win][::stride].astype(np.float32),
                        "i_amp_pA": np.float32(amp),
                    }

        pos = [(a, r) for a, r in rates if r > 0]
        if len(pos) >= 2:
            fi = float(np.polyfit([p[0] / 1000.0 for p in pos], [p[1] for p in pos], 1)[0])
        elif len(pos) == 1:
            fi = float(pos[0][1] / max(pos[0][0] / 1000.0, 1e-3))
        else:
            fi = np.nan
        tau_ms = float(np.median(sub_taus)) if sub_taus else np.nan
        traits = {
            "session_id": int(sid) if str(sid).isdigit() else str(sid),
            "spike_width_ms": sw_ms,
            "rheobase_pA": rheo,
            "tau_m_ms": tau_ms,
            "fi_slope_Hz_nA": fi,
            "fast_ahp_mV": fahp,
            "adaptation_idx": adapt,
        }
        return traits, rep_trace


def _download_and_extract_one(row_dict: Dict) -> Optional[Dict]:
    url = row_dict["url"]
    for attempt in range(2):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "NCG-Net/1.1.0"})
            with urllib.request.urlopen(req, timeout=90) as r:
                raw_bytes = r.read()
            traits, _ = extract_6_traits_from_nwb_bytes(raw_bytes, capture_trace=False)
            if traits is not None:
                traits["species"] = row_dict["species"]
                traits["session_id"] = int(row_dict["session_id"])
                traits["dandi_path"] = row_dict["path"]
                return traits
        except Exception:
            time.sleep(0.5)
    return None


def batch_extract_nwb_traits(tasks: List[Dict], cache_path: Path, max_workers: int = 10) -> pd.DataFrame:
    """Download & ipfx-extract NWB files concurrently with incremental disk caching."""
    if cache_path.exists():
        df_cache = pd.read_csv(cache_path)
    else:
        df_cache = pd.DataFrame(
            columns=["species", "session_id", "dandi_path"] + TRAIT_NAMES
        )

    done_keys = set(zip(df_cache["species"].astype(str), df_cache["session_id"].astype(int)))
    todo = [t for t in tasks if (str(t["species"]), int(t["session_id"])) not in done_keys]
    if todo:
        print(f"[patchseq_loader] Streaming & ipfx-extracting {len(todo)} raw NWB files ({max_workers} threads)...")
        new_rows = []
        t0 = time.time()
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futs = [pool.submit(_download_and_extract_one, item) for item in todo]
            for idx, fut in enumerate(as_completed(futs), start=1):
                res = fut.result()
                if res is not None:
                    new_rows.append(res)
                if idx % 50 == 0 or idx == len(todo):
                    if new_rows:
                        df_cache = pd.concat([df_cache, pd.DataFrame(new_rows)], ignore_index=True)
                        df_cache = df_cache.drop_duplicates(subset=["species", "session_id"], keep="last")
                        df_cache.to_csv(cache_path, index=False)
                        new_rows.clear()
                    print(f"  NWB progress: {idx}/{len(todo)} ({time.time()-t0:.1f}s), cached valid={len(df_cache)}")
    return df_cache


def extract_representative_traces(
    mouse_df: pd.DataFrame,
    human_df: pd.DataFrame,
    assets_20: pd.DataFrame,
    assets_636: pd.DataFrame,
) -> Path:
    """Capture 3 authentic raw .nwb voltage traces (Mouse Pvalb, Mouse Sst, Human Interneuron/L23)."""
    out_npz = EMP_DIR / "representative_nwb_traces.npz"
    if out_npz.exists():
        return out_npz
    traces = {}
    a20_map = dict(zip(assets_20["session_id"].dropna().astype(int), assets_20["url"]))
    a636_map = dict(zip(assets_636["session_id"].dropna().astype(int), assets_636["url"]))

    for label, sub_df, amap in [
        ("mouse_Pvalb", mouse_df[mouse_df["subclass"] == "Pvalb"], a20_map),
        ("mouse_Sst", mouse_df[mouse_df["subclass"] == "Sst"], a20_map),
        ("human_Pvalb", human_df[human_df["subclass"] == "Pvalb"], a636_map),
    ]:
        for sid in sub_df["session_id"].dropna().astype(int):
            if sid not in amap:
                continue
            try:
                raw_bytes = urllib.request.urlopen(amap[sid], timeout=90).read()
                _, tr = extract_6_traits_from_nwb_bytes(raw_bytes, capture_trace=True)
                if tr is not None:
                    traces[f"{label}_t_ms"] = tr["t_ms"]
                    traces[f"{label}_v_mV"] = tr["v_mV"]
                    traces[f"{label}_i_pA"] = tr["i_amp_pA"]
                    traces[f"{label}_session_id"] = np.array(str(sid))
                    print(f"  Captured raw NWB trace for {label} (ses-{sid}, I={float(tr['i_amp_pA']):.0f} pA)")
                    break
            except Exception:
                continue
    np.savez_compressed(out_npz, **traces)
    return out_npz


def load_mouse_smartseq_cpm(
    target_sample_ids: Sequence[str],
    gene_vocab: Sequence[str],
    ortho_map: Dict[str, str],
) -> Tuple[np.ndarray, List[str]]:
    """
    Stream-parse `20200513_Mouse_PatchSeq_Release_count.csv.tar` (385.9 MB) once,
    retaining only target cells and mapping mouse symbols -> human HGNC orthologs
    in CellGemma's protein-coding gene vocabulary with intracellular ln(CPM + 1).
    """
    tar_p = RAW_DIR / "20200513_Mouse_PatchSeq_Release_count.csv.tar"
    target_set = set(target_sample_ids)
    vocab_idx = {g: i for i, g in enumerate(gene_vocab)}
    n_vocab = len(gene_vocab)

    with tarfile.open(tar_p, "r:*") as tf:
        csv_member = next(m for m in tf.getmembers() if m.isfile() and m.name.endswith(".csv"))
        fh = io.TextIOWrapper(tf.extractfile(csv_member), encoding="utf-8")
        header = [c.strip().strip('"') for c in fh.readline().rstrip("\r\n").split(",")]
        col_indices = [i for i, cid in enumerate(header) if cid in target_set]
        kept_ids = [header[i] for i in col_indices]
        print(f"[patchseq_loader] Streaming mouse count CSV for {len(kept_ids)} matched cells...")

        n_cells = len(kept_ids)
        counts_mat = np.zeros((n_cells, n_vocab), dtype=np.float32)
        total_counts = np.zeros(n_cells, dtype=np.float64)

        col_idx_arr = np.array(col_indices, dtype=int)
        for line in fh:
            parts = line.rstrip("\r\n").split(",")
            mgene = parts[0].strip().strip('"')
            vals = np.array([float(parts[j]) for j in col_idx_arr], dtype=np.float64)
            total_counts += vals
            hgene = ortho_map.get(mgene)
            if hgene is None:
                up = mgene.upper()
                if up in vocab_idx:
                    hgene = up
            if hgene is not None and hgene in vocab_idx:
                counts_mat[:, vocab_idx[hgene]] += vals.astype(np.float32)

    cpm = (counts_mat / np.maximum(total_counts[:, None], 1.0)) * 1e6
    log_cpm = np.log1p(cpm).astype(np.float32)
    return log_cpm, kept_ids


def run_pilot_audit(nwb_cache: pd.DataFrame, mouse_meta: pd.DataFrame, ep_mouse: pd.DataFrame, lee_meta: pd.DataFrame, lee_ep: pd.DataFrame) -> pd.DataFrame:
    """Audit raw NWB ipfx extraction vs Allen Institute published summary tables (pilot >=100 mouse + >=50 human)."""
    RES_DIR.mkdir(parents=True, exist_ok=True)
    rows = []

    # Mouse comparison
    m_sub = nwb_cache[nwb_cache["species"] == "mouse"].merge(
        mouse_meta[["ephys_session_id", "cell_specimen_id"]],
        left_on="session_id",
        right_on="ephys_session_id",
        how="inner",
    ).merge(ep_mouse, on="cell_specimen_id", how="inner")
    m_sub["ref_fahp"] = m_sub["fast_trough_v_long_square"] - m_sub["threshold_v_long_square"]
    m_sub["ref_fi"] = m_sub["f_i_curve_slope"] * 1000.0
    m_pairs = [
        ("rheobase_pA", "threshold_i_long_square"),
        ("tau_m_ms", "tau"),
        ("fi_slope_Hz_nA", "ref_fi"),
        ("fast_ahp_mV", "ref_fahp"),
        ("adaptation_idx", "adaptation"),
    ]
    for trait, ref_col in m_pairs:
        ok = m_sub[[trait, ref_col]].dropna()
        if len(ok) >= 10:
            r_val = float(stats.pearsonr(ok[trait], ok[ref_col])[0])
            rho_val = float(stats.spearmanr(ok[trait], ok[ref_col])[0])
            mae_val = float(np.mean(np.abs(ok[trait] - ok[ref_col])))
            rows.append({"cohort": "Mouse_DANDI_000020", "trait": trait, "n_pilot": int(len(ok)), "pearson_r": r_val, "spearman_rho": rho_val, "mae": mae_val})

    # Human GABA comparison
    h_sub = nwb_cache[nwb_cache["species"] == "human"].merge(
        lee_meta[["nwb_id", "specimen_id_x"]].dropna(),
        left_on="session_id",
        right_on="nwb_id",
        how="inner",
    ).merge(lee_ep, left_on="specimen_id_x", right_on="specimen_id", how="inner")
    h_sub["ref_width_ms"] = h_sub["width_rheo"] * 1000.0
    h_sub["ref_tau_ms"] = h_sub["tau"] * 1000.0
    h_sub["ref_fi"] = h_sub["fi_fit_slope"] * 1000.0
    h_pairs = [
        ("spike_width_ms", "ref_width_ms"),
        ("rheobase_pA", "rheobase_i"),
        ("tau_m_ms", "ref_tau_ms"),
        ("fi_slope_Hz_nA", "ref_fi"),
        ("fast_ahp_mV", "fast_trough_deltav_rheo"),
        ("adaptation_idx", "adapt_mean"),
    ]
    for trait, ref_col in h_pairs:
        ok = h_sub[[trait, ref_col]].dropna()
        if len(ok) >= 10:
            r_val = float(stats.pearsonr(ok[trait], ok[ref_col])[0])
            rho_val = float(stats.spearmanr(ok[trait], ok[ref_col])[0])
            mae_val = float(np.mean(np.abs(ok[trait] - ok[ref_col])))
            rows.append({"cohort": "Human_DANDI_000636", "trait": trait, "n_pilot": int(len(ok)), "pearson_r": r_val, "spearman_rho": rho_val, "mae": mae_val})

    df_audit = pd.DataFrame(rows)
    df_audit.to_csv(RES_DIR / "pilot_nwb_ipfx_audit.csv", index=False)
    print("\n=== Pilot NWB ipfx Extraction Audit vs Allen Published Tables ===")
    print(df_audit.to_string(index=False))
    return df_audit


def build_phase2_cohorts(
    max_mouse_cells: int = 600,
    max_human_cells: int = 505,
    pilot_human_nwb: int = 60,
    n_workers: int = 10,
) -> Path:
    """Download, extract, normalize, ortholog-map, and split Phase 2 empirical Patch-seq cohorts."""
    EMP_DIR.mkdir(parents=True, exist_ok=True)
    RES_DIR.mkdir(parents=True, exist_ok=True)
    ensure_raw_files()

    gene_vocab = get_cellgemma_gene_vocab()
    vocab_idx = {g: i for i, g in enumerate(gene_vocab)}
    print(f"[patchseq_loader] CellGemma protein-coding gene vocabulary: {len(gene_vocab)} tokens")
    missing_panel = [g for g in GENE_PANEL if g not in vocab_idx]
    if missing_panel:
        print(f"  Warning: missing GENE_PANEL tokens in tokenizer: {missing_panel}")

    ortho_df = pd.read_csv(RAW_DIR / "ortholog_table_20191122.csv")[["mouse_symbol", "human_symbol"]].dropna()
    ortho_df["human_symbol"] = ortho_df["human_symbol"].astype(str).str.upper()
    ortho_df = ortho_df[ortho_df["human_symbol"].isin(vocab_idx)]
    # Retain clean 1:1 mouse -> human orthologs
    ortho_df = ortho_df.drop_duplicates(subset=["mouse_symbol"], keep="first")
    ortho_map = dict(zip(ortho_df["mouse_symbol"].astype(str), ortho_df["human_symbol"].astype(str)))

    # ------------------------------------------------------------------
    # 1. Select QC-ready Mouse Candidates & Stream Raw DANDI:000020 NWBs
    # ------------------------------------------------------------------
    mouse_meta = pd.read_csv(RAW_DIR / "20200625_patchseq_metadata_mouse/20200625_patchseq_metadata_mouse.csv")
    ep_mouse = pd.read_csv(RAW_DIR / "PatchSeq_EP_features.csv")
    assets_20 = fetch_dandi_asset_index("000020", "0.210913.1639")
    assets_636 = fetch_dandi_asset_index("000636", "0.241120.0510")

    # Identify sample IDs actually present in the NeMO SMART-seq count CSV header
    with tarfile.open(RAW_DIR / "20200513_Mouse_PatchSeq_Release_count.csv.tar", "r:*") as tf:
        csv_m = next(m for m in tf.getmembers() if m.isfile() and m.name.endswith(".csv"))
        hdr_ids = set(c.strip().strip('"') for c in io.TextIOWrapper(tf.extractfile(csv_m), encoding="utf-8").readline().split(",")[1:])

    mouse_meta["subclass"] = mouse_meta["corresponding_AIT2.3.1_alias"].fillna("").astype(str).str.split().str[0]
    valid_mouse_subclasses = ["Pvalb", "Sst", "Vip", "Lamp5", "Sncg"]
    m_cand = mouse_meta[
        mouse_meta["subclass"].isin(valid_mouse_subclasses)
        & mouse_meta["transcriptomics_sample_id"].isin(hdr_ids)
        & mouse_meta["donor_id"].notna()
    ].merge(assets_20[["session_id", "path", "url", "size_bytes"]], left_on="ephys_session_id", right_on="session_id", how="inner")

    # Prioritize multi-cell donors so donor-level NRMSE estimates are tight (min 3 cells/donor where possible)
    donor_counts = m_cand["donor_id"].value_counts()
    multi_donors = donor_counts[donor_counts >= 4].index
    m_pool = m_cand[m_cand["donor_id"].isin(multi_donors)].copy()
    if m_pool["donor_id"].nunique() < 45:
        m_pool = m_cand.copy()

    # Deterministic stratified sampling across donors & subclasses (over-sample by ~30% before NWB QC)
    rng = np.random.default_rng(20261205)
    target_pool = int(max_mouse_cells * 1.35)
    chosen_donors = sorted(m_pool["donor_id"].unique().tolist())
    rng.shuffle(chosen_donors)
    selected_rows = []
    # First pick up to 12 cells per donor across ~65 donors -> balanced ~780 NWB cells across ~60+ donors
    for did in chosen_donors:
        sub_d = m_pool[m_pool["donor_id"] == did].sort_values("size_bytes")
        take = min(len(sub_d), 14)
        selected_rows.append(sub_d.iloc[:take])
        if sum(len(x) for x in selected_rows) >= target_pool and len(selected_rows) >= 50:
            break
    m_sel = pd.concat(selected_rows, ignore_index=True)
    print(f"[patchseq_loader] Mouse NWB extraction pool: {len(m_sel)} cells across {m_sel['donor_id'].nunique()} donors")

    # Also select >=60 acute human NWB files from DANDI:000636 for the pilot NWB audit
    lee_meta = pd.read_csv(RAW_DIR / "LeeDalley_manuscript_metadata_v2.csv")
    lee_ep = pd.read_csv(RAW_DIR / "LeeDalley_ephys_fx.csv")
    lee_ac = lee_meta[(lee_meta["condition"] == "acute") & lee_meta["nwb_id"].notna()].copy()
    lee_ac["nwb_id_int"] = lee_ac["nwb_id"].astype(int)
    h_nwb_pool = lee_ac.merge(
        assets_636[["session_id", "path", "url", "size_bytes"]],
        left_on="nwb_id_int",
        right_on="session_id",
        how="inner",
    ).sort_values("size_bytes").iloc[:pilot_human_nwb]

    nwb_tasks = [
        {"species": "mouse", "session_id": int(r["ephys_session_id"]), "path": r["path"], "url": r["url"]}
        for _, r in m_sel.iterrows()
    ] + [
        {"species": "human", "session_id": int(r["session_id"]), "path": r["path"], "url": r["url"]}
        for _, r in h_nwb_pool.iterrows()
    ]
    nwb_cache = batch_extract_nwb_traits(nwb_tasks, EMP_DIR / "nwb_extracted_cache.csv", max_workers=n_workers)
    run_pilot_audit(nwb_cache, mouse_meta, ep_mouse, lee_meta, lee_ep)

    # Filter QC-complete Mouse cells with all 6 finite raw-NWB ipfx traits
    m_joined = m_sel.merge(nwb_cache[nwb_cache["species"] == "mouse"], on="session_id", how="inner")
    m_joined = m_joined.dropna(subset=TRAIT_NAMES).copy()
    m_joined = m_joined[
        m_joined["spike_width_ms"].between(0.15, 2.8)
        & m_joined["rheobase_pA"].between(5.0, 650.0)
        & m_joined["tau_m_ms"].between(2.0, 65.0)
        & m_joined["fi_slope_Hz_nA"].between(5.0, 1200.0)
        & m_joined["fast_ahp_mV"].between(-38.0, 0.0)
        & m_joined["adaptation_idx"].between(-0.15, 0.65)
    ].copy()
    if len(m_joined) > max_mouse_cells:
        # Keep whole donors cleanly up to max_mouse_cells while preserving >=45 donors
        keep_idx = []
        for _, grp in m_joined.groupby("donor_id", sort=True):
            if len(keep_idx) + len(grp) <= max_mouse_cells or len(keep_idx) < int(max_mouse_cells * 0.85):
                keep_idx.extend(grp.index.tolist())
            if len(keep_idx) >= max_mouse_cells:
                break
        m_joined = m_joined.loc[keep_idx[:max_mouse_cells]].copy()
    m_joined["donor"] = "M_D" + m_joined["donor_id"].astype(str)
    m_joined["cell_id"] = "M_" + m_joined["cell_specimen_id"].astype(str)
    print(f"[patchseq_loader] Mouse QC-complete final cohort: n={len(m_joined)}, donors={m_joined['donor'].nunique()}, subclasses={m_joined['subclass'].value_counts().to_dict()}")

    # Extract mouse SMART-seq expression in intracellular ln(CPM + 1)
    X_mouse_all, kept_sids = load_mouse_smartseq_cpm(m_joined["transcriptomics_sample_id"].tolist(), gene_vocab, ortho_map)
    sid_to_row = {s: i for i, s in enumerate(kept_sids)}
    m_joined = m_joined[m_joined["transcriptomics_sample_id"].isin(sid_to_row)].reset_index(drop=True)
    X_mouse_all = X_mouse_all[[sid_to_row[s] for s in m_joined["transcriptomics_sample_id"]]]

    # ------------------------------------------------------------------
    # 2. Build Human Cortical Cohort (Acute Lee et al. GABA + Berg et al. L2/3 Pyr)
    # ------------------------------------------------------------------
    c1 = rdata.conversion.convert(rdata.parser.parse_file(RAW_DIR / "complete_patchseq_data_sets1.RData"))
    c2 = rdata.conversion.convert(rdata.parser.parse_file(RAW_DIR / "complete_patchseq_data_sets2.RData"))
    dp1 = c1["datPatch1"]
    dp2 = c2["datPatch2"]
    g_genes = [str(g).upper() for g in dp1.coords[dp1.dims[0]].values]
    g_samples = [str(s) for s in dp1.coords[dp1.dims[1]].values] + [str(s) for s in dp2.coords[dp2.dims[1]].values]
    g_mat_log2 = np.hstack([dp1.values, dp2.values]).T  # (778, 50281)

    lee_m = lee_meta.merge(lee_ep, left_on="specimen_id_x", right_on="specimen_id", how="inner")
    lee_m = lee_m[lee_m["condition"] == "acute"].copy()
    sub_map_lee = {"PVALB": "Pvalb", "SST": "Sst", "VIP": "Vip", "LAMP5/PAX6/Other": "Lamp5"}
    lee_m["subclass"] = lee_m["Revised_subclass_label"].map(sub_map_lee)
    lee_m = lee_m.dropna(subset=["subclass", "Donor", "patched_cell_container"]).copy()
    lee_m["spike_width_ms"] = lee_m["width_rheo"] * 1000.0
    lee_m["rheobase_pA"] = lee_m["rheobase_i"]
    lee_m["tau_m_ms"] = lee_m["tau"] * 1000.0
    lee_m["fi_slope_Hz_nA"] = lee_m["fi_fit_slope"] * 1000.0
    lee_m["fast_ahp_mV"] = lee_m["fast_trough_deltav_rheo"]
    lee_m["adaptation_idx"] = lee_m["adapt_mean"]
    lee_m["session_id"] = lee_m["nwb_id"].fillna(-1).astype(int)
    lee_m["donor"] = "H_D" + lee_m["Donor"].astype(str)
    lee_m["cell_id"] = "H_GABA_" + lee_m["specimen_id_x"].astype(str)
    lee_m["source_cohort"] = "Lee_2023_DANDI_000636"

    g_sid_map = {s: i for i, s in enumerate(g_samples)}
    lee_m = lee_m[lee_m["patched_cell_container"].isin(g_sid_map)].dropna(subset=TRAIT_NAMES).copy()

    # Berg et al. L2/3 Pyramidal
    c3 = rdata.conversion.convert(rdata.parser.parse_file(RAW_DIR / "input_patchseq_data_sets.RData"))
    dp_l23 = c3["datPatch"]
    l23_genes = [str(g).upper() for g in dp_l23.coords[dp_l23.dims[0]].values]
    l23_samples = [str(s) for s in dp_l23.coords[dp_l23.dims[1]].values]
    l23_mat_log2 = dp_l23.values.T  # (385, 50281)

    berg_meta = pd.read_csv(RAW_DIR / "human_IVSCC_excitatory_L23_consolidated_0131.csv")
    berg_ep = pd.read_csv(RAW_DIR / "human_mouse_ephys_all_0127.csv")
    berg_m = berg_meta.merge(berg_ep, left_on="SpecimenID", right_on="specimen_id", how="inner")
    berg_m["subclass"] = "L23_Pyr"
    berg_m["spike_width_ms"] = berg_m["width_long_square"] * 1000.0
    berg_m["rheobase_pA"] = berg_m["rheobase_i"]
    berg_m["tau_m_ms"] = berg_m["tau"] * 1000.0
    berg_m["fi_slope_Hz_nA"] = berg_m["fi_fit_slope"] * 1000.0
    berg_m["fast_ahp_mV"] = berg_m["fast_trough_v_long_square_rel"]
    berg_m["adaptation_idx"] = berg_m["adapt_mean"]
    berg_m["session_id"] = -1
    berg_m["donor"] = "H_D" + berg_m["donor"].astype(str)
    berg_m["cell_id"] = "H_L23_" + berg_m["SpecimenID"].astype(str)
    berg_m["source_cohort"] = "Berg_2021_L23"

    l23_sid_map = {s: i for i, s in enumerate(l23_samples)}
    berg_m = berg_m[berg_m["sample_id"].isin(l23_sid_map)].dropna(subset=TRAIT_NAMES).copy()

    def project_log2cpm_to_vocab_log1p(mat_log2: np.ndarray, src_genes: Sequence[str]) -> np.ndarray:
        out = np.zeros((mat_log2.shape[0], len(gene_vocab)), dtype=np.float32)
        raw_cpm = np.expm1(np.clip(mat_log2, 0.0, 22.0) * np.log(2.0))
        for j, sg in enumerate(src_genes):
            if sg in vocab_idx:
                out[:, vocab_idx[sg]] += raw_cpm[:, j].astype(np.float32)
        tot = np.maximum(out.sum(axis=1, keepdims=True), 1.0)
        return np.log1p((out / tot) * 1e6).astype(np.float32)

    X_lee = project_log2cpm_to_vocab_log1p(g_mat_log2[[g_sid_map[s] for s in lee_m["patched_cell_container"]]], g_genes)
    X_berg = project_log2cpm_to_vocab_log1p(l23_mat_log2[[l23_sid_map[s] for s in berg_m["sample_id"]]], l23_genes)

    h_cols = ["cell_id", "donor", "subclass", "session_id", "source_cohort"] + TRAIT_NAMES
    h_df = pd.concat([lee_m[h_cols], berg_m[h_cols]], ignore_index=True)
    X_human_all = np.vstack([X_lee, X_berg])

    # Apply same generous physical QC filter on Human cells
    h_ok = (
        h_df["spike_width_ms"].between(0.15, 3.0)
        & h_df["rheobase_pA"].between(5.0, 650.0)
        & h_df["tau_m_ms"].between(2.0, 65.0)
        & h_df["fi_slope_Hz_nA"].between(5.0, 1200.0)
        & h_df["fast_ahp_mV"].between(-38.0, 0.0)
        & h_df["adaptation_idx"].between(-0.15, 0.65)
    ).values
    h_df = h_df.loc[h_ok].reset_index(drop=True)
    X_human_all = X_human_all[h_ok]
    if len(h_df) > max_human_cells:
        idx_sub = np.linspace(0, len(h_df) - 1, max_human_cells, dtype=int)
        h_df = h_df.iloc[idx_sub].reset_index(drop=True)
        X_human_all = X_human_all[idx_sub]

    print(f"[patchseq_loader] Human QC-complete final cohort: n={len(h_df)}, donors={h_df['donor'].nunique()}, subclasses={h_df['subclass'].value_counts().to_dict()}")

    # Capture 3 representative raw .nwb voltage traces for Figure 1
    extract_representative_traces(m_joined, lee_m, assets_20, assets_636)

    # ------------------------------------------------------------------
    # 3. 5-Fold Donor-Grouped CV Split + 0% Overlap Verification
    # ------------------------------------------------------------------
    gkf = GroupKFold(n_splits=5)
    m_folds = np.full(len(m_joined), -1, dtype=int)
    for f_idx, (_, val_idx) in enumerate(gkf.split(X_mouse_all, groups=m_joined["donor"].values)):
        m_folds[val_idx] = f_idx
        tr_d = set(m_joined["donor"].values[np.setdiff1d(np.arange(len(m_joined)), val_idx)])
        va_d = set(m_joined["donor"].values[val_idx])
        assert len(tr_d.intersection(va_d)) == 0, f"Donor overlap detected in fold {f_idx}!"
    assert (m_folds >= 0).all()
    m_joined["cv_fold"] = m_folds
    m_joined["species"] = "mouse"
    m_joined["source_cohort"] = "Gouwens_2020_DANDI_000020"
    h_df["cv_fold"] = -1
    h_df["species"] = "human"

    manifest_cols = ["cell_id", "species", "donor", "subclass", "cv_fold", "session_id", "source_cohort"] + TRAIT_NAMES
    df_manifest = pd.concat([m_joined[manifest_cols], h_df[manifest_cols]], ignore_index=True)
    df_manifest.to_csv(DATA_DIR / "manifest_phase2_empirical.csv", index=False)

    # Extract 24-gene ion channel panel & top-600 expressed gene token indices per cell for CellGemma
    panel_idxs = np.array([vocab_idx[g] for g in GENE_PANEL], dtype=int)
    X_mouse_panel = X_mouse_all[:, panel_idxs].astype(np.float32)
    X_human_panel = X_human_all[:, panel_idxs].astype(np.float32)

    def topk_gene_indices(X: np.ndarray, k: int = 1000) -> np.ndarray:
        out = np.full((X.shape[0], k), -1, dtype=np.int32)
        for i in range(X.shape[0]):
            nz = np.where(X[i] > 0.0)[0]
            if len(nz) > 0:
                order = nz[np.argsort(X[i, nz])[::-1]][:k]
                out[i, : len(order)] = order
        return out

    cohorts_path = EMP_DIR / "cohorts_phase2.npz"
    np.savez_compressed(
        cohorts_path,
        gene_vocab=np.array(gene_vocab),
        gene_panel=np.array(GENE_PANEL),
        trait_names=np.array(TRAIT_NAMES),
        mouse_X_gene=X_mouse_panel,
        mouse_Y=m_joined[TRAIT_NAMES].values.astype(np.float32),
        mouse_subclass=m_joined["subclass"].values,
        mouse_donor=m_joined["donor"].values,
        mouse_fold=m_joined["cv_fold"].values,
        mouse_cell_id=m_joined["cell_id"].values,
        mouse_topk_idx=topk_gene_indices(X_mouse_all, k=1000),
        human_X_gene=X_human_panel,
        human_Y=h_df[TRAIT_NAMES].values.astype(np.float32),
        human_subclass=h_df["subclass"].values,
        human_donor=h_df["donor"].values,
        human_cell_id=h_df["cell_id"].values,
        human_source=h_df["source_cohort"].values,
        human_topk_idx=topk_gene_indices(X_human_all, k=1000),
    )
    print(f"[patchseq_loader] Saved {DATA_DIR / 'manifest_phase2_empirical.csv'} and {cohorts_path}")
    return cohorts_path


def main():
    parser = argparse.ArgumentParser(description="NCG-Net Phase 2 Patch-seq Loader")
    parser.add_argument("--max-mouse", type=int, default=600)
    parser.add_argument("--max-human", type=int, default=505)
    parser.add_argument("--pilot-human-nwb", type=int, default=60)
    parser.add_argument("--workers", type=int, default=10)
    args = parser.parse_args()
    build_phase2_cohorts(
        max_mouse_cells=args.max_mouse,
        max_human_cells=args.max_human,
        pilot_human_nwb=args.pilot_human_nwb,
        n_workers=args.workers,
    )


if __name__ == "__main__":
    main()
