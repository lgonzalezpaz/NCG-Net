# NCG-Net: Multiscale prediction of neuronal physiology from single-cell perturbations

**Authors:** Lenin González-Paz\*, Arlene Cardozo-Urdaneta, Carla Lossada, Ariana Delgado, Máximo Quintero, and Ysaías J. Alvarado\* (CBM-IVIC, Maracaibo, Venezuela; `lgonzalezpaz@gmail.com`)

[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://ncg-net.streamlit.app)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/lgonzalezpaz/NCG-Net/blob/main/NCG_Net_Explorer.ipynb)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24916112.svg)](https://doi.org/10.5281/zenodo.24916112)
![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)

> **1-Click Reviewer Launch Note:** Repository live at [github.com/lgonzalezpaz/NCG-Net](https://github.com/lgonzalezpaz/NCG-Net) · Permanent Zenodo archive DOI: [`10.5281/zenodo.24916112`](https://doi.org/10.5281/zenodo.24916112). Click **Open in Streamlit** above (`https://ncg-net.streamlit.app`) for the live zero-install web dashboard or **Open in Colab** for `NCG_Net_Explorer.ipynb`.

> **User Documentation:** Read the full **[English User & Reviewer Manual](docs/USER_MANUAL_EN.md)** for a complete walkthrough of the 3-layer engine, interpretation of every metric (`Delta_theta`, `alpha_MAP`, `g_post`, `1/f chi`, RMSE vs. NeuronAI), worked OpenNeuro `.edf` examples, and how to derive hypothetical modulations from real EEGs.

## Quick Launch for Reviewers (3 Zero-Cost Options)

| Mode | Installation Required | How to Launch | Highlights |
| :--- | :--- | :--- | :--- |
| **Browser Web App** | Zero install (Cloud) or `pip install -r requirements.txt` | Click **Open in Streamlit** badge (or run `streamlit run streamlit_app.py`) | Bilingual ES/EN UI, 6 CC0 `.edf` tests, custom EEG upload, 1-click `.DOCX`/`.CSV`/`.JSON`/300-DPI `.PNG` export |
| **Google Colab Notebook** | Zero install (Optional free T4 GPU) | Click **Open in Colab** badge (`NCG_Net_Explorer.ipynb`) | Auto-setup, interactive EEG analysis, single-cell HH+Ca lab, report export, optional live `google/cellgemma-e4b` GPU cell |
| **1-Click Local Desktop App** | Offline Python `.venv` | Double-click `Launch_NCG_Net.bat` (Windows, auto-builds `NCG_Net_PC_Desktop.exe`) or run `python desktop_app.py` | English-default 5-step NeuronAI-style guided app (`ncgnet_app/`, 1-click Spanish switch), native PC file picker, offline `.DOCX` reports in `NCG_Net_Reports/` |

## Overview
**NCG-Net** (*Neural–Cellular–Genomic Network*, v1.1.0) is an independent, GUI-decoupled, Apache 2.0–licensed multiscale framework coupling the open-weight single-cell perturbation backbone [CellGemma (`google/cellgemma-e4b`, Apache 2.0)](https://huggingface.co/google/cellgemma-e4b) with **NeuronAI** (v3.0), an advanced in-house conductance-based neurocomputational engine extending our previously published [Neuron ASD](https://doi.org/10.1007/s12021-026-09839-5) platform across single-cell (`ipfx`) Hodgkin–Huxley excitability and 17-column Wendling cortical EEG scales.

## Interactive Reviewer & User Suite (Zero-Cost Web, Colab, & Native Desktop)
To let peer reviewers and researchers test **NCG-Net** interactively without any paid APIs or manual CLI scripting:

1. **Interactive Web Dashboard (`streamlit_app.py` / `Launch_NCG_Net_Dashboard.bat`):**
   Run `streamlit run streamlit_app.py` locally or deploy directly on **Streamlit Community Cloud** (`requirements.txt` contains lightweight, cloud-safe cross-platform dependencies). Features 4 interactive tabs: Head-to-Head Bayesian EEG Inversion + CellGemma-Guided Top-10 Pharmacological Hypotheses (`Best Single-Target`, `Best Multi-Target Combo`, `Matched Random Control`, 95% CIs, `.CSV` export), Single-Cell Hodgkin–Huxley + Ca2+/AHP Lab, CellGemma rTMS Safety Whitelist Explorer, and Phase 2 Empirical Audit + 300-DPI Figure Viewer.
2. **1-Click Google Colab Notebook (`NCG_Net_Explorer.ipynb`):**
   Zero-setup browser workflow supporting both interactive EEG inspection and optional live `google/cellgemma-e4b` inference on a free Colab GPU.
3. **Stand-Alone Native Desktop GUI (`NCG_Net_PC_Desktop.exe` / `Launch_NCG_Net.bat` / `desktop_app.py`):**
   - **Guided 1-Click NeuronAI-Style Desktop App (`ncgnet_app/` & `scripts/build_desktop_launcher.py`):** Run `Launch_NCG_Net.bat` (or compile/launch `NCG_Net_PC_Desktop.exe`) to open a local chromeless 5-step guided desktop interface (English default with 1-click Spanish switch) with native PC file picker and 1-click `.DOCX`/`.CSV`/`.JSON`/300-DPI `.PNG` report exports into `NCG_Net_Reports/`.
   - **Classic Tkinter Desktop GUI (`desktop_app.py` / `Launch_NCG_Net_Desktop.bat`):** Cross-platform Tkinter + Matplotlib desktop UI (English default, 1-click Spanish toggle; `python desktop_app.py --self-test`).
4. **Bundled CC0 Test EEGs & Universal Manual Upload (`src/eeg_io.py`):**
   - **6 Real Human Test EEG Recordings (`examples/real_eeg_samples/*.edf`):** 30-s 19-channel segments (`250 Hz`) exported from OpenNeuro CC0 benchmarks `ds005620` (propofol/TMS, 50 Hz mains) and `ds005779` (resting + iTBS 110%/120% RMT, 60 Hz mains), indexed in `examples/real_eeg_samples/MANIFEST_SAMPLES.csv`.
   - **Manual Custom EEG Upload:** Both the Web Dashboard and Desktop Apps let users load their own `.edf`, `.bdf`, BrainVision `.zip` (`.vhdr` + `.eeg`) or `.vhdr`, EEGLAB `.set`, `.csv`, `.tsv`, `.npz`, or `.npy` recordings (with optional paired resting baseline comparison).

## Repository Structure
- `src/`: Modular, GUI-decoupled CLI & library modules (`neuronai_adapter.py`, `patchseq_loader.py`, `cellgemma_interface.py`, `cellgemma_tms_proxy.py`, `neuronai_eeg_bayesian_bridge.py`, `pharmacological_optimizer.py`, `eeg_io.py`, `run_ncg_net_phase1.py`, `run_ncg_net_phase2.py`, `run_eeg_benchmarks.py`, `generate_phase2_figures.py`, `build_manuscript_docx.py`).
- `ncgnet_app/` & `scripts/` (`run_ncgnet_server.py`, `build_desktop_launcher.py`): NeuronAI-v3.0-style local HTTP server, guided 5-step English/Spanish web UI, `.DOCX` reporter, and C# WinForms `.exe` builder (`Launch_NCG_Net.bat`).
- `streamlit_app.py`, `desktop_app.py`, `NCG_Net_Explorer.ipynb`, `Launch_NCG_Net_Desktop.bat`, `Launch_NCG_Net_Dashboard.bat`: Interactive Web, Colab, and Native Desktop tools.
- `examples/real_eeg_samples/`: Six bundled CC0 OpenNeuro `.edf` recordings + `MANIFEST_SAMPLES.csv`.
- `results/phase1_calibrated/` & `results/phase2_empirical/`: Audited Phase 1 calibrated baselines vs. empirical Phase 2 tables, OpenNeuro EEG benchmarks, and `audit_phase1_vs_phase2.csv`.
- `figures/phase2_empirical/` & `figures/`: 300 DPI PNG + vector PDF Main Figures 1–5 and Extended Data Figures 1–2.
- `tests/`: Automated biophysical, proxy whitelist, Bayesian EEG inversion, interactive tool, and Phase 2 artifact schema integrity tests.
- `requirements.txt`: Lightweight pure-wheel dependencies for Streamlit Community Cloud (`https://ncg-net.streamlit.app`), Google Colab, and interactive local UI tools; `environment-phase2.yml` & `requirements-phase2-full.txt`: complete Phase 2 Conda/pip research stack (`conda env create -f environment-phase2.yml`).
- `docs/USER_MANUAL_EN.md`: Comprehensive English manual covering result interpretation, real EEG workflows, and worked examples.

*(Note: The manuscript text is maintained outside the public code archive during peer review.)*

## Reproducibility Commands
```bash
# 1. Verify smoke suite, local NeuronAI v3.0 connection, and Phase 2 artifacts
pytest -q tests/test_pipeline_smoke.py

# 2. Full Phase 2 Empirical Pipeline (Patch-seq -> Live CellGemma E4B -> Ablations -> EEG -> Figures)
python3 src/patchseq_loader.py --max-mouse 600 --max-human 505 --pilot-human-nwb 60 --workers 12
python3 src/cellgemma_interface.py --top-k 128 --batch-size 16 --max-new-tokens 48 --prompt-top-k 300 --stage all
python3 src/run_ncg_net_phase2.py
python3 src/run_eeg_benchmarks.py --workers 8
python3 src/generate_phase2_figures.py
```

*CPU Workstation Note:* `src/cellgemma_interface.py` supports streamed `torch.qint8` dynamic quantization paired with `float32` mmap scaled embeddings (`~4.2–7.4 GB` RAM peak) when no CUDA GPU is available. Set `NEURONAI_PATH` if `NeuronAI_v3.0_offline` is located outside the default sibling directory.

## Public Source Datasets
- Mouse visual cortex Patch-seq (`DANDI:000020`): `https://doi.org/10.48324/dandi.000020/0.210913.1639`
- Human cortical GABAergic Patch-seq (`DANDI:000636`): `https://doi.org/10.48324/dandi.000636/0.241120.0510`
- Human L2/3 pyramidal Patch-seq: Berg et al. (*Nature* 2021, `10.1038/s41586-021-03813-8`)
- OpenNeuro Propofol + TMS EEG (`ds005620`, CC0): `https://doi.org/10.18112/openneuro.ds005620.v1.0.0`
- OpenNeuro Personalized TMS EEG (`ds005779`, CC0): `https://doi.org/10.18112/openneuro.ds005779.v1.0.1`
- TDBRAIN clinical rTMS cohort (ORCID-gated): evaluated locally if BIDS files are placed in `data/tdbrain/`; otherwise logged transparently as `PENDING_ORCID_DOWNLOAD`.

## Attribution & License
Licensed under **Apache License 2.0** (see `LICENSE`, `NOTICE`, `CITATION.cff`, and `.zenodo.json`). NCG-Net is an independent academic framework and is not affiliated with or endorsed by Google DeepMind.
