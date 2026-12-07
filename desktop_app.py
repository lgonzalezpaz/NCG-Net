#!/usr/bin/env python3
"""
NCG-Net Multiscale Desktop Explorer (v1.1.0).

Free, stand-alone, local native desktop GUI (Tkinter + Matplotlib) allowing
reviewers and researchers to:
1. Analyze bundled real OpenNeuro CC0 human EEG recordings (ds005620 & ds005779)
   OR manually browse/load custom EEG files (.edf, .bdf, .zip BrainVision, .set,
   .csv, .tsv, .npz, .npy) and compare NeuronAI Only vs. NCG-Net Bayesian fits.
2. Simulate cortical neuronal subtypes (Pvalb, Sst, Human L2/3 Pyramidal) with the
   Hodgkin-Huxley + Ca2+/AHP single-cell model and inspect ipfx traits.
3. Browse Phase 2 empirical validation tables and 300-DPI publication figures.
4. Export CSV, JSON, and 300-DPI PNG reports locally with zero cloud dependencies.

Research-Only Hypothesis Generator — not for clinical diagnostics or treatment.
Independent academic project built upon Apache 2.0 `google/cellgemma-e4b`
(not affiliated with Google DeepMind).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Dict, List, Optional

import matplotlib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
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
from pharmacological_optimizer import run_cellgemma_pharmacological_search  # noqa: E402

RES_P2 = ROOT / "results" / "phase2_empirical"
FIG_P2 = ROOT / "figures" / "phase2_empirical"
SAMPLES_DIR = ROOT / "examples" / "real_eeg_samples"

PROTOCOL_OPTIONS: Dict[str, str] = {
    "iTBS (LTP-like) • Bay K 8644 Proxy": "iTBS_BayK8644",
    "iTBS (cAMP/CREB) • Forskolin Proxy": "iTBS_Forskolin",
    "cTBS (LTD-like) • Nifedipine Proxy": "cTBS_Nifedipine",
    "cTBS (T/L-Ca2+) • Mibefradil Proxy": "cTBS_Mibefradil",
    "Propofol (5 uM) + TMS (100% RMT)": "Propofol_5uM_plus_TMS_100RMT",
    "Propofol Alone (5 uM GABA_A/B)": "Propofol_5uM",
    "Sertraline + iTBS (120% RMT)": "Sertraline_plus_iTBS_120RMT",
}

ARCHETYPES: Dict[str, np.ndarray] = {
    "Cortical Baseline Archetype": np.array([1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]),
    "Fast-Spiking Pvalb Interneuron": np.array([1.25, 1.85, 0.25, 0.85, 0.90, 1.35, 0.85]),
    "Adapting Sst Interneuron": np.array([0.95, 0.95, 1.90, 1.15, 1.10, 0.85, 0.95]),
    "Human L2/3 Pyramidal Neuron": np.array([1.05, 0.80, 1.35, 1.95, 1.20, 0.70, 1.45]),
}


def run_headless_self_test() -> int:
    """Verify EEG I/O, Bayesian inversion, single-cell HH+Ca, and Phase 2 assets."""
    matplotlib.use("Agg", force=True)
    priors_path = RES_P2 / "cellgemma_tms_proxy_priors.json"
    if not priors_path.exists():
        raise FileNotFoundError(f"Missing priors file: {priors_path}")
    priors = json.loads(priors_path.read_text(encoding="utf-8"))

    sample_edfs = sorted(SAMPLES_DIR.glob("*.edf"))
    if len(sample_edfs) < 6:
        raise RuntimeError(f"Expected >= 6 bundled .edf files in {SAMPLES_DIR}, found {len(sample_edfs)}")

    manifest_path = SAMPLES_DIR / "MANIFEST_SAMPLES.csv"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Missing manifest: {manifest_path}")
    _ = pd.read_csv(manifest_path)

    for edf_p in sample_edfs:
        loaded = load_eeg_any(edf_p)
        line_hz = 60.0 if "ds005779" in edf_p.name else 50.0
        spec = extract_uploaded_eeg_spectrum(loaded["data_uv"], loaded["fs_hz"], line_freq_hz=line_hz)
        proto = (
            "iTBS_BayK8644"
            if "ds005779" in edf_p.name
            else ("Propofol_5uM_plus_TMS_100RMT" if "tms" in edf_p.name else "Propofol_5uM")
        )
        rmt = 120.0 if "120RMT" in edf_p.name else (110.0 if "110RMT" in edf_p.name else 100.0)
        res = analyze_eeg_neuronai_vs_ncgnet(
            target_feats=spec["features"],
            priors_dict=priors,
            protocol_base=proto,
            rmt_pct=rmt,
            run_mcmc_flag=False,
        )
        if not np.isfinite(res["rmse_ncgnet"]) or not np.isfinite(res["rmse_neuronai"]):
            raise RuntimeError(f"Non-finite RMSE for {edf_p.name}")
    ph_test = run_cellgemma_pharmacological_search(res, res["spectral_profile"], res_dir=RES_P2)
    if len(ph_test.get("top10", [])) != 10:
        raise RuntimeError("Pharmacological optimizer did not return Top-10 candidates.")

    # Single-cell HH+Ca sanity
    v = simulate_hh_ca_batch(BASELINE_THETA[None, :], i_inj_pa=120.0, dt=0.05, t_total=320.0)[0]
    traits = biophysical_forward_numpy(BASELINE_THETA[None, :])[0]
    if not (np.all(np.isfinite(v)) and np.all(np.isfinite(traits))):
        raise RuntimeError("Single-cell HH+Ca simulation returned non-finite values.")

    print(
        f"SELF-TEST OK: verified {len(sample_edfs)} real .edf files, "
        f"Bayesian inversion, HH+Ca simulator (max V={np.max(v):.1f} mV), and Phase 2 audit files."
    )
    return 0


def launch_desktop_gui() -> None:
    """Start the Tkinter + Matplotlib native Desktop GUI."""
    matplotlib.use("TkAgg", force=True)
    import tkinter as tk
    from tkinter import filedialog, messagebox, ttk
    from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
    from matplotlib.figure import Figure
    from PIL import Image

    priors = json.loads((RES_P2 / "cellgemma_tms_proxy_priors.json").read_text(encoding="utf-8"))
    manifest_p = SAMPLES_DIR / "MANIFEST_SAMPLES.csv"
    manifest_df = pd.read_csv(manifest_p) if manifest_p.exists() else pd.DataFrame()
    sample_edfs = sorted(SAMPLES_DIR.glob("*.edf"))
    sample_names = [p.name for p in sample_edfs]

    try:
        resolve_neuronai_root()
        neuronai_badge = "Local NeuronAI v3.0 Engine: Detected"
    except FileNotFoundError:
        neuronai_badge = "Stand-Alone Mode (Built-in HH+Ca & Bayesian Core)"

    class NCGNetDesktopApp:
        def __init__(self, root_win: tk.Tk) -> None:
            self.root = root_win
            self.root.title("NCG-Net Multiscale Desktop Explorer (v1.1.0)")
            self.root.geometry("1380x880")
            self.root.minsize(1120, 740)
            self.root.configure(bg="#F4F7FA")

            style = ttk.Style()
            try:
                style.theme_use("clam")
            except tk.TclError:
                pass
            style.configure("TFrame", background="#F4F7FA")
            style.configure("Card.TFrame", background="#FFFFFF", relief="solid", borderwidth=1)
            style.configure("TLabelframe", background="#F4F7FA", font=("Segoe UI", 9, "bold"))
            style.configure("TLabelframe.Label", background="#F4F7FA", foreground="#0F2A43")
            style.configure("TLabel", background="#F4F7FA", font=("Segoe UI", 9))
            style.configure("CardTitle.TLabel", background="#FFFFFF", foreground="#486581", font=("Segoe UI", 8, "bold"))
            style.configure("CardVal.TLabel", background="#FFFFFF", foreground="#0F2A43", font=("Segoe UI", 13, "bold"))
            style.configure("CardSub.TLabel", background="#FFFFFF", foreground="#52606D", font=("Segoe UI", 8))
            style.configure("Primary.TButton", font=("Segoe UI", 10, "bold"), padding=6)

            self.custom_target_path: Optional[Path] = None
            self.custom_base_path: Optional[Path] = None
            self.last_result: Optional[Dict[str, object]] = None
            self.last_target_name: str = ""
            self.last_fig_eeg: Optional[Figure] = None
            self.is_es: bool = False
            self.kpi_title_labels: Dict[str, ttk.Label] = {}

            self._build_header()
            self._build_body()

            # Automatically run initial bundled sample once window initializes
            if sample_names:
                self.root.after(150, self.run_eeg_analysis)
            self.root.after(200, self.run_hh_simulation)
            self.root.after(250, self.load_audit_table)

        def _build_header(self) -> None:
            hdr = tk.Frame(self.root, bg="#0F2A43", padx=16, pady=10)
            hdr.pack(fill="x")
            hdr_left = tk.Frame(hdr, bg="#0F2A43")
            hdr_left.pack(side="left", fill="x", expand=True)
            self.hdr_title_lbl = tk.Label(
                hdr_left,
                text="NCG-Net Multiscale Desktop Explorer (v1.1.0)",
                bg="#0F2A43",
                fg="#FFFFFF",
                font=("Segoe UI", 14, "bold"),
            )
            self.hdr_title_lbl.pack(anchor="w")
            self.hdr_sub_lbl = tk.Label(
                hdr_left,
                text=(
                    "Research-Only Hypothesis Generator (not clinical guidance) • Coupled Apache 2.0 google/cellgemma-e4b + NeuronAI (v3.0) • "
                    + neuronai_badge
                ),
                bg="#0F2A43",
                fg="#D9E2EC",
                font=("Segoe UI", 9),
            )
            self.hdr_sub_lbl.pack(anchor="w", pady=(2, 0))
            self.lang_btn = tk.Button(
                hdr,
                text="Español",
                bg="#1D4E89",
                fg="#FFFFFF",
                font=("Segoe UI", 9, "bold"),
                relief="flat",
                padx=12,
                pady=6,
                cursor="hand2",
                command=self._toggle_language,
            )
            self.lang_btn.pack(side="right", padx=(10, 0))

        def _toggle_language(self) -> None:
            self.is_es = not self.is_es
            self.lang_btn.configure(text="English" if self.is_es else "Español")
            if self.is_es:
                self.root.title("NCG-Net Explorador Multiescala de Escritorio (v1.1.0)")
                self.hdr_sub_lbl.configure(text="Generador cuantitativo de hipótesis de investigación (no uso clínico) • CellGemma E4B (Apache 2.0) + NeuronAI (v3.0)")
                self.notebook.tab(0, text="  1. Laboratorio EEG e Inversión Bayesiana  ")
                self.notebook.tab(1, text="  2. Simulador Unicelular HH+Ca  ")
                self.notebook.tab(2, text="  3. Auditoría Fase 2 y Figuras  ")
                self.src_lf.configure(text="1. Fuente de Grabación EEG")
                self.rb_bundled.configure(text="Muestra Real OpenNeuro CC0 (.edf)")
                self.rb_custom.configure(text="Subir Archivo EEG Propio (.edf/.bdf/.zip/.set/.csv/.npz)")
                self.lbl_select_cc0.configure(text="Seleccionar Grabación CC0:")
                self.chk_paired_base.configure(text="Comparar con línea base en reposo del sujeto")
                self.btn_browse_t.configure(text="Examinar / Subir EEG Objetivo...")
                self.btn_clear_t.configure(text="Limpiar")
                self.btn_browse_b.configure(text="Línea Base Opcional...")
                self.btn_clear_b.configure(text="Limpiar")
                self.proto_lf.configure(text="2. Preprocesamiento y Prior CellGemma")
                self.lbl_notch.configure(text="Filtro de Red (Notch):")
                self.lbl_proto.configure(text="Prior Molecular / rTMS:")
                self.lbl_rmt.configure(text="Intensidad (% RMT):")
                self.chk_mcmc.configure(text="Ejecutar MCMC Metropolis-Hastings (IC 95%)")
                self.act_lf.configure(text="3. Ejecutar y Exportar")
                self.btn_run_eeg.configure(text="Ejecutar NCG-Net vs. NeuronAI")
                self.btn_send_hh.configure(text="Enviar Perfil EEG → Simulador HH (Paso 3)")
                self.btn_top10_pharma.configure(text="🧬 Top-10 Hipótesis Farmacológicas")
                self.btn_export_eeg.configure(text="Exportar CSV + JSON + PNG 300-DPI...")
                for k, lbl in self.kpi_title_labels.items():
                    lbl.configure(text={"rmse_ncg": "RMSE Espectral NCG-Net", "rmse_nai": "RMSE NeuronAI Solo", "validity": "Validez Biofísica", "aperiodic": "Exponente Aperiódico 1/f chi", "ei_profile": "Razón E/I y Perfil"}[k])
                self.btn_hh_from_eeg.configure(text="Cargar Perfil EEG (Pestaña 1)")
                self.btn_hh_counter.configure(text="Probar Contra-Modulación")
                self.btn_hh_glossary.configure(text="📖 Glosario")
                self.btn_hh_stim_guide.configure(text="🧭 Guía Transcraneal")
                self.btn_sim_hh.configure(text="Simular Trazo")
                self.lbl_audit_tbl.configure(text="Tabla Empírica:")
                self.lbl_audit_fig.configure(text="Figura:")
            else:
                self.root.title("NCG-Net Multiscale Desktop Explorer (v1.1.0)")
                self.hdr_sub_lbl.configure(text="Research-Only Hypothesis Generator (not clinical guidance) • Coupled Apache 2.0 google/cellgemma-e4b + NeuronAI (v3.0) • " + neuronai_badge)
                self.notebook.tab(0, text="  1. EEG Lab & Bayesian Inversion  ")
                self.notebook.tab(1, text="  2. Single-Cell HH+Ca Simulator  ")
                self.notebook.tab(2, text="  3. Phase 2 Audit & Figures  ")
                self.src_lf.configure(text="1. EEG Recording Source")
                self.rb_bundled.configure(text="Bundled OpenNeuro CC0 Sample (.edf)")
                self.rb_custom.configure(text="Manual Custom EEG Upload (.edf/.bdf/.zip/.set/.csv/.npz)")
                self.lbl_select_cc0.configure(text="Select CC0 Recording:")
                self.chk_paired_base.configure(text="Pair with same-subject resting baseline")
                self.btn_browse_t.configure(text="Browse / Upload Target EEG File...")
                self.btn_clear_t.configure(text="Clear")
                self.btn_browse_b.configure(text="Optional Resting Baseline...")
                self.btn_clear_b.configure(text="Clear")
                self.proto_lf.configure(text="2. Preprocessing & CellGemma Prior")
                self.lbl_notch.configure(text="Mains Line Notch:")
                self.lbl_proto.configure(text="Molecular / rTMS Prior:")
                self.lbl_rmt.configure(text="Stimulation Intensity (% RMT):")
                self.chk_mcmc.configure(text="Run Metropolis-Hastings MCMC (95% CrI)")
                self.act_lf.configure(text="3. Run & Export")
                self.btn_run_eeg.configure(text="Run NCG-Net vs. NeuronAI")
                self.btn_send_hh.configure(text="Send EEG Profile → HH Lab (Tab 2)")
                self.btn_top10_pharma.configure(text="🧬 Top-10 Pharma Hypotheses")
                self.btn_export_eeg.configure(text="Export CSV + JSON + 300-DPI PNG...")
                for k, lbl in self.kpi_title_labels.items():
                    lbl.configure(text={"rmse_ncg": "NCG-Net Spectral RMSE", "rmse_nai": "NeuronAI Only RMSE", "validity": "Biophysical Bounds", "aperiodic": "Observed 1/f chi", "ei_profile": "E/I Ratio & Profile"}[k])
                self.btn_hh_from_eeg.configure(text="Load Tab 1 EEG Profile")
                self.btn_hh_counter.configure(text="Test Counter-Modulation")
                self.btn_hh_glossary.configure(text="📖 Glossary")
                self.btn_hh_stim_guide.configure(text="🧭 Protocol Guide")
                self.btn_sim_hh.configure(text="Simulate Trace")
                self.lbl_audit_tbl.configure(text="Empirical Table:")
                self.lbl_audit_fig.configure(text="Figure:")
            if self.last_result is not None:
                self.run_eeg_analysis()
            self.run_hh_simulation()

        def _build_body(self) -> None:
            pane = ttk.PanedWindow(self.root, orient="horizontal")
            pane.pack(fill="both", expand=True, padx=10, pady=8)

            # Left Sidebar
            sidebar = ttk.Frame(pane, width=360)
            pane.add(sidebar, weight=0)
            self._build_sidebar(sidebar)

            # Right Tabs
            main_area = ttk.Frame(pane)
            pane.add(main_area, weight=1)
            self.notebook = ttk.Notebook(main_area)
            self.notebook.pack(fill="both", expand=True)

            self.tab_eeg = ttk.Frame(self.notebook)
            self.tab_hh = ttk.Frame(self.notebook)
            self.tab_audit = ttk.Frame(self.notebook)
            self.notebook.add(self.tab_eeg, text="  1. EEG Lab & Bayesian Inversion  ")
            self.notebook.add(self.tab_hh, text="  2. Single-Cell HH+Ca Simulator  ")
            self.notebook.add(self.tab_audit, text="  3. Phase 2 Audit & Figures  ")

            self._build_tab_eeg()
            self._build_tab_hh()
            self._build_tab_audit()

        def _build_sidebar(self, parent: ttk.Frame) -> None:
            # Source Group
            self.src_lf = ttk.LabelFrame(parent, text="1. EEG Recording Source", padding=10)
            self.src_lf.pack(fill="x", padx=4, pady=(2, 8))

            self.source_mode_var = tk.StringVar(value="bundled")
            self.rb_bundled = ttk.Radiobutton(
                self.src_lf,
                text="Bundled OpenNeuro CC0 Sample (.edf)",
                variable=self.source_mode_var,
                value="bundled",
                command=self._on_mode_change,
            )
            self.rb_bundled.pack(anchor="w")
            self.rb_custom = ttk.Radiobutton(
                self.src_lf,
                text="Manual Custom EEG Upload (.edf/.bdf/.zip/.set/.csv/.npz)",
                variable=self.source_mode_var,
                value="custom",
                command=self._on_mode_change,
            )
            self.rb_custom.pack(anchor="w", pady=(2, 6))

            # Bundled widgets
            self.bundled_frame = ttk.Frame(self.src_lf)
            self.bundled_frame.pack(fill="x", pady=2)
            self.lbl_select_cc0 = ttk.Label(self.bundled_frame, text="Select CC0 Recording:")
            self.lbl_select_cc0.pack(anchor="w")
            default_idx = min(2, max(0, len(sample_names) - 1))
            self.sample_var = tk.StringVar(value=sample_names[default_idx] if sample_names else "")
            self.sample_combo = ttk.Combobox(
                self.bundled_frame, textvariable=self.sample_var, values=sample_names, state="readonly"
            )
            self.sample_combo.pack(fill="x", pady=3)
            self.sample_combo.bind("<<ComboboxSelected>>", self._on_sample_selected)

            self.paired_base_var = tk.BooleanVar(value=True)
            self.chk_paired_base = ttk.Checkbutton(
                self.bundled_frame,
                text="Pair with same-subject resting baseline",
                variable=self.paired_base_var,
            )
            self.chk_paired_base.pack(anchor="w", pady=2)

            self.sample_meta_var = tk.StringVar(value="")
            ttk.Label(
                self.bundled_frame,
                textvariable=self.sample_meta_var,
                wraplength=320,
                foreground="#486581",
                font=("Segoe UI", 8),
            ).pack(anchor="w", pady=(2, 0))

            # Custom upload widgets
            self.custom_frame = ttk.Frame(self.src_lf)
            tgt_btn_row = ttk.Frame(self.custom_frame)
            tgt_btn_row.pack(fill="x", pady=2)
            self.btn_browse_t = ttk.Button(
                tgt_btn_row,
                text="Browse / Upload Target EEG File...",
                command=self._pick_target_eeg,
            )
            self.btn_browse_t.pack(side="left", fill="x", expand=True)
            self.btn_clear_t = ttk.Button(
                tgt_btn_row,
                text="Clear",
                width=7,
                command=self._clear_target_eeg,
            )
            self.btn_clear_t.pack(side="left", padx=(4, 0))
            self.custom_target_lbl = tk.StringVar(value="No target file selected")
            ttk.Label(self.custom_frame, textvariable=self.custom_target_lbl, wraplength=320, foreground="#0072B2").pack(anchor="w", pady=(0, 4))

            base_btn_row = ttk.Frame(self.custom_frame)
            base_btn_row.pack(fill="x", pady=2)
            self.btn_browse_b = ttk.Button(
                base_btn_row,
                text="Optional Resting Baseline...",
                command=self._pick_baseline_eeg,
            )
            self.btn_browse_b.pack(side="left", fill="x", expand=True)
            self.btn_clear_b = ttk.Button(
                base_btn_row,
                text="Clear",
                width=6,
                command=self._clear_baseline_eeg,
            )
            self.btn_clear_b.pack(side="left", padx=(4, 0))
            self.custom_base_lbl = tk.StringVar(value="No paired baseline (level-aligned 1/f + shape)")
            ttk.Label(self.custom_frame, textvariable=self.custom_base_lbl, wraplength=320, foreground="#52606D", font=("Segoe UI", 8)).pack(anchor="w", pady=(0, 4))

            fs_row = ttk.Frame(self.custom_frame)
            fs_row.pack(fill="x", pady=2)
            ttk.Label(fs_row, text="Fallback Fs (Hz, CSV/NPY only):").pack(side="left")
            self.fs_fallback_var = tk.DoubleVar(value=250.0)
            ttk.Entry(fs_row, textvariable=self.fs_fallback_var, width=8).pack(side="right")

            # Protocol Group
            self.proto_lf = ttk.LabelFrame(parent, text="2. Preprocessing & CellGemma Prior", padding=10)
            self.proto_lf.pack(fill="x", padx=4, pady=6)

            line_row = ttk.Frame(self.proto_lf)
            line_row.pack(fill="x", pady=(0, 6))
            self.lbl_notch = ttk.Label(line_row, text="Mains Line Notch:")
            self.lbl_notch.pack(side="left")
            self.line_freq_var = tk.DoubleVar(value=50.0)
            ttk.Radiobutton(line_row, text="50 Hz", variable=self.line_freq_var, value=50.0).pack(side="right")
            ttk.Radiobutton(line_row, text="60 Hz", variable=self.line_freq_var, value=60.0).pack(side="right", padx=(0, 8))

            self.lbl_proto = ttk.Label(self.proto_lf, text="Molecular / rTMS Prior:")
            self.lbl_proto.pack(anchor="w")
            proto_labels = list(PROTOCOL_OPTIONS.keys())
            self.proto_label_var = tk.StringVar(value=proto_labels[4])  # Propofol+TMS default
            self.proto_combo = ttk.Combobox(self.proto_lf, textvariable=self.proto_label_var, values=proto_labels, state="readonly")
            self.proto_combo.pack(fill="x", pady=(2, 6))

            rmt_row = ttk.Frame(self.proto_lf)
            rmt_row.pack(fill="x")
            self.lbl_rmt = ttk.Label(rmt_row, text="Stimulation Intensity (% RMT):")
            self.lbl_rmt.pack(side="left")
            self.rmt_var = tk.DoubleVar(value=100.0)
            self.rmt_val_lbl = ttk.Label(rmt_row, text="100%")
            self.rmt_val_lbl.pack(side="right")
            self.rmt_scale = ttk.Scale(
                self.proto_lf,
                from_=80.0,
                to=120.0,
                variable=self.rmt_var,
                command=lambda v: self.rmt_val_lbl.configure(text=f"{int(round(float(v)))}%"),
            )
            self.rmt_scale.pack(fill="x", pady=(2, 6))

            self.mcmc_var = tk.BooleanVar(value=False)
            self.chk_mcmc = ttk.Checkbutton(
                self.proto_lf,
                text="Run Metropolis-Hastings MCMC (95% CrI)",
                variable=self.mcmc_var,
            )
            self.chk_mcmc.pack(anchor="w")

            # Actions Group
            self.act_lf = ttk.LabelFrame(parent, text="3. Run & Export", padding=10)
            self.act_lf.pack(fill="x", padx=4, pady=6)
            self.btn_run_eeg = ttk.Button(
                self.act_lf,
                text="Run NCG-Net vs. NeuronAI",
                style="Primary.TButton",
                command=self.run_eeg_analysis,
            )
            self.btn_run_eeg.pack(fill="x", pady=(0, 6))
            self.btn_send_hh = ttk.Button(
                self.act_lf,
                text="Send EEG Profile → HH Lab (Tab 2)",
                command=lambda: self.apply_hh_from_eeg(counter=False, switch_tab=True),
            )
            self.btn_send_hh.pack(fill="x", pady=(0, 6))
            self.btn_top10_pharma = ttk.Button(
                self.act_lf,
                text="🧬 Top-10 Pharma Hypotheses",
                command=self._show_top10_pharma,
            )
            self.btn_top10_pharma.pack(fill="x", pady=(0, 6))
            self.btn_export_eeg = ttk.Button(
                self.act_lf,
                text="Export CSV + JSON + 300-DPI PNG...",
                command=self.export_eeg_reports,
            )
            self.btn_export_eeg.pack(fill="x")

            self.status_var = tk.StringVar(value="Ready.")
            ttk.Label(
                parent,
                textvariable=self.status_var,
                wraplength=340,
                foreground="#102A43",
                font=("Segoe UI", 8, "italic"),
            ).pack(anchor="w", padx=6, pady=(6, 0))

            self._on_mode_change()
            self._on_sample_selected()

        def _on_mode_change(self) -> None:
            if self.source_mode_var.get() == "bundled":
                self.custom_frame.pack_forget()
                self.bundled_frame.pack(fill="x", pady=2)
            else:
                self.bundled_frame.pack_forget()
                self.custom_frame.pack(fill="x", pady=2)

        def _on_sample_selected(self, _evt=None) -> None:
            name = self.sample_var.get()
            if not name:
                return
            proto_keys = list(PROTOCOL_OPTIONS.keys())
            if "ds005779" in name:
                self.line_freq_var.set(60.0)
                self.proto_label_var.set(proto_keys[0])  # iTBS_BayK8644
                rmt = 120.0 if "120RMT" in name else (110.0 if "110RMT" in name else 100.0)
                self.rmt_var.set(rmt)
                self.rmt_val_lbl.configure(text=f"{int(rmt)}%")
                self.paired_base_var.set("resting" not in name)
            else:
                self.line_freq_var.set(50.0)
                self.proto_label_var.set(proto_keys[4] if "tms" in name else proto_keys[5])
                self.rmt_var.set(100.0)
                self.rmt_val_lbl.configure(text="100%")
                self.paired_base_var.set("awake_rest" not in name)

            if len(manifest_df) > 0 and name in manifest_df["filename"].values:
                row = manifest_df[manifest_df["filename"] == name].iloc[0]
                self.sample_meta_var.set(
                    f"Dataset {row['dataset']} ({row['license']}) | Subject {row['subject']} | "
                    f"{row['condition']} | {row['n_channels']} ch @ {row['fs_hz']} Hz"
                )

        def _pick_target_eeg(self) -> None:
            p = filedialog.askopenfilename(
                title="Select Target EEG Recording",
                filetypes=[
                    ("All Supported EEG", "*.edf *.bdf *.zip *.vhdr *.set *.csv *.tsv *.txt *.npz *.npy"),
                    ("EDF / BDF", "*.edf *.bdf"),
                    ("BrainVision ZIP / VHDR", "*.zip *.vhdr"),
                    ("EEGLAB SET", "*.set"),
                    ("CSV / TSV / NPZ", "*.csv *.tsv *.txt *.npz *.npy"),
                ],
            )
            if p:
                self.custom_target_path = Path(p)
                self.custom_target_lbl.set(f"Target: {self.custom_target_path.name}")

        def _pick_baseline_eeg(self) -> None:
            p = filedialog.askopenfilename(
                title="Select Optional Resting Baseline EEG",
                filetypes=[
                    ("All Supported EEG", "*.edf *.bdf *.zip *.vhdr *.set *.csv *.tsv *.txt *.npz *.npy"),
                    ("All files", "*.*"),
                ],
            )
            if p:
                self.custom_base_path = Path(p)
                self.custom_base_lbl.set(f"Baseline: {self.custom_base_path.name}")

        def _clear_target_eeg(self) -> None:
            self.custom_target_path = None
            self.custom_target_lbl.set("Sin archivo objetivo" if self.is_es else "No target file selected")

        def _clear_baseline_eeg(self) -> None:
            self.custom_base_path = None
            self.custom_base_lbl.set("Sin línea base pareada" if self.is_es else "No paired baseline (level-aligned 1/f + shape)")

        def _build_tab_eeg(self) -> None:
            kpi_bar = ttk.Frame(self.tab_eeg)
            kpi_bar.pack(fill="x", padx=8, pady=(8, 4))
            self.kpi_cards: Dict[str, tuple] = {}
            specs = [
                ("rmse_ncg", "NCG-Net Spectral RMSE"),
                ("rmse_nai", "NeuronAI Only RMSE"),
                ("validity", "Biophysical Bounds"),
                ("aperiodic", "Observed 1/f chi"),
                ("ei_profile", "E/I Ratio & Profile"),
            ]
            for idx, (k, title) in enumerate(specs):
                card = ttk.Frame(kpi_bar, style="Card.TFrame", padding=8)
                card.grid(row=0, column=idx, sticky="nsew", padx=4)
                kpi_bar.columnconfigure(idx, weight=1)
                tlbl = ttk.Label(card, text=title, style="CardTitle.TLabel")
                tlbl.pack(anchor="w")
                self.kpi_title_labels[k] = tlbl
                v_var = tk.StringVar(value="--")
                s_var = tk.StringVar(value="")
                ttk.Label(card, textvariable=v_var, style="CardVal.TLabel").pack(anchor="w", pady=(2, 0))
                ttk.Label(card, textvariable=s_var, style="CardSub.TLabel").pack(anchor="w")
                self.kpi_cards[k] = (v_var, s_var)

            plot_frame = ttk.Frame(self.tab_eeg)
            plot_frame.pack(fill="both", expand=True, padx=8, pady=4)
            self.fig_eeg = Figure(figsize=(9.5, 5.2), dpi=100)
            self.canvas_eeg = FigureCanvasTkAgg(self.fig_eeg, master=plot_frame)
            toolbar = NavigationToolbar2Tk(self.canvas_eeg, plot_frame, pack_toolbar=False)
            toolbar.pack(side="top", fill="x")
            self.canvas_eeg.get_tk_widget().pack(fill="both", expand=True)

            tbl_frame = ttk.Frame(self.tab_eeg)
            tbl_frame.pack(fill="x", padx=8, pady=(0, 8))
            cols = ("Family", "CellGemma_DeltaTheta", "NCGNet_Alpha_MAP", "NCGNet_g_post", "NeuronAI_g_free", "MCMC_CrI95")
            self.eeg_tree = ttk.Treeview(tbl_frame, columns=cols, show="headings", height=5)
            for c, w in zip(cols, (130, 150, 140, 130, 130, 170)):
                self.eeg_tree.heading(c, text=c)
                self.eeg_tree.column(c, width=w, anchor="center")
            self.eeg_tree.pack(fill="x")

        def run_eeg_analysis(self) -> None:
            try:
                mode = self.source_mode_var.get()
                fs_fb = float(self.fs_fallback_var.get() or 250.0)
                line_hz = float(self.line_freq_var.get())

                base_spec = None
                base_name = None
                if mode == "bundled":
                    t_name = self.sample_var.get()
                    if not t_name:
                        messagebox.showwarning("No Sample", "No bundled .edf sample selected.")
                        return
                    t_path = SAMPLES_DIR / t_name
                    loaded_t = load_eeg_any(t_path)
                    if self.paired_base_var.get():
                        b_cand = "ds005779_sub-01_resting.edf" if "ds005779" in t_name else "ds005620_sub-1016_awake_rest.edf"
                        if b_cand != t_name and (SAMPLES_DIR / b_cand).exists():
                            loaded_b = load_eeg_any(SAMPLES_DIR / b_cand)
                            base_spec = extract_uploaded_eeg_spectrum(loaded_b["data_uv"], loaded_b["fs_hz"], line_freq_hz=line_hz, ch_names=loaded_b["ch_names"])
                            base_name = b_cand
                else:
                    if self.custom_target_path is None or not self.custom_target_path.exists():
                        messagebox.showinfo("Select EEG File", "Click 'Browse / Upload Target EEG File...' first.")
                        return
                    t_name = self.custom_target_path.name
                    loaded_t = load_eeg_any(self.custom_target_path, fs_override_hz=fs_fb)
                    if self.custom_base_path is not None and self.custom_base_path.exists():
                        loaded_b = load_eeg_any(self.custom_base_path, fs_override_hz=fs_fb)
                        base_spec = extract_uploaded_eeg_spectrum(loaded_b["data_uv"], loaded_b["fs_hz"], line_freq_hz=line_hz, ch_names=loaded_b["ch_names"])
                        base_name = self.custom_base_path.name

                spec_t = extract_uploaded_eeg_spectrum(loaded_t["data_uv"], loaded_t["fs_hz"], line_freq_hz=line_hz, ch_names=loaded_t["ch_names"])
                proto_key = PROTOCOL_OPTIONS[self.proto_label_var.get()]
                if proto_key in ("iTBS_BayK8644", "iTBS_Forskolin", "cTBS_Nifedipine", "cTBS_Mibefradil"):
                    rmt_val = float(round(self.rmt_var.get()))
                else:
                    rmt_val = 120.0 if "120RMT" in proto_key else (100.0 if "100RMT" in proto_key else 0.0)

                self.status_var.set(f"Running Bayesian inversion on {t_name}...")
                self.root.update_idletasks()

                inv = analyze_eeg_neuronai_vs_ncgnet(
                    target_feats=spec_t["features"],
                    priors_dict=priors,
                    protocol_base=proto_key,
                    rmt_pct=rmt_val,
                    baseline_feats=base_spec["features"] if base_spec else None,
                    run_mcmc_flag=bool(self.mcmc_var.get()),
                    n_mcmc=700,
                )
                cand_elec = rank_candidate_electrodes(spec_t, inv["spectral_profile"], spec_baseline=base_spec, top_k=5)
                stim_guide = build_experimental_stimulation_guide(
                    inv["hh_bridge_preset"],
                    inv["spectral_profile"],
                    candidate_electrodes=cand_elec,
                )
                pharm_res = run_cellgemma_pharmacological_search(inv, inv["spectral_profile"], res_dir=RES_P2)

                self.last_result = {
                    "target_file": t_name,
                    "baseline_file": base_name,
                    "protocol": proto_key,
                    "rmt_pct": rmt_val,
                    "loaded": loaded_t,
                    "spec": spec_t,
                    "inv": inv,
                    "candidate_electrodes": cand_elec,
                    "experimental_stimulation_guide": stim_guide,
                    "pharmacological_profile": pharm_res,
                }
                self.last_target_name = t_name

                # Update KPIs
                self.kpi_cards["rmse_ncg"][0].set(f"{inv['rmse_ncgnet']:.3f}")
                self.kpi_cards["rmse_ncg"][1].set(f"{inv['rmse_ncgnet'] - inv['rmse_neuronai']:+.3f} vs NeuronAI")
                self.kpi_cards["rmse_nai"][0].set(f"{inv['rmse_neuronai']:.3f}")
                self.kpi_cards["rmse_nai"][1].set("Unconstrained E/I gains")
                self.kpi_cards["validity"][0].set("100% Valid" if inv["valid_ncgnet"] else "Clipped")
                self.kpi_cards["validity"][1].set(f"{loaded_t['source_format']} ({spec_t['n_channels']} ch)")
                self.kpi_cards["aperiodic"][0].set(f"{spec_t['features']['aperiodic_1f_exp']:.2f}")
                self.kpi_cards["aperiodic"][1].set(f"{spec_t['duration_sec']:.1f} s @ {spec_t['fs_out']:.0f} Hz")
                prof = inv["spectral_profile"]
                prof_lbl = prof["label_es"] if self.is_es else prof["label_en"]
                prof_hint = prof["hint_es"] if self.is_es else prof["hint_en"]
                self.kpi_cards["ei_profile"][0].set(f"{inv['ei_ratio_ncgnet']:.2f} ({prof_lbl})")
                self.kpi_cards["ei_profile"][1].set(prof_hint)

                # Update Plots (2x2 clean layout)
                self.fig_eeg.clear()
                ax_ts = self.fig_eeg.add_subplot(2, 2, 1)
                ax_psd = self.fig_eeg.add_subplot(2, 2, 2)
                ax_gain = self.fig_eeg.add_subplot(2, 2, 3)
                ax_band = self.fig_eeg.add_subplot(2, 2, 4)

                eeg_p = spec_t["eeg_proc"]
                n_ch = min(4, eeg_p.shape[0])
                n_s = min(eeg_p.shape[1], int(5.0 * spec_t["fs_out"]))
                t_ax = np.arange(n_s) / spec_t["fs_out"]
                sep = max(25.0, float(np.percentile(np.abs(eeg_p[:n_ch, :n_s]), 98)) * 2.1)
                for ci in range(n_ch):
                    ax_ts.plot(t_ax, eeg_p[ci, :n_s] + (n_ch - 1 - ci) * sep, lw=0.75, color="#0072B2")
                    ax_ts.text(-0.1, (n_ch - 1 - ci) * sep, str(loaded_t["ch_names"][ci])[:8], ha="right", va="center", fontsize=8)
                ax_ts.set_yticks([])
                ax_ts.set_xlim(-0.6, 5.05)
                ax_ts.set_xlabel("Tiempo (s)" if self.is_es else "Time (s)")
                ax_ts.set_title(f"{'Señal EEG' if self.is_es else 'EEG Signal'}: {t_name[:30]} (5 s, 1-45 Hz)")

                ax_psd.semilogy(spec_t["freqs"], spec_t["psd_norm"], color="#111111", lw=1.7, label="EEG Obs." if self.is_es else "Observed EEG")
                ax_psd.semilogy(inv["freqs"], inv["psd_basal_norm"], color="#888888", ls=":", lw=1.1, label="NeuronAI Basal" if self.is_es else "Basal NeuronAI")
                ax_psd.semilogy(inv["freqs"], inv["psd_neuronai_norm"], color="#E69F00", ls="--", lw=1.4, label="NeuronAI Solo" if self.is_es else "NeuronAI Only")
                ax_psd.semilogy(inv["freqs"], inv["psd_ncgnet_norm"], color="#0072B2", lw=1.7, label="NCG-Net (MAP)")
                ax_psd.set_xlabel("Frecuencia (Hz)" if self.is_es else "Frequency (Hz)")
                ax_psd.set_ylabel("PSD Norm. (1/Hz)")
                ax_psd.set_title("Welch PSD vs. Ajuste Bayesiano" if self.is_es else "Welch PSD vs. Bayesian Fit")
                ax_psd.legend(fontsize=7.5, frameon=True)

                xf = np.arange(len(FAMILIES))
                ax_gain.bar(xf - 0.18, [inv["g_neuronai"][f] for f in FAMILIES], width=0.35, color="#E69F00", label="NeuronAI Solo" if self.is_es else "NeuronAI Only")
                ax_gain.bar(xf + 0.18, [inv["g_ncgnet"][f] for f in FAMILIES], width=0.35, color="#0072B2", label="NCG-Net (g_post)")
                ax_gain.axhline(1.0, color="k", ls=":", lw=0.9)
                ax_gain.set_xticks(xf)
                ax_gain.set_xticklabels(["NMDA", "AMPA", "GABA_A", "GABA_B/K"], fontsize=8)
                ax_gain.set_ylabel("Ganancia Relativa" if self.is_es else "Relative Gain")
                ax_gain.set_title("Ganancias Sinápticas Inferidas" if self.is_es else "Inferred Synaptic Receptor Gains")
                ax_gain.legend(fontsize=7.5, frameon=True)

                rb_keys = list(spec_t["rel_bands"].keys())
                rb_vals = [spec_t["rel_bands"][k] for k in rb_keys]
                ax_band.barh([k.split(" ")[0].capitalize() for k in rb_keys], rb_vals, color="#009E73", alpha=0.88)
                ax_band.set_xlabel("Fracción Espectral (1-45 Hz)" if self.is_es else "Relative Spectral Fraction (1-45 Hz)")
                ax_band.set_title(f"{'Potencia por Banda' if self.is_es else 'Band Power Distribution'} (chi={spec_t['features']['aperiodic_1f_exp']:.2f})")

                for ax in (ax_ts, ax_psd, ax_gain, ax_band):
                    ax.spines["top"].set_visible(False)
                    ax.spines["right"].set_visible(False)
                ax_ts.spines["left"].set_visible(False)

                self.fig_eeg.tight_layout(pad=1.2)
                self.canvas_eeg.draw_idle()

                # Populate Table
                for item in self.eeg_tree.get_children():
                    self.eeg_tree.delete(item)
                for f in FAMILIES:
                    cri_str = "--"
                    if inv["mcmc_summary"] and f in inv["mcmc_summary"]:
                        cri_str = f"[{inv['mcmc_summary'][f]['cri95_lo']:.3f}, {inv['mcmc_summary'][f]['cri95_hi']:.3f}]"
                    self.eeg_tree.insert(
                        "",
                        "end",
                        values=(
                            f,
                            f"{inv['delta_theta'][f]:+.4f}",
                            f"{inv['alpha_map'][f]:.4f}",
                            f"{inv['g_ncgnet'][f]:.4f}",
                            f"{inv['g_neuronai'][f]:.4f}",
                            cri_str,
                        ),
                    )
                self._refresh_hh_banner()
                self.status_var.set(f"Completed: {t_name} ({proto_key}, RMSE={inv['rmse_ncgnet']:.3f}).")
            except Exception as exc:
                self.status_var.set(f"Error: {exc}")
                messagebox.showerror("EEG Analysis Error", str(exc))

        def export_eeg_reports(self) -> None:
            if not self.last_result:
                messagebox.showinfo("Nothing to Export", "Run an EEG analysis first.")
                return
            out_dir = filedialog.askdirectory(title="Select Folder to Save CSV, JSON, and 300-DPI PNG Reports")
            if not out_dir:
                return
            od = Path(out_dir)
            stem = Path(self.last_target_name).stem
            inv = self.last_result["inv"]

            df = pd.DataFrame([
                {
                    "Family": f,
                    "CellGemma_DeltaTheta": inv["delta_theta"][f],
                    "NCGNet_Alpha_MAP": inv["alpha_map"][f],
                    "NCGNet_g_post": inv["g_ncgnet"][f],
                    "NeuronAI_g_free": inv["g_neuronai"][f],
                }
                for f in FAMILIES
            ])
            csv_p = od / f"{stem}_ncgnet_report.csv"
            json_p = od / f"{stem}_ncgnet_report.json"
            png_p = od / f"{stem}_ncgnet_figure.png"

            df.to_csv(csv_p, index=False)
            payload = {
                "target_file": self.last_result["target_file"],
                "baseline_file": self.last_result["baseline_file"],
                "protocol": self.last_result["protocol"],
                "rmt_pct": self.last_result["rmt_pct"],
                "rmse_ncgnet": inv["rmse_ncgnet"],
                "rmse_neuronai": inv["rmse_neuronai"],
                "ei_ratio_ncgnet": inv["ei_ratio_ncgnet"],
                "ei_ratio_neuronai": inv["ei_ratio_neuronai"],
                "spectral_profile": inv["spectral_profile"],
                "candidate_electrodes": self.last_result.get("candidate_electrodes", {}),
                "experimental_stimulation_guide": self.last_result.get("experimental_stimulation_guide", {}),
                "pharmacological_profile": self.last_result.get("pharmacological_profile", {}),
                "alpha_map": inv["alpha_map"],
                "g_ncgnet": inv["g_ncgnet"],
                "g_neuronai": inv["g_neuronai"],
                "delta_theta": inv["delta_theta"],
            }
            json_p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            self.fig_eeg.savefig(png_p, dpi=300, bbox_inches="tight")
            pharm = self.last_result.get("pharmacological_profile", {})
            if isinstance(pharm, dict) and pharm.get("top10"):
                top_p = od / f"{stem}_ncgnet_top10_pharma.csv"
                pd.DataFrame(pharm["top10"]).to_csv(top_p, index=False, encoding="utf-8-sig")
            messagebox.showinfo("Export Complete", f"Saved:\n- {csv_p.name}\n- {json_p.name}\n- {png_p.name}")

        def _build_tab_hh(self) -> None:
            link_bar = ttk.Frame(self.tab_hh, style="Card.TFrame", padding=8)
            link_bar.pack(fill="x", padx=8, pady=(8, 2))
            self.hh_link_var = tk.StringVar(value="Run Tab 1 EEG analysis to load EEG-linked conductance multipliers.")
            ttk.Label(link_bar, textvariable=self.hh_link_var, background="#FFFFFF", foreground="#142841", wraplength=640, font=("Segoe UI", 8, "bold")).pack(side="left", fill="x", expand=True)
            self.btn_hh_stim_guide = ttk.Button(link_bar, text="🧭 Protocol Guide", command=self._show_stim_guide)
            self.btn_hh_stim_guide.pack(side="right", padx=(6, 0))
            self.btn_hh_glossary = ttk.Button(link_bar, text="📖 Glossary", command=self._show_hh_glossary)
            self.btn_hh_glossary.pack(side="right", padx=(6, 0))
            self.btn_hh_from_eeg = ttk.Button(link_bar, text="Load Tab 1 EEG Profile", command=lambda: self.apply_hh_from_eeg(counter=False, switch_tab=False))
            self.btn_hh_from_eeg.pack(side="right", padx=(6, 0))
            self.btn_hh_counter = ttk.Button(link_bar, text="Test Counter-Modulation", command=lambda: self.apply_hh_from_eeg(counter=True, switch_tab=False))
            self.btn_hh_counter.pack(side="right", padx=(6, 0))

            ctrl = ttk.Frame(self.tab_hh, padding=8)
            ctrl.pack(fill="x")

            ttk.Label(ctrl, text="Subclass:").grid(row=0, column=0, sticky="w")
            self.hh_sub_var = tk.StringVar(value=list(ARCHETYPES.keys())[3])
            sub_cb = ttk.Combobox(ctrl, textvariable=self.hh_sub_var, values=list(ARCHETYPES.keys()), state="readonly", width=28)
            sub_cb.grid(row=0, column=1, padx=6)

            ttk.Label(ctrl, text="I_inj (pA):").grid(row=0, column=2, sticky="w", padx=(8, 2))
            self.hh_iinj_var = tk.DoubleVar(value=120.0)
            ttk.Spinbox(ctrl, from_=40, to=240, increment=10, textvariable=self.hh_iinj_var, width=6).grid(row=0, column=3, padx=4)

            ttk.Label(ctrl, text="g_Na fold:").grid(row=0, column=4, sticky="w", padx=(8, 2))
            self.hh_gna_var = tk.DoubleVar(value=1.0)
            ttk.Spinbox(ctrl, from_=0.3, to=2.5, increment=0.05, textvariable=self.hh_gna_var, width=6).grid(row=0, column=5, padx=4)

            ttk.Label(ctrl, text="g_M fold:").grid(row=0, column=6, sticky="w", padx=(8, 2))
            self.hh_gm_var = tk.DoubleVar(value=1.0)
            ttk.Spinbox(ctrl, from_=0.1, to=3.0, increment=0.05, textvariable=self.hh_gm_var, width=6).grid(row=0, column=7, padx=4)

            self.hh_gkd_fold = 1.0
            self.hh_gh_fold = 1.0
            self.hh_gca_fold = 1.0

            self.btn_sim_hh = ttk.Button(ctrl, text="Simulate Trace", style="Primary.TButton", command=self.run_hh_simulation)
            self.btn_sim_hh.grid(row=0, column=8, padx=(12, 0))

            self.fig_hh = Figure(figsize=(9.2, 3.6), dpi=100)
            self.canvas_hh = FigureCanvasTkAgg(self.fig_hh, master=self.tab_hh)
            self.canvas_hh.get_tk_widget().pack(fill="both", expand=True, padx=8, pady=4)

            self.hh_tree = ttk.Treeview(self.tab_hh, columns=("Item", "Value", "Description"), show="headings", height=9)
            for c, w in (("Item", 240), ("Value", 120), ("Description", 420)):
                self.hh_tree.heading(c, text=c)
                self.hh_tree.column(c, width=w, anchor="w" if c != "Value" else "center")
            self.hh_tree.pack(fill="x", padx=8, pady=(0, 8))

        def _show_hh_glossary(self) -> None:
            win = tk.Toplevel(self.root)
            win.title("Glosario HH+Ca2+ & ipfx" if self.is_es else "HH+Ca2+ & ipfx Glossary")
            win.geometry("760x440")
            txt = tk.Text(win, wrap="word", font=("Segoe UI", 9), padx=12, pady=10)
            txt.pack(fill="both", expand=True)
            content = (
                "PARÁMETROS HODGKIN–HUXLEY + Ca2+ / AHP:\n"
                "• I_inj (pA): Corriente despolarizante inyectada (proxy de entrada sináptica neta E/I).\n"
                "• g_Na (SCN1A/2A): Conductancia rápida de sodio (umbral y subida del potencial de acción).\n"
                "• g_Kd (KCNC1/2): Conductancia retardada de potasio (repolarización de espigas).\n"
                "• g_M (KCNQ2/3): Corriente lenta tipo M vinculada a GABA_B/K+; su alza frena el disparo.\n"
                "• g_h (HCN1/2): Corriente hiperpolarizante catiónica abundante en piramidales humanas L2/3.\n"
                "• g_Ca (CACNA1A): Entrada de Ca2+ y acoplamiento a AHP lento; g_L/C_m fijan tau_m.\n\n"
                "RASGOS ipfx Y CONTRA-MODULACIÓN:\n"
                "• rheobase_pA: Corriente mínima para disparar (SUBE en hipo-excitación, BAJA en hiper-excitación).\n"
                "• fi_slope_Hz_nA: Ganancia frecuencia-corriente (excitabilidad intrínseca).\n"
                "• adaptation_idx / fast_ahp_mV / spike_width_ms: Adaptación de disparo, repolarización y ancho de espiga.\n"
                "• Contra-Modulación: Empuje compensatorio opuesto al EEG (inhibitorio si es Hiper, excitatorio si es Hipo).\n"
                "• Beneficio Neto %: Reducción de desviación hacia Basal respecto al estado EEG sin contra-modulación."
                if self.is_es else
                "HODGKIN–HUXLEY + Ca2+ / AHP PARAMETERS:\n"
                "• I_inj (pA): Injected depolarizing current (proxy for net E/I synaptic drive).\n"
                "• g_Na (SCN1A/2A): Fast voltage-gated Na+ conductance (spike upstroke & excitability threshold).\n"
                "• g_Kd (KCNC1/2): Delayed-rectifier K+ conductance (spike repolarization).\n"
                "• g_M (KCNQ2/3): Slow M-type K+ adaptation brake linked to GABA_B/K+; raising it suppresses firing.\n"
                "• g_h (HCN1/2): Hyperpolarization-activated cation sag current enriched in Human L2/3 pyramids.\n"
                "• g_Ca (CACNA1A): High-voltage Ca2+ influx / AHP coupling; g_L & C_m set tau_m.\n\n"
                "ipfx TRAITS & COUNTER-MODULATION:\n"
                "• rheobase_pA: Minimum current to fire first spike (rises in hypo-excitable states, drops in hyper-excitable states).\n"
                "• fi_slope_Hz_nA: Frequency-current firing gain slope.\n"
                "• adaptation_idx / fast_ahp_mV / spike_width_ms: Adaptation slowing, undershoot trough, and spike half-width.\n"
                "• Counter-Modulation: Proportional opposing push (inhibitory for Hyper, excitatory for Hypo).\n"
                "• Net Benefit %: Fractional error reduction toward Basal relative to the untreated EEG state."
            )
            txt.insert("1.0", content)
            txt.configure(state="disabled")

        def _show_stim_guide(self) -> None:
            if not self.last_result or not self.last_result.get("experimental_stimulation_guide"):
                messagebox.showinfo(
                    "Sin EEG Analizado" if self.is_es else "No EEG Yet",
                    "Analiza primero un EEG en la Pestaña 1." if self.is_es else "Run Tab 1 EEG analysis first.",
                )
                return
            sg = self.last_result["experimental_stimulation_guide"]
            win = tk.Toplevel(self.root)
            win.title(
                "Guía de Referencia Experimental en Estimulación Transcraneal"
                if self.is_es
                else "Experimental Transcranial Stimulation Reference Guide"
            )
            win.geometry("800x460")
            txt = tk.Text(win, wrap="word", font=("Segoe UI", 9), padx=12, pady=10)
            txt.pack(fill="both", expand=True)
            lines = [
                sg["validation_scope_es" if self.is_es else "validation_scope_en"],
                "",
                f"{sg['direction_es' if self.is_es else 'direction_en']} | {sg['severity_es' if self.is_es else 'severity_en']}",
                f"{'Electrodo foco #1' if self.is_es else 'Hotspot #1'}: {sg['hotspot_electrode']} ({sg['hotspot_region_es' if self.is_es else 'hotspot_region_en']})",
                "",
            ]
            for pr in sg["protocols"]:
                lines.append(f"• {pr['modality_es' if self.is_es else 'modality_en']}: {pr['params_es' if self.is_es else 'params_en']}")
                lines.append(f"  - {'Analogía Paso 3' if self.is_es else 'Step 3 Analogy'}: {pr['analogy_es' if self.is_es else 'analogy_en']}")
                lines.append(f"  - {'Referencia' if self.is_es else 'Reference'}: {pr['reference']}")
                lines.append("")
            lines.append(sg["closed_loop_tip_es" if self.is_es else "closed_loop_tip_en"])
            txt.insert("1.0", "\n".join(lines))
            txt.configure(state="disabled")

        def _show_top10_pharma(self) -> None:
            if not self.last_result or not self.last_result.get("pharmacological_profile"):
                messagebox.showinfo(
                    "Sin EEG Analizado" if self.is_es else "No EEG Yet",
                    "Analiza primero un EEG en la Pestaña 1." if self.is_es else "Run Tab 1 EEG analysis first.",
                )
                return
            ph = self.last_result["pharmacological_profile"]
            bs = ph["best_single"]
            bc = ph["best_combo"]
            rc = ph["random_control"]
            win = tk.Toplevel(self.root)
            win.title(
                "Perfil de Neuromodulación CellGemma — Top 10 Combinaciones (Solo Investigación)"
                if self.is_es
                else "CellGemma-Guided Neuromodulation — Top 10 Pharmacological Hypotheses (Research Only)"
            )
            win.geometry("1120x520")
            hdr_txt = (
                f"{ph['disclaimer_es']}\n\n"
                f"• Mejor Diana Individual (k=1): {bs['combination']} = {bs['improvement_verified']:.1f}% [{bs['ci_lo']:.1f}, {bs['ci_hi']:.1f}]% ({bs['stability_es']}) | CellGemma {bs['cellgemma_coherence_pct']:.0f}%\n"
                f"• Mejor Combinación Multi-Diana (k<=3): {bc['combination']} = {bc['improvement_verified']:.1f}% [{bc['ci_lo']:.1f}, {bc['ci_hi']:.1f}]% ({bc['stability_es']}) | CellGemma {bc['cellgemma_coherence_pct']:.0f}%\n"
                f"• Control Aleatorio Emparejado: {rc['improvement_verified']:.1f}% [{rc['ci_lo']:.1f}, {rc['ci_hi']:.1f}]% | p = {ph['p_vs_random']:.4f}"
                if self.is_es else
                f"{ph['disclaimer_en']}\n\n"
                f"• Best Single-Target (k=1): {bs['combination']} = {bs['improvement_verified']:.1f}% [{bs['ci_lo']:.1f}, {bs['ci_hi']:.1f}]% ({bs['stability_en']}) | CellGemma {bs['cellgemma_coherence_pct']:.0f}%\n"
                f"• Best Multi-Target Combo (k<=3): {bc['combination']} = {bc['improvement_verified']:.1f}% [{bc['ci_lo']:.1f}, {bc['ci_hi']:.1f}]% ({bc['stability_en']}) | CellGemma {bc['cellgemma_coherence_pct']:.0f}%\n"
                f"• Matched Random Control: {rc['improvement_verified']:.1f}% [{rc['ci_lo']:.1f}, {rc['ci_hi']:.1f}]% | p = {ph['p_vs_random']:.4f}"
            )
            tk.Label(win, text=hdr_txt, justify="left", anchor="w", padx=10, pady=8, bg="#eef4fb", fg="#142841", wraplength=1080, font=("Segoe UI", 9)).pack(fill="x")
            cols = ("Rank", "Combination", "CRN_Pct", "CI95", "CellGemma_Pct", "Signature", "Manual_Equivalent", "Hypothesis")
            tree = ttk.Treeview(win, columns=cols, show="headings", height=12)
            for c, w in zip(cols, (48, 175, 85, 110, 95, 155, 220, 230)):
                tree.heading(c, text=c)
                tree.column(c, width=w, anchor="w" if c in ("Combination", "Signature", "Manual_Equivalent", "Hypothesis") else "center")
            for r in ph["top10"]:
                tree.insert(
                    "",
                    "end",
                    values=(
                        f"#{r['rank']}",
                        r["combination"],
                        f"{r['improvement_verified']:.1f}%",
                        f"[{r['ci_lo']:.1f}, {r['ci_hi']:.1f}]%",
                        f"{r['cellgemma_coherence_pct']:.1f}%",
                        r["closest_cellgemma_signature"],
                        r["manual_equivalent_es" if self.is_es else "manual_equivalent_en"],
                        r["hypothesis_es" if self.is_es else "hypothesis_en"],
                    ),
                )
            tree.pack(fill="both", expand=True, padx=8, pady=8)

        def _refresh_hh_banner(self, counter: bool = False) -> None:
            if not self.last_result:
                return
            inv = self.last_result["inv"]
            bp = inv.get("hh_bridge_preset", {})
            prof = inv.get("spectral_profile", {})
            ce = self.last_result.get("candidate_electrodes", {})
            hs = ce.get("primary_hotspot") if isinstance(ce, dict) else None
            hs_txt = f" · Hotspot #1={hs['electrode']} ({hs['region_es' if self.is_es else 'region_en']})" if hs else ""
            lbl = prof.get("label_es" if self.is_es else "label_en", "--")
            if counter:
                ct = bp.get("counter_type_es" if self.is_es else "counter_type_en", "")
                cd = bp.get("counter_delta_es" if self.is_es else "counter_delta_en", "")
                self.hh_link_var.set(f"{self.last_result['target_file']} · E/I={inv['ei_ratio_ncgnet']:.2f} ({lbl}){hs_txt} — {ct} ({cd})")
            else:
                rat = bp.get("rationale_es" if self.is_es else "rationale_en", "")
                self.hh_link_var.set(f"{self.last_result['target_file']} · E/I={inv['ei_ratio_ncgnet']:.2f} ({lbl}){hs_txt} — {rat}")

        def apply_hh_from_eeg(self, counter: bool = False, switch_tab: bool = False) -> None:
            if not self.last_result:
                messagebox.showinfo("No EEG Yet", "Run Tab 1 EEG analysis first.")
                return
            bp = self.last_result["inv"]["hh_bridge_preset"]
            cfg = bp["counter_modulation"] if counter else bp
            self.hh_sub_var.set(list(ARCHETYPES.keys())[3])
            self.hh_iinj_var.set(float(cfg["i_inj_pa"]))
            self.hh_gna_var.set(float(cfg["g_na_fold"]))
            self.hh_gm_var.set(float(cfg["g_m_fold"]))
            self.hh_gkd_fold = float(cfg["g_kd_fold"])
            self.hh_gh_fold = float(cfg["g_h_fold"])
            self.hh_gca_fold = float(cfg["g_ca_fold"])
            self._refresh_hh_banner(counter=counter)
            self.run_hh_simulation()
            if switch_tab:
                self.notebook.select(1)

        def run_hh_simulation(self) -> None:
            sub = self.hh_sub_var.get()
            pmul = ARCHETYPES[sub].copy()
            mul = pmul.copy()
            mul[0] *= float(self.hh_gna_var.get())
            mul[1] *= float(getattr(self, "hh_gkd_fold", 1.0))
            mul[2] *= float(self.hh_gm_var.get())
            mul[3] *= float(getattr(self, "hh_gh_fold", 1.0))
            mul[4] *= float(getattr(self, "hh_gca_fold", 1.0))
            theta = BASELINE_THETA * mul
            theta_basal = BASELINE_THETA * pmul
            i_inj = float(self.hh_iinj_var.get())

            v_basal = simulate_hh_ca_batch(theta_basal[None, :], i_inj_pa=120.0, dt=0.05, t_total=320.0)[0]
            traits_basal = biophysical_forward_numpy(theta_basal[None, :])[0]
            v = simulate_hh_ca_batch(theta[None, :], i_inj_pa=i_inj, dt=0.05, t_total=320.0)[0]
            traits = biophysical_forward_numpy(theta[None, :])[0]
            sp_base = int(np.sum((v_basal[:-1] < 0.0) & (v_basal[1:] >= 0.0)))
            sp_mod = int(np.sum((v[:-1] < 0.0) & (v[1:] >= 0.0)))

            traits_eeg = None
            sp_eeg = None
            if self.last_result and sub == list(ARCHETYPES.keys())[3]:
                bp_e = self.last_result["inv"].get("hh_bridge_preset")
                if bp_e:
                    me = pmul.copy()
                    me[0] *= float(bp_e["g_na_fold"]); me[1] *= float(bp_e["g_kd_fold"])
                    me[2] *= float(bp_e["g_m_fold"]); me[3] *= float(bp_e["g_h_fold"]); me[4] *= float(bp_e["g_ca_fold"])
                    the = BASELINE_THETA * me
                    ve = simulate_hh_ca_batch(the[None, :], i_inj_pa=float(bp_e["i_inj_pa"]), dt=0.05, t_total=320.0)[0]
                    traits_eeg = biophysical_forward_numpy(the[None, :])[0]
                    sp_eeg = int(np.sum((ve[:-1] < 0.0) & (ve[1:] >= 0.0)))

            hm = compute_hh_homeostatic_metrics(traits, sp_mod, traits_basal, sp_base, traits_eeg=traits_eeg, spikes_eeg=sp_eeg)
            ben_str = f" | Benefit={hm['recovery_benefit_pct']:+.1f}%" if hm["recovery_benefit_pct"] is not None else ""

            self.fig_hh.clear()
            ax = self.fig_hh.add_subplot(1, 1, 1)
            t_ms = np.arange(len(v)) * 0.05
            ax.plot(t_ms, v_basal, color="#94a3b8", ls="--", lw=1.1, label=f"{'Referencia Basal' if self.is_es else 'Basal Reference'} (+120 pA · {sp_base})")
            ax.plot(t_ms, v, color="#0072B2", lw=1.35, label=f"{'Neurona Actual' if self.is_es else 'Current Neuron'} (+{i_inj:.0f} pA · {sp_mod})")
            ax.set_xlabel("Tiempo (ms)" if self.is_es else "Time (ms)")
            ax.set_ylabel("Potencial V (mV)" if self.is_es else "Membrane Potential V (mV)")
            ax.set_title(f"{sub} (+{i_inj:.0f} pA) · Align={hm['alignment_pct']:.1f}%{ben_str} | Spikes: {sp_mod} vs {sp_base}")
            ax.legend(fontsize=7.5, frameon=True, loc="upper right")
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            self.fig_hh.tight_layout()
            self.canvas_hh.draw_idle()

            for item in self.hh_tree.get_children():
                self.hh_tree.delete(item)
            for nm, tb, val in zip(TRAIT_NAMES, traits_basal, traits):
                self.hh_tree.insert("", "end", values=(f"ipfx Trait: {nm}", f"{val:.4f}", f"Basal={tb:.4f} (Delta={val - tb:+.4f})"))
            for nm, val in zip(THETA_NAMES, theta):
                self.hh_tree.insert("", "end", values=(f"Conductance: {nm}", f"{val:.4f}", "Biophysical Hodgkin-Huxley parameter"))

        def _build_tab_audit(self) -> None:
            bar = ttk.Frame(self.tab_audit, padding=8)
            bar.pack(fill="x")
            self.audit_map = {
                "Phase 1 vs. Phase 2 Audit": RES_P2 / "audit_phase1_vs_phase2.csv",
                "Patch-seq M0-M4 Ablation Summary": RES_P2 / "ablation_summary.csv",
                "Paired Wilcoxon + BH-FDR vs M4": RES_P2 / "ablation_wilcoxon_fdr.csv",
                "OpenNeuro EEG Head-to-Head vs NeuronAI": RES_P2 / "eeg_head_to_head_neuronai_vs_ncgnet.csv",
                "12-Perturbation Benchmark": RES_P2 / "perturbation_benchmark.csv",
                "Local NeuronAI 17-Column Circuit Readouts": RES_P2 / "neuronai_circuit_perturbations.csv",
            }
            self.lbl_audit_tbl = ttk.Label(bar, text="Empirical Table:")
            self.lbl_audit_tbl.pack(side="left")
            self.audit_var = tk.StringVar(value=list(self.audit_map.keys())[0])
            cb = ttk.Combobox(bar, textvariable=self.audit_var, values=list(self.audit_map.keys()), state="readonly", width=40)
            cb.pack(side="left", padx=6)
            cb.bind("<<ComboboxSelected>>", lambda _e: self.load_audit_table())

            pngs = sorted([p.name for p in FIG_P2.glob("*.png") if p.name != "contact_sheet.png"])
            self.lbl_audit_fig = ttk.Label(bar, text="Figure:")
            self.lbl_audit_fig.pack(side="left", padx=(14, 4))
            self.fig_pick_var = tk.StringVar(value=pngs[0] if pngs else "")
            fcb = ttk.Combobox(bar, textvariable=self.fig_pick_var, values=pngs, state="readonly", width=36)
            fcb.pack(side="left", padx=4)
            fcb.bind("<<ComboboxSelected>>", lambda _e: self.load_audit_figure())

            tbl_wrap = ttk.Frame(self.tab_audit)
            tbl_wrap.pack(fill="x", padx=8, pady=4)
            self.audit_tree = ttk.Treeview(tbl_wrap, show="headings", height=7)
            xsb = ttk.Scrollbar(tbl_wrap, orient="horizontal", command=self.audit_tree.xview)
            self.audit_tree.configure(xscrollcommand=xsb.set)
            self.audit_tree.pack(fill="x")
            xsb.pack(fill="x")

            self.fig_audit = Figure(figsize=(9.2, 4.3), dpi=100)
            self.canvas_audit = FigureCanvasTkAgg(self.fig_audit, master=self.tab_audit)
            self.canvas_audit.get_tk_widget().pack(fill="both", expand=True, padx=8, pady=(0, 8))
            if pngs:
                self.root.after(300, self.load_audit_figure)

        def load_audit_table(self) -> None:
            path = self.audit_map.get(self.audit_var.get())
            if not path or not path.exists():
                return
            df = pd.read_csv(path)
            cols = list(df.columns)
            for item in self.audit_tree.get_children():
                self.audit_tree.delete(item)
            self.audit_tree["columns"] = cols
            for c in cols:
                self.audit_tree.heading(c, text=c)
                self.audit_tree.column(c, width=130, anchor="center")
            for _, row in df.head(200).iterrows():
                vals = [f"{v:.4f}" if isinstance(v, (float, np.floating)) and np.isfinite(v) else str(v) for v in row.values]
                self.audit_tree.insert("", "end", values=vals)

        def load_audit_figure(self) -> None:
            fn = self.fig_pick_var.get()
            p = FIG_P2 / fn
            if not p.exists():
                return
            img = Image.open(p)
            self.fig_audit.clear()
            ax = self.fig_audit.add_subplot(1, 1, 1)
            ax.imshow(np.asarray(img))
            ax.axis("off")
            ax.set_title(fn, fontsize=9)
            self.fig_audit.tight_layout(pad=0.2)
            self.canvas_audit.draw_idle()

    root_win = tk.Tk()
    NCGNetDesktopApp(root_win)
    root_win.mainloop()


def main() -> int:
    parser = argparse.ArgumentParser(description="NCG-Net Multiscale Desktop Explorer")
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Run headless end-to-end verification (6 real .edf files + HH+Ca simulator + Phase 2 audit) without opening a window.",
    )
    args = parser.parse_args()
    if args.self_test:
        return run_headless_self_test()
    launch_desktop_gui()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
