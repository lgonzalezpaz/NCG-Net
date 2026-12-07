# NCG-Net v1.1.0 — Comprehensive User & Reviewer Manual

> **Research-Only Hypothesis Generator:** NCG-Net is a quantitative *in silico* research tool designed for computational neuroscience exploration, hypothesis generation, and peer review. Its outputs **are not clinical diagnoses, medical prescriptions, or treatment recommendations**. Built independently upon Apache 2.0 `google/cellgemma-e4b` (not affiliated with or endorsed by Google DeepMind) and our in-house multiscale **NeuronAI (v3.0)** engine extending **Neuron ASD** (*Neuroinformatics*, 2026; DOI: `10.1007/s12021-026-09839-5`).

> **Official Repository, Zenodo DOI & Cloud Launch:** GitHub: `https://github.com/lgonzalezpaz/NCG-Net` · Permanent Zenodo DOI: `https://doi.org/10.5281/zenodo.24916112` · Live Web App: `https://ncg-net.streamlit.app` · 1-Click Colab: `https://colab.research.google.com/github/lgonzalezpaz/NCG-Net/blob/main/NCG_Net_Explorer.ipynb`

---

## 1. What NCG-Net Does (and Why It Couples CellGemma with NeuronAI)

Modern single-cell transcriptomic foundation models such as **CellGemma (`google/cellgemma-e4b`)** predict how cells change their gene expression in response to small molecules, cytokines, or genetic knockouts—but they were pretrained predominantly on non-neuronal cell lines (`K562`, `Tahoe` cancer panels, `PBMCs`) and know nothing about membrane ion-channel differential equations, refractory bounds, or macroscopic human EEG oscillations. Conversely, biophysical simulators (**NeuronAI / Neuron ASD**) accurately generate cortical voltage traces and 1–45 Hz EEG spectra from synaptic excitation/inhibition (E/I) parameters, but lack genome-scale molecular priors to constrain which receptor families should move under a given drug or neuromodulation protocol.

**NCG-Net bridges both scales:** it translates transcriptomic perturbation priors (or real single-cell Patch-seq profiles) through a physiology-constrained bridge into single-cell Hodgkin–Huxley dynamics and Bayesian EEG spectral inversion.

```mermaid
flowchart LR
    A["Single-Cell Transcriptome / Drug or rTMS Chemical Proxy"] --> B["Layer 1: CellGemma E4B + 20-Gene Neural Safety Whitelist"]
    B --> C["Layer 2: 5-Seed Interpretable Bridge & Bounded Delta_theta"]
    C --> D["Layer 3a: Single-Cell HH+Ca2+ ODE (ipfx Traits)"]
    C --> E["Layer 3b: Bayesian EEG Spectral Inversion (NeuronAI E/I Mass)"]
    F["Real Human EEG (.edf, .bdf, .set, BrainVision, .csv)"] --> E
    E --> G["Posterior g_post, alpha_MAP, RMSE Fit & Exportable Report"]
```

---

## 2. How the 3-Layer Engine Works

### 2.1 Single-Cell Biophysical Branch (`src/neuronai_adapter.py`, `src/run_ncg_net_phase2.py`)
- **Layer 1 (`src/cellgemma_interface.py`):** Streams transcriptomic profiles (`19,881` protein-coding genes) through `torch.qint8`-quantized `google/cellgemma-e4b` to extract 2,560-d context embeddings and vehicle-contrasted neural ion-channel log-odds.
- **Layer 2:** An ensemble of $K = 5$ regularized neural-linear bridge decoders combines a 24-gene ion-channel/synaptic panel with 32-d PCA embeddings to predict 7 strictly positive conductances $\theta = (g_{\text{Na}}, g_{\text{Kd}}, g_{\text{M}}, g_{\text{h}}, g_{\text{Ca}}, g_{\text{L}}, C_{\text{m}})^\top$ plus epistemic uncertainty ($\sigma_{\text{epistemic}}$).
- **Layer 3:** Integrates a single-compartment Hodgkin–Huxley + $\text{Ca}^{2+}$ / AHP conductance model ($\Delta t = 0.05\text{ ms}$) to predict six `ipfx` intrinsic traits (`spike_width_ms`, `rheobase_pA`, `tau_m_ms`, `fi_slope_Hz_nA`, `fast_ahp_mV`, `adaptation_idx`) and maps shifts into NeuronAI v3.0 17-column Wendling cortical parameters (`1/f` exponent, `rel_beta`, `rel_alpha`, `IAF`, and Kuramoto synchrony).

### 2.2 Human EEG Spectral Inversion & Drug/rTMS Proxy Branch (`src/cellgemma_tms_proxy.py`, `src/neuronai_eeg_bayesian_bridge.py`, `src/eeg_io.py`)
1. **Curated 20-Gene Neural Safety Filter (`CURATED_NEURAL_PANEL`):** Because raw CellGemma predictions emit mitochondrial, ribosomal, or cancer-line genes (`MT-ND1`, `ACTB`, `MYH9`, `CYP3A4`, `ALB`), NCG-Net strips ~12,910 off-target background transcripts and retains only 20 curated neural E/I and plasticity genes across 5 families:
   - **NMDA:** `GRIN1`, `GRIN2A`, `GRIN2B`
   - **AMPA:** `GRIA1`, `GRIA2`, `GRIA3`
   - **GABA\_A:** `GABRA1`, `GABRA2`, `GABRB2`, `GABRG2`
   - **GABA\_B/K:** `GABBR1`, `GABBR2`, `KCNQ2`, `KCND2`
   - **Excitability / Plasticity:** `CACNA1C`, `SCN1A`, `KCNC1`, `BDNF`, `NTRK2`, `ARC`
   Each receptor family yields a bounded directional prior $\Delta\theta_k = \tanh(\sum_{i \in k} w_i \cdot \text{LFC}_i) \in (-1, +1)$.
2. **rTMS Intensity Dose Calibration:** Stimulation intensity (`% RMT` around 100% RMT and 600 pulses) scales the virtual `Concentration:` input for PubChem chemical proxies (excitatory iTBS via **Bay K 8644** or **Forskolin**; inhibitory cTBS via **Nifedipine** or **Mibefradil**; plus **Propofol** and **Sertraline + iTBS**).
3. **Standardized EEG Spectral Extraction (`extract_uploaded_eeg_spectrum`):** Resamples to 250 Hz, removes flat/NaN channels, applies Common Average Reference (CAR if $\ge 4$ channels), applies a 1–45 Hz 4th-order Butterworth bandpass + 50/60 Hz mains notch filter, computes Welch PSD (2-s Hann windows, 50% overlap), and extracts 5 features: `log_theta` (4–8 Hz), `log_alpha` (8–13 Hz), `log_beta` (13–30 Hz), `log_gamma` (30–45 Hz), and the 5–40 Hz aperiodic `1/f` exponent $\chi$.
4. **Directionally Constrained Bayesian Inversion vs. Unconstrained NeuronAI Only:**
   - **NeuronAI Only** optimizes 4 free receptor gains $g_k \in [0.15, 2.50]^4$ directly to match EEG spectra without molecular constraints—so it can achieve low spectral error via biologically implausible or conflicting parameter combinations.
   - **NCG-Net** constrains synaptic receptor gains to follow the sign of CellGemma's directional prior $\Delta\theta_k$ while fitting patient-specific non-negative amplitude scaling factors $\alpha_k \in [0, 2.5]$ (MAP optimization or Metropolis–Hastings MCMC for 95% Credible Intervals):
     $$g_k^{\text{post}} = g_k^{\text{basal}} \cdot (1 + \alpha_k \cdot \Delta\theta_k), \qquad \alpha_k \in [0, 2.5], \qquad g_k^{\text{post}} \in [0.15, 2.50]$$
   - Inside the linearized Jansen–Rit cortical mass core (`BasalNeuralMassParams`), effective excitatory/inhibitory population drive follows:
     $$\text{Inferred } E/I \text{ Gain Ratio} = \frac{0.55\, g_{\text{AMPA}} + 0.45\, g_{\text{NMDA}}}{0.65\, g_{\text{GABA}_A} + 0.35\, g_{\text{GABA}_B/K}}$$

---

## 3. How to Launch & Upload Real EEGs

| Platform | Entry Point | Notes |
| :--- | :--- | :--- |
| **Windows 1-Click Desktop App** | Double-click `Launch_NCG_Net.bat` (or `NCG_Net_PC_Desktop.exe`) | Opens a 5-step chromeless local app (English default, 1-click `Español` switch) with native PC file picker & auto-saved `.DOCX` reports in `NCG_Net_Reports/` |
| **Web Dashboard (Cloud / Local)** | `streamlit run streamlit_app.py` (or **Open in Streamlit** badge) | 4 interactive tabs, sidebar sample `.edf` download button, in-memory `.DOCX`/`.CSV`/`.JSON`/`.PNG` export |
| **Google Colab Notebook** | Open `NCG_Net_Explorer.ipynb` (or **Open in Colab** badge) | Run all cells in 1 click; set `USE_CUSTOM_UPLOAD = True` in Cell 2 to upload your own EEG |
| **Cross-Platform Tkinter GUI** | `python desktop_app.py` | Lightweight native Tk window with `Export CSV + JSON + 300-DPI PNG...` |

### Supported EEG File Formats (`src/eeg_io.py`)
- **EDF / BDF (`.edf`, `.bdf`):** Native pure-Python binary parser (16-bit EDF & 24-bit BioSemi BDF).
- **BrainVision (`.zip` containing `.vhdr` + `.eeg`, or local `.vhdr` adjacent to `.eeg`).**
- **EEGLAB (`.set`, single-file SciPy loader or adjacent `.fdt`).**
- **Tabular & NumPy Matrices (`.csv`, `.tsv`, `.txt`, `.npz`, `.npy`):** Uses `Fallback Fs (Hz)` only if headerless.
- **Line Notch Selection:** Use **50 Hz** for European/Asian/Latin American 50 Hz mains (`ds005620`) and **60 Hz** for 60 Hz mains (`ds005779`, Americas).

---

## 4. Result Interpretation Dictionary

| Metric / Variable | Meaning & Range | How to Interpret in Practice |
| :--- | :--- | :--- |
| **Observed $1/f$ Exponent $\chi$** | Spectral slope of $\log_{10}\text{PSD}(f)$ over 5–40 Hz (approx. `0.1` to `3.5`) | Proxy for excitation/inhibition balance (Gao et al., 2017). **Low $\chi$ (< 1.2)** indicates flattened spectrum / higher fast beta–gamma E/I ratio or TMS-evoked arousal; **High $\chi$ (> 2.3)** indicates steep low-frequency slowing / elevated GABAergic inhibition (e.g., propofol sedation). |
| **Relative Band Powers** | Spectral fraction in $\delta$ (1–4 Hz), $\theta$ (4–8 Hz), $\alpha$ (8–13 Hz), $\beta$ (13–30 Hz), $\gamma$ (30–45 Hz) | Summarizes dominant cortical oscillatory regime; paired shifts reveal whether modulation moves power toward alpha/slow waves or beta/gamma rhythms. |
| **CellGemma $\Delta\theta_k$** | Bounded prior in $(-1, +1)$ from curated neural log-odds | **Prediction of direction** imposed by the drug/rTMS proxy *before* looking at the subject's EEG (`+` = increases receptor family drive; `-` = suppresses receptor family drive). |
| **NCG-Net $\alpha_{\text{MAP}}$** | Patient-specific posterior scaling in $[0, 2.5]$ | **How strongly that molecular pathway had to be expressed** to explain the patient's EEG. If $\alpha_k \approx 0$, either that pathway was already at baseline or CellGemma's sign conflicted with the observed EEG shift! |
| **NCG-Net $g_{\text{post}}$** | Post-modulation synaptic gain per family (`NMDA`, `AMPA`, `GABA_A`, `GABA_B_K`), relative to `1.000` basal | `> 1.000` = inferred receptor potentiation/up-regulation; `< 1.000` = inferred attenuation/blockade. Stays clipped cleanly inside $[0.15, 2.50]$. |
| **Inferred E/I & Spectral Profile** *(Automatic Step 2 KPI Card)* | Weighted E/I gain ratio $(0.55\,g_{\text{AMPA}}+0.45\,g_{\text{NMDA}})/(0.65\,g_{\text{GABA}_A}+0.35\,g_{\text{GABA}_B/K})$ coupled with 5–40 Hz $1/f$ $\chi$ | Automatically computed in Step 2 of the Desktop App, Streamlit, Tkinter GUI, and Colab: classifies each analysis into **`Hyper-excitable`** ($E/I > 1.15$ paired, or $\chi < 1.20$ single resting), **`Balanced`**, or **`Hypo-excitable`** ($E/I < 0.85$ paired, or $\chi > 2.15$ single resting) alongside a hypothesis exploration hint. |
| **NeuronAI Only $g_{\text{free}}$** | Unconstrained gain fit without CellGemma priors | Useful reference, but often collapses multiple channels to the lower clamp `0.150` to overfit 5 features with 4 free gains (high degeneracy / overfitting risk). |
| **NCG-Net RMSE vs. NeuronAI RMSE** | Root-mean-square error across the 5 spectral features | Lower RMSE means closer spectral reproduction. **Crucial rule:** if CellGemma's prior aligns with physiology (`ds005620` paired Propofol+TMS, or `ds005779` `110% RMT`), NCG-Net fits cleanly *and* avoids unphysiological gain collapse. If `NCG-Net RMSE >> NeuronAI RMSE` and `alpha_MAP` saturates at `0` or `2.5`, the chosen CellGemma prior conflicts with the EEG (flagging a **model-prior mismatch**, as seen at `120% RMT`). |
| **MCMC 95% CrI** | 95% Credible Interval for each $\alpha_k$ (optional toggle) | Narrow CrI far above `0` = high identifiability; wide CrI spanning `[0.0, 2.4]` = weakly constrained receptor parameter from scalp EEG alone. |

---

## 5. Applying NCG-Net to Real EEGs: How to Derive Hypothetical Modulations

Users frequently ask: *"Given a real EEG, what modulation strategy does NCG-Net suggest, and how do I decide between candidate protocols?"* Because NCG-Net is a **forward-to-inverse mechanistic deconvolution & screening engine**, there are **two distinct ways** to use it on real EEGs:

### Workflow A — Paired Recording (*Baseline EEG vs. Post-Intervention EEG*)
Use this when you have both a baseline EEG and a post-drug / post-TMS / task EEG from the same subject (e.g., resting vs. propofol sedation, or resting vs. active rTMS):
1. Load the **Target EEG** and enable **Paired Baseline** (same mains Notch frequency).
2. Run NCG-Net under the known or hypothesized protocol prior.
3. Read **`g_post` (`NMDA`, `AMPA`, `GABA_A`, `GABA_B_K`)** and **`Inferred E/I Ratio`**: this yields a **subject-specific mechanistic hypothesis** estimating which receptor families drove the observed spectral shift without collapsing to degenerate boundary artifacts (`0.150`), provided `NCG-Net RMSE` is low and $\alpha_{\text{MAP}}$ fits cleanly.

### Workflow B — Single Resting EEG (*Screening Candidate Modulations to Rebalance E/I*)
When you only have a **single baseline/resting EEG** (e.g., an individual subject recording without post-TMS EEG yet) and want to explore **which hypothetical neuromodulation or pharmacological direction aligns best** with rebalancing that subject's spectral phenotype:

1. **Step 1 — Characterize Baseline E/I Phenotype:**
   Run the resting EEG once (`No paired baseline`). Look at **`Observed 1/f chi`**, **`Relative Band Powers`**, and the baseline **`Inferred E/I Ratio`**:

| Observed Resting EEG Phenotype | Mechanistic Interpretation (Research Hypothesis) | Hypothetical Counter-Modulation Direction to Explore In Silico | Candidate Prior Presets in Tool |
| :--- | :--- | :--- | :--- |
| **Flattened spectrum ($\chi < 1.2$), elevated $\beta/\gamma$ fraction, unconstrained $E/I > 1.15$** | Hyper-excitable / disinhibited cortical E/I state | Potentiate inhibitory tone (`GABA_A` / `GABA_B/K`) or attenuate glutamatergic L-type $\text{Ca}^{2+}$ / `AMPA`/`NMDA` drive | `Propofol_5uM` *(pharmacological GABA benchmark)*, `cTBS_Mibefradil` *(LTD-like inhibitory chemical proxy)* |
| **Steep spectrum ($\chi > 2.1$), strong slow ($\delta/\theta$) dominance, low $\beta/\gamma$, $E/I < 0.85$** | Hypo-excitable / excess inhibitory or slow-wave state | Enhance excitatory cortical drive (`AMPA` / `NMDA` LTP-like plasticity, mild GABA dampening) | `iTBS_BayK8644` at **`100–110% RMT`** *(note: avoid zero-shot 120% RMT extrapolation due to verified proxy sign inversion)*, `iTBS_Forskolin` |
| **Near-normative $\chi \approx 1.3\text{–}2.0$, well-formed $\alpha$ peak** | Near-balanced baseline E/I state | Moderate bidirectional testing (`100% RMT` iTBS vs. cTBS); check **MCMC 95% CrI** to test sensitivity | Compare `iTBS_BayK8644 (100% RMT)` vs. `cTBS_Mibefradil (100% RMT)` + **Single-Cell HH Lab** |

2. **Step 2 — Screen Candidate Priors Using 4 Quality Gates:**
   Test 2–3 relevant protocols on the same EEG and compare results side by side using these acceptance criteria:
   - **Gate 1 (Validity):** `Bounds Validity == 100% Valid` (guaranteed by NCG-Net clamping).
   - **Gate 2 (Prior Consistency):** Check that at least 1–2 relevant $\alpha_{\text{MAP}}$ parameters are **non-zero** ($\alpha_{\text{MAP}} > 0.1$) and `NCG-Net RMSE` stays competitive with `NeuronAI Only RMSE`. If **all** $\alpha_{\text{MAP}} = 0$, CellGemma's prior points in the exact opposite direction of the EEG difference—meaning that specific proxy does **not** explain that EEG pattern.
   - **Gate 3 (Dose–Sign Sanity Check):** Inspect `Delta_theta` in **CellGemma Safety Filter** (Tab 3 / Step 4). As documented in the Phase 2 audit (Manuscript Table 4), **known empirical limitation:** zero-shot `iTBS_BayK8644` at **`120% RMT`** flips $\Delta\theta_{\text{NMDA}}$ (`-0.025`) and $\Delta\theta_{\text{AMPA}}$ (`-0.224`) negative relative to `100–110% RMT`, and `cTBS_Nifedipine` predicts broad positive deltas due to non-neuronal Tahoe pretraining noise. Always verify $\Delta\theta_k$ sign before interpreting biological direction!
   - **Gate 4 (Single-Cell Mechanistic Plausibility):** Translate the winning `g_post` hypothesis to **Step 3 / Tab 2 (HH+Ca Lab)**—for example, test whether reducing $g_{\text{M}}$ or increasing $g_{\text{Na}}$ in `Pvalb` vs. `Human L2/3 Pyramidal` matches expected excitability changes.

---

## 6. Worked Examples on Bundled Real OpenNeuro CC0 `.edf` Recordings

All values below were directly generated by running `ncg-net-v1.1.0/src/eeg_io.py` on the six 19-channel, 30-second, 250 Hz OpenNeuro `.edf` recordings bundled in `examples/real_eeg_samples/`:

| Case (Bundled `.edf` + Protocol) | $\chi_{\text{obs}}$ & Dominant Bands | NCG-Net RMSE vs. NeuronAI | CellGemma $\Delta\theta$ (`NMDA/AMPA/GABA_A/GABA_B`) | Fitted $\alpha_{\text{MAP}}$ | Posterior $g_{\text{post}}$ (`NCG-Net`) & $E/I$ | How to Read This Output |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`ds005620_sub-1016_propofol_sed2.edf`** *(paired w/ `awake_rest`, 50 Hz, `Propofol_5uM`)* | $\chi = 3.183$ ($\delta = 0.819$, $\gamma = 0.002$) | `0.668` vs. `0.220` | `+0.369 / +0.284 / +0.174 / +0.207` | `0.00 / 0.00 / 2.50 / 2.50` | `1.000 / 1.000 / 1.435 / 1.518` ($E/I = 0.683$) | Classic propofol slow-wave sedation: NCG-Net selectively amplifies **only `GABA_A` (+43.5%) and `GABA_B/K` (+51.8%)** while holding AMPA/NMDA untouched at `1.000`, whereas NeuronAI Only drops AMPA down to the floor clamp `0.150`. |
| **`ds005620_sub-1016_propofol_tms.edf`** *(paired w/ `awake_rest`, 50 Hz, `Propofol+TMS`)* | $\chi = 0.132$ ($\beta = 0.421$, $\gamma = 0.257$) | `0.975` vs. `0.495` | `+0.361 / +0.182 / +0.198 / +0.232` | `0.00 / 1.98 / 0.00 / 0.00` | `1.000 / 1.360 / 1.000 / 1.000` ($E/I = 1.198$) | Paired TMS during sedation flattens $1/f$ and boosts $\beta/\gamma$; NCG-Net isolates **+36.0% AMPA** modulation with stable $E/I = 1.198$, whereas NeuronAI Only collapses 3 families (`NMDA`, `GABA_A`, `GABA_B/K`) to `0.150` (`E/I = 3.826`). |
| **`ds005779_sub-01_tms_110RMT.edf`** *(paired w/ `resting`, 60 Hz, `iTBS_BayK8644` @ `110%`)* | $\chi = 2.096$ ($\delta = 0.740$, $\theta = 0.157$) | `0.084` vs. `0.037` | `+0.181 / +0.204 / +0.263 / -0.001` | `0.00 / 0.53 / 0.00 / 0.01` | `1.000 / 1.109 / 1.000 / 1.000` ($E/I = 1.060$) | Near-exact spectral fit (`RMSE = 0.084`): identifies mild **+10.9% AMPA potentiation** consistent with sub-suprathreshold excitatory iTBS (`110% RMT`). |
| **`ds005779_sub-01_tms_120RMT.edf`** *(paired w/ `resting`, 60 Hz, `iTBS_BayK8644` @ `120%`)* | $\chi = 1.639$ ($\delta = 0.820$, $\beta = 0.045$) | `0.280` vs. `0.062` | `-0.025 / -0.224 / -0.112 / -0.063` | `0.93 / 0.33 / 2.50 / 0.85` | `0.977 / 0.926 / 0.720 / 0.947` ($E/I = 1.187$) | **Diagnostic warning example:** at `120% RMT`, CellGemma flips $\Delta\theta$ negative—so to raise $E/I$ ($1.187$) the optimizer has to attenuate `GABA_A` (`0.720`) instead of boosting `AMPA/NMDA`, increasing RMSE (`0.280` vs `0.084` at `110% RMT`). |

---

## 7. What "Balanced" Means & Using the Step 2 → Step 3 Mechanistic Bridge

- **What does `Balanced` (`E/I ≈ 0.85–1.15`, `χ ≈ 1.3–2.0`) mean in Step 2?**
  It indicates no extreme cortical hyper-excitability or slow-wave suppression: excitatory (`AMPA`/`NMDA`) and inhibitory (`GABA_A`/`GABA_B/K`) receptor gains remain close to homeostatic equilibrium (`1.00×`).
  - *If analyzing a single resting EEG:* no unidirectional rebalancing ("shift-to-norm") is required; instead, test **bidirectional protocol sensitivity** (`100% RMT` `iTBS` vs. `cTBS`) and verify identifiability with **MCMC 95% CrI**.
  - *If analyzing a paired EEG (`Target` vs. `Baseline`):* a `Balanced` shift means the tested intervention left net global E/I balance preserved rather than driving overt hyper- or hypo-excitation.
- **Step 2 → Step 3 Mechanistic Bridge & Homeostatic Scoring (`Send EEG Profile → Step 3`):**
  Click **`Send EEG Profile → Step 3`** in Step 2 (or simply switch to Tab 3/2 in the desktop/Streamlit apps, or use Cell 3 in Colab) to automatically map inferred EEG receptor gains `(AMPA, NMDA, GABA_A, GABA_B/K)` *and* single-EEG $1/f$ exponent $\chi$ onto a **Human L2/3 Pyramidal Neuron** (`I_inj`, `g_Na`, `g_Kd`, `g_M`, `g_h`, `g_Ca`), plot **Current Neuron (blue)** overlaid against **Basal Reference (dashed gray, +120 pA)**, inspect spike counts, **`Δ vs. Basal`** `ipfx` traits, and open the built-in collapsible **HH+Ca²⁺ / `ipfx` Glossary** anytime.
  - **What does "Counter-Modulation" mean (and how does it vary)?** It applies a realistic **proportional opposing push** restoring `~80–94%` Homeostatic Alignment while preserving a non-zero physiological residual (distinct from `100%` manual Basal reset): for **`Hyper-excitable`** EEGs it applies *inhibitory braking* (`cTBS / GABA-like`, lowering `I_inj`/`g_Na` and raising `g_M`); for **`Hypo-excitable`** EEGs it applies *excitatory rescue* (`iTBS / AMPA-Na-like`, boosting `I_inj`/`g_Na` and lowering `g_M`); for **`Balanced`** EEGs it verifies `1.00×` homeostasis (`Net Benefit = 0%` because no opposing shift is needed).
  - **Homeostatic Alignment (%) & Net Benefit (%):** Before clicking Counter-Modulation, the untreated EEG cellular state shows `Net Benefit = +0.0%` by definition; clicking **Test Counter-Modulation** in Hyper-/Hypo-excitable EEGs raises Alignment into **`~80–94%`** and yields **`~+65% to +92%`** Net Benefit vs. the untreated EEG state.
- **Exploratory Candidate Target Electrodes (`Step 2 → Step 3`):**
  Step 2 ranks all recorded 10–20 electrodes by per-channel $1/f$ slope deviation ($\chi / \Delta\chi$) and slow/fast power asymmetry—identifying exploratory scalp hotspots (for example frontal slowing during `propofol_sed2` vs. occipital flattening during `propofol_tms`) and passing the #1 electrode & cortical region directly into the Step 3 cellular banner (for research exploration only, not clinical neuronavigation).
- **CellGemma-Guided Neuromodulation & Top-10 Pharmacological Hypotheses (`src/pharmacological_optimizer.py`):**
  Right below the electrode map in Step 2 (and Tab 1 in Streamlit / Colab / Tkinter `🧬 Top-10 Pharma`), NCG-Net exhaustively screens all **129 sparse receptor combinations** ($k \in \{1, 2, 3\}$ across 9 biophysical–genomic targets: `GABA_A`, `GABA_B/K`, `AMPA`, `NMDA_2A`, `NMDA_2B`, `Ca-L / rTMS`, `DA D1`, `5-HT2A`, `NE Alpha-2A / HCN`) constrained by **CellGemma E4B directional E/I signs** and scored against empirical Phase 2 neural perturbations. It compares **Best Single-Target ($k=1$)**, **Best Multi-Target Combination ($k\le 3$)**, and a **Matched Random Control ($N=250$ matching $k$ and Euclidean norm $\|u^*\|_2$)** with 24-stream Common Random Numbers (CRN) verification, 800-resample Bootstrap **95% CIs**, permutation `p_vs_random`, noise-floor synergy checks (`combo_beats_single`), **CellGemma Coherence %**, **Manual Equivalents** (discrete intensity + continuous weight), and 1-click **`.CSV` export** (Research-Only *in silico* hypotheses, without requiring manual trial-and-error sliders).
  - *Reading Top-5 Clusters:* When Top-5 candidates differ by $< 1\text{–}2\%$ with overlapping 95% CIs, treat them as an equivalent hypothesis cluster and favor combinations with higher **CellGemma Coherence %** and simpler sparsity ($k=1\text{–}2$ when `combo_beats_single` is not triggered).
- **Literature-Grounded Experimental Stimulation Reference Guide (Software / GitHub Companion Feature):**
  Step 3 translates the Counter-Modulation direction, relative `ΔI_inj` magnitude tier (`mild` / `moderate` / `marked`), and #1 candidate hotspot into **canonical peer-reviewed TMS / tDCS research paradigms** (`cTBS` / `1 Hz rTMS` / `Cathodal tDCS` for Hyper-excitable states; `iTBS` / `10 Hz rTMS` / `Anodal tDCS` for Hypo-excitable states; `Sham` / bidirectional probe for Balanced states) with verified literature DOIs (`Huang et al. 2005` `10.1016/j.neuron.2004.12.033`, `Chen et al. 1997` `10.1212/wnl.48.5.1398`, `Pascual-Leone et al. 1994` `10.1093/brain/117.4.847`, `Nitsche & Paulus 2000` `10.1111/j.1469-7793.2000.t01-1-00633.x`, `Rossi et al. 2021` `10.1016/j.clinph.2020.10.003`, `Antal et al. 2017` `10.1016/j.clinph.2017.06.001`, and `Gao et al. 2017` `10.1016/j.neuroimage.2017.06.078`). **Important validation boundary:** this companion guide generates **research-only experimental hypotheses** (not prospectively validated clinical dosing; physical delivery requires individual `RMT`/`AMT` thresholding and MRI neuronavigation).

---

## 8. Single-Cell Simulator, Empirical Audit & Report Exports

- **Single-Cell Hodgkin–Huxley + $\text{Ca}^{2+}$ Lab:** Compare `Cortical Baseline`, `Fast-Spiking Pvalb` ($1.85\times g_{\text{Kd}}, 0.25\times g_{\text{M}}$), `Adapting Sst` ($1.90\times g_{\text{M}}$), and `Human L2/3 Pyramidal` ($1.95\times g_{\text{h}}$) voltage responses to $+40\text{–}240\text{ pA}$ current steps.
- **Phase 2 Empirical Audit & Figure Viewer:** Directly inspect all empirical ablation tables (`M0`–`M4`), donor-level Wilcoxon + BH-FDR statistics, 12-perturbation benchmarks, safety filter audits, and all 7 publication figures (Main Figs. 1–5 & Extended Data Figs. 1–2).
- **One-Click Exports:** Every tool supports exporting `.DOCX` formatted reports, `.CSV` receptor tables, `.JSON` provenance summaries, and `300-DPI .PNG` diagnostic plots.
- **Automated Verification (`pytest`):** Run `pytest -v tests/test_pipeline_smoke.py` to validate biophysical equations, safety whitelist filtering, all 6 real `.edf` recordings, manual `.csv` upload + MCMC, Colab notebook cells, Streamlit `AppTest`, and local server `.DOCX` generation.
