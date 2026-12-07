/* NCG-Net v1.1.0 Guided Offline Frontend (English default, 1-click Spanish switch) */
(function () {
  "use strict";

  const params = new URLSearchParams(window.location.search);
  const state = {
    lang: params.get("lang") === "es" ? "es" : "en",
    catalog: null,
    customTargetPath: null,
    customTargetUpload: null,
    customBasePath: null,
    customBaseUpload: null,
    lastSourceMode: "bundled",
    lastAnalysis: null,
    hhSynced: false,
  };

  const I18N = {
    en: {
      page_title: "NCG-Net v1.1.0 Offline — Multiscale EEG & Biophysics Explorer",
      app_title: "NCG-Net v1.1.0 Offline",
      app_sub: "CellGemma E4B (Apache 2.0) · NeuronAI (v3.0) · Bayesian Human EEG Inversion",
      btn_manual: "📖 User Guide",
      disclaimer_text: "Quantitative biophysical hypothesis generator for computational neuroscience research and peer review (not clinical diagnostics or treatment guidance). Independent of Google DeepMind.",
      offline_badge: "100% Local Offline · Open Weights + Biophysics",
      step1_t: "1. Choose or Upload EEG",
      step1_s: "Real CC0 samples or custom file",
      step2_t: "2. Bayesian Inversion",
      step2_s: "NCG-Net vs. NeuronAI & E/I gains",
      step3_t: "3. Single-Cell HH+Ca²⁺ Lab",
      step3_s: "Intracellular trace & ipfx traits",
      step4_t: "4. Phase 2 Audit & Figures",
      step4_s: "Empirical tables & 300-DPI plates",
      step5_t: "5. Export Report",
      step5_s: "Save .DOCX, .CSV, .JSON & .PNG",
      card_bundled_h: "🧠 Quick Start: Real OpenNeuro (CC0) Recordings",
      badge_6eeg: "6 Real EEGs",
      card_bundled_p: "Test immediately with any of the 6 real human EEG recordings (.edf, 19 channels, 250 Hz) exported from empirical validation benchmarks (Propofol+TMS and rTMS 110–120% RMT).",
      lbl_sample_pick: "Select an included CC0 recording:",
      lbl_paired_base: "Compare against same-subject resting baseline",
      btn_run_bundled: "⚡ Analyze Selected Real EEG (Go to Step 2)",
      card_custom_h: "📂 Load Custom EEG File from Your Computer",
      card_custom_p: "Load your own EEG from Windows or browser. Supports European Data Format (.edf/.bdf), BrainVision (.zip/.vhdr), EEGLAB (.set), and numeric tables (.csv/.tsv/.npz).",
      btn_browse_pc: "📂 Browse EEG from PC",
      btn_upload_browser: "⬆️ Upload via browser",
      no_target_yet: "No custom target EEG file selected yet.",
      btn_browse_base: "📂 Optional Baseline (PC)",
      btn_upload_base: "⬆️ Baseline",
      btn_clear: "Clear",
      btn_clear_base: "Clear Baseline",
      no_base_yet: "Optional: no paired baseline (automatic 1/f level alignment).",
      lbl_notch: "Mains Line Notch Filter:",
      lbl_fs_fb: "Fallback Fs (Hz, headerless CSV/NPY only):",
      btn_run_custom: "⚡ Analyze My Custom EEG (Go to Step 2)",
      card_proto_h: "🧬 Molecular / rTMS Prior (CellGemma E4B) & Bayesian Inversion",
      btn_send_step3: "🔬 Send EEG Profile → Step 3",
      btn_go_step5: "📄 Go to Step 5: Export Report",
      lbl_proto: "Transcriptomic / rTMS Prior:",
      lbl_rmt: "Stimulation Intensity (% RMT):",
      lbl_mcmc: "Run Bayesian MCMC (95% Credible Intervals)",
      btn_rerun_proto: "🔄 Recompute Model",
      kpi_ncg: "NCG-Net Spectral RMSE",
      kpi_nai: "NeuronAI Only RMSE",
      kpi_valid: "Biophysical Bounds",
      kpi_exp: "1/f Aperiodic Exponent χ",
      kpi_ei: "Inferred E/I & Spectral Profile",
      card_fig_h: "📊 Spectral Fit, Welch PSD & Inferred Synaptic Gains",
      card_tbl_h: "🧪 Post-Modulation Synaptic Gains by Receptor Family",
      card_elec_h: "🎯 Exploratory Candidate Target Electrodes (Scalp Hotspot Map)",
      card_pharma_h: "🧬 CellGemma-Guided Neuromodulation & Top-10 Pharmacological Hypotheses (Research Only)",
      btn_export_top10: "⬇️ Export Top 10 (.CSV)",
      pharma_kpi_single: "Best Single-Target (k=1)",
      pharma_kpi_combo: "Best Multi-Target Combination (k≤3)",
      pharma_kpi_rand: "Matched Random Control",
      pharma_tbl_h: "📋 Top 10 Combinations, Manual Equivalents & Pharmacological Hypotheses",
      hh_link_h: "🔗 Step 2 → Step 3 Mechanistic Link (EEG Gains → Single-Cell Excitability)",
      btn_hh_from_step2: "⬇️ Load Active EEG Profile",
      btn_hh_counter: "⚡ Test Counter-Modulation",
      btn_hh_reset: "↺ Reset Basal (1.00×)",
      hh_kpi_align_t: "Homeostatic Alignment (vs. Basal)",
      hh_kpi_ben_t: "Net Modulation Benefit (vs. EEG)",
      hh_kpi_sp_t: "Spike Restoration (APs)",
      card_hh_ctrl: "🔬 Biophysical Hodgkin–Huxley + Ca²⁺ / AHP Parameters",
      lbl_arch: "Cortical Neuronal Subclass:",
      btn_sim_hh: "🔬 Simulate Membrane Potential",
      card_hh_plot: "⚡ Simulated Intracellular Trace & ipfx Electrophysiological Traits",
      card_stim_h: "🧭 Literature-Grounded Experimental Stimulation Reference (Research Only)",
      hh_glossary_h: "📖 Glossary: HH+Ca²⁺ Parameters, ipfx Traits & Counter-Modulation (Click to Expand)",
      card_audit_tbl: "📋 Empirical Phase 2 Audit & CellGemma Neural Safety Filter",
      lbl_audit_pick: "Select empirical benchmark table:",
      card_audit_fig: "🖼️ Publication Figures Viewer (300 DPI)",
      lbl_fig_pick: "Select manuscript figure:",
      card_export_h: "📄 Export Full Scientific Report (NeuronAI Style)",
      card_export_p: "One-click export saving a formatted Word (.DOCX) report with tables and embedded 300-DPI figure alongside .CSV, .JSON, and .PNG files directly into your local NCG_Net_Reports folder.",
      btn_export_now: "📄 Generate & Save Full Report (.DOCX + .CSV + .JSON + .PNG)",
      btn_open_folder: "📁 Open Saved Reports Folder",
    },
    es: {
      page_title: "NCG-Net v1.1.0 Offline — Explorador Multiescala EEG & Biofísica",
      app_title: "NCG-Net v1.1.0 Offline",
      app_sub: "Acoplamiento CellGemma E4B (Apache 2.0) · NeuronAI (v3.0) · Inversión Bayesiana EEG",
      btn_manual: "📖 Manual",
      disclaimer_text: "Generador cuantitativo de hipótesis biofísicas para investigación y revisión por pares (no constituye diagnóstico ni guía clínica). Independiente de Google DeepMind.",
      offline_badge: "100% Local Offline · Pesos Abiertos + Biofísica",
      step1_t: "1. Elegir o Cargar EEG",
      step1_s: "Muestras CC0 reales o archivo propio",
      step2_t: "2. Inversión Bayesiana",
      step2_s: "NCG-Net vs. NeuronAI y ganancias E/I",
      step3_t: "3. Simulador Celular HH+Ca²⁺",
      step3_s: "Trazo intracelular y rasgos ipfx",
      step4_t: "4. Auditoría Fase 2 y Figuras",
      step4_s: "Tablas empíricas y láminas 300 DPI",
      step5_t: "5. Exportar Informe",
      step5_s: "Guardar .DOCX, .CSV, .JSON y .PNG",
      card_bundled_h: "🧠 Opción Rápida: Grabaciones Reales OpenNeuro (CC0)",
      badge_6eeg: "6 EEG reales",
      card_bundled_p: "Prueba al instante con cualquiera de las 6 grabaciones humanas reales (.edf, 19 canales, 250 Hz) de validación empírica (Propofol+TMS y rTMS 110–120% RMT).",
      lbl_sample_pick: "Selecciona una grabación CC0 incluida:",
      lbl_paired_base: "Comparar contra la línea base en reposo del mismo sujeto",
      btn_run_bundled: "⚡ Analizar Esta Grabación Real (Ir al Paso 2)",
      card_custom_h: "📂 Subir Archivo EEG Propio desde tu Computadora",
      card_custom_p: "Carga tu propio EEG desde Windows o desde el navegador. Soporta formato europeo (.edf/.bdf), BrainVision (.zip/.vhdr), EEGLAB (.set) y matrices (.csv/.tsv/.npz).",
      btn_browse_pc: "📂 Seleccionar EEG desde mi PC",
      btn_upload_browser: "⬆️ Subir desde navegador",
      no_target_yet: "Ningún archivo propio seleccionado todavía.",
      btn_browse_base: "📂 Línea Base Opcional (PC)",
      btn_upload_base: "⬆️ Baseline",
      btn_clear: "Limpiar",
      btn_clear_base: "Limpiar Baseline",
      no_base_yet: "Opcional: sin línea base pareada (alineación aperiódica automática).",
      lbl_notch: "Filtro de red eléctrica (Notch):",
      lbl_fs_fb: "Fs de respaldo (Hz, solo CSV/NPY sin cabecera):",
      btn_run_custom: "⚡ Analizar Mi Archivo EEG (Ir al Paso 2)",
      card_proto_h: "🧬 Protocolo Molecular / rTMS (CellGemma E4B) e Inversión Bayesiana",
      btn_send_step3: "🔬 Enviar Perfil EEG → Paso 3",
      btn_go_step5: "📄 Ir al Paso 5: Exportar Informe",
      lbl_proto: "Prior Transcriptómico / Protocolo:",
      lbl_rmt: "Intensidad (% RMT):",
      lbl_mcmc: "Ejecutar MCMC Bayesiano (Intervalo de Credibilidad 95%)",
      btn_rerun_proto: "🔄 Recalcular Modelo",
      kpi_ncg: "RMSE Espectral NCG-Net",
      kpi_nai: "RMSE NeuronAI Solo",
      kpi_valid: "Validez Biofísica",
      kpi_exp: "Exponente Aperiódico 1/f χ",
      kpi_ei: "Razón E/I y Perfil Espectral",
      card_fig_h: "📊 Diagnóstico Espectral, Ajuste Welch PSD y Ganancias Sinápticas",
      card_tbl_h: "🧪 Ganancias Sinápticas Inferidas por Familia de Receptor",
      card_elec_h: "🎯 Electrodos Candidatos para Modulación (Mapa Topográfico Exploratorio)",
      card_pharma_h: "🧬 Perfil de Neuromodulación Farmacológica CellGemma y Top 10 Combinaciones (Solo Investigación)",
      btn_export_top10: "⬇️ Exportar Top 10 (.CSV)",
      pharma_kpi_single: "Mejor Diana Individual (k=1)",
      pharma_kpi_combo: "Mejor Combinación Multi-Diana (k≤3)",
      pharma_kpi_rand: "Control Aleatorio Emparejado",
      pharma_tbl_h: "📋 Tabla Top 10 Combinaciones, Equivalentes Manuales e Hipótesis Farmacológicas",
      hh_link_h: "🔗 Puente Mecanístico Paso 2 → Paso 3 (Ganancias EEG → Excitabilidad Celular)",
      btn_hh_from_step2: "⬇️ Cargar Perfil EEG Activo",
      btn_hh_counter: "⚡ Probar Contra-Modulación",
      btn_hh_reset: "↺ Basal (1.00×)",
      hh_kpi_align_t: "Alineación Homeostática (vs. Basal)",
      hh_kpi_ben_t: "Beneficio Neto de Modulación (vs. EEG)",
      hh_kpi_sp_t: "Restauración de Espigas (PA)",
      card_hh_ctrl: "🔬 Parámetros Biofísicos Hodgkin–Huxley + Ca²⁺ / AHP",
      lbl_arch: "Subtipo Neuronal Cortical:",
      btn_sim_hh: "🔬 Simular Potencial de Membrana",
      card_hh_plot: "⚡ Trazo Intracelular Simulado y Fenotipo ipfx",
      card_stim_h: "🧭 Guía de Referencia Experimental en Estimulación Transcraneal (Solo Investigación)",
      hh_glossary_h: "📖 Glosario: Parámetros HH+Ca²⁺, Rasgos ipfx y Contra-Modulación (Clic para abrir)",
      card_audit_tbl: "📋 Auditoría Empírica Fase 2 y Filtro de Seguridad CellGemma",
      lbl_audit_pick: "Seleccionar tabla empírica del estudio:",
      card_audit_fig: "🖼️ Visor de Figuras Oficiales de Publicación (300 DPI)",
      lbl_fig_pick: "Seleccionar figura del manuscrito:",
      card_export_h: "📄 Exportar Informe Completo (Estilo NeuronAI)",
      card_export_p: "Guarda con 1 solo clic el documento Word (.DOCX) formateado con tablas y gráfica incrustada a 300 DPI, junto con los archivos .CSV, .JSON y .PNG directamente en tu carpeta local NCG_Net_Reports.",
      btn_export_now: "📄 Generar y Guardar Informe Completo (.DOCX + .CSV + .JSON + .PNG)",
      btn_open_folder: "📁 Abrir Carpeta de Informes Guardados",
    },
  };

  const AUDIT_OPT_LABELS = {
    en: {
      audit_phase1_vs_phase2: "Phase 1 vs. Phase 2 Audit (audit_phase1_vs_phase2.csv)",
      ablation_summary: "Patch-seq M0–M4 Ablation Summary (ablation_summary.csv)",
      ablation_wilcoxon_fdr: "Paired Wilcoxon + BH-FDR Statistics (ablation_wilcoxon_fdr.csv)",
      eeg_head_to_head_neuronai_vs_ncgnet: "OpenNeuro EEG Head-to-Head vs. NeuronAI (eeg_head_to_head_neuronai_vs_ncgnet.csv)",
      proxy_safety_filter_audit: "CellGemma Neural Safety Whitelist Audit (proxy_safety_filter_audit.csv)",
      perturbation_benchmark: "12-Perturbation Benchmark (perturbation_benchmark.csv)",
      neuronai_circuit_perturbations: "NeuronAI 17-Column Circuit Readouts (neuronai_circuit_perturbations.csv)",
    },
    es: {
      audit_phase1_vs_phase2: "Auditoría Fase 1 vs. Fase 2 (audit_phase1_vs_phase2.csv)",
      ablation_summary: "Ablación Multiescala M0–M4 Patch-seq (ablation_summary.csv)",
      ablation_wilcoxon_fdr: "Estadística Wilcoxon + BH-FDR (ablation_wilcoxon_fdr.csv)",
      eeg_head_to_head_neuronai_vs_ncgnet: "Comparación EEG NeuronAI vs. NCG-Net (eeg_head_to_head_neuronai_vs_ncgnet.csv)",
      proxy_safety_filter_audit: "Filtro de Seguridad Neuronal CellGemma (proxy_safety_filter_audit.csv)",
      perturbation_benchmark: "Benchmark de 12 Perturbaciones (perturbation_benchmark.csv)",
      neuronai_circuit_perturbations: "Circuito NeuronAI 17 Columnas (neuronai_circuit_perturbations.csv)",
    },
  };

  function $(id) { return document.getElementById(id); }

  function showProgress(msg) {
    $("progress-msg").textContent = msg;
    $("progress-box").classList.add("show");
  }

  function hideProgress() {
    $("progress-box").classList.remove("show");
  }

  function showError(msg) {
    const eb = $("error-box");
    if (!msg) { eb.style.display = "none"; eb.textContent = ""; return; }
    eb.style.display = "block";
    eb.textContent = msg;
  }

  function goStep(stepNum) {
    document.querySelectorAll(".step-btn").forEach((b) => {
      b.classList.toggle("active", b.dataset.step === String(stepNum));
    });
    document.querySelectorAll(".step-panel").forEach((p) => {
      p.classList.toggle("active", p.id === `step-${stepNum}`);
    });
    if (String(stepNum) === "3" && state.lastAnalysis && !state.hhSynced) {
      applyHhFromStep2("eeg");
    }
  }

  function applyLanguage() {
    const isEs = state.lang === "es";
    const dict = I18N[state.lang] || I18N.en;
    document.documentElement.lang = state.lang;
    document.title = dict.page_title;

    document.querySelectorAll("[data-i18n]").forEach((el) => {
      const k = el.getAttribute("data-i18n");
      if (dict[k]) el.textContent = dict[k];
    });
    if ($("badge-6eeg")) $("badge-6eeg").textContent = dict.badge_6eeg;
    $("btn-lang").textContent = isEs ? "🌐 English" : "🌐 Español";

    // Localize Notch & Audit table select labels cleanly
    const nSel = $("sel-notch");
    if (nSel && nSel.options.length >= 2) {
      nSel.options[0].textContent = isEs ? "50 Hz (Europa / Asia)" : "50 Hz (Europe / Asia)";
      nSel.options[1].textContent = isEs ? "60 Hz (América)" : "60 Hz (Americas)";
    }
    const aSel = $("sel-audit-table");
    const aLabels = AUDIT_OPT_LABELS[state.lang] || AUDIT_OPT_LABELS.en;
    if (aSel) {
      Array.from(aSel.options).forEach((opt) => {
        if (aLabels[opt.value]) opt.textContent = aLabels[opt.value];
      });
    }

    if (state.catalog) {
      renderProtocolSelect();
      renderArchetypeSelect();
      updateSampleMeta();
      if (state.lastAnalysis) {
        renderElectrodesTable(state.lastAnalysis.candidate_electrodes);
        renderPharmacologicalPanel(state.lastAnalysis.pharmacological_profile, state.lastAnalysis.pharma_figure_png_b64);
        renderStimGuide(state.lastAnalysis.experimental_stimulation_guide);
      }
      updateHhLinkBanner();
    }
    renderHhGlossary();
  }

  async function apiGet(url) {
    const r = await fetch(url);
    const data = await r.json();
    if (!r.ok) throw new Error(data.error || r.statusText);
    return data;
  }

  async function apiPost(url, payload) {
    const r = await fetch(url, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload || {}),
    });
    const data = await r.json();
    if (!r.ok) throw new Error(data.error || r.statusText);
    return data;
  }

  function renderProtocolSelect() {
    const sel = $("sel-protocol");
    const prev = sel.value;
    sel.innerHTML = "";
    state.catalog.protocols.forEach((p) => {
      const opt = document.createElement("option");
      opt.value = p.key;
      opt.textContent = state.lang === "es" ? p.label_es : p.label_en;
      sel.appendChild(opt);
    });
    if (prev && state.catalog.protocols.some((p) => p.key === prev)) {
      sel.value = prev;
    } else {
      sel.value = "Propofol_5uM_plus_TMS_100RMT";
    }
    syncRmtSliderState();
  }

  function syncRmtSliderState() {
    const pKey = $("sel-protocol").value;
    const info = state.catalog.protocols.find((p) => p.key === pKey);
    const rng = $("rng-rmt");
    if (info && !info.adjustable_rmt) {
      rng.disabled = true;
      $("lbl-rmt-val").textContent = info.default_rmt ? `${info.default_rmt}%` : "N/A";
    } else {
      rng.disabled = false;
      $("lbl-rmt-val").textContent = `${rng.value}%`;
    }
  }

  function renderArchetypeSelect() {
    const sel = $("sel-archetype");
    const prev = sel.value;
    sel.innerHTML = "";
    state.catalog.archetypes.forEach((a) => {
      const opt = document.createElement("option");
      opt.value = a.key;
      opt.textContent = state.lang === "es" ? a.label_es : a.label_en;
      sel.appendChild(opt);
    });
    sel.value = prev || "pvalb";
  }

  function updateSampleMeta() {
    const fn = $("bundled-select").value;
    const smp = state.catalog.samples;
    const cols = smp.columns;
    const row = smp.rows.find((r) => r[0] === fn);
    if (!row) return;
    const obj = {};
    cols.forEach((c, idx) => { obj[c] = row[idx]; });
    $("bundled-meta").textContent = state.lang === "es"
      ? `Dataset ${obj.dataset} (${obj.license}) · Sujeto ${obj.subject} · Condición: ${obj.condition} · ${obj.n_channels} ch @ ${obj.fs_hz} Hz · Notch ${obj.line_freq_hz} Hz · DOI: ${obj.doi}`
      : `Dataset ${obj.dataset} (${obj.license}) · Subject ${obj.subject} · Condition: ${obj.condition} · ${obj.n_channels} ch @ ${obj.fs_hz} Hz · Mains ${obj.line_freq_hz} Hz · DOI: ${obj.doi}`;
  }

  function autoConfigureSampleDefaults(fn) {
    const is5779 = fn.includes("ds005779");
    $("sel-notch").value = is5779 ? "60" : "50";
    if (is5779) {
      $("sel-protocol").value = "iTBS_BayK8644";
      $("rng-rmt").value = fn.includes("120RMT") ? "120" : (fn.includes("110RMT") ? "110" : "100");
      $("chk-paired-base").checked = !fn.includes("resting");
    } else {
      $("sel-protocol").value = fn.includes("tms") ? "Propofol_5uM_plus_TMS_100RMT" : "Propofol_5uM";
      $("chk-paired-base").checked = !fn.includes("awake_rest");
    }
    syncRmtSliderState();
    updateSampleMeta();
  }

  function renderReceptorTable(rows) {
    const tbl = $("tbl-receptors");
    const isEs = state.lang === "es";
    const hdr = `<thead><tr>
      <th>${isEs ? "Familia Receptor" : "Receptor Family"}</th>
      <th>CellGemma Δθ</th>
      <th>NCG-Net α_MAP</th>
      <th>NCG-Net g_post</th>
      <th>NeuronAI g_free</th>
      <th>MCMC 95% CrI</th>
    </tr></thead>`;
    const body = rows.map((r) => {
      const cri = (r.mcmc_cri95_lo !== null) ? `[${r.mcmc_cri95_lo.toFixed(3)}, ${r.mcmc_cri95_hi.toFixed(3)}]` : "--";
      return `<tr>
        <td><b>${r.family}</b></td>
        <td>${r.delta_theta >= 0 ? "+" : ""}${r.delta_theta.toFixed(4)}</td>
        <td>${r.alpha_map.toFixed(4)}</td>
        <td><b>${r.g_ncgnet.toFixed(4)}</b></td>
        <td>${r.g_neuronai.toFixed(4)}</td>
        <td>${cri}</td>
      </tr>`;
    }).join("");
    tbl.innerHTML = hdr + `<tbody>${body}</tbody>`;
  }

  function updateAnalysisView(res) {
    state.lastAnalysis = res;
    state.hhSynced = false;
    const isEs = state.lang === "es";
    $("pill-case").textContent = (isEs ? "Caso activo: " : "Active case: ") + res.target_file;
    $("pill-case").classList.add("ok");

    $("kpi-rmse-ncg").textContent = res.rmse_ncgnet.toFixed(3);
    const diff = res.rmse_ncgnet - res.rmse_neuronai;
    $("kpi-rmse-ncg-sub").textContent = `${diff >= 0 ? "+" : ""}${diff.toFixed(3)} vs NeuronAI`;
    $("kpi-rmse-nai").textContent = res.rmse_neuronai.toFixed(3);
    $("kpi-rmse-nai-sub").textContent = isEs ? "Ganancias libres sin prior" : "Unconstrained gains";
    $("kpi-valid").textContent = res.valid_ncgnet ? (isEs ? "100% Válido" : "100% Valid") : "Clipped";
    $("kpi-valid-sub").textContent = `${res.source_format} (${res.n_channels} ch, ${res.duration_sec}s)`;
    $("kpi-exp").textContent = res.aperiodic_1f_exp.toFixed(2);
    $("kpi-exp-sub").textContent = `${res.fs_out.toFixed(0)} Hz · Notch ${res.line_freq_hz} Hz`;

    const prof = res.spectral_profile || {};
    const profKey = prof.profile_key || "balanced";
    const profLbl = isEs ? (prof.label_es || "--") : (prof.label_en || "--");
    const profHint = isEs ? (prof.hint_es || "--") : (prof.hint_en || "--");
    if ($("kpi-card-ei")) $("kpi-card-ei").style.borderTopColor = prof.color || "#1baf7a";
    if ($("kpi-ei-val")) $("kpi-ei-val").innerHTML = `${Number(res.ei_ratio_ncgnet || 1.0).toFixed(2)} <span class="profile-badge ${profKey}">${profLbl}</span>`;
    if ($("kpi-ei-sub")) $("kpi-ei-sub").textContent = profHint;

    $("img-eeg-fig").src = "data:image/png;base64," + res.figure_png_b64;
    renderReceptorTable(res.receptor_rows);
    renderElectrodesTable(res.candidate_electrodes);
    renderPharmacologicalPanel(res.pharmacological_profile, res.pharma_figure_png_b64);
    renderStimGuide(res.experimental_stimulation_guide);
    updateHhLinkBanner();

    $("export-case-summary").textContent = isEs
      ? `Listo para exportar análisis de: ${res.target_file} | Protocolo: ${res.protocol_key} | RMSE NCG-Net = ${res.rmse_ncgnet.toFixed(4)} | E/I = ${Number(res.ei_ratio_ncgnet || 1.0).toFixed(2)} (${profLbl}) | Carpeta destino: ${state.catalog.exports_dir}`
      : `Ready to export report for: ${res.target_file} | Protocol: ${res.protocol_key} | NCG-Net RMSE = ${res.rmse_ncgnet.toFixed(4)} | E/I = ${Number(res.ei_ratio_ncgnet || 1.0).toFixed(2)} (${profLbl}) | Target folder: ${state.catalog.exports_dir}`;
  }

  async function executeEegAnalysis(mode, switchStep2) {
    showError("");
    const isEs = state.lang === "es";
    const pKey = $("sel-protocol").value;
    const pInfo = state.catalog.protocols.find((p) => p.key === pKey);
    const rmt = pInfo && !pInfo.adjustable_rmt ? pInfo.default_rmt : Number($("rng-rmt").value);

    const payload = {
      mode,
      line_freq_hz: Number($("sel-notch").value),
      fs_fallback_hz: Number($("inp-fs-fb").value || 250),
      protocol_key: pKey,
      rmt_pct: rmt,
      run_mcmc: $("chk-mcmc").checked,
      lang: state.lang,
    };

    if (mode === "bundled") {
      payload.sample_filename = $("bundled-select").value;
      payload.use_paired_base = $("chk-paired-base").checked;
    } else if (mode === "upload") {
      if (!state.customTargetUpload) throw new Error(isEs ? "Selecciona primero un archivo EEG." : "Select an EEG file first.");
      payload.filename = state.customTargetUpload.filename;
      payload.file_b64 = state.customTargetUpload.b64;
      if (state.customBaseUpload) {
        payload.base_name = state.customBaseUpload.filename;
        payload.base_b64 = state.customBaseUpload.b64;
      }
    } else if (mode === "path") {
      if (!state.customTargetPath) throw new Error(isEs ? "Selecciona primero un archivo EEG desde tu PC." : "Browse an EEG file from PC first.");
      payload.file_path = state.customTargetPath;
      if (state.customBasePath) payload.base_path = state.customBasePath;
    }

    state.lastSourceMode = mode;
    showProgress(isEs ? "Extrayendo espectros EEG y ejecutando inversión Bayesiana NCG-Net..." : "Extracting EEG spectra and running NCG-Net Bayesian inversion...");
    try {
      const res = await apiPost("/api/analyze_eeg", payload);
      updateAnalysisView(res);
      if (switchStep2) goStep(2);
    } catch (err) {
      showError(err.message);
    } finally {
      hideProgress();
    }
  }

  async function runCustomSelectedAnalysis() {
    if (state.customTargetUpload) return executeEegAnalysis("upload", true);
    if (state.customTargetPath) return executeEegAnalysis("path", true);
    showError(state.lang === "es"
      ? "Primero haz clic en 'Seleccionar EEG desde mi PC' o 'Subir desde navegador'."
      : "First click 'Browse EEG from PC' or 'Upload via browser'.");
  }

  function renderElectrodesTable(ce) {
    const tbl = $("tbl-electrodes");
    const noteEl = $("elec-note");
    if (!tbl || !ce || !Array.isArray(ce.top_candidates)) return;
    const isEs = state.lang === "es";
    if (noteEl) noteEl.textContent = isEs ? ce.note_es : ce.note_en;
    const hdr = `<thead><tr>
      <th>#</th>
      <th>${isEs ? "Electrodo" : "Electrode"}</th>
      <th>${isEs ? "Región Cortical" : "Cortical Region"}</th>
      <th>1/f χ</th>
      <th>Δχ</th>
      <th>${isEs ? "Lentas % (δ+θ)" : "Slow % (δ+θ)"}</th>
      <th>${isEs ? "Rápidas % (β+γ)" : "Fast % (β+γ)"}</th>
      <th>${isEs ? "Dirección Exploratoria" : "Exploratory Direction"}</th>
    </tr></thead>`;
    const body = ce.top_candidates.map((r) => `<tr>
      <td><b>#${r.rank}</b></td>
      <td><b>${r.electrode}</b></td>
      <td>${isEs ? r.region_es : r.region_en}</td>
      <td>${r.chi.toFixed(2)}</td>
      <td>${r.delta_chi >= 0 ? "+" : ""}${r.delta_chi.toFixed(2)}</td>
      <td>${r.slow_pct.toFixed(1)}%</td>
      <td>${r.fast_pct.toFixed(1)}%</td>
      <td>${isEs ? r.direction_es : r.direction_en}</td>
    </tr>`).join("");
    tbl.innerHTML = hdr + `<tbody>${body}</tbody>`;
  }

  function renderStimGuide(sg) {
    const tbl = $("tbl-stim-guide");
    const scopeEl = $("stim-guide-scope");
    const metaEl = $("stim-guide-meta");
    const loopEl = $("stim-guide-loop");
    if (!tbl || !sg || !Array.isArray(sg.protocols)) return;
    const isEs = state.lang === "es";
    if (scopeEl) scopeEl.textContent = isEs ? sg.validation_scope_es : sg.validation_scope_en;
    if (metaEl) {
      const hsReg = isEs ? sg.hotspot_region_es : sg.hotspot_region_en;
      const dirTxt = isEs ? sg.direction_es : sg.direction_en;
      const sevTxt = isEs ? sg.severity_es : sg.severity_en;
      metaEl.textContent = `${dirTxt} · ${sevTxt} · ${isEs ? "Foco #1" : "Hotspot #1"}: ${sg.hotspot_electrode} (${hsReg})`;
    }
    if (loopEl) loopEl.textContent = isEs ? sg.closed_loop_tip_es : sg.closed_loop_tip_en;
    const hdr = `<thead><tr>
      <th>${isEs ? "Modalidad" : "Modality"}</th>
      <th>${isEs ? "Parámetros Canónicos de Literatura" : "Canonical Literature Parameters"}</th>
      <th>${isEs ? "Analogía Biofísica (Paso 3)" : "Step 3 Biophysical Analogy"}</th>
      <th>${isEs ? "Referencia Validada (DOI)" : "Peer-Reviewed Reference (DOI)"}</th>
    </tr></thead>`;
    const body = sg.protocols.map((p) => `<tr>
      <td><b>${isEs ? p.modality_es : p.modality_en}</b></td>
      <td>${isEs ? p.params_es : p.params_en}</td>
      <td>${isEs ? p.analogy_es : p.analogy_en}</td>
      <td style="font-size:0.78rem;">${p.reference}</td>
    </tr>`).join("");
    tbl.innerHTML = hdr + `<tbody>${body}</tbody>`;
  }

  function renderPharmacologicalPanel(ph, figB64) {
    if (!ph || !Array.isArray(ph.top10)) return;
    const isEs = state.lang === "es";

    if ($("pharma-disclaimer")) {
      $("pharma-disclaimer").textContent = isEs ? ph.disclaimer_es : ph.disclaimer_en;
    }

    const balEl = $("pharma-balanced-alert");
    if (balEl) {
      if (ph.is_already_balanced) {
        balEl.style.display = "block";
        balEl.textContent = isEs
          ? "ℹ️ Perfil Balanceado detectado: el balance E/I basal ya se encuentra próximo al equilibrio normativo; los porcentajes reflejan sensibilidad biofísica exploratoria (no déficit corrector obligatorio)."
          : "ℹ️ Balanced profile detected: baseline cortical E/I is already near normative equilibrium; percentages reflect exploratory biophysical sensitivity rather than an obligatory corrective deficit.";
      } else {
        balEl.style.display = "none";
      }
    }

    const bs = ph.best_single || {};
    const bc = ph.best_combo || {};
    const rc = ph.random_control || {};

    const mkStab = (item) => {
      const k = item.stability_key || "uncertain";
      const lbl = isEs ? (item.stability_es || "--") : (item.stability_en || "--");
      return `<span class="stab-badge ${k}">${lbl}</span>`;
    };

    if ($("pharma-single-name")) {
      $("pharma-single-name").textContent = bs.combination || "--";
      $("pharma-single-val").innerHTML = `${Number(bs.improvement_verified || 0).toFixed(1)}% ${mkStab(bs)}`;
      $("pharma-single-sub").textContent = isEs
        ? `IC 95%: [${Number(bs.ci_lo || 0).toFixed(1)}, ${Number(bs.ci_hi || 0).toFixed(1)}]% · ${Number(bs.pct_streams_improved || 0).toFixed(0)}% >0 · CellGemma ${Number(bs.cellgemma_coherence_pct || 0).toFixed(0)}% · ${bs.manual_equivalent_es || ""}`
        : `95% CI: [${Number(bs.ci_lo || 0).toFixed(1)}, ${Number(bs.ci_hi || 0).toFixed(1)}]% · ${Number(bs.pct_streams_improved || 0).toFixed(0)}% >0 · CellGemma ${Number(bs.cellgemma_coherence_pct || 0).toFixed(0)}% · ${bs.manual_equivalent_en || ""}`;
    }

    if ($("pharma-combo-name")) {
      $("pharma-combo-name").textContent = bc.combination || "--";
      $("pharma-combo-val").innerHTML = `${Number(bc.improvement_verified || 0).toFixed(1)}% ${mkStab(bc)}`;
      $("pharma-combo-sub").textContent = isEs
        ? `IC 95%: [${Number(bc.ci_lo || 0).toFixed(1)}, ${Number(bc.ci_hi || 0).toFixed(1)}]% · ${Number(bc.pct_streams_improved || 0).toFixed(0)}% >0 · CellGemma ${Number(bc.cellgemma_coherence_pct || 0).toFixed(0)}% · ${bc.manual_equivalent_es || ""}`
        : `95% CI: [${Number(bc.ci_lo || 0).toFixed(1)}, ${Number(bc.ci_hi || 0).toFixed(1)}]% · ${Number(bc.pct_streams_improved || 0).toFixed(0)}% >0 · CellGemma ${Number(bc.cellgemma_coherence_pct || 0).toFixed(0)}% · ${bc.manual_equivalent_en || ""}`;
    }

    if ($("pharma-rand-name")) {
      $("pharma-rand-name").textContent = isEs ? (rc.name_es || "--") : (rc.name_en || "--");
      $("pharma-rand-val").textContent = `${Number(rc.improvement_verified || 0).toFixed(1)}%`;
      const pStr = Number(ph.p_vs_random || 1) <= 0.004 ? "< 0.004" : `= ${Number(ph.p_vs_random).toFixed(3)}`;
      $("pharma-rand-sub").textContent = isEs
        ? `IC 95%: [${Number(rc.ci_lo || 0).toFixed(1)}, ${Number(rc.ci_hi || 0).toFixed(1)}]% · ${Number(rc.pct_streams_improved || 0).toFixed(0)}% >0 · p ${pStr} vs. Mejor Combo (${Number(ph.gain_vs_random_pct || 0) >= 0 ? "+" : ""}${Number(ph.gain_vs_random_pct || 0).toFixed(1)}%)`
        : `95% CI: [${Number(rc.ci_lo || 0).toFixed(1)}, ${Number(rc.ci_hi || 0).toFixed(1)}]% · ${Number(rc.pct_streams_improved || 0).toFixed(0)}% >0 · p ${pStr} vs. Best Combo (${Number(ph.gain_vs_random_pct || 0) >= 0 ? "+" : ""}${Number(ph.gain_vs_random_pct || 0).toFixed(1)}%)`;
    }

    const al = $("pharma-combo-alert");
    if (al) {
      if (ph.combo_beats_single) {
        al.className = "alert ok";
        al.textContent = isEs
          ? `✅ Sinergia Multi-Diana Confirmada (entre ${ph.n_combinations_evaluated} combinaciones): ${bc.combination} supera a la Mejor Diana Individual (${bs.combination}) por ${(Number(bc.improvement_verified) - Number(bs.improvement_verified)).toFixed(1)}% (> suelo de ruido ±${Number(ph.noise_floor_pct || 0).toFixed(1)}%), con coherencia CellGemma E4B = ${bc.cellgemma_coherence_pct}% (${bc.closest_cellgemma_signature}).`
          : `✅ Verified Multi-Target Synergy (across ${ph.n_combinations_evaluated} evaluated supports): ${bc.combination} outperforms Best Single-Target (${bs.combination}) by ${(Number(bc.improvement_verified) - Number(bs.improvement_verified)).toFixed(1)}% (above ±${Number(ph.noise_floor_pct || 0).toFixed(1)}% noise floor), with ${bc.cellgemma_coherence_pct}% CellGemma E4B coherence (${bc.closest_cellgemma_signature}).`;
      } else {
        al.className = "alert info";
        al.textContent = isEs
          ? `ℹ️ Diana Individual Comparable (control anti-sobreajuste): la Mejor Combinación (${bc.combination}) no supera de forma robusta por encima del suelo de ruido (±${Number(ph.noise_floor_pct || 0).toFixed(1)}%) a la diana individual ${bs.combination}. Prioriza soluciones simples (k=1–2).`
          : `ℹ️ Single-Target Comparable (overfitting guard): Best Combo (${bc.combination}) does not robustly exceed Single-Target (${bs.combination}) beyond the ±${Number(ph.noise_floor_pct || 0).toFixed(1)}% noise floor; parsimonious k=1–2 hypotheses remain competitive.`;
      }
    }

    if (figB64 && $("img-pharma-fig")) {
      $("img-pharma-fig").src = "data:image/png;base64," + figB64;
    }

    const tbl = $("tbl-pharma-top10");
    if (tbl) {
      const hdr = `<thead><tr>
        <th>#</th>
        <th>${isEs ? "Combinación" : "Combination"}</th>
        <th>${isEs ? "Modelo %" : "Model %"}</th>
        <th>${isEs ? "Verificada CRN %" : "Verified CRN %"}</th>
        <th>${isEs ? "IC 95% (Bootstrap)" : "95% CI (Bootstrap)"}</th>
        <th>${isEs ? "Coherencia CellGemma" : "CellGemma Coherence"}</th>
        <th>${isEs ? "Firma Empírica Cercana" : "Closest CellGemma Signature"}</th>
        <th>${isEs ? "Estabilidad" : "Stability"}</th>
        <th>${isEs ? "Equivalente Manual" : "Manual Equivalent"}</th>
        <th>${isEs ? "Hipótesis Farmacológica (Solo Inv.)" : "Pharmacological Hypothesis (Research Only)"}</th>
      </tr></thead>`;
      const body = ph.top10.map((r) => `<tr>
        <td><b>#${r.rank}</b></td>
        <td><b>${r.combination}</b><br><span class="muted" style="font-size:0.73rem;">${r.target_genes}</span></td>
        <td>${Number(r.improvement_model).toFixed(1)}%</td>
        <td><b>${Number(r.improvement_verified).toFixed(1)}%</b></td>
        <td>[${Number(r.ci_lo).toFixed(1)}, ${Number(r.ci_hi).toFixed(1)}]%<br><span class="muted" style="font-size:0.73rem;">${Number(r.pct_streams_improved).toFixed(0)}% >0</span></td>
        <td><b>${Number(r.cellgemma_coherence_pct).toFixed(1)}%</b></td>
        <td class="wrap-cell">${r.closest_cellgemma_signature}</td>
        <td>${mkStab(r)}</td>
        <td class="wrap-cell">${isEs ? r.manual_equivalent_es : r.manual_equivalent_en}</td>
        <td class="wrap-cell"><b>${isEs ? r.hypothesis_es : r.hypothesis_en}</b><br><span class="muted" style="font-size:0.74rem;">${isEs ? r.interpretation_es : r.interpretation_en}</span></td>
      </tr>`).join("");
      tbl.innerHTML = hdr + `<tbody>${body}</tbody>`;
    }

    if ($("pharma-cluster-note")) {
      $("pharma-cluster-note").textContent = isEs
        ? "Nota operativa (protocolo NeuronAI + CellGemma): cuando varias candidatas del Top-5 difieren en menos de 1–2% y sus IC 95% se solapan, interprétalas como un clúster de hipótesis biológicas equivalentes priorizando aquellas con mayor Coherencia CellGemma."
        : "Operational note (NeuronAI + CellGemma protocol): when Top-5 candidates differ by less than 1–2% with overlapping 95% CIs, interpret them as an equivalent cluster of biological hypotheses and prioritize those with higher CellGemma coherence.";
    }
  }

  function exportTop10Csv() {
    const res = state.lastAnalysis;
    const isEs = state.lang === "es";
    if (!res || !res.pharmacological_profile || !Array.isArray(res.pharmacological_profile.top10)) {
      showError(isEs ? "Ejecuta primero un análisis EEG." : "Run an EEG analysis first.");
      return;
    }
    const rows = res.pharmacological_profile.top10;
    const cols = isEs
      ? ["Ranking", "Combinacion", "Genes_Diana", "Modelo_Pct", "Verificada_CRN_Pct", "IC95_Inf", "IC95_Sup", "Streams_GT0_Pct", "Coherencia_CellGemma_Pct", "Firma_CellGemma_Cercana", "Estabilidad", "Equivalente_Manual", "Hipotesis_Farmacologica"]
      : ["Rank", "Combination", "Target_Genes", "Model_Pct", "Verified_CRN_Pct", "CI95_Lo", "CI95_Hi", "Streams_GT0_Pct", "CellGemma_Coherence_Pct", "Closest_CellGemma_Signature", "Stability", "Manual_Equivalent", "Pharmacological_Hypothesis"];
    const esc = (v) => `"${String(v ?? "").replace(/"/g, '""')}"`;
    const lines = [cols.map(esc).join(",")];
    rows.forEach((r) => {
      lines.push([
        r.rank,
        r.combination,
        r.target_genes,
        r.improvement_model,
        r.improvement_verified,
        r.ci_lo,
        r.ci_hi,
        r.pct_streams_improved,
        r.cellgemma_coherence_pct,
        r.closest_cellgemma_signature,
        isEs ? r.stability_es : r.stability_en,
        isEs ? r.manual_equivalent_es : r.manual_equivalent_en,
        isEs ? r.hypothesis_es : r.hypothesis_en,
      ].map(esc).join(","));
    });
    const blob = new Blob(["\uFEFF" + lines.join("\r\n")], { type: "text/csv;charset=utf-8;" });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = `NCG_Net_Top10_Pharma_${String(res.target_file || "EEG").replace(/[^A-Za-z0-9_.-]+/g, "_")}.csv`;
    document.body.appendChild(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(a.href), 1500);
  }

  function renderHhGlossary() {
    const body = $("hh-glossary-body");
    if (!body) return;
    const isEs = state.lang === "es";
    const hhRows = isEs ? [
      ["I_inj (pA)", "Corriente despolarizante inyectada", "Simula el nivel neto de entrada sináptica excitatoria (E/I): valores bajos representan depresión inhibitoria y altos mayor empuje excitable."],
      ["g_Na (SCN1A/2A)", "Conductancia rápida de Sodio", "Controla la subida del potencial de acción, el umbral de disparo y la pendiente excitatoria inicial."],
      ["g_Kd (KCNC1/2)", "Conductancia retardada de Potasio", "Responsable de la repolarización rápida tras cada espiga y del mantenimiento del disparo sostenido sin bloqueo."],
      ["g_M (KCNQ2/3)", "Corriente lenta de Potasio tipo M (adaptación)", "Freno metabotrópico lento vinculado a GABA_B/K⁺: al subir, frena el tren de espigas y eleva fuertemente la reobase."],
      ["g_h (HCN1/2)", "Corriente hiperpolarizante catiónica", "Estabiliza el potencial de reposo y el rebote post-inhibitorio, muy abundante en neuronas piramidales humanas L2/3."],
      ["g_Ca (CACNA1A)", "Conductancia de Calcio de alto umbral", "Regula la entrada de Ca²⁺ y acoplamiento con hiperpolarización posterior (AHP) dependiente de calcio."],
      ["g_L y C_m", "Conductancia de fuga y capacitancia", "Fijan la resistencia de entrada y la constante de tiempo pasiva de la membrana (τ_m = C_m / g_L)."]
    ] : [
      ["I_inj (pA)", "Injected depolarizing step current", "Proxy for net excitatory synaptic drive (E/I): lower current reflects inhibitory suppression; higher current mimics excitatory drive."],
      ["g_Na (SCN1A/2A)", "Fast voltage-gated Sodium conductance", "Drives action potential upstroke velocity, threshold excitability, and initial firing gain."],
      ["g_Kd (KCNC1/2)", "Delayed-rectifier Potassium conductance", "Repolarizes the membrane after each spike, setting spike width and sustained high-frequency firing capacity."],
      ["g_M (KCNQ2/3)", "Slow M-type Potassium adaptation current", "Slow outward brake linked to GABA_B/K⁺ tone: increasing g_M suppresses firing bursts and raises rheobase."],
      ["g_h (HCN1/2)", "Hyperpolarization-activated cation current", "Stabilizes subthreshold resonance and sag/rebound, enriched in Human L2/3 Pyramidal neurons."],
      ["g_Ca (CACNA1A)", "High-voltage Calcium conductance", "Controls Ca²⁺ influx during spikes and recruits slower Ca²⁺-dependent afterhyperpolarization (AHP)."],
      ["g_L & C_m", "Leak conductance & capacitance", "Set passive input resistance and membrane time constant (τ_m = C_m / g_L)."]
    ];
    const ipfxRows = isEs ? [
      ["spike_width_ms", "Ancho del potencial de acción (ms)", "Duración de la espiga a mitad de amplitud; baja en interneuronas rápidas (Pvalb) y sube si disminuye g_Kd."],
      ["rheobase_pA", "Reobase (pA)", "Corriente mínima necesaria para generar el primer potencial de acción: SUBE en estados hipo-excitables y BAJA en hiper-excitables."],
      ["tau_m_ms", "Constante de tiempo de membrana (ms)", "Rapidez con la que se carga el soma neuronal ante un pulso eléctrico."],
      ["fi_slope_Hz_nA", "Pendiente frecuencia–corriente (f–I)", "Ganancia de disparo (cuántos Hz extra dispara la neurona por cada nA adicional): mide excitabilidad intrínseca."],
      ["fast_ahp_mV", "Post-hiperpolarización rápida (mV)", "Caída transitoria de voltaje tras cada espiga; controla el periodo refractario relativo."],
      ["adaptation_idx", "Índice de adaptación de frecuencia", "Qué tanto se enlentece el disparo del inicio al final del pulso (crece cuando domina g_M)."],
      ["Contra-Modulación", "Empuje biofísico compensatorio opuesto al fenotipo", "Si el EEG es Hiper-excitable aplica freno inhibitorio (tipo cTBS/GABA); si es Hipo-excitable aplica empuje excitatorio (tipo iTBS/AMPA-Na); si es Balanceado mantiene 1.00×."],
      ["Beneficio Neto (%)", "Reducción porcentual de desviación respecto al Basal", "Indica cuánto acerca la contra-modulación actual a la neurona hacia su estado Basal sano frente al estado EEG sin tratar (~65% a +92% = recuperación fuerte; en estado Balanceado = 0% porque ya parte en equilibrio)."]
    ] : [
      ["spike_width_ms", "Action potential half-width (ms)", "Duration of each spike at half-height; narrow in fast-spiking Pvalb interneurons, broader when g_Kd drops."],
      ["rheobase_pA", "Rheobase threshold (pA)", "Minimum step current required to fire the first spike: INCREASES in hypo-excitable states and DECREASES in hyper-excitable states."],
      ["tau_m_ms", "Membrane time constant (ms)", "How rapidly the passive membrane voltage integrates synaptic inputs."],
      ["fi_slope_Hz_nA", "Frequency–Current gain slope (Hz/nA)", "Steepness of firing frequency increase per unit current; primary measure of intrinsic neuronal excitability."],
      ["fast_ahp_mV", "Fast afterhyperpolarization (mV)", "Post-spike undershoot trough regulating inter-spike recovery."],
      ["adaptation_idx", "Spike-frequency adaptation index", "Slowing of firing rate across a sustained pulse (driven strongly by M-type K⁺ current g_M)."],
      ["Counter-Modulation", "Proportional opposing push toward equilibrium", "Applies inhibitory braking (cTBS/GABA-like) for Hyper-excitable EEGs, excitatory rescue (iTBS/AMPA-Na-like) for Hypo-excitable EEGs, or 1.00× Basal equilibrium for Balanced EEGs."],
      ["Net Benefit (%)", "Fractional error reduction vs. untreated EEG", "Measures how strongly the current parameter state restores homeostatic proximity to Basal (+65% to +92% = strong recovery; Balanced baseline = 0% as no shift is needed)."]
    ];
    const mkRows = (arr) => arr.map(([a, b, c]) => `<tr><td><b>${a}</b></td><td>${b}</td><td>${c}</td></tr>`).join("");
    body.innerHTML = `<div class="grid-2" style="gap:12px;">
      <div class="tbl-wrap"><table class="data-tbl"><thead><tr><th>${isEs ? "Parámetro HH" : "HH Parameter"}</th><th>${isEs ? "Nombre" : "Meaning"}</th><th>${isEs ? "Interpretación funcional" : "Functional Effect"}</th></tr></thead><tbody>${mkRows(hhRows)}</tbody></table></div>
      <div class="tbl-wrap"><table class="data-tbl"><thead><tr><th>${isEs ? "Métrica / Rasgo" : "Trait / Metric"}</th><th>${isEs ? "Definición" : "Definition"}</th><th>${isEs ? "Cómo interpretarlo" : "How to Interpret"}</th></tr></thead><tbody>${mkRows(ipfxRows)}</tbody></table></div>
    </div>`;
  }

  function updateHhLinkBanner() {
    const isEs = state.lang === "es";
    const card = $("hh-link-card");
    if (!card) return;
    const res = state.lastAnalysis;
    if (!res || !res.hh_bridge_preset) {
      $("hh-link-text").textContent = isEs
        ? "Analiza primero un EEG en el Paso 1/2 para proyectar sus ganancias sinápticas aquí."
        : "Analyze an EEG in Step 1/2 first to project its inferred synaptic gains onto this single-cell lab.";
      $("hh-link-next").textContent = "";
      return;
    }
    const prof = res.spectral_profile || {};
    const hh = res.hh_bridge_preset;
    const profLbl = isEs ? (prof.label_es || "--") : (prof.label_en || "--");
    const rat = isEs ? hh.rationale_es : hh.rationale_en;
    const act = isEs ? hh.next_action_es : hh.next_action_en;
    const hs = res.candidate_electrodes && res.candidate_electrodes.primary_hotspot;
    const hsTxt = hs ? ` · 📍 ${isEs ? "Electrodo foco #1" : "Hotspot #1"}: ${hs.electrode} (${isEs ? hs.region_es : hs.region_en})` : "";
    card.style.borderLeftColor = prof.color || "#1d4e89";
    $("hh-link-text").textContent = `${isEs ? "EEG activo" : "Active EEG"}: ${res.target_file} · E/I = ${Number(res.ei_ratio_ncgnet || 1.0).toFixed(2)} (${profLbl})${hsTxt} — ${rat}`;
    $("hh-link-next").textContent = `👉 ${act}`;
    if ($("btn-hh-counter")) {
      $("btn-hh-counter").textContent = `⚡ ${isEs ? (hh.counter_type_es || "Probar Contra-Modulación") : (hh.counter_type_en || "Test Counter-Modulation")}`;
    }
  }

  function _setHhControls(cfg) {
    if ($("sel-archetype") && cfg.archetype_key) $("sel-archetype").value = cfg.archetype_key;
    $("rng-iinj").value = String(cfg.i_inj_pa);
    $("val-iinj").textContent = `${Number(cfg.i_inj_pa).toFixed(0)} pA`;
    $("rng-gna").value = String(cfg.g_na_fold);
    $("val-gna").textContent = `${Number(cfg.g_na_fold).toFixed(2)}×`;
    $("rng-gkd").value = String(cfg.g_kd_fold);
    $("val-gkd").textContent = `${Number(cfg.g_kd_fold).toFixed(2)}×`;
    $("rng-gm").value = String(cfg.g_m_fold);
    $("val-gm").textContent = `${Number(cfg.g_m_fold).toFixed(2)}×`;
    $("rng-gh").value = String(cfg.g_h_fold);
    $("val-gh").textContent = `${Number(cfg.g_h_fold).toFixed(2)}×`;
    $("rng-gca").value = String(cfg.g_ca_fold);
    $("val-gca").textContent = `${Number(cfg.g_ca_fold).toFixed(2)}×`;
  }

  async function applyHhFromStep2(mode) {
    const res = state.lastAnalysis;
    const isEs = state.lang === "es";
    if (mode === "basal" || !res || !res.hh_bridge_preset) {
      _setHhControls({
        archetype_key: $("sel-archetype").value || "human_l23",
        i_inj_pa: 120,
        g_na_fold: 1.0,
        g_kd_fold: 1.0,
        g_m_fold: 1.0,
        g_h_fold: 1.0,
        g_ca_fold: 1.0,
      });
    } else if (mode === "counter" && res.hh_bridge_preset.counter_modulation) {
      const hh = res.hh_bridge_preset;
      _setHhControls(hh.counter_modulation);
      $("hh-link-next").textContent = isEs
        ? `⚡ ${hh.counter_type_es} (${hh.counter_delta_es}) — Revisa las 3 tarjetas de Beneficio Homeostático arriba y compara la curva azul con la basal gris punteada.`
        : `⚡ ${hh.counter_type_en} (${hh.counter_delta_en}) — Inspect the 3 Homeostatic Benefit KPI cards above and compare solid blue vs. dashed gray basal.`;
    } else {
      _setHhControls(res.hh_bridge_preset);
      updateHhLinkBanner();
    }
    state.hhSynced = true;
    await runHhSimulation();
  }

  async function runHhSimulation() {
    showError("");
    const isEs = state.lang === "es";
    try {
      const res = await apiPost("/api/simulate_hh", {
        archetype_key: $("sel-archetype").value,
        i_inj_pa: Number($("rng-iinj").value),
        g_na_fold: Number($("rng-gna").value),
        g_kd_fold: Number($("rng-gkd").value),
        g_m_fold: Number($("rng-gm").value),
        g_h_fold: Number($("rng-gh").value),
        g_ca_fold: Number($("rng-gca").value),
        eeg_ref_preset: state.lastAnalysis ? state.lastAnalysis.hh_bridge_preset : null,
        lang: state.lang,
      });
      $("img-hh-fig").src = "data:image/png;base64," + res.figure_png_b64;
      const hm = res.homeostatic_metrics || {};
      if ($("hh-kpi-align") && hm.alignment_pct !== undefined) {
        $("hh-kpi-align").textContent = `${Number(hm.alignment_pct).toFixed(1)}%`;
        $("hh-kpi-align-sub").textContent = isEs ? (hm.status_es || "--") : (hm.status_en || "--");
        $("hh-card-align").style.borderTopColor = hm.alignment_pct >= 80 ? "#1baf7a" : (hm.alignment_pct >= 60 ? "#d97706" : "#dc2626");
      }
      if ($("hh-kpi-benefit")) {
        if (hm.recovery_benefit_pct !== null && hm.recovery_benefit_pct !== undefined) {
          const ben = Number(hm.recovery_benefit_pct);
          const dAl = Number(hm.delta_alignment_pct || 0);
          $("hh-kpi-benefit").textContent = `${ben >= 0 ? "+" : ""}${ben.toFixed(1)}%`;
          if (Math.abs(ben) < 0.5 && hm.eeg_alignment_pct !== null && hm.eeg_alignment_pct < 92) {
            $("hh-kpi-benefit-sub").textContent = isEs
              ? "Estado EEG sin modular — pulsa Contra-Modulación"
              : "Untreated EEG state — click Counter-Modulation";
          } else {
            $("hh-kpi-benefit-sub").textContent = isEs
              ? `Alineación ${dAl >= 0 ? "+" : ""}${dAl.toFixed(1)}% vs. estado EEG (${hm.eeg_alignment_pct}%)`
              : `Alignment ${dAl >= 0 ? "+" : ""}${dAl.toFixed(1)}% vs. EEG (${hm.eeg_alignment_pct}%)`;
          }
          $("hh-card-benefit").style.borderTopColor = ben > 5 ? "#1baf7a" : (ben < -5 ? "#dc2626" : "#64748b");
        } else {
          $("hh-kpi-benefit").textContent = "--";
          $("hh-kpi-benefit-sub").textContent = isEs ? "Selecciona Piramidal L2/3 para comparar vs. EEG" : "Select L2/3 Pyramidal to score vs. EEG";
        }
      }
      if ($("hh-kpi-spikes")) {
        const spEegTxt = hm.spikes_eeg !== null && hm.spikes_eeg !== undefined
          ? (isEs ? `EEG=${hm.spikes_eeg} → Actual=${res.spikes_mod} (Basal=${res.spikes_basal})` : `EEG=${hm.spikes_eeg} → Current=${res.spikes_mod} (Basal=${res.spikes_basal})`)
          : `Basal=${res.spikes_basal}`;
        $("hh-kpi-spikes").textContent = `${res.spikes_mod} / ${res.spikes_basal}`;
        $("hh-kpi-spikes-sub").textContent = spEegTxt;
      }

      $("tbl-hh-traits").innerHTML = `<thead><tr><th>${isEs ? "Rasgo ipfx" : "ipfx Trait"}</th><th>${isEs ? "Basal" : "Basal"}</th><th>${isEs ? "Actual" : "Current"}</th><th>Δ</th></tr></thead><tbody>` +
        res.traits.map((t) => {
          const d = Number(t.delta !== undefined ? t.delta : 0);
          return `<tr><td>${t.name}</td><td>${Number(t.basal !== undefined ? t.basal : t.value).toFixed(3)}</td><td><b>${t.value.toFixed(3)}</b></td><td>${d >= 0 ? "+" : ""}${d.toFixed(3)}</td></tr>`;
        }).join("") + "</tbody>";
      $("tbl-hh-cond").innerHTML = `<thead><tr><th>${isEs ? "Parámetro HH" : "HH Parameter"}</th><th>${isEs ? "Valor" : "Value"}</th></tr></thead><tbody>` +
        res.conductances.map((c) => `<tr><td>${c.name}</td><td>${c.value.toFixed(4)}</td></tr>`).join("") + "</tbody>";
    } catch (err) {
      showError(err.message);
    }
  }

  function renderAuditTable() {
    const k = $("sel-audit-table").value;
    const t = state.catalog.tables[k];
    if (!t) return;
    const hdr = "<thead><tr>" + t.columns.map((c) => `<th>${c}</th>`).join("") + "</tr></thead>";
    const rows = t.rows.map((r) => "<tr>" + r.map((v) => `<td>${v === null ? "--" : v}</td>`).join("") + "</tr>").join("");
    $("tbl-audit").innerHTML = hdr + `<tbody>${rows}</tbody>`;
  }

  function renderAuditFigure() {
    const fn = $("sel-audit-fig").value;
    if (fn) $("img-audit-fig").src = `/api/figure/${encodeURIComponent(fn)}`;
  }

  function readFileAsBase64(file) {
    return new Promise((resolve, reject) => {
      const reader = new FileReader();
      reader.onload = () => {
        const res = String(reader.result || "");
        const idx = res.indexOf(",");
        resolve(idx >= 0 ? res.slice(idx + 1) : res);
      };
      reader.onerror = () => reject(reader.error);
      reader.readAsDataURL(file);
    });
  }

  async function init() {
    document.querySelectorAll(".step-btn").forEach((b) => {
      b.addEventListener("click", () => goStep(b.dataset.step));
    });

    $("btn-lang").addEventListener("click", () => {
      state.lang = state.lang === "es" ? "en" : "es";
      applyLanguage();
      if (state.lastAnalysis) executeEegAnalysis(state.lastSourceMode, false);
      runHhSimulation();
    });

    const health = await apiGet("/api/health");
    $("pill-engine").textContent = health.neuronai_detected
      ? "NeuronAI v3.0 + CellGemma OK"
      : "Stand-alone Core + CellGemma OK";
    $("pill-engine").classList.add("ok");

    state.catalog = await apiGet("/api/catalog");

    const bSel = $("bundled-select");
    state.catalog.samples.rows.forEach((r) => {
      const opt = document.createElement("option");
      opt.value = r[0];
      opt.textContent = `${r[0]}  (${r[1]} · ${r[5]})`;
      bSel.appendChild(opt);
    });
    if (state.catalog.samples.rows.length > 2) {
      bSel.value = "ds005620_sub-1016_propofol_tms.edf";
    }
    bSel.addEventListener("change", () => autoConfigureSampleDefaults(bSel.value));

    renderProtocolSelect();
    renderArchetypeSelect();
    autoConfigureSampleDefaults(bSel.value);

    const fSel = $("sel-audit-fig");
    state.catalog.figures.forEach((fn) => {
      const opt = document.createElement("option");
      opt.value = fn;
      opt.textContent = fn;
      fSel.appendChild(opt);
    });
    fSel.addEventListener("change", renderAuditFigure);
    $("sel-audit-table").addEventListener("change", renderAuditTable);
    renderAuditTable();
    renderAuditFigure();

    $("sel-protocol").addEventListener("change", syncRmtSliderState);
    $("rng-rmt").addEventListener("input", () => { $("lbl-rmt-val").textContent = `${$("rng-rmt").value}%`; });
    $("btn-run-bundled").addEventListener("click", () => executeEegAnalysis("bundled", true));
    $("btn-run-custom").addEventListener("click", runCustomSelectedAnalysis);
    $("btn-rerun-proto").addEventListener("click", () => executeEegAnalysis(state.lastSourceMode, false));
    if ($("btn-send-step3")) {
      $("btn-send-step3").addEventListener("click", async () => {
        await applyHhFromStep2("eeg");
        goStep(3);
      });
    }
    if ($("btn-hh-from-step2")) $("btn-hh-from-step2").addEventListener("click", () => applyHhFromStep2("eeg"));
    if ($("btn-hh-counter")) $("btn-hh-counter").addEventListener("click", () => applyHhFromStep2("counter"));
    if ($("btn-hh-reset")) $("btn-hh-reset").addEventListener("click", () => applyHhFromStep2("basal"));
    if ($("btn-export-top10-csv")) $("btn-export-top10-csv").addEventListener("click", exportTop10Csv);
    $("btn-go-step5-top").addEventListener("click", () => goStep(5));

    $("btn-browse-pc").addEventListener("click", async () => {
      const r = await apiPost("/api/browse_eeg", {
        title: state.lang === "es" ? "Seleccionar Archivo EEG" : "Select Target EEG File",
        lang: state.lang,
      });
      if (r.selected_path) {
        state.customTargetPath = r.selected_path;
        state.customTargetUpload = null;
        $("custom-target-status").textContent = `PC: ${r.filename} (${r.selected_path})`;
        $("custom-target-status").className = "alert ok";
      }
    });

    $("file-target-input").addEventListener("change", async (e) => {
      const f = e.target.files && e.target.files[0];
      if (!f) return;
      const b64 = await readFileAsBase64(f);
      state.customTargetUpload = { filename: f.name, b64 };
      state.customTargetPath = null;
      $("custom-target-status").textContent = `${f.name} (${Math.round(f.size / 1024)} KB)`;
      $("custom-target-status").className = "alert ok";
    });

    if ($("btn-clear-target")) {
      $("btn-clear-target").addEventListener("click", () => {
        state.customTargetPath = null;
        state.customTargetUpload = null;
        $("file-target-input").value = "";
        $("custom-target-status").textContent = I18N[state.lang].no_target_yet;
        $("custom-target-status").className = "alert info";
      });
    }

    $("btn-browse-base-pc").addEventListener("click", async () => {
      const r = await apiPost("/api/browse_eeg", {
        title: state.lang === "es" ? "Seleccionar Línea Base EEG (Opcional)" : "Select Optional Baseline EEG File",
        lang: state.lang,
      });
      if (r.selected_path) {
        state.customBasePath = r.selected_path;
        state.customBaseUpload = null;
        $("custom-base-status").textContent = `Baseline PC: ${r.filename}`;
      }
    });

    $("file-base-input").addEventListener("change", async (e) => {
      const f = e.target.files && e.target.files[0];
      if (!f) return;
      const b64 = await readFileAsBase64(f);
      state.customBaseUpload = { filename: f.name, b64 };
      state.customBasePath = null;
      $("custom-base-status").textContent = `Baseline: ${f.name}`;
    });

    $("btn-clear-base").addEventListener("click", () => {
      state.customBasePath = null;
      state.customBaseUpload = null;
      $("file-base-input").value = "";
      $("custom-base-status").textContent = I18N[state.lang].no_base_yet;
    });

    const bindSlider = (id, outId, suffix) => {
      $(id).addEventListener("input", () => {
        const v = Number($(id).value);
        $(outId).textContent = suffix === " pA" ? `${v}${suffix}` : `${v.toFixed(2)}${suffix}`;
      });
    };
    bindSlider("rng-iinj", "val-iinj", " pA");
    bindSlider("rng-gna", "val-gna", "×");
    bindSlider("rng-gkd", "val-gkd", "×");
    bindSlider("rng-gm", "val-gm", "×");
    bindSlider("rng-gh", "val-gh", "×");
    bindSlider("rng-gca", "val-gca", "×");
    $("btn-sim-hh").addEventListener("click", runHhSimulation);

    $("btn-export-now").addEventListener("click", async () => {
      showError("");
      showProgress(state.lang === "es" ? "Generando informe Word (.DOCX), CSV, JSON y figura 300 DPI..." : "Generating .DOCX, .CSV, .JSON, and 300-DPI PNG report...");
      try {
        const res = await apiPost("/api/export_report", { lang: state.lang });
        const box = $("export-result-box");
        box.style.display = "block";
        box.textContent = (state.lang === "es" ? "Archivos guardados en: " : "Files saved in: ") + res.exports_dir;
        $("export-download-links").innerHTML = res.files.map((f) =>
          `<a href="${f.url}" class="btn btn-primary" download="${f.filename}">⬇️ ${f.kind}: ${f.filename}</a>`
        ).join("");
      } catch (err) {
        showError(err.message);
      } finally {
        hideProgress();
      }
    });

    $("btn-open-exports-folder").addEventListener("click", async () => {
      await apiPost("/api/open_exports", {});
    });

    applyLanguage();
    await executeEegAnalysis("bundled", false);
    await applyHhFromStep2("eeg");
  }

  window.addEventListener("DOMContentLoaded", () => {
    init().catch((err) => showError(err.message));
  });
})();
