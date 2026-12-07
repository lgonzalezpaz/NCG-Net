# Guía e Instrucciones de Fase 2 para Antigravity — NCG-Net (v1.1.0)

**Proyecto:** **NCG-Net** (*Neural–Cellular–Genomic Network*)  
**Título del manuscrito:** *Multiscale prediction of neuronal physiology from single-cell perturbations*  
**Revista objetivo:** *Nature Computational Science*  
**Autores:** Ysaías J. Alvarado<sup>1</sup>, Arlene Cardozo-Urdaneta<sup>1</sup>, Carla Lossada<sup>1</sup>, Ariana Delgado<sup>1</sup>, Máximo Quintero<sup>2,3</sup>, and Lenin González-Paz<sup>1,*</sup>

## Alcance editorial vs. futura aplicación de escritorio

- **Para la publicación en *Nature Computational Science*:** el entregable científico exigido es el código Python modular y reproducible en **GitHub**, archivado con DOI permanente en **Zenodo** y ejecutable en contenedor **Code Ocean** (`Dockerfile` + CLI). No se requiere interfaz gráfica para el arbitraje.
- **Preparación para la futura aplicación de escritorio (estilo NeuronAI):** toda la lógica de Fase 2 en `src/` debe mantenerse **100% desacoplada de la interfaz gráfica** (funciones puras con entradas/salidas estructuradas en JSON/NumPy/DataFrame y configuración por YAML), de modo que luego pueda envolverse directamente en una aplicación de escritorio sin reescribir el motor científico.

## Resumen de bloques que ejecutará Antigravity en Fase 2

| Bloque de Fase 2 | Datos públicos reales / Recurso | Qué valida | Ubicación sugerida en el artículo |
| :--- | :--- | :--- | :--- |
| **1. Conexión NeuronAI + Patch-seq crudo** | [DANDI:000020](https://doi.org/10.48324/dandi.000020/0.210913.1639), [Berg et al. (2021)](https://portal.brain-map.org/cell-types/classes/multimodal-characterization), [DANDI:000636](https://doi.org/10.48324/dandi.000636/0.241120.0510) + [`ipfx`](https://github.com/AllenInstitute/ipfx) + [`google/cellgemma-e4b`](https://huggingface.co/google/cellgemma-e4b) | Ablaciones M0–M4 en neuronas reales de ratón y humano (CV por donante + transferencia *cross-species*). | Texto principal (Figuras 1–5 y Tablas 1–2). |
| **2. Ensayo EEG-1: Fármaco + TMS + EEG** | [OpenNeuro `ds005620`](https://openneuro.org/datasets/ds005620/versions/1.0.0) (CC0, *n* = 21; reposo `awake`, propofol `sed`/`sed2` y `acq-tms`) | **NeuronAI solo vs. NCG-Net** en predicción espectral (`PSD` + $1/f$) con SMILES de propofol + proxy TMS. | *Extended Data* o Material Suplementario (según tamaño del efecto). |
| **3. Ensayo EEG-2: Escalado de intensidad RMT** | [OpenNeuro `ds005779`](https://openneuro.org/datasets/ds005779/versions/1.0.1) (CC0, *n* = 19; `resting`, `110% RMT` y `120% RMT`) | Calibración `rmt_to_virtual_concentration()` (extrapolación de 110% a 120% RMT: NeuronAI solo vs. NCG-Net). | *Extended Data* o Material Suplementario. |
| **4. Ensayo EEG-3: Cohorte clínica rTMS** | [TDBRAIN (Brainclinics)](https://brainclinics.com/resources/tdbrain-dataset/introduction) (acceso gratuito con ORCID; *N* = 1.274, *N* = 426 MDD con seguimiento rTMS) | Predicción de respuesta clínica a rTMS desde EEG basal (AUROC y Brier score: NeuronAI solo vs. NCG-Net). | Material Suplementario o validación clínica externa para estudio traslacional. |

## Cómo cargar el paquete en Antigravity

1. Descomprime `ncg-net-v1.1.0-reproducibility.zip` junto a tu carpeta local de **NeuronAI**.
2. Abre la carpeta `ncg-net-v1.1.0` en **Antigravity**.
3. Copia y pega exactamente el **Prompt Maestro de Fase 2 (v1.1.0)** siguiente.

## Prompt Maestro de Fase 2 para Antigravity (v1.1.0 — Patch-seq + Proxies EMT + Benchmarks EEG Reales)

```text
Actúa como ingeniero principal de neurociencia computacional y aprendizaje profundo científico. En este repositorio (`ncg-net-v1.1.0`) ya están completados y verificados:
- El motor biofísico-estadístico de Fase 1 (`src/run_ncg_net_phase1.py`), sus resultados (`results/`) y las 5 figuras 300 DPI (`figures/`).
- El módulo de inferencia con proxies químicos de EMT y filtro de seguridad neural (`src/cellgemma_tms_proxy.py`, con SMILES verificados de Bay K 8644, Forskolin, Nifedipino y Mibefradil, calibración `Concentration:` <-> `% RMT` y operador acotado tanh).
- El módulo de inversión bayesiana EEG MAP/MCMC (`src/neuronai_eeg_bayesian_bridge.py`) que ajusta las magnitudes individuales `alpha_k >= 0` en `g_k^post = g_k^basal * (1 + alpha_k * Delta_theta_k)` contra potencia en bandas theta/alfa/beta/gamma y exponente aperiódico 1/f.
- Los archivos legales Apache 2.0 (`LICENSE`, `NOTICE`, `CITATION.cff`), `Dockerfile` (Code Ocean) y el manuscrito completo (`manuscript/NCG_Net_NCS_Manuscript.md`).

Reglas estrictas de arquitectura y rigor científico:
- NUNCA inventes datos, métricas, referencias ni resultados experimentales.
- Mantén todo el backend en `src/` estrictamente modular y desacoplado de interfaz gráfica (funciones limpias con I/O en JSON/YAML/CSV y punto de entrada CLI), listo para GitHub/Zenodo/Code Ocean y preparado para envolverlo posteriormente en nuestra aplicación de escritorio estilo NeuronAI.
- Respeta estrictamente la licencia Apache 2.0 de `google/cellgemma-e4b` manteniendo `LICENSE`, `NOTICE` y la nota de no afiliación.

Ejecuta la **FASE 2 EMPÍRICA REAL** en 6 bloques secuenciales verificables:

1. CONEXIÓN CON NEURONAI LOCAL (`src/neuronai_adapter.py`):
   - Localiza nuestra carpeta hermana de **NeuronAI** en el espacio de trabajo, inspecciona sus entradas/salidas exactas y conecta la Capa 3 directamente al motor real de **NeuronAI** (tanto para dinámicas unicelulares Patch-seq como para simulación espectral EEG).
   - Verifica el contrato ejecutando `python3 tests/test_pipeline_smoke.py`.

2. DESCARGA Y PREPROCESAMIENTO REAL DE PATCH-SEQ (`src/patchseq_loader.py`):
   - Descarga los conjuntos públicos reales del Allen Institute:
     * Ratón GABAérgico (Gouwens et al., 2020): `DANDI:000020` + matrices de conteos scRNA-seq.
     * Humano L2/3 piramidal (Berg et al., 2021) y humano GABAérgico (Lee et al., 2023): `DANDI:000636` y `https://github.com/AllenInstitute/human_patchseq_gaba/tree/main/data`.
   - Comienza con un lote piloto verificable (100 células de ratón y 50 humanas) antes de escalar a las cohortes completas.
   - Extrae con `ipfx` los 6 rasgos (`spike_width_ms`, `rheobase_pA`, `tau_m_ms`, `fi_slope_Hz_nA`, `fast_ahp_mV`, `adaptation_idx`), aplica normalización intracelular `log((counts+1)/CPM)` y genera particiones CV de 5 pliegues estrictamente agrupadas por donante + transferencia ratón -> humano.

3. INFERENCIA REAL DE CELLGEMMA E4B EN GPU (`src/cellgemma_interface.py` + `src/cellgemma_tms_proxy.py`):
   - Carga `google/cellgemma-e4b` (Apache 2.0) desde Hugging Face en `bfloat16` (~16 GB VRAM) o cuantización 4-bit NF4 (`bitsandbytes`) si la GPU es de 12–16 GB.
   - Extrae embeddings contextuales y DEGs residuales reales para:
     (a) Las cohortes Patch-seq de ratón y humano.
     (b) El protocolo dual **Fármaco + EMT Proxy** (`build_cellgemma_dual_prompt()` con cell sentence de 1,000 genes corticales y `rmt_to_virtual_concentration()` para 80%, 100%, 110% y 120% RMT con Bay K 8644, Forskolin, Nifedipino y Mibefradil, además del SMILES de propofol para el ensayo `ds005620`).
   - Aplica obligatoriamente `filter_and_compute_molecular_bias()` para retener solo el panel neural curado (`GRIN`, `GRIA`, `GABRA`, `GABBR`, `BDNF`, `NTRK2`, `KCN`, `CACN`, `SCN`), guardando la auditoría de genes descartados en `results/phase2_empirical/proxy_safety_filter_audit.csv`.

4. ABLACIONES PATCH-SEQ M0–M4 (`src/run_ncg_net_phase2.py`):
   - Ejecuta exactamente la misma matriz M0–M4 sobre los datos Patch-seq crudos con 10.000 réplicas bootstrap y pruebas pareadas de Wilcoxon + FDR (Benjamini-Hochberg).
   - Guarda los resultados en `results/phase2_empirical/` junto con `audit_phase1_vs_phase2.csv`.

5. BENCHMARK CABEZA A CABEZA NEURONAI SOLO VS. NCG-NET EN 3 LOTES PÚBLICOS DE EEG HUMANO (`src/run_eeg_benchmarks.py`):
   Ejecuta en orden (empezando por el más ligero) tres evaluaciones empíricas independientes comparando **NeuronAI solo** (ajuste espectral libre sin prior molecular) frente a **NCG-Net** (prior direccional CellGemma + inversión bayesiana MAP/MCMC de `alpha_k >= 0`):
   - **Lote EEG-1 (`OpenNeuro ds005620`, CC0, n = 21):** descarga EEG-BIDS (`awake`, `sed`, `sed2`, `acq-tms`). Calibra sobre `awake` y evalúa predicción espectral (bandas theta/alfa/beta/gamma + exponente 1/f) en la sesión retenida `sed2` (propofol) y en `acq-tms`. Reporta RMSE espectral pareado, R² y tasa de parámetros fisiológicamente válidos.
   - **Lote EEG-2 (`OpenNeuro ds005779`, CC0, n = 19):** descarga EEG-BIDS (`resting`, bloques `110% RMT` y `120% RMT`). Calibra en `resting` + `110% RMT` y evalúa extrapolación fuera de muestra a `120% RMT` usando `rmt_to_virtual_concentration()`.
   - **Lote EEG-3 (`TDBRAIN`, Brainclinics, acceso ORCID, cohorte MDD con rTMS):** una vez descargados los archivos BIDS en `data/tdbrain/`, extrae firmas espectrales basales y compara la discriminación de respondedores vs. no respondedores a rTMS (CV estratificada por paciente: AUROC con prueba de DeLong y Brier score).
   - Guarda todas las métricas pareadas con pruebas de Wilcoxon + FDR en `results/phase2_empirical/eeg_head_to_head_neuronai_vs_ncgnet.csv` y genera figuras suplementarias 300 DPI en `figures/phase2_empirical/`.

6. ACTUALIZACIÓN FINAL DEL MANUSCRITO Y MATERIAL SUPLEMENTARIO PARA NATURE COMPUTATIONAL SCIENCE:
   - Regenera las Figuras 1–5 principales en `figures/phase2_empirical/` (300 DPI PNG + PDF vectorial) exclusivamente con los datos reales de Fase 2.
   - Actualiza `manuscript/NCG_Net_NCS_Manuscript.md` sustituyendo las métricas de Fase 1 por las empíricas reales de Fase 2, e incorpora los resultados de los lotes EEG (`ds005620`, `ds005779`, `TDBRAIN`) como *Extended Data* / *Supplementary Validation* (con decisión transparente según significancia estadística), conservando el título, los autores, el cumplimiento de Apache 2.0 y la preparación limpia del código para GitHub, Zenodo y Code Ocean.
```