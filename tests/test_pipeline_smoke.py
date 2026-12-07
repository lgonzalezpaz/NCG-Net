"""End-to-end smoke & Phase 2 schema tests for NCG-Net v1.1.0."""
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))


def test_all():
    res_p1 = ROOT / "results" / "phase1_calibrated"
    ab_p1 = pd.read_csv(res_p1 / "ablation_summary.csv")
    st_p1 = pd.read_csv(res_p1 / "ablation_wilcoxon_fdr.csv")
    assert len(ab_p1) == 5 and not ab_p1.isna().any().any()
    assert (st_p1["fdr_q"] < 0.001).all()

    from neuronai_adapter import (
        resolve_neuronai_root,
        run_neuronai_simulation,
        run_neuronai_circuit_simulation,
        BASELINE_THETA,
    )

    th_batch = np.vstack([BASELINE_THETA, BASELINE_THETA * np.array([1.2, 1.8, 0.3, 0.9, 1.0, 1.4, 0.9])])
    y_fast = run_neuronai_simulation(th_batch, mode="fast")
    y_ode = run_neuronai_simulation(th_batch, mode="ode")
    assert y_fast.shape == (2, 6) and np.isfinite(y_fast).all()
    assert y_ode.shape == (2, 6) and np.isfinite(y_ode).all()

    try:
        neuronai_root = resolve_neuronai_root()
    except FileNotFoundError:
        neuronai_root = None

    if neuronai_root is not None and neuronai_root.exists():
        circuit_feats = run_neuronai_circuit_simulation(th_batch, duration=4.0, transient=1.0, seed=42)
        assert "exponent" in circuit_feats and "rel_beta" in circuit_feats
        assert circuit_feats["exponent"].shape == (2,) and np.isfinite(circuit_feats["exponent"]).all()
    else:
        circuit_tbl = pd.read_csv(ROOT / "results" / "phase2_empirical" / "neuronai_circuit_perturbations.csv")
        assert len(circuit_tbl) == 12 and "delta_1f_exponent" in circuit_tbl.columns and "delta_rel_beta" in circuit_tbl.columns

    from cellgemma_tms_proxy import TMS_PROXY_LIBRARY, build_cellgemma_dual_prompt, filter_and_compute_molecular_bias
    assert len(TMS_PROXY_LIBRARY) == 4
    _, conc = build_cellgemma_dual_prompt(
        ["GRIN1", "BDNF"],
        "Sertraline",
        "CN[C@H]1CC[C@@H](C2=CC=CC=C12)C3=CC(=C(C=C3)Cl)Cl",
        0.25,
        "iTBS_BayK8644",
        120.0,
    )
    assert conc > 1.0
    dth, _, dropped = filter_and_compute_molecular_bias({"GRIN1": 0.5, "GABRA1": -0.3, "CYP3A4": 2.0, "ALB": 1.5})
    assert "CYP3A4" in dropped and "ALB" in dropped
    assert -1.0 < dth["NMDA"] < 1.0 and dth["NMDA"] > 0 and dth["GABA_A"] < 0

    from neuronai_eeg_bayesian_bridge import BayesianEEGInverter, apply_molecular_prior, compute_eeg_psd_and_features
    from pharmacological_optimizer import _batch_eeg_features, render_pharmacology_figure_png, run_cellgemma_pharmacological_search

    inv = BayesianEEGInverter(delta_theta={"NMDA": 0.45, "AMPA": 0.35, "GABA_A": -0.17, "GABA_B_K": -0.12})
    _, _, obs = compute_eeg_psd_and_features(apply_molecular_prior(np.array([0.8, 0.5, 0.4, 0.3]), inv.delta_theta))
    a_map, diag = inv.fit_map(obs)
    assert diag["success"] and diag["spectral_r2"] > 0.99 and np.all(a_map >= 0.0)

    g_batch = np.array([[1.0, 1.0, 1.0, 1.0], [0.85, 1.35, 0.90, 0.80]], dtype=float)
    f_vec, _ = _batch_eeg_features(g_batch)
    for idx_g, gv in enumerate(g_batch):
        _, _, f_ref = compute_eeg_psd_and_features({"NMDA": gv[0], "AMPA": gv[1], "GABA_A": gv[2], "GABA_B_K": gv[3]})
        ref_arr = np.array([f_ref["log_theta"], f_ref["log_alpha"], f_ref["log_beta"], f_ref["log_gamma"], f_ref["aperiodic_1f_exp"]])
        assert np.max(np.abs(f_vec[idx_g] - ref_arr)) < 1e-12


def test_phase2_empirical_artifacts():
    res_p2 = ROOT / "results" / "phase2_empirical"
    fig_p2 = ROOT / "figures" / "phase2_empirical"

    # Patch-seq M0-M4 empirical ablations, audit, perturbations, proxies
    for fn, expected_rows in [
        ("ablation_summary.csv", 5),
        ("ablation_wilcoxon_fdr.csv", 4),
        ("subclass_classification_metrics.csv", 5),
        ("perturbation_benchmark.csv", 12),
        ("neuronai_circuit_perturbations.csv", 12),
        ("proxy_safety_filter_audit.csv", 19),
        ("audit_phase1_vs_phase2.csv", 13),
        ("human_subgroup_transfer_breakdown.csv", 15),
    ]:
        df = pd.read_csv(res_p2 / fn)
        assert len(df) == expected_rows, f"{fn} rows={len(df)} != {expected_rows}"
        assert not df.isna().any().any(), f"{fn} contains NaNs"

    summary = json.loads((res_p2 / "summary_metrics.json").read_text(encoding="utf-8"))
    assert summary["mouse_n"] == 600 and summary["human_n"] == 490
    assert summary["mouse_donors"] == 106 and summary["human_donors"] == 79

    # Head-to-head EEG benchmark schema (Completed OpenNeuro + PENDING TDBRAIN)
    eeg_sum = pd.read_csv(res_p2 / "eeg_head_to_head_neuronai_vs_ncgnet.csv")
    assert len(eeg_sum) == 4
    comp = eeg_sum[eeg_sum["status"] == "COMPLETED_EMPIRICAL"]
    assert len(comp) == 3 and not comp.isna().any().any()
    td = eeg_sum[eeg_sum["benchmark"] == "EEG3_TDBRAIN_MDD_rTMS_Clinical"].iloc[0]
    assert td["status"] == "PENDING_ORCID_DOWNLOAD"

    # All 7 figures (300 DPI PNG + vector PDF)
    stems = [
        "Fig1_architecture_overview",
        "Fig2_multiscale_ablations",
        "Fig3_cross_species_transfer",
        "Fig4_perturbation_benchmark",
        "Fig5_safety_audit_and_phase_comparison",
        "Extended_Data_Fig1_EEG_ds005620_propofol_tms",
        "Extended_Data_Fig2_EEG_ds005779_rmt_scaling",
    ]
    for stem in stems:
        assert (fig_p2 / f"{stem}.png").exists() and (fig_p2 / f"{stem}.png").stat().st_size > 20_000
        assert (fig_p2 / f"{stem}.pdf").exists() and (fig_p2 / f"{stem}.pdf").stat().st_size > 10_000
        assert (ROOT / "figures" / f"{stem}.png").exists()


def test_interactive_tools_and_eeg_samples():
    from eeg_io import analyze_eeg_neuronai_vs_ncgnet, extract_uploaded_eeg_spectrum, load_eeg_any, rank_candidate_electrodes
    from neuronai_eeg_bayesian_bridge import build_experimental_stimulation_guide, compute_hh_homeostatic_metrics

    samples_dir = ROOT / "examples" / "real_eeg_samples"
    manifest = pd.read_csv(samples_dir / "MANIFEST_SAMPLES.csv")
    assert len(manifest) == 6
    priors = json.loads((ROOT / "results" / "phase2_empirical" / "cellgemma_tms_proxy_priors.json").read_text(encoding="utf-8"))

    # 1. Verify all 6 bundled CC0 .edf files round-trip cleanly
    for _, row in manifest.iterrows():
        edf_path = samples_dir / row["filename"]
        assert edf_path.exists()
        loaded = load_eeg_any(edf_path)
        assert loaded["data_uv"].shape[0] == int(row["n_channels"])
        spec = extract_uploaded_eeg_spectrum(loaded["data_uv"], loaded["fs_hz"], line_freq_hz=float(row["line_freq_hz"]), ch_names=loaded["ch_names"])
        inv = analyze_eeg_neuronai_vs_ncgnet(spec["features"], priors, "iTBS_BayK8644", rmt_pct=100.0)
        assert np.isfinite(inv["rmse_ncgnet"]) and np.isfinite(inv["rmse_neuronai"])
        assert np.isfinite(inv["ei_ratio_ncgnet"]) and inv["spectral_profile"]["profile_key"] in {"hyper", "balanced", "hypo"}
        assert "hh_bridge_preset" in inv and "counter_modulation" in inv["hh_bridge_preset"]
        ce = rank_candidate_electrodes(spec, inv["spectral_profile"], top_k=5)
        assert len(ce["top_candidates"]) == min(5, int(row["n_channels"])) and ce["primary_hotspot"] is not None

    # 1b. Single-channel CSV fallback & homeostatic metric edge cases
    t1 = np.arange(0, 6.0, 1.0 / 250.0)
    spec_1ch = extract_uploaded_eeg_spectrum(np.sin(2.0 * np.pi * 10.0 * t1)[None, :], 250.0, ch_names=["Cz"])
    ce_1ch = rank_candidate_electrodes(spec_1ch, {"profile_key": "balanced"}, top_k=5)
    assert len(ce_1ch["top_candidates"]) == 1
    hm_zero = compute_hh_homeostatic_metrics([0.6, 150.0, 9.0, 110.0, -12.0, 0.14], 4, [0.6, 150.0, 9.0, 110.0, -12.0, 0.14], 4)
    assert hm_zero["alignment_pct"] == 100.0
    sg_1ch = build_experimental_stimulation_guide(
        {"i_inj_pa": 80.0, "g_m_fold": 1.6, "g_na_fold": 0.85, "counter_modulation": {"i_inj_pa": 120.0, "g_m_fold": 1.05, "g_na_fold": 1.0}},
        {"profile_key": "hypo"},
        candidate_electrodes=ce_1ch,
    )
    assert sg_1ch["severity_key"] == "moderate" and sg_1ch["hotspot_electrode"] == "Cz"
    assert len(sg_1ch["protocols"]) == 3 and all("10." in p["reference"] for p in sg_1ch["protocols"])

    # 2. Verify manual CSV upload round-trip + Metropolis-Hastings MCMC
    rng = np.random.default_rng(11)
    t = np.arange(0, 10.0, 1.0 / 250.0)
    sig = 15.0 * np.sin(2.0 * np.pi * 10.5 * t) + rng.normal(0.0, 3.5, (4, len(t)))
    csv_bytes = pd.DataFrame(sig.T, columns=["Fp1", "Fp2", "Cz", "Pz"]).to_csv(index=False).encode("utf-8")
    loaded_csv = load_eeg_any(csv_bytes, filename="manual_test.csv", fs_override_hz=250.0)
    spec_csv = extract_uploaded_eeg_spectrum(loaded_csv["data_uv"], loaded_csv["fs_hz"], line_freq_hz=60.0)
    inv_csv = analyze_eeg_neuronai_vs_ncgnet(
        spec_csv["features"], priors, "iTBS_BayK8644", rmt_pct=110.0, run_mcmc_flag=True, n_mcmc=250
    )
    assert np.isfinite(inv_csv["rmse_ncgnet"]) and inv_csv["mcmc_summary"] is not None
    from pharmacological_optimizer import render_pharmacology_figure_png, run_cellgemma_pharmacological_search
    ph_csv = run_cellgemma_pharmacological_search(inv_csv, inv_csv["spectral_profile"], res_dir=ROOT / "results" / "phase2_empirical")
    assert len(ph_csv["top10"]) == 10 and ph_csv["n_combinations_evaluated"] == 129
    assert len(render_pharmacology_figure_png(ph_csv, lang="en")) > 5000

    # 3. Verify Colab notebook JSON schema & compile all code cells
    nb = json.loads((ROOT / "NCG_Net_Explorer.ipynb").read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4 and len(nb["cells"]) >= 6
    for idx, cell in enumerate(nb["cells"]):
        if cell.get("cell_type") == "code":
            compile("".join(cell["source"]), f"<NCG_Net_Explorer_cell_{idx}>", "exec")

    # 4. Verify native Desktop GUI headless self-test
    sys.path.insert(0, str(ROOT))
    import desktop_app
    assert desktop_app.run_headless_self_test() == 0

    # 5. Verify headless Streamlit dashboard in default English & Spanish toggle (0 exceptions / 0 errors)
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(ROOT / "streamlit_app.py"), default_timeout=45)
    at.run()
    assert len(at.exception) == 0 and len(at.error) == 0
    assert any(m.label == "E/I Ratio & Profile" for m in at.metric)
    assert any(m.label == "Homeostatic Alignment" for m in at.metric)
    assert any(len(df.value) == 10 and "Combination" in df.value.columns for df in at.dataframe)
    assert any("Top 10" in btn.label for btn in at.get("download_button"))
    # Test switching Tab 2 bridge mode to counter-modulation
    bridge_radio = next(r for r in at.radio if "Bridge Mode" in r.label)
    bridge_radio.set_value("⚡ Test Rebalancing Counter-Modulation").run()
    assert len(at.exception) == 0 and len(at.error) == 0
    lang_radio = next(r for r in at.radio if "Language" in r.label)
    lang_radio.set_value("Español").run()
    assert len(at.exception) == 0 and len(at.error) == 0
    assert any(m.label == "Razón E/I y Perfil" for m in at.metric)
    assert any(m.label == "Alineación Homeostática" for m in at.metric)
    assert any(len(df.value) == 10 and "Combinación" in df.value.columns for df in at.dataframe)
    assert any("Top 10" in btn.label for btn in at.get("download_button"))

    # 6. Verify NeuronAI-style guided HTTP server & DOCX/CSV/JSON/PNG report exporter
    sys.path.insert(0, str(ROOT / "scripts"))
    import run_ncgnet_server
    assert run_ncgnet_server.run_self_test() == 0


if __name__ == "__main__":
    test_all()
    test_phase2_empirical_artifacts()
    test_interactive_tools_and_eeg_samples()
    print("NCG-Net v1.1.0 full, Phase 2 empirical, & interactive explorer verification PASSED.")
