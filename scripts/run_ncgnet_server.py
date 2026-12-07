#!/usr/bin/env python3
"""
CLI Runner & Automated Headless Self-Test for `ncgnet_app`.

Usage:
    python scripts/run_ncgnet_server.py --host 127.0.0.1 --port 8770
    python scripts/run_ncgnet_server.py --self-test
"""

from __future__ import annotations

import argparse
import base64
import json
from pathlib import Path
import sys
import tempfile
import threading
import urllib.request

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ncgnet_app.server import create_server  # noqa: E402


def _http_get_json(url: str) -> dict:
    with urllib.request.urlopen(url, timeout=15) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _http_post_json(url: str, payload: dict) -> dict:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read().decode("utf-8"))


def run_self_test() -> int:
    with tempfile.TemporaryDirectory() as tmp_dir:
        exp_dir = Path(tmp_dir) / "Informes_NCG_Net"
        srv = create_server(host="127.0.0.1", port=0, exports_dir=exp_dir)
        port = srv.server_address[1]
        base_url = f"http://127.0.0.1:{port}"
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        try:
            health = _http_get_json(f"{base_url}/api/health")
            assert health["status"] == "ok", f"Bad health: {health}"

            cat = _http_get_json(f"{base_url}/api/catalog")
            assert len(cat["samples"]["rows"]) == 6
            assert len(cat["protocols"]) >= 7
            assert len(cat["figures"]) == 7

            # Check HTML root page defaults to English & includes Clear, E/I card, electrodes, benefit KPIs & glossary
            with urllib.request.urlopen(f"{base_url}/", timeout=10) as r_html:
                html_txt = r_html.read().decode("utf-8")
                assert 'lang="en"' in html_txt and "NCG-Net" in html_txt and "stepper" in html_txt
                assert "kpi-card-ei" in html_txt and "kpi-ei-val" in html_txt
                assert "btn-clear-target" in html_txt and "tbl-electrodes" in html_txt
                assert "btn-send-step3" in html_txt and "hh-link-card" in html_txt and "btn-hh-counter" in html_txt
                assert "hh-kpi-align" in html_txt and "hh-kpi-benefit" in html_txt and "hh-glossary" in html_txt
                assert "card-stim-guide" in html_txt and "tbl-stim-guide" in html_txt
                assert "card-pharma-top10" in html_txt and "tbl-pharma-top10" in html_txt
                assert "btn-export-top10-csv" in html_txt and "img-pharma-fig" in html_txt

            with urllib.request.urlopen(f"{base_url}/api/figure/{cat['figures'][0]}", timeout=10) as r_fig:
                assert len(r_fig.read()) > 10_000

            # Test bundled .edf EEG analysis (Hyper-excitable paired propofol+tms)
            res_b = _http_post_json(
                f"{base_url}/api/analyze_eeg",
                {
                    "mode": "bundled",
                    "sample_filename": "ds005620_sub-1016_propofol_tms.edf",
                    "use_paired_base": True,
                    "line_freq_hz": 50.0,
                    "protocol_key": "Propofol_5uM_plus_TMS_100RMT",
                    "rmt_pct": 100.0,
                },
            )
            assert np.isfinite(res_b["rmse_ncgnet"]) and len(res_b["figure_png_b64"]) > 1000
            assert res_b["spectral_profile"]["profile_key"] == "hyper" and res_b["ei_ratio_ncgnet"] > 1.15
            assert len(res_b["candidate_electrodes"]["top_candidates"]) == 5
            sg_hyp = res_b["experimental_stimulation_guide"]
            assert any("cTBS" in p["modality_en"] for p in sg_hyp["protocols"])
            assert any("1 Hz" in p["modality_en"] for p in sg_hyp["protocols"])
            assert any("Cathodal tDCS" in p["modality_en"] for p in sg_hyp["protocols"])
            assert all("10." in p["reference"] for p in sg_hyp["protocols"])
            assert "NOT prospectively validated" in sg_hyp["validation_scope_en"]

            def _assert_pharma(res_obj: dict, expected_profile: str, check_beat: bool = True) -> None:
                ph = res_obj.get("pharmacological_profile", {})
                assert ph["profile_key"] == expected_profile
                assert ph["n_combinations_evaluated"] == 129
                assert len(ph["top10"]) == 10
                assert len(res_obj.get("pharma_figure_png_b64", "")) > 5000
                for r in ph["top10"]:
                    assert r["ci_lo"] <= r["improvement_verified"] <= r["ci_hi"] + 0.15
                    assert 0.0 <= r["cellgemma_coherence_pct"] <= 100.0
                    if expected_profile == "hyper":
                        for k in ("AMPA", "NMDA_2A", "NMDA_2B", "Ca_L_Channel"):
                            assert r["u_values"].get(k, 0.0) <= 0.0, f"Forbidden hyper +exc in {r}"
                        for k in ("GABA_A", "GABA_B_K"):
                            assert r["u_values"].get(k, 0.0) >= 0.0, f"Forbidden hyper -inh in {r}"
                    elif expected_profile == "hypo":
                        for k in ("GABA_A", "GABA_B_K"):
                            assert r["u_values"].get(k, 0.0) <= 0.0, f"Forbidden hypo +inh in {r}"
                        for k in ("AMPA", "NMDA_2A", "NMDA_2B", "Ca_L_Channel"):
                            assert r["u_values"].get(k, 0.0) >= 0.0, f"Forbidden hypo -exc in {r}"
                if check_beat:
                    assert ph["best_combo"]["improvement_verified"] > ph["random_control"]["improvement_verified"]
                    assert ph["p_vs_random"] < 0.05
                    assert ph["best_combo"]["cellgemma_coherence_pct"] >= 50.0

            _assert_pharma(res_b, "hyper", check_beat=True)

            # Test Hypo-excitable (paired propofol_sed2) & Balanced (unpaired awake_rest) profiles
            res_hypo = _http_post_json(
                f"{base_url}/api/analyze_eeg",
                {
                    "mode": "bundled",
                    "sample_filename": "ds005620_sub-1016_propofol_sed2.edf",
                    "use_paired_base": True,
                    "line_freq_hz": 50.0,
                    "protocol_key": "Propofol_5uM",
                    "rmt_pct": 0.0,
                },
            )
            assert res_hypo["spectral_profile"]["profile_key"] == "hypo" and res_hypo["ei_ratio_ncgnet"] < 0.85
            assert res_hypo["candidate_electrodes"]["primary_hotspot"]["electrode"] in {"Fp1", "Fp2", "F7", "F8", "F3", "F4", "Fz"}
            sg_lo = res_hypo["experimental_stimulation_guide"]
            assert any("iTBS" in p["modality_en"] for p in sg_lo["protocols"])
            assert any("10 Hz" in p["modality_en"] for p in sg_lo["protocols"])
            assert any("Anodal tDCS" in p["modality_en"] for p in sg_lo["protocols"])
            assert all("10." in p["reference"] for p in sg_lo["protocols"])
            _assert_pharma(res_hypo, "hypo", check_beat=True)

            res_bal = _http_post_json(
                f"{base_url}/api/analyze_eeg",
                {
                    "mode": "bundled",
                    "sample_filename": "ds005620_sub-1016_awake_rest.edf",
                    "use_paired_base": False,
                    "line_freq_hz": 50.0,
                    "protocol_key": "Propofol_5uM",
                    "rmt_pct": 0.0,
                },
            )
            assert res_bal["spectral_profile"]["profile_key"] == "balanced"
            assert any("Sham" in p["modality_en"] for p in res_bal["experimental_stimulation_guide"]["protocols"])
            _assert_pharma(res_bal, "balanced", check_beat=False)
            assert res_bal["pharmacological_profile"]["is_already_balanced"] is True

            # Test uploaded .csv EEG analysis
            rng = np.random.default_rng(19)
            t = np.arange(0, 8.0, 1.0 / 250.0)
            sig = 16.0 * np.sin(2.0 * np.pi * 10.0 * t) + rng.normal(0.0, 3.0, (4, len(t)))
            csv_bytes = pd.DataFrame(sig.T, columns=["Fp1", "Fp2", "Cz", "Pz"]).to_csv(index=False).encode("utf-8")
            res_u = _http_post_json(
                f"{base_url}/api/analyze_eeg",
                {
                    "mode": "upload",
                    "filename": "selftest_manual.csv",
                    "file_b64": base64.b64encode(csv_bytes).decode("ascii"),
                    "line_freq_hz": 60.0,
                    "fs_fallback_hz": 250.0,
                    "protocol_key": "iTBS_BayK8644",
                    "rmt_pct": 110.0,
                },
            )
            assert np.isfinite(res_u["rmse_ncgnet"]) and res_u["n_channels"] == 4

            # Test HH+Ca simulation directly and via Step 2 -> Step 3 bridge & counter-modulation
            res_hh = _http_post_json(
                f"{base_url}/api/simulate_hh",
                {"archetype_key": "pvalb", "i_inj_pa": 140.0},
            )
            assert len(res_hh["traits"]) == 6 and len(res_hh["figure_png_b64"]) > 1000
            assert "basal" in res_hh["traits"][0] and "delta" in res_hh["traits"][0]

            bp_hypo = res_hypo["hh_bridge_preset"]
            assert bp_hypo["g_m_fold"] > 1.2 and bp_hypo["i_inj_pa"] < 100.0
            hh_hypo = _http_post_json(f"{base_url}/api/simulate_hh", {**bp_hypo, "eeg_ref_preset": bp_hypo})
            assert hh_hypo["spikes_mod"] < hh_hypo["spikes_basal"]
            assert hh_hypo["homeostatic_metrics"]["alignment_pct"] < 82.0
            hh_recover = _http_post_json(
                f"{base_url}/api/simulate_hh",
                {**bp_hypo["counter_modulation"], "eeg_ref_preset": bp_hypo},
            )
            assert hh_recover["spikes_mod"] > 0
            assert hh_recover["homeostatic_metrics"]["recovery_benefit_pct"] > 55.0
            assert 78.0 <= hh_recover["homeostatic_metrics"]["alignment_pct"] < 98.0

            # Also verify UNPAIRED single-EEG Hypo-excitable case integrates 1/f chi (no 0% benefit / 100% fake snap)
            res_hypo_unp = _http_post_json(
                f"{base_url}/api/analyze_eeg",
                {
                    "mode": "bundled",
                    "sample_filename": "ds005620_sub-1016_propofol_sed2.edf",
                    "use_paired_base": False,
                    "line_freq_hz": 50.0,
                    "protocol_key": "Propofol_5uM",
                    "rmt_pct": 0.0,
                },
            )
            bp_hypo_u = res_hypo_unp["hh_bridge_preset"]
            _assert_pharma(res_hypo_unp, "hypo", check_beat=True)
            hh_hypo_u = _http_post_json(f"{base_url}/api/simulate_hh", {**bp_hypo_u, "eeg_ref_preset": bp_hypo_u})
            assert hh_hypo_u["homeostatic_metrics"]["alignment_pct"] < 82.0
            hh_hypo_u_rec = _http_post_json(
                f"{base_url}/api/simulate_hh",
                {**bp_hypo_u["counter_modulation"], "eeg_ref_preset": bp_hypo_u},
            )
            assert hh_hypo_u_rec["spikes_mod"] > 0
            assert hh_hypo_u_rec["homeostatic_metrics"]["recovery_benefit_pct"] > 55.0
            assert 78.0 <= hh_hypo_u_rec["homeostatic_metrics"]["alignment_pct"] < 98.0

            bp_hyper = res_b["hh_bridge_preset"]
            hh_hyper = _http_post_json(f"{base_url}/api/simulate_hh", {**bp_hyper, "eeg_ref_preset": bp_hyper})
            assert hh_hyper["homeostatic_metrics"]["alignment_pct"] < 82.0
            hh_hyper_rec = _http_post_json(
                f"{base_url}/api/simulate_hh",
                {**bp_hyper["counter_modulation"], "eeg_ref_preset": bp_hyper},
            )
            assert hh_hyper_rec["homeostatic_metrics"]["recovery_benefit_pct"] > 55.0
            assert 78.0 <= hh_hyper_rec["homeostatic_metrics"]["alignment_pct"] < 98.0

            # Test default English report export (NCG_Net_Report_*.docx) & Spanish toggle (NCG_Net_Informe_*.docx)
            exp_en = _http_post_json(f"{base_url}/api/export_report", {})
            assert any(f["filename"].startswith("NCG_Net_Report_") for f in exp_en["files"]), exp_en["files"]
            exp_es = _http_post_json(f"{base_url}/api/export_report", {"lang": "es"})
            assert any(f["filename"].startswith("NCG_Net_Informe_") for f in exp_es["files"]), exp_es["files"]
            saved_kinds = {f["kind"] for f in exp_en["files"]}
            assert {"CSV", "JSON", "PNG", "TOP10_CSV", "PHARMA_PNG"}.issubset(saved_kinds)
            assert "DOCX" in saved_kinds or "HTML" in saved_kinds
            for f in exp_en["files"] + exp_es["files"]:
                assert Path(f["path"]).exists() and Path(f["path"]).stat().st_size > 100

            print(
                f"NCGNET SERVER SELF-TEST OK: port={port}, bundled_rmse={res_b['rmse_ncgnet']:.4f}, "
                f"upload_rmse={res_u['rmse_ncgnet']:.4f}, exports={sorted(saved_kinds)}"
            )
            return 0
        finally:
            srv.shutdown()
            srv.server_close()


def main() -> int:
    parser = argparse.ArgumentParser(description="NCG-Net v1.1.0 Guided Offline Desktop Server")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8770)
    parser.add_argument("--exports-dir", type=Path, default=None)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()

    if args.self_test:
        return run_self_test()

    srv = create_server(host=args.host, port=args.port, exports_dir=args.exports_dir)
    print(f"[ncgnet_app] Server active at http://{args.host}:{args.port} (Ctrl+C to stop)", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.shutdown()
        srv.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
