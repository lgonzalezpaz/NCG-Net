#!/usr/bin/env python3
"""
NCG-Net / NeuronAI — CellGemma E4B rTMS Chemical-Proxy Inference & Safety-Filtered E/I Bridge.

Implements:
1. Verified PubChem/ChEBI chemical proxy dictionary for rTMS/EMT protocols
   (10-20 Hz / iTBS LTP-like vs. 1 Hz / cTBS LTD-like).
2. Virtual dose calibration mapping rTMS intensity (% RMT & pulse count) -> Concentration (uM).
3. Structured dual-perturbation prompt formatter & inference wrapper for `google/cellgemma-e4b`
   (Apache License 2.0, Google DeepMind).
4. Curated neural safety filter (E/I receptors, ion channels, plasticity genes) that strips
   non-neural hepatic/metabolic off-target transcripts from proxy molecules.
5. Bounded molecular E/I bias operator:
       Delta_theta_k = tanh(sum_{i in k} w_i * LFC_i)

Copyright (c) 2026 Alvarado, Cardozo-Urdaneta, Lossada, Delgado, Quintero, González-Paz (CBM-IVIC).
Licensed under the Apache License, Version 2.0.
NCG-Net / NeuronAI is an independent academic framework built upon the open-weight CellGemma model
(Apache 2.0) and is not affiliated with or endorsed by Google DeepMind.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Dict, List, Mapping, Optional, Sequence, Tuple


# ---------------------------------------------------------------------------
# 1. Verified rTMS / EMT Chemical Proxy Dictionary (PubChem / ChEBI)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class TMSProxyCompound:
    protocol_id: str
    protocol_label: str
    physiological_effect: str
    compound_name: str
    pubchem_cid: int
    cas_rn: str
    smiles: str
    molecular_cascade: str
    base_conc_uM_at_100rmt: float


TMS_PROXY_LIBRARY: Dict[str, TMSProxyCompound] = {
    "iTBS_BayK8644": TMSProxyCompound(
        protocol_id="iTBS_BayK8644",
        protocol_label="rTMS High-Frequency (10-20 Hz) / iTBS",
        physiological_effect="Excitatory (LTP-like)",
        compound_name="Bay K 8644",
        pubchem_cid=2303,
        cas_rn="71145-03-4",
        smiles="COC(=O)C1=C(C)NC(C)=C(C1C1=CC=CC=C1C(F)(F)F)[N+]([O-])=O",
        molecular_cascade="L-type Ca2+ influx -> CaMKII/CREB phosphorylation -> BDNF, Arc, c-Fos transcription",
        base_conc_uM_at_100rmt=1.0,
    ),
    "iTBS_Forskolin": TMSProxyCompound(
        protocol_id="iTBS_Forskolin",
        protocol_label="rTMS High-Frequency (10-20 Hz) / iTBS (cAMP/CREB)",
        physiological_effect="Excitatory (LTP-like)",
        compound_name="Forskolin",
        pubchem_cid=47936,
        cas_rn="66575-29-9",
        smiles="CC(=O)O[C@H]1[C@@H](O)[C@H]2C(C)(C)CC[C@H](O)[C@]2(C)[C@@]2(O)C(=O)C[C@@](C)(O[C@]12C)C=C",
        molecular_cascade="Adenylyl cyclase activation -> cAMP/PKA/CREB -> LTP gene program (BDNF, NTRK2)",
        base_conc_uM_at_100rmt=2.0,
    ),
    "cTBS_Nifedipine": TMSProxyCompound(
        protocol_id="cTBS_Nifedipine",
        protocol_label="rTMS Low-Frequency (1 Hz) / cTBS",
        physiological_effect="Inhibitory (LTD-like)",
        compound_name="Nifedipine",
        pubchem_cid=4485,
        cas_rn="21829-25-4",
        smiles="COC(=O)C1=C(C)NC(C)=C(C1C1=CC=CC=C1[N+]([O-])=O)C(=O)OC",
        molecular_cascade="L-type Ca2+ blockade -> calcineurin activation -> AMPA receptor internalization",
        base_conc_uM_at_100rmt=1.0,
    ),
    "cTBS_Mibefradil": TMSProxyCompound(
        protocol_id="cTBS_Mibefradil",
        protocol_label="rTMS Low-Frequency (1 Hz) / cTBS (T/L-type Ca2+)",
        physiological_effect="Inhibitory (LTD-like)",
        compound_name="Mibefradil",
        pubchem_cid=60663,
        cas_rn="116644-53-2",
        smiles="CC(C)[C@H]1C2=C(CC[C@@]1(CCN(C)CCCC3=NC4=CC=CC=C4N3)OC(=O)COC)C=C(C=C2)F",
        molecular_cascade="T/L-type Ca2+ blockade -> low-Ca2+ phosphatase cascade -> LTD & reduced E/I gain",
        base_conc_uM_at_100rmt=1.0,
    ),
}


# ---------------------------------------------------------------------------
# 2. Curated Safety-Filtered Neural E/I & Plasticity Gene Panel
# ---------------------------------------------------------------------------
# Each entry maps receptor/channel family -> {GENE: mechanistic weight w_i}.
# Any transcript NOT in this curated neural whitelist (e.g., hepatic CYP450,
# albumin, renal, vascular smooth-muscle off-target genes) is discarded.

CURATED_NEURAL_PANEL: Dict[str, Dict[str, float]] = {
    "NMDA": {
        "GRIN1": 0.35,
        "GRIN2A": 0.35,
        "GRIN2B": 0.30,
    },
    "AMPA": {
        "GRIA1": 0.45,
        "GRIA2": 0.35,
        "GRIA3": 0.20,
    },
    "GABA_A": {
        "GABRA1": 0.35,
        "GABRA2": 0.25,
        "GABRB2": 0.25,
        "GABRG2": 0.15,
    },
    "GABA_B_K": {
        "GABBR1": 0.30,
        "GABBR2": 0.20,
        "KCNQ2": 0.25,
        "KCND2": 0.25,
    },
    "Excitability_Plasticity": {
        "CACNA1C": 0.22,
        "SCN1A": 0.22,
        "KCNC1": 0.16,
        "BDNF": 0.20,
        "NTRK2": 0.12,
        "ARC": 0.08,
    },
}

OFF_TARGET_PREFIXES: Tuple[str, ...] = ("CYP", "UGT", "SULT", "ALB", "APOA", "HBB", "NPHS", "MYH11")


def rmt_to_virtual_concentration(
    rmt_pct: float,
    base_conc_uM: float = 1.0,
    pulses: int = 600,
    ref_pulses: int = 600,
) -> float:
    """
    Calibrate rTMS stimulation intensity (% Resting Motor Threshold) and pulse dose
    into CellGemma's numeric `Concentration:` input (in uM) using a smooth log-linear
    dose-response mapping anchored at 100% RMT and 600 pulses (standard iTBS/cTBS).
    """
    if rmt_pct <= 0 or pulses <= 0:
        raise ValueError("rmt_pct and pulses must be strictly positive.")
    intensity_factor = math.exp(0.035 * (rmt_pct - 100.0))
    pulse_factor = (pulses / float(ref_pulses)) ** 0.5
    return round(base_conc_uM * intensity_factor * pulse_factor, 4)


def build_cellgemma_dual_prompt(
    cell_sentence_genes: Sequence[str],
    drug_name: str,
    drug_smiles: str,
    drug_conc_uM: float,
    tms_protocol_id: str,
    rmt_pct: float = 120.0,
    pulses: int = 600,
    cell_type_label: str = "Human cortical layer 5 pyramidal neuron",
    max_genes: int = 1000,
) -> Tuple[str, float]:
    """
    Format a structured dual-perturbation input (real patient psychotropic drug +
    rTMS chemical proxy) for `google/cellgemma-e4b` inference.
    """
    if tms_protocol_id not in TMS_PROXY_LIBRARY:
        raise KeyError(f"Unknown tms_protocol_id '{tms_protocol_id}'. Valid: {list(TMS_PROXY_LIBRARY)}")
    proxy = TMS_PROXY_LIBRARY[tms_protocol_id]
    proxy_conc = rmt_to_virtual_concentration(
        rmt_pct=rmt_pct,
        base_conc_uM=proxy.base_conc_uM_at_100rmt,
        pulses=pulses,
    )
    cell_sentence = " ".join(cell_sentence_genes[:max_genes])
    prompt = (
        f"Cell Type: {cell_type_label}\n"
        f"Cell Sentence: {cell_sentence}\n"
        f"Perturbation 1 (Drug): {drug_name}\n"
        f"SMILES 1: {drug_smiles}\n"
        f"Concentration 1: {drug_conc_uM:.4f} uM\n"
        f"Perturbation 2 (rTMS Proxy - {proxy.protocol_label}): {proxy.compound_name}\n"
        f"SMILES 2: {proxy.smiles}\n"
        f"Concentration 2: {proxy_conc:.4f} uM\n"
        f"Task: Predict ranked residual differentially expressed genes (+GENE / -GENE)."
    )
    return prompt, proxy_conc


def filter_and_compute_molecular_bias(
    raw_lfc: Mapping[str, float],
    panel: Mapping[str, Mapping[str, float]] = CURATED_NEURAL_PANEL,
) -> Tuple[Dict[str, float], Dict[str, Dict[str, float]], List[str]]:
    """
    Safety-filter CellGemma ExpressionDecoder LFC outputs to curated neural E/I and
    plasticity genes, discarding off-target chemical/metabolic transcripts, and compute
    bounded directional priors:
        Delta_theta_k = tanh(sum_{i in k} w_i * LFC_i)

    Returns:
        delta_theta: dict mapping family -> bounded directional bias in (-1, +1)
        retained_genes: dict mapping family -> {gene: lfc}
        discarded_genes: list of filtered-out off-target gene symbols
    """
    whitelist = {g for fam in panel.values() for g in fam}
    discarded = sorted([g for g in raw_lfc if g not in whitelist])

    delta_theta: Dict[str, float] = {}
    retained: Dict[str, Dict[str, float]] = {}
    for family, gene_weights in panel.items():
        weighted_sum = 0.0
        fam_genes: Dict[str, float] = {}
        for gene, w_i in gene_weights.items():
            if gene in raw_lfc:
                val = float(raw_lfc[gene])
                fam_genes[gene] = val
                weighted_sum += w_i * val
        delta_theta[family] = math.tanh(weighted_sum)
        retained[family] = fam_genes

    return delta_theta, retained, discarded


def run_cellgemma_inference_gpu(
    prompt: str,
    model_id: str = "google/cellgemma-e4b",
    load_in_4bit: bool = False,
    max_new_tokens: int = 256,
) -> str:
    """
    Execute live inference on `google/cellgemma-e4b` (Apache 2.0) on a local GPU
    (~16 GB VRAM in bfloat16, or 4-bit NF4 via bitsandbytes on 12-16 GB cards).
    """
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    kwargs = {"device_map": "auto", "torch_dtype": torch.bfloat16}
    if load_in_4bit:
        from transformers import BitsAndBytesConfig
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id, **kwargs)
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        outputs = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    return tokenizer.decode(outputs[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)


if __name__ == "__main__":
    # Offline smoke demonstration verifying SMILES, dose calibration, safety filter, and tanh bias
    sample_sentence = ["CAMK2A", "GRIN1", "GRIN2B", "GRIA1", "GRIA2", "GABRA1", "GABRB2", "BDNF", "NTRK2", "CACNA1C"]
    prompt_itbs, conc_itbs = build_cellgemma_dual_prompt(
        cell_sentence_genes=sample_sentence,
        drug_name="Sertraline (SSRI)",
        drug_smiles="CN[C@H]1CC[C@@H](C2=CC=CC=C12)C3=CC(=C(C=C3)Cl)Cl",
        drug_conc_uM=0.25,
        tms_protocol_id="iTBS_BayK8644",
        rmt_pct=120.0,
        pulses=600,
    )
    print(f"Calibrated iTBS 120% RMT virtual concentration: {conc_itbs} uM")
    # Simulated ExpressionDecoder LFC output including off-target hepatic genes to verify safety filter
    mock_lfc = {
        "GRIN1": 0.42, "GRIN2A": 0.35, "GRIN2B": 0.58,
        "GRIA1": 0.50, "GRIA2": 0.30,
        "GABRA1": -0.22, "GABRB2": -0.18,
        "GABBR1": -0.10, "KCNQ2": -0.25,
        "CACNA1C": 0.45, "BDNF": 0.95, "NTRK2": 0.60, "ARC": 1.10,
        # Off-target chemical transcripts (must be discarded)
        "CYP3A4": 2.40, "ALB": 1.15, "UGT1A1": 1.80,
    }
    dtheta, kept, dropped = filter_and_compute_molecular_bias(mock_lfc)
    print("Bounded molecular E/I bias (Delta_theta):", {k: round(v, 4) for k, v in dtheta.items()})
    print("Safety-discarded off-target genes:", dropped)
