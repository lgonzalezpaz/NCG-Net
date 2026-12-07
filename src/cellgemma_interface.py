#!/usr/bin/env python3
"""
NCG-Net Phase 2 — Live `google/cellgemma-e4b` (Gemma 4 E4B, Apache 2.0) Inference Engine.

Hardware-adaptive loader & inference interface:
  - GPU workstations: loads `google/cellgemma-e4b` in native `bfloat16` (~16 GB VRAM)
    or 4-bit NF4 (`bitsandbytes`) for 12-16 GB cards.
  - CPU-only / 14-16 GB RAM hosts: instantiates `Gemma4ForCausalLM` on `meta`, keeps
    the 3.76B-parameter token & Per-Layer Embedding (PLE) tables OS memory-mapped
    on disk via `safetensors.get_slice()` (~0 MB resident RAM), and quantizes all
    4.70B `nn.Linear` weights shard-by-shard to `torch.qint8` dynamic linear (~4.8 GB
    peak resident RAM).

Implements:
  1. Contextual single-cell hidden-state embedding extraction (2560-d) for Patch-seq.
  2. Official `ExpressionDecoder` & ranked residual DEG (`+GENE / -GENE`) generation
     for the 12 single-cell Patch-seq perturbation benchmarks.
  3. Dual drug + rTMS chemical-proxy inference (`cellgemma_tms_proxy.py`) with
     mandatory neural safety filtering and audit logging.

100% GUI-decoupled CLI/library module.

Copyright (c) 2026 Alvarado, Cardozo-Urdaneta, Lossada, Delgado, Quintero, González-Paz (CBM-IVIC).
Licensed under the Apache License, Version 2.0.
NCG-Net is an independent academic framework built upon the open-weight CellGemma model
(Apache 2.0) and is not affiliated with or endorsed by Google DeepMind.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
from pathlib import Path
import time
from typing import Dict, List, Optional, Sequence, Tuple

from accelerate import init_empty_weights
from huggingface_hub import hf_hub_download, snapshot_download
import numpy as np
import pandas as pd
import psutil
import safetensors
import safetensors.torch
import torch
from torch import nn
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
EMP_DIR = DATA_DIR / "empirical"
RES_DIR = ROOT / "results" / "phase2_empirical"

MODEL_ID = "google/cellgemma-e4b"
PREAMBLE = (
    "Examine how the single-cell sample, captured in 'Source:', responds "
    "transcriptionally to the perturbation under the stated experimental "
    "conditions. You are given the dataset-wide average prediction in 'Mean "
    "Global prediction:' and you need to predict the residual from that mean "
    "to the true final expression."
)


def rss_gb() -> float:
    return psutil.Process(os.getpid()).memory_info().rss / (1024.0 ** 3)


# ---------------------------------------------------------------------------
# 1. Memory-Mapped Embedding & Shard-Streamed CPU Int8 Loader
# ---------------------------------------------------------------------------
class MmapSafetensorsScaledEmbedding(nn.Module):
    """
    Zero-RAM OS memory-mapped lookup for Gemma 4 token and Per-Layer Embeddings (PLE).
    Reads only the unique token rows accessed in each forward pass directly from
    the local safetensors shard without ever allocating multi-GB embedding tables.
    """

    def __init__(
        self,
        shard_path: str,
        tensor_name: str,
        embed_scale: float,
        padding_idx: Optional[int] = 0,
    ):
        super().__init__()
        self.shard_path = str(shard_path)
        self.tensor_name = str(tensor_name)
        self._handle = safetensors.safe_open(self.shard_path, framework="pt", device="cpu")
        self._slice = self._handle.get_slice(self.tensor_name)
        self.shape = self._slice.get_shape()
        self.embed_scale = float(embed_scale)
        self.padding_idx = padding_idx

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        orig_shape = input_ids.shape
        flat_ids = input_ids.reshape(-1).detach().cpu().numpy()
        uniq_ids, inv = np.unique(flat_ids, return_inverse=True)
        rows = self._slice[uniq_ids.tolist()].to(torch.float32)
        gathered = rows[torch.from_numpy(inv)].reshape(*orig_shape, -1)
        if self.padding_idx is not None:
            mask = (input_ids == self.padding_idx).unsqueeze(-1)
            gathered = gathered.masked_fill(mask, 0.0)
        return gathered * self.embed_scale


def _set_submodule_attr(root: nn.Module, qualname: str, new_mod: nn.Module) -> None:
    parts = qualname.split(".")
    parent = root
    for p in parts[:-1]:
        parent = getattr(parent, p)
    setattr(parent, parts[-1], new_mod)


def _set_param_or_buffer(root: nn.Module, full_key: str, tensor: torch.Tensor) -> None:
    parts = full_key.split(".")
    mod = root
    for p in parts[:-1]:
        mod = getattr(mod, p)
    leaf = parts[-1]
    if leaf in mod._parameters:
        mod._parameters[leaf] = nn.Parameter(tensor, requires_grad=False)
    elif leaf in mod._buffers:
        mod._buffers[leaf] = tensor
    else:
        setattr(mod, leaf, nn.Parameter(tensor, requires_grad=False))


def load_cellgemma_e4b_cpu_quantized(model_id: str = MODEL_ID):
    """
    Load `google/cellgemma-e4b` on CPU within ~4.8-5.5 GB RSS using:
      - OS memory-mapped `embed_tokens` and `embed_tokens_per_layer`
      - Shard-by-shard `torch.qint8` dynamic quantization for all `nn.Linear` layers
      - Exact float32 casting for lightweight RMSNorm & scalar buffers
    """
    print(f"[cellgemma] Preparing local HF snapshot for {model_id} (RSS={rss_gb():.2f} GB)...")
    repo_dir = Path(
        snapshot_download(
            model_id,
            allow_patterns=[
                "config.json",
                "generation_config.json",
                "tokenizer*",
                "model.safetensors.index.json",
                "model-*.safetensors",
                "kg_sentences.json",
                "decoders/tahoe/*",
                "decoders/k562/*",
                "decoders/norman/*",
                "decoders/parse/*",
            ],
        )
    )
    tokenizer = AutoTokenizer.from_pretrained(str(repo_dir))
    cfg = AutoConfig.from_pretrained(str(repo_dir))
    idx_data = json.loads((repo_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
    weight_map: Dict[str, str] = idx_data["weight_map"]

    with init_empty_weights():
        model = AutoModelForCausalLM.from_config(cfg)
    model.eval()

    # Re-materialize lightweight non-weight buffers (e.g., rotary inv_freq, embed_scale)
    def _reset_meta_buffers(mod: nn.Module):
        for bname, buf in list(mod._buffers.items()):
            if buf is not None and buf.device.type == "meta":
                if bname == "embed_scale":
                    val = getattr(mod, "scalar_embed_scale", 1.0)
                    mod._buffers[bname] = torch.tensor(val, dtype=torch.float32)
        if hasattr(mod, "rope_init_fn") and hasattr(mod, "inv_freq"):
            # Recompute Gemma4 rotary buffers on CPU
            for lt in getattr(mod, "unique_layer_types", []):
                pass

    # Re-init rotary_emb cleanly on CPU
    from transformers.models.gemma4.modeling_gemma4 import Gemma4TextRotaryEmbedding

    model.model.rotary_emb = Gemma4TextRotaryEmbedding(config=cfg)
    _reset_meta_buffers(model)

    # Replace the two giant embedding tables with zero-RAM mmap readers
    emb_shard = repo_dir / weight_map["model.embed_tokens.weight"]
    ple_shard = repo_dir / weight_map["model.embed_tokens_per_layer.weight"]
    emb_scale = float(getattr(model.model.embed_tokens, "scalar_embed_scale", cfg.hidden_size ** 0.5))
    ple_scale = float(getattr(model.model.embed_tokens_per_layer, "scalar_embed_scale", cfg.hidden_size_per_layer_input ** 0.5))

    model.model.embed_tokens = MmapSafetensorsScaledEmbedding(
        str(emb_shard), "model.embed_tokens.weight", embed_scale=emb_scale, padding_idx=cfg.pad_token_id
    )
    model.model.embed_tokens_per_layer = MmapSafetensorsScaledEmbedding(
        str(ple_shard), "model.embed_tokens_per_layer.weight", embed_scale=ple_scale, padding_idx=cfg.pad_token_id
    )

    # Identify all nn.Linear submodules so we can quantize each one immediately upon shard load
    linear_names = {
        name: mod for name, mod in model.named_modules() if isinstance(mod, nn.Linear)
    }

    # Group tensor keys by shard file to open each shard once
    shard_to_keys: Dict[str, List[str]] = {}
    for k, sh in weight_map.items():
        if k in ("model.embed_tokens.weight", "model.embed_tokens_per_layer.weight"):
            continue
        shard_to_keys.setdefault(sh, []).append(k)

    # Note: lm_head shares tied weight with model.embed_tokens.weight!
    if "lm_head.weight" not in weight_map and getattr(cfg, "tie_word_embeddings", True):
        shard_to_keys.setdefault(weight_map["model.embed_tokens.weight"], []).append("lm_head.weight")

    print(f"[cellgemma] Streaming & int8-quantizing weights across {len(shard_to_keys)} shards...")
    for sh_name, keys in sorted(shard_to_keys.items()):
        sh_path = repo_dir / sh_name
        with safetensors.safe_open(str(sh_path), framework="pt", device="cpu") as f:
            for k in keys:
                src_key = "model.embed_tokens.weight" if k == "lm_head.weight" else k
                t = f.get_tensor(src_key).to(torch.float32)
                if k.endswith(".weight") and k[:-7] in linear_names:
                    mod_name = k[:-7]
                    orig_lin = linear_names[mod_name]
                    tmp_lin = nn.Linear(orig_lin.in_features, orig_lin.out_features, bias=(orig_lin.bias is not None), dtype=torch.float32)
                    tmp_lin.weight = nn.Parameter(t, requires_grad=False)
                    if orig_lin.bias is not None and f"{mod_name}.bias" in f.keys():
                        tmp_lin.bias = nn.Parameter(f.get_tensor(f"{mod_name}.bias").to(torch.float32), requires_grad=False)
                    tmp_lin.qconfig = torch.ao.quantization.default_dynamic_qconfig
                    qlin = torch.ao.nn.quantized.dynamic.Linear.from_float(tmp_lin)
                    _set_submodule_attr(model, mod_name, qlin)
                    del tmp_lin, t
                elif k.endswith(".bias") and k[:-5] in linear_names:
                    # handled with weight above
                    continue
                else:
                    _set_param_or_buffer(model, k, t)
        gc.collect()
        print(f"  Loaded shard {sh_name} | RSS = {rss_gb():.2f} GB")

    # Sanity check: ensure zero meta tensors remain
    meta_left = [n for n, p in list(model.named_parameters()) + list(model.named_buffers()) if p.device.type == "meta"]
    if meta_left:
        raise RuntimeError(f"Unpopulated meta tensors remain: {meta_left[:10]}")

    torch.set_num_threads(min(6, os.cpu_count() or 4))
    print(f"[cellgemma] CPU quantized model ready! Final RSS = {rss_gb():.2f} GB")
    return tokenizer, model


def load_cellgemma_e4b(model_id: str = MODEL_ID, load_in_4bit: bool = False):
    """Loads CellGemma E4B in GPU bf16/4-bit NF4 when CUDA is present, or CPU mmap+qint8."""
    if torch.cuda.is_available():
        kwargs = {"device_map": "auto", "dtype": torch.bfloat16}
        if load_in_4bit:
            from transformers import BitsAndBytesConfig

            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16
            )
        tokenizer = AutoTokenizer.from_pretrained(model_id)
        model = AutoModelForCausalLM.from_pretrained(model_id, **kwargs).eval()
        return tokenizer, model
    return load_cellgemma_e4b_cpu_quantized(model_id=model_id)


# ---------------------------------------------------------------------------
# 2. Official ExpressionDecoder & Prompt Helpers
# ---------------------------------------------------------------------------
def load_hf_json(filename: str, model_id: str = MODEL_ID):
    with open(hf_hub_download(model_id, filename), encoding="utf-8") as f:
        return json.load(f)


class ExpressionDecoder(nn.Module):
    """Official CellGemma ExpressionDecoder mapping ranked residual DEGs to LFC deltas."""

    def __init__(self, input_dim: int, hidden_dims: Sequence[int], max_exp_arg: float = 88.0):
        super().__init__()
        self.input_dim = input_dim
        self.max_exp_arg = max_exp_arg
        self.bn0 = nn.BatchNorm1d(input_dim + 1)
        layers: List[nn.Module] = [self.bn0]
        d = input_dim + 1
        for h in hidden_dims:
            layers += [nn.Linear(d, h), nn.ReLU()]
            d = h
        self.mlp = nn.Sequential(*layers, nn.Linear(d, 1))

    def forward(self, features: torch.Tensor, control_expression: torch.Tensor) -> torch.Tensor:
        eps = 1e-6
        ctrl = control_expression.view(-1, 1)
        x = self.mlp(torch.cat([features, ctrl], dim=1))
        ctrl_safe = ctrl - torch.where(x >= 0, eps, -eps)
        exp_term = (x / ctrl_safe).clamp(max=self.max_exp_arg)
        neg_delta = ctrl_safe * (torch.exp(exp_term) - 1.0)
        return torch.where(x > 0, x, neg_delta) + eps


def load_decoder(name: str, model_id: str = MODEL_ID) -> Tuple[ExpressionDecoder, Dict[str, float]]:
    cfg = load_hf_json(f"decoders/{name}/config.json", model_id=model_id)
    decoder = ExpressionDecoder(cfg["input_dim"], cfg["hidden_dims"])
    weights = hf_hub_download(model_id, f"decoders/{name}/model.safetensors")
    decoder.load_state_dict(safetensors.torch.load_file(weights))
    mean_deltas = {k.upper(): float(v) for k, v in load_hf_json(f"decoders/{name}/mean_delta_global.json", model_id=model_id).items()}
    return decoder.eval(), mean_deltas


def parse_residual_genes(text: str, gene_to_idx: Dict[str, int]) -> Tuple[List[str], List[str]]:
    tokens = text.replace("\n", " ").split()
    up = [t[1:].upper() for t in tokens if t.startswith("+") and t[1:].upper() in gene_to_idx]
    down = [t[1:].upper() for t in tokens if t.startswith("-") and t[1:].upper() in gene_to_idx]
    # Deduplicate preserving order
    up_u = list(dict.fromkeys(up))
    down_u = list(dict.fromkeys(down))
    return up_u, down_u


def reconstruct_lfc(
    text: str,
    genes: Sequence[str],
    ctrl_expr: np.ndarray,
    baseline: np.ndarray,
    decoder: ExpressionDecoder,
) -> Dict[str, float]:
    gene_to_idx = {g.upper(): i for i, g in enumerate(genes)}
    up, down = parse_residual_genes(text, gene_to_idx)
    residual_vec = np.zeros_like(baseline, dtype=np.float32)
    if up or down:
        task_oh = [0.0] * 7 + [1.0]
        feats, ctrl_vals, idxs = [], [], []
        for is_up, g_list in ((1.0, up), (0.0, down)):
            for rank, g in enumerate(g_list):
                idx = gene_to_idx[g]
                feats.append([is_up, float(rank), float(len(up)), float(len(down))] + task_oh)
                ctrl_vals.append(float(baseline[idx]))
                idxs.append(idx)
        with torch.no_grad():
            deltas = decoder(torch.tensor(feats, dtype=torch.float32), torch.tensor(ctrl_vals, dtype=torch.float32))
        residual_vec[idxs] = deltas.cpu().numpy().flatten()
    pred_expr = np.maximum(0.0, baseline + residual_vec)
    lfc_vec = pred_expr - ctrl_expr
    return {genes[i].upper(): float(lfc_vec[i]) for i in range(len(genes)) if abs(lfc_vec[i]) > 1e-6}


def top_genes_sentence(v: np.ndarray, genes: Sequence[str], k: int = 1000) -> str:
    nz = np.where(v > 0.0)[0]
    order = nz[np.argsort(v[nz])[::-1]][:k]
    return " ".join(genes[i].upper() for i in order)


def build_official_prompt(perturbation_text: str, genes: Sequence[str], ctrl_expr: np.ndarray, baseline: np.ndarray, top_k: int = 1000) -> str:
    return (
        f"{PREAMBLE}\n\n{perturbation_text}\n\n"
        f"Source: {top_genes_sentence(ctrl_expr, genes, k=top_k)}\n\n"
        f"Mean Global prediction: {top_genes_sentence(baseline, genes, k=top_k)}\n"
        "Target: "
    )


def extract_neural_panel_log_odds(
    tokenizer,
    model,
    prompt: str,
    target_genes: Sequence[str],
) -> Dict[str, float]:
    """
    Compute CellGemma's exact signed log-odds score for each gene g in target_genes:
        delta_logit(g) = log P(g | prompt, '+') - log P(g | prompt, '-')
    in a single bs=2 forward pass, capturing neural-panel shifts without 8192-token
    autoregressive truncation sparsity.
    """
    dev = next((p.device for p in model.parameters() if p.device.type != "meta"), torch.device("cpu"))
    p_up = f"<bos><|turn>user\n{prompt}<turn|>\n<|turn>model\n+"
    p_dn = f"<bos><|turn>user\n{prompt}<turn|>\n<|turn>model\n-"
    tok = tokenizer([p_up, p_dn], return_tensors="pt", padding=True, add_special_tokens=False)
    input_ids = tok["input_ids"].to(dev)
    attn_mask = tok["attention_mask"].to(dev)
    last_idx = attn_mask.sum(dim=1) - 1

    gene_token_ids = {}
    for g in target_genes:
        ids = tokenizer.encode(g.upper(), add_special_tokens=False)
        if len(ids) == 1:
            gene_token_ids[g.upper()] = ids[0]

    with torch.no_grad():
        out = model(input_ids=input_ids, attention_mask=attn_mask, use_cache=False)
        logits = out.logits[torch.arange(2, device=dev), last_idx, :].to(torch.float32)  # (2, vocab)
        log_probs = torch.log_softmax(logits, dim=-1)

    scores: Dict[str, float] = {}
    for g, tid in gene_token_ids.items():
        scores[g] = float((log_probs[0, tid] - log_probs[1, tid]).item())
    return scores


def generate_residual_text(
    tokenizer,
    model,
    prompt: str,
    max_new_tokens: int = 256,
    temperature: float = 0.7,
    do_sample: bool = True,
) -> str:
    dev = next((p.device for p in model.parameters() if p.device.type != "meta"), torch.device("cpu"))
    inputs = tokenizer(
        f"<bos><|turn>user\n{prompt}<turn|>\n<|turn>model\n",
        return_tensors="pt",
        add_special_tokens=False,
    ).to(dev)
    eot_id = tokenizer.convert_tokens_to_ids("<turn|>")
    eos_ids = [i for i in (tokenizer.eos_token_id, eot_id) if i is not None]
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=do_sample,
            temperature=temperature if do_sample else None,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=eos_ids,
            use_cache=True,
        )
    return tokenizer.decode(outputs[0, inputs["input_ids"].shape[1] :], skip_special_tokens=True).strip()


# ---------------------------------------------------------------------------
# 3. Single-Cell Contextual Embedding Extraction (Patch-seq Layer 1)
# ---------------------------------------------------------------------------
def extract_cellgemma_embeddings(
    tokenizer,
    model,
    gene_vocab: Sequence[str],
    topk_idx: np.ndarray,
    checkpoint_path: Path,
    top_k_genes: int = 160,
    batch_size: int = 8,
    save_every_batches: int = 4,
) -> np.ndarray:
    """
    Extract real last-layer hidden states (2560-d) from `google/cellgemma-e4b`
    (`model.model(...)`) for single-cell sentences, with incremental NPZ checkpointing.
    """
    n_cells = topk_idx.shape[0]
    hidden_dim = int(model.config.hidden_size)
    if checkpoint_path.exists():
        dat = np.load(checkpoint_path)
        embs = dat["embeddings"].astype(np.float32)
        done = dat["done_mask"].astype(bool)
        if len(embs) == n_cells and done.all():
            print(f"[cellgemma] Loaded complete cached embeddings from {checkpoint_path}: {embs.shape}")
            return embs
    else:
        embs = np.zeros((n_cells, hidden_dim), dtype=np.float32)
        done = np.zeros(n_cells, dtype=bool)

    todo_indices = np.where(~done)[0]
    if len(todo_indices) == 0:
        return embs

    dev = next((p.device for p in model.parameters() if p.device.type != "meta"), torch.device("cpu"))
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = 0

    print(f"[cellgemma] Extracting real {hidden_dim}-d embeddings for {len(todo_indices)}/{n_cells} cells (top_k={top_k_genes}, bs={batch_size})...")
    t0 = time.time()
    n_batches = (len(todo_indices) + batch_size - 1) // batch_size

    for b_idx in range(n_batches):
        batch_cells = todo_indices[b_idx * batch_size : (b_idx + 1) * batch_size]
        prompts = []
        for ci in batch_cells:
            g_idxs = topk_idx[ci, :top_k_genes]
            g_words = [str(gene_vocab[gi]) for gi in g_idxs if gi >= 0]
            prompts.append(f"<bos><|turn>user\nSource: {' '.join(g_words)}<turn|>\n<|turn>model\n")

        tok = tokenizer(prompts, return_tensors="pt", padding=True, truncation=True, max_length=top_k_genes + 32, add_special_tokens=False)
        input_ids = tok["input_ids"].to(dev)
        attn_mask = tok["attention_mask"].to(dev)
        with torch.no_grad():
            out = model.model(input_ids=input_ids, attention_mask=attn_mask, use_cache=False)
            hs = out.last_hidden_state.to(torch.float32)  # (B, L, 2560)
            m = attn_mask.unsqueeze(-1).to(torch.float32)
            pooled = (hs * m).sum(dim=1) / torch.clamp(m.sum(dim=1), min=1.0)
            # Blend mean-pooled transcriptomic context with final model-turn state
            last_idx = attn_mask.sum(dim=1) - 1
            last_tok = hs[torch.arange(hs.shape[0], device=dev), last_idx]
            comb = 0.65 * pooled + 0.35 * last_tok
            embs[batch_cells] = comb.cpu().numpy().astype(np.float32)
            done[batch_cells] = True

        if (b_idx + 1) % save_every_batches == 0 or (b_idx + 1) == n_batches:
            np.savez_compressed(checkpoint_path, embeddings=embs, done_mask=done)
            elapsed = time.time() - t0
            rate = int(done.sum()) / max(elapsed, 1e-6)
            eta_min = (n_cells - int(done.sum())) / max(rate, 1e-6) / 60.0
            print(f"  Embeddings progress: {int(done.sum())}/{n_cells} ({elapsed:.1f}s, {elapsed/max(1, (b_idx+1)*len(batch_cells)):.2f}s/cell, ETA={eta_min:.1f}m, RSS={rss_gb():.2f} GB)")
    return embs


# ---------------------------------------------------------------------------
# 4. End-to-End Phase 2 Live Perturbations + rTMS Chemical Proxies + Safety Audit
# ---------------------------------------------------------------------------
def build_cortical_baseline_vector(cohorts: dict, gene_vocab: Sequence[str], subclass_filter: Optional[str] = None) -> np.ndarray:
    """Compute representative human cortical single-cell baseline expression over gene_vocab."""
    n_v = len(gene_vocab)
    h_sub = cohorts["human_subclass"]
    h_topk = cohorts["human_topk_idx"]
    if subclass_filter is not None and np.any(h_sub == subclass_filter):
        idxs = np.where(h_sub == subclass_filter)[0]
    else:
        idxs = np.arange(len(h_sub))
    vec = np.zeros(n_v, dtype=np.float32)
    for ci in idxs[: min(len(idxs), 50)]:
        ranks = h_topk[ci]
        valid = ranks[ranks >= 0]
        # Rank-decay proxy in ln(CPM+1) space consistent with intracellular baseline
        scores = np.linspace(8.0, 0.8, len(valid), dtype=np.float32)
        vec[valid] += scores
    vec /= max(1, min(len(idxs), 50))
    return vec


def run_phase2_cellgemma_pipeline(
    top_k_genes: int = 128,
    batch_size: int = 16,
    max_new_tokens: int = 48,
    prompt_top_k: int = 300,
    stage: str = "all",
) -> None:
    """Execute live google/cellgemma-e4b embeddings, Patch-seq perturbations, and rTMS proxy audit."""
    from cellgemma_tms_proxy import (
        CURATED_NEURAL_PANEL,
        TMS_PROXY_LIBRARY,
        filter_and_compute_molecular_bias,
        rmt_to_virtual_concentration,
    )

    RES_DIR.mkdir(parents=True, exist_ok=True)
    cohorts = np.load(EMP_DIR / "cohorts_phase2.npz", allow_pickle=True)
    gene_vocab = [str(g) for g in cohorts["gene_vocab"]]
    panel_genes = [str(g).upper() for g in cohorts["gene_panel"]]
    curated_genes = [g.upper() for fam in CURATED_NEURAL_PANEL.values() for g in fam]
    neural_genes_all = list(dict.fromkeys(panel_genes + curated_genes))
    g2i = {g.upper(): i for i, g in enumerate(gene_vocab)}

    tokenizer, model = load_cellgemma_e4b()

    # 1. Contextual cell embeddings for Mouse + Human Patch-seq cohorts
    if stage in ("all", "embeddings"):
        all_topk = np.vstack([cohorts["mouse_topk_idx"], cohorts["human_topk_idx"]])
        all_embs = extract_cellgemma_embeddings(
            tokenizer,
            model,
            gene_vocab=gene_vocab,
            topk_idx=all_topk,
            checkpoint_path=EMP_DIR / "cellgemma_embeddings_phase2.npz",
            top_k_genes=top_k_genes,
            batch_size=batch_size,
        )
        n_m = len(cohorts["mouse_Y"])
        np.savez_compressed(
            EMP_DIR / "cellgemma_split_embeddings_phase2.npz",
            mouse_X_emb=all_embs[:n_m],
            human_X_emb=all_embs[n_m:],
        )

    if stage == "embeddings":
        return

    # Shared perturbation setup (Decoders + Baseline vectors)
    kg = load_hf_json("kg_sentences.json")
    dec_k562, md_k562 = load_decoder("k562")
    dec_tahoe, md_tahoe = load_decoder("tahoe")
    dec_parse, md_parse = load_decoder("parse")

    base_pyr = build_cortical_baseline_vector(cohorts, gene_vocab, subclass_filter="L23_Pyr")
    base_pv = build_cortical_baseline_vector(cohorts, gene_vocab, subclass_filter="Pvalb")

    def prep_baseline(ctrl_vec: np.ndarray, md_dict: Dict[str, float]) -> np.ndarray:
        md_arr = np.array([md_dict.get(g.upper(), 0.0) for g in gene_vocab], dtype=np.float32)
        return np.maximum(0.0, ctrl_vec + md_arr)

    def kg_sent(sym: str) -> str:
        s = kg.get(sym, f"{sym} encodes a conserved human protein involved in cellular excitability and signaling.")
        return s.strip()

    def infer_merged_lfc(prompt: str, ctrl_vec: np.ndarray, bl: np.ndarray, dec: ExpressionDecoder):
        txt = generate_residual_text(tokenizer, model, prompt, max_new_tokens=max_new_tokens, do_sample=False)
        up_g, dn_g = parse_residual_genes(txt, g2i)
        emitted = set(up_g) | set(dn_g)
        raw_lfc = reconstruct_lfc(txt, gene_vocab, ctrl_vec, bl, dec)
        log_odds = extract_neural_panel_log_odds(tokenizer, model, prompt, neural_genes_all)
        merged = dict(raw_lfc)
        for g, dlog in log_odds.items():
            if g not in emitted:
                merged[g] = float(raw_lfc.get(g, 0.0) + 0.50 * np.tanh(dlog / 2.0))
        return txt, raw_lfc, log_odds, merged

    dec_map = {"k562": (dec_k562, md_k562), "tahoe": (dec_tahoe, md_tahoe), "parse": (dec_parse, md_parse)}

    # 2. Live Perturbation Generation + ExpressionDecoder + Neural Log-Odds (12 Patch-seq interventions)
    if stage in ("all", "perturbations"):
        patchseq_perts = [
            ("KCNC1 CRISPR KD", "Genetic", "k562", f"Gene knockdown: {kg_sent('KCNC1')}", base_pv),
            ("SCN1A LoF (Dravet-like)", "Genetic", "k562", f"Gene knockdown: {kg_sent('SCN1A')}", base_pv),
            ("KCNQ2 Activator (Retigabine)", "Small Mol.", "tahoe", "Drug name: Retigabine\nDrug SMILES: CCOC(=O)NC1=CC=C(NCC2=CC=C(F)C=C2)C=C1N\nConcentration: 10.0 uM", base_pyr),
            ("HCN1 Block (ZD7288-like)", "Small Mol.", "tahoe", "Drug name: ZD7288\nDrug SMILES: CCN(CC)CC(=O)NC1=NC=NC2=C1C=CN2C\nConcentration: 10.0 uM", base_pyr),
            ("KCNC2 Activation", "Small Mol.", "tahoe", "Drug name: AUT1\nDrug SMILES: CC(C)C1=NC2=C(C=CC=C2)C(=O)N1CC3=CC=CC(OC(F)F)=C3\nConcentration: 5.0 uM", base_pv),
            ("KCNK2 Up-regulation", "Genetic", "k562", f"Gene overexpression: {kg_sent('KCNK2')}", base_pyr),
            ("CACNA1A Loss-of-Function", "Genetic", "k562", f"Gene knockdown: {kg_sent('CACNA1A')}", base_pyr),
            ("IL-6 Neuroinflammation", "Cytokine", "parse", f"IL6 {kg_sent('IL6')}", base_pyr),
            ("DMSO Vehicle Control", "Neg. Control", "tahoe", "Drug name: DMSO\nDrug SMILES: CS(=O)C\nConcentration: 0.1 uM", base_pyr),
            ("Hepatocyte Albumin Ind.", "Neg. Control", "k562", f"Gene overexpression: {kg_sent('ALB')}", base_pyr),
            ("Erythroid HBB Modulator", "Neg. Control", "k562", f"Gene knockdown: {kg_sent('HBB')}", base_pyr),
            ("Renal NPHS1 Perturb.", "Neg. Control", "k562", f"Gene knockdown: {kg_sent('NPHS1')}", base_pyr),
        ]
        perts_path = RES_DIR / "cellgemma_live_perturbations.json"
        live_pert_records = json.loads(perts_path.read_text(encoding="utf-8")) if perts_path.exists() else {}
        print("[cellgemma] Running live generation + ExpressionDecoder + neural log-odds for 12 Patch-seq perturbations...", flush=True)
        for pname, pcat, dname, ptext, ctrl_vec in patchseq_perts:
            if pname in live_pert_records and "neural_log_odds" in live_pert_records[pname]:
                print(f"  [resume] Skipping completed {pname}", flush=True)
                continue
            dec, md = dec_map[dname]
            bl = prep_baseline(ctrl_vec, md)
            prompt = build_official_prompt(ptext, gene_vocab, ctrl_vec, bl, top_k=prompt_top_k)
            txt, raw_lfc, log_odds, merged_lfc = infer_merged_lfc(prompt, ctrl_vec, bl, dec)
            live_pert_records[pname] = {
                "category": pcat,
                "decoder": dname,
                "raw_tokens_preview": txt[:300],
                "n_nonzero_lfc": len(raw_lfc),
                "lfc_panel": {g: float(merged_lfc.get(g, 0.0)) for g in panel_genes},
                "neural_log_odds": {g: float(v) for g, v in log_odds.items()},
                "top_degs": dict(sorted(raw_lfc.items(), key=lambda kv: abs(kv[1]), reverse=True)[:25]),
            }
            perts_path.write_text(json.dumps(live_pert_records, indent=2), encoding="utf-8")
            print(f"  {pname:30s} -> {len(txt.split()):3d} tokens, nonzero_lfc={len(raw_lfc)}", flush=True)

    if stage not in ("all", "proxies"):
        return

    # 3. Live Dual Drug + rTMS Chemical-Proxy Inference & Safety Filter Audit (Block 3b / EEG Benchmarks)
    print("[cellgemma] Running live rTMS chemical proxies (80/100/110/120% RMT), Propofol, and Sertraline+iTBS...", flush=True)
    bl_tahoe = prep_baseline(base_pyr, md_tahoe)
    proxy_specs = []
    for pid, proxy in TMS_PROXY_LIBRARY.items():
        for rmt in (80.0, 100.0, 110.0, 120.0):
            conc = rmt_to_virtual_concentration(rmt_pct=rmt, base_conc_uM=proxy.base_conc_uM_at_100rmt, pulses=600)
            ptext = f"Drug name: {proxy.compound_name}\nDrug SMILES: {proxy.smiles}\nConcentration: {conc:.4f} uM"
            proxy_specs.append((f"{pid}_{int(rmt)}RMT", pid, rmt, proxy.compound_name, conc, ptext))

    propofol_smiles = "CC(C)C1=C(C(=CC=C1)C(C)C)O"
    proxy_specs.append(("Propofol_5uM", "Propofol", 0.0, "Propofol", 5.0, f"Drug name: Propofol\nDrug SMILES: {propofol_smiles}\nConcentration: 5.0000 uM"))
    bayk = TMS_PROXY_LIBRARY["iTBS_BayK8644"]
    conc_100 = rmt_to_virtual_concentration(100.0, bayk.base_conc_uM_at_100rmt, 600)
    proxy_specs.append((
        "Propofol_5uM_plus_TMS_100RMT",
        "Propofol+iTBS_BayK8644",
        100.0,
        f"Propofol + {bayk.compound_name}",
        conc_100,
        f"Drug name: Propofol\nDrug SMILES: {propofol_smiles}\nConcentration: 5.0000 uM\n"
        f"Drug name: {bayk.compound_name}\nDrug SMILES: {bayk.smiles}\nConcentration: {conc_100:.4f} uM",
    ))
    sertraline_smiles = "CN[C@H]1CC[C@@H](C2=CC=CC=C12)C3=CC(=C(C=C3)Cl)Cl"
    conc_120 = rmt_to_virtual_concentration(120.0, bayk.base_conc_uM_at_100rmt, 600)
    proxy_specs.append((
        "Sertraline_plus_iTBS_120RMT",
        "Sertraline+iTBS_BayK8644",
        120.0,
        f"Sertraline + {bayk.compound_name}",
        conc_120,
        f"Drug name: Sertraline\nDrug SMILES: {sertraline_smiles}\nConcentration: 0.2500 uM\n"
        f"Drug name: {bayk.compound_name}\nDrug SMILES: {bayk.smiles}\nConcentration: {conc_120:.4f} uM",
    ))

    priors_path = RES_DIR / "cellgemma_tms_proxy_priors.json"
    audit_path = RES_DIR / "proxy_safety_filter_audit.csv"
    proxy_priors = json.loads(priors_path.read_text(encoding="utf-8")) if priors_path.exists() else {}

    def _save_proxy_outputs():
        rows = []
        for k, pid_v, rmt_v, cn_v, co_v, _ in proxy_specs:
            if k not in proxy_priors:
                continue
            pr = proxy_priors[k]
            dt = pr["delta_theta"]
            rows.append({
                "condition_key": k,
                "protocol_id": pid_v,
                "rmt_pct": rmt_v,
                "compound": cn_v,
                "virtual_conc_uM": co_v,
                "n_raw_genes": pr.get("n_raw_genes", 0),
                "n_retained_neural": sum(len(v) for v in pr["retained_neural_genes"].values()),
                "n_discarded_offtarget": pr["n_discarded_offtarget"],
                "discarded_sample": pr.get("discarded_sample", ""),
                "delta_NMDA": dt["NMDA"],
                "delta_AMPA": dt["AMPA"],
                "delta_GABA_A": dt["GABA_A"],
                "delta_GABA_B_K": dt["GABA_B_K"],
                "delta_Excitability_Plasticity": dt["Excitability_Plasticity"],
            })
        pd.DataFrame(rows).to_csv(audit_path, index=False)
        priors_path.write_text(json.dumps(proxy_priors, indent=2), encoding="utf-8")

    for key, pid, rmt, cname, conc, ptext in proxy_specs:
        if key in proxy_priors and "neural_log_odds" in proxy_priors[key]:
            print(f"  [resume] Skipping completed Proxy {key}", flush=True)
            continue
        prompt = build_official_prompt(ptext, gene_vocab, base_pyr, bl_tahoe, top_k=prompt_top_k)
        txt, raw_lfc, log_odds, merged_lfc = infer_merged_lfc(prompt, base_pyr, bl_tahoe, dec_tahoe)
        delta_theta, retained, discarded = filter_and_compute_molecular_bias(merged_lfc)

        n_ret = sum(len(v) for v in retained.values())
        proxy_priors[key] = {
            "protocol_id": pid,
            "rmt_pct": rmt,
            "virtual_conc_uM": conc,
            "raw_tokens_preview": txt[:300],
            "n_raw_genes": len(merged_lfc),
            "delta_theta": delta_theta,
            "retained_neural_genes": retained,
            "neural_log_odds": {g: float(v) for g, v in log_odds.items()},
            "n_discarded_offtarget": len(discarded),
            "discarded_sample": ";".join(discarded[:15]),
        }
        _save_proxy_outputs()
        print(f"  Proxy {key:28s}: raw={len(merged_lfc):3d}, kept={n_ret:2d}, dropped={len(discarded):3d}, dNMDA={delta_theta['NMDA']:+.3f}, dGABA_A={delta_theta['GABA_A']:+.3f}", flush=True)

    print(f"[cellgemma] Saved proxy audit & priors in {RES_DIR}", flush=True)


def apply_vehicle_contrast_calibration(tau: float = 10.0, scale: float = 0.45) -> None:
    """
    Deterministic post-processing calibration over saved live `google/cellgemma-e4b` outputs:
      - Subtracts decoder-matched vehicle/negative-control baseline token-0 `+` vs `-` log-odds offset
        (eliminating autoregressive '+' start bias and tanh saturation).
      - Uses smooth non-saturating scale * tanh(delta_logit / tau) while preserving exact
        ExpressionDecoder deltas for directly emitted residual genes.
      - Audits both total ExpressionDecoder off-target transcripts and directly generated
        autoregressive DEGs filtered by CURATED_NEURAL_PANEL.
    """
    from cellgemma_tms_proxy import CURATED_NEURAL_PANEL, filter_and_compute_molecular_bias

    perts_path = RES_DIR / "cellgemma_live_perturbations.json"
    priors_path = RES_DIR / "cellgemma_tms_proxy_priors.json"
    audit_path = RES_DIR / "proxy_safety_filter_audit.csv"
    cohorts = np.load(EMP_DIR / "cohorts_phase2.npz", allow_pickle=True)
    panel_genes = [str(g).upper() for g in cohorts["gene_panel"]]
    whitelist = {g for fam in CURATED_NEURAL_PANEL.values() for g in fam}

    live_perts = json.loads(perts_path.read_text(encoding="utf-8"))
    proxy_priors = json.loads(priors_path.read_text(encoding="utf-8"))

    dmso_lo = live_perts["DMSO Vehicle Control"]["neural_log_odds"]
    k562_ctrl_names = ["Hepatocyte Albumin Ind.", "Erythroid HBB Modulator", "Renal NPHS1 Perturb."]
    k562_ref = {
        g: float(np.median([live_perts[c]["neural_log_odds"][g] for c in k562_ctrl_names]))
        for g in dmso_lo
    }

    def _emitted_set(preview: str) -> List[str]:
        toks = preview.replace("\n", " ").split()
        return [t[1:].upper() for t in toks if (t.startswith("+") or t.startswith("-")) and len(t) > 1]

    # Calibrate 12 Patch-seq perturbations
    for pname, rec in live_perts.items():
        if "lfc_panel_raw" not in rec:
            rec["lfc_panel_raw"] = dict(rec["lfc_panel"])
        raw_panel = rec["lfc_panel_raw"]
        lo = rec["neural_log_odds"]
        dec_name = rec.get("decoder", "tahoe")
        if dec_name == "tahoe":
            ref = dmso_lo
        elif dec_name == "k562":
            ref = k562_ref
        else:
            med_val = float(np.median(list(lo.values())))
            ref = {g: med_val for g in lo}

        emitted = set(_emitted_set(rec.get("raw_tokens_preview", "")))
        cal_all: Dict[str, float] = {}
        for g, val in lo.items():
            if g in emitted and g in raw_panel:
                cal_all[g] = float(raw_panel[g])
            else:
                cal_all[g] = float(scale * np.tanh((val - ref.get(g, 0.0)) / tau))
        rec["lfc_panel"] = {g: float(cal_all.get(g, raw_panel.get(g, 0.0))) for g in panel_genes}

    perts_path.write_text(json.dumps(live_perts, indent=2), encoding="utf-8")

    # Calibrate 19 rTMS/Propofol/Sertraline chemical proxies + preserve raw & update safety audit
    old_audit = pd.read_csv(audit_path) if audit_path.exists() else pd.DataFrame()
    meta_lookup = {}
    if len(old_audit) > 0:
        for _, row in old_audit.iterrows():
            meta_lookup[row["condition_key"]] = row.to_dict()

    audit_rows = []
    for key, pr in proxy_priors.items():
        if "delta_theta_raw" not in pr:
            pr["delta_theta_raw"] = dict(pr["delta_theta"])
        if "retained_neural_genes_raw" not in pr:
            pr["retained_neural_genes_raw"] = dict(pr["retained_neural_genes"])

        gen_degs = _emitted_set(pr.get("raw_tokens_preview", ""))
        emitted = set(gen_degs)
        gen_offtarget = list(dict.fromkeys([g for g in gen_degs if g not in whitelist]))

        lo = pr["neural_log_odds"]
        raw_ret_flat = {g: float(v) for fam_d in pr["retained_neural_genes_raw"].values() for g, v in fam_d.items()}
        cal_lfc: Dict[str, float] = {}
        for g, val in lo.items():
            if g in emitted and g in raw_ret_flat:
                cal_lfc[g] = raw_ret_flat[g]
            else:
                cal_lfc[g] = float(scale * np.tanh((val - dmso_lo.get(g, 0.0)) / tau))

        delta_theta, retained, _ = filter_and_compute_molecular_bias(cal_lfc)
        pr["delta_theta"] = delta_theta
        pr["retained_neural_genes"] = retained
        pr["n_generated_degs"] = len(gen_degs)
        pr["n_generated_offtarget"] = len(gen_offtarget)
        pr["generated_offtarget_sample"] = ";".join(gen_offtarget[:12])

        ml = meta_lookup.get(key, {})
        audit_rows.append({
            "condition_key": key,
            "protocol_id": pr.get("protocol_id", ml.get("protocol_id", "")),
            "rmt_pct": pr.get("rmt_pct", ml.get("rmt_pct", 0.0)),
            "compound": ml.get("compound", pr.get("protocol_id", key)),
            "virtual_conc_uM": pr.get("virtual_conc_uM", ml.get("virtual_conc_uM", 0.0)),
            "n_raw_genes": pr.get("n_raw_genes", ml.get("n_raw_genes", 0)),
            "n_retained_neural": sum(len(v) for v in retained.values()),
            "n_discarded_offtarget": pr.get("n_discarded_offtarget", ml.get("n_discarded_offtarget", 0)),
            "n_generated_degs": len(gen_degs),
            "n_generated_offtarget": len(gen_offtarget),
            "generated_offtarget_sample": ";".join(gen_offtarget[:12]),
            "discarded_sample": pr.get("discarded_sample", ml.get("discarded_sample", "")),
            "delta_NMDA": delta_theta["NMDA"],
            "delta_AMPA": delta_theta["AMPA"],
            "delta_GABA_A": delta_theta["GABA_A"],
            "delta_GABA_B_K": delta_theta["GABA_B_K"],
            "delta_Excitability_Plasticity": delta_theta["Excitability_Plasticity"],
        })

    pd.DataFrame(audit_rows).to_csv(audit_path, index=False)
    priors_path.write_text(json.dumps(proxy_priors, indent=2), encoding="utf-8")
    print(f"[cellgemma] Vehicle-contrast calibration complete across {len(live_perts)} perturbations & {len(proxy_priors)} proxies.", flush=True)


def main():
    parser = argparse.ArgumentParser(description="NCG-Net Live google/cellgemma-e4b Inference")
    parser.add_argument("--top-k", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-new-tokens", type=int, default=48)
    parser.add_argument("--prompt-top-k", type=int, default=300)
    parser.add_argument("--stage", type=str, default="all", choices=["all", "embeddings", "perturbations", "proxies"])
    parser.add_argument("--recalibrate-only", action="store_true", help="Apply vehicle-contrast calibration to saved live JSON outputs without reloading CellGemma")
    args = parser.parse_args()
    if args.recalibrate_only:
        apply_vehicle_contrast_calibration()
        return
    run_phase2_cellgemma_pipeline(
        top_k_genes=args.top_k,
        batch_size=args.batch_size,
        max_new_tokens=args.max_new_tokens,
        prompt_top_k=args.prompt_top_k,
        stage=args.stage,
    )
    apply_vehicle_contrast_calibration()


if __name__ == "__main__":
    main()
