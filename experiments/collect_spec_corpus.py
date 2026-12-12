"""Multi-family GPU corpus acquisition for lossless speculative decoding calibration.

Collects exact draft-top-K logits, aligned target logits, full-vocabulary
log-partition functions, nucleus (top-p=0.9) thresholds/log-partitions, and
greedy argmax alignment across 4 real public prompt domains and 4 open-weight
draft-target LLM pairs.

Designed to run 1 pair per NVIDIA GB300 GPU (all 4 pairs in parallel).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_PAIRS: dict[str, dict[str, str]] = {
    "qwen25": {
        "draft": "Qwen/Qwen2.5-0.5B-Instruct",
        "target": "Qwen/Qwen2.5-14B-Instruct",
        "family": "Qwen2.5",
    },
    "qwen3": {
        "draft": "Qwen/Qwen3-0.6B",
        "target": "Qwen/Qwen3-8B",
        "family": "Qwen3",
    },
    "r1_qwen": {
        "draft": "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B",
        "target": "deepseek-ai/DeepSeek-R1-Distill-Qwen-14B",
        "family": "DeepSeek-R1-Distill",
    },
    "olmo2": {
        "draft": "allenai/OLMo-2-0425-1B-Instruct",
        "target": "allenai/OLMo-2-1124-7B-Instruct",
        "family": "OLMo-2",
    },
}

TEMPS = (0.2, 0.5, 0.7, 1.0)
NUCLEUS_TEMPS = (0.7, 1.0)
NUCLEUS_P = 0.9


def stable_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def build_prompt_bank(n_per_domain: int = 40) -> list[dict[str, Any]]:
    """Build deterministic 4-domain public benchmark prompt bank (4 * n_per_domain)."""
    items: list[dict[str, Any]] = []

    # 1. Math reasoning: openai/gsm8k test
    ds_gsm = load_dataset("openai/gsm8k", "main", split="test")
    gsm_rows = []
    for idx, row in enumerate(ds_gsm):
        q = str(row["question"]).strip()
        if q:
            key = stable_hash(f"gsm8k:{idx}:{q}")
            gsm_rows.append((key, idx, f"Solve the following math problem step by step and give the final numerical answer.\n\n{q}"))
    gsm_rows.sort(key=lambda x: x[0])
    for rank, (h, idx, text) in enumerate(gsm_rows[:n_per_domain]):
        items.append({
            "prompt_id": f"gsm8k_{idx}",
            "domain": "math",
            "source_dataset": "openai/gsm8k:main:test",
            "source_index": idx,
            "hash": h[:16],
            "split": "pilot" if rank < n_per_domain // 4 else "formal",
            "text": text,
        })

    # 2. Scientific QA: allenai/ai2_arc ARC-Challenge test
    ds_arc = load_dataset("allenai/ai2_arc", "ARC-Challenge", split="test")
    arc_rows = []
    for idx, row in enumerate(ds_arc):
        q = str(row["question"]).strip()
        labels = row["choices"]["label"]
        texts = row["choices"]["text"]
        if len(labels) == 4 and len(texts) == 4 and q:
            opts = "\n".join(f"{l}. {t}" for l, t in zip(labels, texts))
            prompt = f"Answer the multiple-choice science question and briefly explain your reasoning.\n\nQuestion: {q}\n{opts}"
            key = stable_hash(f"arc:{idx}:{q}")
            arc_rows.append((key, idx, prompt))
    arc_rows.sort(key=lambda x: x[0])
    for rank, (h, idx, text) in enumerate(arc_rows[:n_per_domain]):
        items.append({
            "prompt_id": f"arc_{idx}",
            "domain": "science_qa",
            "source_dataset": "allenai/ai2_arc:ARC-Challenge:test",
            "source_index": idx,
            "hash": h[:16],
            "split": "pilot" if rank < n_per_domain // 4 else "formal",
            "text": text,
        })

    # 3. Code generation: google-research-datasets/mbpp sanitized test
    ds_mbpp = load_dataset("google-research-datasets/mbpp", "sanitized", split="test")
    mbpp_rows = []
    for idx, row in enumerate(ds_mbpp):
        p = str(row["prompt"]).strip()
        if p:
            prompt = f"Write a clean, well-structured Python function for the following specification and explain edge cases.\n\n{p}"
            key = stable_hash(f"mbpp:{idx}:{p}")
            mbpp_rows.append((key, idx, prompt))
    mbpp_rows.sort(key=lambda x: x[0])
    for rank, (h, idx, text) in enumerate(mbpp_rows[:n_per_domain]):
        items.append({
            "prompt_id": f"mbpp_{idx}",
            "domain": "code",
            "source_dataset": "google-research-datasets/mbpp:sanitized:test",
            "source_index": idx,
            "hash": h[:16],
            "split": "pilot" if rank < n_per_domain // 4 else "formal",
            "text": text,
        })

    # 4. Open-ended instruction: databricks/databricks-dolly-15k train (open_qa / creative / brainstorm)
    ds_dolly = load_dataset("databricks/databricks-dolly-15k", split="train")
    dolly_rows = []
    for idx, row in enumerate(ds_dolly):
        cat = str(row.get("category", ""))
        instr = str(row.get("instruction", "")).strip()
        ctx = str(row.get("context", "")).strip()
        if cat in ("open_qa", "creative_writing", "brainstorming", "general_qa") and not ctx and 30 <= len(instr) <= 280:
            key = stable_hash(f"dolly:{idx}:{instr}")
            dolly_rows.append((key, idx, instr))
    dolly_rows.sort(key=lambda x: x[0])
    for rank, (h, idx, text) in enumerate(dolly_rows[:n_per_domain]):
        items.append({
            "prompt_id": f"dolly_{idx}",
            "domain": "open_ended",
            "source_dataset": "databricks/databricks-dolly-15k:train",
            "source_index": idx,
            "hash": h[:16],
            "split": "pilot" if rank < n_per_domain // 4 else "formal",
            "text": text,
        })

    return items


def format_prompt(tok: Any, text: str, pair_key: str) -> str:
    msgs = [{"role": "user", "content": text}]
    kwargs: dict[str, Any] = {"tokenize": False, "add_generation_prompt": True}
    if pair_key == "qwen3":
        kwargs["enable_thinking"] = False
    try:
        return tok.apply_chat_template(msgs, **kwargs)
    except TypeError:
        kwargs.pop("enable_thinking", None)
        return tok.apply_chat_template(msgs, **kwargs)


@torch.no_grad()
def compute_nucleus_stats(logits_scaled: torch.Tensor, top_p: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Return exact (logit_threshold, logsumexp_of_nucleus) per row in [T, V]."""
    # Sort descending per token; V <= 152k, T <= 128 -> super fast on GB300 GPU!
    sorted_vals, _ = torch.sort(logits_scaled, dim=-1, descending=True)
    lse_full = torch.logsumexp(sorted_vals, dim=-1, keepdim=True)
    probs = torch.exp(sorted_vals - lse_full)
    cdf = torch.cumsum(probs, dim=-1)
    # Standard nucleus mask: keep tokens until cumulative prob >= top_p (always keep rank 0)
    keep = (cdf - probs) < top_p
    keep[:, 0] = True
    # Count kept tokens per row
    kept_counts = keep.sum(dim=-1)  # [T]
    last_idx = (kept_counts - 1).clamp_min(0)
    thresh = sorted_vals.gather(-1, last_idx.unsqueeze(-1)).squeeze(-1)  # [T]
    masked = torch.where(keep, sorted_vals, torch.full_like(sorted_vals, float("-inf")))
    lse_nuc = torch.logsumexp(masked, dim=-1)  # [T]
    return thresh, lse_nuc


@torch.no_grad()
def run_pair(pair_key: str, gpu_id: int, out_dir: Path, prompt_bank: list[dict[str, Any]], max_new_tokens: int, top_k: int) -> None:
    t0 = time.time()
    cfg = MODEL_PAIRS[pair_key]
    device = f"cuda:{gpu_id}"
    torch.cuda.set_device(gpu_id)
    print(f"[{pair_key}] GPU {gpu_id} loading draft={cfg['draft']} target={cfg['target']}", flush=True)

    tok = AutoTokenizer.from_pretrained(cfg["target"])
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    draft = AutoModelForCausalLM.from_pretrained(cfg["draft"], dtype=torch.bfloat16).to(device).eval()
    target = AutoModelForCausalLM.from_pretrained(cfg["target"], dtype=torch.bfloat16).to(device).eval()

    # Record exact local cache snapshot commit hashes if available
    def _rev(model_id: str) -> str:
        hub = Path(os.environ.get("HF_HOME", "")) / "hub" / f"models--{model_id.replace('/', '--')}" / "refs" / "main"
        return hub.read_text().strip() if hub.is_file() else "unknown"

    print(f"[{pair_key}] Loaded in {time.time()-t0:.1f}s; collecting {len(prompt_bank)} prompts...", flush=True)

    d_top_z_list: list[np.ndarray] = []
    t_at_d_z_list: list[np.ndarray] = []
    d_lse_dict: dict[str, list[np.ndarray]] = {f"T{T}": [] for T in TEMPS}
    t_lse_dict: dict[str, list[np.ndarray]] = {f"T{T}": [] for T in TEMPS}
    t_nuc_thresh: dict[str, list[np.ndarray]] = {f"T{T}": [] for T in NUCLEUS_TEMPS}
    t_nuc_lse: dict[str, list[np.ndarray]] = {f"T{T}": [] for T in NUCLEUS_TEMPS}
    t_argmax_rank_list: list[np.ndarray] = []
    t_top1_logit_list: list[np.ndarray] = []
    prompt_idx_list: list[np.ndarray] = []
    pos_idx_list: list[np.ndarray] = []
    prompt_lengths: list[int] = []

    gen_batch = 16
    formatted = [format_prompt(tok, item["text"], pair_key) for item in prompt_bank]

    # Generate trajectories with deterministic seeds per prompt (temperature=0.8, top_p=1.0)
    # Process in small batches or single-prompt to avoid padding artifacts in logits!
    for p_idx, (item, ftxt) in enumerate(zip(prompt_bank, formatted)):
        torch.manual_seed(20261210 + p_idx)
        torch.cuda.manual_seed_all(20261210 + p_idx)
        enc = tok(ftxt, return_tensors="pt")
        input_ids = enc["input_ids"].to(device)
        attn_mask = enc["attention_mask"].to(device)
        plen = input_ids.shape[1]

        out = target.generate(
            input_ids=input_ids,
            attention_mask=attn_mask,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=0.8,
            top_p=1.0,
            pad_token_id=tok.pad_token_id,
        )
        seq = out  # [1, plen + gen_len]
        gen_len = seq.shape[1] - plen
        if gen_len <= 0:
            prompt_lengths.append(0)
            continue
        prompt_lengths.append(int(gen_len))

        t_logits = target(seq).logits[0, plen - 1 : plen - 1 + gen_len].float()
        d_logits = draft(seq).logits[0, plen - 1 : plen - 1 + gen_len].float()
        V = min(t_logits.shape[-1], d_logits.shape[-1])
        t_logits = t_logits[:, :V]
        d_logits = d_logits[:, :V]

        d_vals, d_idx = torch.topk(d_logits, top_k, dim=-1)  # [T, K]
        t_at_d = torch.gather(t_logits, -1, d_idx)  # [T, K]

        t_max_val, t_argmax = t_logits.max(dim=-1)  # [T]
        matches = (d_idx == t_argmax.unsqueeze(-1))  # [T, K]
        hit_any = matches.any(dim=-1)
        hit_pos = matches.float().argmax(dim=-1)
        rank_arr = torch.where(hit_any, hit_pos, torch.full_like(hit_pos, -1)).to(torch.int16)

        d_top_z_list.append(d_vals.to(torch.float16).cpu().numpy())
        t_at_d_z_list.append(t_at_d.to(torch.float16).cpu().numpy())
        t_argmax_rank_list.append(rank_arr.cpu().numpy())
        t_top1_logit_list.append(t_max_val.to(torch.float32).cpu().numpy())
        prompt_idx_list.append(np.full(gen_len, p_idx, dtype=np.int16))
        pos_idx_list.append(np.arange(gen_len, dtype=np.int16))

        for T in TEMPS:
            d_lse_dict[f"T{T}"].append(torch.logsumexp(d_logits / T, dim=-1).cpu().numpy().astype(np.float32))
            t_lse_dict[f"T{T}"].append(torch.logsumexp(t_logits / T, dim=-1).cpu().numpy().astype(np.float32))

        for T in NUCLEUS_TEMPS:
            th, nlse = compute_nucleus_stats(t_logits / T, NUCLEUS_P)
            t_nuc_thresh[f"T{T}"].append(th.cpu().numpy().astype(np.float32))
            t_nuc_lse[f"T{T}"].append(nlse.cpu().numpy().astype(np.float32))

        if (p_idx + 1) % 20 == 0 or (p_idx + 1) == len(prompt_bank):
            print(f"[{pair_key}] {p_idx+1}/{len(prompt_bank)} prompts ({sum(prompt_lengths)} tokens, {time.time()-t0:.1f}s)", flush=True)

    arrays: dict[str, np.ndarray] = {
        "d_top_z": np.concatenate(d_top_z_list, axis=0),
        "t_at_d_z": np.concatenate(t_at_d_z_list, axis=0),
        "t_argmax_rank": np.concatenate(t_argmax_rank_list, axis=0),
        "t_top1_logit": np.concatenate(t_top1_logit_list, axis=0),
        "prompt_idx": np.concatenate(prompt_idx_list, axis=0),
        "pos_idx": np.concatenate(pos_idx_list, axis=0),
    }
    for T in TEMPS:
        arrays[f"d_lse_T{T}"] = np.concatenate(d_lse_dict[f"T{T}"], axis=0)
        arrays[f"t_lse_T{T}"] = np.concatenate(t_lse_dict[f"T{T}"], axis=0)
    for T in NUCLEUS_TEMPS:
        arrays[f"t_nuc90_thresh_T{T}"] = np.concatenate(t_nuc_thresh[f"T{T}"], axis=0)
        arrays[f"t_nuc90_lse_T{T}"] = np.concatenate(t_nuc_lse[f"T{T}"], axis=0)

    out_dir.mkdir(parents=True, exist_ok=True)
    npz_path = out_dir / f"{pair_key}_corpus.npz"
    np.savez_compressed(npz_path, **arrays)

    meta = {
        "pair_key": pair_key,
        "family": cfg["family"],
        "draft_model": cfg["draft"],
        "target_model": cfg["target"],
        "draft_revision": _rev(cfg["draft"]),
        "target_revision": _rev(cfg["target"]),
        "vocab_size": int(V),
        "top_k": top_k,
        "max_new_tokens": max_new_tokens,
        "trajectory_sampling": {"temperature": 0.8, "top_p": 1.0, "seed_base": 20261210},
        "temps": list(TEMPS),
        "nucleus_temps": list(NUCLEUS_TEMPS),
        "nucleus_p": NUCLEUS_P,
        "n_prompts": len(prompt_bank),
        "n_tokens": int(arrays["d_top_z"].shape[0]),
        "prompt_lengths": prompt_lengths,
        "gpu_name": torch.cuda.get_device_name(gpu_id),
        "torch_version": torch.__version__,
        "elapsed_s": round(time.time() - t0, 2),
        "npz_sha256": hashlib.sha256(npz_path.read_bytes()).hexdigest(),
    }
    (out_dir / f"{pair_key}_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"[{pair_key}] DONE! Saved {npz_path} ({arrays['d_top_z'].shape[0]} tokens, {time.time()-t0:.1f}s)", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pair", choices=list(MODEL_PAIRS) + ["build_prompts"], required=True)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--prompts-file", type=Path, required=True)
    ap.add_argument("--n-per-domain", type=int, default=40)
    ap.add_argument("--max-new-tokens", type=int, default=128)
    ap.add_argument("--top-k", type=int, default=64)
    args = ap.parse_args()

    if args.pair == "build_prompts":
        bank = build_prompt_bank(args.n_per_domain)
        args.prompts_file.parent.mkdir(parents=True, exist_ok=True)
        args.prompts_file.write_text(json.dumps(bank, indent=2, ensure_ascii=False) + "\n")
        print(f"Built prompt bank with {len(bank)} prompts -> {args.prompts_file}", flush=True)
        return

    bank = json.loads(args.prompts_file.read_text())
    run_pair(args.pair, args.gpu, args.out_dir, bank, args.max_new_tokens, args.top_k)


if __name__ == "__main__":
    main()
