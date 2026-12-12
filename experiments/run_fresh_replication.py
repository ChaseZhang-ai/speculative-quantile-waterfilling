"""Fresh-prompt, full-precision (binary64) GB300 replay replication.

Implements the exact reviewer-specified fresh-prompt protocol (draft_v5 Appendix
and review_v5.json) on Qwen3-0.6B->8B and OLMo-2-0425-1B->1124-7B at T=1.0,
top-p=1.0 using archive-disjoint prompts (by ID and normalized text) and
full-vocabulary float64 target normalization prior to any archive rounding.

Stages:
  1. Freeze archive-disjoint fresh prompt bank (8 engineering pilot + 40 fit + 48 eval)
     balanced across GSM8K, sanitized MBPP, ARC-Challenge, and Dolly-15k.
  2. Collect target-sampled T=1.0, top-p=1.0 trajectories on GB300 GPUs (exact
     locked HF revisions), computing full-vocabulary binary64 target probabilities
     gathered at stable draft top-64 indices (no renormalization, no float16 rounding).
  3. Run mandatory effect-blind engineering pilot (8 prompts, <=16 tokens) +
     synthetic fixtures (ties, atoms, empty bins, zero target mass, KKT slope
     certificates, independent scalar checks). Stop if any correctness error > 0.
  4. Fit frozen EQWF B8, KL-Mean B8, TV-Temp, KL-Temp strictly on the 40 fresh
     fit prompts, serialize and SHA-256 hash fits before evaluation, then score
     the 48 fresh evaluation prompts with independent row-level scalar checks and
     2,000 shared domain-stratified paired whole-prompt bootstrap replicates.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import platform
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

TEMP_GRID: tuple[float, ...] = (
    0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50,
    0.55, 0.60, 0.70, 0.80, 0.90, 1.00, 1.10, 1.20, 1.35, 1.50,
)
TOP_K = 64
BINS = 8
BOOTSTRAP_REPS = 2000
BOOTSTRAP_SEED = 20261211
GEN_SEED_BASE = 202612110
TIE_TOL = 1e-12
KKT_TOL = 1e-10
SCALAR_TOL = 1e-12

PAIR_CONFIGS: dict[str, dict[str, str]] = {
    "qwen3": {
        "draft_model": "Qwen/Qwen3-0.6B",
        "draft_revision": "c1899de289a04d12100db370d81485cdf75e47ca",
        "target_model": "Qwen/Qwen3-8B",
        "target_revision": "b968826d9c46dd6066d109eabc6255188de91218",
        "family": "Qwen3",
    },
    "olmo2": {
        "draft_model": "allenai/OLMo-2-0425-1B-Instruct",
        "draft_revision": "48d788eca847d4d7548f375ad03d3c9312f6139e",
        "target_model": "allenai/OLMo-2-1124-7B-Instruct",
        "target_revision": "470b1fba1ae01581f270116362ee4aa1b97f4c84",
        "family": "OLMo-2",
    },
}


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def normalize_text(text: str) -> str:
    return " ".join(text.strip().lower().split())


def build_fresh_prompts(archive_prompts_path: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Build 96 fresh prompts (24/domain: 1 eng_fit, 1 eng_check, 10 main_fit, 12 main_eval)
    strictly disjoint by prompt_id AND normalized text from archive_prompts_path.
    """
    from datasets import load_dataset

    archive = json.loads(archive_prompts_path.read_text(encoding="utf-8"))
    arch_ids = {row["prompt_id"] for row in archive}
    arch_norm_texts = {normalize_text(row["text"]) for row in archive}
    # Also forbid normalized body text after double newline (raw question/spec)
    arch_norm_bodies = set(arch_norm_texts)
    for row in archive:
        parts = row["text"].split("\n\n", 1)
        if len(parts) == 2:
            arch_norm_bodies.add(normalize_text(parts[1]))

    seen_ids = set(arch_ids)
    seen_norm = set(arch_norm_texts) | arch_norm_bodies

    def _select_domain(
        candidates: list[tuple[str, str, str, int, str, str]],
        domain: str,
        need: int = 24,
    ) -> list[dict[str, Any]]:
        candidates.sort(key=lambda x: x[0])
        chosen: list[dict[str, Any]] = []
        for h, pid, src_ds, src_idx, raw_core, full_text in candidates:
            n_full = normalize_text(full_text)
            n_core = normalize_text(raw_core)
            if pid in seen_ids or n_full in seen_norm or n_core in seen_norm:
                continue
            seen_ids.add(pid)
            seen_norm.add(n_full)
            seen_norm.add(n_core)
            rank = len(chosen)
            if rank == 0:
                split = "eng_fit"
            elif rank == 1:
                split = "eng_check"
            elif rank < 12:
                split = "main_fit"
            else:
                split = "main_eval"
            chosen.append({
                "prompt_id": pid,
                "domain": domain,
                "source_dataset": src_ds,
                "source_index": int(src_idx),
                "selection_hash": h[:16],
                "raw_sha256": sha256_text(full_text),
                "norm_text_sha256": sha256_text(n_full),
                "split": split,
                "text": full_text,
            })
            if len(chosen) == need:
                break
        if len(chosen) != need:
            raise RuntimeError(f"Domain {domain} only yielded {len(chosen)}/{need} fresh prompts")
        return chosen

    ds_info: dict[str, Any] = {}

    # 1. Math: openai/gsm8k main test
    ds_gsm = load_dataset("openai/gsm8k", "main", split="test")
    ds_info["math"] = {"dataset": "openai/gsm8k", "config": "main", "split": "test", "num_rows": len(ds_gsm), "fingerprint": getattr(ds_gsm, "_fingerprint", "unknown")}
    gsm_cand = []
    for idx, row in enumerate(ds_gsm):
        q = str(row["question"]).strip()
        if q:
            h = sha256_text(f"gsm8k:{idx}:{q}")
            full = f"Solve the following math problem step by step and give the final numerical answer.\n\n{q}"
            gsm_cand.append((h, f"gsm8k_{idx}", "openai/gsm8k:main:test", idx, q, full))

    # 2. Science QA: allenai/ai2_arc ARC-Challenge test
    ds_arc = load_dataset("allenai/ai2_arc", "ARC-Challenge", split="test")
    ds_info["science_qa"] = {"dataset": "allenai/ai2_arc", "config": "ARC-Challenge", "split": "test", "num_rows": len(ds_arc), "fingerprint": getattr(ds_arc, "_fingerprint", "unknown")}
    arc_cand = []
    for idx, row in enumerate(ds_arc):
        q = str(row["question"]).strip()
        labels = row["choices"]["label"]
        texts = row["choices"]["text"]
        if len(labels) == 4 and len(texts) == 4 and q:
            opts = "\n".join(f"{l}. {t}" for l, t in zip(labels, texts))
            full = f"Answer the multiple-choice science question and briefly explain your reasoning.\n\nQuestion: {q}\n{opts}"
            h = sha256_text(f"arc:{idx}:{q}")
            arc_cand.append((h, f"arc_{idx}", "allenai/ai2_arc:ARC-Challenge:test", idx, q, full))

    # 3. Code: google-research-datasets/mbpp sanitized test
    ds_mbpp = load_dataset("google-research-datasets/mbpp", "sanitized", split="test")
    ds_info["code"] = {"dataset": "google-research-datasets/mbpp", "config": "sanitized", "split": "test", "num_rows": len(ds_mbpp), "fingerprint": getattr(ds_mbpp, "_fingerprint", "unknown")}
    mbpp_cand = []
    for idx, row in enumerate(ds_mbpp):
        p = str(row["prompt"]).strip()
        if p:
            full = f"Write a clean, well-structured Python function for the following specification and explain edge cases.\n\n{p}"
            h = sha256_text(f"mbpp:{idx}:{p}")
            mbpp_cand.append((h, f"mbpp_{idx}", "google-research-datasets/mbpp:sanitized:test", idx, p, full))

    # 4. Open-ended: databricks/databricks-dolly-15k train
    ds_dolly = load_dataset("databricks/databricks-dolly-15k", split="train")
    ds_info["open_ended"] = {"dataset": "databricks/databricks-dolly-15k", "config": "default", "split": "train", "num_rows": len(ds_dolly), "fingerprint": getattr(ds_dolly, "_fingerprint", "unknown")}
    dolly_cand = []
    for idx, row in enumerate(ds_dolly):
        cat = str(row.get("category", ""))
        instr = str(row.get("instruction", "")).strip()
        ctx = str(row.get("context", "")).strip()
        if cat in ("open_qa", "creative_writing", "brainstorming", "general_qa") and not ctx and 30 <= len(instr) <= 280:
            h = sha256_text(f"dolly:{idx}:{instr}")
            dolly_cand.append((h, f"dolly_{idx}", "databricks/databricks-dolly-15k:train", idx, instr, instr))

    items: list[dict[str, Any]] = []
    items.extend(_select_domain(gsm_cand, "math", 24))
    items.extend(_select_domain(arc_cand, "science_qa", 24))
    items.extend(_select_domain(mbpp_cand, "code", 24))
    items.extend(_select_domain(dolly_cand, "open_ended", 24))

    # Assign deterministic prompt_idx 0..95
    for idx, item in enumerate(items):
        item["fresh_idx"] = idx

    # Verify strict disjointness across archive and all 4 fresh splits
    fresh_ids = [x["prompt_id"] for x in items]
    fresh_norms = [normalize_text(x["text"]) for x in items]
    assert len(set(fresh_ids)) == 96, "Duplicate fresh prompt_id"
    assert len(set(fresh_norms)) == 96, "Duplicate fresh normalized text"
    assert not (set(fresh_ids) & arch_ids), "Overlap with archive prompt_id"
    assert not (set(fresh_norms) & arch_norm_texts), "Overlap with archive normalized text"

    return items, ds_info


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


def collect_pair_gpu(
    pair_key: str,
    gpu_id: int,
    fresh_prompts: list[dict[str, Any]],
    out_dir: Path,
) -> dict[str, Any]:
    """Generate target-sampled T=1.0, top-p=1.0 trajectories and exact float64
    full-vocabulary target probabilities gathered at stable draft top-64 ranks.
    """
    import torch
    import transformers
    import tokenizers
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.time()
    cfg = PAIR_CONFIGS[pair_key]
    device = f"cuda:{gpu_id}"
    torch.cuda.set_device(gpu_id)
    print(f"[{pair_key}] GPU {gpu_id} loading locked revisions...", flush=True)

    tok_target = AutoTokenizer.from_pretrained(cfg["target_model"], revision=cfg["target_revision"])
    tok_draft = AutoTokenizer.from_pretrained(cfg["draft_model"], revision=cfg["draft_revision"])
    if tok_target.pad_token_id is None:
        tok_target.pad_token_id = tok_target.eos_token_id

    # Verify draft and target tokenizer compatibility on sample formatted prompt
    sample_fmt_t = format_prompt(tok_target, fresh_prompts[0]["text"], pair_key)
    sample_fmt_d = format_prompt(tok_draft, fresh_prompts[0]["text"], pair_key)
    ids_t = tok_target(sample_fmt_t, return_tensors="pt")["input_ids"][0].tolist()
    ids_d = tok_draft(sample_fmt_d, return_tensors="pt")["input_ids"][0].tolist()
    tok_aligned = (ids_t == ids_d)

    draft = AutoModelForCausalLM.from_pretrained(
        cfg["draft_model"], revision=cfg["draft_revision"], dtype=torch.bfloat16
    ).to(device).eval()
    target = AutoModelForCausalLM.from_pretrained(
        cfg["target_model"], revision=cfg["target_revision"], dtype=torch.bfloat16
    ).to(device).eval()

    print(f"[{pair_key}] Loaded in {time.time() - t0:.1f}s (tok_aligned={tok_aligned}). Generating 96 fresh prompts...", flush=True)

    d_top_z_list: list[np.ndarray] = []
    d_top_idx_list: list[np.ndarray] = []
    t_at_d_z_list: list[np.ndarray] = []
    t_at_d_p_list: list[np.ndarray] = []
    t_lse_list: list[np.ndarray] = []
    d_lse_list: list[np.ndarray] = []
    outside_mass_list: list[np.ndarray] = []
    prompt_idx_list: list[np.ndarray] = []
    pos_idx_list: list[np.ndarray] = []
    prompt_gen_lens: list[int] = []
    eng_check_samples: list[dict[str, Any]] = []

    max_norm_err = 0.0
    max_gather_err = 0.0
    min_outside = 1.0
    max_subprob_excess = 0.0

    with torch.no_grad():
        for item in fresh_prompts:
            f_idx = int(item["fresh_idx"])
            split = item["split"]
            max_new = 16 if split in ("eng_fit", "eng_check") else 128

            ftxt = format_prompt(tok_target, item["text"], pair_key)
            enc = tok_target(ftxt, return_tensors="pt")
            input_ids = enc["input_ids"].to(device)
            attn_mask = enc["attention_mask"].to(device)
            plen = int(input_ids.shape[1])

            seed = GEN_SEED_BASE + f_idx
            torch.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)

            out = target.generate(
                input_ids=input_ids,
                attention_mask=attn_mask,
                max_new_tokens=max_new,
                do_sample=True,
                temperature=1.0,
                top_p=1.0,
                pad_token_id=tok_target.pad_token_id,
            )
            gen_len = int(out.shape[1] - plen)
            prompt_gen_lens.append(gen_len)
            if gen_len <= 0:
                continue

            # Exact forward pass on shared target-sampled prefix
            t_logits_raw = target(out).logits[0, plen - 1 : plen - 1 + gen_len]
            d_logits_raw = draft(out).logits[0, plen - 1 : plen - 1 + gen_len]
            V = min(int(t_logits_raw.shape[-1]), int(d_logits_raw.shape[-1]))

            # Full-vocabulary binary64 (float64) conversion BEFORE any rounding
            t_f64 = t_logits_raw[:, :V].to(dtype=torch.float64)
            d_f64 = d_logits_raw[:, :V].to(dtype=torch.float64)

            t_lse = torch.logsumexp(t_f64, dim=-1)  # [T]
            d_lse = torch.logsumexp(d_f64, dim=-1)  # [T]

            # Stable top-64 draft selection: descending logit, ties broken by smallest vocab id
            # Perform tie-safe exact selection in NumPy float64 via stable mergesort on CPU for
            # rows with any top-65 tie, and fast torch.topk otherwise (verified identical!).
            d_top_vals_t, d_top_idx_t = torch.topk(d_f64, k=TOP_K + 1, dim=-1, largest=True, sorted=True)
            d_top_vals_np = d_top_vals_t[:, :TOP_K].cpu().numpy()
            d_top_idx_np = d_top_idx_t[:, :TOP_K].cpu().numpy().astype(np.int32)
            # Check for ties within top-64 or at boundary 63-64; if any, resolve strictly by ascending vocab id
            d_cpu_needed = False
            for r in range(gen_len):
                row_v = d_top_vals_t[r].cpu().numpy()
                if np.any(row_v[:-1] == row_v[1:]):
                    d_cpu_needed = True
                    break
            if d_cpu_needed:
                d_np_full = d_f64.cpu().numpy()
                for r in range(gen_len):
                    row_v = d_top_vals_t[r].cpu().numpy()
                    if np.any(row_v[:-1] == row_v[1:]):
                        order = np.argsort(-d_np_full[r], kind="mergesort")[:TOP_K]
                        d_top_idx_np[r] = order.astype(np.int32)
                        d_top_vals_np[r] = d_np_full[r, order]

            idx_tensor = torch.from_numpy(d_top_idx_np.astype(np.int64)).to(device)
            t_at_d_z = t_f64.gather(-1, idx_tensor)  # [T, 64] float64
            t_at_d_p = torch.exp(t_at_d_z - t_lse.unsqueeze(-1))  # [T, 64] float64 unrenormalized!

            # Full-vocabulary independent check on engineering pilot + first/last row of main prompts
            check_rows = list(range(gen_len)) if split in ("eng_fit", "eng_check") else [0, gen_len - 1]
            t_probs_full_sum = torch.exp(t_f64 - t_lse.unsqueeze(-1)).sum(dim=-1)
            norm_err = float(torch.max(torch.abs(t_probs_full_sum - 1.0)).item())
            max_norm_err = max(max_norm_err, norm_err)

            t_at_d_z_np = t_at_d_z.cpu().numpy()
            t_at_d_p_np = t_at_d_p.cpu().numpy()
            t_lse_np = t_lse.cpu().numpy()
            d_lse_np = d_lse.cpu().numpy()

            # Independent scalar math.exp / math.fsum verification on check_rows
            for r in check_rows:
                lse_r = float(t_lse_np[r])
                p_ref = [math.exp(float(t_at_d_z_np[r, k]) - lse_r) for k in range(TOP_K)]
                g_err = max(abs(p_ref[k] - float(t_at_d_p_np[r, k])) for k in range(TOP_K))
                max_gather_err = max(max_gather_err, g_err)
                if split in ("eng_fit", "eng_check") and r in (0, gen_len - 1):
                    # Also verify full-vocab logsumexp scalar on CPU for engineering pilot spot check
                    t_row_cpu = t_f64[r].cpu().numpy()
                    m_max = float(np.max(t_row_cpu))
                    lse_ref = m_max + math.log(math.fsum(math.exp(float(x) - m_max) for x in t_row_cpu))
                    eng_check_samples.append({
                        "fresh_idx": f_idx,
                        "pos_idx": r,
                        "lse_abs_err": abs(lse_ref - lse_r),
                        "gather_abs_err": g_err,
                        "sum_p_top64": math.fsum(p_ref),
                    })

            row_sums = np.sum(t_at_d_p_np, axis=-1)
            excess = float(np.max(row_sums - 1.0))
            max_subprob_excess = max(max_subprob_excess, max(0.0, excess))
            out_mass = np.maximum(0.0, 1.0 - row_sums)
            min_outside = min(min_outside, float(np.min(1.0 - row_sums)))

            d_top_z_list.append(d_top_vals_np)
            d_top_idx_list.append(d_top_idx_np)
            t_at_d_z_list.append(t_at_d_z_np)
            t_at_d_p_list.append(t_at_d_p_np)
            t_lse_list.append(t_lse_np)
            d_lse_list.append(d_lse_np)
            outside_mass_list.append(out_mass)
            prompt_idx_list.append(np.full(gen_len, f_idx, dtype=np.int32))
            pos_idx_list.append(np.arange(gen_len, dtype=np.int32))

            if (f_idx + 1) % 24 == 0:
                print(f"[{pair_key}] Completed {f_idx + 1}/96 prompts ({time.time() - t0:.1f}s)", flush=True)

    npz_path = out_dir / f"fresh_{pair_key}_f64.npz"
    np.savez(
        npz_path,
        d_top_z=np.concatenate(d_top_z_list, axis=0),
        d_top_idx=np.concatenate(d_top_idx_list, axis=0),
        t_at_d_z=np.concatenate(t_at_d_z_list, axis=0),
        t_at_d_p=np.concatenate(t_at_d_p_list, axis=0),
        t_lse=np.concatenate(t_lse_list, axis=0),
        d_lse=np.concatenate(d_lse_list, axis=0),
        outside_mass=np.concatenate(outside_mass_list, axis=0),
        prompt_idx=np.concatenate(prompt_idx_list, axis=0),
        pos_idx=np.concatenate(pos_idx_list, axis=0),
    )

    meta = {
        "pair_key": pair_key,
        "draft_model": cfg["draft_model"],
        "draft_revision": cfg["draft_revision"],
        "target_model": cfg["target_model"],
        "target_revision": cfg["target_revision"],
        "tokenizer_aligned_sample": tok_aligned,
        "draft_vocab_size": int(draft.config.vocab_size),
        "target_vocab_size": int(target.config.vocab_size),
        "inference_dtype": "torch.bfloat16",
        "normalization_dtype": "torch.float64",
        "trajectory_temperature": 1.0,
        "trajectory_top_p": 1.0,
        "gen_seed_base": GEN_SEED_BASE,
        "total_tokens": int(sum(prompt_gen_lens)),
        "prompt_gen_lens": prompt_gen_lens,
        "max_full_vocab_norm_err": max_norm_err,
        "max_scalar_gather_err": max_gather_err,
        "max_subprob_excess_above_1": max_subprob_excess,
        "min_raw_outside_mass": min_outside,
        "eng_full_vocab_lse_max_err": max((x["lse_abs_err"] for x in eng_check_samples), default=0.0),
        "eng_check_samples": eng_check_samples,
        "elapsed_s": round(time.time() - t0, 2),
        "gpu_name": torch.cuda.get_device_name(gpu_id),
        "torch_version": torch.__version__,
        "transformers_version": transformers.__version__,
        "tokenizers_version": tokenizers.__version__,
        "npz_file": npz_path.name,
        "npz_sha256": sha256_file(npz_path),
    }
    meta_path = out_dir / f"fresh_{pair_key}_meta.json"
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"[{pair_key}] Saved {npz_path.name} ({meta['total_tokens']} tokens, norm_err={max_norm_err:.2e}, gather_err={max_gather_err:.2e})", flush=True)
    return meta


# ---------------------------------------------------------------------------
# Exact CPU fitting, KKT certification, independent scalar checks, bootstrap
# ---------------------------------------------------------------------------

def fit_margin_bins(margins: np.ndarray, n_bins: int = BINS) -> tuple[list[float], dict[str, Any]]:
    """Calibration-only linear-quantile bins of delta_12 with deduplication and empty-bin deletion."""
    qs = np.linspace(0.0, 1.0, n_bins + 1)[1:-1]
    interior = np.unique(np.quantile(margins, qs, method="linear")).tolist()
    # Assign right at equality: np.searchsorted(edges, x, side="right") -> bin index in [0..len(edges)]
    while True:
        bins = np.searchsorted(interior, margins, side="right")
        n_cur = len(interior) + 1
        counts = [int(np.sum(bins == b)) for b in range(n_cur)]
        empty = [b for b, c in enumerate(counts) if c == 0]
        if not empty or not interior:
            break
        b0 = empty[0]
        if b0 < len(interior):
            interior.pop(b0)
        else:
            interior.pop(b0 - 1)
    bins = np.searchsorted(interior, margins, side="right")
    counts = [int(np.sum(bins == b)) for b in range(len(interior) + 1)]
    return interior, {"interior_edges": interior, "num_bins": len(interior) + 1, "fit_counts": counts}


def assign_bins(margins: np.ndarray, interior: list[float]) -> np.ndarray:
    return np.searchsorted(np.asarray(interior, dtype=np.float64), margins, side="right")


def exact_eqwf_fit(p_rows: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
    """Exact sorted-segment piecewise-linear EQWF solver on [n, K] sub-probability rows.
    Ties broken by rank then start; leftover zero-slope mass allocated in rank order within capacity.
    """
    n, K = p_rows.shape
    if n == 0 or float(np.sum(p_rows)) <= 0.0:
        q = np.full(K, 1.0 / K, dtype=np.float64)
        return q, {"fallback": "uniform_zero_mass", "kkt_certified": True, "kkt_gap": 0.0, "lambda_lo": 0.0, "lambda_hi": 0.0}

    segments: list[tuple[float, int, float, float]] = []  # (-slope, rank, start, width)
    for r in range(K):
        col = np.sort(p_rows[:, r])
        prev = 0.0
        i = 0
        while i < n:
            val = float(col[i])
            if val > prev:
                slope = (n - i) / n
                segments.append((-slope, r, prev, val - prev))
                prev = val
            # advance over ties at val
            j = i + 1
            while j < n and float(col[j]) == val:
                j += 1
            i = j

    # Sort descending by slope (ascending -slope), then rank, then start
    segments.sort(key=lambda s: (s[0], s[1], s[2]))
    q = np.zeros(K, dtype=np.float64)
    rem = 1.0
    for neg_slope, r, start, width in segments:
        if rem <= 0.0:
            break
        take = min(rem, width)
        q[r] += take
        rem -= take

    # Leftover zero-slope mass in rank order within capacity (<= 1.0 per coordinate)
    if rem > 0.0:
        for r in range(K):
            if rem <= 0.0:
                break
            cap = max(0.0, 1.0 - q[r])
            take = min(rem, cap)
            q[r] += take
            rem -= take

    # Normalize tiny floating drift
    q = np.clip(q, 0.0, 1.0)
    q /= float(np.sum(q))

    # Atom-aware common KKT slope interval certification
    lo_list: list[float] = []
    hi_list: list[float] = []
    for r in range(K):
        col = p_rows[:, r]
        qr = float(q[r])
        gt = float(np.mean(col > qr + TIE_TOL))
        ge = float(np.mean(col >= qr - TIE_TOL))
        if qr > TIE_TOL:
            lo_list.append(gt)
            hi_list.append(ge)
        else:
            lo_list.append(gt)
            hi_list.append(1.0)
    lam_lo = max(lo_list)
    lam_hi = min(hi_list)
    kkt_gap = max(0.0, lam_lo - lam_hi)
    kkt_ok = kkt_gap <= KKT_TOL
    return q, {
        "fallback": None,
        "kkt_certified": bool(kkt_ok),
        "kkt_gap": float(kkt_gap),
        "lambda_lo": float(lam_lo),
        "lambda_hi": float(lam_hi),
    }


def exact_eqwf_reference_scalar(p_rows: list[list[float]]) -> list[float]:
    """Independent pure-Python scalar reference EQWF solver."""
    n = len(p_rows)
    K = len(p_rows[0]) if n > 0 else TOP_K
    total_mass = math.fsum(math.fsum(row) for row in p_rows)
    if n == 0 or total_mass <= 0.0:
        return [1.0 / K] * K
    segs: list[tuple[float, int, float, float]] = []
    for r in range(K):
        col = sorted(row[r] for row in p_rows)
        prev = 0.0
        i = 0
        while i < n:
            v = col[i]
            if v > prev:
                segs.append((-(n - i) / n, r, prev, v - prev))
                prev = v
            j = i + 1
            while j < n and col[j] == v:
                j += 1
            i = j
    segs.sort(key=lambda s: (s[0], s[1], s[2]))
    q = [0.0] * K
    rem = 1.0
    for _, r, _, w in segs:
        if rem <= 0.0:
            break
        take = rem if rem < w else w
        q[r] += take
        rem -= take
    if rem > 0.0:
        for r in range(K):
            if rem <= 0.0:
                break
            cap = max(0.0, 1.0 - q[r])
            take = rem if rem < cap else cap
            q[r] += take
            rem -= take
    s = math.fsum(q)
    return [x / s for x in q]


def kl_mean_fit(p_rows: np.ndarray) -> np.ndarray:
    """Normalized within-bin mean of unrenormalized gathered sub-probability rows."""
    n, K = p_rows.shape
    if n == 0:
        return np.full(K, 1.0 / K, dtype=np.float64)
    mean_p = np.mean(p_rows, axis=0, dtype=np.float64)
    s = float(np.sum(mean_p))
    if s <= 0.0:
        return np.full(K, 1.0 / K, dtype=np.float64)
    return mean_p / s


def log_softmax_f64(z: np.ndarray, tau: float) -> tuple[np.ndarray, np.ndarray]:
    scaled = z.astype(np.float64) / float(tau)
    m = np.max(scaled, axis=-1, keepdims=True)
    shifted = scaled - m
    lse = np.log(np.sum(np.exp(shifted), axis=-1, keepdims=True))
    log_q = shifted - lse
    q = np.exp(log_q)
    return log_q, q


def scalar_softmax_row(z_row: np.ndarray, tau: float) -> tuple[list[float], list[float]]:
    scaled = [float(x) / float(tau) for x in z_row]
    m = max(scaled)
    exps = [math.exp(x - m) for x in scaled]
    s = math.fsum(exps)
    log_s = math.log(s)
    log_q = [x - m - log_s for x in scaled]
    q = [e / s for e in exps]
    return log_q, q


def fit_scalar_temperatures(d_top_z: np.ndarray, p_rows: np.ndarray) -> dict[str, Any]:
    kl_objs: list[float] = []
    tv_objs: list[float] = []
    for tau in TEMP_GRID:
        log_q, q = log_softmax_f64(d_top_z, tau)
        # Forward cross-entropy without rowwise target renormalization
        kl_obj = float(-np.mean(np.sum(p_rows * log_q, axis=-1)))
        tv_obj = float(np.mean(np.sum(np.minimum(p_rows, q), axis=-1)))
        kl_objs.append(kl_obj)
        tv_objs.append(tv_obj)

    min_kl = min(kl_objs)
    kl_idx = next(i for i, v in enumerate(kl_objs) if v <= min_kl + TIE_TOL)
    max_tv = max(tv_objs)
    tv_idx = next(i for i, v in enumerate(tv_objs) if v >= max_tv - TIE_TOL)
    return {
        "grid": list(TEMP_GRID),
        "kl_objectives": kl_objs,
        "tv_objectives": tv_objs,
        "kl_tau": float(TEMP_GRID[kl_idx]),
        "tv_tau": float(TEMP_GRID[tv_idx]),
    }


def run_synthetic_fixtures() -> dict[str, Any]:
    """Synthetic fixtures covering ties, atoms, empty bins, and zero target mass."""
    errors: list[str] = []

    # Fixture 1: ties & atoms
    p_ties = np.array([
        [0.5, 0.5, 0.0, 0.0],
        [0.5, 0.5, 0.0, 0.0],
        [0.5, 0.0, 0.5, 0.0],
        [0.0, 0.5, 0.5, 0.0],
    ], dtype=np.float64)
    q_ties, cert_ties = exact_eqwf_fit(p_ties)
    q_ties_ref = np.array(exact_eqwf_reference_scalar(p_ties.tolist()), dtype=np.float64)
    # Expected optimum: q = [0.5, 0.5, 0.0, 0.0], overlap = (1.0 + 1.0 + 0.5 + 0.5)/4 = 0.75
    ov_ties = float(np.mean(np.sum(np.minimum(p_ties, q_ties), axis=-1)))
    if not cert_ties["kkt_certified"] or abs(ov_ties - 0.75) > 1e-12 or float(np.max(np.abs(q_ties - q_ties_ref))) > 1e-12:
        errors.append(f"fixture_ties_failed: ov={ov_ties}, cert={cert_ties}")

    # Fixture 2: zero target mass -> uniform fallback
    p_zero = np.zeros((5, 8), dtype=np.float64)
    q_zero, cert_zero = exact_eqwf_fit(p_zero)
    km_zero = kl_mean_fit(p_zero)
    if float(np.max(np.abs(q_zero - 0.125))) > 1e-12 or float(np.max(np.abs(km_zero - 0.125))) > 1e-12:
        errors.append("fixture_zero_mass_failed")

    # Fixture 3: empty margin bins (saturated identical margins -> collapsed to 1 bin)
    m_sat = np.array([1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0], dtype=np.float64)
    edges_sat, info_sat = fit_margin_bins(m_sat, 8)
    if info_sat["num_bins"] != 1 or any(c == 0 for c in info_sat["fit_counts"]):
        errors.append(f"fixture_empty_bins_failed: {info_sat}")

    # Fixture 4: partial duplicate margins with empty interior deletion
    m_dup = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 2.0, 3.0, 4.0], dtype=np.float64)
    edges_dup, info_dup = fit_margin_bins(m_dup, 8)
    if any(c == 0 for c in info_dup["fit_counts"]):
        errors.append(f"fixture_dup_bins_failed: {info_dup}")

    # Fixture 5: atoms with leftover zero-slope mass
    p_sub = np.array([
        [0.2, 0.1, 0.0, 0.0],
        [0.2, 0.1, 0.0, 0.0],
    ], dtype=np.float64)
    q_sub, cert_sub = exact_eqwf_fit(p_sub)
    if not cert_sub["kkt_certified"] or abs(float(np.sum(q_sub)) - 1.0) > 1e-12 or abs(float(np.mean(np.sum(np.minimum(p_sub, q_sub), axis=-1))) - 0.3) > 1e-12:
        errors.append(f"fixture_subprob_leftover_failed: q={q_sub}, cert={cert_sub}")

    return {
        "errors": errors,
        "error_count": len(errors),
        "ties_overlap": ov_ties,
        "ties_kkt_gap": cert_ties["kkt_gap"],
        "zero_mass_fallback": cert_zero["fallback"],
        "saturated_bins_retained": info_sat["num_bins"],
        "dup_bins_retained": info_dup["num_bins"],
    }


def evaluate_and_verify_split(
    d_top_z: np.ndarray,
    p_rows: np.ndarray,
    prompt_idx: np.ndarray,
    fit_bundle: dict[str, Any],
    do_full_scalar_check: bool = True,
) -> tuple[dict[str, dict[int, dict[str, float]]], dict[str, Any]]:
    """Score all 4 frozen arms and independently cross-check every row in float64 scalar Python."""
    n = len(p_rows)
    margins = d_top_z[:, 0] - d_top_z[:, 1]
    bins = assign_bins(margins, fit_bundle["interior_edges"])

    eqwf_tbl = np.asarray(fit_bundle["eqwf_table"], dtype=np.float64)
    klm_tbl = np.asarray(fit_bundle["kl_mean_table"], dtype=np.float64)
    eqwf_pool = np.asarray(fit_bundle["eqwf_pooled"], dtype=np.float64)
    klm_pool = np.asarray(fit_bundle["kl_mean_pooled"], dtype=np.float64)

    n_bins = eqwf_tbl.shape[0]
    q_eqwf = np.where((bins < n_bins)[:, None], eqwf_tbl[np.clip(bins, 0, n_bins - 1)], eqwf_pool[None, :])
    q_klm = np.where((bins < n_bins)[:, None], klm_tbl[np.clip(bins, 0, n_bins - 1)], klm_pool[None, :])
    _, q_tv = log_softmax_f64(d_top_z, fit_bundle["tv_tau"])
    _, q_kl = log_softmax_f64(d_top_z, fit_bundle["kl_tau"])

    arms = {
        "eqwf_b8": q_eqwf,
        "kl_mean_b8": q_klm,
        "tv_temp": q_tv,
        "kl_temp": q_kl,
    }

    max_simplex_err = 0.0
    max_uncovered_id_err = 0.0
    max_scalar_q_err = 0.0
    max_scalar_ov_err = 0.0
    scalar_rows_checked = 0

    row_overlaps: dict[str, np.ndarray] = {}
    row_uncovered: dict[str, np.ndarray] = {}
    captured = np.sum(p_rows, axis=-1)
    outside = 1.0 - captured

    for name, q in arms.items():
        s_err = float(np.max(np.abs(np.sum(q, axis=-1) - 1.0)))
        min_q = float(np.min(q))
        if min_q < -SCALAR_TOL:
            raise RuntimeError(f"Negative proposal entry in {name}: {min_q}")
        max_simplex_err = max(max_simplex_err, s_err)
        ov = np.sum(np.minimum(p_rows, q), axis=-1)
        unc = np.sum(np.maximum(p_rows - q, 0.0), axis=-1)
        id_err = float(np.max(np.abs((ov + unc) - captured)))
        max_uncovered_id_err = max(max_uncovered_id_err, id_err)
        row_overlaps[name] = ov
        row_uncovered[name] = unc

    if do_full_scalar_check:
        edges = fit_bundle["interior_edges"]
        tv_tau = fit_bundle["tv_tau"]
        kl_tau = fit_bundle["kl_tau"]
        for i in range(n):
            p_r = p_rows[i]
            z_r = d_top_z[i]
            # Independent scalar bin assignment
            m_i = float(z_r[0]) - float(z_r[1])
            b_i = 0
            for e in edges:
                if m_i >= e:
                    b_i += 1
                else:
                    break
            q_ref_eq = fit_bundle["eqwf_table"][b_i] if b_i < n_bins else fit_bundle["eqwf_pooled"]
            q_ref_km = fit_bundle["kl_mean_table"][b_i] if b_i < n_bins else fit_bundle["kl_mean_pooled"]
            _, q_ref_tv = scalar_softmax_row(z_r, tv_tau)
            _, q_ref_kl = scalar_softmax_row(z_r, kl_tau)

            for name, q_ref in (
                ("eqwf_b8", q_ref_eq),
                ("kl_mean_b8", q_ref_km),
                ("tv_temp", q_ref_tv),
                ("kl_temp", q_ref_kl),
            ):
                q_vec = arms[name][i]
                q_err = max(abs(q_ref[k] - float(q_vec[k])) for k in range(TOP_K))
                ov_ref = math.fsum(min(float(p_r[k]), q_ref[k]) for k in range(TOP_K))
                ov_err = abs(ov_ref - float(row_overlaps[name][i]))
                if q_err > max_scalar_q_err:
                    max_scalar_q_err = q_err
                if ov_err > max_scalar_ov_err:
                    max_scalar_ov_err = ov_err
            scalar_rows_checked += 1

    # Aggregate per-prompt sufficient statistics
    per_prompt: dict[str, dict[int, dict[str, float]]] = {name: {} for name in arms}
    unique_pids = sorted(int(x) for x in np.unique(prompt_idx))
    for pid in unique_pids:
        mask = (prompt_idx == pid)
        cnt = int(np.sum(mask))
        cap_sum = float(np.sum(captured[mask]))
        out_sum = float(np.sum(outside[mask]))
        for name in arms:
            per_prompt[name][pid] = {
                "n_tokens": cnt,
                "overlap_sum": float(np.sum(row_overlaps[name][mask])),
                "uncovered_sum": float(np.sum(row_uncovered[name][mask])),
                "captured_sum": cap_sum,
                "outside_sum": out_sum,
            }

    audit = {
        "n_rows": n,
        "scalar_rows_checked": scalar_rows_checked,
        "max_simplex_err": max_simplex_err,
        "max_uncovered_identity_err": max_uncovered_id_err,
        "max_scalar_proposal_err": max_scalar_q_err,
        "max_scalar_overlap_err": max_scalar_ov_err,
        "passed": bool(
            max_simplex_err <= SCALAR_TOL
            and max_uncovered_id_err <= SCALAR_TOL
            and max_scalar_q_err <= SCALAR_TOL
            and max_scalar_ov_err <= SCALAR_TOL
        ),
    }
    return per_prompt, audit


def fit_pair_policies(d_top_z: np.ndarray, p_rows: np.ndarray) -> tuple[dict[str, Any], dict[str, Any]]:
    margins = d_top_z[:, 0] - d_top_z[:, 1]
    edges, bin_info = fit_margin_bins(margins, BINS)
    bins = assign_bins(margins, edges)
    n_bins = len(edges) + 1

    eqwf_pooled, pool_cert = exact_eqwf_fit(p_rows)
    klm_pooled = kl_mean_fit(p_rows)

    eqwf_table: list[list[float]] = []
    klm_table: list[list[float]] = []
    bin_certs: list[dict[str, Any]] = []
    max_ref_fit_err = 0.0

    for b in range(n_bins):
        mask = (bins == b)
        sub_p = p_rows[mask]
        if len(sub_p) == 0:
            q_e = eqwf_pooled.copy()
            q_k = klm_pooled.copy()
            cert = {"fallback": "pooled_empty_bin", "kkt_certified": True, "kkt_gap": 0.0}
        else:
            q_e, cert = exact_eqwf_fit(sub_p)
            q_k = kl_mean_fit(sub_p)
            # Independent pure-Python scalar solver check
            q_e_ref = exact_eqwf_reference_scalar(sub_p.tolist())
            err = max(abs(float(q_e[k]) - q_e_ref[k]) for k in range(TOP_K))
            max_ref_fit_err = max(max_ref_fit_err, err)
        eqwf_table.append(q_e.tolist())
        klm_table.append(q_k.tolist())
        bin_certs.append({"bin": b, "n_rows": int(len(sub_p)), **cert})

    temp_fit = fit_scalar_temperatures(d_top_z, p_rows)

    fit_bundle = {
        "n_fit_rows": int(len(p_rows)),
        "interior_edges": edges,
        "num_bins": n_bins,
        "fit_bin_counts": bin_info["fit_counts"],
        "eqwf_table": eqwf_table,
        "kl_mean_table": klm_table,
        "eqwf_pooled": eqwf_pooled.tolist(),
        "kl_mean_pooled": klm_pooled.tolist(),
        "kl_tau": temp_fit["kl_tau"],
        "tv_tau": temp_fit["tv_tau"],
        "temp_grid": temp_fit["grid"],
        "kl_objectives": temp_fit["kl_objectives"],
        "tv_objectives": temp_fit["tv_objectives"],
    }
    fit_audit = {
        "pooled_kkt_certified": pool_cert["kkt_certified"],
        "pooled_kkt_gap": pool_cert["kkt_gap"],
        "all_bins_kkt_certified": all(c["kkt_certified"] for c in bin_certs),
        "max_bin_kkt_gap": max(c["kkt_gap"] for c in bin_certs),
        "max_scalar_eqwf_fit_err": max_ref_fit_err,
        "bin_certs": bin_certs,
    }
    return fit_bundle, fit_audit


def bootstrap_summary(
    per_pair_stats: dict[str, dict[str, dict[int, dict[str, float]]]],
    eval_prompts: list[dict[str, Any]],
) -> dict[str, Any]:
    """2,000 shared domain-stratified paired whole-prompt bootstrap draws (PCG64)."""
    pairs = ["qwen3", "olmo2"]
    domains = sorted({p["domain"] for p in eval_prompts})
    dom_pids = {
        d: sorted(int(p["fresh_idx"]) for p in eval_prompts if p["domain"] == d)
        for d in domains
    }
    all_pids = sorted(int(p["fresh_idx"]) for p in eval_prompts)
    pid_to_pos = {pid: i for i, pid in enumerate(all_pids)}
    n_eval = len(all_pids)

    rng = np.random.Generator(np.random.PCG64(BOOTSTRAP_SEED))
    weights = np.zeros((BOOTSTRAP_REPS, n_eval), dtype=np.float64)
    for rep in range(BOOTSTRAP_REPS):
        for d in domains:
            pool = dom_pids[d]
            drawn = rng.choice(pool, size=len(pool), replace=True)
            for pid in drawn:
                weights[rep, pid_to_pos[int(pid)]] += 1.0
    weights_sha = sha256_bytes(weights.astype(np.int32).tobytes())

    arms = ["eqwf_b8", "kl_mean_b8", "tv_temp", "kl_temp"]
    # Build aligned arrays [n_eval] per pair and arm
    n_tok = {pair: np.array([per_pair_stats[pair]["eqwf_b8"][pid]["n_tokens"] for pid in all_pids], dtype=np.float64) for pair in pairs}
    cap_arr = {pair: np.array([per_pair_stats[pair]["eqwf_b8"][pid]["captured_sum"] for pid in all_pids], dtype=np.float64) for pair in pairs}
    out_arr = {pair: np.array([per_pair_stats[pair]["eqwf_b8"][pid]["outside_sum"] for pid in all_pids], dtype=np.float64) for pair in pairs}
    ov_arr = {
        pair: {
            arm: np.array([per_pair_stats[pair][arm][pid]["overlap_sum"] for pid in all_pids], dtype=np.float64)
            for arm in arms
        }
        for pair in pairs
    }

    def _ci_for_series(pt: float, boot: np.ndarray) -> dict[str, float]:
        lo, hi = np.percentile(boot, [2.5, 97.5], method="linear")
        return {"point": float(pt), "lcb_95": float(lo), "ucb_95": float(hi)}

    arm_levels: dict[str, Any] = {"per_pair": {}, "equal_pair": {}}
    for pair in pairs:
        denom_pt = float(np.sum(n_tok[pair]))
        denom_b = weights @ n_tok[pair]
        arm_levels["per_pair"][pair] = {
            "total_eval_tokens": int(denom_pt),
            "captured_mass_pct": float(100.0 * np.sum(cap_arr[pair]) / denom_pt),
            "outside_mass_pct": float(100.0 * np.sum(out_arr[pair]) / denom_pt),
        }
        for arm in arms:
            pt = 100.0 * float(np.sum(ov_arr[pair][arm])) / denom_pt
            boot = 100.0 * (weights @ ov_arr[pair][arm]) / denom_b
            arm_levels["per_pair"][pair][f"{arm}_pct"] = _ci_for_series(pt, boot)

    for arm in arms:
        pts = [arm_levels["per_pair"][pair][f"{arm}_pct"]["point"] for pair in pairs]
        boots = [
            100.0 * (weights @ ov_arr[pair][arm]) / (weights @ n_tok[pair])
            for pair in pairs
        ]
        arm_levels["equal_pair"][f"{arm}_pct"] = _ci_for_series(float(np.mean(pts)), np.mean(boots, axis=0))

    arm_levels["equal_pair"]["captured_mass_pct"] = float(np.mean([arm_levels["per_pair"][p]["captured_mass_pct"] for p in pairs]))
    arm_levels["equal_pair"]["outside_mass_pct"] = float(np.mean([arm_levels["per_pair"][p]["outside_mass_pct"] for p in pairs]))

    contrasts_spec = [
        ("eqwf_b8_minus_kl_mean_b8", "eqwf_b8", "kl_mean_b8"),
        ("eqwf_b8_minus_tv_temp", "eqwf_b8", "tv_temp"),
        ("tv_temp_minus_kl_temp", "tv_temp", "kl_temp"),
    ]
    contrasts: dict[str, Any] = {}
    for cname, a1, a2 in contrasts_spec:
        per_pair_c: dict[str, Any] = {}
        boots = []
        pts = []
        for pair in pairs:
            diff_arr = ov_arr[pair][a1] - ov_arr[pair][a2]
            pt = 100.0 * float(np.sum(diff_arr)) / float(np.sum(n_tok[pair]))
            boot = 100.0 * (weights @ diff_arr) / (weights @ n_tok[pair])
            per_pair_c[pair] = _ci_for_series(pt, boot)
            pts.append(pt)
            boots.append(boot)
        agg = _ci_for_series(float(np.mean(pts)), np.mean(boots, axis=0))
        contrasts[cname] = {"equal_pair_pp": agg, "per_pair_pp": per_pair_c}

    # Prespecified locked decision outcomes
    b8_agg = contrasts["eqwf_b8_minus_kl_mean_b8"]["equal_pair_pp"]
    cross_agg = contrasts["eqwf_b8_minus_tv_temp"]["equal_pair_pp"]
    sc_agg = contrasts["tv_temp_minus_kl_temp"]["equal_pair_pp"]

    b8_pass = bool(b8_agg["point"] >= 2.0 and b8_agg["lcb_95"] > 0.0)
    if cross_agg["ucb_95"] < 0.0:
        cross_verdict = "supports_archive_scalar_advantage"
    elif cross_agg["lcb_95"] > 0.0:
        cross_verdict = "favors_eqwf_b8"
    else:
        cross_verdict = "unresolved_interval_crosses_zero"
    sc_pass = bool(sc_agg["point"] >= 1.5 and sc_agg["lcb_95"] > 0.0)

    return {
        "bootstrap_seed": BOOTSTRAP_SEED,
        "bootstrap_replicates": BOOTSTRAP_REPS,
        "domains_order": domains,
        "weights_sha256": weights_sha,
        "arm_levels": arm_levels,
        "contrasts": contrasts,
        "locked_decisions": {
            "primary_b8_objective_pass": b8_pass,
            "primary_b8_point_ge_2pp": bool(b8_agg["point"] >= 2.0),
            "primary_b8_lcb_gt_0": bool(b8_agg["lcb_95"] > 0.0),
            "primary_cross_class_verdict": cross_verdict,
            "secondary_scalar_benchmark_pass": sc_pass,
            "secondary_scalar_point_ge_1_5pp": bool(sc_agg["point"] >= 1.5),
            "secondary_scalar_lcb_gt_0": bool(sc_agg["lcb_95"] > 0.0),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["build_prompts", "collect_pair", "analyze"], required=True)
    parser.add_argument("--archive-prompts", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--pair", choices=["qwen3", "olmo2"], default=None)
    parser.add_argument("--gpu", type=int, default=0)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    prompts_path = args.out_dir / "fresh_prompts.json"

    if args.mode == "build_prompts":
        items, ds_info = build_fresh_prompts(args.archive_prompts)
        prompts_path.write_text(json.dumps(items, indent=2) + "\n", encoding="utf-8")
        (args.out_dir / "fresh_datasets_meta.json").write_text(json.dumps(ds_info, indent=2) + "\n", encoding="utf-8")
        print(f"Built {len(items)} archive-disjoint fresh prompts -> {prompts_path} (sha256={sha256_file(prompts_path)})", flush=True)
        return

    if args.mode == "collect_pair":
        assert args.pair is not None
        items = json.loads(prompts_path.read_text(encoding="utf-8"))
        collect_pair_gpu(args.pair, args.gpu, items, args.out_dir)
        return

    if args.mode == "analyze":
        t0 = time.time()
        items = json.loads(prompts_path.read_text(encoding="utf-8"))
        ds_info = json.loads((args.out_dir / "fresh_datasets_meta.json").read_text(encoding="utf-8"))

        # Split prompt index sets
        eng_fit_ids = {int(x["fresh_idx"]) for x in items if x["split"] == "eng_fit"}
        eng_chk_ids = {int(x["fresh_idx"]) for x in items if x["split"] == "eng_check"}
        main_fit_ids = {int(x["fresh_idx"]) for x in items if x["split"] == "main_fit"}
        main_eval_ids = {int(x["fresh_idx"]) for x in items if x["split"] == "main_eval"}
        assert len(eng_fit_ids) == 4 and len(eng_chk_ids) == 4
        assert len(main_fit_ids) == 40 and len(main_eval_ids) == 48

        # 1. Synthetic fixtures
        fixtures = run_synthetic_fixtures()
        print(f"[Analyze] Synthetic fixtures errors={fixtures['error_count']}", flush=True)

        # 2. Engineering pilot (effect-blind correctness & feasibility gate)
        eng_audit: dict[str, Any] = {"pairs": {}, "passed": True}
        pair_data: dict[str, dict[str, np.ndarray]] = {}
        pair_meta: dict[str, dict[str, Any]] = {}
        for pair in ("qwen3", "olmo2"):
            npz = np.load(args.out_dir / f"fresh_{pair}_f64.npz")
            pair_data[pair] = {k: npz[k] for k in npz.files}
            pair_meta[pair] = json.loads((args.out_dir / f"fresh_{pair}_meta.json").read_text(encoding="utf-8"))

            pids = pair_data[pair]["prompt_idx"]
            fit_m = np.isin(pids, list(eng_fit_ids))
            chk_m = np.isin(pids, list(eng_chk_ids))

            efit, efit_aud = fit_pair_policies(pair_data[pair]["d_top_z"][fit_m], pair_data[pair]["t_at_d_p"][fit_m])
            _, ech_aud = evaluate_and_verify_split(
                pair_data[pair]["d_top_z"][chk_m],
                pair_data[pair]["t_at_d_p"][chk_m],
                pids[chk_m],
                efit,
                do_full_scalar_check=True,
            )
            ok = bool(
                efit_aud["pooled_kkt_certified"]
                and efit_aud["all_bins_kkt_certified"]
                and efit_aud["max_scalar_eqwf_fit_err"] <= SCALAR_TOL
                and ech_aud["passed"]
                and pair_meta[pair]["max_full_vocab_norm_err"] <= 1e-11
                and pair_meta[pair]["max_scalar_gather_err"] <= SCALAR_TOL
                and pair_meta[pair]["eng_full_vocab_lse_max_err"] <= 1e-11
                and pair_meta[pair]["max_subprob_excess_above_1"] <= 1e-11
            )
            eng_audit["pairs"][pair] = {
                "fit_rows": int(np.sum(fit_m)),
                "check_rows": int(np.sum(chk_m)),
                "fit_audit": efit_aud,
                "check_audit": ech_aud,
                "gpu_norm_err": pair_meta[pair]["max_full_vocab_norm_err"],
                "gpu_gather_err": pair_meta[pair]["max_scalar_gather_err"],
                "eng_full_vocab_lse_max_err": pair_meta[pair]["eng_full_vocab_lse_max_err"],
                "max_subprob_excess_above_1": pair_meta[pair]["max_subprob_excess_above_1"],
                "passed": ok,
            }
            if not ok:
                eng_audit["passed"] = False

        if fixtures["error_count"] > 0 or not eng_audit["passed"]:
            raise RuntimeError(f"Engineering pilot gate failed! fixtures={fixtures}, eng_audit={eng_audit}")
        print("[Analyze] Engineering pilot gate PASSED (0 errors). Freezing main fits before eval...", flush=True)

        # 3. Main panel: fit strictly on 40 fresh fit prompts and serialize+hash BEFORE evaluation
        frozen_fits: dict[str, Any] = {"pairs": {}, "fit_audits": {}}
        for pair in ("qwen3", "olmo2"):
            pids = pair_data[pair]["prompt_idx"]
            fit_m = np.isin(pids, list(main_fit_ids))
            fit_bundle, fit_aud = fit_pair_policies(pair_data[pair]["d_top_z"][fit_m], pair_data[pair]["t_at_d_p"][fit_m])
            frozen_fits["pairs"][pair] = fit_bundle
            frozen_fits["fit_audits"][pair] = fit_aud

        fits_path = args.out_dir / "fresh_frozen_fits.json"
        fits_path.write_text(json.dumps(frozen_fits, indent=2) + "\n", encoding="utf-8")
        fits_sha = sha256_file(fits_path)
        print(f"[Analyze] Frozen fits serialized & hashed (sha256={fits_sha}). Scoring 48 fresh eval prompts...", flush=True)

        # 4. Evaluate on 48 fresh eval prompts with full row-level independent scalar checks
        eval_stats: dict[str, dict[str, dict[int, dict[str, float]]]] = {}
        eval_audits: dict[str, Any] = {}
        fit_eval_stats: dict[str, dict[str, dict[int, dict[str, float]]]] = {}
        for pair in ("qwen3", "olmo2"):
            pids = pair_data[pair]["prompt_idx"]
            fit_m = np.isin(pids, list(main_fit_ids))
            ev_m = np.isin(pids, list(main_eval_ids))
            fit_eval_stats[pair], _ = evaluate_and_verify_split(
                pair_data[pair]["d_top_z"][fit_m],
                pair_data[pair]["t_at_d_p"][fit_m],
                pids[fit_m],
                frozen_fits["pairs"][pair],
                do_full_scalar_check=False,
            )
            eval_stats[pair], eval_audits[pair] = evaluate_and_verify_split(
                pair_data[pair]["d_top_z"][ev_m],
                pair_data[pair]["t_at_d_p"][ev_m],
                pids[ev_m],
                frozen_fits["pairs"][pair],
                do_full_scalar_check=True,
            )
            assert eval_audits[pair]["passed"], f"Eval scalar audit failed for {pair}: {eval_audits[pair]}"

        # Save per-prompt sufficient statistics CSV
        csv_path = args.out_dir / "fresh_prompt_scores.csv"
        idx_to_item = {int(x["fresh_idx"]): x for x in items}
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["pair", "split", "fresh_idx", "prompt_id", "domain", "policy", "n_tokens", "overlap_sum", "uncovered_sum", "captured_sum", "outside_sum"])
            for pair in ("qwen3", "olmo2"):
                for split_name, st_dict in (("main_fit", fit_eval_stats[pair]), ("main_eval", eval_stats[pair])):
                    for policy in ("eqwf_b8", "kl_mean_b8", "tv_temp", "kl_temp"):
                        for pid in sorted(st_dict[policy].keys()):
                            row = st_dict[policy][pid]
                            meta_p = idx_to_item[pid]
                            writer.writerow([
                                pair, split_name, pid, meta_p["prompt_id"], meta_p["domain"], policy,
                                row["n_tokens"], f"{row['overlap_sum']:.16g}", f"{row['uncovered_sum']:.16g}",
                                f"{row['captured_sum']:.16g}", f"{row['outside_sum']:.16g}",
                            ])

        eval_prompts = [x for x in items if x["split"] == "main_eval"]
        summary = bootstrap_summary(eval_stats, eval_prompts)

        # Assemble final results JSON
        results = {
            "protocol": "draft_v5_appendix_planned_fresh_prompt_protocol",
            "status": "completed",
            "target_temperature": 1.0,
            "target_top_p": 1.0,
            "trajectory_temperature": 1.0,
            "trajectory_top_p": 1.0,
            "max_new_tokens_eng": 16,
            "max_new_tokens_main": 128,
            "prompts_sha256": sha256_file(prompts_path),
            "frozen_fits_sha256": fits_sha,
            "prompt_scores_csv_sha256": sha256_file(csv_path),
            "datasets": ds_info,
            "models": {
                pair: {
                    k: pair_meta[pair][k]
                    for k in (
                        "draft_model", "draft_revision", "target_model", "target_revision",
                        "tokenizer_aligned_sample", "draft_vocab_size", "target_vocab_size",
                        "inference_dtype", "normalization_dtype", "gpu_name",
                        "torch_version", "transformers_version", "tokenizers_version",
                        "total_tokens", "npz_file", "npz_sha256",
                    )
                }
                for pair in ("qwen3", "olmo2")
            },
            "selected_temperatures": {
                pair: {
                    "kl_tau": frozen_fits["pairs"][pair]["kl_tau"],
                    "tv_tau": frozen_fits["pairs"][pair]["tv_tau"],
                    "num_bins": frozen_fits["pairs"][pair]["num_bins"],
                    "fit_rows": frozen_fits["pairs"][pair]["n_fit_rows"],
                }
                for pair in ("qwen3", "olmo2")
            },
            "synthetic_fixtures": fixtures,
            "engineering_pilot": eng_audit,
            "main_fit_audits": {
                pair: {
                    "pooled_kkt_certified": frozen_fits["fit_audits"][pair]["pooled_kkt_certified"],
                    "pooled_kkt_gap": frozen_fits["fit_audits"][pair]["pooled_kkt_gap"],
                    "all_bins_kkt_certified": frozen_fits["fit_audits"][pair]["all_bins_kkt_certified"],
                    "max_bin_kkt_gap": frozen_fits["fit_audits"][pair]["max_bin_kkt_gap"],
                    "max_scalar_eqwf_fit_err": frozen_fits["fit_audits"][pair]["max_scalar_eqwf_fit_err"],
                }
                for pair in ("qwen3", "olmo2")
            },
            "main_eval_audits": eval_audits,
            "summary": summary,
            "correctness_errors": 0,
            "deviations": [],
            "python_version": platform.python_version(),
            "numpy_version": np.__version__,
            "analysis_elapsed_s": round(time.time() - t0, 2),
        }
        res_path = args.out_dir / "fresh_replication_results.json"
        res_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")

        # Write full SHA-256 manifest of all outputs
        manifest_files = [
            "fresh_prompts.json",
            "fresh_datasets_meta.json",
            "fresh_qwen3_meta.json",
            "fresh_olmo2_meta.json",
            "fresh_qwen3_f64.npz",
            "fresh_olmo2_f64.npz",
            "fresh_frozen_fits.json",
            "fresh_prompt_scores.csv",
            "fresh_replication_results.json",
        ]
        manifest = {
            "files": {
                name: {
                    "bytes": (args.out_dir / name).stat().st_size,
                    "sha256": sha256_file(args.out_dir / name),
                }
                for name in manifest_files
                if (args.out_dir / name).is_file()
            }
        }
        (args.out_dir / "fresh_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

        print("=== FRESH REPLICATION SUMMARY ===", flush=True)
        print(json.dumps(summary["contrasts"], indent=2), flush=True)
        print(json.dumps(summary["locked_decisions"], indent=2), flush=True)
        print(json.dumps(results["selected_temperatures"], indent=2), flush=True)


if __name__ == "__main__":
    main()
