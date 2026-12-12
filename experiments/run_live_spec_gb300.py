"""Live end-to-end gamma-step lossless speculative decoding benchmark on GB300.

Fits all draft-shaping policies strictly on the 40 pilot prompts from the staged
corpus, then runs real coupled draft-and-verify speculative decoding with exact
KV-cache rollback and Leviathan/Chen rejection + residual resampling on held-out
formal prompts across multiple target decoding regimes and seeds.

Logs per-prompt exact accepted-length traces, per-step acceptance positions,
shaping overhead microseconds, and CUDA-synchronized wall-clock throughput.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import DynamicCache

from collect_spec_corpus import MODEL_PAIRS, format_prompt

REGIMES = [
    {"name": "T0.5_p1.0", "temp": 0.5, "top_p": 1.0},
    {"name": "T1.0_p1.0", "temp": 1.0, "top_p": 1.0},
    {"name": "T1.0_p0.9", "temp": 1.0, "top_p": 0.9},
]


def target_probs_from_logits(logits: torch.Tensor, temp: float, top_p: float) -> torch.Tensor:
    """Exact target distribution p(v) over full vocab [V] (or [B, V])."""
    scaled = logits.float() / temp
    probs = F.softmax(scaled, dim=-1)
    if top_p < 1.0:
        sorted_p, sorted_idx = torch.sort(probs, dim=-1, descending=True)
        cdf = torch.cumsum(sorted_p, dim=-1)
        keep = (cdf - sorted_p) < top_p
        keep[..., 0] = True
        masked_sorted = torch.where(keep, sorted_p, torch.zeros_like(sorted_p))
        masked_sorted = masked_sorted / masked_sorted.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        out = torch.zeros_like(probs)
        out.scatter_(-1, sorted_idx, masked_sorted)
        return out
    return probs


def waterfill_quantile_1d(p_mat: np.ndarray) -> np.ndarray:
    """Exact empirical quantile water-filling over rows [N, K] -> q in Delta^{K-1}."""
    lo, hi = 0.0, 1.0
    for _ in range(36):
        mid = 0.5 * (lo + hi)
        q = np.quantile(p_mat, 1.0 - mid, axis=0)
        if q.sum() > 1.0:
            lo = mid
        else:
            hi = mid
    q = np.quantile(p_mat, 1.0 - hi, axis=0)
    s = float(q.sum())
    if s > 0:
        q = q / s
    else:
        q = np.zeros(p_mat.shape[1], dtype=np.float64)
        q[0] = 1.0
    return q.astype(np.float32)


class ContinuousQWF:
    """Continuous Per-Token Empirical Quantile Water-Filling (CQWF).

    Models the conditional quantile function Q(u | b(q_v)) of target probability
    p_v given the draft token's own base probability q_v (discretized into M
    log-spaced / quantile bins plus rank-1 indicator). At inference time, given
    top-K draft tokens with base probabilities q_1..q_K, solves sum_r Q(1-lam | b_r) = 1
    via exact 1D bisection in microseconds.
    """

    def __init__(self, n_bins: int = 16, n_quantiles: int = 101) -> None:
        self.n_bins = n_bins
        self.n_quantiles = n_quantiles
        self.u_grid = np.linspace(0.0, 1.0, n_quantiles, dtype=np.float32)
        self.edges: np.ndarray = np.zeros(n_bins + 1, dtype=np.float32)
        # Separate quantile tables for rank==0 (top-1) and rank>0 (non-top-1)
        self.qtable_r0: np.ndarray = np.zeros((n_bins, n_quantiles), dtype=np.float32)
        self.qtable_rx: np.ndarray = np.zeros((n_bins, n_quantiles), dtype=np.float32)
        self.online_r0: list[list[float]] = [[] for _ in range(n_bins)]
        self.online_rx: list[list[float]] = [[] for _ in range(n_bins)]
        self.ready = False

    def fit(self, d_probs: np.ndarray, t_probs: np.ndarray) -> None:
        # d_probs, t_probs: [N, K]
        # Log-probability edges for rank 0 and rank > 0 jointly using quantiles of positive probs
        flat_q = d_probs.reshape(-1)
        pos = flat_q[flat_q > 1e-6]
        qs = np.linspace(0.0, 1.0, self.n_bins + 1)
        self.edges = np.quantile(pos, qs).astype(np.float32)
        self.edges[0] = 0.0
        self.edges[-1] = 1.0001

        # Rank 0
        q0 = d_probs[:, 0]
        p0 = t_probs[:, 0]
        b0 = np.clip(np.searchsorted(self.edges, q0, side="right") - 1, 0, self.n_bins - 1)
        for b in range(self.n_bins):
            vals = p0[b0 == b]
            if len(vals) >= 5:
                self.qtable_r0[b] = np.quantile(vals, self.u_grid)
            else:
                # Fallback identity
                center = 0.5 * (self.edges[b] + min(self.edges[b + 1], 1.0))
                self.qtable_r0[b] = center

        # Rank > 0
        qx = d_probs[:, 1:].reshape(-1)
        px = t_probs[:, 1:].reshape(-1)
        bx = np.clip(np.searchsorted(self.edges, qx, side="right") - 1, 0, self.n_bins - 1)
        for b in range(self.n_bins):
            vals = px[bx == b]
            if len(vals) >= 5:
                self.qtable_rx[b] = np.quantile(vals, self.u_grid)
            else:
                center = 0.5 * (self.edges[b] + min(self.edges[b + 1], 1.0))
                self.qtable_rx[b] = center

        self.ready = True

    def init_online_edges(self) -> None:
        # Fixed log-spaced probability edges in [0, 1] requiring ZERO offline pilot data!
        self.edges = np.concatenate([[0.0], np.geomspace(1e-4, 0.99, self.n_bins - 1), [1.0001]]).astype(np.float32)
        self.online_r0 = [[] for _ in range(self.n_bins)]
        self.online_rx = [[] for _ in range(self.n_bins)]
        self.ready = False

    def update_online(self, d_probs_step: np.ndarray, t_probs_step: np.ndarray, max_buf: int = 2000) -> None:
        # d_probs_step, t_probs_step: [K]
        b0 = int(np.clip(np.searchsorted(self.edges, d_probs_step[0], side="right") - 1, 0, self.n_bins - 1))
        buf0 = self.online_r0[b0]
        buf0.append(float(t_probs_step[0]))
        if len(buf0) > max_buf:
            del buf0[: len(buf0) - max_buf]
        bx = np.clip(np.searchsorted(self.edges, d_probs_step[1:], side="right") - 1, 0, self.n_bins - 1)
        for j, b in enumerate(bx):
            buf = self.online_rx[int(b)]
            buf.append(float(t_probs_step[j + 1]))
            if len(buf) > max_buf:
                del buf[: len(buf) - max_buf]

    def rebuild_online_tables(self) -> None:
        total_r0 = sum(len(x) for x in self.online_r0)
        if total_r0 < 40:
            self.ready = False
            return
        for b in range(self.n_bins):
            if len(self.online_r0[b]) >= 8:
                self.qtable_r0[b] = np.quantile(self.online_r0[b], self.u_grid)
            else:
                self.qtable_r0[b] = 0.5 * (self.edges[b] + min(self.edges[b + 1], 1.0))
            if len(self.online_rx[b]) >= 8:
                self.qtable_rx[b] = np.quantile(self.online_rx[b], self.u_grid)
            else:
                self.qtable_rx[b] = 0.5 * (self.edges[b] + min(self.edges[b + 1], 1.0))
        self.ready = True

    def shape_topk(self, d_probs_k: np.ndarray) -> np.ndarray:
        """Given top-K base draft probs [K], solve exact 1D water-filling over quantile grid."""
        if not self.ready:
            s = float(d_probs_k.sum())
            return d_probs_k / s if s > 0 else d_probs_k
        K = len(d_probs_k)
        bins = np.clip(np.searchsorted(self.edges, d_probs_k, side="right") - 1, 0, self.n_bins - 1)
        # curves: [K, Q] increasing in quantile index j (j=Q-1 is u=1 -> lam=0, j=0 is u=0 -> lam=1)
        curves = np.empty((K, self.n_quantiles), dtype=np.float32)
        curves[0] = self.qtable_r0[bins[0]]
        curves[1:] = self.qtable_rx[bins[1:]]
        # Binary search for index j where curves[:, j].sum() crosses 1.0
        lo, hi = 0, self.n_quantiles - 1
        while lo < hi:
            mid = (lo + hi) // 2
            if float(curves[:, mid].sum()) >= 1.0:
                hi = mid
            else:
                lo = mid + 1
        j = lo
        if j == 0:
            q = curves[:, 0].copy()
        else:
            q_lo = curves[:, j - 1]
            q_hi = curves[:, j]
            s_lo = float(q_lo.sum())
            s_hi = float(q_hi.sum())
            if s_hi > s_lo + 1e-8 and s_lo <= 1.0 <= s_hi:
                w = (1.0 - s_lo) / (s_hi - s_lo)
                q = (1.0 - w) * q_lo + w * q_hi
            else:
                q = q_hi.copy()
        s = float(q.sum())
        if s <= 1e-9:
            q = np.zeros(K, dtype=np.float32)
            q[0] = 1.0
        else:
            q = q / s
        return q


def fit_pilot_policies(corpus_npz: Path, prompts: list[dict[str, Any]], temp: float, top_p: float) -> dict[str, Any]:
    """Fit all draft shaping policies strictly on pilot prompts (zero leakage)."""
    data = np.load(corpus_npz)
    pilot_pidx = {i for i, item in enumerate(prompts) if item["split"] == "pilot"}
    pidx = data["prompt_idx"]
    mask = np.isin(pidx, list(pilot_pidx))

    d_top_z = data["d_top_z"][mask].astype(np.float32)  # [N, K]
    t_at_d_z = data["t_at_d_z"][mask].astype(np.float32)  # [N, K]
    d_lse_t = data[f"d_lse_T{temp}"][mask].astype(np.float32)
    t_lse_t = data[f"t_lse_T{temp}"][mask].astype(np.float32)

    # Exact target probability on draft top-K
    if top_p < 1.0:
        th = data[f"t_nuc90_thresh_T{temp}"][mask].astype(np.float32)
        nlse = data[f"t_nuc90_lse_T{temp}"][mask].astype(np.float32)
        scaled_t = t_at_d_z / temp
        t_probs = np.where(scaled_t >= th[:, None] - 1e-6, np.exp(scaled_t - nlse[:, None]), 0.0).astype(np.float32)
    else:
        t_probs = np.exp(t_at_d_z / temp - t_lse_t[:, None]).astype(np.float32)

    d_base_probs = np.exp(d_top_z / temp - d_lse_t[:, None]).astype(np.float32)

    # 1. Best KL-Temp (minimizing forward KL on pilot)
    tau_grid = [0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.35, 1.5]
    best_kl_tau, best_kl = temp, 1e18
    for tau in tau_grid:
        lz = d_top_z / tau
        lz = lz - lz.max(axis=-1, keepdims=True)
        q = np.exp(lz)
        q = q / q.sum(axis=-1, keepdims=True)
        kl = float(-(t_probs * np.log(np.clip(q, 1e-12, 1.0))).sum(axis=-1).mean())
        if kl < best_kl:
            best_kl, best_kl_tau = kl, tau

    # 2. Best TV-Temp (maximizing exact acceptance on pilot)
    best_tv_tau, best_tv = temp, -1.0
    for tau in tau_grid:
        lz = d_top_z / tau
        lz = lz - lz.max(axis=-1, keepdims=True)
        q = np.exp(lz)
        q = q / q.sum(axis=-1, keepdims=True)
        acc = float(np.minimum(q, t_probs).sum(axis=-1).mean())
        if acc > best_tv:
            best_tv, best_tv_tau = acc, tau

    # 3. Rank-binned EQWF (8 bins by draft top-1 base prob)
    d1 = d_base_probs[:, 0]
    eqwf_edges = np.quantile(d1, np.linspace(0.0, 1.0, 9)).astype(np.float32)
    eqwf_edges[0] = 0.0
    eqwf_edges[-1] = 1.0001
    eqwf_profiles = []
    for b in range(8):
        mb = (d1 >= eqwf_edges[b]) & (d1 < eqwf_edges[b + 1])
        if mb.sum() >= 5:
            eqwf_profiles.append(waterfill_quantile_1d(t_probs[mb]))
        else:
            p = np.zeros(d_top_z.shape[1], dtype=np.float32)
            p[0] = 1.0
            eqwf_profiles.append(p)

    # 4. Continuous Per-Token QWF (CQWF)
    cqwf = ContinuousQWF(n_bins=16, n_quantiles=101)
    cqwf.fit(d_base_probs, t_probs)

    return {
        "kl_tau": best_kl_tau,
        "tv_tau": best_tv_tau,
        "eqwf_edges": eqwf_edges,
        "eqwf_profiles": eqwf_profiles,
        "cqwf": cqwf,
    }


def crop_cache(cache: DynamicCache, new_len: int) -> None:
    """In-place truncate HuggingFace DynamicCache to sequence length new_len."""
    if hasattr(cache, "crop"):
        cache.crop(new_len)
        return
    # Fallback for older/alternate cache attribute layout
    for layer in cache.layers:
        layer.keys = layer.keys[:, :, :new_len, :]
        layer.values = layer.values[:, :, :new_len, :]


@torch.no_grad()
def speculative_generate_one(
    draft_model: Any,
    target_model: Any,
    input_ids: torch.Tensor,
    eos_token_id: int,
    max_new_tokens: int,
    gamma: int,
    temp: float,
    top_p: float,
    method: str,
    policy: dict[str, Any],
    online_cqwf: ContinuousQWF | None,
    top_k: int,
    seed: int,
) -> dict[str, Any]:
    """Exact lossless Leviathan/Chen speculative decoding with real KV-cache rollback."""
    device = input_ids.device
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)

    # Prefill both models once on prompt [1, L0]
    d_cache = DynamicCache()
    t_cache = DynamicCache()

    torch.cuda.synchronize(device)
    t_start = time.perf_counter()

    t_out = target_model(input_ids=input_ids, past_key_values=t_cache, use_cache=True)
    d_out = draft_model(input_ids=input_ids, past_key_values=d_cache, use_cache=True)

    V = min(t_out.logits.shape[-1], d_out.logits.shape[-1])
    # Exact first token from target at prompt end so both caches stay aligned at prefix length
    p_first = target_probs_from_logits(t_out.logits[0, -1, :V], temp, top_p)
    first_tok = torch.multinomial(p_first, 1, generator=gen).view(1, 1)

    seq_ids = torch.cat([input_ids, first_tok], dim=1)
    generated = 1
    if int(first_tok.item()) == eos_token_id:
        return {
            "generated": 1, "rounds": 0, "accepted_total": 0,
            "mean_accepted": 0.0, "block_efficiency": 1.0,
            "pos_accepts": [0] * gamma, "pos_trials": [0] * gamma,
            "wall_s": time.perf_counter() - t_start,
            "draft_s": 0.0, "shape_s": 0.0, "verify_s": 0.0,
        }

    # Feed first_tok into draft to get draft's next-token logits; target cache is at len(input_ids)
    # Invariant at top of loop:
    #   seq_ids has length L (includes last committed token x_{L-1})
    #   d_cache has length L - 1 (all tokens before x_{L-1})
    #   t_cache has length L - 1 (all tokens before x_{L-1})
    rounds = 0
    accepted_total = 0
    pos_accepts = [0] * gamma
    pos_trials = [0] * gamma
    draft_s = 0.0
    shape_s = 0.0
    verify_s = 0.0
    online_steps = 0

    def shape_draft_logits(d_logits_1d: torch.Tensor) -> tuple[torch.Tensor | None, torch.Tensor, np.ndarray]:
        """Return (top_k_indices [K] or None for full-vocab, probs, base_probs_on_topk_np [K])."""
        t_sh0 = time.perf_counter()
        d_f = d_logits_1d[:V].float()
        d_vals, d_idx = torch.topk(d_f, top_k, dim=-1)
        d_lse = torch.logsumexp(d_f / temp, dim=-1)
        base_p = torch.exp(d_vals / temp - d_lse)
        base_p_np = base_p.cpu().numpy()

        if method == "matched":
            # Exact full-vocabulary matched draft (zero top-K truncation!)
            q_full = target_probs_from_logits(d_f, temp, top_p)
            nonlocal shape_s
            shape_s += time.perf_counter() - t_sh0
            return None, q_full, base_p_np
        elif method == "kl_temp":
            q_k = F.softmax(d_vals / policy["kl_tau"], dim=-1)
        elif method == "tv_temp":
            q_k = F.softmax(d_vals / policy["tv_tau"], dim=-1)
        elif method == "eqwf":
            edges = policy["eqwf_edges"]
            b = int(np.clip(np.searchsorted(edges, base_p_np[0], side="right") - 1, 0, len(policy["eqwf_profiles"]) - 1))
            q_k = torch.from_numpy(policy["eqwf_profiles"][b]).to(device)
        elif method == "cqwf":
            q_np = policy["cqwf"].shape_topk(base_p_np)
            q_k = torch.from_numpy(q_np).to(device)
        elif method == "online_cqwf":
            assert online_cqwf is not None
            q_np = online_cqwf.shape_topk(base_p_np)
            q_k = torch.from_numpy(q_np).to(device)
        else:
            raise ValueError(method)
        shape_s += time.perf_counter() - t_sh0
        return d_idx, q_k, base_p_np

    torch.cuda.synchronize(device)
    loop_start = time.perf_counter()

    while generated < max_new_tokens:
        cur_gamma = min(gamma, max_new_tokens - generated)
        if cur_gamma <= 0:
            break
        base_len = seq_ids.shape[1]  # L; caches currently have L - 1

        # ---- 1. Draft cur_gamma tokens autoregressively ----
        torch.cuda.synchronize(device)
        td0 = time.perf_counter()
        draft_toks: list[int] = []
        draft_idx_list: list[torch.Tensor] = []
        draft_qk_list: list[torch.Tensor] = []
        draft_base_np_list: list[np.ndarray] = []

        next_in = seq_ids[:, -1:]  # [1, 1]
        for step in range(cur_gamma):
            d_step_out = draft_model(input_ids=next_in, past_key_values=d_cache, use_cache=True)
            d_idx, q_k, base_p_np = shape_draft_logits(d_step_out.logits[0, -1])
            pick_pos = int(torch.multinomial(q_k, 1, generator=gen).item())
            tok_id = pick_pos if d_idx is None else int(d_idx[pick_pos].item())
            draft_toks.append(tok_id)
            draft_idx_list.append(d_idx)
            draft_qk_list.append(q_k)
            draft_base_np_list.append(base_p_np)
            next_in = torch.tensor([[tok_id]], dtype=input_ids.dtype, device=device)
        torch.cuda.synchronize(device)
        draft_s += time.perf_counter() - td0

        # ---- 2. Target verifies [last_committed, d_0, ..., d_{cur_gamma-1}] in 1 parallel forward pass ----
        verify_in = torch.cat(
            [seq_ids[:, -1:], torch.tensor([draft_toks], dtype=input_ids.dtype, device=device)],
            dim=1,
        )  # [1, cur_gamma + 1]
        torch.cuda.synchronize(device)
        tv0 = time.perf_counter()
        t_ver_out = target_model(input_ids=verify_in, past_key_values=t_cache, use_cache=True)
        torch.cuda.synchronize(device)
        verify_s += time.perf_counter() - tv0

        t_ver_logits = t_ver_out.logits[0, :, :V]  # [cur_gamma + 1, V]
        # Position j predicts token draft_toks[j] for j=0..cur_gamma-1; position cur_gamma is bonus token!

        n_acc = 0
        resampled_tok: int | None = None
        for j in range(cur_gamma):
            pos_trials[j] += 1
            p_j = target_probs_from_logits(t_ver_logits[j], temp, top_p)
            d_idx = draft_idx_list[j]
            q_k = draft_qk_list[j]

            # Online update uses FREE verified target distribution p_j!
            if method == "online_cqwf" and online_cqwf is not None and d_idx is not None:
                p_at_d_np = p_j.gather(-1, d_idx).cpu().numpy()
                online_cqwf.update_online(draft_base_np_list[j], p_at_d_np)
                online_steps += 1
                if online_steps % 32 == 0:
                    online_cqwf.rebuild_online_tables()

            x_j = draft_toks[j]
            if d_idx is None:
                q_xj = float(q_k[x_j].item())
            else:
                matches = (d_idx == x_j).nonzero(as_tuple=False)
                q_xj = float(q_k[matches[0, 0]].item())
            p_xj = float(p_j[x_j].item())
            accept_prob = min(1.0, p_xj / max(q_xj, 1e-12))
            u = float(torch.rand((), generator=gen, device=device).item())
            if u <= accept_prob:
                n_acc += 1
                pos_accepts[j] += 1
            else:
                # Exact residual distribution: norm(max(0, p_j - q_full_j))
                if d_idx is None:
                    q_full = q_k
                else:
                    q_full = torch.zeros(V, dtype=torch.float32, device=device)
                    q_full.scatter_(0, d_idx, q_k)
                resid = torch.clamp(p_j - q_full, min=0.0)
                rsum = float(resid.sum().item())
                if rsum > 1e-9:
                    resid = resid / rsum
                    resampled_tok = int(torch.multinomial(resid, 1, generator=gen).item())
                else:
                    resampled_tok = int(torch.multinomial(p_j, 1, generator=gen).item())
                break

        rounds += 1
        accepted_total += n_acc

        if n_acc == cur_gamma:
            # All cur_gamma accepted! Sample exact bonus token from position cur_gamma
            p_bonus = target_probs_from_logits(t_ver_logits[cur_gamma], temp, top_p)
            bonus_tok = int(torch.multinomial(p_bonus, 1, generator=gen).item())
            new_toks = draft_toks + [bonus_tok]
            # Target cache has length base_len + cur_gamma; new seq has length base_len + cur_gamma + 1
            # Draft cache had length base_len - 1 + cur_gamma = base_len + cur_gamma - 1;
            # feed draft_toks[-1] into draft? Simpler: crop both caches to new_seq_len - 1!
            # Wait: t_cache already has length (base_len - 1) + (cur_gamma + 1) = base_len + cur_gamma == new_seq_len - 1!
            # d_cache has length (base_len - 1) + cur_gamma = base_len + cur_gamma - 1; feed last accepted draft tok to bring d_cache to new_seq_len - 1!
            _ = draft_model(
                input_ids=torch.tensor([[draft_toks[-1]]], dtype=input_ids.dtype, device=device),
                past_key_values=d_cache,
                use_cache=True,
            )
        else:
            assert resampled_tok is not None
            new_toks = draft_toks[:n_acc] + [resampled_tok]
            # Crop BOTH caches back to base_len + n_acc (which is new_seq_len - 1)!
            target_cache_len = base_len + n_acc
            crop_cache(t_cache, target_cache_len)
            crop_cache(d_cache, target_cache_len)

        # Check EOS inside newly committed tokens
        eos_pos = None
        for idx_t, tid in enumerate(new_toks):
            if tid == eos_token_id:
                eos_pos = idx_t
                break
        if eos_pos is not None:
            new_toks = new_toks[: eos_pos + 1]
            seq_ids = torch.cat([seq_ids, torch.tensor([new_toks], dtype=input_ids.dtype, device=device)], dim=1)
            generated += len(new_toks)
            break

        seq_ids = torch.cat([seq_ids, torch.tensor([new_toks], dtype=input_ids.dtype, device=device)], dim=1)
        generated += len(new_toks)

    torch.cuda.synchronize(device)
    wall_s = time.perf_counter() - loop_start
    mean_acc = accepted_total / max(rounds, 1)
    return {
        "generated": int(generated),
        "rounds": int(rounds),
        "accepted_total": int(accepted_total),
        "mean_accepted": round(mean_acc, 5),
        "block_efficiency": round(1.0 + mean_acc, 5),
        "pos_accepts": pos_accepts,
        "pos_trials": pos_trials,
        "wall_s": round(wall_s, 5),
        "tokens_per_s": round(max(generated - 1, 0) / max(wall_s, 1e-6), 2),
        "draft_s": round(draft_s, 5),
        "shape_s": round(shape_s, 5),
        "verify_s": round(verify_s, 5),
    }


def run_pair_live(pair_key: str, gpu_id: int, data_dir: Path, prompts: list[dict[str, Any]], gamma: int, max_new_tokens: int, top_k: int) -> None:
    t0 = time.time()
    cfg = MODEL_PAIRS[pair_key]
    device = f"cuda:{gpu_id}"
    torch.cuda.set_device(gpu_id)

    corpus_npz = data_dir / f"{pair_key}_corpus.npz"
    tok = AutoTokenizer.from_pretrained(cfg["target"])
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    draft = AutoModelForCausalLM.from_pretrained(cfg["draft"], dtype=torch.bfloat16).to(device).eval()
    target = AutoModelForCausalLM.from_pretrained(cfg["target"], dtype=torch.bfloat16).to(device).eval()

    # Select 24 held-out formal prompts (6 per domain) for live end-to-end GB300 benchmarking
    formal_by_dom: dict[str, list[dict[str, Any]]] = {}
    for item in prompts:
        if item["split"] == "formal":
            formal_by_dom.setdefault(item["domain"], []).append(item)
    live_prompts: list[dict[str, Any]] = []
    for dom in sorted(formal_by_dom):
        live_prompts.extend(formal_by_dom[dom][:6])

    methods = ["matched", "kl_temp", "tv_temp", "eqwf", "cqwf", "online_cqwf"]
    seeds = [101, 202]
    records: list[dict[str, Any]] = []
    fitted_params_log: dict[str, Any] = {}

    # Measure pure autoregressive target-only baseline wall-clock throughput on 8 live prompts
    target_only_tps: list[float] = []
    for lp in live_prompts[:8]:
        ftxt = format_prompt(tok, lp["text"], pair_key)
        in_ids = tok(ftxt, return_tensors="pt").input_ids.to(device)
        t_c = DynamicCache()
        torch.cuda.synchronize(device)
        o0 = target(input_ids=in_ids, past_key_values=t_c, use_cache=True)
        cur = o0.logits[:, -1:].argmax(dim=-1)
        torch.cuda.synchronize(device)
        t_ar0 = time.perf_counter()
        gen_c = 1
        for _ in range(max_new_tokens - 1):
            o = target(input_ids=cur, past_key_values=t_c, use_cache=True)
            cur = o.logits[:, -1:].argmax(dim=-1)
            gen_c += 1
            if int(cur.item()) == tok.eos_token_id:
                break
        torch.cuda.synchronize(device)
        ar_s = time.perf_counter() - t_ar0
        target_only_tps.append(max(gen_c - 1, 1) / max(ar_s, 1e-6))
    print(f"[{pair_key}] Target-only AR baseline: mean={np.mean(target_only_tps):.1f} tok/s", flush=True)

    for reg in REGIMES:
        rname, temp, top_p = reg["name"], reg["temp"], reg["top_p"]
        policy = fit_pilot_policies(corpus_npz, prompts, temp, top_p)
        fitted_params_log[rname] = {"kl_tau": policy["kl_tau"], "tv_tau": policy["tv_tau"]}
        print(f"[{pair_key}][{rname}] Fitted pilot: kl_tau={policy['kl_tau']}, tv_tau={policy['tv_tau']}", flush=True)

        # Warmup 1 short call before timing
        warm_ids = tok(format_prompt(tok, live_prompts[0]["text"], pair_key), return_tensors="pt").input_ids.to(device)
        _ = speculative_generate_one(
            draft, target, warm_ids, tok.eos_token_id, 16, gamma, temp, top_p,
            "matched", policy, None, top_k, 999,
        )

        for method in methods:
            online_state = ContinuousQWF(n_bins=16, n_quantiles=101) if method == "online_cqwf" else None
            if online_state is not None:
                online_state.init_online_edges()
            m_accs, m_tps = [], []
            for seed in seeds:
                if online_state is not None:
                    online_state.init_online_edges()
                for lp in live_prompts:
                    ftxt = format_prompt(tok, lp["text"], pair_key)
                    in_ids = tok(ftxt, return_tensors="pt").input_ids.to(device)
                    res = speculative_generate_one(
                        draft, target, in_ids, tok.eos_token_id, max_new_tokens,
                        gamma, temp, top_p, method, policy, online_state, top_k,
                        seed * 1000 + lp["source_index"],
                    )
                    res.update({
                        "pair_key": pair_key,
                        "regime": rname,
                        "temp": temp,
                        "top_p": top_p,
                        "method": method,
                        "seed": seed,
                        "prompt_id": lp["prompt_id"],
                        "domain": lp["domain"],
                    })
                    records.append(res)
                    m_accs.append(res["mean_accepted"])
                    m_tps.append(res["tokens_per_s"])
            print(
                f"[{pair_key}][{rname}][{method:11s}] mean_EL{gamma}={np.mean(m_accs):.4f} "
                f"(tau={1+np.mean(m_accs):.4f}) | tok/s={np.mean(m_tps):.1f}",
                flush=True,
            )

    out_path = data_dir / f"{pair_key}_live_spec.jsonl"
    with out_path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec) + "\n")
    summary_meta = {
        "pair_key": pair_key,
        "gamma": gamma,
        "max_new_tokens": max_new_tokens,
        "top_k": top_k,
        "n_live_prompts": len(live_prompts),
        "seeds": seeds,
        "methods": methods,
        "regimes": REGIMES,
        "fitted_pilot_params": fitted_params_log,
        "target_only_tok_per_s_mean": round(float(np.mean(target_only_tps)), 2),
        "target_only_tok_per_s_samples": [round(float(x), 2) for x in target_only_tps],
        "gpu_name": torch.cuda.get_device_name(gpu_id),
        "elapsed_s": round(time.time() - t0, 2),
        "jsonl_sha256": hashlib.sha256(out_path.read_bytes()).hexdigest(),
    }
    (data_dir / f"{pair_key}_live_meta.json").write_text(json.dumps(summary_meta, indent=2) + "\n")
    print(f"[{pair_key}] LIVE DONE in {time.time()-t0:.1f}s -> {out_path}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pair", choices=list(MODEL_PAIRS), required=True)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--prompts-file", type=Path, required=True)
    ap.add_argument("--gamma", type=int, default=5)
    ap.add_argument("--max-new-tokens", type=int, default=96)
    ap.add_argument("--top-k", type=int, default=64)
    args = ap.parse_args()

    prompts = json.loads(args.prompts_file.read_text())
    run_pair_live(args.pair, args.gpu, args.data_dir, prompts, args.gamma, args.max_new_tokens, args.top_k)


if __name__ == "__main__":
    main()
