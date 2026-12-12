#!/usr/bin/env python3
"""Run the frozen E004 GB300 replay and archived live audit on CPU."""
import ast
import csv
import hashlib
import itertools
import json
import math
import os
import re
import sys
import time
import resource
from fractions import Fraction as F
from pathlib import Path

START = time.monotonic()
THREAD_VARS = (
    "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
    "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS",
)

import numpy as np

import b8_reference
import staged_waterfill

WORK = Path(__file__).resolve().parent
if WORK.name == "artifacts":
    WORK = WORK.parent
OUT = WORK / "artifacts"
SCRATCH = WORK / "scratch"
ARCHIVE = Path("data/archive")
PRIOR = WORK.parent.parent / "round_01"
E002 = WORK.parent.parent / "round_02"
E002_SOURCE_SHA = "d4b308abc0148cd1846699503cc11cd6f8ba567d6b9e921053c2cd5e4ae5a841"
B8_ARMS = {"EQWF B8": "eq", "KL-Mean B8": "kl"}
B8_REGIMES = ("t05", "t10")
FAMILIES = ("qwen25", "qwen3", "r1_qwen", "olmo2")
REGIMES = {"greedy": (0.0, False), "t02": (0.2, False), "t05": (0.5, False),
           "t07": (0.7, False), "t10": (1.0, False), "t07p09": (0.7, True),
           "t10p09": (1.0, True)}
TEMPS = ("kl_temp", "tv_temp", "restricted_tv_temp")
TOL = 1e-12
KKT_TOL = 1e-10
CAP = 1200
SEEDS = (101, 202)
FILES = tuple("artifacts/" + name for name in (
    "formal.py", "formal_metrics.json", "formal_audit.json", "frozen_fits.json",
    "replay_prompt_scores.csv", "live_rollout_audit.csv", "live_metrics.json",
    "b8_reference.py", "b8_independent_audit.json"))
AUDIT = {"experiment_id": "E004", "round": 4, "checks": {}, "input_discrepancies": {},
         "clipping": {}, "nucleus_sensitivity": {}, "online": {},
         "tolerances": {"probability_score_simplex_and_breakpoint": TOL,
                        "kkt": KKT_TOL, "fit_objective_tie": TOL}}
GRID = np.array([0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50,
                 0.55, 0.60, 0.70, 0.80, 0.90, 1.00, 1.10, 1.20, 1.35, 1.50])


def read_json(path):
    return json.loads(path.read_text())


def write_json(path, value):
    temp = SCRATCH / (path.name + ".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def require(name, condition, evidence=None):
    passed = bool(condition)
    AUDIT["checks"][name] = {"passed": passed, "evidence": evidence}
    if not passed:
        raise ValueError(f"Mandatory check failed: {name}")


def frontier_fixtures():
    rows = """
2 0 low 1/2 1/2 1/2 0 1
2 0 interior 2/3 2/3 5/9 1/9 6/5
2 0 high 1 1 1 0 1
2 0 max_gap 3/4 3/4 5/8 1/8 6/5
2 7/27 low 1/2 17/27 17/27 0 1
2 7/27 interior 2/3 61/81 163/243 20/243 183/163
2 7/27 high 1 1 1 0 1
2 7/27 max_gap 3/4 22/27 13/18 5/54 44/39
4 0 low 1/4 1/4 1/4 0 1
4 0 interior 2/3 2/3 13/27 5/27 18/13
4 0 high 1 1 1 0 1
4 0 max_gap 5/8 5/8 7/16 3/16 10/7
4 7/27 low 1/4 4/9 4/9 0 1
4 7/27 interior 2/3 61/81 449/729 100/729 549/449
4 7/27 high 1 1 1 0 1
4 7/27 max_gap 5/8 13/18 7/12 5/36 26/21
4 0 max_ratio 1/2 1/2 1/3 1/6 3/2
4 7/27 max_ratio 11/20 2/3 8/15 2/15 5/4
"""
    one, two = F(1), F(2)
    for line in rows.strip().splitlines():
        dim, floor_total, case, *values = line.split()
        v, t = F(dim), F(floor_total)
        w, a_table, mean_table, gap_table, ratio_table = map(F, values)
        ranks = range(1, int(v) + 1)
        targets = [[t / v + (one - t) * F(r == j) for r in ranks] for j in ranks]
        weights = [w] + [(one - w) / (v - one)] * (len(ranks) - 1)
        mean = [sum(weight * row[r - 1] for weight, row in zip(weights, targets)) for r in ranks]

        def weighted_overlap(proposal):
            return sum(weight * sum(min(p, q) for p, q in zip(row, proposal))
                       for weight, row in zip(weights, targets))

        a = weighted_overlap(targets[0])
        m = weighted_overlap(mean)
        g, ratio = a - m, a / m
        d = one + (v - one) * t
        b = (v - one) * (one - t)
        c0, c1, c2 = d / b, -two * d / b, v / b
        frontier = c0 + c1 * a + c2 * a**2
        name = f"frontier:{v}:{t}:{case}"
        require(name, (a, m, g, ratio) == (a_table, mean_table, gap_table, ratio_table)
                and one / v <= w <= one and d / v <= a <= one
                and a == t + (one - t) * w
                and m == t + ((a - t)**2 + (one - a)**2 / (v - one)) / (one - t)
                and m == frontier and m > F(0),
                {"w": str(w), "a": str(a), "M": str(m), "G": str(g), "R": str(ratio),
                 "F_at_a": str(frontier), "mean": list(map(str, mean)),
                 "optimum": list(map(str, targets[0]))})
        if case == "max_gap":
            left = (gap_table + c0, c1 - one, c2)
            square = (c2 * a_table**2, -two * c2 * a_table, c2)
        elif case == "max_ratio":
            require(name + ":positive_ratio", ratio_table > F(0))
            left = (ratio_table * c0, ratio_table * c1 - one, ratio_table * c2)
            square = (ratio_table * c2 * a_table**2, -two * ratio_table * c2 * a_table, ratio_table * c2)
        else:
            continue
        require(name + ":square", d / v <= a_table <= one and left == square
                and c0 + c1 * (d / v) + c2 * (d / v)**2 == d / v > F(0)
                and -c1 / (two * c2) == d / v,
                {"polynomial_coefficients": list(map(str, left)),
                 "square_coefficients": list(map(str, square)), "interval": [str(d / v), str(one)]})

    values = (F(11, 20), F(19, 20))
    weights = (F(3, 4), F(1, 4))
    median = next(value for index, value in enumerate(values) if sum(weights[:index + 1]) >= F(1, 2))
    mean = sum(value * weight for value, weight in zip(values, weights))
    matched = F(3, 5)
    require("binary_temperature_reversal", (median, matched, mean) == (F(11, 20), F(3, 5), F(13, 20))
            and F(1, 2) < median < matched < mean,
            {"median": str(median), "matched": str(matched), "mean": str(mean),
             "positive_margin": True, "tv_ordering": "warmer", "kl_ordering": "colder"})


def proposal_error(q):
    return float(np.max(np.abs(q.sum(axis=-1) - 1)))


def check_proposal(q, label):
    error = proposal_error(q)
    require(f"{label}:simplex", np.isfinite(q).all() and np.all(q >= 0) and error <= TOL, error)


def exact_waterfill(p):
    if not np.any(p):
        return np.full(p.shape[1], 1 / p.shape[1])
    n, width = p.shape
    ends = np.sort(p, axis=0)
    starts = np.vstack((np.zeros(width), ends[:-1]))
    row, rank = np.nonzero(ends > starts)
    starts, ends = starts[row, rank], ends[row, rank]
    order = np.lexsort((starts, rank, row))
    ranks = rank[order]
    lengths = ends[order] - starts[order]
    cumulative = np.cumsum(lengths, dtype=np.longdouble)
    full = int(np.searchsorted(cumulative, 1.0, side="right"))
    q = np.zeros(width)
    np.maximum.at(q, ranks[:full], ends[order[:full]])
    if full < len(order):
        remaining = max(0.0, 1.0 - math.fsum(q))
        q[ranks[full]] = min(ends[order[full]], starts[order[full]] + remaining)
    else:
        for coordinate in range(width):
            remaining = 1.0 - math.fsum(q)
            if remaining <= 0:
                break
            q[coordinate] += min(remaining, 1.0 - q[coordinate])
    return q


def check_kkt(p, q, label):
    check_proposal(q, label)
    lower = (p > q + TOL).mean(axis=0)
    upper = (p >= q - TOL).mean(axis=0)
    # At 0 only the right derivative binds, and at 1 only the left binds.
    max_right = float(np.max(lower[q < 1], initial=0))
    min_left = float(np.min(upper[q > 0], initial=1))
    require(f"{label}:atom_aware_kkt", max_right <= min_left + KKT_TOL,
            {"interval_lower": max_right, "interval_upper": min_left,
             "simplex_error": proposal_error(q)})


def overlap(p, q):
    return np.minimum(p, q).sum(axis=-1)


def fraction_vertex_maximum(rows):
    width = len(rows[0])
    values = [sorted({F(0), F(1)} | {row[r] for row in rows}) for r in range(width)]
    best = F(0)
    visited = 0
    for free in range(width):
        fixed = [r for r in range(width) if r != free]
        for chosen in itertools.product(*(values[r] for r in fixed)):
            remainder = F(1) - sum(chosen)
            if F(0) <= remainder <= F(1):
                candidate = list(chosen)
                candidate.insert(free, remainder)
                gain = sum(sum(min(value, q) for value, q in zip(row, candidate))
                           for row in rows) / len(rows)
                best = max(best, gain)
                visited += 1
    return best, visited


def check_solver_fixtures():
    examples = [
        ("ties", (("1/2", "1/2", "0"), ("1/2", "0", "1/2")), F(3, 4)),
        ("zero_mass", (("0", "0", "0"), ("0", "0", "0")), F(0)),
        ("leftover_mass", (("1/4", "0", "1/8"), ("0", "1/4", "1/8")), F(3, 8)),
    ]
    for label, values, expected in examples:
        rows = [list(map(F, row)) for row in values]
        optimum, visited = fraction_vertex_maximum(rows)
        p = np.array(rows, dtype=np.float64)
        q = exact_waterfill(p)
        check_kkt(p, q, label)
        actual = float(overlap(p, q).mean())
        require(f"vertex_fixture:{label}", optimum == expected and abs(actual - float(optimum)) <= TOL,
                {"expected": str(expected), "reference_max": str(optimum), "vertices_visited": visited,
                 "objective": actual, "q": q.tolist()})


def log_softmax(draft, tau):
    z = draft / tau
    z -= z.max(axis=1, keepdims=True)
    return z - np.log(np.exp(z).sum(axis=1, keepdims=True))


def fit_temperatures(p, draft, label):
    ce, tv = [], []
    for tau in GRID:
        log_q = log_softmax(draft, tau)
        q = np.exp(log_q)
        check_proposal(q, f"{label}:grid:{tau:.2f}")
        ce.append(float(-(p * log_q).sum(axis=1).mean()))
        tv.append(float(overlap(p, q).mean()))
    kl_index = next(i for i, obj in enumerate(ce) if obj - min(ce) <= TOL)
    tv_index = next(i for i, obj in enumerate(tv) if max(tv) - obj <= TOL)
    allowed = tv[:kl_index + 1]
    restricted_index = next(i for i, obj in enumerate(allowed) if max(allowed) - obj <= TOL)
    chosen = [float(GRID[i]) for i in (kl_index, tv_index, restricted_index)]
    ordering = "warmer" if tv_index > kl_index else "colder" if tv_index < kl_index else "equal"
    return {"grid": GRID.tolist(), "fit_cross_entropy": ce, "fit_overlap": tv,
            "selected": dict(zip(TEMPS, chosen)), "tv_vs_kl_ordering": ordering,
            "restricted_grid": GRID[:kl_index + 1].tolist()}


def check_inputs():
    spec = WORK / "inputs/experiment_spec.json"
    require("spec_digest", digest(spec) == read_json(WORK / "inputs/spec_frozen.json")["spec_sha256"],
            digest(spec))
    protocol = read_json(spec)
    require("frozen_caps_sampling_and_files",
            protocol["resource_caps"] == {"max_cpu_threads": 1, "max_gpu_hours": 0,
                                          "max_memory_mib": 2048, "max_runtime_s": CAP}
            and protocol["sampling_protocol"] == {"n_per_seed": 1, "seeds": list(SEEDS)}
            and set(FILES).issubset(protocol["required_artifacts"])
            and protocol["experiment_id"] == "E004")
    manifest = read_json(PRIOR / "execution_manifest.json")
    source = PRIOR / "implementation/artifacts/pilot.py"
    expected = next(row["sha256"] for row in manifest["artifact_files"]
                    if row["path"] == "artifacts/pilot.py")
    require("reused_E001_source_digest", digest(source) == expected, expected)
    e002_manifest = read_json(E002 / "execution_manifest.json")
    listed = {item["path"]: item for item in e002_manifest["artifact_files"]}
    old_source = E002 / "implementation/artifacts/formal.py"
    old_audit = E002 / "implementation/artifacts/formal_audit.json"
    require("E002_manifest_source", e002_manifest["exit_code"] == 0
            and digest(old_source) == listed["artifacts/formal.py"]["sha256"] == E002_SOURCE_SHA
            and any(x["path"] == "formal.py" and x["sha256"] == E002_SOURCE_SHA
                    for x in e002_manifest["source_files"]), E002_SOURCE_SHA)
    require("E002_manifest_audit", digest(old_audit) == listed["artifacts/formal_audit.json"]["sha256"])
    prev = read_json(old_audit)
    require("E002_spec_digest", digest(E002 / "experiment_spec.json")
            == read_json(E002 / "spec_frozen.json")["spec_sha256"])
    prior_records = ("execution_manifest.json", "implementation_audit.json", "evidence_validation.json",
                     "interpretation.json", "verifier_result.json")
    e001_records = {name: read_json(PRIOR / name) for name in prior_records}
    e002_records = {name: read_json(E002 / name) for name in prior_records}
    require("verified_prior_execution_metadata", e001_records["execution_manifest.json"]["exit_code"] == 0
            and e001_records["evidence_validation.json"]["passed"]
            and all(x["result"] == "pass" for x in e001_records["implementation_audit.json"]["checks"])
            and e002_records["evidence_validation.json"]["passed"]
            and any(x["check"] == "deviations_declared" and "scalar_q=None" in x["evidence"]
                    for x in e002_records["implementation_audit.json"]["checks"])
            and e002_records["interpretation.json"]["skipped"] == "audit_invalid"
            and e002_records["verifier_result.json"]["verdict"] == "inconclusive")
    paths = [WORK / "inputs/exp_prompt.md", spec, WORK / "inputs/spec_frozen.json",
             WORK / "formal.py", WORK / "b8_reference.py", source,
             ARCHIVE / "prompts_160.json",
             ARCHIVE / "scripts/collect_spec_corpus.py", ARCHIVE / "scripts/run_live_spec_gb300.py"]
    paths.extend(PRIOR / name for name in prior_records)
    paths.extend(E002 / name for name in (*prior_records, "experiment_spec.json", "spec_frozen.json", "exp_prompt.md"))
    paths.extend((old_source, old_audit))
    require("prompt_bank_digest_matches_E002", digest(ARCHIVE / "prompts_160.json")
            == prev["source_sha256"][str(ARCHIVE / "prompts_160.json")])
    AUDIT["source_sha256"] = {str(path): digest(path) for path in paths}
    AUDIT["archive_sha256"] = {}
    meta, live_meta = {}, {}
    for family in FAMILIES:
        for suffix, key, output in (("_meta.json", "npz_sha256", meta),
                                     ("_live_meta.json", "jsonl_sha256", live_meta)):
            path = ARCHIVE / (family + suffix)
            output[family] = read_json(path)
            AUDIT["source_sha256"][str(path)] = digest(path)
        for suffix, expected in (("_corpus.npz", meta[family]["npz_sha256"]),
                                 ("_live_spec.jsonl", live_meta[family]["jsonl_sha256"])):
            name = family + suffix
            actual = digest(ARCHIVE / name)
            AUDIT["archive_sha256"][name] = {"actual": actual, "expected": expected,
                                            "E002": prev["archive_sha256"][name]["actual"]}
            require(f"digest:{name}", actual == expected == prev["archive_sha256"][name]["actual"]
                    == prev["archive_sha256"][name]["expected"])
    return meta, live_meta, prev["split"]


def prompt_split():
    bank = read_json(ARCHIVE / "prompts_160.json")
    wrappers = {
        "math": ("gsm8k", "Solve the following math problem step by step and give the final numerical answer."),
        "code": ("mbpp", "Write a clean, well-structured Python function for the following specification and explain edge cases."),
        "science_qa": ("arc", "Answer the multiple-choice science question and briefly explain your reasoning."),
        "open_ended": ("dolly", None),
    }
    datasets = {
        "math": "openai/gsm8k:main:test", "code": "google-research-datasets/mbpp:sanitized:test",
        "science_qa": "allenai/ai2_arc:ARC-Challenge:test",
        "open_ended": "databricks/databricks-dolly-15k:train",
    }
    prompts = []
    for i, row in enumerate(bank):
        domain = row["domain"]
        key, wrapper = wrappers[domain]
        raw = row["text"]
        if wrapper is not None:
            prefix, separator, raw = raw.partition("\n\n")
            require(f"wrapper:{i}", bool(separator) and prefix == wrapper)
        if domain == "science_qa":
            options = list(re.finditer(r"\n[A-D1-4]\. ", raw))
            require(f"science_options:{i}", raw.startswith("Question: ") and len(options) == 4)
            raw = raw[len("Question: "):options[0].start()]
        index = row["source_index"]
        full = hashlib.sha256(f"{key}:{index}:{raw}".encode("utf-8")).hexdigest()
        require(f"prompt_hash:{i}", full[:16] == row["hash"] and row["prompt_id"] == f"{key}_{index}"
                and datasets[domain] == row["source_dataset"], full)
        prompts.append({**{key: value for key, value in row.items() if key != "text"},
                        "prompt_idx": i, "verified_sha256": full})
    require("unique_prompt_ids_and_sources", len(prompts) == 160
            and len({p["prompt_id"] for p in prompts}) == 160
            and len({p["verified_sha256"] for p in prompts}) == 160
            and len({(p["source_dataset"], p["source_index"]) for p in prompts}) == 160)
    pilot, formal, live = {}, {}, []
    for domain in sorted(wrappers):
        group = [p for p in prompts if p["domain"] == domain]
        require(f"ordered_split:{domain}", [p["split"] for p in group] == ["pilot"] * 10 + ["formal"] * 30
                and [p["hash"] for p in group] == sorted(p["hash"] for p in group))
        pilot[domain] = [p["prompt_idx"] for p in group[:10]]
        formal[domain] = [p["prompt_idx"] for p in group[10:]]
        live.extend(formal[domain][:6])
    AUDIT["split"] = {"rows": prompts, "pilot": pilot, "formal": formal, "live_schedule": live,
                      "sha256": hashlib.sha256(json.dumps(prompts, sort_keys=True).encode()).hexdigest()}
    AUDIT["prior_exposure"] = {
        "E001": "All 40 pilot prompts scored across its two splits; zero formal prompts scored and zero live records parsed.",
        "E002": "Nominal formal and live outputs on these panels were previously exposed. Its "
                "mandatory B8 independence check failed. No previous fit or score initializes E004.",
        "older_pilot_work": "E001 documents replay exposure in earlier pilot experiments on this archive.",
        "archived_live": "Runner fit on all 40 pilot prompts and measured the first six formal prompts per domain independently.",
        "live_prompt_indices": live,
        "formal_indices_outside_live": sorted(set(itertools.chain.from_iterable(formal.values())) - set(live)),
    }
    return prompts, pilot, formal, live


def load_family(family, meta):
    with np.load(ARCHIVE / f"{family}_corpus.npz", allow_pickle=False) as bundle:
        data = dict(bundle)
    ids, pos = data["prompt_idx"], data["pos_idx"]
    require(f"{family}:valid_prompt_indices", np.issubdtype(ids.dtype, np.integer)
            and np.issubdtype(pos.dtype, np.integer) and np.all((ids >= 0) & (ids < 160)))
    counts = np.bincount(ids, minlength=160)
    order = np.lexsort((pos, ids))
    starts = np.r_[0, counts.cumsum()[:-1]]
    require(f"{family}:row_integrity",
            np.array_equal(pos[order], np.arange(len(ids)) - np.repeat(starts, counts))
            and np.all(counts > 0) and counts.tolist() == meta["prompt_lengths"]
            and len(ids) == meta["n_tokens"] and meta["n_prompts"] == 160
            and meta["pair_key"] == family and meta["top_k"] == 64
            and meta["temps"] == [0.2, 0.5, 0.7, 1.0]
            and meta["nucleus_temps"] == [0.7, 1.0] and meta["nucleus_p"] == 0.9
            and meta["trajectory_sampling"]["temperature"] == 0.8,
            {"row_count": len(ids), "prompt_token_counts": counts.tolist()})
    rank = data["t_argmax_rank"]
    draft, target = data["d_top_z"], data["t_at_d_z"]
    require(f"{family}:stored_rank_integrity",
            draft.shape == target.shape == (len(ids), 64) and target.dtype == np.float16
            and np.isfinite(draft).all() and np.isfinite(target).all()
            and np.all(draft[:, :-1] >= draft[:, 1:]) and rank.shape == ids.shape
            and np.issubdtype(rank.dtype, np.integer) and np.all((rank >= -1) & (rank < 64))
            and all(np.isfinite(array).all() and array.shape == ids.shape
                    for name, array in data.items() if "_T" in name))
    return {name: value[order] for name, value in data.items()}, order


def clipped(raw):
    totals = raw.sum(axis=1)
    over = totals > 1
    p = raw.copy()
    p[over] /= totals[over, None]
    bad = p.sum(axis=1) > 1
    corrected = bad.copy()
    while bad.any():
        p[bad] = np.nextafter(p[bad], 0)
        bad = p.sum(axis=1) > 1
    if not (np.isfinite(raw).all() and (p >= 0).all() and (p.sum(axis=1) <= 1).all()
            and np.array_equal(p[~over], raw[~over])):
        raise ValueError("Clipped archive row invariant")
    return p, totals, corrected


def clipping_stats(totals, corrected, keep):
    excess = totals[keep] - 1
    return {"rows": len(excess), "over_one_count": int((excess > 0).sum()),
            "max_raw_excess": float(excess.max(initial=0)),
            "above_1e_4_count": int((excess > 1e-4).sum()),
            "rounding_corrected_rows": int(corrected[keep].sum())}


def reconstructed(data, regime, role="t"):
    temp, nucleus = REGIMES[regime]
    z = data["t_at_d_z" if role == "t" else "d_top_z"]
    if temp == 0:
        p = np.zeros(z.shape)
        rank = data["t_argmax_rank"] if role == "t" else np.zeros(len(z), dtype=int)
        present = rank >= 0
        p[np.flatnonzero(present), rank[present]] = 1
        return p, p.sum(axis=1), np.zeros(len(z), dtype=bool), None, {}
    scaled = z.astype(np.float64) / temp
    if not nucleus or role == "d":
        p, totals, corrected = clipped(np.exp(scaled - data[f"{role}_lse_T{temp}"][:, None]))
        return p, totals, corrected, None, {}
    threshold = data[f"t_nuc90_thresh_T{temp}"].astype(np.float64)[:, None]
    cutoff = threshold - 1e-6
    mask = scaled >= cutoff
    exp = np.exp(scaled - data[f"t_nuc90_lse_T{temp}"][:, None])
    p, totals, corrected = clipped(np.where(mask, exp, 0))
    lower = np.nextafter(z, np.float16(-np.inf)).astype(np.float64)
    upper = np.nextafter(z, np.float16(np.inf)).astype(np.float64)
    alternate = {}
    for name, membership in (("strict", scaled >= threshold),
                             ("lower_endpoint", (scaled + lower / temp) / 2 >= cutoff),
                             ("upper_endpoint", (scaled + upper / temp) / 2 >= cutoff)):
        alternate[name] = (*clipped(np.where(membership, exp, 0)), membership != mask)
    return p, totals, corrected, mask, alternate


def scalar_target(data, regime, indices):
    temp, nucleus = REGIMES[regime]
    if temp == 0:
        return np.array([[float(j == rank) for j in range(64)]
                         for rank in data["t_argmax_rank"][indices]])
    rows = data["t_at_d_z"][indices].tolist()
    lse = data[f"t_nuc90_lse_T{temp}" if nucleus else f"t_lse_T{temp}"][indices].tolist()
    thresholds = data[f"t_nuc90_thresh_T{temp}"][indices].tolist() if nucleus else [None] * len(rows)
    result = []
    for row, partition, threshold in zip(rows, lse, thresholds):
        values = [math.exp(z / temp - partition)
                  if threshold is None or z / temp >= threshold - 1e-6 else 0.0 for z in row]
        total = math.fsum(values)
        if total > 1:
            values = [x / total for x in values]
            while math.fsum(values) > 1:
                values = [math.nextafter(x, 0) for x in values]
        result.append(values)
    return np.array(result)


def scalar_temperature(draft, tau):
    result = []
    for row in draft.tolist():
        scaled = [z / tau for z in row]
        peak = max(scaled)
        shifted = [z - peak for z in scaled]
        log_z = math.log(math.fsum(math.exp(z) for z in shifted))
        result.append([math.exp(z - log_z) for z in shifted])
    return np.array(result)


def scalar_overlap(p, q):
    return np.array([math.fsum(min(a, b) for a, b in zip(row_p, row_q))
                     for row_p, row_q in zip(p.tolist(), q.tolist())])


def margin_fit(margin, width):
    raw = np.quantile(margin, np.arange(1, width) / width, method="linear")
    cuts = np.unique(raw)
    removed = []
    while True:
        bins = np.searchsorted(cuts, margin, side="right")
        counts = np.bincount(bins, minlength=len(cuts) + 1)
        empty = np.flatnonzero(counts == 0)
        if not len(empty):
            break
        boundary = min(int(empty[0]), len(cuts) - 1)
        removed.append(float(cuts[boundary]))
        cuts = np.delete(cuts, boundary)
    return cuts, bins, {"requested_bins": width, "effective_bins": len(counts),
                        "fit_quantiles": raw.tolist(), "removed_empty_boundaries": removed,
                        "occupancy": counts.tolist(), "edges": cuts.tolist(),
                        "outer_bounds": ["-infinity", "+infinity"]}


def mean_proposal(p):
    mean = p.mean(axis=0)
    return mean / mean.sum() if np.any(mean) else np.full(64, 1 / 64)


def solve(p, label):
    q = exact_waterfill(p)
    check_kkt(p, q, label)
    return q


def bin_policy(p, margin, width, label, staged=None):
    cuts, bins, info = margin_fit(margin, width)
    eq, kl, fallbacks = [], [], []
    for i in range(len(cuts) + 1):
        subset = p[bins == i]
        key = f"{label}:bin{i}"
        empty = len(subset) == 0
        fit_rows = p if empty else subset
        eq.append(solve(fit_rows, key))
        kl.append(mean_proposal(fit_rows))
        fallbacks.append("pooled_all_fit" if empty else
                         "uniform_zero_mass" if not np.any(fit_rows) else "none")
        if staged is not None:
            approx = staged(subset).astype(np.float64)
            approx /= approx.sum()
            check_proposal(approx, key + ":staged")
            exact, approximation = (float(overlap(subset, q).mean()) for q in (eq[-1], approx))
            require(key + ":exact_at_least_staged", exact + TOL >= approximation)
            AUDIT["staged_solver"]["fit_objective_gaps"][key] = {
                "rows": len(subset), "exact_objective": exact, "normalized_staged_objective": approximation,
                "exact_minus_staged": exact - approximation}
    eq, kl = np.array(eq), np.array(kl)
    check_proposal(kl, label + ":KL")
    return {**info, "eq": eq.tolist(), "kl": kl.tolist(),
            "midpoint": ((eq + kl) / 2).tolist(), "fallback_by_bin": fallbacks,
            "fallback": "Pooled rows within fit if empty; shared uniform for zero target mass. Empty bins removed."}


QUANTILES = np.linspace(0, 1, 101)


def probability_edges(base):
    positive = base[base > 1e-6]
    if len(positive):
        inner = np.quantile(positive, np.arange(1, 16) / 16, method="linear")
    else:
        inner = np.geomspace(1e-4, 0.99, 15)
    return np.unique(np.r_[0, inner, 1.0001])


def probability_bins(edges, base):
    return np.searchsorted(edges, base, side="right") - 1


def cq_tables(edges, p, bins, threshold, pilot=None, stratified=False):
    groups = [slice(0, 1), slice(1, None)] if stratified else [slice(None)]
    centers = (edges[:-1] + np.minimum(edges[1:], 1)) / 2
    tables = np.broadcast_to(centers[None, :, None], (len(groups), len(centers), 101)).copy()
    if pilot is not None:
        tables[:] = pilot
    counts = []
    for group, ranks in enumerate(groups):
        b, target = bins[:, ranks], p[:, ranks]
        counts.append(np.bincount(b.ravel(), minlength=len(centers)))
        for j in np.flatnonzero(counts[-1] >= threshold):
            tables[group, j] = np.quantile(target[b == j], QUANTILES, method="linear")
    if not (np.isfinite(tables).all() and np.all((tables >= 0) & (tables <= 1))
            and np.all(np.diff(tables, axis=-1) >= -TOL)):
        raise ValueError("Invalid CQWF table")
    return tables, np.array(counts)


def cq_proposal(tables, bins):
    group = np.zeros(64, dtype=int)
    if len(tables) == 2:
        group[1:] = 1
    lower = np.zeros(len(bins), dtype=int)
    upper = np.full(len(bins), 100, dtype=int)
    while np.any(lower < upper):
        middle = (lower + upper) // 2
        crosses = tables[group, bins, middle[:, None]].sum(axis=1) >= 1
        active = lower < upper
        upper[active & crosses] = middle[active & crosses]
        lower[active & ~crosses] = middle[active & ~crosses] + 1
    high = tables[group, bins, lower[:, None]]
    low = tables[group, bins, np.maximum(lower - 1, 0)[:, None]]
    sum_low, sum_high = low.sum(axis=1), high.sum(axis=1)
    interpolate = (lower > 0) & (sum_low <= 1) & (sum_high >= 1) & (sum_high - sum_low > 1e-8)
    weight = ((1 - sum_low[interpolate]) / (sum_high[interpolate] - sum_low[interpolate]))[:, None]
    high[interpolate] = (1 - weight) * low[interpolate] + weight * high[interpolate]
    sums = high.sum(axis=1)
    fallback = sums <= 1e-9
    high[~fallback] /= sums[~fallback, None]
    high[fallback] = 0
    high[fallback, 0] = 1
    return high, fallback


def fit_all(meta, pilot, staged):
    frozen = {"fit_prompt_indices_by_domain": pilot, "quantile_grid": QUANTILES.tolist(),
              "calibration_indices": {}, "families": {}, "warmer_subset": {}}
    fit_ids = sorted(itertools.chain.from_iterable(pilot.values()))
    for family, family_meta in meta.items():
        full, order = load_family(family, family_meta)
        keep = np.isin(full["prompt_idx"], fit_ids)
        d = {key: value[keep] for key, value in full.items()}
        permutation = np.random.Generator(np.random.PCG64(42)).permutation(len(d["prompt_idx"]))
        sizes = [25, 50, 100, 250, 500, 1000, len(permutation)]
        frozen["calibration_indices"][family] = {
            "permutation_archive_row_indices": order[keep][permutation].tolist(),
            "sizes": sizes, "rng": "Independent PCG64(42) permutation per family, ascending prompt_idx,pos_idx before permutation"}
        z = d["d_top_z"].astype(np.float64)
        margin = z[:, 0] - z[:, 1]
        family_fits = frozen["families"][family] = {}
        for regime in REGIMES:
            label = f"{family}:{regime}"
            p, _, _, _, _ = reconstructed(d, regime)
            base, _, _, _, _ = reconstructed(d, regime, "d")
            edges = probability_edges(base)
            pbins = probability_bins(edges, base)
            cq, cq_counts = cq_tables(edges, p, pbins, 5)
            strat, strat_counts = cq_tables(edges, p, pbins, 5, stratified=True)
            fit = family_fits[regime] = {
                "fit_rows": len(p), "fit_prompt_indices": fit_ids,
                "margins": {str(width): bin_policy(p, margin, width, label + f":B{width}",
                                                  staged if width == 8 else None)
                            for width in (1, 4, 8, 16)},
                "temperature": fit_temperatures(p, z, label),
                "cq_edges": edges.tolist(), "cq": cq.tolist(), "cq_strat": strat.tolist(),
                "cq_counts": cq_counts.tolist(), "cq_strat_counts": strat_counts.tolist(),
                "transfer": {}, "curves": {},
            }
            for domain, domain_ids in pilot.items():
                local = np.isin(d["prompt_idx"], domain_ids)
                fit["transfer"][domain] = {}
                for name, mask in (("other_domains", ~local), ("destination", local)):
                    key = f"{label}:{domain}:{name}"
                    fit["transfer"][domain][name] = {
                        "fit_prompt_indices": np.unique(d["prompt_idx"][mask]).tolist(),
                        "fit_rows": int(mask.sum()),
                        "margin": bin_policy(p[mask], margin[mask], 8, key),
                        "temperature": fit_temperatures(p[mask], z[mask], key)}
            for size in sizes:
                rows = permutation[:size]
                fit["curves"][str(size)] = {
                    "EQWF": solve(p[rows], label + f":curve:{size}").tolist(),
                    "KL-Mean": mean_proposal(p[rows]).tolist(),
                    "theorem_3_iid_population_regret_bound": math.sqrt(2 * math.log(2 * 64 / 0.05) / size)}
            print("frozen", label, flush=True)
    for regime in REGIMES:
        frozen["warmer_subset"][regime] = [
            fam for fam in FAMILIES
            if frozen["families"][fam][regime]["temperature"]["tv_vs_kl_ordering"] == "warmer"]
    return frozen


def primary_proposals(fit, draft, margin):
    eq = fit["margin"]
    bins = np.searchsorted(eq["edges"], margin, side="right")
    proposals = {"EQWF B8": np.array(eq["eq"])[bins], "KL-Mean B8": np.array(eq["kl"])[bins]}
    names = {"kl_temp": "KL-Temp", "tv_temp": "TV-Temp", "restricted_tv_temp": "Restricted TV-Temp"}
    cached = {}
    for name, tau in fit["temperature"]["selected"].items():
        if tau not in cached:
            cached[tau] = np.exp(log_softmax(draft, tau))
        proposals[names[name]] = cached[tau]
    return proposals, bins


def matched_proposal(base, draft, regime):
    if not REGIMES[regime][1]:
        return base, {}
    cum = base.cumsum(axis=1)
    crossing = cum >= .9
    missing = ~crossing[:, -1]
    rank = np.where(missing, 63, crossing.argmax(axis=1))
    retained = np.where(np.arange(64) <= rank[:, None], base, 0)
    totals = retained.sum(axis=1)
    retained[totals > 0] /= totals[totals > 0, None]
    retained[totals == 0, 0] = 1
    cut_tied = (rank < 63) & (draft[np.arange(len(rank)), rank] ==
                             draft[np.arange(len(rank)), np.minimum(rank + 1, 63)])
    return retained, {"missing_crossing": missing, "cutoff_tie": cut_tied, "zero_mass": totals == 0}


def online_proposals(p, margin_bins, prob_bins, fit, label):
    initial_eq = np.array(fit["margins"]["8"]["eq"])
    initial_cq, edges = np.array(fit["cq"]), np.array(fit["cq_edges"])
    eq, cq = initial_eq, initial_cq
    qeq, qcq = np.empty_like(p), np.empty_like(p)
    updates = []
    for start in range(0, len(p), 32):
        stop = min(len(p), start + 32)
        if start:
            window = slice(max(0, start - 256), start)
            buffer = p[window]
            groups = margin_bins[window]
            eq = initial_eq.copy()
            counts = np.bincount(groups, minlength=len(initial_eq))
            for group in np.flatnonzero(counts >= 8):
                eq[group] = solve(buffer[groups == group], f"{label}:{start}:bin{group}")
            cq, entries = cq_tables(edges, buffer, prob_bins[window], 8, pilot=initial_cq)
            updates.append({"first_scored_position_after_update": start,
                            "last_feedback_position": start - 1, "buffer_rows": len(buffer),
                            "eq_margin_counts": counts.tolist(), "cq_entry_counts": entries[0].tolist(),
                            "eq_eligible_rows": int(counts[counts >= 8].sum()),
                            "cq_eligible_entries": int(entries[entries >= 8].sum()),
                            "eq_group_fallbacks": int((counts < 8).sum()),
                            "cq_group_fallbacks": int((entries < 8).sum())})
        qeq[start:stop] = eq[margin_bins[start:stop]]
        qcq[start:stop], fallback = cq_proposal(cq, prob_bins[start:stop])
        if start:
            updates[-1]["cq_rank0_fallback_rows"] = int(fallback.sum())
    return qeq, qcq, updates


def online_fixture():
    p = np.zeros((96, 64))
    p[:, 0] = .4
    p[:, 1] = .6
    base = np.zeros_like(p)
    base[:, 0] = 1
    margins = np.zeros(96, dtype=int)
    edges = probability_edges(base[:32])
    bins = probability_bins(edges, base)
    pilot = {"margins": {"8": {"eq": [solve(p[:32], "online:fixture:pilot").tolist()]}},
             "cq": cq_tables(edges, p[:32], bins[:32], 5)[0].tolist(), "cq_edges": edges.tolist()}
    a, b, updates = online_proposals(p, margins, bins, pilot, "online:fixture")
    changed = p.copy()
    changed[16:64, 0] = .9
    changed[16:64, 1] = .1
    c, d, _ = online_proposals(changed, margins, bins, pilot, "online:fixture:changed")
    require("online_prequential_fixture", np.array_equal(a[:32], c[:32])
            and np.array_equal(b[:32], d[:32]) and not np.array_equal(a[64:], c[64:])
            and not np.array_equal(b[64:], d[64:]) and updates[0]["last_feedback_position"] == 31)


CONTRASTS = {
    "eqwf_gain": ("EQWF B8", "KL-Mean B8"),
    "tv_temp_gain": ("TV-Temp", "KL-Temp"),
    "tv_minus_restricted": ("TV-Temp", "Restricted TV-Temp"),
    "top16_minus_tv": ("TV-Temp+TopK", "TV-Temp"),
    "rank_stratification": ("Rank-Stratified CQWF", "CQWF"),
    "online_eqwf": ("Online-EQWF", "EQWF B8"),
    "online_cqwf": ("Online-CQWF", "CQWF"),
    "midpoint_gain": ("Midpoint B8", "KL-Mean B8"),
    "eqwf_minus_tv": ("EQWF B8", "TV-Temp"),
    "cqwf_minus_eqwf": ("CQWF", "EQWF B8"),
    "cqwf_minus_tv": ("CQWF", "TV-Temp"),
}
CONTRASTS.update({f"B{b}_minus_B8": (f"EQWF B{b}", "EQWF B8") for b in (1, 4, 16)})
PRIMARY_POLICIES = ("EQWF B8", "KL-Mean B8", "TV-Temp", "KL-Temp")
PRIMARY_PAIRS = {name: CONTRASTS[name] for name in ("eqwf_gain", "tv_temp_gain")}
REPLAY_FIELDS = ("panel", "family", "regime", "prompt_idx", "prompt_id", "domain", "policy",
                 "rows", "overlap_sum", "uncovered_sum", "support_sum", "outside_sum",
                 "matched_full_overlap_upper_sum")


def policy_scores(p, q, label, shaped=True, indices=None, scalar_p=None, scalar_q=None,
                  *, independent_b8_required=False):
    parts = label.split(":")
    main_b8 = (len(parts) == 3 and parts[0] in FAMILIES and parts[1] in B8_REGIMES
               and parts[2] in B8_ARMS)
    if independent_b8_required or main_b8:
        require(label + ":independent_B8_reference_present",
                indices is not None and scalar_p is not None and scalar_q is not None
                and not np.shares_memory(q, scalar_q)
                and np.array_equal(indices, np.arange(len(p))) and scalar_q.shape == q.shape)
    if shaped:
        check_proposal(q, label)
    else:
        require(label + ":draft_subprobability", np.isfinite(q).all()
                and (q >= 0).all() and (q.sum(axis=1) <= 1).all())
    aa = overlap(p, q)
    uu = np.maximum(p - q, 0).sum(axis=1)
    error = float(np.max(np.abs(aa + uu - p.sum(axis=1))))
    require(label + ":overlap_uncovered", error <= TOL, error)
    if indices is not None:
        # For secondary table arms, scalar scoring is conditional on frozen proposals.
        ref_q = q[indices] if scalar_q is None else scalar_q
        prob_error = None if scalar_q is None else float(np.max(np.abs(ref_q - q[indices])))
        score_error = float(np.max(np.abs(aa[indices] - scalar_overlap(scalar_p, ref_q))))
        require(label + ":scalar_score", score_error <= TOL and (prob_error is None or prob_error <= TOL),
                {"rows": len(indices), "proposal_error": prob_error, "overlap_error": score_error})
    return aa, uu


def panel_rows(writer, prompts, ids, p, scores, panel, family, regime, upper=None):
    available = np.unique(ids)
    count = np.bincount(ids, minlength=160)
    mass = np.bincount(ids, p.sum(axis=1), minlength=160)
    upper_sum = np.bincount(ids, upper, minlength=160) if upper is not None else None
    result = {}
    for policy, (overlap_rows, uncovered) in scores.items():
        ov = np.bincount(ids, overlap_rows, minlength=160)
        unc = np.bincount(ids, uncovered, minlength=160)
        for i in available:
            writer.writerow((panel, family, regime, int(i), prompts[i]["prompt_id"],
                             prompts[i]["domain"], policy, int(count[i]), ov[i], unc[i], mass[i],
                             count[i] - mass[i], upper_sum[i]
                             if upper_sum is not None and policy == "Matched" else ""))
        result[policy] = np.stack((count, ov, unc, mass), axis=1)
    return result


def summarize_bins(ids, p, scores, bins, width, mask, prompts):
    result = []
    for group in range(width):
        keep = mask & (bins == group)
        n = int(keep.sum())
        policies = {name: {"overlap_sum": float(scores[name][0][keep].sum()),
                           "uncovered_sum": float(scores[name][1][keep].sum())}
                    for name in ("KL-Mean B8", "Midpoint B8", "EQWF B8")}
        endpoint = policies["EQWF B8"]["overlap_sum"] - policies["KL-Mean B8"]["overlap_sum"]
        midpoint = policies["Midpoint B8"]["overlap_sum"] - policies["KL-Mean B8"]["overlap_sum"]
        mass = float(p[keep].sum())
        result.append({"bin": group, "rows": n,
                       "share_of_split_rows": n / int(mask.sum()),
                       "domain_rows": {d: int(sum(prompts[i]["domain"] == d for i in ids[keep]))
                                       for d in sorted({p["domain"] for p in prompts})},
                       "captured_mass_sum": mass, "outside_mass_sum": n - mass,
                       "policies": policies, "endpoint_gain_pp": 100 * endpoint / n if n else None,
                       "midpoint_gain_pp": 100 * midpoint / n if n else None,
                       "midpoint_retention": midpoint / endpoint if endpoint > 0 else None,
                       "midpoint_retention_null_reason": "Nonpositive endpoint gain" if endpoint <= 0 else None,
                       "empty_bin_reason": "No rows assigned" if n == 0 else None,
                       "midpoint_above_endpoint": midpoint > endpoint})
    return result


def score_cell(family, regime, data, fit, prompts, writer, pilot, formal, b8_artifacts):
    label = f"{family}:{regime}"
    temp, nucleus = REGIMES[regime]
    ids = data["prompt_idx"]
    counts = np.bincount(ids, minlength=160)
    draft = data["d_top_z"].astype(np.float64)
    margin = draft[:, 0] - draft[:, 1]
    pmask = np.isin(ids, fit["fit_prompt_indices"])
    fmask = ~pmask
    first_last = np.flatnonzero((data["pos_idx"] == 0) | (data["pos_idx"] == counts[ids] - 1))
    full_primary = regime in B8_REGIMES
    independent_idx = np.arange(len(ids)) if full_primary else first_last
    independent = scalar_target(data, regime, independent_idx)
    p, totals, corrections, membership, alternate = reconstructed(data, regime)
    base, dtotals, dcorr, _, _ = reconstructed(data, regime, "d")
    clipping = AUDIT["clipping"][label] = {}
    for split, keep in (("pilot", pmask), ("formal", fmask)):
        clipping[split] = {"target": clipping_stats(totals, corrections, keep),
                           "draft_base": clipping_stats(dtotals, dcorr, keep)}
        if not nucleus and np.any(totals[keep] - 1 > 1e-4):
            AUDIT["input_discrepancies"][f"{label}:{split}"] = clipping[split]["target"]
    error = float(np.max(np.abs(p[independent_idx] - independent)))
    require(label + ":scalar_reconstruction", error <= TOL,
            {"rows": len(independent), "max_abs_error": error})
    q, bins = primary_proposals({"margin": fit["margins"]["8"], "temperature": fit["temperature"]},
                                draft, margin)
    if full_primary:
        for arm in B8_ARMS:
            require(f"{label}:{arm}:audited_proposal_fingerprint",
                    array_digest(q[arm]) == b8_artifacts["fingerprints"][arm])
    q["Midpoint B8"] = np.array(fit["margins"]["8"]["midpoint"])[bins]
    for width in (1, 4, 16):
        parameters = fit["margins"][str(width)]
        q[f"EQWF B{width}"] = np.array(parameters["eq"])[np.searchsorted(parameters["edges"], margin, side="right")]
    tv16 = np.zeros_like(p)
    tv16[:, :16] = np.exp(log_softmax(draft[:, :16], fit["temperature"]["selected"]["tv_temp"]))
    q["TV-Temp+TopK"] = tv16
    q["Matched"], proxy = matched_proposal(base, draft, regime)
    matched_upper = None
    if not nucleus:
        matched_upper = overlap(p, q["Matched"]) + np.minimum(1 - p.sum(axis=1), 1 - base.sum(axis=1))
    pc = probability_bins(np.array(fit["cq_edges"]), base)
    fallback_counts = {}
    for name, key in (("CQWF", "cq"), ("Rank-Stratified CQWF", "cq_strat")):
        q[name], fallback = cq_proposal(np.array(fit[key]), pc)
        fallback_counts[name] = {s: int(fallback[m].sum()) for s, m in (("pilot", pmask), ("formal", fmask))}
    q["Online-EQWF"] = q["EQWF B8"].copy()
    q["Online-CQWF"] = q["CQWF"].copy()
    updates = AUDIT["online"][label] = {}
    boundaries = np.r_[0, counts.cumsum()]
    for i in sorted(itertools.chain.from_iterable(formal.values())):
        rows = slice(boundaries[i], boundaries[i+1])
        a, b, record = online_proposals(p[rows], bins[rows], pc[rows], fit, f"{label}:online:{i}")
        q["Online-EQWF"][rows], q["Online-CQWF"][rows] = a, b
        updates[str(i)] = {"prompt_rows": int(counts[i]), "updates": record,
                           "first_update_position": record[0]["first_scored_position_after_update"] if record else None,
                           "no_update_reason": None if record else "No position after 32 scored rows"}
    scores = {}
    temperature_names = {"KL-Temp": "kl_temp", "TV-Temp": "tv_temp",
                         "Restricted TV-Temp": "restricted_tv_temp"}
    sample_indices = np.searchsorted(independent_idx, first_last)
    for name, proposal in q.items():
        idx = independent_idx if name in PRIMARY_POLICIES else first_last
        ref = independent if name in PRIMARY_POLICIES else independent[sample_indices]
        scalar_q = None
        if name in temperature_names:
            scalar_q = scalar_temperature(draft[idx], fit["temperature"]["selected"][temperature_names[name]])
        if name == "TV-Temp+TopK":
            scalar_q = np.pad(scalar_temperature(draft[idx, :16], fit["temperature"]["selected"]["tv_temp"]),
                              ((0, 0), (0, 48)))
        independent_b8_required = full_primary and name in B8_ARMS
        if independent_b8_required:
            scalar_q = b8_artifacts["references"][B8_ARMS[name]]
        scores[name] = policy_scores(p, proposal, label + ":" + name, name != "Matched" or nucleus,
                                     idx, ref, scalar_q, independent_b8_required=independent_b8_required)
    if fit["temperature"]["tv_vs_kl_ordering"] == "equal":
        require(label + ":same_scalar_zero_gain", np.array_equal(scores["TV-Temp"][0], scores["KL-Temp"][0]))
    identity = 0.0
    for pair in itertools.chain(CONTRASTS.values(), ((name, "Matched") for name in scores if name != "Matched")):
        a, b = (scores[name] for name in pair)
        identity = max(identity, float(np.max(np.abs((a[0] - b[0]) - (b[1] - a[1])))))
    require(label + ":all_paired_identities", identity <= TOL, identity)
    result = {"fit": {}, "formal": {}, "transfer": {}, "curves": {}, "nucleus_variants": {}}
    bin_stats = {}
    for split, mask in (("fit", pmask), ("formal", fmask)):
        subset = {name: (a[mask], u[mask]) for name, (a, u) in scores.items()
                  if split == "formal" or not name.startswith("Online-")}
        result[split] = panel_rows(writer, prompts, ids[mask], p[mask], subset, split,
                                   family, regime, matched_upper[mask] if matched_upper is not None else None)
        bin_stats[split] = summarize_bins(ids, p, scores, bins, len(fit["margins"]["8"]["eq"]), mask, prompts)
    if matched_upper is not None:
        result["matched_full_overlap_upper"] = np.bincount(ids, matched_upper, minlength=160)
    result["bin_diagnostics"] = bin_stats
    result["matched"] = {"base_interpretation": ("Archived full draft normalization on stored ranks"
                         if temp and not nucleus else "Draft nucleus threshold-crossing archive proxy"
                         if nucleus else "Stored draft rank-0 point mass, resolving draft ties in stored order"),
                         "proxy_counts": {s: {name: int(v[m].sum()) for name, v in proxy.items()}
                                          for s, m in (("pilot", pmask), ("formal", fmask))}}
    result["cq_rank0_fallback_counts"] = fallback_counts
    for domain, ids_domain in formal.items():
        keep = np.isin(ids, ids_domain)
        result["transfer"][domain] = {}
        for name, other in fit["transfer"][domain].items():
            proposals, _ = primary_proposals(other, draft[keep], margin[keep])
            other_scores = {policy: policy_scores(p[keep], proposals[policy],
                           f"{label}:{domain}:{name}:{policy}") for policy in PRIMARY_POLICIES}
            result["transfer"][domain][name] = panel_rows(writer, prompts, ids[keep], p[keep],
                                     other_scores, f"transfer:{domain}:{name}", family, regime)
    for size, parameters in fit["curves"].items():
        names = ("EQWF", "KL-Mean")
        curve = {name: policy_scores(p[fmask], np.array(parameters[name]), f"{label}:curve:{size}:{name}")
                 for name in names}
        result["curves"][size] = panel_rows(writer, prompts, ids[fmask], p[fmask], curve,
                                            f"curve:{size}", family, regime)
    if nucleus:
        sensitivity = AUDIT["nucleus_sensitivity"][label] = {}
        for variant, (p_alt, raw_mass, corrected, changed_ranks) in alternate.items():
            sensitivity[variant] = {}
            result["nucleus_variants"][variant] = {}
            for split, keep in (("fit", pmask), ("formal", fmask)):
                sensitivity[variant][split] = {**clipping_stats(raw_mass, corrected, keep),
                    "membership_changed_rows": int(changed_ranks[keep].any(axis=1).sum()),
                    "membership_changed_ranks": int(changed_ranks[keep].sum())}
                proposed = {name: policy_scores(p_alt[keep], proposal[keep],
                            f"{label}:{variant}:{split}:{name}", name != "Matched" or nucleus)
                            for name, proposal in q.items()
                            if split == "formal" or not name.startswith("Online-")}
                result["nucleus_variants"][variant][split] = panel_rows(
                    writer, prompts, ids[keep], p_alt[keep], proposed, f"nucleus:{variant}:{split}", family, regime)
    return result


def bootstrap(groups):
    rng = np.random.Generator(np.random.PCG64(42))
    weights = np.zeros((2000, 160), dtype=np.float64)
    draws = np.empty((2000, sum(map(len, groups.values()))), dtype="<i4")
    for rep in range(len(weights)):
        pos = 0
        for domain in sorted(groups):
            indices = np.array(sorted(groups[domain]))
            sample = rng.choice(indices, len(indices), replace=True)
            draws[rep, pos:pos+len(sample)] = sample
            weights[rep] += np.bincount(sample, minlength=160)
            pos += len(sample)
    return weights, {"sha256": hashlib.sha256(draws.tobytes()).hexdigest(),
                     "shape": list(draws.shape), "dtype": "<i4", "storage_order": "C",
                     "generation": "2000 replicate-major Generator(PCG64(42)) choice calls per domain stream; "
                                   "visit domains lexicographically; choice(ascending archive indices, domain count, replace=True).",
                     "groups": groups, "shared_across_families_regimes_and_pairs": True}


def interval(reps):
    eligible = np.isfinite(reps)
    n = int(eligible.sum())
    if not n:
        return {"ci95": None, "undefined_replicates": len(reps),
                "interval_null_reason": "No bootstrap replicate with all required denominators positive"}
    return {"ci95": np.percentile(reps[eligible], [2.5, 97.5], method="linear").tolist(),
            "undefined_replicates": len(reps) - n}


def replay_difference(scores, first, second, indices, weights=None):
    a, b = scores[first][indices], scores[second][indices]
    counts = a[:, 0]
    delta = a[:, 1] - b[:, 1]
    point = 100 * float(delta.sum() / counts.sum())
    value = {"point_pp": point, "rows": int(counts.sum()), "prompt_count": len(indices)}
    reps = None
    if weights is not None:
        cols = weights[:, indices]
        reps = 100 * (cols @ delta) / (cols @ counts)
        value.update(interval(reps))
    return value, reps


def point_policies(scores, indices):
    result = {}
    for name, per_prompt in scores.items():
        n, ov, uncovered, mass = per_prompt[indices].sum(axis=0)
        result[name] = {"rows": int(n), "prompts": len(indices), "A64_pct": 100 * ov / n,
                        "uncovered_pct": 100 * uncovered / n, "support_pct": 100 * mass / n,
                        "outside_pct": 100 * (n - mass) / n}
    return result


def replay_summary(cells, frozen, pilot, formal, live, weights):
    complete, primaries, flags = {}, {}, {}
    formal_ids = sorted(itertools.chain.from_iterable(formal.values()))
    fit_ids = sorted(itertools.chain.from_iterable(pilot.values()))
    other = sorted(set(formal_ids) - set(live))
    for regime in REGIMES:
        family_results, per_family_reps = {}, {}
        group = complete[regime] = {"families": family_results, "equal_family": {}, "sensitivity": {},
                                   "calibration_equal_family": {}, "by_domain_equal_family": {}}
        pairs = None
        for fam in FAMILIES:
            cell = cells[fam][regime]
            scores = cell["formal"]
            pairs = {**CONTRASTS, **{f"{name} minus Matched": (name, "Matched")
                                     for name in scores if name != "Matched"}}
            evaluation = family_results[fam] = {
                "formal_policies": point_policies(scores, formal_ids),
                "fit_policies": point_policies(cell["fit"], fit_ids),
                "formal_pairs": {}, "fit_primary_pairs": {}, "domains": {}, "sensitivity": {},
                "transfer": {}, "calibration_curves": {}, "nucleus_variants": {},
                "bin_diagnostics": cell["bin_diagnostics"], "matched": cell["matched"],
                "cq_rank0_fallback_counts": cell["cq_rank0_fallback_counts"]}
            per_family_reps[fam] = {}
            for name, pair in pairs.items():
                value, reps = replay_difference(scores, *pair, formal_ids, weights)
                evaluation["formal_pairs"][name], per_family_reps[fam][name] = value, reps
            for name, pair in PRIMARY_PAIRS.items():
                evaluation["fit_primary_pairs"][name] = replay_difference(cell["fit"], *pair, fit_ids)[0]
            if "matched_full_overlap_upper" in cell:
                for split, idx in (("fit", fit_ids), ("formal", formal_ids)):
                    stat = cell[split]["Matched"][idx].sum(axis=0)
                    evaluation["matched"][split + "_full_overlap_range_pct"] = [
                        100 * stat[1] / stat[0], 100 * cell["matched_full_overlap_upper"][idx].sum() / stat[0]]
            for split in ("fit", "formal"):
                bstats = cell["fit"] if split == "fit" else scores
                idx = fit_ids if split == "fit" else formal_ids
                eq = replay_difference(bstats, *PRIMARY_PAIRS["eqwf_gain"], idx)[0]["point_pp"]
                mid = replay_difference(bstats, *CONTRASTS["midpoint_gain"], idx)[0]["point_pp"]
                evaluation[split + "_midpoint"] = {"gain_pp": mid, "endpoint_gain_pp": eq,
                    "retained_fraction": mid / eq if eq > 0 else None,
                    "retention_null_reason": "Nonpositive endpoint gain" if eq <= 0 else None,
                    "midpoint_above_endpoint": mid > eq}
            for domain, indices in formal.items():
                evaluation["domains"][domain] = {
                    "policies": point_policies(scores, indices),
                    "pairs": {name: replay_difference(scores, *pair, indices, weights)[0]
                              for name, pair in pairs.items()}}
                evaluation["transfer"][domain] = {}
                source_fit = frozen["families"][fam][regime]
                for name, other_scores in {**cell["transfer"][domain], "main": scores}.items():
                    fitted = source_fit if name == "main" else source_fit["transfer"][domain][name]
                    evaluation["transfer"][domain][name] = {
                        "fit_rows": fitted["fit_rows"], "fit_prompt_indices": fitted["fit_prompt_indices"],
                        "evaluation_prompts": len(indices),
                        "policies": point_policies({p: other_scores[p] for p in PRIMARY_POLICIES}, indices),
                        "pairs": {contrast: replay_difference(other_scores, *pair, indices, weights)[0]
                                  for contrast, pair in PRIMARY_PAIRS.items()}}
            for title, indices in (("excluding_live_96", other), ("live_overlap_24", live)):
                evaluation["sensitivity"][title] = {"prompt_count": len(indices),
                    "policies": point_policies(scores, indices),
                    "pairs": {name: replay_difference(scores, *pair, indices)[0] for name, pair in pairs.items()}}
            reference_size = list(cell["curves"])[-1]
            reference = cell["curves"][reference_size]["EQWF"]
            for size, curve in cell["curves"].items():
                compared = {**curve, "all-pilot EQWF": reference}
                evaluation["calibration_curves"][size] = {
                    "fit_rows": int(size), "policies": point_policies(curve, formal_ids),
                    "iid_population_regret_bound_overlap_units": source_fit["curves"][size]["theorem_3_iid_population_regret_bound"],
                    "comparisons": {name: replay_difference(compared, name, "all-pilot EQWF", formal_ids, weights)[0]
                                    for name in curve}}
            for variant, splits in cell["nucleus_variants"].items():
                evaluation["nucleus_variants"][variant] = {}
                for split, var in splits.items():
                    idx = fit_ids if split == "fit" else formal_ids
                    evaluation["nucleus_variants"][variant][split] = {
                        "policies": point_policies(var, idx),
                        "pairs": {name: replay_difference(var, *pair, idx, weights if split == "formal" else None)[0]
                                  for name, pair in pairs.items() if all(a in var for a in pair)}}
        group["warmer_subset"] = frozen["warmer_subset"][regime]
        for name in pairs:
            eligible = group["warmer_subset"] if name == "tv_minus_restricted" else FAMILIES
            if eligible:
                estimates = [family_results[f]["formal_pairs"][name]["point_pp"] for f in eligible]
                reps = np.mean([per_family_reps[f][name] for f in eligible], axis=0)
                group["equal_family"][name] = {"point_pp": float(np.mean(estimates)), **interval(reps),
                                               "families": list(eligible)}
            else:
                group["equal_family"][name] = {"point_pp": None, "ci95": None, "reason": "No warmer fit-defined families"}
        for name in PRIMARY_PAIRS:
            group["calibration_equal_family"][name] = float(np.mean(
                [family_results[f]["fit_primary_pairs"][name]["point_pp"] for f in FAMILIES]))
        for domain, indices in formal.items():
            group["by_domain_equal_family"][domain] = {}
            for name, pair in pairs.items():
                eligible = group["warmer_subset"] if name == "tv_minus_restricted" else FAMILIES
                if eligible:
                    computed = [replay_difference(cells[f][regime]["formal"], *pair, indices, weights) for f in eligible]
                    group["by_domain_equal_family"][domain][name] = {
                        "point_pp": float(np.mean([v["point_pp"] for v, _ in computed])),
                        **interval(np.mean([r for _, r in computed], axis=0))}
                else:
                    group["by_domain_equal_family"][domain][name] = {"point_pp": None, "ci95": None,
                                                                      "reason": "No warmer fit-defined families"}
        for panel in ("excluding_live_96", "live_overlap_24"):
            view = group["sensitivity"][panel] = {}
            for name in pairs:
                eligible = group["warmer_subset"] if name == "tv_minus_restricted" else FAMILIES
                if not eligible:
                    view[name] = {"point_pp": None, "reason": "No warmer fit-defined families"}
                    continue
                values = [family_results[f]["sensitivity"][panel]["pairs"][name] for f in eligible]
                point = float(np.mean([v["point_pp"] for v in values]))
                view[name] = {"point_pp": point, "change_from_full_pp": point - group["equal_family"][name]["point_pp"],
                              "prompt_count": values[0]["prompt_count"],
                              "family_token_counts": {f: v["rows"] for f, v in zip(eligible, values)}}
        if regime in ("t05", "t10"):
            for name, threshold in (("eqwf_gain", 2.), ("tv_temp_gain", 1.5)):
                key = f"{name}_{regime}"
                value = group["equal_family"][name]
                point, (lo, hi) = value["point_pp"], value["ci95"]
                primaries.update({key + "_pp": point, key + "_lcb_pp": lo, key + "_ucb_pp": hi})
                flags[key] = {"point_pp": point, "point_threshold": threshold, "point_pass": point >= threshold,
                              "positive_lcb_pass": lo > 0, "ci95_pp": [lo, hi]}
    return complete, primaries, flags


LIVE_METHODS = ("matched", "kl_temp", "tv_temp", "eqwf", "cqwf", "online_cqwf")
LIVE_PAIRS = tuple((method, "matched") for method in LIVE_METHODS[1:]) + (
    ("tv_temp", "kl_temp"), ("online_cqwf", "cqwf"))
LIVE_REGIMES = {
    "T0.5_p1.0": (0.5, 1.0), "T1.0_p1.0": (1.0, 1.0), "T1.0_p0.9": (1.0, 0.9)}
TIMING_FIELDS = ("wall_s", "shape_s", "draft_s", "verify_s")
LIVE_FIELDS = ("pair_key", "regime", "seed", "prompt_id", "domain", "method", "temp", "top_p",
               "generated", "rounds", "accepted_total", "mean_accepted", "block_efficiency",
               "wall_s", "tokens_per_s", "shape_s", "draft_s", "verify_s",
               "post_initial", "capped_post_initial", "E", "C", "round_eligible", "wall_eligible",
               "target_only_subset", "rebuilds_inferred", "source_line") + tuple(
                   f"pos_{kind}_{j}" for kind in ("accepts", "trials") for j in range(1, 6))


def audit_live(metadata, prompts, live):
    runner = ARCHIVE / "scripts/run_live_spec_gb300.py"
    source = runner.read_text()
    tree = ast.parse(source)
    regimes_node = next(node for node in tree.body if isinstance(node, ast.Assign)
                        and any(isinstance(t, ast.Name) and t.id == "REGIMES" for t in node.targets))
    expected = [{"name": key, "temp": t, "top_p": p} for key, (t, p) in LIVE_REGIMES.items()]
    require("live_runner_regimes", ast.literal_eval(regimes_node.value) == expected)
    rules = (
        "for dom in sorted(formal_by_dom):", "live_prompts.extend(formal_by_dom[dom][:6])",
        "for lp in live_prompts[:8]:", 'methods = ["matched", "kl_temp", "tv_temp", "eqwf", "cqwf", "online_cqwf"]',
        "seeds = [101, 202]", "for reg in REGIMES:", "for method in methods:", "for seed in seeds:",
        "for lp in live_prompts:", "seed * 1000 + lp[\"source_index\"]", "online_state.init_online_edges()",
        "online_steps = 0", "if online_steps % 32 == 0:", "cur_gamma = min(gamma, max_new_tokens - generated)",
        "new_toks = draft_toks + [bonus_tok]", "new_toks = draft_toks[:n_acc] + [resampled_tok]",
        "new_toks = new_toks[: eos_pos + 1]", "if int(first_tok.item()) == eos_token_id:",
    )
    require("live_source_schedule_and_accounting", all(rule in source for rule in rules),
            {rule: [i for i, line in enumerate(source.splitlines(), 1) if rule in line] for rule in rules})
    rows = {}
    loss = []
    zeros = []
    seed_counts = {seed: 0 for seed in SEEDS}
    count_events = {"eos": 0, "cap_overrun": 0}
    out_path = OUT / "live_rollout_audit.csv"
    with out_path.open("w", newline="") as out:
        writer = csv.DictWriter(out, LIVE_FIELDS, extrasaction="ignore")
        writer.writeheader()
        for family in FAMILIES:
            meta = metadata[family]
            require(f"{family}:live_metadata",
                    meta["pair_key"] == family and meta["gamma"] == 5 and meta["top_k"] == 64
                    and meta["n_live_prompts"] == 24 and meta["max_new_tokens"] == 96
                    and meta["seeds"] == list(SEEDS) and meta["methods"] == list(LIVE_METHODS)
                    and meta["regimes"] == expected and len(meta["target_only_tok_per_s_samples"]) == 8
                    and all(math.isfinite(x) and x >= 0 for x in (
                        *meta["target_only_tok_per_s_samples"], meta["target_only_tok_per_s_mean"],
                        meta["elapsed_s"]))
                    and set(meta["fitted_pilot_params"]) == set(LIVE_REGIMES)
                    and all(set(fit) == {"kl_tau", "tv_tau"} and all(x in GRID for x in fit.values())
                            for fit in meta["fitted_pilot_params"].values()))
            family_path = ARCHIVE / f"{family}_live_spec.jsonl"
            schedule = list(itertools.product(LIVE_REGIMES, LIVE_METHODS, SEEDS, live))
            with family_path.open() as f:
                for line, (encoded, key) in enumerate(itertools.zip_longest(f, schedule), 1):
                    require(f"{family}:live_line:{line}:exists", encoded is not None and key is not None)
                    regime, method, seed, index = key
                    row = json.loads(encoded)
                    prompt = prompts[index]
                    full_key = (family, regime, method, seed, index)
                    name = f"{family}:live_line:{line}"
                    require(name + ":key", full_key not in rows and
                            (row["pair_key"], row["regime"], row["method"], row["seed"], row["prompt_id"]) ==
                            (family, regime, method, seed, prompt["prompt_id"])
                            and row["domain"] == prompt["domain"]
                            and (row["temp"], row["top_p"]) == LIVE_REGIMES[regime])
                    a, v = row["pos_accepts"], row["pos_trials"]
                    n, r, g = row["accepted_total"], row["rounds"], row["generated"]
                    require(name + ":positions",
                            len(a) == len(v) == 5 and all(type(x) is int for x in (n, r, g, *a, *v))
                            and n == sum(a) and v[0] == r
                            and all(0 <= x <= y <= r for x, y in zip(a, v))
                            and all(v[j] <= a[j-1] for j in range(1, 5))
                            and abs(row["mean_accepted"] - n / max(r, 1)) <= 5.000001e-6
                            and abs(row["block_efficiency"] - (1 + n / max(r, 1))) <= 5.000001e-6)
                    E = r + n - (g - 1)
                    C = max(g - 96, 0)
                    require(name + ":integer_accounting", 1 <= g <= 97 and 0 <= E <= 5 and C in (0, 1)
                            and E + C == r + n - (min(g, 96) - 1)
                            and (r > 0 or g == 1) and (E == 0 or family == "qwen25" and g <= 96))
                    timing = TIMING_FIELDS + (("tokens_per_s",) if "tokens_per_s" in row else ())
                    require(name + ":timing", all(math.isfinite(row[name]) and row[name] >= 0
                                                 for name in timing)
                            and row["shape_s"] <= row["draft_s"]
                            and ("tokens_per_s" in row or r == 0))
                    row.update(post_initial=g-1, capped_post_initial=min(g, 96)-1, E=E, C=C,
                               round_eligible=r > 0, wall_eligible=row["wall_s"] > 0,
                               target_only_subset=index in live[:8], source_line=line,
                               rebuilds_inferred=sum(v)//32 if method == "online_cqwf" else 0)
                    if E or C:
                        loss.append({"family": family, "regime": regime, "method": method, "seed": seed,
                                     "prompt_id": prompt["prompt_id"], "E": E, "C": C})
                    if not r:
                        zeros.append({"family": family, "regime": regime, "method": method, "seed": seed,
                                      "prompt_id": prompt["prompt_id"]})
                    count_events["eos"] += E > 0
                    count_events["cap_overrun"] += C > 0
                    seed_counts[seed] += 1
                    rows[full_key] = row
                    for kind, values in (("accepts", a), ("trials", v)):
                        row.update({f"pos_{kind}_{j}": value for j, value in enumerate(values, 1)})
                    writer.writerow(row)
    require("live_factorial_counts_and_events", len(rows) == 3456 and list(seed_counts.values()) == [1728, 1728]
            and count_events == {"eos": 5, "cap_overrun": 2425}, count_events)
    require("live_target_only_domains", [prompts[i]["domain"] for i in live[:8]] == ["code"] * 6 + ["math"] * 2)
    AUDIT["live"] = {"records": len(rows), "records_by_seed": seed_counts, "zero_round": zeros,
                     "nonzero_loss_records": loss, "loss_event_counts": count_events,
                     "default_loss_terms_for_other_records": {"E": 0, "C": 0},
                     "archived_zero_round_wall_timing": "First token was EOS; wall clock covers early-return prefill path.",
                     "EOS_inferred_from_runner": "Positive E identifies truncation after counting accepts and bonus/residual. "
                                                 "Archive omits token identities and EOS positions.",
                     "cap_rule": "Final draft block is limited by remaining budget, then a fully accepted block adds a bonus."}
    return rows, seed_counts


def live_stat_definitions():
    values = {
        "verifier_accounted_efficiency": (lambda r: r["rounds"] + r["accepted_total"], "rounds", "round_eligible"),
        "as_run_committed_progress": ("post_initial", "rounds", "round_eligible"),
        "capped_committed_progress": ("capped_post_initial", "rounds", "round_eligible"),
        "as_run_throughput": ("post_initial", "wall_s", "wall_eligible"),
        "capped_throughput": ("capped_post_initial", "wall_s", "wall_eligible"),
        "shape_seconds_per_rollout": ("shape_s", None, "wall_eligible"),
        "draft_seconds_per_rollout": ("draft_s", None, "wall_eligible"),
        "verify_seconds_per_rollout": ("verify_s", None, "wall_eligible"),
        "shaping_wall_fraction": ("shape_s", "wall_s", "wall_eligible"),
    }
    for j in range(1, 6):
        a, v = f"pos_accepts_{j}", f"pos_trials_{j}"
        values[f"survival_pos{j}"] = (a, "rounds", "round_eligible")
        values[f"conditional_pos{j}"] = (a, v, "round_eligible")
        values[f"reached_pos{j}_per_round"] = (v, "rounds", "round_eligible")
    return values


def observed_array(rows, indices, statistic, eligible):
    numerator, denominator, _ = statistic
    totals = np.zeros((160, 2))
    for row, i, keep in zip(rows, indices, eligible):
        if keep:
            a = numerator(row) if callable(numerator) else row[numerator]
            b = row[denominator] if denominator is not None else 1
            totals[i] += (a, b)
    return totals


def live_ratio(totals):
    a, b = totals.sum(axis=0).tolist()
    return {"numerator": a, "denominator": b, "rate": a / b if b else None,
            "zero_denominator_reason": None if b else "No eligible exposure for this denominator"}


def live_totals(rows, indices, definitions):
    stats = {}
    for name, definition in definitions.items():
        eligible = [row[definition[2]] for row in rows]
        stats[name] = {"records_eligible": sum(eligible),
                       **live_ratio(observed_array(rows, indices, definition, eligible))}
    eligible = [row for row in rows if row["round_eligible"]]
    positive_wall = [row for row in rows if row["wall_eligible"]]
    return {"records": len(rows), "zero_round": len(rows) - len(eligible), "ratios": stats,
            "sum_E": sum(row["E"] for row in eligible), "sum_C": sum(row["C"] for row in eligible),
            "rounds": sum(row["rounds"] for row in eligible),
            "accepted_total": sum(row["accepted_total"] for row in eligible),
            "shaping_seconds": math.fsum(row["shape_s"] for row in positive_wall),
            "draft_seconds": math.fsum(row["draft_s"] for row in positive_wall),
            "verify_seconds": math.fsum(row["verify_s"] for row in positive_wall),
            "wall_seconds": math.fsum(row["wall_s"] for row in positive_wall),
            "online_rebuild_count_inferred": sum(row["rebuilds_inferred"] for row in rows)}


def live_paired(a, b, indices, weights, definition):
    eligible = [x[definition[2]] and y[definition[2]] for x, y in zip(a, b)]
    arrays = [observed_array(rows, indices, definition, eligible) for rows in (a, b)]
    left, right = (live_ratio(array) for array in arrays)
    aa, bb = (weights @ array for array in arrays)
    with np.errstate(divide="ignore", invalid="ignore"):
        reps = aa[:, 0] / aa[:, 1] - bb[:, 0] / bb[:, 1]
    point = left["rate"] - right["rate"] if left["rate"] is not None and right["rate"] is not None else None
    return {"eligible_pairs": sum(eligible),
            "left": left, "right": right, "difference": point,
            "point_null_reason": None if point is not None else "A pooled arm denominator is zero",
            **interval(reps)}, reps


def live_summary(panel, prompts, live, metadata, weights, replay):
    definitions = live_stat_definitions()
    data = {"families": {}, "equal_family": {}, "primary_temperature_pair": {},
            "timing": {"throughput_unit": "Post-initial tokens per recorded wall second. "
                                         "Eligible records have positive recorded wall time.",
                       "target_only": "Greedy cached generation, excluding prefill and initial token; "
                                      "eight prompt samples in source order; no seed pairing or randomized scheduling.",
                       "timer_nesting": "shape_s lies inside draft_s. Online feedback updates and table rebuilds "
                                        "are not isolated by shape_s. Timers are overlapping.",
                       "archive_precision": "The recorded rounded timings are used as stored. "
                                            "Initial-EOS wall times use the runner's early return path."},
            "units": {"efficiency_progress": "tokens per round", "position_statistics": "fractions",
                      "throughput": "post-initial tokens/second", "timer_summaries": "seconds",
                      "shaping_wall_fraction": "fraction"},
            "provenance": {
                "live_regime_order": list(LIVE_REGIMES), "method_order": list(LIVE_METHODS),
                "seed_order": list(SEEDS), "prompts_per_seed_in_source_order": [prompts[i]["prompt_id"] for i in live],
                "warmup": "One matched warmup call per regime after target-only timing.",
                "archived_temperature_pair": "Frozen scalar fits on shared 64-rank support, float32 target "
                                             "reconstruction and clipped-log KL fitting; method-dependent prefixes.",
                "matched": "Full-vocabulary target-matched draft temperature and nucleus cutoff.",
                "eqwf": "Top-1 base probability bins, interpolated offline water-fill, rank-0 fallback.",
                "cqwf": "The archive key cqwf uses separate rank-0 and rank>0 tables with shared probability edges; "
                        "the replay CQWF pools ranks.",
                "online_cqwf": "Fixed log-spaced edges, rank-grouped reached feedback, resets per archived seed "
                               "and carries over across prompts. Rebuild counter restarts per rollout and "
                               "updates every 32 reached positions; base top-K fallback until ready.",
                "replay_collection_temperature": .8,
                "live_temperature_shift": {"replay_collection": .8, "live_target": .5, "difference": -.3},
                "interval": "Resamples prompt clusters carrying both seeds and all family and method records together, "
                            "conditional on observed trajectories, carryover and execution schedule."}}
    all_indices = live * len(SEEDS)
    paired_across = {}
    for fam in FAMILIES:
        family = data["families"][fam] = {
            "target_only_mean_recorded_tok_per_s": metadata[fam]["target_only_tok_per_s_mean"],
            "target_only_samples": [{"prompt_idx": i, "prompt_id": prompts[i]["prompt_id"],
                                     "domain": prompts[i]["domain"], "tok_per_s": t}
                                    for i, t in zip(live[:8], metadata[fam]["target_only_tok_per_s_samples"])],
            "regimes": {}}
        for regime in LIVE_REGIMES:
            fit = metadata[fam]["fitted_pilot_params"][regime]
            cell = family["regimes"][regime] = {
                "fitted_archived_temperatures": {**fit, "identical": fit["tv_tau"] == fit["kl_tau"]},
                "methods": {}, "pairs": {}}
            by_method = {method: [panel[fam, regime, method, seed, i] for seed in SEEDS for i in live]
                         for method in LIVE_METHODS}
            for method, rows in by_method.items():
                method_stats = cell["methods"][method] = live_totals(rows, all_indices, definitions)
                method_stats["seed_summaries"] = {
                    str(seed): live_totals(rows[j * 24:(j + 1) * 24], live, definitions)
                    for j, seed in enumerate(SEEDS)}
                for subset, keep in (("target_only_prompt_subset", live[:8]), ("remaining_prompts", live[8:])):
                    selected = [(r, i) for r, i in zip(rows, all_indices) if i in keep]
                    rs, idx = zip(*selected)
                    method_stats[subset] = live_totals(rs, idx, definitions)
                r = method_stats["ratios"]
                d = method_stats["rounds"]
                if d:
                    e, a, c = (r[name]["rate"] for name in ("verifier_accounted_efficiency",
                                                            "as_run_committed_progress", "capped_committed_progress"))
                    require(f"live_aggregate_accounting:{fam}:{regime}:{method}",
                            abs(e - a - method_stats["sum_E"] / d) <= TOL
                            and abs(a - c - method_stats["sum_C"] / d) <= TOL)
            for first, second in LIVE_PAIRS:
                name = first + " minus " + second
                pair = cell["pairs"][name] = {}
                a, b = by_method[first], by_method[second]
                for metric, definition in definitions.items():
                    point, reps = live_paired(a, b, all_indices, weights, definition)
                    pair[metric] = point
                    paired_across.setdefault((regime, name, metric), []).append((point["difference"], reps))
                round_intersection = [x["round_eligible"] and y["round_eligible"] for x, y in zip(a, b)]
                pair["round_accounting"] = {}
                for method, records, side in ((first, a, "left"), (second, b, "right")):
                    sample = [row for row, eligible in zip(records, round_intersection) if eligible]
                    totals = {key: sum(row[key] for row in sample)
                              for key in ("E", "C", "rounds", "accepted_total",
                                          "post_initial", "capped_post_initial")}
                    pair["round_accounting"][method] = totals
                    require(f"live_paired_accounting:{fam}:{regime}:{name}:{side}",
                            totals["rounds"] + totals["accepted_total"] - totals["post_initial"] == totals["E"]
                            and totals["post_initial"] - totals["capped_post_initial"] == totals["C"])
                pair["eligible_matched_round_records_by_seed"] = {
                    str(seed): sum(x["round_eligible"] and y["round_eligible"]
                                   for x, y in zip(a[j*24:(j+1)*24], b[j*24:(j+1)*24]))
                    for j, seed in enumerate(SEEDS)}
                pair["timing_subsets"] = {}
                for subset, keep in (("target_only_prompt_subset", live[:8]), ("remaining_prompts", live[8:])):
                    triples = [(x, y, i) for x, y, i in zip(a, b, all_indices) if i in keep]
                    sa, sb, si = zip(*triples)
                    pair["timing_subsets"][subset] = {}
                    for metric in ("as_run_throughput", "capped_throughput", "shaping_wall_fraction"):
                        # These descriptive subset comparisons use fixed subsets and no extra bootstrap.
                        definition = definitions[metric]
                        eligible = [x["wall_eligible"] and y["wall_eligible"] for x, y in zip(sa, sb)]
                        ra, rb = (live_ratio(observed_array(rows, si, definition, eligible)) for rows in (sa, sb))
                        pair["timing_subsets"][subset][metric] = {
                            "eligible_pairs": sum(eligible), "left": ra, "right": rb,
                            "difference": ra["rate"] - rb["rate"] if None not in (ra["rate"], rb["rate"]) else None}
    for (regime, name, metric), values in paired_across.items():
        regime_stats = data["equal_family"].setdefault(regime, {})
        pair = regime_stats.setdefault(name, {})
        points, reps = zip(*values)
        point = float(np.mean(points)) if None not in points else None
        pair[metric] = {"difference": point,
                        "point_null_reason": None if point is not None else "A required family point is undefined",
                        **interval(np.mean(reps, axis=0))}
    replay_keys = {"T0.5_p1.0": "t05", "T1.0_p1.0": "t10", "T1.0_p0.9": "t10p09"}
    for regime, replay_key in replay_keys.items():
        contrasts = data["equal_family"][regime]["tv_temp minus kl_temp"]
        ci = contrasts["capped_committed_progress"]["ci95"]
        verifier = contrasts["verifier_accounted_efficiency"]["difference"]
        as_run = contrasts["as_run_committed_progress"]["difference"]
        capped = contrasts["capped_committed_progress"]["difference"]
        erased = verifier > 0 and as_run <= 0
        by_family = {f: data["families"][f]["regimes"][regime]["pairs"]["tv_temp minus kl_temp"]
                     for f in FAMILIES}
        metrics = ("survival_pos1", "as_run_committed_progress", "capped_committed_progress")
        levels = {}
        for metric in metrics:
            joined = [pair[metric] for pair in by_family.values()]
            levels[metric] = {
                "matched_record_counts_by_family": {f: pair[metric]["eligible_pairs"] for f, pair in by_family.items()},
                "tv_temp": float(np.mean([item["left"]["rate"] for item in joined]))
                           if all(item["left"]["rate"] is not None for item in joined) else None,
                "kl_temp": float(np.mean([item["right"]["rate"] for item in joined]))
                           if all(item["right"]["rate"] is not None for item in joined) else None,
                **contrasts[metric]}
        data["primary_temperature_pair"][regime] = {
            "equal_family_live": contrasts,
            "matched_equal_family_levels": levels,
            "family_matched_sample": {
                f: {"round_accounting": pair["round_accounting"],
                    "fitted_archived_temperatures":
                        data["families"][f]["regimes"][regime]["fitted_archived_temperatures"],
                    "later_reached_exposure": {f"position_{j}": pair[f"reached_pos{j}_per_round"]
                                               for j in range(2, 6)}}
                for f, pair in by_family.items()},
            "capped_progress_positive_lower_bound": ci is not None and ci[0] > 0,
            "capped_progress_nonpositive_upper_bound": ci is not None and ci[1] <= 0,
            "verifier_gain_erased_by_eos": erased,
            "cap_change_in_difference": capped - as_run,
            "committed_progress_transport": "supported" if ci and ci[0] > 0 and not erased else "unestablished",
            "replay_overlap_on_120_formal_prompts": replay[replay_key]["equal_family"]["tv_temp_gain"],
            "replay_overlap_on_same_24_prompts": replay[replay_key]["sensitivity"]["live_overlap_24"]["tv_temp_gain"]}
    data["T1.0_untruncated_context"] = {
        name: data["equal_family"]["T1.0_p1.0"][name]
        for name in ("cqwf minus matched", "online_cqwf minus cqwf")}
    return data


def array_digest(array, dtype="<f8"):
    canonical = np.asarray(array, dtype=dtype, order="C")
    h = hashlib.sha256(str(canonical.shape).encode("ascii"))
    h.update(memoryview(canonical).cast("B"))
    return h.hexdigest()


def b8_errors(actual, expected, actual_overlap, expected_overlap):
    probability_error = np.abs(actual - expected)
    overlap_error = np.abs(actual_overlap - expected_overlap)
    return probability_error, overlap_error


def b8_negative_control():
    reference = np.full((3, 64), 1 / 64)
    probability_sha = array_digest(reference)
    trial = {f"{arm}/{split}": reference.copy() for arm in B8_ARMS for split in ("fit", "formal")}
    selected = "EQWF B8/formal"
    delta = 16 * TOL
    trial[selected][1, 0] += delta
    trial[selected][1, 1] -= delta
    target = reference.copy()
    score = scalar_overlap(target, reference)
    counts = {}
    for group, proposal in trial.items():
        errors, overlap_errors = b8_errors(proposal, reference, overlap(target, proposal), score)
        counts[group] = {"rows_over_probability_tolerance":
                             np.flatnonzero((errors > TOL).any(axis=1)).tolist(),
                         "rows_over_overlap_tolerance": np.flatnonzero(overlap_errors > TOL).tolist()}
    unchanged = array_digest(reference) == probability_sha
    mass_preserved = math.fsum(trial[selected][1]) == math.fsum(reference[1])
    passed = (unchanged and mass_preserved
              and all(rows == ([1] if group == selected else [])
                      for group, diagnostics in counts.items() for rows in diagnostics.values()))
    return {"passed": passed, "method": "EQWF B8", "split": "formal", "synthetic_rows_per_cell": 3,
            "transfer": delta, "changed_row": 1, "cells": counts, "reference_unchanged": unchanged,
            "mass_preserved": mass_preserved}


def audit_b8(meta, pilot, formal, frozen, fit_path):
    fit_ids = sorted(itertools.chain.from_iterable(pilot.values()))
    formal_ids = sorted(itertools.chain.from_iterable(formal.values()))
    report = {"experiment_id": "E004", "round": 4, "status": "running", "attempt_history": [],
              "input_sha256": {f: AUDIT["archive_sha256"][f + "_corpus.npz"]["actual"] for f in FAMILIES},
              "source_sha256": {name: digest(WORK / name) for name in ("formal.py", "b8_reference.py")},
              "split_sha256": AUDIT["split"]["sha256"], "production_frozen_fit_sha256": digest(fit_path),
              "tolerance": TOL, "kkt_tolerance": KKT_TOL, "cells": [], "fit_tables": {},
              "discrepancies": [], "expected_cells": 32, "expected_method_row_comparisons": 322268}
    previous_path = SCRATCH / "attempt_history.json"
    if previous_path.exists():
        report["attempt_history"] = read_json(previous_path)
    report["synthetic_branches"] = b8_reference.synthetic_branches(TOL, KKT_TOL)
    report["negative_control"] = b8_negative_control()
    retained = {}
    priority = ("row_key", "archive_row", "draft_rank", "target_rank", "bin",
                "fallback", "target_probability", "proposal_probability", "overlap")
    try:
        for family in FAMILIES:
            data, archive_rows = load_family(family, meta[family])
            ids = data["prompt_idx"]
            keys = np.column_stack((ids, data["pos_idx"]))
            masks = {"fit": np.isin(ids, fit_ids), "formal": np.isin(ids, formal_ids)}
            draft = data["d_top_z"].astype(np.float64)
            margin = draft[:, 0] - draft[:, 1]
            for regime in B8_REGIMES:
                temperature = REGIMES[regime][0]
                label = f"{family}:{regime}"
                reference = b8_reference.rebuild(ARCHIVE / f"{family}_corpus.npz", fit_ids,
                                                 formal_ids, temperature, 64, TOL, KKT_TOL)
                fit = frozen["families"][family][regime]
                table = fit["margins"]["8"]
                proposal, bins = primary_proposals({"margin": table, "temperature": fit["temperature"]},
                                                    draft, margin)
                fallback = np.asarray(table["fallback_by_bin"])[bins]
                p, _, _, _, _ = reconstructed(data, regime)
                ref_table = reference["fit"]
                fields = ("fit_quantiles", "edges", "removed_empty_boundaries", "occupancy")
                bin_fit_discrepancies = {field: {"production": table[field], "reference": ref_table[field]}
                                         for field in fields if table[field] != ref_table[field]}
                certified = all(group["certificate"]["passed"]
                                for group in [ref_table["pool"], *ref_table["groups"]])
                fp = {arm: array_digest(proposal[arm]) for arm in B8_ARMS}
                report["fit_tables"][label] = {"independent_fit": ref_table,
                                               "bin_fit_discrepancies": bin_fit_discrepancies,
                                               "all_reference_fits_certified": certified,
                                               "production_proposal_fingerprints": fp}
                retained[family, regime] = {"fingerprints": fp, "references": reference["probabilities"]}
                structural = {
                    "row_key": (keys != reference["keys"]).any(axis=1),
                    "archive_row": archive_rows != reference["archive_rows"],
                    "draft_rank": (data["d_top_z"] != reference["draft_order"]).any(axis=1),
                    "target_rank": (data["t_at_d_z"] != reference["target_order"]).any(axis=1),
                    "bin": bins != reference["bins"],
                    "fallback": fallback != reference["fallback"],
                }
                target_error = np.abs(p - reference["target"])
                target_invalid = (~np.isfinite(reference["target"]).all(axis=1)
                                  | (reference["target"] < 0).any(axis=1)
                                  | (reference["target"].sum(axis=1) > 1 + TOL))
                values = {
                    "row_key": (keys, reference["keys"]),
                    "archive_row": (archive_rows, reference["archive_rows"]),
                    "draft_rank": (data["d_top_z"], reference["draft_order"]),
                    "target_rank": (data["t_at_d_z"], reference["target_order"]),
                    "bin": (bins, reference["bins"]),
                    "fallback": (fallback, reference["fallback"]),
                    "target_probability": (p, reference["target"]),
                }
                for arm, key in B8_ARMS.items():
                    ref_q = reference["probabilities"][key]
                    main_q = proposal[arm]
                    main_overlap = overlap(p, main_q)
                    ref_overlap = reference["overlap"][key]
                    errors, overlap_errors = b8_errors(main_q, ref_q, main_overlap, ref_overlap)
                    values["proposal_probability"] = (main_q, ref_q)
                    values["overlap"] = (main_overlap, ref_overlap)
                    violations = {**structural,
                                  "target_probability": (target_error > TOL).any(axis=1) | target_invalid,
                                  "proposal_probability": (errors > TOL).any(axis=1),
                                  "overlap": overlap_errors > TOL}
                    cell_locations = ("fit", "formal")
                    for split, split_ids in zip(cell_locations, (fit_ids, formal_ids)):
                        mask = masks[split]
                        expected = sum(meta[family]["prompt_lengths"][i] for i in split_ids)
                        joined = mask & ~structural["row_key"] & ~structural["archive_row"]
                        unique = len({tuple(k) for k in keys[joined].tolist()})
                        compared = int(joined.sum())
                        stage_counts = {stage: int((flags & mask).sum()) for stage, flags in violations.items()}
                        simplex_errors = {}
                        invalid = {}
                        for role, q in (("production", main_q[mask]), ("reference", ref_q[mask])):
                            row_errors = np.abs(q.sum(axis=1) - 1.0)
                            simplex_errors[role] = float(row_errors.max())
                            invalid[role] = int(((row_errors > TOL) | ~np.isfinite(q).all(axis=1)
                                                 | (q < 0).any(axis=1)).sum())
                        aliased = np.shares_memory(main_q, ref_q)
                        passed = (0 < expected == compared == unique and not aliased and not any(stage_counts.values())
                                  and not any(invalid.values()) and certified and not bin_fit_discrepancies)
                        cell = {"family": family, "regime": regime, "target_temperature": temperature,
                                "method": arm, "split": split, "expected_rows": expected,
                                "compared_rows": compared, "unique_keys": unique,
                                "key_sha256": hashlib.sha256(family.encode() + bytes.fromhex(
                                    array_digest(keys[joined], "<i8"))).hexdigest(),
                                "archive_row_index_sha256": array_digest(archive_rows[joined], "<i8"),
                                "rank_coordinates_per_row": 64, "stage_mismatch_counts": stage_counts,
                                "max_abs_probability_error": float(errors[mask].max()),
                                "rows_over_probability_tolerance": stage_counts["proposal_probability"],
                                "max_abs_target_probability_error": float(target_error[mask].max()),
                                "max_abs_overlap_error": float(overlap_errors[mask].max()),
                                "rows_over_overlap_tolerance": stage_counts["overlap"],
                                "max_simplex_error": simplex_errors, "invalid_proposal_rows": invalid,
                                "aliased": bool(aliased), "passed": bool(passed)}
                        report["cells"].append(cell)
                        if not passed:
                            stage = next((s for s in priority[:4] if stage_counts[s]), None)
                            stage = stage or ("fit_binning" if bin_fit_discrepancies else
                                             next((s for s in priority[4:] if stage_counts[s]), None))
                            first = {"family": family, "temperature": temperature, "split": split, "method": arm,
                                     "earliest_stage": stage or "fit_certificate_simplex_alias_or_coverage"}
                            if stage in values:
                                row = int(np.flatnonzero(mask & violations[stage])[0])
                                a, b = values[stage]
                                first.update(prompt_idx=int(keys[row, 0]), pos_idx=int(keys[row, 1]),
                                             original_archive_row=int(archive_rows[row]))
                                if a.ndim == 2 and stage != "row_key":
                                    rank = int(np.argmax(np.abs(a[row] - b[row])))
                                    first["rank"] = rank
                                    first["production"], first["reference"] = a[row, rank].item(), b[row, rank].item()
                                else:
                                    first["production"], first["reference"] = a[row].tolist(), b[row].tolist()
                            if stage == "fit_binning":
                                first["fit_fields"] = bin_fit_discrepancies
                            report["discrepancies"].append(first)
                print("independent B8 checked", label, flush=True)
        cells = report["cells"]
        report["compared_method_rows"] = sum(cell["compared_rows"] for cell in cells)
        coverage_ids = {(c["method"], c["family"], c["split"], c["regime"]) for c in cells}
        expected_cells = set(itertools.product(B8_ARMS, FAMILIES, ("fit", "formal"), B8_REGIMES))
        report["passed"] = (len(cells) == 32 and coverage_ids == expected_cells
                            and report["compared_method_rows"] == 322268
                            and all(cell["passed"] for cell in cells)
                            and report["synthetic_branches"]["passed"] and report["negative_control"]["passed"])
        report["status"] = "passed" if report["passed"] else "failed"
    except Exception as exc:
        report.update(status="failed", passed=False, stopped_reason=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        report["elapsed_s_since_run_start"] = time.monotonic() - START
        path = OUT / "b8_independent_audit.json"
        write_json(path, report)
        AUDIT["independent_B8"] = {"sha256": digest(path), "status": report["status"],
                                   "cells": len(report["cells"]),
                                   "compared_method_rows": report.get("compared_method_rows", 0)}
    require("B8_independent_complete_zero_violations", report["passed"], AUDIT["independent_B8"])
    return retained


def resources():
    use = resource.getrusage(resource.RUSAGE_SELF)
    return {"duration_s": time.monotonic() - START, "user_cpu_s": use.ru_utime,
            "system_cpu_s": use.ru_stime, "peak_rss_mib": use.ru_maxrss / 1024,
            "gpu_hours": 0, "numerical_library_threads": 1, "python_processes": 1,
            "python_version": sys.version.split()[0], "numpy_version": np.__version__}


def main(provenance, attempt_history):
    """Run production phases and return candidate metrics for independent verification."""
    AUDIT["historical_provenance"] = provenance
    AUDIT["attempt_history"] = attempt_history
    phase = "integrity"
    try:
        meta, live_meta, prev_split = check_inputs()
        prompts, pilot, formal, live = prompt_split()
        require("split_and_prompt_identities_match_E002", AUDIT["split"] == prev_split)
        require("total_corpus_metadata_count", sum(m["n_tokens"] for m in meta.values()) == 80567)
        frontier_fixtures()
        check_solver_fixtures()
        online_fixture()
        phase = "freeze offline fits"
        AUDIT["staged_solver"] = {**provenance["staged_solver"], "fit_objective_gaps": {}}
        frozen = fit_all(meta, pilot, staged_waterfill.waterfill_quantile_1d)
        frozen["fit_prompt_ids_by_domain"] = {d: [prompts[i]["prompt_id"] for i in idx] for d, idx in pilot.items()}
        fit_path = OUT / "frozen_fits.json"
        write_json(fit_path, frozen)
        AUDIT["fit_boundary"] = {"frozen_file_sha256": digest(fit_path),
            "freeze_elapsed_s": time.monotonic() - START,
            "fit_prompt_indices": pilot, "fit_prompt_ids": frozen["fit_prompt_ids_by_domain"],
            "formal_scores_before_freeze": 0, "offline_formal_target_rows_used": 0}
        weights, replay_boot = bootstrap(formal)
        live_weights, live_boot = bootstrap({d: idx[:6] for d, idx in formal.items()})
        AUDIT["bootstrap"] = {"replay": replay_boot, "live_separate_reset_stream": live_boot}
        phase = "independent B8 audit"
        b8_artifacts = audit_b8(meta, pilot, formal, frozen, fit_path)
        phase = "formal replay"
        cells = {}
        with (OUT / "replay_prompt_scores.csv").open("w", newline="") as out:
            writer = csv.writer(out)
            writer.writerow(REPLAY_FIELDS)
            for family in FAMILIES:
                data, _ = load_family(family, meta[family])
                cells[family] = {}
                for regime in REGIMES:
                    cells[family][regime] = score_cell(family, regime, data, frozen["families"][family][regime],
                                                       prompts, writer, pilot, formal,
                                                       b8_artifacts.pop((family, regime), None))
                    out.flush()
                    print("scored", family, regime, flush=True)
        phase = "replay summaries"
        replay, points, flags = replay_summary(cells, frozen, pilot, formal, live, weights)
        phase = "live archive"
        live_panel, seed_counts = audit_live(live_meta, prompts, live)
        live_output = live_summary(live_panel, prompts, live, live_meta, live_weights, replay)
        write_json(OUT / "live_metrics.json", live_output)
        require("frozen_file_unchanged", digest(fit_path) == AUDIT["fit_boundary"]["frozen_file_sha256"])
        expected_policies = {"Matched", *(policy for pair in CONTRASTS.values() for policy in pair)}
        expected_formal = set(itertools.chain.from_iterable(formal.values()))
        require("complete_replay_and_live_panel",
                set(cells) == set(FAMILIES)
                and all(set(by_regime) == set(REGIMES) for by_regime in cells.values())
                and all(set(cell["formal"]) == expected_policies
                        and all(set(np.flatnonzero(stats[:, 0])) == expected_formal
                                for stats in cell["formal"].values())
                        for by_regime in cells.values() for cell in by_regime.values())
                and seed_counts == dict.fromkeys(SEEDS, 1728))
        for name in FILES:
            if name not in ("artifacts/formal_audit.json", "artifacts/formal_metrics.json"):
                require(f"required:{name}", (WORK / name).is_file() and (WORK / name).stat().st_size > 0)
        AUDIT["replay_scope"] = {"families": list(FAMILIES), "regimes": REGIMES, "formal_prompts": 120,
                                 "pilot_prompts": 40, "total_rows": sum(m["n_tokens"] for m in meta.values())}
        write_json(OUT / "formal_metrics.json", {
            "experiment_id": "E004", "round": 4, "candidate_primary_metrics": points,
            "pilot_gate_pass": None, "verified_failed_effect_cells": None, "primary_checks": None,
            "primary_gate_unevaluated_reason": "Pending independent reconciliation and source handoff",
            "replay": replay, "units": "A64/support/uncovered/outside in percent, overlap contrasts in pp",
            "comparisons_to_matched": "Contextual on archived top-64 contributions; normalization/support can differ.",
            "nucleus": "Threshold proxy conditional on stored float16 logits and partitions. Membership "
                       "sensitivity holds nominal probabilities and proposals fixed, including online feedback.",
            "calibration_curve_reference": "Held-out gap to all-pilot B1 EQWF; theoretical i.i.d. bound in overlap units."})
        require("no_unresolved_reconstruction_discrepancies", not AUDIT["input_discrepancies"])
        return points, flags, seed_counts
    except Exception as exc:
        AUDIT["failure"] = {"phase": phase, "type": type(exc).__name__, "details": str(exc)}
        raise
    finally:
        AUDIT["runtime"] = resources()
        AUDIT["completeness"] = {"status": "pending", "pilot_gate_pass": None,
                                 "verified_failed_effect_cells": None}
        write_json(OUT / "formal_audit.json", AUDIT)
