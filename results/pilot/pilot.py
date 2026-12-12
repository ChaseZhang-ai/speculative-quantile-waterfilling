#!/usr/bin/env python3
"""Run the frozen d01 round 1 GB300 replay pilot on CPU."""
import ast
import csv
import hashlib
import itertools
import json
import math
import os
import re
import signal
import sys
import time
import traceback
import zipfile
from fractions import Fraction as F
from pathlib import Path

START = time.monotonic()
THREAD_VARS = (
    "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
    "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS",
)
for var in THREAD_VARS:
    os.environ[var] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np

WORK = Path(__file__).resolve().parents[1]
OUT = WORK / "artifacts"
SCRATCH = WORK / "scratch"
ARCHIVE = Path("data/archive")
RUNS = ARCHIVE.parent.parent / "runs" / "codex"
FAMILIES = ("qwen25", "qwen3", "r1_qwen", "olmo2")
REGIMES = {"t05": 0.5, "t10": 1.0}
GRID = np.array([0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50,
                 0.55, 0.60, 0.70, 0.80, 0.90, 1.00, 1.10, 1.20, 1.35, 1.50])
POLICIES = ("kl_mean", "eqwf", "halfway", "kl_temp", "tv_temp", "restricted_tv_temp")
PAIRS = {
    "eqwf_gain": ("eqwf", "kl_mean"),
    "halfway_gain": ("halfway", "kl_mean"),
    "tv_temp_gain": ("tv_temp", "kl_temp"),
    "tv_minus_restricted": ("tv_temp", "restricted_tv_temp"),
}
THRESHOLDS = {"eqwf_gain": 2.0, "tv_temp_gain": 1.5}
TOL = 1e-12
KKT_TOL = 1e-10
CAP = 600
FILES = (
    "artifacts/pilot.py", "artifacts/pilot_metrics.json", "artifacts/pilot_audit.json",
    "artifacts/pilot_prompt_scores.csv", "artifacts/pilot_fits.json",
)
AUDIT = {
    "experiment_id": "E001", "seed": 42, "n_per_seed": 1,
    "checks": {}, "timing_s": {},
    "tolerances": {"absolute_probability_and_score": TOL, "simplex": TOL,
                   "breakpoint_tie": TOL, "kkt": KKT_TOL, "temperature_objective_tie": TOL},
    "estimand": ("Fixed target-sampled archive trajectories collected at T=0.8. Overlap uses "
                 "stored top-64 rank coordinates and clipped stored target rows. Raw excess is "
                 "descriptive and supplies no bound on unarchived probabilities."),
}


def read_json(path):
    return json.loads(path.read_text())


def write_json(path, value):
    temp = SCRATCH / (path.name + ".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(name, condition, evidence=None):
    passed = bool(condition)
    AUDIT["checks"][name] = {"passed": passed, "evidence": evidence}
    if not passed:
        raise ValueError(f"Mandatory check failed: {name}")


def check_inputs():
    spec_path = WORK / "inputs/experiment_spec.json"
    spec = read_json(spec_path)
    spec_hash = digest(spec_path)
    require("frozen_spec", spec_hash == read_json(WORK / "inputs/spec_frozen.json")["spec_sha256"],
            spec_hash)
    require("resource_and_sampling_protocol",
            spec["resource_caps"] == {"max_gpu_hours": 0, "max_runtime_s": CAP}
            and spec["sampling_protocol"] == {"n_per_seed": 1, "seeds": [42]}
            and tuple(spec["required_artifacts"]) == FILES)
    AUDIT["exp_prompt_sha256"] = digest(WORK / "inputs/exp_prompt.md")
    AUDIT["archive_sha256"] = {}
    metadata = {}
    for family in FAMILIES:
        metadata[family] = read_json(ARCHIVE / f"{family}_meta.json")
        live_meta = read_json(ARCHIVE / f"{family}_live_meta.json")
        for filename, expected in (
            (f"{family}_corpus.npz", metadata[family]["npz_sha256"]),
            (f"{family}_live_spec.jsonl", live_meta["jsonl_sha256"]),
        ):
            actual = digest(ARCHIVE / filename)
            comparison = {"expected": expected, "actual": actual}
            AUDIT["archive_sha256"][filename] = comparison
            require(f"digest:{filename}", expected == actual, comparison)
    return metadata


def prompt_split():
    bank = read_json(ARCHIVE / "prompts_160.json")
    pilot = {}
    for index, row in enumerate(bank):
        if row["split"] != "pilot":
            continue
        prefix, separator, raw = row["text"].partition("\n\n")
        domain = row["domain"]
        if domain == "math":
            key = "gsm8k"
            require(f"wrapper:{index}", bool(separator) and prefix ==
                    "Solve the following math problem step by step and give the final numerical answer.")
        elif domain == "code":
            key = "mbpp"
            require(f"wrapper:{index}", bool(separator) and prefix ==
                    "Write a clean, well-structured Python function for the following specification and explain edge cases.")
        elif domain == "science_qa":
            key = "arc"
            options = list(re.finditer(r"\n[A-D1-4]\. ", raw))
            require(f"wrapper:{index}", bool(separator) and prefix ==
                    "Answer the multiple-choice science question and briefly explain your reasoning."
                    and raw.startswith("Question: ") and len(options) == 4)
            raw = raw[len("Question: "):options[0].start()]
        else:
            require(f"wrapper:{index}", domain == "open_ended")
            key, raw = "dolly", row["text"]
        source_index = row["source_index"]
        full_hash = hashlib.sha256(f"{key}:{source_index}:{raw}".encode("utf-8")).hexdigest()
        require(f"prompt_hash:{index}", len(row["hash"]) == 16 and full_hash.startswith(row["hash"])
                and row["prompt_id"] == f"{key}_{source_index}", full_hash)
        pilot[index] = {
            "prompt_idx": index, "prompt_id": row["prompt_id"], "domain": domain,
            "source_index": source_index, "source_dataset": row["source_dataset"],
            "hash": row["hash"], "verified_sha256": full_hash, "family_token_counts": {},
        }
    require("unique_pilot_identities", len(bank) == 160
            and sum(row["split"] == "formal" for row in bank) == 120 and len(pilot) == 40
            and all(len({row[key] for row in pilot.values()}) == 40
                    for key in ("prompt_id", "verified_sha256"))
            and len({(row["source_dataset"], row["source_index"]) for row in pilot.values()}) == 40)
    domains = sorted({row["domain"] for row in pilot.values()})
    require("four_pilot_domains", len(domains) == 4)
    for domain in domains:
        ordered = sorted((row for row in pilot.values() if row["domain"] == domain),
                         key=lambda row: (row["hash"], row["prompt_id"]))
        require(f"domain_balance:{domain}", len(ordered) == 10)
        for row, split in zip(ordered, ("fit",) * 5 + ("heldout",) * 5):
            row["split"] = split
    AUDIT["split"] = list(pilot.values())
    AUDIT["prompts_file_sha256"] = digest(ARCHIVE / "prompts_160.json")
    return pilot, domains


def archive_exposure(pilot):
    heldout = {i for i, row in pilot.items() if row["split"] == "heldout"}
    evidence = []
    for version, trial in ((7, "fail-20261210-19e40d"), (9, "fail-20261210-94e4f1")):
        round_path = (RUNS / f"speculative-quantile-waterfilling-v{version}-20261210"
                      / "funnel/stage4_experiments/d02/round_01")
        protocol = round_path / "exp_prompt.md"
        manifest_path = round_path / "execution_manifest.json"
        recorded_path = "artifacts/pilot_prompt_totals.json"
        scores_path = round_path / "implementation" / recorded_path
        item = {"comparison": trial, "protocol": str(protocol),
                "planned_membership_basis": "Same archive and hash-ordered 20/20 protocol",
                "planned_heldout_overlap": 20, "executed_heldout_overlap": None,
                "uncertainty": "Executed membership unverified without matching execution evidence."}
        if scores_path.is_file() and manifest_path.is_file():
            manifest = read_json(manifest_path)
            entry = next((x for x in manifest["artifact_files"] if x["path"] == recorded_path), {})
            if digest(scores_path) == entry.get("sha256"):
                scores = read_json(scores_path)
                scores = scores if isinstance(scores, list) else scores["records"]
                scored = set()
                for row in scores:
                    if row["split"] not in ("heldout", "held_out", "holdout", "eval", "test") or row["row_count"] <= 0:
                        continue
                    i = row.get("prompt_idx", row.get("prompt_index"))
                    if i in pilot and row.get("prompt_id", pilot[i]["prompt_id"]) == pilot[i]["prompt_id"]:
                        scored.add(i)
                verification = read_json(scores_path.with_name("pilot_verification.json"))
                hashes = verification.get("archive_sha256", verification.get("hashes", {}))
                same_archive = all(
                    hashes.get(f"{family}_corpus.npz", {}).get(
                        "actual", hashes.get(f"{family}_corpus.npz", {}).get("observed")
                    ) == AUDIT["archive_sha256"][f"{family}_corpus.npz"]["actual"]
                    for family in FAMILIES
                )
                if same_archive and scored:
                    item.update(executed_heldout_overlap=len(scored & heldout),
                                executed_overlap_indices=sorted(scored & heldout),
                                executed_membership_basis="Manifest-digested positive-row prompt totals "
                                                         "and matching corpus hashes",
                                manifest=str(manifest_path), prompt_evidence=str(scores_path),
                                uncertainty="Recorded scoring exposure. Prior objectives and validity differ.")
        evidence.append(item)

    old_base = (RUNS / "speculative-quantile-waterfilling-v5-20261210"
                / "funnel/stage4_experiments/d02/round_01")
    old_path = old_base / "implementation/artifacts/pilot_audit.json"
    old_audit = read_json(old_path)
    old_heldout = {
        row["archive_index"] for groups in old_audit["split"].values()
        for row in groups["eval"]
        if row["archive_index"] in pilot
        and row["prompt_id"] == pilot[row["archive_index"]]["prompt_id"]
    }
    evidence.append({
        "comparison": "v5 d02 round 1", "source": str(old_path), "sha256": digest(old_path),
        "membership_basis": "Matching held-out indices and prompt IDs in the scoring audit",
        "executed_heldout_overlap": len(heldout & old_heldout),
        "executed_overlap_indices": sorted(heldout & old_heldout),
        "bundle_scored": old_audit["bundle_scored"],
        "failed_required_checks": old_audit["failed_required_checks"],
        "uncertainty": "The failed required training-bin check limits prior use to exposure provenance.",
    })
    evidence.append({
        "comparison": "archived live calibration fitter",
        "source": str(ARCHIVE / "scripts/run_live_spec_gb300.py") + ":fit_pilot_policies",
        "membership_basis": "Documented selector includes every archive prompt labeled pilot",
        "selector_prompt_count": len(pilot), "selector_heldout_overlap": len(heldout),
        "selector_overlap_indices": sorted(heldout),
        "uncertainty": "Source-based membership. Live records were read only for byte digests.",
    })
    AUDIT["prior_exposure"] = {
        "comparisons": evidence,
        "scope": "Retrospective progression screen on a reused archive. Confirmatory interpretation "
                 "requires a separately locked protocol on the reserved 120 formal prompts.",
    }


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


def read_npy_rows(bundle, column, row_indices=None):
    """Materialize only selected value rows from C-order compressed NPY members."""
    with bundle.open(column + ".npy") as stream:
        version = np.lib.format.read_magic(stream)
        header = {(1, 0): np.lib.format.read_array_header_1_0,
                  (2, 0): np.lib.format.read_array_header_2_0}[version]
        shape, fortran, dtype = header(stream)
        if dtype.hasobject or fortran:
            raise ValueError(f"Unsupported archive layout for {column}")
        row_size = math.prod(shape[1:]) * dtype.itemsize
        if row_indices is None:
            payload = stream.read()
        else:
            start = stream.tell()
            runs = np.split(row_indices, np.flatnonzero(np.diff(row_indices) != 1) + 1)
            chunks = []
            for run in runs:
                stream.seek(start + int(run[0]) * row_size)
                chunks.append(stream.read(len(run) * row_size))
            payload = b"".join(chunks)
            shape = (len(row_indices), *shape[1:])
        return np.frombuffer(payload, dtype=dtype).reshape(shape)


def load_family(family, meta, pilot):
    with zipfile.ZipFile(ARCHIVE / f"{family}_corpus.npz") as bundle:
        all_ids = read_npy_rows(bundle, "prompt_idx")
        indices = np.flatnonzero(np.isin(all_ids, list(pilot)))
        ids = all_ids[indices]
        pos = read_npy_rows(bundle, "pos_idx", indices)
        counts = {i: int(np.count_nonzero(ids == i)) for i in pilot}
        require(f"{family}:metadata", meta["pair_key"] == family and meta["n_prompts"] == 160
                and meta["top_k"] == 64 and len(all_ids) == meta["n_tokens"]
                and all(t in meta["temps"] for t in REGIMES.values()))
        require(f"{family}:pilot_row_identity",
                len(np.unique(np.column_stack((ids, pos)), axis=0)) == len(ids)
                and all(count > 0 and count == meta["prompt_lengths"][i] for i, count in counts.items()),
                {"pilot_rows": len(ids), "archive_rows": len(all_ids), "excluded_rows": len(all_ids) - len(ids)})
        for i, count in counts.items():
            pilot[i]["family_token_counts"][family] = count
        draft = read_npy_rows(bundle, "d_top_z", indices).astype(np.float64)
        target = read_npy_rows(bundle, "t_at_d_z", indices)
        partitions = {k: read_npy_rows(bundle, f"t_lse_T{t}", indices).ravel()
                      for k, t in REGIMES.items()}
    require(f"{family}:stored_rank_shape_and_order", draft.shape == target.shape == (len(ids), 64)
            and np.isfinite(draft).all() and np.all(draft[:, :-1] >= draft[:, 1:]))
    fit = np.isin(ids, [i for i, row in pilot.items() if row["split"] == "fit"])
    return ids, draft, target, partitions, {"fit": fit, "heldout": ~fit}


def margin_bins(family, draft, masks):
    margins = draft[:, 0] - draft[:, 1]
    fit_margins = margins[masks["fit"]]
    octiles = np.quantile(fit_margins, np.arange(1, 8) / 8, method="linear")
    cuts = np.unique(octiles)
    removed = []
    while True:
        fit_bins = np.searchsorted(cuts, fit_margins, side="right")
        count = np.bincount(fit_bins, minlength=len(cuts) + 1)
        empty = np.flatnonzero(count == 0)
        if not len(empty):
            break
        boundary = min(int(empty[0]), len(cuts) - 1)
        removed.append({"empty_bin": int(empty[0]), "cut_removed": float(cuts[boundary])})
        cuts = np.delete(cuts, boundary)
    require(f"{family}:positive_fit_bin_occupancies", np.all(count > 0),
            {"fit_occupancies": count.tolist()})
    return cuts, octiles, removed


def reconstruct(z, lse, temperature, label):
    raw = np.exp(z.astype(np.float64) / temperature - lse.astype(np.float64)[:, None])
    sums = raw.sum(axis=1)
    over = sums > 1.0
    p = raw.copy()
    p[over] /= sums[over, None]
    bad = p.sum(axis=1) > 1.0
    corrected = int(bad.sum())
    while np.any(bad):
        p[bad] = np.nextafter(p[bad], 0.0)
        bad = p.sum(axis=1) > 1.0
    reference = np.empty_like(p)
    max_raw_error = 0.0
    for i, (row, partition) in enumerate(zip(z, lse)):
        scalar_raw = [math.exp(float(value) / temperature - float(partition)) for value in row]
        max_raw_error = max(max_raw_error, max(abs(x - y) for x, y in zip(scalar_raw, raw[i].tolist())))
        total = math.fsum(scalar_raw)
        if total > 1:
            scalar_raw = [value / total for value in scalar_raw]
            while math.fsum(scalar_raw) > 1:
                scalar_raw = [math.nextafter(value, 0.0) for value in scalar_raw]
        reference[i] = scalar_raw
    max_error = float(np.max(np.abs(p - reference)))
    excess = sums - 1
    evidence = {
        "row_count": len(p), "over_one_count": int(over.sum()),
        "max_raw_excess": max(0.0, float(excess.max())),
        "above_1e_4_count": int((excess > 1e-4).sum()),
        "rounding_corrected_rows": corrected, "max_clipped_sum": float(p.sum(axis=1).max()),
        "max_scalar_probability_abs_difference": max_error, "max_scalar_raw_abs_difference": max_raw_error,
    }
    require(f"{label}:clipped_reconstruction",
            np.isfinite(raw).all() and np.all((p >= 0) & (p <= 1))
            and np.all(p.sum(axis=1) <= 1) and np.array_equal(p[~over], raw[~over])
            and max(max_error, max_raw_error) <= TOL, evidence)
    return p, reference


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


def extract_staged_solver():
    path = ARCHIVE / "scripts/run_live_spec_gb300.py"
    source = path.read_text()
    function = next(node for node in ast.parse(source).body
                    if isinstance(node, ast.FunctionDef) and node.name == "waterfill_quantile_1d")
    globals_ = {"np": np}
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(path), "exec"), globals_)
    AUDIT["staged_solver"] = {"path": str(path), "sha256": digest(path),
                             "function": function.name, "definition_line": function.lineno,
                             "fit_objective_gaps": {}}
    return globals_[function.name]


def simplex_fit(p, staged, label):
    mean = p.mean(axis=0)
    kl = mean / mean.sum() if np.any(mean) else np.full(p.shape[1], 1 / p.shape[1])
    eqwf = exact_waterfill(p)
    mid = (kl + eqwf) / 2
    check_kkt(p, eqwf, label + ":eqwf")
    check_proposal(kl, label + ":kl_mean")
    check_proposal(mid, label + ":halfway")
    approximate = staged(p).astype(np.float64)
    approximate /= approximate.sum()
    check_proposal(approximate, label + ":normalized_staged")
    exact_objective = float(overlap(p, eqwf).mean())
    approximate_objective = float(overlap(p, approximate).mean())
    AUDIT["staged_solver"]["fit_objective_gaps"][label] = {
        "rows": len(p), "exact_objective": exact_objective,
        "normalized_staged_objective": approximate_objective,
        "exact_minus_staged": exact_objective - approximate_objective,
    }
    return np.stack((kl, eqwf, mid))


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
            "selected": dict(zip(POLICIES[3:], chosen)), "tv_vs_kl_ordering": ordering,
            "restricted_grid": GRID[:kl_index + 1].tolist()}


def fit_replay(metadata, pilot, staged):
    data, fits = {}, {
        "families": {}, "warmer_membership": {},
        "fit_prompt_ids": [row["prompt_id"] for row in pilot.values() if row["split"] == "fit"],
    }
    for family in FAMILIES:
        data[family] = load_family(family, metadata[family], pilot)
        _, draft, target, partitions, masks = data[family]
        cuts, octiles, removed = margin_bins(family, draft, masks)
        fit_mask = masks["fit"]
        margins = draft[fit_mask, 0] - draft[fit_mask, 1]
        bins = np.searchsorted(cuts, margins, side="right")
        counts = np.bincount(bins, minlength=len(cuts) + 1)
        family_fit = {"margin_edges": ["-inf", *cuts.tolist(), "+inf"], "fit_octiles": octiles.tolist(),
                      "removed_boundaries": removed, "fit_occupancies": counts.tolist(), "regimes": {}}
        fits["families"][family] = family_fit
        for regime, temperature in REGIMES.items():
            label = f"{family}:{regime}:fit"
            p, independent = reconstruct(target[fit_mask], partitions[regime][fit_mask], temperature, label)
            pooled = simplex_fit(p, staged, label + ":pooled")
            allocations = [simplex_fit(p[bins == i], staged, f"{label}:bin:{i}") if count else pooled
                           for i, count in enumerate(counts)]
            family_fit["regimes"][regime] = {
                "temperature": temperature,
                "pooled_fallback": dict(zip(POLICIES[:3], pooled.tolist())),
                "bins": [dict(zip(POLICIES[:3], q.tolist())) for q in allocations],
                "temperature_fits": fit_temperatures(p, draft[fit_mask], label),
            }
            partitions[label] = (p, independent)
    for regime in REGIMES:
        fits["warmer_membership"][regime] = [
            family for family in FAMILIES if fits["families"][family]["regimes"][regime]
            ["temperature_fits"]["tv_vs_kl_ordering"] == "warmer"
        ]
    AUDIT["fit_frozen_before_heldout_scoring"] = True
    AUDIT["fit_parameters_sha256"] = hashlib.sha256(
        json.dumps(fits, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()
    return data, fits


def evaluate_policies(frozen, p, independent, draft, bins, label):
    allocations = frozen["bins"]
    selected = frozen["temperature_fits"]["selected"]
    proposals = {
        name: np.array([entry[name] for entry in allocations])[bins] for name in POLICIES[:3]
    }
    proposals.update({name: np.exp(log_softmax(draft, tau)) for name, tau in selected.items()})
    scores, uncovered, errors = {}, {}, {}
    for name, q in proposals.items():
        check_proposal(q, f"{label}:{name}")
        minimum = np.minimum(p, q)
        scores[name] = minimum.sum(axis=1)
        uncovered[name] = (p - minimum).sum(axis=1)
        score_error, uncovered_error = 0.0, 0.0
        for i, (p_row, q_row) in enumerate(zip(independent.tolist(), q.tolist())):
            overlap_terms = [min(a, b) for a, b in zip(p_row, q_row)]
            scalar_score = math.fsum(overlap_terms)
            scalar_uncovered = math.fsum(a - b for a, b in zip(p_row, overlap_terms))
            score_error = max(score_error, abs(scalar_score - float(scores[name][i])))
            uncovered_error = max(uncovered_error, abs(scalar_uncovered - float(uncovered[name][i])))
        errors[name] = {"max_overlap_error": score_error, "max_uncovered_error": uncovered_error}
    require(f"{label}:independent_row_scores",
            all(max(error.values()) <= TOL for error in errors.values()), errors)
    gains = {name: scores[a] - scores[b] for name, (a, b) in PAIRS.items()}
    mass_errors = {
        f"{a}_minus_{b}": float(np.max(np.abs((scores[a] - scores[b]) - (uncovered[b] - uncovered[a]))))
        for a, b in itertools.combinations(POLICIES, 2)
    }
    require(f"{label}:overlap_uncovered_identity", max(mass_errors.values()) <= TOL, mass_errors)
    for a, b in itertools.combinations(selected, 2):
        if selected[a] == selected[b]:
            require(f"{label}:identical_temperature:{a}:{b}", np.array_equal(scores[a], scores[b]))
    return scores, uncovered, gains


def split_summary(ids, bins, scores, uncovered, gains, p, width):
    summaries = []
    for bin_index in range(width):
        mask = bins == bin_index
        count = int(mask.sum())
        summaries.append({
            "bin": bin_index, "token_count": count, "prompt_count": int(len(np.unique(ids[mask]))),
            "overlap": {name: float(arr[mask].mean()) if count else None
                        for name, arr in scores.items() if name in POLICIES[:3]},
            "uncovered_in_support": {name: float(arr[mask].mean()) if count else None
                                     for name, arr in uncovered.items() if name in POLICIES[:3]},
        })
    return {"token_count": len(ids), "prompt_count": int(len(np.unique(ids))),
            "overlap": {name: float(arr.mean()) for name, arr in scores.items()},
            "uncovered_in_support": {name: float(arr.mean()) for name, arr in uncovered.items()},
            "mean_target_mass_in_support": float(p.sum(axis=1).mean()),
            "gains_pp": {name: float(100 * arr.mean()) for name, arr in gains.items()},
            "bins": summaries}


def score_replay(data, fits, pilot):
    cells, rows = {}, []
    for family in FAMILIES:
        ids, draft, target, partitions, masks = data[family]
        family_fit = fits["families"][family]
        cuts = family_fit["margin_edges"][1:-1]
        cells[family] = {}
        for regime, temperature in REGIMES.items():
            frozen = family_fit["regimes"][regime]
            temperature_fits = frozen["temperature_fits"]
            cells[family][regime] = cell = {
                "target_temperature": temperature, "target_top_p": 1.0,
                "selected_temperatures": temperature_fits["selected"],
                "tv_vs_kl_ordering": temperature_fits["tv_vs_kl_ordering"],
                "splits": {},
            }
            for split, mask in masks.items():
                label = f"{family}:{regime}:{split}"
                if split == "fit":
                    p, independent = partitions[label]
                else:
                    p, independent = reconstruct(target[mask], partitions[regime][mask], temperature, label)
                z, selected_ids = draft[mask], ids[mask]
                bins = np.searchsorted(cuts, z[:, 0] - z[:, 1], side="right")
                scores, uncovered, gains = evaluate_policies(frozen, p, independent, z, bins, label)
                summary = split_summary(selected_ids, bins, scores, uncovered, gains, p, len(cuts) + 1)
                cell["splits"][split] = summary
                require(f"{label}:complete_prompt_scores", summary["prompt_count"] == 20)
                for i in sorted(set(map(int, selected_ids))):
                    choose = selected_ids == i
                    rows.append({
                        "family": family, "regime": regime, "target_temperature": temperature,
                        "split": split, "prompt_idx": i, "prompt_id": pilot[i]["prompt_id"],
                        "domain": pilot[i]["domain"], "token_count": int(choose.sum()),
                        **{name + "_overlap_sum": math.fsum(score[choose]) for name, score in scores.items()},
                        **{name + "_uncovered_sum": math.fsum(mass[choose]) for name, mass in uncovered.items()},
                        **{name + "_sum": math.fsum(gain[choose]) for name, gain in gains.items()},
                    })
    return cells, rows


def bootstrap_multiplicities(pilot, domains):
    indices = [i for i in sorted(pilot) if pilot[i]["split"] == "heldout"]
    columns = {i: j for j, i in enumerate(indices)}
    groups = [np.array([columns[i] for i in indices if pilot[i]["domain"] == domain])
              for domain in domains]
    rng = np.random.Generator(np.random.PCG64(42))
    reps = np.zeros((2000, len(indices)), dtype=np.int64)
    for row in reps:
        for group in groups:
            np.add.at(row, rng.choice(group, size=5, replace=True), 1)
    require("bootstrap_shape_and_domain_counts", reps.shape == (2000, 20)
            and all(np.all(reps[:, group].sum(axis=1) == 5) for group in groups))
    AUDIT["bootstrap"] = {
        "algorithm": "NumPy Generator(PCG64(42)).choice per replicate and lexicographic domain",
        "replicates": 2000, "domain_order": domains, "prompt_index_columns": indices,
        "multiplicity_sha256_c_order_little_endian_int64":
            hashlib.sha256(reps.astype("<i8").tobytes(order="C")).hexdigest(),
        "interval": "linear two-sided percentile, conditional on frozen fits and held-out prompt set",
    }
    return reps


def prompt_matrices(rows, pilot, regime, split, families, columns):
    by_key = {(r["family"], r["regime"], r["split"], r["prompt_idx"]): r for r in rows}
    indices = [i for i in sorted(pilot) if pilot[i]["split"] == split]
    records = [[by_key[family, regime, split, i] for i in indices] for family in families]
    return {col: np.array([[row[col] for row in group] for group in records]) for col in columns}


def paired_summary(difference, counts, reps=None):
    means = difference.sum(axis=1) / counts.sum(axis=1)
    out = {"point_pp": float(100 * means.mean()), "family_points_pp": (100 * means).tolist()}
    if reps is not None:
        estimates = 100 * ((reps @ difference.T) / (reps @ counts.T)).mean(axis=1)
        lower, upper = np.quantile(estimates, [0.025, 0.975], method="linear")
        out.update(lcb_pp=float(lower), ucb_pp=float(upper))
        family_estimates = 100 * (reps @ difference.T) / (reps @ counts.T)
        out["family_intervals_pp"] = np.quantile(
            family_estimates, [0.025, 0.975], axis=0, method="linear"
        ).T.tolist()
    return out


def deletion_range(difference, counts, pilot):
    indices = [i for i in sorted(pilot) if pilot[i]["split"] == "heldout"]
    omission = np.ones((len(indices), len(indices)), dtype=np.int64) - np.eye(len(indices), dtype=np.int64)
    estimates = 100 * ((omission @ difference.T) / (omission @ counts.T)).mean(axis=1)
    low, high = float(estimates.min()), float(estimates.max())

    def membership(bound):
        return [{"prompt_idx": i, "prompt_id": pilot[i]["prompt_id"]} for i, pp in zip(indices, estimates)
                if pp == bound]

    return {"min_pp": low, "max_pp": high, "min_attainers": membership(low),
            "max_attainers": membership(high),
            "all_omissions": [{"prompt_idx": i, "prompt_id": pilot[i]["prompt_id"], "gain_pp": float(pp)}
                              for i, pp in zip(indices, estimates)]}


def summarize(cells, rows, pilot, fits, reps):
    metrics = {"correctness_errors": 0}
    pooled, sharpening = {}, {}
    columns = ["token_count", *(name + "_sum" for name in PAIRS),
               *(name + "_overlap_sum" for name in POLICIES)]
    gate_cells = []
    for regime in REGIMES:
        pooled[regime] = {}
        for split in ("fit", "heldout"):
            mats = prompt_matrices(rows, pilot, regime, split, FAMILIES, columns)
            counts = mats["token_count"]
            contrasts = {}
            pool = {
                "family_order": list(FAMILIES), "token_count": int(counts.sum()),
                "family_token_counts": counts.sum(axis=1).tolist(),
                "unique_prompt_count": counts.shape[1],
                "overlap": {name: float((mats[name + "_overlap_sum"].sum(axis=1)
                                         / counts.sum(axis=1)).mean()) for name in POLICIES},
                "contrasts": contrasts,
            }
            pooled[regime][split] = pool
            for name in PAIRS:
                difference = mats[name + "_sum"]
                heldout_reps = reps if split == "heldout" and name != "halfway_gain" else None
                summary = paired_summary(difference, counts, heldout_reps)
                contrasts[name] = summary
                if heldout_reps is not None:
                    for i, family in enumerate(FAMILIES):
                        cells[family][regime]["splits"]["heldout"].setdefault(
                            "paired_intervals_pp", {})[name] = summary["family_intervals_pp"][i]
                if split == "heldout" and name in THRESHOLDS:
                    threshold = THRESHOLDS[name]
                    passed = summary["point_pp"] >= threshold and summary["lcb_pp"] > 0
                    summary["prompt_deletion"] = deletion_range(difference, counts, pilot)
                    summary["progression"] = {"min_gain_pp": threshold, "lcb_strictly_above_pp": 0,
                                              "passed": passed}
                    for key, value in (("pp", "point_pp"), ("lcb_pp", "lcb_pp"), ("ucb_pp", "ucb_pp")):
                        metrics[f"{name}_{regime}_{key}"] = summary[value]
                    gate_cells.append(passed)
        members = fits["warmer_membership"][regime]
        diagnostic = {"families": members, "count": len(members)}
        heldout = pooled[regime]["heldout"]["contrasts"]
        diagnostic["per_family"] = {
            family: {
                "selected_temperatures": cells[family][regime]["selected_temperatures"],
                "tv_minus_kl_pp": heldout["tv_temp_gain"]["family_points_pp"][i],
                "tv_minus_restricted_pp": heldout["tv_minus_restricted"]["family_points_pp"][i],
            }
            for i, family in enumerate(FAMILIES)
        }
        if members:
            mats = prompt_matrices(rows, pilot, regime, "heldout", members,
                                   ["token_count", "tv_minus_restricted_sum"])
            summary = paired_summary(mats["tv_minus_restricted_sum"], mats["token_count"], reps)
            diagnostic["pooled"] = summary
            diagnostic["interpretation"] = ("pilot evidence against colder-only tuning in the warmer subset"
                                            if summary["lcb_pp"] > 0 else "unresolved: nonpositive lower bound")
            for key, value in (("pp", "point_pp"), ("lcb_pp", "lcb_pp"), ("ucb_pp", "ucb_pp")):
                metrics[f"warmer_tv_minus_restricted_{regime}_{key}"] = summary[value]
        else:
            diagnostic["pooled"] = None
            diagnostic["interpretation"] = "unresolved: empty fit-defined warmer subset"
        sharpening[regime] = diagnostic
    require("four_complete_gate_cells", len(gate_cells) == 4 and all(math.isfinite(x) for x in metrics.values()))
    metrics.update(verified_failed_effect_cells=gate_cells.count(False), pilot_gate_pass=int(all(gate_cells)))
    return metrics, pooled, sharpening


def handoff(metrics, status, exit_code, notes):
    elapsed = time.monotonic() - START
    seed_rows = []
    if status == "completed":
        seed_rows = [{"seed": 42, "score": metrics["pilot_gate_pass"], **metrics}]
    write_json(WORK / "result.json", {
        "schema_version": 1, "direction_id": "d01", "round": 1, "status": status,
        "agent_reported": {"exit_code": exit_code, "duration_s": elapsed, "gpu_hours": 0,
                           "deviations": []},
        "metrics": metrics, "per_seed": seed_rows,
        "artifacts": [path for path in FILES if (WORK / path).is_file()],
        "source_files": [FILES[0]], "notes": notes,
    })


def deadline(_signum, _frame):
    raise TimeoutError("The frozen 600-second wall-clock cap was reached.")


def main():
    SCRATCH.mkdir(exist_ok=True)
    OUT.mkdir(exist_ok=True)
    signal.signal(signal.SIGALRM, deadline)
    signal.setitimer(signal.ITIMER_REAL, max(0.001, CAP - (time.monotonic() - START)))
    AUDIT["execution"] = {
        "python": sys.version, "python_executable": sys.executable, "numpy": np.__version__,
        "gpu_hours": 0, "wall_clock_cap_s": CAP, "numerical_threads": dict.fromkeys(THREAD_VARS, 1),
        "formal_prompts_scored": 0, "live_records_parsed": 0, "process_cpu_s_start": time.process_time(),
    }
    try:
        metadata = check_inputs()
        pilot, domains = prompt_split()
        archive_exposure(pilot)
        frontier_fixtures()
        check_solver_fixtures()
        staged = extract_staged_solver()
        AUDIT["timing_s"]["pre_fit_elapsed"] = time.monotonic() - START
        data, fits = fit_replay(metadata, pilot, staged)
        AUDIT["timing_s"]["fit_frozen_elapsed"] = time.monotonic() - START
        cells, rows = score_replay(data, fits, pilot)
        after_scoring = hashlib.sha256(json.dumps(fits, sort_keys=True, allow_nan=False).encode()).hexdigest()
        require("frozen_parameters_unchanged", after_scoring == AUDIT["fit_parameters_sha256"])
        AUDIT["margin_bins"] = {
            family: {
                "edges": fits["families"][family]["margin_edges"],
                "removed_boundaries": fits["families"][family]["removed_boundaries"],
                "occupancies": {split: [entry["token_count"] for entry in summary["bins"]]
                                for split, summary in cells[family]["t05"]["splits"].items()},
            } for family in FAMILIES
        }
        reps = bootstrap_multiplicities(pilot, domains)
        metrics, pooled, sharpening = summarize(cells, rows, pilot, fits, reps)
        require("complete_prompt_score_table", len(rows) == 320 and
                len({(r["family"], r["regime"], r["split"], r["prompt_idx"]) for r in rows}) == len(rows))
        write_json(WORK / FILES[1], {
            "experiment_id": "E001", "seed": 42, "n_per_seed": 1, "metrics": metrics,
            "per_seed": [{"seed": 42, "score": metrics["pilot_gate_pass"], **metrics}],
            "per_seed_score_metric": "pilot_gate_pass",
            "family_cells": cells, "pooled": pooled, "sharpening_diagnostic": sharpening,
        })
        AUDIT["timing_s"]["scoring_and_statistics_elapsed"] = time.monotonic() - START
        AUDIT["execution"]["process_cpu_s"] = time.process_time() - AUDIT["execution"]["process_cpu_s_start"]
        AUDIT["correctness_errors"] = 0
        write_json(WORK / FILES[2], AUDIT)
        csv_temp = SCRATCH / "pilot_prompt_scores.csv.tmp"
        with csv_temp.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        csv_temp.replace(WORK / FILES[3])
        write_json(WORK / FILES[4], fits)
        AUDIT["timing_s"]["artifacts_written_elapsed"] = time.monotonic() - START
        write_json(WORK / FILES[2], AUDIT)
        handoff(metrics, "completed", 0,
                "Executed one paired CPU pilot sample at seed 42 with 2,000 internal bootstrap resamples. "
                "The 120 formal prompts were unscored. Live files were read for SHA-256 digests.")
    except Exception as exc:
        signal.setitimer(signal.ITIMER_REAL, 0)
        traceback.print_exc()
        AUDIT["error"] = f"{type(exc).__name__}: {exc}"
        AUDIT["timing_s"]["stopped_elapsed"] = time.monotonic() - START
        failed_checks = sum(not check["passed"] for check in AUDIT["checks"].values())
        AUDIT["correctness_errors"] = failed_checks
        metrics = {"correctness_errors": failed_checks}
        write_json(WORK / FILES[1], {"metrics": metrics, "error": AUDIT["error"]})
        write_json(WORK / FILES[2], AUDIT)
        exit_code = 124 if isinstance(exc, TimeoutError) else 1
        handoff(metrics, "partial" if AUDIT.get("fit_frozen_before_heldout_scoring") else "failed",
                exit_code, AUDIT["error"])
        return exit_code
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
