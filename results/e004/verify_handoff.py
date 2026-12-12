"""Independent E004 reconciliation from sufficient statistics and raw live records."""
from collections import Counter, defaultdict
import csv
import hashlib
import itertools
import json
import math
import re
from pathlib import Path

import numpy as np

FAMILIES = ("qwen25", "qwen3", "r1_qwen", "olmo2")
REGIMES = ("greedy", "t02", "t05", "t07", "t10", "t07p09", "t10p09")
POLICIES = ("Matched", "KL-Temp", "KL-Mean B8", "TV-Temp", "Restricted TV-Temp",
            "TV-Temp+TopK", "EQWF B1", "EQWF B4", "EQWF B8", "EQWF B16", "Midpoint B8",
            "CQWF", "Rank-Stratified CQWF", "Online-EQWF", "Online-CQWF")
LIVE_REGIMES = {"T0.5_p1.0": (.5, 1.), "T1.0_p1.0": (1., 1.), "T1.0_p0.9": (1., .9)}
METHODS = ("matched", "kl_temp", "tv_temp", "eqwf", "cqwf", "online_cqwf")
SEEDS = (101, 202)
PAIR = "tv_temp minus kl_temp"
EXPECTED_EOS = (
    ("T0.5_p1.0", 202, "dolly_12877", "kl_temp", 3),
    ("T0.5_p1.0", 101, "arc_371", "eqwf", 2),
    ("T1.0_p0.9", 101, "dolly_12877", "matched", 2),
    ("T1.0_p0.9", 101, "arc_371", "eqwf", 2),
    ("T1.0_p0.9", 101, "arc_371", "online_cqwf", 2),
)


def load(path):
    return json.loads(path.read_text())


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save(path, value):
    temp = path.parent.parent / "scratch" / (path.name + ".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def require(condition, field, key=None, observed=None, expected=None):
    if not condition:
        raise ValueError({"first_divergent_field": field, "key": key,
                          "observed": observed, "expected": expected})


def compare(observed, expected, field, key, tolerance=0):
    if isinstance(expected, dict):
        for name, value in expected.items():
            compare(observed[name], value, field + "." + str(name), key, tolerance)
    elif isinstance(expected, (list, tuple)):
        require(len(observed) == len(expected), field + ".length", key, len(observed), len(expected))
        for i, (a, b) in enumerate(zip(observed, expected)):
            compare(a, b, f"{field}[{i}]", key, tolerance)
    else:
        equal = (isinstance(observed, (float, int)) and
                 math.isclose(observed, expected, rel_tol=0, abs_tol=tolerance)
                 if isinstance(expected, float) else observed == expected)
        require(equal, field, key, observed, expected)


def prompt_bank(archive, audit):
    path = archive / "prompts_160.json"
    compare(digest(path), audit["source_sha256"][str(path)], "prompt bank digest", None)
    bank = load(path)
    require(len(bank) == 160 and len({p["prompt_id"] for p in bank}) == 160, "prompt identities")
    domains = {"code": "mbpp", "math": "gsm8k", "open_ended": "dolly", "science_qa": "arc"}
    groups = {name: [] for name in domains}
    for index, prompt in enumerate(bank):
        domain = prompt["domain"]
        text = prompt["text"]
        raw = text if domain == "open_ended" else text.split("\n\n", 1)[1]
        if domain == "science_qa":
            raw = re.split(r"\n[A-D1-4]\. ", raw)[0].removeprefix("Question: ")
        identity = f"{domains[domain]}:{prompt['source_index']}:{raw}"
        actual = hashlib.sha256(identity.encode()).hexdigest()
        compare(actual[:16], prompt["hash"], "prompt hash", index)
        compare(f"{domains[domain]}_{prompt['source_index']}", prompt["prompt_id"], "prompt ID", index)
        compare(actual, audit["split"]["rows"][index]["verified_sha256"], "audited prompt hash", index)
        groups[domain].append(index)
    for domain, ids in groups.items():
        compare([bank[i]["split"] for i in ids], ["pilot"] * 10 + ["formal"] * 30, "prompt split", domain)
    return bank, {domain: ids[10:] for domain, ids in groups.items()}


def draws_for(groups):
    rng = np.random.Generator(np.random.PCG64(42))
    return np.asarray([np.concatenate([rng.choice(sorted(ids), len(ids), replace=True)
                                       for _, ids in sorted(groups.items())])
                       for _ in range(2000)], dtype="<i4")


def draw_check(draws, audit, key):
    sha = hashlib.sha256(draws.tobytes()).hexdigest()
    compare(sha, audit["bootstrap"][key]["sha256"], "draw matrix digest", key)
    return {"sha256": sha, "shape": list(draws.shape), "dtype": "<i4",
            "rng": "separately initialized PCG64(42), replicate-major, sorted domains and archive indices"}


def ci(replicates):
    finite = replicates[np.isfinite(replicates)]
    return {"ci95": np.percentile(finite, [2.5, 97.5], method="linear").tolist() if finite.size else None,
            "undefined_replicates": int(replicates.size - finite.size)}


def replay(out, archive, bank, groups, audit, historical, plan, report):
    indices = sorted(itertools.chain.from_iterable(groups.values()))
    draws = draws_for(groups)
    report["draws"] = draw_check(draws, audit, "replay")
    historical_metrics = historical / "formal_metrics.json"
    report["historical_metrics_sha256"] = digest(historical_metrics)
    prior = load(historical_metrics)
    fresh = load(out / "formal_metrics.json")["candidate_primary_metrics"]
    report["frozen_fit_sha256"] = {"E004": digest(out / "frozen_fits.json"),
                                   "E003": digest(historical / "frozen_fits.json")}
    compare(report["frozen_fit_sha256"]["E004"], audit["fit_boundary"]["frozen_file_sha256"],
            "replay fit fingerprint", None)
    lengths = {family: load(archive / f"{family}_meta.json")["prompt_lengths"] for family in FAMILIES}
    expected = set(itertools.product(FAMILIES, REGIMES, POLICIES, indices))
    paired = {}
    support = {}
    stats_path = out / "replay_prompt_scores.csv"
    report["scores_sha256"] = digest(stats_path)
    with stats_path.open(newline="") as stream:
        for row in csv.DictReader(stream):
            if row["panel"] != "formal":
                continue
            family, regime, policy = (row[k] for k in ("family", "regime", "policy"))
            i = int(row["prompt_idx"])
            key = family, regime, policy, i
            require(key in expected and key not in paired, "formal CSV key", key)
            compare((row["prompt_id"], row["domain"]), (bank[i]["prompt_id"], bank[i]["domain"]), "prompt fields", key)
            n = int(row["rows"])
            compare(n, lengths[family][i], "formal row count", key)
            a, u, m, outside = (float(row[k]) for k in ("overlap_sum", "uncovered_sum", "support_sum", "outside_sum"))
            tol = plan["prompt_sum_absolute"]
            require(all(math.isfinite(x) and 0 <= x <= n + tol for x in (a, u, m, outside)),
                    "finite bounded sums", key, [a, u, m, outside])
            compare(a + u, m, "overlap plus uncovered", key, tol)
            compare(m + outside, float(n), "support plus outside", key, tol)
            group_key = family, regime, i
            compare([m, outside], support.setdefault(group_key, [m, outside]), "shared support", key, tol)
            paired[key] = n, a
    require(set(paired) == expected, "formal coverage", observed=len(paired), expected=len(expected))
    report["formal_coverage"] = {"prompt_policy_rows": len(paired), "policy_cells": len(expected)//len(indices),
                                 "prompts_per_cell": len(indices)}
    report["cells"] = {}
    for regime in ("t05", "t10"):
        for contrast, a, b in (("eqwf_gain", "EQWF B8", "KL-Mean B8"), ("tv_temp_gain", "TV-Temp", "KL-Temp")):
            rates, samples, counts = [], [], {}
            for family in FAMILIES:
                totals = np.zeros(160, dtype=np.int64)
                delta = np.zeros(160)
                for i in indices:
                    na, ov_a = paired[family, regime, a, i]
                    nb, ov_b = paired[family, regime, b, i]
                    compare(na, nb, "paired row count", (family, regime, i))
                    totals[i] = na
                    delta[i] = ov_a - ov_b
                counts[family] = int(totals.sum())
                rates.append(math.fsum(delta) / counts[family])
                samples.append(delta[draws].sum(axis=1) / totals[draws].sum(axis=1))
            point = 100 * math.fsum(rates) / len(FAMILIES)
            lo, hi = ci(100 * np.mean(samples, axis=0))["ci95"]
            values = {}
            for suffix, value in (("_pp", point), ("_lcb_pp", lo), ("_ucb_pp", hi)):
                key = f"{contrast}_{regime}{suffix}"
                comparisons = {}
                for label, x, y, tol in (
                    ("independent_vs_production", value, fresh[key], plan["replay_e004_abs_pp"]),
                    ("independent_vs_e003", value, prior[key], plan["replay_e003_abs_pp"]),
                    ("production_vs_e003", fresh[key], prior[key], plan["replay_e003_abs_pp"]),
                ):
                    require(math.isfinite(x) and math.isfinite(y), "finite primary values", key)
                    comparisons[label] = {"left": x, "right": y, "signed_difference_pp": x-y,
                                          "absolute_difference_pp": abs(x-y), "tolerance_pp": tol,
                                          "passed": abs(x-y) <= tol}
                values[key] = comparisons
            report["cells"][f"{contrast}_{regime}"] = {"family_rows": counts, "comparisons": values}
    failures = [key for cell in report["cells"].values() for key, values in cell["comparisons"].items()
                if not all(v["passed"] for v in values.values())]
    if failures:
        report["first_divergent_stage"] = (
            "E004 aggregation" if any(not values["independent_vs_production"]["passed"]
                for cell in report["cells"].values() for values in cell["comparisons"].values())
            else "Historical or fresh fit" if len(set(report["frozen_fit_sha256"].values())) > 1
            else "Historical or fresh scoring/aggregation")
    require(not failures, "primary intervals reconciliation", observed=failures)


def keyed_csv(path):
    rows = {}
    with path.open(newline="") as stream:
        for row in csv.DictReader(stream):
            key = row["pair_key"], row["regime"], int(row["seed"]), row["prompt_id"], row["method"]
            require(key not in rows, "duplicate CSV key", [str(path), *key])
            rows[key] = row
    return rows


def live_inputs(out, archive, bank, groups, audit, historical, report):
    selected = [i for _, ids in sorted(groups.items()) for i in ids[:6]]
    ids = [bank[i]["prompt_id"] for i in selected]
    prompts = {bank[i]["prompt_id"]: bank[i] for i in selected}
    schedule = list(itertools.product(LIVE_REGIMES, METHODS, SEEDS, ids))
    expected = {(f, reg, seed, prompt, method) for f in FAMILIES for reg, method, seed, prompt in schedule}
    fresh_path, old_path = out / "live_rollout_audit.csv", historical / "live_rollout_audit.csv"
    report["csv_sha256"] = {"E004": digest(fresh_path), "E003": digest(old_path)}
    csv_tables = {"E004": keyed_csv(fresh_path), "E003": keyed_csv(old_path)}
    for name, table in csv_tables.items():
        require(set(table) == expected, "CSV schedule coverage", name,
                {"missing": sorted(expected-set(table)), "extra": sorted(set(table)-expected)})
    report["raw_sha256"] = {}
    rows, case_details = {}, {}
    cap_overruns = 0
    zero_counts = defaultdict(int)
    for family in FAMILIES:
        raw_path = archive / f"{family}_live_spec.jsonl"
        meta_path = archive / f"{family}_live_meta.json"
        meta = load(meta_path)
        sha = digest(raw_path)
        compare(sha, meta["jsonl_sha256"], "JSONL digest vs metadata", family)
        compare(sha, audit["archive_sha256"][raw_path.name]["actual"], "JSONL digest vs locked archive", family)
        report["raw_sha256"][family] = {"data": sha, "metadata": digest(meta_path)}
        compare(meta["pair_key"], family, "live metadata family", family)
        compare(meta["regimes"], [{"name": k, "temp": t, "top_p": p} for k, (t, p) in LIVE_REGIMES.items()],
                "live metadata regimes", family)
        compare(meta["methods"], list(METHODS), "live metadata methods", family)
        compare(meta["seeds"], list(SEEDS), "live metadata seeds", family)
        compare([meta[k] for k in ("gamma", "max_new_tokens", "top_k", "n_live_prompts")],
                [5, 96, 64, 24], "live metadata constants", family)
        gamma, cap = meta["gamma"], meta["max_new_tokens"]
        with raw_path.open() as stream:
            for line_no, (line, position) in enumerate(itertools.zip_longest(stream, schedule), 1):
                require(line is not None and position is not None, "raw schedule length", (family, line_no))
                regime, method, seed, prompt = position
                raw = json.loads(line)
                key = family, regime, seed, prompt, method
                compare(tuple(raw[k] for k in ("pair_key", "regime", "seed", "prompt_id", "method")),
                        key, "raw schedule key", (family, line_no))
                require(key not in rows, "duplicate raw key", key)
                compare(raw["domain"], prompts[prompt]["domain"], "raw prompt domain", key)
                compare((raw["temp"], raw["top_p"]), LIVE_REGIMES[regime], "raw regime parameters", key)
                g, r, a = (raw[k] for k in ("generated", "rounds", "accepted_total"))
                accepted, reached = raw["pos_accepts"], raw["pos_trials"]
                require(len(accepted) == len(reached) == gamma and
                        all(type(x) is int for x in (g, r, a, *accepted, *reached)), "raw integer fields", key)
                require(sum(accepted) == a and reached[0] == r and
                        all(0 <= x <= y <= r for x, y in zip(accepted, reached)) and
                        all(y <= x for x, y in zip(accepted, reached[1:])), "raw positions", key)
                # One target token precedes the loop. Every counted block adds one bonus or residual
                # beyond its accepted draft tokens, then an EOS can truncate that block's suffix.
                as_run, capped = g - 1, min(g, cap) - 1
                eos, overrun = a + r - as_run, as_run - capped
                require(1 <= g <= cap + 1 and (r > 0 or g == 1) and 0 <= eos <= gamma and overrun in (0, 1)
                        and a + r - capped == eos + overrun, "raw integer token reconciliation", key)
                if eos:
                    feasible = []
                    for n_accepted in range(eos, gamma+1):
                        pre_block = g + eos - (n_accepted + 1)
                        if not (max(1, r) <= pre_block < cap and accepted[n_accepted-1] > 0):
                            continue
                        block_gamma = min(gamma, cap-pre_block)
                        if n_accepted == block_gamma or (n_accepted < block_gamma and
                                                        reached[n_accepted] > accepted[n_accepted]):
                            feasible.append({"final_block_accepted": n_accepted, "pre_block_generated": pre_block,
                                             "final_block_gamma": block_gamma, "full_final_block": n_accepted + 1})
                    require(family == "qwen25" and g <= cap and feasible, "final block EOS suffix bounds", key)
                    case_details[(regime, seed, prompt, method, eos)] = {
                        "key": list(key), "generated": g, "rounds": r, "accepted_total": a,
                        "gamma": gamma, "post_initial": as_run, "capped_post_initial": capped,
                        "E": eos, "C": overrun, "feasible_final_block_bounds": feasible,
                        "source_line": line_no}
                cap_overruns += overrun
                zero_counts[family, regime, seed, method] += int(r == 0)
                derived = dict(E=eos, C=overrun, post_initial=as_run, capped_post_initial=capped,
                    round_eligible=r > 0, wall_eligible=raw["wall_s"] > 0, source_line=line_no,
                    target_only_subset=prompt in ids[:8], rebuilds_inferred=sum(reached)//32 if method == "online_cqwf" else 0)
                raw_fields = {name: value for name, value in raw.items() if name not in ("pos_trials", "pos_accepts")}
                for name in ("wall_s", "draft_s", "shape_s", "verify_s", "tokens_per_s"):
                    value = raw.get(name)
                    require((value is None and name == "tokens_per_s" and r == 0) or
                            (value is not None and math.isfinite(value) and value >= 0), "timing " + name, key, value)
                raw_fields["tokens_per_s"] = raw.get("tokens_per_s")
                for name, values in (("pos_trials", reached), ("pos_accepts", accepted)):
                    raw_fields.update({f"{name}_{j}": x for j, x in enumerate(values, 1)})
                for version, table in csv_tables.items():
                    for field, value in {**raw_fields, **derived}.items():
                        cell = table[key][field]
                        if type(value) is float:
                            cell = float(cell)
                        elif type(value) is int:
                            cell = int(cell)
                        elif value is None:
                            cell = None if cell == "" else cell
                        elif type(value) is bool:
                            value = str(value)
                        compare(cell, value, f"{version}.{field}", key)
                rows[key] = {**raw_fields, **derived}
    compare(Counter(k[2] for k in rows), {101: 1728, 202: 1728}, "live records per seed", None)
    require(set(rows) == expected, "raw schedule set", observed=len(rows), expected=len(expected))
    require(set(case_details) == set(EXPECTED_EOS), "positive E case set", observed=list(case_details),
            expected=EXPECTED_EOS)
    compare(cap_overruns, 2425, "cap overruns", None)
    report.update(records=len(rows), records_by_seed={str(s): sum(k[2] == s for k in rows) for s in SEEDS},
                  eos_cases=[case_details[k] for k in EXPECTED_EOS], cap_overruns=cap_overruns,
                  zero_round_total=sum(zero_counts.values()),
                  zero_round_cells=[dict(family=f, regime=r, seed=s, method=m, zero_round=x,
                                         positive_round=24-x)
                                    for (f, r, s, m), x in zero_counts.items()],
                  unavailable_fields={"token_identity": "No token IDs in archive", "EOS_position": "No exact EOS index stored",
                                      "online_rebuild_counter": "Inferred from reached positions, no directly stored counter"},
                  timing="Raw values at recorded precision under the fixed archive execution order")
    return rows, selected


def select_metrics(row):
    rounds = row["rounds"]
    yield "verifier_accounted_efficiency", rounds + row["accepted_total"], rounds
    yield "as_run_committed_progress", row["post_initial"], rounds
    yield "capped_committed_progress", row["capped_post_initial"], rounds
    for j in range(1, 6):
        a, t = row[f"pos_accepts_{j}"], row[f"pos_trials_{j}"]
        yield f"survival_pos{j}", a, rounds
        yield f"conditional_pos{j}", a, t
        yield f"reached_pos{j}_per_round", t, rounds


def ratios(array, draws):
    n, d = map(int, array.sum(axis=0))
    records = array[draws].sum(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        samples = records[:, 0] / records[:, 1]
    return {"numerator": n, "denominator": d, "rate": n/d if d else None,
            "zero_denominator_reason": None if d else "No observed denominator exposure"}, samples


def aggregate(rows, draws):
    stats = defaultdict(lambda: np.zeros((160, 2), dtype="int64"))
    totals = dict.fromkeys(("rounds", "accepted_total", "post_initial", "capped_post_initial", "E", "C"), 0)
    for i, row in rows:
        for metric, n, d in select_metrics(row):
            stats[metric][i] += (n, d)
        for name in totals:
            totals[name] += row[name]
    require(totals["rounds"] > 0, "positive pooled rounds")
    levels, samples = {}, {}
    for name, array in stats.items():
        levels[name], samples[name] = ratios(array, draws)
    exposure = {"rounds": totals["rounds"],
                "position_reached": [levels[f"conditional_pos{j}"]["denominator"] for j in range(1, 6)],
                "position_accepted": [levels[f"conditional_pos{j}"]["numerator"] for j in range(1, 6)]}
    return totals, levels, samples, exposure


def level_values(level):
    return {k: level[k] for k in ("numerator", "denominator", "rate")}


def verify_family_live(fam, reg, rows, selected, bank, draws, archives, tolerance):
    family_key = fam, reg
    summaries = {}
    by_method = {m: {(i, s): rows[fam, reg, s, bank[i]["prompt_id"], m]
                     for i in selected for s in SEEDS} for m in METHODS}
    for method, table in by_method.items():
        eligible = [(i, row) for (i, _), row in table.items() if row["rounds"] > 0]
        totals, levels, _, exposures = aggregate(eligible, draws)
        for version, dataset in archives.items():
            stored = dataset["families"][fam]["regimes"][reg]["methods"][method]
            compare(stored, {"records": len(table), "zero_round": len(table)-len(eligible),
                             "rounds": totals["rounds"], "accepted_total": totals["accepted_total"],
                             "sum_E": totals["E"], "sum_C": totals["C"]},
                    version + ".method totals", (*family_key, method))
            for name, level in levels.items():
                compare(stored["ratios"][name], {**level_values(level), "records_eligible": len(eligible)},
                        version + ".method rates", (*family_key, method, name), tolerance)
        summaries[method] = {"eligible_round_records": len(eligible), "loss_and_token_totals": totals,
                             "ratios": levels, "exposure": exposures}
    tv, kl = by_method["tv_temp"], by_method["kl_temp"]
    eligible = [k for k in tv if tv[k]["rounds"] > 0 and kl[k]["rounds"] > 0]
    seed_counts = {str(s): sum(seed == s for _, seed in eligible) for s in SEEDS}
    info = {method: aggregate([(k[0], table[k]) for k in eligible], draws)
            for method, table in (("tv_temp", tv), ("kl_temp", kl))}
    totals = {method: v[0] for method, v in info.items()}
    exposures = {method: v[3] for method, v in info.items()}
    deductions = {method: {"E_per_round": v["E"]/v["rounds"], "C_per_round": v["C"]/v["rounds"]}
                  for method, v in totals.items()}
    a_levels, b_levels = info["tv_temp"][1], info["kl_temp"][1]
    differences, replicates = {}, {}
    for name, left in a_levels.items():
        right = b_levels[name]
        ra, rb = left["rate"], right["rate"]
        samples = info["tv_temp"][2][name] - info["kl_temp"][2][name]
        differences[name] = {"eligible_pairs": len(eligible), "left": left, "right": right,
                             "difference": ra-rb if None not in (ra, rb) else None, **ci(samples)}
        replicates[name] = samples
    for version, dataset in archives.items():
        stored = dataset["families"][fam]["regimes"][reg]["pairs"][PAIR]
        compare(stored["round_accounting"], totals, version + ".pair accounting", family_key)
        compare(stored["eligible_matched_round_records_by_seed"], seed_counts, version + ".paired seed eligibility", family_key)
        for name, stats in differences.items():
            reduced = {**stats, "left": level_values(stats["left"]), "right": level_values(stats["right"])}
            compare(stored[name], reduced, version + ".family paired statistic " + name, family_key, tolerance)
        for method, side in (("tv_temp", "left"), ("kl_temp", "right")):
            v, a, c = (stored[metric][side]["rate"] for metric in (
                "verifier_accounted_efficiency", "as_run_committed_progress", "capped_committed_progress"))
            compare({"E_per_round": v-a, "C_per_round": a-c}, deductions[method],
                    version + ".paired loss rate deductions", (*family_key, method), tolerance)
    return {"paired_metrics": differences, "eligible_pairs_by_seed": seed_counts,
            "paired_counts": totals, "paired_exposures": exposures, "paired_rate_deductions": deductions,
            "standalone_method_counts_and_rates": summaries}, replicates


def mean_defined(values):
    return math.fsum(values) / len(values) if None not in values else None


def live(out, archive, bank, groups, audit, historical, plan, report):
    rows, selected = live_inputs(out, archive, bank, groups, audit, historical, report)
    draws = draws_for({d: ids[:6] for d, ids in groups.items()})
    report["draws"] = draw_check(draws, audit, "live_separate_reset_stream")
    archives = {"E004": load(out / "live_metrics.json"), "E003": load(historical / "live_metrics.json")}
    tolerance = plan["live_native_absolute"]
    report["regimes"] = {}
    for reg in LIVE_REGIMES:
        families, family_samples = {}, {}
        for fam in FAMILIES:
            families[fam], family_samples[fam] = verify_family_live(fam, reg, rows, selected, bank,
                                                                    draws, archives, tolerance)
        results = {}
        for name in family_samples[FAMILIES[0]]:
            values = [families[f]["paired_metrics"][name] for f in FAMILIES]
            results[name] = {"difference": mean_defined([x["difference"] for x in values]),
                             "tv_temp": mean_defined([x["left"]["rate"] for x in values]),
                             "kl_temp": mean_defined([x["right"]["rate"] for x in values]),
                             "matched_record_counts_by_family": {f: x["eligible_pairs"] for f, x in zip(FAMILIES, values)},
                             **ci(np.mean([family_samples[f][name] for f in FAMILIES], axis=0))}
            for version, dataset in archives.items():
                for key in ("difference", "ci95", "undefined_replicates"):
                    compare(dataset["equal_family"][reg][PAIR][name][key], results[name][key],
                            version + ".equal-family " + key, (reg, name), tolerance)
                stored = dataset["primary_temperature_pair"][reg]["matched_equal_family_levels"]
                if name in stored:
                    compare(stored[name], results[name], version + ".matched equal-family levels", (reg, name), tolerance)
        v, a, c = (results[metric]["difference"] for metric in (
            "verifier_accounted_efficiency", "as_run_committed_progress", "capped_committed_progress"))
        erased = v > 0 and a <= 0
        bounds = results["capped_committed_progress"]["ci95"]
        report["regimes"][reg] = {"families": families, "equal_family": results,
            "verifier_gain_erased_by_eos": erased, "cap_change_in_difference": c-a,
            "capped_progress_strictly_positive_lcb": bounds is not None and bounds[0] > 0,
            "capped_progress_nonpositive_ucb": bounds is not None and bounds[1] <= 0,
            "committed_progress_transport": "supported" if bounds and bounds[0] > 0 and not erased else "unestablished"}


def main(out, archive, historical, plan):
    audit = load(out / "formal_audit.json")
    reports = {}
    for name, phase in (("replay", replay), ("live", live)):
        report = {"experiment_id": "E004", "round": 4, "passed": False, "discrepancies": [],
                  "tolerance_plan_sha256": digest(out / "reconciliation_plan.json"),
                  "historical_manifest_sha256": digest(historical.parent.parent / "execution_manifest.json")}
        try:
            bank, groups = prompt_bank(archive, audit)
            phase(out, archive, bank, groups, audit, historical, plan, report)
            report["passed"] = True
        except Exception as exc:
            if isinstance(exc, TimeoutError):
                raise
            issue = exc.args[0] if exc.args and isinstance(exc.args[0], dict) else {
                "first_divergent_field": "verification execution", "observed": str(exc), "type": type(exc).__name__}
            report["discrepancies"].append(issue)
            print(f"{name} reconciliation failed: {issue}", flush=True)
        finally:
            save(out / f"{name}_reconciliation.json", report)
        reports[name] = report
        print(f"{name} reconciliation passed={report['passed']}", flush=True)
    return reports
