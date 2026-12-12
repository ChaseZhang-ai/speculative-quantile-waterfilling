"""Recompute archive and fresh replay results and archived scalar rollout contrasts."""

import argparse
import csv
import itertools
from collections import defaultdict
from pathlib import Path

import numpy as np


FAMILIES = ("qwen25", "qwen3", "r1_qwen", "olmo2")
REGIMES = ("greedy", "t02", "t05", "t07", "t10", "t07p09", "t10p09")
PRIMARY = ("t05", "t10")
LIVE = ("T0.5_p1.0", "T1.0_p1.0", "T1.0_p0.9")
NUCLEUS_REGIME = "T1.0_p0.9"
OMITTED_PAIR = "r1_qwen"
B8 = ("EQWF B8", "KL-Mean B8")
SCALAR = ("TV-Temp", "KL-Temp")
CROSS = (B8[0], SCALAR[0])
MIDPOINT = ("Midpoint B8", B8[1])
PREQUENTIAL = (("Online-EQWF", B8[0]), ("Online-CQWF", "CQWF"))
PROMPTS_PER_DOMAIN = 30
DRAWS = 2000
LIVE_STATS = {
    "verifier": ("verifier_tokens", "rounds", "round_eligible", 1),
    "committed": ("post_initial", "rounds", "round_eligible", 1),
    "capped": ("capped_post_initial", "rounds", "round_eligible", 1),
    "position_1_survival": ("pos_accepts_1", "rounds", "round_eligible", 100),
    "position_5_exposure": ("pos_trials_5", "rounds", "round_eligible", 100),
    "position_5_conditional": ("pos_accepts_5", "pos_trials_5", "round_eligible", 100),
    "throughput": ("post_initial", "wall_s", "wall_eligible", 1),
}


def csv_rows(path):
    with path.open(newline="", encoding="utf-8") as handle:
        yield from csv.DictReader(handle)


def prompt_order(prompt_indices, prompts_per_domain, seed=42):
    strata = defaultdict(list)
    for index, (_, domain) in prompt_indices.items():
        strata[domain].append(index)
    groups = [sorted(strata[domain]) for domain in sorted(strata)]
    if len(groups) != 4 or any(len(group) != prompts_per_domain for group in groups):
        raise ValueError("Unexpected number of prompts by domain")
    order = [index for group in groups for index in group]
    rng = np.random.Generator(np.random.PCG64(seed))
    # Use the same replicate-major draw sequence for every arm, regime and model pair.
    offsets = np.arange(len(order)).reshape(len(groups), prompts_per_domain)
    draws = np.array([
        np.concatenate([rng.choice(group, len(group), replace=True) for group in offsets])
        for _ in range(DRAWS)
    ])
    return order, draws


def ratio(stats, draws):
    totals = stats.sum(axis=0)
    boot = stats[draws].sum(axis=1)
    if totals[1] <= 0 or np.any(boot[:, 1] <= 0):
        raise ValueError("Undefined pooled rate")
    return totals[0] / totals[1], boot[:, 0] / boot[:, 1]


def contrast(arrays, draws, scale=1):
    left, right = zip(*(tuple(ratio(arm, draws) for arm in pair) for pair in arrays))
    left_levels, left_boot = map(np.array, zip(*left))
    right_levels, right_boot = map(np.array, zip(*right))
    family_gaps = scale * (left_levels - right_levels)
    gain = family_gaps.mean()
    interval = np.percentile(scale * (left_boot - right_boot).mean(axis=0),
                             [2.5, 97.5], method="linear")
    return (scale * left_levels.mean(), scale * right_levels.mean(),
            gain, *interval, *family_gaps)


def print_contrast(regime, metric, results):
    print(regime, metric, *(f"{value:.6f}" for value in results), sep="\t")


def replay(path):
    stats = {}
    prompts = {}
    policies = set(B8 + SCALAR + MIDPOINT + PREQUENTIAL[0] + PREQUENTIAL[1])
    for row in csv_rows(path):
        if row["panel"] != "formal" or row["policy"] not in policies:
            continue
        index = int(row["prompt_idx"])
        prompt = row["prompt_id"], row["domain"]
        key = row["family"], row["regime"], row["policy"], index
        if key in stats or prompts.setdefault(index, prompt) != prompt:
            raise ValueError(f"Duplicate or mismatched replay row for {key}")
        stats[key] = float(row["overlap_sum"]), int(row["rows"]), float(row["outside_sum"])
    order, draws = prompt_order(prompts, PROMPTS_PER_DOMAIN)
    regimes = tuple(dict.fromkeys(key[1] for key in stats))
    if set(regimes) != set(REGIMES):
        raise ValueError(f"Unexpected replay regimes {regimes}")
    print("REPLAY (arm levels in percent, differences and intervals in pp)")
    print("regime\tcontrast\tleft\tright\tgap\tlo\thi\t" + "\t".join(FAMILIES))
    for regime in REGIMES:
        outside = np.mean([
            ratio(np.array([stats[family, regime, B8[0], i] for i in order])[:, [2, 1]],
                  draws)[0]
            for family in FAMILIES
        ])
        print(regime, "outside_percent", f"{100 * outside:.6f}", sep="\t")
        comparisons = (B8, SCALAR)
        if regime in PRIMARY:
            comparisons += (CROSS, MIDPOINT) + PREQUENTIAL
        for a, b in comparisons:
            arrays = [
                [np.array([stats[family, regime, arm, i][:2] for i in order]) for arm in (a, b)]
                for family in FAMILIES
            ]
            if any(not np.array_equal(left[:, 1], right[:, 1]) for left, right in arrays):
                raise ValueError(f"Unpaired replay row counts in {regime} for {a} versus {b}")
            print_contrast(regime, f"{a} minus {b}", contrast(arrays, draws, 100))
    return prompts


def live(path, replay_prompts):
    prompt_indices = {prompt: index for index, prompt in replay_prompts.items()}
    records = {}
    prompts = {}
    methods = ("tv_temp", "kl_temp")
    seeds = (101, 202)
    for row in csv_rows(path):
        if row["method"] not in methods:
            continue
        prompt = row["prompt_id"], row["domain"]
        index = prompt_indices[prompt]
        prompts[index] = prompt
        key = row["pair_key"], row["regime"], int(row["seed"]), index, row["method"]
        if key in records:
            raise ValueError(f"Duplicate rollout {key}")
        row["verifier_tokens"] = int(row["rounds"]) + int(row["accepted_total"])
        records[key] = row

    order, draws = prompt_order(prompts, 6)
    expected = set(itertools.product(FAMILIES, LIVE, seeds, order, methods))
    if records.keys() != expected:
        raise ValueError("Incomplete scalar rollout panel")
    print("\nLIVE (throughput in tokens/s, positions in pp, other metrics in tokens/round)")
    print("regime\tmetric\tTV\tKL\tgap\tlo\thi\t" + "\t".join(FAMILIES))
    for regime in LIVE:
        pairs = [
            [[(records[family, regime, seed, index, "tv_temp"], records[family, regime, seed, index, "kl_temp"])
              for seed in seeds] for index in order]
            for family in FAMILIES
        ]
        for name, (numerator, denominator, eligibility, scale) in LIVE_STATS.items():
            arrays = []
            for family in pairs:
                stats = np.zeros((2, len(order), 2))
                for i, prompt_pairs in enumerate(family):
                    for pair in prompt_pairs:
                        if all(row[eligibility] == "True" for row in pair):
                            for j, row in enumerate(pair):
                                stats[j, i] += (float(row[numerator]), float(row[denominator]))
                arrays.append(stats)
            print_contrast(regime, name, contrast(arrays, draws, scale))
            if regime == NUCLEUS_REGIME and name == "throughput":
                retained = [stats for family, stats in zip(FAMILIES, arrays)
                            if family != OMITTED_PAIR]
                print("\nNUCLEUS THROUGHPUT SENSITIVITY (tokens/s, descriptive)")
                print("regime\tcontrast\tTV\tKL\tgap\tlo\thi\t"
                      + "\t".join(family for family in FAMILIES if family != OMITTED_PAIR))
                print_contrast(regime, f"exclude {OMITTED_PAIR}", contrast(retained, draws, scale))


def fresh_replay(path):
    pairs = ("qwen3", "olmo2")
    arms = ("eqwf_b8", "kl_mean_b8", "tv_temp", "kl_temp")
    stats = {}
    prompts = {}
    for row in csv_rows(path):
        if row["split"] != "main_eval":
            continue
        index = int(row["fresh_idx"])
        prompt = row["prompt_id"], row["domain"]
        key = row["pair"], row["policy"], index
        if key in stats or prompts.setdefault(index, prompt) != prompt:
            raise ValueError(f"Duplicate or mismatched fresh replay row for {key}")
        stats[key] = float(row["overlap_sum"]), int(row["n_tokens"])

    order, draws = prompt_order(prompts, 12, seed=20261211)
    if stats.keys() != set(itertools.product(pairs, arms, order)):
        raise ValueError("Incomplete fresh replay panel")
    scores = {}
    for pair in pairs:
        counts = np.array([stats[pair, arms[0], i][1] for i in order])
        for arm in arms:
            values = np.array([stats[pair, arm, i] for i in order])
            if not np.array_equal(counts, values[:, 1]):
                raise ValueError(f"Unpaired fresh replay row counts for {pair}")
            point, replicates = ratio(values, draws)
            scores[pair, arm] = 100 * np.concatenate(([point], replicates))

    comparisons = ((arms[0], arms[1]), (arms[0], arms[2]), (arms[2], arms[3]))
    estimates = {arm: [scores[pair, arm] for pair in pairs] for arm in arms}
    for left, right in comparisons:
        estimates[f"{left}_minus_{right}"] = [
            scores[pair, left] - scores[pair, right] for pair in pairs
        ]

    print("\nFRESH REPLAY (arm levels in percent, contrasts in pp)")
    print("panel\tmetric\tpoint\tlo\thi")
    for metric, estimates_by_pair in estimates.items():
        panels = (*pairs, "equal_pair")
        all_estimates = (*estimates_by_pair, np.mean(estimates_by_pair, axis=0))
        for panel, estimate in zip(panels, all_estimates):
            bounds = np.percentile(estimate[1:], [2.5, 97.5], method="linear")
            print_contrast(panel, metric, (estimate[0], *bounds))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("artifacts", type=Path,
                        help="directory containing the E004 replay and rollout CSVs")
    parser.add_argument("--fresh", type=Path,
                        help="directory containing the fresh replay prompt-score CSV")
    args = parser.parse_args()
    folder = args.artifacts
    prompts = replay(folder / "replay_prompt_scores.csv")
    live(folder / "live_rollout_audit.csv", prompts)
    if args.fresh:
        fresh_replay(args.fresh / "fresh_prompt_scores.csv")


if __name__ == "__main__":
    main()
