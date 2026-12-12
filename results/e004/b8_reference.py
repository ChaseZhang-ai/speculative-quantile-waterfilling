#!/usr/bin/env python3
"""Independent scalar B8 fit and replay reconstruction from an archived NPZ."""
from bisect import bisect_right
import hashlib
import heapq
import json
import math

import numpy as np


def octiles(margins):
    ordered = sorted(margins)
    raw = []
    for k in range(1, 8):
        index = (len(ordered) - 1) * (k / 8)
        lo = int(index)
        fraction = index - lo
        a, b = ordered[lo], ordered[min(lo + 1, len(ordered) - 1)]
        # The frozen linear interpolation evaluates from the nearer endpoint.
        raw.append(a + (b - a) * fraction if fraction < 0.5
                   else b - (b - a) * (1 - fraction))
    edges = sorted(set(raw))
    removed = []
    while True:
        occupancy = [0] * (len(edges) + 1)
        for value in margins:
            occupancy[bisect_right(edges, value)] += 1
        if 0 not in occupancy:
            break
        removed.append(edges.pop(min(occupancy.index(0), len(edges) - 1)))
    return {"fit_quantiles": raw, "edges": edges, "occupancy": occupancy,
            "removed_empty_boundaries": removed}


def target_row(logits, temperature, partition):
    probabilities = [math.exp(value / temperature - partition) for value in logits]
    mass = math.fsum(probabilities)
    if mass > 1.0:
        probabilities = [value / mass for value in probabilities]
        while math.fsum(probabilities) > 1.0:
            probabilities = [math.nextafter(value, 0.0) for value in probabilities]
    return probabilities


def segments(coordinate):
    ordered = sorted(coordinate)
    start = 0.0
    for index, end in enumerate(ordered):
        if end > start:
            yield (index - len(ordered), start, end)
            start = end


def waterfill(coordinates):
    streams = [iter(segments(column)) for column in coordinates]
    heap = []
    for rank, stream in enumerate(streams):
        segment = next(stream, None)
        if segment is not None:
            slope, start, end = segment
            heap.append((slope, rank, start, end))
    heapq.heapify(heap)
    allocation = [0.0] * len(coordinates)
    while heap:
        _, rank, start, end = heapq.heappop(heap)
        remaining = 1.0 - math.fsum(allocation)
        if remaining <= end - start:
            allocation[rank] = min(end, start + max(remaining, 0.0))
            return allocation
        allocation[rank] = end
        segment = next(streams[rank], None)
        if segment is not None:
            slope, start, end = segment
            heapq.heappush(heap, (slope, rank, start, end))
    for rank, current in enumerate(allocation):
        remaining = 1.0 - math.fsum(allocation)
        if remaining <= 0:
            break
        allocation[rank] = current + min(remaining, 1.0 - current)
    return allocation


def simplex_error(q):
    if any(not math.isfinite(x) or x < 0.0 for x in q):
        return math.inf
    return abs(math.fsum(q) - 1.0)


def fit_group(rows, width, tol, kkt_tolerance, pool=None):
    if not rows:
        if pool is None:
            uniform = [1.0 / width] * width
            return {"eq": uniform, "kl": uniform, "fallback": "uniform_zero_mass",
                    "certificate": None, "rows": 0}
        return {**pool, "fallback": "pooled_all_fit", "rows": 0}
    columns = list(zip(*rows))
    totals = [math.fsum(column) for column in columns]
    total = math.fsum(totals)
    if total == 0:
        eq = kl = [1.0 / width] * width
        fallback = "uniform_zero_mass"
    else:
        kl = [value / total for value in totals]
        eq = waterfill(columns)
        fallback = "none"
    right = max((sum(value > q + tol for value in column) / len(rows)
                 for q, column in zip(eq, columns) if q < 1.0), default=0.0)
    left = min((sum(value >= q - tol for value in column) / len(rows)
                for q, column in zip(eq, columns) if q > 0.0), default=1.0)
    eq_error, kl_error = simplex_error(eq), simplex_error(kl)
    return {"eq": eq, "kl": kl, "fallback": fallback, "rows": len(rows),
            "certificate": {"lower": right, "upper": left, "eq_simplex_error": eq_error,
                            "kl_simplex_error": kl_error,
                            "passed": right <= left + kkt_tolerance
                            and max(eq_error, kl_error) <= tol}}


def rebuild(path, fit_ids, formal_ids, temperature, width, tol, kkt_tolerance):
    """Fit then independently assign both policies to every covered archive row."""
    with np.load(path, allow_pickle=False) as archive:
        ids = archive["prompt_idx"].tolist()
        positions = archive["pos_idx"].tolist()
        draft = archive["d_top_z"].tolist()
        logits = archive["t_at_d_z"].tolist()
        partitions = archive[f"t_lse_T{temperature}"].tolist()
    fit_set, formal_set = set(fit_ids), set(formal_ids)
    if fit_set & formal_set or (set(ids) - fit_set - formal_set):
        raise ValueError("Unexpected or overlapping split identities in reference archive")
    margins = [row[0] - row[1] for row in draft]
    fit_rows = [i for i, prompt in enumerate(ids) if prompt in fit_set]
    bins = octiles([margins[i] for i in fit_rows])
    edges = bins["edges"]
    assignment = [bisect_right(edges, value) for value in margins]
    targets = [target_row(logits[i], temperature, partitions[i]) for i in fit_rows]
    grouped = [[] for _ in bins["occupancy"]]
    for row, target in zip(fit_rows, targets):
        grouped[assignment[row]].append(target)
    pool = fit_group(targets, width, tol, kkt_tolerance)
    fits = [fit_group(rows, width, tol, kkt_tolerance, pool) for rows in grouped]
    fit_record = {**bins, "pool": pool, "groups": fits,
                  "fit_prompt_indices": list(fit_ids), "formal_prompt_indices": list(formal_ids)}
    fit_record["sha256"] = hashlib.sha256(json.dumps(
        fit_record, sort_keys=True, allow_nan=False).encode()).hexdigest()

    # Formal targets are exposed to the reference only after its fit is complete.
    keys, archive_rows, draft_order, target_order, target_values, labels, fallback = (
        [], [], [], [], [], [], [])
    probabilities = {"eq": [], "kl": []}
    scores = {"eq": [], "kl": []}
    order = sorted(range(len(ids)), key=lambda index: (ids[index], positions[index]))
    fit_targets = dict(zip(fit_rows, targets))
    for i in order:
        target = fit_targets[i] if i in fit_targets else target_row(logits[i], temperature, partitions[i])
        bin_index = assignment[i]
        group = fits[bin_index]
        keys.append((ids[i], positions[i]))
        archive_rows.append(i)
        draft_order.append(draft[i])
        target_order.append(logits[i])
        target_values.append(target)
        labels.append(bin_index)
        fallback.append(group["fallback"])
        for arm in probabilities:
            q = group[arm]
            probabilities[arm].append(q)
            scores[arm].append(math.fsum(min(p, value) for p, value in zip(target, q)))
    return {"fit": fit_record, "keys": np.array(keys), "archive_rows": np.array(archive_rows),
            "draft_order": np.array(draft_order, dtype=np.float16),
            "target_order": np.array(target_order, dtype=np.float16),
            "target": np.array(target_values), "bins": np.array(labels), "fallback": np.array(fallback),
            "probabilities": {arm: np.array(rows) for arm, rows in probabilities.items()},
            "overlap": {arm: np.array(rows) for arm, rows in scores.items()}}


def synthetic_branches(tol, kkt_tolerance):
    margins = [0.0, 0.0, 1.0, 1.0]
    bins = octiles(margins)
    equality = [bisect_right(bins["edges"], edge) == i + 1
                for i, edge in enumerate(bins["edges"])]
    populated = fit_group([[0.75, 0.25]], 2, tol, kkt_tolerance)
    pooled = fit_group([], 2, tol, kkt_tolerance, populated)
    zero = fit_group([[0.0, 0.0]], 2, tol, kkt_tolerance)
    empty_pool = fit_group([], 2, tol, kkt_tolerance, zero)
    passed = (bool(equality) and all(equality) and bool(bins["removed_empty_boundaries"])
              and pooled["fallback"] == empty_pool["fallback"] == "pooled_all_fit"
              and pooled["eq"] == pooled["kl"] == populated["eq"] == [0.75, 0.25]
              and zero["fallback"] == "uniform_zero_mass"
              and zero["eq"] == zero["kl"] == empty_pool["eq"] == [0.5, 0.5]
              and populated["certificate"]["passed"] and zero["certificate"]["passed"])
    return {"passed": passed, "bins": bins, "right_at_equality": equality,
            "populated": populated, "pooled": pooled, "zero_mass": zero,
            "empty_with_zero_mass_pool": empty_pool}
