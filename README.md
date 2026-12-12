![A Sharp Conditional-Mean Overlap Frontier for Speculative Decoding. The shaded region shows the possible gap for V = 64.](figures/cover.png)

<div align="center">

**[Read the paper](paper/speculative-quantile-waterfilling-v07.pdf)**　·　[LaTeX](paper/speculative-quantile-waterfilling-v07.tex)　·　[Experimental protocol](docs/protocol.md)　·　[All estimates](results/tables.txt)　·　[Cite](#citation)

</div>

A speculative decoder accepts a draft token with probability determined by the **overlap** between the draft and target distributions. How much acceptance do we give up when we fit the draft by cross-entropy? This paper gives a sharp bound and measures the gap on shared prefixes.

**Contents**　 [Frontier](#frontier) · [Methods](#methods) · [Results](#results) · [Throughput](#throughput) · [Reproduction](#reproduction) · [Data and code](#data-and-code) · [Limitations](#limitations) · [Citation](#citation)

## Frontier

Fix the summary of a prefix. Let $P$ be the random target distribution over $V$ coordinates, and let $a$ be the best expected overlap any single proposal can attain given that summary. The conditional mean $\bar p = \mathbb E[P]$ satisfies

$$
\mathbb E\left[\sum_{i=1}^V \min(P_i,\bar p_i)\right] \ge a^2 + \frac{(1-a)^2}{V-1}.
$$

For example, suppose a one-hot target picks one coordinate half the time and splits the remaining probability evenly across 63 others. Always proposing the most frequent coordinate gives **50%** acceptance. Proposing from the mean gives **25.4%**, exactly the lower bound.

![Sharp lower bounds for four and 64 coordinates, with and without a common probability floor.](figures/frontier.png)

*Figure 1 · The dotted diagonal marks equal acceptance. A common probability floor raises the lower bound. [Vector figure](paper/frontier.pdf)*

## Methods

All four policies use the same ordered draft top 64 on each replay row. The target keeps its original mass on those coordinates. Each row contributes the sum of the smaller draft and target probabilities at each rank.

| Proposal | Cross-entropy fit | Overlap fit | Information used at inference |
|---|---|---|---|
| Eight rank distributions | KL-Mean B8 | EQWF B8 | Bin of the gap between the two largest draft logits |
| One scalar temperature | KL-Temp | TV-Temp | All 64 supported draft logits on the current row |

Quantile water-filling allocates probability to ranks with the greatest marginal gain in overlap. The scalar method searches a grid of temperatures. Comparing across a row of the table isolates the fitting objective. Comparing down a column also changes the information available to the proposal.

## Results

On **48 fresh evaluation prompts**, TV-Temp reached **77.521%** overlap and EQWF B8 reached **76.659%**. B8 gained more from changing the objective, while the scalar method achieved the higher final overlap.

| Fresh replay at T = 1 | Gain in percentage points | Paired 95% interval |
|---|---:|---:|
| EQWF B8 over KL-Mean B8 | +4.141 | [3.893, 4.392] |
| TV-Temp over KL-Temp | +2.498 | [2.287, 2.703] |
| TV-Temp over EQWF B8 | +0.862 | [0.737, 0.980] |

The fresh panel weights Qwen3 and OLMo-2 equally. The figure reports the last comparison in reverse order, so its purple bar is negative.

![Replay overlap differences with paired intervals and family estimates, alongside live capped progress per round.](figures/empirical.png)

*Figure 2 · The archive covers four model pairs. Fresh replay covers two. The right panel measures progress on each policy’s own trajectories. [Vector figure](paper/empirical_summary.pdf)*

## Throughput

TV-Temp committed more tokens per round in all three archived GB300 regimes. With nucleus sampling at T = 1 and top-p = 0.9, it gained **0.188 tokens per round** but lost **1.100 tokens per second**. The loop timer excludes prefill and the initial token.

![TV-Temp minus KL-Temp in tokens per second. Gains of 1.452 and 0.577 without nucleus truncation, and a loss of 1.100 with nucleus truncation.](figures/throughput.png)

## Reproduction

From a local clone, use Python 3.11–3.14 with NumPy. The CPU checks need no model downloads.

```bash
python -m pip install -r requirements.txt
python -B verify.py
python -B verify.py --refit
```

The first check verifies the release data and compares every printed table value with [the saved output](results/tables.txt). The extended check also refits the fresh policies and independently rebuilds both B8 arms for all eight primary archive settings. To print the tables directly, run

```bash
python -B paper/reproduce_tables.py results/e004 --fresh results/fresh
```

See the [experimental protocol](docs/protocol.md) for splits, bootstrap details, collection steps and figure generation.

## Data and code

| Directory | Contents |
|---|---|
| [paper](paper/) | Anonymous v07 PDF, source, bibliography, vector figures, aggregation scripts and original provenance |
| [data/archive](data/archive/) · [data/fresh](data/fresh/) | Six numeric replay archives, split indices, model metadata and archived rollout records |
| [experiments](experiments/) | Corpus collection, speculative decoding and fresh replication runners |
| [pilot](results/pilot/) · [E004](results/e004/) · [fresh](results/fresh/) | Prompt scores, fits, metrics, historical analysis code and audit records |
| [figures](figures/) | README graphics and drawing code |

[Data dictionary and release notes](docs/data.md) · [Checksums](SHA256SUMS)

## Limitations

The 120 archive evaluation prompts were held out from fitting but had been scored previously. The fresh comparison uses two pairs chosen from the archive. Full-vocabulary normalization applies to fresh **scoring**. Unlogged generation defaults prevent verifying the exact prefix sampling law. Fixed-order live measurements lack a fully matched target-only baseline, so they cannot establish end-to-end speedup.

## Citation

```bibtex
@unpublished{conditionalMeanOverlap2026,
  author = {Anonymous},
  title  = {A Sharp Conditional-Mean Overlap Frontier for Speculative Decoding},
  year   = {2026},
  note   = {Manuscript v07},
  url    = {https://github.com/ChaseZhang-ai/speculative-quantile-waterfilling}
}
```

[Back to the frontier](#frontier)
