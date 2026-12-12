# Experimental protocol

[Overview](../README.md) · [Data dictionary](data.md) · [Paper and appendices](../paper/speculative-quantile-waterfilling-v07.pdf)

## CPU reproduction

Run from the repository root. Python 3.14.4 and NumPy 2.3.5 were used to check this release. The original environments are recorded in [provenance](../paper/provenance.json).

```bash
python -m pip install -r requirements.txt
python -B verify.py --refit
```

1. Validate SHA-256 digests and rerun the [table script](../paper/reproduce_tables.py). The entire printed report must match [tables.txt](../results/tables.txt) at six decimals.
2. Copy the fresh inputs to a temporary directory. Run [analysis mode](../experiments/run_fresh_replication.py), including synthetic fixtures and the engineering gate. Compare the frozen fits and prompt scores byte for byte. The check does not compare elapsed time or the hash of the reduced prompt index.
3. Use the [independent B8 implementation](../results/e004/b8_reference.py) on the four archive arrays at two temperatures. Compare both arms on every formal prompt, allowing an absolute error of 1e-8 in each overlap sum. These 1,920 checks cover the primary B8 comparisons. Archive scalar and live contrasts use saved records.

Exact floating-point serialization can vary across platforms. If a comparison fails, inspect the numerical differences before interpreting them. The script never updates the reference results.

## Sampling and fitting

| Panel | Fit | Evaluation | Models | Prefix settings |
|---|---:|---:|---|---|
| Archive | 40 | 120 | All four pairs | T = 0.8, top-p = 1 |
| Fresh | 40 | 48 | Qwen3 and OLMo-2 | T = 1, top-p = 1 |
| Live | Archive pilot | 24 | All four pairs | Each policy generates its own trajectory |

Each split balances math, science QA, code and open-ended tasks. Archive collection used seed 20261210 plus prompt index. Fresh collection used 202612110 plus fresh index and excluded archive IDs and normalized text. The fresh panel also reserves four engineering fit and four check prompts, capped at 16 positions each. Main replay trajectories stop at EOS or 128 positions. Collection preceded the fresh engineering gate, which passed before fitting and scoring. Other generation defaults were inherited and their resolved values were not saved.

1. Sort each row by draft logit and retain the first 64 ranks. Archive replay reconstructs target mass from rounded logits and log-partitions, correcting sums above one. Fresh replay gathers probabilities after binary64 normalization across the full vocabulary. Preserve mass outside the support as a deficit.
2. On fit rows only, compute octiles of the first minus second draft logit. Within each bin, fit one shared rank distribution by normalized target mean or empirical overlap maximization. For the latter, allocate unit mass in order of decreasing empirical marginal return. See the [reference solver](../results/e004/b8_reference.py) for ties and fallback cases.
3. Separately search the 20 temperatures in [TEMP_GRID](../experiments/run_fresh_replication.py) for minimum cross-entropy and maximum overlap. Apply the chosen scalar to each row’s supported logits. Freeze before evaluation.
4. Score the same realized prefixes across arms. Pool overlap sums over positions within each pair, then weight model pairs equally. Archive primary scoring temperatures are 0.5 and 1.0. Fresh scoring uses 1.0. Archive nucleus replay is a rounded-logit proxy.

## Inference and uncertainty

Draw 2,000 paired bootstrap replicates with PCG64, seed 42 for archive and live and 20261211 for fresh. In lexicographic domain order, resample whole prompts with replacement within domain, keeping 30, 6 or 12 prompts respectively. Share draws across arms and pairs. Recompute pooled ratios, subtract within each pair and average differences equally. Use the 2.5th and 97.5th percentiles with linear interpolation. Intervals condition on the fits and selected pairs.

The archived GB300 runs used the first six formal prompts per domain, seeds 101 and 202, up to five draft positions and a nominal 96-token cap. Six methods ran in fixed order after a Matched warmup. For TV-Temp versus KL-Temp, match pair, regime, prompt and seed. Retain both seeds within each sampled prompt and use mutually eligible records per metric. Divide capped post-initial tokens by rounds for progress and uncapped post-initial tokens by loop seconds for throughput. The first token and prefill fall outside the timer.

## Collecting new trajectories

The original launch scripts assume dedicated GPU containers with a writable `/work` mount. Use separate empty output mounts for the two jobs. Model weights, tokenizer files and upstream datasets must be acquired separately. The CPU requirements file excludes GPU dependencies.

- **Archive** — Stage the [experiment sources](../experiments/) under `/work/scripts`, prepare `/work/out` and run `bash /work/scripts/run_all_4gpu.sh`. It rebuilds the text bank, collects one pair per GPU, then runs the live policies. The recorded environment used BF16 on GB300 with PyTorch 2.9.1+cu130.
- **Fresh** — Stage the fresh Python and shell runners in `/work` and supply the regenerated full archive bank as `/work/prompts_160.json`. Run `bash /work/run_fresh_2gpu.sh`. It builds disjoint prompts, collects two pairs and analyzes them. The recorded software included PyTorch 2.14.1+cu130, Transformers 5.19.0 and tokenizers 0.23.2.

Compare regenerated IDs and hashes before using any new trajectories. Immutable dataset revisions and some original dependencies are unavailable. A new collection may differ. The archived runner’s approximate live allocation differs from the exact B8 replay solver.

## Figures and manuscript

With Matplotlib installed, regenerate Figure 2 into a separate file. The paper directory includes the original vector PDFs and compiled bibliography.

```bash
mkdir -p build
python -B paper/generate_empirical_figure.py results/e004 results/fresh build/empirical_summary.pdf
cd paper
pdflatex -interaction=nonstopmode -halt-on-error -output-directory=../build speculative-quantile-waterfilling-v07.tex
pdflatex -interaction=nonstopmode -halt-on-error -output-directory=../build speculative-quantile-waterfilling-v07.tex
```

For README artwork, [draw.py](../figures/draw.py) uses Pillow and two positional font paths, regular then bold. The paper previews use Poppler at 1700 and 1800 pixels on the long edge.
