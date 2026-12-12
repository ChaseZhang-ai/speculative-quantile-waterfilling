# Data dictionary and release notes

[Overview](../README.md) · [Protocol](protocol.md) · [Release checksums](../SHA256SUMS)

## Inputs

| Pair key | Draft → target | Panels |
|---|---|---|
| qwen25 | Qwen2.5 Instruct 0.5B → 14B | Archive, live |
| qwen3 | Qwen3 0.6B → 8B | Archive, live, fresh |
| r1_qwen | DeepSeek-R1-Distill-Qwen 1.5B → 14B | Archive, live |
| olmo2 | OLMo-2 Instruct 1B → 7B | Archive, live, fresh |

Find exact model IDs and recorded revisions in [provenance.json](../paper/provenance.json). Live checkpoint revisions were not independently recorded.

- [Archive](../data/archive/) contains 80,567 token positions across four corpus NPZs. Each row is indexed by `prompt_idx` and `pos_idx`. The prompt index is the zero-based position in `prompts_160.json`. The arrays `d_top_z` and `t_at_d_z` align draft and target logits by draft rank. Temperature-specific partitions, nucleus thresholds and greedy ranks support replay. Live JSONL files contain rollout counters and timers.
- [Fresh](../data/fresh/) uses `fresh_idx` in the prompt index to identify `prompt_idx` in the NPZs. The arrays include draft token indices, aligned target probabilities `t_at_d_p`, log-partitions and outside mass. Main evaluation covers 6,025 Qwen3 and 5,949 OLMo-2 positions. Load numeric archives with `numpy.load(path, allow_pickle=False)`.

The public indices preserve IDs, source rows, domains, splits and hashes. They omit the text field. The collection scripts reconstruct prompts from [GSM8K](https://huggingface.co/datasets/openai/gsm8k) main test, [ARC](https://huggingface.co/datasets/allenai/ai2_arc) Challenge test, [MBPP](https://huggingface.co/datasets/google-research-datasets/mbpp) sanitized test and [Dolly 15k](https://huggingface.co/datasets/databricks/databricks-dolly-15k) train. Consult each upstream source for its terms and attribution. No model weights or third-party paper collections are bundled.

## Reading the results

| File | Observation | Use |
|---|---|---|
| [Pilot scores](../results/pilot/pilot_prompt_scores.csv) | Pilot prompt and policy | Early diagnostics |
| [Archive scores](../results/e004/replay_prompt_scores.csv) | Panel, family, regime, prompt and policy | Filter to formal, sum overlap_sum and divide by total rows |
| [Live records](../results/e004/live_rollout_audit.csv) | Pair, regime, seed, prompt and method | 3,456 records with eligibility, timing, cap and position counters |
| [Fresh scores](../results/fresh/fresh_prompt_scores.csv) | Pair, split, prompt and policy | Filter to main_eval, sum overlap_sum and divide by total n_tokens |
| [Tables](../results/tables.txt) | Regime and contrast, or panel and policy | Percent levels, percentage-point gaps and paired interval endpoints |

Regime keys t05 and t10 indicate temperatures 0.5 and 1.0. The suffix p09 adds nucleus sampling at top-p 0.9. The reported aggregate is an equal average of pair estimates. Pooling all tokens across families changes the weighting.

## Provenance

The v07 PDF and files in [paper](../paper/) preserve the original manuscript bundle. Its references to private archives describe the research environment at writing. This release includes the numeric archives and reduced prompt banks. Original hashes in provenance and the fresh manifest refer to the original text-bearing banks. Use the root SHA256SUMS for the distributed files.

Local absolute paths in historical pilot and E004 sources and audit JSON were replaced with relative references. Paths beginning with `historical/` identify records from the original research environment. The original orchestration scripts depend on internal round directories and are provided for inspection. Use [verify.py](../verify.py) for the standalone checks. Private execution logs, workflow checkpoints and unrelated runs are excluded.

The original fresh results JSON records an empty deviations list. The manuscript documents the collection order, missing generation settings and absence of a separately timestamped pre-collection lock. Interpret the results with those qualifications.
