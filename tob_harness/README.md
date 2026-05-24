# Tower of Babel Harness

This is a clean-room harness for reproducing the Tower of Babel experiment from the paper description, because the original experiment code is not available.

What the paper specifies:

- 7 role agents: `Economist`, `Doctor`, `Lawyer`, `Mathematician`, `Psychologist`, `Programmer`, `Historian`
- Benchmark: `MMLU-Redux`
- Baseline: all agents communicate in English
- ToB condition: each agent is induced to operate in a different language from this pool: English, Mandarin Chinese, isiZulu, Greek, Hungarian, Bengali, Quechua, Turkish, Romanian
- Reported paper result: 75.0 accuracy for all-English vs 67.5 for ToB
- DYLAN-style mechanism: agents independently answer, score other agents, selected agents participate in collaborative refinement

What the paper does not specify, and this harness therefore makes configurable:

- Exact model and API version
- Exact MMLU-Redux subset, sample count, and random seed
- Exact role-to-language assignment
- Exact system/user prompts
- Number of DYLAN discussion rounds
- Agent-selection rule
- Final aggregation rule
- Temperature and decoding parameters

The default config is therefore `paper-like`, not an exact reconstruction. It is suitable for rerunning the baseline, the mixed-language condition, and the reviewer-requested ablations under one documented protocol.

## Quick Checks

Run without API calls:

```bash
cd tob_harness
python run_tob.py --config config.example.yaml --dry-run --limit 5
```

Run the full plumbing with deterministic mock outputs:

```bash
python run_tob.py --config config.example.yaml --provider mock --limit 5
```

Run with OpenAI:

```bash
export OPENAI_API_KEY=...
python run_tob.py --config config.example.yaml --provider openai --model gpt-4o-mini --limit 40
```

Run with Together, using the key stored in the repo-local ignored `.env`:

```bash
python run_tob.py \
  --config config.example.yaml \
  --provider together \
  --model meta-llama/Llama-3.2-3B-Instruct \
  --limit 40
```

Outputs are written to the configured `run.output_dir`:

- `records.jsonl`: one JSON record per question-condition pair, with prompts, responses, peer scores, selected agents, final answer, and correctness
- `summary.csv`: per-condition accuracy with bootstrap confidence intervals
- `summary.json`: per-condition accuracy and paired differences against `all_english`
- `resolved_config.yaml`: the exact config used

## Suggested Reviewer Ablations

The included config already defines:

- `all_english`
- `paper_like_mixed`
- `all_greek`
- `all_turkish`
- `all_quechua`
- `high_resource_mixed`
- `low_resource_mixed`

For a rebuttal, the most directly relevant comparisons are:

- `all_english` vs `paper_like_mixed`: reproduces the paper-style contrast
- `all_english` vs `all_<language>`: tests individual non-English degradation
- `all_<language>` vs `paper_like_mixed`: separates same-language non-English use from multilingual coordination
- `high_resource_mixed` vs `low_resource_mixed`: tests whether degradation tracks resource/fluency

Use the same question sample and seed across conditions so paired differences can be reported.
