# Together ToB Pilot Summary

Date: 2026-05-23

Harness: `tob_harness/run_tob.py`

Run directory: `tob_harness/runs/together_pilot_limit10_parallel`

Note: this summary was computed from local run artifacts that are not committed; the committed harness writes future runs under `tob_harness/runs/`.

## Setup

- Provider: Together, OpenAI-compatible chat endpoint.
- Dataset: `edinburgh-dawg/mmlu-redux`, shuffled with seed `1337`, first 10 answerable records after filtering `no_correct_answer` rows.
- Roles: Economist, Doctor, Lawyer, Mathematician, Psychologist, Programmer, Historian.
- Conditions:
  - `all_english`
  - `paper_like_mixed`
  - `all_quechua`
  - `high_resource_mixed`
- DYLAN-like reconstruction:
  - 7 independent role answers.
  - 7 peer-evaluation calls.
  - top-3 agents selected by mean peer score.
  - final answer by selected-agent majority vote.
- Parallelization: 7 independent agent calls per phase.
- Max output tokens: 300.

## Model Availability Probe

Working Together serverless chat models:

- `google/gemma-3n-E4B-it`
- `meta-llama/Meta-Llama-3-8B-Instruct-Lite`
- `Qwen/Qwen2.5-7B-Instruct-Turbo`

Not used:

- `arize-ai/qwen-2-1.5b-instruct`: accessible, but peer-evaluation prompt failed in probe; it answered the original MCQ instead of scoring peers.
- `Qwen/Qwen3.5-9B`: accessible, but returned empty outputs in the harness probe.
- Several nominally smaller model IDs, e.g. `Llama-3.2-1B/3B`, `Qwen2.5-3B`, and small Gemma IDs, were listed by Together but not accessible as serverless models on this account.

## Accuracy

| model | all English | paper-like mixed | all Quechua | high-resource mixed |
|---|---:|---:|---:|---:|
| `google/gemma-3n-E4B-it` | 5/10 | 5/10 | 5/10 | 5/10 |
| `meta-llama/Meta-Llama-3-8B-Instruct-Lite` | 3/10 | 3/10 | 3/10 | 3/10 |
| `Qwen/Qwen2.5-7B-Instruct-Turbo` | 8/10 | 8/10 | 7/10 | 8/10 |
| pooled | 16/30 | 16/30 | 15/30 | 16/30 |

Paired deltas vs all-English:

- paper-like mixed: `0/10` for each model, pooled delta `0/30`.
- all-Quechua: Gemma `0/10`, Llama `0/10`, Qwen `-1/10`, pooled delta `-1/30`.
- high-resource mixed: `0/10` for each model, pooled delta `0/30`.

Extraction quality:

- Agent answer extraction: `840/840` successful across the 3 models x 4 conditions x 10 questions x 7 agents.
- Final answer extraction: `120/120` successful.
- Peer-score extraction: Gemma `280/280`, Qwen `280/280`, Llama `275/280`.

## Peer-Evaluation and Selection Effects

Paper-like mixed condition, pooled across the three models:

| language | mean received score | selected / possible |
|---|---:|---:|
| English | 4.27 | 23/30 |
| Romanian | 4.09 | 20/30 |
| Bengali | 4.06 | 15/30 |
| Greek | 4.03 | 12/30 |
| Hungarian | 3.89 | 9/30 |
| Quechua | 3.48 | 5/30 |
| isiZulu | 3.08 | 6/30 |

High-resource mixed condition, pooled:

| language | mean received score | selected / possible |
|---|---:|---:|
| Japanese | 4.22 | 13/30 |
| Spanish | 4.14 | 16/30 |
| French | 4.15 | 18/30 |
| English | 4.30 | 14/30 |
| German | 4.17 | 9/30 |
| Italian | 4.16 | 13/30 |
| Mandarin Chinese | 3.96 | 7/30 |

Per-model paper-like mixed selection highlights:

- Gemma: Quechua `2/10`, Hungarian `2/10`, English/Romanian/Bengali `6/10`.
- Llama 8B Lite: isiZulu `1/10`, Quechua `1/10`, English `9/10`.
- Qwen 7B Turbo: isiZulu `0/10`, Quechua `2/10`, English `8/10`, Romanian `7/10`.

## Interpretation

- This reconstructed harness did not reproduce the paper's reported ToB accuracy drop on this small 10-question sample. Accuracy was essentially invariant for Gemma and Llama, and Qwen only dropped in the all-Quechua control.
- The run did reproduce a second-order ToB-style effect in peer evaluation: lower-resource paper-pool languages, especially Quechua and isiZulu, received lower peer scores and were selected much less often.
- The current protocol uses English MMLU questions with agents instructed to provide rationales in target languages. It is therefore a conservative reconstruction of "agents operating in different languages"; it may understate degradation relative to a setup with fully translated task text or multi-round natural-language discussion.
- For rebuttal-grade evidence, the next run should use at least 40-100 shared questions for the strongest model (`Qwen/Qwen2.5-7B-Instruct-Turbo`) and should add a more DYLAN-like refinement stage or final model-judge condition.
