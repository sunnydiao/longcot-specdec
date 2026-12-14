Preprint: https://doi.org/10.5281/zenodo.25199382
# Does Speculative Acceptance Decay on Long Chains of Thought?

Code and data for a within-problem study of EAGLE-3 speculative decoding on long chain-of-thought (up to 32K generated tokens) in SGLang, with Qwen3-8B and Qwen3-4B on AIME 2025.

## Scripts (`scripts/`)

| File | Purpose |
|---|---|
| `bench_quick.py` | Short sanity benchmark (10 built-in math problems). |
| `bench_long.py` | Long-generation benchmark: streams output, per-segment speed and 16-gram repetition, saves full text. Options: `--ids`, `--force-len` (budget forcing), `--context-len`. |
| `parse_accept_log.py` | Parses SGLang `Decode batch` log lines (concurrency 1) into per-position acceptance length and speed (round-weighted). With `--base <no-spec log>` it prints the per-position decomposition S = tau x eta. |
| `analyze_long.py` | Maps log lines to individual problems and reports: fixed cohorts, late-vs-early window comparison, within-problem slope, half-split test, repetition filtering, and far-copy rates at 4K and 8K. `--save` writes per (problem, segment) rows, including throughput. |

## Typical run

```bash
# 1. server (save the log with tee; run one request at a time)
python -m sglang.launch_server --model-path Qwen3-8B \
  --speculative-algorithm EAGLE3 --speculative-draft-model-path qwen3_8b_eagle3 \
  --speculative-num-steps 5 --speculative-eagle-topk 4 --speculative-num-draft-tokens 16 \
  --dtype bfloat16 --context-length 32768 --mem-fraction-static 0.8 2>&1 | tee spec.log

# 2. benchmark
python scripts/bench_long.py --tag aime30 --problems aime25.jsonl --n 30 \
  --temperature 0.6 --max-tokens 32000 --seg 4096

# 3. analysis
python scripts/parse_accept_log.py spec.log --base nospec.log --seg 4096
python scripts/analyze_long.py --log spec.log --tag aime30 --seg 4096 --save rows.jsonl
```

## Results (`results/`)

Raw SGLang logs, per-problem records (`bench_long.jsonl`) and full outputs (`long_outputs.zip`) for every run reported in the paper.

## Paper (`paper/`)

LaTeX source (`paper.tex`, `refs.bib`) and `make_figs.py`, which redraws the figures from the measured numbers.
