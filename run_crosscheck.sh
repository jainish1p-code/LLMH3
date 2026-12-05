#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
python_bin="${PYTHON_BIN:-.venv/bin/python}"
export HF_DEACTIVATE_ASYNC_LOAD=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
export HF_HOME="${HF_HOME:-$PWD/.hf_cache}"
model=HuggingFaceTB/SmolLM2-135M
out=outputs/hw3/crosscheck
mkdir -p "$out"
"$python_bin" -m nanolm.benchmarks crosscheck "$model" --limit 300 | tee "$out/nanolm.log"
"$python_bin" -m lm_eval run --model hf --model_args "pretrained=$model,dtype=float32" \
    --tasks arc_easy --num_fewshot 0 --limit 300 --batch_size 8 --seed 1234 \
    --device "${BENCH_DEVICE:-mps}" --output_path "$out/harness" --log_samples
