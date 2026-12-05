#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
python_bin="${PYTHON_BIN:-.venv/bin/python}"
export HF_DEACTIVATE_ASYNC_LOAD=1
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
export HF_HOME="${HF_HOME:-$PWD/.hf_cache}"

evaluate_bpb() {
    local label="$1" model="$2"
    local run_dir="outputs/hw3/bpb/$label"
    if [[ ! -s "$run_dir/metrics.json" ]]; then
        "$python_bin" -m nanolm.finetune -c nanolm/configs/part2/P1_eval_bpb.yaml \
            "model.name=$model" "name=$label" "run_dir=$run_dir"
    fi
}

evaluate_bpb smollm2_135m HuggingFaceTB/SmolLM2-135M
evaluate_bpb smollm2_360m HuggingFaceTB/SmolLM2-360M
evaluate_bpb qwen25_05b Qwen/Qwen2.5-0.5B
"$python_bin" -m nanolm.benchmarks run -c nanolm/configs/part3/B2_laptop.yaml
"$python_bin" -m nanolm.benchmarks summary outputs/nanolm/benchmarks/laptop
