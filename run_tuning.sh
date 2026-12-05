#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
python_bin="${PYTHON_BIN:-.venv/bin/python}"
export HF_DEACTIVATE_ASYNC_LOAD=1
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
export HF_HOME="${HF_HOME:-$PWD/.hf_cache}"

run_tuning() {
    local config="$1" name="$2"
    shift 2
    local run_dir="outputs/hw3/tuning/$name"
    if [[ ! -s "$run_dir/metrics.json" ]]; then
        "$python_bin" -m nanolm.finetune -c "nanolm/configs/part2/$config.yaml" \
            "name=$name" "run_dir=$run_dir" train.max_time_sec=0 "$@"
    fi
}

# 125 updates consume 2,000 examples at the tutorial's batch budget.
for rank in 4 16 64; do
    for seed in 1337 42; do
        run_tuning P2_sft_alpaca "sft_r${rank}_s${seed}" \
            model.name=HuggingFaceTB/SmolLM2-135M "model.lora_r=$rank" \
            "model.lora_alpha=$((2 * rank))" \
            "seed=$seed" train.steps=125 train.eval_every=25
    done
done

for beta in 0.05 0.1 0.5; do
    run_tuning P3_dpo "dpo_beta_$beta" "train.dpo_beta=$beta" seed=1337
done
