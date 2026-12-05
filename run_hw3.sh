#!/usr/bin/env bash
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
python_bin="${PYTHON_BIN:-.venv/bin/python}"
export HF_DEACTIVATE_ASYNC_LOAD=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
export HF_HOME="${HF_HOME:-$PWD/.hf_cache}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-$PWD/.hf_cache/matplotlib}"
mkdir -p outputs/hw3
exec > >(tee -a outputs/hw3/pipeline.log) 2>&1
failed=0

stage() {
    local name="$1"
    shift
    echo "[hw3] start $name"
    if "$@"; then
        echo "[hw3] finished $name"
    else
        echo "[hw3] failed $name"
        failed=1
    fi
}

stage baselines bash run_baselines.sh
stage scoring_crosscheck bash run_crosscheck.sh
stage tuning bash run_tuning.sh
stage alignment "$python_bin" -m nanolm.hw3_alignment
echo "[hw3] experiment queue exited with status $failed"
exit "$failed"
