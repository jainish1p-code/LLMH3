# Homework 3 · Working with modern language models

[Final report (PDF)](HW3_report.pdf) · [Benchmark table](outputs/hw3/report/benchmarks.csv) · [Benchmark figure](outputs/hw3/report/benchmarks.png) · [DPO figure](outputs/hw3/report/dpo.png)

This project follows [HW3 in the nanoLM tutorial](https://github.com/lkk688/DeepDataMiningLearning/blob/main/DeepDataMiningLearning/llm/TUTORIAL_nanolm.md#hw-3--working-with-modern-llms-part-3). The submission includes the experiment code, resolved configs, benchmark and tuning metrics, and fixed-prompt samples.

## Reproduce the studies

Create a Python virtual environment at `.venv` and install `requirements.txt`. On an NVIDIA host, install a PyTorch wheel compatible with its CUDA driver before installing the remaining dependencies.

```bash
export HF_HOME="$PWD/.hf_cache"
.venv/bin/python -m nanolm.prepare --golf-shards 1 --dest data/golf
BENCH_DEVICE=cuda bash run_hw3.sh
.venv/bin/python -m nanolm.hw3_results
.venv/bin/python -m nanolm.hw3_architecture
```

Use `BENCH_DEVICE=mps` on an Apple Silicon Mac. For the 10 GB A100, the successful Qwen knowledge retry used batch size 2 in `nanolm/configs/part3/B2_laptop.yaml`. The benchmark runner reuses existing results. To reproduce from scratch, use a working copy with an empty `outputs/` directory. Keep the included outputs as the record of the submitted runs.
