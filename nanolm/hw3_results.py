"""Produce the HW3 benchmark tables, figures and tuning summaries from saved logs."""

import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

OUT = Path("outputs/hw3")
BENCH = Path("outputs/nanolm/benchmarks")
TASKS = {
    "arc_easy": ("ARC-Easy", "acc_norm,none"),
    "arc_challenge": ("ARC-Challenge", "acc_norm,none"),
    "hellaswag": ("HellaSwag", "acc_norm,none"),
    "mmlu": ("MMLU", "acc,none"),
    "gsm8k": ("GSM8K", "exact_match,flexible-extract"),
}


def chance_level(task, n):
    if task in {"hellaswag", "mmlu"}:
        return 0.25
    if task == "gsm8k":
        return None
    from datasets import load_dataset

    subset = {"arc_easy": "ARC-Easy", "arc_challenge": "ARC-Challenge"}[task]
    docs = load_dataset("allenai/ai2_arc", subset, split=f"test[:{n}]")
    return sum(1 / len(doc["choices"]["text"]) for doc in docs) / len(docs)


def bench_rows(experiment, chances):
    rows = []
    for path in sorted((BENCH / experiment).rglob("results_*.json")):
        model = path.relative_to(BENCH / experiment).parts[0]
        record = json.loads(path.read_text())
        for task, (_, metric) in TASKS.items():
            result = record["results"].get(task, {})
            if metric not in result:
                continue
            counts = record["n-samples"]
            if task == "mmlu" and task not in counts:
                n = sum(item["effective"] for name, item in counts.items() if name.startswith("mmlu_"))
            else:
                n = counts[task]["effective"]
            p = result[metric]
            if (task, n) not in chances:
                chances[task, n] = chance_level(task, n)
            rows.append({
                "model": model, "task": task, "metric": metric, "n": n, "score": p,
                "standard_error": math.sqrt(p * (1 - p) / n), "chance": chances[task, n],
            })
    return pd.DataFrame(rows)


def plot_bench(frame, dest):
    fig, axes = plt.subplots(1, len(TASKS), figsize=(14, 4), layout="constrained", sharey=True)
    for ax, (task, (label, _)) in zip(axes, TASKS.items()):
        subset = frame[frame.task == task]
        ax.errorbar(range(len(subset)), 100 * subset.score, yerr=100 * subset.standard_error,
                    fmt="o", capsize=4, color="#227674")
        if subset.chance.notna().any():
            ax.axhline(100 * subset.chance.iloc[0], color="#8f4934", ls="--", label="Uniform guess")
            ax.legend(loc="upper left", fontsize=8)
        ax.set_xticks(range(len(subset)), subset.model, rotation=38, ha="right", fontsize=8)
        ax.set_title(label)
        ax.grid(axis="y", alpha=.2)
    axes[0].set_ylabel("Score (%) · error bars ±1 SE")
    fig.savefig(dest, dpi=180)
    plt.close(fig)


def tuning_tables(dest):
    sft_rows = []
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.9), layout="constrained")
    dpo_count = 0
    for path in sorted((OUT / "tuning").glob("*/metrics.json")):
        run = json.loads(path.read_text())
        if run["method"] == "sft":
            sft_rows.append({
                "rank": int(path.parent.name.split("_")[1][1:]), "seed": run["seed"],
                "before_nll": run["before_val_response_nll"], "after_nll": run["after_val_response_nll"],
                "steps": run["steps"], "training_sec": run["train_time_sec"],
            })
            continue
        beta = float(path.parent.name.removeprefix("dpo_beta_"))
        series = pd.read_json(path.parent / "eval_log.jsonl", lines=True)
        for ax, metric, label in zip(axes, ("val_reward_acc", "val_reward_margin"),
                                     ("Held-out reward accuracy", "Held-out reward margin")):
            ax.plot([0, *series.step], [run[f"before_{metric}"], *series[metric]], "o-", label=f"β={beta:g}")
            ax.set(xlabel="Updates", ylabel=label)
            ax.grid(alpha=.2)
        dpo_count += 1
    if sft_rows:
        pd.DataFrame(sft_rows).to_csv(dest / "sft.csv", index=False)
    if dpo_count:
        axes[0].legend()
        fig.savefig(dest / "dpo.png", dpi=180)
    plt.close(fig)


def main():
    dest = OUT / "report"
    dest.mkdir(parents=True, exist_ok=True)
    chances = {}
    base = bench_rows("laptop", chances)
    if len(base):
        base.to_csv(dest / "benchmarks.csv", index=False)
        plot_bench(base, dest / "benchmarks.png")
    tuned = bench_rows("sft_alignment", chances)
    if len(tuned) and len(base):
        baseline_scores = base[base.model == "SmolLM2-135M"][["task", "score"]]
        compared = tuned.merge(baseline_scores.rename(columns={"score": "base_score"}), on="task")
        compared["delta"] = compared.score - compared.base_score
        compared.to_csv(dest / "alignment.csv", index=False)
    tuning_tables(dest)


if __name__ == "__main__":
    main()
