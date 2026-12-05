"""Evaluate both seeds at the SFT rank selected by held-out answer loss."""

import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

import yaml

from .benchmarks import load_bench_config, run, summary
from .config import FTRunConfig, load_config
from .device import get_device
from .finetune import eval_bpb, load_model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("outputs/hw3"))
    args = parser.parse_args()
    results = defaultdict(list)
    for path in sorted((args.root / "tuning").glob("sft_r*_s*/metrics.json")):
        record = json.loads(path.read_text())
        rank = int(path.parent.name.split("_")[1][1:])
        if record["steps"] != 125 or record["n_val_examples"] != 100:
            raise SystemExit(f"Incomplete SFT run at {path}")
        results[rank].append((path.parent, record))
    if set(results) != {4, 16, 64} or any({r["seed"] for _, r in rows} != {42, 1337} for rows in results.values()):
        raise SystemExit("Expected six complete SFT runs before measuring alignment changes.")
    rank = min(results, key=lambda r: mean(row["after_val_response_nll"] for _, row in results[r]))
    bench_cfg = load_bench_config("nanolm/configs/part3/B2_laptop.yaml")
    bench_cfg.update(name="sft_alignment", models=[])
    folder = args.root / "alignment"
    folder.mkdir(parents=True, exist_ok=True)

    for run_dir, record in results[rank]:
        seed = record["seed"]
        adapter = str((run_dir / "adapter").resolve())
        cfg = load_config("nanolm/configs/part2/P1_eval_bpb.yaml", [f"model.name={record['model']}"],
                          cls=FTRunConfig)
        bench_cfg["models"].append({
            "name": f"SmolLM2-135M-r{rank}-s{seed}", "hf": record["model"],
            "peft": adapter, "dtype": "float32",
        })
        bpb_path = folder / f"bpb_r{rank}_s{seed}.json"
        if bpb_path.exists():
            continue
        from peft import PeftModel

        dinfo = get_device(cfg.device, cfg.precision)
        model, tokenizer = load_model(cfg, dinfo)
        model = PeftModel.from_pretrained(model, adapter)
        bpb = eval_bpb(model, tokenizer, cfg, dinfo)
        bpb_path.write_text(json.dumps({"rank": rank, "seed": seed, **bpb}, indent=2) + "\n")
        print(f"[alignment] rank {rank} seed {seed}: FineWeb {bpb['val_bpb']:.4f} bpb")
        del model

    bench_path = folder / "benchmark.yaml"
    bench_path.write_text(yaml.safe_dump(bench_cfg, sort_keys=False))
    run(str(bench_path), slots=1, dry=False)
    summary(str(Path(bench_cfg["out_dir"]) / bench_cfg["name"]))


if __name__ == "__main__":
    main()
