"""Summarize the archived manuscript runs without retraining."""
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev


RECORDS = Path(__file__).resolve().with_name("records")


def batch(name):
    payload = json.loads((RECORDS / f"{name}.json").read_text(encoding="utf-8"))
    return [r for r in payload["runs"] if r["explore"] == 0]


def summarize(rows, keys, metrics, expected_seeds):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[k] for k in keys)].append(row)
    for key, group in sorted(groups.items()):
        seeds = [r["seed"] for r in group]
        if sorted(seeds) != expected_seeds:
            raise ValueError(f"Unexpected seeds for {key}: {seeds}")
        values = [[r[m] for r in group] for m in metrics]
        print(*key, *(f"{mean(v):.6g} ± {stdev(v):.6g}" for v in values), sep="\t")


def main():
    original = batch("paper_33_34_results_v2")
    cpu = batch("paper_5seed_additional")
    main_clean = [r for r in original + cpu if r["noise"] == 0]
    print("Clean errors: method, budget, max error, mean error, relative L2")
    summarize(main_clean, ("method", "budget"),
              ("max_error", "mean_error", "l2_error"), [11, 22, 33, 44, 55])
    print("\nCPU time: method, budget, seconds")
    summarize(cpu, ("method", "budget"), ("seconds",), [44, 55])
    noise = [r for r in original if r["method"] == "ORDM" and r["noise"] == 0]
    noise += batch("paper_33_34_datann_single")
    for name in (
        "paper_datann_noise_0_1_5_10_20",
        "paper_datann_noise_threshold",
        "paper_local_ordm_noise_0_1_5_10_20",
        "paper_noise_threshold_scan",
        "paper_noise_threshold_confirm",
    ):
        noise += [r for r in batch(name)
                  if name != "paper_noise_threshold_scan" or r["noise"] > 0.2]
    print("\nNoise errors: method, relative noise, relative L2")
    summarize([r for r in noise if r["budget"] == 200],
              ("method", "noise"), ("l2_error",), [11, 22, 33])


if __name__ == "__main__":
    main()
