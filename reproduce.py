"""Recompute and verify the primary deployment analysis offline (Python 3.9+)."""

import argparse
import csv
import gzip
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path


DATA = Path(__file__).resolve().parent / "06_Analysis" / "data"
TASKS = {"HealthBench": 1000, "MedCalc": 1100, "MedHALT": 1800, "MedXpertQA": 2450, "SCT": 174}


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def table(path, count, *keys):
    rows = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            key = tuple(row[k] for k in keys) if len(keys) > 1 else row[keys[0]]
            require(key not in rows, f"Duplicate key in {path.name}: {key}")
            rows[key] = row
    require(len(rows) == count, f"{path.name}: expected {count} rows, found {len(rows)}")
    return rows


def check_number(actual, expected, context):
    require(math.isclose(actual, float(expected), rel_tol=0, abs_tol=1e-8),
            f"{context}: computed {actual}, expected {expected}")


def verify_scores(data, cells):
    path = data / "final_scores.jsonl.gz"
    if not path.exists():
        path = data / "final_scores.jsonl"
    opener = gzip.open if path.suffix == ".gz" else open
    scores = defaultdict(dict)
    with opener(path, "rt", encoding="utf-8-sig") as stream:
        for n, line in enumerate(stream, 1):
            row = json.loads(line)
            key = row["config"], row["benchmark"]
            item = str(row["question_id"])
            require(key in cells and item not in scores[key], f"Unexpected or duplicate item at line {n}")
            value = float(row["candidate_score"])
            require(math.isfinite(value) and value == row["score_variants"]["recovery_inclusive"],
                    f"Invalid primary score at line {n}")
            scores[key][item] = value
    ids = {}
    for (config, task), target in cells.items():
        items = scores[config, task]
        require(len(items) == TASKS[task] and ids.setdefault(task, items.keys()) == items.keys(),
                f"Question count or ID mismatch for {config} {task}")
        score = statistics.fmean(items.values())
        if task == "HealthBench":
            # Preserve signed item values and clip only the cell mean.
            score = min(1.0, max(0.0, score))
        check_number(score * 100, target, f"{config} {task}")
    return sum(map(len, scores.values()))


def reproduce(data, verify_items=False):
    frozen = data / "frozen"
    resources = table(frozen / "3C/RESOURCE_CONFIGS_40.csv", 40, "config")
    benchmarks = table(frozen / "3A/BENCHMARK_SCORES_200.csv", 200, "config", "benchmark")
    budgets = table(frozen / "3D/DEPLOYMENT_SCENARIO_BUDGETS_50.csv", 50, "scenario_id")
    decisions = table(frozen / "3D/DEPLOYMENT_MAIN_RESULTS_50.csv", 50, "scenario_id")
    update = frozen / "Manuscript_Update"
    task_results = table(update / "TASK_SELECTION_FINAL_250.csv", 250, "scenario_id", "benchmark")
    shared = table(update / "TASK_SHARED_OPTIMA_FINAL_50.csv", 50, "scenario_id")

    cells, macro, reference, limits, tie = {}, {}, {}, {}, {}
    for config, row in resources.items():
        for task, count in TASKS.items():
            cell = benchmarks[config, task]
            score = float(cell["recovery_inclusive_pct"])
            require(int(cell["n"]) == count and 0 <= score <= 100, f"Invalid cell {config} {task}")
            check_number(score, cell["main_score_pct"], f"{config} {task}")
            cells[config, task] = score
        macro[config] = statistics.fmean(cells[config, task] for task in TASKS)
        check_number(macro[config], row["macro_pct"], f"{config} macro")
        reference[config] = row["reference"]
        gpus = int(row["gpu_count"])
        memory = float(row["max_single_gpu_peak_mib"])
        latency = float(row["mean_observed_latency_sec"])
        limits[config] = gpus, memory, latency
        require(all(math.isfinite(x) and x > 0 for x in limits[config]), f"Invalid resources for {config}")
        check_number(gpus * latency, row["gpu_seconds_per_request_proxy"], f"{config} GPU time")
        tie[config] = gpus * latency, memory, latency, config

    verified = verify_scores(data, cells) if verify_items else None
    changes = family_changes = precision_changes = no_shared = task_gains = 0
    gains, distinct_sets = [], set()
    for sid, budget in budgets.items():
        caps = (int(budget["gpu_budget"]), float(budget["per_gpu_memory_budget_mib"]),
                float(budget["latency_budget_sec"]))
        eligible = sorted(c for c, values in limits.items() if all(x <= cap for x, cap in zip(values, caps)))
        expected = decisions[sid]
        require(eligible and ";".join(eligible) == expected["feasible_members"], f"{sid}: feasible set")
        distinct_sets.add(tuple(eligible))
        original = min(eligible, key=lambda c: (-macro[reference[c]], tie[c]))
        deployed = min(eligible, key=lambda c: (-macro[c], tie[c]))
        require(original == expected["reference_based_config"] and deployed == expected["quantization_aware_config"],
                f"{sid}: model selection mismatch")
        gain = macro[deployed] - macro[original]
        check_number(gain, expected["quality_gain_pp"], f"{sid} gain")
        gains.append(gain)
        changes += original != deployed
        family_changes += reference[original] != reference[deployed]
        precision_changes += resources[original]["precision"] != resources[deployed]["precision"]

        # A tied maximum counts for every attaining configuration, before tie-breaking.
        common = set(eligible)
        for task in TASKS:
            best = max(cells[c, task] for c in eligible)
            winners = [c for c in eligible if cells[c, task] == best]
            common.intersection_update(winners)
            record = task_results[sid, task]
            require(record["macro_choice"] == deployed and record["task_choice"] == min(winners, key=tie.get)
                    and record["all_task_optima"] == ";".join(winners), f"{sid} {task}: task ranking")
            delta = best - cells[deployed, task]
            check_number(delta, record["gain_pp"], f"{sid} {task} gain")
            task_gains += delta > 0
        require(";".join(sorted(common)) == shared[sid]["shared_task_optima"], f"{sid}: shared optima")
        no_shared += not common

    return {
        "configurations": len(resources), "benchmark_cells": len(cells), "verified_item_scores": verified,
        "scenarios": len(budgets), "unique_feasible_sets": len(distinct_sets),
        "selection_changed": changes, "family_changed": family_changes, "precision_changed": precision_changes,
        "mean_gain_pp": statistics.fmean(gains), "median_gain_pp": statistics.median(gains),
        "maximum_gain_pp": max(gains), "no_shared_optimum": no_shared,
        "task_scenarios": len(task_results), "strict_task_improvements": task_gains,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA, help="Directory containing frozen/ and item scores")
    parser.add_argument("--verify-scores", action="store_true", help="Also verify final_scores.jsonl.gz or .jsonl")
    parser.add_argument("--json", action="store_true", help="Print the summary as JSON")
    args = parser.parse_args()
    try:
        summary = reproduce(args.data_dir, args.verify_scores)
    except (OSError, EOFError, KeyError, ValueError, TypeError, csv.Error) as exc:
        parser.exit(1, f"Verification failed: {exc}\n")
    if args.json:
        print(json.dumps(summary, indent=2, allow_nan=False))
    else:
        print("Primary deployment analysis verified")
        for key, value in summary.items():
            print(f"{key}: {value if value is not None else 'skipped (add --verify-scores)'}")


if __name__ == "__main__":
    main()
