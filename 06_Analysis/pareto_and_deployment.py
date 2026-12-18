import csv
import json
import math
import hashlib
import itertools
import statistics
import os

from pathlib import Path
from collections import Counter

R = Path.cwd()
D = R / "ANOMALY_AUDIT_20261124"
A = Path('/home/admin01/下载/quant_med_llm/results/_FINAL_AUTHORITY/MEDICAL_LLM_FINAL_20261124_V1/Statistics/3A')
C = Path('/home/admin01/下载/quant_med_llm/FINAL_STATISTICS_20261210_MUf0aX/3C')
O = Path('/home/admin01/下载/quant_med_llm/FINAL_STATISTICS_20261210_MUf0aX/3D')

F = R / (
    "results/_FINAL_AUTHORITY/"
    "UNIFIED_FULL_COHORT_V1/final_figure_data/"
    "DEPLOYMENT_COST_V1"
)

VARIANTS = [
    "recovery_inclusive",
    "g05_native_only",
    "g05_historical_recovery",
    "g04_targeted_protocol_zero"
]

BENCHMARKS = [
    "HealthBench",
    "MedCalc",
    "MedHALT",
    "MedXpertQA",
    "SCT"
]

OBJECTIVES = {
    "memory": [
        ("quality_pct", -1),
        ("max_single_gpu_peak_mib", 1)
    ],
    "gpu_seconds": [
        ("quality_pct", -1),
        ("gpu_seconds_per_request_proxy", 1)
    ],
    "latency": [
        ("quality_pct", -1),
        ("mean_observed_latency_sec", 1)
    ],
    "throughput": [
        ("quality_pct", -1),
        ("observed_completion_tokens_per_sec", -1)
    ],
    "four_objective": [
        ("quality_pct", -1),
        ("gpu_count", 1),
        ("max_single_gpu_peak_mib", 1),
        ("gpu_seconds_per_request_proxy", 1)
    ]
}

bound = {}

def require(ok, msg):
    if not ok:
        raise RuntimeError(msg)

def sha(p):
    h = hashlib.sha256()

    with Path(p).open("rb") as f:
        for block in iter(lambda: f.read(1048576), b""):
            h.update(block)

    return h.hexdigest()

def bind(p, expected=None):
    p = Path(p).resolve()

    require(p.is_file(), f"MISSING={p}")

    digest = sha(p)

    if expected is not None:
        require(digest == expected, f"HASH_MISMATCH={p}")

    bound[str(p)] = digest
    return p

def read(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))

def read_csv(p):
    with Path(p).open(
        encoding="utf-8-sig", newline=""
    ) as f:
        return list(csv.DictReader(f))

def show(name, value):
    print(
        name + "=" + json.dumps(
            value,
            ensure_ascii=False,
            allow_nan=False
        ),
        flush=True
    )

def save(name, value):
    p = O / name
    tmp = p.with_suffix(p.suffix + ".tmp")

    tmp.write_text(
        json.dumps(
            value,
            ensure_ascii=False,
            indent=2,
            allow_nan=False
        ),
        encoding="utf-8"
    )

    os.replace(tmp, p)

def write_csv(name, rows):
    require(bool(rows), f"EMPTY_OUTPUT={name}")

    p = O / name
    tmp = p.with_suffix(p.suffix + ".tmp")

    fields = list(dict.fromkeys(
        k for r in rows for k in r
    ))

    with tmp.open(
        "w", encoding="utf-8", newline=""
    ) as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    os.replace(tmp, p)

def progress(section, overall, status="RUNNING"):
    print("\n" + "=" * 105)
    print("PHASE=FIX-3")
    print("SUBSTEP=3D")
    print("SUBSTEP_NAME=PARETO_AND_DEPLOYMENT_DECISION_ANALYSIS")
    print(f"SECTION_PROGRESS={section}")
    print(f"OVERALL_PROGRESS={overall}")
    print("MODE=STAGING_STATISTICS_CPU_ONLY")
    print("MODEL_STARTS=0")
    print("GENERATION_REQUESTS=0")
    print("JUDGE_REQUESTS=0")
    print("PARSER_EXECUTIONS=0")
    print("SCORE_WRITES=0")
    print("CANONICAL_RESULTS_WRITES=0")
    print("AUTHORITY_WRITES=0")
    print(f"STATUS={status}")
    print("=" * 105, flush=True)

def bound_output(folder, name):
    manifest = read(bind(folder / "MANIFEST.json"))

    return bind(
        folder / name,
        manifest["output_sha256"][name]
    )

progress("0/5", "88%")

require(
    not (O / "MANIFEST.json").exists(),
    "OUTPUT_MANIFEST_ALREADY_EXISTS"
)

print("[1/5] BIND_QUALITY_AND_RESOURCE_AUTHORITIES")

resource_path = bound_output(
    C, "DEPLOYMENT_QUALITY_RESOURCE_INPUT_40.csv"
)

cell_path = bound_output(
    A, "BENCHMARK_SCORES_200.csv"
)

model_path = bound_output(
    A, "MODEL_MACRO_SCORES_40.csv"
)

resources = read_csv(resource_path)
cells_raw = read_csv(cell_path)
models_raw = read_csv(model_path)

models = {r["config"]: r for r in models_raw}

cells = {
    (r["config"], r["benchmark"]): r
    for r in cells_raw
}

require(
    len(resources) == len(models_raw) == len(models) == 40,
    "CONFIG_COUNT"
)

require(
    len(cells_raw) == len(cells) == 200,
    "CELL_COUNT"
)

numeric_fields = [
    "max_single_gpu_peak_mib",
    "max_single_gpu_peak_gib",
    "sum_of_device_peaks_mib",
    "sum_of_device_peaks_gib",
    "mean_observed_latency_sec",
    "observed_completion_tokens_per_sec",
    "gpu_seconds_per_request_proxy",
    "macro_pct"
]

for row in resources:
    c = row["config"]

    require(c in models, f"UNKNOWN_CONFIG={c}")

    for field in numeric_fields:
        row[field] = float(row[field])

        require(
            math.isfinite(row[field]),
            f"NONFINITE={c}/{field}"
        )

    row["gpu_count"] = int(row["gpu_count"])
    row["capped_total"] = int(row["capped_total"])

    require(
        abs(
            row["macro_pct"] - float(models[c]["macro_pct"])
        ) < 1e-9,
        f"MACRO_SCORE_MISMATCH={c}"
    )

    require(
        math.isclose(
            row["gpu_seconds_per_request_proxy"],
            row["gpu_count"] * row["mean_observed_latency_sec"],
            rel_tol=1e-9,
            abs_tol=1e-9
        ),
        f"GPU_SECONDS_GATE={c}"
    )

    for field in numeric_fields[:-1]:
        require(row[field] > 0, f"RESOURCE_RANGE={c}/{field}")

    for variant in VARIANTS:
        field = variant + "_macro_pct"
        row[field] = float(row[field])

        require(
            abs(row[field] - float(models[c][field])) < 1e-9,
            f"VARIANT_SCORE_MISMATCH={c}/{variant}"
        )

index = {r["config"]: r for r in resources}

require(len(index) == 40, "RESOURCE_DUPLICATE")
require(set(index) == set(models), "RESOURCE_SCORE_IDENTITY")
require(
    set(cells) == set(itertools.product(index, BENCHMARKS)),
    "BENCHMARK_IDENTITY"
)

print("RESOURCE_SCORE_GATE=40/40")
print("BENCHMARK_CELL_GATE=200/200")
print("SECTION_PROGRESS=1/5")

print("\n[2/5] COMPUTE_PARETO_FRONTS")

def dominates(a, b, objectives):
    av = [direction * a[field] for field, direction in objectives]
    bv = [direction * b[field] for field, direction in objectives]

    return (
        all(x <= y + 1e-10 for x, y in zip(av, bv))
        and any(x < y - 1e-10 for x, y in zip(av, bv))
    )

def front_rows(rows):
    output = []

    for row in rows:
        item = dict(row)

        for name, objectives in OBJECTIVES.items():

            dominators = [
                other["config"]
                for other in rows
                if other["config"] != row["config"]
                and dominates(other, row, objectives)
            ]

            same_backend_dominators = [
                other["config"]
                for other in rows
                if other["config"] != row["config"]
                and other["backend"] == row["backend"]
                and dominates(other, row, objectives)
            ]

            item["pareto_" + name] = not dominators

            item["dominator_count_" + name] = len(dominators)

            item["dominators_" + name] = ";".join(
                sorted(dominators)
            )

            item["backend_pareto_" + name] = (
                not same_backend_dominators
            )

        output.append(item)

    return output

def quality_rows(task, variant):
    output = []

    for r in resources:
        c = r["config"]

        quality = (
            r[variant + "_macro_pct"]
            if task == "Macro"
            else float(cells[c, task][variant + "_pct"])
        )

        require(
            math.isfinite(quality) and 0 <= quality <= 100,
            f"QUALITY_RANGE={c}/{task}"
        )

        output.append({
            **r,
            "benchmark": task,
            "variant": variant,
            "quality_pct": quality
        })

    return output

macro_variants = []

for variant in VARIANTS:

    rows = front_rows(
        quality_rows("Macro", variant)
    )

    require(len(rows) == 40, "MACRO_FRONT_COUNT")

    macro_variants.extend(rows)

    for objective in OBJECTIVES:
        show("PARETO_RESULT", {
            "variant": variant,
            "objective": objective,
            "front_count": sum(
                r["pareto_" + objective] for r in rows
            ),
            "members": [
                r["config"] for r in rows
                if r["pareto_" + objective]
            ]
        })

macro = [
    r for r in macro_variants
    if r["variant"] == VARIANTS[0]
]

benchmark_fronts = []

for task in BENCHMARKS:
    benchmark_fronts.extend(
        front_rows(
            quality_rows(task, VARIANTS[0])
        )
    )

require(len(macro) == 40, "MAIN_MACRO_COUNT")
require(len(macro_variants) == 160, "VARIANT_MACRO_COUNT")
require(len(benchmark_fronts) == 200, "BENCHMARK_FRONT_COUNT")

scoped_fronts = []

scopes = {
    "ALL_CONFIGURATIONS": macro,
    "LLAMA_CPP_CUDA": [
        r for r in macro
        if r["backend"] == "LLAMA_CPP_CUDA"
    ],
    "VLLM": [
        r for r in macro
        if r["backend"] == "VLLM"
    ],
    "UNCAPPED_RESOURCE_PROBES": [
        r for r in macro
        if r["capped_total"] == 0
    ],
    "EXCLUDING_G04_G05": [
        r for r in macro
        if r["family"] not in {"G04", "G05"}
    ]
}

for scope, rows in scopes.items():
    front = front_rows(rows)

    for objective in OBJECTIVES:
        item = {
            "scope": scope,
            "objective": objective,
            "eligible_configurations": len(rows),
            "front_count": sum(
                r["pareto_" + objective] for r in front
            ),
            "members": [
                r["config"] for r in front
                if r["pareto_" + objective]
            ]
        }

        scoped_fronts.append(item)
        show("SCOPED_PARETO", item)

print("MACRO_PARETO=40/40")
print("BENCHMARK_PARETO=200/200")
print("MACRO_VARIANT_ROWS=160")
print("SECTION_PROGRESS=2/5")

print("\n[3/5] RECOVER_DEPLOYMENT_SCENARIO_BUDGETS")

budget_path = bind(
    Path('/home/admin01/下载/quant_med_llm/results/_FINAL_AUTHORITY/MEDICAL_LLM_FINAL_20261124_V1/Statistics/3D/DEPLOYMENT_SCENARIO_BUDGETS_50.csv'),
    '857d2df41fbea61a6d17c805c8f8b3686e8c144198a7a9df574c9168320db00e'
)

scenario_rows = read_csv(budget_path)

for row in scenario_rows:
    row["gpu_budget"] = int(row["gpu_budget"])
    for field in (
        "per_gpu_memory_budget_mib",
        "per_gpu_memory_budget_gib",
        "latency_budget_sec"
    ):
        row[field] = float(row[field])

require(len(scenario_rows) == 50, "SCENARIO_COUNT")
require(
    len({r["scenario_id"] for r in scenario_rows}) == 50,
    "SCENARIO_ID_COUNT"
)

grid = [
    (
        r["gpu_budget"],
        r["per_gpu_memory_budget_mib"],
        r["latency_budget_sec"]
    )
    for r in scenario_rows
]

require(len(set(grid)) == 50, "UNIQUE_BUDGETS")

sources = {r["grid_source"] for r in scenario_rows}
require(len(sources) == 1, "GRID_SOURCE")

scenario_source = next(iter(sources))
scenario_source_paths = [str(budget_path)]

print("SECTION_PROGRESS=3/5")

print("\n[4/5] COMPARE_DEPLOYMENT_SELECTION_STRATEGIES")

def resource_tiebreak(r):
    return (
        r["gpu_seconds_per_request_proxy"],
        r["max_single_gpu_peak_mib"],
        r["mean_observed_latency_sec"],
        r["config"]
    )

def evaluate_scenario(scenario, variant):
    field = variant + "_macro_pct"

    feasible = [
        r for r in resources
        if r["gpu_count"] <= scenario["gpu_budget"]
        and r["max_single_gpu_peak_mib"] <= (
            scenario["per_gpu_memory_budget_mib"]
        )
        and r["mean_observed_latency_sec"] <= (
            scenario["latency_budget_sec"]
        )
    ]

    item = {
        **scenario,
        "variant": variant,
        "feasible_configs": len(feasible),
        "feasible_members": ";".join(
            sorted(r["config"] for r in feasible)
        ),
        "reference_based_config": None,
        "quantization_aware_config": None,
        "reference_based_deployed_score_pct": None,
        "quantization_aware_deployed_score_pct": None,
        "quality_gain_pp": None,
        "selection_changed": None,
        "family_changed": None,
        "precision_changed": None
    }

    if not feasible:
        return item

    ref_choice = min(
        feasible,
        key=lambda r: (
            -index[r["reference"]][field],
            *resource_tiebreak(r)
        )
    )

    aware_choice = min(
        feasible,
        key=lambda r: (
            -r[field],
            *resource_tiebreak(r)
        )
    )

    gain = aware_choice[field] - ref_choice[field]

    require(gain >= -1e-10, "AWARE_SELECTION_GATE")

    item.update({
        "reference_based_config": ref_choice["config"],
        "quantization_aware_config": aware_choice["config"],
        "reference_based_deployed_score_pct": ref_choice[field],
        "quantization_aware_deployed_score_pct": aware_choice[field],
        "quality_gain_pp": gain,
        "selection_changed": (
            ref_choice["config"] != aware_choice["config"]
        ),
        "family_changed": (
            ref_choice["family"] != aware_choice["family"]
        ),
        "precision_changed": (
            ref_choice["precision"] != aware_choice["precision"]
        )
    })

    for metric in (
        "gpu_count",
        "max_single_gpu_peak_mib",
        "mean_observed_latency_sec",
        "gpu_seconds_per_request_proxy"
    ):
        item["reference_based_" + metric] = ref_choice[metric]
        item["quantization_aware_" + metric] = aware_choice[metric]

    return item

decisions = []
decision_summaries = []

for variant in VARIANTS:
    rows = [
        evaluate_scenario(scenario, variant)
        for scenario in scenario_rows
    ]

    decisions.extend(rows)

    feasible = [
        r for r in rows
        if r["feasible_configs"] > 0
    ]

    unique = {}

    for row in feasible:
        k = row["feasible_members"]

        if k in unique:
            require(
                row["reference_based_config"]
                == unique[k]["reference_based_config"]
                and row["quantization_aware_config"]
                == unique[k]["quantization_aware_config"],
                "IDENTICAL_FEASIBLE_SET_SELECTION_GATE"
            )
        else:
            unique[k] = row

    gains = [r["quality_gain_pp"] for r in feasible]

    unique_gains = [
        r["quality_gain_pp"] for r in unique.values()
    ]

    summary = {
        "variant": variant,
        "grid_source": scenario_source,
        "scenarios": len(rows),
        "feasible_scenarios": len(feasible),
        "infeasible_scenarios": len(rows)-len(feasible),
        "unique_nonempty_feasible_sets": len(unique),
        "selection_changed": sum(
            r["selection_changed"] for r in feasible
        ),
        "family_changed": sum(
            r["family_changed"] for r in feasible
        ),
        "precision_changed": sum(
            r["precision_changed"] for r in feasible
        ),
        "positive_gain_scenarios": sum(
            g > 1e-10 for g in gains
        ),
        "mean_gain_pp": (
            statistics.mean(gains) if gains else None
        ),
        "median_gain_pp": (
            statistics.median(gains) if gains else None
        ),
        "maximum_gain_pp": (
            max(gains) if gains else None
        ),
        "unique_feasible_set_mean_gain_pp": (
            statistics.mean(unique_gains)
            if unique_gains else None
        ),
        "unique_feasible_set_selection_changes": sum(
            r["selection_changed"] for r in unique.values()
        ),
        "prospective_validation": False
    }

    decision_summaries.append(summary)
    show("DEPLOYMENT_DECISION_SUMMARY", summary)

require(len(decisions) == 200, "DEPLOYMENT_DECISION_COUNT")

print("DEPLOYMENT_SCENARIOS=50/50")
print("DEPLOYMENT_VARIANT_ROWS=200")
print("SECTION_PROGRESS=4/5")

print("\n[5/5] EXPORT_FIGURE_4_AND_FINAL_STATISTICS")

main_decisions = [
    r for r in decisions
    if r["variant"] == VARIANTS[0]
]

require(len(main_decisions) == 50, "MAIN_DECISION_COUNT")

for row in main_decisions:
    show("DEPLOYMENT_RESULT", {
        "scenario": row["scenario_id"],
        "feasible": row["feasible_configs"],
        "reference_based": row["reference_based_config"],
        "quantization_aware": row["quantization_aware_config"],
        "gain_pp": row["quality_gain_pp"]
    })

outputs = {
    "FIGURE4_PARETO_MACRO_40.csv": macro,
    "PARETO_BY_BENCHMARK_200.csv": benchmark_fronts,
    "PARETO_MACRO_VARIANTS_160.csv": macro_variants,
    "DEPLOYMENT_SCENARIO_BUDGETS_50.csv": scenario_rows,
    "DEPLOYMENT_MAIN_RESULTS_50.csv": main_decisions,
    "DEPLOYMENT_VARIANT_RESULTS_200.csv": decisions,
    "DEPLOYMENT_VARIANT_SUMMARY_4.csv": decision_summaries
}

for panel, objective in [
    ("A", "memory"),
    ("B", "gpu_seconds"),
    ("C", "latency"),
    ("D", "throughput")
]:
    outputs[f"FIGURE4_{panel}_{objective.upper()}_40.csv"] = [
        {
            **r,
            "panel_pareto": r["pareto_" + objective],
            "panel_backend_pareto": r[
                "backend_pareto_" + objective
            ]
        }
        for r in macro
    ]

for path, digest in bound.items():
    require(sha(path) == digest, f"SOURCE_CHANGED={path}")

for name, rows in outputs.items():
    write_csv(name, rows)

save("SCOPED_PARETO_SUMMARY.json", scoped_fronts)

summary = {
    "configurations": 40,
    "benchmark_cells": 200,
    "figure4_panels": 4,
    "objectives": OBJECTIVES,
    "macro_variant_rows": 160,
    "scenarios": 50,
    "scenario_grid_source": scenario_source,
    "scenario_source_paths": scenario_source_paths,
    "historical_grid_provenance_fully_verified": False,
    "deployment_variant_rows": 200,
    "deployment_summary": decision_summaries,
    "mixed_backend_pareto": "EXPLORATORY_ONLY",
    "memory_is_minimum_required": False,
    "cost_is_monetary": False,
    "resource_probes_match_all_clinical_requests": False,
    "deployment_selection_evaluated_out_of_sample": False,
    "global_score_policy_approved": False,
    "canonical_modified": False,
    "authority_modified": False,
    "activated": False
}

save("SUMMARY.json", summary)

names = list(outputs) + [
    "run.py",
    "SCOPED_PARETO_SUMMARY.json",
    "SUMMARY.json"
]

save("MANIFEST.json", {
    "input_sha256": bound,
    "output_sha256": {
        name: sha(O / name)
        for name in names
    },
    "summary": summary
})

show("FINAL_PARETO_SUMMARY", summary)

print("SOURCE_HASH_GATE=PASS")
print("FIGURE4_PANELS_READY=4/4")
print("DEPLOYMENT_INPUTS=40/40")
print("DEPLOYMENT_SCENARIOS=50/50")
print("FIX_3_STATISTICAL_ANALYSIS=COMPLETE")
print("NEXT_SUBSTEP=FIX_4_PUBLICATION_FIGURES")
print("REMAINING_MAIN_STEPS=2")
print(f"OUTPUT={O}")
print("TERMINAL_AUTO_EXIT=DISABLED")

progress("5/5", "90%", "FIX_3D_COMPLETE")
