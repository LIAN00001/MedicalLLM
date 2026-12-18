import csv
import json
import math
import hashlib
import statistics
import os

from pathlib import Path
from collections import Counter

R = Path.cwd()
D = R / "ANOMALY_AUDIT_20261124"
O = Path('/home/admin01/下载/quant_med_llm/FINAL_STATISTICS_20261210_MUf0aX/3C')
S = Path('/home/admin01/下载/quant_med_llm/results/_FINAL_AUTHORITY/MEDICAL_LLM_FINAL_20261124_V1/Statistics/3A')

F = R / (
    "results/_FINAL_AUTHORITY/"
    "UNIFIED_FULL_COHORT_V1/final_figure_data/"
    "DEPLOYMENT_COST_V1/"
    "FINAL_TABLE1_FIGURE1_4_DATA_20261118_V1"
)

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

def show(name, obj):
    print(
        name + "=" + json.dumps(
            obj, ensure_ascii=False, allow_nan=False
        ),
        flush=True
    )

def save(name, obj):
    p = O / name
    tmp = p.with_suffix(p.suffix + ".tmp")

    tmp.write_text(
        json.dumps(
            obj, ensure_ascii=False,
            indent=2, allow_nan=False
        ),
        encoding="utf-8"
    )

    os.replace(tmp, p)

def write_csv(name, rows):
    require(bool(rows), f"EMPTY_OUTPUT={name}")

    p = O / name
    tmp = p.with_suffix(p.suffix + ".tmp")

    fields = list(dict.fromkeys(
        k for row in rows for k in row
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
    print("SUBSTEP=3C-2")
    print("SUBSTEP_NAME=OBSERVED_GPU_RESOURCE_ANALYSIS")
    print(f"SECTION_PROGRESS={section}")
    print(f"OVERALL_PROGRESS={overall}")
    print("MODE=STAGING_RESOURCE_ANALYSIS_CPU_ONLY")
    print("MODEL_STARTS=0")
    print("GENERATION_REQUESTS=0")
    print("JUDGE_REQUESTS=0")
    print("PARSER_EXECUTIONS=0")
    print("SCORE_WRITES=0")
    print("CANONICAL_RESULTS_WRITES=0")
    print("AUTHORITY_WRITES=0")
    print(f"STATUS={status}")
    print("=" * 105, flush=True)

def finite_positive(v):
    return math.isfinite(v) and v > 0

def relative(q, b):
    require(
        finite_positive(b) and finite_positive(q),
        "INVALID_RELATIVE_METRIC"
    )
    return 100 * (q / b - 1)

progress("0/5", "86%")

require(
    not (O / "MANIFEST.json").exists(),
    "RESOURCE_MANIFEST_ALREADY_EXISTS"
)

print("[1/5] BIND_FROZEN_RESOURCE_AND_CURRENT_SCORES")

resource_path = bind(
    Path('/home/admin01/下载/quant_med_llm/FINAL_RESOURCE_STANDARDIZED_20261210_aMCEQH/RESOURCE_CONFIGS_40_CANDIDATE.csv'),
    'c9b1d976b61c77b91829ea6733e0b2635f08a42e5c56791c3a317a12c277e603'
)

manifest_path = bind(
    S / "MANIFEST.json",
    '0eea0443b4c2837adcd6b9839e142b0532e8d704d561e5a351d5a8382f8b754d'
)
manifest = read(manifest_path)

score_name = "MODEL_MACRO_SCORES_40.csv"

score_path = bind(
    S / score_name,
    manifest["output_sha256"][score_name]
)

resource_rows = [
    {k: r[k] for k in ['config', 'backend', 'source', 'gpu_count', 'physical_gpu_ids', 'sampled_peak_per_gpu_mib', 'max_single_gpu_peak_mib', 'sum_of_device_peaks_mib', 'mean_observed_latency_sec', 'observed_completion_tokens_per_sec', 'measured_requests', 'native_stop_count', 'capped_with_final', 'capped_no_final', 'gpu_seconds_per_request_proxy', 'vram_note', 'comparison_note']}
    for r in read_csv(resource_path)
]
score_rows = read_csv(score_path)

resources = {r["config"]: r for r in resource_rows}
scores = {r["config"]: r for r in score_rows}

require(
    len(resource_rows) == len(resources) == 40,
    "RESOURCE_COUNT"
)

require(
    len(score_rows) == len(scores) == 40,
    "SCORE_COUNT"
)

require(
    set(resources) == set(scores),
    "CONFIG_IDENTITY_MISMATCH"
)

print("RESOURCE_SOURCE_HASH_GATE=PASS")
print("CLINICAL_SCORE_HASH_GATE=PASS")
print("CONFIG_IDENTITY_GATE=40/40")
print("SECTION_PROGRESS=1/5")

print("\n[2/5] VALIDATE_ALL_OBSERVED_RESOURCE_METRICS")

normalized = []
index = {}

for i, config in enumerate(sorted(resources), 1):

    raw = resources[config]
    score = scores[config]

    family, precision = config.split("/")

    gpu_count = int(raw["gpu_count"])
    gpu_ids = json.loads(raw["physical_gpu_ids"])

    peaks = {
        str(k): float(v)
        for k, v in json.loads(
            raw["sampled_peak_per_gpu_mib"]
        ).items()
    }

    max_mib = float(raw["max_single_gpu_peak_mib"])
    sum_mib = float(raw["sum_of_device_peaks_mib"])
    latency = float(raw["mean_observed_latency_sec"])
    throughput = float(
        raw["observed_completion_tokens_per_sec"]
    )

    historical_gpu_seconds = float(
        raw["gpu_seconds_per_request_proxy"]
    )

    gpu_seconds = gpu_count * latency

    measured = int(raw["measured_requests"])
    stopped = int(raw["native_stop_count"])
    capped_final = int(raw["capped_with_final"])
    capped_no_final = int(raw["capped_no_final"])

    require(
        1 <= gpu_count <= 4
        and len(set(gpu_ids)) == gpu_count
        and set(map(str, gpu_ids)) == set(peaks),
        f"GPU_IDENTITY_GATE={config}"
    )

    require(
        all(finite_positive(v) for v in peaks.values()),
        f"GPU_MEMORY_GATE={config}"
    )

    require(
        max(peaks.values()) == max_mib,
        f"MAX_GPU_PEAK_GATE={config}"
    )

    require(
        math.isclose(
            math.fsum(peaks.values()),
            sum_mib,
            abs_tol=1e-8
        ),
        f"SUM_GPU_PEAK_GATE={config}"
    )

    require(
        all(finite_positive(v) for v in (
            latency, throughput, gpu_seconds
        )),
        f"RESOURCE_METRIC_GATE={config}"
    )

    require(
        math.isclose(
            gpu_seconds,
            historical_gpu_seconds,
            rel_tol=1e-7,
            abs_tol=1e-7
        ),
        f"GPU_SECONDS_GATE={config}"
    )

    require(
        measured == 10
        and min(stopped, capped_final, capped_no_final) >= 0
        and stopped + capped_final + capped_no_final == measured,
        f"REQUEST_ACCOUNTING_GATE={config}"
    )

    macro = float(score["macro_pct"])

    require(
        math.isfinite(macro) and 0 <= macro <= 100,
        f"MACRO_SCORE_GATE={config}"
    )

    require(
        raw["backend"] in {"VLLM", "LLAMA_CPP_CUDA"},
        f"BACKEND_GATE={config}"
    )

    item = {
        **raw,
        "family": family,
        "precision": precision,
        "model_group": score["model_group"],
        "reference": score["reference"],
        "gpu_count": gpu_count,
        "max_single_gpu_peak_mib": max_mib,
        "max_single_gpu_peak_gib": max_mib / 1024,
        "sum_of_device_peaks_mib": sum_mib,
        "sum_of_device_peaks_gib": sum_mib / 1024,
        "mean_observed_latency_sec": latency,
        "observed_completion_tokens_per_sec": throughput,
        "gpu_seconds_per_request_proxy": gpu_seconds,
        "measured_requests": measured,
        "native_stop_count": stopped,
        "capped_with_final": capped_final,
        "capped_no_final": capped_no_final,
        "capped_total": capped_final + capped_no_final,
        "cap_rate_pct": 100 * (
            capped_final + capped_no_final
        ) / measured,
        "macro_pct": macro,
        "macro_retention_pct": (
            float(score["macro_retention_pct"])
            if score["macro_retention_pct"] else None
        ),
        "gpu_hardware": "NVIDIA_L20",
        "resource_measurement_equivalence_verified": False
    }

    for variant in (
        "recovery_inclusive",
        "g05_native_only",
        "g05_historical_recovery",
        "g04_targeted_protocol_zero"
    ):
        item[variant + "_macro_pct"] = float(
            score[variant + "_macro_pct"]
        )

    normalized.append(item)
    index[config] = item

    print(
        f"RESOURCE_PROGRESS={i}/40"
        f" | CONFIG={config}"
        f" | GPU={gpu_count}"
        f" | PEAK_GIB={max_mib/1024:.4f}"
        f" | LATENCY={latency:.5f}"
        f" | GPU_SECONDS={gpu_seconds:.5f}",
        flush=True
    )

require(
    sum(r["measured_requests"] for r in normalized) == 400,
    "TOTAL_REQUEST_COUNT"
)

require(
    sum(r["native_stop_count"] for r in normalized) == 375,
    "STOP_COUNT"
)

require(
    sum(r["capped_with_final"] for r in normalized) == 19,
    "CAPPED_FINAL_COUNT"
)

require(
    sum(r["capped_no_final"] for r in normalized) == 6,
    "CAPPED_NO_FINAL_COUNT"
)

print("GPU_SECONDS_RECALCULATION_GATE=40/40")
print("VRAM_RECALCULATION_GATE=40/40")
print("REQUEST_ACCOUNTING_GATE=400/400")
print("SECTION_PROGRESS=2/5")

print("\n[3/5] COMPUTE_30_PAIRED_RESOURCE_CHANGES")

metrics = [
    "max_single_gpu_peak_mib",
    "sum_of_device_peaks_mib",
    "mean_observed_latency_sec",
    "observed_completion_tokens_per_sec",
    "gpu_seconds_per_request_proxy"
]

pairs = []

for q in normalized:

    if q["precision"] not in {"q8", "q4", "q2"}:
        continue

    b = index[q["reference"]]

    require(
        q["family"] == b["family"],
        "REFERENCE_FAMILY_GATE"
    )

    same_backend = q["backend"] == b["backend"]

    uncapped = (
        q["capped_total"] == 0
        and b["capped_total"] == 0
    )

    item = {
        "family": q["family"],
        "model_group": q["model_group"],
        "precision": q["precision"],
        "reference": b["config"],
        "quantized": q["config"],
        "reference_backend": b["backend"],
        "quantized_backend": q["backend"],
        "same_backend": same_backend,
        "reference_source": b["source"],
        "quantized_source": q["source"],
        "same_source_category": b["source"] == q["source"],
        "reference_gpu_count": b["gpu_count"],
        "quantized_gpu_count": q["gpu_count"],
        "gpu_count_difference": (
            q["gpu_count"] - b["gpu_count"]
        ),
        "reference_cap_count": b["capped_total"],
        "quantized_cap_count": q["capped_total"],
        "both_uncapped": uncapped,
        "same_backend_and_uncapped": (
            same_backend and uncapped
        ),
        "reference_macro_pct": b["macro_pct"],
        "quantized_macro_pct": q["macro_pct"],
        "macro_delta_pp": q["macro_pct"] - b["macro_pct"],
        "macro_retention_pct": q["macro_retention_pct"]
    }

    for metric in metrics:
        item["reference_" + metric] = b[metric]
        item["quantized_" + metric] = q[metric]

        item[metric + "_change_pct"] = relative(
            q[metric], b[metric]
        )

    pairs.append(item)

require(len(pairs) == 30, "PAIR_COUNT")

require(
    sum(r["same_backend"] for r in pairs) == 30,
    "SAME_BACKEND_COUNT"
)

print("RESOURCE_PAIRS=30/30")
print("SAME_BACKEND_PAIRS=30")
print("CROSS_BACKEND_PAIRS=0")
print("SECTION_PROGRESS=3/5")

print("\n[4/5] RESOURCE_SENSITIVITY_AND_PRECISION_SUMMARY")

filters = {
    "ALL_CONFIGURATIONS": lambda r: True,
    "SAME_BACKEND": lambda r: r["same_backend"],
    "SAME_BACKEND_UNCAPPED": (
        lambda r: r["same_backend_and_uncapped"]
    )
}

summary_rows = []

for scope, criterion in filters.items():

    for precision in ("q8", "q4", "q2"):

        selected = [
            r for r in pairs
            if r["precision"] == precision and criterion(r)
        ]

        for metric in metrics:

            values = [
                r[metric + "_change_pct"]
                for r in selected
            ]

            item = {
                "scope": scope,
                "precision": precision,
                "metric": metric,
                "n_pairs": len(values),
                "mean_change_pct": (
                    statistics.mean(values)
                    if values else None
                ),
                "median_change_pct": (
                    statistics.median(values)
                    if values else None
                ),
                "min_change_pct": (
                    min(values) if values else None
                ),
                "max_change_pct": (
                    max(values) if values else None
                ),
                "negative_change_pairs": sum(
                    v < 0 for v in values
                ),
                "positive_change_pairs": sum(
                    v > 0 for v in values
                ),
                "unchanged_pairs": sum(
                    v == 0 for v in values
                ),
                "strict_protocol_equivalence_verified": False
            }

            summary_rows.append(item)

            show("RESOURCE_SUMMARY", item)

require(
    len(summary_rows) == 45,
    "SENSITIVITY_SUMMARY_COUNT"
)

cap_audit = [
    {
        "config": r["config"],
        "backend": r["backend"],
        "source": r["source"],
        "measured_requests": r["measured_requests"],
        "native_stop_count": r["native_stop_count"],
        "capped_with_final": r["capped_with_final"],
        "capped_no_final": r["capped_no_final"],
        "cap_rate_pct": r["cap_rate_pct"],
        "latency_sec": r["mean_observed_latency_sec"],
        "completion_tokens_per_sec":
            r["observed_completion_tokens_per_sec"]
    }
    for r in normalized
]

print("RESOURCE_SENSITIVITY_ROWS=45")
print("SECTION_PROGRESS=4/5")

print("\n[5/5] SAVE_FIGURE_3_AND_DEPLOYMENT_INPUTS")

for path, digest in bound.items():
    require(
        sha(path) == digest,
        f"SOURCE_CHANGED={path}"
    )

outputs = {
    "RESOURCE_CONFIGS_40.csv": normalized,
    "RESOURCE_PAIRED_CHANGES_30.csv": pairs,
    "RESOURCE_SENSITIVITY_SUMMARY_45.csv": summary_rows,
    "RESOURCE_TERMINATION_AUDIT_40.csv": cap_audit,
    "FIGURE3_A_GPU_MEMORY_40.csv": normalized,
    "FIGURE3_B_LATENCY_CHANGE_30.csv": pairs,
    "FIGURE3_C_THROUGHPUT_CHANGE_30.csv": pairs,
    "FIGURE3_D_GPU_SECONDS_40.csv": normalized,
    "DEPLOYMENT_QUALITY_RESOURCE_INPUT_40.csv": normalized
}

for name, rows in outputs.items():
    write_csv(name, rows)

summary = {
    "configurations": 40,
    "paired_resource_comparisons": 30,
    "measured_requests": 400,
    "native_stop_requests": 375,
    "capped_with_final": 19,
    "capped_no_final": 6,
    "backend_counts": dict(Counter(
        r["backend"] for r in normalized
    )),
    "source_counts": dict(Counter(
        r["source"] for r in normalized
    )),
    "same_backend_pairs": 30,
    "cross_backend_pairs": 0,
    "same_backend_uncapped_pairs": sum(
        r["same_backend_and_uncapped"]
        for r in pairs
    ),
    "gpu_seconds_definition":
        "ALLOCATED_GPU_COUNT_TIMES_MEAN_OBSERVED_LATENCY",
    "memory_definition":
        "MAX_SAMPLED_PEAK_AMONG_ALLOCATED_GPUS",
    "sum_of_peaks_is_simultaneous_peak": False,
    "memory_is_minimum_required": False,
    "completion_throughput_is_useful_answer_throughput": False,
    "resource_measurement_equivalence_verified": False,
    "cross_backend_comparisons": "EXPLORATORY_ONLY",
    "same_backend_proves_full_protocol_equivalence": False,
    "resource_source_raw_remeasurement_performed": True,
    "monetary_cost_available": False,
    "energy_cost_available": False,
    "clinical_scores_modified": False,
    "canonical_modified": False,
    "authority_modified": False,
    "global_score_policy_approved": False,
    "activated": False
}

save("SUMMARY.json", summary)

names = list(outputs) + [
    "run.py",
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

show("FINAL_RESOURCE_SUMMARY", summary)

print("SOURCE_HASH_GATE=PASS")
print("RESOURCE_CONFIGS=40/40")
print("RESOURCE_PAIRS=30/30")
print("FIGURE3_PANELS_READY=4/4")
print("DEPLOYMENT_INPUT_READY=40/40")
print("STATISTICS_WRITES=11")
print("NEXT_SUBSTEP=FIX_3D_PARETO_AND_DEPLOYMENT")
print(f"OUTPUT={O}")
print("TERMINAL_AUTO_EXIT=DISABLED")

progress("5/5", "88%", "FIX_3C_COMPLETE")
