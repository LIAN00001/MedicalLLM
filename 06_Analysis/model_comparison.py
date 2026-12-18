import csv
import json
import math
import hashlib
import itertools
import os

from pathlib import Path
from collections import defaultdict

import numpy as np

R = Path.cwd()
D = R / "ANOMALY_AUDIT_20261124"
S = D / "FIX_3A_STATISTICS_V1"
O = D / "FIX_3B_GROUP_COMPARISON_V1"

BENCHMARKS = [
    "HealthBench",
    "MedCalc",
    "MedHALT",
    "MedXpertQA",
    "SCT"
]

TASKS = BENCHMARKS + ["Macro"]

PRECISIONS = [
    "reference", "q8", "q4", "q2"
]

VARIANTS = [
    "recovery_inclusive",
    "g05_native_only",
    "g05_historical_recovery",
    "g04_targeted_protocol_zero"
]

MATCHES = [
    ("P1", "G01", "M01", "2B", "2B"),
    ("P2", "G02", "M02", "8B", "8B"),
    ("P3", "G03", "M03", "27B", "27B"),
    ("P4", "G04", "M04", "30B", "32B"),
    ("P5", "G05", "M05", "35B", "35B")
]

SEED = 42
BOOTSTRAP_N = 10000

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
        require(
            digest == expected,
            f"HASH_MISMATCH={p}"
        )

    bound[str(p)] = digest
    return p

def read_csv(p):
    with p.open(
        encoding="utf-8", newline=""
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
        k for row in rows for k in row
    ))

    with tmp.open(
        "w", encoding="utf-8", newline=""
    ) as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

    os.replace(tmp, p)

def progress(section, overall, status="RUNNING"):
    print("\n" + "=" * 105)
    print("PHASE=FIX-3")
    print("SUBSTEP=3B")
    print("SUBSTEP_NAME=GENERAL_MEDICAL_SIZE_MATCHED_COMPARISON")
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

progress("0/5", "84%")

require(
    not (O / "MANIFEST.json").exists(),
    "OUTPUT_MANIFEST_ALREADY_EXISTS"
)

print("[1/5] BIND_FIX_3A_AUTHORITY")

manifest_path = bind(S / "MANIFEST.json")
manifest = json.loads(manifest_path.read_text())

summary = manifest["summary"]

require(
    summary["records"] == 260960
    and summary["cells"] == 200
    and summary["pairs"] == 150
    and summary["model_configs"] == 40,
    "SOURCE_COHORT_GATE"
)

for name, digest in manifest["output_sha256"].items():
    bind(S / name, digest)

cell_rows = read_csv(
    S / "BENCHMARK_SCORES_200.csv"
)

model_rows = read_csv(
    S / "MODEL_MACRO_SCORES_40.csv"
)

cells = {
    (r["config"], r["benchmark"]): r
    for r in cell_rows
}

models = {
    r["config"]: r
    for r in model_rows
}

require(
    len(cell_rows) == len(cells) == 200,
    "CELL_COUNT"
)

require(
    len(model_rows) == len(models) == 40,
    "MODEL_COUNT"
)

def config(family, precision):
    if precision == "reference":
        precision = (
            "f16" if family in {"G01", "M01"}
            else "bf16"
        )

    return f"{family}/{precision}"

def score(family, precision, task, variant):
    c = config(family, precision)

    if task == "Macro":
        value = float(
            models[c][variant + "_macro_pct"]
        )

        expected = math.fsum(
            float(cells[c, b][variant + "_pct"])
            for b in BENCHMARKS
        ) / 5

        require(
            abs(value-expected) < 1e-9,
            f"MACRO_MISMATCH={c}/{variant}"
        )

    else:
        value = float(
            cells[c, task][variant + "_pct"]
        )

    require(
        math.isfinite(value) and 0 <= value <= 100,
        f"SCORE_RANGE={c}/{task}"
    )

    return value

def ratio(current, reference):
    return (
        100*current/reference
        if reference != 0 else None
    )

print("SOURCE_HASH_GATE=PASS")
print("INPUT_MODELS=40")
print("INPUT_CELLS=200")
print("SECTION_PROGRESS=1/5")

print("\n[2/5] BUILD_SIZE_MATCHED_COMPARISONS")

all_rows = []

for variant in VARIANTS:
    for pid, g, m, gs, ms in MATCHES:

        for precision in PRECISIONS:
            for task in TASKS:

                gv = score(
                    g, precision, task, variant
                )

                mv = score(
                    m, precision, task, variant
                )

                gb = score(
                    g, "reference", task, variant
                )

                mb = score(
                    m, "reference", task, variant
                )

                gr = ratio(gv, gb)
                mr = ratio(mv, mb)

                all_rows.append({
                    "variant": variant,
                    "pair_id": pid,
                    "general_family": g,
                    "medical_family": m,
                    "general_size": gs,
                    "medical_size": ms,
                    "precision": precision,
                    "benchmark": task,
                    "general_config": config(g, precision),
                    "medical_config": config(m, precision),
                    "general_score_pct": gv,
                    "medical_score_pct": mv,
                    "medical_minus_general_pp": mv-gv,
                    "general_reference_pct": gb,
                    "medical_reference_pct": mb,
                    "general_retention_pct": gr,
                    "medical_retention_pct": mr,
                    "retention_difference_pp": (
                        mr-gr
                        if mr is not None and gr is not None
                        else None
                    ),
                    "general_quantization_delta_pp": gv-gb,
                    "medical_quantization_delta_pp": mv-mb,
                    "quantization_delta_difference_pp": (
                        (mv-mb)-(gv-gb)
                    )
                })

require(len(all_rows) == 480, "TOTAL_VARIANT_ROWS")

primary = [
    r for r in all_rows
    if r["variant"] == "recovery_inclusive"
]

require(len(primary) == 120, "PRIMARY_ROWS")

print("SIZE_MATCHED_PAIRS=5")
print("PRIMARY_COMPARISON_ROWS=120")
print("ALL_VARIANT_ROWS=480")
print("SECTION_PROGRESS=2/5")

print("\n[3/5] GROUP_SUMMARIES_AND_EXPLORATORY_TESTS")

def mean(values):
    return (
        math.fsum(values)/len(values)
        if values else None
    )

def paired_summary(rows, gf, mf):
    complete = [
        r for r in rows
        if r[gf] is not None and r[mf] is not None
    ]

    differences = [
        r[mf]-r[gf]
        for r in complete
    ]

    return {
        "available_pairs": len(complete),
        "missing_pairs": len(rows)-len(complete),
        "general_mean": mean([
            r[gf] for r in complete
        ]),
        "medical_mean": mean([
            r[mf] for r in complete
        ]),
        "medical_minus_general_mean_pp": mean(differences),
        "medical_higher_pairs": sum(
            d > 1e-10 for d in differences
        ),
        "medical_lower_pairs": sum(
            d < -1e-10 for d in differences
        ),
        "tied_pairs": sum(
            abs(d) <= 1e-10 for d in differences
        )
    }

METRICS = {
    "absolute_score": (
        "general_score_pct",
        "medical_score_pct"
    ),
    "retention": (
        "general_retention_pct",
        "medical_retention_pct"
    ),
    "quantization_delta": (
        "general_quantization_delta_pp",
        "medical_quantization_delta_pp"
    )
}

grouped = defaultdict(list)

for row in primary:
    grouped[
        row["precision"], row["benchmark"]
    ].append(row)

require(len(grouped) == 24, "GROUP_CELL_COUNT")

group_summary = []
macro_tests = []

for (precision, task), rows in sorted(grouped.items()):

    require(len(rows) == 5, "SIZE_PAIR_COUNT")

    for metric, (gf, mf) in METRICS.items():

        if precision == "reference" and metric != "absolute_score":
            continue

        stats = paired_summary(rows, gf, mf)

        item = {
            "precision": precision,
            "benchmark": task,
            "metric": metric,
            **stats
        }

        group_summary.append(item)

        if task != "Macro":
            continue

        differences = np.array([
            r[mf]-r[gf]
            for r in rows
            if r[gf] is not None and r[mf] is not None
        ], dtype=float)

        n = len(differences)

        require(n == 5, "MACRO_PAIR_COUNT")

        rng = np.random.default_rng(
            np.random.SeedSequence([
                SEED, len(macro_tests)
            ])
        )

        indices = rng.integers(
            0, n, size=(BOOTSTRAP_N, n)
        )

        bs = np.mean(
            differences[indices],
            axis=1
        )

        ci = np.quantile(bs, [0.025, 0.975])

        observed = abs(float(np.mean(differences)))

        null = [
            abs(float(np.mean(
                differences*np.asarray(signs)
            )))
            for signs in itertools.product(
                [-1, 1], repeat=n
            )
        ]

        p = sum(
            v >= observed-1e-12 for v in null
        ) / len(null)

        macro_tests.append({
            **item,
            "ci95_low_pp": float(ci[0]),
            "ci95_high_pp": float(ci[1]),
            "bootstrap_draws": BOOTSTRAP_N,
            "exact_sign_flip_permutations": len(null),
            "p_raw": p,
            "exploratory": True
        })

require(len(group_summary) == 60, "GROUP_SUMMARY_COUNT")
require(len(macro_tests) == 10, "MACRO_TEST_COUNT")

order = sorted(
    range(len(macro_tests)),
    key=lambda i: macro_tests[i]["p_raw"]
)

running = 0.0

for rank, idx in enumerate(order):

    adjusted = min(
        1.0,
        (len(order)-rank)*macro_tests[idx]["p_raw"]
    )

    running = max(running, adjusted)

    macro_tests[idx]["p_holm_10"] = running

for row in macro_tests:
    show("MACRO_GROUP_RESULT", row)

print("GROUP_SUMMARY_ROWS=60")
print("MACRO_EXPLORATORY_TESTS=10")
print("SECTION_PROGRESS=3/5")

print("\n[4/5] PROTOCOL_AND_MODEL_PAIR_SENSITIVITY")

sensitivity = []

for variant in VARIANTS:

    for precision in PRECISIONS:

        rows = [
            r for r in all_rows
            if r["variant"] == variant
            and r["precision"] == precision
            and r["benchmark"] == "Macro"
        ]

        require(len(rows) == 5, "SENSITIVITY_PAIR_COUNT")

        for metric, (gf, mf) in METRICS.items():

            if precision == "reference" and metric != "absolute_score":
                continue

            sensitivity.append({
                "variant": variant,
                "precision": precision,
                "metric": metric,
                **paired_summary(rows, gf, mf)
            })

require(len(sensitivity) == 40, "SENSITIVITY_ROWS")

leave_one_out = []

for row in macro_tests:

    precision = row["precision"]
    metric = row["metric"]

    gf, mf = METRICS[metric]

    rows = grouped[precision, "Macro"]

    for pid, _, _, _, _ in MATCHES:

        subset = [
            r for r in rows
            if r["pair_id"] != pid
        ]

        leave_one_out.append({
            "precision": precision,
            "metric": metric,
            "excluded_pair": pid,
            **paired_summary(subset, gf, mf)
        })

require(len(leave_one_out) == 50, "LOO_COUNT")

for precision in ("q8", "q4", "q2"):

    rows = [
        r for r in macro_tests
        if r["precision"] == precision
        and r["metric"] == "retention"
    ]

    require(len(rows) == 1, "RETENTION_RESULT_COUNT")

    show("RETENTION_GROUP_COMPARISON", rows[0])

print("PROTOCOL_SENSITIVITY_ROWS=40")
print("LEAVE_ONE_PAIR_OUT_ROWS=50")
print("SECTION_PROGRESS=4/5")

print("\n[5/5] SAVE_FIGURE_2_SOURCE_DATA")

for path, digest in bound.items():
    require(
        sha(path) == digest,
        f"SOURCE_CHANGED={path}"
    )

figure2_a = [
    r for r in primary
    if r["benchmark"] == "Macro"
]

figure2_b = [
    r for r in figure2_a
    if r["precision"] != "reference"
]

figure2_c = [
    r for r in group_summary
    if r["metric"] == "retention"
]

require(len(figure2_a) == 20, "FIGURE2_A_COUNT")
require(len(figure2_b) == 15, "FIGURE2_B_COUNT")
require(len(figure2_c) == 18, "FIGURE2_C_COUNT")

outputs = {
    "MATCHED_MODEL_COMPARISONS_120.csv": primary,
    "ALL_PROTOCOL_VARIANT_COMPARISONS_480.csv": all_rows,
    "GENERAL_MEDICAL_GROUP_SUMMARY_60.csv": group_summary,
    "MACRO_PAIRED_EXPLORATORY_TESTS_10.csv": macro_tests,
    "GROUP_PROTOCOL_SENSITIVITY_40.csv": sensitivity,
    "LEAVE_ONE_PAIR_OUT_50.csv": leave_one_out,
    "FIGURE2_A_ABSOLUTE_MACRO.csv": figure2_a,
    "FIGURE2_B_RETENTION_TRAJECTORIES.csv": figure2_b,
    "FIGURE2_C_RETENTION_DIFFERENCES.csv": figure2_c
}

for name, rows in outputs.items():
    write_csv(name, rows)

final_summary = {
    "matched_pairs": 5,
    "model_configs": 40,
    "primary_rows": 120,
    "variant_rows": 480,
    "group_summary_rows": 60,
    "macro_exploratory_tests": 10,
    "bootstrap_draws": BOOTSTRAP_N,
    "random_seed": SEED,
    "statistical_unit": "SIZE_MATCHED_MODEL_PAIR",
    "exact_sign_flip": True,
    "model_pairs_randomly_sampled": False,
    "parameter_size_matching_approximate": True,
    "causal_effect_of_medical_specialization_identified": False,
    "undefined_retention_policy": "COMPLETE_MATCHED_PAIRS_ONLY",
    "global_score_policy_approved": False,
    "canonical_modified": False,
    "authority_modified": False,
    "activated": False
}

save("SUMMARY.json", final_summary)

names = list(outputs) + [
    "run.py", "SUMMARY.json"
]

save("MANIFEST.json", {
    "input_sha256": bound,
    "output_sha256": {
        name: sha(O / name)
        for name in names
    },
    "summary": final_summary
})

show("FINAL_GROUP_SUMMARY", final_summary)

print("SOURCE_HASH_GATE=PASS")
print("NEXT_SUBSTEP=FIX_3C_RESOURCE_COST_ANALYSIS")
print(f"OUTPUT={O}")
print("TERMINAL_AUTO_EXIT=DISABLED")

progress(
    "5/5",
    "86%",
    "FIX_3B_COMPLETE"
)
