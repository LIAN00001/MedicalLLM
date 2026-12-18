import csv
import json
import math
import os
import hashlib

from pathlib import Path
from collections import Counter, defaultdict

import numpy as np
from scipy.stats import binomtest

R = Path.cwd()
D = R / "ANOMALY_AUDIT_20261124"
S = D / "CTRL_4_NR4_FINAL_V1"
O = D / "FIX_3A_STATISTICS_V1"

BOOTSTRAP_N = 1000
PERMUTATION_N = 9999
SEED = 42
BATCH = 64

BENCHMARKS = {
    "HealthBench": 1000,
    "MedCalc": 1100,
    "MedHALT": 1800,
    "MedXpertQA": 2450,
    "SCT": 174
}

BINARY = {
    "MedCalc", "MedHALT", "MedXpertQA"
}

VARIANTS = [
    "recovery_inclusive",
    "g05_native_only",
    "g05_historical_recovery",
    "g04_targeted_protocol_zero"
]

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

def read(p):
    return json.loads(
        Path(p).read_text(encoding="utf-8")
    )

def jsonl(p):
    with Path(p).open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def json_default(value):
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(
        f"Unsupported JSON type: {type(value).__name__}"
    )

def show(name, obj):
    print(
        name + "=" + json.dumps(
            obj,
            ensure_ascii=False,
            allow_nan=False, default=json_default
        ),
        flush=True
    )

def save(name, obj):
    p = O / name
    tmp = p.with_suffix(p.suffix + ".tmp")

    tmp.write_text(
        json.dumps(
            obj,
            ensure_ascii=False,
            indent=2,
            allow_nan=False, default=json_default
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
    print("\n" + "=" * 110)
    print("PHASE=FIX-3")
    print("SUBSTEP=3A")
    print("SUBSTEP_NAME=PAIRED_CLINICAL_PERFORMANCE_STATISTICS")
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
    print("=" * 110, flush=True)

def aggregate(x, benchmark, axis=None):
    value = np.mean(x, axis=axis)

    if benchmark == "HealthBench":
        value = np.clip(value, 0.0, 1.0)

    return value

def pct(x, benchmark):
    return float(100 * aggregate(x, benchmark))

def valid_scores(values, benchmark):
    if not np.all(np.isfinite(values)):
        return False

    if benchmark == "HealthBench":
        return True

    if benchmark in BINARY:
        return bool(np.all(
            (values == 0) | (values == 1)
        ))

    return bool(np.all(
        (values >= 0) & (values <= 1)
    ))

def ratio(q, b):
    return float(100*q/b) if b != 0 else None

progress("0/5", "80%")

require(
    not (O / "MANIFEST.json").exists(),
    "STATISTICS_MANIFEST_ALREADY_EXISTS"
)

print("[1/5] BIND_FINAL_CANDIDATE")

manifest_path = bind(S / "MANIFEST.json")
manifest = read(manifest_path)

require(
    manifest["records"] == 260960
    and manifest["cells"] == 200
    and manifest["pairs"] == 150,
    "FINAL_COHORT_GATE"
)

for name, digest in manifest["output_sha256"].items():
    bind(S / name, digest)

policy_path = bind(
    S / "FINAL_REASONING_ANALYSIS_POLICY.json"
)

reasoning_policy = read(policy_path)

require(
    reasoning_policy["source_manifest_sha256"]
    == sha(manifest_path),
    "REASONING_POLICY_SOURCE_GATE"
)

require(
    reasoning_policy["unknown_as_native_user_approved"]
    is True,
    "REASONING_POLICY_APPROVAL_GATE"
)

for name, digest in reasoning_policy["output_sha256"].items():
    bind(S / name, digest)

require(
    reasoning_policy["total_records"] == 260960,
    "REASONING_POLICY_COUNT"
)

print("SOURCE_HASH_GATE=PASS")
print("REASONING_POLICY_GATE=PASS")
print("SOURCE_RECORDS=260960")

print("\n[2/5] LOAD_ALL_QUESTION_SCORES")

cells = defaultdict(dict)
mode_counts = Counter()
count = 0

for row in jsonl(
    S / "FINAL_CANDIDATE_SCORES_260960.jsonl"
):
    config = row["config"]
    benchmark = row["benchmark"]
    rid = str(row["question_id"])

    ck = config, benchmark

    require(
        benchmark in BENCHMARKS,
        f"UNKNOWN_BENCHMARK={benchmark}"
    )

    require(
        rid not in cells[ck],
        f"DUPLICATE_QUESTION={ck}:{rid}"
    )

    values = np.array([
        row["score_variants"][v]
        for v in VARIANTS
    ], dtype=np.float64)

    require(
        valid_scores(values, benchmark),
        f"INVALID_SCORE={ck}:{rid}"
    )

    require(
        values[0] == float(row["candidate_score"]),
        f"MAIN_SCORE_CONFLICT={ck}:{rid}"
    )

    cells[ck][rid] = values

    mode_counts[
        row["reasoning_mode_estimate"]
    ] += 1

    count += 1

    if count % 50000 == 0:
        print(f"LOAD_PROGRESS={count}/260960", flush=True)

require(count == 260960, "RECORD_COUNT")
require(len(cells) == 200, "CELL_COUNT")

require(
    mode_counts == {
        "UNKNOWN": 229184,
        "NATIVE": 28225,
        "OFF": 3551
    },
    "REASONING_COUNTS"
)

for (config, benchmark), rows in cells.items():
    require(
        len(rows) == BENCHMARKS[benchmark],
        f"CELL_SIZE={config}/{benchmark}"
    )

print("LOAD_PROGRESS=260960/260960")
print("CELL_COUNT_GATE=200/200")

reference_cells = {}

with (S / "FINAL_CANDIDATE_CELLS_200.csv").open(
    encoding="utf-8", newline=""
) as f:
    for row in csv.DictReader(f):
        ck = row["config"], row["benchmark"]

        require(
            ck not in reference_cells,
            f"DUPLICATE_REFERENCE_CELL={ck}"
        )

        reference_cells[ck] = row

require(set(reference_cells) == set(cells), "CELL_COHORT")

cell_results = []
cell_index = {}

for ck, records in sorted(cells.items()):
    config, benchmark = ck

    values = np.stack(list(records.values()))

    item = {
        "config": config,
        "benchmark": benchmark,
        "n": len(values)
    }

    for j, variant in enumerate(VARIANTS):
        field = variant + "_pct"
        item[field] = pct(values[:, j], benchmark)

        require(
            abs(
                item[field]
                - float(reference_cells[ck][field])
            ) < 1e-9,
            f"CELL_RECALCULATION_CONFLICT={ck}:{variant}"
        )

    item["negative_item_scores"] = int(
        np.sum(values[:, 0] < 0)
    )

    item["main_score_pct"] = item[
        "recovery_inclusive_pct"
    ]

    cell_results.append(item)
    cell_index[ck] = item

print("INDEPENDENT_CELL_SCORE_GATE=200/200")
print("SECTION_PROGRESS=2/5")

print("\n[3/5] PAIRED_STATISTICAL_ANALYSIS")

def paired_bootstrap(b, q, benchmark, rng):
    n = len(b)
    draws = []

    if benchmark in BINARY:
        transitions = np.array([
            np.sum((b == 0) & (q == 0)),
            np.sum((b == 0) & (q == 1)),
            np.sum((b == 1) & (q == 0)),
            np.sum((b == 1) & (q == 1))
        ], dtype=np.float64)

        samples = rng.multinomial(
            n,
            transitions/n,
            size=BOOTSTRAP_N
        )

        bs = (samples[:, 2] + samples[:, 3])/n
        qs = (samples[:, 1] + samples[:, 3])/n

        delta = qs-bs
        valid = bs != 0
        retention = 100*qs[valid]/bs[valid]

    else:
        b_samples = []
        q_samples = []

        for start in range(0, BOOTSTRAP_N, BATCH):
            size = min(BATCH, BOOTSTRAP_N-start)

            idx = rng.integers(
                0, n, size=(size, n)
            )

            b_samples.extend(
                aggregate(b[idx], benchmark, axis=1)
            )

            q_samples.extend(
                aggregate(q[idx], benchmark, axis=1)
            )

        bs = np.asarray(b_samples)
        qs = np.asarray(q_samples)

        delta = qs-bs
        valid = bs != 0
        retention = 100*qs[valid]/bs[valid]

    delta_ci = np.quantile(
        100*delta, [0.025, 0.975]
    )

    retention_ci = (
        np.quantile(retention, [0.025, 0.975])
        if len(retention) == BOOTSTRAP_N
        else None
    )

    return {
        "delta_ci95_low_pp": float(delta_ci[0]),
        "delta_ci95_high_pp": float(delta_ci[1]),
        "retention_ci95_low_pct": (
            float(retention_ci[0])
            if retention_ci is not None else None
        ),
        "retention_ci95_high_pct": (
            float(retention_ci[1])
            if retention_ci is not None else None
        ),
        "retention_bootstrap_valid_draws": int(
            len(retention)
        )
    }

def paired_test(b, q, benchmark, rng):
    if benchmark in BINARY:
        wins = int(np.sum(q > b))
        losses = int(np.sum(q < b))

        p = (
            float(binomtest(
                wins,
                wins+losses,
                p=0.5,
                alternative="two-sided"
            ).pvalue)
            if wins+losses else 1.0
        )

        return "EXACT_MCNEMAR", p

    n = len(b)
    difference = q-b

    midpoint = float(np.mean((q+b)/2))

    observed = abs(float(
        aggregate(q, benchmark)
        - aggregate(b, benchmark)
    ))

    if observed == 0:
        return "PAIRED_RANDOMIZATION", 1.0

    exceed = 0

    for start in range(0, PERMUTATION_N, BATCH):
        size = min(BATCH, PERMUTATION_N-start)

        signs = rng.integers(
            0, 2, size=(size, n), dtype=np.int8
        )*2-1

        half_delta = (
            signs @ difference
        )/(2*n)

        perm_b = midpoint-half_delta
        perm_q = midpoint+half_delta

        if benchmark == "HealthBench":
            perm_b = np.clip(perm_b, 0, 1)
            perm_q = np.clip(perm_q, 0, 1)

        statistic = np.abs(perm_q-perm_b)

        exceed += int(np.sum(
            statistic >= observed-1e-12
        ))

    p = (exceed+1)/(PERMUTATION_N+1)

    return "PAIRED_RANDOMIZATION", float(p)

families = sorted({
    c.split("/")[0] for c, b in cells
})

require(len(families) == 10, "FAMILY_COUNT")

reference_pairs = {}

with (S / "FINAL_CANDIDATE_PAIRS_150.csv").open(
    encoding="utf-8", newline=""
) as f:
    for row in csv.DictReader(f):
        pk = row["quantized"], row["benchmark"]

        require(
            pk not in reference_pairs,
            f"DUPLICATE_REFERENCE_PAIR={pk}"
        )

        reference_pairs[pk] = row

require(len(reference_pairs) == 150, "REFERENCE_PAIR_COUNT")

pairs = []
sensitivity = []

for family in families:
    ref_precision = (
        "f16" if family in {"G01", "M01"}
        else "bf16"
    )

    ref = f"{family}/{ref_precision}"

    for precision in ("q8", "q4", "q2"):
        config = f"{family}/{precision}"

        for benchmark in BENCHMARKS:
            b_rows = cells[ref, benchmark]
            q_rows = cells[config, benchmark]

            require(
                set(b_rows) == set(q_rows),
                f"PAIR_IDENTITY={config}/{benchmark}"
            )

            ids = sorted(b_rows)

            b_all = np.stack([
                b_rows[rid] for rid in ids
            ])

            q_all = np.stack([
                q_rows[rid] for rid in ids
            ])

            b = b_all[:, 0]
            q = q_all[:, 0]

            bp = pct(b, benchmark)
            qp = pct(q, benchmark)

            rng = np.random.default_rng(
                np.random.SeedSequence([
                    SEED, len(pairs)
                ])
            )

            ci = paired_bootstrap(
                b, q, benchmark, rng
            )

            test, p = paired_test(
                b, q, benchmark, rng
            )

            item = {
                "family": family,
                "reference": ref,
                "quantized": config,
                "precision": precision,
                "benchmark": benchmark,
                "n": len(ids),
                "reference_pct": bp,
                "quantized_pct": qp,
                "delta_pp": qp-bp,
                "retention_pct": ratio(qp, bp),
                "item_wins": int(np.sum(q > b)),
                "item_losses": int(np.sum(q < b)),
                "item_ties": int(np.sum(q == b)),
                **ci,
                "test": test,
                "p_raw": p
            }

            pairs.append(item)

            variant_item = {
                "family": family,
                "reference": ref,
                "quantized": config,
                "benchmark": benchmark,
                "n": len(ids)
            }

            for j, variant in enumerate(VARIANTS):
                vb = pct(b_all[:, j], benchmark)
                vq = pct(q_all[:, j], benchmark)

                delta = vq-vb

                field = variant + "_delta_pp"

                require(
                    abs(
                        delta - float(
                            reference_pairs[
                                config, benchmark
                            ][field]
                        )
                    ) < 1e-9,
                    f"PAIR_RECALCULATION={config}/{benchmark}/{variant}"
                )

                variant_item[variant + "_reference_pct"] = vb
                variant_item[variant + "_quantized_pct"] = vq
                variant_item[field] = delta
                variant_item[variant + "_retention_pct"] = ratio(
                    vq, vb
                )

            sensitivity.append(variant_item)

            print(
                f"PAIR_PROGRESS={len(pairs)}/150"
                f" | {config}/{benchmark}"
                f" | DELTA_PP={qp-bp:+.4f}"
                f" | RETENTION={item['retention_pct']}"
                f" | P={p:.6g}",
                flush=True
            )

require(len(pairs) == 150, "PAIR_COUNT")

print("PAIR_IDENTITY_GATE=150/150")
print("PAIR_RECALCULATION_GATE=150/150")

order = sorted(
    range(len(pairs)),
    key=lambda i: pairs[i]["p_raw"]
)

running = 0.0
m = len(pairs)

for rank, i in enumerate(order):
    adjusted = min(
        1.0, (m-rank)*pairs[i]["p_raw"]
    )

    running = max(running, adjusted)

    pairs[i]["p_holm_global_150"] = running

    pairs[i]["significant_holm_0_05"] = (
        running < 0.05
    )

    pairs[i]["significant_direction"] = (
        "INCREASE"
        if running < 0.05 and pairs[i]["delta_pp"] > 0
        else "DECREASE"
        if running < 0.05 and pairs[i]["delta_pp"] < 0
        else "NOT_SIGNIFICANT"
    )

print("HOLM_CORRECTION=150/150")
print("SECTION_PROGRESS=3/5")

print("\n[4/5] MACRO_AND_RETENTION_SUMMARY")

model_rows = []

configs = sorted({
    config for config, benchmark in cells
})

require(len(configs) == 40, "CONFIG_COUNT")

for config in configs:
    family, precision = config.split("/")

    ref_precision = (
        "f16" if family in {"G01", "M01"}
        else "bf16"
    )

    ref = f"{family}/{ref_precision}"

    item = {
        "family": family,
        "config": config,
        "precision": precision,
        "model_group": (
            "General" if family.startswith("G")
            else "Medical"
        ),
        "reference": ref
    }

    for benchmark in BENCHMARKS:
        item[benchmark + "_pct"] = cell_index[
            config, benchmark
        ]["main_score_pct"]

    for variant in VARIANTS:
        scores = [
            cell_index[config, b][variant + "_pct"]
            for b in BENCHMARKS
        ]

        ref_scores = [
            cell_index[ref, b][variant + "_pct"]
            for b in BENCHMARKS
        ]

        macro = math.fsum(scores)/5
        ref_macro = math.fsum(ref_scores)/5

        item[variant + "_macro_pct"] = macro

        item[variant + "_macro_delta_pp"] = (
            macro-ref_macro
        )

        item[variant + "_macro_retention_pct"] = ratio(
            macro, ref_macro
        )

    item["macro_pct"] = item[
        "recovery_inclusive_macro_pct"
    ]

    item["macro_retention_pct"] = item[
        "recovery_inclusive_macro_retention_pct"
    ]

    item["mean_task_retention_pct"] = None

    if precision in {"q8", "q4", "q2"}:
        task_ratios = [
            r["retention_pct"]
            for r in pairs
            if r["quantized"] == config
        ]

        if (
            len(task_ratios) == 5
            and all(x is not None for x in task_ratios)
        ):
            item["mean_task_retention_pct"] = (
                math.fsum(task_ratios)/5
            )

    model_rows.append(item)

model_rows.sort(
    key=lambda r: r["macro_pct"],
    reverse=True
)

for rank, row in enumerate(model_rows, 1):
    row["macro_rank"] = rank

precision_summary = []

for precision in ("reference", "q8", "q4", "q2"):
    rows = [
        row for row in model_rows
        if (
            row["config"] == row["reference"]
            if precision == "reference"
            else row["precision"] == precision
        )
    ]

    require(len(rows) == 10, "PRECISION_GROUP_COUNT")

    scores = [r["macro_pct"] for r in rows]

    retentions = [
        r["macro_retention_pct"]
        for r in rows
        if r["macro_retention_pct"] is not None
    ]

    item = {
        "precision": precision,
        "models": len(rows),
        "mean_macro_pct": float(np.mean(scores)),
        "median_macro_pct": float(np.median(scores)),
        "mean_model_macro_retention_pct": (
            float(np.mean(retentions))
            if retentions else None
        )
    }

    precision_summary.append(item)
    show("PRECISION_SUMMARY", item)

sensitivity_summary = []

for variant in VARIANTS[1:]:
    differences = [
        r[variant + "_delta_pp"]
        - r["recovery_inclusive_delta_pp"]
        for r in sensitivity
    ]

    item = {
        "variant": variant,
        "affected_pairs": sum(
            abs(x) > 1e-10 for x in differences
        ),
        "max_absolute_pair_change_pp": max(
            abs(x) for x in differences
        ),
        "direction_changes": sum(
            np.sign(r[variant + "_delta_pp"])
            != np.sign(r["recovery_inclusive_delta_pp"])
            for r in sensitivity
        )
    }

    sensitivity_summary.append(item)
    show("SENSITIVITY_SUMMARY", item)

print("MODEL_SUMMARY=40/40")
print("SECTION_PROGRESS=4/5")

print("\n[5/5] FINAL_VALIDATION_AND_EXPORT")

summary = {
    "records": count,
    "cells": len(cell_results),
    "pairs": len(pairs),
    "model_configs": len(model_rows),
    "bootstrap_draws_per_pair": BOOTSTRAP_N,
    "randomization_draws": PERMUTATION_N,
    "seed": SEED,
    "holm_family_size": 150,
    "significance_counts": dict(Counter(
        r["significant_direction"] for r in pairs
    )),
    "raw_positive_pairs": sum(
        r["delta_pp"] > 0 for r in pairs
    ),
    "raw_negative_pairs": sum(
        r["delta_pp"] < 0 for r in pairs
    ),
    "equal_score_pairs": sum(
        r["delta_pp"] == 0 for r in pairs
    ),
    "undefined_retention_pairs": sum(
        r["retention_pct"] is None for r in pairs
    ),
    "precision_summary": precision_summary,
    "sensitivity_summary": sensitivity_summary,
    "primary_candidate": VARIANTS[0],
    "global_score_policy_approved": False,
    "reasoning_classification_approved": True,
    "macro_equal_benchmark_weight": True,
    "canonical_modified": False,
    "authority_modified": False,
    "activated": False
}

for path, digest in bound.items():
    require(
        sha(path) == digest,
        f"INPUT_CHANGED={path}"
    )

write_csv(
    "BENCHMARK_SCORES_200.csv",
    cell_results
)

write_csv(
    "PAIRED_STATISTICS_150.csv",
    pairs
)

write_csv(
    "MODEL_MACRO_SCORES_40.csv",
    model_rows
)

write_csv(
    "PRECISION_SUMMARY_4.csv",
    precision_summary
)

write_csv(
    "PROTOCOL_SENSITIVITY_PAIRS_150.csv",
    sensitivity
)

write_csv(
    "PROTOCOL_SENSITIVITY_SUMMARY.csv",
    sensitivity_summary
)

save("SUMMARY.json", summary)

outputs = [
    "run.py",
    "run_r1.py",
    "BENCHMARK_SCORES_200.csv",
    "PAIRED_STATISTICS_150.csv",
    "MODEL_MACRO_SCORES_40.csv",
    "PRECISION_SUMMARY_4.csv",
    "PROTOCOL_SENSITIVITY_PAIRS_150.csv",
    "PROTOCOL_SENSITIVITY_SUMMARY.csv",
    "SUMMARY.json"
]

save("MANIFEST.json", {
    "input_sha256": bound,
    "output_sha256": {
        name: sha(O / name) for name in outputs
    },
    "summary": summary
})

show("FINAL_STATISTICS_SUMMARY", summary)

for row in model_rows[:10]:
    show("TOP_MACRO_MODEL", {
        "rank": row["macro_rank"],
        "config": row["config"],
        "macro_pct": row["macro_pct"],
        "macro_retention_pct":
            row["macro_retention_pct"]
    })

print("SOURCE_HASH_GATE=PASS")
print("STATISTICS_WRITES=8")
print("GLOBAL_SCORE_POLICY_APPROVED=NO")
print("NEXT_SUBSTEP=FIX_3B_GENERAL_MEDICAL_COMPARISON")
print(f"OUTPUT={O}")
print("TERMINAL_AUTO_EXIT=DISABLED")

progress(
    "5/5",
    "84%_CANDIDATE_STATISTICS_READY",
    "FIX_3A_COMPLETE"
)
