import json
import csv
import math
import hashlib
import os

from pathlib import Path
from collections import Counter, defaultdict

R = Path.cwd()
D = R / "ANOMALY_AUDIT_20261124"

O = D / "CTRL_4_NR4_FINAL_V1"
V = D / "CTRL_4C_V2_RECORD_ASSEMBLY"
N = D / "CTRL_4F_NR3_SCORING_V1"
G = D / "CTRL_4F_NR2_REPLAY_V1"
I = D / "CTRL_4_NR4A_REASONING_INVENTORY_HqRnKK"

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

def bind(p, digest=None):
    p = Path(p).resolve()

    require(p.is_file(), f"MISSING={p}")

    actual = sha(p)

    if digest is not None:
        require(actual == digest, f"HASH_MISMATCH={p}")

    bound[str(p)] = actual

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

def key(r):
    return (
        r["config"],
        r["benchmark"],
        str(r["question_id"])
    )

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
    temp = p.with_suffix(p.suffix + ".tmp")

    temp.write_text(
        json.dumps(
            value,
            ensure_ascii=False,
            indent=2,
            allow_nan=False
        ),
        encoding="utf-8"
    )

    os.replace(temp, p)

def bound_output(folder, name):
    manifest = read(bind(folder / "MANIFEST.json"))

    return bind(
        folder / name,
        manifest["output_sha256"][name]
    )

def indexed(path, expected):
    result = {}

    for row in jsonl(path):
        k = key(row)

        require(k not in result, f"DUPLICATE={k}")
        result[k] = row

    require(
        len(result) == expected,
        f"ROW_COUNT={path}"
    )

    return result

def write_csv(name, rows):
    require(bool(rows), f"EMPTY_CSV={name}")

    p = O / name
    temp = p.with_suffix(p.suffix + ".tmp")

    with temp.open(
        "w", encoding="utf-8", newline=""
    ) as f:
        writer = csv.DictWriter(
            f, fieldnames=list(rows[0])
        )

        writer.writeheader()
        writer.writerows(rows)

    os.replace(temp, p)

def valid_score(score, benchmark):
    if not math.isfinite(score):
        return False

    if benchmark == "HealthBench":
        return True

    if benchmark in {
        "MedCalc", "MedHALT", "MedXpertQA"
    }:
        return score in (0, 1)

    return benchmark == "SCT" and 0 <= score <= 1

def aggregate(values, benchmark):
    value = math.fsum(values) / len(values)

    if benchmark == "HealthBench":
        value = max(0.0, min(1.0, value))

    return 100 * value

print("=" * 110)
print("PHASE=CTRL-4")
print("SUBSTEP=NR4-FINAL-R1")
print("SUBSTEP_NAME=HEALTHBENCH_SIGNED_SCORE_SAFE_ASSEMBLY")
print("OVERALL_PROGRESS=79.5%->80%")
print("SECTION_PROGRESS=0/5")
print("MODE=STAGING_ONLY")
print("TARGET_RECORDS=260960")
print("MODEL_STARTS=0")
print("GENERATION_REQUESTS=0")
print("JUDGE_REQUESTS=0")
print("PARSER_EXECUTIONS=0")
print("CANONICAL_RESULTS_WRITES=0")
print("AUTHORITY_WRITES=0")
print("=" * 110)

require(
    not (O / "MANIFEST.json").exists(),
    "FINAL_MANIFEST_ALREADY_EXISTS"
)

print("\n[1/5] BIND_VALIDATED_INPUTS")

base_path = bound_output(
    V, "V2_VALIDATED_CANDIDATE_SCORES_260960.jsonl"
)

nr_path = bound_output(
    N, "G05_NR3_UNIFORM_SCORES_137.jsonl"
)

raw_path = bound_output(
    G, "G05_NONREASONING_RAW_137.jsonl"
)

loop_path = bound_output(
    N, "MEDCALC_LENGTH_LOOP_AUDIT_10.jsonl"
)

inventory_path = bound_output(
    I, "REASONING_PROTOCOL_RECORDS_260960.jsonl"
)

g04_path = bind(
    D / "FIX_02D4/G04_EXACT_CORRECTION_VALUES_20.jsonl",
    "a113f57b5491571e89ba896b94ca0f77f8e0f31fb3278cb96cf7620bdaf0e97f"
)

nr = indexed(nr_path, 137)
raw = indexed(raw_path, 137)
loop = indexed(loop_path, 10)
g04 = indexed(g04_path, 20)

require(set(nr) == set(raw), "NR_RAW_COHORT")

require(
    set(loop) == {
        k for k, r in nr.items()
        if r["finish_reason"] == "length"
    },
    "LOOP_COHORT"
)

require(
    sum(r["new_uniform_score"] for r in nr.values()) == 28,
    "NR_NEW_CORRECT"
)

require(
    sum(
        r["historical_recovery_score"]
        for r in nr.values()
    ) == 27,
    "NR_HISTORICAL_CORRECT"
)

for k, row in nr.items():
    text = raw[k]["model_response"]

    digest = hashlib.sha256(
        text.encode("utf-8")
    ).hexdigest()

    require(
        digest == row["response_sha256"]
        == raw[k]["response_sha256"],
        f"NR_RESPONSE_HASH={k}"
    )

    require(
        row["request_sha256"]
        == raw[k]["native_request_sha256"],
        f"NR_REQUEST_HASH={k}"
    )

    require(
        row["new_uniform_score"] in (0, 1)
        and row["native_score"] == 0
        and row["valid"] is True,
        f"NR_SCORE_GATE={k}"
    )

    require(
        raw[k]["nonreasoning_observed"] is True
        and raw[k]["server_reasoning"] == "off"
        and raw[k]["template_enable_thinking"] is False,
        f"NR_MODE_GATE={k}"
    )

for k, row in loop.items():
    require(
        row["response_sha256"]
        == nr[k]["response_sha256"]
        and nr[k]["new_uniform_score"] == 0,
        f"LOOP_SCORE_GATE={k}"
    )

print("G05_SCORE_BINDING=137/137")
print("G04_REVIEW_BINDING=20/20")
print("LOOP_BINDING=10/10")
print("SECTION_PROGRESS=1/5")

print("\n[2/5] LOAD_REASONING_INVENTORY")

modes = {}

for row in jsonl(inventory_path):
    k = key(row)

    require(k not in modes, f"MODE_DUPLICATE={k}")

    modes[k] = row["candidate_score_mode_estimate"]

require(len(modes) == 260960, "MODE_COUNT")

show("INHERITED_MODE_ESTIMATES", dict(
    Counter(modes.values())
))

require(
    sum(
        k[0].startswith("G04/") and mode == "OFF"
        for k, mode in modes.items()
    ) == 3414,
    "G04_OFF_COUNT"
)

print("REASONING_INVENTORY=260960/260960")
print("SECTION_PROGRESS=2/5")

print("\n[3/5] ASSEMBLE_SIGNED_SCORE_SAFE_RECORDS")

denominators = {
    "HealthBench": 1000,
    "MedCalc": 1100,
    "MedHALT": 1800,
    "MedXpertQA": 2450,
    "SCT": 174
}

variants = [
    "recovery_inclusive",
    "g05_native_only",
    "g05_historical_recovery",
    "g04_targeted_protocol_zero"
]

strict_g04_keys = {
    k for k, r in g04.items()
    if r["candidate_protocol_status"]
    == "PROTOCOL_INVALID_PREVIEW_NOT_ACTIVATED"
}

require(len(strict_g04_keys) == 19, "G04_STRICT_COUNT")

cells = defaultdict(dict)
changes = []
g04_review = []
mode_counts = Counter()
mode_cell_counts = Counter()
seen = set()
hb_scores = []
hb_unchanged = 0

output = O / "FINAL_CANDIDATE_SCORES_260960.jsonl"
temp_output = output.with_suffix(".jsonl.tmp")

with temp_output.open("w", encoding="utf-8") as f:

    for i, row in enumerate(jsonl(base_path), 1):
        k = key(row)
        config, bench, rid = k

        require(k not in seen, f"DUPLICATE_BASE={k}")
        require(k in modes, f"MISSING_MODE={k}")

        seen.add(k)

        old = float(row["candidate_score"])

        require(
            valid_score(old, bench),
            f"INVALID_SCORE={k}:{old}"
        )

        result = dict(row)
        current = old
        historical = old
        mode = modes[k]

        result["pre_nr3_candidate_score"] = old

        if k in nr:
            evidence = nr[k]

            require(
                old == 0,
                f"NR_BASELINE_NOT_ZERO={k}"
            )

            current = evidence["new_uniform_score"]
            historical = evidence["historical_recovery_score"]
            mode = "OFF"

            result["pre_nr3_score_source"] = row.get(
                "score_source"
            )

            result["score_source"] = (
                "G05_NR3_UNIFORM_NONREASONING"
            )

            result["nr3_score_source"] = {
                "file": str(nr_path),
                "sha256": bound[str(nr_path)],
                "response_sha256":
                    evidence["response_sha256"],
                "request_sha256":
                    evidence["request_sha256"],
                "protocol":
                    "FIXED_8192_NONREASONING"
            }

            result["selected_response_source_candidate"] = {
                "file": str(raw_path),
                "sha256": bound[str(raw_path)],
                "response_sha256":
                    evidence["response_sha256"]
            }

            result["nr3_finish_reason"] = (
                evidence["finish_reason"]
            )

            if k in loop:
                result["loop_screening_category"] = (
                    loop[k]["loop_screening_category"]
                )

        strict_g04 = (
            0 if k in strict_g04_keys else current
        )

        if k in g04:
            g04_review.append({
                "config": config,
                "benchmark": bench,
                "question_id": rid,
                "content_score": current,
                "targeted_protocol_zero_variant":
                    strict_g04,
                "evidence": g04[k],
                "activated": False
            })

        scores = (
            current, old, historical, strict_g04
        )

        require(
            all(valid_score(float(v), bench) for v in scores),
            f"VARIANT_SCORE_GATE={k}"
        )

        if bench == "HealthBench":
            require(
                all(v == old for v in scores),
                f"HEALTHBENCH_SCORE_CHANGED={k}"
            )

            hb_scores.append(old)
            hb_unchanged += 1

        result["candidate_score"] = current

        result["score_variants"] = dict(
            zip(variants, scores)
        )

        result["reasoning_mode_estimate"] = mode

        result["reasoning_mode_evidence_grade"] = (
            "NR3_REQUEST_AND_OUTPUT_BOUND"
            if k in nr
            else "INHERITED_NR4A_INVENTORY_ESTIMATE"
        )

        result["policy_approved"] = False
        result["activated"] = False
        result["publication_ready"] = False

        cells[config, bench][rid] = scores

        mode_counts[config, mode] += 1
        mode_cell_counts[config, bench, mode] += 1

        if current != old:
            changes.append({
                "config": config,
                "benchmark": bench,
                "question_id": rid,
                "previous_score": old,
                "candidate_score": current
            })

        f.write(json.dumps(
            result,
            ensure_ascii=False,
            allow_nan=False
        ) + "\n")

        if i % 50000 == 0 or i == 260960:
            print(
                f"ASSEMBLY_PROGRESS={i}/260960",
                flush=True
            )

require(len(seen) == 260960, "BASE_COUNT")
require(seen == set(modes), "MODE_COHORT")
require(set(nr) <= seen, "NR_BASE_COHORT")
require(set(g04) <= seen, "G04_BASE_COHORT")
require(len(g04_review) == 20, "G04_REVIEW_COUNT")

require(
    len(changes) == 28
    and all(
        x["previous_score"] == 0
        and x["candidate_score"] == 1
        for x in changes
    ),
    "FINAL_SCORE_CHANGE_GATE"
)

require(
    sum(
        r["content_score"]
        - r["targeted_protocol_zero_variant"]
        for r in g04_review
    ) == 2,
    "G04_VARIANT_GATE"
)

require(hb_unchanged == 40000, "HB_COUNT")

hb_audit = {
    "records": len(hb_scores),
    "negative_scores": sum(v < 0 for v in hb_scores),
    "zero_scores": sum(v == 0 for v in hb_scores),
    "positive_scores": sum(v > 0 for v in hb_scores),
    "minimum": min(hb_scores),
    "maximum": max(hb_scores),
    "scores_changed": 0,
    "individual_score_clipping": False,
    "aggregation": "CLIP_MEAN_AFTER_AGGREGATION"
}

show("HEALTHBENCH_SIGNED_SCORE_AUDIT", hb_audit)

print("HEALTHBENCH_UNCHANGED=40000/40000")
print("G05_RECOVERY_SELECTIONS=137/137")
print("G05_ZERO_TO_ONE=28")
print("G05_ONE_TO_ZERO=0")
print("SECTION_PROGRESS=3/5")

print("\n[4/5] RECOMPUTE_CELLS_AND_PAIRS")

require(len(cells) == 200, "CELL_COUNT")

cell_results = {}

for (config, bench), records in sorted(cells.items()):
    n = denominators[bench]

    require(
        len(records) == n,
        f"CELL_COUNT={config}/{bench}"
    )

    values = list(records.values())

    item = {
        "config": config,
        "benchmark": bench,
        "n": n
    }

    for j, variant in enumerate(variants):
        item[variant + "_pct"] = aggregate(
            [r[j] for r in values],
            bench
        )

    item["delta_vs_native_pp"] = (
        item["recovery_inclusive_pct"]
        - item["g05_native_only_pct"]
    )

    item["delta_vs_historical_pp"] = (
        item["recovery_inclusive_pct"]
        - item["g05_historical_recovery_pct"]
    )

    item["healthbench_raw_mean_pct"] = (
        100 * math.fsum(r[0] for r in values) / n
        if bench == "HealthBench" else None
    )

    cell_results[config, bench] = item

hb_cells = [
    r for (config, bench), r in cell_results.items()
    if bench == "HealthBench"
]

require(len(hb_cells) == 40, "HB_CELL_COUNT")

require(
    all(
        len({
            r[v + "_pct"] for v in variants
        }) == 1
        for r in hb_cells
    ),
    "HB_CELL_SCORE_CHANGED"
)

hb_audit["unchanged_cells"] = 40

print("HEALTHBENCH_CELL_GATE=40/40_PASS")

pairs = []

families = sorted({
    c.split("/")[0] for c, b in cells
})

require(len(families) == 10, "FAMILY_COUNT")

for family in families:
    ref_precision = (
        "f16" if family in {"G01", "M01"}
        else "bf16"
    )

    ref = f"{family}/{ref_precision}"

    for precision in ("q8", "q4", "q2"):
        config = f"{family}/{precision}"

        for bench in denominators:
            b = cell_results[ref, bench]
            q = cell_results[config, bench]

            require(
                set(cells[ref, bench])
                == set(cells[config, bench]),
                f"PAIR_IDENTITY_GATE={config}/{bench}"
            )

            item = {
                "family": family,
                "reference": ref,
                "quantized": config,
                "benchmark": bench,
                "n": denominators[bench]
            }

            for variant in variants:
                field = variant + "_pct"

                item[variant + "_delta_pp"] = (
                    q[field] - b[field]
                )

                item[variant + "_retention_pct"] = (
                    100 * q[field] / b[field]
                    if b[field] != 0 else None
                )

            pairs.append(item)

require(len(pairs) == 150, "PAIR_COUNT")

print("CELL_GATE=200/200_PASS")
print("PAIR_IDENTITY_GATE=150/150_PASS")
print("SECTION_PROGRESS=4/5")

print("\n[5/5] FINAL_HASH_GATE_AND_SAVE")

for path, digest in bound.items():
    require(
        sha(path) == digest,
        f"INPUT_CHANGED={path}"
    )

os.replace(temp_output, output)

write_csv(
    "FINAL_CANDIDATE_CELLS_200.csv",
    list(cell_results.values())
)

write_csv(
    "FINAL_CANDIDATE_PAIRS_150.csv",
    pairs
)

write_csv(
    "REASONING_MODE_ESTIMATES.csv",
    [
        {
            "config": c,
            "mode_estimate": m,
            "records": n
        }
        for (c, m), n in sorted(mode_counts.items())
    ]
)

write_csv(
    "REASONING_MODE_ESTIMATES_BY_CELL.csv",
    [
        {
            "config": c,
            "benchmark": b,
            "mode_estimate": m,
            "records": n
        }
        for (c, b, m), n in sorted(mode_cell_counts.items())
    ]
)

save("HEALTHBENCH_SIGNED_SCORE_AUDIT.json", hb_audit)
save("G05_NR3_SCORE_CHANGES_28.json", changes)
save("G04_TARGETED_POLICY_REVIEW_20.json", g04_review)

policy = {
    "main_candidate":
        "RECOVERY_INCLUSIVE_CONTENT_SCORING",
    "healthbench_policy":
        "PRESERVE_SIGNED_ITEM_SCORES_CLIP_CELL_MEAN",
    "healthbench_score_changes": 0,
    "g05_recovery_records": 137,
    "g05_new_correct": 28,
    "g05_historical_correct": 27,
    "g05_native_correct": 0,
    "g05_length_records": 10,
    "g05_length_correct": 0,
    "g04_off_declarations": 3414,
    "g04_targeted_protocol_review": 20,
    "g04_targeted_zero_variant": 19,
    "g04_targeted_zero_variant_score_changes": 2,
    "historical_protocol_equivalence_proven": False,
    "historical_reasoning_estimates_are_not_verified_effective_modes": True,
    "medcalc_full_strict_policy_available": False,
    "historical_token_budget_differences_present": True,
    "additional_generation_planned": 0,
    "policy_approved": False,
    "activated": False,
    "publication_ready": False
}

save("FINAL_POLICY_CANDIDATE.json", policy)

outputs = [
    "run_r1.py",
    "FINAL_CANDIDATE_SCORES_260960.jsonl",
    "FINAL_CANDIDATE_CELLS_200.csv",
    "FINAL_CANDIDATE_PAIRS_150.csv",
    "REASONING_MODE_ESTIMATES.csv",
    "REASONING_MODE_ESTIMATES_BY_CELL.csv",
    "HEALTHBENCH_SIGNED_SCORE_AUDIT.json",
    "G05_NR3_SCORE_CHANGES_28.json",
    "G04_TARGETED_POLICY_REVIEW_20.json",
    "FINAL_POLICY_CANDIDATE.json"
]

save("MANIFEST.json", {
    "records": 260960,
    "cells": 200,
    "pairs": 150,
    "input_sha256": bound,
    "output_sha256": {
        name: sha(O / name)
        for name in outputs
    },
    "policy": policy,
    "canonical_modified": False,
    "authority_modified": False,
    "activated": False
})

for (config, bench), item in sorted(cell_results.items()):
    if config.startswith(("G04/", "G05/")):
        show("FINAL_CELL", item)

final_modes = Counter()

for (config, mode), n in mode_counts.items():
    final_modes[mode] += n

show("FINAL_REASONING_MODE_ESTIMATES", dict(final_modes))

print("\n" + "=" * 110)
print("PHASE=CTRL-4")
print("SUBSTEP=NR4-FINAL-R1")
print("SECTION_PROGRESS=5/5")
print("OVERALL_PROGRESS=80%_CANDIDATE_READY")
print("FINAL_CANDIDATE_RECORDS=260960/260960")
print("FINAL_CANDIDATE_CELLS=200/200")
print("FINAL_CANDIDATE_PAIRS=150/150")
print("HEALTHBENCH_UNCHANGED_RECORDS=40000/40000")
print("HEALTHBENCH_UNCHANGED_CELLS=40/40")
print("HEALTHBENCH_INDIVIDUAL_CLIPPING=NO")
print("G05_RECOVERY_SELECTED_CANDIDATE=137/137")
print("G05_SCORE_CHANGES=28")
print("MODEL_STARTS=0")
print("GENERATION_REQUESTS=0")
print("JUDGE_REQUESTS=0")
print("PARSER_EXECUTIONS=0")
print("STAGING_SCORE_WRITES=260960")
print("CANONICAL_RESULTS_WRITES=0")
print("AUTHORITY_WRITES=0")
print("SOURCE_HASH_GATE=PASS")
print("FINAL_POLICY_APPROVED=NO")
print("STATUS=FINAL_CANDIDATE_READY_FOR_APPROVAL")
print("NEXT=FIX_3_STATISTICAL_ANALYSIS_AFTER_APPROVAL")
print("REMAINING_MAIN_STEPS=3_AFTER_APPROVAL")
print(f"OUTPUT={O}")
print("TERMINAL_AUTO_EXIT=DISABLED")
print("=" * 110)
