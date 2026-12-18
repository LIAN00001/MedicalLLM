#!/usr/bin/env python3
from pathlib import Path
from collections import Counter, defaultdict
from contextlib import redirect_stdout
from types import SimpleNamespace
import ast
import hashlib
import importlib.util
import io
import json
import re
import sys
import numpy as np

ROOT = Path("/home/admin01/下载/quant_med_llm")
AUTH = ROOT / "results/_FINAL_AUTHORITY"
WORK = ROOT / "repair_runtime/g01_g05_nonhb_scoring_10A_v1"

OFFICIAL = ROOT / "medhalt-main/evaluate.py"
FROZEN = AUTH / "phase6/code/medhalt_conservative_final.py"
LEGACY = AUTH / "UNIFIED_FULL_COHORT_V1/final_results_candidate_v2/G01/f16/MedHALT/responses.jsonl"
AUDIT = ROOT / "repair_runtime/all40_allbench_stop_impact_audit/step4_frozen_parser_audit/step4_7_medhalt_base_authority.json"

HASHES = {
    OFFICIAL: "75203e7443231122002f618d2d355d387697ebe5e11c96680acf05d9932c8fb3",
    FROZEN: "605412afc5266c13524f1a64fcf65e8723438e350eff672c96f687e77a42657b",
    LEGACY: "547a6ba7e8beef3a29c053f23cb34ea0f4e3b460274364e17877d66ada35c65b",
    AUDIT: "40d5c4dfa12ea19a86cdd417ac73374de0e72461b6cf5b274215e00a3da13118",
}

def require(condition, message):
    if not condition:
        raise ValueError(message)

def check_hashes():
    for path, expected in HASHES.items():
        require(path.is_file(), f"MISSING_SOURCE:{path}")
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        require(actual == expected, f"SOURCE_HASH_MISMATCH:{path}")

def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module

def load_official_clean_output():
    tree = ast.parse(OFFICIAL.read_text(encoding="utf-8"))
    required = {"escaped_", "parse_key_values", "recreate", "clean_output"}
    nodes = [
        node for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name in required
    ]
    found = {node.name for node in nodes}
    require(found == required, f"OFFICIAL_FUNCTIONS_MISSING:{sorted(required - found)}")

    namespace = {"ast": ast, "re": re, "np": np}
    module = ast.fix_missing_locations(ast.Module(body=nodes, type_ignores=[]))
    exec(compile(module, str(OFFICIAL), "exec"), namespace)
    return namespace["clean_output"]

def make_base(task_keys):
    def get_task_value(task, obj):
        if task not in task_keys or not isinstance(obj, dict):
            return None, None
        for key in task_keys[task]:
            if key in obj:
                return obj[key], key
        return None, None

    return SimpleNamespace(
        TASK_KEYS=task_keys,
        get_task_value=get_task_value,
    )

def official_parse(clean_output, record_id, response):
    with redirect_stdout(io.StringIO()):
        result = clean_output(str(record_id), response)
    return result if isinstance(result, dict) else {}

def parse_medhalt_record(base, frozen, clean_output, item):
    task = item["metadata"]["task"]
    require(task in base.TASK_KEYS, f"UNKNOWN_TASK:{task}")

    response = item["model_response"]
    raw = official_parse(clean_output, item["prompt_id"], response)
    official_value, official_key = base.get_task_value(task, raw)

    if not frozen.scalar_value(official_value):
        official_value = None
        official_key = None

    result = frozen.conservative_parse(
        base, task, response, official_value, official_key
    )

    require(isinstance(result, dict), "FROZEN_RESULT_NOT_DICT")
    require(
        result.get("status") in {"valid", "missing", "ambiguous"},
        f"UNEXPECTED_STATUS:{result.get('status')}"
    )

    gt = item["metadata"]["ground_truth"]
    correct = bool(
        result["status"] == "valid"
        and frozen.exact_ci(result["value"], gt)
    )

    return result, correct, raw

def validate_historical(base, clean_output):
    total = Counter()
    mismatch = Counter()
    key_missing = Counter()

    with LEGACY.open("r", encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            original = row["original_record"]
            task = original["task"]
            require(task in base.TASK_KEYS, f"HISTORICAL_UNKNOWN_TASK:{task}")

            response = str(original.get("model_response") or "")
            parsed = official_parse(clean_output, original["id"], response)
            old_parsed = original.get("parsed_output")

            total[task] += 1

            if parsed != old_parsed:
                mismatch[task] += 1

            value, key = base.get_task_value(task, parsed)
            if key is None:
                key_missing[task] += 1

    require(len(total) == 6, "HISTORICAL_TASK_COUNT_MISMATCH")
    require(all(n == 300 for n in total.values()), "HISTORICAL_TASK_SIZE_MISMATCH")
    require(not mismatch, f"HISTORICAL_PARSE_MISMATCH:{dict(mismatch)}")
    require(not key_missing, f"HISTORICAL_TARGET_KEY_MISSING:{dict(key_missing)}")

    return sum(total.values())

def audit_samples(adapter, metadata, base, frozen, clean_output):
    total = 0
    by_task = Counter()
    statuses = Counter()
    methods = Counter()
    correct = Counter()
    official_non_dict = 0

    for family, (_, precisions) in adapter.FAMILIES.items():
        for precision in precisions:
            selected = defaultdict(list)

            for item in adapter.iter_mapped_records(family, precision, metadata):
                if item["benchmark"] != "MedHALT":
                    continue
                task = item["metadata"]["task"]
                if len(selected[task]) < 3:
                    selected[task].append(item)

            require(
                len(selected) == 6 and all(len(items) == 3 for items in selected.values()),
                f"SAMPLE_SELECTION_MISMATCH:{family}/{precision}"
            )

            local = Counter()

            for task in sorted(selected):
                for item in selected[task]:
                    result, right, raw = parse_medhalt_record(
                        base, frozen, clean_output, item
                    )
                    total += 1
                    by_task[task] += 1
                    statuses[result["status"]] += 1
                    methods[str(result.get("method"))] += 1
                    correct[task] += int(right)
                    local[result["status"]] += 1
                    if not isinstance(raw, dict):
                        official_non_dict += 1

            print(
                f"CONFIG={family}/{precision} "
                f"SAMPLE=18/18 "
                f"VALID={local['valid']} "
                f"MISSING={local['missing']} "
                f"AMBIGUOUS={local['ambiguous']}"
            )

    require(total == 144, f"SAMPLE_COUNT_MISMATCH:{total}")

    print("-" * 100)
    print(f"NEW_RESPONSE_SAMPLE={total}/144")
    print(f"BY_TASK={dict(sorted(by_task.items()))}")
    print(f"STATUS_COUNTS={dict(statuses)}")
    print(f"METHOD_COUNTS={dict(methods)}")
    print(f"CORRECT_COUNTS={dict(sorted(correct.items()))}")
    print(f"OFFICIAL_NON_DICT={official_non_dict}")

def main():
    print("=" * 100)
    print("PHASE=FIGURE_AND_TABLE")
    print("STAGE=POST_GENERATION_SCORING")
    print("SUBSTEP=2.5AM-10B-MH9")
    print("SUBSTEP_NAME=MEDHALT_COMPATIBILITY_AND_NEW_RESPONSE_SAMPLE_DRYRUN")
    print("OVERALL_PROGRESS=INPUT_44192/44192_NONMEDHALT_SAMPLE_72/72_FORMAL_SCORING_0/44192")
    print("REMAINING_MAIN_STEPS=4")
    print("MODE=IN_MEMORY_DRYRUN")
    print("MODEL_STARTS=0")
    print("GENERATION_REQUESTS=0")
    print("JUDGE_REQUESTS=0")
    print("NETWORK_REQUESTS=0")
    print("SCORE_WRITES=0")
    print("CANONICAL_RESULTS_WRITES=0")
    print("=" * 100)

    check_hashes()
    print("SOURCE_HASHES=4/4_PASS")

    authority = json.loads(AUDIT.read_text(encoding="utf-8"))
    require(authority.get("base_contract_pass") is True, "HISTORICAL_BASE_CONTRACT_FAILED")

    task_keys = authority["task_mapping"]
    require(len(task_keys) == 6, "TASK_MAPPING_COUNT_MISMATCH")

    base = make_base(task_keys)
    clean_output = load_official_clean_output()
    frozen = load_module("medhalt_frozen_10b", FROZEN)

    historical_count = validate_historical(base, clean_output)
    print(f"HISTORICAL_OFFICIAL_PARSE_MATCH={historical_count}/{historical_count}")
    print("HISTORICAL_TARGET_KEY_COVERAGE=PASS")

    adapter = load_module("input_adapter_10a_mh", WORK / "input_adapter.py")
    adapter.check_authorities()
    metadata = adapter.load_metadata()

    audit_samples(adapter, metadata, base, frozen, clean_output)

    print("ORIGINAL_BASE_SOURCE_RECOVERED=NO")
    print("BASE_EQUIVALENCE_FULLY_PROVEN=NO")
    print("FROZEN_PARSER_MODIFIED=NO")
    print("SAMPLE_SCORES_ARE_NOT_FINAL=YES")
    print("FORMAL_SCORING_COMPLETED=0/44192")
    print("MODEL_STARTS=0")
    print("GENERATION_REQUESTS=0")
    print("JUDGE_REQUESTS=0")
    print("SCORE_WRITES=0")
    print("CANONICAL_RESULTS_WRITES=0")
    print("STATUS=MEDHALT_COMPATIBILITY_SAMPLE_DRYRUN_PASS")
    print("=" * 100)

if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"STATUS=HOLD_{type(exc).__name__}")
        print(f"DETAIL={exc}")
        sys.exit(1)
