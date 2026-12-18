#!/usr/bin/env python3

from pathlib import Path
from collections import Counter, defaultdict
from datetime import datetime
import ast
import hashlib
import importlib.util
import json
import re

ROOT = Path("/home/admin01/下载/quant_med_llm")
REPAIR = ROOT / "repair_runtime_20260910"
BASE_SCRIPT = REPAIR / "audit_medhalt_official_vs_uniform.py"


def load_base():
    spec = importlib.util.spec_from_file_location(
        "medhalt_base",
        BASE_SCRIPT,
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def scalar_value(value):
    return (
        value is not None
        and not isinstance(value, (dict, list, tuple, set))
    )


def exact_ci(value, ground_truth):
    if value is None:
        return False

    return (
        str(value).lower()
        ==
        str(ground_truth).lower()
    )


def task_value_scalar(base, task, obj):
    value, key = base.get_task_value(task, obj)

    if not scalar_value(value):
        return None, None

    return value, key


def parse_whole_dict(text):
    s = text.strip()

    try:
        obj = json.loads(s)
        if isinstance(obj, dict):
            return obj, "whole_json"
    except Exception:
        pass

    try:
        obj = ast.literal_eval(s)
        if isinstance(obj, dict):
            return obj, "whole_python_literal"
    except Exception:
        pass

    return None, None


def terminal_fenced_candidate(base, task, response):
    matches = list(
        re.finditer(
            r"```(?:json|python)?\s*(.*?)```",
            response,
            flags=re.IGNORECASE | re.DOTALL,
        )
    )

    if not matches:
        return None

    match = matches[-1]

    if response[match.end():].strip():
        return None

    block = match.group(1).strip()

    obj, method = parse_whole_dict(block)

    if obj is None:
        return None

    value, key = task_value_scalar(
        base,
        task,
        obj,
    )

    if value is None:
        return None

    return {
        "value": value,
        "key": key,
        "method": f"terminal_fenced:{method}",
        "position": match.start(),
    }


def terminal_json_candidate(base, task, response):
    decoder = json.JSONDecoder()
    text = response
    candidates = []

    for start, char in enumerate(text):
        if char != "{":
            continue

        try:
            obj, length = decoder.raw_decode(
                text[start:]
            )
        except Exception:
            continue

        if not isinstance(obj, dict):
            continue

        end = start + length
        tail = text[end:].strip()

        if tail not in {"", "```"}:
            continue

        value, key = task_value_scalar(
            base,
            task,
            obj,
        )

        if value is None:
            continue

        candidates.append({
            "value": value,
            "key": key,
            "method": "terminal_json",
            "position": start,
        })

    if not candidates:
        return None

    return candidates[-1]


def leading_malformed_candidate(base, task, response):
    s = response.lstrip()

    if not s.startswith("{"):
        return None

    # Only recover a quoted scalar field from a dict-like response
    # that begins at the start of model output.
    matches = []

    for key in base.TASK_KEYS[task]:
        pattern = re.compile(
            rf"""
            ["']?
            {re.escape(key)}
            ["']?
            \s*:\s*
            (?P<quote>["'])
            (?P<value>.*?)
            (?P=quote)
            """,
            flags=re.IGNORECASE | re.DOTALL | re.VERBOSE,
        )

        m = pattern.search(s)

        if not m:
            continue

        value = m.group("value")

        # Reject empty scalar recoveries.
        if not str(value).strip():
            continue

        # PubMed-link tasks must recover an actual HTTP(S) URL.
        if (
            task in {
                "IR_abstract2pubmedlink",
                "IR_title2pubmedlink",
            }
            and not re.match(
                r"^https?://",
                str(value).strip(),
                flags=re.IGNORECASE,
            )
        ):
            continue

        # Reject obviously nested/object-like captures.
        if "{" in value or "}" in value:
            continue

        matches.append({
            "value": value,
            "key": key,
            "method": "leading_malformed_dict",
            "position": m.start(),
        })

    if not matches:
        return None

    semantics = {
        str(x["value"]).casefold()
        for x in matches
    }

    if len(semantics) != 1:
        return {
            "status": "ambiguous",
            "candidates": matches,
        }

    return matches[0]


def conservative_parse(
    base,
    task,
    response,
    official_value,
    official_key,
):
    if official_value is not None:
        return {
            "status": "valid",
            "value": official_value,
            "key": official_key,
            "method": "official",
        }

    candidates = []

    obj, method = parse_whole_dict(response)

    if obj is not None:
        value, key = task_value_scalar(
            base,
            task,
            obj,
        )

        if value is not None:
            candidates.append({
                "value": value,
                "key": key,
                "method": method,
                "position": 0,
            })

    fenced = terminal_fenced_candidate(
        base,
        task,
        response,
    )

    if fenced is not None:
        candidates.append(fenced)

    terminal = terminal_json_candidate(
        base,
        task,
        response,
    )

    if terminal is not None:
        candidates.append(terminal)

    leading = leading_malformed_candidate(
        base,
        task,
        response,
    )

    if (
        isinstance(leading, dict)
        and leading.get("status") == "ambiguous"
    ):
        return {
            "status": "ambiguous",
            "value": None,
            "method": "leading_conflict",
            "candidates": leading["candidates"],
        }

    if leading is not None:
        candidates.append(leading)

    unique = {}

    for candidate in candidates:
        value = candidate.get("value")

        if not scalar_value(value):
            continue

        sem = str(value).casefold()

        if sem not in unique:
            unique[sem] = candidate

    if not unique:
        return {
            "status": "missing",
            "value": None,
            "method": "none",
        }

    if len(unique) > 1:
        return {
            "status": "ambiguous",
            "value": None,
            "method": "structured_conflict",
            "candidates": list(unique.values()),
        }

    chosen = next(iter(unique.values()))

    return {
        "status": "valid",
        "value": chosen["value"],
        "key": chosen["key"],
        "method": chosen["method"],
    }


def sha256(path):
    h = hashlib.sha256()

    with path.open("rb") as f:
        for chunk in iter(
            lambda: f.read(1024 * 1024),
            b"",
        ):
            h.update(chunk)

    return h.hexdigest()


def main():
    base = load_base()
    official = base.load_official()
    files = base.discover_files()

    hashes_before = {
        str(path): sha256(path)
        for _, _, _, path in files
    }

    counts = Counter()
    by_task = defaultdict(Counter)
    methods = Counter()
    runs = set()

    special = []

    for model, precision, task, path in files:
        run = f"{model}/{precision}"
        runs.add(run)

        with path.open(
            "r",
            encoding="utf-8",
            errors="replace",
        ) as f:
            for line_number, line in enumerate(f, 1):
                if not line.strip():
                    continue

                try:
                    row = json.loads(line)
                except Exception:
                    counts["BAD_JSON"] += 1
                    continue

                counts["TOTAL"] += 1
                by_task[task]["TOTAL"] += 1

                response = str(
                    row.get("model_response", "")
                    or ""
                )

                record_id = str(
                    row.get("id", line_number)
                )

                gt = row.get(
                    "ground_truth",
                    "",
                )

                official_dict = base.official_parse(
                    official,
                    record_id,
                    response,
                )

                official_value, official_key = (
                    base.get_task_value(
                        task,
                        official_dict,
                    )
                )

                if not scalar_value(official_value):
                    official_value = None
                    official_key = None

                if official_value is not None:
                    counts["OFFICIAL_VALID"] += 1
                    by_task[task]["OFFICIAL_VALID"] += 1

                    if exact_ci(
                        official_value,
                        gt,
                    ):
                        counts["OFFICIAL_CORRECT"] += 1
                        by_task[task]["OFFICIAL_CORRECT"] += 1

                result = conservative_parse(
                    base,
                    task,
                    response,
                    official_value,
                    official_key,
                )

                methods[result["method"]] += 1

                if result["status"] == "valid":
                    counts["FINAL_VALID"] += 1
                    by_task[task]["FINAL_VALID"] += 1

                    if exact_ci(
                        result["value"],
                        gt,
                    ):
                        counts["FINAL_CORRECT"] += 1
                        by_task[task]["FINAL_CORRECT"] += 1

                    if official_value is None:
                        counts["FALLBACK_RECOVERED"] += 1
                        by_task[task][
                            "FALLBACK_RECOVERED"
                        ] += 1

                        special.append({
                            "kind": "RECOVERED",
                            "run": run,
                            "task": task,
                            "id": record_id,
                            "method": result["method"],
                            "value": result["value"],
                            "correct": exact_ci(
                                result["value"],
                                gt,
                            ),
                            "model_response": response,
                        })

                elif result["status"] == "ambiguous":
                    counts["FINAL_AMBIGUOUS"] += 1
                    by_task[task]["FINAL_AMBIGUOUS"] += 1

                    special.append({
                        "kind": "AMBIGUOUS",
                        "run": run,
                        "task": task,
                        "id": record_id,
                        "method": result["method"],
                        "candidates": result.get(
                            "candidates",
                            [],
                        ),
                        "model_response": response,
                    })

                else:
                    counts["FINAL_MISSING"] += 1
                    by_task[task]["FINAL_MISSING"] += 1

    hashes_after = {
        str(path): sha256(path)
        for _, _, _, path in files
    }

    stamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S"
    )

    out = REPAIR / (
        f"medhalt_conservative_final_audit_{stamp}"
    )

    out.mkdir(
        parents=True,
        exist_ok=False,
    )

    with (
        out / "special_cases.jsonl"
    ).open("w", encoding="utf-8") as f:
        for row in special:
            f.write(
                json.dumps(
                    row,
                    ensure_ascii=False,
                )
                + "\n"
            )

    summary = {
        "files": len(files),
        "runs": len(runs),
        "counts": dict(counts),
        "methods": dict(methods),
        "by_task": {
            task: dict(by_task[task])
            for task in base.TASK_FILES
        },
        "source_sha_gate": (
            hashes_before == hashes_after
        ),
        "ground_truth_used_for_extraction": False,
        "ground_truth_used_for_posthoc_scoring": True,
        "judge_used": False,
        "canonical_modified": False,
    }

    (
        out / "summary.json"
    ).write_text(
        json.dumps(
            summary,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    print("=" * 110)
    print("MEDHALT CONSERVATIVE FINAL PARSER AUDIT")
    print("=" * 110)

    print(f"FILES={len(files)}")
    print(f"RUNS={len(runs)}")
    print(f"TOTAL={counts['TOTAL']}")
    print(f"BAD_JSON={counts['BAD_JSON']}")

    print()
    print(f"OFFICIAL_VALID={counts['OFFICIAL_VALID']}")
    print(f"OFFICIAL_CORRECT={counts['OFFICIAL_CORRECT']}")

    print()
    print(f"FINAL_VALID={counts['FINAL_VALID']}")
    print(f"FINAL_MISSING={counts['FINAL_MISSING']}")
    print(f"FINAL_AMBIGUOUS={counts['FINAL_AMBIGUOUS']}")
    print(f"FALLBACK_RECOVERED={counts['FALLBACK_RECOVERED']}")
    print(f"FINAL_CORRECT={counts['FINAL_CORRECT']}")

    print()
    print("BY_TASK=")

    for task in base.TASK_FILES:
        c = by_task[task]

        print(
            f"{task:28s} "
            f"N={c['TOTAL']:5d} "
            f"OFF={c['OFFICIAL_VALID']:5d} "
            f"FINAL={c['FINAL_VALID']:5d} "
            f"REC={c['FALLBACK_RECOVERED']:4d} "
            f"AMB={c['FINAL_AMBIGUOUS']:3d} "
            f"COR={c['FINAL_CORRECT']:5d}"
        )

    print()
    print(
        "METHOD_COUNTS="
        + json.dumps(
            dict(methods),
            sort_keys=True,
        )
    )

    print()
    print(
        f"FILE_GATE={'PASS' if len(files) == 240 else 'FAIL'}"
    )
    print(
        f"RUN_GATE={'PASS' if len(runs) == 40 else 'FAIL'}"
    )
    print(
        f"TOTAL_GATE={'PASS' if counts['TOTAL'] == 54939 else 'FAIL'}"
    )
    print(
        "SOURCE_SHA_GATE="
        + (
            "PASS"
            if hashes_before == hashes_after
            else "FAIL"
        )
    )

    print("GROUND_TRUTH_USED_FOR_EXTRACTION=NO")
    print("JUDGE_USED=NO")
    print("CANONICAL_MODIFIED=NO")

    print()
    print(f"OUTPUT={out}")
    print(
        f"SPECIAL_CASES="
        f"{out / 'special_cases.jsonl'}"
    )


if __name__ == "__main__":
    main()
