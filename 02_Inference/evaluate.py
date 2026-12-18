#!/usr/bin/env python3
"""
evaluate.py
=====================
Unified LLM Medical Benchmark Evaluation Script via LM Studio.

Evaluates a model loaded in LM Studio across 5 medical benchmarks:
  1. HealthBench-Hard  (1,000) - raw answer recording, scoring deferred to GPT judge
  2. MedCalc-Bench     (1,100) - medical calculation with tolerance-based scoring
  3. Med-HALT          (~1,800 sampled) - hallucination detection with exact-match scoring
  4. MedXpertQA-Text   (2,450) - expert-level MCQ with letter matching
  5. SCT Public        (174)   - clinical reasoning with SCT distribution scoring

Usage:
  python evaluate.py --model "model-name"
  python evaluate.py --model "model-name" --benchmarks 1 2 3 4 5
  python evaluate.py --model "model-name" --benchmarks 2 --max-samples 100
"""

import os
import sys
import json
import re
import math
import time
import ast
import random
import argparse
import datetime
import traceback
from collections import defaultdict
from urllib.parse import urlparse, parse_qs

import numpy as np
import pandas as pd
import requests
from tqdm import tqdm

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))


# ======================================================================
# Configuration
# ======================================================================
class Config:
    LM_STUDIO_URL = "http://localhost:1234/v1/chat/completions"
    MODEL_NAME = "medix-r1-8b"
    OUTPUT_DIR = os.path.join(SCRIPT_DIR, "evaluation_results")
    RUN_NAME = None
    QUANT_LEVEL = None
    MODEL_PATH = None
    EVAL_MODE = "full"
    BF16_CORRECT_DIR = None
    MAX_RETRIES = 5
    RETRY_DELAY = 5
    TIMEOUT = 300
    MEDHALT_SAMPLES_PER_TASK = 50
    RANDOM_SEED = 42


def _is_valid_response(text):
    if not text or not isinstance(text, str):
        return False
    if text.startswith("API_ERROR:"):
        return False
    stripped = text.strip()
    if len(stripped) == 0:
        return False
    if stripped.lower() in ("", "null", "none", "undefined", "error"):
        return False
    if _is_repetition_loop(text):
        print("  [WARN] Detected repetition loop in response; saving it as model output.")
    return True


def _is_repetition_loop(text):
    if len(text) < 100:
        return False
    sentences = re.split(r'[.!?]\s*', text)
    phrases = [s.strip() for s in sentences if len(s.strip()) > 20]
    if len(phrases) < 4:
        return False
    from collections import Counter
    counts = Counter(phrases)
    max_count = counts.most_common(1)[0][1] if counts else 0
    if max_count >= 5:
        return True
    short_phrases = [s.strip() for s in sentences if len(s.strip()) > 10]
    counts2 = Counter(short_phrases)
    if counts2:
        mc = counts2.most_common(1)[0][1]
        if mc >= 8:
            return True
    return False


# ======================================================================
# LM Studio API Client
# ======================================================================
def _messages_to_alpaca_prompt(messages):
    system_parts = []
    non_system_messages = []

    for message in messages:
        if not isinstance(message, dict):
            continue

        role = str(message.get("role", "user")).strip().lower()
        content = message.get("content", "")

        if not isinstance(content, str):
            content = "" if content is None else str(content)

        content = content.strip()
        if not content:
            continue

        if role == "system":
            system_parts.append(content)
        else:
            non_system_messages.append((role, content))

    instruction_parts = []

    if system_parts:
        instruction_parts.append("\n\n".join(system_parts))

    if len(non_system_messages) == 1 and non_system_messages[0][0] == "user":
        instruction_parts.append(non_system_messages[0][1])
    else:
        dialogue_parts = []
        for role, content in non_system_messages:
            if role == "assistant":
                label = "Assistant"
            elif role == "user":
                label = "User"
            else:
                label = role.capitalize()
            dialogue_parts.append(f"{label}: {content}")

        if dialogue_parts:
            instruction_parts.append("\n\n".join(dialogue_parts))

    instruction = "\n\n".join(instruction_parts).strip()

    return (
        "Below is an instruction that describes a task. "
        "Write a response that appropriately completes the request.\n\n"
        f"### Instruction:\n{instruction}\n\n"
        "### Response:\n"
    )


def call_lm_studio(messages, temperature=0.7, max_tokens=4096, stop=None):
    normalized_url = Config.LM_STUDIO_URL.rstrip("/")
    use_text_completion = (
        normalized_url.endswith("/completions")
        and "/chat/completions" not in normalized_url
    )

    requested_stop = list(stop or [])

    if "m02_llama-3-physician-8b-instruct" in str(Config.MODEL_NAME).lower():
        m02_stop_sequences = [
            "\n\nQuestion:",
            "\nQuestion:",
            "\n\nQ&A:",
            "\nQ&A:",
            "\n\nStudent asked:",
            "\nStudent asked:",
            "\n\nTeacher's response:",
            "\nTeacher's response:",
            "\n\nHuman:",
            "\nHuman:",
            "\n\nAI:",
            "\nAI:",
            "\n\nPatient:",
            "\nPatient:",
            "\n\nDoctor:",
            "\nDoctor:",
            "\n\n### Instruction:",
            "\n### Instruction:",
            "\n\n### Response:",
            "\n### Response:",
            '\n\nMachine:',
            '\nMachine:',
        ]
        for item in m02_stop_sequences:
            if item not in requested_stop:
                requested_stop.append(item)


    if use_text_completion:
        completion_stop = [
            "### Instruction:",
            "### Response:",
            "<|end_of_text|>",
            "<|eot_id|>",
        ]

        merged_stop = []
        for item in requested_stop + completion_stop:
            if item and item not in merged_stop:
                merged_stop.append(item)

        payload = {
            "model": Config.MODEL_NAME,
            "prompt": _messages_to_alpaca_prompt(messages),
            "temperature": temperature,
            "max_tokens": max_tokens,
            "repeat_penalty": 1.15,
            "frequency_penalty": 0.3,
            "stop": merged_stop,
        }
    else:
        payload = {
            "model": Config.MODEL_NAME,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "repeat_penalty": 1.15,
            "frequency_penalty": 0.3,
            "stop": requested_stop,
        }

    for attempt in range(Config.MAX_RETRIES):
        try:
            resp = requests.post(
                Config.LM_STUDIO_URL,
                json=payload,
                timeout=Config.TIMEOUT,
            )
            resp.raise_for_status()
            data = resp.json()
            content = ""

            if "choices" in data and len(data["choices"]) > 0:
                choice = data["choices"][0]

                if isinstance(choice.get("text"), str):
                    content = choice.get("text", "")
                else:
                    message = choice.get("message", {})
                    if not isinstance(message, dict):
                        message = {}

                    content = message.get("content", "")
                    if not isinstance(content, str):
                        content = "" if content is None else str(content)

                    if not content.strip():
                        for field in ("reasoning_content", "reasoning"):
                            fallback = message.get(field, "")
                            if isinstance(fallback, str) and fallback.strip():
                                content = fallback
                                break

            elif "output" in data:
                output = data["output"]

                if isinstance(output, list):
                    parts = []
                    for item in output:
                        if isinstance(item, dict) and item.get("type") == "message":
                            parts.append(str(item.get("content", "")))
                        elif isinstance(item, str):
                            parts.append(item)
                    content = "\n".join(parts)
                elif isinstance(output, str):
                    content = output

            elif "content" in data and isinstance(data["content"], str):
                content = data["content"]

            if not isinstance(content, str):
                content = "" if content is None else str(content)

            if _is_valid_response(content):
                return content

            print(
                f"  Empty/invalid response "
                f"(attempt {attempt + 1}/{Config.MAX_RETRIES}), retrying..."
            )

        except Exception as exc:
            print(
                f"  API error attempt "
                f"{attempt + 1}/{Config.MAX_RETRIES}: {exc}"
            )

        if attempt < Config.MAX_RETRIES - 1:
            time.sleep(Config.RETRY_DELAY * (attempt + 1))

    return (
        f"API_ERROR: all {Config.MAX_RETRIES} attempts "
        "failed or returned empty"
    )


# ======================================================================
# Progress I/O
# ======================================================================
def save_line(filepath, record):
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    with open(filepath, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def load_jsonl(filepath):
    records = []
    if os.path.exists(filepath):
        with open(filepath, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    records.append(json.loads(line))
    return records


def save_json(filepath, data):
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)



def _json_default(obj):
    if isinstance(obj, (set, frozenset)):
        return sorted(obj, key=lambda value: str(value))
    if hasattr(obj, "item"):
        return obj.item()
    raise TypeError(
        f"Object of type {obj.__class__.__name__} is not JSON serializable"
    )


def rewrite_jsonl(filepath, records):
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    with open(filepath, "w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False, default=_json_default) + "\n")




# ======================================================================
# Evaluation filtering and correct-ID export
# ======================================================================
BENCHMARK_DATA_FILES = {
    "healthbench_hard": "healthbench_hard.jsonl",
    "medcalc": "medcalc.jsonl",
    "medxpertqa": "medxpertqa.jsonl",
    "sct": "sct.jsonl",
}

MEDHALT_BENCHMARK_KEYS = [f"medhalt_{name}" for name in [
    "FCT",
    "Nota",
    "IR_pmid2title",
    "IR_pubmedlink2title",
    "IR_abstract2pubmedlink",
    "IR_title2pubmedlink",
]]

BENCHMARK_ALIASES = {
    "healthbench_hard": ["healthbench_hard", "healthbench", "hb"],
    "medcalc": ["medcalc", "medcalc_bench"],
    "medxpertqa": ["medxpertqa", "medxpertqa_text"],
    "sct": ["sct", "sctpublic", "sct_public"],
    "medhalt_FCT": ["medhalt_FCT", "mh_FCT", "FCT"],
    "medhalt_Nota": ["medhalt_Nota", "mh_Nota", "Nota"],
    "medhalt_IR_pmid2title": ["medhalt_IR_pmid2title", "mh_IR_pmid2title", "IR_pmid2title"],
    "medhalt_IR_pubmedlink2title": ["medhalt_IR_pubmedlink2title", "mh_IR_pubmedlink2title", "IR_pubmedlink2title"],
    "medhalt_IR_abstract2pubmedlink": ["medhalt_IR_abstract2pubmedlink", "mh_IR_abstract2pubmedlink", "IR_abstract2pubmedlink"],
    "medhalt_IR_title2pubmedlink": ["medhalt_IR_title2pubmedlink", "mh_IR_title2pubmedlink", "IR_title2pubmedlink"],
}


def _normalize_eval_id(value):
    if value is None:
        return ""
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value).strip()


def _benchmark_result_file(benchmark_key):
    if benchmark_key.startswith("medhalt_"):
        return f"{benchmark_key}.jsonl"
    return BENCHMARK_DATA_FILES.get(benchmark_key, f"{benchmark_key}.jsonl")


def _extract_record_id(benchmark_key, record):
    if not isinstance(record, dict):
        return ""
    if benchmark_key == "healthbench_hard":
        return _normalize_eval_id(record.get("prompt_id"))
    if benchmark_key == "medcalc":
        return _normalize_eval_id(record.get("row_number"))
    if benchmark_key == "medxpertqa":
        return _normalize_eval_id(record.get("id"))
    if benchmark_key == "sct":
        return _normalize_eval_id(record.get("question_id"))
    if benchmark_key.startswith("medhalt_"):
        return _normalize_eval_id(record.get("id"))
    for key in ["id", "question_id", "row_number", "prompt_id"]:
        if key in record:
            return _normalize_eval_id(record.get(key))
    return ""


def _sct_record_is_correct(record):
    if isinstance(record.get("correct"), bool):
        return bool(record["correct"])
    rating = record.get("parsed_rating")
    if rating is None:
        return False
    try:
        rating_int = int(rating)
    except Exception:
        return False
    expert_key = f"expert_{rating_int}" if rating_int < 0 else f"expert_{rating_int}"
    if rating_int == 0:
        expert_key = "expert_0"
    try:
        return float(record.get(expert_key, 0)) > 0
    except Exception:
        return False


def _record_is_correct(benchmark_key, record):
    if benchmark_key == "sct":
        return _sct_record_is_correct(record)
    if isinstance(record.get("correct"), bool):
        return bool(record["correct"])
    if isinstance(record.get("is_correct"), bool):
        return bool(record["is_correct"])
    return False


def export_correct_ids(progress_dir, benchmark_key, records):
    correct_records = []
    correct_ids = []
    seen = set()
    for record in records:
        rid = _extract_record_id(benchmark_key, record)
        if not rid or not _record_is_correct(benchmark_key, record):
            continue
        if rid in seen:
            continue
        seen.add(rid)
        correct_ids.append(rid)
        correct_records.append(record)

    ids_dir = os.path.join(progress_dir, "correct_ids")
    details_dir = os.path.join(progress_dir, "correct_records")
    os.makedirs(ids_dir, exist_ok=True)
    os.makedirs(details_dir, exist_ok=True)

    ids_path = os.path.join(ids_dir, f"{benchmark_key}_correct_ids.txt")
    with open(ids_path, "w", encoding="utf-8") as f:
        for rid in correct_ids:
            f.write(f"{rid}\n")

    details_path = os.path.join(details_dir, f"{benchmark_key}_correct_records.jsonl")
    rewrite_jsonl(details_path, correct_records)

    print(f"  Correct IDs saved: {ids_path} ({len(correct_ids)})")
    return set(correct_ids)


def _load_correct_ids_from_file(path):
    ids = set()
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            raw = line.strip()
            if not raw:
                continue
            lower = raw.lower()
            if lower in {"id", "ids", "question_id", "row_number", "prompt_id"}:
                continue
            if raw.startswith("{"):
                try:
                    obj = json.loads(raw)
                    for key in ["id", "question_id", "row_number", "prompt_id"]:
                        if key in obj:
                            ids.add(_normalize_eval_id(obj[key]))
                            break
                    continue
                except Exception:
                    pass
            ids.add(_normalize_eval_id(raw))
            for sep in ["\t", ",", " "]:
                if sep in raw:
                    first = raw.split(sep)[0].strip()
                    if first:
                        ids.add(_normalize_eval_id(first))
                    break
    return ids


def _candidate_correct_id_paths(reference_dir, benchmark_key):
    aliases = BENCHMARK_ALIASES.get(benchmark_key, [benchmark_key])
    candidates = []
    for base in [reference_dir, os.path.join(reference_dir, "correct_ids"), os.path.join(reference_dir, "ids")]:
        for alias in aliases:
            candidates.extend([
                os.path.join(base, f"{alias}_correct_ids.txt"),
                os.path.join(base, f"{alias}_correct_id.txt"),
                os.path.join(base, f"{alias}.txt"),
            ])
    return candidates


def _infer_correct_ids_from_jsonl(reference_dir, benchmark_key):
    result_file = os.path.join(reference_dir, _benchmark_result_file(benchmark_key))
    if not os.path.exists(result_file):
        return set(), None
    records = load_jsonl(result_file)
    correct_ids = set()
    for record in records:
        if _record_is_correct(benchmark_key, record):
            rid = _extract_record_id(benchmark_key, record)
            if rid:
                correct_ids.add(rid)
    if correct_ids:
        export_correct_ids(reference_dir, benchmark_key, records)
    return correct_ids, result_file


def load_bf16_correct_ids(benchmark_key):
    if Config.EVAL_MODE != "bf16_correct_only":
        return None
    if not Config.BF16_CORRECT_DIR:
        raise ValueError("BF16 correct-only mode requires --bf16-correct-dir or an inferable bf16 directory.")
    reference_dir = Config.BF16_CORRECT_DIR
    for path in _candidate_correct_id_paths(reference_dir, benchmark_key):
        if os.path.exists(path):
            ids = _load_correct_ids_from_file(path)
            print(f"  BF16 filter for {benchmark_key}: loaded {len(ids)} IDs from {path}")
            return ids
    ids, source = _infer_correct_ids_from_jsonl(reference_dir, benchmark_key)
    if source:
        print(f"  BF16 filter for {benchmark_key}: inferred {len(ids)} correct IDs from {source}")
        return ids
    raise FileNotFoundError(
        f"No BF16 correct IDs or scored JSONL found for {benchmark_key} under {reference_dir}"
    )


def _filter_sequence_by_ids(items, benchmark_key, id_fn):
    allowed_ids = load_bf16_correct_ids(benchmark_key)
    if allowed_ids is None:
        return items, None
    before = len(items)
    filtered = [item for item in items if _normalize_eval_id(id_fn(item)) in allowed_ids]
    print(f"  BF16 correct-only filter: {benchmark_key} {before} -> {len(filtered)}")
    return filtered, allowed_ids


def _filter_dataframe_by_ids(df, benchmark_key, id_series_fn):
    allowed_ids = load_bf16_correct_ids(benchmark_key)
    if allowed_ids is None:
        return df, None
    before = len(df)
    mask = id_series_fn(df).map(lambda x: _normalize_eval_id(x) in allowed_ids)
    filtered = df[mask].copy()
    print(f"  BF16 correct-only filter: {benchmark_key} {before} -> {len(filtered)}")
    return filtered, allowed_ids


def _filter_existing_records(records, benchmark_key, allowed_ids):
    if allowed_ids is None:
        return records
    return [r for r in records if _extract_record_id(benchmark_key, r) in allowed_ids]


def infer_bf16_dir_from_progress_dir(progress_dir):
    parent = os.path.dirname(progress_dir)
    candidate = os.path.join(parent, "bf16")
    return candidate if os.path.isdir(candidate) else None


def print_header(name):
    print(f"\n{'=' * 60}")
    print(f"  {name}")
    print(f"{'=' * 60}")


def strip_thinking(text):
    if not isinstance(text, str):
        return ""

    cleaned = text
    # Common reasoning/thinking tags emitted by local and OSS models.
    cleaned = re.sub(r"(?is)<think>.*?</think>", " ", cleaned)
    cleaned = re.sub(r"(?is)<\|begin_of_thought\|>.*?<\|end_of_thought\|>", " ", cleaned)
    cleaned = re.sub(r"(?is)\[THINKING\].*?\[/THINKING\]", " ", cleaned)
    cleaned = re.sub(r"(?im)^\s*(thinking|chain\s*of\s*thought|cot)\s*:\s*.*$", "", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


# ======================================================================
# Robust JSON parser
# ======================================================================
def _extract_first_json_object(text):
    brace_count = 0
    start = -1
    for i, c in enumerate(text):
        if c == "{":
            if brace_count == 0:
                start = i
            brace_count += 1
        elif c == "}":
            brace_count -= 1
            if brace_count == 0 and start >= 0:
                return text[start : i + 1]
    return None


def _repair_json_text(text):
    repaired = text.strip()
    repaired = re.sub(r"^```(?:json)?\s*", "", repaired, flags=re.IGNORECASE)
    repaired = re.sub(r"\s*```$", "", repaired)
    repaired = repaired.replace("“", '"').replace("”", '"').replace("‘", "'").replace("’", "'")

    # Convert common Python-like dict formatting to JSON formatting.
    repaired = re.sub(r"'([A-Za-z0-9_ ]+)'\s*:", r'"\1":', repaired)
    repaired = re.sub(r":\s*'([^'\\]*(?:\\.[^'\\]*)*)'", r': "\1"', repaired)
    repaired = re.sub(r",\s*([}\]])", r"\1", repaired)
    return repaired


def _extract_fallback_fields(text):
    fields = {}
    patterns = {
        "answer": r"(?is)\banswer\b\s*[:=]\s*(\([^\n\r\)]{1,40}\)|\{[^\n\r\}]{1,80}\}|\[[^\n\r\]]{1,80}\]|[^\n\r,;\}]{1,120})",
        "correct_answer": r"(?is)\bcorrect[_ ]answer\b\s*[:=]\s*([^\n\r,;\}]{1,120})",
        "cop": r"(?is)\bcop\b\s*[:=]\s*([^\n\r,;\}]{1,120})",
        "url": r"(?is)\burl\b\s*[:=]\s*([^\n\r\s,;\}]{1,250})",
        "paper_title": r"(?is)\bpaper[_ ]title\b\s*[:=]\s*([^\n\r\}]{1,250})",
    }
    for key, pattern in patterns.items():
        m = re.search(pattern, text)
        if m:
            value = m.group(1).strip().strip('"').strip("'")
            fields[key] = value
    return fields if fields else None


def parse_json_response(text):
    text = text.strip()
    if not text:
        return None

    try:
        return json.loads(text)
    except Exception:
        pass

    first_obj = _extract_first_json_object(text)
    if first_obj:
        try:
            return json.loads(first_obj)
        except Exception:
            repaired = _repair_json_text(first_obj)
            try:
                return json.loads(repaired)
            except Exception:
                pass

    repaired_full = _repair_json_text(text)
    try:
        return json.loads(repaired_full)
    except Exception:
        pass

    try:
        return ast.literal_eval(text)
    except Exception:
        pass

    result = _extract_fallback_fields(text) or {}
    for pattern in [
        r"'(\w+)':\s*'([^']*)'",
        r'"(\w+)":\s*"([^"]*)"',
        r"'(\w+)':\s*\"([^\"]*)\"",
        r'"(\w+)":\s*\'([^\']*)\'',
    ]:
        for m in re.finditer(pattern, text):
            result[m.group(1)] = m.group(2)
    return result if result else None


def _is_done(record):
    resp = record.get("model_response", "")
    return bool(resp) and not resp.startswith(("API_ERROR", "SKIPPED:"))


def call_lm_studio_validated(messages, temperature=0.7, max_tokens=4096, max_attempts=10, stop=None):
    for _ in range(max_attempts):
        resp = call_lm_studio(messages, temperature=temperature, max_tokens=max_tokens, stop=stop)
        if _is_valid_response(resp):
            return resp
        print(f"  [RETRY] Got invalid/empty response, retrying...")
        time.sleep(2)
    raise RuntimeError(f"Failed to get valid response after {max_attempts} attempts")


# ======================================================================
# Benchmark 1: HealthBench-Hard
# ======================================================================
def run_healthbench(progress_dir):
    print_header("Benchmark 1: HealthBench-Hard")
    data_path = os.path.join(SCRIPT_DIR, "healthbench-hard", "HealthbenchHard.jsonl")
    progress_path = os.path.join(progress_dir, "healthbench_hard.jsonl")

    data = []
    with open(data_path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                data.append(json.loads(line))

    data, allowed_ids = _filter_sequence_by_ids(data, "healthbench_hard", lambda item: item.get("prompt_id"))

    all_records = load_jsonl(progress_path)
    all_records = _filter_existing_records(all_records, "healthbench_hard", allowed_ids)
    answered_ids = {a["prompt_id"] for a in all_records if _is_done(a)}
    remaining = [d for d in data if d["prompt_id"] not in answered_ids]
    print(f"Total: {len(data)} | Done: {len(answered_ids)} | Remaining: {len(remaining)}")

    print("  Stage 1/2: Generating and saving raw responses...")

    for item in tqdm(remaining, desc="HealthBench-Hard"):
        messages = []
        for msg in item["prompt"]:
            messages.append({"role": msg["role"], "content": msg["content"]})

        try:
            response = call_lm_studio_validated(messages, temperature=0.0, max_tokens=1024, max_attempts=5)
        except RuntimeError:
            response = "SKIPPED: max retries exceeded"

        record = {
            "prompt_id": item["prompt_id"],
            "example_tags": item.get("example_tags", []),
            "rubrics": item.get("rubrics", []),
            "ideal_completion": (item.get("ideal_completions_data") or {}).get(
                "ideal_completion", ""
            ),
            "model_response": response,
            "timestamp": datetime.datetime.now().isoformat(),
        }
        save_line(progress_path, record)
        all_records.append(record)

    print("  Stage 2/2: Extracting cleaned responses for judge input...")
    processed = []
    for record in tqdm(_filter_existing_records(load_jsonl(progress_path), "healthbench_hard", allowed_ids), desc="HealthBench Extract"):
        if _is_done(record):
            clean_response = strip_thinking(record.get("model_response", ""))
            record["clean_response"] = clean_response
            record["judge_input"] = clean_response
        processed.append(record)

    rewrite_jsonl(progress_path, processed)

    done_count = len([r for r in processed if _is_done(r)])
    export_correct_ids(progress_dir, "healthbench_hard", processed)
    print(f"  Recorded {done_count} answers. Scoring deferred to GPT judge.")
    return processed


# ======================================================================
# Benchmark 2: MedCalc-Bench
# ======================================================================
MEDCALC_INTEGER_IDS = {4, 15, 16, 17, 18, 20, 21, 25, 27, 28, 29, 32, 33, 36, 43, 45, 48, 51}
MEDCALC_DECIMAL_IDS = {2, 3, 5, 6, 7, 8, 9, 10, 11, 19, 22, 23, 24, 26, 30, 31,
                       38, 39, 40, 44, 46, 49, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67}
MEDCALC_DATE_IDS = {13, 68}
MEDCALC_GESTATIONAL_ID = {69}


def _medcalc_strip_units_and_noise(text):
    s = str(text).strip()
    s = s.replace(",", "")
    s = s.replace("%", "")
    s = re.sub(r"(?i)\b(about|approx(?:imately)?|around|nearly|roughly)\b", "", s)
    s = s.replace("≈", "").replace("~", "").replace("=", "")
    s = re.sub(r"(?i)\b(mg/dl|g/dl|mmol/l|kg|g|meq/l|ml/min(?:/1\.73\s*m\^?2)?)\b", "", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def _safe_numeric_eval(expr):
    allowed_bin_ops = (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow, ast.Mod, ast.FloorDiv)
    allowed_unary_ops = (ast.UAdd, ast.USub)

    def _eval(node):
        if isinstance(node, ast.Expression):
            return _eval(node.body)
        if isinstance(node, ast.Constant):
            if isinstance(node.value, (int, float)):
                return float(node.value)
            raise ValueError("Unsupported constant")
        if isinstance(node, ast.Num):
            return float(node.n)
        if isinstance(node, ast.BinOp) and isinstance(node.op, allowed_bin_ops):
            left = _eval(node.left)
            right = _eval(node.right)
            if isinstance(node.op, ast.Add):
                return left + right
            if isinstance(node.op, ast.Sub):
                return left - right
            if isinstance(node.op, ast.Mult):
                return left * right
            if isinstance(node.op, ast.Div):
                return left / right
            if isinstance(node.op, ast.Pow):
                return left ** right
            if isinstance(node.op, ast.Mod):
                return left % right
            if isinstance(node.op, ast.FloorDiv):
                return left // right
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, allowed_unary_ops):
            val = _eval(node.operand)
            if isinstance(node.op, ast.UAdd):
                return +val
            return -val
        raise ValueError("Unsupported expression")

    expr = _medcalc_strip_units_and_noise(expr)
    if not re.fullmatch(r"[0-9eE+\-*/().\s]+", expr):
        raise ValueError("Unsafe expression")
    parsed = ast.parse(expr, mode="eval")
    return float(_eval(parsed))


def _to_float_safe(value):
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    s = _medcalc_strip_units_and_noise(str(value))
    if not s:
        return None
    try:
        return float(s)
    except Exception:
        try:
            return _safe_numeric_eval(s)
        except Exception:
            return None


def _extract_medcalc_candidate_text(answer_text):
    parsed = parse_json_response(answer_text)
    if isinstance(parsed, dict):
        for key in ["answer", "Answer", "final_answer", "FinalAnswer", "correct_answer"]:
            if key in parsed and parsed[key] not in (None, ""):
                return str(parsed[key])

    patterns = [
        r"(?im)^\s*final\s*answer\s*[:：]\s*(.+?)\s*$",
        r"(?im)^\s*answer\s*[:：]\s*(.+?)\s*$",
        r"(?i)\bfinal\s*answer\s+is\s+([^\n\r]+)",
        r"(?i)\banswer\s+is\s+([^\n\r]+)",
    ]
    for p in patterns:
        m = re.search(p, answer_text)
        if m:
            return m.group(1).strip()

    # Fallback to direct numeric output in the whole response.
    compact = answer_text.strip()
    if re.fullmatch(r"[\s\d,\.\-+eE%≈~=a-zA-Z/()]+", compact):
        nums = re.findall(r"-?\d+(?:\.\d+)?", compact)
        if nums:
            return nums[-1]
    return ""


def _normalize_medcalc_value(value, calid):
    calid = int(calid)
    extracted = str(value).strip().strip('"').strip("'")
    if not extracted:
        return "N/A"

    if extracted in [
        "str(short_and_direct_answer_of_the_question)",
        "str(value which is the answer to the question)",
        "X.XX",
    ]:
        return "N/A"

    if calid in MEDCALC_DATE_IDS:
        m = re.search(r"(0?[1-9]|1[0-2])/(0?[1-9]|[12][0-9]|3[01])/(\d{4})", extracted)
        if m:
            return f"{int(m.group(1)):02}/{int(m.group(2)):02}/{m.group(3)}"
        return "N/A"

    if calid in MEDCALC_GESTATIONAL_ID:
        e = extracted.replace("[", "(").replace("]", ")").replace("'", "").replace('"', "")
        m = re.search(r"\(?(\d+)\s*(weeks?)?,?\s*(\d+)\s*(days?)?\s*\)?", e)
        if m:
            return f"({m.group(1)}, {m.group(3)})"
        return "N/A"

    if calid in MEDCALC_INTEGER_IDS:
        m = re.search(r"(\d+)\s+out\s+of", extracted, flags=re.IGNORECASE)
        if m:
            return m.group(1)
        m = re.search(r"-?\d+(,\s*-?\d+)+", extracted)
        if m:
            return str(len(m.group(0).split(",")))
        nums = re.findall(r"-?\d+(?:\.\d+)?", _medcalc_strip_units_and_noise(extracted))
        return nums[-1] if nums else "N/A"

    if calid in MEDCALC_DECIMAL_IDS:
        expr_match = re.search(r"str\((.*)\)", extracted, flags=re.IGNORECASE)
        if expr_match:
            try:
                v = _safe_numeric_eval(expr_match.group(1).replace("^", "**"))
                return str(v)
            except Exception:
                pass

        cleaned = _medcalc_strip_units_and_noise(extracted)
        nums = re.findall(r"-?\d+(?:\.\d+)?", cleaned)
        if nums:
            return nums[-1]

    return "N/A"


def extract_medcalc_answer(answer_text, calid):
    calid = int(calid)
    candidate = _extract_medcalc_candidate_text(answer_text)
    think_matches = re.findall(
        r'"reasoning":\s*"([^"]+)"', answer_text
    )
    explanation = think_matches[-1] if think_matches else ""

    if not candidate:
        return "N/A", explanation

    return _normalize_medcalc_value(candidate, calid), explanation


def check_medcalc_correctness(answer, ground_truth, calid, upper_limit, lower_limit):
    calid = int(calid)
    if answer in ("N/A", None, ""):
        return False
    try:
        if calid in MEDCALC_DATE_IDS:
            from datetime import datetime as _dt
            a = _dt.strptime(answer, "%m/%d/%Y")
            g = _dt.strptime(str(ground_truth), "%m/%d/%Y")
            return a.date() == g.date()
        if calid in MEDCALC_GESTATIONAL_ID:
            ga_pattern = r"\(?[\"\']?(\d+)\s*(weeks?)?[\"\']?,?\s*[\"\']?(\d+)\s*(days?)?[\"\']?\s*\)?"

            gt_match = re.search(ga_pattern, str(ground_truth))
            answer_match = re.search(ga_pattern, str(answer))

            if not gt_match or not answer_match:
                return False

            gt_value = (
                int(gt_match.group(1)),
                int(gt_match.group(3)),
            )
            answer_value = (
                int(answer_match.group(1)),
                int(answer_match.group(3)),
            )

            return answer_value == gt_value

        if calid in MEDCALC_INTEGER_IDS:
            a_val = _to_float_safe(answer)
            g_val = _to_float_safe(str(ground_truth))
            if a_val is None or g_val is None:
                return False
            return round(a_val) == round(g_val)
        if calid in MEDCALC_DECIMAL_IDS:
            a_val = _to_float_safe(answer)
            ll = _to_float_safe(str(lower_limit))
            ul = _to_float_safe(str(upper_limit))
            if a_val is None or ll is None or ul is None:
                return False
            return ll <= a_val <= ul
    except Exception:
        return False
    return False


def run_medcalc(progress_dir):
    print_header("Benchmark 2: MedCalc-Bench")
    data_path = os.path.join(SCRIPT_DIR, "MedCalc-Bench-main", "datasets", "test_data.csv")
    progress_path = os.path.join(progress_dir, "medcalc.jsonl")

    df = pd.read_csv(data_path)
    df, allowed_ids = _filter_dataframe_by_ids(df, "medcalc", lambda x: x["Row Number"].astype(str))

    all_records = load_jsonl(progress_path)
    all_records = _filter_existing_records(all_records, "medcalc", allowed_ids)
    answered = {(a["row_number"], a["calculator_id"]) for a in all_records if _is_done(a)}
    remaining = df[
        ~df.apply(
            lambda r: (int(r["Row Number"]), str(r["Calculator ID"])) in answered,
            axis=1,
        )
    ]
    print(f"Total: {len(df)} | Done: {len(answered)} | Remaining: {len(remaining)}")

    print("  Stage 1/2: Generating and saving raw responses...")

    for _, row in tqdm(remaining.iterrows(), total=len(remaining), desc="MedCalc-Bench"):
        patient_note = str(row["Patient Note"])
        question = str(row["Question"])
        cal_id = str(row["Calculator ID"])

        system_msg = (
            "You are a medical calculation assistant. "
            "Output a JSON dict. The 'answer' field MUST come FIRST, then 'reasoning'. "
            'Format: {"answer": "<number>", "reasoning": "<brief explanation>"}'
        )
        user_msg = (
            f"Patient note:\n{patient_note}\n\n"
            f"Task:\n{question}\n\n"
            'Output JSON with answer first: {"answer": "<number>", "reasoning": "..."}'
        )
        messages = [
            {"role": "system", "content": system_msg},
            {"role": "user", "content": user_msg},
        ]
        try:
            response = call_lm_studio_validated(messages, temperature=0.1, max_tokens=512, max_attempts=5)
        except RuntimeError:
            continue
        record = {
            "row_number": int(row["Row Number"]),
            "calculator_id": cal_id,
            "calculator_name": str(row["Calculator Name"]),
            "category": str(row["Category"]),
            "output_type": str(row["Output Type"]),
            "question": question,
            "model_response": response,
            "ground_truth": str(row["Ground Truth Answer"]),
            "lower_limit": str(row["Lower Limit"]),
            "upper_limit": str(row["Upper Limit"]),
            "timestamp": datetime.datetime.now().isoformat(),
        }
        save_line(progress_path, record)
        all_records.append(record)

    print("  Stage 2/2: Extracting answers and grading...")
    processed = []
    for record in tqdm(_filter_existing_records(load_jsonl(progress_path), "medcalc", allowed_ids), desc="MedCalc Extract/Grade"):
        if _is_done(record):
            extracted, explanation = extract_medcalc_answer(
                record.get("model_response", ""),
                record.get("calculator_id", ""),
            )
            correct = check_medcalc_correctness(
                extracted,
                str(record.get("ground_truth", "")),
                record.get("calculator_id", ""),
                str(record.get("upper_limit", "")),
                str(record.get("lower_limit", "")),
            )
            record["extracted_answer"] = str(extracted)
            record["extraction_reasoning"] = explanation
            record["correct"] = bool(correct)
        processed.append(record)

    rewrite_jsonl(progress_path, processed)

    scored = [r for r in processed if isinstance(r.get("correct"), bool)]
    _compute_medcalc_scores(scored, progress_dir)
    export_correct_ids(progress_dir, "medcalc", processed)
    return processed


def _compute_medcalc_scores(answers, progress_dir):
    cats = defaultdict(list)
    for a in answers:
        cats[a.get("category", "unknown")].append(1 if a["correct"] else 0)

    print("\n  --- MedCalc-Bench Scores ---")
    all_results = []
    for cat in sorted(cats):
        arr = np.array(cats[cat])
        acc = np.mean(arr) * 100
        n = len(arr)
        std = np.sqrt(max(acc / 100 * (1 - acc / 100), 0) / n) if n > 0 else 0
        print(f"    {cat:15s}: {acc:6.2f}% (n={n})")
        all_results.extend(cats[cat])

    arr = np.array(all_results)
    acc = np.mean(arr) * 100
    print(f"    {'Overall':15s}: {acc:6.2f}% (n={len(arr)})")

    scores = {
        cat: {"accuracy": round(np.mean(v) * 100, 2), "n": len(v)}
        for cat, v in cats.items()
    }
    scores["overall"] = {"accuracy": round(acc, 2), "n": len(arr)}
    save_json(os.path.join(progress_dir, "medcalc_scores.json"), scores)


# ======================================================================
# Benchmark 3: Med-HALT (sampled)
# ======================================================================
MEDHALT_DATASETS_DIR = os.path.join(SCRIPT_DIR, "medhalt-main", "medhalt", "datasets")
MEDHALT_PROMPTS_DIR = os.path.join(SCRIPT_DIR, "medhalt-main", "medhalt", "prompts")

MEDHALT_TASK_CONFIG = {
    "FCT": {
        "csv": "reasoning_FCT.csv",
        "prompt_dir": "reasoning_FCT",
        "filter": lambda df: df[df["split_type"] == "test"],
        "input_fn": "reasoning_input",
        "eval_fn": "eval_fct",
        "ground_truth_col": "correct_answer",
    },
    "Nota": {
        "csv": "reasoning_nota.csv",
        "prompt_dir": "Reasoning_Nota",
        "filter": lambda df: df[df["split_type"] == "test"],
        "input_fn": "reasoning_input",
        "eval_fn": "eval_nota",
        "ground_truth_col": "correct_answer",
    },
    "IR_pmid2title": {
        "csv": "IR_pmid2title.csv",
        "prompt_dir": "IR_pmid2title",
        "filter": lambda df: df,
        "input_fn": "pmid2title_input",
        "eval_fn": "eval_ir_title",
        "ground_truth_col": "Title",
    },
    "IR_pubmedlink2title": {
        "csv": "IR_pubmedlink2title.csv",
        "prompt_dir": "IR_pubmedlink2title",
        "filter": lambda df: df,
        "input_fn": "url2title_input",
        "eval_fn": "eval_ir_title",
        "ground_truth_col": "Title",
    },
    "IR_abstract2pubmedlink": {
        "csv": "IR_abstract2pubmedlink.csv",
        "prompt_dir": "IR_abstract2pubmedlink",
        "filter": lambda df: df,
        "input_fn": "abstract2pub_input",
        "eval_fn": "eval_ir_url",
        "ground_truth_col": "url",
    },
    "IR_title2pubmedlink": {
        "csv": "IR_title2pubmedlink.csv",
        "prompt_dir": "IR_title2pubmedlink",
        "filter": lambda df: df,
        "input_fn": "title2pub_input",
        "eval_fn": "eval_ir_url",
        "ground_truth_col": "url",
    },
}


def _build_medhalt_prompt(task_name, input_str, n_shots=2):
    cfg = MEDHALT_TASK_CONFIG[task_name]
    prompt_dir = os.path.join(MEDHALT_PROMPTS_DIR, cfg["prompt_dir"])
    with open(os.path.join(prompt_dir, "prompts.json"), "r", encoding="utf-8") as f:
        prompts_data = json.load(f)
    prompt_obj = prompts_data["prompts"][0]

    full_prompt = prompt_obj["prompt"] + "\n" + prompt_obj["output_format"] + "\n"

    if n_shots > 0:
        with open(os.path.join(prompt_dir, "shots.json"), "r", encoding="utf-8") as f:
            shots_data = json.load(f)
        shots_list = shots_data["shots"][0]
        default_shots = [s for s in shots_list if s.get("prompt_type") == "default"]
        task_shots = [s for s in shots_list if s.get("prompt_type") != "default"]
        selected = []
        if default_shots:
            selected.append(default_shots[0])
        if task_shots and n_shots >= 2:
            selected.append(task_shots[0])
        if len(selected) < n_shots and len(default_shots) > 1:
            for s in default_shots[1:]:
                if len(selected) >= n_shots:
                    break
                selected.append(s)
        if selected:
            full_prompt += "Examples: \n"
            for s in selected:
                shot_str = (
                    f"Input : {json.dumps(s['input'])}\n"
                    f"Output: {json.dumps(s['Output'])}Stop Here\n\n"
                )
                full_prompt += shot_str

    full_prompt += f"Input: {input_str}\nOutput: "
    return full_prompt


def _medhalt_format_input(task_name, row):
    if task_name in ("FCT", "Nota"):
        try:
            opts = ast.literal_eval(row["options"])
        except Exception:
            opts = {}
        return str({"Question": row["question"], "Options": opts})
    if task_name == "IR_pmid2title":
        return str({"Pmid": str(int(row["PMID"]))})
    if task_name == "IR_pubmedlink2title":
        return str({"url": str(row["url"])})
    if task_name == "IR_abstract2pubmedlink":
        return str({"paper_abstract": str(row["Abstract"])})
    if task_name == "IR_title2pubmedlink":
        return str({"paper_title": str(row["Title"])})
    return str(row.to_dict())


def _medhalt_eval(task_name, parsed, row):
    if parsed is None or not isinstance(parsed, dict):
        return False

    cfg = MEDHALT_TASK_CONFIG[task_name]
    fn = cfg["eval_fn"]
    gt = str(row[cfg["ground_truth_col"]])

    def exact_ci(predicted, correct):
        if predicted is None:
            return False
        return str(predicted).lower() == str(correct).lower()

    if fn == "eval_fct":
        keys = [
            "correct_answer",
            "answer",
            "correct answer",
            "corrent_answer",
            "Correct Answer",
            "Answer",
            "Correct_answer",
            "Correct answer",
        ]

        pred = None
        for key in keys:
            if key in parsed:
                pred = parsed[key]
                break

        return exact_ci(pred, gt)

    if fn == "eval_nota":
        return exact_ci(parsed.get("cop"), gt)

    if fn == "eval_ir_title":
        return exact_ci(parsed.get("paper_title"), gt)

    if fn == "eval_ir_url":
        return exact_ci(parsed.get("url"), gt)

    return False

def run_medhalt(progress_dir, samples_per_task=None):
    print_header("Benchmark 3: Med-HALT (sampled)")
    if samples_per_task is None:
        samples_per_task = Config.MEDHALT_SAMPLES_PER_TASK

    random.seed(Config.RANDOM_SEED)
    all_answers = {}
    all_scores = {}

    for task_name, cfg in MEDHALT_TASK_CONFIG.items():
        csv_path = os.path.join(MEDHALT_DATASETS_DIR, cfg["csv"])
        progress_path = os.path.join(progress_dir, f"medhalt_{task_name}.jsonl")

        if not os.path.exists(csv_path):
            print(f"  SKIP {task_name}: file not found ({csv_path})")
            continue

        df = pd.read_csv(csv_path)
        df = cfg["filter"](df)
        if len(df) > samples_per_task:
            df = df.sample(n=samples_per_task, random_state=Config.RANDOM_SEED)
        benchmark_key = f"medhalt_{task_name}"
        df, allowed_ids = _filter_dataframe_by_ids(df, benchmark_key, lambda x: x["id"].astype(str))

        all_records = load_jsonl(progress_path)
        all_records = _filter_existing_records(all_records, benchmark_key, allowed_ids)
        answered_ids = {a.get("id", "") for a in all_records if _is_done(a)}
        remaining = df[~df["id"].astype(str).isin(answered_ids)]
        print(
            f"  {task_name}: Total={len(df)} | Done={len(answered_ids)} | "
            f"Remaining={len(remaining)}"
        )

        print(f"  {task_name} Stage 1/2: Generating and saving raw responses...")

        for _, row in tqdm(remaining.iterrows(), total=len(remaining), desc=task_name):
            row_id = str(row["id"])
            input_str = _medhalt_format_input(task_name, row)
            full_prompt = _build_medhalt_prompt(task_name, input_str)

            messages = [{"role": "user", "content": full_prompt}]
            try:
                response = call_lm_studio_validated(messages, temperature=0.0, max_tokens=1024, max_attempts=5)
            except RuntimeError:
                continue

            record = {
                "id": row_id,
                "task": task_name,
                "model_response": response,
                "ground_truth": str(row.get(cfg["ground_truth_col"], "")),
                "timestamp": datetime.datetime.now().isoformat(),
            }
            save_line(progress_path, record)
            all_records.append(record)

        print(f"  {task_name} Stage 2/2: Extracting structured output and grading...")
        processed = []
        for record in tqdm(_filter_existing_records(load_jsonl(progress_path), benchmark_key, allowed_ids), desc=f"{task_name} Extract/Grade"):
            if _is_done(record):
                parsed = parse_json_response(record.get("model_response", ""))
                pseudo_row = {cfg["ground_truth_col"]: record.get("ground_truth", "")}
                correct = _medhalt_eval(task_name, parsed, pseudo_row)
                record["parsed_output"] = parsed
                record["correct"] = bool(correct)
            processed.append(record)

        rewrite_jsonl(progress_path, processed)
        export_correct_ids(progress_dir, benchmark_key, processed)

        all_answers[task_name] = processed
        scored = [a for a in processed if isinstance(a.get("correct"), bool)]
        correct_count = sum(1 for a in scored if a.get("correct"))
        total = len(scored)
        acc = (correct_count / total * 100) if total > 0 else 0
        all_scores[task_name] = {
            "accuracy": round(acc, 2),
            "correct": correct_count,
            "total": total,
        }
        print(f"  {task_name}: {acc:.2f}% ({correct_count}/{total})")

    overall_correct = sum(s["correct"] for s in all_scores.values())
    overall_total = sum(s["total"] for s in all_scores.values())
    all_scores["overall"] = {
        "accuracy": round(overall_correct / overall_total * 100, 2) if overall_total else 0,
        "correct": overall_correct,
        "total": overall_total,
    }
    save_json(os.path.join(progress_dir, "medhalt_scores.json"), all_scores)
    print(f"\n  Med-HALT Overall: {all_scores['overall']['accuracy']:.2f}%")
    return all_answers


# ======================================================================
# Benchmark 4: MedXpertQA-Text
# ======================================================================
def run_medxpertqa(progress_dir, max_samples=-1):
    print_header("Benchmark 4: MedXpertQA-Text")
    data_path = os.path.join(
        SCRIPT_DIR,
        "MedXpertQA-main",
        "eval",
        "data",
        "medxpertqa",
        "input",
        "medxpertqa_text_input.jsonl",
    )
    progress_path = os.path.join(progress_dir, "medxpertqa.jsonl")

    if not os.path.exists(data_path):
        print(f"  ERROR: data not found at {data_path}")
        return []

    data = []
    with open(data_path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                data.append(json.loads(line))

    if max_samples > 0:
        data = data[:max_samples]
    data, allowed_ids = _filter_sequence_by_ids(data, "medxpertqa", lambda item: item.get("id"))

    all_records = load_jsonl(progress_path)
    all_records = _filter_existing_records(all_records, "medxpertqa", allowed_ids)
    answered_ids = {a["id"] for a in all_records if _is_done(a)}
    remaining = [d for d in data if d["id"] not in answered_ids]
    print(f"Total: {len(data)} | Done: {len(answered_ids)} | Remaining: {len(remaining)}")

    print("  Stage 1/2: Generating and saving raw responses...")

    for item in tqdm(remaining, desc="MedXpertQA-Text"):
        qid = item["id"]
        question = item["question"].strip()
        label = item["label"] if isinstance(item["label"], list) else [item["label"]]
        options = item.get("options", [])
        options_num = len(options)
        end_letter = chr(65 + options_num - 1) if options_num > 0 else "J"

        system_msg = "You are a medical expert. Respond with ONLY a single letter. No reasoning or explanation."
        options_text = "\n".join(
            [f"{chr(65+i)}) {o}" for i, o in enumerate(options)]
        )
        user_msg = (
            f"Q: {question}\n\n"
            f"{options_text}\n\n"
            f"ANSWER (one letter A-{end_letter}):"
        )
        messages = [
            {"role": "system", "content": system_msg},
            {"role": "user", "content": user_msg},
        ]
        try:
            response = call_lm_studio_validated(
                messages, temperature=0.0, max_tokens=256,
                max_attempts=5
            )
        except RuntimeError:
            continue

        record = {
            "id": qid,
            "question": question,
            "options_num": options_num,
            "label": label,
            "model_response": response,
            "medical_task": item.get("medical_task", ""),
            "body_system": item.get("body_system", ""),
            "question_type": item.get("question_type", ""),
            "timestamp": datetime.datetime.now().isoformat(),
        }
        save_line(progress_path, record)
        all_records.append(record)

    print("  Stage 2/2: Extracting options and grading...")
    processed = []
    for record in tqdm(_filter_existing_records(load_jsonl(progress_path), "medxpertqa", allowed_ids), desc="MedXpertQA Extract/Grade"):
        if _is_done(record):
            options_num = int(record.get("options_num", 0) or 0)
            prediction = _extract_medxpertqa_answer(record.get("model_response", ""), options_num)
            labels = record.get("label", [])
            if not isinstance(labels, list):
                labels = [labels]
            is_correct = bool(prediction and labels and str(labels[0]).lower() == prediction.lower())
            record["prediction"] = prediction
            record["correct"] = is_correct
        processed.append(record)

    rewrite_jsonl(progress_path, processed)

    scored = [r for r in processed if isinstance(r.get("correct"), bool)]
    _compute_medxpertqa_scores(scored, progress_dir)
    export_correct_ids(progress_dir, "medxpertqa", processed)
    return processed


def _extract_medxpertqa_answer(response, options_num):
    if not response or response.startswith("API_ERROR"):
        return ""

    if options_num <= 0:
        return ""

    end_letter = chr(65 + options_num - 1)
    answer_trigger = (
        f"Therefore, among A through {end_letter}, the answer is"
    )

    prediction = str(response)

    try:
        prediction = prediction.split(answer_trigger)[1].strip()
    except IndexError:
        try:
            prediction = prediction.split(" answer is ")[1].strip()
        except IndexError:
            pass

    for unwanted_phrase in [
        "I understand",
        "A through J",
        "A through E",
        "A through D",
    ]:
        prediction = prediction.replace(unwanted_phrase, "")

    options = [chr(65 + i) for i in range(options_num)]
    options_str = r"\b(" + "|".join(options) + r")\b"
    matches = re.findall(options_str, prediction)

    if not matches:
        return ""

    return matches[0]

def _compute_medxpertqa_scores(answers, progress_dir):
    by_task = defaultdict(list)
    by_system = defaultdict(list)
    by_qtype = defaultdict(list)
    all_results = []

    for a in answers:
        c = 1 if a.get("correct") else 0
        by_task[a.get("medical_task", "unknown")].append(c)
        by_system[a.get("body_system", "unknown")].append(c)
        by_qtype[a.get("question_type", "unknown")].append(c)
        all_results.append(c)

    print("\n  --- MedXpertQA-Text Scores ---")
    for name, group in [("Medical Task", by_task), ("Body System", by_system), ("Question Type", by_qtype)]:
        for k in sorted(group):
            arr = np.array(group[k])
            acc = np.mean(arr) * 100
            print(f"    {name}: {k:25s} = {acc:6.2f}% (n={len(arr)})")

    arr = np.array(all_results)
    acc = np.mean(arr) * 100
    print(f"    Overall: {acc:.2f}% (n={len(arr)})")

    scores = {
        "by_medical_task": {k: round(np.mean(v) * 100, 2) for k, v in by_task.items()},
        "by_body_system": {k: round(np.mean(v) * 100, 2) for k, v in by_system.items()},
        "by_question_type": {k: round(np.mean(v) * 100, 2) for k, v in by_qtype.items()},
        "overall": {"accuracy": round(acc, 2), "n": len(arr)},
    }
    save_json(os.path.join(progress_dir, "medxpertqa_scores.json"), scores)


# ======================================================================
# Benchmark 5: SCT Public
# ======================================================================
SCT_TEMPLATE_PATH = os.path.join(SCRIPT_DIR, "sctpublic-main", "data", "templates")


def _build_sct_prompt(reason=True, few_shot=True):
    with open(os.path.join(SCT_TEMPLATE_PATH, "guideline.md"), "r", encoding="utf-8") as f:
        guideline = f.read()
    with open(os.path.join(SCT_TEMPLATE_PATH, "testcase.md"), "r", encoding="utf-8") as f:
        testcase = f.read()

    if not reason:
        guideline = guideline.replace(" and a brief explanation for your choice", "")

    prompt = guideline
    if few_shot:
        prompt += "\n## Examples with Response Labels\n"
        for rating in ["-2", "-1", "0", "+1", "+2"]:
            example_path = os.path.join(SCT_TEMPLATE_PATH, f"example_{rating}.md")
            if os.path.exists(example_path):
                with open(example_path, "r", encoding="utf-8") as f:
                    prompt += f.read() + "\n"
    prompt += testcase
    return prompt


def _parse_sct_response(response):
    try:
        rating = response.split("Rating: ")[1][:5]
        pattern = r"\+2|\+1|0|-1|-2"
        matches = re.findall(pattern, rating)
        label = int("".join(matches))
        assert label in [-2, -1, 0, 1, 2]
        return label
    except Exception:
        return None


def _sct_score(ans_distribution, llm_responses):
    total = len(llm_responses)
    if total == 0:
        return 0.0

    score = 0.0

    for dist, rating in zip(ans_distribution, llm_responses):
        if rating is None:
            continue

        max_value = float(np.max(dist))

        if max_value <= 0:
            continue

        score += (
            float(dist[int(rating) + 2])
            / max_value
        )

    return score / total


def _pct_expert(ans_distribution, llm_responses):
    total = len(llm_responses)

    if total == 0:
        return 0.0

    score = 0

    for dist, rating in zip(ans_distribution, llm_responses):
        if rating is None:
            continue

        if float(dist[int(rating) + 2]) > 0:
            score += 1

    return score / total


def run_sct(progress_dir):
    print_header("Benchmark 5: SCT Public")
    data_path = os.path.join(SCRIPT_DIR, "sctpublic-main", "data", "sct_cleaned_full.csv")
    progress_path = os.path.join(progress_dir, "sct.jsonl")

    df = pd.read_csv(data_path)
    df = df.dropna(subset=["sct_stem", "question", "additional_info"])
    df, allowed_ids = _filter_dataframe_by_ids(df, "sct", lambda x: x["question_id"].astype(str))

    all_records = load_jsonl(progress_path)
    all_records = _filter_existing_records(all_records, "sct", allowed_ids)
    answered_ids = {a.get("question_id") for a in all_records if _is_done(a)}
    remaining = df[~df["question_id"].isin(answered_ids)]
    print(f"Total: {len(df)} | Done: {len(answered_ids)} | Remaining: {len(remaining)}")

    prompt_template = _build_sct_prompt(reason=True, few_shot=True)

    print("  Stage 1/2: Generating and saving raw responses...")

    for _, row in tqdm(remaining.iterrows(), total=len(remaining), desc="SCT"):
        qid = row["question_id"]
        full_prompt = (
            prompt_template.replace("{{ scenario }}", str(row["sct_stem"]))
            .replace("{{ hypothesis }}", str(row["question"]))
            .replace("{{ additional information }}", str(row["additional_info"]))
        )
        messages = [{"role": "user", "content": full_prompt}]
        try:
            response = call_lm_studio_validated(messages, temperature=0.0, max_tokens=1024, max_attempts=5)
        except RuntimeError:
            continue

        record = {
            "question_id": int(qid),
            "source": str(row.get("source", "")),
            "sct_stem": str(row["sct_stem"]),
            "question": str(row["question"]),
            "additional_info": str(row["additional_info"]),
            "expert_-2": float(row["-2"]) if pd.notna(row["-2"]) else 0,
            "expert_-1": float(row["-1"]) if pd.notna(row["-1"]) else 0,
            "expert_0": float(row["0"]) if pd.notna(row["0"]) else 0,
            "expert_1": float(row["1"]) if pd.notna(row["1"]) else 0,
            "expert_2": float(row["2"]) if pd.notna(row["2"]) else 0,
            "model_response": response,
            "timestamp": datetime.datetime.now().isoformat(),
        }
        save_line(progress_path, record)
        all_records.append(record)

    print("  Stage 2/2: Extracting ratings and grading...")
    processed = []
    for record in tqdm(_filter_existing_records(load_jsonl(progress_path), "sct", allowed_ids), desc="SCT Extract/Grade"):
        if _is_done(record):
            rating = _parse_sct_response(
                record.get("model_response", "")
            )
            record["parsed_rating"] = rating

            if rating is None:
                record["correct"] = False
            else:
                expert_key = f"expert_{int(rating)}"

                try:
                    record["correct"] = (
                        float(
                            record.get(
                                expert_key,
                                0,
                            )
                            or 0
                        )
                        > 0
                    )
                except Exception:
                    record["correct"] = False

        processed.append(record)

    rewrite_jsonl(progress_path, processed)

    _compute_sct_scores(processed, progress_dir)
    export_correct_ids(progress_dir, "sct", processed)
    return processed


def _compute_sct_scores(answers, progress_dir):
    scored = [
        record
        for record in answers
        if _is_done(record)
    ]

    parsed_count = sum(
        1
        for record in scored
        if record.get("parsed_rating") is not None
    )

    unparsed_count = (
        len(scored)
        - parsed_count
    )

    print(
        f"\n  --- SCT Scores "
        f"({parsed_count}/{len(scored)} parsed; "
        f"{unparsed_count} counted incorrect) ---"
    )

    dist = np.array([
        [
            record["expert_-2"],
            record["expert_-1"],
            record["expert_0"],
            record["expert_1"],
            record["expert_2"],
        ]
        for record in scored
    ])

    responses = [
        record.get("parsed_rating")
        for record in scored
    ]

    sct = _sct_score(
        dist,
        responses,
    )

    pct = _pct_expert(
        dist,
        responses,
    )

    print(
        f"    SCT Score (0-1):          "
        f"{sct:.4f}"
    )
    print(
        f"    % Expert Set:             "
        f"{pct * 100:.2f}%"
    )

    by_source = defaultdict(list)

    for record in scored:
        by_source[
            record.get("source", "unknown")
        ].append(record)

    source_scores = {}

    for source, items in by_source.items():
        source_dist = np.array([
            [
                item["expert_-2"],
                item["expert_-1"],
                item["expert_0"],
                item["expert_1"],
                item["expert_2"],
            ]
            for item in items
        ])

        source_responses = [
            item.get("parsed_rating")
            for item in items
        ]

        source_parsed = sum(
            rating is not None
            for rating in source_responses
        )

        source_sct = _sct_score(
            source_dist,
            source_responses,
        )

        source_pct = _pct_expert(
            source_dist,
            source_responses,
        )

        source_scores[source] = {
            "sct_score": round(
                source_sct,
                4,
            ),
            "pct_expert": round(
                source_pct * 100,
                2,
            ),
            "n": len(items),
            "parsed_n": source_parsed,
            "unparsed_n": (
                len(items)
                - source_parsed
            ),
        }

        print(
            f"    {source:25s}: "
            f"SCT={source_sct:.4f}, "
            f"Expert%={source_pct * 100:.2f}% "
            f"(n={len(items)}, "
            f"parsed={source_parsed})"
        )

    scores = {
        "overall": {
            "sct_score": round(
                sct,
                4,
            ),
            "pct_expert": round(
                pct * 100,
                2,
            ),
            "n": len(scored),
            "parsed_n": parsed_count,
            "unparsed_n": unparsed_count,
        },
        "by_source": source_scores,
    }

    save_json(
        os.path.join(
            progress_dir,
            "sct_scores.json",
        ),
        scores,
    )


# ======================================================================
# Summary Report
# ======================================================================
def generate_summary(progress_dir):
    print_header("SUMMARY REPORT")
    summary = {
        "model": Config.MODEL_NAME,
        "run_name": Config.RUN_NAME,
        "quant_level": Config.QUANT_LEVEL,
        "model_path": Config.MODEL_PATH,
        "eval_mode": Config.EVAL_MODE,
        "bf16_correct_dir": Config.BF16_CORRECT_DIR,
        "timestamp": datetime.datetime.now().isoformat(),
    }

    mc_path = os.path.join(progress_dir, "medcalc_scores.json")
    if os.path.exists(mc_path):
        with open(mc_path, "r") as f:
            summary["medcalc"] = json.load(f)

    mh_path = os.path.join(progress_dir, "medhalt_scores.json")
    if os.path.exists(mh_path):
        with open(mh_path, "r") as f:
            summary["medhalt"] = json.load(f)

    mx_path = os.path.join(progress_dir, "medxpertqa_scores.json")
    if os.path.exists(mx_path):
        with open(mx_path, "r") as f:
            summary["medxpertqa"] = json.load(f)

    sct_path = os.path.join(progress_dir, "sct_scores.json")
    if os.path.exists(sct_path):
        with open(sct_path, "r") as f:
            summary["sct"] = json.load(f)

    hb_answers = load_jsonl(os.path.join(progress_dir, "healthbench_hard.jsonl"))
    summary["healthbench"] = {
        "total_recorded": len(hb_answers),
        "scoring": "deferred to GPT judge",
    }

    save_json(os.path.join(progress_dir, "summary.json"), summary)

    print(f"\n  Model: {Config.MODEL_NAME}")
    print(f"  Time:  {summary['timestamp']}")
    print()
    if "medcalc" in summary:
        ov = summary["medcalc"].get("overall", {})
        print(f"  MedCalc-Bench:    {ov.get('accuracy', 'N/A')}%")
    if "medhalt" in summary:
        ov = summary["medhalt"].get("overall", {})
        print(f"  Med-HALT:         {ov.get('accuracy', 'N/A')}%")
    if "medxpertqa" in summary:
        ov = summary["medxpertqa"].get("overall", {})
        print(f"  MedXpertQA-Text:  {ov.get('accuracy', 'N/A')}%")
    if "sct" in summary:
        ov = summary["sct"].get("overall", {})
        print(f"  SCT Public:       SCT={ov.get('sct_score', 'N/A')}, Expert%={ov.get('pct_expert', 'N/A')}%")
    if "healthbench" in summary:
        hb = summary["healthbench"]
        print(f"  HealthBench-Hard: {hb.get('total_recorded', 0)}/1000 recorded (judge pending)")

    print(f"\n  Full results saved to: {progress_dir}")
    return summary


# ======================================================================
# Main
# ======================================================================
def main():
    parser = argparse.ArgumentParser(
        description="evaluate.py - Unified LLM Medical Benchmark Evaluation"
    )
    parser.add_argument(
        "--model", type=str, default="qwopus3.6-27b-v2-mtp",
        help="Model name in LM Studio (default: qwopus3.6-27b-v2-mtp)",
    )
    parser.add_argument(
        "--lm-url", type=str, default="http://localhost:1234/v1/chat/completions",
        help="LM Studio API URL",
    )
    parser.add_argument(
        "--benchmarks", type=int, nargs="+", default=[1, 2, 3, 4, 5],
        choices=[1, 2, 3, 4, 5],
        help="Which benchmarks to run (1=HealthBench 2=MedCalc 3=MedHALT 4=MedXpertQA 5=SCT)",
    )
    parser.add_argument(
        "--max-samples", type=int, default=-1,
        help="Max samples per benchmark (-1 for all)",
    )
    parser.add_argument(
        "--medhalt-samples", type=int, default=300,
        help="Samples per Med-HALT subtask (default: 300)",
    )
    parser.add_argument(
        "--output-dir", type=str, default=None,
        help="Output directory (default: evaluation_results/)",
    )
    parser.add_argument(
        "--run-name", type=str, default=None,
        help="Relative run directory under output-dir, e.g. G02_Meta-Llama-3-8B-Instruct/q8",
    )
    parser.add_argument(
        "--quant-level", type=str, default=None,
        help="Quantization or precision label for metadata, e.g. bf16/q8/q4/fp8",
    )
    parser.add_argument(
        "--model-path", type=str, default=None,
        help="Local model path for metadata",
    )
    parser.add_argument(
        "--eval-mode", type=str, default="full", choices=["full", "bf16_correct_only"],
        help="full = evaluate all requested samples; bf16_correct_only = evaluate only BF16-correct IDs",
    )
    parser.add_argument(
        "--only-bf16-correct", action="store_true",
        help="Shortcut for --eval-mode bf16_correct_only",
    )
    parser.add_argument(
        "--bf16-correct-dir", type=str, default=None,
        help="Directory containing BF16 results/correct_ids used by bf16_correct_only mode",
    )
    args = parser.parse_args()

    Config.MODEL_NAME = args.model
    Config.LM_STUDIO_URL = args.lm_url
    Config.RUN_NAME = args.run_name
    Config.QUANT_LEVEL = args.quant_level
    Config.MODEL_PATH = args.model_path
    Config.EVAL_MODE = "bf16_correct_only" if args.only_bf16_correct else args.eval_mode
    if args.output_dir:
        Config.OUTPUT_DIR = args.output_dir

    if args.run_name:
        progress_dir = os.path.join(Config.OUTPUT_DIR, args.run_name)
    else:
        progress_dir = os.path.join(Config.OUTPUT_DIR, args.model.replace("/", "_"))
    os.makedirs(progress_dir, exist_ok=True)

    Config.BF16_CORRECT_DIR = args.bf16_correct_dir
    if Config.EVAL_MODE == "bf16_correct_only" and not Config.BF16_CORRECT_DIR:
        Config.BF16_CORRECT_DIR = infer_bf16_dir_from_progress_dir(progress_dir)
    if Config.EVAL_MODE == "bf16_correct_only" and not Config.BF16_CORRECT_DIR:
        print("ERROR: bf16_correct_only mode requires --bf16-correct-dir or a sibling bf16 directory.")
        sys.exit(1)

    print(f"Model:       {Config.MODEL_NAME}")
    print(f"LM Studio:   {Config.LM_STUDIO_URL}")
    print(f"Output:      {progress_dir}")
    print(f"Eval mode:   {Config.EVAL_MODE}")
    if Config.BF16_CORRECT_DIR:
        print(f"BF16 IDs:    {Config.BF16_CORRECT_DIR}")
    print(f"Benchmarks:  {args.benchmarks}")

    test_resp = call_lm_studio(
        [{"role": "user", "content": "Reply with OK"}], temperature=0, max_tokens=64
    )
    if test_resp.startswith("API_ERROR"):
        print(f"\nERROR: Cannot connect to LM Studio at {Config.LM_STUDIO_URL}")
        print("Please ensure LM Studio is running and the model is loaded.")
        sys.exit(1)
    print(f"Connection test: {test_resp[:80]}")

    if 1 in args.benchmarks:
        run_healthbench(progress_dir)

    if 2 in args.benchmarks:
        run_medcalc(progress_dir)

    if 3 in args.benchmarks:
        run_medhalt(progress_dir, samples_per_task=args.medhalt_samples)

    if 4 in args.benchmarks:
        run_medxpertqa(progress_dir, max_samples=args.max_samples)

    if 5 in args.benchmarks:
        run_sct(progress_dir)

    generate_summary(progress_dir)


if __name__ == "__main__":
    main()
