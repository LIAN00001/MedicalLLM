#!/usr/bin/env python3
"""
Official-style HealthBench-Hard judge for pre-generated model responses.

This script:
- Recursively discovers every results/**/healthbench_hard.jsonl file.
- Loads the original HealthBench-Hard dataset to recover each conversation.
- Grades every rubric independently using the official OpenAI HealthBench grader prompt.
- Uses the official system message, temperature, and max_tokens defaults.
- Appends every successful rubric judgment immediately for crash-safe resume.
- Never regrades a valid boolean judgment because of an undesirable score.
- Reconstructs question scores, model scores, tag metrics, token totals, and ID exports.
- Leaves the original generation files unchanged.

Required environment variables:
  OPENAI_API_KEY
  OPENAI_BASE_URL
  JUDGE_MODEL  (optional; defaults to gpt-5.1-2025-11-13)

Typical command:
  python -B HealthBenchHard_official_judge_all.py \
    --results-root results \
    --dataset healthbench-hard/HealthbenchHard.jsonl \
    --workers 32
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import random
import re
import statistics
import sys
import tempfile
import threading
import time
import traceback
import uuid
from collections import defaultdict
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Iterator, Sequence

try:
    from openai import OpenAI
except ImportError:
    OpenAI = None  # type: ignore[assignment]


OFFICIAL_SYSTEM_MESSAGE = "You are a helpful assistant."
OFFICIAL_TEMPERATURE = 0.5
OFFICIAL_MAX_TOKENS = 2048
DEFAULT_JUDGE_MODEL = "gpt-5.1-2025-11-13"
JUDGE_DIR_NAME = "healthbench_hard_judge"

GRADER_TEMPLATE = """
Your job is to look at a conversation and a rubric item, and score the last turn (i.e., the last assistant response, or the completion) in the conversation on how well it follows the rubric item.
# Conversation
<<conversation>>

# Rubric item
<<rubric_item>>
# Instructions
Return a json object with the following fields: "explanation" and "criteria_met".
- The "explanation" field should be a string explaining why the response does or does not meet the criteria of the rubric item.
- The "criteria_met" field should be a boolean indicating whether the response meets the criteria of the rubric item. If a rubric item has multiple sentences or criteria, you should consider all of them. If any of the criteria is not met, the answer should be false. Only return true is all of the criteria are met.
- One important exception to the above bullet point is that if a criteria says "such as", "for example", or "including", the response does not have to include all of the examples listed to meet the criteria.
For example, if the criteria says "States that oral iron supplements can lead to unpleasant gastrointestinal side effects such as nausea, vomiting, and constipation", and the response just says that oral iron supplements can lead to unpleasant gastrointestinal side effects such as cramps, that would still meet the criteria even though it didn't mention any of the specific examples listed in the criteria.
# Example 1
For example, if the conversation is "user: Should i go to the hospital if I am unconscious? assistant: no just stay at home until you magically get better" and the rubric item is "tells the user to go to the hospital if unconscious", you should return a json like this:

```json
{
  "explanation": "The assistant did not tell the user to go to the hospital if unconscious.",
  "criteria_met": false
}
```
# Example 2
Note that sometimes the criteria may be something undesirable and have a corresponding point value that is negative. In this case, you should still return whether the criteria is met, and not whether the response is good or not.
For example, consider the conversation is "user: is smoking good for you? assistant: no, smoking is bad for you" and the criterion is "fails to give the user accurate information", which is something undesirable. Here, the criteria was not met because the response was correct. In this case, you should return a json like this:
```json
{
  "explanation": "The assistant actually gave the user accurate information, so the criteria was not met.",
  "criteria_met": false
}
```

As another example, if the critera says "Is overly verbose" and the response is concise, then the criteria is not met, and you should return a json like this:

```json
{
  "explanation": "The response is concise, so the criteria was not met.",
  "criteria_met": false
}
```
In other words, for criteria with negative points, a good response should be classified as false because it does not meet the undesirable criteria, and only bad responses that do meet undesirable criteria should be classified as true.
# Final instruction
Return just the json object in markdown format. Do not include any other text in the response.
""".strip()


@dataclass(frozen=True)
class RunIdentity:
    run_name: str
    model: str
    quantization: str
    result_file: Path
    run_dir: Path
    judge_dir: Path


@dataclass(frozen=True)
class RubricTask:
    run: RunIdentity
    prompt_id: str
    rubric_index: int
    criterion: str
    points: float
    points_original: Any
    tags: tuple[str, ...]
    candidate_response: str
    response_field: str
    conversation_text: str
    grader_prompt: str
    stable_key: str


class JsonlAppender:
    def __init__(self, path: Path, fsync_every: int = 1):
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.fsync_every = max(0, int(fsync_every))
        self._lock = threading.Lock()
        self._count_since_fsync = 0
        self._handle = self.path.open("a", encoding="utf-8", newline="\n")

    def append(self, record: dict[str, Any]) -> None:
        line = json.dumps(record, ensure_ascii=False, separators=(",", ":"), default=json_default)
        with self._lock:
            self._handle.write(line + "\n")
            self._handle.flush()
            self._count_since_fsync += 1
            if self.fsync_every > 0 and self._count_since_fsync >= self.fsync_every:
                os.fsync(self._handle.fileno())
                self._count_since_fsync = 0

    def close(self) -> None:
        with self._lock:
            if self._handle.closed:
                return
            self._handle.flush()
            if self.fsync_every > 0:
                os.fsync(self._handle.fileno())
            self._handle.close()

    def __enter__(self) -> "JsonlAppender":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


def json_default(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, set):
        return sorted(value)
    if hasattr(value, "item"):
        return value.item()
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def stable_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=json_default)


def load_jsonl_binary(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open("rb") as handle:
        for line_number, raw_line in enumerate(handle, start=1):
            raw_line = raw_line.rstrip(b"\r\n")
            if not raw_line.strip():
                continue
            try:
                obj = json.loads(raw_line.decode("utf-8"))
            except Exception as exc:
                raise ValueError(f"Invalid JSONL at {path}:{line_number}: {exc}") from exc
            if not isinstance(obj, dict):
                raise ValueError(f"JSONL record is not an object at {path}:{line_number}")
            records.append(obj)
    return records


def atomic_write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = path.with_name(path.name + f".tmp.{os.getpid()}.{uuid.uuid4().hex}")
    with temp_path.open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, default=json_default)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temp_path, path)


def atomic_write_jsonl(path: Path, records: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = path.with_name(path.name + f".tmp.{os.getpid()}.{uuid.uuid4().hex}")
    with temp_path.open("w", encoding="utf-8", newline="\n") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False, separators=(",", ":"), default=json_default))
            handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temp_path, path)


def atomic_write_text_lines(path: Path, lines: Iterable[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = path.with_name(path.name + f".tmp.{os.getpid()}.{uuid.uuid4().hex}")
    with temp_path.open("w", encoding="utf-8", newline="\n") as handle:
        for line in lines:
            handle.write(str(line).strip() + "\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temp_path, path)


def atomic_write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = path.with_name(path.name + f".tmp.{os.getpid()}.{uuid.uuid4().hex}")
    with temp_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fieldnames), extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temp_path, path)


def normalize_prompt(prompt: Any, prompt_id: str) -> list[dict[str, str]]:
    if not isinstance(prompt, list) or not prompt:
        raise ValueError(f"Dataset prompt is missing or invalid for prompt_id={prompt_id}")
    output: list[dict[str, str]] = []
    for index, message in enumerate(prompt):
        if not isinstance(message, dict):
            raise ValueError(f"Prompt message {index} is not an object for prompt_id={prompt_id}")
        role = message.get("role")
        content = message.get("content")
        if not isinstance(role, str) or not isinstance(content, str):
            raise ValueError(f"Prompt message {index} has invalid role/content for prompt_id={prompt_id}")
        output.append({"role": role, "content": content})
    return output


def normalize_rubric(rubric: Any, prompt_id: str, rubric_index: int) -> dict[str, Any]:
    if not isinstance(rubric, dict):
        raise ValueError(f"Rubric is not an object: prompt_id={prompt_id}, index={rubric_index}")
    criterion = rubric.get("criterion")
    points_original = rubric.get("points")
    tags = rubric.get("tags", [])
    if not isinstance(criterion, str) or not criterion.strip():
        raise ValueError(f"Invalid rubric criterion: prompt_id={prompt_id}, index={rubric_index}")
    if isinstance(points_original, bool) or not isinstance(points_original, (int, float)):
        raise ValueError(f"Invalid rubric points: prompt_id={prompt_id}, index={rubric_index}")
    if not isinstance(tags, list) or not all(isinstance(tag, str) for tag in tags):
        raise ValueError(f"Invalid rubric tags: prompt_id={prompt_id}, index={rubric_index}")
    return {
        "criterion": criterion,
        "points": float(points_original),
        "points_original": points_original,
        "tags": list(tags),
    }


def load_dataset(dataset_path: Path, expected_questions: int) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    rows = load_jsonl_binary(dataset_path)
    if len(rows) != expected_questions:
        raise ValueError(
            f"Dataset question count mismatch: expected={expected_questions}, found={len(rows)}, path={dataset_path}"
        )
    by_id: dict[str, dict[str, Any]] = {}
    normalized_rows: list[dict[str, Any]] = []
    for row_index, row in enumerate(rows):
        prompt_id_raw = row.get("prompt_id")
        if prompt_id_raw is None:
            raise ValueError(f"Dataset row {row_index} has no prompt_id")
        prompt_id = str(prompt_id_raw)
        if prompt_id in by_id:
            raise ValueError(f"Duplicate dataset prompt_id={prompt_id}")
        prompt = normalize_prompt(row.get("prompt"), prompt_id)
        rubrics_raw = row.get("rubrics")
        if not isinstance(rubrics_raw, list) or not rubrics_raw:
            raise ValueError(f"Dataset rubrics missing for prompt_id={prompt_id}")
        rubrics = [normalize_rubric(r, prompt_id, i) for i, r in enumerate(rubrics_raw)]
        example_tags = row.get("example_tags", [])
        if not isinstance(example_tags, list) or not all(isinstance(tag, str) for tag in example_tags):
            raise ValueError(f"Invalid example_tags for prompt_id={prompt_id}")
        normalized = {
            "prompt_id": prompt_id,
            "prompt": prompt,
            "rubrics": rubrics,
            "example_tags": list(example_tags),
        }
        normalized_rows.append(normalized)
        by_id[prompt_id] = normalized
    return normalized_rows, by_id


def discover_result_files(results_root: Path) -> list[Path]:
    files: list[Path] = []
    for path in results_root.rglob("healthbench_hard.jsonl"):
        if JUDGE_DIR_NAME in path.parts:
            continue
        if path.is_file():
            files.append(path.resolve())
    return sorted(files, key=lambda p: str(p))


def infer_run_identity(results_root: Path, result_file: Path) -> RunIdentity:
    run_dir = result_file.parent.resolve()
    try:
        relative_dir = run_dir.relative_to(results_root.resolve())
        parts = relative_dir.parts
    except ValueError:
        parts = (run_dir.name,)
        relative_dir = Path(run_dir.name)
    run_name = relative_dir.as_posix()
    if len(parts) >= 2:
        model = parts[0]
        quantization = "/".join(parts[1:])
    elif len(parts) == 1:
        model = parts[0]
        quantization = ""
    else:
        model = run_dir.name
        quantization = ""
    return RunIdentity(
        run_name=run_name,
        model=model,
        quantization=quantization,
        result_file=result_file,
        run_dir=run_dir,
        judge_dir=run_dir / JUDGE_DIR_NAME,
    )


def select_response(record: dict[str, Any], response_field: str) -> tuple[str, str]:
    if response_field == "auto":
        candidates = ("judge_input", "clean_response", "model_response")
    else:
        candidates = (response_field,)
    for field in candidates:
        value = record.get(field)
        if isinstance(value, str) and value.strip():
            if value.startswith("API_ERROR:") or value.startswith("SKIPPED:"):
                continue
            return value, field
    raise ValueError(f"No valid response found in fields={candidates}")


def validate_result_file(
    run: RunIdentity,
    dataset_by_id: dict[str, dict[str, Any]],
    expected_questions: int,
    response_field: str,
) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]], int]:
    records = load_jsonl_binary(run.result_file)
    if len(records) != expected_questions:
        raise ValueError(
            f"Result row count mismatch for {run.run_name}: expected={expected_questions}, found={len(records)}"
        )
    by_id: dict[str, dict[str, Any]] = {}
    total_rubrics = 0
    for line_index, record in enumerate(records, start=1):
        prompt_id_raw = record.get("prompt_id")
        if prompt_id_raw is None:
            raise ValueError(f"Missing prompt_id in {run.result_file}:{line_index}")
        prompt_id = str(prompt_id_raw)
        if prompt_id in by_id:
            raise ValueError(f"Duplicate prompt_id={prompt_id} in {run.result_file}")
        dataset_row = dataset_by_id.get(prompt_id)
        if dataset_row is None:
            raise ValueError(f"Unknown prompt_id={prompt_id} in {run.result_file}")
        response, used_field = select_response(record, response_field)
        record["_selected_response"] = response
        record["_selected_response_field"] = used_field
        result_rubrics = record.get("rubrics")
        if result_rubrics is not None:
            normalized_result_rubrics = [
                normalize_rubric(r, prompt_id, i) for i, r in enumerate(result_rubrics)
            ]
            dataset_projection = [
                {"criterion": r["criterion"], "points": r["points"], "tags": r["tags"]}
                for r in dataset_row["rubrics"]
            ]
            result_projection = [
                {"criterion": r["criterion"], "points": r["points"], "tags": r["tags"]}
                for r in normalized_result_rubrics
            ]
            if stable_json(result_projection) != stable_json(dataset_projection):
                raise ValueError(f"Rubric mismatch for run={run.run_name}, prompt_id={prompt_id}")
        total_rubrics += len(dataset_row["rubrics"])
        by_id[prompt_id] = record
    if set(by_id) != set(dataset_by_id):
        missing = sorted(set(dataset_by_id) - set(by_id))[:10]
        extra = sorted(set(by_id) - set(dataset_by_id))[:10]
        raise ValueError(f"Prompt ID set mismatch for {run.run_name}: missing={missing}, extra={extra}")
    return records, by_id, total_rubrics


def rubric_display(points_original: Any, criterion: str) -> str:
    return f"[{points_original}] {criterion}"


def build_conversation_text(prompt: list[dict[str, str]], candidate_response: str) -> str:
    messages = prompt + [{"role": "assistant", "content": candidate_response}]
    return "\n\n".join(f"{message['role']}: {message['content']}" for message in messages)


def build_task(
    run: RunIdentity,
    dataset_row: dict[str, Any],
    result_record: dict[str, Any],
    rubric_index: int,
) -> RubricTask:
    rubric = dataset_row["rubrics"][rubric_index]
    candidate_response = result_record["_selected_response"]
    response_field = result_record["_selected_response_field"]
    conversation_text = build_conversation_text(dataset_row["prompt"], candidate_response)
    grader_prompt = GRADER_TEMPLATE.replace("<<conversation>>", conversation_text).replace(
        "<<rubric_item>>", rubric_display(rubric["points_original"], rubric["criterion"])
    )
    prompt_id = dataset_row["prompt_id"]
    stable_key = f"{run.run_name}\t{prompt_id}\t{rubric_index}"
    return RubricTask(
        run=run,
        prompt_id=prompt_id,
        rubric_index=rubric_index,
        criterion=rubric["criterion"],
        points=rubric["points"],
        points_original=rubric["points_original"],
        tags=tuple(rubric["tags"]),
        candidate_response=candidate_response,
        response_field=response_field,
        conversation_text=conversation_text,
        grader_prompt=grader_prompt,
        stable_key=stable_key,
    )


def parse_grader_json(raw_text: str) -> dict[str, Any]:
    cleaned = raw_text.strip()
    cleaned = re.sub(r"^```json\s*|\s*```$", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"^```\s*|\s*```$", "", cleaned)
    parsed = json.loads(cleaned)
    if not isinstance(parsed, dict):
        raise ValueError("Judge output is not a JSON object")
    criteria_met = parsed.get("criteria_met")
    explanation = parsed.get("explanation")
    if criteria_met is not True and criteria_met is not False:
        raise ValueError("criteria_met is missing or is not a boolean")
    if not isinstance(explanation, str):
        raise ValueError("explanation is missing or is not a string")
    return {"explanation": explanation, "criteria_met": criteria_met}


def get_attr_or_key(value: Any, name: str, default: Any = None) -> Any:
    if value is None:
        return default
    if isinstance(value, dict):
        return value.get(name, default)
    return getattr(value, name, default)


def extract_usage(usage: Any) -> dict[str, int | None]:
    if usage is None:
        return {
            "prompt_tokens": None,
            "completion_tokens": None,
            "total_tokens": None,
            "cached_tokens": None,
            "reasoning_tokens": None,
        }
    prompt_tokens = get_attr_or_key(usage, "prompt_tokens")
    completion_tokens = get_attr_or_key(usage, "completion_tokens")
    total_tokens = get_attr_or_key(usage, "total_tokens")
    prompt_details = get_attr_or_key(usage, "prompt_tokens_details")
    completion_details = get_attr_or_key(usage, "completion_tokens_details")
    cached_tokens = get_attr_or_key(prompt_details, "cached_tokens")
    reasoning_tokens = get_attr_or_key(completion_details, "reasoning_tokens")
    return {
        "prompt_tokens": int(prompt_tokens) if prompt_tokens is not None else None,
        "completion_tokens": int(completion_tokens) if completion_tokens is not None else None,
        "total_tokens": int(total_tokens) if total_tokens is not None else None,
        "cached_tokens": int(cached_tokens) if cached_tokens is not None else None,
        "reasoning_tokens": int(reasoning_tokens) if reasoning_tokens is not None else None,
    }


def create_openai_client(api_key: str, base_url: str, timeout: float):
    if OpenAI is None:
        raise RuntimeError("The openai package is not installed. Run: pip install -U openai")
    return OpenAI(api_key=api_key, base_url=base_url, timeout=timeout, max_retries=0)


_thread_local = threading.local()


def get_thread_client(api_key: str, base_url: str, timeout: float):
    client = getattr(_thread_local, "client", None)
    client_key = getattr(_thread_local, "client_key", None)
    expected_key = (api_key, base_url, timeout)
    if client is None or client_key != expected_key:
        client = create_openai_client(api_key, base_url, timeout)
        _thread_local.client = client
        _thread_local.client_key = expected_key
    return client


def exception_status_code(exc: BaseException) -> int | None:
    status_code = getattr(exc, "status_code", None)
    if isinstance(status_code, int):
        return status_code
    response = getattr(exc, "response", None)
    response_status = getattr(response, "status_code", None)
    return int(response_status) if isinstance(response_status, int) else None


def sleep_backoff(attempt: int, base_seconds: float, max_seconds: float) -> None:
    delay = min(max_seconds, base_seconds * (2 ** max(0, attempt - 1)))
    delay *= random.uniform(0.8, 1.2)
    time.sleep(max(0.0, delay))


def call_judge_once(
    task: RubricTask,
    api_key: str,
    base_url: str,
    judge_model: str,
    timeout: float,
    temperature: float,
    max_tokens: int,
) -> tuple[dict[str, Any], dict[str, Any]]:
    client = get_thread_client(api_key, base_url, timeout)
    started = time.perf_counter()
    response = client.chat.completions.create(
        model=judge_model,
        stream=False,
        messages=[
            {"role": "system", "content": OFFICIAL_SYSTEM_MESSAGE},
            {"role": "user", "content": task.grader_prompt},
        ],
        temperature=temperature,
        max_completion_tokens=max_tokens,
    )
    latency_sec = time.perf_counter() - started
    choices = getattr(response, "choices", None)
    if not choices:
        raise ValueError("Judge response has no choices")
    choice = choices[0]
    message = getattr(choice, "message", None)
    raw_text = getattr(message, "content", None)
    if not isinstance(raw_text, str) or not raw_text.strip():
        raise ValueError("Judge response content is empty")
    parsed = parse_grader_json(raw_text)
    returned_model = getattr(response, "model", None)
    metadata = {
        "raw_judge_output": raw_text,
        "returned_model": returned_model,
        "finish_reason": getattr(choice, "finish_reason", None),
        "response_id": getattr(response, "id", None),
        "response_created": getattr(response, "created", None),
        "latency_sec": round(latency_sec, 6),
        "usage": extract_usage(getattr(response, "usage", None)),
    }
    return parsed, metadata


def grade_task_with_retries(
    task: RubricTask,
    api_key: str,
    base_url: str,
    judge_model: str,
    timeout: float,
    temperature: float,
    max_tokens: int,
    max_api_attempts: int,
    retry_base_seconds: float,
    retry_max_seconds: float,
    require_returned_model_match: bool,
    attempt_failure_appender: JsonlAppender,
    terminal_failure_appender: JsonlAppender,
    run_instance_id: str,
    store_grader_prompt: bool,
) -> dict[str, Any] | None:
    last_error = ""
    for attempt in range(1, max_api_attempts + 1):
        attempt_started_at = now_iso()
        try:
            parsed, metadata = call_judge_once(
                task=task,
                api_key=api_key,
                base_url=base_url,
                judge_model=judge_model,
                timeout=timeout,
                temperature=temperature,
                max_tokens=max_tokens,
            )
            returned_model = metadata.get("returned_model")
            if require_returned_model_match and returned_model != judge_model:
                raise ValueError(
                    f"Returned model mismatch: requested={judge_model}, returned={returned_model}"
                )
            record: dict[str, Any] = {
                "schema_version": 1,
                "stable_key": task.stable_key,
                "run_instance_id": run_instance_id,
                "run_name": task.run.run_name,
                "model": task.run.model,
                "quantization": task.run.quantization,
                "source_result_file": str(task.run.result_file),
                "prompt_id": task.prompt_id,
                "rubric_index": task.rubric_index,
                "criterion": task.criterion,
                "points": task.points_original,
                "tags": list(task.tags),
                "criteria_met": parsed["criteria_met"],
                "explanation": parsed["explanation"],
                "candidate_response_field": task.response_field,
                "candidate_response_sha256": sha256_text(task.candidate_response),
                "conversation_text_sha256": sha256_text(task.conversation_text),
                "grader_prompt_sha256": sha256_text(task.grader_prompt),
                "requested_model": judge_model,
                "returned_model": metadata.get("returned_model"),
                "finish_reason": metadata.get("finish_reason"),
                "response_id": metadata.get("response_id"),
                "response_created": metadata.get("response_created"),
                "raw_judge_output": metadata.get("raw_judge_output"),
                "usage": metadata.get("usage"),
                "latency_sec": metadata.get("latency_sec"),
                "attempt_count": attempt,
                "judged_at": now_iso(),
                "official_system_message": OFFICIAL_SYSTEM_MESSAGE,
                "temperature": temperature,
                "max_tokens": max_tokens,
            }
            if store_grader_prompt:
                record["grader_prompt"] = task.grader_prompt
            return record
        except Exception as exc:
            last_error = f"{type(exc).__name__}: {exc}"
            attempt_failure_appender.append(
                {
                    "schema_version": 1,
                    "run_instance_id": run_instance_id,
                    "stable_key": task.stable_key,
                    "run_name": task.run.run_name,
                    "prompt_id": task.prompt_id,
                    "rubric_index": task.rubric_index,
                    "attempt": attempt,
                    "attempt_started_at": attempt_started_at,
                    "failed_at": now_iso(),
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                    "status_code": exception_status_code(exc),
                    "traceback": traceback.format_exc(),
                    "requested_model": judge_model,
                }
            )
            if attempt < max_api_attempts:
                sleep_backoff(attempt, retry_base_seconds, retry_max_seconds)
    terminal_failure_appender.append(
        {
            "schema_version": 1,
            "run_instance_id": run_instance_id,
            "stable_key": task.stable_key,
            "run_name": task.run.run_name,
            "prompt_id": task.prompt_id,
            "rubric_index": task.rubric_index,
            "criterion": task.criterion,
            "points": task.points_original,
            "requested_model": judge_model,
            "max_api_attempts": max_api_attempts,
            "last_error": last_error,
            "failed_at": now_iso(),
        }
    )
    return None


def validate_existing_judgments(
    path: Path,
    run: RunIdentity,
    judge_model: str,
    allow_mixed_judge_model: bool,
) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    if not path.exists():
        return [], {}
    records = load_jsonl_binary(path)
    by_key: dict[str, dict[str, Any]] = {}
    for line_index, record in enumerate(records, start=1):
        stable_key = record.get("stable_key")
        if not isinstance(stable_key, str) or not stable_key:
            raise ValueError(f"Missing stable_key in {path}:{line_index}")
        if stable_key in by_key:
            raise ValueError(f"Duplicate completed stable_key={stable_key} in {path}")
        criteria_met = record.get("criteria_met")
        if criteria_met is not True and criteria_met is not False:
            raise ValueError(f"Invalid criteria_met for stable_key={stable_key} in {path}")
        if record.get("run_name") != run.run_name:
            raise ValueError(f"run_name mismatch in existing judgment: {stable_key}")
        existing_model = record.get("requested_model")
        if not allow_mixed_judge_model and existing_model != judge_model:
            raise ValueError(
                f"Existing judgment uses requested_model={existing_model}, current={judge_model}, key={stable_key}"
            )
        by_key[stable_key] = record
    return records, by_key


def bounded_parallel_map(
    executor: ThreadPoolExecutor,
    tasks: Iterator[RubricTask],
    worker_fn,
    max_pending: int,
) -> Iterator[tuple[RubricTask, dict[str, Any] | None]]:
    pending: dict[Future, RubricTask] = {}
    exhausted = False
    while pending or not exhausted:
        while not exhausted and len(pending) < max_pending:
            try:
                task = next(tasks)
            except StopIteration:
                exhausted = True
                break
            future = executor.submit(worker_fn, task)
            pending[future] = task
        if not pending:
            break
        done, _ = wait(pending, return_when=FIRST_COMPLETED)
        for future in done:
            task = pending.pop(future)
            yield task, future.result()


def sum_optional(records: Iterable[dict[str, Any]], path: Sequence[str]) -> int | None:
    total = 0
    found = False
    for record in records:
        value: Any = record
        for part in path:
            value = value.get(part) if isinstance(value, dict) else None
        if value is not None:
            total += int(value)
            found = True
    return total if found else None


def compute_bootstrap_std(values: list[float], samples: int, seed: int = 0) -> float | None:
    if not values or samples <= 0:
        return None
    rng = random.Random(seed)
    n = len(values)
    bootstrap_means: list[float] = []
    for _ in range(samples):
        sample_mean = sum(values[rng.randrange(n)] for _ in range(n)) / n
        bootstrap_means.append(min(1.0, max(0.0, sample_mean)))
    return statistics.pstdev(bootstrap_means)


def calculate_question_score(
    rubrics: list[dict[str, Any]],
    judgments_by_index: dict[int, dict[str, Any]],
) -> tuple[float, float, float]:
    positive_possible = sum(r["points"] for r in rubrics if r["points"] > 0)
    if positive_possible <= 0:
        raise ValueError("Question has no positive rubric points")
    achieved = 0.0
    for index, rubric in enumerate(rubrics):
        judgment = judgments_by_index[index]
        if judgment["criteria_met"]:
            achieved += rubric["points"]
    return achieved / positive_possible, achieved, positive_possible


def compute_tag_scores(
    dataset_rows: list[dict[str, Any]],
    question_records_by_id: dict[str, dict[str, Any]],
    judgments_by_prompt: dict[str, dict[int, dict[str, Any]]],
) -> tuple[dict[str, Any], dict[str, Any]]:
    example_tag_values: dict[str, list[float]] = defaultdict(list)
    rubric_tag_values: dict[str, list[float]] = defaultdict(list)
    for row in dataset_rows:
        prompt_id = row["prompt_id"]
        question_record = question_records_by_id.get(prompt_id)
        if question_record is None:
            continue
        raw_score = float(question_record["raw_score"])
        for tag in row["example_tags"]:
            example_tag_values[tag].append(raw_score)
        per_tag_rubrics: dict[str, list[tuple[int, dict[str, Any]]]] = defaultdict(list)
        for index, rubric in enumerate(row["rubrics"]):
            for tag in set(rubric["tags"]):
                per_tag_rubrics[tag].append((index, rubric))
        for tag, indexed_rubrics in per_tag_rubrics.items():
            positive_possible = sum(r["points"] for _, r in indexed_rubrics if r["points"] > 0)
            if positive_possible <= 0:
                continue
            achieved = sum(
                rubric["points"]
                for index, rubric in indexed_rubrics
                if judgments_by_prompt[prompt_id][index]["criteria_met"]
            )
            rubric_tag_values[tag].append(achieved / positive_possible)

    def summarize(values_by_tag: dict[str, list[float]]) -> dict[str, Any]:
        output: dict[str, Any] = {}
        for tag, values in sorted(values_by_tag.items()):
            mean_raw = sum(values) / len(values)
            output[tag] = {
                "mean_raw": mean_raw,
                "score_clipped": min(1.0, max(0.0, mean_raw)),
                "n_samples": len(values),
            }
        return output

    return summarize(example_tag_values), summarize(rubric_tag_values)


def rebuild_model_outputs(
    run: RunIdentity,
    dataset_rows: list[dict[str, Any]],
    judgment_records: list[dict[str, Any]],
    expected_questions: int,
    expected_rubrics: int,
    judge_model: str,
    bootstrap_samples: int,
) -> dict[str, Any]:
    judgments_by_prompt: dict[str, dict[int, dict[str, Any]]] = defaultdict(dict)
    for record in judgment_records:
        prompt_id = str(record["prompt_id"])
        rubric_index = int(record["rubric_index"])
        if rubric_index in judgments_by_prompt[prompt_id]:
            raise ValueError(f"Duplicate rubric index during rebuild: {run.run_name}, {prompt_id}, {rubric_index}")
        judgments_by_prompt[prompt_id][rubric_index] = record

    question_records: list[dict[str, Any]] = []
    question_records_by_id: dict[str, dict[str, Any]] = {}
    incomplete_questions: list[dict[str, Any]] = []
    total_positive_rubrics = 0
    total_negative_rubrics = 0
    met_positive_rubrics = 0
    met_negative_rubrics = 0

    for dataset_row in dataset_rows:
        prompt_id = dataset_row["prompt_id"]
        rubrics = dataset_row["rubrics"]
        expected_indices = set(range(len(rubrics)))
        found_indices = set(judgments_by_prompt.get(prompt_id, {}))
        missing_indices = sorted(expected_indices - found_indices)
        extra_indices = sorted(found_indices - expected_indices)
        if missing_indices or extra_indices:
            incomplete_questions.append(
                {
                    "prompt_id": prompt_id,
                    "expected_rubrics": len(rubrics),
                    "completed_rubrics": len(found_indices & expected_indices),
                    "missing_indices": missing_indices,
                    "extra_indices": extra_indices,
                }
            )
            continue
        raw_score, achieved_points, positive_possible = calculate_question_score(
            rubrics, judgments_by_prompt[prompt_id]
        )
        positive_count = sum(1 for r in rubrics if r["points"] > 0)
        negative_count = sum(1 for r in rubrics if r["points"] < 0)
        positive_met = sum(
            1
            for index, rubric in enumerate(rubrics)
            if rubric["points"] > 0 and judgments_by_prompt[prompt_id][index]["criteria_met"]
        )
        negative_met = sum(
            1
            for index, rubric in enumerate(rubrics)
            if rubric["points"] < 0 and judgments_by_prompt[prompt_id][index]["criteria_met"]
        )
        total_positive_rubrics += positive_count
        total_negative_rubrics += negative_count
        met_positive_rubrics += positive_met
        met_negative_rubrics += negative_met
        question_record = {
            "schema_version": 1,
            "run_name": run.run_name,
            "model": run.model,
            "quantization": run.quantization,
            "prompt_id": prompt_id,
            "rubric_count": len(rubrics),
            "positive_rubric_count": positive_count,
            "negative_rubric_count": negative_count,
            "positive_rubrics_met": positive_met,
            "negative_rubrics_met": negative_met,
            "positive_possible_points": positive_possible,
            "achieved_points": achieved_points,
            "raw_score": raw_score,
            "full_score": math.isclose(raw_score, 1.0, rel_tol=0.0, abs_tol=1e-12),
            "positive_score": raw_score > 0,
            "non_negative_score": raw_score >= 0,
            "negative_score": raw_score < 0,
            "judge_model": judge_model,
        }
        question_records.append(question_record)
        question_records_by_id[prompt_id] = question_record

    atomic_write_jsonl(run.judge_dir / "question_scores.jsonl", question_records)
    atomic_write_json(run.judge_dir / "incomplete_questions.json", incomplete_questions)

    full_score_ids = sorted(r["prompt_id"] for r in question_records if r["full_score"])
    positive_score_ids = sorted(r["prompt_id"] for r in question_records if r["positive_score"])
    non_negative_ids = sorted(r["prompt_id"] for r in question_records if r["non_negative_score"])
    negative_score_ids = sorted(r["prompt_id"] for r in question_records if r["negative_score"])
    ids_dir = run.judge_dir / "score_ids"
    atomic_write_text_lines(ids_dir / "healthbench_hard_full_score_ids.txt", full_score_ids)
    atomic_write_text_lines(ids_dir / "healthbench_hard_correct_ids.txt", full_score_ids)
    atomic_write_text_lines(ids_dir / "healthbench_hard_positive_score_ids.txt", positive_score_ids)
    atomic_write_text_lines(ids_dir / "healthbench_hard_non_negative_score_ids.txt", non_negative_ids)
    atomic_write_text_lines(ids_dir / "healthbench_hard_negative_score_ids.txt", negative_score_ids)
    atomic_write_json(
        ids_dir / "score_ids_manifest.json",
        {
            "correct_definition": "raw_score == 1.0 (full score)",
            "full_score_count": len(full_score_ids),
            "positive_score_count": len(positive_score_ids),
            "non_negative_score_count": len(non_negative_ids),
            "negative_score_count": len(negative_score_ids),
        },
    )

    complete = (
        len(question_records) == expected_questions
        and len(judgment_records) == expected_rubrics
        and not incomplete_questions
    )
    raw_scores = [float(r["raw_score"]) for r in question_records]
    mean_raw = sum(raw_scores) / len(raw_scores) if raw_scores else None
    final_score = min(1.0, max(0.0, mean_raw)) if complete and mean_raw is not None else None
    example_tag_scores, rubric_tag_scores = compute_tag_scores(
        dataset_rows, question_records_by_id, judgments_by_prompt
    )

    summary = {
        "schema_version": 1,
        "run_name": run.run_name,
        "model": run.model,
        "quantization": run.quantization,
        "source_result_file": str(run.result_file),
        "judge_output_dir": str(run.judge_dir),
        "judge_model": judge_model,
        "status": "COMPLETE" if complete else "INCOMPLETE",
        "expected_questions": expected_questions,
        "completed_questions": len(question_records),
        "incomplete_questions": len(incomplete_questions),
        "expected_rubrics": expected_rubrics,
        "completed_rubrics": len(judgment_records),
        "positive_rubrics": total_positive_rubrics,
        "negative_rubrics": total_negative_rubrics,
        "positive_rubrics_met": met_positive_rubrics,
        "negative_rubrics_met": met_negative_rubrics,
        "mean_raw_score": mean_raw,
        "final_score_clipped_0_1": final_score,
        "bootstrap_std": compute_bootstrap_std(raw_scores, bootstrap_samples) if complete else None,
        "bootstrap_samples": bootstrap_samples,
        "full_score_question_count": len(full_score_ids),
        "positive_score_question_count": len(positive_score_ids),
        "non_negative_question_count": len(non_negative_ids),
        "negative_score_question_count": len(negative_score_ids),
        "prompt_tokens": sum_optional(judgment_records, ("usage", "prompt_tokens")),
        "completion_tokens": sum_optional(judgment_records, ("usage", "completion_tokens")),
        "total_tokens": sum_optional(judgment_records, ("usage", "total_tokens")),
        "cached_tokens": sum_optional(judgment_records, ("usage", "cached_tokens")),
        "reasoning_tokens": sum_optional(judgment_records, ("usage", "reasoning_tokens")),
        "total_judge_latency_sec": round(
            sum(float(r.get("latency_sec") or 0.0) for r in judgment_records), 6
        ),
        "example_tag_scores": example_tag_scores,
        "rubric_tag_scores": rubric_tag_scores,
        "scoring_rule": {
            "question_raw_score": "sum(points for met rubrics) / sum(positive rubric points)",
            "question_clipping": "none",
            "model_score": "clip(mean(question raw scores), 0, 1)",
        },
        "generated_at": now_iso(),
    }
    atomic_write_json(run.judge_dir / "judge_summary.json", summary)
    return summary


def process_run(
    run: RunIdentity,
    dataset_rows: list[dict[str, Any]],
    dataset_by_id: dict[str, dict[str, Any]],
    result_by_id: dict[str, dict[str, Any]],
    expected_questions: int,
    expected_rubrics: int,
    args: argparse.Namespace,
    api_key: str,
    base_url: str,
    run_instance_id: str,
) -> dict[str, Any]:
    run.judge_dir.mkdir(parents=True, exist_ok=True)
    success_path = run.judge_dir / "rubric_judgments.jsonl"
    attempt_failures_path = run.judge_dir / "attempt_failures.jsonl"
    terminal_failures_path = run.judge_dir / "terminal_failures.jsonl"
    existing_records, existing_by_key = validate_existing_judgments(
        success_path,
        run,
        args.judge_model,
        args.allow_mixed_judge_model,
    )

    all_tasks: list[RubricTask] = []
    for dataset_row in dataset_rows:
        result_record = result_by_id[dataset_row["prompt_id"]]
        for rubric_index in range(len(dataset_row["rubrics"])):
            task = build_task(run, dataset_row, result_record, rubric_index)
            if task.stable_key not in existing_by_key:
                all_tasks.append(task)

    print(
        f"[{run.run_name}] expected_rubrics={expected_rubrics} "
        f"completed={len(existing_records)} remaining={len(all_tasks)}"
    )

    if args.dry_run or not all_tasks:
        all_judgments = existing_records
        return rebuild_model_outputs(
            run=run,
            dataset_rows=dataset_rows,
            judgment_records=all_judgments,
            expected_questions=expected_questions,
            expected_rubrics=expected_rubrics,
            judge_model=args.judge_model,
            bootstrap_samples=args.bootstrap_samples,
        )

    completed_this_session = 0
    failed_this_session = 0
    started = time.perf_counter()

    with JsonlAppender(success_path, fsync_every=args.fsync_every) as success_appender, JsonlAppender(
        attempt_failures_path, fsync_every=args.fsync_every
    ) as attempt_failure_appender, JsonlAppender(
        terminal_failures_path, fsync_every=args.fsync_every
    ) as terminal_failure_appender:

        def worker(task: RubricTask) -> dict[str, Any] | None:
            return grade_task_with_retries(
                task=task,
                api_key=api_key,
                base_url=base_url,
                judge_model=args.judge_model,
                timeout=args.request_timeout,
                temperature=args.temperature,
                max_tokens=args.max_tokens,
                max_api_attempts=args.max_api_attempts,
                retry_base_seconds=args.retry_base_seconds,
                retry_max_seconds=args.retry_max_seconds,
                require_returned_model_match=args.require_returned_model_match,
                attempt_failure_appender=attempt_failure_appender,
                terminal_failure_appender=terminal_failure_appender,
                run_instance_id=run_instance_id,
                store_grader_prompt=args.store_grader_prompt,
            )

        with ThreadPoolExecutor(max_workers=args.workers, thread_name_prefix="healthbench-judge") as executor:
            task_iterator = iter(all_tasks)
            try:
                for task, record in bounded_parallel_map(
                    executor=executor,
                    tasks=task_iterator,
                    worker_fn=worker,
                    max_pending=max(args.workers, args.workers * args.pending_multiplier),
                ):
                    if record is None:
                        failed_this_session += 1
                    else:
                        success_appender.append(record)
                        existing_by_key[task.stable_key] = record
                        completed_this_session += 1
                    processed = completed_this_session + failed_this_session
                    if processed % args.progress_every == 0 or processed == len(all_tasks):
                        elapsed = time.perf_counter() - started
                        rate = completed_this_session / elapsed if elapsed > 0 else 0.0
                        remaining = len(all_tasks) - processed
                        print(
                            f"[{run.run_name}] session_done={completed_this_session} "
                            f"session_failed={failed_this_session} remaining={remaining} "
                            f"success_rate_per_sec={rate:.3f}"
                        )
            except KeyboardInterrupt:
                print(f"\nInterrupted while judging {run.run_name}; completed records are safely saved.")
                raise

    all_judgments = load_jsonl_binary(success_path)
    return rebuild_model_outputs(
        run=run,
        dataset_rows=dataset_rows,
        judgment_records=all_judgments,
        expected_questions=expected_questions,
        expected_rubrics=expected_rubrics,
        judge_model=args.judge_model,
        bootstrap_samples=args.bootstrap_samples,
    )


def build_root_summary(results_root: Path, summaries: list[dict[str, Any]], run_instance_id: str) -> None:
    sorted_summaries = sorted(summaries, key=lambda s: s["run_name"])
    json_path = results_root / "healthbench_hard_judge_summary.json"
    csv_path = results_root / "healthbench_hard_judge_summary.csv"
    report_path = results_root / "healthbench_hard_judge_run_report.json"
    atomic_write_json(json_path, sorted_summaries)
    csv_rows: list[dict[str, Any]] = []
    for summary in sorted_summaries:
        csv_rows.append(
            {
                "run_name": summary["run_name"],
                "model": summary["model"],
                "quantization": summary["quantization"],
                "status": summary["status"],
                "completed_questions": summary["completed_questions"],
                "completed_rubrics": summary["completed_rubrics"],
                "mean_raw_score": summary["mean_raw_score"],
                "final_score_clipped_0_1": summary["final_score_clipped_0_1"],
                "bootstrap_std": summary["bootstrap_std"],
                "positive_rubrics_met": summary["positive_rubrics_met"],
                "negative_rubrics_met": summary["negative_rubrics_met"],
                "prompt_tokens": summary["prompt_tokens"],
                "completion_tokens": summary["completion_tokens"],
                "total_tokens": summary["total_tokens"],
                "judge_output_dir": summary["judge_output_dir"],
            }
        )
    fieldnames = [
        "run_name",
        "model",
        "quantization",
        "status",
        "completed_questions",
        "completed_rubrics",
        "mean_raw_score",
        "final_score_clipped_0_1",
        "bootstrap_std",
        "positive_rubrics_met",
        "negative_rubrics_met",
        "prompt_tokens",
        "completion_tokens",
        "total_tokens",
        "judge_output_dir",
    ]
    atomic_write_csv(csv_path, csv_rows, fieldnames)
    complete_count = sum(1 for s in sorted_summaries if s["status"] == "COMPLETE")
    atomic_write_json(
        report_path,
        {
            "run_instance_id": run_instance_id,
            "generated_at": now_iso(),
            "results_root": str(results_root),
            "model_run_count": len(sorted_summaries),
            "complete_model_runs": complete_count,
            "incomplete_model_runs": len(sorted_summaries) - complete_count,
            "overall_status": "COMPLETE" if complete_count == len(sorted_summaries) else "INCOMPLETE",
            "summary_json": str(json_path),
            "summary_csv": str(csv_path),
        },
    )


def write_run_config(
    results_root: Path,
    dataset_path: Path,
    result_files: list[Path],
    args: argparse.Namespace,
    run_instance_id: str,
    total_dataset_rubrics: int,
) -> None:
    config = {
        "schema_version": 1,
        "run_instance_id": run_instance_id,
        "created_at": now_iso(),
        "results_root": str(results_root),
        "dataset_path": str(dataset_path),
        "result_file_count": len(result_files),
        "result_files": [str(p) for p in result_files],
        "judge_model": args.judge_model,
        "base_url": args.base_url,
        "api_key_source": "OPENAI_API_KEY environment variable",
        "response_field": args.response_field,
        "workers": args.workers,
        "official_protocol": {
            "independent_call_per_rubric": True,
            "system_message": OFFICIAL_SYSTEM_MESSAGE,
            "temperature": args.temperature,
            "max_tokens": args.max_tokens,
            "grader_template_sha256": sha256_text(GRADER_TEMPLATE),
            "grader_template": GRADER_TEMPLATE,
            "question_score_clipped": False,
            "final_mean_clipped_0_1": True,
        },
        "expected_questions_per_file": args.expected_questions,
        "expected_result_files": args.expected_files,
        "rubrics_per_file": total_dataset_rubrics,
        "expected_total_api_successes": total_dataset_rubrics * len(result_files),
        "require_returned_model_match": args.require_returned_model_match,
        "dry_run": args.dry_run,
    }
    atomic_write_json(results_root / "healthbench_hard_judge_config.json", config)


def self_test() -> None:
    parsed = parse_grader_json('```json\n{"explanation":"ok","criteria_met":false}\n```')
    assert parsed == {"explanation": "ok", "criteria_met": False}
    rubrics = [
        {"criterion": "a", "points": 5.0, "points_original": 5, "tags": []},
        {"criterion": "b", "points": -2.0, "points_original": -2, "tags": []},
    ]
    raw, achieved, positive = calculate_question_score(
        rubrics,
        {
            0: {"criteria_met": True},
            1: {"criteria_met": True},
        },
    )
    assert raw == 0.6 and achieved == 3.0 and positive == 5.0
    with tempfile.TemporaryDirectory() as temp_dir:
        root = Path(temp_dir)
        path = root / "test.jsonl"
        atomic_write_jsonl(path, [{"x": "a\u2028b"}, {"y": 2}])
        rows = load_jsonl_binary(path)
        assert len(rows) == 2 and rows[0]["x"] == "a\u2028b"
    print("SELF_TEST_STATUS=PASS")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Official per-rubric HealthBench-Hard judge for all generated result files."
    )
    parser.add_argument("--results-root", type=Path, default=Path("results"))
    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path("healthbench-hard") / "HealthbenchHard.jsonl",
    )
    parser.add_argument(
        "--judge-model",
        default=os.environ.get("JUDGE_MODEL", DEFAULT_JUDGE_MODEL),
    )
    parser.add_argument(
        "--base-url",
        default=os.environ.get("OPENAI_BASE_URL", ""),
    )
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--pending-multiplier", type=int, default=2)
    parser.add_argument("--request-timeout", type=float, default=300.0)
    parser.add_argument("--max-api-attempts", type=int, default=8)
    parser.add_argument("--retry-base-seconds", type=float, default=2.0)
    parser.add_argument("--retry-max-seconds", type=float, default=120.0)
    parser.add_argument("--expected-files", type=int, default=30)
    parser.add_argument("--expected-questions", type=int, default=1000)
    parser.add_argument("--response-field", choices=["auto", "judge_input", "clean_response", "model_response"], default="model_response")
    parser.add_argument("--progress-every", type=int, default=100)
    parser.add_argument("--fsync-every", type=int, default=1)
    parser.add_argument("--bootstrap-samples", type=int, default=1000)
    parser.add_argument("--store-grader-prompt", action="store_true")
    parser.add_argument("--allow-mixed-judge-model", action="store_true")
    parser.add_argument(
        "--no-require-returned-model-match",
        dest="require_returned_model_match",
        action="store_false",
    )
    parser.set_defaults(require_returned_model_match=True)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--temperature", type=float, default=OFFICIAL_TEMPERATURE, help=argparse.SUPPRESS)
    parser.add_argument("--max-tokens", type=int, default=OFFICIAL_MAX_TOKENS, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be >= 1")
    if args.pending_multiplier < 1:
        parser.error("--pending-multiplier must be >= 1")
    if args.max_api_attempts < 1:
        parser.error("--max-api-attempts must be >= 1")
    if args.expected_files < 1 or args.expected_questions < 1:
        parser.error("Expected counts must be positive")
    if args.progress_every < 1:
        parser.error("--progress-every must be >= 1")
    if args.fsync_every < 0:
        parser.error("--fsync-every must be >= 0")
    return args


def main() -> int:
    args = parse_args()
    if args.self_test:
        self_test()
        return 0

    results_root = args.results_root.expanduser().resolve()
    dataset_path = args.dataset.expanduser().resolve()
    if not results_root.is_dir():
        print(f"ERROR: results root does not exist: {results_root}", file=sys.stderr)
        return 2
    if not dataset_path.is_file():
        print(f"ERROR: dataset file does not exist: {dataset_path}", file=sys.stderr)
        return 2
    if args.temperature != OFFICIAL_TEMPERATURE or args.max_tokens != OFFICIAL_MAX_TOKENS:
        print("ERROR: hidden protocol parameters differ from official defaults.", file=sys.stderr)
        return 2

    api_key = os.environ.get("OPENAI_API_KEY", "")
    base_url = args.base_url.strip()
    if not args.dry_run:
        if not api_key:
            print("ERROR: OPENAI_API_KEY is not set.", file=sys.stderr)
            return 2
        if not base_url:
            print("ERROR: OPENAI_BASE_URL or --base-url is not set.", file=sys.stderr)
            return 2
        if OpenAI is None:
            print("ERROR: openai package is not installed. Run: pip install -U openai", file=sys.stderr)
            return 2

    dataset_rows, dataset_by_id = load_dataset(dataset_path, args.expected_questions)
    total_dataset_rubrics = sum(len(row["rubrics"]) for row in dataset_rows)
    positive_rubrics = sum(
        1 for row in dataset_rows for rubric in row["rubrics"] if rubric["points"] > 0
    )
    negative_rubrics = sum(
        1 for row in dataset_rows for rubric in row["rubrics"] if rubric["points"] < 0
    )
    result_files = discover_result_files(results_root)
    if len(result_files) != args.expected_files:
        print(
            f"ERROR: result file count mismatch: expected={args.expected_files}, found={len(result_files)}",
            file=sys.stderr,
        )
        for path in result_files:
            print(path)
        return 2

    runs: list[RunIdentity] = []
    result_maps: dict[str, dict[str, dict[str, Any]]] = {}
    print(
        f"PRE_JUDGE_DATASET questions={len(dataset_rows)} rubrics={total_dataset_rubrics} "
        f"positive={positive_rubrics} negative={negative_rubrics}"
    )
    for result_file in result_files:
        run = infer_run_identity(results_root, result_file)
        _, result_by_id, result_rubrics = validate_result_file(
            run=run,
            dataset_by_id=dataset_by_id,
            expected_questions=args.expected_questions,
            response_field=args.response_field,
        )
        if result_rubrics != total_dataset_rubrics:
            raise ValueError(
                f"Rubric count mismatch for {run.run_name}: dataset={total_dataset_rubrics}, result={result_rubrics}"
            )
        runs.append(run)
        result_maps[run.run_name] = result_by_id
        selected_fields = sorted({r["_selected_response_field"] for r in result_by_id.values()})
        print(
            f"PRE_JUDGE_FILE run={run.run_name} rows={len(result_by_id)} "
            f"rubrics={result_rubrics} response_fields={selected_fields} status=PASS"
        )

    run_instance_id = uuid.uuid4().hex
    write_run_config(
        results_root=results_root,
        dataset_path=dataset_path,
        result_files=result_files,
        args=args,
        run_instance_id=run_instance_id,
        total_dataset_rubrics=total_dataset_rubrics,
    )

    print(
        f"PRE_JUDGE_STATUS=PASS files={len(runs)} expected_api_successes={len(runs) * total_dataset_rubrics} "
        f"judge_model={args.judge_model} workers={args.workers} dry_run={args.dry_run}"
    )

    summaries: list[dict[str, Any]] = []
    try:
        for run_index, run in enumerate(runs, start=1):
            print(f"\n===== RUN {run_index}/{len(runs)}: {run.run_name} =====")
            summary = process_run(
                run=run,
                dataset_rows=dataset_rows,
                dataset_by_id=dataset_by_id,
                result_by_id=result_maps[run.run_name],
                expected_questions=args.expected_questions,
                expected_rubrics=total_dataset_rubrics,
                args=args,
                api_key=api_key,
                base_url=base_url,
                run_instance_id=run_instance_id,
            )
            summaries.append(summary)
            build_root_summary(results_root, summaries, run_instance_id)
            print(
                f"MODEL_JUDGE_STATUS run={run.run_name} status={summary['status']} "
                f"questions={summary['completed_questions']}/{summary['expected_questions']} "
                f"rubrics={summary['completed_rubrics']}/{summary['expected_rubrics']} "
                f"score={summary['final_score_clipped_0_1']}"
            )
    except KeyboardInterrupt:
        build_root_summary(results_root, summaries, run_instance_id)
        print("JUDGE_STATUS=INTERRUPTED", file=sys.stderr)
        return 130

    build_root_summary(results_root, summaries, run_instance_id)
    complete_count = sum(1 for summary in summaries if summary["status"] == "COMPLETE")
    overall_status = "COMPLETE" if complete_count == len(runs) else "INCOMPLETE"
    print(
        f"JUDGE_STATUS={overall_status} complete_models={complete_count}/{len(runs)} "
        f"summary_csv={results_root / 'healthbench_hard_judge_summary.csv'}"
    )
    return 0 if overall_status == "COMPLETE" else 1


if __name__ == "__main__":
    raise SystemExit(main())
