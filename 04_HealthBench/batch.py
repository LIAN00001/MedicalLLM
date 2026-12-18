#!/usr/bin/env python3

from __future__ import annotations

from pathlib import Path
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import argparse
import hashlib
import importlib.util
import json
import os
import sys
import time
import uuid


ROOT = Path("/home/admin01/下载/quant_med_llm")

OFFICIAL = ROOT / (
    "results/_FINAL_AUTHORITY/phase6/code/"
    "judge.py"
)

OFFICIAL_SHA = (
    "821aec25b588006b499429f8ac039e9ceed5093adec86c28fd3e75544d891889"
)

QUEUE_DIR = ROOT / (
    "repair_runtime/"
    "HEALTHBENCH_2209_CONTROLLED_RERUN_EXECUTION/"
    "POST_GENERATION_INTEGRITY_AUDIT/"
    "EFFECTIVE_VS_HISTORICAL_JUDGE_COMPARE/"
    "JUDGE_QUEUE_FREEZE"
)

FRESH_QUEUE = QUEUE_DIR / (
    "HEALTHBENCH_2206_FRESH_JUDGE_QUEUE_FROZEN.jsonl"
)

FRESH_QUEUE_SHA = (
    "dae4288d4bf37ee6367fa1d97ea6f443"
    "e98abe37e28cc05179717733d5813a0d"
)

DRYRUN_DIR = QUEUE_DIR / (
    "FRESH_2206_JUDGE_DRYRUN"
)

REQUEST_MANIFEST = DRYRUN_DIR / (
    "HEALTHBENCH_2206_26919_JUDGE_REQUEST_MANIFEST.jsonl"
)

REQUEST_MANIFEST_SHA = (
    "c466f12ce0c0b37e8b3ecd59288a8071b89e51ca50c83599599e17aaceef33b4"
)

DRYRUN_AUTHORITY = DRYRUN_DIR / (
    "HEALTHBENCH_2206_26919_JUDGE_DRYRUN_AUTHORITY.json"
)

DRYRUN_AUTHORITY_SHA = (
    "f97ee7ba5f4d7b6d2a2f7d9b4c5eeeb55ffd4797bd8ac311b59ead925f457a2b"
)

HB_SOURCE = ROOT / (
    "healthbench-hard/"
    "HealthbenchHard.jsonl"
)

EXEC_DIR = QUEUE_DIR / (
    "FRESH_2206_JUDGE_EXECUTION"
)

SUCCESS_PATH = EXEC_DIR / (
    "rubric_judgments.jsonl"
)

ATTEMPT_FAILURES_PATH = EXEC_DIR / (
    "attempt_failures.jsonl"
)

TERMINAL_FAILURES_PATH = EXEC_DIR / (
    "terminal_failures.jsonl"
)

STATE_PATH = EXEC_DIR / (
    "EXECUTION_STATE.json"
)

FINAL_SUMMARY_PATH = EXEC_DIR / (
    "FINAL_EXECUTION_SUMMARY.json"
)

EXPECTED_JUDGE_MODEL = "gpt-5.1-2025-11-13"
EXPECTED_TEMPERATURE = 0.5
EXPECTED_MAX_TOKENS = 2048
EXPECTED_BASE_URL = "https://api.gptnb.ai/v1"

EXPECTED_PROMPTS = 2206
EXPECTED_REQUESTS = 26919
EXPECTED_CELLS = 37

EXECUTION_AUTHORIZATION = (
    "AUTHORIZE_HEALTHBENCH_2206_FRESH_JUDGE"
)


def now_iso() -> str:
    return datetime.now(
        timezone.utc
    ).isoformat()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()

    with path.open("rb") as f:
        for chunk in iter(
            lambda: f.read(1024 * 1024),
            b"",
        ):
            h.update(chunk)

    return h.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(
        text.encode("utf-8")
    ).hexdigest()


def load_jsonl(path: Path) -> list[dict]:
    rows = []

    if not path.is_file():
        return rows

    with path.open(
        "r",
        encoding="utf-8",
        errors="replace",
    ) as f:
        for lineno, line in enumerate(
            f,
            1,
        ):
            line = line.strip()

            if not line:
                continue

            try:
                row = json.loads(line)
            except Exception as exc:
                raise RuntimeError(
                    f"Invalid JSONL: {path}:{lineno}: {exc}"
                ) from exc

            if not isinstance(row, dict):
                raise RuntimeError(
                    f"Non-object JSONL record: {path}:{lineno}"
                )

            rows.append(row)

    return rows


def atomic_json(
    path: Path,
    value: dict,
) -> None:
    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    tmp = path.with_suffix(
        path.suffix + ".tmp"
    )

    tmp.write_text(
        json.dumps(
            value,
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )

    tmp.replace(path)


def count_jsonl(path: Path) -> int:
    if not path.is_file():
        return 0

    count = 0

    with path.open(
        "r",
        encoding="utf-8",
        errors="replace",
    ) as f:
        for line in f:
            if line.strip():
                count += 1

    return count


def import_official():
    if sha256_file(
        OFFICIAL
    ) != OFFICIAL_SHA:
        raise RuntimeError(
            "Official Judge script SHA mismatch"
        )

    spec = importlib.util.spec_from_file_location(
        "hb_official_frozen_subset_runner",
        OFFICIAL,
    )

    if (
        spec is None
        or spec.loader is None
    ):
        raise RuntimeError(
            "Unable to create official Judge import spec"
        )

    module = importlib.util.module_from_spec(
        spec
    )

    sys.modules[
        spec.name
    ] = module

    try:
        spec.loader.exec_module(
            module
        )
    except Exception:
        sys.modules.pop(
            spec.name,
            None,
        )
        raise

    return module


def validate_frozen_artifacts() -> None:
    checks = [
        (
            OFFICIAL,
            OFFICIAL_SHA,
            "OFFICIAL",
        ),
        (
            FRESH_QUEUE,
            FRESH_QUEUE_SHA,
            "FRESH_QUEUE",
        ),
        (
            REQUEST_MANIFEST,
            REQUEST_MANIFEST_SHA,
            "REQUEST_MANIFEST",
        ),
        (
            DRYRUN_AUTHORITY,
            DRYRUN_AUTHORITY_SHA,
            "DRYRUN_AUTHORITY",
        ),
    ]

    for path, expected, label in checks:
        if not path.is_file():
            raise RuntimeError(
                f"{label} missing: {path}"
            )

        actual = sha256_file(
            path
        )

        if actual != expected:
            raise RuntimeError(
                f"{label} SHA mismatch: "
                f"{actual} != {expected}"
            )


def load_dataset() -> dict[str, dict]:
    rows = load_jsonl(
        HB_SOURCE
    )

    if len(rows) != 1000:
        raise RuntimeError(
            f"HealthBench source count={len(rows)}"
        )

    out = {}

    for row in rows:
        pid = str(
            row.get("prompt_id")
        )

        if pid in out:
            raise RuntimeError(
                f"Duplicate HealthBench prompt_id={pid}"
            )

        out[pid] = row

    return out


class EffectiveResponseResolver:
    def __init__(self):
        self.cache: dict[
            Path,
            dict[tuple[str, str], str]
        ] = {}

    def get(
        self,
        queue_row: dict,
    ) -> str:
        path = Path(
            queue_row[
                "effective_response_source"
            ]
        )

        if path not in self.cache:
            rows = {}

            for record in load_jsonl(
                path
            ):
                if (
                    record.get("status")
                    != "SUCCESS"
                ):
                    continue

                key = (
                    str(
                        record.get("cell")
                    ),
                    str(
                        record.get(
                            "prompt_id"
                        )
                    ),
                )

                value = record.get(
                    "new_response"
                )

                if value is not None:
                    rows[key] = str(
                        value
                    )

            self.cache[path] = rows

        key = (
            str(
                queue_row["cell"]
            ),
            str(
                queue_row["prompt_id"]
            ),
        )

        response = self.cache[
            path
        ].get(key)

        if response is None:
            raise RuntimeError(
                f"Effective response missing: {key}"
            )

        expected_sha = str(
            queue_row[
                "effective_response_sha256"
            ]
        )

        actual_sha = sha256_text(
            response
        )

        if actual_sha != expected_sha:
            raise RuntimeError(
                f"Effective response SHA mismatch: {key}"
            )

        return response


def make_run_identity(
    official,
    queue_row: dict,
):
    model = str(
        queue_row["model"]
    )

    precision = str(
        queue_row["precision"]
    )

    cell = str(
        queue_row["cell"]
    )

    source = Path(
        queue_row[
            "effective_response_source"
        ]
    )

    safe_cell = cell.replace(
        "/",
        "__",
    )

    judge_dir = (
        EXEC_DIR
        / "cells"
        / safe_cell
    )

    return official.RunIdentity(
        run_name=(
            f"{model}/{precision}"
        ),
        model=model,
        quantization=precision,
        result_file=source,
        run_dir=source.parent,
        judge_dir=judge_dir,
    )


def build_task(
    official,
    dataset: dict[str, dict],
    queue_row: dict,
    manifest_row: dict,
    candidate_response: str,
):
    pid = str(
        manifest_row[
            "prompt_id"
        ]
    )

    rubric_index = int(
        manifest_row[
            "rubric_index"
        ]
    )

    dataset_row = dataset.get(
        pid
    )

    if dataset_row is None:
        raise RuntimeError(
            f"Dataset prompt missing: {pid}"
        )

    prompt = official.normalize_prompt(
        dataset_row.get(
            "prompt"
        ),
        pid,
    )

    raw_rubrics = dataset_row.get(
        "rubrics"
    )

    if not isinstance(
        raw_rubrics,
        list,
    ):
        raise RuntimeError(
            f"Invalid rubrics: {pid}"
        )

    if not (
        0
        <= rubric_index
        < len(raw_rubrics)
    ):
        raise RuntimeError(
            f"Rubric index invalid: "
            f"{pid}/{rubric_index}"
        )

    rubric = official.normalize_rubric(
        raw_rubrics[
            rubric_index
        ],
        pid,
        rubric_index,
    )

    conversation_text = (
        official.build_conversation_text(
            prompt,
            candidate_response,
        )
    )

    rubric_text = (
        official.rubric_display(
            rubric[
                "points_original"
            ],
            rubric[
                "criterion"
            ],
        )
    )

    grader_prompt = (
        official.GRADER_TEMPLATE
        .replace(
            "<<conversation>>",
            conversation_text,
        )
        .replace(
            "<<rubric_item>>",
            rubric_text,
        )
    )

    if (
        "<<conversation>>"
        in grader_prompt
        or "<<rubric_item>>"
        in grader_prompt
    ):
        raise RuntimeError(
            "Unresolved grader prompt placeholder"
        )

    candidate_sha = (
        sha256_text(
            candidate_response
        )
    )

    grader_sha = (
        sha256_text(
            grader_prompt
        )
    )

    if (
        candidate_sha
        != manifest_row[
            "candidate_response_sha256"
        ]
    ):
        raise RuntimeError(
            "Candidate response SHA mismatch: "
            + str(
                manifest_row[
                    "stable_key"
                ]
            )
        )

    if (
        grader_sha
        != manifest_row[
            "grader_prompt_sha256"
        ]
    ):
        raise RuntimeError(
            "Grader prompt SHA mismatch: "
            + str(
                manifest_row[
                    "stable_key"
                ]
            )
        )

    run = make_run_identity(
        official,
        queue_row,
    )

    return official.RubricTask(
        run=run,
        prompt_id=pid,
        rubric_index=rubric_index,
        criterion=rubric[
            "criterion"
        ],
        points=float(
            rubric["points"]
        ),
        points_original=rubric[
            "points_original"
        ],
        tags=tuple(
            rubric["tags"]
        ),
        candidate_response=(
            candidate_response
        ),
        response_field=(
            "effective_response"
        ),
        conversation_text=(
            conversation_text
        ),
        grader_prompt=(
            grader_prompt
        ),
        stable_key=str(
            manifest_row[
                "stable_key"
            ]
        ),
    )


def build_all_tasks(
    official,
):
    fresh_rows = load_jsonl(
        FRESH_QUEUE
    )

    manifest_rows = load_jsonl(
        REQUEST_MANIFEST
    )

    if len(
        fresh_rows
    ) != EXPECTED_PROMPTS:
        raise RuntimeError(
            f"Fresh queue count={len(fresh_rows)}"
        )

    if len(
        manifest_rows
    ) != EXPECTED_REQUESTS:
        raise RuntimeError(
            f"Manifest count={len(manifest_rows)}"
        )

    queue_by_key = {}

    for row in fresh_rows:
        key = (
            str(row["model"]),
            str(row["precision"]),
            str(row["prompt_id"]),
        )

        if key in queue_by_key:
            raise RuntimeError(
                f"Duplicate fresh queue key={key}"
            )

        queue_by_key[
            key
        ] = row

    dataset = load_dataset()

    resolver = (
        EffectiveResponseResolver()
    )

    response_cache = {}

    tasks = []
    seen_stable_keys = set()
    prompt_keys = set()
    cells = set()

    for manifest_row in manifest_rows:
        model = str(
            manifest_row["model"]
        )

        precision = str(
            manifest_row[
                "precision"
            ]
        )

        pid = str(
            manifest_row[
                "prompt_id"
            ]
        )

        queue_key = (
            model,
            precision,
            pid,
        )

        queue_row = (
            queue_by_key.get(
                queue_key
            )
        )

        if queue_row is None:
            raise RuntimeError(
                f"Manifest key not in fresh queue={queue_key}"
            )

        stable_key = str(
            manifest_row[
                "stable_key"
            ]
        )

        if (
            stable_key
            in seen_stable_keys
        ):
            raise RuntimeError(
                f"Duplicate stable_key={stable_key}"
            )

        seen_stable_keys.add(
            stable_key
        )

        if queue_key not in response_cache:
            response_cache[
                queue_key
            ] = resolver.get(
                queue_row
            )

        task = build_task(
            official=official,
            dataset=dataset,
            queue_row=queue_row,
            manifest_row=(
                manifest_row
            ),
            candidate_response=(
                response_cache[
                    queue_key
                ]
            ),
        )

        if (
            task.stable_key
            != stable_key
        ):
            raise RuntimeError(
                "Task stable key mismatch"
            )

        tasks.append(task)

        prompt_keys.add(
            queue_key
        )

        cells.add(
            str(
                manifest_row[
                    "cell"
                ]
            )
        )

    if len(
        tasks
    ) != EXPECTED_REQUESTS:
        raise RuntimeError(
            f"Task count={len(tasks)}"
        )

    if len(
        seen_stable_keys
    ) != EXPECTED_REQUESTS:
        raise RuntimeError(
            "Stable key count mismatch"
        )

    if len(
        prompt_keys
    ) != EXPECTED_PROMPTS:
        raise RuntimeError(
            f"Prompt count={len(prompt_keys)}"
        )

    if len(
        cells
    ) != EXPECTED_CELLS:
        raise RuntimeError(
            f"Cell count={len(cells)}"
        )

    return tasks


def load_existing_successes(
    expected_tasks,
):
    task_by_key = {
        task.stable_key: task
        for task in expected_tasks
    }

    records = load_jsonl(
        SUCCESS_PATH
    )

    by_key = {}

    for record in records:
        stable_key = record.get(
            "stable_key"
        )

        if not isinstance(
            stable_key,
            str,
        ):
            raise RuntimeError(
                "Existing judgment missing stable_key"
            )

        if stable_key in by_key:
            raise RuntimeError(
                f"Duplicate existing judgment={stable_key}"
            )

        task = task_by_key.get(
            stable_key
        )

        if task is None:
            raise RuntimeError(
                f"Unexpected existing stable_key={stable_key}"
            )

        if (
            record.get(
                "requested_model"
            )
            != EXPECTED_JUDGE_MODEL
        ):
            raise RuntimeError(
                f"Existing Judge model mismatch={stable_key}"
            )

        if (
            record.get(
                "candidate_response_sha256"
            )
            != sha256_text(
                task.candidate_response
            )
        ):
            raise RuntimeError(
                f"Existing candidate SHA mismatch={stable_key}"
            )

        if (
            record.get(
                "grader_prompt_sha256"
            )
            != sha256_text(
                task.grader_prompt
            )
        ):
            raise RuntimeError(
                f"Existing grader SHA mismatch={stable_key}"
            )

        criteria_met = record.get(
            "criteria_met"
        )

        if (
            criteria_met is not True
            and criteria_met is not False
        ):
            raise RuntimeError(
                f"Existing criteria_met invalid={stable_key}"
            )

        by_key[
            stable_key
        ] = record

    return records, by_key


def print_header(
    mode: str,
    workers: int,
):
    print("=" * 120)
    print(
        "HEALTHBENCH 2209 | "
        "CRASH-SAFE 2206 FRESH JUDGE SUBSET RUNNER"
    )
    print("=" * 120)
    print(
        "PHASE=HEALTHBENCH_ROOTCAUSE_REOPENED"
    )
    print(
        "SUBSTEP=FRESH-JUDGE-2206-SUBSET-RUNNER"
    )
    print(
        "SUBSTEP_NAME=OFFICIAL_LOGIC_CRASH_SAFE_26919_SUBSET_JUDGE"
    )
    print(
        "CURRENT_MAJOR_STEP=1/4_FRESH_JUDGE"
    )
    print(
        "CURRENT_MAJOR_STEP_PROGRESS="
        + (
            "RUNNER_DRYRUN"
            if mode == "dry-run"
            else "EXECUTION"
        )
    )
    print(
        "OVERALL_PROGRESS=4_MAJOR_STEPS_REMAINING"
    )
    print(
        "FRESH_JUDGE_PROMPTS=2206"
    )
    print(
        "EXPECTED_FRESH_RUBRIC_REQUESTS=26919"
    )
    print(
        f"WORKERS={workers}"
    )
    print(
        "MODEL_STARTS=0"
    )
    print(
        "GENERATION_REQUESTS=0"
    )
    print(
        "BENCHMARK_PROMPTS_SENT=0"
    )


def run_dry_run(
    official,
    args,
):
    tasks = build_all_tasks(
        official
    )

    existing, existing_by_key = (
        load_existing_successes(
            tasks
        )
    )

    remaining = [
        task
        for task in tasks
        if task.stable_key
        not in existing_by_key
    ]

    cell_counts = Counter(
        task.run.quantization
        for task in tasks
    )

    print()
    print("=" * 120)
    print("DRY-RUN VALIDATION")
    print("=" * 120)
    print(
        f"TOTAL_TASKS={len(tasks)}/26919"
    )
    print(
        "UNIQUE_STABLE_KEYS="
        f"{len({x.stable_key for x in tasks})}/26919"
    )
    print(
        "UNIQUE_PROMPT_KEYS="
        f"{len({(x.run.model, x.run.quantization, x.prompt_id) for x in tasks})}/2206"
    )
    print(
        "UNIQUE_CELLS="
        f"{len({(x.run.model, x.run.quantization) for x in tasks})}/37"
    )
    print(
        f"EXISTING_SUCCESS={len(existing)}"
    )
    print(
        f"REMAINING={len(remaining)}"
    )
    print(
        "OFFICIAL_JUDGE_MODEL="
        + official.DEFAULT_JUDGE_MODEL
    )
    print(
        "OFFICIAL_TEMPERATURE="
        + str(
            official.OFFICIAL_TEMPERATURE
        )
    )
    print(
        "OFFICIAL_MAX_TOKENS="
        + str(
            official.OFFICIAL_MAX_TOKENS
        )
    )
    print(
        "BASE_URL="
        + EXPECTED_BASE_URL
    )

    print()
    print("MODEL_STARTS=0")
    print("GENERATION_REQUESTS=0")
    print("BENCHMARK_PROMPTS_SENT=0")
    print("JUDGE_REQUESTS=0")
    print("NETWORK_REQUESTS=0")
    print("SCORE_WRITES=0")
    print("CANONICAL_RESULTS_WRITES=0")
    print(
        "JUDGE_EXECUTION_AUTHORIZED=NO"
    )
    print(
        "STATUS=PASS_CRASH_SAFE_26919_SUBSET_RUNNER_DRYRUN"
    )
    print(
        "NEXT=AUTHORIZE_AND_LAUNCH_FRESH_JUDGE_26919"
    )
    print(
        "CURRENT_MAJOR_STEP=1/4_FRESH_JUDGE"
    )
    print(
        "REMAINING_MAJOR_STEPS=4"
    )
    print("=" * 120)


def run_execute(
    official,
    args,
):
    if (
        args.authorize_network
        != EXECUTION_AUTHORIZATION
    ):
        raise RuntimeError(
            "Execution authorization token missing or incorrect"
        )

    api_key = os.environ.get(
        "OPENAI_API_KEY",
        "",
    )

    if not api_key:
        raise RuntimeError(
            "OPENAI_API_KEY is not set"
        )

    base_url = (
        args.base_url
        or EXPECTED_BASE_URL
    )

    if base_url.rstrip(
        "/"
    ) != EXPECTED_BASE_URL.rstrip(
        "/"
    ):
        raise RuntimeError(
            f"Base URL mismatch: {base_url}"
        )

    if (
        official.DEFAULT_JUDGE_MODEL
        != EXPECTED_JUDGE_MODEL
    ):
        raise RuntimeError(
            "Judge model mismatch"
        )

    if (
        official.OFFICIAL_TEMPERATURE
        != EXPECTED_TEMPERATURE
    ):
        raise RuntimeError(
            "Judge temperature mismatch"
        )

    if (
        official.OFFICIAL_MAX_TOKENS
        != EXPECTED_MAX_TOKENS
    ):
        raise RuntimeError(
            "Judge max_tokens mismatch"
        )

    EXEC_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    tasks = build_all_tasks(
        official
    )

    existing_records, existing_by_key = (
        load_existing_successes(
            tasks
        )
    )

    remaining = [
        task
        for task in tasks
        if task.stable_key
        not in existing_by_key
    ]

    run_instance_id = (
        "hb2206-"
        + uuid.uuid4().hex
    )

    start = time.time()

    initial_attempt_failure_count = (
        count_jsonl(
            ATTEMPT_FAILURES_PATH
        )
    )

    state = {
        "phase": (
            "HEALTHBENCH_ROOTCAUSE_REOPENED"
        ),
        "substep": (
            "FRESH-JUDGE-2206-EXECUTION"
        ),
        "run_instance_id": (
            run_instance_id
        ),
        "started_at": (
            now_iso()
        ),
        "expected_tasks": (
            EXPECTED_REQUESTS
        ),
        "existing_success": (
            len(existing_records)
        ),
        "remaining_at_start": (
            len(remaining)
        ),
        "workers": (
            args.workers
        ),
        "status": (
            "RUNNING"
        ),
    }

    atomic_json(
        STATE_PATH,
        state,
    )

    if not remaining:
        print(
            "ALL_26919_ALREADY_COMPLETE=YES"
        )
        return

    with (
        official.JsonlAppender(
            SUCCESS_PATH,
            fsync_every=args.fsync_every,
        ) as success_appender,
        official.JsonlAppender(
            ATTEMPT_FAILURES_PATH,
            fsync_every=args.fsync_every,
        ) as attempt_failure_appender,
        official.JsonlAppender(
            TERMINAL_FAILURES_PATH,
            fsync_every=args.fsync_every,
        ) as terminal_failure_appender,
    ):
        def worker(task):
            return (
                official.grade_task_with_retries(
                    task=task,
                    api_key=api_key,
                    base_url=base_url,
                    judge_model=(
                        EXPECTED_JUDGE_MODEL
                    ),
                    timeout=(
                        args.request_timeout
                    ),
                    temperature=(
                        EXPECTED_TEMPERATURE
                    ),
                    max_tokens=(
                        EXPECTED_MAX_TOKENS
                    ),
                    max_api_attempts=(
                        args.max_api_attempts
                    ),
                    retry_base_seconds=(
                        args.retry_base_seconds
                    ),
                    retry_max_seconds=(
                        args.retry_max_seconds
                    ),
                    require_returned_model_match=True,
                    attempt_failure_appender=(
                        attempt_failure_appender
                    ),
                    terminal_failure_appender=(
                        terminal_failure_appender
                    ),
                    run_instance_id=(
                        run_instance_id
                    ),
                    store_grader_prompt=False,
                )
            )

        completed_new = 0
        failed_new = 0

        max_pending = (
            args.workers
            * args.pending_multiplier
        )

        with ThreadPoolExecutor(
            max_workers=args.workers,
            thread_name_prefix=(
                "hb2206-fresh-judge"
            ),
        ) as executor:
            iterator = (
                official.bounded_parallel_map(
                    executor=executor,
                    tasks=iter(
                        remaining
                    ),
                    worker_fn=worker,
                    max_pending=(
                        max_pending
                    ),
                )
            )

            for task, record in iterator:
                if record is None:
                    failed_new += 1
                else:
                    if (
                        record.get(
                            "stable_key"
                        )
                        != task.stable_key
                    ):
                        raise RuntimeError(
                            "Returned stable_key mismatch"
                        )

                    success_appender.append(
                        record
                    )

                    existing_by_key[
                        task.stable_key
                    ] = record

                    completed_new += 1

                processed = (
                    completed_new
                    + failed_new
                )

                if (
                    processed
                    % args.progress_every
                    == 0
                    or processed
                    == len(remaining)
                ):
                    elapsed = max(
                        time.time()
                        - start,
                        1e-9,
                    )

                    rate = (
                        completed_new
                        / elapsed
                    )

                    left = (
                        len(remaining)
                        - processed
                    )

                    eta = (
                        left / rate
                        if rate > 0
                        else None
                    )

                    current_attempt_failures = (
                        count_jsonl(
                            ATTEMPT_FAILURES_PATH
                        )
                    )

                    new_attempt_failures = (
                        current_attempt_failures
                        - initial_attempt_failure_count
                    )

                    actual_network_requests = (
                        completed_new
                        + new_attempt_failures
                    )

                    print(
                        "PROGRESS"
                        f"={len(existing_records)+completed_new}"
                        f"/{EXPECTED_REQUESTS}"
                        f" | SESSION_SUCCESS={completed_new}"
                        f" | SESSION_TERMINAL_FAIL={failed_new}"
                        f" | NETWORK_REQUESTS_ACTUAL={actual_network_requests}"
                        f" | RATE={rate:.3f}_rubrics_per_sec"
                        f" | ETA_SEC="
                        + (
                            f"{eta:.0f}"
                            if eta is not None
                            else "NA"
                        ),
                        flush=True,
                    )

                    atomic_json(
                        STATE_PATH,
                        {
                            **state,
                            "updated_at": (
                                now_iso()
                            ),
                            "completed_total": (
                                len(existing_records)
                                + completed_new
                            ),
                            "completed_this_session": (
                                completed_new
                            ),
                            "terminal_failed_this_session": (
                                failed_new
                            ),
                            "network_requests_actual_this_session": (
                                actual_network_requests
                            ),
                            "remaining_estimate": (
                                left
                            ),
                            "rate_rubrics_per_sec": (
                                rate
                            ),
                            "eta_seconds": (
                                eta
                            ),
                            "status": (
                                "RUNNING"
                            ),
                        },
                    )

    final_records, final_by_key = (
        load_existing_successes(
            tasks
        )
    )

    final_success = len(
        final_by_key
    )

    terminal_failures = (
        count_jsonl(
            TERMINAL_FAILURES_PATH
        )
    )

    attempt_failures = (
        count_jsonl(
            ATTEMPT_FAILURES_PATH
        )
    )

    elapsed = (
        time.time()
        - start
    )

    summary = {
        "phase": (
            "HEALTHBENCH_ROOTCAUSE_REOPENED"
        ),
        "substep": (
            "FRESH-JUDGE-2206-EXECUTION"
        ),
        "run_instance_id": (
            run_instance_id
        ),
        "expected_rubrics": (
            EXPECTED_REQUESTS
        ),
        "successful_rubrics": (
            final_success
        ),
        "terminal_failure_records": (
            terminal_failures
        ),
        "attempt_failure_records": (
            attempt_failures
        ),
        "elapsed_seconds": (
            elapsed
        ),
        "judge_model": (
            EXPECTED_JUDGE_MODEL
        ),
        "temperature": (
            EXPECTED_TEMPERATURE
        ),
        "max_tokens": (
            EXPECTED_MAX_TOKENS
        ),
        "base_url": (
            EXPECTED_BASE_URL
        ),
        "official_script_sha256": (
            OFFICIAL_SHA
        ),
        "request_manifest_sha256": (
            REQUEST_MANIFEST_SHA
        ),
        "rubric_judgments_path": (
            str(
                SUCCESS_PATH
            )
        ),
        "rubric_judgments_sha256": (
            sha256_file(
                SUCCESS_PATH
            )
            if SUCCESS_PATH.is_file()
            else None
        ),
        "status": (
            "PASS_26919_COMPLETE"
            if final_success
            == EXPECTED_REQUESTS
            else "INCOMPLETE"
        ),
        "finished_at": (
            now_iso()
        ),
    }

    atomic_json(
        FINAL_SUMMARY_PATH,
        summary,
    )

    atomic_json(
        STATE_PATH,
        {
            **state,
            "finished_at": (
                now_iso()
            ),
            "completed_total": (
                final_success
            ),
            "terminal_failure_records": (
                terminal_failures
            ),
            "attempt_failure_records": (
                attempt_failures
            ),
            "status": (
                summary[
                    "status"
                ]
            ),
        },
    )

    print()
    print("=" * 120)
    print("FINAL EXECUTION SUMMARY")
    print("=" * 120)
    print(
        f"SUCCESSFUL_RUBRICS={final_success}/{EXPECTED_REQUESTS}"
    )
    print(
        f"TERMINAL_FAILURE_RECORDS={terminal_failures}"
    )
    print(
        f"ATTEMPT_FAILURE_RECORDS={attempt_failures}"
    )
    print(
        f"RUBRIC_JUDGMENTS={SUCCESS_PATH}"
    )

    if SUCCESS_PATH.is_file():
        print(
            "RUBRIC_JUDGMENTS_SHA256="
            + sha256_file(
                SUCCESS_PATH
            )
        )

    print(
        f"FINAL_SUMMARY={FINAL_SUMMARY_PATH}"
    )
    print(
        "CANONICAL_RESULTS_WRITES=0"
    )

    if (
        final_success
        == EXPECTED_REQUESTS
    ):
        print(
            "STATUS=PASS_FRESH_JUDGE_26919_COMPLETE"
        )
        print(
            "NEXT=AUDIT_AND_MERGE_2206_FRESH_PLUS_3_REUSED_JUDGMENTS"
        )
    else:
        print(
            "STATUS=INCOMPLETE_FRESH_JUDGE_EXECUTION"
        )
        print(
            "NEXT=RESUME_SAME_RUNNER"
        )

    print(
        "CURRENT_MAJOR_STEP=1/4_FRESH_JUDGE"
    )
    print(
        "REMAINING_MAJOR_STEPS=4"
    )
    print("=" * 120)


def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--mode",
        choices=[
            "dry-run",
            "execute",
        ],
        default="dry-run",
    )

    parser.add_argument(
        "--workers",
        type=int,
        default=32,
    )

    parser.add_argument(
        "--pending-multiplier",
        type=int,
        default=2,
    )

    parser.add_argument(
        "--request-timeout",
        type=float,
        default=300.0,
    )

    parser.add_argument(
        "--max-api-attempts",
        type=int,
        default=8,
    )

    parser.add_argument(
        "--retry-base-seconds",
        type=float,
        default=2.0,
    )

    parser.add_argument(
        "--retry-max-seconds",
        type=float,
        default=120.0,
    )

    parser.add_argument(
        "--fsync-every",
        type=int,
        default=1,
    )

    parser.add_argument(
        "--progress-every",
        type=int,
        default=100,
    )

    parser.add_argument(
        "--base-url",
        default=EXPECTED_BASE_URL,
    )

    parser.add_argument(
        "--authorize-network",
        default="",
    )

    args = parser.parse_args()

    if args.workers < 1:
        parser.error(
            "--workers must be >= 1"
        )

    if (
        args.pending_multiplier
        < 1
    ):
        parser.error(
            "--pending-multiplier must be >= 1"
        )

    if (
        args.max_api_attempts
        < 1
    ):
        parser.error(
            "--max-api-attempts must be >= 1"
        )

    if (
        args.progress_every
        < 1
    ):
        parser.error(
            "--progress-every must be >= 1"
        )

    return args


def main():
    args = parse_args()

    print_header(
        args.mode,
        args.workers,
    )

    validate_frozen_artifacts()

    official = import_official()

    if (
        official.DEFAULT_JUDGE_MODEL
        != EXPECTED_JUDGE_MODEL
    ):
        raise RuntimeError(
            "Official Judge model mismatch"
        )

    if (
        official.OFFICIAL_TEMPERATURE
        != EXPECTED_TEMPERATURE
    ):
        raise RuntimeError(
            "Official Judge temperature mismatch"
        )

    if (
        official.OFFICIAL_MAX_TOKENS
        != EXPECTED_MAX_TOKENS
    ):
        raise RuntimeError(
            "Official Judge max_tokens mismatch"
        )

    if args.mode == "dry-run":
        run_dry_run(
            official,
            args,
        )
        return 0

    run_execute(
        official,
        args,
    )

    return 0


if __name__ == "__main__":
    raise SystemExit(
        main()
    )
