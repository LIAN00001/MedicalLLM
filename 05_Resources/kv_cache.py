import ast
import csv
import hashlib
import importlib.metadata
import json
import math
import os
import re
import signal
import socket
import subprocess
import threading
import time
import urllib.request
import xml.parsers.expat
from pathlib import Path

R = Path.cwd()
W = Path(os.environ["WORK"])

N = R / "FINAL_RESOURCE_ALIGNED_20261210_b6ri88"
C = R / "FINAL_RESOURCE_SELECTED_20261210_uPg5zc"
F = R / "FINAL_RESOURCE_REMEASURE_20261209_FIX11_W0qqJt"
H = R / "results/_FIGURE4_RESOURCE_REFRESH_WORKING"

A = R / "results/_FINAL_AUTHORITY"
L = A / "MEDICAL_LLM_FINAL_20261124_V1"

SHIM = R / (
    "BACKEND_UNIFICATION_V1/"
    "FOUR_MODEL_REPAIR_AND_GPU_RETEST_20261119_214505/"
    "python_startup"
)

PRELOAD = Path.home() / "miniconda3/lib/libstdc++.so.6"
BIN = Path.home() / ".local/bin/vllm"

CTX = 8192
MAX_CAPACITY = math.floor(CTX * 1.05)

COUNTS = dict(
    model_starts=0,
    generation_requests=0,
    warmup_completed=0,
    measured_completed=0
)

OPENER = urllib.request.build_opener(
    urllib.request.ProxyHandler({})
)

source_script = N / "run.py"
source_text = source_script.read_text(encoding="utf-8")
tree = ast.parse(source_text)

functions = {
    node.name: ast.get_source_segment(source_text, node)
    for node in tree.body
    if isinstance(node, ast.FunctionDef)
}

required = [
    "gate", "sha", "digest", "load", "js", "save",
    "arg", "setarg", "normalized", "content",
    "inventory", "smi", "gpu", "apps", "external",
    "idle", "http", "monitor", "shutdown", "run"
]

for name in required:
    if name not in functions:
        raise RuntimeError("MISSING_REUSABLE_FUNCTION:" + name)

for name in required:
    if name != "run":
        exec(compile(functions[name], source_script.name, "exec"), globals())

def patch(text, before, after):
    gate(text.count(before) == 1,
         "RUNNER_PATCH_ANCHOR:" + before[:100])
    return text.replace(before, after, 1)

runner = functions["run"]

runner = patch(
    runner,
    'setarg(cmd,"--max-num-seqs",1)',
    'setarg(cmd,"--max-num-seqs",1)\n'
    '        setarg(cmd,"--kv-cache-memory-bytes",d["cache_bytes"])'
)

runner = patch(
    runner,
    'print("ACTUAL_ENGINE_SETTINGS=PASS")',
    '''gate(
                int(actual.get("kv_cache_memory_bytes",-1))
                == d["cache_bytes"],
                "ACTUAL_CACHE_BYTES"
            )

            caps = re.findall(
                r"GPU KV cache size:\\s*([\\d,]+)\\s*tokens",
                logs
            )

            gate(bool(caps),"KV_CAPACITY_LOG_MISSING")

            capacity = int(caps[-1].replace(",",""))

            result["kv_cache_capacity_tokens"] = capacity
            result["kv_cache_memory_bytes_per_gpu"] = d["cache_bytes"]

            gate(
                CTX <= capacity <= MAX_CAPACITY,
                "KV_CAPACITY_OUTSIDE_TARGET:" + str(capacity)
            )

            print("ACTUAL_KV_CAPACITY=" + str(capacity))
            print("ACTUAL_ENGINE_SETTINGS=PASS")'''
)

runner = runner.replace(
    "CONDITION_PROGRESS={index}/8",
    "CONDITION_PROGRESS={index}/12"
).replace(
    "/104",
    "/156"
)

exec(compile(runner, "fixed_cache_runner", "exec"), globals())

(W / "measure.py").write_text(
    "\n\n".join(functions[k] for k in required if k != "run")
    + "\n\n" + runner,
    encoding="utf-8"
)

print("=" * 100)
print("PHASE=FINAL_CONSOLIDATION")
print("STEP=4C-2/6")
print("OVERALL_PROGRESS_APPROX=65%")
print("MODE=STANDARDIZED_FIXED_CONTEXT_RESOURCE_MEASUREMENT")
print("TARGET_VLLM_CONFIGS=12")
print("LLAMA_REUSE_CHECK_CONFIGS=28")
print("MAX_GENERATION_REQUESTS=156")
print("MODEL_STARTS=0")
print("GENERATION_REQUESTS=0")
print("BENCHMARK_PROMPTS=0")
print("JUDGE_REQUESTS=0")
print("SCORE_WRITES=0")
print("WEIGHT_WRITES=0")
print("CANONICAL_RESULTS_WRITES=0")
print("AUTHORITY_WRITES=0")
print("FILES_DELETED=0")
print("=" * 100)

gate(importlib.metadata.version("vllm") == "0.22.1",
     "VLLM_VERSION")

gate(
    sha(SHIM / "sitecustomize.py") ==
    "af594aee7ab706a7413b837f6933bdcac32b184e15bf2af0e0391790aae5cd84",
    "SHIM_HASH"
)

gate(PRELOAD.is_file() and BIN.is_file(), "RUNTIME_FILES")

pointer = A / "CURRENT_MEDICAL_LLM_ANALYSIS.json"

baseline = {
    pointer: sha(pointer),
    L / "RELEASE_MANIFEST.json":
        "7b0f540dcd5a261d4f951803ad8afb5a96dbf4e2f1d4fed3872654c860a71e12",
    L / "Scores/FINAL_CANDIDATE_SCORES_260960.jsonl":
        "5ae2f36edb6e6e9b89aebeb4aa16dd01f304f61483506566db33f961bd682567"
}

for p, h in baseline.items():
    gate(sha(p) == h, "ACTIVE_HASH:" + str(p))

cm = js(C / "CANDIDATE_MANIFEST.json")
table = C / "RESOURCE_CONFIGS_40_CANDIDATE.csv"

gate(cm["status"] == "FINAL_RESOURCE_CANDIDATE_SELECTED",
     "RESOURCE_STATUS")
gate(sha(table) == cm["candidate_sha256"], "RESOURCE_HASH")

with table.open(encoding="utf-8-sig", newline="") as f:
    resources = {
        x["config"]: x for x in csv.DictReader(f)
    }

gate(len(resources) == 40, "CONFIG_COUNT")

bindings = {
    x["config"]: x for x in cm["source_bindings"]
}

reference_path = N / "G02_q2__PRIMARY/Raw_Requests.jsonl"

gate(
    sha(reference_path) == bindings["G02/q2"]["raw_sha256"],
    "REFERENCE_RAW_HASH"
)

reference = [
    json.loads(x)
    for x in load(reference_path).splitlines()
    if x.strip()
]

gate(
    [r["phase"] for r in reference]
    == ["warmup"] * 3 + ["measured"] * 10,
    "REFERENCE_PHASE_ORDER"
)

reference_requests = [
    normalized(r["request"]) for r in reference
]

def read_records(folder):
    raw = folder / "Raw_Requests.jsonl"

    if raw.is_file():
        rows = [
            json.loads(x)
            for x in load(raw).splitlines()
            if x.strip()
        ]
        files = [raw]
    else:
        warmup = sorted(folder.glob("warmup_*.json"))
        measured = sorted(folder.glob("measured_*.json"))
        files = warmup + measured

        rows = []

        for p in files:
            r = js(p)
            r["phase"] = (
                "warmup" if p.name.startswith("warmup_")
                else "measured"
            )
            rows.append(r)

    for row in rows:
        row["phase"] = str(
            row.get("phase", row.get("type", ""))
        ).lower()

    return rows, files

def request_gate(rows):
    gate(
        [r["phase"] for r in rows]
        == ["warmup"] * 3 + ["measured"] * 10,
        "REQUEST_PHASE_ORDER"
    )

    for row in rows:
        q = row["request"]

        gate(
            float(q["temperature"]) == 0
            and float(q["top_p"]) == 1
            and int(q["seed"]) == 42
            and int(q["max_tokens"]) == 4096
            and q.get("stream", False) is False,
            "REQUEST_PROTOCOL"
        )

    gate(
        digest([r["request"]["messages"] for r in rows[3:]]) ==
        "117798d8702d93b55be7ddb1e25ce665089aed00aa61bca4880df00de65d02b5",
        "PROMPT_SEQUENCE"
    )

def resource_match(rows, resource):
    measured = [r for r in rows if r["phase"] == "measured"]

    if len(measured) != 10:
        return False

    try:
        elapsed = sum(
            float(r.get(
                "elapsed_sec", r.get("seconds", r.get("latency_sec"))
            ))
            for r in measured
        )

        tokens = sum(int(r["completion_tokens"]) for r in measured)

        return (
            math.isclose(
                elapsed / 10,
                float(resource["mean_observed_latency_sec"]),
                rel_tol=1e-5, abs_tol=0.00006
            )
            and math.isclose(
                tokens / elapsed,
                float(resource["observed_completion_tokens_per_sec"]),
                rel_tol=1e-5, abs_tol=0.0001
            )
        )

    except (KeyError, TypeError, ValueError, ZeroDivisionError):
        return False

def log_path(folder):
    logs = [
        folder / "Server.log",
        folder / "server.log"
    ]

    return next((p for p in logs if p.is_file()), None)

def legacy_dirs(config, resource):
    key = config.replace("/", "_")
    source = resource["source"]

    if source == "REMEASURE_14":
        root = H / "RESOURCE_V2_REMEASURE_14/configs" / key
        return sorted(root.glob("attempt_*"))

    if source == "REMEASURE_22":
        root = H / "RESOURCE_V2_REMEASURE_22/configs" / key
        return sorted(root.glob("attempt_*"))

    if source == "FIX11_20261209":
        return [F / key]

    if source.startswith("R10_"):
        root = R / "repair_runtime/g01_g05_resource_remeasure_18C_v1"

        if not root.is_dir():
            return []

        return sorted({
            p.parent
            for pattern in ("measured_01.json", "Raw_Requests.jsonl")
            for p in root.rglob(pattern)
            if key.lower() in str(p).lower()
        })

    return []

def matching_legacy(config, resource):
    matches = []

    for folder in legacy_dirs(config, resource):
        try:
            rows, files = read_records(folder)

            if resource_match(rows, resource):
                matches.append((folder, rows, files))

        except (ValueError, KeyError, OSError, TypeError):
            continue

    gate(len(matches) == 1,
         f"EXACT_SOURCE_MATCH_COUNT:{config}:{len(matches)}")

    return matches[0]

def startup_args(log):
    lines = [
        x for x in load(log).splitlines()
        if "non-default args:" in x
    ]

    gate(bool(lines), "STARTUP_ARGS_MISSING")

    return ast.literal_eval(
        lines[-1].split("non-default args:", 1)[1].strip()
    )

def reconstruct_legacy_vllm(log):
    args = startup_args(log)

    allowed = {
        "model_tag", "model", "tokenizer", "chat_template",
        "host", "port", "seed", "max_model_len",
        "served_model_name", "gpu_memory_utilization",
        "max_num_seqs", "tensor_parallel_size",
        "trust_remote_code", "dtype"
    }

    gate(
        set(args).issubset(allowed),
        "UNHANDLED_STARTUP_ARGS:" + str(set(args) - allowed)
    )

    model = args.get("model", args.get("model_tag"))

    gate(bool(model), "MODEL_PATH")

    cmd = [str(BIN), "serve", model]

    for key, value in args.items():
        if key in {"model", "model_tag"}:
            continue

        flag = "--" + key.replace("_", "-")

        if isinstance(value, bool):
            if value:
                cmd.append(flag)

        elif isinstance(value, list):
            gate(len(value) == 1, "MULTIPLE_ALIASES")
            cmd.extend([flag, str(value[0])])

        else:
            cmd.extend([flag, str(value)])

    return cmd

print("\n===== VLLM PREFLIGHT =====")

data = {}
plans = []

for config, resource in sorted(resources.items()):

    if resource["backend"] != "VLLM":
        continue

    c = config.replace("/", "_")

    if config in bindings:
        b = bindings[config]

        rp = Path(b["raw_path"])
        pp = Path(b["protocol_path"])
        gp = Path(b["gpu_samples_path"])

        gate(sha(rp) == b["raw_sha256"], c + "_RAW_HASH")
        gate(sha(pp) == b["protocol_sha256"], c + "_PROTOCOL_HASH")
        gate(sha(gp) == b["gpu_samples_sha256"], c + "_GPU_HASH")

        folder = rp.parent
        rows, files = read_records(folder)

        protocol = js(pp)
        cmd = list(protocol["measurement_command"])

        gate(
            inventory(Path(cmd[2])) == protocol["identity"],
            c + "_ARTIFACT_IDENTITY"
        )

    else:
        folder, rows, files = matching_legacy(config, resource)
        pp = None
        cmd = reconstruct_legacy_vllm(log_path(folder))

    request_gate(rows)

    gate(
        [normalized(r["request"]) for r in rows]
        == reference_requests,
        c + "_FULL_REQUEST_SEQUENCE"
    )

    gate(resource_match(rows, resource), c + "_SOURCE_METRICS")

    log = log_path(folder)

    gate(log is not None, c + "_SERVER_LOG")

    text = load(log)

    gate(
        "Initializing a V1 LLM engine (v0.22.1)" in text,
        c + "_VLLM_VERSION"
    )

    gate("enforce_eager=False" in text, c + "_SOURCE_MODE")
    gate("kv_cache_dtype=auto" in text, c + "_CACHE_DTYPE")
    gate(arg(cmd, "--max-model-len") == "8192", c + "_CONTEXT")

    gate("--enforce-eager" not in cmd, c + "_EAGER_FLAG")
    gate("--kv-cache-memory-bytes" not in cmd, c + "_EXISTING_CACHE_OVERRIDE")

    available = re.findall(
        r"Available KV cache memory:\s*([\d.]+)\s*GiB",
        text
    )

    capacities = re.findall(
        r"GPU KV cache size:\s*([\d,]+)\s*tokens",
        text
    )

    gate(bool(available and capacities), c + "_CACHE_LOG")

    old_capacity = int(capacities[-1].replace(",", ""))
    old_budget = float(available[-1])

    gate(old_capacity >= CTX and old_budget > 0,
         c + "_CACHE_SOURCE")

    initial_mib = math.ceil(
        max(map(float, available)) * 1024 * CTX / old_capacity
    ) + 16

    cache_bytes = initial_mib * 1024**2

    gpus = json.loads(resource["physical_gpu_ids"])

    gate(
        len(gpus) == int(resource["gpu_count"]),
        c + "_GPU_COUNT"
    )

    gate(
        int(arg(cmd, "--tensor-parallel-size", "1")) == len(gpus),
        c + "_TP"
    )

    for flag in ("--tokenizer", "--chat-template", "--hf-config-path"):
        value = arg(cmd, flag)

        if value is not None:
            gate(Path(value).exists(), c + "_" + flag)

    data[c] = {
        "command": cmd,
        "rows": rows,
        "gpus": gpus,
        "eager": False,
        "artifact": cmd[2],
        "identity": inventory(Path(cmd[2])),
        "cache_bytes": cache_bytes,
        "target_context_tokens": CTX,
        "maximum_cache_capacity_tokens": MAX_CAPACITY,
        "source_folder": str(folder),
        "source_log_sha256": sha(log),
        "source_raw_hashes": {
            str(p): sha(p) for p in files
        },
        "source_protocol_sha256": sha(pp) if pp else None
    }

    gate(bool(data[c]["identity"]), c + "_ARTIFACT_MISSING")

    plans.append({
        k: v for k, v in data[c].items() if k != "rows"
    })

    print(
        f"PREFLIGHT={len(data)}/12 | {c} | "
        f"OLD_CACHE_TOKENS={old_capacity} | "
        f"INITIAL_CACHE_MIB={initial_mib} | PASS"
    )

gate(len(data) == 12, "VLLM_SCOPE")

save(W / "VLLM_MEASUREMENT_PLAN.json", plans)

print("VLLM_PREFLIGHT=12/12")

print("\n===== LLAMA_CPP REUSE CHECK =====")

llama_audit = []

for config, resource in sorted(resources.items()):

    if resource["backend"] != "LLAMA_CPP_CUDA":
        continue

    item = {"config": config, "status": "HOLD"}

    try:
        if config in bindings:
            b = bindings[config]
            folder = Path(b["raw_path"]).parent

            gate(
                sha(Path(b["raw_path"])) == b["raw_sha256"],
                "RAW_HASH"
            )

            rows, files = read_records(folder)

        else:
            folder, rows, files = matching_legacy(config, resource)

        request_gate(rows)
        gate(resource_match(rows, resource), "SOURCE_METRICS")

        log = log_path(folder)
        gate(log is not None, "SERVER_LOG")

        text = load(log)

        context = re.findall(
            r"\bn_ctx_per_seq\s*=\s*(\d+)", text
        )

        if not context:
            context = re.findall(r"\bn_ctx\s*=\s*(\d+)", text)

        parallel = re.findall(
            r"\bn_seq_max\s*=\s*(\d+)", text
        )

        kv_lines = [
            line.strip()
            for line in text.splitlines()
            if re.search(
                r"KV.*buffer|KV.*cache|type_k|type_v|K\s*\(f16\)|V\s*\(f16\)",
                line, re.I
            )
        ]

        item.update({
            "folder": str(folder),
            "context": context,
            "parallel": parallel,
            "kv_evidence": kv_lines[:20],
            "log_sha256": sha(log)
        })

        gate(bool(context and parallel), "CONTEXT_OR_SLOT_EVIDENCE")
        gate(int(context[-1]) == CTX, "CONTEXT_MISMATCH")
        gate(int(parallel[-1]) == 1, "PARALLEL_MISMATCH")

        joined = "\n".join(kv_lines)

        k16 = bool(re.search(
            r"K\s*\((?:f16|bf16)\)|type_k\s*=\s*['\"]?(?:f16|bf16)",
            joined, re.I
        ))

        v16 = bool(re.search(
            r"V\s*\((?:f16|bf16)\)|type_v\s*=\s*['\"]?(?:f16|bf16)",
            joined, re.I
        ))

        gate(k16 and v16, "KV_DTYPE_EVIDENCE")

        item["status"] = "REUSE_PROTOCOL_PASS"

    except Exception as exc:
        item["reason"] = repr(exc)

    llama_audit.append(item)

    print(
        config + " | " + item["status"] +
        (" | " + item["reason"] if "reason" in item else "")
    )

save(W / "LLAMA_REUSE_AUDIT_28.json", llama_audit)

llama_pass = sum(
    x["status"] == "REUSE_PROTOCOL_PASS"
    for x in llama_audit
)

gate(len(llama_audit) == 28, "LLAMA_SCOPE")

print(f"LLAMA_REUSE_PROTOCOL_PASS={llama_pass}/28")
print(f"LLAMA_REUSE_UNRESOLVED={28-llama_pass}")

print("\n===== FIXED KV RESOURCE MEASUREMENT =====")

results = []

try:
    for i, c in enumerate(data, 1):

        result = run(c, "PRIMARY", False, i)
        results.append(result)

        save(W / "PARTIAL_RESULTS.json", results)

        if result["status"] != "MEASURED_REVIEW_PENDING":
            print("MEASUREMENT_HOLD=" + c)
            print("STOP_REMAINING_CONFIGS=YES")
            break

finally:
    unchanged = all(
        sha(p) == h for p, h in baseline.items()
    )

    passed = sum(
        x["status"] == "MEASURED_REVIEW_PENDING"
        for x in results
    )

    summary = {
        "status": (
            "FIXED_KV_VLLM_COMPLETE_REVIEW_PENDING"
            if passed == 12 and unchanged else "HOLD"
        ),
        "vllm_pass": passed,
        "llama_reuse_pass": llama_pass,
        "llama_reuse_unresolved": 28 - llama_pass,
        "results": results,
        **COUNTS,
        "active_files_unchanged": unchanged,
        "benchmark_prompts": 0,
        "judge_requests": 0,
        "score_writes": 0,
        "canonical_results_writes": 0,
        "authority_writes": 0,
        "weight_writes": 0,
        "files_deleted": 0
    }

    save(W / "SUMMARY.json", summary)

    print("\n===== FINAL COMPARISON =====")

    for x in results:
        key = x["config"].replace("_", "/")
        previous = resources[key]

        print(
            key +
            " | STATUS=" + x["status"] +
            " | CACHE_TOKENS=" +
            str(x.get("kv_cache_capacity_tokens")) +
            " | OLD_VRAM_MIB=" +
            previous["sum_of_device_peaks_mib"] +
            " | NEW_VRAM_MIB=" +
            str(x.get("sum_of_device_peaks_mib")) +
            " | OLD_TPS=" +
            previous["observed_completion_tokens_per_sec"] +
            " | NEW_TPS=" +
            str(x.get("observed_completion_tokens_per_sec")) +
            " | OLD_LATENCY=" +
            previous["mean_observed_latency_sec"] +
            " | NEW_LATENCY=" +
            str(x.get("mean_observed_latency_sec")) +
            " | ERROR=" + str(x.get("error"))
        )

    print("\n===== FINAL STATUS =====")

    for k, v in summary.items():
        if k != "results":
            print(k.upper() + "=" + str(v))

    print("OVERALL_PROGRESS_APPROX=" +
          ("70%" if passed == 12 and unchanged else "65%"))

    print("OUTPUT_DIR=" + str(W))
    print("=" * 100)

raise SystemExit(
    0 if passed == 12 and unchanged else 2
)
