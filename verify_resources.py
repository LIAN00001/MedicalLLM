"""Check mean latency and aggregate completion throughput from saved requests, offline."""

import csv
import json
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parent


def read_table(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    table = {row["config"]: row for row in rows}
    if len(table) != 40 or len(rows) != len(table):
        raise ValueError(f"{path.name}: expected 40 unique configurations")
    return table


def requests(folder, count):
    paths = sorted(folder.glob("measured_*.json")) + list(folder.glob("Raw_Requests.jsonl"))
    if len(paths) != count:
        raise ValueError(f"{folder.name}: expected {count} request files, found {len(paths)}")
    for path in paths:
        with path.open(encoding="utf-8-sig") as stream:
            if path.suffix == ".jsonl":
                yield from (json.loads(line) for line in stream if line.strip())
            else:
                yield json.load(stream)


def verify(root=ROOT):
    resources = root / "05_Resources"
    index = read_table(resources / "request_index.csv")
    frozen = read_table(root / "06_Analysis/data/frozen/3C/RESOURCE_CONFIGS_40.csv")
    if index.keys() != frozen.keys():
        raise ValueError("Request index and frozen configuration sets differ")

    measured = skipped = 0
    for config, entry in index.items():
        target = frozen[config]
        if entry["source"] != target["source"]:
            raise ValueError(f"{config}: measurement sources differ")
        folder = resources / "requests" / config.replace("/", "_")
        seen = set()
        times = []
        tokens = 0
        for row in requests(folder, int(entry["files"])):
            phase = row.get("phase", row.get("type"))
            key = phase, row["index"]
            if phase not in ("warmup", "measured") or key in seen:
                raise ValueError(f"{config}: invalid or duplicate request {key}")
            seen.add(key)
            if phase == "warmup":
                continue
            seconds = float(row.get("elapsed_sec", row.get("seconds")))
            count = row["completion_tokens"]
            if not math.isfinite(seconds) or seconds <= 0 or type(count) is not int or count < 0:
                raise ValueError(f"{config}: invalid time or completion count at {key}")
            times.append(seconds)
            tokens += count

        warmups = len(seen) - len(times)
        if not (len(times) == int(entry["measured_requests"]) == int(target["measured_requests"]) == 10
                and warmups == int(entry["warmups_inside_files"])):
            raise ValueError(f"{config}: measured or warmup count mismatch")
        elapsed = math.fsum(times)
        # Only the REMEASURE summaries were rounded to four decimal places.
        tolerance = 0.00005 + 1e-12 if target["source"].startswith("REMEASURE_") else 1e-10
        for field, actual in (("mean_observed_latency_sec", elapsed / len(times)),
                              ("observed_completion_tokens_per_sec", tokens / elapsed)):
            if not math.isclose(actual, float(target[field]), rel_tol=0, abs_tol=tolerance):
                raise ValueError(f"{config}: {field} computed {actual}, expected {target[field]}")
        measured += len(times)
        skipped += warmups
    return len(index), measured, skipped


if __name__ == "__main__":
    try:
        configs, timed, warmups = verify()
    except (OSError, ValueError, TypeError, KeyError, OverflowError, csv.Error) as error:
        raise SystemExit(f"Resource verification failed: {error}") from None
    print(f"Verified latency and throughput: {configs} configurations, "
          f"{timed} measured requests, {warmups} warmups excluded")
