"""Review interface reconstructed from the archived compatibility workflow."""
import json
from pathlib import Path
from medhalt_support import adapter, rules

def make_scorer():
    folder = Path(__file__).resolve().parent / "medhalt_support"
    adapter.OFFICIAL = folder / "official.py"

    base = adapter.make_base(
        json.loads((folder / "tasks.json").read_bytes())
    )

    parser = adapter.load_official_clean_output()

    def score(task, rid, response, ground_truth):
        data = adapter.official_parse(parser, rid, response)
        value, key = base.get_task_value(task, data)

        if not rules.scalar_value(value):
            value, key = None, None

        result = rules.conservative_parse(
            base, task, response, value, key
        )

        return bool(
            result["status"] == "valid"
            and rules.exact_ci(
                result.get("value"),
                ground_truth
            )
        )

    return score
