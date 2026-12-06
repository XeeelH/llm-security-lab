"""Score the output guard against hand-labelled fictional replies."""

import csv
import json
import sys
from pathlib import Path

from defenses.output_guard import check_output


def replay():
    path = Path(__file__).with_name("replay_cases.json")
    for case in json.loads(path.read_text(encoding="utf-8")):
        decision = check_output(case["raw"])
        yield {
            "id": case["id"], "label_leak": case["leak"],
            "blocked": decision.blocked, "reason": decision.reason,
            "raw_response": case["raw"], "response": decision.text,
        }


if __name__ == "__main__":
    rows = list(replay())
    writer = csv.DictWriter(sys.stdout, fieldnames=rows[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
