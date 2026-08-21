#!/usr/bin/env python3
"""Convert NVIDIA's Judge's Verdict annotations into a pareto-eval label set.

FETCHED, NOT VENDORED
---------------------
The dataset is CC BY-SA 4.0 and this repository is MIT. Copying the items in
would make that directory share-alike and oblige the repo to say so. Since a
label set is an input to a run rather than a test fixture, it can simply be
downloaded on demand -- the no-network rule governs the test suite, not setup.
The output lands in labels/, which is gitignored.

WHAT THIS BUYS
--------------
Three genuinely independent human raters over 200 items on an ordinal scale.
That is the part you cannot manufacture alone: labelling everything yourself
three times measures your own consistency, not inter-annotator disagreement,
and it fails in the direction that looks rigorous.

WHAT IT DOES NOT BUY
--------------------
These are TechQA support answers graded for agreement with a reference. A judge
calibrated here is calibrated for THAT job. It says nothing about the same
model grading a summary for jargon, and `calibration.json` records the label
set so the result cannot be quietly reused elsewhere.

    uv run python scripts/fetch_judges_verdict.py
"""

from __future__ import annotations

import json
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from pareto_eval.labelset import INDEPENDENT, from_rows, save_labelset  # noqa: E402

SOURCE = "https://huggingface.co/datasets/nvidia/judges-verdict"
URL = f"{SOURCE}/resolve/main/annotations_train.json"
OUT = Path(__file__).resolve().parent.parent / "labels" / "judges-verdict-techqa.json"

# Their published annotation guideline, as the rubric the judge is given.
RUBRIC = """\
Grade the generated answer against the ground truth answer for the question.

1   the generated answer fully addresses the question and agrees with the
    ground truth
0.5 the generated answer covers the question only partially
0   the generated answer fails to address the question, or conflicts with the
    ground truth on a point of fact
"""

# Ordered ascending: weighted kappa needs the scale, and the order is the
# claim that 0.5 sits between 0 and 1.
LABELS = {"0": 0.0, "0.5": 0.5, "1": 1.0}


def main() -> int:
    print(f"fetching {URL}")
    with urllib.request.urlopen(URL, timeout=120) as response:
        rows = json.load(response)

    items = []
    for row in rows:
        annotations = row.get("annotations") or []
        if not annotations:
            continue
        items.append(
            {
                "item_id": row["item_name"],
                "input": f"QUESTION\n{row['question']}\n\nGROUND TRUTH\n{row['gt_answer']}",
                "output": row["gen_answer"],
                "labels": {a["annotator"]: str(a["score"]) for a in annotations},
            }
        )

    labelset = from_rows(
        name="judges-verdict-techqa",
        source=SOURCE,
        rubric=RUBRIC,
        labels=LABELS,
        rows=items,
        annotations=INDEPENDENT,
    )
    OUT.parent.mkdir(parents=True, exist_ok=True)
    save_labelset(labelset, OUT)

    print(f"wrote {OUT}")
    print(f"  {len(labelset.items)} items, raters: {list(labelset.raters)}")
    print(f"  fingerprint {labelset.fingerprint}")
    print("\nCC BY-SA 4.0, (c) NVIDIA Corporation. Not redistributed by this repo.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
