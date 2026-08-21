#!/usr/bin/env python3
"""Convert NVIDIA's HelpSteer3 preference split into a pairwise label set.

WHY THIS ONE
------------
Judge calibration needs items several humans labelled independently, and
multi-annotator data is scarce. HelpSteer3's preference split has 38,459 items,
exactly three annotators each, an ordinal scale, and three domains (code,
general, multilingual). The absolute-rating set we started from has 200 items
from one domain.

It is CC-BY-4.0 -- attribution, no share-alike -- so unlike the earlier set it
would not oblige an MIT repo to change licence. We fetch rather than vendor
anyway: a label set is an input to a run, not a test fixture, and the
no-network rule governs the test suite.

IT CANNOT SERVE AS A HUMAN BASELINE
-----------------------------------
The card says each sample was annotated by three to five people and that they
"release only the three annotations that agree with one another the most to
remove outliers". That is selection on the quantity a baseline measures. In the
released set all three annotators pick the same winner on 98.8% of items, where
the LLM-as-a-judge literature puts genuine human-human agreement nearer 80%.

So this is marked `annotations=agreement-filtered` and `pareto-eval calibrate`
refuses to build a baseline from it. It remains excellent for what it was made
for, and useful here for comparing judges against each other.

WHAT IT DOES NOT SETTLE
-----------------------
This calibrates PAIRWISE judging: choosing between two responses. A judge
calibrated here has not been shown to score a single answer against a rubric,
which is a different job. calibration.json records the label set, so the two
cannot be confused.

    uv run python scripts/fetch_helpsteer3.py [--limit 600]
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from pareto_eval.labelset import (  # noqa: E402
    AGREEMENT_FILTERED,
    PAIRWISE,
    from_rows,
    save_labelset,
)

SOURCE = "https://huggingface.co/datasets/nvidia/HelpSteer3"
ROWS = (
    "https://datasets-server.huggingface.co/rows"
    "?dataset=nvidia%2FHelpSteer3&config=preference&split=train"
)
OUT = Path(__file__).resolve().parent.parent / "labels" / "helpsteer3-preference.json"

RUBRIC = """\
Two responses answer the same request. Decide which is better and by how much,
weighing correctness first, then how completely it addresses what was asked,
then clarity. Judge the responses, not their order.

  A3  response A is much better       B3  response B is much better
  A2  response A is better            B2  response B is better
  A1  response A is slightly better   B1  response B is slightly better
"""

# HelpSteer3 scores run -3..3, negative favouring response 1. Mapped onto
# ordered labels, and onto [0, 1] for the correlation screen -- the ordering is
# the claim that "slightly better" sits between "better" and the other side.
SCORE_TO_LABEL = {-3: "A3", -2: "A2", -1: "A1", 1: "B1", 2: "B2", 3: "B3"}
LABELS = {"A3": 0.0, "A2": 0.2, "A1": 0.4, "B1": 0.6, "B2": 0.8, "B3": 1.0}

# What each label must become when the two responses are swapped, for the
# position-bias check.
MIRROR = {"A3": "B3", "A2": "B2", "A1": "B1", "B1": "A1", "B2": "A2", "B3": "A3"}


def fetch(limit: int, page: int = 100) -> list[dict]:
    rows: list[dict] = []
    offset = 0
    while len(rows) < limit:
        want = min(page, limit - len(rows))
        with urllib.request.urlopen(f"{ROWS}&offset={offset}&length={want}", timeout=120) as r:
            batch = json.load(r).get("rows", [])
        if not batch:
            break
        rows += [x["row"] for x in batch]
        offset += len(batch)
        print(f"  fetched {len(rows)}/{limit}", end="\r", flush=True)
    print()
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--limit",
        type=int,
        default=600,
        help=(
            "how many items to convert. 600 is where the measured sampling noise "
            "falls to about the width of the gate's decision band; see ROADMAP 'Parked'"
        ),
    )
    parser.add_argument("--stride", type=int, default=1,
                        help="take every Nth row, to spread across domains")
    args = parser.parse_args()

    print(f"fetching {args.limit} items from {SOURCE}")
    raw = fetch(args.limit * args.stride)

    items, skipped, empty = [], 0, 0
    for index, row in enumerate(raw[:: args.stride]):
        # A few rows carry an empty response. There is nothing to compare, and
        # the label set validator refuses them, so drop them here with a count.
        if not (row.get("response1") or "").strip() or not (row.get("response2") or "").strip():
            empty += 1
            continue
        annotations = row.get("individual_preference") or []
        labels = {}
        for n, entry in enumerate(annotations, start=1):
            label = SCORE_TO_LABEL.get(entry.get("score"))
            if label is None:  # a 0 means the annotator declined to choose
                break
            labels[f"Annotator_{n}"] = label
        # Every rater must label every item or the pairwise kappas would cover
        # different item sets, so a partial row is dropped whole.
        if len(labels) != 3:
            skipped += 1
            continue
        items.append(
            {
                "item_id": f"HS3_{index}",
                "input": _render(row.get("context") or []),
                "output_a": row["response1"],
                "output_b": row["response2"],
                "labels": labels,
            }
        )

    labelset = from_rows(
        name="helpsteer3-preference",
        source=SOURCE,
        rubric=RUBRIC,
        labels=LABELS,
        rows=items,
        mode=PAIRWISE,
        mirror=MIRROR,
        annotations=AGREEMENT_FILTERED,
    )
    OUT.parent.mkdir(parents=True, exist_ok=True)
    save_labelset(labelset, OUT)

    print(f"wrote {OUT}")
    print(f"  {len(labelset.items)} items "
          f"({skipped} dropped for incomplete ratings, {empty} for an empty response)")
    print(f"  raters: {list(labelset.raters)}  mode: {labelset.mode}")
    print(f"  fingerprint {labelset.fingerprint}")
    print("\nCC BY 4.0, (c) NVIDIA Corporation. Not redistributed by this repo.")
    return 0


def _render(context: list[dict]) -> str:
    return "\n\n".join(f"{turn.get('role', '?').upper()}: {turn.get('content', '')}"
                       for turn in context)


if __name__ == "__main__":
    raise SystemExit(main())
