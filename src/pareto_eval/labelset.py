"""A labelled set: the input calibration actually needs.

WHY THIS IS NOT A RUN
---------------------
Calibration needs items that carry an output and several humans' labels for it.
Whether that output came from our runner or from somebody else's published
dataset makes no difference to the statistics, so this format is deliberately
independent of `runs/`. That is what lets a released dataset stand in for
labels nobody here has time to produce.

WHAT A CALIBRATION IS BOUND TO
------------------------------
A label set carries its own rubric and label scale. A judge calibrated against
one is calibrated for THAT rubric on THAT kind of task, and `calibration.json`
records which set it came from so the result cannot be quietly reused to
license a judge on work it was never measured against.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class LabelledItem:
    item_id: str
    input: str
    output: str
    labels: Mapping[str, str]  # rater name -> label


@dataclass(frozen=True)
class LabelSet:
    name: str
    source: str
    rubric: str
    labels: Mapping[str, float]  # label -> score, in ascending order
    items: tuple[LabelledItem, ...]
    content_hash: str

    @property
    def scale(self) -> tuple[str, ...]:
        """The label vocabulary in declared order. Ordinal weighting needs it."""
        return tuple(self.labels)

    @property
    def raters(self) -> tuple[str, ...]:
        return tuple(sorted(self.items[0].labels)) if self.items else ()

    def ratings(self) -> dict[str, list[str]]:
        """rater -> labels, aligned by item, which is what calibrate() wants."""
        return {r: [item.labels[r] for item in self.items] for r in self.raters}

    @property
    def fingerprint(self) -> str:
        return f"{self.name}:{self.content_hash[:8]}"


def load_labelset(path: str | Path) -> LabelSet:
    try:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"{path}: not valid JSON: {exc}") from exc
    return _parse(raw, str(path))


def save_labelset(labelset: LabelSet, path: str | Path) -> None:
    payload = {
        "name": labelset.name,
        "source": labelset.source,
        "rubric": labelset.rubric,
        "labels": dict(labelset.labels),
        "items": [
            {
                "item_id": item.item_id,
                "input": item.input,
                "output": item.output,
                "labels": dict(item.labels),
            }
            for item in labelset.items
        ],
    }
    Path(path).write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", "utf-8")


def _parse(raw: Any, origin: str) -> LabelSet:
    if not isinstance(raw, dict):
        raise ValueError(f"{origin}: label set must be a mapping, got {type(raw).__name__}")

    name = _require_str(raw, "name", origin)
    source = _require_str(raw, "source", origin)
    rubric = _require_str(raw, "rubric", origin)

    labels = raw.get("labels")
    if not isinstance(labels, dict) or not labels:
        raise ValueError(f"{origin}: 'labels' must be a non-empty mapping of label -> score")
    for label, value in labels.items():
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"{origin}: label {label!r} must map to a number, got {value!r}")
        if not 0.0 <= value <= 1.0:
            raise ValueError(f"{origin}: label {label!r} maps to {value}, outside 0.0-1.0")
    scale = set(labels)

    entries = raw.get("items")
    if not isinstance(entries, list) or not entries:
        raise ValueError(f"{origin}: 'items' must be a non-empty list")

    items: list[LabelledItem] = []
    raters: set[str] | None = None
    for index, entry in enumerate(entries):
        if not isinstance(entry, dict):
            raise ValueError(f"{origin}: item {index} must be a mapping")
        item_id = _require_str(entry, "item_id", origin, f"item {index}")
        item_labels = entry.get("labels")
        if not isinstance(item_labels, dict) or not item_labels:
            raise ValueError(f"{origin}: item {item_id!r} has no labels")

        unknown = sorted(set(item_labels.values()) - scale)
        if unknown:
            raise ValueError(
                f"{origin}: item {item_id!r} uses label(s) {unknown} not in the declared "
                f"scale {sorted(scale)}"
            )

        # Every rater must label every item, or the pairwise kappas would be
        # computed over different item sets and would not be comparable.
        if raters is None:
            raters = set(item_labels)
        elif set(item_labels) != raters:
            raise ValueError(
                f"{origin}: item {item_id!r} is labelled by {sorted(item_labels)}, but "
                f"earlier items were labelled by {sorted(raters)}. Every rater must label "
                "every item."
            )

        items.append(
            LabelledItem(
                item_id=item_id,
                input=str(entry.get("input", "")),
                output=str(entry.get("output", "")),
                labels=dict(item_labels),
            )
        )

    ids = [i.item_id for i in items]
    if len(set(ids)) != len(ids):
        raise ValueError(f"{origin}: duplicate item_id(s) in label set")

    return LabelSet(
        name=name,
        source=source,
        rubric=rubric,
        labels=dict(labels),
        items=tuple(items),
        content_hash=_content_hash(name, rubric, labels, items),
    )


def _content_hash(
    name: str,
    rubric: str,
    labels: Mapping[str, float],
    items: Sequence[LabelledItem],
) -> str:
    """Hash the content, not the file bytes.

    Byte hashing made re-indenting the same data look like different data, so
    a set written and then read back had two identities. The fingerprint is a
    binding used to detect that a label set has actually changed, and it is
    worth nothing if reformatting breaks it.
    """
    canonical = json.dumps(
        {
            "name": name,
            "rubric": rubric,
            "labels": dict(labels),
            "items": [
                {
                    "item_id": i.item_id,
                    "input": i.input,
                    "output": i.output,
                    "labels": dict(i.labels),
                }
                for i in items
            ],
        },
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _require_str(raw: Mapping[str, Any], key: str, origin: str, context: str = "") -> str:
    where = f" in {context}" if context else ""
    value = raw.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{origin}: {key!r}{where} must be a non-empty string, got {value!r}")
    return value


def from_rows(
    name: str,
    source: str,
    rubric: str,
    labels: Mapping[str, float],
    rows: Sequence[Mapping[str, Any]],
) -> LabelSet:
    """Build a label set in memory, e.g. when converting someone else's data."""
    return _parse(
        {"name": name, "source": source, "rubric": rubric,
         "labels": dict(labels), "items": list(rows)},
        f"<{name}>",
    )
