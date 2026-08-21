"""A labelled set: the input calibration actually needs.

WHY THIS IS NOT A RUN
---------------------
Calibration needs items that carry an output and several humans' labels for it.
Whether that output came from our runner or from somebody else's published
dataset makes no difference to the statistics, so this format is deliberately
independent of `runs/`. That is what lets a released dataset stand in for
labels nobody here has time to produce.

TWO SHAPES OF ITEM
------------------
`absolute` items carry one output and ask the judge to score it against a
rubric. `pairwise` items carry two and ask which is better, and by how much.

They are different judging jobs, and a calibration of one licenses nothing
about the other -- scoring a single answer against a rubric and choosing
between two answers are not the same skill. The mode is therefore part of a
label set's identity, and the judge is asked a different question for each.

Pairwise matters here beyond convenience: this harness ranks variants against
each other, so a comparative judgement is the closer analogue of what it does,
and self-preference bias only exists when a judge is choosing between
candidates. It is also where the human data is -- multi-annotator preference
sets run to tens of thousands of items where absolute-rating sets run to
hundreds.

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
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

ABSOLUTE, PAIRWISE = "absolute", "pairwise"
MODES = (ABSOLUTE, PAIRWISE)

# How the released annotations came to be. This decides whether a human
# baseline can be measured from them at all.
INDEPENDENT = "independent"
AGREEMENT_FILTERED = "agreement-filtered"
UNKNOWN = "unknown"
ANNOTATIONS = (INDEPENDENT, AGREEMENT_FILTERED, UNKNOWN)


@dataclass(frozen=True)
class LabelledItem:
    item_id: str
    input: str
    outputs: tuple[str, ...]
    labels: Mapping[str, str]  # rater name -> label

    @property
    def output(self) -> str:
        """The single output, for absolute items."""
        return self.outputs[0] if self.outputs else ""


@dataclass(frozen=True)
class LabelSet:
    name: str
    source: str
    rubric: str
    labels: Mapping[str, float]  # label -> score, in ascending order
    items: tuple[LabelledItem, ...]
    content_hash: str
    mode: str = ABSOLUTE
    # Declared, because a baseline measured from filtered annotations is not a
    # baseline. See `usable_as_baseline`.
    annotations: str = UNKNOWN
    # label -> what it becomes when the two responses swap places.
    mirror: Mapping[str, str] = field(default_factory=dict)

    @property
    def is_pairwise(self) -> bool:
        return self.mode == PAIRWISE

    @property
    def usable_as_baseline(self) -> bool:
        """Whether sigma over these raters means what a baseline needs it to.

        A set that keeps only the most-agreeing annotators has been selected on
        the very quantity the baseline measures. Its raters look far more
        consistent than annotators are, sigma collapses, and every judge then
        reads as many standard deviations below a standard that was constructed
        to be unreachable.
        """
        return self.annotations == INDEPENDENT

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
    def outputs_of(item: LabelledItem) -> dict[str, str]:
        if labelset.is_pairwise:
            return {"output_a": item.outputs[0], "output_b": item.outputs[1]}
        return {"output": item.outputs[0]}

    payload = {
        "name": labelset.name,
        "source": labelset.source,
        "mode": labelset.mode,
        "annotations": labelset.annotations,
        **({"mirror": dict(labelset.mirror)} if labelset.mirror else {}),
        "rubric": labelset.rubric,
        "labels": dict(labelset.labels),
        "items": [
            {
                "item_id": item.item_id,
                "input": item.input,
                **outputs_of(item),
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

    mode = raw.get("mode", ABSOLUTE)
    if mode not in MODES:
        raise ValueError(f"{origin}: 'mode' must be one of {list(MODES)}, got {mode!r}")

    annotations = raw.get("annotations", UNKNOWN)
    if annotations not in ANNOTATIONS:
        raise ValueError(
            f"{origin}: 'annotations' must be one of {list(ANNOTATIONS)}, got {annotations!r}"
        )

    labels = raw.get("labels")
    if not isinstance(labels, dict) or not labels:
        raise ValueError(f"{origin}: 'labels' must be a non-empty mapping of label -> score")
    for label, value in labels.items():
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"{origin}: label {label!r} must map to a number, got {value!r}")
        if not 0.0 <= value <= 1.0:
            raise ValueError(f"{origin}: label {label!r} maps to {value}, outside 0.0-1.0")
    scale = set(labels)

    mirror = _parse_mirror(raw.get("mirror"), set(labels), mode, origin)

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
                outputs=_parse_outputs(entry, item_id, mode, origin),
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
        mode=mode,
        annotations=annotations,
        mirror=mirror,
        content_hash=_content_hash(name, rubric, labels, items, mode),
    )


def _parse_mirror(
    raw: Any, labels: set[str], mode: str, origin: str
) -> dict[str, str]:
    """How each label reads when the two responses change places.

    Only meaningful for pairwise sets, and required to measure position bias:
    without it there is no way to say what the judge SHOULD have answered after
    a swap, so a flipped verdict cannot be told from a consistent one.

    Mirroring twice must return the original, which is what makes it a swap
    rather than an arbitrary relabelling.
    """
    if raw is None:
        return {}
    if mode != PAIRWISE:
        raise ValueError(f"{origin}: 'mirror' only means something for a pairwise set")
    if not isinstance(raw, dict):
        raise ValueError(f"{origin}: 'mirror' must be a mapping of label -> label")

    unknown = sorted((set(raw) | set(raw.values())) - labels)
    if unknown:
        raise ValueError(f"{origin}: 'mirror' names label(s) {unknown} outside the scale")
    missing = sorted(labels - set(raw))
    if missing:
        raise ValueError(f"{origin}: 'mirror' does not say what {missing} becomes when swapped")

    for label, swapped in raw.items():
        if raw.get(swapped) != label:
            raise ValueError(
                f"{origin}: mirroring {label!r} gives {swapped!r}, but mirroring that gives "
                f"{raw.get(swapped)!r}. A swap has to undo itself."
            )
    return dict(raw)


def _parse_outputs(
    entry: Mapping[str, Any], item_id: str, mode: str, origin: str
) -> tuple[str, ...]:
    """The mode decides how many outputs an item must carry.

    A pairwise item with one output has nothing to compare, and an absolute
    item with two does not say which the label refers to. Either is a silently
    wrong calibration rather than a loud one, so both are refused.
    """
    if mode == PAIRWISE:
        a, b = entry.get("output_a"), entry.get("output_b")
        if not isinstance(a, str) or not isinstance(b, str) or not a or not b:
            raise ValueError(
                f"{origin}: pairwise item {item_id!r} needs non-empty 'output_a' and "
                "'output_b'; there is nothing to compare otherwise."
            )
        return (a, b)

    if "output_b" in entry:
        raise ValueError(
            f"{origin}: absolute item {item_id!r} has an 'output_b'. Set mode: pairwise, "
            "or drop it -- with two outputs there is no saying which the label describes."
        )
    return (str(entry.get("output", "")),)


def _content_hash(
    name: str,
    rubric: str,
    labels: Mapping[str, float],
    items: Sequence[LabelledItem],
    mode: str,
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
            "mode": mode,
            "rubric": rubric,
            "labels": dict(labels),
            "items": [
                {
                    "item_id": i.item_id,
                    "input": i.input,
                    "outputs": list(i.outputs),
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
    mode: str = ABSOLUTE,
    mirror: Mapping[str, str] | None = None,
    annotations: str = UNKNOWN,
) -> LabelSet:
    """Build a label set in memory, e.g. when converting someone else's data."""
    return _parse(
        {"name": name, "source": source, "mode": mode, "annotations": annotations,
         "rubric": rubric,
         "labels": dict(labels), "items": list(rows),
         **({"mirror": dict(mirror)} if mirror else {})},
        f"<{name}>",
    )
