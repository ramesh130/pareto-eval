"""Suite loading and validation.

A SUITE IS VERSIONED DATA
-------------------------
Changing a task changes what the numbers mean. Comparing this week's frontier
against last month's is only meaningful if both ran the same suite, so every
run records the suite's version.

The version alone is not enough. The failure that actually happens is editing a
task and forgetting to bump: the run says "v1", the numbers say something else,
and nothing anywhere disagrees. So a suite also carries a content hash over
`tasks.yaml` AND the prompt files it references -- the prompt is as much a part
of what was measured as the task text. The version stays the human-facing
identifier; the hash is what catches the lie.

EVERYTHING IS VALIDATED BEFORE ANYTHING IS SPENT
------------------------------------------------
Every check here runs at load time: unknown scorers, missing expectation
fields, unreadable prompts, duplicate ids. A suite that would fail at task 31
must fail before task 1, because by then the first thirty tasks have been paid
for.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from .kappa import WEIGHTINGS
from .params import describe, is_nondeterministic, validate_params
from .scorers import spec_for
from .types import ToolSpec

# The effort levels the API accepts. Listed here rather than passed through so
# a typo fails at load instead of as a 400 mid-run.
# The union across providers; each provider rejects the ones its models do
# not take, so a level valid for one vendor still fails loudly on the other.
EFFORT_LEVELS = ("minimal", "low", "medium", "high", "xhigh", "max")

_VARIANT_KNOBS = ("max_tokens", "effort", "thinking")

# Everything a variant entry may legally contain. An unrecognised key used to
# be swept into `params` and silently dropped, so a suite could declare a
# configuration that was never executed -- the exact divergence this project
# refuses everywhere else.
_VARIANT_KEYS = frozenset({"id", "model", "prompt", "params", "passthrough", *_VARIANT_KNOBS})


@dataclass(frozen=True)
class Variant:
    """One configuration under test. Becomes one operating point.

    The prompt text is loaded eagerly and stored, not left as a path: it is
    part of what was measured, and reading it at run time would let the file
    change between the run starting and the task executing.
    """

    id: str
    model: str
    prompt_path: Path
    prompt: str
    max_tokens: int
    effort: str | None
    thinking: bool
    # Validated against `params.PARAM_SPECS` at load; the provider then checks
    # them against the specific model before the call.
    params: Mapping[str, Any] = field(default_factory=dict)
    # Deliberately unchecked vendor parameters. Opt-in and recorded, so nobody
    # can mistake them for something the harness verified.
    passthrough: Mapping[str, Any] = field(default_factory=dict)

    @property
    def nondeterministic(self) -> bool:
        return is_nondeterministic(self.params)

    def describe_params(self) -> str:
        return describe({**self.params, **self.passthrough})


@dataclass(frozen=True)
class Task:
    id: str
    input: str
    scorer: str
    expectation: Mapping[str, Any]


@dataclass(frozen=True)
class JudgeRequirement:
    """Which calibration a suite will accept for its judge.

    A calibration is measured on one label set, in one mode, with one ordinal
    weighting. Recording that made it auditable; declaring it here makes it
    enforceable, so a judge calibrated on somebody else's domain cannot quietly
    license scores on this suite's rubrics.
    """

    labelset: str
    weights: str | None = None

    def describe(self) -> str:
        weights = self.weights or "any weighting"
        return f"calibrated on {self.labelset!r} ({weights})"


@dataclass(frozen=True)
class Suite:
    name: str
    version: int
    path: Path
    content_hash: str
    variants: tuple[Variant, ...]
    tasks: tuple[Task, ...]
    tools: tuple[ToolSpec, ...] = ()
    judge: JudgeRequirement | None = None

    @property
    def fingerprint(self) -> str:
        """Short human-quotable identity, e.g. `example@1:3f2a1b9c`."""
        return f"{self.name}@{self.version}:{self.content_hash[:8]}"

    def unimplemented_scorers(self) -> list[str]:
        """Scorers this suite names that are not built at all.

        Deferred scorers do not count: they are built, they simply run in a
        second pass rather than inline.

        The runner refuses rather than skipping the tasks: an operating point
        aggregated over a subset of the suite is not comparable to one
        aggregated over all of it, and nothing downstream would show the gap.
        """
        return sorted({t.scorer for t in self.tasks if not spec_for(t.scorer).implemented})


def load_suite(path: str | Path) -> Suite:
    """Load `path` (a directory containing tasks.yaml, or the file itself)."""
    suite_dir, tasks_file = _resolve(Path(path))
    raw_bytes = tasks_file.read_bytes()

    try:
        raw = yaml.safe_load(raw_bytes.decode("utf-8"))
    except yaml.YAMLError as exc:
        raise ValueError(f"{tasks_file}: not valid YAML: {exc}") from exc

    if not isinstance(raw, dict):
        raise ValueError(
            f"{tasks_file}: suite must be a mapping, got {type(raw).__name__}"
        )

    name = _require_str(raw, "suite", tasks_file)
    version = _require_version(raw, tasks_file)
    defaults = _parse_defaults(raw.get("defaults"), tasks_file)
    variants = _parse_variants(raw.get("variants"), defaults, suite_dir, tasks_file)
    tools = _parse_tools(raw.get("tools"), tasks_file)
    judge = _parse_judge(raw.get("judge"), tasks_file)
    tasks = _parse_tasks(raw.get("tasks"), tasks_file)
    _reject_undeclared_tools(tasks, tools, tasks_file)

    return Suite(
        name=name,
        version=version,
        path=suite_dir,
        content_hash=_content_hash(raw_bytes, variants),
        variants=variants,
        tasks=tasks,
        tools=tools,
        judge=judge,
    )


def _resolve(path: Path) -> tuple[Path, Path]:
    if path.is_dir():
        tasks_file = path / "tasks.yaml"
        if not tasks_file.is_file():
            raise ValueError(f"{path}: no tasks.yaml in suite directory")
        return path, tasks_file
    if path.is_file():
        return path.parent, path
    raise ValueError(f"{path}: no such suite (expected a directory or a tasks.yaml)")


def _content_hash(raw_bytes: bytes, variants: Sequence[Variant]) -> str:
    """Hash of the suite text plus every prompt it references.

    Prompts are included because a changed prompt changes the result just as
    surely as a changed task does, and it would otherwise be the one edit the
    fingerprint could not see.
    """
    digest = hashlib.sha256()
    digest.update(raw_bytes)
    for variant in sorted(variants, key=lambda v: v.id):
        digest.update(b"\0")
        digest.update(variant.id.encode("utf-8"))
        digest.update(b"\0")
        digest.update(variant.prompt.encode("utf-8"))
    return digest.hexdigest()


def _parse_judge(raw: Any, origin: Path) -> JudgeRequirement | None:
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise ValueError(f"{origin}: 'judge' must be a mapping, got {type(raw).__name__}")

    unknown = sorted(set(raw) - {"labelset", "weights"})
    if unknown:
        raise ValueError(f"{origin}: unknown key(s) in 'judge': {unknown}")

    labelset = _require_str(raw, "labelset", origin, context="'judge'")
    weights = raw.get("weights")
    if weights is not None and weights not in ("none", *WEIGHTINGS):
        raise ValueError(
            f"{origin}: judge weights {weights!r} must be one of "
            f"{['none', *WEIGHTINGS]}, or omitted to accept any"
        )
    return JudgeRequirement(labelset=labelset, weights=None if weights == "none" else weights)


def _parse_tools(raw: Any, origin: Path) -> tuple[ToolSpec, ...]:
    """Tools are suite-level: every task sees the same set.

    Varying them per task would make two tasks incomparable for reasons the
    task text does not show.
    """
    if raw is None:
        return ()
    if not isinstance(raw, list) or not raw:
        raise ValueError(f"{origin}: 'tools' must be a non-empty list when present")

    tools: list[ToolSpec] = []
    for index, entry in enumerate(raw):
        if not isinstance(entry, dict):
            raise ValueError(
                f"{origin}: tool {index} must be a mapping, got {type(entry).__name__}"
            )
        name = _require_str(entry, "name", origin, context=f"tool {index}")
        description = _require_str(entry, "description", origin, context=f"tool {name!r}")
        schema = entry.get("input_schema")
        if not isinstance(schema, dict) or not schema:
            raise ValueError(
                f"{origin}: tool {name!r} needs a non-empty 'input_schema'; without one "
                "the model has nothing to fill in."
            )
        tools.append(ToolSpec(name=name, description=description, input_schema=schema))

    _reject_duplicates([t.name for t in tools], "tool", origin)
    return tuple(tools)


def _reject_undeclared_tools(
    tasks: Sequence[Task], tools: Sequence[ToolSpec], origin: Path
) -> None:
    """A task expecting a tool the suite never offers can never pass."""
    declared = {t.name for t in tools}
    for task in tasks:
        wanted = task.expectation.get("expected_tool")
        if task.scorer == "tool_call" and wanted not in declared:
            raise ValueError(
                f"{origin}: task {task.id!r} expects tool {wanted!r}, which the suite does "
                f"not declare. Declared tools: {sorted(declared)}. The model is never told "
                "that tool exists, so the task could only ever score 0."
            )


def _parse_defaults(raw: Any, origin: Path) -> dict[str, Any]:
    """Suite-level knobs every variant inherits unless it overrides them."""
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise ValueError(f"{origin}: 'defaults' must be a mapping, got {type(raw).__name__}")
    unknown = sorted(set(raw) - set(_VARIANT_KNOBS))
    if unknown:
        raise ValueError(
            f"{origin}: unknown key(s) in 'defaults': {unknown}; "
            f"settable defaults are {list(_VARIANT_KNOBS)}"
        )
    return dict(raw)


def _parse_variants(
    raw: Any, defaults: Mapping[str, Any], suite_dir: Path, origin: Path
) -> tuple[Variant, ...]:
    entries = _require_list(raw, "variants", origin)

    variants: list[Variant] = []
    for index, entry in enumerate(entries):
        if not isinstance(entry, dict):
            raise ValueError(
                f"{origin}: variant {index} must be a mapping, got {type(entry).__name__}"
            )
        vid = _require_str(entry, "id", origin, context=f"variant {index}")
        unknown = sorted(set(entry) - _VARIANT_KEYS)
        if unknown:
            raise ValueError(
                f"{origin}: variant {vid!r} has unknown key(s) {unknown}. Model "
                f"parameters go under 'params:'; settable keys are "
                f"{sorted(_VARIANT_KEYS)}."
            )
        model = _require_str(entry, "model", origin, context=f"variant {vid!r}")

        prompt_rel = _require_str(entry, "prompt", origin, context=f"variant {vid!r}")
        prompt_path = (suite_dir / prompt_rel).resolve()
        if not prompt_path.is_file():
            raise ValueError(
                f"{origin}: variant {vid!r} references prompt {prompt_rel!r}, "
                f"which does not exist at {prompt_path}"
            )
        prompt = prompt_path.read_text(encoding="utf-8")
        if not prompt.strip():
            raise ValueError(f"{origin}: variant {vid!r} prompt {prompt_rel!r} is empty")

        knobs = {**defaults, **{k: entry[k] for k in _VARIANT_KNOBS if k in entry}}
        variants.append(
            Variant(
                id=vid,
                model=model,
                prompt_path=prompt_path,
                prompt=prompt,
                max_tokens=_parse_max_tokens(knobs.get("max_tokens"), vid, origin),
                effort=_parse_effort(knobs.get("effort"), vid, origin),
                thinking=_parse_thinking(knobs.get("thinking"), vid, origin),
                params=validate_params(entry.get("params") or {}, f"{origin}: variant {vid!r}"),
                passthrough=_parse_passthrough(entry.get("passthrough"), vid, origin),
            )
        )

    _reject_duplicates([v.id for v in variants], "variant", origin)
    return tuple(variants)


def _parse_passthrough(raw: Any, vid: str, origin: Path) -> dict[str, Any]:
    """Unchecked vendor parameters, accepted only as an explicit opt-in."""
    if raw is None:
        return {}
    if not isinstance(raw, dict) or not raw:
        raise ValueError(
            f"{origin}: variant {vid!r} 'passthrough' must be a non-empty mapping"
        )
    return dict(raw)


def _parse_max_tokens(value: Any, vid: str, origin: Path) -> int:
    if value is None:
        raise ValueError(
            f"{origin}: variant {vid!r} has no max_tokens; set it on the variant or in "
            "'defaults'. It is left explicit because it moves both cost and latency, "
            "and an inherited default nobody chose would move them invisibly."
        )
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(
            f"{origin}: variant {vid!r} max_tokens must be a positive int, got {value!r}"
        )
    return value


def _parse_effort(value: Any, vid: str, origin: Path) -> str | None:
    if value is None:
        return None
    if value not in EFFORT_LEVELS:
        raise ValueError(
            f"{origin}: variant {vid!r} effort {value!r} is not one of {list(EFFORT_LEVELS)}"
        )
    return value


def _parse_thinking(value: Any, vid: str, origin: Path) -> bool:
    if value is None:
        return False
    if not isinstance(value, bool):
        raise ValueError(f"{origin}: variant {vid!r} thinking must be true or false, got {value!r}")
    return value


def _parse_tasks(raw: Any, origin: Path) -> tuple[Task, ...]:
    entries = _require_list(raw, "tasks", origin)

    tasks: list[Task] = []
    for index, entry in enumerate(entries):
        if not isinstance(entry, dict):
            raise ValueError(
                f"{origin}: task {index} must be a mapping, got {type(entry).__name__}"
            )
        tid = _require_str(entry, "id", origin, context=f"task {index}")
        task_input = _require_str(entry, "input", origin, context=f"task {tid!r}")
        scorer_name = _require_str(entry, "scorer", origin, context=f"task {tid!r}")

        try:
            spec = spec_for(scorer_name)
        except ValueError as exc:
            raise ValueError(f"{origin}: task {tid!r}: {exc}") from exc

        expectation = {k: v for k, v in entry.items() if k not in {"id", "input", "scorer"}}
        missing = [f for f in spec.required_fields if f not in expectation]
        if missing:
            raise ValueError(
                f"{origin}: task {tid!r} uses scorer {scorer_name!r} but is missing "
                f"{missing}. That scorer needs {list(spec.required_fields)}."
            )

        # Scorer-specific options are checked here too, so a typo in a
        # `normalize:` step fails at load rather than after the first call.
        if spec.validate is not None:
            try:
                spec.validate(expectation)
            except ValueError as exc:
                raise ValueError(f"{origin}: task {tid!r} ({scorer_name}): {exc}") from exc

        tasks.append(Task(id=tid, input=task_input, scorer=scorer_name, expectation=expectation))

    _reject_duplicates([t.id for t in tasks], "task", origin)
    return tuple(tasks)


def _reject_duplicates(ids: Sequence[str], kind: str, origin: Path) -> None:
    seen: set[str] = set()
    dupes: set[str] = set()
    for value in ids:
        (dupes if value in seen else seen).add(value)
    if dupes:
        raise ValueError(f"{origin}: duplicate {kind} id(s): {sorted(dupes)}")


def _require_list(raw: Any, key: str, origin: Path) -> list[Any]:
    if not isinstance(raw, list) or not raw:
        raise ValueError(f"{origin}: {key!r} must be a non-empty list, got {raw!r}")
    return raw


def _require_str(raw: Mapping[str, Any], key: str, origin: Path, context: str = "") -> str:
    where = f" in {context}" if context else ""
    value = raw.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{origin}: {key!r}{where} must be a non-empty string, got {value!r}")
    return value


def _require_version(raw: Mapping[str, Any], origin: Path) -> int:
    value = raw.get("version")
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(
            f"{origin}: 'version' must be an integer >= 1, got {value!r}. "
            "Suites are versioned data -- bump it whenever a task changes."
        )
    return value
