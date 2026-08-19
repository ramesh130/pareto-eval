"""Reading credentials from a local `.env`.

WHY THIS IS FIFTEEN LINES AND NOT A DEPENDENCY
----------------------------------------------
Runtime deps are pyyaml and nothing else, and a library that mutates
`os.environ` as a side effect of being imported sits badly in a tool whose
whole claim is that a run records what produced it. The mutation here happens
in one named function, at one call site, and says out loud what it did.

WHY THE ALLOWLIST
-----------------
A `.env` can set far more than a key. `ANTHROPIC_BASE_URL` silently points
every call at a different endpoint and `ANTHROPIC_PROFILE` can select a
different organisation -- both change what the numbers mean while the run
manifest still says `"provider": "anthropic"`. That is the same class of
invisible corruption as a stale price table, so only credential material is
applied. Anything else is left alone and reported, rather than honoured
quietly or rejected outright.

THIS IS FOR LOCAL DEVELOPMENT, NOT CI
-------------------------------------
GitHub Actions injects secrets as environment variables directly, which this
module then leaves untouched (see `apply`). Materialising a secret into a file
on a CI runner is strictly worse: the file outlives the step that wrote it,
every later step and third-party action can read it, and it can be swept into
an uploaded artifact or cache where log masking does not reach.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

DEFAULT_ENV_FILE = ".env"

# Credential material only. Deliberately excludes ANTHROPIC_BASE_URL and
# ANTHROPIC_PROFILE -- see the module docstring.
CREDENTIAL_KEYS = frozenset(
    {
        "ANTHROPIC_API_KEY",
        "ANTHROPIC_AUTH_TOKEN",
        "OPENAI_API_KEY",
    }
)


@dataclass(frozen=True)
class EnvFileResult:
    """What `apply` did, so the run can say it rather than imply it."""

    path: Path
    applied: tuple[str, ...] = ()
    already_set: tuple[str, ...] = ()
    empty: tuple[str, ...] = ()
    ignored: tuple[str, ...] = ()

    def describe(self) -> list[str]:
        lines = [f"read {self.path}"]
        if self.applied:
            lines.append(f"  applied: {', '.join(self.applied)}")
        if self.empty:
            # The likeliest reason a run fails right after reading a .env:
            # the file was copied from .env.example and never filled in.
            lines.append(
                f"  present but empty, so not applied: {', '.join(self.empty)}. "
                "Fill in a value, or delete the line to use another credential source."
            )
        if self.already_set:
            lines.append(
                f"  left as already set in the environment: {', '.join(self.already_set)}"
            )
        if self.ignored:
            lines.append(
                f"  ignored (not credential material): {', '.join(self.ignored)}. "
                "These would change what is measured, so they are never applied from a file."
            )
        return lines


def parse(text: str, origin: str = "<string>") -> dict[str, str]:
    """Parse `.env` text. Pure -- touches no environment.

    Accepts `KEY=value`, an optional `export ` prefix, `#` comments and blank
    lines, and strips one layer of matching quotes. A line that is none of
    those is an error rather than something to skip past.
    """
    values: dict[str, str] = {}
    for number, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].lstrip()

        key, sep, value = line.partition("=")
        if not sep:
            raise ValueError(f"{origin}:{number}: expected KEY=value, got {raw.strip()!r}")

        key = key.strip()
        if not key:
            raise ValueError(f"{origin}:{number}: missing key before '='")

        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        values[key] = value
    return values


def apply(
    path: str | Path = DEFAULT_ENV_FILE,
    *,
    environ: dict[str, str] | None = None,
    allowed: Mapping[str, object] | frozenset[str] = CREDENTIAL_KEYS,
) -> EnvFileResult | None:
    """Apply credential entries from `path`. Returns None if there is no file.

    A missing file is the normal case for anyone using `export` or
    `ant auth login`, so it is silent rather than an error.
    """
    env_path = Path(path)
    if not env_path.is_file():
        return None

    target = os.environ if environ is None else environ
    values = parse(env_path.read_text(encoding="utf-8"), origin=str(env_path))

    applied: list[str] = []
    already_set: list[str] = []
    empty: list[str] = []
    ignored: list[str] = []

    for key, value in values.items():
        if key not in allowed:
            ignored.append(key)
            continue
        # An empty value is not a credential. Setting it would be actively
        # harmful: an empty ANTHROPIC_API_KEY still outranks an `ant auth
        # login` profile and federation, so copying .env.example unfilled
        # would disable the credentials the user actually has.
        if not value:
            empty.append(key)
            continue
        # Never override. Otherwise a forgotten .env silently beats the key
        # just exported into the shell, and nothing on screen explains why.
        if target.get(key):
            already_set.append(key)
            continue
        target[key] = value
        applied.append(key)

    return EnvFileResult(
        path=env_path,
        applied=tuple(applied),
        already_set=tuple(already_set),
        empty=tuple(empty),
        ignored=tuple(ignored),
    )
