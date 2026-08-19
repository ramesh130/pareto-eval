from pathlib import Path

import pytest

from pareto_eval.envfile import CREDENTIAL_KEYS, apply, parse


def write(tmp_path, text):
    path = tmp_path / ".env"
    path.write_text(text, encoding="utf-8")
    return path


# --- parsing -----------------------------------------------------------------


def test_a_plain_assignment_is_read():
    assert parse("ANTHROPIC_API_KEY=sk-abc") == {"ANTHROPIC_API_KEY": "sk-abc"}


def test_comments_and_blank_lines_are_skipped():
    assert parse("# a comment\n\n  \nK=v\n") == {"K": "v"}


def test_an_export_prefix_is_accepted():
    assert parse("export K=v") == {"K": "v"}


def test_one_layer_of_matching_quotes_is_stripped():
    assert parse("A='v'\nB=\"v\"\nC='v\"") == {"A": "v", "B": "v", "C": "'v\""}


def test_a_value_containing_equals_keeps_it():
    assert parse("K=a=b=c") == {"K": "a=b=c"}


def test_a_line_that_is_not_an_assignment_is_an_error_not_a_skip():
    with pytest.raises(ValueError, match=r"\.env:2: expected KEY=value, got 'oops'"):
        parse("K=v\noops\n", origin=".env")


def test_a_missing_key_is_an_error():
    with pytest.raises(ValueError, match="missing key before"):
        parse("=v", origin=".env")


# --- applying ----------------------------------------------------------------


def test_a_credential_is_applied_to_the_environment(tmp_path):
    env = {}
    result = apply(write(tmp_path, "ANTHROPIC_API_KEY=sk-abc"), environ=env)
    assert env["ANTHROPIC_API_KEY"] == "sk-abc"
    assert result.applied == ("ANTHROPIC_API_KEY",)


def test_an_already_set_variable_is_never_overridden(tmp_path):
    """Otherwise a forgotten .env silently beats the key just exported into
    the shell, and nothing on screen explains why."""
    env = {"ANTHROPIC_API_KEY": "sk-from-shell"}
    result = apply(write(tmp_path, "ANTHROPIC_API_KEY=sk-from-file"), environ=env)

    assert env["ANTHROPIC_API_KEY"] == "sk-from-shell"
    assert result.applied == ()
    assert result.already_set == ("ANTHROPIC_API_KEY",)


def test_an_empty_value_is_not_applied(tmp_path):
    """Copying .env.example unfilled must not disable working credentials: an
    empty ANTHROPIC_API_KEY still outranks a profile and federation."""
    env = {}
    result = apply(write(tmp_path, "ANTHROPIC_API_KEY="), environ=env)
    assert env == {}
    assert result.applied == ()


def test_an_empty_credential_is_reported_as_the_reason_nothing_was_applied(tmp_path):
    """Copying .env.example unfilled is the likeliest way to reach this, and a
    bare "read .env" followed by "no credentials resolved" explains nothing."""
    result = apply(write(tmp_path, "ANTHROPIC_API_KEY="), environ={})
    assert result.empty == ("ANTHROPIC_API_KEY",)
    assert "present but empty" in "\n".join(result.describe())


def test_non_credential_keys_are_ignored_and_named(tmp_path):
    """ANTHROPIC_BASE_URL would point every call at another endpoint while the
    manifest still recorded 'provider: anthropic'."""
    env = {}
    result = apply(
        write(tmp_path, "ANTHROPIC_API_KEY=sk-abc\nANTHROPIC_BASE_URL=http://proxy\n"),
        environ=env,
    )
    assert "ANTHROPIC_BASE_URL" not in env
    assert result.ignored == ("ANTHROPIC_BASE_URL",)
    assert result.applied == ("ANTHROPIC_API_KEY",)


def test_the_profile_variable_is_not_credential_material(tmp_path):
    env = {}
    result = apply(write(tmp_path, "ANTHROPIC_PROFILE=other-org"), environ=env)
    assert env == {}
    assert result.ignored == ("ANTHROPIC_PROFILE",)


def test_an_auth_token_is_credential_material(tmp_path):
    env = {}
    apply(write(tmp_path, "ANTHROPIC_AUTH_TOKEN=tok"), environ=env)
    assert env["ANTHROPIC_AUTH_TOKEN"] == "tok"


def test_a_missing_file_is_silent(tmp_path):
    """The normal case for anyone using export or `ant auth login`."""
    assert apply(tmp_path / "nope.env", environ={}) is None


def test_what_happened_is_reportable(tmp_path):
    env = {"ANTHROPIC_AUTH_TOKEN": "already"}
    result = apply(
        write(
            tmp_path,
            "ANTHROPIC_API_KEY=sk-abc\nANTHROPIC_AUTH_TOKEN=tok\nANTHROPIC_BASE_URL=x\n",
        ),
        environ=env,
    )
    described = "\n".join(result.describe())
    assert "applied: ANTHROPIC_API_KEY" in described
    assert "already set" in described and "ANTHROPIC_AUTH_TOKEN" in described
    assert "ignored" in described and "ANTHROPIC_BASE_URL" in described


def test_the_allowlist_holds_only_credential_material():
    """A regression guard: adding BASE_URL or PROFILE here would let a file
    change what is measured while the manifest still said otherwise. Widen it
    only for a genuine credential, as OPENAI_API_KEY was."""
    assert CREDENTIAL_KEYS == {
        "ANTHROPIC_API_KEY",
        "ANTHROPIC_AUTH_TOKEN",
        "OPENAI_API_KEY",
    }


# --- the shipped example -----------------------------------------------------


def test_the_committed_example_parses_and_sets_nothing_when_copied_unfilled():
    example = Path(__file__).resolve().parent.parent / ".env.example"
    values = parse(example.read_text(encoding="utf-8"), origin=str(example))

    assert values, "the example should show at least one key"
    # The property, not the exact key list: every entry is a credential the
    # loader recognises, and every value is empty, so copying it verbatim
    # cannot disable credentials the user already has.
    assert set(values) <= CREDENTIAL_KEYS
    assert all(v == "" for v in values.values())
