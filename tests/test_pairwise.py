import pytest

from pareto_eval.judge import judge_labelset, position_bias
from pareto_eval.labelset import PAIRWISE, from_rows, load_labelset, save_labelset
from pareto_eval.providers.fake import FakeProvider, FakeReply
from pareto_eval.scorers.llm_judge import build_pairwise_prompt, build_prompt
from pareto_eval.types import Output

LABELS = {"A": 0.0, "tie": 0.5, "B": 1.0}
MIRROR = {"A": "B", "tie": "tie", "B": "A"}
RUBRIC = "Prefer the more complete answer."


def rows(n=6):
    order = ["A", "B", "tie", "A", "B", "tie"]
    return [
        {"item_id": f"i{i}", "input": f"q{i}",
         "output_a": f"first-{i}", "output_b": f"second-{i}",
         "labels": {r: order[i % len(order)] for r in ("ann", "bob", "cal")}}
        for i in range(n)
    ]


def make(**kw):
    return from_rows(
        name="demo", source="https://example.invalid", rubric=RUBRIC,
        labels=kw.pop("labels", LABELS), rows=kw.pop("rows_", rows()),
        mode=PAIRWISE, mirror=kw.pop("mirror", MIRROR),
        annotations=kw.pop("annotations", "unknown"),
    )


# --- the format --------------------------------------------------------------


def test_a_pairwise_item_carries_both_responses():
    ls = make()
    assert ls.is_pairwise
    assert ls.items[0].outputs == ("first-0", "second-0")


def test_a_pairwise_item_missing_a_response_is_refused():
    bad = rows()
    bad[0]["output_b"] = ""
    with pytest.raises(ValueError, match="nothing to compare"):
        make(rows_=bad)


def test_an_absolute_item_with_two_outputs_is_refused():
    """With two outputs there is no saying which the label describes."""
    with pytest.raises(ValueError, match="no saying which the label describes"):
        from_rows(name="d", source="https://x.invalid", rubric=RUBRIC, labels=LABELS,
                  rows=[{"item_id": "i", "input": "q", "output": "a", "output_b": "b",
                         "labels": {"ann": "A"}}])


def test_the_mode_is_part_of_the_sets_identity():
    """A calibration of one mode licenses nothing about the other, so the two
    must not share a fingerprint."""
    pair = make()
    absolute = from_rows(
        name="demo", source="https://example.invalid", rubric=RUBRIC, labels=LABELS,
        rows=[{"item_id": r["item_id"], "input": r["input"], "output": r["output_a"],
               "labels": r["labels"]} for r in rows()],
    )
    assert pair.content_hash != absolute.content_hash


def test_a_pairwise_set_round_trips(tmp_path):
    ls = make()
    save_labelset(ls, tmp_path / "ls.json")
    back = load_labelset(tmp_path / "ls.json")
    assert back.is_pairwise and back.mirror == MIRROR
    assert back.items[0].outputs == ls.items[0].outputs
    assert back.content_hash == ls.content_hash


# --- the mirror map ----------------------------------------------------------


def test_a_mirror_must_undo_itself():
    with pytest.raises(ValueError, match="A swap has to undo itself"):
        make(mirror={"A": "B", "tie": "tie", "B": "tie"})


def test_a_mirror_must_cover_every_label():
    with pytest.raises(ValueError, match="does not say what"):
        make(mirror={"A": "B", "B": "A"})


def test_a_mirror_is_meaningless_for_an_absolute_set():
    with pytest.raises(ValueError, match="only means something for a pairwise set"):
        from_rows(name="d", source="https://x.invalid", rubric=RUBRIC, labels=LABELS,
                  rows=[{"item_id": "i", "input": "q", "output": "a", "labels": {"ann": "A"}}],
                  mirror=MIRROR)


# --- the prompt --------------------------------------------------------------


def test_the_pairwise_prompt_shows_both_responses_and_the_labels():
    prompt = build_pairwise_prompt(("alpha", "beta"), "q", {"rubric": RUBRIC, "labels": LABELS})
    assert "RESPONSE A" in prompt and "alpha" in prompt
    assert "RESPONSE B" in prompt and "beta" in prompt
    assert "A, tie, B" in prompt


def test_the_pairwise_prompt_is_a_different_instrument_from_the_absolute_one():
    """Scoring one answer against a rubric and choosing between two are
    different jobs; a calibration of one says nothing about the other."""
    expectation = {"rubric": RUBRIC, "labels": LABELS}
    assert build_pairwise_prompt(("a", "b"), "q", expectation) != build_prompt(
        Output(text="a"), "q", expectation
    )


# --- judging -----------------------------------------------------------------


def scripted(labels):
    it = iter(labels)
    return FakeProvider(lambda r: FakeReply(text=next(it), tokens_in=50, tokens_out=1))


def test_a_pairwise_set_is_judged_with_the_pairwise_prompt():
    provider = scripted(["A"] * 6)
    graded = judge_labelset(make(), provider, judge_model="claude-haiku-4-5")
    assert graded.mode == PAIRWISE
    assert "RESPONSE B" in provider.requests[0].user


def test_swapping_presents_the_responses_the_other_way_round():
    provider = scripted(["A"] * 6)
    judge_labelset(make(), provider, judge_model="claude-haiku-4-5", swap=True)
    prompt = provider.requests[0].user
    assert prompt.index("second-0") < prompt.index("first-0")


def test_a_judge_with_no_position_bias_mirrors_every_verdict():
    forward = judge_labelset(make(), scripted(["A", "B", "tie", "A", "B", "tie"]),
                             judge_model="claude-haiku-4-5")
    swapped = judge_labelset(make(), scripted(["B", "A", "tie", "B", "A", "tie"]),
                             judge_model="claude-haiku-4-5", swap=True)
    assert position_bias(forward, swapped, MIRROR)["flip_rate"] == 0.0


def test_a_judge_that_always_picks_the_first_response_is_fully_biased():
    """It answers "A" whichever response is in front of it, so every verdict
    follows the position rather than the response."""
    forward = judge_labelset(make(), scripted(["A"] * 6), judge_model="claude-haiku-4-5")
    swapped = judge_labelset(make(), scripted(["A"] * 6),
                             judge_model="claude-haiku-4-5", swap=True)
    assert position_bias(forward, swapped, MIRROR)["flip_rate"] == 1.0


def test_position_bias_needs_something_judged_in_both_orders():
    forward = judge_labelset(make(), scripted(["A"] * 6), judge_model="claude-haiku-4-5")
    empty = judge_labelset(make(), scripted(["A"] * 6), judge_model="claude-haiku-4-5")
    object.__setattr__(empty, "per_item", ())
    with pytest.raises(ValueError, match="judged usably in both orders"):
        position_bias(forward, empty, MIRROR)


# --- the fetched set ---------------------------------------------------------


def test_the_helpsteer3_set_is_pairwise_with_three_raters():
    from pathlib import Path

    path = Path(__file__).resolve().parent.parent / "labels" / "helpsteer3-preference.json"
    if not path.is_file():
        pytest.skip("run scripts/fetch_helpsteer3.py first")
    ls = load_labelset(path)
    assert ls.is_pairwise and len(ls.raters) == 3
    assert ls.scale == ("A3", "A2", "A1", "B1", "B2", "B3")
    assert ls.mirror["A3"] == "B3"


# --- judge effort and failing fast -------------------------------------------


def test_the_judge_asks_for_no_thinking_by_default():
    provider = scripted(["A"] * 6)
    judge_labelset(make(), provider, judge_model="claude-haiku-4-5")
    assert provider.requests[0].thinking is False
    assert provider.requests[0].effort is None


def test_an_explicit_judge_effort_is_passed_through():
    """Not every reasoning model accepts effort "none", and substituting a
    different one silently would change what the calibration measured."""
    provider = scripted(["A"] * 6)
    judge_labelset(make(), provider, judge_model="claude-haiku-4-5", judge_effort="minimal")
    assert provider.requests[0].thinking is True
    assert provider.requests[0].effort == "minimal"


def test_repeated_failures_stop_the_pass_instead_of_burning_the_whole_set():
    """One thing wrong with every request, not bad luck. gpt-5-mini rejecting
    effort "none" cost 199 identical 400s before this existed."""
    provider = FakeProvider(lambda r: FakeReply(text="", error="400 unsupported value"))
    with pytest.raises(ValueError, match="failed 5 calls in a row"):
        judge_labelset(make(rows_=rows(30)), provider, judge_model="claude-haiku-4-5")
    assert len(provider.requests) == 5


def test_an_occasional_failure_does_not_stop_the_pass():
    calls = {"n": 0}

    def flaky(request):
        calls["n"] += 1
        if calls["n"] % 4 == 0:
            return FakeReply(text="", error="529 overloaded")
        return FakeReply(text="A")

    graded = judge_labelset(make(), FakeProvider(flaky), judge_model="claude-haiku-4-5")
    assert graded.n_failed > 0 and graded.n_items > 0


# --- prompt styles -----------------------------------------------------------


def test_the_reasoned_style_asks_for_comparison_before_a_verdict():
    """The terse prompt forbids reasoning and caps output at 64 tokens, which
    is the opposite of what the LLM-as-judge literature recommends."""
    from pareto_eval.scorers.llm_judge import MAX_TOKENS, REASONED, judge_prompt

    system, template = judge_prompt("pairwise", REASONED)
    prompt = build_pairwise_prompt(("alpha", "beta"), "q",
                                   {"rubric": RUBRIC, "labels": LABELS}, REASONED)
    assert "two or three sentences" in prompt
    assert "[[LABEL]]" in prompt
    assert MAX_TOKENS[REASONED] > MAX_TOKENS["terse"]
    assert "ORDER" in system and "LENGTH" in system


def test_the_verdict_marker_beats_labels_mentioned_while_reasoning():
    """A reasoned reply names labels in its explanation, so last-line matching
    would pick up the argument rather than the conclusion."""
    from pareto_eval.scorers.llm_judge import parse_label

    reply = "A is clearly better than B here, though B is tidier.\n[[A]]"
    assert parse_label(reply, {"rubric": RUBRIC, "labels": LABELS}) == "A"


def test_a_bare_label_still_parses_without_a_marker():
    from pareto_eval.scorers.llm_judge import parse_label

    assert parse_label("tie", {"rubric": RUBRIC, "labels": LABELS}) == "tie"


def test_each_style_and_mode_has_its_own_fingerprint():
    """Hashing all templates together meant adding a style invalidated every
    existing calibration, including ones whose wording had not moved."""
    from pareto_eval.scorers.llm_judge import REASONED, TERSE, prompt_fingerprint

    prints = {
        prompt_fingerprint(mode, style)
        for mode in ("absolute", "pairwise")
        for style in (TERSE, REASONED)
    }
    assert len(prints) == 4


def test_an_unknown_style_is_refused():
    from pareto_eval.scorers.llm_judge import judge_prompt

    with pytest.raises(ValueError, match="no judge prompt for mode"):
        judge_prompt("pairwise", "poetic")


def test_the_style_reaches_the_provider():
    from pareto_eval.scorers.llm_judge import REASONED

    provider = scripted(["[[A]]"] * 6)
    judge_labelset(make(), provider, judge_model="claude-haiku-4-5", style=REASONED)
    assert "two or three sentences" in provider.requests[0].user
    assert provider.requests[0].max_tokens == 640


# --- annotation provenance ---------------------------------------------------


def test_agreement_filtered_annotations_cannot_serve_as_a_baseline():
    """Keeping only the most-agreeing annotators selects on the very quantity
    the baseline measures: sigma collapses and every judge reads as many
    deviations below a standard built to be unreachable."""
    from pareto_eval.labelset import AGREEMENT_FILTERED, INDEPENDENT

    assert not make(annotations=AGREEMENT_FILTERED).usable_as_baseline
    assert make(annotations=INDEPENDENT).usable_as_baseline


def test_unattributed_annotations_are_not_assumed_independent():
    """Unknown is the default, and it is not a synonym for fine."""
    assert not make().usable_as_baseline


def test_an_unknown_annotation_provenance_is_refused():
    with pytest.raises(ValueError, match="'annotations' must be one of"):
        make(annotations="vibes")


def test_provenance_survives_a_round_trip(tmp_path):
    from pareto_eval.labelset import AGREEMENT_FILTERED

    ls = make(annotations=AGREEMENT_FILTERED)
    save_labelset(ls, tmp_path / "ls.json")
    assert load_labelset(tmp_path / "ls.json").annotations == AGREEMENT_FILTERED


def test_the_fetched_helpsteer3_set_declares_it_is_filtered():
    from pathlib import Path

    path = Path(__file__).resolve().parent.parent / "labels" / "helpsteer3-preference.json"
    if not path.is_file():
        pytest.skip("run scripts/fetch_helpsteer3.py first")
    assert not load_labelset(path).usable_as_baseline
