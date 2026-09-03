# Related work

## Judge's Verdict (NVIDIA, 2025)

Han, S., Titericz Jr., G., Balough, T., Zhou, W. *Judge's Verdict: A
Comprehensive Analysis of LLM Judge Capability Through Human Agreement.*
arXiv:2510.09738, October 2025.

- Paper: <https://arxiv.org/abs/2510.09738>
- Code: <https://github.com/NVIDIA/Judges-Verdict>
- Dataset: <https://huggingface.co/datasets/nvidia/judges-verdict>
- Leaderboard: <https://huggingface.co/spaces/nvidia/judges-verdict>

Figures below were checked against the paper and dataset card on 2026-08-19.
They are theirs, not ours; nothing here is reproduced from our own runs yet.

### What they did

Evaluated 54 LLMs as judges of response accuracy, in two stages:

1. **Correlation filter.** Pearson r >= 0.80 against human scores. 36 of 54
   judges passed; 18 were eliminated.
2. **Agreement.** Cohen's kappa against human annotators. 27 of the 36
   survived — a further 25% attrition *after* passing correlation.

That gap is the paper's most useful single result for us: **correlation is not
agreement**, demonstrated on 54 real judges rather than asserted.

Judges that passed were then classified by z-score against the spread of
human-human agreement:

    z = (kappa_LLM - mu_human) / sigma_human

with `mu_human` and `sigma_human` taken over the pairwise kappas between the
human annotators, and `kappa_LLM` the mean of the judge's kappa against each
human individually.

| z | Category | Count (of 54) |
|---|---|---|
| z < -1 | non-human-like | — |
| \|z\| < 1 | human-like | 23 |
| z > 1 | super-consistent | 4 |

Their reported human-human baseline is **kappa 0.801**. Labels are ordinal:
0 (no alignment), 0.5 (partial), 1.0 (exact). The dataset is 1,994 samples,
each carrying 3 human annotations (split 200 train / 1,794 test).

`|z| < 1` is deliberately stricter than the conventional 1.96 significance
threshold. Their stated reason: the goal is finding judges that behave like a
*typical annotator*, not judges that merely fail to be statistical outliers.

### Why it matters here

**It validates the instrument-not-oracle argument.** `kappa.py` exists because
an uncalibrated judge is an unvalidated instrument. This paper is independent
evidence for that position, measured across 54 models.

**It corrects a real error in our design.** Our planned gate treats higher
kappa as monotonically better and refuses below an absolute 0.6 borrowed from
Landis & Koch. Both halves are questionable:

- *Absolute vs. relative.* 0.6 is a convention with no connection to the task
  being judged. A baseline measured from your own annotators on your own
  labels is a defensible reference; a number from a 1977 paper about a
  different domain is not.
- *Monotonicity.* A judge agreeing with humans **more** than humans agree with
  each other is not straightforwardly better. It may be flattening ambiguity
  that humans legitimately disagree about — erasing valid minority readings by
  overfitting to the majority view. The paper explicitly declines to settle
  whether super-consistency is enhanced reliability or oversimplification, and
  so should we: it is a third outcome to report, not a grade to award.

### Where we differ

**They validate the instrument. We measure systems with it.**

Judge's Verdict answers "which LLM should judge?" It has **no cost axis and no
latency axis** — judges are ranked purely on human agreement. That is the right
scope for a benchmark, and it is precisely the scope this project rejects for
an evaluation harness: a judge, or a system under test, that is marginally
better for ten times the cost is not better in any decision anyone actually
makes.

`pareto-eval` treats quality as one axis of three and reports the frontier
rather than a ranking. Calibration is a *precondition* for putting a judge's
output on the quality axis at all, not the result being sought. The overlap is
one module; the framing is orthogonal.

We are also a harness, not a benchmark. Building a judge leaderboard or
adopting their RAG-specific tasks would duplicate their contribution and make
us a worse version of both.

### The 0.801 baseline is not reproducible from the released data

Checked on 2026-08-19, and worth recording because the original plan was to
reproduce it.

The paper computes its human baseline over **1,994 items across all six source
datasets** (SQuAD v2.0, HotpotQA, Coral, TechQA, DC767, EKRAG), 5,982
annotations in total. The released HuggingFace dataset contains **200 annotated
items**, all from TechQA, plus 1,794 rows carrying no annotations at all. The
annotations behind 0.801 were not published.

Running our own `human_baseline()` over the 200 released items gives:

| variant | ann1\|ann2 | ann1\|ann3 | ann2\|ann3 | mean |
|---|---|---|---|---|
| unweighted | 0.458 | 0.351 | 0.421 | **0.410** |
| linear | 0.547 | 0.411 | 0.474 | **0.477** |
| quadratic | 0.606 | 0.450 | 0.515 | **0.523** |

Exact percentage agreement is 0.643; Pearson r is 0.537. Nothing lands near
0.801, and no reasonable transformation of the released labels does either.

**This is not evidence that the paper is wrong.** The released subset is a
sixth of the annotated set and comes entirely from TechQA, plausibly the
hardest domain in the collection -- technical support answers where partial
credit is genuinely contestable. A lower agreement figure on that slice alone
is what one would expect. The paper also reports Fleiss' kappa with quadratic
weighting at 0.79 and Krippendorff's alpha at 0.79 over the full set, neither
of which is Cohen's kappa and neither of which we can check either.

What it does mean is that **the headline number cannot be independently
verified from what was published**, so no test here should claim to reproduce
it. `tests/test_kappa.py` validates our implementation against worked examples
derived by hand instead. An answer you can derive is a better anchor than one
you can only cite -- which is the same argument this project makes about judge
scores, turned on a published figure.

#### The code claim checks out; the data is the binding constraint

Checked 2026-08-21, because it would be easy to read the above as an accusation
and it is not one. The paper says:

> The complete LLM Judge Evaluation Code is open-sourced at
> github.com/nvidia/judges-verdict, including scripts for fetching DC767 and
> Coral source data and evaluating LLM judges on the full dataset (1,994
> samples).

That is accurate. `scripts/data_prep.py` does fetch the DC767 and CORAL source
data and assemble the full 1,994-item evaluation set, and
`llm_judge_benchmark/scoring/llm_judge_scoring.py` does run judges over it.

What the repository does not contain is the analysis that turns judge scores
into the paper's results: across all eight Python files there is no mention of
kappa, Cohen, Fleiss, Krippendorff, z-score, baseline or Tier. Its scoring
module says as much in its own docstring -- it "produces judge scores that can
be consumed by correlation analysis", and the correlation analysis lives
elsewhere. "Evaluation code" means code that runs the evaluation, and it does;
the word "complete" is what would lead a reader to expect more.

**The missing code is the lesser problem.** The statistics are reimplementable
in an afternoon -- this project reimplemented them. The annotations for 1,794
of the 1,994 items are not recoverable at any effort. So even with every line
of their analysis code, 0.801 could not be reproduced from public artifacts.
The data is what binds, and running their pipeline would not produce a z-score
at all: it produces judge scores.

### Our first live calibration against their labels

`gpt-5.6-luna` judging all 200 released items on 2026-08-20, graded against the
three annotators, $0.025 of API spend. The judge produced a usable label for
every item; none were dropped.

| weighting | baseline mu | sigma | judge kappa | z | verdict |
|---|---|---|---|---|---|
| unweighted | 0.410 | 0.044 | 0.391 | -0.42 | human-like |
| linear | 0.477 | 0.055 | 0.509 | +0.58 | human-like |
| quadratic | 0.523 | 0.064 | 0.617 | **+1.46** | **super-consistent** |

Two things worth keeping.

**The weighting choice flips the verdict.** Identical items, identical judge
labels, identical human labels -- and whether this judge is reported as
ordinary or flagged as super-consistent depends entirely on how far apart you
decide 0 and 0.5 are. That is why `calibrate()` refuses to pick a default: it
is a judgement about the rubric, and here it is the difference between two
different answers about the same model.

**The annotators were not using the same scale.** Annotator_1 never once used
0.5 across 200 items (93 zeros, 107 ones); Annotators 2 and 3 used it 39 and 34
times. The judge used it 74 times. So a large share of the judge-human
disagreement is the judge choosing a middle value that one annotator had
effectively removed from their own vocabulary -- which is exactly the
disagreement quadratic weighting forgives most, and explains why the verdict
moves as much as it does.

That is a finding about the label set, not about the judge, and it is the kind
of thing an aggregate kappa hides. It also argues for reporting the label
distribution alongside any calibration.

### The correlation screen rejects a judge the humans would not

Their two-step method screens on Pearson r >= 0.80 before measuring agreement.
Running both steps on `gpt-5.6-luna` over the 200 items:

| | judge vs humans | humans vs each other |
|---|---|---|
| mean Pearson r | **0.652** | **0.537** |

The judge fails the 0.80 screen. So would every one of the annotators: their
pairwise correlations are 0.614, 0.458 and 0.537. **The judge tracks the humans
better than they track each other, and the screen throws it out anyway.**

This is the same failure that made an absolute kappa gate untenable, arriving
by a different route. 0.80 is Akoglu's "very strong" band -- a convention
calibrated on some other distribution -- and applying it to data whose
achievable ceiling is 0.537 rejects judges that are fine by the only standard
available. A borrowed constant cannot know what agreement is possible on your
data; only your raters can tell you that.

The screen is implemented faithfully, defaults to 0.80, and says so loudly when
the threshold exceeds what the raters themselves reach. Whether it should
instead be relative to the human correlation baseline -- as the kappa gate
already is -- is left open rather than decided quietly.

Second-order note: two live runs of the same judge over the same items gave
r = 0.658 and 0.652, kappa 0.617 and 0.607. The judge is not deterministic, so
a calibration carries run-to-run variance of its own on top of the sampling
noise already recorded above.

### Open questions before adopting their method

1. **Their method needs at least 3 annotators; our roadmap assumes fewer.**
   `sigma_human` is the standard deviation of the pairwise human-human kappas.
   With 3 annotators that is 3 pairs — a very noisy dispersion estimate, and
   the z-score divides by it. With 2 annotators there is exactly one pair,
   `sigma_human` is 0, and z is undefined. Hand-labelling plans rarely specify
   a rater count, so the degenerate case is the likely case, not an edge case.
2. **Weighted vs. unweighted kappa.** Their scale (0, 0.5, 1.0) is ordinal,
   and the paper's methodology section mentions ordinal measures. Our
   `cohens_kappa()` is unweighted and treats "off by one" as identically wrong
   to "off by two". Reproducing their 0.801 requires knowing which variant
   produced it; a mismatch would be our bug, not a finding.
3. **Which subset the baseline covers.** Settled, and the answer closed the
   question off: the baseline covers 1,994 items whose annotations were not
   released, so there is nothing to vendor and no reproduction to attempt. See
   the section above.


## HelpSteer3, and why it cannot be a human baseline

`nvidia/HelpSteer3` (CC-BY-4.0) has everything a calibration set appears to
need: 38,459 items, three annotators each, an ordinal scale, three domains.
Every judge we measured against it failed by twenty to fifty standard
deviations, which is what sent us looking.

The released annotations agree far more than annotators do. Across 597 items:

| | |
|---|---|
| all three picked the same winner | **98.8%** |
| all three gave the identical 6-point label | 52.6% |
| human-human kappa, who-won only | **0.980** |
| human-human kappa, 6-point, quadratic | 0.913 +/- 0.005 |

The LLM-as-a-judge paper puts genuine human-human agreement on this kind of
preference task nearer 80%. 98.8% is not a harder or easier domain; it is a
different quantity.

The dataset card says why:

> Every sample was independently annotated by a minimum of three annotators and
> up to five annotators... **We release only the three annotations that agree
> with one another the most to remove outliers**

That is selection on the dependent variable. The annotations *were* collected
independently; the ones released were then chosen for agreeing. For training a
reward model -- what the set is for -- removing outliers is sensible. For
measuring how much annotators disagree it is fatal, because disagreement is
precisely what was removed.

**What it did to our gate.** `sigma_human` is the spread of the pairwise
human-human kappas. Filtering collapsed it to 0.005, so the human-like band was
about 0.016 wide, no judge could land in it, and every judge read as dozens of
deviations below a standard constructed to be unreachable. We had recorded that
as a flaw in the z-score's magnitude. It was a flaw in the data.

By contrast the Judge's Verdict annotations look like independent work --
pairwise kappas 0.458, 0.606, 0.515 -- and give a usable baseline.

**The fix.** A label set now declares how its annotations were produced, and
`pareto-eval calibrate` refuses to build a baseline from anything not marked
`independent`. `unknown` is the default and is not treated as a synonym for
fine.


## The Lifecycle of LLM-as-a-Judge (Netflix, 2026)

Kong, E. Y., Tan, J., Gupta, I., Olds, L., Campbell, C., Fagnan, D., Kavuri, R.,
Balin, V., Gosain, R., Garcia, L., Jang, M. *The Lifecycle of LLM-as-a-Judge for
Large-Scale Recommendation Explanations.* arXiv:2608.18300, August 2026.

- Paper: <https://arxiv.org/abs/2608.18300>

**Read on 2026-09-03, and only the abstract was retrievable.** Everything below
is quoted or drawn from it; the methods, any agreement figures, the size of
their human-labelled benchmark and whether they release code or data are all
unchecked. Given what this document records about verifying claims against
primary artifacts, that limitation is stated rather than glossed.

### What is different about it

The other papers here evaluate judges. This one operates one, at Netflix, judging
recommendation explanations in production — "hundreds of thousands of distinct
show-level explanations per week across a changing catalog", assessed during a
five-week A/B test across tens of millions of members.

Its central claim is the one worth taking:

> most work treats a judge as a static artifact, evaluating it once at
> construction or against a fixed benchmark. We argue instead that an LLM judge
> operating in a deployed system is better understood as having a **lifecycle**.
> It must be built, trained, deployed, and continuously maintained as the
> surrounding data evolves

Four phases: **Birth** (define criteria, build human-labelled benchmarks),
**Training** (refine rubrics via Reasoning-Aligned Rubric Tuning, using a
meta-judge over reasoning output as the learning signal), **Deployment** (one
judge in two roles — quality gating and reflective generation), and
**Monitoring** (continuous human-in-the-loop alignment that detects drift and
triggers re-tuning behind a human review gate).

### Why it matters here

**It names a gap this project has.** Everything built here treats calibration as
an event. You calibrate a judge, the record is bound to that judge, that prompt
and that label set, and `aggregate()` refuses if any of them changes. That is
strictly better than not checking — but every one of those bindings detects a
change *we* made. None of them detects the judge drifting while the bindings
stay identical.

A model behind a stable API is updated by its vendor. A catalog changes and the
distribution of inputs moves with it. Both leave the judge model string, the
prompt fingerprint and the label set exactly as they were, so our gate reports
everything is in order while agreement quietly decays. Netflix's answer is
continuous re-validation against fresh human labels; ours is currently nothing.

Two smaller points land too:

- **A judge in production has more than one job.** Theirs gates quality *and*
  feeds back into generation. Ours only scores. Nothing here is wrong for it,
  but it is a narrower thing than the phrase "LLM judge" usually implies.
- **The human is in the loop permanently, not once.** Their re-tuning happens
  behind a human review gate. This project's hardest unsolved problem is
  producing three independent raters *once*; a lifecycle needs them
  indefinitely, which is a considerably larger commitment than the one already
  blocking us.

### Where we differ

Scope and setting, mostly. They report a deployed system at one company with a
proprietary catalog, member-facing metrics and an internal annotation
capability. This is a general-purpose harness meant to run on somebody else's
suite with whatever labels they can produce, so the parts we can adopt are the
*shape* of the argument rather than the implementation.

And the axes are different again: their reported outcomes are engagement
metrics — shifted viewing toward novel content, more successful browse-to-play
sessions — not cost or latency. That is the right measure for their setting and
another instance of the pattern this document keeps finding: everyone measures
quality against something, and almost nobody measures what it costs.

### What it changes here

Nothing yet, deliberately. Recorded as an open question rather than a design
change, because the honest version of "detect judge drift" needs periodic fresh
human labels, and this project has not yet solved getting the first set.

The cheap partial step, if it is ever taken, is a staleness date on a
calibration — the same mechanism `prices/anthropic.yaml` already uses, where
`stale_after` makes a lookup raise rather than silently pricing a run at
unverified rates. A calibration could expire the same way: it would not detect
drift, but it would stop a year-old calibration from silently licensing today's
scores.

---

# Tools in this space

The sections above are papers and datasets. This one is about the software
someone would use instead of this project, which is a different question and
the one that decides whether the project should exist.

## DeepEval (confident-ai/deepeval)

Checked 2026-08-21 against the repository tree, not the marketing. 17,750
stars, 1,829 forks, Apache-2.0, pushed the same day, 2,542 files, 45 metric
families — hallucination, faithfulness, contextual precision and recall, tool
correctness, PII leakage, bias, toxicity, agent and conversational metrics.
Plus pytest integration, tracing, and four prompt-optimisation algorithms.

It is a better test framework than this project will ever be, and it does
"run scorers over a suite" properly. That part of our runner is the least
interesting thing we have built.

### What is absent, by file count across all 2,542 files

| concept | files |
|---|---|
| kappa | **0** |
| calibration | **0** |
| agreement, inter-rater | **0** |
| correlation, Spearman | **0** |
| latency | **0** |
| cost | 1 — a tracing test schema |

Its one `pareto` hit is real and unrelated: `deepeval/optimizer/policies`,
inside the GEPA prompt optimiser, computing a frontier over per-instance
quality scores to choose which prompt candidates to keep. Quality against
quality, as an optimisation internal. Not an axis of cost or latency, and not a
reporting surface.

So DeepEval ships **45 LLM-judge metrics and no way to check whether any of them
agrees with a human on your data.** G-Eval inherits correlation figures from its
own paper, measured on that paper's benchmarks; nothing in the framework lets
you validate it on your rubrics. That absence is this project's entire thesis,
which is a better position to be in than overlapping with it.

### What that implies

Continuing to build scorers is competing, and losing, against a project with
1,829 forks. The parts that are actually ours are the frontier and dominance,
the dated price tables, the judge gate, the refusals in `aggregate()`, and the
report. Those layer on top of somebody else's metrics without conflict: every
DeepEval metric is a judge our gate could refuse, which is exactly the value we
would be adding.

**One real friction.** The latency axis needs timing around the model call
specifically, which is why `providers/base.py` exists. If DeepEval makes the
calls, that precision goes. Keeping our provider layer for generation and using
DeepEval only for scoring avoids it.

### The honest counterweight

Everything in this document is a record of the calibration gate being harder to
use than to argue for. Three independent raters minimum; both public datasets
failed, one unreproducible and one agreement-filtered; sigma is fragile at both
ends. There is a real chance the gate is more defensible as an argument than as
a tool.

That still points at integration rather than abandonment. "Here is a framework
with 17,700 stars, 45 judge-based metrics and no calibration anywhere, here is
what adding one takes, and here is why it is harder than it looks" is a
stronger piece of work than either continuing alone or adopting DeepEval as it
stands.

### Settled 2026-08-24: not yet

The recommendation above -- layer our work on their metrics -- did not survive
checking what the integration costs. Almost every DeepEval metric is an LLM
judge, so under our gate all of them are deferred judges producing no operating
point until calibrated; the integration delivers zero usable metrics while
adding roughly 25 runtime dependencies and default-on PostHog telemetry. It
does not touch the binding constraint, which is labels.

See `docs/decisions.md` entry 8. Recorded as a "not now" rather than a "no":
when calibration labels exist the breadth becomes real value instead of blocked
value, and the argument is worth re-running then.


https://github.blog/ai-and-ml/llms/how-to-evaluate-llms-before-production/
https://www.aayushisrivastava.com/post/my-eval-s-playbook