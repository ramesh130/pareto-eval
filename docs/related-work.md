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
   `sigma_human` is 0, and z is undefined. ROADMAP M2 currently plans ~50
   hand-labelled outputs without specifying a rater count, so the degenerate
   case is the likely case, not an edge case.
2. **Weighted vs. unweighted kappa.** Their scale (0, 0.5, 1.0) is ordinal,
   and the paper's methodology section mentions ordinal measures. Our
   `cohens_kappa()` is unweighted and treats "off by one" as identically wrong
   to "off by two". Reproducing their 0.801 requires knowing which variant
   produced it; a mismatch would be our bug, not a finding.
3. **Which subset the baseline covers.** Settled, and the answer closed the
   question off: the baseline covers 1,994 items whose annotations were not
   released, so there is nothing to vendor and no reproduction to attempt. See
   the section above.
