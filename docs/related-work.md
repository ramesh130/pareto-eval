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
3. **Which subset the baseline covers.** The paper describes the baseline over
   1,994 items; the train split is 200. Any reproduction test must vendor the
   right subset and say which.
