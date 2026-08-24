# Baselines

A committed frontier the CI gate compares against. Produced from a run:

    pareto-eval run suites/smoke                       # costs money
    pareto-eval baseline runs/<id> --out baselines/smoke.json
    git add baselines/smoke.json

**These are committed on purpose**, unlike `runs/`, which is gitignored. The
gate compares against what is in the repository, not against a run someone has
locally — that is what makes it reproducible on a machine with no credentials.

A baseline carries the provenance a comparison needs: the suite fingerprint,
each price table's `as_of`, and the judge model, prompt fingerprint and label
set if quality came from a judge. The gate refuses outright when any of those
differ, because each would present as a movement no change to the system under
test caused.

Regenerate a baseline deliberately — when the suite changes, when prices are
re-verified, or when the judge is re-pinned. Regenerating it to make a failing
gate pass is the one use that defeats the point.
