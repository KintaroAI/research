# F00046 · Can recent errors resolve conflicting endings?

**Planned · 2026-12-27** · [Plan](../tasks/00033-endings-in-context.md)

Can earlier prediction errors tell a frozen language model when to reuse
old knowledge? Test [F00042](../00042-small-networks/README.md)'s 20,000
predictors on continuous Shakespeare and TinyStories streams. We expect
to recover at least half the loss on Shakespeare positions where the same
eight characters had different continuations in story training.

Compare a saved neural snapshot with a cumulative count table under the
same causal weighting rule. Include fixed predictors and an equal mixture.
Run on CPU in both stream orders without learning.

Run `make test run verify page` with the F00042 archive at `BASE` and the
results directory at `OUT`.
