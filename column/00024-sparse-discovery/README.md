# c/00024 · Can a few local comparisons discover the right branch?

**Planned · 2026-12-27** · [Plan](../tasks/00015-sparse-discovery.md) · [Makefile](Makefile)

[Column 23](../00023-find-the-cue/README.md) found the correct marker order
by training every candidate and reserving scenes for ranking and validation.
Here the learner makes one prediction, gets one correctness bit and continues
learning. Up to eight spatial pairs send a message on a scene.

Compare spending the full budget on the leading cue with saving half for a
rotating challenger. The hypothesis is that a challenger can learn enough to
replace a misleading early winner. Check both visible and hidden inputs and
require an unambiguous solution before testing a perfectly correlated shortcut.

Run `make test run verify OUT=/tmp/column24` in this directory with Python 3.10+
on a CPU. The output directory must be new or empty.
