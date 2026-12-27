# c/00027 · Can repeated agreement reveal the right cells sooner?

**Planned · 2026-12-27** · [Plan](../tasks/00018-local-agreement.md) · [Makefile](Makefile)

[Column 26](../00026-short-duels/README.md) switched to the correct cue
while its spatial inputs were still wrong. Test whether ranking local
pairs by repeated agreement helps the learner select the right connections
sooner without sacrificing noise tolerance.

The score uses the known uniform patch distribution and extra local
computation. The external feedback and message limits stay fixed.
Only a pass on the original stream admits the perfect shortcut test,
and only a second pass admits 2% noise.

Run `make test run verify OUT=/tmp/column27` on a CPU with Python 3.10+
and a new or empty output directory.
