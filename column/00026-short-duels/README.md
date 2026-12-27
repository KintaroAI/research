# c/00026 · Can the prediction switch before a connection retires?

**Planned · 2026-12-27** · [Plan](../tasks/00017-short-duels.md) · [Makefile](Makefile)

[Column 25](../00025-noisy-feedback/README.md) protected useful connections
from occasional bad feedback. It also took longer to abandon a shortcut.
Test whether two recent wins can change which tied cue predicts while the
same cautious lifetime rule decides whether to retire a receiver.

Measure when the correct cue takes over and when its selected inputs are
right. Run the perfect shortcut only after the original puzzle passes, then
test a new 2% noise dose only if both earlier gates pass.

Run `make test run verify OUT=/tmp/column26` on a CPU with Python 3.10+
and a new or empty output directory.
