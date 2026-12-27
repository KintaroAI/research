# c/00025 · Can a local receiver survive occasional bad feedback?

**Planned · 2026-12-27** · [Plan](../tasks/00016-noisy-feedback.md) · [Makefile](Makefile)

[Column 24](../00024-sparse-discovery/README.md) retired any receiver that
observed a contradiction. Test whether counting local evidence protects a
useful connection when 18 of 1,792 feedback bits are wrong. The tolerance
was chosen with that 1% noise rate in mind.

Compare clean and corrupted feedback using the same sparse allocation and
clean tests. Only if the voting receiver passes every original condition
will we test how quickly it abandons a previously perfect shortcut.

Run `make test run verify OUT=/tmp/column25` with Python 3.10+ on a CPU
and a new or empty output directory.
