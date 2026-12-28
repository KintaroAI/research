# F00106 · Can recent errors tell us when to spend a backup check?

**In progress · 27 December 2026** · [Plan](../tasks/00094-earlier-checks.md) · [Reproduce](Makefile)

Can a high recent loss on the moving pair bring the backup into play sooner
and improve first returns? Compare early checks with fixed checks, a delayed
error signal and unconditional periodic votes. Every schedule pays for half
the backup forecasts on the incoming stream and on each visit. Replay
[F98](../00098-rolling-backup/README.md) without training. Use all twelve
histories and four offsets from [F105](../00105-backup-patience/README.md).
