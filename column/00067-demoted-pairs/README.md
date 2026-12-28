# c/00067 · Should a receiver switch schedules when every pair is demoted?

**In progress · 2026-12-28** · [Plan](../tasks/00058-demoted-pairs.md) · [Reproduce](Makefile)

[C64](../00064-waiting-pairs/README.md) improved pooled predictions by
checking the longest waiting pair, with regressions on three seeds.
Use that schedule only when every candidate is demoted. Test actual
trigger use and prediction changes on ten original and four fresh seeds.
