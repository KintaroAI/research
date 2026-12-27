# c/00028 · Should good predictions earn a challenger more turns?

**Planned · 2026-12-27** · [Plan](../tasks/00019-prioritize-challengers.md) · [Makefile](Makefile)

[Column 27](../00027-local-agreement/README.md) could have the right
pairs ready while the wrong cue kept predicting. On alternate turns,
let a tied challenger with a better recent error record take the second
seat. Keep at least half the turns open to ordinary rotation and the
same two-win rule for taking over.

Only a pass on the original stream admits the perfect shortcut.
Both must pass before inspecting new seeds.

Run `make test run verify OUT=/tmp/column28` on a CPU with Python 3.10+
and a new or empty output directory.
