# F00065 · Try the model one prompt at a time

**Planned · 2026-12-27** · [Plan](../tasks/00052-try-the-model.md) · [Makefile](Makefile)

Does the 75% tree and 25% neural mixture still improve prediction when
every new prompt starts with equal neural weights? Compare the F00059
packed count tree, F00053 SG Winner pair and their mixture on the four
F00054 open tests. Keep all learning off and check a portable JavaScript
implementation against Python.

Run `make test run page verify` on a CPU with the archived inputs and
a fresh output folder. No model bytes belong in the source tree.
