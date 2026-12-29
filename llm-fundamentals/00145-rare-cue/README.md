# F00145 · Can pooled history return one digit?

**In progress · 29 December 2026** · [Plan](../tasks/00133-rare-cue.md) · [Admission rules](../tasks/00133-rare-cue.json) · [Makefile](Makefile)

[F143](../00143-crossed/README.md) recovered a distant digit repeated
128 times. Averaging older keys and values may lose one isolated byte,
especially alongside a second digit.

Train Dense, a crossed reader with exact attention, Cross and Local
on matched sequences of 2,048 bytes. Thin the cue to 16 copies and
then one. Add a competing digit in the next block. Test each distance
on fresh balanced fillers and erase Cross's remote path. Qualify Dense
on a separate pilot first. The closed exam stays sealed.
