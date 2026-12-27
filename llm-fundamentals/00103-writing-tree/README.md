# F00103 · Can several weak writers produce a meaningful continuation?

**Running · 27 December 2026** · [Plan](../tasks/00091-writing-tree.md) · [Reproduce](Makefile)

Compare five sizes on Tiny Shakespeare. Grow one 69k model into two and four
writers. Test whether reconsidering the winner on every character helps it
write better than keeping one writer, reconsidering every 16 characters or
combining two predictions. No switch is compulsory.

At 16M training targets the preselected root still improved over 8M.
Keep the unsplit 32M control. No conclusion about its intrinsic capacity follows.
