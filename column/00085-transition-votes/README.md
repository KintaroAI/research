# c/00085 · Can a lower cell learn from unreliable changes without accumulating mistakes?

**In progress · 2026-12-28** · [Plan](../tasks/00076-transition-votes.md) · [Reproduce](Makefile)

[C84](../00084-relative-messages/README.md) integrated changes
to teach new lower cells from frozen upper readers. With more
than one raw flip the change signal can be wrong. Test whether
fitting Boolean functions directly to local transitions limits
the resulting drift. Compare live and frozen accuracy on four
paired layouts at one, two and four raw flips per step. Give
both learners sign agreement immediately after scene one.
Check the same paid examples offline to separate table errors
from missing inputs.
