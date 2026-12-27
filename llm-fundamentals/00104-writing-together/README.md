# F00104 · Can two writers use a frozen parent's hidden state?

**Running · 27 December 2026** · [Plan](../tasks/00092-writing-together.md) · [Reproduce](Makefile)

Compare error-based assignment with a random division of the same training
passages. Then pass the parent's hidden state to both writers and check
whether that helps beyond adding the same projection inside each writer.

The replay matched both 24M writers exactly. At 32M the maximum absolute
weight difference was 0.00953 and the rolling score changed by 0.00038 bits
per character. Use the new runs for the comparison. Tuning just the single
model's temperature already closed most of the observed gap.
