# F00099 · Can a learned spelling change be fixed in place?

**In progress · 27 December 2026** · [Plan](../tasks/00087-lock-map.md) · [Reproduce](Makefile)

[F97](../00097-branch-size/README.md)'s continuous letter map found the i/o exchange,
then missed the acquisition limit in one order. We will test whether locking the learned
translation improves new predictions and whether private biases and normalization vectors
can handle the remaining shift to GPT-3.5 stories.

Start from F64's final pair, seed 2701 in both orders. Assign all 512 new excerpts to the
story branch. Compare Frozen, Exact, Continuous, Lock, Lock + vectors and Full on plain
stories, i/o and r/s. Require three matching readings through update 160 to lock. Measure
pre-update and held-out losses, four old probes, 32 distinct short returns and storage.

[Training](../dev/lock_map.py) on the RTX 4090 started from plan `22899869`. All five
targeted tests passed. The new sets contain 6,797 altered i/o and 5,523 altered r/s
training targets respectively. Run output and checks remain provisional.
