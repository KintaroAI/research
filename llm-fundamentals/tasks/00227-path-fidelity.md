# F239 · Does query descent approximate exact attention outside the window?

**29 December 2026** · [F235 blocked task](../00235-deep-names/README.md)
· [F236 paths](../00236-forest-paths/README.md)

## What can be measured

F235's Dense reference missed the minimum for a name-recovery
comparison. Leave that gate in place. Measure a different property
on all 96 long contexts regardless of the reference's correctness.
How close are the **whole next-byte distributions** to reading
the entire last-layer archive? This measures approximation error
to a known computation, including when that computation is wrong.
No scoring candidate names or claiming successful task performance.
Do not filter cases by model preference.

Fix F230 Recent for layers one through three of the frozen F157
readers. The teacher reads the exact fourth-layer keys and values
over these same states. Use both starts, RTX 3090, FP32. Reuse
[F236's search](../dev/path_attention.py) at **one** natural
query per context, just before the second spelling. Do not feed
any bytes of that spelling into the scored prefix. Test both
versions of the earlier name, weighted equally. Use no label
or known-address shortcut. Use F235's eight separate pilots
and preserve every archived interval.

* Base uses Recent directly.
* Key4, Key16 and Key32 open the highest dot products among
  pooled keys and follow each path to an exact entry.
* Shift displaces the 32 starting choices within each node.
  The number of dot products matches Key32.
* Near opens the 32 newest eligible means and descends right.
* Shift4 is the corresponding matched control for Key4.
  It uses the same displacement as Shift.

## Decision

Use Jensen–Shannon divergence in bits between 256-way softmax
distributions. Average the two presentations per story. The
primary test requires Key4 to reduce mean divergence by at least
20% against **both** Base and Shift4 on **each** start, with a
strictly positive paired lower 95% bound on the mean reduction.
Use 5,000 paired whole-story resamples with NumPy seed 239.
Also compare Key32 with Shift. Report divergence, top-byte
agreement with the teacher and relative error in the concatenated
attention output. Agreement alone is not evidence of correct
spelling or generalization to arbitrary prompts.

## Setup

Check pinned code, original failure and packed prompt identities.
Verify that all earlier spelling bytes are individually hidden
in the original Recent cover. Use separate pilot rows to require
a measurable Base discrepancy, compare exact attention and Base
to native logits and check every path against independent raw
FP64 attention. Confirm matched costs and test future edits and
an edit to the last visible byte. Stop on a [failed check](00227-path-fidelity.json),
nonfinite output or more than ten minutes per command. Recompute
the distributions from the original models in a new process,
use independent reductions and recount the decision. No training
or closed exam access.
