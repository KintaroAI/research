# F234 · Does the tree earn its space over an exact sliding window?

**29 December 2026** · [F230](../00230-forest-frontier/README.md)
· [F228](../00228-fold-scatter/README.md)

The first tree comparison used shifted stories. At the start of
the answer the recent-first tree has 115 of the 128 far names
individually visible in the last layer. Test whether the result
transfers to scattered stories, where fewer names survive intact.
Give an exact window the same budget and include a direct test
of whether pooled entries help.

## Policies

Use both original F157 Dense checkpoints with FP32 inference on
the RTX 3090. Keep one, one, one and four earlier 128-byte
blocks by layer, plus the current causal block. Let n count
complete blocks before this window. Use zero extra reads when
n is zero, otherwise allocate 128 × bit_length(n) more keys.

* Recent is the immutable [F230](../dev/forest_attention.py)
  recent-first policy with exactly the above budget.
* Window uses that entire budget for the most recent exact keys.
  It leaves the rest of the prompt out. No compression.
* Leaves uses only the unpooled groups of Recent. It masks the
  remaining entries before the softmax. It spends fewer legal
  scores and the same physical rectangles. It isolates the effect
  of attending to merged nodes across all layers.
* Dense and Fold128 are historical controls from F228. Confirm
  the complete Dense spelling scores and counts here. Check
  both Dense and Recent ordinary loss against F230.

No reader gets story, position-of-interest or answer cues. Read
the F228 disjoint eight pilots and 256 open paired stories.
Measure loss on the same 32 open report passages as F230.
Use fixed 8,192-byte prompts. This study does not measure speed.

## Setup and decision

Rebuild all prompts, check digests and checkpoint identity.
Confirm Dense far and medium wins of at least 80 on each start.
Validate partitions and vote counts at all 62 remote lengths.
Compare two actual attention rows in the first and last layers
to direct FP64 evaluation. On pilot prompts independently rescore
both spellings and edit future tokens for each new policy.
Stop before comparison if any [threshold](00222-forest-window.json)
fails. Stop for nonfinite scores, disagreement on verification,
or a command exceeding 600 seconds.

**Transfer** is primary. Require Recent to retain at least 80%
of the corresponding Dense count on each gap and start, with
positive median influence and ordinary loss at most 0.030 bits
per byte above Dense. This uses the same recall fraction and
loss allowance as [F231](00219-fold-tune.md).

**Value of pooled history** is separate. Call an ordinary-text
benefit over Window or Leaves only for at least 0.005 bits per
byte improvement with positive lower 95% bounds on both starts.
Report far spelling wins against Window and Leaves and gains and
losses against Dense and Fold128. Report coverage at the actual
first answer query and break out cases where the first name loses
its individual entries in Recent at any answer byte. Do the same
for the older cases entirely outside Window. No selection or
training on those groups. Use 5,000 paired whole-passage or
whole-story resamples with NumPy seed 234. Verify with freshly
loaded weights and alternate FP64 reductions.
