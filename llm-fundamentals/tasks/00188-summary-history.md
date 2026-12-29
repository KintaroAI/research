# F200 · Does an earlier name survive inside a learned memory?

**29 December 2026** · [8K paired reference](../00195-tree-recall/README.md) · [Two-level memory](../00198-summary-recursive/README.md) · [Earlier position test](../00162-name-landmarks/README.md)

A model might follow a name using recent states that have already
seen the older story. A correct answer alone cannot tell us whether
the older memory helped. Change that memory while holding the recent
states fixed. Test whether the frozen upper attention layers change
their complete name preference.

## Paired histories

Use F195's 128 open stories with 256–511 intervening bytes. Freeze
F157 Dense 1461, the F190 Ordered codec and the three F198 roots.
Require the F198 first-level natural control to have qualified and
all three final roots to be available. A negative result on full
reconstruction still permits a narrower test on old history alone.
No fitting or model selection on the name test. No closed exam.

Each story has two possible first mentions, A and B, and two
candidates to score at the second mention. Run the original first
two causal layers on every version. Let t be the start of the second
mention. End old memory at the exclusive boundary

```text
cut = 64 × floor((t − 128) / 64).
```

This leaves 128–191 exact preceding states, followed by the
candidate being teacher-forced. Check that the first mention is
entirely in old memory, that prior states agree across candidates,
and that no later material enters the scores. Use the native 8K
reader and omit unused right padding after byte 2,048 for dense
computation. Check against the complete F195 8K score arrays.

Construct all four combinations of old history A or B and recent
states A or B for each candidate. The mismatched cases are causal
interventions on the representation. They need not occur naturally.
After joining, run both upper layers with dense causal attention.
Sum log2 probabilities for all bytes of each candidate using the
preceding logits. Never average matched and mismatched conditions
without recording them separately.

## Storage alternatives

Use the same cutoff and recent states for every method. Every
completed old group contains 64 positions. The upper layers see
the expanded histories in their original positions.

* Raw keeps all 64 layer-two states.
* Average keeps the mean layer-two state and repeats it 64 times.
* Children stores the eight F190 messages and decodes them.
* Mean, Set and Ordered store one corresponding F198 root, decode
  it to eight messages and apply the same F190 decoder.
* Oracle and Random add four exact old states to Ordered. Override
  the four estimates at their original positions. Oracle begins
  at the known first mention, covering its entire name. Random
  draws a contiguous four-byte span disjoint from that span,
  uniformly among eligible starts with seed 200. Both choices are
  fixed per story across all interventions. Count the common
  4,096 extra state bytes and a two-byte location per old prefix.
  These are diagnostics with privileged locations. Neither is a
  candidate for autonomous deployment.

Charge FP32 payloads and report the number of compressed groups.
This is a test of the information used by upper attention. Lower
layers still attend densely, old estimates are expanded in full,
and recent states may retain information from the original
prefix. No throughput, total cache saving or scaling claim.

## Prerequisites

Use a single 3090. Stop after five minutes per command, nonfinite
results or a failed check. Rebuild the exact F158 input and verify
F195, F157, F190 and F198 hashes. Require the raw matched scores
to reproduce the F195 reference to 0.002 bits per candidate and
the same 95 paired wins. Test synthetic scores determined only by
memory, only by recent input and only by a fixed prior. Require zero
memory effect when the same old states are supplied in both cases.
Compare complete scores with an independent FP64 normalization and
verify that changing the scored or later bytes never changes the
logits used for that byte. Require positive raw memory influence
on at least 80 of 128 stories and at least 0.5 bits median influence.
The original total shift was 8.05 bits. A much weaker isolated
path would leave little useful signal to attribute to its storage.

## Measures and decision

For each story write d(h,l) for the log2 odds of candidate A over B
given old history h and recent states l. Report these separately.

* Matched paired wins require d(A,A) > 0 and d(B,B) < 0.
* Swapped wins for memory require d(A,B) > 0 and d(B,A) < 0.
* Strict memory wins require both. Report the analogous strict
  count for recent states. All ties fail strict and paired counts.
* The old-memory influence in bits is the average of
  (d(A,l) − d(B,l)) / 2 over the two fixed recent contexts.
  Report median and positive count plus the analogous recent
  influence. The matched total shift equals the sum of these
  two influences. Check this identity independently.

Primary test for Ordered. Require at least 80% of Raw's matched
paired wins and 80% of its median old-memory influence, positive
influence in at least 80 stories and a strictly positive lower
95% paired bootstrap limit on the mean difference in old-memory
influence against both Mean and Set. Report the same differences
against Average and for Oracle versus Random. Bootstrap over
whole stories using 5,000 shared draws with seed 200. These are
descriptive contrasts on one reader and a reused development
sample. Passing both retention gates with inconclusive comparative
gains is inconclusive. Missing a retention gate is negative. Report
the one-level comparison even if two-level memory fails.
