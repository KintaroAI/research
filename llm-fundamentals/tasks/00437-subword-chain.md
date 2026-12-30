# F449 · Does a reader trained on one message benefit from four?

Test direct reuse of [F440](../00440-subword-courier/README.md)'s
independent message writers and listeners. Concatenate messages
in time order. All components remain frozen. No extra position
codes or information about the experiment reach the reader.
The central question is whether additional **earlier** content
improves prediction beyond the most recent message.

## Same two panels and longer history

Keep every F440 report context, immediate target and delayed
target exactly. Prepend 48 earlier subwords from the same story.
Use F348 columns 32 through 119 and F430 columns 0 through 87,
zero-based. There are 8,192 and 4,096 open rows respectively.
The four consecutive 16-ID blocks now cover 64 source IDs.
Score the next eight and a further eight after 16 visible IDs,
exposing each actual subword after scoring. Never use the
closed exam.

Each F440 writer sends its existing vector for the first 15 IDs
inside a block together with the final literal. The B adapter
turns that pair into two soft positions independently of other
blocks. Concatenate the last one, two or four pairs before
scoring in B. Replay **Joint**, **Predict**, **MeanA**, **MeanB**
and **Recent** with their original heads and scales. Use no
further initialization for a new task. Count reader positions
and transmitted bytes. Use literal contexts of length 8, 16,
22, 32 and 64 as direct references. For a practical mixed input
also test each writer on the first three blocks followed by
the most recent 16 raw IDs, using 22 reader positions.

### Break only the older messages

For four messages replace the earlier three pooled vectors by
those from a donor half a panel away. Keep the original last
literal of **every** block. The newest pair is completely
unchanged. Repeat replacing just the oldest two vectors, keeping
the last 32 subwords intact. For the mixed input displace
the first three pooled vectors. In the literal reference control
displace the same groups of 15 raw IDs while keeping those
boundary words fixed. Use paired donor groups for uncertainty
on all contrasts. Report one through four message performance
at the specified sizes without selecting a length after seeing
the answer.

## Diagnostic cases fixed from inputs

**Early repeat** is an immediate target ID containing an ASCII
letter and occurring at most 400,000 times in F257 training.
It appeared in the oldest 32 subwords, appears in none of the
latest 32 and is absent from every literal slot, earlier
visible target and the donor's first 48 IDs. Thus its exact
identity can come through the two oldest pooled vectors.
The count is 1,711 targets in 1,463 first-panel stories and
701 targets in 621 second-panel stories. This is an evaluation
slice only. No answer-dependent route or choice is permitted.

**New** is an immediate target present in none of the original
64 IDs, donor's first 48 IDs or already visible target IDs.
There are 28,254 and 14,590 such targets. Include this slice
to show whether effects can extend beyond direct repetition.

## Qualification

Require verified F440 results and successful natural transfer.
Check all corpus, panel, weights, code and scale fingerprints.
Require exact F440 immediate and delayed forecasts from the
latest block for each reader. Reproduce its ordered readback.
On the older three blocks require Joint's B readback to exceed
70% ordered accuracy in each block and panel independently.
Require the counts above and the fixed latest source and all
literal slots under the donor controls.

Before testing transfer, require B with raw 64 to save at
least .02 bits per immediate target over raw 16 on each panel,
and .20 bits per Early repeat over both raw 32 and raw 64
with the first two pooled spans displaced. Require positive
paired lower 95% bounds on these three gains. Test forecasts
against changed future IDs, score alignment, masks, donor
pairing and decision boundaries. Stop downstream tests on
any failed setup, nonfinite result or campaign end.
Requalify any changes.

## Fixed decision

The primary is Joint with four messages, eight positions.
Require on both panels independently

* At least .02 bits saved per immediate target over one Joint
  message, over the displaced-three control, over the last
  eight raw IDs and over both four-message MeanB and Recent.
* Retain at least one quarter of the improvement of raw 64
  over raw 16 when moving from one to four messages. This is
  a proposed practical bar for adding six positions instead
  of 48. Check the excess over .25 times that raw improvement.
* On Early repeat require at least .20 bits saved over two
  Joint messages and over displacing just the first two
  summaries. This tests older content with identical recent
  history. It matches the eligibility floor for the raw test.

Require positive lower paired 95% bounds on each saving or
excess. A point miss is negative. A bound-only miss is
inconclusive. Use 5,000 PCG64 resamples of story pairs linked
by the displacement. Use F440's .02 floor as the minimum
meaningful broad saving. Score Predict under the same rule
descriptively. Report the New and delayed results with no
minimum. For mixed inputs separately require at least .02
bits per immediate target over raw 16, raw 22 and displacing all three
older summaries, with positive lower bounds on both panels.
This cannot rescue the primary. Verify in a fresh process and
audit costs, denominators, intervals and outcomes on CPU.
