# F301 · Can the recent text find an earlier detail worth reading?

Repeat [F293](../00293-subword-prefix/README.md) on its exact 2,048
open 32-ID continuations and 512 pairs of edited names. Keep
[F258](../00258-subword-dense/README.md) frozen. Give the reader real
text positions from a selected part of its history. Can it outperform
simply keeping the same number of recent positions? How much of
that gain survives actually reconstructing the selected text?

## Search once, then reopen

Each 544-ID history starts with eight independent 64-ID blocks
in chronological order. Keep its last 32 IDs verbatim. Query the
eight earlier blocks with just the final 16 of those 32. Each history
is ranked independently, including the two versions of a name.
Never use labels, cue positions, neighboring versions or future
tokens to make a deployable choice. Resolve exact ties with a seeded
random priority shared within each pair. Freeze the ordering before
scoring. Take the top one, **two** or four, sort by original position
and concatenate with no separators, skipped positions or gap markers.
Use contiguous reader positions. Append only already observed targets
for subsequent teacher-forced predictions. No re-querying.

* **Both** is primary. Use the [F289](../00289-subword-preserve/README.md)
  terminal Both writer with its projection. Also test F284 Next
  and Synopsis with their respective writers and projections, and
  F263 Mean's unprojected roots. Compare complete two-vector FP16
  packets with cosine in FP64 after subtracting each field's own
  F263-panel validation mean in the appropriate representation.
* **Trigram** uses Jaccard of sets of case-folded character trigrams
  after decoding each span with replacement for partial UTF-8.
  This requires a surface index or access to original text.
* **Recent** uses the latest k complete blocks. **Fixed** uses
  priority 5, 4, 6, 3, 7, 2, 1, 0. This informed control uses known
  position skew. The open F293 cues in slots 0–7 number 0, 1, 4, 30,
  107, 230, 36 and 104. Fixed covers 337/512 at k=2. No per-row cue
  is supplied. **Random** averages the eight cyclic shifts of one
  seeded permutation per row, shared across name variants. Every
  address occurs exactly k times. Use seed 3011 with a separate
  stream for tie priorities.
* Give **Located** the cue address followed by the latest remaining
  blocks on names only. This labelled diagnostic tests a known
  address under that context policy. It cannot bound all choices.

At every address use either **Exact** original IDs or **Read**, the
actual IDs obtained by descending three levels from F289 Both's new
1,024-byte root with its terminal reader. Every selector gets both
paths with identical addresses. Precompute those decodes for reuse
only after rankings are fixed. Check a direct selected-packet decode.
Include **Tail** without old blocks, **Full** with all eight and
**ReadAll** with all eight decoded. Report ID and block recovery,
cue recovery and changes to other IDs when renaming.

## Measures and decision

Report mean bits per true subword over all 32 targets, first-target
cost and top-choice accuracy. Report strict paired name wins only
when each history favors its own answer, median half-change in A
versus B log odds in bits, successes shared with Full and new wins.
Give cue inclusion in each history and both, frequency of changed
address sets and wins with the same addresses, both cues present
and both cue IDs restored. Compare **cue** IDs to the original
history at that position, since answer IDs can have different
spacing. Show the three F293 cohorts and all represented block
positions with support, plus their unweighted block average. Very
small groups are descriptive.

Cross both address sets with both versions of the payload for
names, only after selecting. With s(i,j) the log odds for A using
history i's selected positions and history j's text, attribute
[s(A,A) − s(B,A) + s(A,B) − s(B,B)] / 4 to addressing. The remaining
half-change comes from content. This averages over both possible
intervention orders. Distinguish selection changes from reading
the changed cue itself.

Require the unchanged Full reader to beat Tail on natural cost and
win at least 256 pairs. Tail must never flip or respond to the name.
**Both Read at k=2** is primary. Apply the same screen to Both Exact.
Record the two endpoints separately even if the joint test fails.

1. Natural cost must recover at least half of Full's advantage over
   Tail. Require positive paired 95% lower bounds on savings versus
   Tail, Random and Recent on the same detail path and versus the
   exact recent suffix.
2. Strict paired wins must beat Random and Recent on that path and
   exact Recent by positive paired lower bounds. At least half of
   Full's wins must survive with unchanged addresses, both cue
   blocks present and both cue IDs correct. A stronger name result
   beyond the informed position control requires positive lower
   bounds over Fixed on both strict wins and both-cue inclusion.

Use 5,000 whole-example paired bootstrap samples with F293 seed
2931. Average the random views per case first. Keep each pair
together. Show contrasts to the other keys, trigrams, the position
controls and the other detail path. Treat secondary comparisons as
exploratory. Never substitute a winner for the primary.

## Verification and limits

Use GPU 1, the 4090, with F293 precision and batches. Bind all
archives and check actual writer packets, live-root decoding,
unchanged Full and Tail outputs, future isolation, block locality,
permutation balance, known and tied choices, crossed effects and
chronological assembly. Save scores per target and answer, packets,
selection scores, priorities and reconstructions. Replay in a fresh
process. Independently audit inputs, addresses, content, cost,
paired effects, decisions and budgets on CPU. Stop at any failed
control, nonfinite result, mismatch or command over 20 minutes.
No training. Keep the closed exam sealed.

Count 32, 96, 160, 288 or 544 context positions. A 14-bit text block
costs 112 bytes, the exact tail 56 bytes. The projected search reads
eight 1,024-byte keys. Caching those keys and all eight detail roots
plus tail costs 16,440 bytes before weights and scratch. Fetching k
roots is separate from scanning keys. Fewer reader positions alone
do not show a saving in storage or time. This tests an exhaustive
eight-way search. A smaller key would be a separate experiment.
