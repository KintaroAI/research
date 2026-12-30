# F228 · Do count-weighted bands find names at unpredictable pages?

**29 December 2026** · [F223](../00223-fold-front/README.md)
· [F217](../00217-prompt-shift/README.md)
· [F158](../00158-normalized-name/README.md)

## Decision

Check whether Fold128 preserves at least 80% of Dense's paired
answers in **each** of the two gaps and both starts. Require a
positive median effect of the earlier spelling in every cell.
Use this test to decide whether to carry the larger budget into
training. Apply the same rule to Front64 as a secondary comparison.
The 80% criterion follows F217. F223 used early stories and F217
moved every story the same distance. Fresh examples and variable
placements together test transfer. They cannot isolate either change.

## Open examples

**Amendment before implementation or scoring.** The F158
selection manifest counts only 167 eligible far examples in
data01. After the 128 reserved far examples, at most 39 remain.
The F146 training manifest ends at data23. Use the next open
shard data24 and continue into data25 only if needed.

Use the F158 pair list, case checks, longest eligible gap and
one example per TinyStories story. Exclude canonical
documents from every shard used by F146, including unused tails.
Exclude the earlier F158 documents and masked prefix templates,
including pilots. Keep unique documents and templates. Take the
first 132 remaining cases per gap in file order. Keep 128 report
cases per gap and four separate pilots. Medium has 256–511 bytes
between spellings, far has at least 640. Retain every chosen row.

For each gap, independently shuffle four copies of each 128-byte
page index from 16 through 47, with uniform offsets 0–127. Use
NumPy default_rng(228). Place the first marked name at this
position, ranging from 2,048 to 6,143. Prefix each story with
bytes from its own 8,192-byte F146 report row, replacing the last
two prefix bytes with two newlines. Use report rows 768–1,023
in order, medium first. Assign pilots to pages 16, 24, 32 and 40
using eight separate report rows 496–503. The old story and both
spellings fit in 2,048 bytes before adding the prefix. Pad the
remaining suffix to 8,192 positions. Earlier distractor names
remain intact. Count them as in F217. Name positions, gap, page,
alternative identities and timing are unavailable to attention.
These open examples remain suitable for development only.

## Setup gate

Freeze the normalized F157 Dense models for starts 1461 and 1462.
Use FP32 on the RTX 3090 with the F223 attention kernels. Check
the source, model, corpus and packed input hashes. Verify all four
prompt variants independently. Require a complete balanced grid
of pages. Check for incorrect or missing count weights at every
layout. Verify the score on synthetic oracle, reversed and biased
choices. On the separate pilot check that replacing future bytes
preserves earlier logits, changes later predictions, and that
complete candidate scores agree with independent CPU FP64
reduction. Run Dense on the real 8K prompts before the Fold
comparison. Require at least 80/128 wins per start and gap,
a positive median spelling effect and at least 16/32 in each
eight-page quartile. These subgroup floors are below the overall
floor so a few noisy stories cannot decide the whole result.
If an input or control fails, stop with an inconclusive comparison.
Do not replace weak pages or choose stories by Dense performance.

## Measurements

For each story give the first mention both possible spellings.
For each version compare sums of preceding-logit log2 probabilities
of the two complete names, conditioning on earlier answer bytes.
A win requires both strict preferences to follow the change.
Count reversed preferences, cost of correct and swapped spellings
and median half change in log odds. Count shared, gained and lost
wins against Dense. Use 5,000 shared paired whole-story draws per
gap, stratified by page, for 95% percentile intervals on win rate
and matching-name cost changes. Report location quartiles and
prefix name interference as descriptions. Track synchronized
scoring time and peak allocation as harness diagnostics only.

Replay all readings with independent FP64 score reduction and
require agreement within 1e-6. Independently recount the paired
outcomes. A miss on a qualified test is negative. Any failed
verification invalidates the decision. No training, retries,
model choice by page or access to the closed exam.
