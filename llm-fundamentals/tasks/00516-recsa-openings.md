# F528 · Which introductions benefit from a stored passage preference?

[F526](../00526-recsa-keyprior/README.md) found 57 of 384 groups
without using the question. Of the 384 true mentions, 350 had
a paragraph separator in the preceding 24 positions. Freeze the
models. Test the same methods on other open stories, matching
early and later first mentions. Does the learned preference help
the reader, and when does it select a plausible wrong person?

## Independent stories

Use [F325](../00325-subword-suffix/README.md)'s eight name pairs
and four-way encoding checks on open TinyStories shards 42–45.
Exclude prior name documents and templates from F228, F235, F242,
F325 and F413. The original first and second occurrences must be
96 to 287 intervening subwords apart, with no alternative name
before the second. Require exact one-ID edits under both candidate
continuations. Keep at most one case per document and template.
Use no model scores for selection. This is a new combination of
previously open shards, not a closed exam.

* Early places the first name inside the first 24 story IDs.
  A paragraph separator must occur among its 24 preceding IDs.
* Later places it at least 24 into the story without a separator
  among the 24 preceding IDs.

Match each Later story with one Early from the same shard and
name pair in the same 32-ID gap band. Draw by seed 5281.
Require at least 208 matched sets, reserving 16 sets for setup
and 192 for reporting. Check actual disjointness against F441,
F520 and F522 training and validation views and verify exact
96-ID recent contexts absent from F257 training. CPU-only
support counts before registration found 265 possible sets
on shards 42–45 before final exclusions. A stricter 48-position
definition on 36–39 gave lower support. No model scores viewed.

End each visible prefix at position 16,382. Prepend unrelated
text and a double newline to retain the full story so far.
Split 15,360 extra IDs between a lead and a break between the
mentions. Use leads 0, 4096, 8192 or 12288 in balance and
match lead length within each pair. Prefer sentence breaks.
Keep the 24 following cue IDs and 32 recent IDs intact.
Use separate F257 training slices from 370M onward for fillers
and prefixes, outside locator training and earlier interruptions.
Do not expose the current spelling, insertion, offsets,
stratum or answer positions to search. Check masked views under
both edits and hidden-answer changes, eligibility, distinct
sources and truthful position arithmetic.

## Frozen evaluation

Scan the same mentions at least 512 positions back with F520
Hard and F441 Base. Compare each raw ranking with adding F526's
query-independent scalar to the cosine divided by .07. Also
report scalar alone and a half-bank rotation of the scalar.
Test each beam-eight Group shortlist raw and with the correction,
keeping all missing cases. Report costs separately for bank
creation, remote dot products, extra writes and query additions.

As a diagnostic only, form a common bank with exactly one known
cue per reporting story. All 384 keys were visible before their
respective questions. Only their selection uses the true labels.
Score every query against this same bank, with and without the
scalar. Report top one and top eight. A fixed ordering with no
question can pick exactly one correct identity overall. Never
feed these diagnostic choices into the reader.

Use [F516](../00516-recsa-transferage/README.md)'s Age4 reader.
For both edits, supply one aligned group of eight subwords with
keys at virtual ages 128 through 121. Verify the opening and
require at least eight of 16 pilot wins per stratum, 18 total,
with the true group. Require at most two per stratum with the
wrong group displaced by XOR 64. Stop on a failed setup check.
For reporting run actual predictions with the true group,
no intervention, Hard full scan raw and corrected, plus Hard
Group raw and corrected. Reuse exact forecasts if addresses
match. No further training. Require both edits favor their
own answer and also report full vocabulary first choices.

## Decisions

Primary tests compare Hard full scan plus the scalar against
the same raw scan for correct group retrieval and for reader
wins separately. Require at least 12 additional hits or wins
respectively over all 384, a positive lower 95% bound and no
net decline on Later. Point misses are negative, uncertainty
only inconclusive. Also report separate changes and the Early
minus Later difference. Use 5,000 paired percentile draws of
192 intact matched sets, seed 5282. Interpret other comparisons
as diagnostic. Checkpoints, visible contexts and score counts
must reproduce in a fresh process, with CPU audits of counts,
ranking, balance, matching and decisions. Known question times,
artificial interruptions and single-token names remain limits.
