# F242 · Can four paths transfer to new names hidden in pooled entries?

[F236](../00236-forest-paths/README.md) improved paired recall
on scattered names, some of which retained individual entries.
[F239](../00239-path-fidelity/README.md) recovered next-byte
distributions from compressed entries. Test whether that search
improves **correct spelling choices** on new examples. Preserve
[F235](../00235-deep-names/README.md) as inconclusive. Use
a different, shorter range of gaps selected before scoring.

## Open cases before model access

Use the first 256 eligible TinyStories and the next eight for
separate pilots. Scan data25–48 in numeric shard and file order.
These shards were scanned in F235, so novelty concerns stories
used in a test. Exclude all F235 report and pilot documents and
masked prefix templates. Exclude every canonical document in
F157's F146 source shards, data01 and data24 including unused
tails, and all F158 and F228 templates including pilots. Keep
only unique documents and templates. Follow the F158 pair list,
case and distractor checks, longest eligible gap and stable tie
order. Require 800–1,279 intervening bytes and the second spelling
ending within the first 2,048 bytes. If the complete scan yields
136–263 eligible stories, use the first 128 then eight pilots.
Stop below 136. No selection using model scores.

Use ordinary 8,192-byte F146 report prefix rows 0–255 in order
(or just 0–127), then 288–295 for pilots. These open passages
have been used in text evaluation. Keep unrelated names, end
the prefix with two newlines and pad after the second name.
Use these zero-based pages for the query q preceding that name.

```text
32 33 34 35 36 37 38 46 50 52 53 54 58 60 61 62
```

The fourth-layer Recent cover has at most two blocks of individual
keys beyond its four exact preceding blocks on these pages. Shuffle
equal copies of the pages with NumPy default_rng(242), then use
every second listed page starting at 32 for pilots. In that order
take one random offset uniformly from 0 through the smaller of
124 and gap minus 769, inclusive. Set q = 128 × page + offset.
The last byte of the earlier name is q minus gap, strictly before
all six preceding blocks. The queried output positions stay in
the same page through the last byte of either spelling. Check
each earlier byte at each answer query against actual and independent
fourth-layer interval maps. No singleton may contain any part of
the earlier spelling. Intervening tokens can still carry information.

## Frozen readers

Use the two F157 normalized Dense checkpoints at 1461 and 1462,
FP32 on one RTX 4090. Dense reads all layers exactly. The other
policies use F230 Recent in the first three layers on every position
and change only the fourth-layer read at the scored positions.

* Base retains the Recent cover.
* Key4 opens four pooled entries per query per head, ranked by
  query dot mean key before adding count bias. Descend to a leaf,
  following the larger child dot product and keeping the sibling.
  Use one softmax over the resulting partition with log counts.
* Shift4 applies F239's 64-entry displacement within the same
  node before descending. Check identical split counts and
  dot-product budgets to Key4 on every query and head.
* Key32 and Full are descriptive diagnostics. Full uses the
  entire causal fourth layer, which would be quadratic if applied
  throughout a prompt.

The reader receives no name list, known location or answer hint.
Score both complete candidates under each of two first spellings.
Sum each candidate's conditional byte log probabilities using
the logits immediately preceding each byte. Both strict preferences
must follow the first mention for a paired win. Ties fail.

## Admission and decision

Pin corpus and checkpoint hashes, previous records, code and all
packed inputs. Independently reconstruct prompts. Check oracle,
reversal and fixed-bias controls, all coverage constraints and
the real Dense reference before comparing on report stories.
Require at least half the pairs and positive median half change in
log odds from Dense on **each** start. Pilot the search on separate
stories. Check native Recent and full-last-layer scores, direct
FP64 attention, fixed budget parity, causal edits and scoring.
Stop on any [failed gate](00230-path-transfer.json). For a failed
Dense qualification recheck its scores alone.

**Primary success** requires Key4 on both starts to reach at least
80% of Dense's paired count with positive median spelling influence.
It must also beat both Base and Shift4 by at least five percentage
points each, with strictly positive lower 95% paired bounds.
Use 5,000 paired whole-story bootstrap draws with NumPy seed 242,
shared across contrasts and starts. Report paired gains and losses,
cost of correct and alternative spellings, median influence, reverse
counts, and the 800–1,023 and 1,024–1,279 subgroups separately.
Report active and padded dot counts at the scored positions.
Partial final-layer scoring does not measure full-prompt speed.

A qualified miss is negative. Any failed prerequisite, nonfinite
score, disagreement on replay or timeout is inconclusive. Allow
up to 900 seconds for CPU preparation and 600 per GPU command.
Verify from reloaded models with alternate CPU FP64 scoring
within 0.000001 and independent decision recount. No training,
replacing failed cases, policy tuning or access to the closed exam.
