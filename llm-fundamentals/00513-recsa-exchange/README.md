# F513 · Does search need the reader's own opening schedule?

[Plan](../tasks/00501-recsa-exchange.md) · [Checks](../tasks/00501-recsa-exchange.json)
· [Runner and scoring](../dev/recsa_exchange.py) · [Tests](../dev/test_recsa_exchange.py)
· [CPU audit](../dev/audit513.py) · Source `446435be` · Tag `exp/00513`
· [Data](/home/user/data/research/llm-fundamentals/exp_00513/001_exchange/verified.json)

**Both alignment tests passed.** With its own opening schedule,
Search16 solved **278 of 384** stories. Given the schedule from
another story, the same reader solved **70**. The difference was
208 [189, 226] stories. Keeping the right schedule also saved
.14120 [.13563, .14702] bits per ordinary next subword.

## Change which groups open, keeping the reader's text

[F508](../00508-recsa-width/README.md) found Search16 beat a rule that
opened the newest groups. To test whether broad access alone explains
the gain, **Exchange** gives every reader the groups that Search16
would open for another input. Each original donor pass finishes
independently. The recipient uses the donor's candidate addresses,
validity and inclusion masks at every absolute position in every layer
and head. It computes its own queries, keys, values and softmax.
Changes to its hidden state never feed back to the donor.

The frozen F435 DenseLong saw the identical open 4K inputs, absolute
rotary positions and original multiplicity weights. We paired story
indices 192 apart and ordinary windows 32 apart in both directions.
Each story has two edits, and the donor side matches the recipient
side. A recipient reads at its own query time. The donor's answer time
differs on 160 of 384 stories.

A strict win requires preferring the right name to its alternative
on **both** edits. First counts individual edits with the right name
top-ranked across the full vocabulary. Cue counts stories where both
edits expose the exact clue in at least one head of any layer at the
query. Ordinary windows give 262,144 next-subword predictions.

| Method | Strict /384 | Full wins retained /275 | First /768 | Cue /384 | Bits | Correct /262,144 |
|---|---:|---:|---:|---:|---:|---:|
| Full | 275 | 275 | 360 | — | 2.05250 | 168,776 |
| Search16 | 278 | 256 | 372 | 368 | 2.06186 | 168,543 |
| Recent16 | 96 | 90 | 160 | 96 | 2.08835 | 167,624 |
| Exchange | 70 | 67 | 135 | 191 | 2.20305 | 164,253 |

## What the swap changed

Search16 solved 209 stories that Exchange missed. Exchange solved
one that Search16 missed.
The swap changed 22,351 ordinary first choices. Search16 cost less
in every window. The first 128 prices and first choices matched exactly
in each, as expected while every visible group could still open.

| Comparison | Additional strict wins | Bits saved |
|---|---:|---:|
| Search16 over Exchange | 208 [189, 226] | .14120 [.13563, .14702] |
| Search16 over Recent16 | 182 [164, 200] | .02649 [.02462, .02845] |
| Search16 over Full | 3 [−10, 16] | −.00936 [−.01050, −.00819] |
| Exchange over Recent16 | −26 [−41.03, −10] | −.11471 [−.12061, −.10908] |
| Exchange over Full | −205 [−224, −184] | −.15055 [−.15656, −.14491] |

Each 95% interval uses 5,000 bootstrap draws of 192 story pairs or
32 window pairs, keeping both swap directions and both story edits
together. The two success criteria separately require at least 20
net strict wins and .01 saved bits, each with a positive lower bound.

### Seeing a clue somewhere can still be insufficient

This **post hoc** split uses the exact cue openings at each query.
On the 96 stories within Recent16's direct reach, Exchange exposed
the cue on both edits in 95 stories but solved only 49. Search16 and
Recent16 each solved 93. Of the 288 other stories, 92 exposed the
cue on both edits under **both** Search16 and Exchange. Search16
solved 69 of those, Exchange 20. To reproduce this split, take the
saved `<arm>_leaves` equal to `cue` on any layer, head and slot, then
require both edits. Intersect the two arms' masks outside Recent16's
mask. Count strict wins using `<arm>_scores` as in the main analysis.

The whole input collection keeps the same distribution of addresses
at each head and position. Exchanging them can disrupt local context,
specific heads, earlier hidden states and cue access together. This
supports matching openings to content. It cannot tell us which of
those effects matters most. F508 used the same open stories. The largest
cue distance is 433 subwords and background text can recur. Dependence beyond the fixed swap pairs is unmeasured. This
does not establish recall across a 4K gap.

## Work and verification

Per head and position, Search16 and Exchange each used 320 padded
candidate slots across three levels (64, 128 and 128). Across a whole
window there were 1,083,904 valid candidates per head, 264.625 per
position on average. The same current path always opened. The donor
required a separate forward pass. Candidate counts exclude ranking,
tree construction, projections, storage and transfer. No speed test.

The first setup incorrectly expected donor addresses to differ from
the same donor's addresses at coincident queries. It stopped before
admission. The corrected setup compared against the recipient's own
addresses. The original code and log are preserved under
`exp_00513/blocked/`. Self-replay, full prefix partition checks and
independent hidden suffix edits on each side passed.

Run `make test preflight run verify CACHE=/path/to/cache OUT=/fresh/directory`
with the listed archives. Search16 reproduced every F508 answer score,
query leaf, first choice and next-subword price. Fresh replay matched
all arrays and decisions. The independent CPU audit passed along with
both development suites. The weights stayed frozen and the closed
exam stayed sealed.
