# F528 · A stored passage preference helped mainly at story openings

**Live reader passed. Retrieval missed the later-mention requirement.**
[Plan](../tasks/00516-recsa-openings.md) · [Checks](../tasks/00516-recsa-openings.json)
· [Sampling](../dev/recsa_openpanel.py) · [Retrieval and reading](../dev/recsa_openroute.py)
· [Scoring](../dev/recsa_openstats.py) · [Run](../dev/recsa_openings.py)
· [Tests](../dev/test_recsa_openings.py) · [CPU audit](../dev/audit528.py)
· Source `d64c3eee` · Tag `exp/00528`
· [Verified outcomes](/home/user/data/research/llm-fundamentals/exp_00528/001_openings/verified.json)

**The extra passage score raised strict reader wins from 105 to
119 of 384. All 14 net gains came from names introduced in the
first 24 subwords.** For names introduced later, the reader
stayed at 31/192 and correct addresses fell from 55 to 53.
Giving the reader the right address solved 148 early and 103
later introductions. Both finding and using the evidence became
harder on the later stories.

## Test the suspected shortcut

In [F526](../00526-recsa-keyprior/README.md), 350 of 384 true
mentions followed a nearby paragraph break. A question-free scan
found 57 correct groups. Here we balance that feature on different
stories and vary the absolute position of the earlier mention.
Freeze both locators, the extra scorer and the reader throughout.

Use 192 matched sets. Each has one story with a first mention
in the first 24 subwords and a double newline visible before it,
and one with a later first mention and no such boundary in its
24 earlier subwords. The median first-name positions in the
story were 2 and 46, counting from zero. Match on source shard,
pair of alternative names, 32-subword gap band and amount of
earlier unrelated text. These are different stories, so the
contrast can also reflect character role, wording or other
differences. The same alternative names need not appear in the
same original order.

The original gaps were 96–251 subwords, with 138 matched sets
in the 96–127 band. Of 15,360 extra subwords put 0, 4,096,
8,192 or 12,288 before the story and insert the rest at a
sentence break between mentions. Use separate passages in each
case. All queries end at position 16,382, with the cue between
811 and 13,214. Use both single-name edits and withhold the
next name. The locator sees identical masked contexts on both
edits. No cue location, stratum or spelling enters scoring.

## Where did the gain come from?

[F520](../00520-recsa-mining/README.md)'s Hard locator scores
eligible mentions at least 512 positions back. Full scans every
one. Group uses a beam of eight in a content tree. Raw uses the
locator's ordering. Key adds the stored scalar from F526 to the
cosine divided by .07 before choosing, on the whole bank or on
the unchanged eight tree finalists. A retrieval hit is the
cue's aligned group of eight.

| Change from Raw to Key | Early /192 | Later /192 | Total /384 | Early minus Later gain |
|---|---:|---:|---:|---:|
| Full hits | +23 [13, 33] | −2 [−12, 8] | +21 [7, 35] | +25 [10, 40] |
| Full reader | +14 [6, 22] | 0 [−7, 7] | +14 [3, 25] | +14 [3, 25] |
| Group hits | +16 [8, 24] | 0 [−9, 9] | +16 [4, 28] | +16 [4, 29] |
| Group reader | +11 [5, 18] | +1 [−6, 8] | +12 [3, 22] | +10 [1, 20] |

The two primary Full tests required a gain of at least 12, a
positive lower bound and no net decline on Later. Retrieval
failed on the last requirement. The reader passed exactly at
the Later floor. Neither test shows an improvement on that
subgroup. Brackets give 95% percentile intervals from 5,000
paired resamples of 192 intact matched sets, seed 5282.

## Actual predictions

At the supplied question time, [Age4](../00516-recsa-transferage/README.md)
can open one earlier group. Give its eight keys virtual ages
128 through 121 and preserve their original values and combined
attention weight. A strict win requires each name to beat the other
after its own edit. First counts individual edits where the right
name was first across all 10,000 outputs. Both first requires that
for both edits.

| Read | Early strict | Later strict | All strict | First /768 | Both first /384 |
|---|---:|---:|---:|---:|---:|
| No opening | 0 | 0 | 0 | 31 | 0 |
| True group | 148 | 103 | 251 | 203 | 67 |
| Full Raw | 74 | 31 | 105 | 117 | 33 |
| Full Key | 88 | 31 | 119 | 122 | 34 |
| Group Raw | 61 | 34 | 95 | 109 | 28 |
| Group Key | 72 | 35 | 107 | 115 | 31 |

Of the 107 Group Key wins, one had a wrong address. On that
example the selected group began at 6,040, well before the
cue at 13,171. Both correct margins were only .023 bits rounded.
All other strict wins from retrieval accompanied a correct
group. Each hit reproduced the supplied-address predictions.
The improvement on strict choices translated to just one net
additional both-first pair for Full.

## Address controls

Displace the scalar by a half rotation within the scored bank
or list. Also rank by the scalar alone. A shortlist already
reflects its query. Only the full-bank scalar-alone test
completely removes the question. All 21 hits in that test came
from Early. Even among its top eight, only four Later cases
contained a hit, versus 120 Early.

| Locator and search | Raw early / later | Key early / later | Raw → Key exact | Raw → Key in top eight | Displaced hits | Scalar-only hits |
|---|---:|---:|---:|---:|---:|---:|
| Hard Full | 87 / 55 | 110 / 53 | 124 → 138 | 289 → 308 | 102 | 21 |
| Hard Group | 72 / 51 | 88 / 51 | 100 → 112 | 210 → 210 | 95 | 102 |
| Base Full | 76 / 51 | 104 / 58 | 115 → 140 | 267 → 305 | 84 | 21 |
| Base Group | 57 / 43 | 76 / 43 | 85 → 96 | 193 → 193 | 70 | 88 |

Base is [F441](../00441-recsa-locate/README.md). As a separate
diagnostic, construct one shared bank of all 384 true mentions,
one per reporting story. Every distractor now also leads to a
later repetition. Require the correct story identity. With the
question, Hard found 149 identities, falling to 136 after the
extra score. Its top-eight count fell from 269 to 258. Base
went from 138 to 140 and from 259 to 254 respectively.
The scalar alone gave the same order for every query, producing
one top hit and eight top-eight hits by construction. Choosing
those bank members uses labels, so this bank never drives the
reader. Together these checks suggest that the extra score can
favor plausible introductions without improving discrimination
among equally legitimate sources.

## Cost, qualification and limitations

The scan made 244,954 comparisons, against 46,203 for Hard Group
and 46,193 for Base Group. Raw and Key use exactly the same search
within a method. For each deployment using the scalar, add a
two-layer 48-ID pass per written key and 979,816 extra bytes for
the bank. Full uses one extra addition per mention, Group 3,072
across all questions. These counts exclude embeddings, tree
construction and the reader. Exact reuse of identical addresses
reduced 2,304 logical story reads to 1,251 distinct ones. Both
edits were still evaluated. No timing advantage is claimed.

The initial CPU count used no model scores. With a stricter
48-position separation, shards 36–39 had 124 possible matched
sets. Shards 42–45 at the 24-position boundary supported 265.
Follow [F325](../00325-subword-suffix/README.md)'s encoding checks
under all four cue and answer combinations. Exclude earlier name
documents and templates from F228, F235, F242, F325 and F413.
Use seed 5281. The reporting panel used 48, 44, 52 and 48 sets
respectively from those four shards. Neither the masked target
key nor the masked query duplicated its corresponding training
or validation view from F441, F520 or F522. No 96-ID recent
context matched F257 training. Fillers and unrelated prefixes
came from F257 training starting at 370M, outside those locator
regions. The frozen language model had access to the training
corpus. Similar templates and shared vocabulary remain possible.

The first preflight found a collision between two fields of the
source manifest before model scoring. After separating them, fresh
selection produced identical hashes for the panel and its rows.
The independent 16 pilot sets gave 14 early and 12 later reader
wins with the true group, and zero with the group 64 positions
away. Original F526 rankings matched. This remains a synthetic
interruption test with known question timing, eight name pairs
and one model start. A better next test should vary the kind of
earlier evidence and measure word probabilities on natural targets.

Run the [Makefile](Makefile) with the listed archives, the F146
cache, original open TinyStories files and a fresh OUT on GPU 0.
Use `make test preflight`, inspect and admit, then `make run verify`.
Fresh replay matched pilot predictions, all embeddings, ranks and
live predictions exactly. The CPU audit checked source documents,
edits, training exposure, rankings, matched counts, reused reads
and decisions. Both development test suites passed.
