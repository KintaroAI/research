# c/00046 · When do different groupings matter?

**Complete · 2026-12-27** · Source `c/00046` (`57a14260`) · [Plan](../tasks/00037-split-effects.md) · [Experiment](../dev/split_effects.py) · [Frozen parser](../dev/piece_parser.py) · [Reproduce](Makefile)

**Both readings always executed the same moves.** Differences appeared
when we asked the learner to replace numbered groups. Taking the
strongest split (Best) fixed **922 edits on 36 fresh strings** on
seed 1 and broke none. On seed 0 averaging over splits (Mean) already
solved every edit. The planned test required a gain on both seeds, so
the case for switching the default remains inconclusive.

[Interactive comparison](/home/user/data/research/column/exp_00046/001_effects/comparison.html) · [Coverage](/home/user/data/research/column/exp_00046/coverage.log) · [Scores](/home/user/data/research/column/exp_00046/001_effects/summary.json) · [Recorded choices](/home/user/data/research/column/exp_00046/001_effects/evidence.json) · [Verification](/home/user/data/research/column/exp_00046/verify.log)

## One example with two valid readings

The viewer opens on fresh string 1,106 from seed 1. A rotates the
6×6 board 90° clockwise and B mirrors it left to right. Both readings
expand to `BABAABAABAAAAAB`. The bracketed groups are 4 and 5.

| Reading | Groups | Moves that a replacement removes |
|---|---|---|
| Generator and Best | `BA BA AB [AAB AAA] AAB` | 7–12 |
| Mean | `BAB AAB AAB [AAA AAB]` | 10–15 |

- **Leave the sequence alone.** Both give the same reflection.
- **Replace groups 4–5 with B** (cue 2). They remove different
  intervals and still produce the same board for every starting point.
- **Change just the replacement to A** (cue 5). Best gives a half
  turn. Mean leaves the board unchanged.
- **Request groups 5–6.** Only the six-group reading can address them.

This is a property of the interface. A request by group number assumes
a shared way of counting. The original generator uses `AB`, `BA`, `AAA`
and `AAB`. None begins with another, so only one split is possible
under that dictionary. The learner can also use `BAB` and seven other
spellings outside the dictionary. It can represent the moves equally
well with a different set of boundaries.

## Frozen comparison

We froze [C44](../00044-variable-count/README.md) Infer after 1,278
trials on each of two seeds, keeping all six learned operations and
tile maps. Both rules see only a complete raw string with its endpoints.
Both use the same spelling probabilities normalized separately for
two- and three-move pieces. For every possible group count from five
to seven we compute the product of those probabilities for each legal
split. The only change is how the count wins.

- **Mean** uses C44's average product over possible length patterns.
- **Best** uses the largest individual product at each count.

Both keep the highest scoring split within the winning count. They
share the same search, tie draws and frozen weights. Decisions use
exact arithmetic. The viewer scales each row to 100% for comparison.
Best's scores are relative strengths, without a probability interpretation.

Only after the choice does the evaluator supply the starting group
and width. We tried every valid start in the generator's split for
each combination of a quarter turn, reflection or half turn and a
width of two or three. The learner inserts its frozen operation at
that address in its own reading. We compare the resulting permutations
of **all 36 positions**. Any equivalent map passes. We distinguish
same raw endpoints, different endpoints with the same effect, a
different effect and a missing interval. Missing requests stay in
the denominator. We also check the unedited board and each learned
operation separately.

## Fresh evidence

We enumerated all 3,456 possible original strings and excluded every
string used in training or evaluation for **either** C44 seed or in
[C45](../00045-matched-moves/README.md). This left the same 1,161
strings for both frozen learners. The table counts every request
once per seed. No untouched five-group string remained at length 15.

| Moves / groups | Possible | Fresh | Edits per seed | Mean successful, seed 0 | Mean successful, seed 1 | Best successful, each seed |
|---|---:|---:|---:|---:|---:|---:|
| 14 / 5 | 160 | 6 | 126 | 126 | 126 | 126 |
| 14 / 6 | 960 | 144 | 3,888 | 3,888 | 3,888 | 3,888 |
| 14 / 7 | 128 | 4 | 132 | 132 | 132 | 132 |
| 15 / 5 | 32 | 0 | 0 | — | — | — |
| 15 / 6 | 1,280 | 753 | 20,331 | 20,331 | 19,409 | 20,331 |
| 15 / 7 | 896 | 254 | 8,382 | 8,382 | 8,382 | 8,382 |
| **Total** | **3,456** | **1,161** | **32,859** | **32,859** | **31,937** | **32,859** |

Seed 1 improved from **97.19% to 100%** of edits. With Mean, 1,125
strings passed every request. With Best, all 1,161 did. Both rules
passed every request on seed 0. The same numbers hold for matching
the generator's count and all boundaries. Each string has many edits,
so the 922 gains represent 36 changed decisions.

All 36 differences were six-group sequences read as five triples by
Mean. Among their 972 requested edits, **50 still worked**. In 24
the two readings removed the same moves at the same offsets. Another
26 worked despite different offsets. Of the 922 misses, 706 produced
different maps and 216 addressed unavailable groups. No fresh string
lost a previously successful edit with Best.

## Earlier examples and the rest of the domain

We reproduced every archived Mean decision and button. Keeping the
original requested positions, including repeated C44 probes, gives
the following diagnostic across both seeds.

| Earlier requests | Mean successful | Best successful | Gains | Losses |
|---|---:|---:|---:|---:|
| C44 probes | 2,294/2,304 | 2,304/2,304 | 10 | 0 |
| C45 matched strings | 50,442/50,508 | 50,508/50,508 | 66 | 0 |

Best recovered all five splits that prompted the experiment. These
changes explain all 76 gains on archived requests. They overlap the
census below. The census tests **every** valid start, whereas the
archived C44 probes tested one start per cue.

| Exposure in this seed | Seed 0 strings | Mean successful, seed 0 | Seed 1 strings | Mean successful, seed 1 | Best gains, seed 1 |
|---|---:|---:|---:|---:|---:|
| Fresh for both | 1,161 | 32,859/32,859 | 1,161 | 31,937/32,859 | 922 |
| Seen only by other seed | 319 | 9,039/9,039 | 703 | 19,249/19,449 | 200 |
| C45 | 1,043 | 30,123/30,123 | 681 | 20,319/20,385 | 66 |
| C44 probes, including training overlap | 174 | 4,734/4,734 | 170 | 4,620/4,662 | 42 |
| Remaining C44 training | 759 | 21,549/21,549 | 741 | 20,804/20,949 | 145 |
| **All strings** | **3,456** | **98,304/98,304** | **3,456** | **96,929/98,304** | **1,375** |

Across this finite domain Best recovered every original split and
solved every request on both seeds. All differences were on seed 1,
where Mean recovered 3,401/3,456 splits and all edits on those same
3,401 strings. After removing identical outer groups, the familiar
`BA BA AB` versus `BAB AAB` difference accounted for 12/36 fresh
disagreements and 24/55 overall. We found eight patterns overall.
They all involved six groups competing against five. At 15 moves the
six-group score averages over 20 possible length patterns, while
five triples have only one. A single strong split can lose under
averaging. Choosing the maximum might instead favor counts with
more chances to win. No such regression appeared here.

## Verification and next test

Use `make test verify` here against the archive, or
`make run verify OUT=/tmp/c46-fresh` with a new destination and the
original C44 and C45 archives in `~/data/research/column/`. CPU Python
3.12.3. All 24 targeted tests passed. The [independent verifier](../dev/verify_split_effects.py)
scanned all binary strings of both lengths, enumerated every legal
split with rational products, checked exclusions and executed
primitive moves by grid coordinates. A [repeat](/home/user/data/research/column/exp_00046/repeat.log)
matched both JSON files, viewer and checksums byte for byte.
[Chromium checks](/home/user/data/research/column/exp_00046/browser.log)
covered three widths and reproduced all 393,216 edit classifications
across both seeds and both rules. The closed exam remained sealed.

**Next proposal.** Allow `BAB` in the generator too. Give the same
raw moves two equally frequent underlying groupings and compare their
edited outcomes. For edits where they disagree, a learner seeing the
moves alone cannot always choose correctly. Measure that limit before
testing whether a preceding context signal helps. Score equivalent
outcomes together. The current test cannot establish how to resolve
genuine ambiguity because its generator allows only one reading.
