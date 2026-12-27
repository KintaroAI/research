# c/00030 · Can one early contradiction be absorbed safely?

**Complete · 2026-12-27** · Source `c/00030` · [Plan](../tasks/00021-first-conflict.md) · [Model](../dev/first_conflict.py) · [Makefile](Makefile)

**Giving every new pair a full balance fixed the previous error-limit
failure but increased errors in the other 15 comparisons against
Reserve.** Full passed the ordinary test. After a perfect shortcut it
met the 32-update deadline in seven of eight cases. Two runs also
switched cues too early. The second gate failed and the held-out seeds
stayed closed.

[Explore the four decisions](/home/user/data/research/column/exp_00030/001_full/comparison.html) · [Scores and choices](/home/user/data/research/column/exp_00030/001_full/summary.json) · [Messages and tests](/home/user/data/research/column/exp_00030/001_full/evidence.json)

Start with **A bad bit at 43**. Use **Pair update** with Full selected,
then repeat with Reserve to see the time between observations. **A weak
pair stays** shows what the same protection did on a real mistake.
**A shortcut returns** and **The late challenger** show the failed checks.

## One different initial value

Each scene has six markers in varying order with gaps and six visible
fair bits. When A comes before B, the answer is AND of bits 1 and 2.
Otherwise it is NAND of 3 and 4. A control replaces input 2 in the target
with an independent hidden bit. The order of E/F agrees with A/B with
probability 7/8 on the ordinary stream or always on the perfect stream
for 1,280 scenes. The final 512 orders are uniform. Use seeds 0 and 1
with clean feedback and with 18 fixed flips shared across methods.

Each cue has two directions and 15 pairs of inputs per direction.
**Votes** keeps two lifetime counts per two-bit patch. The strict
majority predicts that patch's answer. Ties and empty patches use the
direction's fallback vote. The receiver retires when every two-input
Boolean function depending on both inputs would contradict at least
`3 + floor(n / 32)` reports out of n observations. Let m be the smallest
such contradiction count over the ten functions.

**Reserve** from [Column 29](../00029-error-reserve/README.md) adds a local
balance initially zero. On each observation add one if m stays constant
and subtract 16 if m increases. Clamp to [−16, 16]. A negative balance
lowers priority. A live pair can still be queried and recover. **Full**
uses the same updates and starts at +16. With identical inputs its
first conflict lands at zero even when fewer than 16 observations came
before it. If the first conflict follows at least 16 observations the
two balances are already identical. Votes ignores the balance.

Reserve and Full prefer pairs at or above zero. Cues compete first by
how many directions have such a pair, then by how many have such a
complete table, then by Votes' original counts of viable and complete
directions. Ties favor reverse lexical order. Each scene the leader
answers and one rotating challenger also gets evidence. The observed
direction of each cue can ask up to four pairs for their patches. A
single bit reporting whether the deployed prediction was correct supplies
the binary learning target. No stored scenes or test labels enter training.

## Gate 1 · Ordinary shortcut passed

Triples show **Votes / Reserve / Full**. The gate judges Full against
Votes. Reserve isolates the starting balance. Stable is the first
completed update from which A/B and the correct complete visible rules
stay selected with any hidden direction empty. Unique is the first
update with only A/B still viable.

| Seed | Input 2 | Flips | Stable | Unique | Total errors |
|---|---|---:|---:|---:|---:|
| 0 | Visible | 0 | 774 / 771 / 688 | 1112 / 1337 / 1060 | 248 / 100 / 200 |
| 0 | Visible | 18 | 752 / 951 / 752 | 861 / 1028 / 918 | 296 / 204 / 235 |
| 0 | Hidden | 0 | 868 / 1003 / 814 | 868 / 1003 / 814 | 427 / 367 / 406 |
| 0 | Hidden | 18 | 820 / 949 / 783 | 820 / 949 / 783 | 442 / 361 / 408 |
| 1 | Visible | 0 | 864 / 670 / 819 | 986 / 1168 / 1159 | 263 / 160 / 235 |
| 1 | Visible | 18 | 776 / 681 / 705 | 860 / 1129 / 863 | 294 / 173 / 237 |
| 1 | Hidden | 0 | 715 / 944 / 819 | 719 / 980 / 830 | 434 / 368 / 419 |
| 1 | Hidden | 18 | 704 / 950 / 766 | 704 / 973 / 770 | 466 / 342 / 444 |

Full made fewer errors than Votes and more than Reserve on all eight
streams. Total errors were 2,870 / 2,075 / 2,584. Cue switches were
522 / 363 / 528. All began the final 512 scenes on A/B. Every learner
made zero further visible errors and 68 or 70 in the hidden cases.

## Gate 2 · Perfect shortcut failed three checks

Every method started the shift on E/F. Warning, change and A/B are
Full's first warning on the pair answering, first prediction under
another cue and first A/B prediction after the shift. Recovery is the
stable update minus 1,280. Tail errors cover the final 512 predictions.

| Seed | Input 2 | Flips | Warning | Change | A/B | Recovery | Tail errors | Total errors | Full failure |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| 0 | Visible | 0 | 4 | 5 | 5 | 142 / 4 / 14 | 39 / 3 / 6 | 69 / 15 / 27 | — |
| 0 | Visible | 18 | 4 | 5 | 6 | 151 / 4 / 5 | 35 / 3 / 3 | 63 / 43 / 66 | Early switch |
| 0 | Hidden | 0 | 4 | 5 | 5 | 68 / 4 / 4 | 90 / 71 / 71 | 444 / 314 / 360 | — |
| 0 | Hidden | 18 | 4 | 5 | 5 | 57 / 4 / 4 | 85 / 71 / 71 | 430 / 334 / 384 | — |
| 1 | Visible | 0 | 11 | 12 | 14 | 153 / 12 / **87** | 50 / 4 / 8 | 73 / 17 / 29 | Deadline |
| 1 | Visible | 18 | 4 | 5 | 5 | 139 / 4 / 4 | 38 / 2 / 2 | 61 / 155 / **110** | Early switch |
| 1 | Hidden | 0 | 11 | 12 | 12 | 103 / 11 / 11 | 101 / 74 / 74 | 449 / 344 / 390 | — |
| 1 | Hidden | 18 | 4 | 5 | 5 | 91 / 4 / 4 | 95 / 73 / 73 | 439 / 384 / 398 | — |

Total errors were 2,028 / 1,606 / 1,764. Switches were 240 / 264 /
321. Full met the 53-extra-error limit throughout. It saved 121 tail
errors against Votes under clean feedback and 104 under corrupted
feedback over 2,048 predictions per dose. Both visible cases per dose
stabilized faster than Votes. Full made seven more tail errors than
Reserve, all on the clean visible streams.

**Both early switches returned to a still-valid shortcut.** In noisy
visible runs A/B led until an E/F pair returned from −1 to zero. On seed
0 this happened to 3+4 on scene 1,221. On seed 1 it happened to 1+2 on
1,227. The restored cue tied A/B and won on lexical priority. Full
made zero true mistakes during either 64-scene window before the shift.
The stability rule still failed both runs.

**A quick cue change can conceal a slow spatial choice.** In the two
clean visible runs Full had the wrong A/B leaders at the shift. They
were 1+4 and 1+2 on seed 0, 3+6 and 3+4 on seed 1. Full already had the
correct pairs in the noisy visible runs. In the hidden cases it had
the empty A-first bank and 3+4. Reserve had the correct A/B choices
throughout at the shift.

On clean visible seed 1, Full first used A/B at +14. Its A-first pair
moved through 1+6 and 1+4 before selecting 1+2 at +36. At +75 the B/D
challenger's 1+2 pair recovered to zero. B/D tied A/B, took over and
answered ten of its twelve scenes correctly. Stable selection came only
at +87. Even without this detour the spatial choice missed +32.

## What the protection bought

Reserve and Full first queried different pairs at **scene 7** in all
16 comparisons. Under E/F, F first, Reserve used 4+6 while Full kept
5+6. On seed 1 that changed a correct prediction to an error. Full had
just absorbed a contradiction on 5+6 after four earlier observations.
On seed 0 the answers matched despite the different pairs.

In the previous failure on seed 1 with noisy visible inputs and a perfect
shortcut, the flipped bit at 43 hit E/F's 3+4 after 12 earlier observations
in Reserve and 11 in Full. Reserve dropped to −4 and queried the pair
next at 57. Full stayed ready at zero and queried it again at 44. Errors
before the shift fell from 153 to 108 and both made two afterward.
Full ended 49 errors above Votes, within the allowance. The paths had
already diverged before scene 43, so the whole 45-error improvement
cannot be assigned to that observation.

Of Full's **7,138** first contradictions with fewer than 16 prior local
observations, 3,574 were on the ordinary streams and 3,564 on the perfect
ones. Only **one** involved a true A/B pair, 3+4 on the hidden noisy
seed 0 perfect stream. E/F was temporarily useful but had no lasting
relation to the target. Every other receiver received the same protection.

A post hoc count found that just **64** of the 7,138 pairs had already
seen every patch at least twice. The previous failure's E/F pair at
43 met that condition in both learners. The single early A/B case saw
only three distinct patches. Requiring repeated support could therefore
help reject weak fits and could also withhold protection on a real rule.
This idea is untested. To recount, take Full's `first` entries in
`summary.json` with prior count n below 16. In the matching
`evidence.json` ledger, count patch indices `event[1] // 2` over the
first n events only. The counts reaching two for all four patches were
26 on ordinary and 38 on perfect streams.

## Verification and limits

All true visible pairs survived. All final exhaustive checks passed with
A/B as the only remaining cue. Visible runs scored 46,080/46,080. Hidden
A-first had no surviving pair and reached its 75% ceiling, 34,560/46,080.
B-first scored 46,080/46,080. These tests measure recovery from a broken
shortcut while the true rule stays fixed. The same two seeds informed
the design. Performance on other seeds and noise rates remains unknown.

Each run used 1,792 external bits and at most eight two-bit messages per
scene across 225 possible cue and pair choices. Message totals were
48,229 / 50,131 / 48,388 at gate 1 and 52,825 / 53,130 / 53,265 at gate
2. Full recorded 3,590 warnings and 41 restorations at gate 1 and 3,596
and 45 at gate 2. The communication limit excludes local score and
ranking computations.

Run `make test run verify OUT=/tmp/column30` on CPU with Python 3.10+
and a new or empty directory. All [10 tests](../dev/test_first_conflict.py)
passed. All 32 control records reproduced Column 29. The
[independent recount](../dev/verify_first_conflict.py) kept the old
starting balance and applied a floor only on the first conflict. It
verified 86,016 scenes, 21,600 receivers, 305,968 messages, 21,562 first
conflicts, 23,224,320 clean answers and all decisions. The
[offline viewer](../dev/first_conflict.html.in) passed checks at six
widths down to 320 pixels with 6,000 displayed choices and balances
checked against the evidence. The repeat was byte-identical. The
archive passed SHA-256 checks and a fresh recount.
