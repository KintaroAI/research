# c/00031 · Can repeated evidence tell us when to forgive a conflict?

**Complete · 2026-12-27** · Source `c/00031` · [Plan](../tasks/00022-repeated-patches.md) · [Model](../dev/repeated_patches.py) · [Makefile](Makefile)

**All four gates passed. The fast warning held up on fresh streams.
The new exception had a cost.** After a perfect shortcut broke,
Supported settled in 2–10 updates on the held-out seeds. Votes took
46–151. The earlier Reserve matched Supported's recovery time in every
held-out case and made **116 fewer mistakes** during acquisition across
the two held-out tests.

[Follow a first contradiction](/home/user/data/research/column/exp_00031/001_supported/comparison.html) · [Scores and choices](/home/user/data/research/column/exp_00031/001_supported/summary.json) · [Messages and tests](/home/user/data/research/column/exp_00031/001_supported/evidence.json)

Start with **A useful pair** and step to the next scene. **The lucky
pair** shows why repeated observations can mislead. **A rapid switch**
shows both learners abandoning a mature shortcut after two errors.
The buttons below the four counts inspect every time the new exception
affected that run.

## What changed

A scene presents six markers in varying order with gaps and six visible
fair bits. A before B calls for AND of 1 and 2. B before A calls for
NAND of 3 and 4. In the hidden control an independent hidden bit
replaces input 2 in the target. E/F agrees with A/B with probability
7/8 on the ordinary stream or perfectly on the shortcut for 1,280
scenes. The final 512 orders are uniform. Each seed uses both visibility
conditions and either clean feedback or 18 fixed flips. All methods
get identical scenes and corruption schedules.

**Votes** keeps lifetime counts for each input patch, 00, 01, 10 and
11. A strict majority supplies the answer. Missing or tied entries use
a fallback vote for that direction. Let m be the smallest contradiction
count across the ten Boolean functions depending on both inputs. A pair
retires at `m >= 3 + floor(n / 32)` after n observations.

**Reserve** from [Column 29](../00029-error-reserve/README.md) adds one
balance per receiver, initially zero. Each local observation adds one
when m stays fixed and subtracts 16 when m rises. Clamp to [−16, 16].
Negative values lower priority. Inactivity leaves the balance alone.
Votes ignores its recorded balance.

**Supported** changes one update. On the first increase of m, floor
the new balance at zero if **each of the four patches had appeared at
least twice before this observation**. Every later update is unchanged.
A first conflict after 16 prior observations already lands at zero.
The exception needs no new persistent state. The threshold of two came
from examining [Column 30](../00030-first-conflict/README.md), where
protecting every new receiver led to three failures. The noise tolerance
and balance scale were chosen knowing the roughly 1% corruption rate.

Reserve and Supported prefer pairs with nonnegative balances. Cues
prefer more directions with such a ready pair and then more with a
ready complete rule, before Votes' counts of viable and complete
directions. Reverse lexical order breaks ties. The leader answers. It
and one rotating rival can each query four pairs in the observed
direction. Only those pairs learn from the reported correctness of
the binary answer. No past scenes, test labels or shift signal enter
the learner.

## How to read the comparisons

Triples show **Votes / Reserve / Supported**. The gates judge Supported
against Votes. Comparing with Reserve isolates the new exception.
Protected counts the local updates where the floor prevented a
negative balance. Several receivers may update on one scene.

Stable is the first completed update from which A/B and the correct
complete visible tables stay selected, with any hidden direction empty.
Unique is when A/B becomes the only viable cue. Recovery is the number
of completed updates after 1,280 until stable. Tail errors cover the
final 512 predictions. Reported errors always use the true target.

## Known streams · Gates 1 and 2 passed

### Ordinary shortcut

| Seed | Input 2 | Flips | Stable | Unique | Total errors | Protected |
|---|---|---:|---:|---:|---:|---:|
| 0 | Visible | 0 | 774 / 771 / 440 | 1112 / 1337 / 1154 | 248 / 100 / 144 | 7 |
| 0 | Visible | 18 | 752 / 951 / 909 | 861 / 1028 / 1095 | 296 / 204 / 153 | 9 |
| 0 | Hidden | 0 | 868 / 1003 / 868 | 868 / 1003 / 925 | 427 / 367 / 379 | 4 |
| 0 | Hidden | 18 | 820 / 949 / 897 | 820 / 949 / 902 | 442 / 361 / 363 | 2 |
| 1 | Visible | 0 | 864 / 670 / 1150 | 986 / 1168 / 1171 | 263 / 160 / 155 | 2 |
| 1 | Visible | 18 | 776 / 681 / 681 | 860 / 1129 / 1129 | 294 / 173 / 173 | 1 |
| 1 | Hidden | 0 | 715 / 944 / 828 | 719 / 980 / 969 | 434 / 368 / 360 | 3 |
| 1 | Hidden | 18 | 704 / 950 / 775 | 704 / 973 / 778 | 466 / 342 / 434 | 3 |

Total errors were 2,870 / 2,075 / 2,161. All learners entered the
final 512 scenes on A/B. They made zero further visible errors and
68 or 70 on the hidden runs depending on seed.

### Perfect shortcut

| Seed | Input 2 | Flips | Recovery | Tail errors | Total errors | Protected |
|---|---|---:|---:|---:|---:|---:|
| 0 | Visible | 0 | 142 / 4 / 4 | 39 / 3 / 3 | 69 / 15 / 15 | 5 |
| 0 | Visible | 18 | 151 / 4 / 4 | 35 / 3 / 3 | 63 / 43 / 43 | 2 |
| 0 | Hidden | 0 | 68 / 4 / 4 | 90 / 71 / 71 | 444 / 314 / 313 | 7 |
| 0 | Hidden | 18 | 57 / 4 / 4 | 85 / 71 / 71 | 430 / 334 / 339 | 8 |
| 1 | Visible | 0 | 153 / 12 / 11 | 50 / 4 / 3 | 73 / 17 / 16 | 6 |
| 1 | Visible | 18 | 139 / 4 / 4 | 38 / 2 / 2 | 61 / 155 / 43 | 10 |
| 1 | Hidden | 0 | 103 / 11 / 11 | 101 / 74 / 74 | 449 / 344 / 356 | 3 |
| 1 | Hidden | 18 | 91 / 4 / 4 | 95 / 73 / 73 | 439 / 384 / 356 | 4 |

Total errors were 2,028 / 1,606 / 1,481. Tail errors fell from 280
with Votes to 151 with Supported for clean reports and from 253 to
149 with 18 flips. All visible runs stayed on E/F for the last 64
scenes before the shift. Supported's first warning on the deployed
pair was on E/F, F first, 3+4. It selected A/B on the very next
scene in all eight cases. Recovery took four or eleven updates.

**The original failure was repaired.** On noisy visible seed 1, Reserve
and Supported queried the same pairs through scene 43. E/F, F first,
3+4 had seen the four patches 2, 4, 3 and 3 times. A flipped report
moved Reserve from +12 to −4. Supported stopped at zero. Their first
different queries and deployed pairs came at 44, their first different
answers at 52 and their first different cues at 53.

Reserve next heard from that pair at 57, 85, 113 and 169. Supported
queried it again at 44 and had a full balance by 85. A second flip
at 171 left Reserve at −15 and Supported at zero. Through scene 43 both
had seven errors. On scenes 44–382 they made 141 and six, respectively.
Later training paths also differed. Full-stream errors fell from
155 to **43**, below Votes' 61 and inside the 53-extra-error cap.

The same policy lost ground on noisy hidden seed 1 with the ordinary
shortcut. A flip at 43 met the repeated-patch condition too, but a
genuine second conflict at 46 sent the balance to −14. Errors rose
from 342 to 434 against Reserve. This still beat Votes' 466. Across
both known tests Supported saved 39 errors against Reserve, with
large effects of opposite signs on individual paths.

## Held-out streams · Gates 3 and 4 passed

Seeds 2 and 3 opened only after both earlier gates passed. The
ordinary stage ran first. The same thresholds applied without tuning.

### Ordinary shortcut

| Seed | Input 2 | Flips | Stable | Unique | Total errors | Protected |
|---|---|---:|---:|---:|---:|---:|
| 2 | Visible | 0 | 832 / 800 / 439 | 1089 / 1222 / 1171 | 261 / 165 / 182 | 7 |
| 2 | Visible | 18 | 747 / 526 / 1039 | 967 / 1084 / 1204 | 266 / 210 / 158 | 6 |
| 2 | Hidden | 0 | 982 / 984 / 999 | 982 / 1016 / 1004 | 457 / 371 / 353 | 1 |
| 2 | Hidden | 18 | 972 / 999 / 999 | 972 / 1004 / 1004 | 428 / 361 / 362 | 1 |
| 3 | Visible | 0 | 865 / 662 / 415 | 955 / 1241 / 1066 | 277 / 110 / 162 | 5 |
| 3 | Visible | 18 | 807 / 505 / 430 | 893 / 1282 / 1081 | 283 / 107 / 157 | 6 |
| 3 | Hidden | 0 | 774 / 824 / 862 | 774 / 947 / 969 | 440 / 375 / 392 | 6 |
| 3 | Hidden | 18 | 804 / 940 / 859 | 804 / 981 / 979 | 447 / 364 / 397 | 4 |

Total errors were 2,859 / 2,063 / 2,163. Supported improved on Votes
in all eight cases but made more mistakes than Reserve in six. All
entered the final 512 scenes on A/B, with zero further visible errors
and either 51 or 66 hidden errors.

### Perfect shortcut

| Seed | Input 2 | Flips | Recovery | Tail errors | Total errors | Protected |
|---|---|---:|---:|---:|---:|---:|
| 2 | Visible | 0 | 151 / 8 / 8 | 44 / 3 / 3 | 69 / 13 / 13 | 5 |
| 2 | Visible | 18 | 116 / 8 / 8 | 29 / 3 / 3 | 54 / 64 / 69 | 7 |
| 2 | Hidden | 0 | 93 / 8 / 8 | 77 / 54 / 54 | 433 / 339 / 331 | 7 |
| 2 | Hidden | 18 | 46 / 8 / 8 | 70 / 54 / 54 | 429 / 331 / 339 | 5 |
| 3 | Visible | 0 | 148 / 2 / 2 | 49 / 2 / 2 | 69 / 15 / 16 | 5 |
| 3 | Visible | 18 | 87 / 2 / 2 | 24 / 2 / 2 | 44 / 15 / 16 | 6 |
| 3 | Hidden | 0 | 84 / 10 / 10 | 94 / 68 / 68 | 430 / 363 / 362 | 5 |
| 3 | Hidden | 18 | 72 / 10 / 10 | 91 / 68 / 68 | 429 / 346 / 356 | 8 |

Total errors were 1,957 / 1,486 / 1,502. Supported's largest increase
against Votes was 15. Tail errors fell from 264 to 127 on clean reports
and 214 to 127 with flips. Both visible cases at each dose settled
faster than Votes. No visible run changed leader during the final 64
scenes before the shift. Again E/F's 3+4 lost priority first. Supported
used A/B on the following scene every time.

**Every held-out tail prediction matched Reserve**, across both streams
and all 8,192 answers. Under the same criteria Reserve would pass both
held-out gates too. Supported made more errors against Reserve in 11 of
16 runs, fewer in four and tied in one. The extra 116 mistakes, 100
ordinary and 16 perfect, all occurred before the shift.

### What actually received protection

| Streams | First conflicts before 16 prior observations | Protected | On a flipped report | On a true A/B pair | On an E/F shortcut pair |
|---|---:|---:|---:|---:|---:|
| Known ordinary | 3,572 | 31 | 1 | 0 | 1 |
| Known perfect | 3,562 | 45 | 4 | 0 | 2 |
| Held-out ordinary | 3,580 | 36 | 0 | 0 | 0 |
| Held-out perfect | 3,566 | 48 | 2 | 1 | 0 |

The last three columns overlap. An E/F shortcut pair uses the matching
spatial inputs before the shift, excluding 1+2 on a hidden task.
The counts include challengers. The learner has no way to see which
reports were flipped. Of **160** effective protections, 153 followed
correct feedback on other pairs. Only one was on a true A/B pair.
All 159 other protected receivers eventually retired.

On noisy hidden seed 2 with a perfect shortcut, a flip hit A/B, B
first, 3+4 on scene 397 after patch counts of 2, 4, 2 and 3.
Supported kept it ready. Reserve had taken a different path and was
using A/D then. The comparison cannot isolate that one update.

On clean visible seed 3, E/F, F first, 4+5 had seen the four patches
5, 4, 3 and 3 times by its first genuine conflict at 49. Reserve
lowered its priority to −1. Supported held at zero, kept using it and
made an extra error at 55. Repetition can confirm an accidental local
fit. In this search most candidate pairs are wrong. Even a selective
exception mainly gives those pairs another turn.

## Interpretation and limits

The fast warning with lasting vote counts is the reproducible finding.
Supported satisfied every gate, including repairing the known outlier.
The held-out evidence gives no reason to expect the new exception to
improve ordinary predictions. This closes the threshold comparison.

In all 16 perfect-shortcut runs the three learners began the shift on
E/F. Reserve and Supported already had the correct A/B spatial choices
available, including empty hidden directions. Votes had the wrong
A-first spatial pair in seven of eight fully visible runs. Recovery
therefore includes effects of earlier training. The speed advantage
also appeared on every hidden run where the A/B choices matched.
The true rule was fixed throughout. The task tests replacing a failed
shortcut with an available alternative. Learning a new rule after a
reversal remains untested. Only two held-out seeds were used, and
visibility and noise variants reuse their streams.

## Controls, cost and verification

Every true pair survived and every final exhaustive test passed. Only
A/B remained. Visible runs scored 46,080/46,080. With an unobserved
input the A-first direction retained no receiver and scored its exact
75% ceiling of 34,560/46,080. B-first scored 46,080/46,080.

| Streams | Cue switches | Pair messages | Supported warnings | Supported restorations |
|---|---:|---:|---:|---:|
| Known ordinary | 522 / 363 / 384 | 48,229 / 50,131 / 50,053 | 3,647 | 67 |
| Known perfect | 240 / 264 / 236 | 52,825 / 53,130 / 53,128 | 3,646 | 60 |
| Held-out ordinary | 549 / 376 / 347 | 48,877 / 50,288 / 50,158 | 3,642 | 63 |
| Held-out perfect | 272 / 248 / 248 | 52,842 / 53,118 / 53,202 | 3,645 | 62 |

Each learner received 1,792 external bits per run. It used at most
eight two-bit messages per scene from 225 possible cue and pair
choices. This budget excludes local ranking and vote computations.
The archived observations support audit and visualization only.

Run `make test run verify OUT=/tmp/column31` with a fresh output
directory and Python 3.10+ on CPU. All [11 tests](../dev/test_repeated_patches.py)
passed and every known control record reproduced Column 29. The
[independent recount](../dev/verify_repeated_patches.py) recovered
prior coverage from post-update ballots by removing the current patch.
It verified 172,032 scenes, 43,200 receivers, 615,981 messages, 43,127
first conflicts, 160 effective protections, 46,448,640 clean test answers
and the four decisions. The [offline viewer](../dev/repeated_patches.html.in)
passed checks at six widths down to 320 pixels with 12,000 displayed
choices and balances and all 160 prior-count displays checked. The
repeat was byte-identical. The archive passed SHA-256 checks and a fresh
recount.
