# F526 · Scoring each passage once retained 21 of the 24 net extra hits

**Primary test passed.** [Plan](../tasks/00514-recsa-keyprior.md)
· [Checks](../tasks/00514-recsa-keyprior.json) · [Training](../dev/recsa_keyscore.py)
· [Ranking](../dev/recsa_priorrank.py) · [Runner](../dev/recsa_keyprior.py)
· [Tests](../dev/test_recsa_keyprior.py) · [CPU audit](../dev/audit526.py)
· Source `dc637ac7` · Tag `exp/00526`
· [Verified scores](/home/user/data/research/llm-fundamentals/exp_00526/001_keyprior/verified.json)

**On the same eight Hard tree proposals, a score computed solely
from the earlier passage raised hits from 126 to 147 of 384.**
[F522](../00522-recsa-rerank/README.md) reached 150 by reading
the question a second time. The static score preserved 143 of
those hits, including 24 of its 30 recoveries. Its net gain of
21 [10, 32] retained 87.5% of the 24-hit improvement by count.

A warning about the task came from dropping the original question
score too. **Without any question at all, the scalar picked the
right group in 57 of 384 full banks.** Many true passages have
distinctive openings. The repeated use of this panel cannot tell
us how well that preference transfers.

## The extra field per key

Keep the original [F520](../00520-recsa-mining/README.md) cosine
divided by .07. Key adds one learned scalar to each eligible mention.
Only the scalar can be computed before the question. Omit the
center word and mask detected names in the 24 subwords on each
side. Run two attention layers, average each side separately and
feed the two means to a small scoring head. The question never
enters that network.

Take the frozen Group and Scan lists of eight from Hard or Base.
Full instead adds the scalar to **all** eligible distant mentions
before ranking. All stories count, even when a shortlist misses
the true group. The primary comparison is Hard Group.

| Search | Original | Key | Joint | Scalar alone | Displaced | Simple |
|---|---:|---:|---:|---:|---:|---:|
| Hard Group | 126 | 147 | 150 | 118 | 101 | 131 |
| Hard Scan | 157 | 185 | 192 | 144 | 106 | 172 |
| Hard Full | 157 | 192 | — | 57 | 113 | 174 |
| Base Group | 112 | 125 | 127 | 105 | 66 | 117 |
| Base Scan | 132 | 163 | 164 | 131 | 87 | 150 |
| Base Full | 132 | 177 | — | 57 | 87 | 154 |

Each count requires the chosen mention to share the cue's aligned
eight-subword group. Joint is the archived F522 result. Scalar
alone on shortlists still benefits from the query's first search.
Displaced rotates the scalars by half the list or bank. Simple
uses training means in eight bins described below.

| Key | Exact token | In top eight | Gained / lost vs original | Preserved original | Preserved Joint | Hit and oracle solved |
|---|---:|---:|---:|---:|---:|---:|
| Hard Group | 121 | 199 | 28 / 7 | 119 | 143 | 117 |
| Hard Scan | 158 | 267 | 40 / 12 | 145 | 182 | 150 |
| Hard Full | 161 | 318 | 47 / 12 | 145 | — | 156 |
| Base Group | 102 | 173 | 22 / 9 | 103 | 123 | 99 |
| Base Scan | 141 | 227 | 42 / 11 | 121 | 159 | 133 |
| Base Full | 153 | 315 | 56 / 11 | 121 | — | 143 |

Key trailed Joint by three [−10, 3] on Hard Group and seven
[−14, 0] on Hard Scan. Hard Full gained 35 [20, 50] over the
original scan. The last column intersects hits with [F514](../00514-recsa-confirmage/README.md)
successes under supplied addresses. No new reader answers were
computed. Intervals use 5,000 paired draws of the F522 exchange
pairs, seed 5222. Only the Hard Group criterion was primary.

## Does an introduction explain the gain?

Simple classifies a passage by three yes/no flags. Is there a
double newline in the preceding 24 subwords? Are there other
masked mentions in those 24? In the next 24? Apply the mean
learned scalar over training slots within that bin.

| Break | Before | After | Training slots | Mean scalar | Bank keys | True cues |
|---|---|---|---:|---:|---:|---:|
| No | No | No | 75,243 | .827 | 25,951 | 6 |
| No | No | Yes | 61,598 | −.156 | 35,561 | 10 |
| No | Yes | No | 105,607 | .850 | 43,455 | 4 |
| No | Yes | Yes | 171,626 | −.041 | 100,214 | 14 |
| Yes | No | No | 38,125 | 1.782 | 5,918 | 69 |
| Yes | No | Yes | 20,163 | −.161 | 14,656 | 36 |
| Yes | Yes | No | 29,793 | 1.562 | 6,762 | 196 |
| Yes | Yes | Yes | 22,133 | .374 | 12,613 | 49 |

A recent paragraph break is present for 350/384 true cues and
39,949/245,130 candidates. The extra score tends to favor that
feature and a lack of other detected names immediately afterward.
Simple only raised Hard Group to 131. Key added another 16
[6, 26]. This coarse control does not rule out other shortcuts.
Balance introductions early and later in fresh stories before
treating this as a general memory preference.

## Work and checks

Use F522's exact lists, objectives, schedules, frozen word table
and checkpoint rule. The two-layer model has 467,713 trainable
parameters. Validation cross entropy in nats was 1.394, 1.290,
1.237 and 1.217 at 0, 512, 2,048 and 4,096 steps. The final
checkpoint won, with top-one rising from 63.57% to 65.92%.
Training took about 22 seconds on a shared 3090.

Each write adds a 48-position model pass and one four-byte float.
All 245,130 keys cost 980,520 additional bytes and 2,259,118,080
attention scores across two layers and two heads. F522 required
78,643,200 extra attention scores for 384 questions on one list
type. The static value needs one addition per scored key after
writing. It could save work for repeated queries. With just one
question per bank, computing the entire bank was more expensive.
These counts omit projection, value and other operations.

Run the [Makefile](Makefile) with F146 CACHE, GPU 0, the listed
archives and a fresh OUT. Use `make test preflight`, inspect and
admit, then `make run verify`. Qualification repeated the F522
CPU audit, checked the visibility of both edits, identical initial
loss, frozen embeddings, optimization and candidate permutation.
Fresh replay reproduced every score and rank. The CPU audit
rebuilt the eight bins, all controls, gains and intervals.
Both development test suites passed. One seed, reused stories
and announced questions only. No end-to-end speed claim.
