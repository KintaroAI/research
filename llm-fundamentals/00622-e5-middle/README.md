# F622 · What if only the middle decision uses learned scores?

[Inspect the 470 questions](/home/user/data/research/llm-fundamentals/exp_00622/001_middle/index.html) · [Plan](../tasks/00610-e5-middle.md) · [F621 comparison](../00621-e5-repair/README.md) · [Results and traces](/home/user/data/research/llm-fundamentals/exp_00622/001_middle/)

**Changing the last pair scores recovered six of the seven targeted
misses.** It also gave up three of the hybrid's five gains. Complete
conversation retrieval reached 387/470, up four from the hybrid
and one below averaging. Both paired intervals include zero. Keep
averaging as the reference.

**On held-out articles the learned middle decision helped.** It
gained 118 questions over averaging. Using learned scores at the
pair decision too gained a further 67. The best choice depends on
the task. No learned variant has cleared our conversation target.

Verified 1 January 2027 · Tag `exp/00622`. One frozen checkpoint.
No training, answer generation or closed exam. The experiment met
the comparison budget and article criterion and missed the primary
target of 390 complete conversation returns.

## Isolating one decision

Search starts with groups of eight, selects groups of four and
then pairs. The last step ranks the original windows by E5 score.

| Method | Groups of eight | Groups of four | Pairs |
|---|---|---|---|
| A · averaging | Mean | Mean | Mean |
| H · F621 hybrid | Mean | Transformer | Transformer |
| P · middle only | Mean | Transformer | Mean |

**The scores for choosing pairs are separate from the representations
used to construct the groups of four.** Both H and P run the same
frozen [F619 Transformer](../00619-e5-routing/README.md) on the leaves
and again on its learned pairs. P uses the resulting quartet vectors
unchanged. For the last decision P uses a second set of pair vectors
from A. Its pair vectors match A exactly, including float64 precision.
All three top levels use [F618](../00618-e5-octets/README.md) recursive
normalized sums of original windows. We charge both builds in H and P.

H and P selected identical groups of eight and four on every open
query and all 8,439 article questions. Yet changing the pair scores
changed the selected windows on 377 of 500 conversation requests.
It changed the order or membership of the returned sessions on
185 requests and changed the set of sessions on 161. Only 12 of
the 470 supported questions changed complete retrieval.

## Conversation memory

LongMemEval S counts a success when the first four distinct returns
include **all** required sessions. The 14 questions needing more
than four stay in the denominator. All 30 requests without support
still returned evidence. Every request contributes to work.

| Method | All /470 | One /170 | Several /300 | Any /470 | Comparisons /500 requests |
|---|---:|---:|---:|---:|---:|
| A | **388** | 159 | 229 | 454 | 119,168 |
| H | 383 | 158 | 225 | 454 | 119,141 |
| P | 387 | 159 | 228 | **455** | 119,149 |

| P compared with | Gained | Lost | Net questions [95%] | Paired sign p |
|---|---:|---:|---:|---:|
| A | 3 | 4 | −1 [−6, +4] | 1.000 |
| H | 8 | 4 | +4 [−3, +11] | .388 |

The one-question difference from A comes from two-session questions.
A, H and P retrieved all evidence for 201, 198 and 200 of 229
respectively. On three-session questions all got 24/39. On four
sessions they got 4, 3 and 4 of 18. Both intervals above use 20,000
paired question resamples with seed 617. They exclude seed variation,
repeated use of the open panel and multiple comparisons.

### Where did previous successes go?

| What happened in F621 | Cases | P completed | P missed |
|---|---:|---:|---:|
| A succeeded and H missed | 10 | 7 | 3 |
| H succeeded and A missed | 5 | 2 | 3 |
| Both succeeded | 378 | 377 | 1 |
| Both missed | 77 | 1 | 76 |

The **seven targeted cases** form a subset of the first row. At
quartet selection H still had A's strongest visited passage for
each required session. At pair selection it dropped at least one.
P kept all those passages on five of seven and got the right
sessions on six. A different passage can bring back the same
session. This subset motivated the test. Recovery here alone
cannot establish a general improvement.

Three examples from the [case explorer](/home/user/data/research/llm-fundamentals/exp_00622/001_middle/index.html)
show why the other questions matter. Numbers are session addresses
within each history.

* **Recovered** · `gpt4_15e38248` needs 7, 28, 33 and 43. H dropped
  session 7 when choosing pairs and returned 23 instead. P restored
  7 and matched A's full ranking.
* **Still missing** · `c8090214` needs 15 and 28. H and P both
  dropped 28 at pair selection. Even with identical pair scores
  to A, P had a different pool of eligible pairs.
* **New loss** · `gpt4_0a05b494` needs 8 and 37. Both controls kept
  37, through different selections. Combining H's quartets and
  A's pair scores dropped 37.

### What survived each cut?

| Method | Every session after top → middle → pair selection | Strongest window of each session at the same cuts | Final four |
|---|---|---|---:|
| A | 470 → 460 → 414 | 392 → 325 → 267 | 388 |
| H | 470 → 461 → 412 | 392 → 342 → 271 | 383 |
| P | 470 → 461 → 411 | 392 → 342 → 276 | 387 |

Here the strongest window is the maximum over the **entire** session.
The previous targeted subset uses the best window A actually visited.
P kept more full-history maxima but represented every required session
in three fewer cases than A after the last selection. Of 77 shared
misses, P lost a session in nine at quartet selection and 45 at
pair selection. Another 22 failed in final ranking. Only one succeeded.
These losses include requests that could never fit in four results.

## Held-out articles

We kept the F619 split, 44 reserved SQuAD articles, 2,654 original
windows and three fixed archives of 1,024 windows including wraparound
distractors. Each question has one annotated answer window. Every
route costs 128 + 64 + 32 + 16 = 240 comparisons. The full scan
found 8,154 answer windows among its top four.

| Method | Answer retained after top → middle → pairs | Final four /8,439 | First choice correct |
|---|---|---:|---:|
| A | 8,167 → 7,909 → 7,770 | 7,703 | 6,930 |
| H | 8,167 → 8,086 → 7,986 | **7,888** | 7,048 |
| P | 8,167 → 8,086 → 7,893 | 7,821 | 7,017 |

| P compared with | Gained | Lost | Net questions | Change in percentage points [95%] |
|---|---:|---:|---:|---:|
| A | 134 | 16 | +118 | +1.40 [+1.03, +1.78] |
| H | 21 | 88 | −67 | −0.79 [−1.09, −0.50] |

On 125 of P's 134 gains against A, A had already lost the target
at the middle decision. On 84 of P's 88 losses against H, P dropped
the target at the last pair decision. P kept 131 of the hybrid's
217 previous gains and recovered 18 of its 32 losses. Among the
controls' agreements P lost two and gained three. Both selection
stages contribute on this task.

Intervals use 20,000 paired resamples by article with seed 619.
The same archives and shared distractors limit independence.
The Transformer trained on separate articles in this domain.
Conversation histories have many windows per session and can
require several sessions. This comparison cannot identify which
domain difference explains the change in behavior.

## Cost and other open tests

| Method | Cached lookup p50 / p95 ms | Mean summaries / total build ms | Summary MiB | Mean returned bytes | Under four records /500 |
|---|---:|---:|---:|---:|---:|
| A | .321 / .559 | 1.85 / 42.29 | 4.06 | 51,033 | 19 |
| H | .310 / .543 | 14.75 / 55.19 | 2.59 | 51,389 | 12 |
| P | .304 / .534 | 14.79 / 55.23 | 4.06 | 51,334 | 22 |

Each method pays a mean 1.24 ms for visible history preparation and
39.19 ms for similarity ordering. Original vectors take another
2.95 MiB per history. Summary sizes exclude model weights, temporary
arrays, text and ordering. P uses double precision for the retained
pairs as in A, while H stores them in single precision. P's eight
extra comparisons over H came from scoring 7,999 original windows
instead of 7,991 across 500 requests, due to partial groups.

One CPU sweep with rotating method order, cached E5 inputs and
separate verification work. Timings exclude embedding and full-table
diagnostics. Small timing differences do not establish a speedup.
All methods still scan the top level, which grows linearly.

| Evidence check | Eligible | A | H | P |
|---|---:|---:|---:|---:|
| MuSiQue | 2,417 | 623 | 634 | 623 |
| LoCoMo+ | 401 | 1 | 1 | 1 |
| NoLiMa fixed prefix, 16 records | 58 | 18 | 18 | 18 |
| NoLiMa fixed prefix, 256 records | 58 | 3 | 6 | 4 |
| NoLiMa fixed, rotated questions across sizes | 116 | 1 | 1 | 1 |
| MQAR exact copy with all evidence | 24 | 21 | 21 | 21 |

The [interactive page](/home/user/data/research/llm-fundamentals/exp_00622/001_middle/index.html)
includes all 25 groups. Only synthetic copy used a reader. LoCoMo+
remains near the floor. Complete retrieval is a prerequisite for a
reader that needs every source, and by itself says little about
the quality of the reader's answer.

## Controls and reproduction

One CPU comparison with the [F615](../00615-e5-short/README.md)
frozen E5-base-v2 embeddings, up to 120 content WordPieces per
window, eight shared within records, F444 similarity order seed
610 and C from seed 619 step 4,096. Build before each new visible
cutoff's query. Open 32 groups of eight, keep 16 groups of four,
choose eight pairs and rank up to 16 original windows. Earliest
original position resolves ties. Each session's best visited
window determines rank. No supervision enters the search.

All 24 [qualification checks](../tasks/00610-e5-middle.json) passed.
We pinned the reference and split, required exact counts in all
subgroups, checked tied and incomplete groups at 27 lengths and
verified a flat opening and prior rankings on four histories,
including a lone window. Damaging a planted pair removed its target.
The check rejected a changed quartet vector. The open suite verified
six input files and 3,434 public cases with gold and damaged controls.

All 10,911 open rankings across 3,637 requests and 25,317 article
rankings passed independent replay. A and H reproduced F621's results
and search work. We checked whole selection sets against full-table
sorting with parent constraints, every pair matrix against A for P,
every earlier choice against H, and all 17 article control arrays.
The checks share the frozen forward passes and similarity ordering.
The audit recomputes eligibility and intervals. All five browser
widths from 320 to 1,200 pixels passed with the real results.

[Reproduction instructions](../../MEMORY_EVAL.md#isolate-the-final-pair-selection) · [Makefile](Makefile) · [Builders](../dev/e5_memory/middle.py) · [Gate](../dev/e5_memory/middle_gate.py) · [Tests](../dev/e5_memory/test_middle.py) · [Open](../dev/e5_memory/middle_open.py) · [Shared evaluator](../dev/e5_memory/trial_open.py) · [Search](../dev/e5_memory/routing.py) · [Articles](../dev/e5_memory/middle_transfer.py) · [Audit](../dev/e5_memory/middle_audit.py) · [Overlap](../dev/e5_memory/middle_overlap.py) · [Page](page.py)

Use the archived F615 vectors, F619 test data and checkpoint,
exact F621 reference traces and F611 open sources. The recorded
run used local copies of the pinned vectors and test matrices
through `SHORT` and `WORK`. The two evaluation targets ran in
parallel after admission. For a sequential replay from the root use

```bash
make -C llm-fundamentals/00622-e5-middle all OUT="$(mktemp -d)"
./lab status middle622
```

Plan `b5293451`, implementation `cb7ad7fc`, diagnostics `2be57c6e`.
[Artifacts](/home/user/data/research/llm-fundamentals/exp_00622/001_middle/)
include the qualification, open and article rankings, checks,
`audit.json`, `changes.json` and `overlap.json`. The last file
uses A, H, P in that order, with a dash for a miss. Its outcome
patterns exclude unsupported requests. Counts of changed selections
include them. [Logs](/home/user/data/research/llm-fundamentals/exp_00622/logs/).

## Next test

Give averaging the same extra budget in two places separately.
Open 40 groups of eight instead of 32, or open 16 pairs instead
of eight. Both increase the ceiling by 16 comparisons per request,
to 127,185 across these histories. Keep the final four sessions
and trace all gains and losses. F618 saw early loss of strong
windows. Here A lost coverage of a required session on 46 questions
between the quartet and pair decisions. Widening the search may
also admit strong distractors. This is an untested proposal.
