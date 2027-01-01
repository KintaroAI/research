# F618 · Does a fourth level save work without losing evidence?

[Interactive comparison](/home/user/data/research/llm-fundamentals/exp_00618/001_octets/index.html) · [Plan](../tasks/00606-e5-octets.md) · [F617 three levels](../00617-e5-parents/README.md) · [F615 short windows](../00615-e5-short/README.md) · [F612 original scan](../00612-e5-retrieval/README.md) · [Logs](/home/user/data/research/llm-fundamentals/exp_00618/001_octets/)

**The fourth level saved comparisons and missed the quality target by two questions.**
On LongMemEval S it found every required session for 388/470 questions
with 119,168 comparisons. We set the target at 390 or more with fewer
than 133,692 comparisons. Each of the 500 requests used fewer comparisons
than either reference. The original flat scan still answered the lookup
faster on this CPU. All eight losses relative to three levels involved
questions needing evidence from several sessions.

**Verified 1 January 2027** · Reproduction tag `exp/00618`. Plan `5d22a69d`,
retrieval and controls `1cae3dfc`, replay and analysis `28559c69`.
One open comparison with frozen embeddings. Only the synthetic MQAR
copy test had a reader. No model was trained.

## How the four levels work

1. Start with F615's frozen E5-base-v2 vectors for windows of at most
   120 content WordPieces, with eight shared between neighboring windows.
   Reuse the F444 similarity ordering of the visible prefix, seed 610.
2. Combine adjacent windows into pairs. Normalize their vector sum.
   Repeat this on adjacent pairs to form groups of four, exactly as in
   F617. Combine two such groups into one group of up to eight. All
   sums use float64. Pairs stay float64. The two higher levels store
   float32. A lone child passes through. Both children carry equal
   weight even when the last one covers fewer windows.
3. Compare the query with every summary of eight. Open the best 32,
   select 16 groups of four from their children, then eight pairs.
   Score up to 16 original windows. Ties use the earliest window.
   Return the first four distinct original sessions or all available
   if fewer survive. The question never enters index construction.

The only search change from F617 is the first selection of 32. Fully
opening it gives the same lower search. F612 uses longer windows
(480 tokens, overlap 32) and scans all of them. It is a practical cost
reference. Use F617 to isolate the effect of adding the fourth level.

## LongMemEval S

Count a complete retrieval when the returned addresses include every
labeled session. Any needs one. Of 500 requests, 470 have evidence.
Those include 14 needing more than four sessions, counted as misses.
All three methods returned four records for each of the 30 requests
without evidence. They incur costs and show no ability to abstain here.

| Method | Any /470 | Complete /470 | One /170 | Multiple /300 | Two /229 | Three /39 | Four /18 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Flat, 480 | 455 | 392 | 156 | 236 | 201 | 28 | 7 |
| Three levels, 120 | 452 | 391 | 157 | 234 | 203 | 26 | 5 |
| Four levels, 120 | 454 | 388 | 159 | 229 | 201 | 24 | 4 |

| Four levels compared with | Kept | Gained | Lost | Net | Paired 95% interval | Sign test p |
|---|---:|---:|---:|---:|---:|---:|
| Three levels | 383/391 | 5 | 8 | −3 | −10 to +4 | .581 |
| Original flat scan | 366/392 | 22 | 26 | −4 | −18 to +9 | .665 |

Four levels preserved all 157 previous single-session successes and
added two. For questions requiring multiple sessions, it gained three
and lost eight. Both trees returned fewer than four records on 19
requests each. All 13 changes in success had four distinct returns
from both trees. In total 80 of 500 ranked lists changed, including
71 changes to the set of sessions. Both trees still succeeded on
the same 67 of 72 knowledge updates.

Intervals use 20,000 paired resamples of the 470 question outcomes,
seed 617. The sign test uses discordant pairs. Neither interval excludes
zero or establishes equivalence. The prespecified quality threshold
is a practical decision on these open histories. The archived F615
flat scan at 120 tokens reached 407/470 using 503,731 comparisons. It
remains the strongest complete-retrieval result here.

## A session can survive while its best passage disappears

After each selection, ask whether **every** required session still has
a window in an open branch. Also track the best window F617 actually
scored for each required session. Any tied best window counts. This is
a proxy for the text that caused the old match. Labels identify whole
sessions, so they cannot tell us whether that specific text was needed
to answer the question.

| Cases | After 32 groups of eight | After 16 groups of four | After eight pairs |
|---|---:|---:|---:|
| All 470 questions, every session available | 470 | 460 | 414 |
| 383 wins kept, every session available | 383 | 383 | 383 |
| 383 wins kept, every previous best window available | 371 | 371 | 368 |
| Eight wins lost, every session available | 8 | 7 | 4 |
| Eight wins lost, every previous best window available | 2 | 2 | 2 |

The new cut removed a previous best window on **six of the eight losses**.
Looking only at whole sessions would miss this completely. One question
first lost a required session at the groups of four, three at the pairs
and four in final ranking. In two of those final ranking losses, even the
previous best windows remained. New competing windows can move a
session out of the first four. Conversely, 15 retained successes still
worked with at least one previous best window missing at the end.

## Work and time

| Method | Comparisons | Cached p50 / p95 ms | Mean build ms | Mean returned bytes | Mean array MiB |
|---|---:|---:|---:|---:|---:|
| Original scan | 133,692 | .246 / .277 | .83 | 47,640 | .79 |
| Three levels | 150,117 | .436 / .478 | 50.06 | 51,332 | 6.66 |
| Four levels | 119,168 | .444 / .493 | 50.14 | 51,033 | 7.04 |

The new tree scored 63,185 summaries of eight, 31,986 groups of four,
15,998 pairs and 7,999 original windows. That saved 20.6% of comparisons
against three levels and 10.9% against the original scan. For `n`
visible short windows the bound is `ceil(n/8) + 64 + 32 + 16`. Across
these 500 histories that gives 119,185. Partial groups account for the
17 unused comparisons. Scanning every top group still takes linear
work per query at fixed depth. At 256 windows or fewer the extra level
adds comparisons and prunes nothing.

All three methods ran in fixed order, one CPU thread, once per case.
The query timings include selecting groups, gathering vectors and
ranking. Index construction includes organizing a fresh visible
snapshot. It is particularly expensive for similarity ordering. E5
encoding was cached for all methods. Timings give no end-to-end
speedup. Array sizes count the materialized vectors, ordering and
addresses. For the extra level this is 3,080 bytes per summary,
including the earliest window index. These estimates exclude the
shared cache, source text, temporary arrays and Python objects.

## Other open checks

* At 4,096 single-window records, each fully visible lookup used 624
  comparisons with four levels, 1,072 with three and 4,096 for flat.
  On the three synthetic chain questions the observed medians were
  .492, .649 and 2.617 ms respectively. All three found one complete
  chain. On the two indirect cue questions four levels fell from two
  complete retrievals to one. These tiny groups cannot establish a
  speed or accuracy trend.
* On MuSiQue, the fourth level opened fully on all 2,417 questions.
  The two trees reproduced the same 623 complete hits. The original
  scan got 633. On LoCoMo-Plus Cognitive all three got just 1/401.
* At 256 records both trees recovered 15/58 on host NoLiMa and 3/58
  with the isolated target. The original scan got 18 and 5. At 16
  records both trees got 42 and 18. Rotating isolated questions left
  one hit at 16 and zero at 256 for all three methods.
* Both trees copied 21/24 MQAR answers with evidence, the original
  scan 20/24. All methods recovered 4/4 answerable revisions at the
  4,096-record setting.

## Decision and next test

Keep the three-level mean as the quality reference. For the next
comparison, change only the number of eight-window groups opened,
from 32 to 44. The upper bound becomes `ceil(n/8) + 88 + 32 + 16`,
or 131,185 total on these histories, still below the original scan.
Measure which of the six early best-window losses recover, how many
new losses appear, and the same 390/470 target. This is a proposal.
Opening more groups can change which other windows compete. It gives
no guarantee of recovering a particular session or improving speed.

## Checks and reproduction

* The open suite passed 28 tests, six file checks and 3,434 public
  cases with intact and dropped evidence. Six tree tests covered partial
  groups, equal scores, repeated records, the 256-window cutoff and a
  planted target. Rotating only the top vectors made that target
  disappear at width 32. Opening all 33 groups recovered it.
* Before scoring we matched the cache and input manifests and the query
  vectors. Opening every top group reproduced all 3,637 archived F617
  rankings and candidate counts. Its only added comparisons were the
  top scan. The original scan also reproduced F612. Lower arrays were
  checked directly on the first history of each dataset and size.
* Separate CPU replay rebuilt all 10,911 rankings, comparison totals,
  evidence scores and returned bytes. It shares the suite loaders,
  frozen vectors, F444 permutation and flat verifier, then sorts entire
  levels independently to reconstruct which children were available.
  The diagnostic full sorts are outside the timed search. In all 2,601
  queries with at most 256 short windows the new tree matched F617.
  A separate review of raw logs confirmed the primary paired counts
  and timings. Topic tests passed before and after. The closed exam
  stayed sealed.

[Makefile](Makefile) · [Flat reference](../dev/e5_memory/long_scan.py) · [Three levels](../dev/e5_memory/mean_group.py) · [Four levels](../dev/e5_memory/octets.py) · [Combiner](../dev/e5_memory/parents.py) · [Qualification](../dev/e5_memory/octet_check.py) · [Controls](../dev/e5_memory/test_octets.py) · [Replay](../dev/e5_memory/verify_octets.py) · [Analysis](analysis.py) · [Interactive page](page.py)

Use the [open suite](../../MEMORY_EVAL.md#compare-three-and-four-levels)
and archived inputs from F612, F615 and F617. Both caches use
`intfloat/e5-base-v2` revision `f52bf8ec8c7124536f0efb74aca902b2995e5bcd`.
The topic environment used PyTorch 2.10.0+cu128 and NumPy 2.4.2.
Run from the root with a fresh output directory.

```bash
base="$HOME/data/research/llm-fundamentals"
work="$(mktemp -d)"
cp -r "$base/exp_00615/vectors" "$work/short"
cp -r "$base/exp_00612/vectors" "$work/long"
TMPDIR=/dev/shm make -C llm-fundamentals/00618-e5-octets all \
  SHORT="$work/short" LONG="$work/long" OUT="$base/exp_00618/reproduction"
```

We ran the Makefile targets in stages. `qualification.json` records file
hashes and input digests. Each panel has `histories.jsonl`, `queries.jsonl`,
`report.json` and replayed `visited.jsonl`. See `summary.json` for the
paired results, `*_swaps.json` for rotated questions and `index.html`
for an offline comparison with the two archived F615 references.
