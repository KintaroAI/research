# F645 · A second source helps, with little evidence for which one to read

[Inspect individual gains and losses](/home/user/data/research/llm-fundamentals/exp_00645/001_expand/index.html) · [Plan](../tasks/00633-e5-expand.md) · [Campaign](../../MEMORY_SIX_HOURS.md)

**Both extra reads helped. The direct comparison missed its target.**
On questions needing three or four sources, following a new link found
all the evidence for 172 of 1,165. Reading the original runner-up found
166 and stopping after one cue found 143. Only 44 questions received
different sets from the two extra reads. The paired 95% interval for
their difference ranged from −0.09 to +1.12 percentage points.

## What changes between lookups

Start with [F626](../00626-e5-links/README.md) on the same 2,417
MuSiQue-Ans dev questions, each with 17 to 20 supplied paragraphs.
E5 ranks all the paragraphs. **Link** reads the best one's body,
bringing forward paragraphs whose titles appear there and are absent
from the question. Return four addresses. For a second cue compare
two ways to choose one additional body.

* **Follow** reads the highest-ranked paragraph that entered from
  outside the first four. If none entered it reads the E5 runner-up.
* **Parallel** always reads the E5 runner-up. Its name describes the
  independent choice of source. Both policies were timed sequentially.

Reserve the first source, runner-up when present and first promotions.
Replace at most one remaining slot with a fresh title mentioned by the
second source. Keep the same slot, trigger and candidate pool in two
controls per policy. **Shift** moves the selected title halfway around
the list. **Rank** takes the best eligible E5 paragraph regardless of
the mention. The original answer, source labels and official dependency
graph become available to the scorer after freezing the rankings.

## Questions with all supporting paragraphs among four results

| Selection | Two /1,252 | Three /760 | Four /405 | Three or four /1,165 | All /2,417 |
|---|---:|---:|---:|---:|---:|
| Link | 692 | 134 | 9 | 143 | 835 |
| Follow | 705 | 161 | 11 | 172 | 877 |
| Follow with shifted choice | 690 | 129 | 8 | 137 | 827 |
| Follow with rank only | 691 | 135 | 9 | 144 | 835 |
| Parallel | 707 | 154 | 12 | 166 | 873 |
| Parallel with shifted choice | 688 | 129 | 8 | 137 | 825 |
| Parallel with rank only | 689 | 132 | 10 | 142 | 831 |

The primary comparison uses 20,000 paired draws of 1,161 normalized
question clusters, seed 645. Every lower bound for Follow had to
exceed zero, with at least 835 total successes. Only its comparison
with Parallel missed. Parallel also beat both its own controls.

| Primary pair | Gained | Lost | Common | 95% difference in points |
|---|---:|---:|---:|---:|
| Follow vs Link | 36 | 7 | 136 | +1.46 to +3.61 |
| Follow vs Parallel | 9 | 3 | 163 | −0.09 to +1.12 |
| Follow vs its Shift | 36 | 1 | 136 | +2.06 to +4.04 |
| Follow vs its Rank | 30 | 2 | 142 | +1.46 to +3.35 |
| Parallel vs Link | 30 | 7 | 136 | +1.03 to +3.01 |

## What mattered

* **One useful path.** A question about the direction of the flow of
  water by the city of the Minikahda Club led to Minneapolis and then
  the Mississippi River. The official graph supports both links in
  seven of Follow's nine primary gains over Parallel. Those seven
  examples cannot establish a general advantage for chaining.
* **Reused topics.** A [post hoc check](../dev/e5_memory/expand_repeat.py)
  found only four distinct final title pairs among the seven verified
  paths. Six of seven primary losses against Link followed Korean War
  to World War II. Four replaced a different Korean War paragraph.
  Repeated topics across different questions limit the interpretation
  of the question-level intervals.
* **The four slots matter.** The protected slots alone ruled out
  success for 299/405 four-source questions. In that group just 31
  misses allowed a complete repair with the designated replacement.
  The second source named an eligible repair for only three. On the
  full primary group those counts were 265 and 36. Follow captured
  all 36, added 88 required passages, displaced 28, and restored 11
  previously displaced by Link. It completed 89 dependencies and
  broke 17. These limits use labels only for diagnosis.

## Work and verification

Each extra-read policy used 48,320 precomputed E5 window scores,
2,417 first and 2,417 second reads, and 42,084 title checks on each of
the question, first body and second body. Additional bodies cost
1,282,659 bytes for Follow and 1,206,287 for Parallel. Median additional
scan times were 33.1 and 32.4 microseconds respectively, excluding
earlier ranking and preparation. These are CPU measurements on short
supplied lists. Neither end-to-end latency nor open archive scaling
was tested. No answers were generated.

The [gate](../dev/e5_memory/expand_gate.py) passed 18 checks, including
F626 replay, deleting each support, isolated cue and bridge switches in
both orders, and title-free retrieval. The [audit](../dev/e5_memory/expand_audit.py)
independently reconstructed every ranking and all seven paired
intervals from the raw questions, saved vectors and task definitions.
The offline viewer was checked in desktop and mobile Chromium. The
closed exam stayed sealed.

## Reproduce

Use the F612 vectors, F626 outputs and pinned public MuSiQue source.
[Choice](../dev/e5_memory/expand.py) · [Cost](../dev/e5_memory/expand_rank.py)
· [Scoring](../dev/e5_memory/expand_score.py). Outputs and checksums
are in `~/data/research/llm-fundamentals/exp_00645/001_expand/`.

```sh
cd llm-fundamentals/00645-e5-expand
out=$(mktemp -d)
make setup check OUT="$out"
make rank score audit repeated page OUT="$out"
```

A useful next comparison would hold the two body reads fixed and
allow reconsideration of the protected runner-up. Test if a second
paragraph under the same title is worth keeping before replacing it.
Evaluate on a separate pool before recommending changes.
