# F400 · Following an edited name by reading two earlier records

**Negative on the 20% target.** [Plan](../tasks/00388-subword-backtrack.md)
· [Gates](../tasks/00388-subword-backtrack.json)
· [Inference](../dev/subword_backtrack.py) · [Decisions](../dev/backtrack_probe.py)
· [Tests](../dev/test_subword_backtrack.py) · [CPU audit](../dev/audit400.py)
· Source `a0d79ed1` · [Verified scores](/home/user/data/research/llm-fundamentals/exp_00400/001_backtrack/verified.json)

**Looking behind the selected passage raised strict paired wins from
10 to 53 out of 384.** The increase was real on this sample, but
13.80% missed the target. Simply preserving an extra 64 recent
subwords got 116 wins, all on the closest names. The longer walk
kept six of those 116. It gained 46 distant wins and one nearby
win while losing 110 nearby wins.

**Report correction in `exp/00400-r1`.** The initial comparison
assumed all seven nearby wins overlapped with Recent. Row 63
was new. Recounting the paired responses changed the overlap,
leaving all totals, scores, intervals and decisions unchanged.

## What the reader could see

Use [F325](../00325-subword-suffix/README.md)'s matched versions of
384 stories. One earlier name differs. A win requires changing the
preferred next name correctly in both versions. Each story contributes
three 64-subword records at consecutive times among 24,576 stored
records. We permuted addresses separately from chronology. All writes
precede the 96-subword query. Distance bands put the edited name in
the closest, middle or oldest of its three records, 128 pairs each.

Freeze [F386](../00386-subword-confirm/README.md)'s learned search
(Tree), rare-word index (Rare), and two-candidate ranking.
Keep the winner and decision fixed across the edit, switching only
the spelling in retrieved text. Read the winner alone (Anchor), or
prepend two preceding records (Walk). Compare with unrelated fillers
of the same length and with those predecessors in reverse order.
No story boundary, edit location or candidate name is supplied to
search or selection. There were no padding reads.

[Soft](../00392-subword-donor/README.md) gives 75% probability
weight to the retrieved view if accepted and 6.25% otherwise. The
other view uses only the shared suffix. Hard chooses one. Force
always uses the retrieved view. The target is a single next
subword so no probability update can precede it.

## What changed

| Search and read | Saw cue | Force | Hard | Soft | Soft near / middle / far | Soft with live routing |
|---|---:|---:|---:|---:|---|---:|
| Tree Anchor | 15 | 11 | 10 | 10 | 7 / 3 / 0 | 11 |
| Tree Walk | 105 | 73 | 57 | 53 | 7 / 24 / 22 | 57 |
| Tree Unrelated | 15 | 10 | 9 | 8 | 5 / 3 / 0 | 9 |
| Tree Reverse | 105 | 74 | 59 | 51 | 6 / 17 / 28 | 55 |
| Rare Anchor | 15 | 12 | 8 | 9 | 6 / 2 / 1 | 10 |
| Rare Walk | 101 | 67 | 47 | 42 | 5 / 24 / 13 | 44 |
| Rare Unrelated | 15 | 11 | 7 | 7 | 4 / 2 / 1 | 8 |
| Rare Reverse | 101 | 69 | 47 | 40 | 4 / 15 / 21 | 41 |

Tree selected the latest, middle and oldest record of the right
story 81, 24 and 2 times. Rare did so 77, 20 and 5 times.
Tree checked the actual edited record among the two candidates
21 times, Rare 18. Tree accepted 91 winners and Rare 79.

| Paired difference in Soft wins, percentage points | Tree | Rare |
|---|---:|---:|
| Walk minus Anchor | +11.20 [8.07, 14.32] | +8.59 [5.73, 11.46] |
| Walk minus Unrelated | +11.72 [8.59, 14.84] | +9.11 [6.25, 11.98] |
| Walk minus Reverse | +0.52 [−1.56, 2.60] | +0.52 [−1.82, 2.86] |

Intervals use 5,000 paired resamples within distance bands. Tree
Walk minus Rare Walk was +2.86 points [−0.78, 6.51]. The data
support finding the clue by proximity. They leave the value of
correct predecessor order and the choice of index unresolved.

Live routing rebuilds the entire index with all 384 edits reversed.
The chosen time changed for 143 Tree queries and two Rare queries.
The live counts can therefore include effects of other stories
or of a different partition. Only the fixed route isolates a name
change. The frozen reader reproduced all F325 name scores. Suffix
won 0, Recent 116, Full 296 and a supplied cue address 329. These
are different access budgets. The next test should protect recent
text before spending additional reads on older material.

## Reproduce

Use the verified F257, F258, F325, F370, F376, F386 and F392 data.
Set `OUT` to a fresh directory and run `make test preflight`, then
`make run verify` after admission. Verification rebuilds both
indexes, repeats inference and runs the separate CPU recount. The
audit checks fixed and live pairs, paths, probabilities, confidence
intervals and decisions. This test uses exact stored text, one
reader and a balanced open panel. It estimates neither natural
mention frequency nor average language modeling quality.
