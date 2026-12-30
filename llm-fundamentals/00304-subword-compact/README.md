# F304 · Use the same 96 bytes for search and reading

**Complete · Passed the joint test, missed the lexical and animal targets**
· [Plan](../tasks/00292-subword-compact.md)
· [Fit](../dev/subword_compact.py) · [Measurements](../dev/compact_probe.py)
· [Tests](../dev/test_subword_compact.py) · [Audit](../dev/audit304.py)
· Source `365e1216` · `exp/00304`
· [Results](/home/user/data/research/llm-fundamentals/exp_00304/001_compact/verified.json)

**One compact record can support a useful search and a partial
read.** Searching by synopsis found the right hard rival in 61.33%
of requests. Opening the selected passage returned 53.74% of the
requested subwords across all forward requests, including zero
for a wrong address. That trails the larger continuous memory.

## Fixed memory, learned search

Freeze [F280 Hybrid](../00280-subword-trits/README.md). At either
length serialize the root as 96 bytes and erase the source and
internal levels. The projection and decoder separately use the
same record. Querying the tree still costs computation.
A 64-ID passage fits in 112 bytes as text. A 16-ID query fits
in only 28. The reader trained with hard roots at length 64.

Repeat [F283](../00283-subword-bridge/README.md)'s projection
fits on these bytes. Use 262,144 [F281](../00281-subword-matched/README.md)
rows and eight passes with 256 alternatives per group.
Only the shared two-layer map learns. Synopsis pairs a passage
with its synopsis, Next with its following text and Shift with
another story's synopsis. Next still uses metadata in sampling.
Raw uses the centered root. QueryFP16 changes only the Synopsis
query back to high precision.

## Search

Use [F278](../00278-subword-expanded/README.md)'s 128 hard and
512 random episodes. Average both directions and split ties.
The pair alternatives are matched on stem overlap. Exact means
the subset also matched on word overlap.

| Search | Random four | Hard four | Hard pair | Exact subset | Uncentered pair | Rotated pair |
|---|---:|---:|---:|---:|---:|---:|
| Raw | 37.23% | 31.25% | 49.80% | 50.60% | 49.80% | 49.71% |
| Shift | 26.83% | 26.37% | 50.10% | 48.95% | 50.49% | 51.37% |
| Next | 60.40% | 42.68% | 54.10% | 52.99% | 54.10% | 46.00% |
| Synopsis | 87.84% | 58.40% | 61.33% | 60.78% | 59.96% | 46.88% |
| QueryFP16 | 89.45% | 58.50% | 60.55% | 60.33% | 61.13% | 47.27% |

Synopsis scored 61.72% forward and 60.94% backward, combined
95% interval [58.01, 64.45]. Its paired advantage in points
was 11.52 [6.45, 16.31] over Raw and 11.23 [6.35, 16.11] over
Shift. Against the 1,024-byte F283 Synopsis fit the difference
was 1.66 [−2.25, 5.37], meeting the five-point tolerance.
Character trigrams reached 61.04%, a difference of just 0.29
[−3.76, 4.20]. No clear lexical win.

## How much detail arrived?

On the hard set, with the correct address given, passage accuracy
was 86.95% versus 1.61% with another record. Only two of 512
passages were fully correct. Query accuracy was 76.68% from
compact records and 95.32% from high precision ones.

With search included, the 53.74% forward result beat 43.48%
from uniform choices with those same reads by 10.26 points
[6.99, 13.40]. It fell 4.40 [0.58, 8.58] short of F283.
Backward joint accuracy was 46.75% versus 38.34% uniform.
Intervals use 5,000 paired episode draws. The compact writer
received additional training before this study.

On [F290](../00290-subword-neighbors/README.md)'s four animal
families Next scored 35.12%, Synopsis 34.82%, and Shift 22.32%.
Next fell to 30.06% without the animal word. Next and Synopsis
both passed the neutral and spread controls but missed 40%.
Correct search with the correct animal restored reached 30.95%
and 30.65% respectively. These are four specific associations.

## Reproduce

Use [these inputs](Makefile). Five tests, replay of the frozen
packets and original rankings, independent CPU recount and both
shared suites passed. The closed exam stayed sealed.

```sh
export OUT=$(mktemp -d) CUDA_VISIBLE_DEVICES=1
make test preflight
```

Check [requirements](../tasks/00292-subword-compact.json), then run

```sh
make run verify
cmp "$OUT/scores.json" "$OUT/verified.json"
```
