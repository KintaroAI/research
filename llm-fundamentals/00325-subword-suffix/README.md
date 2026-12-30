# F325 · Can a remote read pay for its place?

**Complete · Primary negative** · [Plan](../tasks/00313-subword-suffix.md)
· [Cases](../dev/suffix_panel.py)
· [Selectors](../dev/suffix_probe.py)
· [Study](../dev/subword_suffix.py)
· [Tests](../dev/test_subword_suffix.py)
· [Audit](../dev/audit325.py)
· Source `749c35da` · `exp/00325`
· [Results](/home/user/data/research/llm-fundamentals/exp_00325/001_suffix/verified.json)

**Guard followed 108 of 384 name edits, below the recent window's
116.** It lost 13 nearby names and gained five farther away.
It also hurt ordinary prediction, including when the suffix
already contained the entire current story. Full text won 296
and the supplied address won 329. No tested selector improved
on recency at the same reader budget.

## Keep a recent suffix

[F323](../00323-subword-deploy/README.md) lost 0.141 bits per ordinary
target when selecting two remote records before a 32-ID suffix.
Here give the frozen [F258 reader](../00258-subword-dense/README.md)
one exact 64-ID record followed by the latest 96 IDs. Choose once per
history, before scoring. The reader sees contiguous positions with no
gap marker. The reader gets exact IDs. No training.

For names, construct two histories that differ in one first name.
Count one win if both versions strictly prefer their own spelling to
the alternative at the next mention. Require one token per name and
no changes in neighboring tokenization under all four cue and target
combinations. Compare 128 pairs at each of three distances. This
balances the three eligible locations. [F301](../00301-subword-retrieve/README.md)
had 337 of 512 cues in just two of eight slots. Histories and samples
differ across studies.

Separately score the next 32 IDs in each of 1,024 long stories using
preceding true targets. For another 1,024, the exact 96-ID suffix
already includes the whole start of the current story. The older
portion comes from an unrelated story ending in two newlines. This
tests unnecessary changes when there is no designed older clue.

## What each selector sees

Take the latest block as Recent. Random averages the three fixed
choices with one address shared by the two edited versions. The
learned selectors use [F289 Both](../00289-subword-preserve/README.md)
with separate frozen F301 validation means for 16-ID and 64-ID
keys. Average six centered suffix keys. Float ranks by cosine to
each centered passage key. Sign ranks by matching bits under a
shared 384-direction Gaussian projection. **Guard** is the primary
test. Switch from Recent only if the best older key gains at least
20 matches. All tie priorities are shared across the edits.

Trigram compares case-folded character trigrams by Jaccard similarity.
Intro retrieves the last word immediately following “named” or
“called” by block, falling back to Recent if absent or in the suffix.
Likelihood prices the 96 already observed suffix IDs after each
block, switching if an older block saves at least three bits. Full
and Suffix change the available positions. Located gets the true
cue address from the evaluator and serves as a diagnostic.

## Results

Each gap has 128 pairs. “Found” counts pairs where the selector
retrieved the correct record under both spellings. Lower bits per
target are better. Random entries are expectations.

| Read | Found | 96–159 | 160–223 | 224–287 | Wins | Same story bits | Unrelated bits |
|---|---:|---:|---:|---:|---:|---:|---:|
| Recent | 128 | 116 | 0 | 0 | 116 | 2.31903 | 2.09803 |
| Guard | 120 | 103 | 3 | 2 | 108 | 2.32518 | 2.11206 |
| Sign | 107 | 77 | 9 | 6 | 92 | 2.32544 | 2.12755 |
| Float | 109 | 84 | 8 | 6 | 98 | 2.33056 | 2.12660 |
| Trigram | 119 | 76 | 17 | 11 | 104 | 2.32141 | 2.13362 |
| Intro | 113 | 92 | 9 | 1 | 102 | 2.31928 | 2.10271 |
| Likelihood | 129 | 116 | 0 | 0 | 116 | 2.31808 | 2.09803 |
| First | 128 | 0 | 0 | 104 | 104 | 2.31739 | 2.14285 |
| Middle | 128 | 0 | 109 | 0 | 109 | 2.32213 | 2.13638 |
| Random | 128 | 38.67 | 36.33 | 34.67 | 109.67 | 2.31952 | 2.12575 |
| Full, 288 positions | 384 | 119 | 101 | 76 | 296 | 2.26001 | 2.09627 |
| Suffix, 96 positions | 0 | 0 | 0 | 0 | 0 | 2.39791 | 2.10871 |
| Located, supplied | 384 | 116 | 109 | 104 | 329 | — | — |

Guard versus Recent changed wins by −2.08 percentage points
[−4.17, 0.00]. It cost an extra 0.00615 bits per ordinary target
[0.00147, 0.01110] and 0.01403 bits for unrelated histories
[0.01124, 0.01700]. The paired 95% intervals use 5,000 whole-story
resamples, stratified by gap for names. The test required a positive
lower bound on wins and an upper bound below 0.01 additional bits
on both panels. It missed all three. Other comparisons are descriptive.

Guard selected an older record on 10.5% of edited histories and 29.7%
in each ordinary panel. It changed addresses on seven pairs. Requiring
identical addresses left 106 wins, 2.60 points behind Recent
[−4.69, −0.52]. Float changed 16 addresses and had 94 stable wins.
Trigram found more distant names but lost too many near ones.
Likelihood matched Recent's win set and almost never switched. Keeping
all 288 positions saved 0.05902 bits [0.05276, 0.06531] on same-story
targets relative to Recent. Even at 160 positions Located beat Full.
Revealing the requested location and removing distractors can simplify
the problem.

## Qualification

Use [F257's tokenizer](../00257-subword-corpus/README.md) and
TinyStories shards 36–45. Exclude 3,667,769 earlier canonical
documents and prior name templates. From 8,824 prospective pairs
take equal counts per shard across all three distances before
truncating in source order. Include distinct stories and unrelated
fillers. For 368 of 384 scored pairs the 288-ID history reaches
before the current story starts. This gives a potential boundary
shortcut. All ordinary stories contain at least 320 IDs. These are
selected open examples. F235 had scanned these shards.

Check 3,967 distinct source documents including pilots. Across
396,669,301 F257 training IDs there are zero exact matches for any
of 816 clue blocks, 408 queries or 2,112 suffix-plus-target spans.
Other fragments and paraphrases may recur.

Two preliminary checks caught batch differences. Pricing 96 suffix
positions at once disagreed with the original 32-target scorer by
up to 0.130 bits in the failed batch. Use the original scorer on
three consecutive groups per record. Changing later inputs left
the earlier forecasts unchanged. Reproducing just 32 query keys
changed 15 of 32,768 bytes relative to F301. Restoring its 256-row
projection batch reproduced all 256 keys exactly. No cases or
thresholds changed.

Located won 5, 6 and 6 of eight pilot pairs by increasing gap.
Suffix gave identical name scores across edits. Full used 2.318 and
2.045 bits per target on 32 pilots in each ordinary panel, below a
uniform 13.288. The reference reader reproduced F293 predictions.
Changing one record left other keys and the suffix unchanged. Self
queries recovered the corresponding compact key in all three slots
at the planned margin. The [setup](../tasks/00313-subword-suffix.json)
passed before scoring.

## Costs

The 6,764,544-parameter reader is common. Learned selectors add
6,768,384 tree and 525,312 projection parameters. Original 288-ID
histories take 504 bytes packed to 14 bits or 576 bytes as uint16.
A 160-ID read takes 280 or 320 bytes. The originals stay accessible.
Sign and Guard separately scan three 48-byte addresses, compared
with 3,072 bytes for three FP16 Float keys. Adding the short keys
to packed text increases per-history storage from 504 bytes to 648.
The shared sign projection takes 786,432 bytes at FP32, with another 8,192 for two FP64 centers. Timings
include generating the projection and temporary FP64 arithmetic.
The harness archives FP16 keys and all alternatives for audit.

For all 2,816 histories together, indexing took 3.871 s and
forming the six-chunk queries 3.590 s. Scanning signs took 2.02 ms
and cosine 2.78 ms. Trigram scanned decoded text in 0.746 s and
Intro in 0.174 s. Likelihood took 2.986 s for nine F258 scoring
passes per history, the three groups for each of three records.
All final choices together cost 1.79 ms. Fetching Guard took 0.33 ms.
Reading Guard, Recent and Full took 0.367, 0.366 and 0.489 s.
One synchronized run on the RTX 4090 with concurrent GPU work,
CPU selection and batched scoring cannot establish a speedup.

## Interpretation

**Story boundaries are a serious shortcut even on this balanced
test.** In a post hoc count, the clue was token 0 or 2 of its own
story on 294 of 384 pairs. This follows from `printed - gap - 1`
in `rows.json` after excluding the first eight in each band.
A selector could learn the story start while ignoring what the
suffix means. Test a learned lookup against a boundary-only rule
and shuffle queries between examples with matching boundary positions.
Include histories without a visible story boundary and check that the
reader can actually use the answer when supplied. There are only
three possible records here. No scaling claim follows.

## Reproduce

Eleven tests, fresh GPU replay and a separate CPU recount passed.
The audit reconstructed the source histories, recomputed address
choices from archived signals, compared each read with fixed records
and verified the bootstrap intervals. The closed exam stayed sealed.

Use the original TinyStories source files in `dev/data/tinystories`,
the [F257](../00257-subword-corpus/README.md) cache and the archived
studies listed in [the case builder](../dev/suffix_panel.py). Set
`CACHE` and `DATA` to their absolute paths as needed. Use a fresh
directory with the [Makefile](Makefile).

```sh
export OUT=$(mktemp -d) CUDA_VISIBLE_DEVICES=1
make test prepare preflight
```

Check the [gates](../tasks/00313-subword-suffix.json) in
`$OUT/setup.json` before proceeding.

```sh
make run verify
cmp "$OUT/scores.json" "$OUT/verified.json"
```
