# F329 · Can the reader's own forecast identify an older record?

**Complete · Primary passed, transfer cost missed** · [Plan](../tasks/00317-subword-recall.md)
· [Cases](../dev/recall_panel.py)
· [Selectors](../dev/recall_probe.py)
· [Study](../dev/subword_recall.py)
· [Tests](../dev/test_subword_recall.py)
· [Audit](../dev/audit329.py)
· Source `0f2d01e1` · `exp/00329`
· [Results](/home/user/data/research/llm-fundamentals/exp_00329/001_recall/verified.json)

**The frozen reader found the right record 675 times in 768 tries
(87.9%).** It saved 0.353 bits on the next word against recent
text, and 0.221 bits against the strongest simple control. Every
interior example requires an eligible older occurrence. When older records came
from an unrelated story, unnecessary reads still hurt prediction.

## One query from the reader

[F325](../00325-subword-suffix/README.md) found a shortcut. In 294 of
384 examples the earlier name occupied token zero or two of its story.
Here start every 288-ID history inside one story. Exclude any blank
line and balance the three possible locations of a unique earlier
word. A selector sees only observed IDs. No training.

Run frozen [F258](../00258-subword-dense/README.md) on the latest
96 IDs and keep its distribution over all 10,000 possible next IDs.
For each of three earlier 64-ID records, **Mass** adds up the
probabilities of eligible words there. Each must be one whole ID,
lowercase or initial capital, at least three ASCII letters and outside
the top 100 training IDs. Keep only IDs that occur once in the entire
history. Leading spaces belong to the ID. Read the winning record
followed by the original suffix at 160 contiguous positions. Charge
the extra forecast separately.

Swap exchanges forecasts in pairs matched by visible punctuation.
It keeps the original eligible words and original suffix for reading.
Peak uses the largest eligible probability per record. Frequency
sums training counts and Rarity adds token self-information.
Capital counts eligible initial capitals. FirstCap looks for the
earliest of them. Intro looks for the last word following “named”
or “called”. Trigram uses character Jaccard similarity. Random is the
expectation over three fixed choices. Located gets the answer address.
Full sees 288 positions, Suffix 96. Score addresses and the true next
ID separately.

## Interior stories

Each tested case contains a unique earlier instance of the exact
target ID. Every record offers at least one eligible word. Each
gap has 256 cases. Lower bits per next target are better.

| Read | Correct record | 96–159 | 160–223 | 224–287 | Bits |
|---|---:|---:|---:|---:|---:|
| Mass | 675 | 226 | 226 | 223 | 3.4040 |
| Peak | 678 | 227 | 225 | 226 | 3.4030 |
| Swap | 331 | 110 | 124 | 97 | 3.6827 |
| Capital | 342 | 123 | 126 | 93 | 3.6248 |
| Count | 285 | 96 | 95 | 94 | 3.6496 |
| FirstCap | 302 | 26 | 69 | 207 | 3.6766 |
| Frequency | 304 | 97 | 99 | 108 | 3.6976 |
| Rarity | 277 | 97 | 95 | 85 | 3.6567 |
| Intro | 250 | 241 | 3 | 6 | 3.7321 |
| Trigram | 266 | 124 | 73 | 69 | 3.7506 |
| Recent | 256 | 256 | 0 | 0 | 3.7566 |
| Middle | 256 | 0 | 256 | 0 | 3.7875 |
| First | 256 | 0 | 0 | 256 | 3.6872 |
| Random | 256 | 85⅓ | 85⅓ | 85⅓ | 3.7437 |
| Located | 768 | 256 | 256 | 256 | 3.2095 |
| Full | — | — | — | — | 3.4313 |
| Suffix | — | — | — | — | 4.0889 |

Mass found 354 of 384 initial capitals and 321 of 384 lowercase
words. It used 2.709 and 4.099 bits respectively. Capital alone
found 208 and 134. One of 384 exchanges crossed punctuation classes.

| Mass versus | Address gain in percentage points | Bits saved |
|---|---:|---:|
| Recent | +54.56 [50.52, 58.59] | 0.353 [0.235, 0.475] |
| Capital | +43.36 [39.19, 47.79] | 0.221 [0.122, 0.318] |
| Swap | +44.79 [40.49, 49.09] | 0.279 [0.184, 0.372] |

Both 95% lower bounds exceeded zero against each of the 12 planned
controls. Intervals use 5,000 paired draws of whole exchanges.
Peak, Located, Full and Suffix are descriptive. Seeing the true
address and dropping distractors can improve loss even against
Full. The reader benefits from the conditional task design.

A post hoc top-one count helps interpret the address result. With
the suffix alone the reader predicted the exact next ID in 269 of
768 cases. Mass still chose the right record on 406 of the 499
misses. Reading the selected text raised correct predictions to 327.
These are unrestricted vocabulary argmaxes after unpacking BF16
logits from `forecast.npz` (interior) and `reader.npz` (fixed choices
indexed by Mass from `choices.npz`). The 768 targets span 312 IDs.

## Transfer to F325

Compare 384 edited name pairs and two sets of 1,024 ordinary histories.
A win requires preferring the correct name under both edits. “Found”
requires the earlier record under both, “Changed” counts different
addresses between versions and “Stable” requires winning with the
same address. Loss covers 32 subsequent true IDs per ordinary case.

| Read | Found | Changed | Wins | Stable | Same story bits | Unrelated bits |
|---|---:|---:|---:|---:|---:|---:|
| Mass | 161 | 105 | 204 | 145 | 2.31656 | 2.12122 |
| Peak | 163 | 96 | 200 | 148 | 2.31703 | 2.12156 |
| Capital | 172 | 76 | 196 | 145 | 2.32133 | 2.12502 |
| Frequency | 187 | 21 | 172 | 163 | 2.31522 | 2.12081 |
| Count | 161 | 23 | 152 | 134 | 2.31930 | 2.11917 |
| FirstCap | 133 | 32 | 127 | 108 | 2.32099 | 2.13731 |
| Rarity | 159 | 14 | 141 | 132 | 2.31935 | 2.12037 |
| Intro | 113 | 0 | 102 | 102 | 2.31928 | 2.10271 |
| Trigram | 119 | 6 | 103 | 102 | 2.32141 | 2.13373 |
| Start | 356 | 0 | 318 | 318 | 2.31903 | 2.09803 |
| Start + 2 | 354 | 0 | 316 | 316 | 2.31903 | 2.09803 |
| F325 Guard | 120 | 7 | 108 | 106 | 2.32518 | 2.11206 |
| Recent | 128 | 0 | 116 | 116 | 2.31903 | 2.09803 |

**The story-start shortcut wins this panel.** Take the record
containing the first ID after the last blank line. Fall back to
Recent if absent or in the suffix. This recovered 318 pairs. It
stayed with Recent on every ordinary history. Moving the start two
IDs later changed little. Trigram uses new tie priorities, so its
counts differ slightly from F325. F325 alone would overstate the ability
of such a rule to answer queries inside a story.

Only 99 pairs had eligible cue IDs under both edits. On 257 pairs
the cue ID matched the answer ID under both spellings. Just 48 pairs
met both conditions. Leading spaces matter. Mass gained 22.92 points
[17.71, 27.86] in paired wins over Recent, or 7.55 [2.60, 12.50]
after requiring the same address. Changing the slot accounted for
59 wins. These outcomes cannot be interpreted as direct word lookup
alone.

On same-story text Mass saved 0.00247 bits per target [−0.00464,
0.01007]. On unrelated histories it switched away from Recent in
626 of 1,024 cases and **cost 0.02319 bits** [0.01965, 0.02682],
exceeding F325's 0.01 tolerance. These 95% intervals resample whole
histories or name pairs, stratifying names by age. A useful next test
is to predict when to keep Recent using training data only, then
check that enough of the within-story benefit survives.

## Source and checks

Across TinyStories shards 36–38 there were 300,000 stories. Of
13,792 with at least 290 IDs, 11,593 yielded a prospect. Take the
first eligible cut in each. Exclude 505 prior or duplicate stories
and one prospect with a training match in its cue record. From
11,087 remaining examples take 144 per location and capitalization
in source order, including 16 pilots per cell. This leaves 768 tests,
748 from shard 36. Exclude all previous F325 sources. Reconstruct
every selected history and word from the pinned story. Neither its
64-ID clue block nor its 96-ID query appeared verbatim in F257's
396,669,301 training IDs. Shorter phrases may recur.

On 32 separate pilots per band, Located saved 0.466, 0.598 and
0.340 bits against Random, each above the required 0.10. Giving
the selector the exact answer in a synthetic forecast located all
96 correctly. Altering older records left the suffix forecasts
unchanged. F325 fixed-record references and the frozen fingerprint
matched. Direct mixed reads matched gathering from the three fixed
readouts. Eleven tests, full GPU replay and a separate CPU check
of sources, actions, costs and intervals passed. The closed exam
stayed sealed.

## Cost and scope

All 288 IDs stay accessible. That is 504 bytes packed at 14 bits
or 576 bytes as uint16 per history. Mass scans those IDs and the
shared token tables, with no persistent learned address per record.
The query produces 20,000 bytes of BF16 logits per history before
temporary FP64 normalization on CPU. There are two reader passes,
96 positions and then 160, versus one pass of 160 for Recent.

Over 768 histories an RTX 4090 with concurrent work took 0.289 s
for the first synchronized forecast batch sequence, 0.366 s on
CPU for all rankings together and 0.082 s to read Mass. Reading
Recent took 0.086 s and Full 0.103 s. Timing includes initial
overheads. F325 transfer reused archived reader scores. This small
exhaustive scan offers no evidence of a speedup or sublinear search.
The test selects cases where a repeat exists, mostly from one shard.
It does not estimate how often the model would need a remote read.

## Reproduce

Use the archived F257, F258 and F325 inputs and F235 source hashes
with the same [corpus setup](../00257-subword-corpus/README.md).
Set `DATA` and `CACHE` in the [Makefile](Makefile) environment
as needed. Work in a fresh directory.

```sh
export OUT=$(mktemp -d) CUDA_VISIBLE_DEVICES=1
make test prepare preflight
```

Check [all requirements](../tasks/00317-subword-recall.json) in
`$OUT/setup.json` before proceeding.

```sh
make run verify
cmp "$OUT/scores.json" "$OUT/verified.json"
```
