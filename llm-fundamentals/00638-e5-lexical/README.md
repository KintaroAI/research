# F638 · A shared word list recovered the usable ownership decisions

[Stored word choices, projections and answers](/home/user/data/research/llm-fundamentals/exp_00638/001_lexical/) · [Plan](../tasks/00626-e5-lexical.md) · [Campaign](../../MEMORY_SIX_HOURS.md)

**Passed on this transfer grammar.** One protected projection and
one shared word list preserved all **118 of 118** earlier successes,
and answered **955 of 1,024** questions about the new cast. It solved
84 complete new panels, up from 46 with the same continuous projection.
We changed no weights in this study. The frozen language model saw a
reconstructed sentence. Direct reasoning on opaque vectors remains open.

| Path | Old correct | Same old panels / 118 | New correct | New panels / 128 |
|---|---:|---:|---:|---:|
| Original sentences | 1,015 | — | 1,016 | 120 |
| Original frozen projection | 1,014 | 118 | 0 | 0 |
| F636 continued learning | 14 | 0 | 992 | 101 |
| F637 Full continuous | 1,008 | 112 | 885 | 46 |
| Full, nearest word per position | 1,015 | 118 | 955 | 84 |
| Full, same 81 candidates everywhere | 1,015 | 118 | 955 | 84 |
| Diagonal, nearest word per position | 1,015 | 118 | 946 | 77 |
| Zero, nearest word per position | 0 | 0 | 901 | 58 |
| Full, rotate the chosen names | 0 | 0 | 5 | 0 |

These rows use raw records. F636 learned more new panels but sacrificed
all the old ones. The two protected models retained the old knowledge
even with a single answer path for both casts. Removing protection lost
it completely. The 81-token pool and position lists returned identical
IDs across all events on both raw and eight-bit records for Full.

## What changed

[F637](../00637-e5-moments/README.md) froze the original nonlinear
features of a small reader projection. It updated the last linear
layer using the new training sentences. Full penalized changes to old
outputs with a second moment recorded once from the old training set.
Diagonal kept only per-feature magnitudes. Zero removed the penalty.
Neither E5-base-v2 nor Qwen2.5-3B-Instruct learned in that experiment.
We use precisely those three fitted projections.

Here a stored vector at a supplied address gives five continuous
predictions. Before seeing any question, replace each with the closest
Qwen training token embedding by cosine. With position hints there
are 32 first names, four verbs, eight colors, two prepositions and
32 second names to choose from. First and second positions use
different token forms. The pooled version permits every training token
at every variable position. Both formats supply three fixed positions
for the eight-token template. There is no cue identifying the old
or new cast. The same frozen Qwen reads the result and gives one
unrestricted next token. Output ties fail.

## Decision

A panel needs all eight answers across actor order, verb and time.
The primary SlotFull gained **38** New raw panels and lost **zero**
against its continuous counterpart, +29.69 percentage points (paired
95% interval +17.14 to +43.97). Shifting both chosen actor tokens
forward by one within their lists made every complete panel fail.
The improvement over that intervention was +65.62 points (+50.00
to +78.05). Fixed order and unrelated controls solved zero panels
throughout. The 84 successes were all among the 120 solved by text,
above the 60 required. New raw exceeded the 70% answer floor and
the gain of 16 panels over the original frozen reader.

On eight-bit records the same projection kept 114 of 116 original
eight-bit successes and 118 of 118 raw successes. The 119 Old panels
it solved equal the text result. On New it solved 79 and gave 952
correct answers. We therefore met both predeclared retention floors,
including the intersection across encoding and adaptation.

Diagonal also passed with just 257 second moments, 2,056 bytes in
float64 if stored alone. We have not demonstrated that the joint
moment is necessary. Both models learn from the same small vocabulary
and share the original projection. Restricting words can help with
minor errors but can also force an unfamiliar word to the wrong
known one. The improvement is measured on **held-out combinations of
known words** in a fixed grammar, with the address supplied.

<details>
<summary>Every path, exact event recovery and comparisons with continuous predictions</summary>

Each condition covers 1,024 answers, 128 panels and 96 distinct panels.
Text, Old raw and Old byte give intersections with the corresponding
starting successes for that cell. New starts with zero raw and byte
successes. Exact refers to 384 distinct events. Gains, losses and
percentage-point changes compare with the same projection and storage
format before word selection. All intervals use 20,000 paired draws
from 24 original unordered name pairs, seed 638.

| Cell | Path | Answers | Panels | Distinct | Text | Old raw | Old byte | Exact | Gained | Lost | Change, pp [95% CI] |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| old | RawSlotFull | 1015 | 119 | 90 | 119 | 118 | — | 384 | 7 | 0 | +5.47 [+0.00, +14.17] |
| old | RawSlotDiagonal | 1015 | 119 | 90 | 119 | 118 | — | 384 | 11 | 0 | +8.59 [+0.85, +18.40] |
| old | RawSlotZero | 0 | 0 | 0 | 0 | 0 | — | 0 | 0 | 0 | +0.00 [+0.00, +0.00] |
| old | RawPoolFull | 1015 | 119 | 90 | 119 | 118 | — | 384 | 7 | 0 | +5.47 [+0.00, +14.17] |
| old | RawSwapFull | 0 | 0 | 0 | 0 | 0 | — | 0 | 0 | 112 | -87.50 [-99.12, -72.73] |
| old | ByteSlotFull | 1015 | 119 | 90 | 119 | 118 | 114 | 384 | 6 | 0 | +4.69 [+0.00, +13.39] |
| old | ByteSlotDiagonal | 1015 | 119 | 90 | 119 | 118 | 114 | 384 | 7 | 0 | +5.47 [+0.78, +11.48] |
| old | ByteSlotZero | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | +0.00 [+0.00, +0.00] |
| old | BytePoolFull | 1015 | 119 | 90 | 119 | 118 | 114 | 384 | 6 | 0 | +4.69 [+0.00, +13.39] |
| old | ByteSwapFull | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 113 | -88.28 [-99.19, -73.64] |
| new | RawSlotFull | 955 | 84 | 66 | 84 | 0 | — | 346 | 38 | 0 | +29.69 [+17.14, +43.97] |
| new | RawSlotDiagonal | 946 | 77 | 60 | 77 | 0 | — | 331 | 57 | 0 | +44.53 [+27.48, +62.28] |
| new | RawSlotZero | 901 | 58 | 48 | 58 | 0 | — | 308 | 26 | 9 | +13.28 [+0.00, +26.40] |
| new | RawPoolFull | 955 | 84 | 66 | 84 | 0 | — | 346 | 38 | 0 | +29.69 [+17.14, +43.97] |
| new | RawSwapFull | 5 | 0 | 0 | 0 | 0 | — | 0 | 0 | 46 | -35.94 [-51.75, -20.93] |
| new | ByteSlotFull | 952 | 79 | 63 | 79 | 0 | 0 | 342 | 41 | 3 | +29.69 [+14.61, +44.88] |
| new | ByteSlotDiagonal | 944 | 72 | 57 | 72 | 0 | 0 | 329 | 52 | 0 | +40.62 [+23.44, +58.73] |
| new | ByteSlotZero | 902 | 58 | 48 | 58 | 0 | 0 | 309 | 22 | 7 | +11.72 [+0.00, +24.16] |
| new | BytePoolFull | 952 | 79 | 63 | 79 | 0 | 0 | 342 | 41 | 3 | +29.69 [+14.61, +44.88] |
| new | ByteSwapFull | 5 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 41 | -32.03 [-46.67, -18.32] |

</details>

## Work and checks

The position lists require 78 scores of width 2,048 per written record,
and the pooled list needs 405. The word IDs point to the frozen Qwen
table. An extra cached float32 copy of all 81 rows uses 663,552 bytes.
The eight selected int32 IDs alone would take just 32 bytes. For these
short sentences, keeping original tokens remains a simpler way to
reproduce the text. The study assesses a vector already available as a
memory representation. The file of all projected slots is an audit
artifact. Peak allocated CUDA memory for answering was 6,607,611,392 bytes.

All 13 admission checks passed, including the exact top two outputs
of continuous Full and the 4,608 prior event diagnostics across
two casts, two storage formats and three fits. An independent CPU
audit checked the actual Qwen embedding table and recomputed the
cosines. One choice was very close, with zero disagreements. All
3,592 distinct token prompts were checked for consistent decisions.
The before and after development tests passed. The closed exam
remained sealed.

## Reproduce

Plan `62510366`, [shared vocabulary and gate](../dev/e5_memory/lexical_gate.py)
`00f07243`, [frozen reader](../dev/e5_memory/lexical_run.py) `1913e9f5`,
[audit](../dev/e5_memory/lexical_audit.py) `b1971c40`. With the archived
predecessors and the local frozen Qwen model, run

```sh
make -C llm-fundamentals/00638-e5-lexical all OUT="$(mktemp -d)"
```

Next test a larger vocabulary and changed combinations of verbs and
names before extending this finding to general memories.
