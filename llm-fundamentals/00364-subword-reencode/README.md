# F364 · Returning the same text can give a different search key

**Both tests passed** · [Plan](../tasks/00352-subword-reencode.md) · [Setup](../tasks/00352-subword-reencode.json)
· [Training](../dev/subword_reencode.py) · [Comparisons](../dev/reencode_probe.py)
· [Tests](../dev/test_subword_reencode.py) · [CPU audit](../dev/audit364.py)

The tree recovered **99.805% of the original subwords**. Searching
by the messages that produced those words found the right record
16.81% of the time. Passing the same recovered text through the
writer again raised that to **57.82%**. A second test taught a
small head to predict the original key from the parent alone.
That reached **43.33%**.

## Where search fails

Repeat [F361](../00361-subword-shortcut/README.md)'s full scans.
Each of four 16-subword excerpts addresses its own 64-subword
record in a bank of 1,024. Eight banks give 32,768 searches.
The query uses its own original key. The records have one key
each. All comparisons retain every candidate, even when we report
scores separately for intact and damaged source records.

| Source of parent key | First | Top ten | First after centering | Matched noun purity | Other noun set |
|---|---:|---:|---:|---:|---:|
| Direct projection | 2.37% | 13.18% | 2.35% | .323 | 45.31% |
| Reopen and average recovered keys | 16.81% | 50.29% | 16.77% | .493 | 62.50% |
| Shortcut predicts recovered average | 17.48% | 50.62% | 17.51% | .486 | 64.06% |
| Shuffled targets for Shortcut | 0.21% | 1.68% | 0.22% | .254 | 37.50% |
| **Source predicts original average** | **43.33%** | 76.62% | 41.92% | .419 | 53.12% |
| Wrong targets for Source | 0.23% | 1.95% | 0.22% | .243 | 26.56% |
| **Reencode recovered words** | **57.82%** | 86.57% | 57.73% | .465 | 59.38% |
| Original average at write time | 58.08% | 86.76% | 57.98% | .436 | 59.38% |

Reencode gained 41.01 percentage points [40.38, 41.64] over
Reopen. That restores 99.4% of the 41.27-point gap. Of 8,192
parents, 7,399 kept every ID. Every one of those records got
exactly its original key back. First-place hits on those records
were 17,103 for Original, 17,102 for Reencode and 4,902 for Reopen
out of 29,596. Changed distractors can change the winner even
for a perfect copy. On the 793 damaged records the corresponding
counts were 1,930, 1,845 and 607 out of 3,172.

Among intact individual pieces, cosine to the original **search
key** averaged .509 for Reopen, 1.000 for Reencode and .264
for the next record at the same position. For the underlying
512-coordinate **message** the same numbers were .894, 1.000
and .891. A high raw cosine obscures a strong common component.
In this frozen system, the internal representations can change
a great deal for search purposes even when the text is identical.

## What it costs

Reencode expands to 16-ID messages, decodes the IDs and runs
the writer and projection on all four pieces. If the original
pieces are available, computing the average at write time avoids
the round trip. Saving one additional 128-coordinate FP16 key
would cost 256 bytes per record. The parent already uses 1,024
bytes against 112 bytes for the packed 14-bit IDs. The measured
averages use high precision. This is a retrieval diagnostic.

Source uses just the parent and a fixed 165,504-parameter readout.
The only change from Shortcut training is the target. Use the
same eight passes on 131,072 records with 4,096 updates. Gains were
25.85 points [25.26, 26.43] over Shortcut, 43.11 [42.55, 43.68]
over Wrong and 26.52 [25.92, 27.11] over Reopen. Intervals pair
5,000 resamples by story conditional on the banks. Source recovers
64.3% of the original gap, passing the half-recovery screen.

An exact excerpt shares content with its target by construction.
The last two columns use the matched word changes from
[F356](../00356-subword-carriage/README.md). Source lost ground there.
This test gives no guarantee for category learning or prediction
when the cue is missing.

## Reproduce

Use af60d6b6 on GPU 0 and the archived inputs through F361. With
fresh OUT and DATA set, run `make test preflight`, check admission,
then `make run verify`. The original five methods reproduced,
the scores from model replay were byte-identical and the independent
CPU audit and both dev suites passed. See
`~/data/research/llm-fundamentals/exp_00364/001_reencode/`.
The local checkpoint filenames reuse the F361 trainer conventions.
In this directory only, Shortcut.pt stores Source and Shuffled.pt
stores Wrong. The roles field records this mapping.
