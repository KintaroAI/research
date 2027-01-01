# F615 · Shrink the original windows before adding a level

[Interactive comparison](/home/user/data/research/llm-fundamentals/exp_00615/001_short/index.html) · [Plan](../tasks/00603-e5-short.md) · [F612 scan](../00612-e5-retrieval/README.md) · [F614 pairs](../00614-e5-pairs/README.md) · [Logs](/home/user/data/research/llm-fundamentals/exp_00615/001_short/)

**Shorter windows improved LongMemEval in every search.** Complete
retrieval rose from 365 to 382 of 470 with chronological pairs and
from 374 to 392 with similarity pairs. The flat scan improved from
392 to 407. There was a cost. Each short pair search scored 259,989
vectors across the 500 histories, nearly twice the original full scan.
MuSiQue went in the opposite direction for the two paired methods.

**Verified 1 January 2027** · Retrieval at `eb1092f5`, encoding at
`2b912264`, reproduction tag `exp/00615`. Open retrieval adaptations
on the same four panels as F612 and F614. Only the synthetic MQAR
test uses a scripted answer reader.

## LongMemEval S

Each return can contain four distinct original sessions. Any needs
one annotated session. All needs every required session and includes
the 14 questions that cannot fit. For 30 questions without support
each system still returned records. All 500 contribute to cost. Kept,
gained and lost compare to the same method at 480 tokens.

| Method | Long any / all | Short any / all | Kept | Gained | Lost |
|---|---:|---:|---:|---:|---:|
| Flat | 455 / 392 | 462 / 407 | 382 | 25 | 10 |
| Time pairs | 443 / 365 | 452 / 382 | 343 | 39 | 22 |
| Similarity pairs | 442 / 374 | 459 / 392 | 354 | 38 | 20 |

Of the 300 questions with multiple supporting sessions, time pairs
went from 212 complete to 224 and similarity pairs from 222 to 230.
On the 18 four-source questions, similarity pairs fell from five to
three. Smaller windows help overall while individual cases change.

Against the new flat scan, time pairs preserved 374/407 (91.9%)
and similarity pairs 383/407 (94.1%). These both cleared the 90%
quality check. For questions with more than one required record they
preserved 218 and 222 of 243. The 392 complete similarity returns
include nine wins absent from short flat retrieval. An earlier flat
score of 392 refers to different questions.

The flat result explains part of the gain. The two-level systems
also changed which sources competed. Of 23,867 input sessions, 23,588
changed window count, including 889 of 890 required session occurrences.
The latter grew from 6,781 to 26,004 windows. The same 16 reopened
windows can now cover less of a session. Time returned fewer than
four addresses on 141 questions and Group on 23, up from six and
zero. Many selected windows can belong to the same address.

| Method | Scored vectors, 480 → 120 | Short cached p50 ms | Short writes total ms | Short mean returned bytes |
|---|---:|---:|---:|---:|
| Flat | 133,692 → 503,731 | .663 | 599 | 50,609 |
| Time | 74,957 → 259,989 | .402 | 1,663 | 44,103 |
| Similarity | 74,961 → 259,989 | .431 | 24,913 | 51,341 |

Short pair search used 51.6% of the short scan's vector comparisons.
It used about 3.47 times as many as the respective long pair search.
These are separate CPU timings with cached vectors. Time order is
cheaper to build. Group recomputes its similarity ordering on every
changed snapshot. The comparison includes no incremental update or
end-to-end answer speed measurement.

## Other panels

| Panel | Eligible | Short flat any / all | Short time any / all | Short similarity any / all |
|---|---:|---:|---:|---:|
| MuSiQue dev | 2,417 | 2,285 / 636 | 2,275 / 632 | 2,276 / 623 |
| LoCoMo-Plus Cognitive | 401 | 26 / 1 | 34 / 1 | 34 / 1 |
| NoLiMa host 16 | 58 | 42 / 42 | 42 / 42 | 42 / 42 |
| NoLiMa host 256 | 58 | 18 / 18 | 17 / 17 | 15 / 15 |
| NoLiMa isolated 16 | 58 | 18 / 18 | 18 / 18 | 18 / 18 |
| NoLiMa isolated 256 | 58 | 5 / 5 | 8 / 8 | 3 / 3 |

On MuSiQue the flat change from 633 to 636 includes 87 gains and
84 losses. Time fell from 635 to 632 (+87/−90), similarity from 633
to 623 (+86/−96). Of 48,315 paragraphs 17,421 split differently.
The short runs scored 68,794 flat, 73,505 time and 73,554 similarity
vectors. At these sizes scoring summaries adds work.

Rotating questions on the fixed NoLiMa histories gave one hit at
size 16 and zero at 256 in all three runs. The short cue control
passed, but the sample is small and the original host varies with
length. NoLiMa measures record count, which now differs from the
window count. Generated inputs and LoCoMo-Plus retained every
boundary. Among 445 unchanged histories the checker found identical
rankings, cutoffs, work and scores for all 490 requests per method,
excluding the repeated copy pass. MQAR copying with evidence remained
20/24 for flat and time and 21/24 for similarity.

On one RTX 3090, collecting inputs and preparing windows took 39.7 s.
Encoding the 512,207 changed windows took 201.9 s including output
flush. The 542,052-row matrix includes 3,363 queries. All 29,845
copied vectors matched F612 exactly. The float32 matrix occupies
1,665,183,744 bytes plus its header. The token table uses 131 MB.
The working matrices and raw records are separate. In particular the
new scan tracks 3,080 bytes per visible window for vectors and owners.
Independent replay from the saved cache matched all 10,911 rankings,
metrics and counters. A second reviewer checked the paired comparisons
from the six sets of original and short logs. The replay shares the
encoder and F444 ordering. These are open diagnostic results.

## What changed

Four original 480-WordPiece windows can span 1,824 tokens, beyond E5's
512-token input. We shortened each window to 120 and the overlap to
eight, holding the overlap fraction at one fifteenth. Four adjacent
windows now cover up to 456 WordPieces within one observation.
We measured the effect on the existing two levels before introducing
a third. The original records, questions, cutoffs, seed 610, label sets
and final four addresses are identical to F611.

* Use the pinned F612 E5-base-v2 model. Reuse every original query
  vector and every unchanged passage of at most 120 tokens. Keep all
  longer source IDs, with exact overlap, and embed each short window
  independently. Each window still points to an original record.
* Flat ranks every visible window and keeps the best score per original
  address. Time and Group use the unchanged F614 retrieval code.
  Time pairs successive windows and Group pairs neighbors in the
  F444 similarity permutation. Score every normalized pair sum, reopen
  eight pairs and rank up to 16 windows. A trailing singleton retains
  its original vector. The Group order is computed afresh for the new
  windows. Pair membership changes when splitting changes.
* A fixed count of reopened windows now covers less text. The short
  scan tests whether the representation itself changed success.
  Compare short pairs with the same long pairs for the total effect,
  and with the short scan to measure pruning on matched inputs.

## Checks and reproduction

[Makefile](Makefile) · [Short encoder](../dev/e5_memory/short_encode.py) · [Inputs and replay](../dev/e5_memory/short_check.py) · [Pair method](../dev/e5_memory/pairs.py) · [Scan](../dev/e5_memory/flat.py) · [Pair verifier](../dev/e5_memory/verify_pairs.py) · [Exposure](exposure.py) · [Comparisons](analysis.py) · [Page](page.py)

Every pinned public digest passed. A separate CPU check reconstructed
all 56,682 unique passage inputs from the saved IDs. It matched
57,130,348 original WordPieces and 482,007 eight-token boundaries.
The longest record used 152 windows. The short precision pilot had
minimum fp32 versus fp16 cosine above .999999. The final window
of a planted late cue scored .864 versus .755 for the first.
The checkpoint's extra position index was checked against the generated
0–511 range by the F612 loader.

Use the [suite setup](../../MEMORY_EVAL.md), topic venv with
PyTorch 2.10.0+cu128, Transformers 5.2.0 and NumPy 2.4.2, and the
F612 model, vectors and earlier reports. From the repository root
choose fresh destinations. Use local scratch for encoding and timing.

```bash
base="$HOME/data/research/llm-fundamentals"
work="$(mktemp -d)"
cp -r "$base/exp_00612/vectors" "$work/long"
cp -r "$base/exp_00612/frozen_e5" "$work/model"
TMPDIR=/dev/shm make -C llm-fundamentals/00615-e5-short all \
  LONGCACHE="$work/long" MODEL="$work/model" CACHE="$work/short" \
  OUT="$base/exp_00615/reproduction"
```

The original used the same targets in stages. The archived short
vectors, ID table and index are under `exp_00615/vectors`.
`001_short/scan` and `001_short/pairs` hold the four original panels,
including full input digests. `summary.json` and `changes/` preserve
matched wins, losses, source coverage and costs. The closed exam
remained sealed. No model was trained.

**Next** · Keep these windows and both pair arrangements fixed. Encode
each group of four original windows in a single E5 pass and evaluate
whether opening only 16 such groups keeps the short pair successes.
