# F361 · A closed parent can approximate reopening, with a large remaining gap

**Both screens passed** · [Plan](../tasks/00349-subword-shortcut.md) · [Setup](../tasks/00349-subword-shortcut.json)
· [Experiment](../dev/subword_shortcut.py) · [Readout](../dev/shortcut_probe.py)
· [Tests](../dev/test_subword_shortcut.py) · [Independent audit](../dev/audit361.py)

**The small readout recovered the search performance of the
reopened tree. Keeping the original child key average was much
better.** All three routes produced a 128-coordinate vector. The
single-excerpt test exposed a large difference that the averaged
word categories did not show.

## Find the parent of one excerpt

Take eight banks of 1,024 records of 64 subwords from [F348](../00348-subword-gap/README.md).
Each of the four 16-ID pieces asks separately for its own parent.
There are 32,768 questions. Only their normalized keys reach the
search, without position or story identity. Compare full cosine
scans of the exact same banks. Chance for top one is 0.098%.

| How we form the search key | First | Top ten | Category purity | Other word set |
|---|---:|---:|---:|---:|
| Direct projection of parent | 2.37% | 13.18% | .323 | 45.31% |
| Reopen and average four projected children | 16.81% | 50.29% | .493 | 62.50% |
| Train the new projection on shuffled targets | 0.21% | 1.68% | .254 | 37.50% |
| Predict that average directly | **17.48%** | **50.62%** | .486 | 64.06% |
| Average the original four projected children | **58.08%** | **86.76%** | .436 | 59.38% |

The last row can be computed at write time when the original pieces
are available. It uses an exact match to one component of the average.
Fresh readout scores by quarter were 11.60%, 18.84%, 21.26% and
18.23%. The original averages got 44.81%, 70.50%, 69.41% and
47.62%. No first-place ties occurred. These are tests of finding a
known excerpt. They do not measure prediction of unseen text.

The measured opportunity over Direct was 14.44 percentage points
[13.86, 15.04]. Shortcut gained 15.11 [14.55, 15.68] over Direct
and 17.27 [16.71, 17.87] over Shuffled. All intervals pair 5,000
resamples by story, conditional on the banks. This passes the
half-recovery rule. There is no claim that Shortcut beats Reopen.
On [F356](../00356-subword-carriage/README.md)'s 49,152 matched edits
the new projection passed the second screen too. This test averages
768 records per noun. It can hide deficits on single occurrences.

## What changed and what it costs

Freeze Paired from F332. Add an independent 165,504-parameter copy
of the projection. Teach it to map the 512 FP16 coordinates at the
parent to the average of four 128-coordinate keys obtained by
expanding two levels. Train with cosine loss on 131,072 unlabeled
64-subword messages over eight passes. The controls receive the same
records in the same order. The 4,096 updates took about three seconds
per arm once all packets were available in memory. Producing those
packets took much longer. No early stop.

Validation cosine reached .9982 for Shortcut, .9018 for Shuffled
and .1783 for Direct. A relatively high cosine can coexist with
useless search, as the Shuffled result shows. The saved parent is
1,024 bytes. A cached 128-coordinate FP16 key costs another 256
bytes in any method. We used the full arithmetic means for Reopen
and Original in the scans. This experiment does not establish
a storage advantage over 112 bytes of packed source IDs.

For a batch of 1,024 parents already resident on the 3090, median
key generation took 0.31 ms for Shortcut, 0.35 ms for Direct and
18.71 ms for Reopen. These are ten synchronized trials under
concurrent load. Reopen includes decoding to 16-ID messages, FP16
child keys and averaging in FP64. This is a measurement of key
generation only. Search, transfer and text generation are excluded.

## Reproduce

Use a260db62 on GPU 0 with DATA containing F348, F356 and their
inputs. Choose a fresh OUT. In this directory run `make test preflight`,
check setup and admit, then `make run verify`. Preflight restored
the matched Paired reads and keys. Model replay and the independent
CPU ranking, word grouping, training-log and interval checks passed,
as did both dev suites. The verified arrays and timing logs are in
`~/data/research/llm-fundamentals/exp_00361/001_shortcut/`.
