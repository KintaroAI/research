# F553 · Choosing better passages improves forecasts on separate stories

**Shared passed both searches. Pointer passed on Even and was inconclusive on RareKeys.**
[Plan](../tasks/00541-recsa-streamrank.md) · [Checks](../tasks/00541-recsa-streamrank.json)
· [Runner](../dev/recsa_streamrank.py) · [Candidates](../dev/recsa_streamrank_data.py)
· [Scoring](../dev/recsa_streamrank_stats.py) · [Tests](../dev/test_recsa_streamrank.py)
· [CPU replay](../dev/audit553.py) · [CPU statistics](../dev/audit553_stats.py)
· Source `80c9d602` · Tag `exp/00553`
· [Verified results](/home/user/data/research/llm-fundamentals/exp_00553/001_streamrank/verified.json)

On a different set of 3,072 stories, [F548](../00548-recsa-admitted/README.md)'s
frozen comparator **Found** put the source into the two passages
read by Shared 178 more times than exact cosine on the Even tree.
That saved **.006938 bits per predicted subword** when the source
existed. On equally many trials without the source, the estimate
fell by .000575 bits relative to cosine. The balanced gain was
**.003181** [.002126, .004249], above the required .0015.
On RareKeys the corresponding gain was **.001262** [.000318, .002298].

## What changed

[F542](../00542-recsa-calibration/README.md) stores 128 subwords,
hides 96, reveals 96 and asks for 32 predictions. Each question
goes separately to both banks of 49,152 passages. They share
distractors and differ by a group of stories. One bank has the
earlier passage. The other lacks it. Both readers know the
resumption time, see true earlier answers after making each
prediction and receive no availability label.

* **Even** uses F542's balanced tree. Its beam of 64 reaches
  192 leaves. Take the best 16 by raw folded score and break
  ties by smaller record address. Original reads the first two.
* **RareKeys** checks up to 16 postings per clue for up to 16
  rare subword or adjacent pair clues. Keep its 16 lexical
  finalists. Original reads the first and the highest folded
  score among the remaining 15.
* **Exact** chooses two by FP64 cosine on the same 16.
  **Found** chooses two by F548's 705-parameter model, trained
  only on questions where the source made the training list.
  Use its frozen normalization and step 3,072. It sees four
  cosine features and 16 word and adjacent pair features per
  candidate. Neither address nor rank enters these scores.
  Break Exact and Found ties by earlier finalist slot.

| Search | Available in 16 | Original first / two | Exact first / two | Found first / two | Found − Exact first [95%] | Found − Exact two [95%] |
|---|---:|---:|---:|---:|---:|---:|
| Even | 1,346 | 707 / 890 | 815 / 982 | 1,006 / 1,160 | +191 [163, 220] | +178 [150, 208] |
| RareKeys | 1,295 | 584 / 1,052 | 920 / 1,086 | 1,021 / 1,155 | +101 [74, 128] | +69 [53, 86] |

Two counts cases where either selected passage was the source.
Both searches passed the separate requirement of 30 additional
first and two-slot hits, each with a positive lower bound.
Even with perfect ranking over these lists, fewer than half
the questions could reach the source.

## What the readers gained

[F546](../00546-recsa-sharedprice/README.md)'s Shared weights
Recent and the two passage-conditioned forecasts using prices
of visible subwords and cosine scores. It adjusts the weights
after each true target. [F544](../00544-recsa-pointer/README.md)'s
Pointer can copy from the 256 selected subwords alongside Recent.
Both readers get the original cosines of the selected pair. No
new ranker scores enter either reader.

The tables show savings in bits per predicted subword. Positive
is better. Balanced averages present and missing sources equally.
Intervals use the same 5,000 paired resamples of whole streams
within each shard, 12 streams of 128 questions per shard, seed 5491.
The last column before the decision uses Original as the reference.

| Search and reader | Present over Exact | Missing over Exact | Balanced over Exact | Balanced over Original | Decision |
|---|---:|---:|---:|---:|---|
| Even Shared | .006938 [.005267, .008731] | −.000575 [−.001596, .000420] | .003181 [.002126, .004249] | .004276 [.003044, .005505] | Passed |
| RareKeys Shared | .002743 [.001258, .004357] | −.000219 [−.000867, .000465] | .001262 [.000318, .002298] | .001954 [.000878, .002979] | Passed |
| Even Pointer | .003084 [.001866, .004293] | .001766 [.000495, .003133] | .002425 [.001492, .003400] | .002976 [.001862, .004108] | Passed |
| RareKeys Pointer | .001795 [.000318, .003221] | .000028 [−.001464, .001339] | .000911 [−.000514, .002121] | .001226 [.000577, .001872] | Inconclusive |

Even required .003 present and .0015 balanced over Exact.
RareKeys required half those gains. Require positive lower bounds
for each and for balanced savings over Original. Only RareKeys
Pointer missed a bound, on balanced savings over Exact. Each
comparison passed the missing limits against Exact. Deterioration
could reach at most .001 with a lower bound on savings above
−.002. The share harmed could rise by at most two percentage
points. Even Shared added 24 harmed cases, .78 percentage points.

Recent cost 2.413565 bits per subword. Harmed counts missing
continuations where the 32 predictions cost more than Recent.
Lost adds just those extra bits and Worst takes the largest
single continuation loss. Many trials still get worse despite
a positive average.

| Search | Reader | Choice | Present | Missing | Balanced | Harmed / 3,072 | Lost | Worst |
|---|---|---|---:|---:|---:|---:|---:|---:|
| Even | Shared | Original | 0.030231 | 0.005004 | 0.017617 | 2,068 | 683.9 | 1.97 |
| Even | Shared | Exact | 0.032272 | 0.005151 | 0.018712 | 2,065 | 699.8 | 1.97 |
| Even | Shared | Found | 0.039209 | 0.004576 | 0.021893 | 2,089 | 742.5 | 2.00 |
| Even | Pointer | Original | 0.012178 | 0.001366 | 0.006772 | 2,178 | 1145.4 | 4.76 |
| Even | Pointer | Exact | 0.013306 | 0.001340 | 0.007323 | 2,171 | 1149.1 | 4.76 |
| Even | Pointer | Found | 0.016391 | 0.003106 | 0.009748 | 2,153 | 1057.6 | 3.59 |
| RareKeys | Shared | Original | 0.036883 | 0.004833 | 0.020858 | 2,058 | 640.3 | 1.86 |
| RareKeys | Shared | Exact | 0.038307 | 0.004791 | 0.021549 | 2,064 | 663.5 | 1.91 |
| RareKeys | Shared | Found | 0.041050 | 0.004573 | 0.022812 | 2,065 | 662.4 | 1.91 |
| RareKeys | Pointer | Original | 0.018969 | 0.004857 | 0.011913 | 2,168 | 793.2 | 2.87 |
| RareKeys | Pointer | Exact | 0.019346 | 0.005109 | 0.012227 | 2,169 | 892.8 | 3.16 |
| RareKeys | Pointer | Found | 0.021141 | 0.005137 | 0.013139 | 2,159 | 867.8 | 3.16 |

## Which questions changed?

Among source-present questions, compare the two slots after
Found with those after Exact. Gained means only Found had the
source. Lost means only Exact did. The other two groups retain
or miss it under both. Within is the mean change in savings per
subword inside each group. Contribution weights that change by
the fraction of the 3,072 questions in the group.

| Search | Source in pair | Questions | Shared within | Shared contribution | Pointer within | Pointer contribution |
|---|---|---:|---:|---:|---:|---:|
| Even | Gained | 221 | 0.099099 | 0.007129 | 0.039182 | 0.002819 |
| Even | Lost | 43 | -0.073501 | -0.001029 | -0.046122 | -0.000646 |
| Even | Retained | 939 | -0.000417 | -0.000127 | 0.000565 | 0.000173 |
| Even | Neither | 1,869 | 0.001586 | 0.000965 | 0.001214 | 0.000738 |
| RareKeys | Gained | 91 | 0.115367 | 0.003417 | 0.052913 | 0.001567 |
| RareKeys | Lost | 22 | -0.088379 | -0.000633 | -0.019984 | -0.000143 |
| RareKeys | Retained | 1,064 | 0.000027 | 0.000009 | 0.000135 | 0.000047 |
| RareKeys | Neither | 1,895 | -0.000082 | -0.000050 | 0.000525 | 0.000324 |

On Even, bringing the source in on 221 questions and dropping
it on 43 contributed a net .006100 of the .006938 present gain
for Shared. On RareKeys the corresponding .002784 slightly
exceeded the overall .002743 gain. These are descriptive splits.
The other selected passage can change as well.

## Work and controls

Search is common to the three policies within a search family.
Even uses 1,342 scores including leaves. RareKeys has different
index costs. Exact uses 16 folded keys and cosine comparisons.
Found requires two additional half vectors per record and all
16 original passages, plus exact term comparisons and 16 passes
through the comparator. A 128-dimensional FP16 folded key and a
128-subword uint16 record each take 256 bytes. For 16 candidates
the folded keys take 4,096 bytes, their halves take 8,192 and
the records take 4,096. These are logical inputs, allowing reuse
of search results and the two final records. Storing the halves
costs 24 MiB extra per bank. This test recomputed both halves
of every bank record from raw text to verify each folded key.

Shared uses 637 hidden positions and 352 vocabulary projections
per trial. Pointer uses 127 and 32 plus attention to the 256
record tokens. We reused the verified [F549](../00549-recsa-repeatread/README.md)
Original forecasts, 12,288 per reader, and computed 24,576 new
ones per reader. The two readers shared candidate scoring.
These are workload counts. No timing comparison was made.

Use the [Makefile](Makefile) with a fresh `OUT`, the archived
dependencies under `DATA` and a 4090. Run `make test preflight`,
check the setup evidence, admit and run `make run verify`.
The preflight recovered F548's original held-out ranks, all
F549 first pairs and both readers' forecast traces on 64 original
trials per search. It checked permuted finalists, reversed pairs,
future mutations and scoring boundaries. The 256 separate pilots
saved .103163 bits with the known passage, above the required
.02, versus −.120481 after shifting the records.

A fresh process reproduced both candidate sets, forecasts and
summaries exactly. An independent CPU audit reconstructed scores,
pair choices, Shared mixtures, Pointer probabilities from stored
states, stream intervals, costs and decisions. Both development
suites passed.

These are open stories used in earlier experiments. Their
canonical documents differ from F478's. We checked exact records
and questions against 55,296 F540 fitting and validation windows
and also checked answer windows against the 36,864 F544 windows.
The corpus, gap, resumption signal and bank size remain fixed.
This study leaves the closed exam sealed. A next test is to keep
the scoring rule frozen while increasing candidate diversity
at a fixed total search and reranking budget. Measure whether
better coverage still helps when the new distractors are harder.
