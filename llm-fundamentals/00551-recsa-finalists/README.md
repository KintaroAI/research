# F551 · Additional correct memories improved actual forecasts

**All four combinations passed.** [Plan](../tasks/00539-recsa-finalists.md) ·
[Checks](../tasks/00539-recsa-finalists.json) ·
[Verified outcomes](/home/user/data/research/llm-fundamentals/exp_00551/001_finalists/verified.json)

The trained comparison from [F548](../00548-recsa-admitted/README.md)
improved predictions over the strong cosine control across both
proposal methods and both frozen readers. On the tree, the main
effect came from **231 stories where the correct record made it
into the two slots only after reranking**. The extra record changed
the forecast in a useful direction. Thirty-six stories lost their
correct record.

## Hold 16 proposals fixed, choose two

Each question follows 128 stored IDs, a gap of 96 and 96 visible
IDs. Score the following 32, observing previous real outcomes.
Each of the 3,072 open questions has a source in one of the two
49,152-record banks. Evaluate a second time without it. Both
readers see only the selected texts and the original cosines.
The address labels stay out of the decision.

Original uses the first two candidates of the old summed-key
tree or RareKeys. Exact ranks the same 16 candidates by FP64
cosine. Found learns from cases where search can retrieve the
source. Forced fits the same number of examples but inserts
the source even on a failed search. Words uses the naturally
retrieved training cases with word features alone.

| Proposal | Selection | First / among two | Shared present / missing | Pointer present / missing |
|---|---|---:|---:|---:|
| Fold | Original | 745 / 977 | .03194 / .00478 | .01447 / .00071 |
| Fold | Exact | 907 / 1,107 | .03551 / .00465 | .01650 / .00136 |
| Fold | Forced | 751 / 947 | .03337 / .00459 | .01764 / .00141 |
| Fold | Words | 1,003 / 1,180 | .03882 / .00564 | .02183 / .00356 |
| Fold | **Found** | **1,138 / 1,302** | **.04174 / .00602** | **.02240 / .00334** |
| Rare | Original | 587 / 1,052 | .03761 / .00616 | .02312 / .00633 |
| Rare | Exact | 927 / 1,094 | .04001 / .00625 | .02348 / .00626 |
| Rare | Forced | 2 / 4 | .00183 / .00246 | −.00040 / −.00065 |
| Rare | Words | 764 / 944 | .03492 / .00532 | .02203 / .00636 |
| Rare | **Found** | **1,023 / 1,157** | **.04209 / .00679** | **.02544 / .00755** |

Savings are bits per subword over Recent, which costs 2.41133.
The two proposal methods spend different work. Their similar
best Shared results provide no evidence for equal runtime.

## What changed over Exact?

Use 5,000 paired story resamples within each source shard. Balanced
averages present and missing equally. Harm counts missing stories
that lost probability relative to Recent.

| Search and reader | Present improvement | Balanced improvement [95% interval] | Harmed, Exact → Found |
|---|---:|---:|---:|
| Fold Shared | .006228 | .003801 [.002766, .004900] | 2,062 → 2,033 |
| Fold Pointer | .005903 | .003941 [.002681, .005306] | 2,198 → 2,120 |
| Rare Shared | .002085 | .001311 [.000554, .002298] | 2,033 → 2,023 |
| Rare Pointer | .001957 | .001623 [.000937, .002377] | 2,157 → 2,124 |

Fold Shared saved .006228 [.004491, .008022] present and
.001374 [.000426, .002347] missing over Exact. The balanced
advantages over Original and Forced were .005518 and .004900.
The table below describes which present examples contributed.
Group membership uses the label after the forecast. The sums of
contributions are rounded.

| True record in two | Stories | Mean change within group | Contribution across all 3,072 |
|---|---:|---:|---:|
| Added | 231 | .08880 | .006677 |
| Lost | 36 | −.04863 | −.000570 |
| Both | 1,071 | −.00009 | −.000030 |
| Neither | 1,734 | .00027 | .000150 |

## Cost and checks

Found reads up to 16 raw records and both half keys in addition
to the original proposal work. Per story, Shared processes 637
input positions and 352 vocabulary projections. Pointer uses
127 positions and 32 projections plus 8,192 memory scores. Reusing
exact matches across the ten pair choices reduced the offline
passage evaluations from 122,880 to 61,415 distinct views,
62,144 after padding. This measures forecast quality only.

Use the [Makefile](Makefile) and fresh OUT on the RTX 4090.
Run `make test preflight`, inspect and admit, then `make run verify`.
The initial setup attempted to use F548 scores in place of sorted
addresses. The permutation check stopped it. In the first admitted
run changing the pointer batch size shifted six of 196,608 control
costs by more than .000002 bits, up to .00000274. Restoring F544's
batch of 32 and requalifying recovered all results within 2e−11.
The rejected attempt produced no results file. Fresh replay matched.
A separate [CPU audit](../dev/audit551.py) reconstructed all priors,
copy predictions, address effects and decisions. Both development
suites passed. This panel was used for development. See
[F553](../00553-recsa-streamrank/README.md) for separate stories.
