# F539 · Visible words distinguished questions but rarely improved selection

**Negative on both reader tests and both first-hit tests.**
[Plan](../tasks/00527-recsa-visible.md) · [Checks](../tasks/00527-recsa-visible.json)
· [Runner](../dev/recsa_visible.py) · [Evidence](../dev/recsa_visible_loss.py)
· [Scoring](../dev/recsa_visible_stats.py) · [Fixtures](../dev/test_recsa_visible.py)
· [CPU replay](../dev/audit539.py) · Source `a1ac407a` · Tag `exp/00539`
· [Verified data](/home/user/data/research/llm-fundamentals/exp_00539/001_visible/verified.json)

A frozen language model helped identify which of eight earlier
passages went with the observed question. Using the actual
question produced **13 more strict reader wins** than exchanging
questions in the extra scoring step. But adding this signal
to cosine lost nine wins against cosine alone. With the stored
Key scalar the gain was only two over Key.

## Ask the model to predict words already observed

Keep [F533](../00533-recsa-branchread/README.md)'s recursive
Residual tree and its eight finalists fixed. For each, join the 24
wordpieces on either side of its center, a neutral center and the
last 32 visible question tokens, preserving order. Replace every
[F441](../00441-recsa-locate/README.md) detected name, including
the center, with the mean of [F258](../00258-subword-dense/README.md)'s
10,000 input embeddings. This extra reader sees 81 vectors. Score
the question causally, skipping the first four losses at the join
and every masked target. Keep all those positions as context.
Sum the remaining log probabilities in nats. Subtract the mean of
the eight sums for the question.

**Raw** uses the [F520](../00520-recsa-mining/README.md) Hard
cosine divided by .07. **Evidence** adds one quarter of the score
above. **Key** adds [F526](../00526-recsa-keyprior/README.md)'s
stored scalar to Raw. **Combined** adds the same quarter-weighted
evidence to Key. **Prior** uses only that stored scalar. Exchange
rotates the questions by 192 stories within the same stratum
for the additional likelihood alone. The original search and
next-token reader keep the real question.

The evaluator supplies the question time. The winning group
of eight opens in Age4 with apparent ages 128 to 121. A group
already inside the exact band keeps Age4. Both edits get the same
choice. A **strict win** requires the right name to beat the
alternative under each edit. **First** compares to all 10,000
tokens. Both first requires a first choice under each edit.

## The strongest choice among eight

These are [F528](../00528-recsa-openings/README.md)'s original
384 open cases. Early introduces the character near an opening.
Later introduces one away from a nearby break. Match the two
stories of each of 192 sets on names and several context factors.
The correct aligned group was present 235 times. On 159 of those
the reader succeeded when given the address.

| Method | Group hit | Exact position | Early wins | Later wins | Strict /384 | First /768 | Both first |
|---|---:|---:|---:|---:|---:|---:|---:|
| Raw | 127 | 106 | 69 | 29 | 98 | 116 | 33 |
| Evidence | 117 | 98 | 64 | 25 | 89 | 109 | 30 |
| Evidence exchange | 103 | 84 | 57 | 19 | 76 | 88 | 22 |
| Prior | 101 | 67 | 62 | 11 | 73 | 95 | 22 |
| Key | 138 | 114 | 78 | 26 | 104 | 116 | 33 |
| Combined | 137 | 112 | 77 | 29 | 106 | 117 | 34 |
| Combined exchange | 115 | 86 | 68 | 20 | 88 | 107 | 28 |
| Full Scan Key | 163 | 138 | 88 | 31 | 119 | 122 | 34 |

With likelihood alone as a diagnostic ranking, the correct group
came first 86 times against 39 under exchange. These two rankings
had no reader test. Combined left 53 usable groups in the beam
unchosen, 27 Early and 26 Later. No strict reader win came from a
missed group. Full Scan Key searched outside this shortlist.

## Paired changes

| Difference | Group hits [95%] | Strict wins [95%] | Wins added / lost | Early / Later net |
|---|---:|---:|---:|---:|
| Evidence vs Raw | −10 [−24, 4] | −9 [−21, 3] | 12 / 21 | −5 / −4 |
| Evidence vs its exchange | +14 [−2, 30] | +13 [1, 26] | 28 / 15 | +7 / +6 |
| Combined vs Key | −1 [−14, 12] | +2 [−8, 13] | 15 / 13 | −1 / +3 |
| Combined vs its exchange | +22 [8, 37] | +18 [6, 31] | 28 / 10 | +9 / +9 |
| Combined vs Full Scan Key | −26 [−43, −9] | −13 [−27, 1] | 17 / 30 | −11 / −2 |

Require eight additional strict wins over **both** the base and
its exchange, no net Later loss and positive lower bounds. Apply
the same tests to ten additional group hits. Use 5,000 paired
resamples of 192 complete sets, seed 5282. Each method missed
its target against its own base. The difference from exchanging
questions shows a signal, though exchanging can also disrupt a
good baseline.

The fixed coefficient substantially changed the ordering.
The median within-list range was 3.10 for the scaled cosine and
4.69 for the added score after multiplying by .25. Evidence
changed 142 of 384 Raw choices. Combined changed 129 of 384 Key
choices. These descriptive ranges suggest checking calibration
on separate shortlists before deciding how strongly to weight the
signal. No weight sweep was run here.

## Work, checks and limits

Across 384 questions the saved tree search used 46,142 scores
over 244,954 candidate records. Each likelihood pass added
3,072 candidate sequences, 248,832 input positions and 86,016
full vocabulary projections, of which 83,568 target prices
counted. F258 added 6,764,544 parameters, 27,058,176 FP32 bytes.
Run this scoring once per masked question and repeat for its
exchange. Share the two passes across methods and edits. Five
additional Age4 policies requested 1,920 story reads. Reusing
identical addresses within each story left 886, or 1,772 edited
prompts per pass. Raw, Key and Scan use archived reader results.
This is an expensive fixed amount of extra work per query.

Use the [Makefile](Makefile) with a fresh OUT on the RTX 3090.
Run `make test preflight`, inspect and admit, then `make run verify`.
On 512 familiar F441 training pairs in consecutive sets of eight,
the direct likelihood score chose the right source 432 times and
11 after exchanging questions. This is a setup check. The real
shortlists have harder alternatives. Mask equality, changed
suffixes, causal prefix scores, earlier beam choices, the 32
pilot controls and sampled Raw and Key forecasts passed.
Fresh GPU replay matched. CPU hidden states differed by at most
.00050, within .001. Independent CPU reconstruction of masked
windows, scorer states, log probabilities, choices and paired
outcomes passed, as did both development suites. This reused
panel tests selection at a supplied question time. It cannot
establish a natural trigger, transfer or inference speed.
