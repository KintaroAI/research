# F588 · Detecting a return within one story

[Plan](../tasks/00576-recsa-wholejoin.md) · [Checks](../tasks/00576-recsa-wholejoin.json)
· [Verified results](/home/user/data/research/llm-fundamentals/exp_00588/001_wholejoin/verified.json)
· [Runner](../dev/recsa_wholejoin.py) · [Selection](../dev/recsa_wholejoin_data.py)
· [Scoring](../dev/recsa_wholejoin_score.py) · [Tests](../dev/test_recsa_wholejoin.py)
· [CPU audit](../dev/audit588.py) · Source `353f7f60` · Tag `exp/00588`

**The passage helped, but the detector missed the 80% target.**
Keeping source and continuation together in one story retained
a clue in the recent history. The last sentence of the interruption
came from the beginning of that very story. The learned detector
still recovered **74.26%** of the source benefit while using
**24.04%** of Original's calls on unchanged text.

Adding up 32 recent prediction costs recovered 70.96%, compared
with 58.00% for the single most surprising token. The learned
alarm again had no clear advantage over the sum.

## Why repeat the test?

[F586](../00586-recsa-period/README.md) guaranteed a return
after a period. But in 565 of the 768 scored spans, the 128-token
evaluation continued past a double newline. A new story could
make a detector fire again or obscure what helped on the
original story.

This time a single story must contain the whole source A and
continuation C. We joined the first 32,000 distinct nonempty
stories of open TinyStories shard 43 with double-newline ID
2311 after separate F257 tokenization. We rejected any candidate
with that ID anywhere in A or C. The token just before A and the
last token in A must both end in a period. C starts with a token
beginning in whitespace followed by an ASCII capital letter.

* In each successive 512-token window from ID 65,536, draw a
  candidate offset from zero through 383 with seed 5881.
  Use the nearest eligible offset and the valid source width
  closest to 128 within 96 to 160 tokens. Resolve ties toward
  the earlier cut and shorter source. Skip ineligible windows.
* In **Intact**, leave B A C unchanged. In **Interrupted**,
  transpose the 4,096 tokens B with A to produce A B C.
  **Removed** replaces only that distant A with unrelated
  earlier text of the same length. The return after B still
  follows a full stop. An earlier splice can cut words.
* Keep all weights and thresholds frozen. The reader gets
  real preceding tokens, with no signal of the return time.
  Score all 128 IDs of C starting with the first. Count all
  16 call opportunities in the 512-token window. A contact
  requires at least one lookup issued during C with any
  overlap between the selected 128 tokens and the earlier A.

### What each rule can use

Every 32 new tokens, **Original** permits a lookup when 512
recent tokens have accumulated less than a four-bit lead over
a shorter context of 96. **Four** also requires the adaptive
local reader to have a four-bit advantage over the 512-token
reader. The [F582](../00582-recsa-changeprice/README.md)
alarms retain every Four call. They can recover other permitted
lookups based on the last 32 observed prediction costs.

**Detect** uses a logistic classifier over summary statistics of
these costs and differences between three local context lengths.
**Peak** uses the largest cost from the 512-token local reader,
**Total** the sum, and **Suffix20** the largest suffix advantage of
96 over 512 tokens. Each received an equal allowance of 20% on
separate calibration data. Their actual spending can vary here.

We measure bits saved per predicted token over **Never**, which
skips remote passage lookups and still has exact continuation
votes from long history. Subtract the Removed saving to estimate
how much depended on the original source. **Anchor** restricts
both its local reader and votes to the most recent 512 tokens.

## What did the retrieved source add?

| Rule | Interrupted saving | Removed saving | Difference | Retained | Contacts | Calls interrupted | Calls intact |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original | .008883 | −.000109 | .008992 | 100.00% | 1,083 | 11,616 | 8,936 |
| Four | .001228 | .000009 | .001220 | 13.56% | 140 | 776 | 142 |
| Two | .002168 | −.000007 | .002176 | 24.20% | 229 | 1,299 | 275 |
| Positive | .003685 | −.000028 | .003713 | 41.29% | 426 | 2,689 | 936 |
| Tail | .001213 | .000031 | .001183 | 13.15% | 141 | 383 | 89 |
| Pace | .003344 | −.000012 | .003356 | 37.32% | 728 | 4,003 | 3,475 |
| **Detect** | **.006668** | **−.000010** | **.006678** | **74.26%** | **841** | **4,053** | **2,148** |
| Peak | .005217 | .000001 | .005216 | 58.00% | 666 | 3,477 | 2,056 |
| Total | .006369 | −.000011 | .006381 | 70.96% | 798 | 3,959 | 2,224 |
| Suffix20 | .004627 | .000007 | .004621 | 51.38% | 725 | 3,898 | 2,428 |

### When did it help?

| Interrupted saving | First 32 | Second 32 | Third 32 | Last 32 |
|---|---:|---:|---:|---:|
| Original | .01090 | .01462 | .00647 | .00354 |
| Four | .00074 | .00274 | .00111 | .00033 |
| Detect | .00648 | .01330 | .00509 | .00179 |
| Peak | .00600 | .00994 | .00334 | .00159 |
| Total | .00644 | .01268 | .00524 | .00112 |

Detect saved .006668 [.005350, .008059] on interrupted text.
After subtracting Removed the saving was .006678 [.005386, .008016].
Both cleared .005. Original's corresponding net saving was
.008992 [.007466, .010600]. The margin over retaining 80% was
**−.000516 [−.001024, .000001]**. This is a point failure.

On intact C the detector saved .000204 [−.000089, .000590]
against Anchor, clearing the .002 harm limit. Its remaining call
allowance against 25% of Original was .0560 [−.0086, .1217]
per window. The lower bound also missed here. We used the fixed
5,000 paired circular draws of 64-window blocks with seed 5792.

The first 32 tokens kept just 58.49% of Original's net gain.
On interrupted C, Detect lost probability to Anchor in 697
windows, compared with 664 for Original. Its raw gains across
the four phase groups were .00624, .00781, .00610 and .00654.
The alarms requested identical lookups for Interrupted and
Removed. [Descriptive paired contrasts](/home/user/data/research/llm-fundamentals/exp_00588/contrast.py)
put Detect over Peak at .001462 [.000783, .002220] and Detect
over Total at .000297 [−.000248, .000827]. These controls had
equal calibration allowances, different actual call counts and
no correction for multiple comparisons.

## The introduction was still visible

Swapping A with its preceding 4,096 tokens left the start of
the same story immediately before C, whether A was available
or removed. Across the 1,536 windows, the reader retained at least
four such tokens, with a median of 17. It retained at least 32
in 622 windows. All 31,999 double-newline tokens in the stream
were story boundaries. This is closer to recovering a missing
passage inside the current story than switching back after
an unrelated one.

| Same-story tokens still present | Windows | Original net saving | Detect net saving |
|---|---:|---:|---:|
| 1 to 31 | 914 | .009560 | .007835 |
| 32 to 95 | 234 | .015181 | .009559 |
| 96 or more | 388 | .003922 | .002214 |

These [subgroups](/home/user/data/research/llm-fundamentals/exp_00588/prefix.py)
are exploratory. In F586, 584 of 768 A spans crossed a separator.
Only 36 kept both A and C in one story. The stories, offsets and
eligible widths also changed. These panel comparisons cannot
isolate the effect of a visible prefix. The direct follow-up
[F589](../00589-recsa-topicjoin/README.md) holds the first 768
source and continuation pairs fixed and shifts the recent
background to end in a different story.

## Checks and limits

From 8,261 candidate windows we skipped 6,693 with no valid
combination, reserved 32 pilots and scored 1,536 returns across
1,413 distinct story segments. The four phase groups had 377,
385, 405 and 369 cases. Source widths ran from 96 to 152 with
median 122. [Layout checks](/home/user/data/research/llm-fundamentals/exp_00588/layout.py)
place the median story length at 360 tokens for these windows.
Selection favors longer stories. [F466](../00466-subword-keypairs/README.md)
also used this open shard for evaluation. The 128-token spans
immediately before and after the cut had no exact matches in
F257 training or report data or among F564 ending targets.
This does not exclude shorter repeats or related stories.

The known-source pilot saved .858622 bits per token over displacement,
above .015. The mean and largest absolute discrepancies against
manual attention were .01965 and .171875, within .03 and .5.
Changing the second half of each pilot window left earlier
predictions, addresses and calls unchanged through the decision
at position 256. Synthetic fixtures covered separators, shifts
and decision thresholds.

Fresh replay matched. Independent CPU code rebuilt the 32,000
stories, selection, shifts, replacement texts, lookup requests,
votes, mixtures, contacts, intervals and decisions. It checked
all prompt hashes and sampled tree searches. Both development
suites passed. The closed exam stayed sealed.

For reproduction use the [Makefile](Makefile), fresh `OUT`,
the pinned archives in `DATA`, `g++` and RTX 3090. Run
`make test preflight`, check admission, then `make run verify`.
These are forecast and call measurements from replay. The
reader still priced every alternative. No timing claim follows.
