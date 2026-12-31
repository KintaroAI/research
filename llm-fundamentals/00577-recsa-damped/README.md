# F577 · A smaller contribution kept the benefit of value-selected memory

**Retention, selection and safety passed on different stories.**
[Plan](../tasks/00565-recsa-damped.md) · [Checks](../tasks/00565-recsa-damped.json)
· [Reader](../dev/recsa_damped_read.py) · [Search](../dev/recsa_damped_search.py)
· [Pilot](../dev/recsa_damped_pilot.py) · [Scores](../dev/recsa_damped_score.py)
· [Runner](../dev/recsa_damped.py) · [Tests](../dev/test_recsa_damped.py)
· [CPU audit](../dev/audit577.py) · Source `a4e0724f` · Tag `exp/00577`
· [Verified outcomes](/home/user/data/research/llm-fundamentals/exp_00577/001_damped/verified.json)

**A compact reader using 26.89% of the extra memory for old
keys and values saved .02546 bits per interrupted subword**
[.02438, .02657]. It kept 104.9% of the saving from protected
Full and 109.1% of the gain associated with the earlier passage.
On intact text the average cost was .00016 extra bits per
subword [−.00004, .00036], inside the .001 limit.

In each quartet of older positions, keep the largest value vector
and its exact key. First protect the original forecast as in
[F568](../00568-recsa-headcache/README.md). Then give the protected
reading two thirds of the final probability and the original
forecast one third. F568 exceeded the intact limit with the
protected reading alone.

| Savings vs Age4, bits per subword | Interrupted | Earlier text removed | Intact |
|---|---:|---:|---:|
| Full | .03450 | .00950 | −.00227 |
| Value | .04656 | .00385 | −.01531 |
| Shift | .02199 | .00325 | −.00545 |
| Protected Full | .02428 | .00782 | .00007 |
| Protected Value | .03235 | .00964 | −.00083 |
| Protected Shift | .01659 | .00567 | −.00038 |
| Mixed Full | .01791 | .00572 | .00021 |
| **Mixed Value** | **.02546** | **.00750** | **−.00016** |
| Mixed Shift | .01259 | .00426 | −.00004 |

Positive savings indicate lower log loss. The frozen Age4 reader
cost 2.91868, 2.91894 and 2.47364 bits per subword respectively.
For context, Mixed Value's interrupted cost of 2.89322 remains
well above [F558](../00558-recsa-protected/README.md)'s adaptive
local reader at 2.74291 and its protected short prompts at
2.67176 on these stories. Those methods recompute different
short contexts. This test asks how to improve an existing
long-history reader while storing fewer old keys and values.

## What did selection add?

After subtracting savings on Removed, Mixed Value gained
.01796 [.01691, .01905] bits per subword. Protected Full
gained .01646 [.01567, .01730]. Mixed Value's point retention
exceeded the required 80% for both the Interrupted saving
and this difference. Its paired margins over 70% of protected
Full were .00847 [.00782, .00913] and .00644 [.00579, .00710].

**Shift** keeps the same offset counts but swaps them between
adjacent groups of four. Mixed Value saved .01287 [.01198,
.01377] over Mixed Shift and .00964 [.00874, .01056] after
subtracting the difference on Removed. Both exceeded the
.005 selection requirements and had positive lower bounds.
At matched mixture strength Value saved .00755 [.00693, .00818]
over Full. Protected Value saved .00807 [.00736, .00879] over
protected Full before mixing. All intervals use 5,000 paired
draws by complete story triplet, seed 5771.

## Cost of protection

The smaller contribution gave up .00689 bits of interrupted
savings per subword compared with protected Value. The latter
had an intact cost of .00083 [.00054, .00111], still too
uncertain to clear the .001 safeguard. The mixed estimate met
the safeguard on both controls, including the upper bound on
mean extra cost.

| Mixed Value versus Age4 | Interrupted | Removed | Intact |
|---|---:|---:|---:|
| Top choices fixed | 589 | 436 | 464 |
| Top choices lost | 383 | 394 | 416 |
| Higher cost on individual IDs of 262,144 | 156,638 | 160,640 | 167,365 |
| Higher cost on stories of 2,048 | 130 | 409 | 1,125 |
| Worst loss in bits per ID, rounded | .03314 | .03314 | .03314 |

Raw Value's worst loss was 12.04 bits on Interrupted. The
individual protection limits the size of losses. Small losses
remain common even where the average gain is positive.

## Different stories with the same distractors

Use the [F558](../00558-recsa-protected/README.md) open panel.
All 2,048 reporting documents and final 128-ID sequences are
different from F568. Both panels use the same filler windows,
word locator, model seed and artificial interruptions. F558
previously tested a separate prompt-based reader here. This is
a check on different stories under familiar conditions.

For Interrupted, move the original prefix 3,072 to 15,360
subwords into the past. For Removed, substitute filler for the
prefix. For Intact, leave the story together. Each layout has
262,144 next-subword questions. Each sees the true earlier
words. No future target, gap label, desired word or availability
flag enters retrieval.

At all 128 questions, use the fixed index from
[F552](../00552-recsa-grid/README.md). The last 32 visible
subwords query a content tree over 1,024 positions in the
first 15,744. Width eight requires 126 comparisons per lookup
or 33,030,144 per layout. Intact and Removed have identical
locator inputs, so we reuse their selections. This approach
queries 32 times as often as F558. It uses the earlier
age-based reader, without F558's multiple short prompts.

## Readings and protection

Keep Age4's history unchanged. Replace one old summary at the
current question only. Full uses its selected aligned group
of 32 with weight ¼ per position. Value keeps the key and
value at the largest squared value norm in each consecutive
quartet per head and layer. Shift swaps those selection offsets
between adjacent quartets. Each selected position in both
compact rules has weight one. The original group of eight keeps
virtual ages 128 through 121. All its neighbors move by the same
amount. For old means spanning fewer than 32 all rules use
the same eight originals. See [F559](../00559-recsa-span/README.md)
for the timing and [F568](../00568-recsa-headcache/README.md)
for the physical cache.

The 15,360 oldest positions retain one pair in four under
Value and Shift. The last 384 in the bank keep all pairs.
Each compact cache uses 25,952,256 key and value bytes plus
61,440 offset bytes. Full would keep 96,731,136 key and value
bytes for all positions. This compares storage for reopening.
It excludes the index, full initial pass, active reader states,
ordinary summaries and temporary arrays. No timing claim.

For each reading the [F541](../00541-recsa-floor/README.md)
projection reserves at least 2^(−.05) of Age4's probability
on each of 10,000 IDs. Mix adds two thirds of the protected
distribution to one third of Age4's. The worst extra cost
for any ID is therefore at most −log₂((1 + 2 × 2^(−.05))/3),
or .033141 bits rounded up. The mixing weight is fixed before
this comparison. Convexity of log loss puts its mean added
cost on F568 at most two thirds of protected Value's. Scaling
F568's upper endpoint gives .000952 bits, leaving room under
the .001 allowance on that development panel. This argument
does not guarantee the same average on different stories.

## Why this reproduction uses two devices

One setup check caught a difference in BF16 lookup results.
On the first 32 reporting histories, running F558's original
four lookups on a 3090 changed seven winning addresses on
Interrupted and four on Removed, 11 of 256. The original
4090 matched all 256, including the original keys and queries.
See the [device check](/home/user/data/research/llm-fundamentals/exp_00577/gpu-adjustment.log).
Keep the 4090 for indexing and searching. Preserve F558's
batch shape for the four shared queries. All reader outputs
use the 3090 as in F568.

## Qualification

The panel had 3,550 measured repetitions in 1,337 reporting
stories, exceeding 2,000 in 800. Reopening a supplied address
on 64 separate pilot questions saved 1.354 bits against Age4
and 1.280 against a displaced address. Each needed .10. Check
all three readings and Age4 against separate single-question
calls at every offset of a pilot triplet. All 1,536 BF16 logit
vectors matched exactly. Check actual compact cache entries,
selection offsets, traversal, normalization and both loss bounds.

The first suffix check compared all 128 selected offsets, including
later choices after the edited text became visible. It stopped at
that assertion. The corrected check compares each query and
earlier choices through its cutoff. Changing unseen suffixes at
four points in each layout left the past addresses, selected
offsets and forecasts identical.

Use the [Makefile](Makefile) with a fresh OUT, F558 and F568
archives and prerequisites. Use CUDA device order 3090 then
4090. Run `make test preflight`, inspect and admit, then
`make run verify`. Keep addresses and comparison counts, compact
selection offsets, actual target and peak logits, normalization
terms, scales, first choices, full samples and digests for the
remaining forecasts. CPU verification checks original text,
exclusions, sampled rankings and value choices, probabilities,
costs and paired decisions. No updates or closed exam.

Every original F558 lookup matched on the reporting panel.
The search reproduced 16,384 distinct bank and question
combinations, 24,576 including Intact's duplicate lookups.
Fresh replay matched every stored array and digest. The
independent CPU audit and both development suites passed.
