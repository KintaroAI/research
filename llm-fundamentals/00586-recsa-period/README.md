# F586 · Can local surprise reveal a return after a full stop?

[Plan](../tasks/00574-recsa-period.md) · [Checks](../tasks/00574-recsa-period.json)
· [Verified results](/home/user/data/research/llm-fundamentals/exp_00586/001_period/verified.json)
· [Runner](../dev/recsa_period.py) · [Sentence selection](../dev/recsa_period_data.py)
· [Scoring](../dev/recsa_period_score.py) · [Tests](../dev/test_recsa_period.py)
· [CPU audit](../dev/audit586.py) · Source `493ef913` · Tag `exp/00586`

**Retrieval helped after a clean sentence boundary. The 80%
retention test was inconclusive.** The frozen detector saved
.025260 bits per subword attributable to the distant source,
**85.82%** of the less restrictive reader's savings. On unchanged
text it used **1,159 of 5,721** calls, or 20.26%. The lower end
of the paired interval narrowly missed the retention requirement.

A single highly surprising token was a weaker signal here. That
rule kept **70.41%** at similar spending. Simply summing local
prediction costs over 32 tokens kept **82.31%**. The sum is a
stronger simple comparison for future tests.

## A less conspicuous interruption

[F579](../00579-recsa-permute/README.md) and [F584](../00584-recsa-transfergate/README.md)
could interrupt a story in midword. A torn word could surprise
the reader enough to trigger retrieval. Here a sentence can end
normally before the return, even after interruption.

* Original text reads **B A C**. The source A ends in a period,
  as does the preceding 4,096-token stretch B. The first token of
  C begins with whitespace and a capital ASCII letter. The 32
  tokens on either side of the A to C cut contain no story separator.
* Interrupted reads **A B C**. Removed replaces only that distant
  A with earlier text of the same length. Intact preserves **B A C**.
  The reader receives previous true words as usual. The clock
  ticks every 32 subwords and receives no hint of the return.
* We score the first 128 tokens of C from all 768 matched triples.
  Calls count **all** 16 opportunities in each 512-token window,
  including those outside C. A contact requires at least one
  lookup issued within C whose 128-token passage overlaps A.

Keep [F582](../00582-recsa-changeprice/README.md)'s weights and
thresholds. **Original** considers a lookup if the long local
context has accumulated less than a four-bit advantage over
the shorter one. **Four** additionally requires four bits of
evidence that adapting local context helps. **Detect**, **Peak**,
**Total** and **Suffix20** each keep all Four calls and can restore
other Original calls. Detect uses a fitted classifier over recent
prediction costs. Peak compares the most surprising of the last
32 tokens with a fixed 14.224296-bit cutoff. Total sums costs.
Suffix20 uses the largest recent cumulative advantage of the
shorter context. Each got the same 20% allowance on separate
calibration data. No thresholds changed here.

Savings are bits per predicted token over **Never**, which skips
passage lookups and still uses exact continuation votes from
long history. Subtract the saving on Removed to estimate the part
attributable to having the source. **Anchor** uses only the recent
512 tokens, including for continuation votes.

## Results

| Rule | Interrupted saving | Removed saving | Difference | Retained | Contacts | Calls interrupted | Calls intact |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original | .029757 | .000325 | .029433 | 100% | 541 | 7,422 | 5,721 |
| Four | .014071 | .000400 | .013670 | 46.45% | 380 | 3,486 | 47 |
| Two | .015514 | .000611 | .014903 | 50.64% | 408 | 3,757 | 118 |
| Positive | .018790 | .000561 | .018229 | 61.93% | 452 | 4,339 | 596 |
| Tail | .014416 | .000500 | .013916 | 47.28% | 381 | 1,674 | 29 |
| Pace | .009902 | .000429 | .009473 | 32.19% | 304 | 2,297 | 2,068 |
| **Detect** | **.026048** | **.000787** | **.025260** | **85.82%** | **517** | **4,608** | **1,159** |
| Peak | .021231 | .000509 | .020722 | 70.41% | 495 | 4,483 | 1,122 |
| Total | .025034 | .000807 | .024227 | 82.31% | 505 | 4,575 | 1,201 |
| Suffix20 | .021247 | .000463 | .020784 | 70.62% | 477 | 4,494 | 1,218 |

Detect cleared the .005-bit gain floor on interrupted text
[.022464, .029871] and after subtracting Removed [.021635, .029099].
Original's corresponding net saving was .029433 [.024723, .034430].
Detect's margin over 80% was **.001714 [−.000157, .003500]**.
Its intact expense over Anchor was .000024 [−.000169, .000196],
below .002. Its remaining call allowance was .353 [.266, .440]
per window relative to a quarter of Original's intact calls.
Only the lower bound on retention missed. We used 5,000 paired
circular bootstrap draws of 64-window blocks, seed 5792.

Calls on Interrupted and Removed were identical for each schedule.
On interrupted C, Detect lost probability relative to Anchor
in 78 windows. Peak did so in 76, as did Original.

| Savings on Interrupted over Never | First 32 | Second 32 | Third 32 | Last 32 |
|---|---:|---:|---:|---:|
| Original | .04713 | .04343 | .02132 | .00715 |
| Four | .00548 | .02491 | .01783 | .00806 |
| Detect | .02738 | .04834 | .02082 | .00765 |
| Peak | .01989 | .03920 | .01854 | .00729 |
| Total | .02640 | .04555 | .02062 | .00756 |

Detect still gave up substantial savings on the first 32 tokens.
In the four phase groups its overall savings were .02346, .02830,
.02642 and .02564.

### Why the simple control matters

In [descriptive paired contrasts](/home/user/data/research/llm-fundamentals/exp_00586/contrast.py),
Detect's net advantage over Peak was .004538 [.002497, .006862].
It spent 37 additional intact calls and 125 additional interrupted
calls. Against Total its advantage was .001034 [−.000145, .002335].
We cannot establish a benefit for fitting a classifier over adding
up recent costs. The comparisons share calibration allowances,
with different realized spending and no adjustment for multiplicity.

The first 32 returning IDs exclude the separator. There Detect
retained .027063 of Original's .046575 net saving, compared to
Peak's .019498 and Total's .025668. A separator eventually appears
in 565 of the 768 scored spans. Among the remaining 203, the
128-token net savings were .023271, .019589 and .022560 respectively.
These are exploratory checks. No windows were dropped from the test.

## Checks and limits

We took the first 9,000 distinct nonempty stories on open
TinyStories shard 45, encoded each separately with F257 and joined
them with a double newline. [F478](../00478-subword-lexbank/README.md)
also used this shard for evaluation. Exact 128-ID spans immediately
before and after all selected cuts had zero matches in F257 train,
F257 report or the ending targets from F564. That check allows
related stories and shorter repeats. It also uses fixed widths
for the overlap check even when A has a different length.

Starting at position 65,536, each of the first 800 windows supported
a valid cut. We reserved 32 for preflight. For the rest, we picked
the eligible boundary closest to a random clock proposal in the
first 384 positions. The four phase groups contained 174, 204, 193
and 197 windows. A ranged from 96 to 154 tokens with median 128.
A period and initial capital do not ensure grammatical or topical
continuity. The earlier splice 4,096 positions back may still cut
through words. Stories, source widths, positions and hardware also
changed from F584. Peak's smaller retained fraction reflects a larger
Original gain. Peak saved .020722 here versus .019717 there.

The 128-case supplied-address pilot saved .858622 bits per token
over displacement, above .015. Mean absolute logit disagreement
against manual attention was .01965 with maximum .171875, within
.03 and .5. Changing the final 256 targets on all 32 pilot windows
preserved earlier prices, votes, addresses and calls through the
decision at position 256. The RTX 3090 used this pilot and local
reproduction. Price identity across devices was outside this test.

Fresh forecasts and scores matched. An independent CPU audit
rebuilt all 9,000 stories, cuts, rotations and replacement sources,
checked prompt hashes, sampled tree traversals, every price, vote,
request, contact, interval and decision. The descriptive contrasts
use the same paired draws and cross-check each net interval.
Both development suites passed. No training or closed exam.

To reproduce, use the [Makefile](Makefile) with a new `OUT`,
the pinned archives in `DATA`, `g++` and the RTX 3090. Run
`make test preflight`, check admission, then `make run verify`.
The reader priced every alternative for replay. Calls measure
what each policy requested. They give no direct timing result.

**Next** compare Detect with Total on a larger matched sample
with clean and arbitrary cuts from the same stories. Include a
separate first-32 target and confirm live cost at matched spending.
