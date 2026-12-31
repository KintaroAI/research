# F589 · How much does a nearby introduction matter?

[Plan](../tasks/00577-recsa-topicjoin.md) · [Checks](../tasks/00577-recsa-topicjoin.json)
· [Verified results](/home/user/data/research/llm-fundamentals/exp_00589/001_topicjoin/verified.json)
· [Paired audit](/home/user/data/research/llm-fundamentals/exp_00589/verify.log)
· [Runner](../dev/recsa_topicjoin.py) · [History](../dev/recsa_topicjoin_data.py)
· [Scoring](../dev/recsa_topicjoin_score.py) · [Tests](../dev/test_recsa_topicjoin.py)
· [CPU audit](../dev/audit589.py) · Source `be35fe69` · Tag `exp/00589`

**The distant source mattered 6.6 times as much when the local
story introduction disappeared.** On the same 768 continuations,
Detect's source-specific saving rose from .006568 to .043154
bits per token. The paired increase was .036586 [.033367, .039539].

Prediction was still much harder overall. Detect cost 2.8373
bits per token with the introduction and 3.2552 after another
story. The increase was .4178 [.4040, .4311]. The reader without
passage lookups lost .4555. A relevant nearby prefix was worth
far more than the reader could recover with extra retrieval.

**Detect's preset spending test was inconclusive.** All point
criteria passed, but uncertainty on intact calls crossed the
25% limit. The simple Peak alarm cleared every threshold, as did
Four and several related controls. Their results depended on
which background came just before the return.

## Same return, different recent text

[F588](../00588-recsa-wholejoin/README.md) kept the source A and
128-token continuation C inside one story. Moving A back by
4,096 positions left the story introduction immediately before C.
Here we reuse exactly the first 768 evaluation windows and 32
pilots, preserving every A and C, clock phase, location and
reader. The unedited Intact control stays fixed.

On Interrupted, move the end of the intervening 4,096 tokens
back to the last full stop before the preceding story separator.
Shift the earlier history back by the same distance, **5 to 740
tokens, median 19**. C now follows a full stop in another story.
As before, repeat with A replaced by unrelated earlier text of
equal length, taken just before the shifted history. This Removed
control preserves the same recent history. Its call decisions
are identical to Interrupted.

Each net saving below is the saving over Never on Interrupted minus
the saving over Never on Removed. Never skips passage lookups
while still using exact continuation votes from long history.
The [paired contrasts](/home/user/data/research/llm-fundamentals/exp_00589/paired.py)
use the same 5,000 circular bootstrap draws of 64-window blocks,
seed 5792. Positive changes mean greater benefit from the distant
source after shifting the recent background.

| Rule | With introduction | After another story | Change and 95% interval |
|---|---:|---:|---:|
| Original | .008808 | .039923 | +.031115 [.027719, .034484] |
| **Detect** | **.006568** | **.043154** | **+.036586 [.033367, .039539]** |
| Peak | .004780 | .042832 | +.038052 [.035062, .040631] |
| Total | .006478 | .043708 | +.037230 [.034132, .039986] |
| Four | .001278 | .040346 | +.039068 [.035872, .042113] |

For Detect, the fraction of C covered by a lookup increased from
30.40% to 73.42%. Its calls over the complete interrupted windows
rose from 2,034 to 5,728. The extra net saving on the first
32 tokens was .011133 [.005175, .016874]. The shifted task offers
more opportunity for memory to help and gives the reader a
stronger cue to try it. The shift also changes which pieces of
earlier history fall in the search grid. It does not isolate
the introduction alone.

### Frozen choices

We reuse [F582](../00582-recsa-changeprice/README.md)'s weights,
allowances and thresholds. Every 32 tokens, Original permits
passage retrieval unless the 512-token recent view has a four-bit
lead over 96. Four also requires four bits favoring adaptive
local prediction. The alarms keep every Four request and may
recover other Original calls based on the previous 32 observed
prediction costs. Detect uses a fitted classifier. Peak uses the
largest cost, Total the sum, and Suffix20 the strongest recent
advantage of the shorter context. The reader receives real
preceding tokens without any announced return.

Savings are bits per token over Never on the first 128 returning
tokens. A contact means a passage issued during C overlapped A.
Call counts cover all 12,288 opportunities per condition, including
the unscored portion of each 512-token forecast.

## What did the retrieved source add?

| Rule | Interrupted saving | Removed saving | Difference | Retained | Contacts | Calls interrupted | Calls intact |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original | .040317 | .000394 | .039923 | 100.00% | 720 | 7,916 | 4,469 |
| Four | .041855 | .001510 | .040346 | 101.06% | 696 | 4,941 | 65 |
| Two | .042095 | .001446 | .040649 | 101.82% | 704 | 5,054 | 130 |
| Positive | .042505 | .001346 | .041159 | 103.10% | 709 | 5,352 | 464 |
| Tail | .041511 | .001474 | .040037 | 100.29% | 690 | 2,792 | 40 |
| Pace | .014710 | .000718 | .013992 | 35.05% | 448 | 2,291 | 1,732 |
| **Detect** | **.044231** | **.001078** | **.043154** | **108.09%** | **716** | **5,728** | **1,088** |
| Peak | .043972 | .001140 | .042832 | 107.29% | 707 | 5,686 | 1,031 |
| Total | .044688 | .000980 | .043708 | 109.48% | 712 | 5,734 | 1,092 |
| Suffix20 | .043464 | .001087 | .042377 | 106.15% | 718 | 5,761 | 1,202 |

### When did it help?

| Interrupted saving | First 32 | Second 32 | Third 32 | Last 32 |
|---|---:|---:|---:|---:|
| Original | .01492 | .06096 | .05617 | .02922 |
| Four | .00896 | .06883 | .06021 | .02943 |
| Detect | .01893 | .06980 | .05883 | .02936 |
| Peak | .02057 | .06970 | .05714 | .02847 |
| Total | .01935 | .07126 | .05933 | .02882 |

**Detect cleared every benefit criterion.** It saved .044231
[.041501, .046931] over Never and .043154 [.040259, .045814]
after subtracting Removed. Both exceeded .005. The net saving
for Original was .039923 [.037036, .042661]. Detect retained
108.09%, clearing the 80% floor by .011215 [.010191, .012239]
bits per token. A percentage above 100 is possible because the
broader policy can issue detrimental lookups. Each policy also
updates trust in its chosen mixture over time.

Against Anchor, which restricts both votes and predictions to
512 tokens, Detect lost probability on four interrupted returns
and saved .000178 [−.000186, .000780] on average on intact C.
That clears the .002 harm limit. Spending **1,088 of 4,469**
intact requests left .0381 [−.0410, .1143] calls per window
under the 25% allowance. Only that lower bound missed. Total,
at 1,092 calls, was also inconclusive.

**Peak** cleared every condition with 1,031 intact requests. **Four**
retained 101.06% using 65 intact requests, and **Tail** retained 100.29%
using 40 intact requests. Tail uses just the last two completed blocks of evidence
favoring adaptive local prediction. These simple options are
worth keeping as controls. The same Four rule had retained just
13.56% with the nearby introduction on the full F588 panel.

Detect's savings across clock phase groups were .05612, .04437,
.03804 and .03932. Its advantage in net savings over Peak was
.000322 [−.000378, .001110] and over Total was −.000554
[−.001485, .000465]. These [additional comparisons](/home/user/data/research/llm-fundamentals/exp_00589/contrast.py)
are descriptive, with equal calibration allowances, different
actual spending and no correction for multiple comparisons.
They give no clear evidence that fitting a classifier is necessary.

## Verification and scope

We regenerated the F588 stream from 32,000 distinct open stories
on TinyStories shard 43. The 768 windows had 186, 185, 225 and
172 cases in the four phase groups, with source widths 96 to 152.
The 128 tokens immediately before and after each original cut
had no exact matches in F257 train or report, or among the F564
ending targets. This is reused development text, with related
phrases possible. The closed exam stayed sealed.

On the 128-case preflight, supplying the known source beat
displacement by .858622 bits per token, above .015. Manual
attention differed by .01965 mean and .171875 maximum logit,
within .03 and .5. Changing the final 256 targets on 32 pilots
preserved earlier prices, votes, addresses and calls through the
decision at position 256. Fresh replay matched all results.

The independent CPU audit rebuilt the stories, periods, latest
eligible background ends, requests, votes, blended prices and
intervals. It checked targets and prompt hashes, sampled tree
traversals, F588 archives, matched cut positions and identical
intact prices. Both development suites passed.

Use the [Makefile](Makefile) with a fresh `OUT`, `g++`, RTX 3090
and archives including the F588 replay under `DATA`. Run
`make test preflight`, check admission, then `make run verify`.
These are replayed call counts. No speed measurement follows
from them.

**Next** preserve both cases in the test set. Measure whether
retrieving a story's introduction alongside its later passage
recovers more of the missing local advantage. Include the same
extra tokens from unrelated text and count both reads.
