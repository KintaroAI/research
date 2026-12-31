# F470 · Match strength did not protect ordinary text

**All joint tests negative.** [Plan](../tasks/00458-recsa-strength.md)
· [Checks](../tasks/00458-recsa-strength.json) · [Features](../dev/recsa_absolute.py)
· [Study](../dev/recsa_strength.py) · [Tests](../dev/test_recsa_strength.py)
· [CPU audit](../dev/audit470.py) · Source `092e980d` · `exp/00470`

Providing the absolute score of each best match added five
correct first guesses on interrupted passages. Ordinary cost
rose from .00648 to .00966 bits per subword. Learning the
interruption label cut that cost to .00529 on the original
features, still above the .002 limit.

## Same forecasts, two changes

Keep the 12,288 training examples, ten percent interruption
prior, 1,000 optimization steps, code for both forecast endpoints
and evaluation criteria from [F465](../00465-recsa-permit/README.md).
Strength adds absolute match scores to the earlier confidence
features and the relative trust weight. Class predicts interruption
instead of optimizing the final answer's log probability. Both
uses the scores and interruption supervision. New input weights
start at zero. The inference path never sees the label.

| Gate | Lead 4K | Gap 4K | Lead 16K | Gap 16K | Top one | Top ten | Ordinary cost | Eligible cost |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| F465 | 280 | 146 | 278 | 109 | 122 | 438 | .00648 | .16919 |
| Strength | 280 | 149 | 277 | 109 | 127 | 442 | .00966 | .25247 |
| Class | 280 | 151 | 279 | 109 | 122 | 445 | .00529 | .13813 |
| Both | 282 | 149 | 280 | 110 | 121 | 451 | .00758 | .19804 |

Every gate missed the required 162 paired wins at 4K Gap.
Each paired column requires both edits correct, out of 384 stories.
Top one and ten refer to the full vocabulary on all 768 4K Gap edits.
Recent alone answered 40 and 216. Ordinary costs compare to Recent
on 15,360 open positions and the 588 eligible targets.

Strength improved true-name loss 3.586 bits [3.152, 4.025].
Yet ordinary cost had a 95% interval [.00672, .01289].
A single word lost 10.23 bits and 22 lost over two. Class reduced
these to 2.71 and 11. Ordinary cost was [.00376, .00685] for Class
and [.00519, .01019] for Both. Using the actual permission rather
than another story's saved .03742 [−.04872, .11295] for Strength
and .04226 [−.01403, .10234] for Class on eligible words. Both
cost .01764 more. No variant passed the separate personalization
test. Bounds resample stories and whole ordinary windows.

## Verification

Replay F441, F452, F459, F462 and F465's open archives.
A preflight slice initially supplied 128 score rows for 64 labels.
After aligning the last slice, the restored baseline matched its
entire training curve and permission outputs. Fresh replay and
independent CPU recomputation passed. Use the
[Makefile](Makefile) and run `make test preflight run verify OUT=/fresh/path`.
Arrays and scores are in `~/data/research/llm-fundamentals/exp_00470/001_strength/`.
The panels were reused. The small differences in counts are descriptive.
