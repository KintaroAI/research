# F465 · A learned gate improves first guesses and spends too much on ordinary text

**Primary negative. Evidence for using the particular forecasts passed.**
[Plan](../tasks/00453-recsa-permit.md) · [Checks](../tasks/00453-recsa-permit.json)
· [Training](../dev/recsa_permission_data.py) · [Gate](../dev/recsa_permission.py)
· [Scoring](../dev/recsa_permit_score.py) · [Evaluation](../dev/recsa_permit.py)
· [CPU audit](../dev/audit465.py) · Source `1a0f1e38` · `exp/00465`

**122 of 768 first guesses were correct after a 4K interruption,
up from 40.** On ordinary text the learned gate cost .00648 bits
per subword, over three times the .002 allowance. All three
training mixtures missed a joint requirement.

## How much correction to allow

Freeze the locator, recent reader, retrieved passage and Relative
blend from [F462](../00462-recsa-limit/README.md). Use a small
network to interpolate between its .04-bit safety cap and its
uncapped Typed blend. This gives up the safety guarantee. Only
the same 404 eligible IDs can change probability. The input
contains 16 properties of the two distributions and evidence
weight, with no word identities or question alternatives.

Use 4,096 interrupted training histories, their intact twins and
4,096 ordinary histories. All have eligible answers. No scored
64-ID suffix recurred in this training set. Fit for 1,000 steps
at each interruption prior from identical parameters. Shift
preserves each panel's permissions but moves them half a panel.

## Reused open development tests

First choices and top ten use all 10,000 vocabulary entries.
The paired columns count stories where both edited names beat
their foil. Ordinary loss changes cover all 15,360 positions and
the 588 eligible targets respectively. Positive costs mean harm.

| Prior or reference | First / 768 | Top ten | Lead 4K | Gap 4K | Lead 16K | Gap 16K | Overall cost | Eligible cost |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Recent | 40 | 216 | 283 | 0 | 284 | 0 | 0 | 0 |
| Cap .04 | 40 | 360 | 284 | 92 | 285 | 70 | .00033 | .00849 |
| 1% | 93 | 420 | 283 | 133 | 282 | 99 | .00411 | .10724 |
| **10%** | **122** | **438** | **280** | **146** | **278** | **109** | **.00648** | **.16919** |
| 10% shifted | 118 | 437 | 280 | 139 | 275 | 107 | .01026 | .26798 |
| 50% | 156 | 460 | 277 | 165 | 268 | 115 | .01307 | .34141 |

The primary mixture saved 3.431 bits [3.003, 3.859] on the
interrupted 4K answer and improved top one by 82 [60, 105].
It reached 146 of the required 162 paired wins at 4K and
109 of 110 at 16K. At 50% all four count thresholds passed
at considerable cost on ordinary text. Intervals resample whole
stories or ordinary windows 5,000 times as in F462.

At 10%, ordinary cost was .00648 [.00453, .00850] overall,
.16919 [.11951, .22076] on eligible targets. Sixteen ordinary
targets lost over two bits. The largest loss was 4.541 bits.
Using the actual permissions saved .09879 [.02731, .17074]
on eligible words versus moving the permissions. That passed
the separate .005-bit test. At 1% the saving was .08854 and
at 50% it reversed to a cost of .07959.

The choice of prior alone does not separate interruptions from
strong local continuations. The training targets were selected
for eligibility. They are a different population from an ordinary
text stream. The interruptions are artificial and the open tests
have informed earlier choices. A new panel is needed for confirmation.

## Reproduce

Use the F462 setup, F446 schedule and RTX 3090. Restore the
archives listed in [Makefile](Makefile) and set CACHE for F257.
Run `make test preflight run verify OUT=/fresh/path CACHE=/path/to/tinystories`.
The data folder `~/data/research/llm-fundamentals/exp_00465/001_permit/`
contains training pairs, source scores, features, gate parameters,
learning traces, probabilities of allowing corrections and outcomes.
Fresh replay and an independent CPU audit reproduced all training
inputs, mixtures, ranks, bounds and decisions.
