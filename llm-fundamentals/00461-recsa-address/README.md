# F461 · A supervised head found earlier evidence and used some of it

**Mechanism passed. Practical recovery and 16K transfer failed.**
[Plan](../tasks/00449-recsa-address.md) · [Checks](../tasks/00449-recsa-address.json)
· [Training](../dev/recsa_signals.py) · [Study](../dev/recsa_address.py)
· [Tests](../dev/test_recsa_address.py) · [Audit](../dev/audit461.py)
· Source `f0e3930f` · `exp/00461`

The trained head opened the right group on **168 of 256**
interrupted questions at 4K, versus 43 without location
training and 47 with displaced labels. The model preferred
the right name on both versions of **34 of 128** interrupted
stories. Intact recall and ordinary prediction both fell below
the retention requirements.

## A target for the branch decision

During [F446](../00446-recsa-resume/README.md)'s 32,768 updates,
one repeated name in each 4,096-target sequence already receives
extra weight. Keep that stream and its training schedule. Add
a loss on head zero of the final tree layer at the question.
During training supervise the location of the earlier mention
at three resolutions covering 64, 8 and 1 tokens. Weight the
mean of these cross entropies by .02. The training loss can
score the correct branch even when the usual attention missed
it. The original forward pass and deployed top-eight ranking
receive no hint.

Address uses the true earlier position. Offset toggles bit six
of that position to shift it by exactly 64 tokens. The earlier
region can still contain useful words. The name and its position
stay fixed. Both arms began at [F435](../00435-recsa-length/README.md)
LearnedLong and allowed the whole Transformer to change. Only the
poolers stayed fixed. Plain is F446's interrupted LearnedResume
without location supervision.

## Paired recall and ordinary text

Original has 512 pairs. The other columns use the same 128
questions. Lead inserts filler before the story. Gap inserts it
between mentions. A pair wins only if both edits give the correct
preference. Cost is bits per subword on the ordinary 4K panel.

| Reader | Original | 1K | Lead 4K | Gap 4K | Lead 16K | Gap 16K | Cost |
|---|---:|---:|---:|---:|---:|---:|---:|
| Start | 341 | 78 | 69 | 1 | 63 | 1 | 2.11559 |
| Intact practice | 331 | 76 | 65 | 0 | 62 | 0 | 2.13342 |
| Plain | 274 | 60 | 28 | 7 | 19 | 0 | 2.16729 |
| Offset | 181 | 40 | 21 | 13 | 20 | 3 | 2.20570 |
| Address | 271 | 62 | 44 | 34 | 16 | 7 | 2.20052 |

Address gained 27 [17, 37] interrupted pairs over Plain and 21
[10, 32] over Offset at 4K. It also gained 16 [6, 26] and 23
[13, 33] intact pairs against those two interrupted controls.
But it still lost 25 intact pairs against Start, lost 70
original pairs and cost .08493 extra bits per ordinary target.
At 16K the interrupted gains shrank to 7 [2, 13] over Plain
and 4 [−2, 10] over Offset. The extension required 20 wins
and ten more than both controls. Intervals are paired 95%
bootstrap percentiles with 5,000 story draws, seed 4352.

## Where did the signal go?

Counts out of 256 single prompts refer to the final query.
The head column measures just the head receiving the extra loss.
Any includes the other fifteen layer and head combinations.

| Reader | 4K intact head | 4K gap head | 4K gap any | 16K gap head | 16K gap any |
|---|---:|---:|---:|---:|---:|
| Plain | 154 | 43 | 45 | 4 | 4 |
| Offset | 19 | 47 | 49 | 6 | 6 |
| Address | 189 | 168 | 168 | 85 | 85 |

Every direct opening on interrupted stories by Address was
covered by this one head. An opening means the correct group
was among eight visited groups. It does not mean the head
identified one name or assigned much weight to the clue.
[F485](../00485-recsa-onehead/README.md) restricts which weights
can move. [F489](../00489-recsa-relay/README.md) tests whether
the head can send a useful location to a separate frozen reader.

## Verification

Open repeated development comparisons, a single start and
additional training labels. No use of the closed exam.
[Makefile](Makefile) lists F446 and its prerequisites. With the
prepared F146 cache, GPU 0 and fresh OUT, run `make test preflight`,
inspect the checks and run `make run verify`. First-step gradients,
causal isolation and the independent path calculation passed.
Fresh evaluation matched all validations and terminal arrays.
CPU audit verified the interventions, losses, exposures and
thresholds. Both development suites passed. Training took 983
and 988 seconds on a shared RTX 3090. Atomic reductions can
change the results of retraining. See
`~/data/research/llm-fundamentals/exp_00461/001_address/`.
