# F454 · Can mixed practice protect both skills?

**Negative for both readers** · [Plan](../tasks/00442-recsa-varied.md)
· [Checks](../tasks/00442-recsa-varied.json) · [Training and scoring](../dev/recsa_varied.py)
· [Tests](../dev/test_recsa_varied.py) · [Audit](../dev/audit454.py)
· Source `401409d7` · `exp/00454`

Half interrupted practice improved intact recall over training
entirely on interruptions. Almost every interrupted answer was
lost in the process. Training on both placements together failed
all three joint claims in both schedules.

## One appearance per story

Start at [F435](../00435-recsa-length/README.md) Long. Keep
[F446](../00446-recsa-resume/README.md)'s 32,768 updates, 4,096
targets per update, extra weight on a repeated name, fixed tree
pooling, optimizer and training order. Randomly interrupt 64 of
each consecutive 128 training stories. Flip reverses all choices.
A story, the repeated word, its position and the token multiset
stay paired across schedules. The models receive no layout signal.
Each sees 134,217,728 targets.

## Results

The original set has 512 pairs. Each placement has 128 pairs.
Both edited names must win. Lead puts unrelated text before a
story. Gap places it between the two mentions. Bits measure
ordinary 4K subword cost. Intact and Resume are F446 controls.

| Model | Training | Original | 1K | Lead 4K | Gap 4K | Lead 16K | Gap 16K | Bits |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Dense | Intact | 398 | 93 | 85 | 0 | 7 | 0 | 2.07376 |
| Dense | First | 350 | 76 | 63 | 0 | 2 | 0 | 2.09395 |
| Dense | Flip | 350 | 78 | 67 | 1 | 0 | 0 | 2.09502 |
| Dense | Resume | 335 | 73 | 51 | 32 | 1 | 0 | 2.10983 |
| Tree | Intact | 331 | 76 | 65 | 0 | 62 | 0 | 2.13342 |
| Tree | First | 258 | 58 | 39 | 0 | 34 | 0 | 2.15772 |
| Tree | Flip | 295 | 64 | 41 | 0 | 37 | 0 | 2.15521 |
| Tree | Resume | 274 | 60 | 28 | 7 | 19 | 0 | 2.16729 |

Compared with Resume at 4K, dense gained 12 [2, 22] and 16 [6, 26]
intact pairs. Tree gained 11 [1, 21] and 13 [3, 24]. Paired
95% bootstrap intervals over 5,000 draws, seed 4352. All four
lost more than 10% of intact 4K wins against Intact. All four
missed the tradeoff minimum on interrupted pairs. None reached
32 interrupted wins at 4K or 20 at 16K.

| Tree opened correct group /256 | Lead 4K | Gap 4K | Lead 16K | Gap 16K |
|---|---:|---:|---:|---:|
| Intact | 228 | 2 | 225 | 0 |
| First | 219 | 2 | 212 | 0 |
| Flip | 226 | 4 | 217 | 0 |
| Resume | 232 | 45 | 230 | 4 |

On interrupted 4K stories the mixed trees seldom even opened
the right group. Intact 4K openings remained frequent despite
the drop in answers. Improving access alone might still leave
a problem using the evidence. [F461](../00461-recsa-address/README.md)
adds explicit supervision during training to isolate access.

The schedules share one initial checkpoint per architecture and
use the same open reports repeatedly. They test placement sensitivity.
They cannot establish that other training proportions or larger
models would fail. The closed exam stayed sealed.

## Reproduction

Use [Makefile](Makefile), F446 prerequisites and outputs, the
prepared F146 cache, GPU 0 and a new OUT. Run `make test preflight`,
check the evidence and run `make run verify`. Both development
suites passed. Fresh replay recovered all saved validation points
and report arrays. The separate CPU audit checked complementary
placements, scores, paired differences and decisions. Training
can vary with floating point reduction order. Training took 446,
436, 1,050 and 934 seconds respectively for the
four new arms on a shared RTX 3090. Logs and checkpoint directory
`~/data/research/llm-fundamentals/exp_00454/001_varied/`.
