# F00041 · One small step size for both models

**Complete · 2026-12-27** · [Plan](../tasks/00028-small-steps.md) · [Training](../dev/small_steps.py) · [Tests](../dev/test_small_steps.py) · [Makefile](Makefile)

**Both orders passed on this seed.** Giving the better predictor the update
saved 0.128 and 0.133 bits per byte over freezing. It also saved 0.080 and
0.081 over assigning the same number of updates at random. The largest held-out
loss against freezing was 0.02161. The limit was 0.03.

[Inspect all 32 visits](/home/user/data/research/llm-fundamentals/exp_00041/comparison.html) · [Scores](/home/user/data/research/llm-fundamentals/exp_00041/summary.json)

## Intervention

[F00040](../00040-short-returns/README.md) used 0.001 on the live model and
0.0001 on the previously saved model. Here only the live rate changed to 0.0001.
Both started from the same checkpoints as before. The live model kept its AdamW
state. The stored average kept the same fresh optimizer and warm-up, so matching
maximum rates does not imply identical changes to weights.

Both models predict every target. A continuous probability mixture uses only
past errors to decide how much to trust each prediction. **Winner** assigns
one update after the 128th target to the model with higher likelihood over those
128 bytes. **Random** assigns one update using a fixed, balanced, shuffled tape.
**Frozen** uses the same probability rule with no parameter changes.

The two orders are continuations from different starting pairs trained on the
same texts. Each source receives 16 visits of 64 single-excerpt updates.
No source labels or repeated excerpts enter the online learner. The material
is new to these weights but has already been used to evaluate F00040.

## Prediction before each update

S is normalized Shakespeare. G is TinyStories from the GPT-4 subset. Lower
bits per byte are better. Each cell in the final column is the paired overall
score at the earlier rate. Both orders contain 262,144 target bytes.

| Order | Update | S | G | First eight of each visit | Overall | Earlier overall |
|---|---|---:|---:|---:|---:|---:|
| SG | Frozen | 2.33411 | 1.59112 | 1.95941 | 1.96262 | 1.96262 |
| SG | Random | 2.23694 | 1.59059 | 1.93291 | 1.91376 | 2.18266 |
| SG | Winner | 2.15108 | 1.51725 | 1.82922 | 1.83417 | 2.04810 |
| GS | Frozen | 2.24600 | 1.64536 | 1.94510 | 1.94568 | 1.94568 |
| GS | Random | 2.07123 | 1.71657 | 1.91319 | 1.89390 | 2.09202 |
| GS | Winner | 1.97915 | 1.64613 | 1.81459 | 1.81264 | 1.98363 |

Both training policies benefited from lowering the rate. Selection delivered
an additional improvement over random allocation in both orders, above the
required 0.03. In GS, Winner's gain over freezing came entirely from Shakespeare.
The story score was slightly worse. Neither training policy stopped early.

## Where did the updates go?

Winner gave the stored model 1,023 and 1,012 updates. Only 3 and 12 of all
2,048 choices disagreed with the source associated with the winning model.
It changed winners on 30 and 31 of the 31 switches and 5 and 22 times within
visits. The first excerpt of every visit went to the matching branch for
learning. That choice was made **after** scoring the excerpt. The system
does not get a correct choice for free at the first byte. The balanced
control gave each model 1,024 updates, with 1,026 source mismatches.

## Held-out probes after the final visit

Each model pair is frozen during measurement. Each source starts with
neutral mixture probabilities. Old probes each contain 65,536 targets,
and new probes each have 32,768.

| Order | Update | Old S | Old G | New S | New G |
|---|---|---:|---:|---:|---:|
| SG | Frozen | 2.50534 | 1.60366 | 2.43742 | 1.52928 |
| SG | Random | 2.53924 | 1.59541 | 2.49108 | 1.51647 |
| SG | Winner | 2.48689 | 1.55182 | 2.43810 | 1.46376 |
| GS | Frozen | 2.48570 | 1.65704 | 2.39922 | 1.58028 |
| GS | Random | 2.43202 | 1.75912 | 2.36342 | 1.69220 |
| GS | Winner | 2.41129 | 1.67865 | 2.33028 | 1.59879 |

The largest penalties for Winner were 0.00067 and 0.02161 against the frozen
starting pair. Random updates lost 0.05366 and 0.11192 at worst.

## Limits and verification

One seed, two established skills, two full forward passes and two optimizer
states. The models are already competent in their respective domains. We have
not established whether the result lasts through many more returns, whether an
unused branch can learn a novel skill, or whether one continually trained model
at this lower rate would be sufficient. Those are separate questions.

Run `make test run verify page OUT=/tmp/small41` with the F00034, F00036 and
F00040 archives. All 23 tests passed. Verification repeats all continuations,
compares every prediction trace, selected branch, tensor and optimizer state,
then checks the recomputed summary. The frozen traces match F00040 in full.
The adjustable models match through the first update of the live branch.
