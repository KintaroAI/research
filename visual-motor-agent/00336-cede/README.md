# vm-00336 · Can a full bank give one slot back?

**Complete · 2026-12-22.** Source `exp/vm-00336` · [Plan](../tasks/00351-cede.md) · [Stream](../dev/cede_inputs.py) · [Release](../dev/cede_route.py) · [Continuation](../dev/cede_train.py) · [Evaluation](../dev/cede_eval.py) · [Checks](../dev/cede_check.py) · [Makefile](Makefile)

**The router freed a slot but learned too little from it.** The new writer made only 64 changes permanent in 6,000 ticks. Paddle accuracy reached 16.41%, below the 40% continuation threshold and below copying. Forcing the new predictor reached 32.13%. We stopped at the planned screen.

[Watch the slot change and compare forecasts](/home/user/data/research/visual-motor-agent/exp_00336/videos/forecast.mp4) · [Detailed results](/home/user/data/research/visual-motor-agent/exp_00336/summary.json)

![Release timing, suppressed updates, prior skills and Breakout predictions](images/accuracy.png)

## What changed

We continued [vm-00332 Empty](../00332-fresh/README.md) after 48k ticks, including the last 31 E frames, key decisions and the live, pending and committed states. We appended the same Breakout recording as [vm-00319](../00319-breakout/README.md), seed 334. We recomputed the visual codes and reference errors across the boundary. Both versions used the [specialist cutoff during prediction](../00334-radiusread/README.md), one real example per eligible tick, 0.00030 learning rate and the original [32-update confirmation interval](../00328-buffer/README.md).

Full refuses to allocate when its three private slots and four keys are occupied. It still predicts. Cede can release a private slot when it receives 32 consecutive refused high-error requests and two low-error keys share one dedicated slot. It combines their sums and counts into one fixed key and sends its predictions to the already available frozen reference. The reclaimed slot is reset to the vm-00241 base, including optimizer state. It takes the new example and opens a new key. No labels, switch signal, real replay or generated rehearsal are used.

This keeps three adjustable vectors and four key sums. Using the fixed reference for predictions gives Cede a fourth possible answer. It also freezes the familiar pair indefinitely. A reset requires the reference's 15,808 private values and two moments per coordinate plus the step counter. The values already serve reference scoring. Keeping both single-precision moments available for resetting costs 126,464 bytes beyond those values, or access to the saved checkpoint. The experiment reloads from the checkpoint.

## When Breakout arrived

Both versions applied eleven provisional E updates on mixed inputs. All eleven were discarded. After refusals began at tick 12, Cede gave the shared slot back at tick 43. Neither D nor E acquired permanent Breakout updates. E moved slightly because the old live state was rolled back to its previously committed copy.

Full applied zero pure Breakout updates and continued to hit 47 of 1,024 paddles. Cede applied 646 pure updates, discarding 582 and committing 64. The threshold and 32-consecutive-proposal requirement rarely let learning persist through a whole pair of blocks.

| Ticks | Full paddle % | Cede paddle % | New slot forced % | Cede sent to new slot | Cede ball hits |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 4.59 | 4.59 | — | — | 0 |
| 500 | 4.59 | 3.81 | 3.81 | 189 | 0 |
| 3,000 | 4.59 | 14.65 | 28.61 | 529 | 0 |
| 6,000 | 4.59 | 16.41 | 32.13 | 573 | 0 |

The +8 detector accepts a prediction within two pixels. Copying the last frame hit 273 paddles and six of 1,005 balls. At 6k Cede sent 451 court histories to the reference. It localized the paddle correctly on 168 histories compared with 329 when forced to use the new slot throughout. Both learning and retrieval limited performance. The visible ball score stayed at zero.

## What stayed useful

| Reader | A | D | E | A+D | Food | Poison |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Opening | 88.52 | 89.42 | 88.43 | 86.28 | 57.76 | 63.23 |
| Full at 6k | 88.52 | 89.42 | 89.29 | 86.28 | 57.76 | 63.23 |
| Cede at 6k | 88.09 | 89.42 | 89.29 | 86.19 | 55.91 | 61.62 |

Old skills remained above 60% paired A+D, 80% D and E and 45% food. Cede lost 1.86 points of food relative to Full. Returning old skills to a strong base works only if the base can still perform them. A and Discs were already familiar to this reference before their first private update. They cannot improve further on their fixed destination.

## Verification and limits

We independently checked the continuous recording, allocation, release, inherited private state and clocks, the first 1,000 training ticks, saved forecasts and scores. All 282 tests passed. The preflight routing calculation also covered the full recording. Training and evaluation stopped at 6k. This was one exposed recording and a single starting bank. The closed exam stayed sealed.

From this directory with the project environments and archives vm-00222, vm-00241, vm-00290, vm-00300, vm-00318, vm-00319, vm-00320, vm-00327 and vm-00332, run

```sh
export OUT="$(mktemp -d)"
make test run CARD=1
```

The default END=6000 is the complete screened experiment.

A clean export of `exp/vm-00336` matched the source manifest and passed 282 tests. We checked the reproduction commands and regenerated the chart and video byte for byte from the audited results. This tag check used the saved measurements.

## Next

Test a single exception for a specialist that wins clearly against every other visual key but misses its own cutoff. Check that it does not revive the old D/E collision.
