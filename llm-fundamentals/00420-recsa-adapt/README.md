# F420 · The adapted tree matched dense name wins but lost on ordinary prose

**Adaptation passed. Replacement missed the language target.**
[Design](../tasks/00408-recsa-adapt.md) · [Checks](../tasks/00408-recsa-adapt.json)
· [Training](../dev/recsa_adapt.py) · [Attention](../dev/recsa_core.py)
· [Scoring](../dev/recsa_eval.py) · [Tests](../dev/test_recsa_adapt.py)
· [CPU audit](../dev/audit420.py) · Source `51e0bb0d` · `exp/00420`
· [Verified scores](/home/user/data/research/llm-fundamentals/exp_00420/001_adapt/verified.json)

**After 800 updates, Learned and Dense each solved 377 of 512 name
pairs.** They agreed on 329 wins. Each solved 48 that the other missed.
The larger remaining problem is ordinary text. Learned used .09720
additional bits per subword [95% interval .09137, .10300], almost
five times the permitted .02 gap.

## Train the reader inside its new attention rule

Start each continuation at [F258](../00258-subword-dense/README.md).
Keep the [F415](../00415-recsa-pool/README.md) tree and key rules
unchanged. Dense uses FlashAttention. Latest opens the last eight
branches, Mean ranks by average keys and Learned by distilled keys.
The tree always opens the current group. At the last query each
head scores 144 candidates, reads 64 exact tokens and includes
64 summaries in the same softmax. Every head and layer uses
the same policy. Neither the earlier name nor its position is
provided to the selector.

Use identical batches and plain next-token loss. Adapt the reader
through the summaries and exact tokens with gradients stopped at
branch selection. Keep the key poolers fixed. Follow the second
stage of [RecSA](https://arxiv.org/html/2611.07232v1) at small scale.
Use seed 4201, four 1,024-token rows per update, AdamW without
decay, peak rate .00005 and 3,276,800 targets per arm from the
previously seen TinyStories training split. Score the terminal state.

| Attention | Medium /128 | Far /128 | Transfer /256 | Paired wins before → after | Median influence, bits | Bits per ID before → after |
|---|---:|---:|---:|---:|---:|---:|
| Dense | 118 | 95 | 164 | 371 → 377 | 7.62 | 2.01075 → 2.02296 |
| Latest | 4 | 0 | 1 | 5 → 5 | 0.11 | 2.17160 → 2.11707 |
| Mean | 105 | 84 | 172 | 261 → 361 | 7.00 | 2.55087 → 2.15193 |
| Learned | 105 | 95 | 177 | 285 → 377 | 7.84 | 2.41131 → 2.12017 |

## What changed?

Compare Learned with each reference on the same inputs. Positive
values favor Learned. Each story must prefer its own spelling in
both versions. Cost uses the 65,536 ordinary report targets from
F415. Intervals resample paired stories or whole text rows 5,000
times, seed 4152.

| Reference | Win gain in points [95%] | Bits saved per ID [95%] |
|---|---:|---:|
| Frozen Learned | +17.97 [13.87, 22.27] | +.29114 [.27635, .30539] |
| Continued Dense | 0 [−3.71, 3.91] | −.09720 [−.10300, −.09137] |
| Continued Mean | +3.13 [−.39, 6.45] | +.03176 [.02618, .03760] |
| Continued Latest | +72.66 [68.75, 76.56] | −.00310 [−.01036, .00458] |

The clearest effect of training the keys over averaging is the
language gain. The interval for their name advantage spans zero.
Learned reached the earlier cue as an exact entry in at least
one head on 988 of 1,024 prompts, compared with 989 before
adaptation. Its answers improved with almost no aggregate change
in access. This comparison cannot identify the responsible layer.

Dense got slightly worse on ordinary text after more updates.
The tree still trails both dense checkpoints. A possible reason is
that searching for a few distant branches interrupts local syntax.
[Test reserved nearby branches](../00427-recsa-local/README.md)
against the same number of forced early branches.

## Validation and cost

Validation uses 16 fixed rows. Seconds include only update loops
and progress checks. CUDA peak allocation also includes validation.
The reference gather code materializes candidate vectors. Shared
machine activity makes these training times approximate.

| Arm | Start | 100 | 400 | 800 | Seconds | IDs/s | Peak GiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| Dense | 2.0292 | 2.0347 | 2.0447 | 2.0415 | 9.56 | 342,853 | .75 |
| Latest | 2.1842 | 2.1429 | 2.1406 | 2.1310 | 178.26 | 18,383 | 8.77 |
| Mean | 2.5276 | 2.2173 | 2.1892 | 2.1690 | 183.34 | 17,873 | 8.77 |
| Learned | 2.4055 | 2.1734 | 2.1492 | 2.1312 | 187.53 | 17,474 | 8.80 |

## Checks and reproduction

Use the [Makefile](Makefile) on GPU 0, RTX 3090, with the F415
archive and prerequisites. Choose a new OUT directory. Run
`make test preflight`, inspect setup and admission, then
`make run verify` using the F146 CACHE. The first CPU decision
fixture had a missing interval endpoint. It was fixed before
admission. Two tests and eight groups then passed, including
prefix causality, gradients through unopened groups and
disposable updates that verified fixed parameters. The archived
zero-step probes and the dense bands reproduced. Fresh replay
matched the validation checks and all terminal arrays. The CPU
self-review verified schedules, checkpoint files, four update
logs and seven paired comparisons. Both development suites passed.
One start, reused open probes and short contexts limit the result.
No long-context accuracy claim or closed exam access.
