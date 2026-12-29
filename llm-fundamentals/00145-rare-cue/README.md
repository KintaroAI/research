# F145 · Can pooled history return one digit?

**Stopped at setup · 29 December 2026** · Training source `exp/00145` (`c8c84524`) · [Plan](../tasks/00133-rare-cue.md) · [Code](../dev/rare_cue.py) · [Makefile](Makefile)

**Dense could not reliably choose the first of two remote digits.**
With random positions it returned the first digit 582 times and the
second 583 times in 1,344 conflicts. With centered positions and
twice the practice it returned the first 576 times. Both pilots missed
the 90% floor. We stopped before training Cross, Exact or Local.
The effect of pooling on isolated digits remains open.

[Inspect the predictions](/home/user/data/research/llm-fundamentals/exp_00145/001_rare_cue/comparison.html) · [Random positions](/home/user/data/research/llm-fundamentals/exp_00145/001_rare_cue/decoy-Dense-1450.json) · [Centered positions](/home/user/data/research/llm-fundamentals/exp_00145/001_rare_cue/decoy-Dense-1453.json) · [Audit](/home/user/data/research/llm-fundamentals/exp_00145/audit-pilot.log)

## What failed

[F143](../00143-crossed/README.md) recovered a digit repeated
128 times. Here the first prerequisite tested the hardest case in
the [plan](../tasks/00133-rare-cue.md). Place one digit in block
1, 5 or 9 of sixteen 128-byte blocks. Place a second in the next
block. Surround them with random uppercase letters. Read the digit
logits 0–7 at a fixed question mark in position 2,048. Only the
first digit determines the correct response.

For each distance, 64 fresh fillers each carry all eight alternatives.
Every byte other than the answer is fixed across those alternatives,
including the second digit. Each decoy appears on eight fillers per
distance. One answer per filler coincides with the decoy. Require
at least 461/512 correct overall and 404/448 correct in conflicts at
each distance. Both pilots started at exactly 64/512 overall in each
group. In the last three columns below the counts partition conflicts.

| Pilot | Cue block | Correct /512 | First /448 | Second /448 | Other /448 |
|---|---:|---:|---:|---:|---:|
| Random, 480 updates | 1 | 236 | 193 | 202 | 53 |
| | 5 | 233 | 194 | 192 | 62 |
| | 9 | 233 | 195 | 189 | 64 |
| Centered, 960 updates | 1 | 231 | 199 | 88 | 161 |
| | 5 | 225 | 193 | 128 | 127 |
| | 9 | 216 | 184 | 128 | 136 |

Dense learned something about the digits. Under random placement
it returned either visible digit in **1,165/1,344** conflicts,
but chose the two about equally often. In the first held set,
the answer at byte 38 changed from 0 through 7 while byte 245
stayed at 5. Dense answered 5, 5, 2, 3, 5, 5, 5, 5. In the centered
pilot fewer errors copied the decoy, yet 424 replies were neither
visible digit. Placement, training budget, seed and probe all changed.
The difference cannot be attributed to centering alone.

## Setup and disposition

Use F143 Dense from scratch, 3,215,872 parameters, four layers of
width 256, four heads, tied byte readout and sinusoidal positions.
Each update uses eight shuffled answers sharing fresh filler. Apply
cross-entropy at the query only. Use fused AdamW at 0.001, betas
0.9 and 0.95, weight decay 0.05 and clip the gradient norm at 1.
Random positions use initialization 1450 and probe 145900. The
registered fallback fixes both digits at byte 64 within their blocks
and uses 1453 and 145903. BF16 Flash attention with FP32 parameters
on one RTX 3090 took 7.65 and 15.03 seconds for the two training
loops, excluding probes. No speed comparison.

[Input and measurement checks](/home/user/data/research/llm-fundamentals/exp_00145/001_rare_cue/setup.json)
passed. Reading the first digit through the eight-logit scorer
recovered every answer. Rotating it gave zero. The last five blocks
were identical across alternatives, limiting suffix accuracy to
12.5%. Copying the decoy missed every conflict. Training and probe
suffixes were disjoint. Future edits left earlier logits unchanged
in all four architectures. Reference projection and attention
errors including gradients stayed below 9 × 10⁻¹⁶.

The [admission attempt](/home/user/data/research/llm-fundamentals/exp_00145/admit.log)
recorded a blocked study. The clean 128, 16 and one-copy acquisition
checks were skipped under the stopping rule. This result supplies
no estimate of clean recall. The next test should qualify clean
cues separately and distinguish a decoy by its alphabet before
asking a reader to distinguish two digits by order.

## Reproduction

Use the LLM environment with PyTorch 2.10.0+cu128 and PCI-order
device 0. Start in `llm-fundamentals/00145-rare-cue`. The recorded
preflight exited with an invalid setup after saving both attempts.
The command below preserves that stop. Inspect the log for the
reason. Never run the main comparison on rejected evidence.

```sh
out=$(mktemp -d)/001_rare_cue
make preflight OUT="$out"
# On the recorded gate failure, audit the saved controls separately.
make audit-pilot page OUT="$out"
```

The [verifier](../dev/rare_cue_verify.py) regenerated the inputs,
replayed both checkpoints and independently counted all answers.
This is a self-review with separate data and score implementations,
sharing the F143 inference model. The final tag adds a failed-pilot
audit target and [viewer](../dev/rare_cue_page.py) to the training
revision. The topic and F145 tests passed. The [archive checksums](/home/user/data/research/llm-fundamentals/exp_00145/results.sha256)
cover both checkpoints and logs. The closed exam stayed sealed.
