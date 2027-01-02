# F643 · Teaching four memory slots with the reader’s next answer

**Blocked at the training check.** With the original sentences the frozen
reader got 5,376 of 5,376 training answers. Using four learned slots per
event, the small fit matched 34 of 64 of those answers. We required 48
before a full run. We did not score a new model on held-out pairs.
[Plan and thresholds](../tasks/00631-e5-continue.md) · [Campaign](../../MEMORY_SIX_HOURS.md)

## What the check isolated

[F630](../00630-e5-prefix/README.md) preserved 192/192 signs of a change
in hidden state and recovered zero complete ownership panels. Here the
same fresh projection gets one E5 vector and writes four continuous
inputs for Qwen2.5-3B-Instruct. Only then do we add the question. The
target is Qwen's full next-token distribution given the original event
and a training-only question about who gave or received the box. The
student sees no written answer. This is task-specific supervision.

A panel contains both roles × both verbs × both orders of the two actors.
We deliberately reused eight training panels. Each update showed 32
examples, alternating which role was asked. The disposable check used
128 updates of AdamW at 0.0003. No student weights were kept.

| Check on the same 64 requests | Start | Update 128 | Required |
|---|---:|---:|---:|
| Mean KL from the teacher | 12.265 | 3.053 | decrease |
| Exact top choice, ties fail | 0 | 34 | ≥48 |
| Correct by verb for the giver | 0, 0 | 8, 9 | ≥9 each out of 16 |
| Correct by verb for the recipient | 0, 0 | 10, 7 | ≥9 each out of 16 |
| Complete panels | 0 | 2 | ≥1 |

All 34 matches were correct. All projection parameters received
gradients and the reader stayed frozen. The lower loss and two solved
panels show some learning. The run does not distinguish slow optimization
from a poor representation. The planned intact and reversed-target
comparison, transfer test and panel intervals remain unevaluated.

## The question itself matters

| Wording on separate pilot pairs | Text answers /128 | Complete /16 | Empty answers | Wrong event direction |
|---|---:|---:|---:|---:|
| Gave or received | 128 | 16 | 0 | 0 |
| Before or after the transfer | 128 | 16 | 0 | 0 |
| Owned at the start or end | 96 | 0 | 0 | 32 |

The third form failed on original text. It cannot support a transfer
claim. On the full training set the empty and reversed controls each
scored zero. Replaying the original [F627 reader](../00627-e5-reader/README.md)
reproduced text, empty and transcription decisions on the 1,024 earlier
questions. Those are controls for the reader, outside the new study.

## Verification and cost

An initial preflight stopped because packing the cached final states
changed some BF16 logits. For a 32-request batch per role, 7,364 and
7,559 out of 4,861,952 logits changed respectively. The largest change
was 0.125. No leading pair changed. Restoring the original stride
before applying the frozen output head matched every logit. Both
attempts wrote byte-identical teacher states. The corrected preflight
ran from scratch. A fixture label was also aligned with the committed
specification. Neither change altered the admission thresholds.

The CPU audit recomputed all 10,752 recorded leading logits from the
saved states and raw output rows in float64. All agreed after BF16
rounding. It checked pilot scores and the blocked decision from the
recorded probe counts. It cannot independently reconstruct individual
probe responses from those counts. The 21 MiB teacher cache covers
155,904 prompt positions plus 3,754 control positions. Teacher generation
took 23.2 s and the check took 38.4 s for 109,824 student positions on
one RTX 3090. Peak allocation was 9.42 GB. These timings exclude setup
and the earlier interrupted check.

## Reproduce

Use the pinned Qwen revision aa8e72537993ba99e69dfaafa59ed015b17504d1
and the F627 and F630 outputs. See [teacher and probe](../dev/e5_memory/continue_model.py),
[preflight](../dev/e5_memory/continue_gate.py), [stride check](../dev/e5_memory/continue_stride.py)
and [independent audit](../dev/e5_memory/continue_audit.py). The original
files are under `~/data/research/llm-fundamentals/exp_00643/001_continue/`
including checksums, qualification, pilot, teacher, stride and audit.

```sh
cd llm-fundamentals/00643-e5-continue
out=$(mktemp -d)
make setup check OUT="$out"
# Expected stop at probe/rows. Inspect qualification.json before proceeding.
make stride audit OUT="$out"
```

A separate training-only learning curve could tell us whether more
updates suffice. Keep the same floors and question split. The closed
exam stayed sealed.
