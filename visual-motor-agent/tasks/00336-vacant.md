# Task 00336 · Recruit one spare for sustained novelty

The full-bank admission rule from [vm-00320](../00320-veto/README.md) turned away the sustained Breakout stream after the opening mixed example. Let it use one empty private slot when no occupied slot is a good match. Can it preserve D and acquire the new skill?

## Change

Replay the experiment from the vm-00317 Steady checkpoint on the identical 48k seed-334 recording used in vm-00319. Train only on the current completed example. Keep the 0.5 refusal threshold, 0.05 previous-writer margin, frozen vision, shared weights, inherited router and AdamW state, rate 0.00030 and 31-tick pause. No supplied boundaries, labels or experience replay.

Start with a single free slot initialized from vm-00241 at 960k, including its own optimizer state. Apply the established vm-00309 provisional rule to this slot. When no compatible slot reaches the threshold, propose the free slot if one exists. Commit its first key only on 32 consecutive requests, using the current key alone. At that point the ordinary pause permits its first update. A broken streak releases the pending request. Once full, continue refusing weak matches as before. Predictions still use the closest committed center. A forced or error-selected prediction can inspect the fourth vector even before commitment and is diagnostic only.

## Decision

Use vm-00320's 12 open readings, one extra 1k optimizer checkpoint and its original accuracy floors. Require at all seven readings from 24k to 48k at least 60% A+D joint, 80% D, 45% food, visual and forced D losses no greater than two points, and ball at least two points above both opening and copying. Score paddle separately, requiring at least 70% at every late reading to credit sustained paddle prediction. Also check if the spare receives an update by tick 500 before any D writes. Distinguish protection, routing and acquisition. Verify state, learning traces, recruitment and output scores. Run the full horizon unless an integrity check fails. Keep the closed exam sealed.
