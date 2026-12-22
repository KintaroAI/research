# vm-00270 · Can a predictor recognize a returning rule?

**Complete · 2026-12-21.** Source `exp/vm-00270` · [Plan](../tasks/00285-stream.md) · [Previous experiment](../00269-start/README.md) · [Makefile](Makefile)

**Yes, when each rule has a distinctive opening.** Without switch notifications the controller recruited two branches from their first four failed examples and chose the right branch on the first window of all 18 returns to those rules. Once a branch had reached 95% on a block, every later visit began with a perfect first pair, before any update on that visit. Every scored pixel on the five older tasks stayed unchanged.

**Learning from zero was the better default.** It first passed the three-rule test at 6,000 total windows with 99.92%. Initializing from retrieved experience reached 3.125% at the same checkpoint. It helped one rule and slowed the other. Both reached 100% at 24,000 and held it through 63,000. This is one seed on a synthetic memory task.

[Watch the switches](/home/user/data/research/visual-motor-agent/exp_00270/videos/forecast.mp4) · [Chart](/home/user/data/research/visual-motor-agent/exp_00270/images/accuracy.png) · [Live visits](/home/user/data/research/visual-motor-agent/exp_00270/visits.json) · [Held-out scores](/home/user/data/research/visual-motor-agent/exp_00270/summary.json)

![Context and branch selection across the stream, joint scores by time and delay, and previous skills](images/accuracy.png)

## What the model could see

[vm-00269](../00269-start/README.md) gave the predictor one opportunity to learn a new rule exactly at a switch. Here the model saw 42 visits of uneven lengths, 41 switches and no switch signal. Each window was still a separate episode. In the three order rules, a visible opening page precedes two cue pages and then distracting pages. At each of 16 cells the cue letters move forward or backward around a, b, c, d. The target is a page of answers. We read the seventh predicted frame.

| Rule | Opening | Forward | Backward | Visits | Windows |
| --- | --- | --- | --- | ---: | ---: |
| R, familiar | e | m | n | 10 | 12,000 |
| N, reversed | f | n | m | 10 | 24,000 |
| S, new outputs | g | o | p | 10 | 24,000 |

A, D and O each contributed 1,000 windows across four visits. A and D are letter transformations. O recalls the first page. Discs was tested separately. World names and visit boundaries were used for assembly and scoring only. Both learners received the same sequence. N reused the original novel input set in a different order. No earlier training examples were replayed for gradient updates.

## When error recruited a branch

The calibrated [vm-00266 Budget](../00266-loop/README.md) predictor uses a frozen Transformer and recurrent memory with a four-branch correction network. Two branches were idle in its last 1,024 calibration updates. The predictor keeps the familiar path and shared parameters fixed. Only the two idle branches can learn, one per new context. These are readout branches on one Transformer.

For each episode the controller compares its first four-frame clip against previously acquired keys. A match uses the nearest eligible key. Otherwise the familiar path predicts. After the outcome the controller checks the last four consecutive unmatched episodes. It requires both a mean code plus pixel error above 0.04972 (four times calibration) and a well-separated visual clip shared at the opening of all four histories. A match or a recruitment clears the run of misses.

| Rule | First window | Loss on four | Branch claimed after | First prediction by branch | Subsequent correct routes |
| --- | ---: | ---: | ---: | ---: | ---: |
| N | 633 | 0.23639 | 636, slot 0 | 637 | 23,996/23,996 |
| S | 1,427 | 0.20094 | 1,430, slot 3 | 1,431 | 23,996/23,996 |

All eight triggering predictions stayed on the familiar path. Their observations and targets supplied the first update of each recruited branch. There were no false recruitments or later routing misses. All 15,000 familiar windows stayed on the original path. The controller changed paths at 32 of the 41 context boundaries. The two recruitments added two more changes inside visits, for 34 in total. All 36 returns across the six tasks used the right path immediately.

## How fast did each rule become useful?

Both learners updated the selected branch with Adam at 0.0002 and a 16 × 32 starting state with Adam at 0.003. This state replaces the recurrent state after the opening. The frozen GRU then processes the actual cues and distractors. **Learned** began at zero. **Retrieved** copied a previous post-opening state, then learned it too. Both retained weights, optimizer moments and unfinished batches across visits. Each new branch received 6,000 updates.

The live measurement uses the forecast available before learning from its target. Two adjacent histories swap the cues. Both orders must give the right glyph for a cell to count. The first 500 windows of each rule yield 4,000 paired cells. All 24,000 yield 192,000. The time to 95% is the end of the first passing block of 16 pairs (32 windows), counting only exposures to that rule in non-overlapping blocks.

| Rule | Start | First 500, hits | First 500 % | Windows to 95% | Full live % | Missed paired cells |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| N | Learned | 34 | 0.850 | 1,760 | 93.85 | 11,800 |
| N | Retrieved | 9 | 0.225 | 5,536 | 85.93 | 27,012 |
| S | Learned | 1 | 0.025 | 1,568 | 95.16 | 9,301 |
| S | Retrieved | 703 | 17.575 | 928 | 97.98 | 3,881 |

Pooled over N and S, retrieval led early (8.90% versus 0.44%) but the zero start made 9,792 fewer paired errors overall (94.50% versus 91.95%). Familiar R stayed at 96,000/96,000 for both.

The bank retained the first observation of each of 89 different openings among 128 calibration histories. Each candidate has one saved starting state and one mean visual code for the clips after the opening. The query averages those same codes across the four triggering histories, just two distinct swapped pairs. No target or task label enters the comparison. For N, nearest mean code chose an O history (entry 49, RMS 0.03243 versus 0.03983 next). For S it chose R (entry 2, 0.01766 versus 0.03310). Retrieval can pick an unhelpful state even when the nearest candidate looks distinct. This comparison isolates initialization within each rule. It does not establish which feature of the donor made the difference. One entry per opening removes duplicate votes and averaging over repeats, while frequent openings still have a better chance of entering the initial sample.

## Did a return require relearning?

On the **second** N visit both learners chose the right branch but both scored 0/16 on the first pair. Of the 626 previous N examples, 624 had contributed to updates and two were still queued. On the **third** visit the zero start got 16/16 immediately and retrieval got 1/16. Correct routing alone did not guarantee a usable skill.

Counting only later visits to N and S after each rule reached its own first passing block, Learned had 16 returns and Retrieved had 13. Each of those visits scored 16/16 on the first pair and 256/256 across the first 16 pairs. Only the first pair is guaranteed to precede all updates on the visit. Later pairs can benefit from training. Across those entire later visits Learned missed two paired cells on N. Retrieved missed none over its shorter set of later visits.

Each table entry gives **first pair correct · first 16 pairs correct (%) · windows to the first 95% block on this visit**. Here block counting restarts at the visit boundary. A dash means no complete block passed. R always began at 16/16 and 100%, passing after 32 windows. The R, N and S per-visit counts, route choices and cumulative exposure are in [visits.json](/home/user/data/research/visual-motor-agent/exp_00270/visits.json).

| Visit within rule | N learned | N retrieved | S learned | S retrieved |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 0/16 · 0.00% · — | 0/16 · 0.00% · — | 0/16 · 0.00% · — | 0/16 · 0.00% · — |
| 2 | 0/16 · 1.56% · 1,152 | 0/16 · 0.00% · — | 0/16 · 0.00% · 1,056 | 7/16 · 75.00% · 384 |
| 3 | 16/16 · 100.00% · 32 | 1/16 · 3.52% · — | 16/16 · 100.00% · 32 | 16/16 · 100.00% · 32 |
| 4 | 16/16 · 100.00% · 32 | 9/16 · 63.67% · — | 16/16 · 100.00% · 32 | 16/16 · 100.00% · 32 |
| 5 | 16/16 · 100.00% · 32 | 15/16 · 91.41% · 704 | 16/16 · 100.00% · 32 | 16/16 · 100.00% · 32 |
| 6 | 16/16 · 100.00% · 32 | 16/16 · 100.00% · 32 | 16/16 · 100.00% · 32 | 16/16 · 100.00% · 32 |
| 7 | 16/16 · 100.00% · 32 | 16/16 · 100.00% · 32 | 16/16 · 100.00% · 32 | 16/16 · 100.00% · 32 |
| 8 | 16/16 · 100.00% · 32 | 16/16 · 100.00% · 32 | 16/16 · 100.00% · 32 | 16/16 · 100.00% · 32 |
| 9 | 16/16 · 100.00% · 32 | 16/16 · 100.00% · 32 | 16/16 · 100.00% · 32 | 16/16 · 100.00% · 32 |
| 10 | 16/16 · 100.00% · 32 | 16/16 · 100.00% · 32 | 16/16 · 100.00% · 32 | 16/16 · 100.00% · 32 |

A [separate check of the familiar tasks](../dev/stream_returns.py) found all four O visits began at 16/16 on the first pair. The first 16 pairs scored 256, 255, 255 and 256 out of 256, each passing after 32 windows. A and D have no swapped pairs in this stream. Their first window was 16/16 on all eight visits.

## Held-out prediction and retention

Each of 12,288 paired cells needs **six correct rendered glyphs** across both cue orders and all three rules. After the opening, the held-out histories match across rules. Training used 12, 16, 24 or 32 distracting frames. The last four columns show the two longer, unseen delays with 2,048 paired cells apiece. The target was at least 95% overall and 90% on each unseen delay, with correct routing and unchanged old forecasts through the end.

| Total windows | N seen | S seen | Learned % | Retrieved % | Learned 48 | Learned 64 | Retrieved 48 | Retrieved 64 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 0 | 0 | 0.000 | 0.000 | 0.00 | 0.00 | 0.00 | 0.00 |
| 500 | 0 | 0 | 0.000 | 0.000 | 0.00 | 0.00 | 0.00 | 0.00 |
| 3,000 | 626 | 1,384 | 1.807 | 0.496 | 1.42 | 1.07 | 0.00 | 0.05 |
| 6,000 | 1,906 | 2,028 | 99.919 | 3.125 | 100.00 | 100.00 | 3.12 | 2.34 |
| 12,000 | 3,818 | 5,314 | 99.984 | 65.389 | 100.00 | 100.00 | 63.28 | 62.40 |
| 24,000 | 9,314 | 8,420 | 100.000 | 100.000 | 100.00 | 100.00 | 100.00 | 100.00 |
| 36,000 | 12,318 | 14,464 | 100.000 | 100.000 | 100.00 | 100.00 | 100.00 | 100.00 |
| 48,000 | 17,142 | 20,378 | 100.000 | 100.000 | 100.00 | 100.00 | 100.00 | 100.00 |
| 63,000 | 24,000 | 24,000 | 100.000 | 100.000 | 100.00 | 100.00 | 100.00 | 100.00 |

At 6,000 windows Learned got 12,278/12,288 and Retrieved got 384/12,288. At 12,000 the scores were 12,286 and 8,035. Neither learner fell below the target at a later checkpoint after first passing. Both were perfect at the last four checkpoints. The 500-window checkpoint precedes either novel context.

The earlier 4,864 histories kept all scored pixels at all saves in both runs. A stayed at 88.56%, D at 88.27%, joint conflicting cells at 86.10%, first-page recall at 99.56%, Discs food detection at 47.07% and R at 100%. Protection is structural. The parts that produced these forecasts remained frozen.

## Limits and verification

This is a one-seed look with explicit episode boundaries, unambiguous visible markers, related rules and exactly two spare branches. There is no eviction or reassignment. Once the two slots fill, recruitment stops. The system cannot detect a changed rule behind an already recognized opening. The open tests were reused and the closed exam stayed unopened. Retrieved needs a bank, reconstructed here from calibration observations. Learned needs only the new key and trainable state per branch in addition to the existing weights and optimizer.

Frozen observations and default forecasts were cached. An offline scan applied each key only to later windows. A branch updates after the fourth assigned target. Within each batch the branch cannot change before the fourth example, even if another branch trains in between. CPU checks reconstructed activation evidence, verified queues, protected tensors and optimizer clocks, and recomputed the next predictions from saved checkpoints. The 96 live forecasts in that comparison differed from GPU by at most one grayscale level. Independent decoding checked every live rule score and all 18 held-out archives. The movie samples 174 windows, including every path change, with a timeline of all 63,000.

[Stream](../dev/stream_data.py) · [Features](../dev/stream_cache.py) · [Controller](../dev/stream_model.py) · [Retrieval](../dev/stream_bank.py) · [Training](../dev/stream_train.py) · [Evaluation](../dev/stream_eval.py) · [Live scoring](../dev/stream_live.py) · [Held-out scoring](../dev/stream_scores.py) · [Audit](../dev/stream_audit.py) · [Checks](../dev/stream_checks.py) · [Media](../dev/stream_media.py)

Use the project Python environments, RTX 3090 and the archived vm-00222, vm-00263 and vm-00266 outputs. Allow 9 GiB of temporary storage for features and 1 GiB for results. Run from this directory.

```sh
export OUT="$(mktemp -d)"
export CACHE="$OUT/features"
make test run
(cd ../dev && ./venv/bin/python stream_returns.py --out "$OUT" --cache "$CACHE")
```

A clean export of `exp/vm-00270` passed 26 tests. The cached inputs, every model and optimizer checkpoint, training traces, 18 forecast archives, scores, routing statistics, live forecasts, chart and video reproduced byte for byte. The CPU audit also passed.

## Next

Keep the zero start. Give two incompatible rules the **same opening** and let recent errors on the active branch reopen competition. Measure the first unavoidable mistake separately from the additional errors until the old branch is selected again. Keep the two distinct-marker rules as a control for unnecessary switching.
