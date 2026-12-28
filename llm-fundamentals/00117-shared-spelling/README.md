# F00117 · Can one changing Transformer read through two spellings?

**Complete · 28 December 2026** · Source `exp/00117` (`c5a27c24`) · [Plan](../tasks/00105-shared-spelling.md) · [Training](../dev/shared_spelling.py) · [Reproduce](Makefile)

**Yes for this reversible letter exchange.** All four runs
identified the i/o permutation from 160 passages after an alarm.
With one changing learner and two ways to read it, final loss
beat the two learners of [F115](../00115-wake-parent/README.md)
by **0.02331–0.03406** bits per character on ordinary stories and
**0.04148–0.05815** on exchanged stories. Lower is better.
The primary comparison passed. The test of faster inference
failed on both GS runs.

The raw model still forgot. Two equally weighted readings
make a swap symmetric by construction. The new result is that
the learner found this small interface from experience and
benefited from sharing subsequent updates. It still made two
forecasts and kept four original readers in the system.

[Explore both readings](/home/user/data/research/llm-fundamentals/exp_00117/001_spelling/comparison.html) · [All scores](/home/user/data/research/llm-fundamentals/exp_00117/001_spelling/summary.json) · [Maps and losses](/home/user/data/research/llm-fundamentals/exp_00117/001_spelling/)

## How it works

Use [F113 Recent](../00113-protect-return/README.md) and F115.
SG first learned Shakespeare then GPT-4 stories. GS reversed
this order. Four original readers have seen i/o exchanges in
earlier sources. A separate learner has practiced on 32,768
ordinary normalized GPT-3.5 story passages, H. Continue for
32,768 more, exchanging i and o for 16,384 passages after the
first 276 or 308. The return to ordinary spelling is unannounced.
These offsets overlap heavily and both orders use seed 2701.

1. An original rarely winning in the preceding 256 passages
   wins at least 24 of the latest 32 prefixes. Keep the latest
   64-step backup. Ordinary controls never triggered. Reuse
   F113's exact history, including its prefix decisions.
2. Fit [F99's map](../00099-lock-map/README.md) on the saved
   snapshot for 160 real passages using AdamW at 0.01. Only
   the 27 by 27 map learns on this path. Moving continues its
   usual single update per passage as written. Until the map is
   ready the backup itself is the second forecast.
3. Require the same row maxima at updates 128, 144 and 160
   and a one-to-one permutation. Apply F99's rejection test
   for identity on the final 64 passages. All four passed
   with exactly the i/o exchange. Leave all other bytes
   unchanged. Discard the backup from the primary path.
4. Use moving twice. Read the observed text normally and with
   both inputs and targets relabeled. Keep the full vocabulary.
   Pick the best invited original on the 32 prefix targets.
   Give this original and each available reading equal initial
   weight on the remaining 96. After each prediction, reweight
   by the probability assigned to the character just seen.
   Reset on the next passage. The map never selects training data.

| Stream | Alarm | Backup | Lock | Last 64 gain of evolving map over backup |
|---|---:|---:|---:|---:|
| SG/Early | 302 | 256 | 462 | 1.24110 |
| SG/Late | 335 | 320 | 495 | 1.14745 |
| GS/Early | 303 | 256 | 463 | 1.28528 |
| GS/Late | 332 | 320 | 492 | 1.19191 |

## Retention and learning

Score the same 512 held-out passages in both spellings before
exchange, immediately before return and at the end. All values
are bits per character. The other six probes measure older
skills separately. No test answers control learning or routing.

| Stream | Opening H | Opening Hio | Middle H | Middle Hio | Final H | Final Hio |
|---|---:|---:|---:|---:|---:|---:|
| SG/Early | 1.68606 | 2.21804 | 1.65535 | 1.65541 | 1.59741 | 1.59726 |
| SG/Late | 1.68775 | 2.21804 | 1.65294 | 1.65306 | 1.59844 | 1.59829 |
| GS/Early | 1.64860 | 2.14404 | 1.62778 | 1.62772 | 1.58253 | 1.58256 |
| GS/Late | 1.64879 | 2.14389 | 1.62461 | 1.62459 | 1.58308 | 1.58311 |

All four cleared the 0.03 acquisition, retention and comparison
requirements. The worst older excess over the selected original
was 0.01591 or less. With three equal initial weights the
likelihood bound already caps this at log₂(3)/96 ≈ 0.01651.
The originals provide that protection.

**Remove the map.** Duplicate offers the raw learner twice
at the same price. Shared beat it on ordinary H at the middle
by 0.46011–0.48910 and on final Hio by 0.55345–0.61023.
For SG/Early at the middle, raw H cost 2.77493 and raw Hio
1.63906. The second reading exchanged these costs exactly.
The pair alone gave 1.64948 on both. At the end raw H cost
1.58110 and raw Hio 2.71329. Now the second reading restores
Hio. Including the independently chosen original introduces
the small differences between columns above.

**Stop updating.** Frozen uses the same map on the saved body.
Shared improved final H by 0.07184–0.09854 against Frozen.
At the middle it improved Hio by 0.02670–0.04383. GS/Early
missed the 0.03 minimum. This separate test failed.

**Compare full copies.** Always offers a saved learner but
updates only moving. Winner updates whichever learner predicted
the full passage better. Both let the same forecasts compete
as in F115. Winner's final Hio losses were 1.65541, 1.65333,
1.62772 and 1.62459 respectively. Always's final Hio losses
were 2.20854, 2.20843, 2.13800 and 2.13730. On final H, Always
beat Shared by 0.00481–0.00810.

## What happened in use?

Here Δ is Shared minus Winner. Positive values favor Winner.
Include detection and map training in the changed phase.
The first 64 returning passages are part of the whole return.

| Stream | Change | Δ | First 64 back | Δ | Whole return | Δ |
|---|---:|---:|---:|---:|---:|---:|
| SG/Early | 1.71969 | −0.00150 | 1.72177 | −0.00454 | 1.63883 | −0.02236 |
| SG/Late | 1.71997 | −0.00152 | 1.71797 | −0.00642 | 1.63929 | −0.02173 |
| GS/Early | 1.68296 | −0.00180 | 1.69880 | +0.01123 | 1.61519 | −0.01451 |
| GS/Late | 1.68300 | −0.00183 | 1.67448 | +0.00760 | 1.61524 | −0.01431 |

All passed the +0.03 comparison. Frozen actually beat Shared
during the exchange by 0.01736–0.02251. Always was better on
the full ordinary return by 0.01420–0.01660. The advantage of
Shared was preserving access to the other spelling as well.

## Cost and an unsuccessful shortcut

At steady state Shared retains one set of 562,176 trainable
weights plus **27 indices**. Including four frozen originals,
float weights take 11,243,520 bytes and optimizer moments
4,497,408. Winner takes 13,492,224 and 8,994,816 respectively.
Thus Shared releases 6,746,112 bytes of weights and moments
before counting the indices. A byte per index suffices. The
implementation expands the lookup to 256 bytes.

This saving applies **after** discovery. Budget the moving and
temporary copies with their moments, plus four originals.
The map implementation also makes a working copy of the saved
weights. These seven weight sets and two pairs of moments
take 24,735,744 bytes together. Include 729 map values with
two moments (8,748 bytes), plus gradients, buffers and
activations. These are logical storage counts. The offline
comparison loads its alternatives in stages and stores extra
states and predictions for verification.

Both Shared and Winner use 32,768 body updates and
14,201,344–14,209,728 forecast targets with reusable prefixes.
Shared adds 20,480 map targets and 160 map updates. These costs
exclude tests, archived controls and logging. Test F116's
[early release](../00116-prefix-agreement/README.md) separately.
Require the prefix winner to lead each rival by eight bits in
the suffix before dropping both for the remaining characters.
This saved 29.28–30.49% of cached forecasts across the eight
middle and final probe sets. On GS/Early the worst excess was
0.01059 on end-G at the middle. GS/Late reached 0.01046 on
end-G at the end. Both exceed the 0.01 limit. Keep full mixing.
No GPU speedup is claimed.

## Reproduction

Plan `627cbb7b` preceded code. SG used a 3090 and GS a 4090.
Use the archived F109, F113 and F115 inputs. From here run
`make -j2 run`, then `make score page verify`. Repeat with
BASE, UP and WAKE set to the reproduced inputs and OUT to a
fresh path. From the original run use `make compare REPEAT=...`.

[Independent CPU verification](../dev/verify_spelling.py)
recomputes the lock, comparisons, costs and decisions, sampling
forecasts from saved states. At both endpoints the mapped
losses exactly match the opposite input's raw loss on paired
probes. The original moving losses, weights, optimizer and clocks
match F113. Check unfamiliar changes next, including one no
letter permutation can express.

[Run](/home/user/data/research/llm-fundamentals/exp_00117/run.log) · [Audit](/home/user/data/research/llm-fundamentals/exp_00117/full.log) · [Offline Chromium](/home/user/data/research/llm-fundamentals/exp_00117/browser.log) · [Source hashes](/home/user/data/research/llm-fundamentals/exp_00117/source.sha256)

The [repeat](/home/user/data/research/llm-fundamentals/exp_00117/compare.log)
matched every mapping, forecast, optimizer fingerprint, decision,
summary and offline page. All [17 focused tests](/home/user/data/research/llm-fundamentals/exp_00117/tests-after.log)
and the [CUDA suite](/home/user/data/research/llm-fundamentals/exp_00117/cuda-after.log)
passed before and after. All [12 table rows](/home/user/data/research/llm-fundamentals/exp_00117/tables.log)
matched the [archived scores](/home/user/data/research/llm-fundamentals/exp_00117/results.sha256).
The closed exam stayed sealed.
