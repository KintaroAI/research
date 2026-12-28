# F00113 · Can frozen winners protect a recently learned skill?

**Complete · 28 December 2026** · Source `exp/00113` (`5a51a048`) · [Plan](../tasks/00101-protect-return.md) · [Training](../dev/protect_return.py) · [Reproduce](Makefile)

**Saving one copy protected the first spelling. Continuing to
train the other copy erased the second spelling on return.**
The detector fired 24–27 passages after each unannounced change
and stayed silent in both unchanged streams. A recent snapshot
saved **0.41709–0.46273 bits per character** on ordinary stories
while the moving model learned the exchange. Saving immediately
on detection also helped. The extra benefit of earlier storage
fell short of 0.03 in all four comparisons.

**The full test failed.** In the Shakespeare-first order the
worst older skills lost 0.03055 and 0.03408 against the 0.03
limit. In all four runs the second spelling lost 0.53198–0.59906
once practice returned to ordinary stories.

[Replay both transitions](/home/user/data/research/llm-fundamentals/exp_00113/001_return/comparison.html) · [Scores](/home/user/data/research/llm-fundamentals/exp_00113/001_return/summary.json) · [Forecasts and states](/home/user/data/research/llm-fundamentals/exp_00113/001_return/)

## What changed?

Begin halfway through [F111 Most](../00111-one-learner/README.md),
after 32,768 H passages from normalized GPT-3.5 TinyStories. Keep
four original models frozen. SG had learned Shakespeare and then
GPT-4 stories. GS had the opposite order. Both had already seen
the i/o exchange on older texts. Seed 2701 is shared throughout.

Use F111's remaining 32,768 passages in order. Early swaps i and o
on inputs and targets after 276 ordinary passages. Late waits 308.
Each exchange lasts 16,384 passages, then normal H resumes. Plain
makes no change. The offsets test different points in the same
64-update clock. They share almost all examples. Measure before
the exchange, just before the return and after the return. Plain
uses Early’s measurement times.

One moving copy takes **every** update on all 128 targets after
forecasting, at an effective AdamW rate of 0.0001. Reuse moments
and clocks. No replay, test feedback, change flag or spelling label
reaches the model. All five comparison rules read the same pre-update
forecasts and share the same weight history. Prior practice and
the start of monitoring are supplied.

## How the decision works

Table 25 invites two or four originals. Score them on 32 observed
targets and record the best original even if the moving learner
wins. Look for a single original that won at least 24 of the last
32 passages and fewer than 64 of the preceding 256. Initialize
with 288 earlier winners. Check every passage. An alarm takes
effect after the current update.

- **Recent** makes a temporary copy every 64 updates starting at
  zero. At the first alarm keep its most recent snapshot.
- **Now** saves the current state at that same alarm.
- **Trial** takes the same periodic copies. In each block's last
  32 passages compare their suffix loss with the moving model.
  Keep the copy if moving saved over 0.03 bits per character.
- **Store** always has the initial snapshot. **None** has no copy.

The selected original competes against moving and any kept
snapshot. The best of those two must beat it by **more than two
bits** in the prefix. Moving wins ties with the snapshot. Score
the next 96 targets with the true preceding characters. This
rule was registered before [F112](../00112-guarded-access/README.md)
completed. Also score the same models without the two-bit bias.

| Stream | Change | Alarm | Delay | Recent | Trial active | Trial saved | No change? |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| SG/Plain | – | – | – | – | – | – | Yes |
| SG/Early | 276 | 302 | 26 | 256 | 320 | 256 | No |
| SG/Late | 308 | 335 | 27 | 320 | 384 | 320 | No |
| GS/Plain | – | – | – | – | – | – | Yes |
| GS/Early | 276 | 303 | 27 | 256 | 320 | 256 | No |
| GS/Late | 308 | 332 | 24 | 320 | 384 | 320 | No |

Change counts ordinary observations before the switch. The Early
snapshot preceded it by 20. The Late snapshot already had **12
changed updates**. Trial kept the same snapshots in all cases
but activated them 17–52 observations later. Neither detector
needed a lasting backup on Plain. They still reserved space for
one and wrote 512 temporary copies apiece on each unchanged run.

## What the deployed model retained

Loss in bits per character, lower is better. H and Hio are the same
512 held-out passages before and after exchanging i and o. Worst old
identifies the largest increase over the invited original across six
older tests at the middle and final endpoints. S, Sio, G and Gio have
512 passages each. End-S and End-G have 256 each. All six were
within 0.03 at opening, with worst increases of 0.01688–0.02723.

| Stream | Policy | H before | H middle | H final | Hio before | Hio middle | Hio final | Worst old | Change | Pass |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| SG/Early | None | 1.72820 | 2.16588 | 1.62769 | 2.25426 | 1.66665 | 2.27119 | end-G | +0.03898 | No |
| SG/Early | Store | 1.71507 | 1.73798 | 1.63090 | 2.25718 | 1.66982 | 2.27470 | end-S | +0.03122 | No |
| SG/Early | Trial | 1.72820 | 1.73862 | 1.63238 | 2.25426 | 1.67405 | 2.27220 | Gio | +0.03055 | No |
| SG/Early | Now | 1.72820 | 1.76750 | 1.63782 | 2.25426 | 1.66796 | 2.27927 | Gio | +0.03575 | No |
| SG/Early | Recent | 1.72820 | 1.73862 | 1.63238 | 2.25426 | 1.67405 | 2.27220 | Gio | +0.03055 | No |
| SG/Late | None | 1.73490 | 2.16446 | 1.62784 | 2.25129 | 1.66930 | 2.27217 | end-G | +0.03647 | No |
| SG/Late | Store | 1.71572 | 1.74076 | 1.63080 | 2.25386 | 1.67240 | 2.27571 | end-S | +0.03301 | No |
| SG/Late | Trial | 1.73490 | 1.74737 | 1.63683 | 2.25129 | 1.67530 | 2.27436 | end-S | +0.03408 | No |
| SG/Late | Now | 1.73490 | 1.76796 | 1.63885 | 2.25129 | 1.67190 | 2.27505 | Gio | +0.03587 | No |
| SG/Late | Recent | 1.73490 | 1.74737 | 1.63683 | 2.25129 | 1.67530 | 2.27436 | end-S | +0.03408 | No |
| GS/Early | None | 1.68668 | 2.15992 | 1.61531 | 2.17235 | 1.65141 | 2.18668 | end-G | +0.03039 | No |
| GS/Early | Store | 1.67662 | 1.70155 | 1.61254 | 2.17831 | 1.65665 | 2.19345 | Gio | +0.02839 | Yes |
| GS/Early | Trial | 1.68668 | 1.69719 | 1.61537 | 2.17235 | 1.66216 | 2.19414 | Gio | +0.02581 | Yes |
| GS/Early | Now | 1.68668 | 1.71425 | 1.61808 | 2.17235 | 1.65928 | 2.19654 | Gio | +0.02611 | Yes |
| GS/Early | Recent | 1.68668 | 1.69719 | 1.61537 | 2.17235 | 1.66216 | 2.19414 | Gio | +0.02581 | Yes |
| GS/Late | None | 1.68969 | 2.15866 | 1.61386 | 2.16963 | 1.64908 | 2.18489 | end-G | +0.03040 | No |
| GS/Late | Store | 1.67877 | 1.69685 | 1.61389 | 2.17681 | 1.65721 | 2.19102 | Gio | +0.02942 | Yes |
| GS/Late | Trial | 1.68969 | 1.69894 | 1.61791 | 2.16963 | 1.65711 | 2.19187 | Gio | +0.02410 | Yes |
| GS/Late | Now | 1.68969 | 1.70997 | 1.62040 | 2.16963 | 1.65566 | 2.19670 | Gio | +0.02682 | Yes |
| GS/Late | Recent | 1.68969 | 1.69894 | 1.61791 | 2.16963 | 1.65711 | 2.19187 | Gio | +0.02410 | Yes |

Recent increased H loss by 0.00925–0.01247 relative to opening.
It gained 0.51019–0.58021 on Hio and stayed within 0.03 of None
there. None lost over 0.42 on ordinary H in every altered stream.
All four cases met the planned meaningful protection test. Gains
over Now on H were only 0.01102–0.02887. Trial reached exactly
the same frozen losses as Recent. Earlier storage did not meet
its separate threshold of a 0.03 advantage.

In SG the two missed old tests crossed 0.03 at the final endpoint.
**Unchanged SG also missed**, at +0.03209 and +0.03278 on the worst
old tests. Even a silent detector leaves F111’s original access
problem. GS Plain stayed within 0.03. The registered Plain decision
checks only for unnecessary retention, so Store fails the unchanged
control in both orders.

## Could a better choice between the copies rescue the second spelling?

At the middle test on ordinary H, Recent used its snapshot 438–450
times out of 512. All but two such wins across the four runs helped.
At the final test the moving learner could again read H. Most
remaining H snapshot wins hurt. Helpful and harmful compare the
same passages with None. Best is the hindsight minimum between
moving and saved on each suffix, excluding the four originals.

| Stream | Endpoint | H | Hio | H best | Hio best | H wins | H helpful | H harmful | Hio wins | Hio helpful | Hio harmful |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| SG/Early | Middle | 1.73862 | 1.67405 | 1.67530 | 1.63906 | 439 | 438 | 1 | 3 | 0 | 3 |
| SG/Early | End | 1.63238 | 2.27220 | 1.57669 | 2.71313 | 113 | 28 | 85 | 2 | 0 | 2 |
| SG/Late | Middle | 1.74737 | 1.67530 | 1.68061 | 1.63665 | 438 | 437 | 1 | 3 | 0 | 3 |
| SG/Late | End | 1.63683 | 2.27436 | 1.57809 | 2.71616 | 118 | 23 | 95 | 3 | 0 | 3 |
| GS/Early | Middle | 1.69719 | 1.66216 | 1.63819 | 1.61152 | 449 | 449 | 0 | 4 | 0 | 4 |
| GS/Early | End | 1.61537 | 2.19414 | 1.55931 | 2.70374 | 127 | 36 | 91 | 8 | 0 | 8 |
| GS/Late | Middle | 1.69894 | 1.65711 | 1.64132 | 1.60824 | 450 | 450 | 0 | 4 | 0 | 4 |
| GS/Late | End | 1.61791 | 2.19187 | 1.55997 | 2.69450 | 124 | 34 | 90 | 13 | 2 | 11 |

Even the best of these two copies in hindsight had final Hio
loss of 2.69450–2.71616, against 1.60824–1.63906 at the middle.
The old originals softened that loss. **The moving learner itself
forgot Hio.** Choosing the best of the two learning checkpoints
cannot recover its middle performance.

The following diagnostic uses no routing for Moving or Saved.
Saved shows a fixed checkpoint even at measurements where it was
not yet available for deployment. Zero bits keeps Recent’s timing
but removes the hurdle. That raised final worst old losses above
0.03 in all four altered streams.

| Stream | Reader | H before | H middle | H final | Hio before | Hio middle | Hio final | Worst old before | Worst old middle | Worst old final |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| SG/Early | Moving | 1.67583 | 2.77493 | 1.58110 | 3.10472 | 1.63906 | 2.71329 | +1.60457 | +1.53780 | +1.48417 |
| SG/Early | 0 bits | 1.70892 | 1.71880 | 1.61904 | 2.26513 | 1.66686 | 2.29340 | +0.03285 | +0.02971 | +0.04347 |
| SG/Early | Saved_256 | 1.67530 | 1.67530 | 1.67530 | 3.10566 | 3.10566 | 3.10566 | +1.61289 | +1.61289 | +1.61289 |
| SG/Late | Moving | 1.67746 | 2.77430 | 1.58214 | 3.11366 | 1.63665 | 2.71797 | +1.61955 | +1.53061 | +1.48569 |
| SG/Late | 0 bits | 1.71393 | 1.73107 | 1.62196 | 2.26321 | 1.66049 | 2.28783 | +0.03283 | +0.02990 | +0.04179 |
| SG/Late | Saved_320 | 1.68061 | 1.68061 | 1.68061 | 3.00435 | 3.00435 | 3.00435 | +1.53725 | +1.53725 | +1.53725 |
| GS/Early | Moving | 1.63851 | 2.79083 | 1.56621 | 3.08896 | 1.61152 | 2.70475 | +1.70674 | +1.57902 | +1.44468 |
| GS/Early | 0 bits | 1.66896 | 1.67716 | 1.59824 | 2.17971 | 1.64990 | 2.20816 | +0.02641 | +0.02228 | +0.03618 |
| GS/Early | Saved_256 | 1.63819 | 1.63819 | 1.63819 | 3.08625 | 3.08625 | 3.08625 | +1.70678 | +1.70678 | +1.70678 |
| GS/Late | Moving | 1.63874 | 2.78442 | 1.56676 | 3.08393 | 1.60824 | 2.69904 | +1.70899 | +1.58921 | +1.44235 |
| GS/Late | 0 bits | 1.67155 | 1.68175 | 1.59926 | 2.18188 | 1.64064 | 2.21290 | +0.03336 | +0.03237 | +0.04387 |
| GS/Late | Saved_320 | 1.64132 | 1.64132 | 1.64132 | 2.96068 | 2.96068 | 2.96068 | +1.63808 | +1.63808 | +1.63808 |

## Live performance and cost

First 64 and Return 64 cover the first 64 passages of each changed
interval and of each return. Exchange and Restored use the whole
intervals. Backup wins are over the entire stream. Return wins
are over its first 64 ordinary observations. Forward targets count
cached prefixes, the full moving pass, trial checks, and completing
the chosen forecast. Probe evaluation and retrospective comparisons
are extra. On Plain these are matching time windows.

| Stream | Policy | First 64 | Exchange | Return 64 | Restored | All | Backup wins | Return wins | Writes | Forward targets |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| SG/Plain | None | 1.69829 | 1.68688 | 1.64758 | 1.63085 | 1.65973 | 0 | 0 | 0 | 7,096,416 |
| SG/Plain | Store | 1.69226 | 1.68503 | 1.65987 | 1.63831 | 1.66240 | 9159 | 16 | 1 | 8,953,408 |
| SG/Plain | Trial | 1.69829 | 1.68688 | 1.64758 | 1.63085 | 1.65973 | 0 | 0 | 512 | 9,193,568 |
| SG/Plain | Now | 1.69829 | 1.68688 | 1.64758 | 1.63085 | 1.65973 | 0 | 0 | 0 | 7,096,416 |
| SG/Plain | Recent | 1.69829 | 1.68688 | 1.64758 | 1.63085 | 1.65973 | 0 | 0 | 512 | 7,096,416 |
| SG/Early | None | 2.24296 | 1.75235 | 2.15189 | 1.67494 | 1.71413 | 0 | 0 | 0 | 7,245,600 |
| SG/Early | Store | 2.24582 | 1.76115 | 1.72631 | 1.66740 | 1.71476 | 5488 | 62 | 1 | 8,752,672 |
| SG/Early | Trial | 2.24296 | 1.76123 | 1.74256 | 1.66691 | 1.71462 | 5319 | 59 | 5 | 8,750,528 |
| SG/Early | Now | 2.24524 | 1.76062 | 1.76314 | 1.67275 | 1.71719 | 4680 | 58 | 1 | 8,673,216 |
| SG/Early | Recent | 2.24603 | 1.76124 | 1.74256 | 1.66691 | 1.71463 | 5320 | 59 | 5 | 8,730,720 |
| SG/Late | None | 2.20177 | 1.75255 | 2.19500 | 1.67521 | 1.71438 | 0 | 0 | 0 | 7,244,480 |
| SG/Late | Store | 2.20177 | 1.76118 | 1.73215 | 1.66741 | 1.71478 | 5500 | 58 | 1 | 8,753,664 |
| SG/Late | Trial | 2.20177 | 1.76145 | 1.73660 | 1.66907 | 1.71581 | 5145 | 58 | 6 | 8,738,016 |
| SG/Late | Now | 2.20177 | 1.76042 | 1.76546 | 1.67188 | 1.71668 | 4587 | 56 | 1 | 8,663,936 |
| SG/Late | Recent | 2.20177 | 1.76145 | 1.73660 | 1.66907 | 1.71581 | 5145 | 58 | 6 | 8,715,008 |
| GS/Plain | None | 1.63363 | 1.65616 | 1.64312 | 1.60754 | 1.63252 | 0 | 0 | 0 | 7,146,400 |
| GS/Plain | Store | 1.63566 | 1.65298 | 1.64728 | 1.61257 | 1.63331 | 9183 | 13 | 1 | 9,009,440 |
| GS/Plain | Trial | 1.63363 | 1.65616 | 1.64312 | 1.60754 | 1.63252 | 0 | 0 | 512 | 9,243,552 |
| GS/Plain | Now | 1.63363 | 1.65616 | 1.64312 | 1.60754 | 1.63252 | 0 | 0 | 0 | 7,146,400 |
| GS/Plain | Recent | 1.63363 | 1.65616 | 1.64312 | 1.60754 | 1.63252 | 0 | 0 | 512 | 7,146,400 |
| GS/Early | None | 2.15640 | 1.72053 | 2.13583 | 1.65068 | 1.68592 | 0 | 0 | 0 | 7,271,584 |
| GS/Early | Store | 2.17967 | 1.72922 | 1.69240 | 1.63942 | 1.68463 | 5742 | 60 | 1 | 8,804,576 |
| GS/Early | Trial | 2.15640 | 1.73011 | 1.68208 | 1.64052 | 1.68572 | 5718 | 62 | 5 | 8,816,256 |
| GS/Early | Now | 2.15803 | 1.72729 | 1.70769 | 1.64284 | 1.68545 | 5001 | 60 | 1 | 8,729,504 |
| GS/Early | Recent | 2.16926 | 1.73016 | 1.68208 | 1.64052 | 1.68574 | 5721 | 62 | 5 | 8,796,608 |
| GS/Late | None | 2.09924 | 1.72037 | 2.11961 | 1.65051 | 1.68571 | 0 | 0 | 0 | 7,269,664 |
| GS/Late | Store | 2.10075 | 1.72958 | 1.68726 | 1.63948 | 1.68481 | 5766 | 58 | 1 | 8,805,920 |
| GS/Late | Trial | 2.09924 | 1.72901 | 1.69682 | 1.64183 | 1.68577 | 5516 | 56 | 6 | 8,799,872 |
| GS/Late | Now | 2.09924 | 1.72757 | 1.69254 | 1.64379 | 1.68602 | 5074 | 57 | 1 | 8,735,200 |
| GS/Late | Recent | 2.09924 | 1.72901 | 1.69682 | 1.64183 | 1.68577 | 5516 | 56 | 6 | 8,776,960 |

During the exchange Recent cost 0.00864–0.00963 more than None.
It stayed within 0.03 of Store on the first 64 return passages,
with the snapshot answering 56–62 times. On Early both orders
had a brief difference in availability relative to Trial. Both
Late runs recorded the same total backup wins for Trial and Recent.

Keeping the backup takes 562,176 extra FP32 parameters, 2,248,704
bytes above four originals and the moving learner. Only moving
needs optimizer moments to deploy this rule. The archives keep
optimizer states for later tests. A saved copy is never released.
The four switches are related tests of one familiar kind of
change, with one training seed, two orders and no independent
confirmation stream.

**Next test.** Keep two trainable copies after the alarm. Once a
passage has been observed, let the copy that predicted it better
learn. Compare updating the saved copy on its wins with skipping
those updates and always training the moving one. Hold access
fixed across arms and measure both spellings after the return.

## Reproduction and checks

Use Python 3.12.3, PyTorch 2.10.0+cu128 and NumPy 2.4.2. SG ran
on the RTX 3090 and GS on the RTX 4090 in PCI order. From this
directory with the F102, F109 and F111 archives, choose two
new destinations.

```sh
export OUT=/tmp/f113-first REPEAT=/tmp/f113-repeat
make -j2 run
make score page verify
make -j2 run OUT="$REPEAT"
make score page verify OUT="$REPEAT"
make compare
```

Plan `94da9be8` preceded implementation. The first CUDA preflight
stopped because the detached worktree lacked the shared GPT-2
test fixtures. Linking those files and restarting the checks
resolved it before training. [First run](/home/user/data/research/llm-fundamentals/exp_00113/run.log)
and [independent CPU audit](../dev/verify_protect.py) checked
F102 invitations, F109 originals, F111’s unchanged second half,
all saved model and optimizer fingerprints, alerts, scores, costs
and [sampled forecasts](/home/user/data/research/llm-fundamentals/exp_00113/full.log).
All 48-character overlap guards passed. The
[offline viewer](/home/user/data/research/llm-fundamentals/exp_00113/browser.log)
passed 288 selections at each of seven widths. The closed exam
stayed sealed.

The [repeat](/home/user/data/research/llm-fundamentals/exp_00113/repeat-audit.log)
started from the F109 and F111 reproductions. All checkpoints
and forecast arrays matched. The
[comparison](/home/user/data/research/llm-fundamentals/exp_00113/compare.log)
matched decisions and scores excluding elapsed times and
revisions. The offline pages were byte-identical. All
[18 tests](/home/user/data/research/llm-fundamentals/exp_00113/tests-after.log)
and [CUDA suites](/home/user/data/research/llm-fundamentals/exp_00113/cuda-after.log)
passed. Check the [78 source files](/home/user/data/research/llm-fundamentals/exp_00113/source.sha256)
and [94 result files](/home/user/data/research/llm-fundamentals/exp_00113/results.sha256)
against the archived checksums.
