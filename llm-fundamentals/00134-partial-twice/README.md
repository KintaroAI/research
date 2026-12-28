# F00134 · Can a partial backup learn a new style as it arrives gradually?

**Complete · 28 December 2026** · Source `exp/00134` (`33b5ca20`) · [Plan](../tasks/00122-partial-twice.md) · [Training](../dev/partial_twice.py) · [Reproduce](Makefile)

**Both smaller backups passed on both seeds.** At the same
alarm and forecast count, Interface beat a full backup on
all eight planned loss comparisons for each seed.
It saved **17.6% of the storage while waiting and 29.4% after
splitting**. It learned Shakespeare better during the mix,
then gave back more of that gain during the return to stories.
Late had the lowest final loss on both styles among the pairs.

[Inspect the roles and the eight comparisons](/home/user/data/research/llm-fundamentals/exp_00134/001_partial/comparison.html) · [Scores and decisions](/home/user/data/research/llm-fundamentals/exp_00134/001_partial/summary.json)

## Same alarm, smaller backup

Start with [F132](../00132-first-gradual/README.md)'s two
readers after 32,768 GPT-3.5 TinyStories passages each.
They have never trained on Shakespeare. After 4,068 more
stories, the next eight blocks of 1,024 contain 32, 96, 160,
224, 288, 352, 416 and 480 Shakespeare passages. Finish with
4,124 stories. The seeds share the texts and their order.

All four new fits independently reproduced the
[Twice](../00131-twice/README.md) alarm. Both the first 32
and last 96 targets were unusually costly on passages 4,090
and 4,100, the first two Shakespeare examples. Each loss
exceeded its own previous 256 mean by over three sample
standard deviations. The second hit in 128 passages promoted
the backup from 4,096. **It had already seen one Shakespeare
passage.** The ordinary controls stayed quiet.

Use [F129](../00129-compact-split/README.md)'s private groups.
Both include all feedforward layers. Interface adds the tied
character weights, positions and final normalization. Late adds
last-block attention. Replace the backup every 64 passages,
including private Adam moments and clock. Train all weights
until the alarm, then freeze and share the remaining weights at
their current values. Each path keeps its own private weights
and moments. No release.

Starting at 4,101, mix both forecasts from equal shares on
each scored suffix, adjusting shares after each character.
The path with the lower total loss on all 128 targets gets
the update, first on ties. Use AdamW at effective rate
0.0001 and clip at 1. No timing hints, labels, replay,
prior assignments, probe feedback or access to the closed exam.

## Learning and return

First and last cover 256 Shakespeare passages each. Live
covers all 2,048 scored before updates. Mix end, final and
change use 506 held Shakespeare passages. The last column
uses 506 held stories. Lower is better throughout, in bits
per character. Single trained alone and Permanent trained
a pair from the start. Rolling waited for a rise in the
32-passage mean, missed both arrivals and matched Single
exactly. Twice used a full backup.

| Seed | Rule | First | Last | Live | Mix end | Final | Change | Final story |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 2702 | Single | 3.07230 | 2.63931 | 2.79921 | 2.60519 | 3.02311 | +0.41792 | 1.65912 |
| 2702 | Permanent | 3.06414 | 2.55410 | 2.68111 | 2.52326 | 2.53806 | +0.01479 | 1.69416 |
| 2702 | Twice | 3.01064 | 2.54465 | 2.65999 | 2.51204 | 2.53050 | +0.01845 | 1.67409 |
| 2702 | Interface | 2.99338 | 2.53282 | 2.65006 | 2.49758 | 2.51933 | +0.02175 | 1.65631 |
| 2702 | Late | 2.98678 | 2.52163 | 2.64237 | 2.47965 | 2.49874 | +0.01909 | 1.65112 |
| 2703 | Single | 3.07801 | 2.62897 | 2.79125 | 2.60908 | 3.01447 | +0.40539 | 1.63647 |
| 2703 | Permanent | 2.99550 | 2.53831 | 2.65696 | 2.50418 | 2.52776 | +0.02358 | 1.67030 |
| 2703 | Twice | 2.98042 | 2.53346 | 2.64541 | 2.50438 | 2.50066 | −0.00372 | 1.65184 |
| 2703 | Interface | 2.96966 | 2.52408 | 2.63663 | 2.48199 | 2.49653 | +0.01454 | 1.64128 |
| 2703 | Late | 3.03908 | 2.51223 | 2.64570 | 2.46911 | 2.47692 | +0.00781 | 1.63835 |

Both subsets passed F132's detection, learning, retention,
control and budget checks. The additional 0.03 limit against
full Twice covered each live style, the whole mix, returning
stories and both held styles at mix end and final. Interface
led by 0.00413–0.03113 across these comparisons. Late
trailed only on live Shakespeare for seed 2703, by 0.00029.
On the first 256 Shakespeare passages there it trailed by
0.05865. By the last 256 it led by 0.02123.

Interface gained 0.734 and 0.744 on held Shakespeare during
mixing. Its lead over Twice fell from 0.01446 and 0.02239
to 0.01116 and 0.00413 after return. Both smaller pairs beat
Permanent on both final and all four live scores. Both
finished within 0.005 of Single or better on stories and at
least 0.50 better on Shakespeare.

## The same backup learned different jobs

| Seed | Rule | Backup updates on mixed stories | On Shakespeare | On return | Switches |
|---|---|---:|---:|---:|---:|
| 2702 | Twice | 1,123 | 1,998 | 8 | 3,620 |
| 2702 | Interface | 1,209 | 2,036 | 17 | 3,834 |
| 2702 | Late | 1,183 | 2,036 | 16 | 3,822 |
| 2703 | Twice | 938 | 2,021 | 11 | 3,598 |
| 2703 | Interface | 5,089 | 14 | 4,108 | 3,789 |
| 2703 | Late | 4,798 | 73 | 4,114 | 3,815 |

For seed 2703, Interface's first path finished at 2.486
on Shakespeare versus 3.239 for its backup. On stories
the backup led 1.631 to 2.132. Against full Twice, 11,077
of 12,284 assignments after the alarm went to different
indices. Swapping the names leaves 1,207 disagreements.
Both practice assignments and trainable weights changed.
This comparison alone cannot separate their contributions.

## Storage and forecasts

| Rule | Private weights per path | Watching, bytes | Training after split, bytes | Inference weights |
|---|---:|---:|---:|---:|
| Twice | 562,176 | 13,492,224 | 13,492,224 | 1,124,352 |
| Interface | 364,032 | 11,114,496 | 9,529,344 | 926,208 |
| Late | 380,160 | 11,308,032 | 9,851,904 | 942,336 |

Count resident weights and Adam moments. Exclude clocks,
detector history, transient work and tests. All three used
two 256-value histories in double precision (4,096 bytes),
3,844 checks and 65 snapshots. Each predicted 3,669,504
live targets, 12.51% fewer than Permanent's 4,194,304.
Single used 2,097,152. Six frozen evaluations added
1,295,360 per split run, 1,554,432 for Permanent and
777,216 for Single or Rolling. Each starting model had
already predicted 4,194,304 pretraining targets.

Both groups cleared the 15% savings requirement at every
phase. The plan favors Interface for its smaller storage.
The backup was just four steps old in one reused arrival
order. Test other arrival times and backup ages before
generalizing.

## Verification

Run `make run page verify OUT=/tmp/partial-a` with F132
available. Repeat into a new folder with `PRIOR` pointing to
the reproduced F132 inputs. Then run
`make compare OUT=/tmp/partial-a REPEAT=/tmp/partial-b`.

An initial launch used three CPU threads per fit after
shared setup reset the thread count. It stopped after the
opening probes, before the first live checkpoint. The
reported runs set and check one thread after setup.
All 31 CPU tests passed before and after. [Independent checks](../dev/verify_partial_twice.py)
covered the inputs, references, decisions, common forecasts,
inherited moments and clocks, storage sharing, frozen weights,
double precision samples, costs and scores. The repeat
matched all four trajectories, logical checkpoints and HTML.
Chromium checked all 24 views offline at each of six widths.

[Source hashes](/home/user/data/research/llm-fundamentals/exp_00134/source.sha256) · [66 results](/home/user/data/research/llm-fundamentals/exp_00134/results.sha256) · [Audit](/home/user/data/research/llm-fundamentals/exp_00134/full.log) · [Repeat](/home/user/data/research/llm-fundamentals/exp_00134/compare.log)
