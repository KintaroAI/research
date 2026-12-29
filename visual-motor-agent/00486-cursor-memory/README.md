# V486 · Can a small visual memory recover brief changes and their order?

**Blocked at the observation check** · 29 December 2026
[Task 00501](../tasks/00501-cursor-memory.md) · [Driver](../dev/cursor_memory.py)
· [Independent readout](../dev/cursor_memory_verify.py) · Code `f09ce530` · Complete · source `exp/vm-00486`

## Question and method

Can four exact codes pooled across time and two averages retain more
events than a fixed split? Before discarding any codes, test the
[paired encoder and decoder](../00451-paired-vision-tuning/README.md)
on these particular observations. Its earlier 1,440-pair check used
different motions. This is a storage experiment on observed histories.
There is no policy, training or forecast.

Each of 288 open mazes supplies two 34-command histories with the same
images in different orders. A step followed by its reverse and two wall
pushes interrupt a stream of missed clicks. In 144 mazes the two bursts
are in the same half and in 144 they are separated. Each command has
a lamp and an outcome. Pack four consecutive frames per latent grid,
with two alignments. Score the same central 56 frames, including both
bursts. Repeated orders and alignments share mazes.

## Outcome

Both alignments gave these counts **per alignment** with the full
16-code record, 65,552 serialized bytes per history. An exact pair
requires both images to pass the physical readout.

| Slice | Exact | Total |
|---|---:|---:|
| Legal moves | 580 | 1,152 |
| Pairs containing cursor and goal overlap | 0 | 572 |
| Blocked moves | 1,152 | 1,152 |
| Missed clicks | 13,824 | 13,824 |
| Cursor frames | 31,684 | 32,256 |
| Goal, walls and lamp, each | 32,256 | 32,256 |
| Complete histories with both bursts in one half, each order | 75 | 144 |
| Complete histories with separated bursts, each order | 70 | 144 |

The 99% movement and overlap requirements fail before any temporal
compression. The movement errors concentrate where the cursor shares
a cell with its target. The stored codes, decoder and physical readout
form a single path here. This check alone cannot say which caused the
failure. Inspect decoded images and alternative readouts for that
case before comparing reduced memories. The adaptive, fixed and random
comparisons were withheld. The result says nothing about which wins.

## Verification and reproduction

The setup passed the earlier vm450 and vm451 regression. Two routines
agreed on the physical fields across 64,512 scored images, and checked
the simulated labels and layout inventory. Swapping event order or
copying idle images failed all 1,152 histories. The independent code
review also found an inherent fixed-split disadvantage when both bursts
are in one half. Keep the separated case and absolute scores visible.

Use the [project environment](../CLAUDE.md) and the vm451 checkpoint.
From this directory run the following with a fresh local directory.
A failed lab gate ends reproduction at this point.

```sh
work=$(mktemp -d)
make OUT="$work" test preflight
```

[Evidence](/home/user/data/research/visual-motor-agent/exp_00486/out/setup.json)
and logs are in the same experiment directory. No compressed-arm scores
or forecast videos were produced.
