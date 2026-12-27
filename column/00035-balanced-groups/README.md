# c/00035 · Which frozen group does each cue select?

**Complete · 2026-12-27** · Source `c/00035` (`a283684a`) · [Plan](../tasks/00026-balanced-groups.md) · [Selector](../dev/balanced_groups.py) · [Reproduce](Makefile)

**The selector chose either group correctly regardless of candidate
order.** It solved all 6,144 forecasts on longer commands. Always choosing
the first group scored 3,072. So did always choosing the same group or
fixing the meaning of each cue in advance. Every substituted intermediate
result redirected the answer to the donor tile.

[Switch the cue and order](/home/user/data/research/column/exp_00035/001_balanced/comparison.html) · [Scores by assignment](/home/user/data/research/column/exp_00035/001_balanced/summary.json) · [All decisions and answers](/home/user/data/research/column/exp_00035/001_balanced/evidence.json)

On the initial example, u means BA, listed second. The selector presses
button 28. Move BA to the first position. The answer stays at 28. Now
choose the training history where u means AB. The same tile and command
produce button 20. The controls distinguish those two changes.

## What did the learner see?

[Column 33](../00033-frozen-tiles/README.md) always rewarded the first
of two given groups. One of them left the tile unchanged. A fixed first
choice could pass. Here both groups change the board and use the same
two operations in opposite orders.

Reuse the frozen 6×6 skills from each of C33's two seeds, 0 and 1.
A rotates clockwise by 90°, B mirrors left to right and C converts
the marked location into one of 36 buttons under a hidden permutation.
Keep the learned assignment of the three original symbols to those skills.
Discard the extension's binding. Offer AB and BA as two callable groups.

Teach two anonymous cues u and v. One means AB, the other BA. Cross both
possible assignments with both candidate orders, starting each of the
four cells per seed from zero counts. Keep the tiles and cue sequence
fixed within a seed. The answer key stays in the simulator.

Each lesson contains a cue and the reader symbol. For each cue and
each of 36 mark positions, alternate candidates on two distinct tiles.
Shuffle the 72 blocks, giving 144 lessons per cell. Each trial runs
one candidate and C. Only exact agreement with the final one-hot button
earns a vote for that candidate under that cue. At the end, freeze the
group with more votes for each cue. Every correct candidate won **36/36**
and every incorrect candidate **0/36**. No tie needed resolution.

## Transfer

Write g for u or v. Test gC on new tiles, then test gAC and BgC without
updates. Both new contexts add one operation. The four longer outcomes
and two lesson outcomes are all distinct on each test tile. Each seed
uses 192 test tiles, eight at each of 24 positions off both diagonals.
These 384 layouts are reused across orders, assignments and contexts.
The 6,144 longer forecasts are paired tests of the same skills.

Per seed the following counts were identical. Each row covers 768
longer forecasts over both cues and positions. Each control executes
one group per prediction.

| First candidate | Meaning of u | Learned | First | Always AB | Fixed u = AB | Reversed credit |
|---|---|---:|---:|---:|---:|---:|
| AB | AB | 768 | 384 | 384 | 768 | 0 |
| AB | BA | 768 | 384 | 384 | 0 | 0 |
| BA | AB | 768 | 384 | 384 | 768 | 0 |
| BA | BA | 768 | 384 | 384 | 0 | 0 |

Across the four cells per seed, the learned binding scored 1,536/1,536
separately on gC, gAC and BgC. Each fixed control scored 768/1,536
per context. Redirecting each earned vote to the other group scored
zero. All planned criteria passed on both seeds.

Every predicted tile exactly matched the target before C. Swapping only
the cue changed the answer on every paired test. Replacing the first
callable's output with the corresponding output from the next tile
in cyclic order changed every answer to the donor's button. On gAC this
replaces an entire group output. On BgC it replaces B's output before the
selected group runs. Each donor has a different mark.

## What this establishes

A success bit can select either given group in this setting. The result
eliminates fixed candidate order and fixed cue meaning as sufficient
explanations. Selection is easy here. The two alternatives disagree
on every lesson, so even a single trial distinguishes them if the
learner knows exactly one is right. The 36 trials per candidate and cue
establish no minimum training requirement.

The grammar still supplies the groups, primitive boundaries and order
of execution. Two longer commands reduce to familiar transformations
(ABAC equals BC, BBAC equals AC). The other two produce maps absent
from C33's base lessons. The experiment tests new contexts for the cues.
Discovering which sequences deserve to become groups remains open.

## Cost and verification

- Per cell the shared trial history uses 432 primitive calls. The
  controls reuse these trials. Fixed choices could skip training.
  The selector stores four counts and retains two bindings.
- Per forecast each rule calls three skills on gC and four on gAC
  or BgC, totaling 4,224 calls per rule per cell. Donor checks cost
  another 4,224 calls per cell. These counts exclude simulator labels,
  routing bookkeeping and C33 pretraining.
- CPU, Python 3.12.3 and NumPy 2.4.2. Run `make test verify` here.
  To reproduce, run `make run verify OUT=/tmp/c35-new` with an empty
  directory and C33's original archive. The loader checks its digest.
- The [five tests](../dev/test_balanced_groups.py) and [independent
  recount](../dev/verify_balanced_groups.py) passed. The recount
  computes coordinate permutations separately and checks all frozen
  links, votes, routes, answers and substitutions. The 672 new training
  and test layouts are distinct up to reflection and rotation, including
  against the 4,320 archived layouts. A second run matched all files byte
  for byte. Chromium exercised 192 viewer states at each of three widths.
  The closed exam remained sealed.
