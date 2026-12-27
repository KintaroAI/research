# F00034 · When is it worth keeping the old model?

**Complete · 2026-12-27** · [Plan](../tasks/00021-blocks.md) · [Code](../dev/block_writing.py) · [Tests](../dev/test_block_writing.py) · [Makefile](Makefile)

**Changing only the order exposed substantial forgetting between Shakespeare and stories.
One saved model helped in both directions.** The same test between two kinds of stories
found little lasting forgetting. A second copy still helped some mixed predictions there,
but simple averaging was better than trying to follow the source.

[Inspect the switch and move the training slider](/home/user/data/research/llm-fundamentals/exp_00034/comparison.html) · [Scores](/home/user/data/research/llm-fundamentals/exp_00034/summary.json)

## What changed

[F00033](../00033-matched-writing/README.md) alternated two sources every update.
Here each contributes exactly the same 2,048 batches in the same order, this time in
two uninterrupted blocks. S is normalized Shakespeare. G and H are normalized TinyStories
examples tagged GPT-4 and GPT-3.5. We loaded the first specialist with its full optimizer
state. The same Transformer continued training, with no access to old examples during the
second block. No arm stopped at the 512-update acquisition check.

## Does the first skill survive?

Lower bits per byte (BPB) means better prediction. The older source has a separate fixed
65,536-byte probe. The **8** column is eight optimizer updates, each using 2,048 targets.

| Order | Old at switch | After 8 | After 128 | After 512 | Old at end | Change | New at end |
|---|---:|---:|---:|---:|---:|---:|---:|
| S → G | 2.5681 | 2.7215 | 2.8961 | 3.0451 | 3.2768 | +0.7087 | 1.6079 |
| G → S | 1.7707 | 2.2081 | 2.3141 | 2.3915 | 2.4532 | +0.6825 | 2.4951 |
| G → H | 1.7707 | 1.8101 | 1.8172 | 1.7775 | 1.7360 | −0.0347 | 1.4411 |
| H → G | 1.6158 | 1.6906 | 1.6760 | 1.6474 | 1.5688 | −0.0470 | 1.5942 |

The story-only directions improved on the old probe by the end despite initially getting worse.
A warning based only on the first dip would overstate permanent damage here.

## Does the old snapshot pay for itself on a changing stream?

Use the two-probability filter of F00025, with no source inputs at evaluation. **Saved pair**
combines the original snapshot and its own continuation. **Independent** combines two
models trained separately from scratch. Fixed halves gives equal weight to the two snapshots.
The joint baseline uses one model trained on alternating batches. The evaluation has
the same shuffled, spliced texts as F00033. Typical visits last 512 bytes. The source
in the second column starts the test stream, independently of the training order.

| Train | Test first | Joint | Final alone | Fixed halves | Saved pair | By label | Independent |
|---|---|---:|---:|---:|---:|---:|---:|
| S → G | S | 2.2664 | 2.5874 | 2.2884 | 2.2112 | 2.2202 | 2.2778 |
| S → G | G | 2.2692 | 2.5917 | 2.2922 | 2.2141 | 2.2232 | 2.2800 |
| G → S | S | 2.2664 | 2.5861 | 2.3047 | 2.2493 | 2.2624 | 2.2778 |
| G → S | G | 2.2692 | 2.5874 | 2.3078 | 2.2517 | 2.2639 | 2.2800 |
| G → H | G | 1.7043 | 1.7940 | 1.7121 | 1.7244 | 1.7893 | 1.8150 |
| G → H | H | 1.7024 | 1.7933 | 1.7124 | 1.7240 | 1.7887 | 1.8148 |
| H → G | G | 1.7043 | 1.7701 | 1.7156 | 1.7235 | 1.7816 | 1.8150 |
| H → G | H | 1.7024 | 1.7723 | 1.7165 | 1.7251 | 1.7814 | 1.8148 |

For S → G the saved pair improved on the single final model by 0.741–0.744 BPB on the
older source and 0.011 on the newer one. For G → S those gains were 0.664–0.666
and about 0.007. Both met the planned 0.10 older-source and 0.03 overall gains with
less than 0.03 cost to the new source. They also beat the alternating model by
0.017–0.055 BPB overall. With typical visits of 64 bytes, the saved pair still saved
0.302–0.394 BPB against final alone in the two directions.

G → H also passed with 0.116–0.118 BPB gain on the older source of the mixed stream.
H → G missed with 0.077–0.079. In both cases fixed halves beat the filter and alternating
training beat them both. The benefit of combining two predictors on a spliced stream
can coexist with improvement on an uninterrupted old probe. Only the latter directly
measures whether the same skill got worse on the same examples.

## Limits and reproduction

The saved pair uses twice the inference weights and two forecasts per byte. We knew
exactly when to take the snapshot and could score both networks without a compute
limit. This is one seed and one change of training source. Try a detector that sees only
already observed errors and stores a recent copy before the scores deteriorate.

Run `make test run verify page OUT=/tmp/blocks34` with the F00033 archive and same raw
data. Fifteen tests passed. We checked order and starting weights, reloaded all 28
new checkpoints and reran every final forecast. A separate scalar recursion reproduced
the mixture means on all 16 mixed streams.
