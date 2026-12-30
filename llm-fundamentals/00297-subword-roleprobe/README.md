# F297 · Did the tree forget who gave the gift?

**Complete · Primary failed** · [Plan](../tasks/00285-subword-roleprobe.md)
· [Readout](../dev/roleprobe_score.py) · [Panel](../dev/roleprobe_panel.py)
· [Study](../dev/subword_roleprobe.py) · [Tests](../dev/test_subword_roleprobe.py)
· [Audit](../dev/audit297.py) · Source `9506be68` · `exp/00297`
· [Results](/home/user/data/research/llm-fundamentals/exp_00297/001_roleprobe/verified.json)

**The adapted Synopsis key still gave chance accuracy with a supervised
readout. The original F263 tree retained accessible role information
but the readout depended heavily on where the event appeared.**

## Read the same keys another way

Take the two alternatives in [F285](../00285-subword-handoff/README.md)
that mention the same object but reverse who handed it to whom.
Fit on a separate 17,920-string panel using eight different nouns
and no original actor pair. In each of eight folds, remove **both**
tested actors from fitting. They may be familiar to the pretrained
network. No new fitting of any Transformer. The readout sees only
two keys when making its choice. Counterbalance actor mention order,
verb grammar and event location.

Compare plain cosine to two supervised tests. Linear learns how to
compare giver information directly. Factored learns two things,
which person was mentioned first and whether the grammar lists
the giver or receiver first. It multiplies the two estimates.
This explicitly supplies the decomposition during training.
The verbs come from familiar templates.

| Representation | Cosine | Linear | Factored | Factored at withheld positions | Isolated event |
|---|---:|---:|---:|---:|---:|
| F258 contextual mean | 51.42% | 55.34% | 63.69% | 63.53% | 76.94% |
| F263 Mean root | 50.06% | 52.15% | 68.97% | 50.23% | 97.00% |
| F283 Shift projection | 50.10% | 51.09% | 70.81% | 47.93% | 89.39% |
| F284 Next root | 50.46% | 51.52% | 62.24% | 52.47% | 77.73% |
| F284 Shift root | 50.15% | 52.59% | 70.18% | 60.76% | 86.77% |
| F284 Synopsis root | 50.28% | 51.08% | 51.96% | 51.38% | 58.42% |
| F284 Synopsis projection | 49.87% | 50.18% | 49.81% | 49.56% | 50.07% |

The primary F284 Synopsis projection scored 49.81% [48.71, 51.01].
Even allowing familiar actor names in the readout fit raised it
only to 54.04%. The shifted training control scored 51.75% on held
actors. There is no demonstrated matched-training gain here.
Intervals resample the actor pairs and noun rows with fits fixed.

## What the averages hide

The original F263 root reached 68.97% [65.91, 71.77]. At positions
1 and 3, present in the passage fitting data, it reached 87.34%
and 88.09%. At held positions 2 and 4 it scored 49.80% and 50.65%.
The aggregate passed the secondary screen, with withheld positions
only 0.23 points above its weak chance requirement. This is poor
location transfer. By comparison F258 reached 63.53% on withheld
positions. Shift can also preserve usable structure.

Supplying just the true 16-ID event raised F263 to 97.00%.
Applying the same event-trained readout directly to the 64-ID
root reached 50.40%. [F300](../00300-subword-unfold/README.md)
tests whether predicting four shorter children can recover that
access without supplying the answer position. The present result
establishes neither destruction of the information nor access by
the original search algorithm.

## Reproduce

Use [archived inputs](Makefile), the 4090 for frozen features
and single-threaded BLAS for readouts.

```sh
export OUT=$(mktemp -d) CUDA_VISIBLE_DEVICES=1
make test preflight
```

Check [requirements](../tasks/00285-subword-roleprobe.json), then run

```sh
make run verify
cmp "$OUT/scores.json" "$OUT/verified.json"
```

Four CPU tests, replay of eleven original feature sets, independent
fits in a second algebraic form, full recount and both shared suites
passed. All inputs came from open studies.
