# F391 · Let two views predict together after a passage is accepted

**Passed on both open panels** · [Plan](../tasks/00379-subword-hedge.md)
· [Setup](../tasks/00379-subword-hedge.json) · [Decisions](../dev/hedge_probe.py)
· [Replay](../dev/subword_hedge.py) · [Tests](../dev/test_subword_hedge.py)
· [Audit](../dev/audit391.py) · Source `dde68605` · `exp/00391`

**A 50/50 probability mixture retained 99.00% and 97.20% of
retrieval's gains. When the source was absent it turned a small
average loss into a small gain.** The extra logical reader work
was under 1.7%. This is replay on two known panels. In particular,
we have yet to establish whether an irrelevant passage would help
a mixture too.

## Keep the second view available

[F383](../00383-subword-finalists/README.md) and
[F386](../00386-subword-confirm/README.md) each asked 3,840 questions
in two banks. One bank contained a passage from the correct story
and the other lacked it. Hide 96 subwords after that passage, read
96 more, then predict 32 new subwords, each time revealing the
previous true answers. Use the same Two candidate selection and
acceptance rules throughout. Hard takes the chosen passage when
accepted. Otherwise it uses recent text alone.

On accepted trials only, Half uses **both** views. If the models
give a word 20% and 60% probability, the mixture gives it 40%.
We need only the two probabilities on the actual word to measure
that rule's log score. We can reconstruct both from archived
per-target costs. No new model fitting or forward passes.

## Less downside when the story is missing

Positive values are **savings against recent text alone** in bits
per new subword. Each column uses 3,840 trials. The Two rules use
the first calibration split, seed 3801.

| Weight given to the selected passage | F383 present | F383 missing | F386 present | F386 missing |
|---|---:|---:|---:|---:|
| Hard | .011922 | −.000807 | .011832 | −.001343 |
| **Half** | **.011802** | **.000756** | **.011501** | **.000607** |
| Quarter | .008349 | .000662 | .008073 | .000601 |
| Three quarters | .013114 | .000386 | .012856 | .000136 |
| Update | .012282 | .000668 | .012118 | .000435 |
| Always | .017443 | −.000755 | .018671 | −.001411 |
| Soft | .017637 | .002574 | .018757 | .002437 |

| Half versus Hard, paired 95% intervals | F383 | F386 |
|---|---:|---:|
| Present advantage | [−.0008945, .0007095] | [−.0011343, .0004508] |
| Missing advantage | [.0010976, .0020647] | [.0013458, .0026090] |
| Margin above 90% of present benefit | [.0004525, .0017362] | [.0002176, .0014863] |
| Margin over halving the missing cost | [.0009496, .0013805] | [.0010151, .0015664] |

The gain relative to Hard on missing trials was clear. The
intervals do not prove a benefit over recent text alone in every
setting. Use 5,000 paired resamples by story with fixed banks and
readers. The two banks per panel are paired, so do not treat
7,680 queries on that panel as independent stories.

## An update without training

Update starts accepted trials at a half. After a revealed answer,
multiply each view's weight by the probability it gave the answer
and normalize. Start over on the next query. On F386, before the
last answer, the mean weight on an accepted passage was 63.1%
when the source was present and 44.2% when absent.

For initial memory weight w this rule assigns the full sequence
the probability (1−w) times the suffix probability plus w times
the memory probability. Consequently it costs at most
−log₂(1−w) extra bits **per sequence** versus the suffix. With
w equal to a half that is one bit over 32 predictions. It assumes
both views keep seeing the same revealed text. It does not cover
a model generating its own future. On F386 the worst observed
additional cost fell from 18.31 bits for Hard to 4.74 for Half
and just under one for Update. On F383 it fell from 12.86 to
3.22 and just under one.

Always starts at a half even after rejection. Soft starts at 75%
on acceptance and 6.25% otherwise. Both update at every word.
Soft limits the additional cost to 2 bits after acceptance and
0.0932 after rejection. Its larger average benefits are secondary
observations that motivate a controlled test.

| Logical input positions including selection | F383 | F386 |
|---|---:|---:|
| Hard | 8,110,144 | 8,108,224 |
| Half, Quarter, Three quarters or Update | 8,247,431 | 8,241,701 |
| Soft or Always | 9,507,840 | 9,507,840 |

Charge the original 920 ranking and reference positions per trial
plus 127 when using the suffix and 191 when using the chosen record.
Half adds one suffix read on 1,081 or 1,051 accepted trials.
Soft and Always also read rejected winners. These counts leave
out search, caching, padding and mixture arithmetic. The replay
does not measure live elapsed time.

## Repeat

From this folder with archived DATA and a fresh OUT, run
`make test preflight`, check setup, admit, then `make run verify`.
The unchanged hard scores replayed exactly. We perturbed future
evidence, tested normalized toy probabilities, checked resets and
verified the sequence bound. A separate CPU implementation rebuilt
all weights from prefix likelihoods, counted positions and repeated
the intervals. Both dev suites passed.
See `~/data/research/llm-fundamentals/exp_00391/001_hedge/`.
