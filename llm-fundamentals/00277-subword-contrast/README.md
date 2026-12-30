# F277 · Recognizing which fragment follows

**Complete · Temporal learning passed, transfer failed** · [Plan](../tasks/00265-subword-contrast.md)
· [Training](../dev/subword_contrast.py) · [Evaluation](../dev/contrast_probe.py)
· [Tests](../dev/test_subword_contrast.py) · [Audit](../dev/audit277.py)
· Source `ec2ecd55` · `exp/00277`
· [Results](/home/user/data/research/llm-fundamentals/exp_00277/001_contrast/verified.json)

**The model found 6,224 of 8,192 real successors.** It scored 75.98%
in four-way choices, up 19.06 percentage points over the forecast model
on exactly the same pairs. When the question changed to finding a related
animal, its score was 24.61% against chance of 25%.

## What the change bought

[F273](../00273-subword-future/README.md) trained an MLP to predict
the next frozen [Vector](../00259-subword-slots/README.md) message.
Contrast trains the same 525,312-parameter map on both sides of the
pair. Both receive gradients. In each batch of 256 compute cosine at
temperature 0.10 and average the two directions of cross-entropy.
Shift has the same starting weights and receives rotated pairings.
Just ten of 4,194,304 pairs were unchanged by the shift. MSE and Raw
are unchanged F273 references scored by negative squared error. The
comparison includes the new treatment of successors and scoring rule.

Validation rose from 25.59% to 56.84%, 63.48%, 72.66% and 74.80%
at 0, 512, 2,048, 8,192 and 16,384 steps. Test only terminal weights.
The held-out interval for Contrast was 75.06–76.89%. Paired gains
were 17.83–20.28 points over MSE and 49.87–52.38 over Shift (95%,
5,000 resamples of entire groups of four).

| Key | Next | No shared ID | Animal | Stricter animal | Variance | Effective dimensions |
|---|---:|---:|---:|---:|---:|---:|
| Raw | 25.49% | 20.88% | 25.59% | 23.75% | 1.1731 | 92.3 |
| MSE | 56.92% | 58.10% | 25.59% | 22.81% | 0.1348 | 12.3 |
| Shift | 24.85% | 24.14% | 23.83% | 22.19% | 0.000087 | 3.4 |
| Contrast | 75.98% | 73.53% | 24.61% | 25.62% | 1.7642 | 34.0 |

The 2,950 disjoint pairs can still share syntax, style or topic. The
last columns use all 8,192 current keys and participation ratio. All
four maps made 8,113 different packets with the largest share just
0.22%. Shift had nearly constant vectors despite that diversity. The
trained contrast map passed both variation gates.

## How far did this transfer?

In [F269](../00269-subword-natural/README.md) use the current key
alone to select a reader address. The original animal markers all
survived decoding. On the 64 galleries Contrast scored 24.61% both
ways, interval 20.51–28.91%. The paired differences were −0.98 points
against Raw [−6.45, 4.49], −0.98 against MSE [−6.25, 4.49] and +0.78
against Shift [−5.47, 7.03]. The stricter 40 episodes overlap these.
Fixed context got 27.20% and a neutral marker 26.17%. The first
pooled choice was 30.08%. The gap to the aligned lexical control
was −0.05 points. No reliable improvement or 40% primary pass.

On [scripted examples](../00267-subword-animals/README.md) Contrast
scored 27.45% animal, 30.94% action, 8.25% joint and 24.41% theme.
For [reversed transfer roles](../00260-subword-events/README.md)
only 3.82% of centered choices succeeded with half credit for ties.
These reused diagnostics can expose shortcuts. They do not separate
every kind of similarity that the temporal task could exploit.

## Reproduce

Use original F273 inputs including the F267 replay, F273 outputs and
the open F146 cache with the [Makefile](Makefile). The 3090 was shared
during the 263-second training job. PyTorch 2.10.0+cu128, NumPy 2.4.2.
The closed exam stayed sealed.

```sh
export OUT=$(mktemp -d) CACHE=/tmp/tinystories-f146 CUDA_VISIBLE_DEVICES=0
make test preflight
```

Check the [control requirements](../tasks/00265-subword-contrast.json).

```sh
make run verify
cmp "$OUT/scores.json" "$OUT/verified.json"
```

Seven tests, preflight, both shared suites, training-message replay,
held key reproduction, original reference checks and the independent
CPU recount passed. The next comparison uses one passage with either
its true next span or a separate text synopsis as the query.
