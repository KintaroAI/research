# Task 00170 — Predict a video in compressed space and time

**Approved and run 2026-12-15.** See the [vm-00156 report](../00156-video-prediction/README.md).
One transformer, vision only, watching. Reuse BW from vm-00154. Train Clip and Clip joint
on seeds 1 and 2 for 60,000 ticks each, with the same GPU for both models of a seed.

## The question

Can one spatial grid describe four consecutive frames well enough to predict the next eight,
including a change of direction? Does it help if the error on those future frames also trains
the encoder and decoder?

Imagine two short films that end with the same picture of a disc. In one the disc came from
the left, in the other from the right. A good code should keep the distinction. A more
demanding test is whether it keeps the difference between a near miss and a collision.

## What we already have

The [frame-code model](../dev/latent_wm.py) already encodes pixels, uses one transformer
to forecast a block of latent grids, and decodes them. Long forecasts feed the predicted
grids directly into the next call. Two changes would bring it closer to the proposed model.

1. `Model.codes` currently runs the encoder independently on every frame. Give the encoder
   four ordered frames at once and have the decoder recover all four from one grid.
2. `Model.losses` detaches the codes. In `update`, only the transformer takes gradients
   from the forecast. Let the error on future **pixels** also train the decoder and the
   encoder of the observed past. Keep the current gradient routing as a control.

The space and time compression follows the idea in the
[Sora technical report](https://openai.com/index/video-generation-models-as-world-simulators/).
Here the condition is the observed past, and the target is the actual continuation of
that world. [V-JEPA 2](https://arxiv.org/abs/2506.09985) is a useful reference for the
later move from passive observation to prediction conditioned on actions. We retain a
pixel decoder so the project's [common measures](../dev/wm_measures.py) can read the result.

## One forecast at tick t

Keep the 24 observed and 8 predicted frames of [vm-00154, BW](../00154-frames-at-once/README.md).
The dimensions below omit the batch. One tick still gives the model one frame.

```text
24 observed frames, each 64 × 64
              │
              ▼
6 ordered clips of 4 frames ── shared CNN encoder ──► 6 grids of 4 × 4 × 64
                                                           │
                                     96 observed tokens + 32 future positions
                                                           │
                                             one transformer, one pass
                                                           │
                                                           ▼
                                          2 predicted grids of 4 × 4 × 64
                                             │                        │
                                      shared CNN decoder       append to a copy
                                             │                 of the history
                                             ▼                        │
                                 frames t+1 through t+8        predict t+9 to t+16
```

- **Encoder.** Stack the four greyscale frames in chronological order as the input channels
  of `Eye(inp=4)`. Its filters can compare positions across frames. Keep the 4 × 4 grid
  and 64 continuous values per cell. No averaging or frame skipping. A clip ending at t
  contains t−3 through t. No clip straddles the boundary between past and future.
- **State.** Start with an ordered history of six grids. Encode the latest 24 observations
  ending at the current tick, realigning the groups each tick. This permits a forecast on
  every tick. For a short history repeat the earliest available frame on the left to complete
  its first group. Store observations for replay since the encoder changes during learning.
- **Predictor.** Reuse `Predictor.ahead_block` with six past grids and two future grids,
  16 tokens each, six layers, width 192, four heads and the wide position initialization.
  The observed tokens see their own and earlier grids. Future positions see the past and
  each other. They contain only learned positions and a blank. Predict both changes relative
  to the latest observed grid. No future pixels, codes, or noise enter the forecast.
- **Decoder.** Give `Hand` four output channels, one per time within a clip. Decode each
  predicted grid once, then concatenate in time. No skip path from pixels to output.
- **Longer forecasts.** Append the two predicted grids to a private copy of the six, drop
  the oldest two and repeat. Stop at the requested frame count, trimming the last block.
  A new real frame updates the observed history only. Calling `dream` twice with no new
  observation must yield the same answer.

| Per forecast | One frame per grid (BW) | Four frames per grid |
|---|---:|---:|
| Real frames seen / future frames decoded | 24 / 8 | 24 / 8 |
| Past / future grids | 24 / 8 | 6 / 2 |
| Past / future transformer tokens | 384 / 128 | 96 / 32 |
| Total tokens | 512 | 128 |
| Latent values for the observed history | 24,576 | 6,144 |
| Parameters in the proposed wiring | 4,114,881 | 4,113,348 |

The transformer has one quarter as many tokens and its dense attention matrix has one
sixteenth as many entries. End-to-end speed and memory need measuring. The main risk is
losing the exact instant a disc turns or the fraction of a pixel it moves in one tick.

## Learning

For one replay window, split the raw frames **before** encoding. Let E, T and D be the
encoder, transformer and decoder. Each error below is a mean over all its elements, with
pixels scaled to [0, 1]. Start with unit weights as in the continuous-code model.

```text
past, future = window[:24], window[24:32]
z = E(past)
y = E(future)                              # training targets and reconstruction only
p = forecast(T, z)                         # two predicted grids including the residual

reconstruction = MSE(D(concat(z, y)), window)
prediction     = MSE(D(p), future)
alignment      = MSE(p, stop_gradient(y))
```

| Error | Separate training | Joint training |
|---|---|---|
| Reconstruction | E, D | E, D |
| Future pixels | T | E through the past, T, D |
| Future codes | T | T |

Use parameter-specific gradients from the same forward pass. In joint training, accumulate
the gradients of reconstruction plus prediction for E and D, and prediction plus alignment
for T. Apply the two optimizer steps only after computing both sets. Detaching the target
alone would still let alignment change the encoder through the past. Restrict this gradient
to T because [vm-00002](../00002-acting-without-reward/README.md) found a representation
that became nearly constant when trained to make latent prediction easy. The joint model
still learns end to end from future pixels.

## First comparison

Change one factor at a time. Each row uses a single transformer.

| Model | Frames per grid | Training | What the comparison tells us |
|---|---:|---|---|
| BW | 1 | Separate | Existing reference from vm-00154, checked against vm-00155 |
| Clip | 4 | Separate | Cost and accuracy of representing four frames in one grid |
| Clip joint | 4 | Joint | Effect of letting the forecast train the encoder and decoder |

Reuse the BW checkpoints if available. The two new models should start from identical
weights for a given seed and see the same draws. If joint training helps, a one-frame joint
control can tell us later whether that gain also holds without temporal compression.
Keep [vm-00155's step-by-step model](../00155-block-at-equal-time/README.md) beside the
table as a reference. It has a different history length and training objective.

Proposed setup follows vm-00154. Use `configs/W1_discs.json` with `env.renew=500`,
60,000 ticks, seeds 1 and 2, a checkpoint every 5,000 ticks. At each update use the
newest complete window and seven replayed windows. Score the newest frame **before**
learning from it. Keep the current training loop's window in raw ticks. Convert to grid
counts inside the model. The proposed two seeds give an exploratory result.

### Checks before interpreting a score

1. Change every future target while holding the past fixed. Both predicted grids and all
   eight decoded predictions must stay unchanged. Also check the gradient routes in the
   table and the order of all four channels with distinct test frames.
2. Check one frame per grid against BW with identical weights. A forecast of eight frames
   must be the prefix of a forecast of sixteen. The second block must run without decoding
   the first and without any future observation. Check short histories and a partial block.
3. With the transformer's residual output at zero, the clip model repeats the **last four
   frames in order**. Compare against this reconstructed clip loop and the reconstructed
   last frame held still. A model that only improves on raw copying may have learnt
   reconstruction alone.
4. Decode real clips and measure position and size at each of their four offsets. If this
   already loses the disc or reverses its path, investigate compression first. Read matched
   opposite paths from [vm-00152](../00152-carried-state/README.md) ending at the same
   picture. Check whether reversing the preceding motion changes the forecast.

### How to judge the result

Use the same 64 real frames as the standard exam, then forecast 16. The model uses the
latest 24. Compare checkpoints at 35k through 60k on the working exam and spares 3001–3003.
Keep the final exam closed. Four exams of a checkpoint still come from one trained model.

- **Primary.** At tick 8 compare the share of food discs within 2 px, Clip against BW and
  Clip joint against Clip. Use vm-00154's rule for each comparison. A gain of at least
  .03 on both seeds on at least three exams counts as ahead. Apply the reverse rule for
  behind. Other outcomes stay unresolved. Repeat at tick 16 to assess the second block.
- **Failure cases.** Report the centre rule, area, missing discs, slower poison discs
  and first-frame skill. Split straight paths and turns. Show ticks 1–16 separately to
  expose errors at 4→5 and 8→9. Include a straight line through the last two visible
  positions and the two reconstruction controls. A tie under the primary rule alone
  cannot establish equivalent quality.
- **Cost.** Compare equal experience first. Record parameters, peak memory, training ticks
  per second and time to forecast 8 and 16 frames. For wall time distinguish a single
  run on a card from a full card as in [vm-00155](../00155-block-at-equal-time/README.md).
  Keep any new scripts for scoring and tables in Git with the code.

## What to try separately

**Refinement and continuation answer different questions.** A second prediction of ticks
1–8 can refine the same future. Predicting ticks 9–16 advances time. For refinement,
hold the past fixed, project the first draft into the future positions and ask the **same**
transformer for a residual correction. Train through both passes with a loss on each,
using its own draft during training. Compare the draft, the corrected forecast and a
one-pass model at comparable cost. For continuation, train on the second block fed by the
first, with no real frame between them. Test those changes separately.

**Noise.** Start deterministic. In [vm-00154, section 6](../00154-frames-at-once/README.md#6-the-cleaning-passes-reading-3),
four denoising passes lost 4.7–6.9 percentage points of food position accuracy at tick 8
against one pass on the same weights. This leaves deterministic refinement open. To test
regularization, perturb only the observed codes in training and evaluate clean predictions
on unfamiliar worlds. To sample several possible futures, use an ambiguous event such as
the court's serve and check frequencies across samples.

**A persistent shared state.** The six grids retain 24 frames. For memory beyond that
window, add a small grid of persistent tokens to the same transformer as proposed in
[section 16](../ARCHITECTURE.md#16-a-carried-state-then-many-small-predictors-the-plan-of-2026-12-12).
Update the live tokens from the previous state and the new observation each tick. Roll
copies forward during imagination. Train on replayed stretches with a warm-up and gradients
across updates. Test by resetting or swapping the state on matched histories whose last
24 observed frames agree. Include the window that feeds back its own predictions.

**Several inputs and outputs.** Later, let each encoder emit tokens with a source and a
timestamp. Give the same transformer the available vision, body, movement or language tokens
and a mask for missing inputs. Future movement may be provided as a proposed intervention.
Future observations remain targets. Let any number of decoders read the shared forecast,
including separate image and motion decoders for vision. Train with missing channels and
test whether a cue in one changes a prediction in another, as suggested by
[vm-00151](../00151-x-net/README.md). The first action test could use the
[scripted moving eye](00167-an-eye-that-moves.md) while the model still only watches.

## Check the design without a training run

The example below ran on CPU with synthetic inputs on 2026-12-15. The shape, prefix,
continuation, target isolation, single-frame equivalence and gradient checks passed.
There are 1,533 fewer parameters in Clip than in BW. These checks establish the wiring
only. No weights were trained and no exam was opened. This example leaves the existing
models and command-line options unchanged.

<details>
<summary>Run the PyTorch example from visual-motor-agent/dev</summary>

The model uses the existing encoder, transformer and decoder classes. The two gradient
computations share a graph here so that both training rules can be checked on the same
input and weights. A training run would use one rule and release the graph after the
second gradient calculation.

```bash
# Run from visual-motor-agent/dev
./venv/bin/python -B - <<'PY'
import torch
from torch import nn
from torch.nn.functional import mse_loss
from latent_wm import Eye, Hand, Predictor, Model, n_params

torch.set_num_threads(4)
torch.manual_seed(22)


class ClipModel(nn.Module):
    """Frames are float [batch, ticks, 64, 64] in [0, 1]."""
    def __init__(self, k=4):
        super().__init__()
        assert k in (1, 4)
        self.k = k
        self.eye = Eye(64, 32, inp=k)
        self.hand = Hand(64, 32)
        if k != 1:
            # In the prototype only, replace Hand's final one-channel layer.
            self.hand.net[-1] = nn.ConvTranspose2d(32, k, 4, 2, 1)
        self.tr = Predictor(64, 4, 16, 32 // k, 192, 6, 4, block=8 // k, wide=1)

    def encode(self, x):
        b, t, h, w = x.shape
        assert t % self.k == 0
        clips = x.reshape(-1, self.k, h, w)
        return self.eye(clips).reshape(b, t // self.k, 64, 4, 4)

    def decode(self, grids):
        return self.hand(grids.flatten(0, 1)).reshape(len(grids), -1, 64, 64)

    def forward(self, grids):
        return grids[:, -1:] + self.tr.ahead_block(grids)

    def predict(self, observed, ticks):
        assert observed.shape[1] > 0 and ticks > 0
        x = observed[:, -24:]
        pad = (-x.shape[1]) % self.k
        z = self.encode(torch.cat([x[:, :1].expand(-1, pad, -1, -1), x], 1))
        out = []
        for _ in range(0, ticks, 8):
            p = self(z)
            out.append(p)
            z = torch.cat([z, p], 1)[:, -(24 // self.k):]
        return self.decode(torch.cat(out, 1))[:, :ticks]

    def losses(self, window):
        assert window.shape[1] == 32
        past, future = window[:, :24], window[:, 24:]
        z = self.encode(past)
        p = self(z)
        y = self.encode(future)
        rec = mse_loss(self.decode(torch.cat([z, y], 1)), window)
        pred = mse_loss(self.decode(p), future)
        align = mse_loss(p, y.detach())
        return rec, pred, align, p, y, z

    def gradients(self, losses, joint):
        rec, pred, align = losses[:3]
        codec = list(self.eye.parameters()) + list(self.hand.parameters())
        g_codec = torch.autograd.grad(rec + pred if joint else rec, codec, retain_graph=True)
        g_tr = torch.autograd.grad(pred + align, self.tr.parameters(), retain_graph=True)
        return g_codec, g_tr


x = torch.rand(2, 32, 64, 64)
seen = x[:, :24]
bw = Model(dict(tokens=16, block=8, wide=1))
m = ClipModel()
print("Parameters (BW, Clip)", n_params(bw), n_params(m))
with torch.no_grad():
    z = m.encode(seen)
    assert z.shape == (2, 6, 64, 4, 4) and m(z).shape == (2, 2, 64, 4, 4)
    torch.testing.assert_close(m.predict(seen, 8), m.decode(z[:, -1:]).repeat(1, 2, 1, 1))

    # Make the zero-initialized residual nonzero for the dependency checks.
    nn.init.normal_(m.tr.out.weight, std=0.01)
    d = m.predict(seen, 16)
    assert d.shape == (2, 16, 64, 64)
    for ticks in (1, 8, 11, 16):
        torch.testing.assert_close(m.predict(seen, ticks), d[:, :ticks])
    torch.testing.assert_close(d[:, 8:], m.decode(m(torch.cat([z[:, 2:], m(z)], 1))))
    for length in (1, 3, 4, 5, 22, 23, 24, 27):
        assert m.predict(x[:, :length], 1).shape == (2, 1, 64, 64)
    other = x.clone()
    other[:, 24:] = 1 - other[:, 24:]
    assert torch.equal(m.losses(x)[3], m.losses(other)[3])

    # One frame per grid should recover the existing BW implementation.
    single = ClipModel(1)
    nn.init.normal_(bw.predictor.out.weight, std=0.01)
    for part, ref in ((single.eye, bw.eye), (single.hand, bw.hand), (single.tr, bw.predictor)):
        part.load_state_dict(ref.state_dict())
    pixels = (255 * seen).round().byte()
    got = single.predict(pixels.float() / 255, 16)
    torch.testing.assert_close((255 * got).round().byte(), bw.dream(pixels, 16))

losses = m.losses(x)
rec, pred, align, p, y, z = losses
for error in (pred, align):
    assert torch.autograd.grad(error, y, retain_graph=True, allow_unused=True)[0] is None
dz = torch.autograd.grad(pred, z, retain_graph=True)[0]
assert dz.abs().sum((0, 2, 3, 4)).gt(0).all()
separate, t0 = m.gradients(losses, False)
joint, t1 = m.gradients(losses, True)
assert all(g.isfinite().all() for g in (*separate, *joint, *t0, *t1))
assert all(torch.equal(a, b) for a, b in zip(t0, t1))
changed = [not torch.equal(a, b) for a, b in zip(separate, joint)]
split = len(list(m.eye.parameters()))
assert any(changed[:split]) and any(changed[split:])
print("Shape, continuation, target isolation, BW and gradient checks passed.")
PY
```

</details>
