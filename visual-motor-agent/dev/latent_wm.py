"""Task 00147 (vm-00134): a transformer on frame codes.

The owner, 2026-11-28: "can we use CNN to create "description of one frame" - 4000 numbers. And then accumulate these
frames and use it to train transformer? So transformer sees these numbers only and predicts next frame - so
transformer works only with these abstract numbers".

A PyTorch model beside the universal one (nothing of the C++/CUDA model is used):
  the eye    a CNN: the frame [S, S] to a code [C, G, G] (G = 4: a grid of 16 cells, C numbers each, in -1 .. 1);
  the hand   a mirrored CNN: a code back to a frame. Eye and hand learn from the painting error alone;
  the predictor  a causal transformer over the codes of the last `window` frames. It never sees a pixel. It predicts the
             change of the code from one frame to the next. tokens = 1: a frame's whole code is one token; tokens =
             G * G: a cell a token (a frame's tokens see each other and all earlier frames; all of the next frame is
             predicted at once). Its target is the next real frame's code, with no gradient into the eye; besides,
             the frame the hand paints from the predicted code is held against the real one, and that gradient goes
             to the predictor only.
The dream: from the codes of the last window - 1 real frames the predictor goes on by itself, code after code; frames
are painted only to be looked at.

The life (as lifetime.py's watching lives): one world stepped with null moves, a step of learning after every tick on
the newest window and batch - 1 windows drawn from all the life so far (real frames are kept, not codes). Before it
learns from a frame the model's picture of it is scored: the predicted code, painted (pred_err, pred_copy, pred_mean:
the summed squared error a frame in grey levels, as the other lives').

  life   --config configs/W1_discs.json --seed 1 -o OUT [--steps 60000] [--tokens 1] [--window 32] [--code 64]
         [--ahead 8 [--ahead_cut 1]]: task 00151, below; [--move 8 [--move_gap 4]] [--set env.slow=4]: task 00160
         [--save_every 5000]: task 00161
         writes OUT/info.json, metrics.jsonl, ckpt_<step>.pt (every 10,000 ticks, or --save_every) and ckpt_final.pt
  score  RUN [--step N] [--set work home] [--parts regular course] [--home-starts 64 --name home64]
         wm_measures' numbers through the adapter `Latent` (reset, observe, dream), in the token model's files
         (RUN/wm/step_<N>_pair_<set>.json), so `wm_measures.py compare` sets the two side by side.
  beside RUN RUN ... [--labels ...] [--set work|home64]
         lives of one world scored on the same set, a column each (Markdown).
  long   RUN RUN@draw0.7 ... [--labels ...]
         their long free dreams (the free part): the court's balls, the bright pixels by tick (Markdown).
  figure RUN RUN ... -o PNG [--labels ...]
         their dreams by dreamed tick: skill against copy, each kind of thing held.
  strip  RUN -o PNG [--beside RUN_OF_THE_TOKEN_MODEL]
         two stretches of the working set: the world, and under it the dreams.
  place  RUN [--step N] [--out DIR]
         task 00150, the disc world: what the code keeps of a disc's place and speed (real frames through the eye
         and back through the hand, read by wm_measures' finer reader; a ruler through two repainted frames).
Run with a CUDA PyTorch (~/venvs/vm-gpu/bin/python); the tests run it small on the CPU.

Task 00148 (vm-00135; the owner, 2026-11-29: "lets do descreete codes then"): `--levels L` (0: the code as above). Every
number of the code is rounded to one of L levels evenly spaced from -1 to 1, the gradient passing straight through the
rounding; the hand paints from the rounded code. The predictor gives the chances of every number's L levels in the
next frame's code, learnt by cross-entropy against the level the eye gives the next real frame (no painted frame in
its loss); at birth it says "the level this number has now". The dream: every number takes its most probable level
(`mode`), or one drawn by its chances raised to 1 / temperature (`score --decode draw0.7 [--dice N]`, RUN@draw0.7 in
`beside`, `figure`, `strip` and wm_video.py).

Task 00149 (vm-00136; the owner, 2026-11-29: "yes please"): `--soft W` with `--levels` (0: as above). The picture error
is back in the rounded code's loss: the hand paints the expected next code (every number's levels weighed by their
chances) and the picture is held against the real next frame, with the weight W beside the cross-entropy; the gradient
goes to the predictor only. `--pick 1`: the hand paints the picked code (every number's most probable level, the
code the dream uses) and the gradient is passed to the chances as if the expected code had been painted.

Task 00151 (vm-00138; the owner, 2026-11-29: "yes please, that sounds good for #1 and #2 and queue #3 after it"):
`--ahead K` (0: as above; the unrounded code only). The last K frames of every window are also predicted as a dream:
the first from real frames (the usual prediction), each further one from the real frames before and the predictor's
own predicted codes of the dreamed frames so far. Dreamed ticks 2 to K give a loss beside the usual one (weight
`--ahead_w`): the dreamed code against the eye's code of the real frame, and the frame painted from it against the
real one. The gradient passes back through the dream; `--ahead_cut 1` (the control) feeds a dreamed code in again
without its gradient.

Task 00160 (vm-00147; the owner, 2026-12-08: "there can be multiple bottlenecks ... another set is movement"; "yes lets
do this"): `--move M [--move_gap g]` (0: as above). A second bottleneck beside the frame's code: a movement eye, a CNN
that is given the frame g ticks before and the frame itself (g = 4; where there is no frame g ticks before, the earliest
there is), gives M numbers a cell, rounded to the code's levels where the code is rounded. A frame's code is then C + M
numbers a cell, the appearance numbers first; the predictor is the same transformer on tokens that wide and predicts
all of them. The hand paints from the appearance numbers alone, so a dream's picture is made as before. What teaches
the movement eye: a second hand paints the present frame from the appearance code of the frame g ticks before (given
without gradient) and the present frame's movement code; that painting error goes to the movement eye and the second
hand and to nothing else. Beside it the movement eye takes a penalty that keeps each of its numbers, before the tanh,
at a mean of 0 and a spread of 1 over a batch (`InRange`, weight `--move_pen`, 1), so that none can stand still as a
bias. Two forms that were looked at for 20,000 ticks and that no life ran with: `--move_place 1` (the mean by the
cell, with an offset by the cell in the eye, `Eye.place`: no pattern stands still over the cells, and the code moves
under the predictor) and `--move_diff 1` (the movement eye is also given what changed between its two frames, as a
third picture).
The log: `paint_m` (the second painting error), `blind` (the same with the movement code of
another window of the batch: what the code tells is the distance between the two), `stale` (the earlier picture
alone), `pen` (the penalty), `off` (the largest abs(mean) / sd of a movement number in a batch; with `--move_place` of a number at a
cell), `miss_m` and `move_m` (the movement numbers' levels; `miss` and `move` are the appearance numbers'). `life --set env.slow=4`: a setting of the config's world; `score --horizon 16`: the exam's
dreamed ticks (a slowed world's exam counts in ticks of the world not slowed).

Task 00168 (vm-00154; the owner, 2026-12-13: "can we try to train model to produce multiple frames at once? so as you
say model attend between space and time?"): `--block H` (0: as above; the unrounded code only). A window's last H
frames are a block that the predictor gives in ONE pass from the frames before it. The predictor is given the codes
of the past frames and H future places, each a learned blank token with its place in time and in the frame. A cell
of a future frame sees every cell of every past frame and of every future frame of the block; past cells see the
past as before and never a future place. Each future code is given as a change from the last real frame's code (at
birth: that frame held still). The loss is the model's two, on the H frames: the predicted codes against the eye's
codes of the real frames, and the frames painted from them against the real ones. The dream: a block a pass; a
longer dream goes on from the last window - H codes, real and dreamed (a seam every H ticks).
`--noise 1` (with --block): the cleaning passes of a video model in their plainest form. In learning the future
places are given the block's true codes with noise added, x = z + sigma x noise, sigma drawn anew for every window
(evenly in its logarithm from SIG_MIN to SIG_MAX; in a share PURE of the windows pure noise of the level SIG_MAX and
nothing of z), scaled by 1 / sqrt(sigma^2 + SIG_DATA^2), and the level is added to the blank token; the target is
the clean codes. The dream with P passes (`score --passes P`): the first pass is given pure noise and gives a draft;
each further pass is given the draft with the noise that is left at a lower level (sigma from SIG_MAX down to
SIG_LAST, evenly in its logarithm; x = draft + (sigma_next / sigma) x (x - draft): no new dice), and gives a new
draft. The dice of a dream are a generator of its own (number 0 unless one is given), so a dream is the same twice.
`--echo 1` (with --block; the owner, 2026-12-13: "8 real in, 8 out, no blanks"): no future places and no blank token.
The block's H frames are given out at the places of the last H real frames (the place of the j-th of them gives the
j-th future frame). Those H frames' tokens see every token of the past, each other included; earlier frames see
their own frame and earlier ones. The window's first window - H frames are the past as with blanks, so `--window 16
--block 8 --echo 1` is 8 real frames in and 8 out, and `--window 32` gives the same 24 past frames a block from
blanks has. A past shorter than H frames (a life's first ticks) is filled up in front with its first frame.
`--wide 1` (with --block, without --echo; added on the finding of the code's independent reader): the places in time
and in the frame are born with a spread of WIDE in place of .02. A blank future place is then something attention can
match on. Without it a block from blanks painted "the last frame held still" for the first 15,000 to 25,000 ticks of
its life (the reader's measure: the dream's error as a share of the error of holding the last frame; 1 while nothing
is learnt), where the arms without blanks learnt from the start. The log of a block has `hold`, the code error of
holding the last real frame, beside `code`: a block that has learnt nothing shows the two equal.

Task 00170 (vm-00156). With a continuous block from blanks, --clip K groups K consecutive frames into
one grid. Window and block still count frames. At birth the predictor repeats the last clip in order.
With --joint 1 the future picture error also trains the eye on the observed past and the hand.
Only the transformer learns from matching predicted codes to the codes of real future clips.

Task 00174 (vm-00160). With --joint 1, --two_blocks 1 trains on two successive forecasts,
feeding the predicted grids back with gradients. The control --two_blocks 2 feeds the real
first block back in training. Both add one block of targets to the sampled training window.
The transformer context and the free-running dream stay the same."""
import argparse
import hashlib
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

DEFAULT = dict(size=64, code=64, depth=32, tokens=1, window=32, d_model=192, layers=6, heads=4, batch=8, lr=3e-4, pix=1.0, levels=0, soft=0.0, pick=0,
               ahead=0, ahead_w=1.0, ahead_cut=0, move=0, move_gap=4, move_pen=1.0, move_place=0, move_diff=0, block=0, noise=0, echo=0, wide=0,
               clip=1, joint=0, two_blocks=0)
STAY = 3.0   # a rounded code at birth: the weight of "the level this number has now" in the predictor's chances
# task 00168, a block taught with noise: the levels of the noise in learning, the spread of a code's numbers the scaling
# takes, the lowest level a dream of several passes ends at, the share of windows given pure noise
SIG_MIN, SIG_MAX, SIG_DATA, SIG_LAST, PURE = 0.02, 3.0, 0.5, 0.05, 0.25
WIDE = 0.5   # --wide 1: the spread the places in time and in the frame are born with (a token's own numbers have about .7)


def pass_levels(passes):
    """Task 00168: the noise levels of a dream's passes, from SIG_MAX down to SIG_LAST evenly in the logarithm (one pass:
    SIG_MAX alone)."""
    if int(passes) != passes or passes < 1:
        raise ValueError("a dream has 1 pass or more")
    if passes == 1:
        return [SIG_MAX]
    return [SIG_MAX * (SIG_LAST / SIG_MAX) ** (i / (passes - 1)) for i in range(passes)]


def to_level(z, L):
    """The level (0 .. L - 1) of every number of a code z in -1 .. 1."""
    return torch.round((z + 1.0) * (0.5 * (L - 1))).long().clamp_(0, L - 1)


def of_level(i, L):
    """The value in -1 .. 1 of level i (0 .. L - 1)."""
    return i.to(torch.float32) * (2.0 / (L - 1)) - 1.0


def temperature(decode):
    """'draw' or 'draw0.7': the dice's temperature."""
    if not decode.startswith("draw"):
        raise ValueError("a decoding of the dream is mode, draw or draw<temperature>, not %r" % decode)
    T = float(decode[4:] or 1.0)
    if T <= 0:
        raise ValueError("a temperature above 0 (mode is the dream without dice)")
    return T


class Eye(nn.Module):
    """The frame [n, 1, S, S] in 0 .. 1 to its code [n, C, G, G] in -1 .. 1: stride-2 convolutions down to G = S / 16.
    inp (task 00160, the movement eye): the frames it is given side by side, [n, inp, S, S]; place: a learnable
    offset for each number at each of place x place cells (0 at birth), added before the tanh; raw: also the numbers
    before the tanh."""

    def __init__(self, code, depth, levels=0, inp=1, place=0):
        super().__init__()
        ch = [inp, depth, depth * 2, depth * 4, depth * 8]
        self.net = nn.Sequential(*[m for i in range(4) for m in (nn.Conv2d(ch[i], ch[i + 1], 4, 2, 1), nn.SiLU())])
        self.out = nn.Conv2d(ch[4], code, 1)
        self.levels = levels
        if place:
            self.place = nn.Parameter(torch.zeros(code, place, place))

    def forward(self, x, raw=False):
        r = self.out(self.net(x))
        if hasattr(self, "place"):
            r = r + self.place
        z = torch.tanh(r)
        if self.levels:   # task 00148: every number rounded to its level; the gradient passes as if it were not (z - z.detach() is exactly 0)
            z = of_level(to_level(z, self.levels), self.levels) + (z - z.detach())
        return (z, r) if raw else z


class InRange(nn.Module):
    """Task 00160: what keeps a movement code alive. A penalty on the movement eye's numbers before the tanh,
    r [..., M, G, G]. Why a penalty at all: a number that is the same at every tick is a bias to the hand that reads
    it, and the hand's first gradients drive it to an end of its range, where the tanh passes no gradient (the first
    short look: every movement number at -1 or 1 by tick 4,000, for good).

    The form the lives ran with (by_cell False): for each of the M numbers, its mean squared and (its standard
    deviation - 1) squared, both over the ticks and the cells of the batch counted together; the mean over the M. 0
    where every number has the mean 0 and the spread 1. It keeps no averages. Its known weakness: a number that
    differs from cell to cell and is the same at every tick has such a mean and such a spread, and at 20,000 ticks
    about nine tenths of a number's spread was of that kind (the reader's second round).

    by_cell (`--move_place 1`; looked at for 20,000 ticks, no life ran with it), of two parts:
      place   each number at each of the G * G cells: its usual value (its mean over the ticks) squared; the mean over
              them all. The usual value is a running average over the batches learnt from (rate; the first batch sets
              it); the penalty's value is its, and the gradient passes through the batch at hand's mean, so a batch
              that only happens to lie off (8 windows are few; in a slow world what differs from window to window is
              the movement) is not pulled back. The eye has an offset by the cell to meet it with (Eye.place);
      spread  each number: (its spread - 1) squared, the spread being the root mean square, over the ticks and the
              cells of the batch, of its distance from the usual value of its cell; the mean over the M.
    The running average is the penalty's own; no code is computed from it. With it nothing of the code stands still,
    and the code of the same frames changes in half to three quarters of its numbers within 100 learning steps (the
    fifth short look), which is why the lives did not run with it.

    Returns the penalty and, for the log, the largest abs(mean) / sd of a number (by_cell: of a number at a cell);
    `parts` keeps the two parts of the last call."""

    def __init__(self, numbers, cells, by_cell=False, rate=0.01):
        super().__init__()
        self.by_cell, self.rate, self.parts = by_cell, rate, None
        if by_cell:
            self.register_buffer("mean", torch.zeros(numbers, cells))
            self.register_buffer("seen", torch.zeros((), dtype=torch.long))

    def forward(self, r):
        if not self.by_cell:
            r = r.transpose(-3, 0).reshape(r.shape[-3], -1)                         # [M, everything else]
            m, sd = r.mean(1), r.std(1, unbiased=False)
            self.parts = ((m ** 2).mean(), ((sd - 1.0) ** 2).mean())
            return (m ** 2 + (sd - 1.0) ** 2).mean(), float((m.abs() / (sd + 1e-12)).max().detach())
        r = r.reshape(-1, r.shape[-3], r.shape[-2] * r.shape[-1])                   # [ticks, M, cells]
        mb = r.mean(0)
        with torch.no_grad():
            if int(self.seen) == 0:
                self.mean.copy_(mb)
            else:
                self.mean.lerp_(mb, self.rate)
            self.seen += 1
        m = self.mean + (mb - mb.detach())
        sd = ((r - self.mean) ** 2).mean((0, 2)).clamp_min(1e-12).sqrt()            # [M]
        self.parts = ((m ** 2).mean(), ((sd - 1.0) ** 2).mean())
        return self.parts[0] + self.parts[1], float((self.mean.abs() / sd[:, None]).max().detach())


class Hand(nn.Module):
    """A code [n, C, G, G] back to ordered frames [n, out, S, S] in 0 .. 1."""

    def __init__(self, code, depth, out=1):
        super().__init__()
        ch = [depth * 8, depth * 4, depth * 2, depth]
        self.inp = nn.Conv2d(code, ch[0], 1)
        up = [m for i in range(3) for m in (nn.ConvTranspose2d(ch[i], ch[i + 1], 4, 2, 1), nn.SiLU())]
        self.net = nn.Sequential(*up, nn.ConvTranspose2d(ch[3], out, 4, 2, 1))

    def forward(self, z):
        return torch.sigmoid(self.net(F.silu(self.inp(z))))


class Block(nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        self.n1, self.n2, self.heads = nn.LayerNorm(d), nn.LayerNorm(d), heads
        self.qkv, self.proj = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(self, x, mask, keep=None):
        B, N, d = x.shape
        q, k, v = self.qkv(self.n1(x)).view(B, N, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4)
        if keep is not None:                                                        # task 00151: for `more`
            keep.append((k, v))
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)                 # mask: True where a token may look
        x = x + self.proj(a.transpose(1, 2).reshape(B, N, d))
        return x + self.mlp(self.n2(x))

    def more(self, x, kv):
        """Task 00151: the tokens x [B, n, d] of one more frame after the tokens whose keys and values are kv: they
        see all of those and each other, as `forward` lets a frame's tokens. Returns their output and the keys and
        values with theirs added."""
        B, n, d = x.shape
        q, k, v = self.qkv(self.n1(x)).view(B, n, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4)
        k, v = torch.cat([kv[0], k], 2), torch.cat([kv[1], v], 2)
        x = x + self.proj(F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(B, n, d))
        return x + self.mlp(self.n2(x)), (k, v)


class Predictor(nn.Module):
    """Codes [B, T, C, G, G] of T frames to the predicted change of each frame's code to the next [B, T, C, G, G].
    A token sees the tokens of its own frame and of all earlier frames, never a later one.
    levels (task 00148, a rounded code): the chances' logits of every number's levels in the next code instead
    [B, T, C, G, G, L], the level each number has now weighed by `stay`."""

    def __init__(self, code, grid, tokens, window, d, layers, heads, levels=0, block=0, noise=0, echo=0, wide=0):
        super().__init__()
        if tokens not in (1, grid * grid):
            raise ValueError("tokens a frame: 1 (the whole code) or %d (a cell of the grid each)" % (grid * grid))
        self.code, self.grid, self.tokens, self.window, self.levels = code, grid, tokens, window, levels
        self.width = code * grid * grid // tokens                                   # the numbers a token holds
        self.inp, self.out = nn.Linear(self.width, d), nn.Linear(d, self.width * max(1, levels))
        if levels:
            self.stay = nn.Parameter(torch.tensor(STAY))
        self.when = nn.Parameter(torch.zeros(window, 1, d))                         # the frame's place in the window
        self.where = nn.Parameter(torch.zeros(1, tokens, d))                        # the token's place in the frame
        nn.init.normal_(self.when, std=0.02), nn.init.normal_(self.where, std=0.02)
        self.blocks = nn.ModuleList([Block(d, heads) for _ in range(layers)])
        self.norm = nn.LayerNorm(d)
        nn.init.zeros_(self.out.weight), nn.init.zeros_(self.out.bias)              # at birth: no change, the next code is this one
        frame = torch.arange(window).repeat_interleave(tokens)
        self.register_buffer("mask", frame[None, :] <= frame[:, None], persistent=False)
        self.block, self.noise, self.echo = int(block), int(noise), int(echo)
        if self.block and not self.echo:   # task 00168: made after the rest, so that a model without a block is born as before
            self.blank = nn.Parameter(torch.zeros(d))                                # a future place: nothing but its place
            nn.init.normal_(self.blank, std=0.02)
            if self.noise:   # the block's noised codes, and the level of the noise
                self.inp_x = nn.Linear(self.width, d)
                self.level = nn.Sequential(nn.Linear(1, d), nn.SiLU(), nn.Linear(d, d))
            if wide:   # the places born wide enough for a blank place to be matched on (drawn last: nothing else is born otherwise)
                nn.init.normal_(self.when, std=WIDE), nn.init.normal_(self.where, std=WIDE)

    def split(self, z):                                                             # [B, T, C, G, G] -> [B, T, tokens, width]
        B, T = z.shape[:2]
        if self.tokens == 1:
            return z.reshape(B, T, 1, -1)
        return z.reshape(B, T, self.code, self.tokens).transpose(2, 3)

    def join(self, t):                                                              # the inverse of split (axes after the numbers stay)
        B, T = t.shape[:2]
        if self.tokens > 1:
            t = t.transpose(2, 3)
        return t.reshape(B, T, self.code, self.grid, self.grid, *t.shape[4:])

    def forward(self, z, keep=None):
        """keep (task 00151): a list that takes every block's keys and values, for `more`."""
        B, T = z.shape[:2]
        if T > self.window:
            raise ValueError("%d frames for a window of %d" % (T, self.window))
        x = self.inp(self.split(z)) + self.when[:T] + self.where                    # [B, T, tokens, d]
        x = x.reshape(B, T * self.tokens, -1)
        m = self.mask[:T * self.tokens, :T * self.tokens]
        for b in self.blocks:
            x = b(x, m, keep)
        x = self.out(self.norm(x))
        if not self.levels:
            return self.join(x.view(B, T, self.tokens, self.width))
        logits = self.join(x.view(B, T, self.tokens, self.width, self.levels))
        return logits + self.stay * F.one_hot(to_level(z, self.levels), self.levels)

    def block_mask(self, n, device=None):
        """Task 00168: who may look at whom among the tokens of n past frames and the block's (True: may look). A
        past frame's tokens see their own frame and earlier ones, never a future place; a future place's tokens see
        every token. echo: there are no future places; the tokens of the last `block` of the n frames, which give
        the block out, see every token, and earlier frames their own frame and earlier ones."""
        if self.echo:
            frame = torch.arange(n, device=device).repeat_interleave(self.tokens)
            return (frame[None, :] <= frame[:, None]) | (frame[:, None] >= n - self.block)
        frame = torch.arange(n + self.block, device=device).repeat_interleave(self.tokens)
        return (frame[None, :] <= frame[:, None]) | (frame[:, None] >= n)

    def ahead_block(self, z, x=None, sigma=None, *, draft=None, condition=None):
        """Task 00168: the codes of the `block` frames after the frames z [B, n, C, G, G] (n from 1 to window - block),
        in one pass, each as a change from the last given frame's code: [B, block, C, G, G]. The past frames stand at
        the places in time just before the block's (a shorter past leaves the earliest places empty). A future
        place's tokens see every token of the past and of the block; a past frame's see their own frame and earlier
        ones. With noise: x [B, block, C, G, G] the block's noised codes (or a draft with noise left) and sigma [B]
        the level of the noise. echo: the same block read at the places of the last `block` real frames, with no
        future places (a past shorter than that is filled up in front with its first frame).
        Task 00176: a deterministic draft reuses the past input projection in the future slots."""
        H, W = self.block, self.window
        if not H:
            raise ValueError("ahead_block: a model with a block (block)")
        B, n = z.shape[:2]
        if draft is not None and (self.echo or self.noise or draft.shape != (B, H, *z.shape[2:])):
            raise ValueError("a draft needs one grid per future slot, without echo or noise")
        if condition is not None and (self.echo or self.noise or draft is not None
                                      or condition.shape != (B, n + H, self.when.shape[-1])):
            raise ValueError("expected one conditioning vector per past and future grid of a blank forecast")
        if not 1 <= n <= W - H:
            raise ValueError("%d past frames for a window of %d with a block of %d" % (n, W, H))
        if self.echo:   # no future places: the last H real frames' places give the block out
            if x is not None or sigma is not None:
                raise ValueError("noised codes are for a block taught with noise (noise)")
            if n < H:   # a life's first ticks: the past filled up in front with its first frame
                z, n = torch.cat([z[:, :1].expand(B, H - n, *z.shape[2:]), z], 1), H
            xx = (self.inp(self.split(z)) + self.when[W - H - n:W - H] + self.where).reshape(B, n * self.tokens, -1)
            mask = self.block_mask(n, z.device)
            for b in self.blocks:
                xx = b(xx, mask)
            out = self.out(self.norm(xx[:, (n - H) * self.tokens:]))
            return self.join(out.view(B, H, self.tokens, self.width))
        past = self.inp(self.split(z)) + self.when[W - H - n:W - H] + self.where     # [B, n, tokens, d]
        fut = (self.blank + self.when[W - H:] + self.where).expand(B, H, self.tokens, -1)
        if self.noise:
            if x is None or sigma is None:
                raise ValueError("a block taught with noise is given the noised codes and the level of the noise")
            sigma = sigma.to(z.dtype).view(B, 1, 1, 1)
            scaled = x / torch.sqrt(sigma.view(B, 1, 1, 1, 1) ** 2 + SIG_DATA ** 2)
            fut = fut + self.inp_x(self.split(scaled)) + self.level(torch.log(sigma).view(B, 1)).view(B, 1, 1, -1)
        elif x is not None or sigma is not None:
            raise ValueError("noised codes are for a block taught with noise (noise)")
        if draft is not None:
            fut = fut + self.inp(self.split(draft))
        if condition is not None:  # task 00183, time-aligned commands shared by all spatial positions
            past = past + condition[:, :n, None]
            fut = fut + condition[:, n:, None]
        xx = torch.cat([past, fut], 1).reshape(B, (n + H) * self.tokens, -1)
        mask = self.block_mask(n, z.device)
        for b in self.blocks:
            xx = b(xx, mask)
        out = self.out(self.norm(xx[:, n * self.tokens:]))
        return self.join(out.view(B, H, self.tokens, self.width))

    def more(self, z, kept, t):
        """Task 00151 (the unrounded code): the predicted change of one more frame's code z [B, C, G, G], the frame at
        place t of the window, after the t frames whose keys and values are in `kept` (a pair a block, as `forward`
        keeps them, cut to those frames' tokens). Only the new frame's tokens are computed: a frame's tokens see
        earlier frames and their own, so nothing computed for the earlier frames changes. Returns the change
        [B, C, G, G] and the keys and values with this frame's added."""
        if self.levels:
            raise ValueError("more: the unrounded code only")
        if t >= self.window:
            raise ValueError("place %d in a window of %d" % (t, self.window))
        B = z.shape[0]
        x = (self.inp(self.split(z[:, None])) + self.when[t] + self.where).reshape(B, self.tokens, -1)
        out = []
        for b, kv in zip(self.blocks, kept):
            x, kv = b.more(x, kv)
            out.append(kv)
        return self.join(self.out(self.norm(x)).view(B, 1, self.tokens, self.width))[:, 0], out


class Model(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        c = self.cfg = dict(DEFAULT, **cfg)
        self.grid = c["size"] // 16
        self.move, self.gap = int(c["move"]), int(c["move_gap"])   # task 00160: the movement code's numbers a cell (0: none)
        if self.move < 0 or (self.move and self.gap < 1):
            raise ValueError("a movement code has numbers a cell (move, 0: none) and a gap of 1 tick or more (move_gap)")
        self.block, self.noise = int(c.get("block", 0)), int(c.get("noise", 0))   # task 00168: a block of frames in one pass (0: none)
        self.echo = int(c.get("echo", 0))                                           # the block given out at the last real frames' places, no blanks
        if self.block and not 1 <= self.block < c["window"]:
            raise ValueError("a block is 1 frame or more and leaves at least one frame of the window before it")
        if self.noise and not self.block:
            raise ValueError("noise belongs to a block (block)")
        if self.echo and (not self.block or self.noise or c["window"] < 2 * self.block):
            raise ValueError("echo gives a block out at the last real frames' places: it needs a block, no noise, and a window of twice the block or more")
        if int(c.get("wide", 0)) and (not self.block or self.echo):
            raise ValueError("wide is for a block from blank places (block, not echo)")
        self.clip = int(c["clip"])
        if self.clip != c["clip"] or self.clip < 1 or c["window"] % self.clip or self.block % self.clip:
            raise ValueError("--clip must be a positive integer dividing both --window and --block")
        if c["joint"] not in (0, 1):
            raise ValueError("--joint must be 0 or 1")
        self.two_blocks = c["two_blocks"]
        if self.two_blocks not in (0, 1, 2) or (self.two_blocks and not c["joint"]):
            raise ValueError("--two_blocks needs --joint 1 and mode 1 (predicted) or 2 (real), or 0 to disable")
        self.train_window = c["window"] + (self.block if self.two_blocks else 0)
        if (self.clip > 1 or c["joint"]) and (not self.block or self.noise or self.echo or self.move or c["levels"] or c["ahead"]):
            raise ValueError("--clip and --joint require a continuous block from blanks without noise, echo, move or ahead")
        self.eye = Eye(c["code"], c["depth"], c["levels"], inp=self.clip)
        self.hand = Hand(c["code"], c["depth"], out=self.clip)
        self.predictor = Predictor(c["code"] + self.move, self.grid, c["tokens"], c["window"] // self.clip,
                                   c["d_model"], c["layers"], c["heads"], c["levels"],
                                   block=self.block // self.clip, noise=self.noise, echo=self.echo, wide=int(c["wide"]))
        if self.move:   # made after the rest, so that the eye and the hand are born as in a model without it
            self.eye_m = Eye(self.move, c["depth"], c["levels"], inp=3 if c["move_diff"] else 2, place=self.grid if c["move_place"] else 0)
            self.hand_m = Hand(c["code"] + self.move, c["depth"])
            self.range = InRange(self.move, self.grid ** 2, by_cell=bool(c["move_place"]))   # the penalty that keeps the movement numbers in range
        self.last, self.far = {}, None   # far (task 00151): the loss of the dreamed ticks of the last call of `losses`
        self.second = None               # task 00160: the second hand's painting error of the last call of `losses`,
        self.hold = None                 # and that penalty

    def painters(self):
        """What learns from a painting error: the eye and the hand, and with a movement code its eye and the second hand."""
        return [p for m in (self.eye, self.hand) + ((self.eye_m, self.hand_m) if self.move else ()) for p in m.parameters()]

    def earlier(self, n, lead):
        """Task 00160: for the last n - lead of n frames given, the place among them of the frame `move_gap` before
        each (the earliest given where there is none)."""
        return (torch.arange(lead, n) - self.gap).clamp_(min=0)

    def movement(self, x, lead=0, raw=False):
        """Task 00160: the movement code [B, T, M, G, G] of the last T of the frames x [B, lead + T, S, S] in 0 .. 1.
        The movement eye is given every frame with the one `move_gap` before it. raw: also its numbers before the tanh."""
        B, n = x.shape[:2]
        then = self.earlier(n, lead).to(x.device)
        pair = [x[:, then], x[:, lead:]]
        if self.cfg["move_diff"]:   # and what changed between the two, as a third picture
            pair.append(pair[1] - pair[0])
        out = self.eye_m(torch.stack(pair, 2).reshape(B * (n - lead), len(pair), *x.shape[2:]), raw=raw)
        shape = (B, n - lead, -1, self.grid, self.grid)
        return (out[0].view(shape), out[1].view(shape)) if raw else out.view(shape)

    def codes(self, frames, lead=0):
        """Frames u8 or float [B, T, S, S] (grey levels) to their codes [B, T // clip, C, G, G]. With a movement code (task
        00160) [B, T, C + M, G, G], the appearance numbers first; lead: that many frames in front of the T are given
        for the movement eye only (frames [B, lead + T, S, S])."""
        B, T = frames.shape[0], frames.shape[1] - lead
        if not self.move:
            if lead:
                raise ValueError("frames in front of the window are for a movement code (move)")
            if not T or T % self.clip:
                raise ValueError("codes needs one or more complete clips")
            x = frames.reshape(B * (T // self.clip), self.clip, *frames.shape[2:]).float() / 255.0
            return self.eye(x).view(B, T // self.clip, -1, self.grid, self.grid)
        return torch.cat(self.apart(frames, lead), 2)

    def apart(self, frames, lead=0, raw=False):
        """Task 00160: the two parts of `codes`, the appearance code [B, T, C, G, G] and the movement code
        [B, T, M, G, G] of the last T of the frames [B, lead + T, S, S]; raw: and the movement eye's numbers before
        the tanh."""
        B, T = frames.shape[0], frames.shape[1] - lead
        x = frames.float() / 255.0
        za = self.eye(x[:, lead:].reshape(B * T, 1, *frames.shape[2:])).view(B, T, -1, self.grid, self.grid)
        return (za,) + (self.movement(x, lead, True) if raw else (self.movement(x, lead),))

    def paint(self, z):
        """Codes [B, T, C, G, G] to frames [B, T * clip, S, S] in 0 .. 1. Of a code with movement numbers (task 00160) the
        hand reads the appearance numbers alone."""
        B, T = z.shape[:2]
        z = z.reshape(B * T, *z.shape[2:])
        return self.hand(z[:, :self.cfg["code"]] if self.move else z).view(B, T * self.clip, *([self.cfg["size"]] * 2))

    def pick(self, logits, decode="mode", gen=None):
        """A rounded code from its levels' chances [..., L]: every number's most probable level (mode), or a level
        drawn by its chances raised to 1 / temperature (draw, draw0.7; gen: the dice)."""
        L = logits.shape[-1]
        if decode == "mode":
            return of_level(logits.argmax(-1), L)
        p = torch.softmax(logits / temperature(decode), -1)
        return of_level(torch.multinomial(p.reshape(-1, L), 1, generator=gen).view(logits.shape[:-1]), L)

    def next_codes(self, z, decode="mode", gen=None):
        """The predicted code of the frame after each of z's frames [B, T, C, G, G]."""
        if self.cfg["levels"]:
            return self.pick(self.predictor(z), decode, gen)
        if decode != "mode":
            raise ValueError("dice need a rounded code (levels)")
        return z + self.predictor(z)

    def history(self, frames):
        """The codes a dream starts from: of the last window - 1 of the real frames given [B, k, S, S] (with a block,
        task 00168: the last window - block); with a movement code (task 00160) up to `move_gap` more frames in front
        are used, for the movement eye only."""
        k = self.cfg["window"] - (self.block or 1)
        if not self.move:
            frames = frames[:, -k:]
            pad = -frames.shape[1] % self.clip
            if pad:  # align the newest clip to the current tick, even at the start of a life
                frames = torch.cat([frames[:, :1].expand(-1, pad, -1, -1), frames], 1)
            return self.codes(frames)
        frames = frames[:, -(k + self.gap):]
        return self.codes(frames, max(0, frames.shape[1] - k))

    def block_codes(self, z, passes=1, gen=None):
        """Task 00168: the codes of the block after z [B, n, C, G, G], shape [B, block // clip, C, G, G]. From blanks in
        one pass; a block taught with noise from pure noise in `passes` passes (the first gives a draft; each further
        one is given the draft with the noise that is left at a lower level, and no new dice). gen: the dice of the
        first pass's noise (number 0 if none is given: a dream is the same twice; `dream` gives every block of one
        dream the same generator, so a later block has other noise than the first)."""
        base = z[:, -1:]
        if not self.noise:
            if passes != 1:
                raise ValueError("several passes are for a block taught with noise (noise)")
            return base + self.predictor.ahead_block(z)
        B = z.shape[0]
        if gen is None:
            gen = torch.Generator(device=z.device).manual_seed(0)
        levels = pass_levels(passes)
        unit = torch.randn((B, self.block) + tuple(z.shape[2:]), generator=gen, device=z.device, dtype=z.dtype)
        x = SIG_MAX * unit
        for i, s in enumerate(levels):
            draft = base + self.predictor.ahead_block(z, x, torch.full((B,), s, device=z.device, dtype=z.dtype))
            if i + 1 < len(levels):
                # the first pass was given noise alone, with nothing of a draft in it: what the second is given is the
                # draft and that noise at the next level (as learning gives the truth and noise). From then on the
                # noise that is left is what x holds beside the draft.
                x = draft + levels[i + 1] * unit if i == 0 else draft + (levels[i + 1] / s) * (x - draft)
        return draft

    @torch.no_grad()
    def dream(self, frames, H, decode="mode", gen=None, passes=1):
        """From real frames u8 [B, k, S, S] (the last window - 1 are used), H dreamed frames u8 [B, H, S, S]: the
        predictor goes on from its own codes; no painted frame is read again. With a movement code (task 00160) up to
        `move_gap` more frames in front are used, for the movement eye only. With a block (task 00168): a block a
        pass (or `passes` passes), each further block from the last window - block codes, real and dreamed."""
        if self.block:
            if decode != "mode":
                raise ValueError("dice need a rounded code (levels)")
            k = (self.cfg["window"] - self.block) // self.clip
            z, out = self.history(frames), []
            if self.noise and gen is None:   # one set of dice a dream: a block's noise is not the block before's
                gen = torch.Generator(device=z.device).manual_seed(0)
            for _ in range(0, H, self.block):
                nxt = self.block_codes(z, passes, gen)
                out.append(nxt)
                z = torch.cat([z, nxt], 1)[:, -k:]
            grids = (H + self.clip - 1) // self.clip
            return (self.paint(torch.cat(out, 1)[:, :grids])[:, :H] * 255.0).round().clamp(0, 255).to(torch.uint8)
        if passes != 1:
            raise ValueError("several passes are for a block taught with noise (block, noise)")
        k = self.cfg["window"] - 1
        z = self.history(frames)
        out = []
        for _ in range(H):
            if self.cfg["levels"]:   # the dice are thrown for the new frame's numbers only
                nxt = self.pick(self.predictor(z)[:, -1:], decode, gen)
            else:
                nxt = self.next_codes(z, decode)[:, -1:]
            out.append(nxt)
            z = torch.cat([z, nxt], 1)[:, -k:]
        return (self.paint(torch.cat(out, 1)) * 255.0).round().clamp(0, 255).to(torch.uint8)

    def losses(self, frames, lead=0):
        """A batch of windows u8 [B, T, S, S]: the painting error (eye and hand), and the predictor's two errors (the
        next code against the eye's, the frame painted from it against the real one). Returns the three and the
        parameter groups each belongs to. With a movement code (task 00160) the windows come with `lead` frames in
        front, [B, lead + T, S, S], for the movement eye, and `second` is the second hand's painting error: the
        present frame from the appearance code of the frame `move_gap` before (no gradient into it) and the present
        frame's movement code."""
        x = frames.float() / 255.0
        C, more = self.cfg["code"], {}
        if self.clip > 1 or self.cfg["joint"]:
            # Split raw ticks first. No encoder call can see across the forecast boundary.
            if self.two_blocks and frames.size(1) != self.train_window:
                raise ValueError(f"--two_blocks expects {self.train_window} training frames")
            horizon = self.block * (2 if self.two_blocks else 1)
            past = self.codes(frames[:, :-horizon], lead)
            want = self.codes(frames[:, -horizon:])
            paint = F.mse_loss(self.paint(torch.cat([past, want], 1)), x)
            nxt = self.block_codes(past if self.cfg["joint"] else past.detach())
            if self.two_blocks:
                # Only the control can read the first real target block. Never detach the predicted feedback.
                feedback = nxt if self.two_blocks == 1 else want[:, :nxt.size(1)]
                context = torch.cat([past, feedback], 1)[:, -past.size(1):]
                nxt = torch.cat([nxt, self.block_codes(context)], 1)
            self.last["hold"] = float(F.mse_loss(past[:, -1:].detach().expand_as(want), want.detach()))
            return paint, F.mse_loss(nxt, want.detach()), F.mse_loss(self.paint(nxt), x[:, -horizon:])
        if self.move:   # task 00160: each painting error from its own eye's code, so that neither reaches the other eye
            x, front = x[:, lead:], x[:, :lead]
            B, T = x.shape[:2]
            za, zm, rm = self.apart(frames, lead, raw=True)
            self.hold, off = self.range(rm)
            z = torch.cat([za, zm], 2)
            with torch.no_grad():   # the appearance codes of the frames in front, and every frame's earlier one's
                old = za
                if lead:
                    old = torch.cat([self.eye(front.reshape(B * lead, 1, *x.shape[2:])).view(B, lead, C, self.grid, self.grid), za], 1)
                old = old[:, self.earlier(lead + T, lead).to(x.device)]
                stale = F.mse_loss(self.paint(old), x)   # the earlier picture alone, held against the present frame
            both = torch.cat([old, zm], 2)
            self.second = F.mse_loss(self.hand_m(both.reshape(B * T, *both.shape[2:])).view(B, T, *x.shape[2:]), x)
            with torch.no_grad():   # the same with the movement codes of another window of the batch (another moment's): what the code tells
                other = torch.cat([old, zm.roll(1, 0)], 2)
                blind = F.mse_loss(self.hand_m(other.reshape(B * T, *other.shape[2:])).view(B, T, *x.shape[2:]), x)
            more = dict(paint_m=float(self.second.detach()), stale=float(stale), blind=float(blind), pen=float(self.hold.detach()), off=off)
            paint = F.mse_loss(self.paint(za), x)
        else:
            z = self.codes(frames, lead)
            paint = F.mse_loss(self.paint(z), x)
        zd = z.detach()
        L = self.cfg["levels"]
        if L:   # task 00148: the chances of every number's levels against the level the eye gives the next real frame
            logits, want = self.predictor(zd[:, :-1]), to_level(zd[:, 1:], L)
            code = F.cross_entropy(logits.reshape(-1, L), want.reshape(-1))
            with torch.no_grad():   # the numbers whose most probable level is wrong, and those that change their level at all
                wrong, changed = (logits.argmax(-1) != want).float(), (to_level(zd[:, :-1], L) != want).float()
                self.last = dict(miss=float(wrong[:, :, :C].mean()), move=float(changed[:, :, :C].mean()), **more)
                if self.move:   # task 00160: the same of the movement numbers (miss and move are the appearance numbers')
                    self.last.update(miss_m=float(wrong[:, :, C:].mean()), move_m=float(changed[:, :, C:].mean()))
            if not self.cfg["soft"]:
                return paint, code, torch.zeros((), device=x.device)
            # task 00149: the frame painted from the expected next code (every number's levels weighed by their chances)
            # against the real one; pick: painted from the picked code, the gradient passed on as if from the expected one
            nxt = (torch.softmax(logits, -1) * of_level(torch.arange(L, device=x.device), L)).sum(-1)
            if self.cfg["pick"]:
                nxt = nxt + (of_level(logits.argmax(-1), L) - nxt).detach()
            return paint, code, F.mse_loss(self.paint(nxt), x[:, 1:])
        if self.block:   # task 00168: the window's last frames as a block, in one pass from the frames before it
            n = zd.shape[1] - self.block
            past, want = zd[:, :n], zd[:, n:]
            if self.noise:   # the block's true codes with noise of a level drawn anew for every window; some windows pure noise
                Bn = zd.shape[0]
                sigma = torch.exp(np.log(SIG_MIN) + torch.rand(Bn, device=x.device) * (np.log(SIG_MAX) - np.log(SIG_MIN)))
                pure = torch.rand(Bn, device=x.device) < PURE
                sigma = torch.where(pure, torch.full_like(sigma, SIG_MAX), sigma)
                given = torch.where(pure.view(Bn, 1, 1, 1, 1), torch.zeros_like(want), want) + sigma.view(Bn, 1, 1, 1, 1) * torch.randn_like(want)
                nxt = past[:, -1:] + self.predictor.ahead_block(past, given, sigma)
            else:
                nxt = past[:, -1:] + self.predictor.ahead_block(past)
            self.last.update(more)
            self.last["hold"] = float(F.mse_loss(past[:, -1:].expand_as(want), want))   # the code error of holding the last real frame
            return paint, F.mse_loss(nxt, want), F.mse_loss(self.paint(nxt), x[:, n:])
        K = self.cfg["ahead"]
        kept = [] if K else None
        nxt = zd[:, :-1] + self.predictor(zd[:, :-1], keep=kept)
        code = F.mse_loss(nxt, zd[:, 1:])
        pix = F.mse_loss(self.paint(nxt), x[:, 1:])
        if K:   # task 00151: the window's last K frames as a dream; the loss of dreamed ticks 2 .. K
            far = self.ahead(zd, nxt, kept, K)
            fc = F.mse_loss(far, zd[:, -(K - 1):])
            fp = F.mse_loss(self.paint(far), x[:, -(K - 1):])
            self.far = fc + self.cfg["pix"] * fp
            self.last = dict(ahead_code=float(fc.detach()), ahead_pix=float(fp.detach()))
        self.last.update(more)
        return paint, code, pix

    def ahead(self, zd, nxt, kept, K, cut=None):
        """Task 00151: the dream of the last K frames of windows of codes zd [B, T, C, G, G] (the eye's, without
        gradient). nxt [B, T - 1, ...]: the usual predictions of frames 1 .. T - 1 from real frames; kept: the keys
        and values of that pass (Predictor.forward(zd[:, :-1], keep=)). Dreamed tick 1 is nxt's prediction of frame
        T - K, from real frames. Each further tick is predicted from the real frames 0 .. T - K - 1 and the dreamed
        codes so far, only the new frame's tokens being computed (Predictor.more). Returns the dreamed codes of ticks
        2 .. K [B, K - 1, C, G, G], the frames T - K + 1 .. T - 1. The gradient passes back through the dreamed codes
        that are fed in again, unless cut (cfg ahead_cut: the control)."""
        T, tok = zd.shape[1], self.predictor.tokens
        if not 1 < K < T:
            raise ValueError("ahead: from 2 dreamed ticks to one less than the window's frames")
        cut = self.cfg["ahead_cut"] if cut is None else cut
        c = T - K                                                                    # the first dreamed frame
        kept = [(k[:, :, :c * tok], v[:, :, :c * tok]) for k, v in kept]             # the real frames 0 .. c - 1
        z, out = nxt[:, c - 1], []
        for j in range(1, K):
            d, kept = self.predictor.more(z.detach() if cut else z, kept, c + j - 1)
            z = (z.detach() if cut else z) + d
            out.append(z)
        return torch.stack(out, 1)

    def ahead_plain(self, zd, K, cut=False):
        """The same dream the plain way, every dreamed frame from a whole new pass over the frames so far: what
        `ahead` must equal (a test). Returns the dreamed codes of ticks 2 .. K."""
        T = zd.shape[1]
        ctx, out = zd[:, :T - K], []
        for j in range(K):
            z = ctx[:, -1] + self.predictor(ctx)[:, -1]
            if j:
                out.append(z)
            ctx = torch.cat([ctx, (z.detach() if cut else z)[:, None]], 1)
        return torch.stack(out, 1)


def n_params(m):
    return sum(p.numel() for p in m.parameters())


def update(model, opt_ae, opt_p, frames, lead=0):
    """One step of learning on windows [B, T, S, S] u8 (on the model's device). The eye and the hand take the painting
    error's gradient; the predictor the two prediction errors' (through the hand, which takes none of it); with a
    rounded code the predictor's error is the cross-entropy alone, or with `soft` the cross-entropy and soft times the
    picture error of the expected (or picked) code. With `ahead` (task 00151) the predictor also takes ahead_w times
    the two errors of the dreamed ticks. With a movement code (task 00160; the windows with `lead` frames in front)
    the movement eye and the second hand take the second painting error's gradient; opt_ae steps them too
    (Model.painters)."""
    paint, code, pix = model.losses(frames, lead)
    ae = list(model.eye.parameters()) + list(model.hand.parameters())
    pp = list(model.predictor.parameters())
    # Joint training routes future pixel errors through the predictor to the eye. Code error stays with the predictor.
    codec_loss = paint + model.cfg["pix"] * pix if model.cfg["joint"] else paint
    g_ae = torch.autograd.grad(codec_loss, ae, retain_graph=True)
    if model.move:   # and the penalty that keeps the movement numbers in range (the movement eye alone is in it)
        am = list(model.eye_m.parameters()) + list(model.hand_m.parameters())
        ae, g_ae = ae + am, g_ae + torch.autograd.grad(model.second + model.cfg["move_pen"] * model.hold, am, retain_graph=True)
    c = model.cfg
    loss = code + c["pix"] * pix if not c["levels"] else code + c["soft"] * pix if c["soft"] else code
    if c["ahead"]:   # task 00151: and the dreamed ticks' two errors
        loss = loss + c["ahead_w"] * model.far
    g_p = torch.autograd.grad(loss, pp)
    for p, g in zip(ae, g_ae):
        p.grad = g
    for p, g in zip(pp, g_p):
        p.grad = g
    opt_ae.step(), opt_p.step()
    return float(paint.detach()), float(code.detach()), float(pix.detach())


def save(model, path):
    torch.save(dict(cfg=model.cfg, state=model.state_dict()), path)


def load(path, device="cpu"):
    d = torch.load(path, map_location=device)
    if d["cfg"].get("refine_steps"):
        raise ValueError("use refine_wm.load to select the number of refinement passes")
    m = Model(d["cfg"]).to(device)
    m.load_state_dict(d["state"])
    return m.eval()


def life(config, seed, out, steps=60000, device=None, log_every=1000, save_every=10000, env_set=None,
         model_factory=Model, step_fn=None, schedule=None, live_factory=None, view=None, **cfg):
    """One watching life. Returns the model. env_set (task 00160): settings of the config's world to change
    ({"slow": 4}: the disc world slowed 4 times, task 00154)."""
    from world import make_config, make_world
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    c = json.load(open(config)) if isinstance(config, str) else config
    if env_set:
        c = dict(c, env=dict(c["env"], **env_set))
    want = dict(DEFAULT, **cfg)   # an option that would do nothing is refused, so that no life is recorded with one it did not have
    if want["soft"] and not want["levels"]:
        raise ValueError("--soft is the picture error of a rounded code: it needs --levels")
    if want["pick"] and not want["soft"]:
        raise ValueError("--pick paints the picked code for the picture error: it needs --soft (with --levels)")
    if want["levels"] and want["pix"] != DEFAULT["pix"]:
        raise ValueError("--pix weighs the unrounded code's painted frame (--levels 0); with --levels use --soft")
    if want["ahead"] and want["levels"]:
        raise ValueError("--ahead is the loss on dreamed ticks of the unrounded code (--levels 0): a pick of levels passes no gradient")
    if want["ahead"] and not 1 < want["ahead"] < want["window"]:
        raise ValueError("--ahead: from 2 dreamed ticks to one less than the window (1 would dream nothing)")
    if (want["ahead_cut"] or want["ahead_w"] != DEFAULT["ahead_w"]) and not want["ahead"]:
        raise ValueError("--ahead_cut and --ahead_w belong to the loss on dreamed ticks: they need --ahead")
    if want["move"] < 0 or (want["move"] and want["move_gap"] < 1):
        raise ValueError("--move is the movement code's numbers a cell (0: none), --move_gap the ticks between the two frames its eye is given (1 or more)")
    if (want["move_gap"] != DEFAULT["move_gap"] or want["move_pen"] != DEFAULT["move_pen"] or want["move_place"] or want["move_diff"]) and not want["move"]:
        raise ValueError("--move_gap, --move_pen, --move_place and --move_diff belong to the movement code: they need --move")
    if want["move_pen"] < 0:
        raise ValueError("--move_pen is the weight of the penalty that keeps the movement numbers in range: 0 or more")
    if want["move"] and (want["ahead"] or want["soft"]):
        raise ValueError("--move is not built with --ahead or --soft (neither was tried with a movement code)")
    if want["block"] and (want["levels"] or want["ahead"] or want["move"]):
        raise ValueError("--block is built for the unrounded code alone (not with --levels, --ahead or --move)")
    if want["block"] and not 1 <= want["block"] < want["window"]:
        raise ValueError("--block: 1 frame or more, and at least one frame of the window before it")
    if want["noise"] not in (0, 1) or (want["noise"] and not want["block"]):
        raise ValueError("--noise 1 teaches a block with noised codes: it needs --block")
    if want["echo"] not in (0, 1) or (want["echo"] and (not want["block"] or want["noise"] or want["window"] < 2 * want["block"])):
        raise ValueError("--echo 1 gives the block out at the last real frames' places (no blanks): it needs --block, no --noise, and a window of twice the block or more")
    if want["wide"] not in (0, 1) or (want["wide"] and (not want["block"] or want["echo"])):
        raise ValueError("--wide 1 gives a block from blank places wide places to match on: it needs --block, without --echo")
    env = make_config(c["env"], auto_reset=True)
    torch.manual_seed(seed)
    model = model_factory(dict(cfg, size=int(env.size))).to(device)
    mc = model.cfg
    W, B = mc["window"], mc["batch"]
    sample = model.train_window
    replay = hashlib.sha256() if model.two_blocks else None
    G = model.gap if model.move else 0   # task 00160: the frames in front of a window, for the movement eye
    opt_ae = torch.optim.AdamW(model.painters(), mc["lr"], weight_decay=0.0)
    opt_p = torch.optim.AdamW(model.predictor.parameters(), mc["lr"], weight_decay=0.0)
    os.makedirs(out, exist_ok=True)
    info = dict(seed=seed, config=dict(env=c["env"], model=mc, online=dict(steps=steps, batch=B, watch=1)),
                params=dict(eye=n_params(model.eye), hand=n_params(model.hand), predictor=n_params(model.predictor)), kind="latent")
    if model.move:
        info["params"].update(eye_m=n_params(model.eye_m), hand_m=n_params(model.hand_m))
    json.dump(info, open(os.path.join(out, "info.json"), "w"))
    world = make_world(1, env, seed=seed)
    null = np.zeros((1, 3))
    rng = np.random.default_rng([seed, 0x147])
    mem = torch.zeros((steps, mc["size"], mc["size"]), dtype=torch.uint8, device=device)   # every real frame of the life
    obs = world.observe()
    also = ("miss", "move", "ahead_code", "ahead_pix", "paint_m", "stale", "blind", "pen", "off", "miss_m", "move_m", "hold")   # what `losses` leaves in model.last
    zero = dict(err=0.0, copy=0.0, mean=0.0, n=0, paint=0.0, code=0.0, pix=0.0, up=0, **{k: 0.0 for k in also})
    acc, t0, total = dict(zero), time.time(), None
    print("out: %s\nparams: eye %d, hand %d, predictor %d  window %d  tokens a grid %d  code %d numbers%s%s" % (
        out, info["params"]["eye"], info["params"]["hand"], info["params"]["predictor"], W, mc["tokens"], mc["code"] * model.grid ** 2,
        "  of %d levels" % mc["levels"] if mc["levels"] else "",
        "  and %d movement numbers a cell from frames %d ticks apart (its eye %d, the second hand %d)" % (
            model.move, model.gap, info["params"]["eye_m"], info["params"]["hand_m"]) if model.move else "") + (
        "  a BLOCK of %d frames in %d pass(es) from the %d before it%s%s" % (model.block, mc.get("refine_steps", 1), W - model.block, ", taught with noise" if model.noise else
                                                                           ", given out at the last real frames' places (no blanks)" if model.echo else "",
                                                                           ", its places born wide" if mc.get("wide") else "")
        if model.block else "") + ("  %d frames per grid, joint %d" % (model.clip, mc["joint"])) +
        (f"  training on {sample} frames, two_blocks {model.two_blocks}" if model.two_blocks else ""), flush=True)
    start = 0
    if live_factory is not None and schedule is not None:
        raise ValueError("A persistent observation stream is not part of the curriculum checkpoints")
    live = live_factory(model) if live_factory is not None else None
    if schedule is not None:  # task 00179, a curriculum can also resume from a full training state
        start, total = schedule.begin(out, info, model, opt_ae, opt_p, world, rng, mem, log_every)
    save(model, os.path.join(out, "ckpt_%08d.pt" % start))
    with open(os.path.join(out, "metrics.jsonl"), "w") as log:
        for tick in range(start + 1, steps + 1):
            if tick > 1:
                obs = world.step(null)[0]
            frame = torch.from_numpy(np.ascontiguousarray(obs["image"][0, ..., 0])).to(device)
            if view is not None:
                frame = view.observe(model, tick, frame)
            real = frame.double()
            if tick > 1:   # the model's picture of this frame, from the frames before it, before it learns from it
                with torch.no_grad():
                    model.eval()
                    if live is None:
                        pic = model.dream(mem[None, max(0, tick - W - G):tick - 1], 1)[0, 0].double()
                    else:
                        # Supply precisely one observation, never the frame being scored.
                        pic = live.next_frame(mem[tick - 2]).double()
                    model.train()
                acc["err"] += float(((pic - real) ** 2).sum())
                acc["copy"] += float(((mem[tick - 2].double() - real) ** 2).sum())
                acc["mean"] += float((((total / (tick - 1)).round() - real) ** 2).sum())
                acc["n"] += 1
            total = real if total is None else total + real
            mem[tick - 1] = frame
            if schedule is not None:
                sample = schedule.window(tick)
            if tick >= sample:   # the newest window and windows from all the life so far
                starts = [tick - sample] + rng.integers(0, tick - sample + 1, B - 1).tolist()
                if view is not None:
                    view.replay(model, starts, sample)
                if schedule is not None:
                    schedule.record(tick, starts)
                if replay is not None:
                    replay.update(np.asarray(starts, dtype="<i8").tobytes())
                if G:   # task 00160: with G frames in front of every window (the life's first frame where there are none)
                    batch = mem[(torch.tensor(starts, device=device)[:, None] + torch.arange(-G, sample, device=device)).clamp_(min=0)]
                else:
                    batch = torch.stack([mem[s:s + sample] for s in starts])
                if step_fn is None:
                    p, cd, px = update(model, opt_ae, opt_p, batch, G)
                else:
                    p, cd, px = step_fn(tick, model, opt_ae, opt_p, batch, G)
                acc["paint"], acc["code"], acc["pix"], acc["up"] = acc["paint"] + p, acc["code"] + cd, acc["pix"] + px, acc["up"] + 1
                for k in also:
                    acc[k] += model.last.get(k, 0.0)
            if tick % log_every == 0:
                n, up = max(1, acc["n"]), max(1, acc["up"])
                row = dict(step=tick, time=time.time() - t0, pred_err=acc["err"] / n, pred_copy=acc["copy"] / n, pred_mean=acc["mean"] / n,
                           paint=acc["paint"] / up, code=acc["code"] / up, pix=acc["pix"] / up)
                if mem.is_cuda:
                    row["peak_bytes"] = torch.cuda.max_memory_allocated(mem.device)
                if mc["levels"]:   # of the next code's numbers: the share whose most probable level is wrong, the share that change
                    row.update(miss=acc["miss"] / up, move=acc["move"] / up)
                if mc["ahead"]:    # task 00151: the two errors of dreamed ticks 2 .. K
                    row.update(ahead_code=acc["ahead_code"] / up, ahead_pix=acc["ahead_pix"] / up)
                if mc["block"]:    # task 00168: the code error of holding the last real frame (a block that has learnt nothing: equal to `code`)
                    row.update(hold=acc["hold"] / up)
                if mc["move"]:     # task 00160: the second hand's painting error, the same with another moment's movement code, the
                    row.update(paint_m=acc["paint_m"] / up, stale=acc["stale"] / up, blind=acc["blind"] / up)   # earlier picture alone, the movement numbers' levels
                    row.update(pen=acc["pen"] / up, off=acc["off"] / up)   # the penalty that keeps them in range, the largest abs(mean) / sd of a number at a cell
                    if mc["levels"]:
                        row.update(miss_m=acc["miss_m"] / up, move_m=acc["move_m"] / up)
                log.write(json.dumps(row) + "\n"), log.flush()
                px = float(mc["size"] ** 2)
                print("tick %7d  %6.1f tps  the picture %.1f  copy %.1f  the mean frame %.1f (rms a pixel)  painting %.5f  code %.5f%s" % (
                    tick, tick / (time.time() - t0), (row["pred_err"] / px) ** 0.5, (row["pred_copy"] / px) ** 0.5, (row["pred_mean"] / px) ** 0.5,
                    row["paint"], row["code"], "  levels wrong %.4f of %.4f that change" % (row["miss"], row["move"]) if mc["levels"]
                    else "  dreamed ticks: code %.5f  picture %.5f" % (row["ahead_code"], row["ahead_pix"]) if mc["ahead"]
                    else "  (holding the last frame %.5f)" % row["hold"] if mc["block"] else "") + (
                    "  movement: painting %.5f (another moment's code %.5f, the earlier picture alone %.5f)%s" % (
                        row["paint_m"], row["blind"], row["stale"], "  levels wrong %.4f of %.4f" % (row["miss_m"], row["move_m"]) if mc["levels"] else "")
                    if mc["move"] else ""), flush=True)
                acc = dict(zero)
            if tick % save_every == 0:
                save(model, os.path.join(out, "ckpt_%08d.pt" % tick))
            if schedule is not None:
                schedule.checkpoint(tick)
    save(model, os.path.join(out, "ckpt_final.pt"))
    if replay is not None:
        with open(os.path.join(out, "replay.sha256"), "w") as f:
            f.write(replay.hexdigest() + "\n")
    return model


class Latent:
    """The model as wm_measures reads one: reset(n), observe(frame, body, move), dream(H). It carries the frames of the
    last window - 1 ticks (with a movement code, task 00160, `move_gap` more for its eye); a dream leaves them as they
    are. The body is not predicted: a dream's bodies are the last real one."""
    name, S, temp, dice, peak = "latent", 1, None, 0, False

    def __init__(self, run, step=None, device=None, decode="mode", dice=0, passes=1):
        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = load(os.path.join(run, "ckpt_final.pt" if step is None else "ckpt_%08d.pt" % step), device)
        self.npass = int(passes)   # task 00168: the passes of a block's dream (several: a block taught with noise)
        if self.npass < 1 or (self.npass > 1 and not self.model.noise):
            raise ValueError("--passes: 1 or more, and more than 1 only for a life with --block and --noise 1")
        self.device, self.params = str(device), n_params(self.model)
        self.keep = self.model.cfg["window"] - 1 + (self.model.gap if self.model.move else 0)
        self.passes, self.unsettled = [], 0
        self.decode, self.gen = decode, None
        if decode != "mode":   # task 00148: a dream that rolls dice in the code (two dreams in a row are two throws)
            if not self.model.cfg["levels"]:
                raise ValueError("dice need a rounded code (a life with --levels)")
            self.temp, self.dice = temperature(decode), dice
            self.gen = torch.Generator(device=device).manual_seed(dice)

    def reset(self, n):
        self.frames, self.body = [], None

    def observe(self, frame, body, move):
        self.frames.append(torch.from_numpy(np.ascontiguousarray(frame, dtype=np.uint8)).to(self.device))
        del self.frames[:-self.keep]
        self.body = np.asarray(body, np.float32)

    def dream(self, H, moves=None, frames=True):
        self.passes.append(float(self.npass))   # a block's passes (1 for every other model): the score file's `passes` says so
        b = np.repeat(self.body[:, None], H, 1)
        if not frames:
            return None, b
        return self.model.dream(torch.stack(self.frames, 1), H, self.decode, self.gen, passes=self.npass).cpu().numpy(), b

    def close(self):
        pass


def score(run, step, sets=("work",), parts=("regular", "course"), home_starts=None, name=None, device=None, decode="mode", dice=0, out_dir=None,
          horizon=None, passes=1):
    """wm_measures' numbers through the adapter. The reference decoding (mode; the unrounded code's only one) is kept
    under the token model's name for its own, `pair`, so that the tools find it; a dream with dice under its own
    (step_<N>_draw0.7_<set>.json). out_dir: another folder than RUN/wm (a life of another experiment scored here).
    horizon (task 00160): the exam's dreamed ticks (16 for a slowed world, whose dream is that many times env.slow
    world ticks). passes (task 00168): the passes of a block's dream; a scoring with several needs a folder of its
    own (out_dir), so that it is never taken for the dream of one pass."""
    import wm_measures as W
    if name and len(sets) > 1:
        raise ValueError("one name for one set: score the sets one by one")
    if passes != 1 and (not out_dir or os.path.abspath(out_dir) == os.path.abspath(os.path.join(run, "wm"))):
        raise ValueError("a dream of several passes is kept in a folder of its own (--out, not RUN/wm)")
    out = {}
    for which in sets:
        model = Latent(run, step, device, decode, dice, **(dict(passes=passes) if passes != 1 else {}))
        out[which] = W.score(run, step, "pair" if decode == "mode" else decode, which, tuple(parts), model=model, out_dir=out_dir, dice=dice,
                             home_starts=home_starts if which == "home" else None, name=name, **(dict(H=int(horizon)) if horizon else {}))
    return out


def place(run, step=60000, device=None, out_dir=None, back=4, exam=None):
    """Task 00150 (the disc world): what the code keeps of a disc's place and of its speed, as far as the hand shows
    it. The real frames of the last `back` ticks of every regular start of the exam's working set go through the eye
    and are painted back by the hand; wm_measures' finer reader places every disc in the repainted frames.
    place: the repainted disc's distance from the true one (found, the median, the root mean square; px), and `own`,
    the same reading of the real frames themselves (the reader's own error).
    rulers: the straight line through a disc's places as repainted in the last 2 and in the last `back` frames, in the
    drift part's numbers (wm_measures.drift_stats: its steady error in px a tick is the ruler's error of speed and
    heading) over the things on course and over those with a straight past, and how long it holds every disc (hold);
    own_rulers: the same lines through the real frames as the finer reader places them.
    Writes <out_dir or RUN/wm>/step_<step>_place_work.json; returns the summary. exam: a ready one (a test's small one)."""
    import wm_measures as W
    info = json.load(open(os.path.join(run, "info.json")))
    W.not_slowed(info["config"]["env"], "place")
    exam = exam if exam is not None else W.Exam(info["config"]["env"], seed=W.WORK_SEED)
    if exam.kind != "watch":
        raise ValueError("the finer reader knows the disc world only")
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = load(os.path.join(run, "ckpt_%08d.pt" % step), device)
    e, s = exam.regular()
    H, S = W.DRIFT_TICKS, float(exam.S)
    fr = exam.frames[e[:, None], s[:, None] - np.arange(back - 1, -1, -1)]              # [M, back, S, S]: ticks s - back + 1 .. s
    with torch.no_grad():
        rp = torch.cat([(model.paint(model.codes(torch.from_numpy(fr[i:i + 64]).to(device))) * 255.0).round().clamp(0, 255).to(torch.uint8).cpu()
                        for i in range(0, len(e), 64)]).numpy()
    first, course, straight, kinds = W.on_course(exam, e, s, H)
    past = course & straight[..., None]
    true = np.stack([exam.positions(e, s + h)[0] for h in range(-back + 1, H + 1)], -2)   # [n, M, back + H, 2]
    res = dict(run=os.path.basename(run.rstrip("/")), seed=info["seed"], step=step, set="work", device=str(device), back=back,
               levels=model.cfg["levels"], starts=len(e))
    for name, frames in (("", rp), ("own", fr)):
        shift, _ = W.read_fine(exam, e, s - back, frames)                               # [n, M, back, 2]: as read less the true place
        pl = {}
        for k in dict.fromkeys(kinds):
            d = shift[[i for i, x in enumerate(kinds) if x == k]].reshape(-1, 2)
            got = ~np.isnan(d[:, 0])
            r = np.hypot(d[got, 0], d[got, 1])
            pl[k] = dict(n=int(len(d)), found=float(got.mean()), med=float(np.median(r)) if len(r) else float("nan"),
                         rms=float(np.sqrt((r ** 2).mean())) if len(r) else float("nan"))
        rulers = {}
        for k in sorted({2, back}):
            step_ = (shift[:, :, -1] - shift[:, :, -k] + W.wrap_delta(true[:, :, back - 1], true[:, :, back - k], S)) / (k - 1)
            rs = np.stack([shift[:, :, -1] + h * step_ + W.wrap_delta(true[:, :, back - 1], true[:, :, back - 1 + h], S)
                           for h in range(1, H + 1)], -2)                                 # the ruler's place less the true one
            rulers[str(k)] = dict(things=W.drift_stats(rs, course, first, kinds), straight=W.drift_stats(rs, past, first, kinds),
                                  hold=W.hold_summary(np.hypot(rs[..., 0], rs[..., 1]), ~np.isnan(rs[..., 0]), kinds))
        res["place" if not name else "own"] = pl
        res["rulers" if not name else "own_rulers"] = rulers
    out_dir = out_dir or os.path.join(run, "wm")
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "step_%08d_place_work.json" % step)
    with open(path + ".tmp", "w") as f:
        json.dump(res, f)
    os.replace(path + ".tmp", path)
    return res


def summary(run, step=60000, which="work"):
    """A scored summary. RUN@draw0.7: that run's dream with dice; RUN@draw0.7=FOLDER or RUN=FOLDER: the summary kept in
    FOLDER (score's out_dir)."""
    run, _, folder = run.partition("=")
    run, _, decode = run.partition("@")
    return json.load(open(os.path.join(folder or os.path.join(run, "wm"), "step_%08d_%s_%s.json" % (step, decode or "pair", which))))


def label_of(run):
    run = run.partition("=")[0]
    run, _, decode = run.partition("@")
    return os.path.basename(run.rstrip("/")).rsplit("_s", 1)[0] + (", " + decode if decode else "")


def beside(runs, labels=None, step=60000, which="work", ticks=(1, 2, 4, 8, 16, 32)):
    """Markdown: lives of one world scored on the same set, side by side (one seed each: wm_measures' `compare` pairs
    seeds and needs two). A row a measure, a column a life."""
    rs = [summary(r, step, which) for r in runs]
    labels = list(labels or [label_of(r) for r in runs])
    f3 = lambda v: "" if v is None or v != v else ("−" if v < -0.0005 else "") + ("%.3f" % abs(v)).lstrip("0") if abs(v) < 1 else "%.2f" % v   # noqa: E731
    f1 = lambda v: "" if v is None or v != v else ("%.1f" % v).replace("-", "−")   # noqa: E731
    rows = [("Parameters", ["{:,}".format(r["params"]) for r in rs]),
            ("Next frame: skill against copy", [f3(r["regular"]["next"]["skill"]) for r in rs]),
            ("Next frame: error, rms a pixel", [f1(r["regular"]["next"]["rmse"]) for r in rs])]
    kinds = list(rs[0]["regular"]["hold"])
    for k in kinds:
        rows.append(("Next frame: the %s's pixels, skill" % k, [f3(r["regular"]["next"]["by"][k]["skill"]) for r in rs]))
    for h in ticks:
        rows.append(("The dream at tick %d: skill against copy" % h, [f3(r["regular"]["curve"]["skill_copy"][h - 1]) for r in rs]))
    rows.append(("The dream beats copy and the mean frame for, ticks", ["%d" % r["regular"]["curve"]["horizon"] for r in rs]))
    for k in kinds:
        for h in ticks:
            rows.append(("The %s held at dreamed tick %d" % (k, h), [f3(r["regular"]["hold"][k]["held"][h - 1]) for r in rs]))
        rows.append(("The %s held in most dreams for, ticks" % k, ["%d" % r["regular"]["hold"][k]["horizon"] for r in rs]))
    for k in kinds:
        for h in (1, 2, 4, 8):
            rows.append(("The %s's way gone at tick %d, share of the true way" % (k, h),
                         [f3(r["course"][k]["travel"][h - 1]) if "course" in r and len(r["course"][k]["travel"]) >= h else "" for r in rs]))
    for h in [t for t in ticks if t >= 8]:
        rows.append(("Valid frames at tick %d" % h, [f3(r["regular"]["real"]["valid"][h - 1]) for r in rs]))
    zones = list(rs[0]["regular"]["real"].get("zones", {}))
    for zn in zones if all("zones" in r["regular"]["real"] for r in rs) else ():   # task 00148: by zone, and the bright pixels
        if len(zones) > 1:
            rows.append(("Zone %s: a real frame's count of bright pixels at tick 8" % zn, [f3(r["regular"]["real"]["zones"][zn]["valid"][7]) for r in rs]))
        for h in [t for t in ticks if t in (1, 8, 16, 32)]:
            rows.append(("Zone %s: bright pixels at tick %d (the world %.0f)" % (zn, h, rs[0]["regular"]["real"]["zones"][zn]["real"][h - 1]),
                         [f1(r["regular"]["real"]["zones"][zn]["count"][h - 1]) for r in rs]))
    head = "| Measure (%s, tick %s) | %s |" % (dict(work="the exam", home64="the life's own world after its end", home="the life's own world").get(which, which),
                                              "{:,}".format(step), " | ".join(labels))
    return "\n".join([head, "|---|" + "---|" * len(rs)] + ["| %s | %s |" % (n_, " | ".join(v)) for n_, v in rows]) + "\n"


def long_dreams(runs, labels=None, step=60000, which="work", ticks=(1, 32, 100, 200)):
    """Markdown: the long free dreams (wm_measures' free part) of lives of one world, a column a life or a decoding
    (RUN@draw0.7): the court's balls served and stray, a ball in the court by tick; the bright pixels by tick."""
    rs = [summary(r, step, which)["free"] for r in runs]
    labels = list(labels or [label_of(r) for r in runs])
    f3 = lambda v: ("%.3f" % v).lstrip("0") if abs(v) < 0.9995 else "%.2f" % v   # noqa: E731
    rows = [("Dreams", ["%d" % r["starts"] for r in rs])]
    if all("balls" in r for r in rs):
        rows += [("Balls served in the dreams (the world: %d)" % rs[0]["balls_real"]["served"], ["%d" % r["balls"]["served"] for r in rs]),
                 ("Balls that come back elsewhere (the world: %d)" % rs[0]["balls_real"]["back"], ["%d" % r["balls"]["back"] for r in rs])]
        rows += [("A ball in the court at tick %d (the world %s)" % (h, f3(rs[0]["balls_real"]["ball"][h - 1])), [f3(r["balls"]["ball"][h - 1]) for r in rs])
                 for h in ticks]
        rows.append(("Stray bright pixels a frame (the world %s)" % f3(rs[0]["balls_real"]["specks"]), [f3(r["balls"]["specks"]) for r in rs]))
    for h in ticks:
        rows.append(("Valid frames at tick %d" % h, [f3(r["valid"][h - 1]) for r in rs]))
    for zn in rs[0]["zones"]:
        for h in ticks:
            rows.append(("Zone %s: bright pixels at tick %d (the world %.1f)" % (zn, h, rs[0]["zones"][zn]["real"][h - 1]),
                         ["%.1f" % r["zones"][zn]["count"][h - 1] for r in rs]))
    head = "| The long dreams (%s, tick %s) | %s |" % (dict(work="the exam").get(which, which), "{:,}".format(step), " | ".join(labels))
    return "\n".join([head, "|---|" + "---|" * len(rs)] + ["| %s | %s |" % (n_, " | ".join(v)) for n_, v in rows]) + "\n"


def figure(runs, path, labels=None, step=60000, which="work"):
    """The dreams of lives of one world on one set, a line a life: the dream's skill against copy by dreamed tick, and
    each kind of thing held within 2 px (wm_measures' regular part)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from readme_images import COLORS, GRID, INK, MUTED_INK, SURFACE, save
    rs = [summary(r, step, which) for r in runs]
    labels = list(labels or [label_of(r) for r in runs])
    kinds = list(rs[0]["regular"]["hold"])
    panels = [("the dream's skill against copy", lambda r: r["regular"]["curve"]["skill_copy"])] + [
        ("the %s held within 2 px" % k, lambda r, k=k: r["regular"]["hold"][k]["held"]) for k in kinds]
    fig, axs = plt.subplots(1, len(panels), figsize=(9.4, 3.6), dpi=100, facecolor=SURFACE, squeeze=False)
    for ax, (title, get) in zip(axs[0], panels):
        for i, (r, label) in enumerate(zip(rs, labels)):
            y = np.asarray(get(r), float)
            ax.plot(np.arange(1, len(y) + 1), y, color=COLORS[i % len(COLORS)], lw=2, solid_capstyle="round", label=label)
        ax.set_title(title, fontsize=9.5, color=INK, loc="left")
        ax.set_xlabel("dreamed tick", fontsize=9, color=MUTED_INK)
        ax.set_ylim(min(0.0, ax.get_ylim()[0]), 1.02)
        ax.set_facecolor(SURFACE)
        ax.grid(axis="y", color=GRID, lw=1)
        ax.set_axisbelow(True)
        ax.tick_params(colors=MUTED_INK, labelsize=8.5, length=0)
        for sp in ax.spines.values():
            sp.set_visible(False)
    h, l = axs[0][0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=len(l), frameon=False, fontsize=8.5, labelcolor=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    save(fig, path)
    return path


def strip(run, step, path, beside=None, beside_step=None, start=1200, device=None, more=(), copies=(0, 1), ticks=(1, 2, 4, 8, 16, 32)):
    """A picture of dreams: stretches of the working set, the world's frames and under them this model's dream and,
    with `beside` (a run of the token model), that one's dream with pair. run and more: RUN, RUN:LABEL or
    RUN@draw0.7:LABEL, lives on codes of one world, a row each (the label stands over the first frame: keep it short).
    The token model's row is its checkpoint of the same tick (beside_step: another). device: where the code models dream
    (None: the card if this Python has one). A picture is one dream of the stretch: in the disc world a rounded code's
    dream of a stretch is another on another device or in another batch from about the fourth tick on (vm-00136).
    ticks: the dreamed ticks drawn (the dream is as long as the last; a long dream: 8 32 64 100 150 200)."""
    import wm_measures as W
    models = []
    if beside:
        models.append(("patches", W.Pieces(beside, beside_step or step, "pair")))        # (short: the name stands over the first frame)
    specs = []
    for spec in [run] + list(more):
        full, _, label = spec.partition(":")
        r, _, decode = full.partition("@")
        specs.append(r)
        models.append((label or ("codes" if not more and not decode else label_of(full)), Latent(r, step, device, decode or "mode")))
    run = specs[0]
    size = W.strip(run, step, path, start=start, models=models, copies=tuple(copies), ticks=tuple(ticks))
    for _, m in models:
        m.close()
    return size


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("life")
    a.add_argument("--config", required=True)
    a.add_argument("--seed", type=int, default=1)
    a.add_argument("-o", "--out", required=True)
    a.add_argument("--steps", type=int, default=60000)
    for key, val in DEFAULT.items():
        if key != "size":
            a.add_argument("--" + key, type=type(val), default=val)
    a.add_argument("--set", action="append", default=[], metavar="env.KEY=VALUE", help="a setting of the config's world (env.slow=4)")
    a.add_argument("--save_every", type=int, default=10000, help="a checkpoint every that many ticks")
    a = sub.add_parser("score")
    a.add_argument("run")
    a.add_argument("--step", type=int, default=60000)
    a.add_argument("--set", dest="sets", nargs="+", default=["work"], choices=["work", "home"])
    a.add_argument("--parts", nargs="+", default=["regular", "course"])
    a.add_argument("--home-starts", type=int, default=None)
    a.add_argument("--name", default=None)
    a.add_argument("--decode", default="mode", help="mode, or draw / draw0.7: dice in a rounded code at that temperature")
    a.add_argument("--dice", type=int, default=0)
    a.add_argument("--out", default=None, help="the summaries' folder, if not RUN/wm")
    a.add_argument("--device", default=None, help="cuda, cuda:0, cpu (the card if there is one)")
    a.add_argument("--horizon", type=int, default=None, help="dreamed ticks of the exam (32; 16 for a slowed world)")
    a.add_argument("--passes", type=int, default=1, help="task 00168: the passes of a block's dream (more than 1: a life with --noise 1; needs --out)")
    for cmd in ("beside", "long"):
        a = sub.add_parser(cmd)
        a.add_argument("runs", nargs="+", help="RUN, RUN@draw0.7 (its dream with dice), RUN=FOLDER (its summary kept in FOLDER)")
        a.add_argument("--labels", nargs="+", default=None)
        a.add_argument("--step", type=int, default=60000)
        a.add_argument("--set", dest="which", default="work")
    a = sub.add_parser("figure")
    a.add_argument("runs", nargs="+")
    a.add_argument("-o", "--path", required=True)
    a.add_argument("--labels", nargs="+", default=None)
    a.add_argument("--step", type=int, default=60000)
    a.add_argument("--set", dest="which", default="work")
    a = sub.add_parser("place", help="task 00150: what the code keeps of a disc's place and speed (the repainted frames, read finely)")
    a.add_argument("run")
    a.add_argument("--step", type=int, default=60000)
    a.add_argument("--out", default=None, help="the summary's folder, if not RUN/wm")
    a.add_argument("--device", default=None)
    a = sub.add_parser("strip")
    a.add_argument("run", nargs="+", help="RUN, RUN:LABEL or RUN@draw0.7:LABEL; a row each")
    a.add_argument("-o", "--path", required=True)
    a.add_argument("--step", type=int, default=60000)
    a.add_argument("--beside", default=None, help="a run of the token model, its dream drawn too")
    a.add_argument("--start", type=int, default=1200)
    a.add_argument("--copies", type=int, nargs="+", default=[0, 1], help="the stretches: copies of the working set")
    a.add_argument("--ticks", type=int, nargs="+", default=[1, 2, 4, 8, 16, 32], help="the dreamed ticks drawn")
    a.add_argument("--device", default=None, help="where the code models dream: cuda, cpu (the card if there is one)")
    args = ap.parse_args()
    if args.cmd == "life":
        env_set = {}
        for item in args.set:
            key, _, val = item.partition("=")
            if not key.startswith("env.") or not val:
                raise SystemExit("--set takes a setting of the world: env.KEY=VALUE")
            env_set[key[4:]] = json.loads(val)
        if args.save_every < 1:
            raise SystemExit("--save_every: a checkpoint every that many ticks (1 or more)")
        life(args.config, args.seed, args.out, args.steps, save_every=args.save_every, env_set=env_set, **{k: getattr(args, k) for k in DEFAULT if k != "size"})
    elif args.cmd == "place":
        r = place(args.run, args.step, args.device, args.out)
        for k, v in r["place"].items():
            st = r["rulers"]["2"]["things"][k]["steady"]
            print("%s, %s: the repainted disc %.3f px from the true one (median; rms %.3f, found %.3f); the ruler through two repaints: %+.3f px a tick along, %.3f across" % (
                r["run"], k, v["med"], v["rms"], v["found"], st["along"], st["across"]))
    elif args.cmd == "figure":
        print("wrote", figure(args.runs, args.path, args.labels, args.step, args.which))
    elif args.cmd == "beside":
        print(beside(args.runs, args.labels, args.step, args.which))
    elif args.cmd == "long":
        print(long_dreams(args.runs, args.labels, args.step, args.which))
    elif args.cmd == "strip":
        print("wrote", args.path, strip(args.run[0], args.step, args.path, args.beside, start=args.start, more=args.run[1:], copies=args.copies, ticks=args.ticks,
                                        device=args.device))
    else:
        for which, r in score(args.run, args.step, args.sets, args.parts, args.home_starts, args.name, device=args.device, decode=args.decode,
                              dice=args.dice, out_dir=args.out, horizon=args.horizon, passes=args.passes).items():
            reg = r.get("regular", {})
            print("%s, %s: next-frame skill %.3f, the dream's horizon %s ticks" % (
                os.path.basename(args.run.rstrip("/")), which, reg.get("next", {}).get("skill", float("nan")), reg.get("curve", {}).get("horizon")))


if __name__ == "__main__":
    main()
