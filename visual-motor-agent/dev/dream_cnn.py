"""Task 00153 (vm-00140): a CNN that only dreams, its state corrected by backprop.

The owner, 2026-11-30: "is it possible to repeat experiment with fast state and normal weights but for CNN? the idea is
to train it to predict next frame out of dreams (it's never see real frame) through backprop and changing state - so
there is no encoder and decoder - CNN kinda handles both parts".

vm-00131 and vm-00132 (lifetime.py: online.mix = 1 with online.tok, online.tok_at) with a CNN in place of the
transformer. A PyTorch model beside the universal one (nothing of the C++/CUDA model is used):

  the window   the last `window` frames of the model's own dream, each with its offset. A frame is the picture (one
               channel, grey / 255) and `extra` channels that hold nothing but the offset; the offset's first channel is
               added to the picture. A new frame's offset is zero.
  the net      a small U-shaped CNN (the frame's size, a half, a quarter) from those window x (1 + extra) channels to
               the chances of every pixel's `bins` grey bins in the next frame. Circular padding in the disc world (a
               torus). There is no eye and no hand: dreamed frames in, the next frame out.
  the loss     the universal model's: the cross-entropy against the real frame's two-hot bins.
  the picture  the chances decoded with `pair`, as the universal model's dream (the most probable bin and its more
               probable neighbour, weighted: sharp).

A tick of the life. The net gives its picture of the tick's frame from the window. The real frame arrives: it is the
target and never an input. The loss's gradient goes two ways:
  the weights  one AdamW step (the usual rate);
  the state    the offsets of the window's places named by `at` (1 the oldest .. window the newest; the default is the
               newest, so that a frame is corrected once, when the frame it is read for arrives; 0: all, vm-00131)
               take the step tok x clamp(g / s, -30, 30), s the gradient's usual size (vm-00131's rule, state_step).
Then the picture joins the window as the tick's frame, with no offset, and the oldest frame leaves. `again` n: the
tick's frame is made again from the corrected window n times before it joins (the first with the new weights and the
corrected offsets; each further time after one more step of the offsets), vm-00131's online.tok_again.

  tok 0     no correction: a dream that nothing corrects (vm-00128's life)
  extra 0   the offset on the picture's pixels alone
  sees 1    the window holds the real frames (no offsets): the same net as a plain next-frame predictor, the ceiling
  stride k  (task 00154, with sees) the window's frames are k ticks apart: the newest, the one k ticks before it, ...
            A history of (window - 1) x k + 1 frames is carried; the net still gives the next tick's frame, and a
            dream still goes on tick by tick. For a slowed world (--set env.slow=k), in which 8 ticks side by side
            show almost no motion.

The true dream: from the window as it is, the net goes on by itself; every new picture joins the window with no offset.

One frame and one movement image (task 00163, vm-00150; the owner, 2026-12-10: "one frame and one movement image of a
size of a frame that somehow shows the movement of the objects"; with sees and a window of 1):
  move_img 1  the net is given two pictures: the movement image M(t) and the frame I(t) (grey / 255). M is signed, in
              -1 .. 1: M(t) = I(t) - A(t-1), A a fading average of the frames so far (A(t) = fade x A(t-1) +
              (1 - fade) x I(t)); M of the first frame is 0. One step needs only the pair before:
              M(t+1) = I(t+1) - I(t) + fade x M(t)  (Model.join).
  fade F      0: the difference of two frames (the frame and its difference hold exactly the last two frames);
              0 < F < 1: a trail (a past frame counts F times less every tick).
  move_out 1  a second output: the chances of the next movement image's bins + 1 bins over -1 .. 1 (an odd number, so
              that "nothing moved" is a bin's centre), taught by the real next movement image (move_w beside the
              frame's loss). Without it the net paints the next frame only.
  A dream from the pair: the net paints the next frame; the next movement image is computed by the step above from the
  painted frame, the frame before as the net was given it and the movement image before (never rounded to grey
  levels), or with move_out it is the painted one, fed back as painted.

  life    --config configs/W1_discs.json --seed 1 -o OUT [--steps 62200 --freeze_at 60000 --dreams 50 200
          --dreams_from 57800] [--tok 0.1] [--at 8] [--extra 7] [--again 0] [--sees 0] [--window 8] [--width 32]
          [--save_every 10000] [--sees 1 --tok 0 --extra 0 --window 1 --move_img 1 [--fade 0.8] [--move_out 1]]
          writes OUT/info.json, metrics.jsonl, ckpt_<tick>.pt (every save_every ticks, 10,000), ckpt_final.pt (the weights at the
          freeze, or at the end), pred_frames.npz (tick, real, pred: the pictures of the first and last pred_record
          ticks, of every pred_every-th and of every tick after the freeze) and true_dreams.npz (tick, pred), in
          lifetime.py's layout: pred_show.py reads them (things, dreams, course, sheet, video).
          freeze_at N: from tick N + 1 on the weights take no step; the offsets still do.
  score   RUN [--step N] [--set work home] [--parts regular drift] [--home-starts 64 --name home64] [--out DIR]
          wm_measures' numbers through the adapter `Watcher` (reset, observe, dream): observe is a tick of the life
          with the weights frozen (the picture, then the correction by the observed frame), dream the true dream.
Run with a CUDA PyTorch (~/venvs/vm-gpu/bin/python); the tests run it small on the CPU."""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

DEFAULT = dict(size=64, window=8, extra=7, width=32, bins=32, lr=3e-4, tok=0.1, at=None, again=0, sees=0, pad=None, stride=1,
               move_img=0, fade=0.0, move_out=0, move_w=1.0)
TOK_BETA, TOK_CLAMP = 0.99, 30.0   # as online.py's (task 00144): the running mean of the gradient's square; the largest step in toks


def pair(logits):
    """The universal model's sharp decoding (k_uni_mode_step, mode 2) of chances over bins: logits [B, K, H, W] ->
    values [B, H, W] in 0 .. 1. The most probable bin and its more probable neighbour (the upper one only if it is
    the more probable; at an end the one neighbour), their centre weighted by their chances."""
    p = logits.softmax(1)
    K = p.shape[1]
    best = p.argmax(1, keepdim=True)
    up, dn = (best + 1).clamp(max=K - 1), (best - 1).clamp(min=0)
    nb = torch.where(p.gather(1, up) > p.gather(1, dn), up, dn)
    nb = torch.where(best == 0, torch.ones_like(best), torch.where(best == K - 1, torch.full_like(best, K - 2), nb))
    pb, pn = p.gather(1, best), p.gather(1, nb)
    return ((pb * best + pn * nb) / ((pb + pn) * (K - 1)))[:, 0]


def expected(logits):
    """Every pixel's expected value in 0 .. 1 from chances over bins [B, K, H, W] (the universal model's `mean`)."""
    K = logits.shape[1]
    return (logits.softmax(1) * torch.arange(K, device=logits.device, dtype=logits.dtype).view(1, K, 1, 1)).sum(1) / (K - 1)


def to_u8(v):
    """Values in 0 .. 1 as grey levels (online.uni_frame's rounding)."""
    return torch.round(v * 255.0).clamp_(0, 255).to(torch.uint8)


def two_hot_loss(logits, frames):
    """The cross-entropy of chances [B, K, H, W] against the two-hot bins of real frames [B, H, W] u8 (a grey level
    between two bins' centres k / (K - 1) is shared by them), the mean over the pixels of each frame: [B]."""
    K = logits.shape[1]
    pos = frames.to(logits.dtype) * ((K - 1) / 255.0)
    lo = pos.floor().clamp(max=K - 2).long()
    w = pos - lo
    lp = logits.log_softmax(1)
    a, b = lp.gather(1, lo[:, None])[:, 0], lp.gather(1, lo[:, None] + 1)[:, 0]
    return -((1.0 - w) * a + w * b).mean((1, 2))


def two_hot_values_loss(logits, values):
    """The same for targets given as values in 0 .. 1 ([B, H, W], any value, not only a grey level): [B]."""
    K = logits.shape[1]
    pos = values.to(logits.dtype).clamp(0.0, 1.0) * (K - 1)
    lo = pos.floor().clamp(max=K - 2).long()
    w = pos - lo
    lp = logits.log_softmax(1)
    a, b = lp.gather(1, lo[:, None])[:, 0], lp.gather(1, lo[:, None] + 1)[:, 0]
    return -((1.0 - w) * a + w * b).mean((1, 2))


class Res(nn.Module):
    def __init__(self, c, pad):
        super().__init__()
        self.n1, self.n2 = nn.GroupNorm(min(8, c), c), nn.GroupNorm(min(8, c), c)
        self.c1, self.c2 = nn.Conv2d(c, c, 3, padding=1, padding_mode=pad), nn.Conv2d(c, c, 3, padding=1, padding_mode=pad)

    def forward(self, x):
        return x + self.c2(F.gelu(self.n2(self.c1(F.gelu(self.n1(x))))))


class Net(nn.Module):
    """A small U-shaped CNN: [B, cin, S, S] -> [B, bins, S, S]. Three sizes (S, S / 2, S / 4), a skip at each."""

    def __init__(self, cin, width, bins, pad):
        super().__init__()
        w = width
        conv = lambda a, b, s=1: nn.Conv2d(a, b, 3, stride=s, padding=1, padding_mode=pad)   # noqa: E731
        self.stem, self.e1 = conv(cin, w), Res(w, pad)
        self.d1, self.e2 = conv(w, 2 * w, 2), Res(2 * w, pad)
        self.d2, self.m1, self.m2 = conv(2 * w, 4 * w, 2), Res(4 * w, pad), Res(4 * w, pad)
        self.u2, self.r2 = conv(4 * w, 2 * w), Res(2 * w, pad)
        self.u1, self.r1 = conv(2 * w, w), Res(w, pad)
        self.norm, self.head = nn.GroupNorm(min(8, w), w), nn.Conv2d(w, bins, 1)

    def forward(self, x):
        a = self.e1(self.stem(x))
        b = self.e2(self.d1(a))
        c = self.m2(self.m1(self.d2(b)))
        b = self.r2(b + self.u2(F.interpolate(c, scale_factor=2, mode="nearest")))
        a = self.r1(a + self.u1(F.interpolate(b, scale_factor=2, mode="nearest")))
        return self.head(F.gelu(self.norm(a)))


class Model(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = c = dict(DEFAULT, **cfg)
        c["pad"] = c["pad"] or "circular"
        c["at"] = [int(v) for v in (c["at"] if c["at"] is not None else [c["window"]])]
        self.K, self.E, self.S = int(c["window"]), int(c["extra"]), int(c["size"])
        self.stride = int(c.get("stride", 1) or 1)
        self.L = (self.K - 1) * self.stride + 1                          # the frames carried: the window's, and those between them
        self.idx = [self.L - 1 - (self.K - 1 - i) * self.stride for i in range(self.K)]   # the window's places in them, the oldest first
        if self.S % 4:
            raise ValueError("the frame's size must be a multiple of 4 (the net works at a quarter of it)")
        self.M, self.MO, self.fade = bool(c.get("move_img")), bool(c.get("move_out")), float(c.get("fade") or 0.0)
        self.B = int(c["bins"])
        self.MB = self.B + 1 + self.B % 2                                 # the movement image's bins: an odd number, 0 at a bin's centre
        if self.M:
            if self.K != 1 or self.stride != 1 or self.E or not c["sees"]:
                raise ValueError("a movement image stands beside one frame of a net that sees (sees 1, window 1, no extra channels, no stride)")
            self.L = 2                                                    # what is carried: the movement image and the frame
        elif self.MO or self.fade:
            raise ValueError("fade and move_out belong to the movement image (move_img 1)")
        self.net = Net(2 if self.M else self.K * (1 + self.E), int(c["width"]), self.B + (self.MB if self.MO else 0), c["pad"])
        self.tok_state = [0.0, 0]   # state_step's: the running mean of the offsets' gradient's square, the steps so far

    def window(self, n=1, device=None):
        """An empty window for n copies: pictures [n, L, S, S] (grey / 255) and offsets [n, L, 1 + E, S, S], all 0.
        L is the window's K frames, or with a stride the (K - 1) x stride + 1 frames from its oldest to its newest."""
        d = device or next(self.parameters()).device
        return torch.zeros((n, self.L, self.S, self.S), device=d), torch.zeros((n, self.L, 1 + self.E, self.S, self.S), device=d)

    def forward(self, pics, offs, both=False):
        """The chances of the next frame's bins [B, bins, S, S] from a window: pictures [B, L, S, S], offsets
        [B, L, 1 + E, S, S] (with a stride the net reads every stride-th of them, the newest among them). A frame's
        channels: the picture plus the offset's first channel, then the others. With a movement image the pictures
        are [B, 2, S, S], the movement image and the frame, and the offsets are not read. both: also the chances of the
        next movement image's bins [B, bins + 1, S, S] (None without move_out)."""
        if self.M:
            out = self.net(pics)
        else:
            if self.stride > 1:
                pics, offs = pics[:, self.idx], offs[:, self.idx]
            x = torch.cat([pics[:, :, None] + offs[:, :, :1], offs[:, :, 1:]], 2)
            out = self.net(x.flatten(1, 2))
        if both:
            return out[:, :self.B], (out[:, self.B:] if self.MO else None)
        return out[:, :self.B] if self.MO else out

    def join(self, pics, frame, first=False):
        """The pair (movement image, frame) [B, 2, S, S] after a new frame (values in 0 .. 1, [B, S, S]) has come:
        M(t+1) = I(t+1) - I(t) + fade x M(t). first: the frame is the first one, its movement image is 0. A new tensor."""
        f = frame.to(pics.dtype)
        m = torch.zeros_like(f) if first else f - pics[:, 1] + self.fade * pics[:, 0]
        return torch.stack([m, f], 1)

    def places(self):
        """bool [K]: the places of the window whose offsets take a step (cfg at; a 0 among them: all)."""
        at = self.cfg["at"]
        m = torch.zeros(self.K, dtype=torch.bool)
        if 0 in at:
            m[:] = True
        else:
            m[[v - 1 for v in at]] = True
        return m

    @torch.no_grad()
    def dream(self, pics, offs, H, decode="pair"):
        """The true dream: from windows (pictures [B, K, S, S], offsets [B, K, 1 + E, S, S]) the net goes on by itself
        for H ticks; every new picture joins its window with no offset. Returns u8 [B, H, S, S]; the windows given stay
        as they are. decode "mean" (task 00154): every pixel's expected value in place of the sharp one, and it joins
        the window as it is, not rounded to a grey level: a soft rim can say how far a disc is between two pixels.
        With a movement image the windows are the pairs (movement image, frame) [B, 2, S, S]: see the file's head."""
        out = torch.zeros((pics.shape[0], H, self.S, self.S), dtype=torch.uint8, device=pics.device)
        if self.M:   # from the pair: the painted frame joins; the movement image is computed from it, or the painted one
            for h in range(H):
                logits, mlog = self(pics, offs, both=True)
                v = expected(logits) if decode == "mean" else pair(logits)
                out[:, h] = to_u8(v)
                f = v.to(pics.dtype) if decode == "mean" else out[:, h].to(pics.dtype) / 255.0
                if self.MO:
                    mv = (expected(mlog) if decode == "mean" else pair(mlog)) * 2.0 - 1.0
                    pics = torch.stack([mv.to(pics.dtype), f], 1)
                else:
                    pics = self.join(pics, f)
            return out
        for h in range(H):
            logits = self(pics, offs)
            if decode == "mean":
                v = expected(logits)
                out[:, h] = to_u8(v)
                pics = torch.cat([pics[:, 1:], v[:, None].to(pics.dtype)], 1)
                offs = torch.cat([offs[:, 1:], torch.zeros_like(offs[:, :1])], 1)
            else:
                out[:, h] = to_u8(pair(logits))
                pics, offs = slide(pics, offs, out[:, h])
        return out


def slide(pics, offs, frame):
    """The windows with a new newest frame (u8 [B, S, S]) and no offset for it; the oldest frame leaves. New tensors."""
    return (torch.cat([pics[:, 1:], frame[:, None].to(pics.dtype) / 255.0], 1),
            torch.cat([offs[:, 1:], torch.zeros_like(offs[:, :1])], 1))


def state_step(offs, g, places, state, eta, keep=False, fixed=False):
    """vm-00131's rule (online.token_step) for the window's offsets [..., K, 1 + E, S, S] and the loss's gradient g at
    them: the offsets of `places` (bool [K]) take the step eta x clamp(g / s, -TOK_CLAMP, TOK_CLAMP); the others stay.
    s is the gradient's usual size: the root of a running mean (rate TOK_BETA, with Adam's correction for its start) of
    the mean square of g over the places that learn; state = [that mean, the steps so far], changed in place. keep: the
    usual size stays as it is (a further step of the same tick). fixed: the same, and the state is not needed to have
    grown here (the exam's copies: the life's usual size, as its last tick left it). Returns the new offsets and the
    gradient's root mean square over the learning places."""
    m = places.to(g.device)
    ms = float((g[..., m, :, :, :] ** 2).mean())
    if (keep or fixed) and not state[1]:
        raise ValueError("state_step: the gradient's usual size is kept only after a first step has set it")
    if not (keep or fixed):
        state[1] += 1
        state[0] = TOK_BETA * state[0] + (1.0 - TOK_BETA) * ms
    s = (state[0] / (1.0 - TOK_BETA ** state[1])) ** 0.5 + 1e-20
    step = eta * torch.clamp(g / s, -TOK_CLAMP, TOK_CLAMP)
    return offs - step * m.view(-1, 1, 1, 1).to(step.dtype), ms ** 0.5


def n_params(m):
    return sum(p.numel() for p in m.parameters())


def save(model, path):
    torch.save(dict(cfg=model.cfg, state=model.state_dict(), tok_state=list(model.tok_state)), path)


def load(path, device="cpu"):
    d = torch.load(path, map_location=device)
    m = Model(d["cfg"]).to(device)
    m.load_state_dict(d["state"])
    m.tok_state = list(d["tok_state"])
    return m.eval()


def check(mc, steps, freeze_at, dreams, dreams_from):
    """An option that would do nothing is refused, so that no life is recorded with one it did not have."""
    K = int(mc["window"])
    at = mc["at"] if mc["at"] is not None else [K]
    if K < 1 or int(mc["extra"]) < 0 or float(mc["tok"]) < 0:
        raise ValueError("a window of 1 frame or more, 0 or more extra channels, a step of the offsets of 0 or more")
    if not at or any(not 0 <= int(v) <= K for v in at) or (0 in at and len(at) > 1):
        raise ValueError("--at: places 1 (the oldest) .. %d (the newest) of the window, or 0 alone for all" % K)
    if mc["sees"] and (mc["tok"] or mc["again"]):
        raise ValueError("--sees gives the net the real frames: there is no offset to correct (--tok 0, no --again)")
    if not mc["tok"] and (mc["again"] or mc["at"] is not None):
        raise ValueError("--at and --again belong to the correction of the offsets: they need --tok above 0")
    if not mc["tok"] and int(mc["extra"]):
        raise ValueError("without a correction the extra channels stay 0: --extra 0 with --tok 0 (and with --sees)")
    if int(mc["again"]) < 0:
        raise ValueError("--again: 0 or more times")
    if int(mc.get("stride", 1)) < 1 or (int(mc.get("stride", 1)) > 1 and not mc["sees"]):
        raise ValueError("--stride: 1 or more ticks between the window's frames; above 1 it is built for a net that sees (--sees 1)")
    mi, mo, fade, mw = int(mc.get("move_img", 0)), int(mc.get("move_out", 0)), float(mc.get("fade", 0.0)), float(mc.get("move_w", 1.0))
    if mi and not (mc["sees"] and K == 1 and int(mc.get("stride", 1)) == 1):
        raise ValueError("--move_img: one frame and one movement image, for a net that sees (--sees 1 --window 1, no --stride)")
    if not mi and (mo or fade):
        raise ValueError("--fade and --move_out belong to the movement image: they need --move_img 1")
    if not 0.0 <= fade < 1.0:
        raise ValueError("--fade: 0 (the difference of two frames) or a trail's fading, above 0 and below 1")
    if (mw != 1.0 and not mo) or mw <= 0:
        raise ValueError("--move_w is the weight of the painted movement image's loss (above 0): it needs --move_out 1")
    if freeze_at and not 0 < freeze_at < steps:
        raise ValueError("--freeze_at is a tick before the life's last")
    if dreams and (len(dreams) != 2 or min(dreams) < 1 or not (freeze_at or dreams_from)):
        raise ValueError("--dreams EVERY LENGTH needs --freeze_at or --dreams_from")
    if dreams_from and (not dreams or not K <= dreams_from < steps):
        raise ValueError("--dreams_from is a tick of the life from which --dreams are made (at least the window's length)")


def life(config, seed, out, steps=60000, device=None, log_every=1000, save_every=10000, freeze_at=0, dreams=(), dreams_from=0,
         pred_record=160, pred_every=20, init=None, env_set=None, **cfg):
    """One watching life of a model that only dreams. Returns the model. init: a checkpoint whose weights (and the
    offsets' usual gradient size) start the life; the world starts at its first tick. env_set: settings of the
    config's world to change (task 00154: {"slow": 4})."""
    from world import make_config, make_world
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    c = json.load(open(config)) if isinstance(config, str) else config
    if env_set:
        c = dict(c, env=dict(c["env"], **env_set))
    env = make_config(c["env"], auto_reset=True)
    dreams = [int(v) for v in dreams]
    want = dict(DEFAULT, **cfg)
    check(want, steps, freeze_at, dreams, dreams_from)
    if int(save_every) < 1:
        raise ValueError("--save_every: a numbered checkpoint every so many ticks, 1 or more")
    want["pad"] = want["pad"] or ("circular" if c["env"].get("kind") == "watch" else "zeros")   # the disc world is a torus
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = True
    model = Model(dict(want, size=int(env.size))).to(device)
    if init:
        d = torch.load(init, map_location=device)
        model.load_state_dict(d["state"])
        model.tok_state = list(d["tok_state"])
    mc = model.cfg
    K, S, tok, again, sees = model.K, model.S, float(mc["tok"]), int(mc["again"]), bool(mc["sees"])
    places = model.places().to(device)
    opt = torch.optim.AdamW(model.parameters(), mc["lr"], weight_decay=0.0)
    os.makedirs(out, exist_ok=True)
    # the settings under lifetime.py's names, so that pred_show.py reads the life (a life that sees: "sees its frames")
    online = dict(steps=steps, batch=1, watch=1, mix=0.0001 if sees else 1.0, mix_live=1, tok=tok, tok_at=mc["at"] if tok else [], tok_again=again,
                  freeze_at=freeze_at, dreams=dreams, dreams_from=dreams_from, pred_record=pred_record, pred_every=pred_every)
    info = dict(seed=seed, kind="dreamcnn", params=n_params(model), init=init,
                config=dict(env=c["env"], model=dict(mc, img=S), online=online, ppo=dict(lr=mc["lr"])))
    json.dump(info, open(os.path.join(out, "info.json"), "w"))
    world = make_world(1, env, seed=seed)
    null = np.zeros((1, 3))
    obs = world.observe()
    pics, offs = model.window(1, device)
    zero = dict(err=0.0, copy=0.0, mean=0.0, n=0, loss=0.0, loss_move=0.0, tok_g=0.0, tok_d=0.0, post=0.0, ticks=0)
    move_w = float(mc.get("move_w", 1.0))
    acc, t0, total, last = dict(zero), time.time(), None, None
    see, true = dict(tick=[], real=[], pred=[]), dict(tick=[], pred=[])
    d0 = dreams_from or freeze_at
    print("out: %s\nparams: %d  window %d%s  extra channels %d  the offsets' step %g at %s%s%s%s" % (
        out, info["params"], K, " (its frames %d ticks apart)" % model.stride if model.stride > 1 else "", model.E, tok,
        "all places" if 0 in mc["at"] else "place %s" % " and ".join(str(v) for v in mc["at"]),
        "  frame made again x%d" % again if again else "", "  SEES its frames" if sees else "",
        "  with a MOVEMENT IMAGE (%s)%s" % ("the difference of two frames" if not model.fade else "a trail, fade %g" % model.fade,
                                            ", painted too (weight %g)" % move_w if model.MO else "") if model.M else ""), flush=True)
    save(model, os.path.join(out, "ckpt_%08d.pt" % 0))
    model.train()
    with open(os.path.join(out, "metrics.jsonl"), "w") as log:
        for tick in range(1, steps + 1):
            if tick > 1:
                obs = world.step(null)[0]
            frame = torch.from_numpy(np.ascontiguousarray(obs["image"][0, ..., 0])).to(device)
            real = frame.double()
            frozen = bool(freeze_at and tick > freeze_at)
            o = offs.clone().requires_grad_(bool(tok))
            logits, mlog = model(pics, o, both=True)
            loss = two_hot_loss(logits, frame[None])[0]
            if model.M:   # the pair as it will be once the frame has joined; its movement image is the second output's target
                joined = model.join(pics, frame[None].to(pics.dtype) / 255.0, first=tick == 1)
            if model.MO:
                loss_m = two_hot_values_loss(mlog, (joined[:, 0] + 1.0) / 2.0)[0]
                acc["loss_move"] += float(loss_m.detach())
            pic = to_u8(pair(logits.detach()))[0]                     # the picture of this tick, before anything learns from its frame
            acc["err"] += float(((pic.double() - real) ** 2).sum())
            if tick > 1:
                acc["copy"] += float(((last - real) ** 2).sum())
                acc["mean"] += float((((total / (tick - 1)).round() - real) ** 2).sum())
                acc["n"] += 1
            total, last = real if total is None else total + real, real
            acc["loss"] += float(loss.detach())
            if frozen:
                g = torch.autograd.grad(loss, o)[0] if tok else None
            else:
                opt.zero_grad(set_to_none=True)
                (loss + move_w * loss_m if model.MO else loss).backward()
                opt.step()
                g = o.grad if tok else None
            made = pic
            if tok:   # the state's step: the offsets of the places named, against the same pass's gradient
                offs, g_rms = state_step(offs, g, places, model.tok_state, tok)
                acc["tok_g"] += g_rms
                acc["tok_d"] += float((offs[:, places] ** 2).mean()) ** 0.5
                for i in range(again):   # the tick's frame made again from the corrected window (no weight changes)
                    if i:
                        o = offs.clone().requires_grad_(True)
                        g = torch.autograd.grad(two_hot_loss(model(pics, o), frame[None])[0], o)[0]
                        offs = state_step(offs, g, places, model.tok_state, tok, keep=True)[0]
                    with torch.no_grad():
                        made = to_u8(pair(model(pics, offs)))[0]
                if again:
                    acc["post"] += float(((made.double() - real) ** 2).sum())
            if pred_record and (tick <= pred_record or tick > steps - pred_record or (pred_every and tick % pred_every == 0) or frozen):
                see["tick"].append(tick), see["real"].append(frame.cpu().numpy()), see["pred"].append(pic.cpu().numpy())
            if model.M:
                pics = joined
            else:
                pics, offs = slide(pics, offs.detach(), (frame if sees else made)[None])
            if dreams and tick > d0 and (tick - d0) % dreams[0] == 0:   # a true dream from the window as it is
                true["tick"].append(tick), true["pred"].append(model.dream(pics, offs, dreams[1])[0].cpu().numpy())
            acc["ticks"] += 1
            if tick % log_every == 0 or tick == steps:   # the life's last ticks too, where they do not fill a window of the log
                n, k = max(1, acc["n"]), acc["ticks"]
                row = dict(step=tick, time=time.time() - t0, pred_err=acc["err"] / k, pred_copy=acc["copy"] / n, pred_mean=acc["mean"] / n,
                           loss=acc["loss"] / k)
                if tok:
                    row.update(tok_grad=acc["tok_g"] / k, tok_rms=acc["tok_d"] / k)
                if again:
                    row["post_err"] = acc["post"] / k
                if model.MO:
                    row["loss_move"] = acc["loss_move"] / k
                log.write(json.dumps(row) + "\n"), log.flush()
                px = float(S * S)
                print("tick %7d  %6.1f tps  the picture %.1f  copy %.1f  the mean frame %.1f (rms a pixel)  loss %.4f%s%s" % (
                    tick, tick / (time.time() - t0), (row["pred_err"] / px) ** 0.5, (row["pred_copy"] / px) ** 0.5, (row["pred_mean"] / px) ** 0.5,
                    row["loss"], "  offsets %.4f" % row["tok_rms"] if tok else "", "  FROZEN" if frozen else ""), flush=True)
                acc = dict(zero)
            if tick % save_every == 0 and not frozen:
                save(model, os.path.join(out, "ckpt_%08d.pt" % tick))
            if tick == (freeze_at or steps):   # the life's last weights
                save(model, os.path.join(out, "ckpt_final.pt"))
    if see["tick"]:
        np.savez_compressed(os.path.join(out, "pred_frames.npz"), **{k: np.array(v) for k, v in see.items()})
    if true["tick"]:
        np.savez_compressed(os.path.join(out, "true_dreams.npz"), tick=np.array(true["tick"]), pred=np.array(true["pred"]))
    return model


class Watcher:
    """The model as wm_measures reads one: reset(n), observe(frame, body, move), dream(H). It carries a window for each
    of n copies, empty at a reset. observe is a tick of the life with the weights frozen: the picture of the frame,
    the correction of the offsets by the observed frame (the gradient's usual size is the life's, as its last tick left
    it), and the picture (or, with `again`, the frame made again; with `sees`, the frame itself) joins the window. A
    dream leaves the windows as they are. The body is not predicted: a dream's bodies are the last real one."""
    name, S, temp, dice, peak = "dreamcnn", 1, None, 0, False

    def __init__(self, run, step=None, device=None, decode="pair"):
        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        if decode not in ("pair", "mean"):
            raise ValueError("a dream is decoded pair (sharp) or mean (every pixel's expected value, fed back as it is)")
        self.decode = decode
        self.model = load(os.path.join(run, "ckpt_final.pt" if step is None else "ckpt_%08d.pt" % step), device)
        self.device, self.params = str(device), n_params(self.model)
        self.places = self.model.places().to(device)
        self.passes, self.unsettled = [], 0
        for q in self.model.parameters():   # nothing of the weights learns here
            q.requires_grad_(False)

    def reset(self, n):
        self.pics, self.offs = self.model.window(n, self.device)
        self.body, self.first = None, True

    def observe(self, frame, body, move):
        m, c = self.model, self.model.cfg
        frame = torch.from_numpy(np.ascontiguousarray(frame, dtype=np.uint8)).to(self.device)
        self.body = np.asarray(body, np.float32)
        if m.M:   # as the life: the movement image from the observed frames, the first one's 0
            self.pics, self.first = m.join(self.pics, frame.to(self.pics.dtype) / 255.0, first=self.first), False
            return
        if c["sees"]:
            self.pics, self.offs = slide(self.pics, self.offs, frame)
            return
        if not c["tok"]:   # a dream that nothing corrects: the frame is not used at all
            with torch.no_grad():
                self.pics, self.offs = slide(self.pics, self.offs, to_u8(pair(m(self.pics, self.offs))))
            return
        with torch.enable_grad():
            o = self.offs.clone().requires_grad_(True)
            logits = m(self.pics, o)
            made = to_u8(pair(logits.detach()))
            if True:   # every copy's own gradient: the sum over the copies of each one's mean loss
                g = torch.autograd.grad(two_hot_loss(logits, frame).sum(), o)[0]
                self.offs = state_step(self.offs, g, self.places, m.tok_state, c["tok"], fixed=True)[0]
                for i in range(int(c["again"])):
                    if i:
                        o = self.offs.clone().requires_grad_(True)
                        g = torch.autograd.grad(two_hot_loss(m(self.pics, o), frame).sum(), o)[0]
                        self.offs = state_step(self.offs, g, self.places, m.tok_state, c["tok"], fixed=True)[0]
                    with torch.no_grad():
                        made = to_u8(pair(m(self.pics, self.offs)))
        self.pics, self.offs = slide(self.pics, self.offs.detach(), made)

    def dream(self, H, moves=None, frames=True):
        self.passes.append(1.0)
        b = np.repeat(self.body[:, None], H, 1)
        if not frames:
            return None, b
        return self.model.dream(self.pics, self.offs, H, self.decode).cpu().numpy(), b

    def close(self):
        pass


def score(run, step, sets=("work",), parts=("regular", "drift"), home_starts=None, name=None, device=None, out_dir=None, horizon=None, decode="pair"):
    """wm_measures' numbers through the adapter, in the token model's files (RUN/wm/step_<N>_pair_<set>.json): the
    picture is decoded with pair, as the universal model's. step None: the life's last weights (ckpt_final.pt), kept
    under the life's last tick with learning weights."""
    import wm_measures as W
    if name and len(sets) > 1:
        raise ValueError("one name for one set: score the sets one by one")
    on = json.load(open(os.path.join(run, "info.json")))["config"]["online"]
    at = int(step if step is not None else on.get("freeze_at") or on["steps"])
    out = {}
    for which in sets:
        out[which] = W.score(run, at, decode, which, tuple(parts), model=Watcher(run, step, device, decode), out_dir=out_dir,
                             home_starts=home_starts if which == "home" else None, name=name, **(dict(H=int(horizon)) if horizon else {}))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("life")
    p.add_argument("--config", required=True)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("-o", "--out", required=True)
    p.add_argument("--steps", type=int, default=60000)
    p.add_argument("--freeze_at", type=int, default=0)
    p.add_argument("--dreams", type=int, nargs=2, default=[])
    p.add_argument("--dreams_from", type=int, default=0)
    p.add_argument("--pred_record", type=int, default=160)
    p.add_argument("--pred_every", type=int, default=20)
    p.add_argument("--save_every", type=int, default=10000, help="a numbered checkpoint every so many ticks")
    p.add_argument("--init")
    p.add_argument("--device")
    p.add_argument("--set", action="append", default=[], metavar="env.KEY=VALUE", help="a setting of the config's world (env.slow=4)")
    for k, v in DEFAULT.items():
        if k == "at":
            p.add_argument("--at", type=int, nargs="+")
        elif k == "pad":
            p.add_argument("--pad", choices=("circular", "zeros"))
        elif k != "size":
            p.add_argument("--" + k, type=type(v), default=v)
    p = sub.add_parser("score")
    p.add_argument("run")
    p.add_argument("--step", type=int)
    p.add_argument("--set", nargs="+", default=["work"])
    p.add_argument("--parts", nargs="+", default=["regular", "drift"])
    p.add_argument("--home-starts", type=int)
    p.add_argument("--name")
    p.add_argument("--out")
    p.add_argument("--chunk", type=int)
    p.add_argument("--horizon", type=int, help="dreamed ticks of the exam (32)")
    p.add_argument("--decode", default="pair", choices=("pair", "mean"), help="the dream's frames: sharp, or every pixel's expected value fed back as it is")
    p.add_argument("--device")
    a = ap.parse_args()
    if a.cmd == "life":
        cfg = {k: getattr(a, k) for k in DEFAULT if k != "size" and getattr(a, k) is not None}
        env_set = {}
        for item in a.set:
            key, _, val = item.partition("=")
            if not key.startswith("env.") or not val:
                raise SystemExit("--set takes a setting of the world: env.KEY=VALUE")
            env_set[key[4:]] = json.loads(val)
        life(a.config, a.seed, a.out, a.steps, a.device, freeze_at=a.freeze_at, dreams=a.dreams, dreams_from=a.dreams_from,
             pred_record=a.pred_record, pred_every=a.pred_every, init=a.init, env_set=env_set, save_every=a.save_every, **cfg)
    else:
        if a.chunk:
            import wm_measures as W
            W.CHUNK = a.chunk
        for which, r in score(a.run, a.step, a.set, a.parts, a.home_starts, a.name, a.device, a.out, a.horizon, a.decode).items():
            print(which, "next-frame skill %.3f" % r["regular"]["next"]["skill"] if "regular" in r else "", r.get("seconds"))


if __name__ == "__main__":
    main()
