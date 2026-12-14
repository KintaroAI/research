"""Task 00164: an X-shaped net, a frame and a movement image through one shared layer.

The owner, 2026-12-11: "we need to have X type of network - where we have 2 inputs and 2 outputs for the model but one
layer should be shared - the idea is to have some layer that encodes both - frame and movement - the question would be
then - will it be able to restore movement if only frame is fed or vice versa".

A PyTorch model beside the universal one (nothing of the C++/CUDA model is used; the pieces of dream_cnn.py are):

  the two inputs   the frame I(t) (grey / 255) and the movement image M(t) of vm-00150 (signed, -1 .. 1: the frame less
                   a fading average of the frames before; one step: M(t) = I(t) - I(t-1) + fade x M(t-1), M(1) = 0).
  the X            two eyes (a CNN each, the picture down to cells x cells places), their outputs ADDED; one block on the
                   sum and then the shared layer, the code: `code` numbers a place in -1 .. 1; two hands (a mirrored CNN
                   each) that paint from the code alone: the chances of a frame's `bins` grey bins and of a movement image's bins + 1 bins
                   over -1 .. 1. Nothing goes round the code (no skip).
  a feeding        which inputs are given: "both", "frame" (the movement eye is not run at all: nothing of a movement
                   image can reach the code) or "move" (the frame eye is not run).
  what is painted  ahead 0: the same tick's frame and movement image (to restore); ahead 1: the next tick's (to predict).
  the loss         for every feeding of `feeds`, the frame's two-hot cross-entropy and move_w x the movement image's,
                   added over the feedings: one AdamW step a tick on a batch of `batch` ticks, the newest and the others
                   drawn from all the life so far (the frames and movement images are kept). The feedings go through
                   the net in one pass (each eye is run once).
  the pictures     decoded with `pair` (sharp, the universal model's) or `mean` (every pixel's expected value).

  life     --config configs/W1_discs.json --seed 1 -o OUT [--steps 60000] [--feeds both frame move] [--ahead 0]
           [--fade 0.8] [--batch 8] [--cells 8] [--code 32] [--width 32] [--save_every 5000] [--compiled default]
           writes OUT/info.json, metrics.jsonl (every feeding's pictures of the newest tick, made before the net learns
           from it: the errors beside the floors), ckpt_<tick>.pt, ckpt_final.pt
  score    RUN [--step N] [--set work|home|lived] [--exam-seed 3001] [--every 5] [--out DIR] [--name NAME] [--keep DIR]
           the restoring, with the weights as they are, on an exam's ticks (wm_measures.Exam: worlds the life has not
           seen, or its own world after its end): for every feeding and decoding, the painted frame against the real
           one (the skill against the mean frame, the things the reader finds and holds within 2 px, apart for those
           that have stood still) and the painted movement image against the real one (the skill against an empty
           one, and of every thing that has moved the way: the painted image as the nearest a x the true image + b x
           the image the thing would have had with its path turned half round about its place in the frame given,
           come from the other side; a - b is the way, 1 right and 0 none, and a + b what the two ways share, where
           the thing is). RUN/wm/step_<N>_restore_<set>.json and .npz
  dream    RUN [--step N] [--feed both] ...   (ahead 1) wm_measures' numbers of the dream through the adapter Watcher:
           the painted next frame joins, the next movement image is computed from it (vm-00150), and the net is fed
           as `feed` says.
Run the lives with a CUDA PyTorch (~/venvs/vm-gpu/bin/python); the tests run it small on the CPU."""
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

from dream_cnn import Res, expected, n_params, pair, to_u8, two_hot_loss, two_hot_values_loss  # noqa: E402

FEEDS = ("both", "frame", "move")
DEFAULT = dict(size=64, width=32, cells=8, code=32, bins=32, lr=3e-4, fade=0.8, ahead=0, feeds=list(FEEDS), batch=8, move_w=1.0, pad=None)
REST_TICKS, REST_PX = 8, 0.5     # a thing that has gone less than this way (px) in this many ticks has stood still
PART_MARGIN = 8.0                # a thing's movement image is read this far (px) around the thing
MEASURE = 2                      # the form of the way's measure (2: after the code's independent reading, 2026-12-11); kept
#                                  images of another form are not read
PAST, FAR = 8, 30                # a thing's other way: its path of the last FAR ticks turned half round about where it is
#                                  now; read only if its other places of the last PAST ticks are inside the world


class Eye(nn.Module):
    """One picture [B, 1, S, S] down to [B, out, cells, cells]: at every halving a convolution and a block (widths w,
    2w, 4w, ... from half the frame's size on; nothing is computed at the frame's own size but the first convolution).
    inp (task 00165): the pictures given at once, [B, inp, S, S] (the X net: 1)."""

    def __init__(self, w, downs, pad, inp=1):
        super().__init__()
        conv = lambda a, b: nn.Conv2d(a, b, 3, stride=2, padding=1, padding_mode=pad)   # noqa: E731
        ch = [w * 2 ** i for i in range(downs)]
        layers = [conv(inp, w), Res(w, pad)]
        for a, b in zip(ch[:-1], ch[1:]):
            layers += [conv(a, b), Res(b, pad)]
        self.body, self.out = nn.Sequential(*layers), ch[-1]

    def forward(self, x):
        return self.body(x)


class Hand(nn.Module):
    """The code [B, C, cells, cells] up to the chances of a picture's bins [B, bins, S, S]: the eye mirrored (a block at
    the code's size, at every doubling a convolution and a block, and one convolution at the frame's own size)."""

    def __init__(self, code, w, downs, bins, pad):
        super().__init__()
        ch = [w * 2 ** i for i in range(downs)][::-1]
        conv = lambda a, b: nn.Conv2d(a, b, 3, padding=1, padding_mode=pad)   # noqa: E731
        self.inp, self.first = nn.Conv2d(code, ch[0], 1), Res(ch[0], pad)
        self.ups = nn.ModuleList([nn.Sequential(conv(a, b), Res(b, pad)) for a, b in zip(ch[:-1], ch[1:])])
        self.last, self.norm, self.out = conv(w, w), nn.GroupNorm(min(8, w), w), nn.Conv2d(w, bins, 1)

    def forward(self, z):
        x = self.first(self.inp(z))
        for up in self.ups:
            x = up(F.interpolate(x, scale_factor=2, mode="nearest"))
        return self.out(F.gelu(self.norm(self.last(F.interpolate(x, scale_factor=2, mode="nearest")))))


class Model(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = c = dict(DEFAULT, **cfg)
        c["pad"] = c["pad"] or "circular"
        c["feeds"] = [str(f) for f in c["feeds"]]
        self.S, self.G, self.C, self.B = int(c["size"]), int(c["cells"]), int(c["code"]), int(c["bins"])
        self.MB = self.B + 1 + self.B % 2                                 # the movement image's bins: an odd number, 0 at a bin's centre
        self.fade, self.ahead = float(c["fade"]), int(c["ahead"])
        downs = int(round(np.log2(self.S / self.G)))
        if self.G * 2 ** downs != self.S or downs < 1:
            raise ValueError("the frame's size must be the code's cells times a power of two (2 or more)")
        w = int(c["width"])
        self.eye_f, self.eye_m = Eye(w, downs, c["pad"]), Eye(w, downs, c["pad"])
        n = self.eye_f.out
        self.mix, self.norm, self.to_code = Res(n, c["pad"]), nn.GroupNorm(min(8, n), n), nn.Conv2d(n, self.C, 1)
        self.hand_f, self.hand_m = Hand(self.C, w, downs, self.B, c["pad"]), Hand(self.C, w, downs, self.MB, c["pad"])

    def codes(self, frame, move, feeds):
        """The shared layer of several feedings at once, one after the other in a batch [len(feeds) x B, C, cells, cells],
        in -1 .. 1, from frames [B, S, S] (values 0 .. 1) and movement images [B, S, S] (-1 .. 1). An eye is run once,
        and only if a feeding gives it its picture: with "frame" alone the movement image is not read (it may be None),
        with "move" alone the frame is not."""
        if not feeds or any(f not in FEEDS for f in feeds):
            raise ValueError("a feeding is one of %s" % ", ".join(FEEDS))
        hf = self.eye_f(frame[:, None]) if any(f != "move" for f in feeds) else None
        hm = self.eye_m(move[:, None]) if any(f != "frame" for f in feeds) else None
        h = torch.cat([hf + hm if f == "both" else hf if f == "frame" else hm for f in feeds])
        return torch.tanh(self.to_code(F.gelu(self.norm(self.mix(h)))))

    def code(self, frame, move, feed="both"):
        """The shared layer of one feeding [B, C, cells, cells]."""
        return self.codes(frame, move, [feed])

    def paint(self, z):
        """From the code alone: the chances of the frame's bins [B, bins, S, S] and of the movement image's [B, MB, S, S]."""
        return self.hand_f(z), self.hand_m(z)

    def forward(self, frame, move, feed="both"):
        return self.paint(self.code(frame, move, feed))

    @torch.no_grad()
    def pictures(self, frame, move, feed="both", decode="pair"):
        """The painted frame (values 0 .. 1) and movement image (-1 .. 1), [B, S, S] each."""
        fl, ml = self(frame, move, feed)
        dec = expected if decode == "mean" else pair
        return dec(fl), dec(ml) * 2.0 - 1.0


def trail(prev_frame, prev_move, frame, fade, first=False):
    """The movement image of a new frame (values 0 .. 1, [..., S, S]) from the pair before:
    M(t) = I(t) - I(t-1) + fade x M(t-1); the first frame's is 0 (dream_cnn.Model.join's step)."""
    return torch.zeros_like(frame) if first else frame - prev_frame + fade * prev_move


def moves_of(frames, fade):
    """The movement images [E, T, S, S] (float32, -1 .. 1) of recorded frames [E, T, S, S] (u8), each copy from its
    first frame on (whose movement image is 0)."""
    f = frames.astype(np.float32) / 255.0
    out = np.zeros_like(f)
    for t in range(1, f.shape[1]):
        out[:, t] = f[:, t] - f[:, t - 1] + fade * out[:, t - 1]
    return out


def batch_of(frames, moves, ticks, ahead):
    """A batch from the life's store (frames u8 [N, S, S], movement images [N, S, S]; place i holds tick i + 1) for
    the ticks given (a tensor of whole numbers, 1 or more): what the net is given, the frame (0 .. 1) and the movement
    image of each tick, and what it is to paint, the frame (u8) and the movement image of the tick `ahead` later."""
    i = ticks.to(frames.device).long() - 1
    return frames[i].float() / 255.0, moves[i].float(), frames[i + ahead], moves[i + ahead].float()


def save(model, path):
    torch.save(dict(cfg=model.cfg, state=model.state_dict()), path)


def load(path, device="cpu"):
    d = torch.load(path, map_location=device)
    m = Model(d["cfg"]).to(device)
    m.load_state_dict(d["state"])
    return m.eval()


def check(mc, steps, save_every):
    """A setting that would do nothing or cannot be is refused, so that no life is recorded with one it did not have."""
    feeds = list(mc["feeds"])
    if not feeds or len(set(feeds)) != len(feeds) or any(f not in FEEDS for f in feeds):
        raise ValueError("--feeds: one or more of %s, each once" % ", ".join(FEEDS))
    if int(mc["ahead"]) not in (0, 1):
        raise ValueError("--ahead: 0 (the same tick's pictures) or 1 (the next tick's)")
    if not 0.0 <= float(mc["fade"]) < 1.0:
        raise ValueError("--fade: 0 (the difference of two frames) or a trail's fading, above 0 and below 1")
    if int(mc["batch"]) < 1 or float(mc["move_w"]) <= 0 or int(mc["code"]) < 1 or int(mc["width"]) < 1:
        raise ValueError("a batch of 1 tick or more, a weight of the movement image's loss above 0, a code and a width of 1 or more")
    if int(steps) < 2 + int(mc["ahead"]) or int(save_every) < 1:
        raise ValueError("a life of a few ticks at least, a numbered checkpoint every 1 or more ticks")


def life(config, seed, out, steps=60000, device=None, log_every=1000, save_every=5000, env_set=None, compiled=None, **cfg):
    """One watching life of the X net. Returns the model. compiled: the learning step's passes compiled by PyTorch
    ("default" or "reduce-overhead"; None: as written). The same arithmetic; a step is several times faster on a card,
    where most of an uncompiled step's time is the calls and not the sums."""
    from world import make_config, make_world
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    c = json.load(open(config)) if isinstance(config, str) else config
    if env_set:
        c = dict(c, env=dict(c["env"], **env_set))
    env = make_config(c["env"], auto_reset=True)
    want = dict(DEFAULT, **cfg)
    check(want, steps, save_every)
    want["pad"] = want["pad"] or ("circular" if c["env"].get("kind") == "watch" else "zeros")   # the disc world is a torus
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = True
    model = Model(dict(want, size=int(env.size))).to(device)
    mc = model.cfg
    S, feeds, ahead, B, move_w = model.S, list(mc["feeds"]), model.ahead, int(mc["batch"]), float(mc["move_w"])
    opt = torch.optim.AdamW(model.parameters(), mc["lr"], weight_decay=0.0, fused=str(device).startswith("cuda"))
    gen = torch.Generator().manual_seed(int(seed))                         # the draws from the life so far
    others = [fd for fd in FEEDS if fd not in feeds]                        # the feedings the net is not taught
    first = list(range(0, len(feeds) * B, B))                               # the newest tick's place in every feeding's part of the pass

    def passes(fi, mi, ft, mt):
        """The loss of a batch (its newest tick first), and the chances the net gives the newest tick's two pictures
        with every feeding: the taught ones, then the others (painted all the same, and never learnt from)."""
        k = len(feeds)
        fl, ml = model.paint(model.codes(fi, mi, feeds))                    # the feedings one after the other, in one pass
        loss = k * (two_hot_loss(fl, ft.repeat(k, 1, 1)).mean() + move_w * two_hot_values_loss(ml, ((mt + 1.0) / 2.0).repeat(k, 1, 1)).mean())
        nf, nm = fl[first].detach(), ml[first].detach()
        if others:
            with torch.no_grad():
                qf, qm = model.paint(model.codes(fi[:1], mi[:1], others))
            nf, nm = torch.cat([nf, qf]), torch.cat([nm, qm])
        return loss, nf, nm

    run = torch.compile(passes, mode=compiled) if compiled else passes
    os.makedirs(out, exist_ok=True)
    info = dict(seed=seed, kind="xnet", params=n_params(model), compiled=compiled, torch=str(torch.__version__),
                config=dict(env=c["env"], model=dict(mc, img=S), online=dict(steps=steps, batch=B, watch=1), ppo=dict(lr=mc["lr"])))
    json.dump(info, open(os.path.join(out, "info.json"), "w"))
    world = make_world(1, env, seed=seed)
    null = np.zeros((1, 3))
    obs = world.observe()
    frames = torch.zeros((steps, S, S), dtype=torch.uint8, device=device)   # the life so far: place i holds tick i + 1
    moves = torch.zeros((steps, S, S), dtype=torch.float16, device=device)
    zero = dict(ticks=0, n=0, loss=0.0, mean=0.0, copy=0.0, still=0.0, **{k + "_" + f: 0.0 for f in FEEDS for k in ("frame", "move")})
    acc, t0, total, f_prev, m_prev = dict(zero), time.time(), None, None, None
    print("out: %s\nparams: %d  an X net: two eyes, a shared code of %d x %d x %d numbers, two hands; fed %s; paints the %s tick's frame and "
          "movement image (%s); a batch of %d ticks" % (
              out, info["params"], model.G, model.G, model.C, ", ".join(feeds), "next" if ahead else "same",
              "the difference of two frames" if not model.fade else "a trail, fade %g" % model.fade, B), flush=True)
    save(model, os.path.join(out, "ckpt_%08d.pt" % 0))
    model.train()
    with open(os.path.join(out, "metrics.jsonl"), "w") as log:
        for tick in range(1, steps + 1):
            if tick > 1:
                obs = world.step(null)[0]
            frame = torch.from_numpy(np.ascontiguousarray(obs["image"][0, ..., 0])).to(device)
            f = frame.float() / 255.0
            m = trail(f_prev, m_prev, f, model.fade, first=tick == 1)       # carried in full precision, kept in half
            frames[tick - 1], moves[tick - 1] = frame, m.to(moves.dtype)
            f_prev, m_prev = f, m
            real = frame.double()
            newest = tick - ahead                                           # the newest tick whose pictures to paint are known
            if newest >= 1:
                ticks = torch.cat([torch.tensor([newest]), torch.randint(1, newest + 1, (B - 1,), generator=gen)])
                fi, mi, ft, mt = batch_of(frames, moves, ticks, ahead)      # the newest tick first
                loss, nf, nm = run(fi, mi, ft, mt)
                with torch.no_grad():                                       # every feeding's pictures of the newest tick, before the net learns from it
                    pf, pm = pair(nf), pair(nm) * 2.0 - 1.0
                    for j, fd in enumerate(feeds + others):
                        acc["frame_" + fd] += float(((to_u8(pf[j]).double() - ft[0].double()) ** 2).sum())
                        acc["move_" + fd] += float((((pm[j] - mt[0]) * 255.0).double() ** 2).sum())
                    acc["still"] += float(((mt[0] * 255.0).double() ** 2).sum())   # an empty movement image's error
                    if tick > 1:
                        acc["copy"] += float(((frames[tick - 2].double() - real) ** 2).sum())
                        acc["mean"] += float((((total / (tick - 1)).round() - real) ** 2).sum())
                acc["n"] += 1
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                acc["loss"] += float(loss.detach())
            total = real if total is None else total + real
            acc["ticks"] += 1
            if tick % log_every == 0 or tick == steps:
                n = max(1, acc["n"])
                row = dict(step=tick, time=time.time() - t0, loss=acc["loss"] / n, mean=acc["mean"] / n, copy=acc["copy"] / n, still=acc["still"] / n,
                           **{k: acc[k] / n for k in zero if k.startswith(("frame_", "move_"))})
                log.write(json.dumps(row) + "\n"), log.flush()
                rms = lambda v: (v / float(S * S)) ** 0.5   # noqa: E731
                print("tick %7d  %6.1f tps  the frame: %s; the mean frame %.1f, the frame before %.1f   the movement image: %s; an empty one %.1f  (rms a pixel, grey levels)" % (
                    tick, tick / (time.time() - t0), ", ".join("%s %.1f" % (fd, rms(row["frame_" + fd])) for fd in FEEDS), rms(row["mean"]), rms(row["copy"]),
                    ", ".join("%s %.1f" % (fd, rms(row["move_" + fd])) for fd in FEEDS), rms(row["still"])), flush=True)
                acc = dict(zero)
            if tick % save_every == 0:
                save(model, os.path.join(out, "ckpt_%08d.pt" % tick))
    save(model, os.path.join(out, "ckpt_final.pt"))
    return model


# ------------------------------------------------------------------------------------------------- the restoring, measured
def centres(exam, e, t):
    """The things of an exam at ticks (e [M], t [M]) as their movement images are read: centre [n, M, 2] (px, where
    the thing is drawn), reach [n, M] (px: the image is read this far round the centre), size [n, M] (px: how far the
    thing itself reaches from its centre), ok [n, M] and kinds [n]."""
    pos, ok, kinds = exam.positions(np.asarray(e), np.asarray(t))
    c = exam.cfg
    if exam.kind == "watch":
        rad = exam.rad[np.asarray(e)].T                                    # [n, M]
        return pos, rad + PART_MARGIN, rad, ok, kinds
    M = pos.shape[1]
    ball = np.rint(pos[0]) + c.ball / 2.0                                  # the court draws at whole pixels
    pad = np.stack([np.rint(pos[1][:, 0]) + c.paddle_w / 2.0, np.full(M, c.paddle_y + c.paddle_h / 2.0)], 1)
    size = np.stack([np.full(M, c.ball / 2.0), np.full(M, c.paddle_w / 2.0)])
    return np.stack([ball, pad]), size + PART_MARGIN + np.array([[0.0], [c.paddle_speed * 2.0]]), size, ok, kinds


def painted(exam, th, place):
    """The pixels a thing (a dict of Exam.things) covers when it is at `place` [M, 2], by the world's own drawing, and
    inside [M]: it is whole inside the world there (a disc on its torus always is)."""
    from world.circle_world import wrap_delta
    S, c, M = exam.S, exam.cfg, len(place)
    if exam.kind == "watch":
        px = np.arange(S, dtype=np.float64) + 0.5
        dx = wrap_delta(px[None, None, :], place[:, 0, None, None], float(S))
        dy = wrap_delta(px[None, :, None], place[:, 1, None, None], float(S))
        return dx * dx + dy * dy <= (th["rad"] ** 2)[:, None, None], np.ones(M, bool)
    col, row = np.arange(S)[None, None, :], np.arange(S)[None, :, None]
    x = np.rint(place[:, 0]).astype(int)[:, None, None]
    if th["kind"] == "paddle":
        shape = (row >= c.paddle_y) & (row < c.paddle_y + c.paddle_h) & (col >= x) & (col < x + c.paddle_w)
        return shape, (x[:, 0, 0] >= c.wall) & (x[:, 0, 0] + c.paddle_w <= S - c.wall)
    y = np.rint(place[:, 1]).astype(int)[:, None, None]
    shape = (row >= y) & (row < y + c.ball) & (col >= x) & (col < x + c.ball)
    return shape, (x[:, 0, 0] >= c.wall) & (x[:, 0, 0] + c.ball <= S - c.wall) & (y[:, 0, 0] >= c.wall) & (y[:, 0, 0] + c.ball <= S)   # a missed ball goes on under the paddle


def other_ways(exam, moves, e, s, t, fade, sign=1.0, far=FAR, near=PAST):
    """For every thing of the exam, the movement image of ticks (e [M], t [M]) had that thing come the other way round:
    its whole path turned half round about its place at tick s [M], the tick whose frame the net is given (s = t: the
    same tick's image; s = t - 1: the next tick's, where the thing's step into tick t is turned too). In every frame
    from tick t - far to tick t but tick s's own, the thing is painted at twice its place at tick s less its place
    then, on the real frame without it; everything else is as it was (in the court the ball lies over the paddle, as
    the world draws them). sign -1 puts it where it was: the true image again (a test of the painting, the weights and
    the ticks). M(t) = I(t) - A(t-1) and A(t-1) = sum over k of (1 - fade) x fade^(k-1) x I(t-k), so the image
    changes by each changed frame's share (the frames before `far` count fade^far, a thousandth). A place outside the
    world (the court's walls) is left empty. Returns the images [n things, M, S, S] (float32) and inside [n, M]: the
    other places of the last `near` ticks, and of tick t, are all inside the world."""
    from world.circle_world import wrap_delta
    e, s, t = np.asarray(e), np.asarray(s), np.asarray(t)
    given = exam.things(e, s)
    out = np.repeat(moves[e, t].astype(np.float32)[None], len(given), 0)
    inside = np.ones((len(given), len(e)), bool)
    for k in range(0, far + 1):
        u = t - k
        turned = (u != s)[:, None, None]                                    # tick s's own frame stays as it is
        if not turned.any():
            continue
        weight = -1.0 if k == 0 else (1.0 - fade) * fade ** (k - 1)         # tick t's frame is the image's own; the others fade
        real = exam.frames[e, u].astype(np.float32)
        ths = exam.things(e, u)
        for j, th in enumerate(ths):
            here = given[j]["pos"]
            back = wrap_delta(here, th["pos"], float(exam.S)) if exam.kind == "watch" else here - th["pos"]
            shape, ok = painted(exam, th, here + sign * back)
            was = th["ok"]                                                  # it was there, whole
            without = th["B"].astype(np.float32)
            other = np.where(shape & th["paintable"], np.float32(th["paint"]), without)
            if th["kind"] == "paddle":                                      # the world draws the ball over the paddle
                other = np.where(ths[0]["shape"], np.float32(ths[0]["paint"]), other)
            other = np.where((was & ok)[:, None, None], other, np.where(was[:, None, None], without, real))
            out[j] += np.float32(weight / 255.0) * np.where(turned, real - other, np.float32(0.0))
            if k <= near:
                inside[j] &= ~was | ok | ~turned[:, 0, 0]
    return out, inside


def two_ways(true, other, got, centre, reach, torus):
    """What a painted movement image holds of a thing's true one and of the one it would have had coming the other way
    round (other_ways):
    the sums, over the pixels within `reach` [n] px of the thing's centre [n, 2] (a pixel's middle is at its index +
    .5), of the products true x true (tt), true x other (to), other x other (oo), got x true (gt), got x other (go);
    [n] each. shares() makes of them the two numbers a and b of the nearest a x true + b x other."""
    true, other, got = (np.asarray(v, np.float64) for v in (true, other, got))
    S = true.shape[-1]
    px = np.arange(S) + 0.5
    dx, dy = px[None] - np.asarray(centre)[:, 0, None], px[None] - np.asarray(centre)[:, 1, None]
    if torus:
        dx, dy = (dx + S / 2.0) % S - S / 2.0, (dy + S / 2.0) % S - S / 2.0
    mask = dx[:, None, :] ** 2 + dy[:, :, None] ** 2 <= np.asarray(reach, np.float64)[:, None, None] ** 2
    s = lambda u, v: (u * v * mask).sum((1, 2))   # noqa: E731
    return dict(tt=s(true, true), to=s(true, other), oo=s(other, other), gt=s(got, true), go=s(got, other))


def shares(sums):
    """From two_ways' sums, added over the things read: the painted images as the nearest a x (the true image) + b x
    (the other way's), by least squares. Returns true (a), other (b), way (a - b: 1 the right way, 0 no way or both
    alike, -1 the wrong way), where (a + b: 1 if what the two ways share is there) and alike (the two images' cosine:
    the nearer 1, the less an image tells the way). The truth: 1, 0; the other way's image: 0, 1; half of each: .5,
    .5; an empty image: 0, 0."""
    tt, to, oo, gt, go = (float(np.sum(sums[k])) for k in ("tt", "to", "oo", "gt", "go"))
    det = tt * oo - to * to
    if not tt > 0 or not oo > 0 or det <= 1e-9 * tt * oo:
        return dict(true=float("nan"), other=float("nan"), way=float("nan"), where=float("nan"), alike=float("nan"))
    a, b = (gt * oo - go * to) / det, (go * tt - gt * to) / det
    return dict(true=a, other=b, way=a - b, where=a + b, alike=to / (tt * oo) ** 0.5)


def restore(model, exam, every=5, chunk=256, device=None, keep=None):
    """The X net's restoring on an exam's ticks, for every feeding and both decodings. Returns the summary and the
    arrays it was counted from. The ticks: every `every`-th from the exam's first start on, of every copy. keep: a
    folder in which the other ways' images of this exam are kept (they are the exam's, not the model's, and take most
    of a scoring's time): made once, read by every later scoring of the same exam, fading and ticks."""
    import wm_measures as W
    device = device or next(model.parameters()).device
    ahead, torus = model.ahead, exam.kind == "watch"
    moves = moves_of(exam.frames, model.fade)
    s = np.arange(exam.first, exam.T - 2 - ahead, int(every))
    e, s = np.repeat(np.arange(exam.E), len(s)), np.tile(s, exam.E)
    t = s + ahead                                                          # the tick whose pictures are painted
    n = len(e)
    F_in, M_in, F_t, M_t = exam.frames[e, s], moves[e, s], exam.frames[e, t], moves[e, t]
    # what is known of the things, for scoring only
    def whole(tick):                                                       # the thing is there to read, whole (the reader's own word)
        out = None
        for i in range(0, n, 1024):
            ths = exam.things(e[i:i + 1024], tick[i:i + 1024])
            out = np.zeros((len(ths), n), bool) if out is None else out
            for j, th in enumerate(ths):
                out[j, i:i + 1024] = th["ok"]
        return out

    def gone(tick):                                                        # the way gone in the ticks before, step by step, and the ticks stood
        way, later, stood, moving = 0.0, exam.positions(e, tick)[0], 0, False
        for b in range(1, FAR + 1):
            earlier = exam.positions(e, tick - b)[0]
            d = W.wrap_delta(later, earlier, float(exam.S)) if torus else later - earlier
            step = np.hypot(d[..., 0], d[..., 1])
            if b <= REST_TICKS:
                way = way + step
            moving = moving | (step > 1e-6)
            stood, later = stood + ~moving, earlier
        return way, stood

    cen, reach, size, _, kinds = centres(exam, e, s)                       # about the thing's place in the frame given
    ok, ok_s = whole(t), whole(s)
    way_t, stood = gone(t)
    rest = way_t < REST_PX                                                 # [n things, n]: it has stood still (the painted tick)
    rest_s = rest if not ahead else gone(s)[0] < REST_PX
    alone = np.ones_like(ok)
    for j in range(len(kinds)):                                            # nothing else within the reach of its movement image
        for k in range(len(kinds)):
            if k != j:
                dd = W.wrap_delta(cen[j], cen[k], float(exam.S)) if torus else cen[j] - cen[k]
                alone[j] &= ~(ok_s[k] & (np.hypot(dd[..., 0], dd[..., 1]) < reach[j] + size[k]))
    read = ok & ok_s & ~rest_s & alone                                     # the things whose movement image is read for its way
    kept = None
    if keep:
        import hashlib
        name = hashlib.sha1(json.dumps([sorted(exam.env.items()), exam.seed, exam.skip, exam.E, exam.T, exam.first, model.fade, int(every), ahead,
                                        MEASURE, PAST, FAR, PART_MARGIN, REST_TICKS, REST_PX], default=str).encode()).hexdigest()[:16]
        kept = os.path.join(keep, "other_ways_%s_%d_m%d_a%d_%s.npz" % (exam.kind, exam.seed, MEASURE, ahead, name))
    if kept and os.path.exists(kept):
        z = np.load(kept)
        read, others = z["read"], [z["other_%d" % j] for j in range(len(kinds))]
    else:
        others = [np.zeros((0,) + M_t.shape[1:], np.float32)] * len(kinds)  # per thing: the image had it come the other way round
        for i in range(0, n, 512):
            img, inside = other_ways(exam, moves, e[i:i + 512], s[i:i + 512], t[i:i + 512], model.fade)
            read[:, i:i + 512] &= inside                                   # the other way would have led through a wall: not read
            others = [np.concatenate([others[j], img[j][read[j, i:i + 512]]]) for j in range(len(kinds))]
        if kept:
            os.makedirs(keep, exist_ok=True)
            tmp = "%s.%d.tmp.npz" % (kept, os.getpid())
            np.savez(tmp, read=read, **{"other_%d" % j: o for j, o in enumerate(others)})
            os.replace(tmp, kept)                                          # in one step: another scoring never meets half a file

    def reader(pf):                                                        # the project's reader on painted frames of tick t
        dist, found = np.full(ok.shape, np.nan), np.zeros(ok.shape, bool)
        for i in range(0, n, 1024):
            for j, th in enumerate(exam.things(e[i:i + 1024], t[i:i + 1024])):
                sh, gain = W.locate(pf[i:i + 1024], th)
                dist[j, i:i + 1024] = np.where(th["ok"], np.hypot(sh[:, 0], sh[:, 1]), np.nan)
                found[j, i:i + 1024] = th["ok"] & (gain > 0)
        return dist, found

    def by_kind(dist, found):
        held, out = found & (np.nan_to_num(dist, nan=1e9) <= W.HOLD), {}
        for kind in dict.fromkeys(kinds):
            js = [j for j, x in enumerate(kinds) if x == kind]
            o, h, f_, r = (np.concatenate([x[j] for j in js]) for x in (ok, held, found, rest))
            share = lambda sel, hit: float(hit[sel].mean()) if sel.any() else float("nan")   # noqa: E731
            out[kind] = dict(n=int(o.sum()), held=share(o, h), lost=share(o, ~f_),
                             n_still=int((o & r).sum()), held_still=share(o & r, h), n_moving=int((o & ~r).sum()), held_moving=share(o & ~r, h))
        return out

    def ways(pm):
        parts = [two_ways(M_t[read[j]], others[j], pm[read[j]], cen[j][read[j]], reach[j][read[j]], torus) for j in range(len(kinds))]
        out = {}
        for kind in dict.fromkeys(kinds):
            js = [j for j, x in enumerate(kinds) if x == kind]
            out[kind] = dict(n=int(sum(read[j].sum() for j in js)),
                             **shares({key: sum(parts[j][key].sum() for j in js) for key in ("tt", "to", "oo", "gt", "go")}))
        return out, parts

    mean = np.broadcast_to(exam.mean, F_t.shape)
    floor_f, floor_c, floor_m = W.sq(mean, F_t), W.sq(exam.frames[e, t - 1], F_t), W.sq(M_t * 255.0, 0.0 * M_t)
    floors = dict(frame=dict(mean_rmse=W.rmse(floor_f, F_t.size), copy_rmse=W.rmse(floor_c, F_t.size)), move=dict(empty_rmse=W.rmse(floor_m, M_t.size)))
    if ahead:   # what a net that predicts nothing gives: the frame given read as the next frame, the movement image given as the next
        floors["given"] = dict(things=by_kind(*reader(F_in)), parts=ways(M_in)[0],
                               move=dict(skill=float(W.skill(W.sq(M_in * 255.0, M_t * 255.0), floor_m))))
    res = dict(ticks=int(n), every=int(every), ahead=ahead, fade=model.fade, measure=MEASURE, kinds=list(dict.fromkeys(kinds)), floors=floors)
    arrays = dict(e=e, s=s, ok=ok, rest=rest, read=read, stood=np.minimum(stood, 127).astype(np.int8), kinds=np.array(kinds),
                  place=exam.positions(e, t)[0].astype(np.float32), floor_frame=floor_f, floor_copy=floor_c, floor_move=floor_m)
    for feed in FEEDS:
        res[feed] = {}
        for decode in ("pair", "mean"):
            pf, pm = np.zeros(F_t.shape, np.uint8), np.zeros(M_t.shape, np.float32)
            for i in range(0, n, chunk):
                a = torch.from_numpy(F_in[i:i + chunk]).to(device).float() / 255.0
                b = torch.from_numpy(M_in[i:i + chunk]).to(device)
                f, m = model.pictures(a, b, feed, decode)
                pf[i:i + chunk], pm[i:i + chunk] = to_u8(f).cpu().numpy(), m.float().cpu().numpy()
            ef, em = W.sq(pf, F_t), W.sq(pm * 255.0, M_t * 255.0)
            fr = dict(skill=float(W.skill(ef, floor_f)), rmse=W.rmse(ef, F_t.size))
            if ahead:
                fr["skill_copy"] = float(W.skill(ef, floor_c))
            mv = dict(skill=float(W.skill(em, floor_m)), rmse=W.rmse(em, M_t.size))
            dist, found = reader(pf)
            two, parts = ways(pm)
            res[feed][decode] = dict(frame=fr, things=by_kind(dist, found), move=mv, parts=two)
            key = "%s_%s_" % (feed, decode)
            arrays.update({key + "frame_err": ef, key + "move_err": em, key + "dist": dist, key + "found": found})
            for j in range(len(kinds)):
                for name in ("tt", "to", "oo", "gt", "go"):
                    arrays["%s%s_%d" % (key, name, j)] = parts[j][name]
    return res, arrays


def score(run, step=None, which="work", exam_seed=None, every=5, out_dir=None, name=None, device=None, exam=None, keep=None, lived_from=None):
    """The restoring of one checkpoint on one exam: RUN/wm/step_<N>_restore_<name>.json and .npz. which "work" (the
    exam's working set, or the worlds of exam_seed), "home" (the life's own world after its end) or "lived" (the
    life's own world over the last ticks it has lived: what the weights know by heart; only for the life's last
    weights; lived_from K: the stretch of the life that begins after its tick K, in a file named lived<K>). step None:
    the life's last weights. keep: see restore."""
    import wm_measures as W
    if (exam_seed and int(exam_seed) == W.FINAL_SEED) or (exam is not None and exam.seed == W.FINAL_SEED):
        raise ValueError("the exam's final set stays unopened")
    if exam_seed and which != "work":
        raise ValueError("another seed's worlds are an exam of their own: not with --set home")
    if which not in ("work", "home", "lived"):
        raise ValueError("a set is work, home or lived")
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    info = json.load(open(os.path.join(run, "info.json")))
    at = int(step if step is not None else info["config"]["online"]["steps"])
    if which == "lived" and at != int(info["config"]["online"]["steps"]):
        raise ValueError("the ticks a life has lived are read with its last weights (an earlier checkpoint has not lived them all)")
    t0 = time.time()
    if exam is None:
        env = info["config"]["env"]
        if which == "home":
            exam = W.Exam(env, seed=info["seed"], copies=1, skip=W.home_skip(info))
        elif which == "lived":   # the last ticks the life has lived (the exam's last tick is the life's last), or a stretch from tick lived_from + 1 on
            skip = int(info["config"]["online"]["steps"]) - W.TICKS if lived_from is None else int(lived_from)
            if not 0 <= skip <= int(info["config"]["online"]["steps"]) - W.TICKS:
                raise ValueError("a stretch of the life's own ticks must lie inside the life")
            W.not_renewed(env, "x_net.py score --set lived")
            exam = W.Exam(env, seed=info["seed"], copies=1, skip=skip)
            name = name or ("lived" if lived_from is None else "lived%d" % skip)
        else:
            exam = W.Exam(env, seed=int(exam_seed) if exam_seed else W.WORK_SEED)
    model = load(os.path.join(run, "ckpt_final.pt" if step is None else "ckpt_%08d.pt" % step), device)
    res, arrays = restore(model, exam, every, device=device, keep=keep)
    res.update(run=os.path.basename(run.rstrip("/")), seed=info["seed"], step=at, set=which, exam_seed=exam.seed, world=exam.kind,
               params=n_params(model), feeds=list(model.cfg["feeds"]), device=str(device), seconds=round(time.time() - t0, 1))
    out_dir = out_dir or os.path.join(run, "wm")
    os.makedirs(out_dir, exist_ok=True)
    base = os.path.join(out_dir, "step_%08d_restore_%s" % (at, name or (which if not exam_seed else "exam%d" % int(exam_seed))))
    np.savez_compressed(base + ".npz", **arrays)
    with open(base + ".json.tmp", "w") as f:
        json.dump(res, f)
    os.replace(base + ".json.tmp", base + ".json")
    return res


# ------------------------------------------------------------------------------------------------- the dream (ahead 1)
class Watcher:
    """A net that paints the next tick (ahead 1) as wm_measures reads a model: reset(n), observe(frame, body, move),
    dream(H). observe carries the pair (frame, movement image) as the life makes it. In a dream the painted frame
    joins and the next movement image is computed from it (vm-00150: a painted one is not fed back); feed says which of
    the two the net is given. A dream leaves what is carried as it is. The body is not predicted."""
    name, S, temp, dice, peak = "xnet", 1, None, 0, False

    def __init__(self, run, step=None, device=None, decode="pair", feed="both"):
        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        if decode not in ("pair", "mean") or feed not in FEEDS:
            raise ValueError("a dream is decoded pair or mean, and fed both, frame or move")
        self.model = load(os.path.join(run, "ckpt_final.pt" if step is None else "ckpt_%08d.pt" % step), device)
        if not self.model.ahead:
            raise ValueError("a net that paints the same tick has no dream: the dream is for --ahead 1")
        self.decode, self.feed, self.device, self.params = decode, feed, str(device), n_params(self.model)
        self.passes, self.unsettled = [], 0

    def reset(self, n):
        self.f = self.m = self.body = None

    def observe(self, frame, body, move):
        f = torch.from_numpy(np.ascontiguousarray(frame, dtype=np.uint8)).to(self.device).float() / 255.0
        self.m = trail(self.f, self.m, f, self.model.fade, first=self.f is None)
        self.f, self.body = f, np.asarray(body, np.float32)

    def dream(self, H, moves=None, frames=True):
        self.passes.append(1.0)
        b = np.repeat(self.body[:, None], H, 1)
        if not frames:
            return None, b
        f, m = self.f, self.m
        out = torch.zeros((f.shape[0], H) + f.shape[1:], dtype=torch.uint8, device=f.device)
        for h in range(H):
            v = self.model.pictures(f, m, self.feed, self.decode)[0]
            out[:, h] = to_u8(v)
            nxt = v.float() if self.decode == "mean" else out[:, h].float() / 255.0
            f, m = nxt, trail(f, m, nxt, self.model.fade)
        return out.cpu().numpy(), b

    def close(self):
        pass


def dream_score(run, step=None, which="work", parts=("regular", "drift"), feed="both", decode="pair", out_dir=None, name=None, device=None,
                home_starts=None, horizon=None, exam=None):
    """wm_measures' numbers of the dream (a net with ahead 1) in the token model's files; a feeding other than both is
    kept under a name of its own."""
    import wm_measures as W
    if which not in ("work", "home") or (exam is not None and exam.seed == W.FINAL_SEED):
        raise ValueError("a dream is scored on the working set or the life's own world; the final set stays unopened")
    info = json.load(open(os.path.join(run, "info.json")))
    at = int(step if step is not None else info["config"]["online"]["steps"])
    name = name or (None if feed == "both" else "%s_%s" % (which, feed))
    return W.score(run, at, decode, which, tuple(parts), model=Watcher(run, step, device, decode, feed), out_dir=out_dir, name=name,
                   home_starts=home_starts if which == "home" else None, exam=exam, **(dict(H=int(horizon)) if horizon else {}))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("life")
    p.add_argument("--config", required=True)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("-o", "--out", required=True)
    p.add_argument("--steps", type=int, default=60000)
    p.add_argument("--save_every", type=int, default=5000, help="a numbered checkpoint every so many ticks")
    p.add_argument("--device")
    p.add_argument("--compiled", choices=("default", "reduce-overhead"), help="the learning step's passes compiled by PyTorch (faster on a card)")
    p.add_argument("--set", action="append", default=[], metavar="env.KEY=VALUE", help="a setting of the config's world (env.slow=4)")
    for k, v in DEFAULT.items():
        if k == "feeds":
            p.add_argument("--feeds", nargs="+", choices=FEEDS, default=list(FEEDS))
        elif k == "pad":
            p.add_argument("--pad", choices=("circular", "zeros"))
        elif k != "size":
            p.add_argument("--" + k, type=type(v), default=v)
    p = sub.add_parser("score")
    p.add_argument("run")
    p.add_argument("--step", type=int)
    p.add_argument("--set", default="work", choices=("work", "home", "lived"))
    p.add_argument("--exam-seed", type=int, help="the worlds of another seed than the working set's (a spare: 3001, 3002, 3003)")
    p.add_argument("--every", type=int, default=5)
    p.add_argument("--keep", help="a folder (on a local disk) where the exam's other-way images are kept between scorings")
    p.add_argument("--lived-from", type=int, help="with --set lived: the stretch of the life that begins after this tick (the exam's 2,300 ticks from there)")
    p.add_argument("--out")
    p.add_argument("--name")
    p.add_argument("--device")
    p = sub.add_parser("dream")
    p.add_argument("run")
    p.add_argument("--step", type=int)
    p.add_argument("--set", default="work", choices=("work", "home"))
    p.add_argument("--parts", nargs="+", default=["regular", "drift"])
    p.add_argument("--feed", default="both", choices=FEEDS)
    p.add_argument("--decode", default="pair", choices=("pair", "mean"))
    p.add_argument("--home-starts", type=int)
    p.add_argument("--horizon", type=int)
    p.add_argument("--out")
    p.add_argument("--name")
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
        life(a.config, a.seed, a.out, a.steps, a.device, save_every=a.save_every, env_set=env_set, compiled=a.compiled, **cfg)
    elif a.cmd == "score":
        r = score(a.run, a.step, a.set, a.exam_seed, a.every, a.out, a.name, a.device, keep=a.keep, lived_from=a.lived_from)
        for feed in FEEDS:
            q = r[feed]["pair"]
            print("%-5s  the frame: skill %.3f, held %s   the movement image: skill %.3f, %s" % (
                feed, q["frame"]["skill"], ", ".join("%s %.3f" % (k, v["held"]) for k, v in q["things"].items()), q["move"]["skill"],
                ", ".join("%s where %.3f which way %.3f" % (k, v["where"], v["way"]) for k, v in q["parts"].items())))
    else:
        r = dream_score(a.run, a.step, a.set, a.parts, a.feed, a.decode, a.out, a.name, a.device, a.home_starts, a.horizon)
        print("next-frame skill %.3f" % r["regular"]["next"]["skill"] if "regular" in r else "", r.get("seconds"))


if __name__ == "__main__":
    main()
