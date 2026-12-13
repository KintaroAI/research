"""Task 00165: a state carried between ticks (ARCHITECTURE.md section 16, stage A).

The owner, 2026-12-12, to my proposal after two documents on a shared recurrent context: "proceed with one experiment
you suggested to do". The X net of task 00164 with its shared layer carried from tick to tick: it is given the frame
only, and paints the next frame and the next movement image.

A PyTorch model beside the universal one (the pieces of x_net.py and dream_cnn.py are used):

  the eye          x_net's CNN, the picture down to cells x cells places. For each of its `frames` ticks (1, or the last
                   8) it is given two pictures: the frame with the hidden pixels at 0, and which pixels are seen (1) and
                   which hidden (0). A hidden pixel is marked, never guessed.
  the state        cells x cells places of `code` numbers in -1 .. 1. At every tick each place takes a gated step from its
                   neighbourhood: one convolution and one block on [the eye's output, the state before] give a proposal
                   (tanh) and a gate g (0 .. 1) for every number; state = (1 - g) x the state before + g x the proposal.
                   carry 1: the state before is the state of the tick before. carry 0: it is empty (zeros) at every tick:
                   the same net and parameters with nothing carried.
  two hands        x_net's, from the state alone: the chances of the next frame's grey bins and of the next movement
                   image's bins (vm-00150's trail of the whole real frames: a teacher, never an input).
  the hiding       in the eye, not in the world: a band of columns of the input is hidden (or all of it), and the frame
                   to paint is the whole next frame. A life's hidings come from its seed alone (hidings()); every tick's
                   band is stored, and a stored tick is given the band it had.
  learning         one AdamW step a tick on `batch` stretches of `length` consecutive ticks, the newest and the others
                   drawn from all the life so far, each run from an empty state; the loss is the mean over all their ticks
                   of the next frame's two-hot cross-entropy and move_w x the next movement image's, and its gradient goes
                   back through the state along the stretch.
  the life's own   a state that is never reset is carried through the whole life with the weights as they are; from it the
  picture          next frame is painted before the net learns from it (pred_err beside pred_copy and pred_mean).

  life     --config configs/W1_discs.json --seed 1 -o OUT [--steps 60000] [--frames 1] [--carry 1] [--hide 0.0625]
           [--batch 4] [--length 32] [--every 1] [--save_every 5000] [--compiled reduce-overhead]
  twins    RUN [--step N] [--exam-seed 3001] [--controls] [--feed] [--after 33 --ticks 8 16 24 32] [--modes all]
           [--given 4]   matched pairs with a hidden disc (twins.py): RUN/wm/step_<N>_twins_<set>.json and .npz
  dream    RUN [--step N] [--how fed|state] [--parts regular drift]   wm_measures' numbers of the dream through the
           adapter Carrier: the painted frame fed back as the next input (fed), or the input hidden and no picture fed
           back (state: the dream runs in the state alone)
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
from x_net import Eye, Hand, trail  # noqa: E402

DEFAULT = dict(size=64, width=32, cells=8, code=32, bins=32, lr=3e-4, fade=0.8, frames=1, carry=1, hide=0.0625, batch=4, length=32,
               every=1, move_w=1.0, clip=1.0, pad=None)
HIDE_TICKS, BAND, ALL = (1, 24), (12, 56), 0.25   # a hiding: its ticks, a band's width in px, the chance that it is the whole input


class Cell(nn.Module):
    """The state's step: from the eye's output e [B, n, G, G] and the state before h [B, C, G, G] (-1 .. 1) the state
    after. A proposal and a gate for every number, from the place's neighbourhood in both."""

    def __init__(self, n, code, pad):
        super().__init__()
        self.inp = nn.Conv2d(n + code, n, 3, padding=1, padding_mode=pad)
        self.mix, self.norm, self.out = Res(n, pad), nn.GroupNorm(min(8, n), n), nn.Conv2d(n, 2 * code, 1)

    def forward(self, e, h):
        c, g = self.out(F.gelu(self.norm(self.mix(self.inp(torch.cat([e, h], 1)))))).chunk(2, 1)
        g = torch.sigmoid(g)
        return (1.0 - g) * h + g * torch.tanh(c)


class Model(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = c = dict(DEFAULT, **cfg)
        c["pad"] = c["pad"] or "circular"
        self.S, self.G, self.C, self.B = int(c["size"]), int(c["cells"]), int(c["code"]), int(c["bins"])
        self.MB = self.B + 1 + self.B % 2                                 # the movement image's bins: an odd number, 0 at a bin's centre
        self.fade, self.K, self.carry = float(c["fade"]), int(c["frames"]), bool(int(c["carry"]))
        downs = int(round(np.log2(self.S / self.G)))
        if self.G * 2 ** downs != self.S or downs < 1:
            raise ValueError("the frame's size must be the state's cells times a power of two (2 or more)")
        w = int(c["width"])
        self.eye = Eye(w, downs, c["pad"], inp=2 * self.K)
        self.cell = Cell(self.eye.out, self.C, c["pad"])
        self.hand_f, self.hand_m = Hand(self.C, w, downs, self.B, c["pad"]), Hand(self.C, w, downs, self.MB, c["pad"])

    def run(self, frames, seen, carried=None):
        """A stretch of ticks: frames [B, L, S, S] (0 .. 1) and the pixels seen [B, L, S, S] (1 seen, 0 hidden) to the
        state after every tick [B, L, C, G, G] and what is carried on: (the last state, the last frames - 1 pictures
        as the eye was given them). carried None: an empty state and an empty window (nothing seen yet). With carry 0
        the state before every tick is empty; a window (frames above 1) is carried all the same."""
        B, L = frames.shape[:2]
        S, G, K = self.S, self.G, self.K
        h, past = carried if carried is not None else (None, None)
        h = frames.new_zeros((B, self.C, G, G)) if h is None else h
        seen = seen.to(frames.dtype)
        x = torch.stack([frames * seen, seen], 2)                                   # [B, L, 2, S, S]: a hidden pixel is 0, and said to be hidden
        if K > 1:
            p = torch.cat([x.new_zeros((B, K - 1, 2, S, S)) if past is None else past, x], 1)
            x = torch.cat([p[:, k:k + L] for k in range(K)], 2)                     # [B, L, 2K, S, S]: the last K ticks' pictures, the oldest first
            past = p[:, L:]
        e = self.eye(x.reshape(B * L, 2 * K, S, S)).reshape(B, L, -1, G, G)
        out = []
        for t in range(L):
            h = self.cell(e[:, t], h if self.carry else torch.zeros_like(h))
            out.append(h)
        return torch.stack(out, 1), (h, past)

    def paint(self, states):
        """From states [M, C, G, G] alone: the chances of the next frame's bins [M, bins, S, S] and of the next movement
        image's [M, MB, S, S]."""
        return self.hand_f(states), self.hand_m(states)

    @torch.no_grad()
    def pictures(self, states, decode="pair"):
        """The painted next frame (0 .. 1) and next movement image (-1 .. 1), [M, S, S] each."""
        fl, ml = self.paint(states)
        dec = expected if decode == "mean" else pair
        return dec(fl), dec(ml) * 2.0 - 1.0


def losses(model, frames, seen, next_frames, next_moves):
    """The two losses of stretches run from an empty state: the next frame's (next_frames [B, L, S, S] u8: the whole real
    frames of the ticks after) and the next movement image's (next_moves [B, L, S, S], -1 .. 1), each the mean over all
    ticks of all stretches."""
    S = model.S
    hs, _ = model.run(frames, seen)
    fl, ml = model.paint(hs.reshape(-1, model.C, model.G, model.G))
    return (two_hot_loss(fl, next_frames.reshape(-1, S, S)).mean(),
            two_hot_values_loss(ml, ((next_moves + 1.0) / 2.0).reshape(-1, S, S)).mean())


def hidings(seed, ticks, chance, size):
    """A life's hidings, from its seed alone: x0 [ticks] and width [ticks] (int16; place i holds tick i + 1; width 0:
    nothing hidden, `size`: the whole input). While none is on, one begins at a tick with chance `chance`; it lasts
    HIDE_TICKS ticks (uniform), and its band is the whole input with chance ALL, else BAND px wide (uniform) from a
    column drawn uniformly on the torus."""
    rng = np.random.default_rng([165, int(seed)])
    x0, width = np.zeros(ticks, np.int16), np.zeros(ticks, np.int16)
    t = 0
    while t < ticks and chance > 0:
        if rng.random() < chance:
            n = int(rng.integers(HIDE_TICKS[0], HIDE_TICKS[1] + 1))
            w = int(size) if rng.random() < ALL else int(rng.integers(BAND[0], BAND[1] + 1))
            x0[t:t + n], width[t:t + n] = int(rng.integers(0, size)), w
            t += n
        else:
            t += 1
    return x0, width


def seen_of(x0, width, S):
    """The pixels seen [..., S, S] (float 0 / 1) under bands: a column c is hidden if (c - x0) mod S < width."""
    col = torch.arange(S, device=x0.device)
    hidden = torch.remainder(col - x0.long()[..., None], S) < width.long()[..., None]
    return (~hidden)[..., None, :].expand(*hidden.shape[:-1], S, S).float()


def save(model, path):
    torch.save(dict(cfg=model.cfg, state=model.state_dict()), path)


def load(path, device="cpu"):
    d = torch.load(path, map_location=device)
    m = Model(d["cfg"]).to(device)
    m.load_state_dict(d["state"])
    return m.eval()


def check(mc, steps, save_every):
    """A setting that would do nothing or cannot be is refused, so that no life is recorded with one it did not have."""
    if int(mc["frames"]) < 1 or int(mc["carry"]) not in (0, 1):
        raise ValueError("--frames: 1 or more ticks in the eye; --carry: 1 (the state is carried) or 0 (it is empty at every tick)")
    if not 0.0 <= float(mc["hide"]) < 1.0:
        raise ValueError("--hide: the chance a tick that a hiding begins, 0 (never) to below 1")
    if not 0.0 <= float(mc["fade"]) < 1.0:
        raise ValueError("--fade: 0 (the difference of two frames) or a trail's fading, above 0 and below 1")
    if int(mc["batch"]) < 1 or int(mc["length"]) < 2 or int(mc["every"]) < 1 or float(mc["move_w"]) <= 0 or float(mc["clip"]) <= 0:
        raise ValueError("a batch of 1 stretch or more, stretches of 2 ticks or more, a step every 1 or more ticks, weights and a clip above 0")
    if int(mc["code"]) < 1 or int(mc["width"]) < 1:
        raise ValueError("a state and a width of 1 number or more")
    if int(steps) < int(mc["length"]) + 2 or int(save_every) < 1:
        raise ValueError("a life longer than a stretch, a numbered checkpoint every 1 or more ticks")


def life(config, seed, out, steps=60000, device=None, log_every=1000, save_every=5000, env_set=None, compiled=None, **cfg):
    """One watching life. Returns the model. compiled: the learning step's passes compiled by PyTorch."""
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
    S, L, B, every, move_w, clip = model.S, int(mc["length"]), int(mc["batch"]), int(mc["every"]), float(mc["move_w"]), float(mc["clip"])
    opt = torch.optim.AdamW(model.parameters(), mc["lr"], weight_decay=0.0, fused=str(device).startswith("cuda"))
    gen = torch.Generator().manual_seed(int(seed))                         # the draws from the life so far
    hx, hw = (torch.from_numpy(v).to(device) for v in hidings(seed, steps, float(mc["hide"]), S))
    span = torch.arange(L, device=device)

    def passes(fi, si, ft, mt):
        lf, lm = losses(model, fi, si, ft, mt)
        return lf + move_w * lm

    run = torch.compile(passes, mode=compiled) if compiled else passes
    os.makedirs(out, exist_ok=True)
    info = dict(seed=seed, kind="state", params=n_params(model), compiled=compiled, torch=str(torch.__version__),
                config=dict(env=c["env"], model=dict(mc, img=S), online=dict(steps=steps, batch=B, length=L, every=every, watch=1), ppo=dict(lr=mc["lr"])))
    json.dump(info, open(os.path.join(out, "info.json"), "w"))
    np.savez(os.path.join(out, "hidings.npz"), x0=hx.cpu().numpy(), width=hw.cpu().numpy())
    world = make_world(1, env, seed=seed)
    null = np.zeros((1, 3))
    obs = world.observe()
    frames = torch.zeros((steps, S, S), dtype=torch.uint8, device=device)   # the life so far: place i holds tick i + 1
    moves = torch.zeros((steps, S, S), dtype=torch.float16, device=device)
    zero = dict(n=0, steps=0, loss=0.0, pred_err=0.0, pred_copy=0.0, pred_mean=0.0, hidden=0, n_seen=0, pred_err_seen=0.0, pred_copy_seen=0.0)
    acc, t0, total, f_prev, m_prev, carried, h_live = dict(zero), time.time(), None, None, None, None, None
    print("out: %s\nparams: %d  an eye of %d frame%s, a state of %d x %d x %d numbers %s, two hands; hidings %s; %d stretches of %d ticks a step%s" % (
        out, info["params"], model.K, "" if model.K == 1 else "s", model.G, model.G, model.C,
        "carried from tick to tick" if model.carry else "empty at every tick (nothing carried)",
        "begin with chance %g a tick" % mc["hide"] if mc["hide"] else "never", B, L, "" if every == 1 else ", a step every %d ticks" % every), flush=True)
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
            if tick > 1:   # the life's own picture of this tick, from the state that is never reset, before the net learns from it
                with torch.no_grad():
                    pic = to_u8(pair(model.hand_f(h_live)))[0].double()
                    e_pred, e_copy = float(((pic - real) ** 2).sum()), float(((frames[tick - 2].double() - real) ** 2).sum())
                    acc["pred_err"] += e_pred
                    acc["pred_copy"] += e_copy
                    acc["pred_mean"] += float((((total / (tick - 1)).round() - real) ** 2).sum())
                    acc["n"] += 1
                    if int(hw[tick - 2]) == 0:   # the tick before, the last one given, was given whole
                        acc["pred_err_seen"] += e_pred
                        acc["pred_copy_seen"] += e_copy
                        acc["n_seen"] += 1
                    else:
                        acc["hidden"] += 1
            if tick >= L + 1 and tick % every == 0:   # stretches whose last painted frame is known: the newest first
                starts = torch.cat([torch.tensor([tick - L]), torch.randint(1, tick - L + 1, (B - 1,), generator=gen)]).to(device)
                i = starts[:, None] - 1 + span[None]                        # the places of the ticks given
                loss = run(frames[i].float() / 255.0, seen_of(hx[i], hw[i], S), frames[i + 1], moves[i + 1].float())
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
                opt.step()
                acc["loss"] += float(loss.detach())
                acc["steps"] += 1
            with torch.no_grad():   # the state that is never reset takes this tick as it is given (its band)
                hs, carried = model.run(f[None, None], seen_of(hx[tick - 1:tick], hw[tick - 1:tick], S)[None], carried)
                h_live = hs[:, -1]
            total = real if total is None else total + real
            if tick % log_every == 0 or tick == steps:
                n, k, q = max(1, acc["n"]), max(1, acc["steps"]), max(1, acc["n_seen"])
                row = dict(step=tick, time=time.time() - t0, steps=acc["steps"], loss=acc["loss"] / k, pred_err=acc["pred_err"] / n, pred_copy=acc["pred_copy"] / n,
                           pred_mean=acc["pred_mean"] / n, hidden=acc["hidden"] / n, pred_err_seen=acc["pred_err_seen"] / q,
                           pred_copy_seen=acc["pred_copy_seen"] / q, state_rms=float(h_live.pow(2).mean().sqrt()))
                log.write(json.dumps(row) + "\n"), log.flush()
                rms = lambda v: (v / float(S * S)) ** 0.5   # noqa: E731
                print("tick %7d  %6.1f tps  loss %.4f  the next frame from the state never reset: %.1f; the frame before %.1f, the mean frame %.1f; "
                      "after a tick given whole %.1f against %.1f  (rms a pixel, grey levels); %.2f of the ticks hidden" % (
                          tick, tick / (time.time() - t0), row["loss"], rms(row["pred_err"]), rms(row["pred_copy"]), rms(row["pred_mean"]),
                          rms(row["pred_err_seen"]), rms(row["pred_copy_seen"]), row["hidden"]), flush=True)
                acc = dict(zero)
            if tick % save_every == 0:
                save(model, os.path.join(out, "ckpt_%08d.pt" % tick))
    save(model, os.path.join(out, "ckpt_final.pt"))
    return model


# ------------------------------------------------------------------------------------------------- matched pairs (twins.py)
def painter_of(model, device=None, chunk=32, feed=False):
    """A painter for twins.read: the model run from an empty state on each stretch as given; the pictures of the tick
    after the last one given. The two stretches of a pair go through in one pass. cut ("reset", k): what is carried
    is emptied before the tick at index k; ("swap", k): it is exchanged between the two stretches of every pair
    (twins.CUTS names the cuts the pairs are read with). feed: a pixel that is hidden is given as the net's own sharp
    painting of that tick, and said to be seen: the net dreams through the hiding (with the whole input hidden it is
    the dream with the painted frame fed back, Carrier's "fed"); a window then carries its own paintings. No cut with
    it."""
    device = device or next(model.parameters()).device

    @torch.no_grad()
    def paint(frames, seen, cut=None):
        M, L = frames.shape[:2]
        P = M // 2
        if feed and cut is not None:
            raise ValueError("a painter that is fed its own paintings is read as it is (no cut)")
        out = dict(pair=np.zeros((M, model.S, model.S), np.uint8), mean=np.zeros((M, model.S, model.S), np.float32),
                   move=np.zeros((M, model.S, model.S), np.float32))
        for i in range(0, P, chunk):
            idx = np.concatenate([np.arange(i, min(i + chunk, P)), P + np.arange(i, min(i + chunk, P))])
            c = len(idx) // 2
            f = torch.from_numpy(frames[idx]).to(device).float() / 255.0
            s = torch.from_numpy(seen[idx]).to(device).float()
            if feed:
                whole = s.flatten(2).amin(2).amin(0) > 0                    # [L]: a tick every stretch is given whole
                k = L if bool(whole.all()) else max(1, int((~whole).float().argmax()))
                hs, car = model.run(f[:, :k], s[:, :k])                     # up to the first hidden tick as given
                for t in range(k, L):
                    mine = to_u8(model.pictures(hs[:, -1])[0]).float() / 255.0   # its painting of tick t, made before the tick
                    x = f[:, t] * s[:, t] + mine * (1.0 - s[:, t])
                    hs, car = model.run(x[:, None], torch.ones_like(x)[:, None], car)
            elif cut is None or cut[1] >= L:
                hs, _ = model.run(f, s)
            else:
                k = int(cut[1])
                _, car = model.run(f[:, :k], s[:, :k])
                if cut[0] == "reset":
                    car = None
                elif cut[0] == "swap":
                    car = tuple(None if v is None else torch.cat([v[c:], v[:c]]) for v in car)
                else:
                    raise ValueError("a cut is reset or swap")
                hs, _ = model.run(f[:, k:], s[:, k:], car)
            h = hs[:, -1]
            fl, ml = model.paint(h)
            out["pair"][idx] = to_u8(pair(fl)).cpu().numpy()
            out["mean"][idx] = (expected(fl) * 255.0).float().cpu().numpy()
            out["move"][idx] = (expected(ml) * 2.0 - 1.0).float().cpu().numpy()
        return out

    return paint


def twins_score(run, step=None, exam_seed=None, controls=False, out_dir=None, name=None, device=None, exam=None, per_kind=None,
                feed=False, after=None, ticks=None, modes=None, given=None):
    """The matched pairs of one checkpoint on one exam's worlds: RUN/wm/step_<N>_twins_<name>.json and .npz. controls:
    also with what is carried emptied, and exchanged between the two stretches of a pair, before the first hidden tick,
    and emptied before the common frame (twins.CUTS). Beside the net's readings: the last whole frame held still
    (stay) and a straight line through the last two whole frames as seen (ruler: by the pixels a disc covers;
    ruler_shown: by the pixels the frames show of it; each also drawn at its place and read as a painting is).
    Other readings, each kept under a name of its own (<set>_fed, _long, _g<K>): feed, the net is given its own
    paintings under the hiding (painter_of); after and ticks, pairs that are good for `after` ticks after T, read at
    `ticks` hidden ticks (longer hidings: fewer flights are free that long); modes, ("band", "all") or one of them;
    given, the net is given only the last `given` of the 8 whole frames (the same pairs)."""
    import twins as T
    import wm_measures as W
    if (exam_seed and int(exam_seed) == W.FINAL_SEED) or (exam is not None and exam.seed == W.FINAL_SEED):
        raise ValueError("the exam's final set stays unopened")
    if (feed or given) and controls:
        raise ValueError("the controls are read with the net as it is, given all 8 whole frames")
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    info = json.load(open(os.path.join(run, "info.json")))
    at = int(step if step is not None else info["config"]["online"]["steps"])
    t0 = time.time()
    exam = exam if exam is not None else W.Exam(info["config"]["env"], seed=int(exam_seed) if exam_seed else W.WORK_SEED)
    pr = T.pairs(exam, **dict(dict(per_kind=per_kind) if per_kind else {}, **(dict(after=int(after)) if after else {})))
    ns = tuple(int(n) for n in ticks) if ticks else T.N_TICKS
    modes = tuple(modes) if modes else ("band", "all")
    if given is not None and not 1 <= int(given) <= pr["watch"]:
        raise ValueError("given: 1 to %d of the whole frames" % pr["watch"])
    data = T.stretches(exam, pr)
    model = load(os.path.join(run, "ckpt_final.pt" if step is None else "ckpt_%08d.pt" % step), device)
    paint = painter_of(model, device, feed=feed)
    drop = pr["watch"] - int(given) if given else 0
    painter = paint if not drop else (lambda f, s, cut=None: paint(f[:, drop:], s[:, drop:], cut))
    res, arrays = T.read(exam, pr, painter, ns=ns, modes=modes, fade=model.fade, data=data,
                         cuts=(None, "reset", "swap", "blank") if controls else (None,))
    floor, _ = T.read(exam, pr, T.stay, ns=ns, modes=modes, fade=model.fade, data=data, fine=False)
    res = dict(res, stay=floor["as_is"], ruler=T.ruler(exam, pr, ns, data, read=True), ruler_shown=T.ruler(exam, pr, ns, data, shown=True, read=True),
               run=os.path.basename(run.rstrip("/")), seed=info["seed"], step=at, exam_seed=exam.seed,
               pairs={k: int((pr["kind"] == i).sum()) for i, k in enumerate(exam.thing_kinds)}, watch=pr["watch"], after=pr["after"], ticks=list(ns),
               feed=bool(feed), given=int(given) if given else pr["watch"],
               frames=model.K, carry=int(model.carry), params=n_params(model), device=str(device), seconds=round(time.time() - t0, 1))
    out_dir = out_dir or os.path.join(run, "wm")
    os.makedirs(out_dir, exist_ok=True)
    if name is None:   # a reading that is not the standard one never takes the standard one's name
        name = ("work" if not exam_seed else "exam%d" % int(exam_seed)) + ("_fed" if feed else "") + ("_long" if after or ticks or modes != ("band", "all") else "") \
            + ("_g%d" % int(given) if given else "")
    base = os.path.join(out_dir, "step_%08d_twins_%s" % (at, name))
    np.savez_compressed(base + ".npz", **arrays)
    with open(base + ".json.tmp", "w") as f:
        json.dump(res, f)
    os.replace(base + ".json.tmp", base + ".json")
    return res


# ------------------------------------------------------------------------------------------------- the dream
class Carrier:
    """The net as wm_measures reads a model: reset(n), observe(frame, body, move), dream(H). observe gives a whole
    real frame. A dream is made in one of two ways: "fed", the painted frame is the next input (given whole); "state",
    the input is hidden and no picture is fed back: the dream runs in the state alone. A dream leaves what is carried
    as it is. The body is not predicted."""
    name, S, temp, dice, peak = "state", 1, None, 0, False

    def __init__(self, run, step=None, device=None, decode="pair", how="fed"):
        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        if decode not in ("pair", "mean") or how not in ("fed", "state"):
            raise ValueError("a dream is decoded pair or mean, and made fed (the painted frame is the next input) or state (in the state alone)")
        self.model = load(os.path.join(run, "ckpt_final.pt" if step is None else "ckpt_%08d.pt" % step), device)
        if how == "state" and not self.model.carry:
            raise ValueError("a net that carries no state has no dream in the state alone")
        self.decode, self.how, self.device, self.params = decode, how, str(device), n_params(self.model)
        self.passes, self.unsettled = [], 0

    def reset(self, n):
        self.carried = self.h = self.body = None

    @torch.no_grad()
    def observe(self, frame, body, move):
        f = torch.from_numpy(np.ascontiguousarray(frame, dtype=np.uint8)).to(self.device).float() / 255.0
        hs, self.carried = self.model.run(f[:, None], torch.ones_like(f)[:, None], self.carried)
        self.h, self.body = hs[:, -1], np.asarray(body, np.float32)

    @torch.no_grad()
    def dream(self, H, moves=None, frames=True):
        self.passes.append(1.0)
        b = np.repeat(self.body[:, None], H, 1)
        if not frames:
            return None, b
        h, carried = self.h, self.carried
        out = torch.zeros((h.shape[0], H, self.model.S, self.model.S), dtype=torch.uint8, device=h.device)
        for k in range(H):
            v = self.model.pictures(h, self.decode)[0]
            out[:, k] = to_u8(v)
            if self.how == "fed":
                nxt, seen = (v.float() if self.decode == "mean" else out[:, k].float() / 255.0), torch.ones_like(v)
            else:
                nxt, seen = torch.zeros_like(v), torch.zeros_like(v)
            hs, carried = self.model.run(nxt[:, None], seen[:, None], carried)
            h = hs[:, -1]
        return out.cpu().numpy(), b

    def close(self):
        pass


def dream_score(run, step=None, which="work", parts=("regular", "drift"), how="fed", decode="pair", out_dir=None, name=None, device=None,
                home_starts=None, horizon=None, exam=None):
    """wm_measures' numbers of the dream in the token model's files; a dream in the state alone is kept under a name of
    its own (<set>_state)."""
    import wm_measures as W
    if which not in ("work", "home") or (exam is not None and exam.seed == W.FINAL_SEED):
        raise ValueError("a dream is scored on the working set or the life's own world; the final set stays unopened")
    info = json.load(open(os.path.join(run, "info.json")))
    at = int(step if step is not None else info["config"]["online"]["steps"])
    name = name or (None if how == "fed" else "%s_%s" % (which, how))
    res = W.score(run, at, decode, which, tuple(parts), model=Carrier(run, step, device, decode, how), out_dir=out_dir, name=name,
                  home_starts=home_starts if which == "home" else None, exam=exam, **(dict(H=int(horizon)) if horizon else {}))
    res["how"] = how                                                           # the file says which way it was dreamed, not its name alone
    base = os.path.join(out_dir or os.path.join(run, "wm"), "step_%08d_%s_%s" % (at, decode, name or which))
    with open(base + ".json.tmp", "w") as f:
        json.dump(res, f)
    os.replace(base + ".json.tmp", base + ".json")
    return res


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
        if k == "pad":
            p.add_argument("--pad", choices=("circular", "zeros"))
        elif k != "size":
            p.add_argument("--" + k, type=type(v), default=v)
    p = sub.add_parser("twins")
    p.add_argument("run")
    p.add_argument("--step", type=int)
    p.add_argument("--exam-seed", type=int, help="the worlds of another seed than the working set's (a spare: 3001, 3002, 3003)")
    p.add_argument("--controls", action="store_true", help="also with what is carried emptied, and exchanged within a pair, before the first hidden tick, and emptied before the common frame")
    p.add_argument("--feed", action="store_true", help="under the hiding the net is given its own paintings (it dreams through the hiding); file <set>_fed")
    p.add_argument("--after", type=int, help="pairs good for this many ticks after T (17), for longer hidings; file <set>_long")
    p.add_argument("--ticks", type=int, nargs="+", help="the hidden ticks read (0 1 4 8 16)")
    p.add_argument("--modes", nargs="+", choices=("band", "all"), help="the hidings read (band all)")
    p.add_argument("--given", type=int, help="the net is given only the last so many of the 8 whole frames; file <set>_g<K>")
    p.add_argument("--out")
    p.add_argument("--name")
    p.add_argument("--device")
    p = sub.add_parser("dream")
    p.add_argument("run")
    p.add_argument("--step", type=int)
    p.add_argument("--set", default="work", choices=("work", "home"))
    p.add_argument("--parts", nargs="+", default=["regular", "drift"])
    p.add_argument("--how", default="fed", choices=("fed", "state"))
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
    elif a.cmd == "twins":
        r = twins_score(a.run, a.step, a.exam_seed, a.controls, a.out, a.name, a.device, feed=a.feed, after=a.after, ticks=a.ticks, modes=a.modes, given=a.given)
        for mode in r["as_is"]:
            for n, cell in r["as_is"][mode].items():
                print("%-4s hidden %2s ticks  " % (mode, n) + "   ".join("%s: side %.3f (pair %.3f), held %.3f, lost %.3f" % (
                    k, v["side_mean"], v["side_pair"], v["held"], v["lost"]) for k, v in cell.items()))
    else:
        r = dream_score(a.run, a.step, a.set, a.parts, a.how, a.decode, a.out, a.name, a.device, a.home_starts, a.horizon)
        print("next-frame skill %.3f" % r["regular"]["next"]["skill"] if "regular" in r else "", r.get("seconds"))


if __name__ == "__main__":
    main()
