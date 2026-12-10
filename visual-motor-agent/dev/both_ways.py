"""Task 00162 (vm-00149): one net both ways, a bottleneck state formed by backprop.

The owner, 2026-12-09: "in our case it should be something like frame(t)->[encoder]->[bottleneck state] and backprop
bounce back to reduce the error - so the whole idea was to form this bottleneck state so we can use [bottleneck
state]->[reversed encoder]->predicted_frame(t+1)"; of what goes into the encoder: nothing, the state is carried over
from the last tick and changed only by backprop; "the idea was to see if model learns to dream using real
frame->[encode]->bottleneck-[reverse encode]->frame+1 with learning off ... basically we want to encode whole image
into some vector for example like in llms 768 numbers would be great".

A PyTorch model beside the universal one (nothing of the C++/CUDA model is used):

  the net      one set of weights, two directions. The picture side holds `frames` + 1 pictures (grey / 255): the last
               `frames` frames and the frame after them. Down: four convolutions (4 x 4, stride 2) and one matrix, to
               the state of `state` numbers. Up: the same matrix and the same kernels, each as its exact transpose, in
               the opposite order. Each direction has its own biases. Padding wraps round in the disc world (a torus).
               `act`: the nonlinearity between layers, gelu or leaky (a leaky ReLU of slope .2, which shuts no unit:
               with gelu a state can walk to where a whole layer gives nothing, and then no gradient reaches it).
  the loss     the squared error of the up pass's pictures against the real frames (the mean over the pixels of the
               frames that are known).

A tick of the life, frame t arriving:

  N  (sees 0)  never given a frame. The state is carried from tick to tick (zero at the first). The up pass paints
               `frames` + 1 pictures from it; the last is the model's picture of frame t, made before frame t is used.
               The weights take one AdamW step on the error of all the pictures against frames t - frames .. t. Then
               the state takes `bounces` fast steps against the error of the first `frames` pictures against frames
               t - frames + 1 .. t (the frame after them is not known yet): each step is eta x clamp(g / s, +-30), s
               the gradient's usual size (vm-00131's rule; the size is kept as it stands when the weights are frozen).
               `each` 1: a usual size for each of the state's numbers by itself, not one for all. `leak` l: the
               state is multiplied by 1 - l before the fast steps of a tick (it forgets a little; 0: never). The down
               pass is never run.
  S  (sees 1)  the control. The down pass is given frames t - frames .. t - 1 (the last picture empty) and gives the
               state; the up pass paints; the weights take the same step on the same error. No state is carried.

With learning off a window of the last `frames` frames becomes a state by `bounce` (the state, zero at a reset, takes
its fast steps against each new window) or by `down` (the down pass is given the window), in either arm. A dream: the
up pass's last picture is the next frame; it joins the window unrounded, the oldest frame leaves, the window becomes a
state again, and so on.

  life    --config configs/W1_discs.json --seed 1 -o OUT [--steps 60000 --save_every 5000] [--sees 0] [--eta 0.1]
          [--bounces 1] [--state 768] [--frames 4] [--width 32]
          writes OUT/info.json, metrics.jsonl, ckpt_<tick>.pt, ckpt_final.pt and pred_frames.npz (tick, real, pred: the
          pictures of the first and last pred_record ticks and of every pred_every-th), in lifetime.py's layout, so
          that pred_show.py reads them (things, sheet, video).
  score   RUN [--step N] [--encode bounce|down] [--set work] [--parts regular course] [--out DIR]
          wm_measures' numbers through the adapter `Both` (reset, observe, dream). The arm's own encoder is kept in
          the files under the token model's name `pair`; the other one under its own name.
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

DEFAULT = dict(size=64, frames=4, state=768, width=32, lr=3e-4, sees=0, eta=0.1, bounces=1, each=0, leak=0.0, act="gelu", pad=None)
STEP_BETA, STEP_CLAMP = 0.99, 30.0   # as online.py's (task 00144): the running mean of the gradient's square; the largest step in etas
LAYERS = 4                           # convolutions of stride 2: the picture's side over 16


def to_u8(v):
    """Values in 0 .. 1 as grey levels."""
    return torch.round(v * 255.0).clamp_(0, 255).to(torch.uint8)


def unwrap(y):
    """The transpose of a wrap-round padding of one pixel: the outermost rows and columns of y [..., n + 2, n + 2] are
    added to the inner rows and columns they were copies of."""
    y = torch.cat([y[..., 1:2, :] + y[..., -1:, :], y[..., 2:-2, :], y[..., -2:-1, :] + y[..., :1, :]], -2)
    return torch.cat([y[..., :, 1:2] + y[..., :, -1:], y[..., :, 2:-2], y[..., :, -2:-1] + y[..., :, :1]], -1)


class Net(nn.Module):
    """One set of weights (the kernels and the matrix), run down from pictures to the state and up from the state to
    pictures. `downs` counts the down passes (a life that never sees makes none)."""

    def __init__(self, cfg):
        super().__init__()
        self.K, self.S, self.wrap = int(cfg["frames"]) + 1, int(cfg["size"]), cfg["pad"] == "circular"
        if self.S % (2 ** LAYERS):
            raise ValueError("the picture's side must be a multiple of %d" % 2 ** LAYERS)
        w = int(cfg["width"])
        ch = [self.K] + [w * 2 ** i for i in range(LAYERS)]
        self.side = self.S // 2 ** LAYERS
        self.flat = ch[-1] * self.side ** 2
        self.kernels = nn.ParameterList([nn.Parameter(torch.empty(ch[i + 1], ch[i], 4, 4)) for i in range(LAYERS)])
        self.matrix = nn.Parameter(torch.empty(int(cfg["state"]), self.flat))
        for k in self.kernels:
            nn.init.kaiming_uniform_(k, a=5 ** 0.5)
        nn.init.kaiming_uniform_(self.matrix, a=5 ** 0.5)
        self.b_down = nn.ParameterList([nn.Parameter(torch.zeros(ch[i + 1])) for i in range(LAYERS)])
        self.c_down = nn.Parameter(torch.zeros(int(cfg["state"])))
        self.b_up = nn.ParameterList([nn.Parameter(torch.zeros(ch[i])) for i in range(LAYERS)])
        self.c_up = nn.Parameter(torch.zeros(self.flat))
        self.downs = 0
        if cfg.get("act", "gelu") not in ("gelu", "leaky"):
            raise ValueError("act: gelu or leaky")
        self.act = F.gelu if cfg.get("act", "gelu") == "gelu" else (lambda v: F.leaky_relu(v, 0.2))

    def conv(self, x, k):
        """A layer of the down pass without its bias: [B, c, n, n] -> [B, c', n / 2, n / 2]."""
        return F.conv2d(F.pad(x, (1, 1, 1, 1), mode="circular"), k, stride=2) if self.wrap else F.conv2d(x, k, stride=2, padding=1)

    def conv_t(self, h, k):
        """The exact transpose of `conv`: [B, c', n / 2, n / 2] -> [B, c, n, n]."""
        return unwrap(F.conv_transpose2d(h, k, stride=2)) if self.wrap else F.conv_transpose2d(h, k, stride=2, padding=1)

    def down(self, x):
        """Pictures [B, K, S, S] in 0 .. 1 to the state [B, state]."""
        self.downs += 1
        h = x
        for k, b in zip(self.kernels, self.b_down):
            h = self.act(self.conv(h, k) + b.view(1, -1, 1, 1))
        return h.flatten(1) @ self.matrix.t() + self.c_down

    def up(self, s):
        """The state [B, state] to pictures [B, K, S, S]: the same matrix and kernels, transposed, in the opposite order."""
        h = self.act(s @ self.matrix + self.c_up).view(s.shape[0], -1, self.side, self.side)
        for i in range(LAYERS - 1, -1, -1):
            h = self.conv_t(h, self.kernels[i]) + self.b_up[i].view(1, -1, 1, 1)
            if i:
                h = self.act(h)
        return h


class Model(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = dict(DEFAULT, **cfg)
        self.net = Net(self.cfg)
        self.F, self.S, self.D = int(self.cfg["frames"]), int(self.cfg["size"]), int(self.cfg["state"])
        self.step_state = [0.0, 0]   # the fast steps' usual gradient size: the running mean of its square, the steps so far

    def error(self, pics, frames, known):
        """The squared error of pictures [B, k, S, S] against frames [B, k, S, S], the mean over the pixels of the
        frames that are there (known, bool [k]): [B]."""
        m = known.to(pics.dtype).view(1, -1, 1, 1)
        return (((pics - frames) ** 2) * m).sum((1, 2, 3)) / (m.sum().clamp(min=1.0) * self.S * self.S)

    def usual(self):
        """The gradient's usual size as the life left it (0 if no fast step was ever taken: a life that sees)."""
        return (self.step_state[0] / (1.0 - STEP_BETA ** self.step_state[1])) ** 0.5 if self.step_state[1] else 0.0

    def bounce(self, s, window, known, n=None, fixed=False):
        """The state's fast steps: n steps of the state [B, state] against the error of the up pass's first `frames`
        pictures against the window [B, frames, S, S] (known [frames]: the frames that are there). Every copy has its
        own gradient. Returns the new state and the first step's gradient size.
        fixed (learning off; nothing of the model is changed): with one usual size, each copy's steps of this window
        are measured against the life's usual gradient size or, if that is larger, the root mean square of the copy's
        own first gradient of the window. So a state in step takes the steps it took in the life, and a state far out
        of step (an empty one after a reset; any state of a life that never took a fast step) moves a number by about
        eta a step and no more: measured against the life's small size alone its first steps would all sit at the
        clamp and throw it far off (found by the code's independent reader). With a usual size for each number the
        life's sizes are used as they are."""
        first, each, eta = 0.0, bool(self.cfg.get("each")), float(self.cfg["eta"])
        s = s * (1.0 - float(self.cfg.get("leak", 0.0)))   # the state forgets a little before a window's fast steps
        own = None
        for i in range(int(self.cfg["bounces"] if n is None else n)):
            with torch.enable_grad():
                q = s.detach().requires_grad_(True)
                g = torch.autograd.grad(self.error(self.net.up(q)[:, :self.F], window, known).sum(), q)[0]
            if fixed and not each:
                if own is None:
                    own = torch.clamp((g ** 2).mean(1, keepdim=True) ** 0.5, min=float(self.usual())) + 1e-20   # [B, 1]
                s, rms = s.detach() - eta * torch.clamp(g / own, -STEP_CLAMP, STEP_CLAMP), float((g ** 2).mean()) ** 0.5
            else:
                s, rms = state_step(s.detach(), g, self.step_state, eta, keep=i > 0, fixed=fixed, each=each)
            first = first if i else rms
        return s.detach(), first

    def padded(self, window):
        """The picture side as the down pass is given it: the window and an empty last picture."""
        return torch.cat([window, torch.zeros_like(window[:, :1])], 1)

    @torch.no_grad()
    def next_frame(self, s):
        """The up pass's last picture, the frame after the state's window, in 0 .. 1: [B, S, S]."""
        return self.net.up(s)[:, self.F].clamp(0.0, 1.0)

    def dream(self, window, known, s, H, encode):
        """From the window [B, frames, S, S] (and, with bounce, the state that stands for it), H dreamed frames u8
        [B, H, S, S]. The inputs are not changed."""
        out = []
        for _ in range(H):
            if encode == "down":
                with torch.no_grad():
                    s = self.net.down(self.padded(window * known.to(window.dtype).view(1, -1, 1, 1)))
            nxt = self.next_frame(s)
            out.append(to_u8(nxt))
            window, known = torch.cat([window[:, 1:], nxt[:, None]], 1), torch.cat([known[1:], known.new_ones(1)])
            if encode == "bounce":
                s = self.bounce(s, window, known, fixed=True)[0]
        return torch.stack(out, 1)


def state_step(s, g, state, eta, keep=False, fixed=False, each=False):
    """vm-00131's rule (online.token_step) for the state [B, D] and the loss's gradient g at it: the step
    eta x clamp(g / usual, -STEP_CLAMP, STEP_CLAMP). usual is the gradient's usual size: the root of a running mean
    (rate STEP_BETA, with Adam's correction for its start) of the mean square of g; state = [that mean, the steps so
    far], changed in place. each: the mean square and the usual size of each of the D numbers by itself (over the
    copies), not one over all of them. keep: the usual size stays as it is (a further step of the same tick). fixed:
    the same, for learning off (the life's usual size, as its last tick left it; vm-00140: a size that goes on
    adapting with the weights frozen drifts). Returns the new state and the gradient's root mean square."""
    ms = (g ** 2).mean(0) if each else float((g ** 2).mean())
    if (keep or fixed) and not state[1]:
        raise ValueError("state_step: the gradient's usual size is kept only after a first step has set it")
    if not (keep or fixed):
        state[1] += 1
        state[0] = STEP_BETA * state[0] + (1.0 - STEP_BETA) * ms
    usual = (state[0] / (1.0 - STEP_BETA ** state[1])) ** 0.5 + 1e-20
    return s - eta * torch.clamp(g / usual, -STEP_CLAMP, STEP_CLAMP), float((g ** 2).mean()) ** 0.5


def n_params(m):
    return sum(p.numel() for p in m.parameters())


def save(model, path, carried=None):
    usual = model.step_state[0]
    torch.save(dict(cfg=model.cfg, state=model.state_dict(), step_state=[usual.cpu() if torch.is_tensor(usual) else usual, model.step_state[1]], carried=carried), path)


def load(path, device="cpu"):
    d = torch.load(path, map_location=device)
    m = Model(d["cfg"]).to(device)
    m.load_state_dict(d["state"])
    usual, n = d["step_state"]
    m.step_state = [usual.to(device) if torch.is_tensor(usual) else usual, n]
    return m.eval()


def check(c):
    if c["frames"] < 1 or c["state"] < 1 or c["width"] < 1:
        raise ValueError("frames, state and width are at least 1")
    if not c["sees"] and (c["eta"] <= 0 or c["bounces"] < 1):
        raise ValueError("a life that never sees needs the state's fast steps: eta above 0 and at least one bounce")
    if not 0.0 <= c["leak"] < 1.0:
        raise ValueError("leak: the share of the state forgotten a tick, from 0 to under 1")


def life(config, seed, out, steps=60000, device=None, log_every=1000, save_every=10000, pred_record=160, pred_every=20, env_set=None, spy=None, **cfg):
    """One watching life. Returns the model and, for a life that never sees, its carried state. spy (the tests): called
    at every tick with the tick, the pictures as painted before the tick's frame is used [1, frames + 1, S, S] and the
    state they were painted from."""
    from world import make_config, make_world
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    c = json.load(open(config)) if isinstance(config, str) else config
    if env_set:
        c = dict(c, env=dict(c["env"], **env_set))
    env = make_config(c["env"], auto_reset=True)
    want = dict(DEFAULT, **cfg)
    check(want)
    want["pad"] = want["pad"] or ("circular" if c["env"].get("kind") == "watch" else "zeros")   # the disc world is a torus
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = True
    model = Model(dict(want, size=int(env.size))).to(device)
    mc, net = model.cfg, model.net
    Fr, S, sees = model.F, model.S, bool(mc["sees"])
    opt = torch.optim.AdamW(model.parameters(), mc["lr"], weight_decay=0.0)
    os.makedirs(out, exist_ok=True)
    # the settings under lifetime.py's names, so that pred_show.py reads the life (a life that sees: "sees its frames")
    online = dict(steps=steps, batch=1, watch=1, mix=0.0001 if sees else 1.0, mix_live=1, tok=0.0 if sees else float(mc["eta"]), tok_at=[], tok_again=0,
                  freeze_at=0, dreams=[], dreams_from=0, pred_record=pred_record, pred_every=pred_every)
    info = dict(seed=seed, kind="bothways", params=n_params(model), config=dict(env=c["env"], model=dict(mc, img=S), online=online, ppo=dict(lr=mc["lr"])))
    json.dump(info, open(os.path.join(out, "info.json"), "w"))
    world = make_world(1, env, seed=seed)
    null = np.zeros((1, 3))
    obs = world.observe()
    hist = torch.zeros(1, Fr + 1, S, S, device=device)          # the last frames + 1 real frames (targets only), the newest last
    known = torch.zeros(Fr + 1, dtype=torch.bool, device=device)
    s = torch.zeros(1, model.D, device=device)                  # the carried state (N)
    zero = dict(err=0.0, copy=0.0, mean=0.0, n=0, loss=0.0, paint=0.0, nxt=0.0, g=0.0, srms=0.0, ticks=0)
    acc, t0, total, last = dict(zero), time.time(), None, None
    see = dict(tick=[], real=[], pred=[])
    print("out: %s\nparams: %d  %d frames and the next on the picture side, a state of %d numbers  %s" % (
        out, info["params"], Fr, model.D, "SEES its frames (the down pass makes the state)" if sees else
        "never given a frame: the state takes %d fast step%s a tick of %g%s" % (mc["bounces"], "" if mc["bounces"] == 1 else "s", mc["eta"],
                                                                              (", a usual size for each number" if mc["each"] else "") +
                                                                              (", forgetting %g a tick" % mc["leak"] if mc["leak"] else ""))), flush=True)
    save(model, os.path.join(out, "ckpt_%08d.pt" % 0), s.cpu())
    model.train()
    with open(os.path.join(out, "metrics.jsonl"), "w") as log:
        for tick in range(1, steps + 1):
            if tick > 1:
                obs = world.step(null)[0]
            frame = torch.from_numpy(np.ascontiguousarray(obs["image"][0, ..., 0])).to(device)
            real = frame.double()
            if sees:   # the state from the frames before this one (the last picture empty)
                s = net.down(model.padded(hist[:, 1:] * known[1:].to(hist.dtype).view(1, -1, 1, 1)))
            hist = torch.cat([hist[:, 1:], frame[None, None].to(hist.dtype) / 255.0], 1)
            known = torch.cat([known[1:], known.new_ones(1)])
            pics = net.up(s)                                           # frames tick - Fr .. tick as the state paints them
            if spy:
                spy(tick, pics.detach().clone(), s.detach().clone())
            pic = to_u8(pics.detach()[0, Fr])                          # the picture of this tick, before anything learns from its frame
            paint, nxt = model.error(pics[:, :Fr], hist[:, :Fr], known[:Fr])[0], model.error(pics[:, Fr:], hist[:, Fr:], known[Fr:])[0]
            loss = model.error(pics, hist, known)[0]
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            if not sees:   # the state moves on: its fast steps against the frames now known
                s, g_rms = model.bounce(s, hist[:, 1:], known[1:])
                acc["g"] += g_rms
            acc["srms"] += float((s.detach() ** 2).mean()) ** 0.5
            acc["err"] += float(((pic.double() - real) ** 2).sum())
            if tick > 1:
                acc["copy"] += float(((last - real) ** 2).sum())
                acc["mean"] += float((((total / (tick - 1)).round() - real) ** 2).sum())
                acc["n"] += 1
            total, last = real if total is None else total + real, real
            acc["loss"], acc["paint"], acc["nxt"] = acc["loss"] + float(loss.detach()), acc["paint"] + float(paint.detach()), acc["nxt"] + float(nxt.detach())
            if pred_record and (tick <= pred_record or tick > steps - pred_record or (pred_every and tick % pred_every == 0)):
                see["tick"].append(tick), see["real"].append(frame.cpu().numpy()), see["pred"].append(pic.cpu().numpy())
            acc["ticks"] += 1
            if tick % log_every == 0 or tick == steps:
                n, k = max(1, acc["n"]), acc["ticks"]
                row = dict(step=tick, time=time.time() - t0, pred_err=acc["err"] / k, pred_copy=acc["copy"] / n, pred_mean=acc["mean"] / n,
                           loss=acc["loss"] / k, paint=acc["paint"] / k, next=acc["nxt"] / k, state_rms=acc["srms"] / k)
                if not sees:
                    row["state_grad"] = acc["g"] / k
                log.write(json.dumps(row) + "\n"), log.flush()
                px = float(S * S)
                print("tick %7d  %6.1f tps  the picture %.1f  copy %.1f  the mean frame %.1f (rms a pixel)  its own frames %.1f  state %.3f" % (
                    tick, tick / (time.time() - t0), (row["pred_err"] / px) ** 0.5, (row["pred_copy"] / px) ** 0.5, (row["pred_mean"] / px) ** 0.5,
                    row["paint"] ** 0.5 * 255.0, row["state_rms"]), flush=True)
                acc = dict(zero)
            if tick % save_every == 0:
                save(model, os.path.join(out, "ckpt_%08d.pt" % tick), s.detach().cpu())
            if tick == steps:
                save(model, os.path.join(out, "ckpt_final.pt"), s.detach().cpu())
    if see["tick"]:
        np.savez_compressed(os.path.join(out, "pred_frames.npz"), **{k: np.array(v) for k, v in see.items()})
    return model, s.detach()


class Both:
    """The model as wm_measures reads one: reset(n), observe(frame, body, move), dream(H), with the weights frozen. It
    carries the last `frames` real frames of each of n copies and, with `bounce`, the state (zero at a reset), which
    takes its fast steps against every observed window (Model.bounce with fixed: the life's usual gradient size, or
    the window's own first gradient if larger; a copy's steps do not depend on the other copies). With `down` nothing
    but the window is carried. encode None: the arm's own (S: down; N: bounce). eta, bounces, each, leak: the fast
    steps of another life (S read with bounce has none of its own). A dream leaves what is carried as it is. The body
    is not predicted: a dream's bodies are the last real one. `made` says how a state was made (kept in the scores)."""
    name, S, temp, dice, peak = "bothways", 1, None, 0, False

    def __init__(self, run, step=None, device=None, encode=None, eta=None, bounces=None, each=None, leak=None):
        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = load(os.path.join(run, "ckpt_final.pt" if step is None else "ckpt_%08d.pt" % step), device)
        self.encode = encode or ("down" if self.model.cfg["sees"] else "bounce")
        if self.encode not in ("down", "bounce"):
            raise ValueError("a window becomes a state by bounce (the state's fast steps) or by down (the down pass)")
        if eta is not None:        # the fast steps of another life (a life that sees, read with bounce, has none of its own)
            self.model.cfg["eta"] = float(eta)
        if bounces is not None:
            self.model.cfg["bounces"] = int(bounces)
        if each is not None:
            self.model.cfg["each"] = int(each)
        if leak is not None:
            self.model.cfg["leak"] = float(leak)
        if self.encode == "bounce" and self.model.cfg.get("each") and not self.model.step_state[1]:
            raise ValueError("a life that never took a fast step has no usual size for each number: read it with one usual size (--each 0)")
        self.made = dict(encode=self.encode, eta=self.model.cfg["eta"], bounces=self.model.cfg["bounces"], each=self.model.cfg.get("each", 0),
                         leak=self.model.cfg.get("leak", 0.0), usual=float(self.model.usual()) if not self.model.cfg.get("each") else "each number's") \
            if self.encode == "bounce" else dict(encode="down")
        self.device, self.params = str(device), n_params(self.model)
        self.passes, self.unsettled = [], 0
        for q in self.model.parameters():   # nothing of the weights learns here
            q.requires_grad_(False)

    def reset(self, n):
        m = self.model
        self.win = torch.zeros(n, m.F, m.S, m.S, device=self.device)
        self.known = torch.zeros(m.F, dtype=torch.bool, device=self.device)
        self.s = torch.zeros(n, m.D, device=self.device)
        self.body = None

    def observe(self, frame, body, move):
        frame = torch.from_numpy(np.ascontiguousarray(frame, dtype=np.uint8)).to(self.device)
        self.body = np.asarray(body, np.float32)
        self.win = torch.cat([self.win[:, 1:], frame[:, None].to(self.win.dtype) / 255.0], 1)
        self.known = torch.cat([self.known[1:], self.known.new_ones(1)])
        if self.encode == "bounce":
            self.s = self.model.bounce(self.s, self.win, self.known, fixed=True)[0]

    def dream(self, H, moves=None, frames=True):
        self.passes.append(1.0)
        b = np.repeat(self.body[:, None], H, 1)
        if not frames:
            return None, b
        return self.model.dream(self.win, self.known, self.s, H, self.encode).cpu().numpy(), b   # its fast steps leave the usual size as it is

    def close(self):
        pass


def score(run, step, sets=("work",), parts=("regular", "course"), home_starts=None, name=None, device=None, out_dir=None, horizon=None, encode=None,
          eta=None, bounces=None, each=None, leak=None):
    """wm_measures' numbers through the adapter. The arm's own encoder is kept under the token model's name for its
    reference decoding, `pair`, so that the tools find it; the other encoder under its own name
    (step_<N>_down_<set>.json, step_<N>_bounce_<set>.json)."""
    import wm_measures as W
    if name and len(sets) > 1:
        raise ValueError("one name for one set: score the sets one by one")
    info = json.load(open(os.path.join(run, "info.json")))
    own = "down" if info["config"]["model"]["sees"] else "bounce"
    at = int(step if step is not None else info["config"]["online"]["steps"])
    out = {}
    for which in sets:
        label = "pair" if (encode or own) == own else encode
        model = Both(run, step, device, encode, eta, bounces, each, leak)
        out[which] = W.score(run, at, label, which, tuple(parts), model=model, out_dir=out_dir,
                             home_starts=home_starts if which == "home" else None, name=name, **(dict(H=int(horizon)) if horizon else {}))
        path = os.path.join(out_dir or os.path.join(run, "wm"), "step_%08d_%s_%s.json" % (at, label, name or which))
        if os.path.exists(path):   # how a window became a state, beside the numbers (wm_measures does not know it)
            d = json.load(open(path))
            d["state_made"] = model.made
            json.dump(d, open(path + ".tmp", "w"))
            os.replace(path + ".tmp", path)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("life")
    p.add_argument("--config", required=True)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("-o", "--out", required=True)
    p.add_argument("--steps", type=int, default=60000)
    p.add_argument("--save_every", type=int, default=10000, help="a checkpoint every that many ticks")
    p.add_argument("--pred_record", type=int, default=160)
    p.add_argument("--pred_every", type=int, default=20)
    p.add_argument("--device")
    p.add_argument("--set", action="append", default=[], metavar="env.KEY=VALUE", help="a setting of the config's world")
    for k, v in DEFAULT.items():
        if k == "pad":
            p.add_argument("--pad", choices=("circular", "zeros"))
        elif k == "act":
            p.add_argument("--act", choices=("gelu", "leaky"), default="gelu")
        elif k != "size":
            p.add_argument("--" + k, type=type(v), default=v)
    p = sub.add_parser("score")
    p.add_argument("run")
    p.add_argument("--step", type=int)
    p.add_argument("--set", nargs="+", default=["work"])
    p.add_argument("--parts", nargs="+", default=["regular", "course"])
    p.add_argument("--encode", choices=("bounce", "down"), help="how a window becomes a state (the arm's own if not given)")
    p.add_argument("--eta", type=float, help="the fast steps' size at the exam (the life's own if not given)")
    p.add_argument("--bounces", type=int, help="the fast steps a window at the exam (the life's own if not given)")
    p.add_argument("--each", type=int, choices=(0, 1), help="for a life that sees, read with bounce: a usual gradient size for each number (it has none: 0)")
    p.add_argument("--leak", type=float, help="the share of the state forgotten before a window's fast steps at the exam (the life's own if not given)")
    p.add_argument("--home-starts", type=int)
    p.add_argument("--name")
    p.add_argument("--out")
    p.add_argument("--chunk", type=int)
    p.add_argument("--horizon", type=int, help="dreamed ticks of the exam (32)")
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
        life(a.config, a.seed, a.out, a.steps, a.device, save_every=a.save_every, pred_record=a.pred_record, pred_every=a.pred_every, env_set=env_set, **cfg)
    else:
        if a.chunk:
            import wm_measures as W
            W.CHUNK = a.chunk
        for which, r in score(a.run, a.step, a.set, a.parts, a.home_starts, a.name, a.device, a.out, a.horizon, a.encode, a.eta, a.bounces, a.each, a.leak).items():
            print(which, "next-frame skill %.3f" % r["regular"]["next"]["skill"] if "regular" in r else "", r.get("seconds"))


if __name__ == "__main__":
    main()
