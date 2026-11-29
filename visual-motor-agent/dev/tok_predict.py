"""Task 00146 (vm-00133): can the correction of a life's input tokens be known before the real frame arrives?

A life with learnable tokens that are corrected once, a tick later (online.tok_at = [7]), reads at place 7 of its
window a token that carries the newest real frame. In a true dream that place holds the plain dream of the tick
before. This tool fits a predictor of the correction from the model's own dreamed frames alone and lets a true dream
correct itself with it.

  fit RUN [--train 4000] [--ridge 1e-3]
      RUN/tok_dump.npz (online.tok_dump: every tick's frame as the model was given it and the offsets its tokens left
      the window with). For a tick t the features of a token are its own values in the dreamed frames of ticks t - 1,
      t and t + 1, each passed through the model's input weights (nothing of the world is in them). A linear map to the
      token's offset, one for the patch tokens and one for each level of summaries, with a bias a slot; ridge
      regression on the first --train ticks. Prints the share of the offsets' variance it explains on the other ticks
      and writes RUN/tok_predict.npz.
  dream RUN [--starts 88] [--length 200]
      From windows of the ticks the fit has not seen: a true dream as the life makes it (no offsets for new ticks), and
      the same dream in which every new tick is given its predicted offsets once the next frame has been dreamed
      (online.free_dream(predict=)). Written as RUN/predict/plain and RUN/predict/guess (true_dreams.npz and a copy of
      info.json), so pred_show.py dreams and course read them.
usage (from dev/): ./venv/bin/python tok_predict.py fit RUN; CUDA_VISIBLE_DEVICES=N ./venv/bin/python tok_predict.py dream RUN"""
import argparse
import json
import os
import shutil
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import agent_lib  # noqa: E402

CHUNK = 256


def model_of(run):
    """The run's last weights as a C++ agent (its config, its input weights)."""
    return agent_lib.Agent.load(os.path.join(run, "ckpt_final.bin"))


def input_weights(agent):
    """The input weights of the frame's values [d, V, K]: a value's two-hot place among the K input bins, weighed."""
    c = agent.config
    d, K, V = c["d_model"], c["bins"], c["patch"] ** 2 * (1 if c.get("gray") else 3)
    o, n = {name: (off, size) for name, off, size in agent.param_layout()}["uni_in_w"]
    return np.array(agent.params()[o:o + n], np.float64).reshape(d, -1)[:, :V * K].reshape(d, V, K)


def token_values(cfg, frames):
    """Every token's values [n, ntok, V] in [0, 1] of frames [n, H, W] u8 (grey), as the model reads them: the patches'
    pixels and the summaries' thumbnails; the body's and the move's rows are not used here."""
    import reference.torch_reference as R
    img = np.repeat(np.asarray(frames, np.uint8)[:, None, ..., None], 3, -1)       # [n, 1, H, W, 3]
    v, _ = R.uni_values(cfg, img, np.zeros((len(img), 1, 2)), np.zeros((len(img), 1, 3)))
    return v[:, 0]


def features(agent, frames, learn):
    """What a frame gives each learning token [n, tokens, d]: its values' two-hot codes through the input weights."""
    c, W = agent.config, input_weights(agent)
    K = c["bins"]
    out = []
    for i in range(0, len(frames), CHUNK):
        v = token_values(c, frames[i:i + CHUNK])[:, learn]                          # [n, tokens, V]
        pos = np.clip(v, 0.0, 1.0) * (K - 1)
        lo = np.minimum(np.floor(pos), K - 2).astype(int)
        w = pos - lo
        vi = np.arange(W.shape[1])[None, None]
        out.append(((W[:, vi, lo] * (1.0 - w)) + (W[:, vi, lo + 1] * w)).sum(-1).transpose(1, 2, 0).astype(np.float32))
    return np.concatenate(out)


def groups_of(cfg):
    """The learning tokens (patches and summaries) and their groups: 0 the patches, l the summaries of level l."""
    import reference.torch_reference as R
    t = R.uni_slot_table(cfg)
    learn = np.isin(t["kind"], (1, 2))
    return learn, np.where(t["kind"] == 1, 0, t["level"])[learn]


def design(F):
    """A tick's features [ticks - 2, tokens, 3 d]: the dreamed frames of the tick before, the tick and the tick after."""
    return np.concatenate([F[:-2], F[1:-1], F[2:]], -1)


def fit(run, train=4000, ridge=1e-3, verbose=True):
    z = np.load(os.path.join(run, "tok_dump.npz"))
    tick, seen, delta = z["tick"].astype(int), z["seen"], z["delta"].astype(np.float64)
    if not (np.diff(tick) == 1).all() or len(tick) < train + 12:
        raise ValueError("%s: the dump must be one stretch of ticks, at least 10 longer than the %d the fit takes" % (run, train))
    agent = model_of(run)
    learn, group = groups_of(agent.config)
    X, Y = design(features(agent, seen, learn)).astype(np.float64), delta[1:-1]                  # [ticks - 2, tokens, .]
    a, b = slice(0, train), slice(train, len(X))
    out = dict(train_tick=np.array([tick[1], tick[train]]), test_tick=np.array([tick[train + 1], tick[-2]]), group=group)
    mean_y = Y[a].mean(0)                                                             # a bias a slot
    mean_x = X[a].mean(0)
    A = np.zeros((int(group.max()) + 1, X.shape[-1], Y.shape[-1]))
    res = {}
    for g in np.unique(group):
        m = group == g
        xa, ya = (X[a][:, m] - mean_x[m]).reshape(-1, X.shape[-1]), (Y[a][:, m] - mean_y[m]).reshape(-1, Y.shape[-1])
        G = xa.T @ xa
        A[g] = np.linalg.solve(G + ridge * np.trace(G) / len(G) * np.eye(len(G)), xa.T @ ya)
        xb, yb = (X[b][:, m] - mean_x[m]).reshape(-1, X.shape[-1]), Y[b][:, m].reshape(-1, Y.shape[-1])
        bias = np.broadcast_to(mean_y[m], Y[b][:, m].shape).reshape(-1, Y.shape[-1])
        tot = (yb ** 2).sum()
        res[int(g)] = dict(tokens=int(m.sum()), rms=float(np.sqrt((yb ** 2).mean())), bias=1.0 - float(((yb - bias) ** 2).sum() / tot),
                           map=1.0 - float(((yb - bias - xb @ A[g]) ** 2).sum() / tot))
    yb = Y[b]
    pred = mean_y[None] + np.einsum("ntf,tfd->ntd", X[b] - mean_x, A[group])
    res["all"] = dict(tokens=int(len(group)), rms=float(np.sqrt((yb ** 2).mean())), bias=1.0 - float(((yb - mean_y) ** 2).sum() / (yb ** 2).sum()),
                      map=1.0 - float(((yb - pred) ** 2).sum() / (yb ** 2).sum()))
    cos = (yb * pred).sum(-1) / (np.linalg.norm(yb, axis=-1) * np.linalg.norm(pred, axis=-1) + 1e-12)
    res["all"]["cosine"] = float(cos.mean())
    np.savez(os.path.join(run, "tok_predict.npz"), A=A, mean_x=mean_x, mean_y=mean_y, group=group, learn=learn, train=train,
             ridge=ridge, result=json.dumps(res))
    if verbose:
        name = {0: "the patches", "all": "all"}
        print("### %s: the offsets predicted from the dreamed frames alone (ticks %d to %d fitted, %d to %d judged)\n" % (
            os.path.basename(run.rstrip("/")), tick[1], tick[train], tick[train + 1], tick[-2]))
        print("| Tokens | A tick | The offsets, rms | Explained by a constant offset a slot | By the predictor |\n|---|---|---|---|---|")
        for g, r in res.items():
            print("| %s | %d | %.4f | %.3f | %.3f |" % (name.get(g, "the summaries of level %s" % g), r["tokens"], r["rms"], r["bias"], r["map"]))
        print("\nThe predicted offsets point the way of the real ones with a mean cosine of %.3f.\n" % res["all"]["cosine"])
    return res


class Predictor:
    """The fitted predictor as free_dream takes it: from the window's frames as given (the newest last), the offsets
    [ntok, d] of the tick before the newest. scale: the predicted offset times this (1: as fitted)."""

    def __init__(self, run, agent=None, scale=1.0):
        z = np.load(os.path.join(run, "tok_predict.npz"))
        self.A, self.mean_x, self.mean_y, self.group, self.learn = z["A"], z["mean_x"], z["mean_y"], z["group"], z["learn"]
        self.agent = agent or model_of(run)
        self.scale = scale

    def __call__(self, frames):
        if len(frames) < 3:
            return None
        F = features(self.agent, np.stack([f[..., 0] for f in frames[-3:]]), self.learn).astype(np.float64)   # [3, tokens, d]
        x = np.concatenate([F[0], F[1], F[2]], -1) - self.mean_x
        out = np.zeros((len(self.learn), self.A.shape[-1]), np.float32)
        out[self.learn] = self.scale * (self.mean_y + np.einsum("tf,tfd->td", x, self.A[self.group]))
        return out


def dream(run, starts=88, length=200, scale=1.0, name="guess"):
    """Free dreams from windows of the ticks the fit has not seen, without and with the predicted offsets."""
    import cuda_lib
    from online import free_dream
    z = np.load(os.path.join(run, "tok_dump.npz"))
    tick, seen, drv, delta = z["tick"].astype(int), z["seen"], z["drv"], z["delta"]
    p = np.load(os.path.join(run, "tok_predict.npz"))
    train, learn = int(p["train"]), p["learn"]
    agent = model_of(run)
    model = cuda_lib.CudaModel(agent)
    J = int(json.load(open(os.path.join(run, "info.json")))["config"]["online"]["mix_jacobi"])
    L = agent.config["ctx"]
    at = np.unique(np.round(np.linspace(train + L + 2, len(tick) - 3, starts)).astype(int))     # the window's newest tick, by index
    pred = Predictor(run, agent, scale)
    plain, guess, same = [], [], 0
    for i in at:
        w = slice(i - (L - 2), i + 1)                                               # the L - 1 ticks of the window
        frames = [np.repeat(f[..., None], 3, -1) for f in seen[w]]
        offs = np.zeros((L - 1, len(learn), delta.shape[-1]), np.float32)
        offs[:-1, learn] = delta[w][:-1]                                             # the newest tick has none yet: its correction needs the next real frame
        a = free_dream(model, frames, drv[w], length, J, delta=list(offs))
        b = free_dream(model, frames, drv[w], length, J, delta=list(offs), predict=pred)
        same += int((a[0] == seen[i + 1]).all())                                    # the life's own next dream
        plain.append(a), guess.append(b)
    model.close()
    for which, d in (("plain", plain), (name, guess)):
        folder = os.path.join(run, "predict", which)
        os.makedirs(folder, exist_ok=True)
        shutil.copy(os.path.join(run, "info.json"), os.path.join(folder, "info.json"))
        np.savez_compressed(os.path.join(folder, "true_dreams.npz"), tick=tick[at], pred=np.array(d))
    json.dump(dict(dreams=len(at), length=length, first=int(tick[at[0]]), last=int(tick[at[-1]]), same=same, scale=scale),
              open(os.path.join(run, "predict", "check_%s.json" % name), "w"))
    print("%s: %d dreams of %d ticks from ticks %d to %d; the plain dream's first frame is the life's own next dream in %d of %d" % (
        os.path.basename(run.rstrip("/")), len(at), length, tick[at[0]], tick[at[-1]], same, len(at)))
    return same, len(at)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("fit")
    a.add_argument("runs", nargs="+")
    a.add_argument("--train", type=int, default=4000)
    a.add_argument("--ridge", type=float, default=1e-3)
    a = sub.add_parser("dream")
    a.add_argument("runs", nargs="+")
    a.add_argument("--starts", type=int, default=88)
    a.add_argument("--length", type=int, default=200)
    a.add_argument("--scale", type=float, default=1.0)
    a.add_argument("--name", default="guess")
    args = ap.parse_args()
    for run in args.runs:
        if args.cmd == "fit":
            fit(run, args.train, args.ridge)
        else:
            dream(run, args.starts, args.length, args.scale, args.name)


if __name__ == "__main__":
    main()
