"""Task 00139 (a life that never sees): what a model paints for the frame before it learns from it.

A life run with online.pred_score has, in its metrics, the summed squared error a frame of its picture of the current
frame (pred_err), of the last real frame (pred_copy) and of the mean of all frames so far (pred_mean); with
online.pred_record it keeps the real frame and the picture at its first and last ticks and at every pred_every-th
(RUN/pred_frames.npz: tick, real, pred).

    ./venv/bin/python pred_show.py table RUN [RUN ...]            the errors by ticks of life, and after it (Markdown)
    ./venv/bin/python pred_show.py after RUN [--ticks 2000]       (GPU) the last checkpoint frozen on the life's own world
                                                                  from 64 ticks before its end on: RUN/wm/after.json
    ./venv/bin/python pred_show.py curves RUN [RUN ...] -o PNG    the errors over the life, a panel a life
    ./venv/bin/python pred_show.py strip RUN -o PNG               the real frame and the picture at a few ticks
    ./venv/bin/python pred_show.py video RUN [RUN ...] -o MP4     the kept ticks as a time-lapse, a life a pair of panels

Task 00140 (a clock for an input, online.clock): the life replayed out of its last weights. The model with learning
off is given again what the life gave it at every tick from the first on (the clock of that tick) and paints each
tick's frame; the world is made again from the life's seed, so every picture stands beside the real frame of its tick.

    ./venv/bin/python pred_show.py replay RUN [--window chunk] [--body mean] [--decode mean] [--extra 2000]
                                                                  (GPU) RUN/wm/replay*.npz, replay*_frames.npz
    ./venv/bin/python pred_show.py replay RUN --how sliding chunk alone chunk+mean     several replays, the world made once
    ./venv/bin/python pred_show.py replayed RUN [RUN ...] [--window chunk] [--body mean] [--decode mean] [--by step]
                                                                  the replay's tables (Markdown)
    ./venv/bin/python pred_show.py film RUN[@HOW][:LABEL] ... -o MP4     stretches of the life: the clock, the world, each replay
    ./venv/bin/python pred_show.py filmstrip RUN[@HOW][:LABEL] ... -o PNG   the same at a few ticks
    ./venv/bin/python pred_show.py held RUN[@HOW][:LABEL] ... -o PNG     the things held in the replay over the life
    ./venv/bin/python pred_show.py ways RUN [RUN ...]             every replay made of the lives, the whole life in a row

HOW names a replay: words joined by '+', chunk, sliding or alone, meanbody, mean (CB_s1@chunk+mean).

An error is shown as the root of its mean a pixel, in grey levels (rms); skill is 1 - the picture's summed squared
error / the other's, so 0 is level with it and below 0 worse.
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

BACK = 64                       # `after` starts this many ticks before the life's end, where the kept frames are
LR = 0.0003                     # the watching configs' learning rate (a title names a larger one)
WINDOWS = ((1, 8), (9, 64), (65, 512), (513, 2000))   # ticks after the life's end, in the tables
BACKS = ((1, 8), (9, 64), (65, 512), (513, 4096), (4097, 32768), (32769, None))   # task 00140: ticks back from the life's last (it is 1)
OTHER = 500                     # the replay's control: each picture read against the world OTHER ticks later
HELD = 2.0                      # px: a thing found this near is held (wm_measures)


def name_of(run):
    """FL1S for FL1S_s1; another seed is named: FL1S, seed 2 (task 00143)."""
    base = os.path.basename(run.rstrip("/"))
    name, sep, seed = base.rpartition("_s")
    if not sep or not seed.isdigit():
        return base
    return name if seed == "1" else "%s, seed %s" % (name, seed)


def title_of(run):
    """EB: the court, with replay; ED1: the discs, no replay (from the life's own settings). A life that only dreams
    (online.mix = 1, task 00141) also says what its updates learn on: the life's running dream, or a dream made anew."""
    c = json.load(open(os.path.join(run, "info.json")))["config"]
    world = dict(breakout="the court", watch="the discs").get(c["env"].get("kind", ""), c["env"].get("kind", "the world"))
    lr = float(c.get("ppo", {}).get("lr", LR))
    fast = ", learning rate x%g" % round(lr / LR, 2) if lr > LR * 1.01 or 0 < lr < LR * 0.99 else ""   # (a smaller one too, task 00144; 0 is a run with learning off)
    dream, q = "", float(c["online"].get("mix") or 0.0)
    if q >= 1.0:
        dream = ", learns on its running dream" if c["online"].get("mix_live") else ", learns on a dream made anew"
    elif q > 0.0:   # task 00142: the mix below 1: so many pixels in a hundred are real, the rest the model's own
        real = 100.0 * (1.0 - q)
        dream = ", sees its frames" if real > 99.9 else ", %g real pixel%s in 100" % (round(real, 2), "" if round(real, 2) == 1 else "s")
    if float(c["online"].get("tok") or 0.0):   # task 00144: input tokens that learn, and their step
        fast += ", tokens learn %g" % float(c["online"]["tok"])
        again = int(c["online"].get("tok_again") or 0)   # the frame made again from the corrected tokens, so many times a tick
        fast += ", frame made again%s" % ("" if again == 1 else " x%d" % again) if again else ""
        fast += " and a last step" if c["online"].get("tok_last") else ""
        at_ = c["online"].get("tok_at") or []   # task 00145: the places of the window whose tokens take a step
        fast += ", corrected at place%s %s" % ("" if len(at_) == 1 else "s", " and ".join(str(v) for v in at_)) if at_ else ""
        rest = c["online"].get("tok_rest") or []   # rests: stretches of ticks in which no token is corrected
        fast += ", rests %g x 1..%d" % (rest[0], rest[1]) if rest else ""
    if float(c["online"].get("fast") or 0.0):   # task 00143: the fast weights' decay and step
        fast += ", fast weights %g x%g" % (float(c["online"]["fast"]), float(c["online"]["fast_k"]))
    return "%s: %s, %s%s%s" % (name_of(run), world, "no replay" if int(c["online"]["batch"]) == 1 else "with replay", dream, fast)


def metrics(run):
    """The life's rows that carry the picture's errors."""
    rows = [json.loads(x) for x in open(os.path.join(run, "metrics.jsonl"))]
    return [r for r in rows if "pred_err" in r]


def life_end(run):
    """The life's last tick: where its weights are frozen (online.freeze_at, task 00144), else its last step."""
    on = json.load(open(os.path.join(run, "info.json")))["config"]["online"]
    return int(on.get("freeze_at") or on["steps"])


def whole(run, after=1000):
    """The life after its first `after` ticks as one: the mean errors a frame (pred_err, pred_copy, pred_mean; every row
    is a mean over as many ticks), the number of its rows and of those in which the picture beats copy. A life whose
    weights are frozen at a tick (task 00144) ends there."""
    end = life_end(run)
    rows = [r for r in metrics(run) if after < r["step"] <= end]
    if not rows:
        return None
    return dict(pred_err=float(np.mean([r["pred_err"] for r in rows])), pred_copy=float(np.mean([r["pred_copy"] for r in rows])),
                pred_mean=float(np.mean([r["pred_mean"] for r in rows])), rows=len(rows),
                beats=int(sum(r["pred_err"] < r["pred_copy"] for r in rows)), first=min(r["step"] for r in rows), last=max(r["step"] for r in rows))


def rms(err, pixels):
    """The root of the mean squared error a pixel, in grey levels."""
    return float(np.sqrt(err / pixels))


def skill(err, other):
    return 1.0 - err / other if other > 0 else float("nan")


def pixels_of(run):
    c = json.load(open(os.path.join(run, "info.json")))["config"]["model"]
    return int(c["img"]) * int(c.get("img_w") or c["img"])


def f1(x):
    return "–" if x != x else "%.1f" % x


def f3(x):
    """A share: .456, 1.000."""
    if x != x:
        return "–"
    t = "%.3f" % x
    return t[1:] if t.startswith("0.") else t


def f2s(x):
    """A skill: +.12, −3.41 (a skill far below 0 is no share: two decimals)."""
    if x != x:
        return "–"
    t = "%.2f" % abs(x)
    t = t[1:] if t.startswith("0.") else t
    return ("−" if x < 0 else "") + t


def table(runs, at=(1000, 5000, 20000, 40000, 60000)):
    """Markdown: the picture's error in the life at some ticks (the 1,000 ticks before each), then after the life."""
    text = ["### In the life: the picture of a frame before the model learns from it\n",
            "| Life | Ticks | The picture, rms | Copy, rms | The mean frame, rms | Skill against copy | Skill against the mean frame |",
            "|---|---|---|---|---|---|---|"]
    for run in runs:
        px, rows = pixels_of(run), {r["step"]: r for r in metrics(run)}
        for st in at:
            if st in rows:
                r = rows[st]
                text.append("| %s | %dk | %s | %s | %s | %s | %s |" % (
                    name_of(run), st // 1000, f1(rms(r["pred_err"], px)), f1(rms(r["pred_copy"], px)), f1(rms(r["pred_mean"], px)),
                    f2s(skill(r["pred_err"], r["pred_copy"])), f2s(skill(r["pred_err"], r["pred_mean"]))))
        r = whole(run)
        if r:   # the life after its first 1,000 ticks as one
            text.append("| %s | all after 1k | %s | %s | %s | %s | %s |" % (
                name_of(run), f1(rms(r["pred_err"], px)), f1(rms(r["pred_copy"], px)), f1(rms(r["pred_mean"], px)),
                f2s(skill(r["pred_err"], r["pred_copy"])), f2s(skill(r["pred_err"], r["pred_mean"]))))
    court = [(run, court_things(run)) for run in runs if os.path.exists(os.path.join(run, "pred_frames.npz"))]
    court = [(run, t) for run, t in court if t]
    if court:
        text += ["", "### The court: the paddle and the ball in the pictures kept from tick 1,000 on\n",
                 "| Life | Pictures | With a paddle | The paddle's place off, median px | Within 2 px | Within 6 px | A paddle standing at its mean place: off, median px | With a ball pixel |",
                 "|---|---|---|---|---|---|---|---|"]
        for run, t in court:
            text.append("| %s | %d | %s | %s | %s | %s | %s | %s |" % (name_of(run), t["n"], f3(t["paddle"]), f1(t["off"]), f3(t["within2"]),
                                                                    f3(t["within6"]), f1(t["still"]), f3(t["ball"])))
    got = [(run, json.load(open(os.path.join(run, "wm", "after.json")))) for run in runs if os.path.exists(os.path.join(run, "wm", "after.json"))]
    if got:
        text += ["", "### After the life: the last weights frozen, on the life's own world as it goes on\n",
                 "| Life | Ticks after the end | The frozen picture, rms | Copy, rms | Skill against copy |", "|---|---|---|---|---|"]
        for run, a in got:
            px, t, e, c = pixels_of(run), np.array(a["tick"]), np.array(a["err"]), np.array(a["copy"])
            for lo, hi in ((-a["back"], 0),) + WINDOWS:
                m = (t >= lo) & (t <= hi)
                if m.any():
                    label = "the last %d of the life" % int(m.sum()) if hi == 0 else "%d to %s" % (lo, "{:,}".format(hi))
                    text.append("| %s | %s | %s | %s | %s |" % (name_of(run), label, f1(rms(e[m].mean(), px)), f1(rms(c[m].mean(), px)),
                                                                 f2s(skill(e[m].sum(), c[m].sum()))))
    return "\n".join(text) + "\n"


def court_things(run, first=1000):
    """The court: is the paddle in the kept pictures from tick `first` on, and where; is the ball? The paddle is read in
    its first row as the pixels above the level between the background and the paddle's grey, its place their mean
    column. n: the pictures read; paddle: the share with a paddle; off: the median px between the painted paddle's place
    and the real one's (within2, within6: the shares that near); still: the same for a paddle that stood at the real
    paddle's mean place (a picture that knows the scenery and not the present); ball: the share of the pictures with
    any pixel of the ball's zone above the level between the background and the ball's grey. None: not the court."""
    from world import make_config
    c = make_config(json.load(open(os.path.join(run, "info.json")))["config"]["env"])
    if getattr(c, "kind", "") != "breakout":
        return None
    z = np.load(os.path.join(run, "pred_frames.npz"))
    keep = (z["tick"] >= first) & (z["tick"] <= life_end(run))
    return court_read(c, z["real"][keep], z["pred"][keep])


LIFES = ("pred_frames.npz", "post_frames.npz")   # a life's own kept frames: its pictures, and (online.tok_again) the frames made again


def kept_things(run, first=1000, parts=3, frames="pred_frames.npz", after=False):
    """The reader on the pictures a life kept from tick `first` on (pred_frames.npz; task 00141): the life's world made
    again from its seed (lifes_world), every thing looked for in the picture of its tick (wm_measures.read_things:
    found, and held: within HELD px of its true place), and the same pictures read against the world OTHER ticks later
    (a picture that shows a thing at a usual place scores the same against both). Where the life kept every so many
    ticks (online.pred_every), only those are read, evenly over the life. Returns rows: the life's ticks in
    `parts` equal parts and as one ('all'), each with n (pictures), err, scene (the picture's and the scenery's error
    against the real frame, the summed squared error a frame; the scenery is every pixel's median over the life) and
    things[kind] = there, found, held, held_other.
    frames (task 00142): another file of the run with tick and pred, such as wm/dream_on_frames.npz (the last weights
    going on after the life's end): all its ticks are read, in the spans of ticks after the end that `after` uses.
    after (task 00144): the ticks a life kept after its weights were frozen (online.freeze_at), in the same spans.
    frames = "post_frames.npz" (task 00144, online.tok_again): the same ticks' frames as the model kept them, made again
    from the corrected tokens; read like the pictures, over the life or (after) after the freeze."""
    import wm_measures as W
    info = json.load(open(os.path.join(run, "info.json")))
    steps = life_end(run)                              # the life: up to the freeze, where there is one
    own = frames in LIFES and not after
    z = np.load(os.path.join(run, frames))
    last = steps if own else int(z["tick"].max())
    if not own:
        first = steps + 1 if after else int(z["tick"].min())
    keep = (z["tick"] >= first) & (z["tick"] <= last)
    every = int(info["config"]["online"].get("pred_every") or 0)
    if own and every and (keep & (z["tick"] % every == 0)).any():   # the ticks kept at even steps only: the life's last ticks, kept one by one, would weigh its end
        keep &= z["tick"] % every == 0
    tick, pred = z["tick"][keep].astype(int), z["pred"][keep]
    if not len(tick):
        raise ValueError("%s kept no picture from tick %d on" % (run, first))
    exam, checked = lifes_world(run, last + OTHER)
    real = exam.frames[0]
    scene = np.rint(np.median(real[:steps:max(1, steps // 6000)], 0)).astype(np.int64)
    mine = real[tick - 1].astype(np.int64)
    err, sce = ((pred.astype(np.int64) - mine) ** 2).sum((1, 2)), ((scene[None] - mine) ** 2).sum((1, 2))
    e0 = np.zeros(len(tick), int)
    dist, found, kinds = W.read_things(exam, e0, tick - 2, pred[:, None])              # the frame of tick t has index t - 1
    dist_o, found_o, _ = W.read_things(exam, e0, tick - 2 + OTHER, pred[:, None])
    dist, found, dist_o, found_o = dist[..., 0], found[..., 0], dist_o[..., 0], found_o[..., 0]
    if own:
        edges = np.linspace(first, steps, parts + 1)
        spans = [("%dk to %dk" % (round(edges[i] / 1000), round(edges[i + 1] / 1000)), edges[i], edges[i + 1]) for i in range(parts)]
    else:   # ticks after the life's end, both ends in
        spans = [("%d to %s after the end" % (a, "{:,}".format(min(b, last - steps))), steps + a, steps + b + 0.5) for a, b in WINDOWS if steps + a <= last]
    rows = []
    for label, lo, hi in spans + [("all", first, last)]:
        m = (tick >= lo) & (tick <= hi) if label == "all" or hi == last else (tick >= lo) & (tick < hi)
        r = dict(label=label, n=int(m.sum()), err=float(err[m].mean()), scene=float(sce[m].mean()), things={}, checked=checked)
        for kind in dict.fromkeys(kinds):
            j = [i for i, k in enumerate(kinds) if k == kind]
            there = np.isfinite(dist[j][:, m])
            there_o = np.isfinite(dist_o[j][:, m])
            f, d = found[j][:, m], np.nan_to_num(dist[j][:, m], nan=1e9)
            f_o, d_o = found_o[j][:, m], np.nan_to_num(dist_o[j][:, m], nan=1e9)
            r["things"][kind] = dict(there=int(there.sum()), found=float(f[there].mean()) if there.any() else float("nan"),
                                     held=float((f & (d <= HELD))[there].mean()) if there.any() else float("nan"),
                                     held_other=float((f_o & (d_o <= HELD))[there_o].mean()) if there_o.any() else float("nan"))
        rows.append(r)
    return rows


def things(runs, first=1000, frames="pred_frames.npz", after=False):
    """Markdown: kept_things of every life, a table a world."""
    got = [(run, kept_things(run, first, frames=frames, after=after)) for run in runs]
    text = []
    what = ("after the weights were frozen" if after else "kept from tick {:,} on".format(first) if frames in LIFES else "of `%s`" % frames)
    if frames == "post_frames.npz":
        what = "made again from the corrected tokens, " + what
    for kinds in dict.fromkeys(tuple(rows[0]["things"]) for _, rows in got):
        text += ["### The things in the pictures {}: {} (held: found within 2 px of the true place; the same "
                 "pictures against the world {} ticks later)\n".format(what, " and ".join("the " + k for k in kinds), OTHER),
                 "| Life | Ticks | Pictures | The picture, rms | The scenery, rms | " + " | ".join(
                     "The %s found | The %s held | Against the world %d ticks later" % (k, k, OTHER) for k in kinds) + " |",
                 "|---|---|---|---|---|" + "---|---|---|" * len(kinds)]
        for run, rows in got:
            if tuple(rows[0]["things"]) != kinds:
                continue
            px = pixels_of(run)
            for r in rows:
                text.append("| %s | %s | %d | %s | %s | %s |" % (name_of(run), r["label"], r["n"], f1(rms(r["err"], px)), f1(rms(r["scene"], px)),
                                                                " | ".join("%s | %s | %s" % (f3(r["things"][k]["found"]), f3(r["things"][k]["held"]),
                                                                                              f3(r["things"][k]["held_other"])) for k in kinds)))
        text.append("")
    return "\n".join(text)


TRAIL = ((0, 0.5, "under .5 px (it stands)"), (0.5, 4, ".5 to 4 px"), (4, 8, "4 to 8 px"), (8, None, "8 px or more"))


def px_signed(x):
    """A signed number of px: −6.7."""
    return "–" if x != x else ("−" if x < 0 else "") + "%.1f" % abs(x)


def trail(run, first=1000, world=None):
    """The court (task 00141): is the painted paddle behind the real one? The pictures a life kept from tick `first` on
    (at even steps where it kept every so many ticks), the painted paddle's place (paddle_place) beside the real one's,
    by how far the real paddle went in the 8 ticks up to the picture's tick (TRAIL; the life's world made again from
    its seed, or `world`: lifes_world's result for a life of the same seed and length). Returns None for another
    world, else rows (TRAIL's classes, then 'all': n, painted, off (median px), within2, behind: the painted place
    minus the real one along the way the real paddle is going, mean px; negative is where the real paddle was), nopad
    (the share of the pictures with no paddle, by third of the life) and frozen (the dream going on with the last
    weights, wm/dream_on_frames.npz, or None: ticks, frames (different ones), change (the share of the ticks whose
    frame is unlike the one before), painted, and the painted and the real paddle's lowest and highest place)."""
    from world import make_config
    info = json.load(open(os.path.join(run, "info.json")))
    c = make_config(info["config"]["env"])
    if getattr(c, "kind", "") != "breakout":
        return None
    steps = life_end(run)
    exam = (world or lifes_world(run, steps))[0]
    pad = exam.state["paddle"][0].astype(np.float64)                       # the real paddle's place at every tick (index tick - 1)
    z = np.load(os.path.join(run, "pred_frames.npz"))
    keep = (z["tick"] >= max(first, 9)) & (z["tick"] <= steps)
    every = int(info["config"]["online"].get("pred_every") or 0)
    if every and (keep & (z["tick"] % every == 0)).any():
        keep &= z["tick"] % every == 0
    tick, pred, real = z["tick"][keep].astype(int), z["pred"][keep], z["real"][keep]
    if (real != exam.frames[0, tick - 1]).any():
        raise ValueError("%s: the world given is not this life's" % run)
    pp, pr = paddle_place(c, pred), paddle_place(c, real)
    way = pad[tick - 1] - pad[tick - 9]                                    # the real paddle's way in the 8 ticks up to this one
    nan = float("nan")

    def row(s):
        d = np.abs(pp[s] - pr[s])
        ok = np.isfinite(d)
        along = ((pp[s] - pr[s]) * np.sign(way[s]))[ok & (way[s] != 0)]
        return dict(n=int(s.sum()), painted=float(ok.mean()) if s.any() else nan, off=float(np.median(d[ok])) if ok.any() else nan,
                    within2=float((d[ok] <= 2).mean()) if ok.any() else nan, behind=float(along.mean()) if len(along) else nan)

    rows = [dict(row((np.abs(way) >= lo) & ((np.abs(way) < hi) if hi else True)), label=label) for lo, hi, label in TRAIL]
    rows.append(dict(row(np.ones(len(tick), bool)), label="all"))
    edges = np.linspace(first, steps, 4)
    nopad = [float((~np.isfinite(pp[(tick >= edges[i]) & (tick <= edges[i + 1])])).mean()) if ((tick >= edges[i]) & (tick <= edges[i + 1])).any()
             else nan for i in range(3)]
    frozen = None
    p = os.path.join(run, "wm", "dream_on_frames.npz")
    if os.path.exists(p):
        f = np.load(p)
        fp, fr = paddle_place(c, f["pred"]), paddle_place(c, f["real"])
        some = np.isfinite(fp).any()
        frozen = dict(ticks=len(fp), frames=len({a.tobytes() for a in f["pred"]}), change=float((f["pred"][1:] != f["pred"][:-1]).any((1, 2)).mean()),
                      painted=float(np.isfinite(fp).mean()), lo=float(np.nanmin(fp)) if some else nan, hi=float(np.nanmax(fp)) if some else nan,
                      rlo=float(np.nanmin(fr)), rhi=float(np.nanmax(fr)))
    return dict(rows=rows, nopad=nopad, frozen=frozen)


def trails(runs, first=1000):
    """Markdown: trail of every court life named; lives of one seed and length share the world made again."""
    worlds, text = {}, ["### The court: is the painted paddle behind the real one? (the pictures kept from tick {:,} on)\n".format(first),
                        "| Life | The real paddle's way in the 8 ticks before | Pictures | With a paddle | The painted paddle off, median px | Within 2 px | "
                        "Behind (−) the real one along its way, mean px |", "|---|---|---|---|---|---|---|"]
    tail = []
    for run in runs:
        info = json.load(open(os.path.join(run, "info.json")))
        if info["config"]["env"].get("kind") != "breakout":
            continue
        key = (info["seed"], int(info["config"]["online"]["steps"]), json.dumps(info["config"]["env"], sort_keys=True))
        if key not in worlds:
            worlds[key] = lifes_world(run, key[1])
        r = trail(run, first, worlds[key])
        for x in r["rows"]:
            text.append("| %s | %s | %d | %s | %s | %s | %s |" % (name_of(run), x["label"], x["n"], f3(x["painted"]), f1(x["off"]), f3(x["within2"]),
                                                              px_signed(x["behind"])))
        tail.append("- %s: no paddle painted in %s of the pictures, by third of the life." % (name_of(run), ", ".join(f3(x) for x in r["nopad"])))
        if r["frozen"]:
            f = r["frozen"]
            tail.append("- %s: the dream going on with the last weights for %s ticks: %d different frames; its paddle between columns %s and %s, "
                        "the real one between %s and %s." % (name_of(run), "{:,}".format(f["ticks"]), f["frames"], f1(f["lo"]), f1(f["hi"]),
                                                             f1(f["rlo"]), f1(f["rhi"])))
    return "\n".join(text + [""] + tail) + "\n"


DREAM_AT = (1, 2, 4, 8, 16, 32, 64, 100, 128, 200)   # task 00144: the dreamed ticks a table shows


def dreams_read(run, when=None):
    """Task 00144, the true dream (the owner: "how long it will dream (without learning) until everything is collapsed"):
    the free dreams a life made (true_dreams.npz: the tick each starts after, and its frames [n, H, S, S]), read by
    dreamed tick against the life's own world as it really went on (lifes_world). when: "life", the dreams that start
    while the weights still learn (up to the freeze; online.dreams_from); "after", those after the freeze; None, all.
    Returns n, H, start; err, scene, copy [H]: the mean summed squared error a frame of the dreamed picture, of the
    scenery (every pixel's median over the life) and of the last real frame before the dream, held still; things[kind]:
    there, found, held, other [H] (the share of the dreams' things found, and held within HELD px, at that dreamed
    tick; other: held when read against the world OTHER ticks later; still: held by the last real frame before the
    dream, held still, read the same way: the floor, a thing that stays where it was), kept [n things x dreams] (how
    many dreamed ticks the thing is held from the first on before it is first lost), kept1 (the same of the things
    held at the first dreamed tick only); frames: the number of different frames a dream has, its mean over the dreams; last_change [n]:
    the last dreamed tick whose frame is not the one before it (1: the dream never changes)."""
    import wm_measures as W
    z = np.load(os.path.join(run, "true_dreams.npz"))
    start, pred = z["tick"].astype(int), z["pred"]
    steps = life_end(run)
    if when:
        pick = start <= steps if when == "life" else start > steps
        start, pred = start[pick], pred[pick]
    if not len(start):
        raise ValueError("%s: no free dream %s" % (run, {"life": "while the weights learn", "after": "after the freeze"}.get(when, "")))
    n, H = pred.shape[:2]
    exam, checked = lifes_world(run, int(start.max()) + H + OTHER)
    real = exam.frames[0]
    scene = np.rint(np.median(real[:steps:max(1, steps // 6000)], 0)).astype(np.int64)
    at = start[:, None] + np.arange(H)[None]                         # the frame index of dreamed tick h = 1.. is start + h - 1
    mine = real[at].astype(np.int64)
    sq = lambda a: ((a - mine) ** 2).sum((2, 3)).mean(0)             # noqa: E731
    err, sce, cop = sq(pred.astype(np.int64)), sq(scene[None, None]), sq(real[start - 1].astype(np.int64)[:, None])
    e0 = np.zeros(n, int)
    dist, found, kinds = W.read_things(exam, e0, start - 1, pred)
    dist_o, found_o, _ = W.read_things(exam, e0, start - 1 + OTHER, pred)
    dist_s, found_s, _ = W.read_things(exam, e0, start - 1, np.repeat(real[start - 1][:, None], H, 1))   # the last real frame, held still
    change = (pred[:, 1:] != pred[:, :-1]).any((2, 3))                # [n, H - 1]: dreamed tick h + 2 is not tick h + 1
    out = dict(n=n, H=H, start=start, err=err, scene=sce, copy=cop, things={}, checked=checked,
               frames=float(np.mean([len({f.tobytes() for f in d}) for d in pred])),
               last_change=np.array([int(np.flatnonzero(c_)[-1]) + 2 if c_.any() else 1 for c_ in change]))
    for kind in dict.fromkeys(kinds):
        j = [i for i, k in enumerate(kinds) if k == kind]
        there, there_o = np.isfinite(dist[j]), np.isfinite(dist_o[j])            # [things, n, H]
        held = found[j] & (np.nan_to_num(dist[j], nan=1e9) <= HELD)
        held_o = found_o[j] & (np.nan_to_num(dist_o[j], nan=1e9) <= HELD)
        held_s = found_s[j] & (np.nan_to_num(dist_s[j], nan=1e9) <= HELD)
        share = lambda a, m: np.array([a[..., h][m[..., h]].mean() if m[..., h].any() else np.nan for h in range(H)])   # noqa: E731
        lost = ~held & there                                                      # a thing that is not there is not lost
        kept = np.where(lost.any(-1), lost.argmax(-1), H).ravel()                 # the dreamed ticks before the first loss
        out["things"][kind] = dict(there=there.sum((0, 1)), found=share(found[j], there), held=share(held, there), other=share(held_o, there_o),
                                   still=share(held_s, there), kept=kept, kept1=kept[(held[..., 0] & there[..., 0]).ravel()])
    return out


COURSE_AT = (1, 2, 3, 4, 6, 8, 12, 16)


def dreams_course(run, when=None, H=16):
    """Task 00146: is a thing of a true dream behind the real one on its course? wm_measures.course_part on a life's
    true dreams (those of `when`): at dreamed tick h, every thing that keeps the course it had in the last two real
    frames; per kind, by tick: n, found, held, along (px along the course; below 0: behind), behind, ahead (the shares
    more than half a px off), aside, travel (the way gone as a share of the true way: 1 keeps the speed, 0 stands)."""
    import wm_measures as W
    z = np.load(os.path.join(run, "true_dreams.npz"))
    start, pred = z["tick"].astype(int), z["pred"]
    if when:
        m = start <= life_end(run) if when == "life" else start > life_end(run)
        start, pred = start[m], pred[m]
    exam, _ = lifes_world(run, int(start.max()) + H + 2)
    return W.course_part(None, exam, H, pred[:, :H], starts=(np.zeros(len(start), int), start - 1))


def dreams_courses(runs, when="life"):
    """Markdown: dreams_course of every life: the way gone and the px behind, by dreamed tick."""
    text = []
    for run in runs:
        c = dreams_course(run, when)
        at = [h for h in COURSE_AT if h <= min(len(o["n"]) for o in c.values())]     # a dream may be shorter than 16 ticks
        text += ["### %s: the true dream's things on their course (the dreams begun %s)\n" % (
                     name_of(run), {"life": "while the weights learn", "after": "after the freeze"}.get(when, "at any time")),
                 "| Thing | Measure | " + " | ".join("%d" % h for h in at) + " |", "|---|---|" + "---|" * len(at)]
        for kind, o in c.items():
            for name, key, fmt in (("on a straight course", "n", lambda v: "{:,}".format(int(v))), ("found", "found", lambda v: "{:,}".format(int(v))),
                                   ("the way gone, share of the true way", "travel", f2s), ("along the course, px (below 0: behind)", "along", px_signed),
                                   ("more than half a px behind", "behind", f3), ("more than half a px ahead", "ahead", f3)):
                text.append("| the %s | %s | %s |" % (kind, name, " | ".join(fmt(o[key][h - 1]) if o[key][h - 1] == o[key][h - 1] else "" for h in at)))
        text.append("")
    return "\n".join(text)


def dreams(runs):
    """Markdown: dreams_read of every life, by dreamed tick, and how long a thing is kept. A life with dreams both while
    its weights learn and after they are frozen has a table for each."""
    text = []
    for run in runs:
        start = np.load(os.path.join(run, "true_dreams.npz"))["tick"]
        both = (start <= life_end(run)).any() and (start > life_end(run)).any()
        for when in (("life", "after") if both else (None,)):
            text += dreams_text(run, dreams_read(run, when), {"life": ", while the weights learn", "after": ", the weights frozen"}.get(when, ""))
    return "\n".join(text)


def dreams_text(run, r, word=""):
    """The Markdown of one life's free dreams as dreams_read gives them."""
    text = []
    if True:
        px, kinds = pixels_of(run), list(r["things"])
        text += ["### %s: the true dream%s, %d dreams of %d ticks from ticks %s to %s (no learning, no correction of the tokens; a dream "
                 "has %.0f different frames in the mean)\n" % (name_of(run), word, r["n"], r["H"], "{:,}".format(int(r["start"].min())),
                                                                "{:,}".format(int(r["start"].max())), r["frames"]),
                 "| Dreamed tick | The dream, rms | The scenery, rms | The last real frame held still, rms | " + " | ".join(
                     "The %s held | By the still frame | Against the world %d ticks later" % (k, OTHER) for k in kinds) + " |",
                 "|---|---|---|---|" + "---|---|---|" * len(kinds)]
        for h in DREAM_AT:
            if h <= r["H"]:
                text.append("| %d | %s | %s | %s | %s |" % (h, f1(rms(r["err"][h - 1], px)), f1(rms(r["scene"][h - 1], px)), f1(rms(r["copy"][h - 1], px)),
                                                         " | ".join("%s | %s | %s" % (f3(r["things"][k]["held"][h - 1]), f3(r["things"][k]["still"][h - 1]),
                                                                                         f3(r["things"][k]["other"][h - 1])) for k in kinds)))
        text.append("")
        for k in kinds:
            kept, kept1 = r["things"][k]["kept"], r["things"][k]["kept1"]
            text.append("- The %s is kept from the dream's first tick on for a median of %d dreamed ticks (a quarter of the dreams: %d or fewer, "
                        "a quarter: %d or more); for 100 ticks or more in %s of the dreams.%s" % (
                            k, int(np.median(kept)), int(np.percentile(kept, 25)), int(np.percentile(kept, 75)), f3(float((kept >= 100).mean())),
                            " Of the %d that have it at their first tick: a median of %d ticks, the longest %d." % (
                                len(kept1), int(np.median(kept1)), int(kept1.max())) if len(kept1) else " None has it at its first tick."))
        last = r["last_change"]
        text.append("- A dream changes for the last time at a median of dreamed tick %d (a quarter: %d or sooner, a quarter: %d or later, the "
                    "latest: %d); after that it stands still." % (int(np.median(last)), int(np.percentile(last, 25)), int(np.percentile(last, 75)),
                                                                  int(last.max())))
        text.append("")
    return text


def looks(folder, first=200):
    """Task 00144: looks with frozen weights. Every finished run of `folder` (a life's last weights run on with
    ppo.lr = 0 and another rule for the tokens) read with the life's reader from tick `first` on: the tokens' step,
    the places that learn, how often the frame is made again, the picture's error and, for each thing, found, held and
    held by another tick's picture; where the frame is made again, its error and its things held. Markdown, a table a
    world."""
    import glob
    rows = {}
    for run in sorted(glob.glob(os.path.join(folder, "*", ""))):
        run = run.rstrip("/")
        if not os.path.exists(os.path.join(run, "ckpt_final.bin")):
            continue
        o = json.load(open(os.path.join(run, "info.json")))["config"]["online"]
        px, m = pixels_of(run), [json.loads(x) for x in open(os.path.join(run, "metrics.jsonl"))][1:]
        r = kept_things(run, first=first)[-1]
        again = kept_things(run, first=first, frames="post_frames.npz")[-1] if os.path.exists(os.path.join(run, "post_frames.npz")) else None
        kinds = tuple(r["things"])
        cells = [os.path.basename(run), ("%g" % float(o.get("tok") or 0)), " and ".join(str(v) for v in (o.get("tok_at") or [])) or "all",
                 "%d" % int(o.get("tok_again") or 0), f1(rms(float(np.mean([x["pred_err"] for x in m])), px)),
                 f1(rms(float(np.mean([x["post_err"] for x in m])), px)) if again else ""]
        for k in kinds:
            t = r["things"][k]
            cells += [f3(t["found"]), f3(t["held"]), f3(t["held_other"]), f3(again["things"][k]["held"]) if again else ""]
        rows.setdefault(kinds, []).append(cells)
    text = []
    for kinds, body in rows.items():
        text += ["### Looks with frozen weights, read from tick {:,} on: {}\n".format(first, " and ".join("the " + k for k in kinds)),
                 "| Run | The tokens' step | The places that learn | Made again a tick | The picture, rms | The frame made again, rms | " + " | ".join(
                     "The %s found | The %s held | Another tick's | In the frame made again" % (k, k) for k in kinds) + " |",
                 "|---|---|---|---|---|---|" + "---|---|---|---|" * len(kinds)]
        text += ["| " + " | ".join(c) + " |" for c in body] + [""]
    return "\n".join(text)


REST_AT = (0, 1, 2, 3, 4, 6, 8, 12, 16)


def rests_read(run, first=1000):
    """Task 00144, a life with rests (online.tok_rest; rest_ticks.npz): the picture of a tick by the number of updates
    in a row before it in which no token took a step (0: the tokens were corrected at the tick before). Ticks from
    `first` to the life's end (the freeze). Returns {ticks without correction: (the ticks counted, the picture's mean
    summed squared error a frame)} and the share of the ticks in a rest."""
    z = np.load(os.path.join(run, "rest_ticks.npz"))
    rest, err = z["rest"].astype(int), z["err"].astype(np.float64)
    t = np.arange(max(first, 2), life_end(run) + 1)
    age = rest[t - 1]
    return {int(a): (int((age == a).sum()), float(err[t][age == a].mean())) for a in np.unique(age)}, float((rest[t] > 0).mean())


def rests(runs, first=1000):
    """Markdown: rests_read of every life, a row a life, a column a number of ticks without correction."""
    got = [(run, rests_read(run, first)) for run in runs]
    at = [a for a in REST_AT if any(a in r[0] for _, r in got)]
    text = ["### The picture by the ticks without correction before it (a life with rests; rms a pixel, the ticks counted in brackets)\n",
            "| Life | In a rest | " + " | ".join("%d" % a for a in at) + " |", "|---|---|" + "---|" * len(at)]
    for run, (r, share) in got:
        px = pixels_of(run)
        text.append("| %s | %s | %s |" % (name_of(run), f3(share), " | ".join("%s (%s)" % (f1(rms(r[a][1], px)), "{:,}".format(r[a][0])) if a in r else "" for a in at)))
    return "\n".join(text) + "\n"


def paddle_place(c, f):
    """The court's paddle in frames f [n, S, S]: the mean column of the pixels of its first row above the level between
    the background and the paddle's grey (nan: none)."""
    S = f.shape[-1]
    bright = f[:, int(c.paddle_y), c.wall:S - c.wall] > (c.bg + c.paddle_grey) / 2.0   # [n, columns inside the walls]
    n = bright.sum(1)
    return np.where(n > 0, (bright * np.arange(c.wall, S - c.wall)[None]).sum(1) / np.maximum(n, 1), np.nan)


def court_read(c, real, pred):
    """court_things on frames: the real ones [n, S, S] and the pictures of them."""
    S = real.shape[1]
    row = int(c.paddle_y)
    pr, pp = paddle_place(c, real), paddle_place(c, pred)
    both = (pr == pr) & (pp == pp)
    d = np.abs(pp[both] - pr[both])
    still = np.abs(pr[pr == pr] - np.nanmean(pr))
    zone = np.zeros((S, S), bool)
    zone[c.wall:row, c.wall:S - c.wall] = True
    zone[row + int(c.paddle_h):, c.wall:S - c.wall] = True
    return dict(n=int(len(real)), paddle=float((pp == pp).mean()), off=float(np.median(d)) if len(d) else float("nan"),
                within2=float((d <= 2).mean()) if len(d) else float("nan"), within6=float((d <= 6).mean()) if len(d) else float("nan"),
                still=float(np.median(still)), ball=float(((pred > (c.bg + c.ball_grey) / 2.0) & zone[None]).any((1, 2)).mean()))


def given_frames(run, info, frames, ticks, whole=False):
    """What a life gives its model for the world's frames [n, S, S] of its ticks [n], three channels: the clock of
    those ticks (online.clock, task 00140: nothing of the frames), black in the blind box (online.blind), else the
    frames. whole: the real frames, whatever the life gave."""
    from online import blind_frames, clock_frames, clock_steps
    on = info["config"]["online"]
    if on.get("clock") and not whole:
        d = np.load(os.path.join(run, "clock.npy")).astype(np.int64)
        if (d != clock_steps(info["seed"], *d.shape)).any():
            raise ValueError("%s: clock.npy is not the clock of seed %d" % (run, info["seed"]))
        return clock_frames(d, ticks)
    img = np.repeat(np.asarray(frames)[..., None], 3, -1)
    return blind_frames(img, on["blind"]) if on.get("blind") and not whole else img


def after(run, ticks=2000, step=None, chunk=64, decode="pair", whole=False):
    """The last checkpoint with learning off on the life's own world, from BACK ticks before the life's end on: at
    every tick its picture of the frame, made as the life made it (the window as the life saw it, the real bodies),
    against the real frame; and copy. Writes RUN/wm/after.json: tick (0: the life's last tick), err, copy (summed
    squared errors a frame). The world is lined up by the life's own last kept frame. decode 'mean': the picture as
    the expected value of every pixel, which shows a faint trace that the sharp decoding rounds away (after_mean.json).
    whole: a blind life's model shown the real frames for the first time, the window's and the earlier patches of the
    frame it paints (after_whole.json)."""
    import agent_lib
    import cuda_lib
    import wm_measures as W
    from lifetime import ckpt_name
    from online import DECODE, uni_frame
    info = json.load(open(os.path.join(run, "info.json")))
    steps = int(info["config"]["online"]["steps"])
    step = steps if step is None else int(step)
    back = min(BACK, step - 8)                       # a short life: as far back as it goes
    W.not_renewed(info["config"]["env"], "pred_show (a dream beside the life's own world)")
    exam = W.Exam(info["config"]["env"], seed=info["seed"], copies=1, skip=step - back, ticks=back + ticks + 8)
    z = np.load(os.path.join(run, "pred_frames.npz"))
    last = z["real"][list(z["tick"]).index(step)]
    hits = [i for i in range(max(0, back - 8), back + 8) if (exam.frames[0, i] == last).all()]
    if len(hits) != 1:
        raise ValueError("the life's frame of tick %d is found %d times in its own world near there" % (step, len(hits)))
    j = hits[0]                                      # the exam's index of the life's tick `step`
    agent = agent_lib.Agent.load(os.path.join(run, ckpt_name(step, 0, 1)))
    model = cuda_lib.CudaModel(agent)
    c = agent.config
    L, lay = c["ctx"], agent_lib.uni_layout(c)["patch"] - 1
    idx = np.arange(L - 1, exam.T)                   # every tick with a whole window before it
    img = given_frames(run, info, exam.frames[0], step + np.arange(exam.T) - j, whole)   # index j is the life's tick `step`
    err, cop = [], []
    for i in range(0, len(idx), chunk):
        t = idx[i:i + chunk]
        win = t[:, None] + np.arange(-(L - 1), 1)[None]                       # [n, L]: each tick's window
        o = model.forward_uni_step(img[win], exam.body[0][win], np.zeros(win.shape + (3,), np.float32), np.zeros(win.shape, np.uint8),
                                   L - 1, mode=DECODE[decode])
        pf = uni_frame(c, np.clip(o["values_t"][:, lay], 0.0, 1.0))[..., 0].astype(np.float64)
        real = exam.frames[0][t].astype(np.float64)
        err += ((pf - real) ** 2).sum((1, 2)).tolist()
        cop += ((exam.frames[0][t - 1].astype(np.float64) - real) ** 2).sum((1, 2)).tolist()
    model.close()
    agent.close()
    res = dict(run=os.path.basename(run.rstrip("/")), step=step, decode=decode, whole=bool(whole), back=int(-(idx - j).min()),
               tick=(idx - j).tolist(), err=err, copy=cop)
    os.makedirs(os.path.join(run, "wm"), exist_ok=True)
    p = os.path.join(run, "wm", "after%s%s.json" % ("_whole" if whole else "", "" if decode == "pair" else "_" + decode))
    json.dump(res, open(p + ".tmp", "w"))
    os.replace(p + ".tmp", p)
    return res


def dream_on(run, ticks=2000, start=None, mix=None):
    """A life with the mix (online.mix; at 1 a life that only dreams, task 00141) with its last weights and learning
    off: the life goes on. From the frames the model was given at the ctx - 1 ticks up to tick `start` (the life's
    last by default; mix_frames.npz, which holds the life's last online.mix_record ticks), every next frame is
    predicted and mixed as the life did it (online.mix_inputs: the prediction from the frames before as given, the
    real bodies; then every pixel the prediction's with probability `mix`, the real frame's otherwise), beside the
    life's own world as it goes on (lifes_world). No weight changes. mix (task 00142): the life's own by default; 1
    stops the real pixels, so that a life that had a few goes on as a dream only. The masks are drawn by a generator
    of the life's seed. Writes RUN/wm/after.json in `after`'s layout (tick 1..ticks after the life's end: the error of
    the prediction, of the picture, against the real frame) and RUN/wm/dream_on_frames.npz (tick, real, pred, seen:
    what was given, mask: 1 where a pixel given is the prediction's); with `mix` named: after_mixQ.json,
    dream_on_mixQ_frames.npz. Returns the predictions [ticks, S, S]."""
    import agent_lib
    import cuda_lib
    from lifetime import ckpt_name
    from online import mix_inputs
    info = json.load(open(os.path.join(run, "info.json")))
    on = info["config"]["online"]
    steps = int(on["steps"])
    if not float(on.get("mix") or 0.0) > 0.0:
        raise ValueError("%s: only a life with the mix goes on this way (online.mix; at 1 a life that only dreams)" % run)
    q = float(on["mix"]) if mix is None else float(mix)
    if not 0.0 < q <= 1.0:
        raise ValueError("mix is a share of the pixels in (0, 1]")
    start = steps if start is None else int(start)
    exam, checked = lifes_world(run, start + ticks)
    real, body = exam.frames[0], exam.body[0]
    agent = agent_lib.Agent.load(os.path.join(run, ckpt_name(steps, 0, 1)))
    model = cuda_lib.CudaModel(agent)
    L = agent.config["ctx"]
    m = np.load(os.path.join(run, "mix_frames.npz"))
    have = {int(t): i for i, t in enumerate(m["tick"])}
    if any(t not in have for t in range(start - L + 2, start + 1)):
        raise ValueError("%s kept no frames as given at the %d ticks up to tick %d (online.mix_record)" % (run, L - 1, start))
    seen = [np.repeat(m["seen"][have[t]][..., None], 3, -1) for t in range(start - L + 2, start + 1)]
    rng = np.random.default_rng([int(info["seed"]), 0x0142])   # the masks; at mix = 1 no draw decides anything
    pred = np.zeros((ticks,) + real.shape[1:], np.uint8)
    given, mask = np.zeros_like(pred), np.zeros_like(pred)
    zero_a, zero_e = np.zeros((1, L, 3), np.float32), np.zeros((1, L), np.uint8)
    for k in range(ticks):                            # the tick start + 1 + k has index start + k
        i = start + k
        w_img = np.concatenate([np.stack(seen), np.repeat(real[i][None, ..., None], 3, -1)])[None]
        xi, hit, pr = mix_inputs(model, w_img, body[i - (L - 1):i + 1][None].astype(np.float32), zero_a, zero_e, rng, q,
                                 int(on.get("mix_jacobi", 2)), given=L - 1)
        pred[k], given[k], mask[k] = pr[0, -1, ..., 0], xi[0, -1, ..., 0], hit[0, -1]
        seen.append(xi[0, -1])
        del seen[:-(L - 1)]
    model.close()
    agent.close()
    r64 = real.astype(np.float64)
    err = ((pred.astype(np.float64) - r64[start:start + ticks]) ** 2).sum((1, 2)).tolist()
    cop = ((r64[start - 1:start + ticks - 1] - r64[start:start + ticks]) ** 2).sum((1, 2)).tolist()
    res = dict(run=os.path.basename(run.rstrip("/")), step=start, decode="pair", whole=False, back=0, tick=list(range(1, ticks + 1)), err=err,
               copy=cop, dream=True, mix=q)
    if start == steps:
        tail = "" if mix is None else "_mix%g" % q
        os.makedirs(os.path.join(run, "wm"), exist_ok=True)
        p = os.path.join(run, "wm", "after%s.json" % tail)
        json.dump(res, open(p + ".tmp", "w"))
        os.replace(p + ".tmp", p)
        p = os.path.join(run, "wm", "dream_on%s_frames.npz" % tail)
        np.savez_compressed(p + ".tmp.npz", tick=start + 1 + np.arange(ticks), real=real[start:start + ticks], pred=pred, seen=given, mask=mask)
        os.replace(p + ".tmp.npz", p)
    return pred


# ------------------------------------------------------------------ task 00140: the life replayed out of its last weights
def replay_name(window="sliding", body="lived", decode="pair"):
    return ("replay" + ("" if window == "sliding" else "_" + window) + ("" if body == "lived" else "_" + body + "body")
            + ("" if decode == "pair" else "_" + decode))


def grey_at_things(exam, frames, shift=0, chunk=1024):
    """What frames [T, S, S] hold where the things are: [things, T], the mean grey over the pixels each thing paints at
    tick index i + shift (nan: the thing is not there whole, or the index is past the world's end)."""
    T = len(frames)
    out = np.full((len(exam.things(np.zeros(1, int), np.zeros(1, int))), T), np.nan)
    for i in range(0, T - shift, chunk):
        j = np.arange(i, min(i + chunk, T - shift))
        ths = exam.things(np.zeros(len(j), int), j + shift)
        for k, th in enumerate(ths):
            m = th["shape"] & th["paintable"]
            n = m.sum((1, 2))
            out[k, j] = np.where(th["ok"] & (n > 0), (frames[j] * m).sum((1, 2)) / np.maximum(n, 1), np.nan)
    return out


def lifes_world(run, ticks):
    """The life's own world made again from its seed, from the life's first tick on: a wm_measures.Exam of one copy
    whose index i is tick i + 1, checked against every frame the life kept (pred_frames.npz, where there is one).
    Returns the exam and the number of kept frames checked."""
    import wm_measures as W
    info = json.load(open(os.path.join(run, "info.json")))
    W.not_renewed(info["config"]["env"], "pred_show (the life's own world made again)")
    exam = W.Exam(info["config"]["env"], seed=info["seed"], copies=1, skip=0, ticks=int(ticks))
    p, n = os.path.join(run, "pred_frames.npz"), 0
    if os.path.exists(p):
        z = np.load(p)
        keep = z["tick"] <= exam.T
        if (exam.frames[0, z["tick"][keep] - 1] != z["real"][keep]).any():
            raise ValueError("%s: the world made again from seed %d is not the life's (its kept frames differ)" % (run, info["seed"]))
        n = int(keep.sum())
    return exam, n


def replay(run, extra=2000, step=None, chunk=64, window="sliding", body="lived", decode="pair", world=None):
    """The life replayed out of its last weights (the owner, task 00140: "do a replay and video"). The model with
    learning off is given again, for every tick from the life's first on, what the life gave it (given_frames: with
    online.clock the clock of each tick, nothing of the world; the null moves) and paints each tick's frame from the
    token before each patch, as online.pred_score does in the life. `extra` ticks after the life's end follow: ticks
    it never lived. The world is made again from the life's seed (lifes_world), so every picture stands beside the
    real frame of its tick.

    window: how a tick's window is handed over.
      sliding  the tick and the ctx - 1 ticks before it, the picture read at the window's last step: as the life acts
               and as it scored its own pictures;
      chunk    the life cut into the chunks long-term memory holds (ticks 1..ctx, ctx + 1..2 ctx, ...), every tick's
               picture read at its own step of its chunk: the very windows the updates replayed;
      alone    every tick by itself, a window of one step with no tick before it: is a tick recalled from its own
               clock, or from the window it was stored in?
    body: 'lived' the body's real values, as the life gave them (in the court its hunger is the score); 'mean' their
    mean over the life at every tick, so that nothing of the world is given at all.

    decode: 'pair' the sharp picture; 'mean' every pixel's expected value, which keeps what the sharp decoding rounds
    away (a thing the model holds possible at a place shows there as a grey above the background's).

    Writes RUN/wm/<name>.npz (by tick: err, copy, mean, scene, other: the summed squared error a frame of the picture,
    of the last real frame, of the life's mean frame, of its median frame (the scenery), and of the picture against
    the real frame OTHER ticks later; the reader's dist and found for every thing, and the same against the world
    OTHER ticks later; grey, grey_other, grey_scene: the picture's mean grey where each thing is, where it is OTHER
    ticks later, and the scenery's there; the court's painted ball and paddle) and RUN/wm/<name>_frames.npz (tick,
    real, pred). world: lifes_world's result for this life and length, to make the world once for several replays."""
    import agent_lib
    import cuda_lib
    import wm_measures as W
    from lifetime import ckpt_name
    from online import DECODE, uni_frame
    from world import make_config
    if window not in ("sliding", "chunk", "alone") or body not in ("lived", "mean"):
        raise ValueError("window is 'sliding', 'chunk' or 'alone', body 'lived' or 'mean'")
    info = json.load(open(os.path.join(run, "info.json")))
    steps = int(info["config"]["online"]["steps"])
    step = steps if step is None else int(step)
    exam, checked = world or lifes_world(run, steps + int(extra))
    if exam.T != steps + int(extra):
        raise ValueError("the world given has %d ticks, not %d" % (exam.T, steps + int(extra)))
    T, real = exam.T, exam.frames[0]
    tick = np.arange(1, T + 1)
    img = given_frames(run, info, real, tick)
    bod = exam.body[0].copy()
    if body == "mean":
        bod[:] = exam.body[0][:steps].mean(0)
    act, es = np.zeros((T, 3), np.float32), np.zeros(T, np.uint8)
    es[0] = 1                                         # the life's first tick starts its only episode
    agent = agent_lib.Agent.load(os.path.join(run, ckpt_name(step, 0, 1)))
    model = cuda_lib.CudaModel(agent)
    c = agent.config
    L, lay = c["ctx"], agent_lib.uni_layout(c)["patch"] - 1
    pred = np.zeros_like(real)

    def paint(win, t):                                # windows [n, k] of indices: the picture of their step t
        o = model.forward_uni_step(img[win], bod[win], act[win], es[win], t, mode=DECODE[decode])
        return uni_frame(c, np.clip(o["values_t"][:, lay], 0.0, 1.0))[..., 0]

    if window == "sliding":
        for i in range(min(L - 1, T)):                # the life's first ticks: the window is what there is
            pred[i] = paint(np.arange(i + 1)[None], i)[0]
        idx = np.arange(L - 1, T)
        for j in range(0, len(idx), chunk):
            t = idx[j:j + chunk]
            pred[t] = paint(t[:, None] + np.arange(-(L - 1), 1)[None], L - 1)
    elif window == "alone":
        for j in range(0, T, chunk * L):              # as many tokens a pass as the windows of ctx steps have
            t = np.arange(j, min(j + chunk * L, T))
            pred[t] = paint(t[:, None], 0)
    else:
        first = np.arange(T // L) * L
        for j in range(0, len(first), chunk):
            w = first[j:j + chunk, None] + np.arange(L)[None]
            for k in range(L):
                pred[w[:, k]] = paint(w, k)
        if T % L:                                     # the ticks left over: a shorter chunk
            w = np.arange(T - T % L, T)[None]
            for k in range(w.shape[1]):
                pred[w[0, k]] = paint(w, k)[0]
    model.close()
    agent.close()

    def sq(a, b):                                     # the summed squared error a frame (whole grey levels), in parts
        out = []
        for i in range(0, len(b), 4096):
            d = a[i:i + 4096].astype(np.int16) - b[i:i + 4096]
            out.append(np.einsum("ijk,ijk->i", d, d, dtype=np.int64))
        return np.concatenate(out).astype(np.float64)

    nan = np.full(T, np.nan)
    err = sq(pred, real)
    cop = np.concatenate([[np.nan], sq(real[:-1], real[1:])])
    mean_frame = np.rint(real[:steps].mean(0, dtype=np.float64)).astype(np.uint8)
    scene_frame = np.rint(np.median(real[:steps:max(1, steps // 6000)], 0)).astype(np.uint8)   # the scenery: every pixel's median
    mean, scene = sq(np.broadcast_to(mean_frame, real.shape), real), sq(np.broadcast_to(scene_frame, real.shape), real)
    other = nan.copy()
    if T > OTHER:
        other[:T - OTHER] = sq(pred[:T - OTHER], real[OTHER:])
    e0, s0 = np.zeros(1, int), np.array([-1])
    dist, found, kinds = W.read_things(exam, e0, s0, pred[None])
    dist, found = dist[:, 0], found[:, 0]                                             # [things, T]
    dist_o, found_o = np.full(dist.shape, np.nan), np.zeros(found.shape, bool)
    if T > OTHER:                                     # each picture read against the things OTHER ticks later
        d_, f_, _ = W.read_things(exam, e0, s0, np.roll(pred, OTHER, 0)[None])
        dist_o[:, :T - OTHER], found_o[:, :T - OTHER] = d_[:, 0, OTHER:], f_[:, 0, OTHER:]
    res = dict(tick=tick, err=err, copy=cop, mean=mean, scene=scene, other=other, dist=dist, found=found, dist_other=dist_o,
               found_other=found_o, kinds=np.array(kinds), steps=steps, step=step, checked=checked, pixels=real[0].size,
               grey=grey_at_things(exam, pred), grey_other=grey_at_things(exam, pred, OTHER),
               grey_scene=grey_at_things(exam, np.broadcast_to(scene_frame, real.shape)))
    cfg = make_config(info["config"]["env"])
    if exam.kind == "breakout":
        b = W.court_balls(exam, pred[None])
        res.update(blob=np.array(b["ball"]) > 0.5, bright=np.array(b["any"]) > 0.5,
                   pad_real=paddle_place(cfg, real), pad_pred=paddle_place(cfg, pred))
    os.makedirs(os.path.join(run, "wm"), exist_ok=True)
    name = replay_name(window, body, decode)
    for tail, data in (("", res), ("_frames", dict(tick=tick, real=real, pred=pred))):
        p = os.path.join(run, "wm", name + tail + ".npz")
        np.savez_compressed(p + ".tmp.npz", **data)
        os.replace(p + ".tmp.npz", p)
    return res


def replay_windows(steps, tick):
    """[(label, mask)] over a replay's ticks: the whole life, then by ticks back from its last tick (which is 1 back),
    then the ticks after its end."""
    back, past = steps - tick + 1, tick - steps
    out = [("the whole life", back >= 1)]
    for lo, hi in BACKS:
        m = (back >= lo) & ((back <= hi) if hi else True)
        if m.any():
            out.append(("the last %d ticks" % hi if lo == 1 else "{:,} to {:,} back".format(lo, hi) if hi else "{:,} back and more".format(lo), m))
    for lo, hi in WINDOWS:
        m = (past >= lo) & (past <= hi)
        if m.any():
            out.append(("{:,} to {:,} after the end".format(lo, hi), m))
    return out


def follows(a, b):
    """How one place follows another over ticks: their correlation where both are there (nan: too few, or one stands)."""
    ok = (a == a) & (b == b)
    if ok.sum() < 3 or np.std(a[ok]) == 0 or np.std(b[ok]) == 0:
        return float("nan")
    return float(np.corrcoef(a[ok], b[ok])[0, 1])


def replay_read(run, window="sliding", body="lived", decode="pair", masks=None):
    """A replay's numbers by window of ticks: a list of dicts (label, n, the errors as rms a pixel, and by kind of
    thing the ticks it is there, the shares found and held, the same against the world OTHER ticks later; the
    court: the pictures with a painted ball and with a painted paddle, the paddle's place off, and how the painted
    place follows the real one over the window's ticks: their correlation, and against the paddle OTHER ticks later)."""
    z = np.load(os.path.join(run, "wm", replay_name(window, body, decode) + ".npz"))
    steps, px, kinds = int(z["steps"]), int(z["pixels"]), [str(k) for k in z["kinds"]]
    rows = []
    for label, m in (masks(steps, z["tick"]) if masks else replay_windows(steps, z["tick"])):
        r = dict(label=label, n=int(m.sum()), things={})
        for key in ("err", "copy", "mean", "scene", "other"):
            v = z[key][m]
            r[key] = rms(float(np.nanmean(v)), px) if (v == v).any() else float("nan")
        for kind in dict.fromkeys(kinds):
            i = [j for j, k in enumerate(kinds) if k == kind]
            d, f, do, fo = z["dist"][i][:, m], z["found"][i][:, m], z["dist_other"][i][:, m], z["found_other"][i][:, m]
            there, there_o = d == d, do == do
            r["things"][kind] = dict(there=int(there.sum()), found=float(f[there].mean()) if there.any() else float("nan"),
                           held=float((f & (d <= HELD))[there].mean()) if there.any() else float("nan"),
                           held_other=float((fo & (do <= HELD))[there_o].mean()) if there_o.any() else float("nan"))
            if "grey" in z:   # the picture's grey where the thing is, where it is OTHER ticks later, and the scenery's there
                g, go, gs = z["grey"][i][:, m], z["grey_other"][i][:, m], z["grey_scene"][i][:, m]
                r["things"][kind].update(grey=float(np.nanmean(g)) if (g == g).any() else float("nan"),
                                         grey_other=float(np.nanmean(go)) if (go == go).any() else float("nan"),
                                         grey_scene=float(np.nanmean(gs)) if (gs == gs).any() else float("nan"))
        if "blob" in z:
            ball = z["dist"][kinds.index("ball")][m]
            pr, pp = z["pad_real"][m], z["pad_pred"][m]
            both = (pr == pr) & (pp == pp)
            off = np.abs(pp[both] - pr[both])
            later = np.flatnonzero(m) + OTHER                                          # the same pictures beside the paddle OTHER ticks later
            later = later[later < len(z["tick"])]
            r.update(painted=float(z["blob"][m].mean()), painted_none=float(z["blob"][m][ball != ball].mean()) if (ball != ball).any() else float("nan"),
                     pad_painted=float((pp == pp).mean()), pad_off=float(np.median(off)) if len(off) else float("nan"),
                     pad_r=follows(pp, pr), pad_r_other=follows(z["pad_pred"][later - OTHER], z["pad_real"][later]))
        rows.append(r)
    return rows


def chunk_steps(steps, tick, L=8):
    """[(label, mask)]: the life's ticks by their step in their chunk of L (the chunks long-term memory holds)."""
    return [("step %d of its chunk" % (k + 1), (tick <= steps) & ((tick - 1) % L == k)) for k in range(L)]


def life_parts(steps, tick, n=12):
    """[(label, mask)]: the life's ticks in n equal parts, the oldest first."""
    edge = np.linspace(0, steps, n + 1).astype(int)
    return [("{:,} to {:,}".format(a + 1, b), (tick > a) & (tick <= b)) for a, b in zip(edge[:-1], edge[1:])]


def replayed(runs, window="sliding", body="lived", decode="pair", by="age"):
    """Markdown: the replays of some lives. by: 'age' (the whole life, by ticks back from its last tick, and after its
    end), 'step' (the life's ticks by their step in their chunk of 8), 'part' (the life in 12 equal parts)."""
    how = dict(sliding="each tick with the 7 before it, as the life acts", chunk="the chunks of 8 ticks as memory replays them",
               alone="each tick alone, no tick before it")[window]
    how += "" if body == "lived" else "; the body's values held at their mean"
    how += "" if decode == "pair" else "; the picture as every pixel's expected value"
    masks = dict(age=None, step=chunk_steps, part=life_parts)[by]
    ticks = dict(age="Ticks", step="Ticks of the life", part="Ticks of the life")[by]
    text = ["### The life replayed out of its last weights (%s)\n" % how,
            "| Life | %s | Frames | The replayed picture, rms | Against the world %d ticks later, rms | The scenery, rms | The mean frame, rms | Copy, rms |" % (ticks, OTHER),
            "|---|---|---|---|---|---|---|---|"]
    got = [(run, replay_read(run, window, body, decode, masks)) for run in runs
           if os.path.exists(os.path.join(run, "wm", replay_name(window, body, decode) + ".npz"))]
    for run, rows in got:
        for r in rows:
            text.append("| %s | %s | %s | %s | %s | %s | %s | %s |" % (name_of(run), r["label"], "{:,}".format(r["n"]), f1(r["err"]), f1(r["other"]),
                                                                    f1(r["scene"]), f1(r["mean"]), f1(r["copy"])))
    kinds = [k for k in ("paddle", "ball", "food", "poison") if any(k in rows[0]["things"] for _, rows in got)]
    for kind in kinds:
        grey = any("grey" in rows[0]["things"].get(kind, {}) for _, rows in got)
        text += ["", "### The %s in the replayed pictures (held: found within %d px of its true place; the same pictures against the world %d ticks later)\n" % (
            kind, int(HELD), OTHER),
            "| Life | %s | There | Found anywhere near | Held | Held, against the world %d ticks later |%s" % (
                ticks, OTHER, " The picture's grey where it is | Where it is %d ticks later | The scenery's grey there |" % OTHER if grey else ""),
            "|---|---|---|---|---|---|" + ("---|---|---|" if grey else "")]
        for run, rows in got:
            for r in rows:
                if kind in r["things"]:
                    k = r["things"][kind]
                    text.append("| %s | %s | %s | %s | %s | %s |" % (name_of(run), r["label"], "{:,}".format(k["there"]), f3(k["found"]), f3(k["held"]),
                                                              f3(k["held_other"]))
                                + (" %s | %s | %s |" % (f1(k["grey"]), f1(k["grey_other"]), f1(k["grey_scene"])) if grey else ""))
    if any("painted" in rows[0] for _, rows in got):
        text += ["", "### The court: what is painted\n",
                 "| Life | %s | Pictures with a ball | Pictures with a ball where the world has none | Pictures with a paddle | The paddle's place off, median px "
                 "| The painted paddle's place with the real one's, correlation | With the real one's %d ticks later |" % (ticks, OTHER),
                 "|---|---|---|---|---|---|---|---|"]
        for run, rows in got:
            for r in rows:
                if "painted" in r:
                    text.append("| %s | %s | %s | %s | %s | %s | %s | %s |" % (name_of(run), r["label"], f3(r["painted"]), f3(r["painted_none"]),
                                                                    f3(r["pad_painted"]), f1(r["pad_off"]), f2s(r["pad_r"]), f2s(r["pad_r_other"])))
    return "\n".join(text) + "\n"


WAYS = (("chunk", "lived", "pair"), ("sliding", "lived", "pair"), ("alone", "lived", "pair"), ("chunk", "mean", "pair"),
        ("sliding", "mean", "pair"), ("chunk", "lived", "mean"))


def way_name(window, body, decode):
    return (dict(chunk="in memory's chunks", sliding="as the life acts", alone="each tick alone")[window]
            + (", the body's values held" if body == "mean" else "") + (", as expected values" if decode == "mean" else ""))


def ways(runs):
    """Markdown: every replay made of some lives, the whole life in a row: the picture's error and the things held, a
    table a world (its kinds of things)."""
    text, got = [], {}
    for run in runs:
        for w in WAYS:
            if os.path.exists(os.path.join(run, "wm", replay_name(*w) + ".npz")):
                r = replay_read(run, *w)[0]
                got.setdefault(tuple(r["things"]), []).append((run, w, r))
    for kinds, rows in got.items():
        text += ["### The whole life, every way of replaying it: %s\n" % " and ".join("the " + k for k in kinds),
                 "| Life | The windows handed over | The replayed picture, rms | The scenery, rms |" + "".join(
                     " The %s held | Against the world %d ticks later |" % (k, OTHER) for k in kinds),
                 "|---|---|---|---|" + "---|---|" * len(kinds)]
        for run, w, r in rows:
            text.append("| %s | %s | %s | %s |" % (name_of(run), way_name(*w), f1(r["err"]), f1(r["scene"])) + "".join(
                " %s | %s |" % (f3(r["things"][k]["held"]), f3(r["things"][k]["held_other"])) for k in kinds))
        text.append("")
    return "\n".join(text)


def stretches_of(steps, last, span):
    """The stretches a film shows: the life's first ticks, its middle, its last ticks, and the ticks after its end."""
    out = [("the life's first ticks", 1), ("the middle of the life", max(1, steps // 2 - span // 2 + 1)), ("the life's last ticks", max(1, steps - span + 1))]
    if last >= steps + span:
        out.append(("after the life's end: ticks it never lived", steps + 1))
    return out


def panel_of(spec, window="sliding", body="lived", decode="pair"):
    """RUN[@HOW][:LABEL] -> (run, window, body, decode, label). HOW is words joined by '+': chunk, sliding or alone (how
    the windows are handed over), meanbody (the body's values held at their mean), mean (every pixel's expected value);
    what it does not say is as given. The label, if none: whose weights paint the panel and how."""
    run, _, label = spec.partition(":")
    run, _, how = run.partition("@")
    for word in [w for w in how.split("+") if w]:
        if word in ("chunk", "sliding", "alone"):
            window = word
        elif word == "meanbody":
            body = "mean"
        elif word in ("mean", "pair"):
            decode = word
        else:
            raise ValueError("a replay is named by chunk, sliding, alone, meanbody, mean: not '%s'" % word)
    if not label:
        label = "%s, %s" % (name_of(run), dict(chunk="in memory's chunks", sliding="as the life acts", alone="each tick alone")[window])
        label += (", body held" if body == "mean" else "") + (", expected values" if decode == "mean" else "")
    return run, window, body, decode, label


def film_parts(specs, window, body, decode):
    """The panels' replays (panel_of) and their lives' settings; the lives must share their world."""
    panels = [panel_of(sp, window, body, decode) for sp in specs]
    zs = [np.load(os.path.join(r, "wm", replay_name(w, b, d) + "_frames.npz")) for r, w, b, d, _ in panels]
    info = json.load(open(os.path.join(panels[0][0], "info.json")))
    tick, real = zs[0]["tick"], zs[0]["real"]
    if any(len(z["tick"]) != len(tick) or (z["real"] != real).any() for z in zs[1:]):
        raise ValueError("the lives do not share their world")
    shown = [("the world", real)] + [(p[4], z["pred"]) for p, z in zip(panels, zs)]
    if info["config"]["online"].get("clock"):
        shown.insert(0, ("what the model is given", given_frames(panels[0][0], info, None, tick)[..., 0]))
    return shown, len(zs), tick, int(info["config"]["online"]["steps"])


def film(specs, path, span=160, scale=3, fps=12, window="sliding", body="lived", decode="pair", stretches=None):
    """The video of a replay: for stretches of the life (stretches_of, or [(title, first tick)]) what the model is
    given (the clock, where the life had one), the world's own film, and the replayed pictures of every panel
    (panel_of: RUN[@HOW][:LABEL]). Returns the number of frames."""
    from PIL import Image, ImageDraw
    import wm_video as V
    panels, n, tick, steps = film_parts(specs, window, body, decode)
    stretches = stretches or stretches_of(steps, int(tick[-1]), span)
    S = panels[0][1].shape[1] * scale
    PAD, GAP, TOP, HEAD = 10, 8, 46, 22
    w, h = 2 * PAD + len(panels) * S + (len(panels) - 1) * GAP, 2 * PAD + TOP + HEAD + S
    w, h = w + (-w) % 8, h + (-h) % 8                 # the encoder's blocks
    f, small = V.font(14), V.font(12)

    def one(title, t):
        im = Image.new("RGB", (w, h), (17, 17, 17))
        d = ImageDraw.Draw(im)
        d.text((PAD, PAD - 2), title, font=f, fill=(235, 235, 235))
        d.text((PAD, PAD + 18), "tick {:,}".format(int(t)) + (" of {:,}".format(steps) if t <= steps else
                                                                 ": {:,} after the end".format(int(t) - steps)), font=f, fill=(240, 170, 80))
        for k, (lab, fr) in enumerate(panels):
            x = PAD + k * (S + GAP)
            d.text((x, PAD + TOP), lab, font=small, fill=(150, 150, 150) if k < len(panels) - n else (235, 235, 235))
            im.paste(Image.fromarray(np.repeat(fr[t - 1][..., None], 3, -1)).resize((S, S), Image.NEAREST), (x, PAD + TOP + HEAD))
        return np.asarray(im)

    def frames():
        for title, a in stretches:
            for t in range(a, min(a + span, int(tick[-1]) + 1)):
                for _ in range(fps if t == a else 1):     # a stretch's first tick stays a second
                    yield one(title, t)

    return V.write_mp4(path, frames(), fps)


def filmstrip(specs, path, ticks=None, scale=2, window="sliding", body="lived", decode="pair"):
    """Replays at a few ticks: what the model is given (a clock life), the real frame, and a row a panel (panel_of).
    Returns the ticks shown."""
    from PIL import Image, ImageDraw, ImageFont
    from readme_images import FONT, fit
    BG, INK, MUTED = (252, 252, 251), (11, 11, 11), (82, 81, 78)
    PAD, GAP, LEFT, HEAD = 8, 6, 132, 20
    rows, _, tick, steps = film_parts([specs] if isinstance(specs, str) else specs, window, body, decode)
    rows = [(dict({"what the model is given": "it is given", "the world": "the real frame"}).get(name, "replayed by " + name), fr) for name, fr in rows]
    # ticks at several steps of their chunks of 8, one of them (10,000) a chunk's last: there the two ways to hand a window over are one
    show = sorted({t for t in (ticks or (1, 100, 1001, 10000, steps // 2 + 3, steps - 996, steps - 3, steps + 100)) if 1 <= t <= int(tick[-1])})
    S = rows[0][1].shape[1] * scale
    im = Image.new("RGB", (2 * PAD + LEFT + len(show) * S + (len(show) - 1) * GAP, 2 * PAD + HEAD + len(rows) * S + (len(rows) - 1) * GAP), BG)
    d = ImageDraw.Draw(im)
    f = ImageFont.truetype(FONT, 12)
    for r, (name, _) in enumerate(rows):
        lines = name.split(", ")                              # whose weights, and under it how the window was handed over
        for k, line in enumerate(lines):
            d.text((PAD, PAD + HEAD + r * (S + GAP) + S // 2 - 8 * len(lines) + 16 * k), line, font=f, fill=INK if k == 0 else MUTED)
    for col, t in enumerate(show):
        x = PAD + LEFT + col * (S + GAP)
        d.text((x, PAD), "tick {:,}".format(t), font=f, fill=MUTED)
        for r, (_, fr) in enumerate(rows):
            y = PAD + HEAD + r * (S + GAP)
            im.paste(Image.fromarray(np.repeat(fr[t - 1][..., None], 3, -1)).resize((S, S), Image.NEAREST), (x, y))
            d.rectangle((x - 1, y - 1, x + S, y + S), outline=(230, 229, 225))
    fit(im, path)
    return show


def held_figure(specs, path, parts=24, window="sliding", body="lived", decode="pair"):
    """The things held in the replays, over the life: a panel a kind of thing, x the tick of the life, y the share of
    the ticks with the thing held (found within HELD px of its true place), in `parts` equal parts of the life. A line
    a replay (panel_of: RUN[@HOW][:LABEL], three at most so that their colours can be told apart), and dashed the
    first replay's pictures read against the world OTHER ticks later (what a picture of no particular tick scores)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from readme_images import COLORS, GRID, INK, MUTED_INK, SURFACE, save
    from wm_curves import spread
    panels = [panel_of(sp, window, body, decode) for sp in specs]
    if len(panels) > 3:
        raise ValueError("three replays at most in one figure")
    masks = lambda steps, tick: life_parts(steps, tick, parts)                          # noqa: E731
    got = [replay_read(r, w, b, d, masks) for r, w, b, d, _ in panels]
    steps = int(json.load(open(os.path.join(panels[0][0], "info.json")))["config"]["online"]["steps"])
    x = (np.linspace(0, steps, parts + 1)[:-1] + steps / parts / 2.0) / 1000.0
    kinds = [k for k in ("paddle", "ball", "food", "poison") if k in got[0][0]["things"]]
    fig, axs = plt.subplots(1, len(kinds), figsize=(4.7 * len(kinds), 3.3), dpi=100, facecolor=SURFACE, squeeze=False)
    for ax, kind in zip(axs[0], kinds):
        ends = []
        y = np.array([r["things"][kind]["held_other"] for r in got[0]])
        ax.plot(x, y, color=MUTED_INK, lw=1.2, ls=(0, (4, 2)))
        ends.append((x[-1], y[-1], "a picture of another tick", MUTED_INK))
        for k, (rows, pn) in enumerate(zip(got, panels)):
            y = np.array([r["things"][kind]["held"] for r in rows])
            ax.plot(x, y, color=COLORS[k], lw=2, solid_capstyle="round")
            ends.append((x[-1], y[-1], pn[4], COLORS[k]))
        ax.set_xlim(0, x.max() * 1.5)
        ax.set_ylim(0, 1)
        ax.set_title("the %s held in the replay" % kind, fontsize=9.5, color=INK, loc="left")
        ax.set_facecolor(SURFACE)
        ax.grid(axis="y", color=GRID, lw=1)
        ax.set_axisbelow(True)
        ax.set_xlabel("tick of the life, thousands", fontsize=9, color=MUTED_INK)
        ax.tick_params(colors=MUTED_INK, labelsize=8.5, length=0)
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax._ends = ends
    axs[0][0].set_ylabel("share of the ticks, within %d px" % int(HELD), fontsize=9, color=MUTED_INK)
    fig.tight_layout()
    fig.canvas.draw()
    for ax in axs[0]:
        ax.set_xticks([t for t in ax.get_xticks() if 0 <= t <= steps / 1000.0])       # the room right of the life is the labels'
        pts = [ax.transData.transform((xe, ye))[1] * 72.0 / fig.dpi for xe, ye, _, _ in ax._ends]
        placed = spread(pts, 9.0)
        low = ax.transData.transform((0, 0))[1] * 72.0 / fig.dpi + 4.0                # no label below the axis
        lift = max(0.0, low - min(placed))
        for (xe, ye, text, col), y0, y1 in zip(ax._ends, pts, placed):
            ax.annotate(text, xy=(xe, ye), xytext=(5, y1 + lift - y0), textcoords="offset points", va="center", ha="left", fontsize=8, color=col)
    save(fig, path)
    return path


def curves(runs, path):
    """A panel a life: the error over the life, the picture (a colour) beside copy and the mean frame (grey, each with
    its label at the line's end)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from readme_images import COLORS, GRID, INK, MUTED_INK, SURFACE, save
    from wm_curves import spread
    cols = min(3, len(runs))
    nrow = -(-len(runs) // cols)
    fig, axs = plt.subplots(nrow, cols, figsize=(9.4, 3.1 * nrow), dpi=100, facecolor=SURFACE, squeeze=False)
    for ax in axs.ravel()[len(runs):]:
        ax.set_visible(False)
    for ax, run in zip(axs.ravel(), runs):
        px, rows = pixels_of(run), metrics(run)
        x = np.array([r["step"] for r in rows]) / 1000.0
        ends = []
        for key, label, style in (("pred_copy", "copy", dict(color=MUTED_INK, lw=1.2, ls=(0, (4, 2)))),
                                  ("pred_mean", "mean frame", dict(color=MUTED_INK, lw=1.2, ls=(0, (1, 2)))),
                                  ("pred_err", "its picture", dict(color=COLORS[0], lw=2, solid_capstyle="round"))):
            y = np.array([rms(r[key], px) for r in rows])
            ax.plot(x, y, **style)
            ends.append((x[-1], y[-1], label))
        ax.set_xlim(0, x.max() * 1.42)
        ax.set_ylim(bottom=0)
        head, _, tail = title_of(run).partition(": ")
        parts = tail.split(", ")                      # the world, the update; what a dream life learns on goes on a line of its own
        lines = [head, ", ".join(parts[:2])]          # the name; the world and the update; then what else it is, in lines a panel can hold
        for part in parts[2:]:
            if len(lines) > 2 and len(lines[-1]) + len(part) + 2 <= 40:
                lines[-1] += ", " + part
            else:
                lines.append(part)
        ax.set_title("\n".join(lines), fontsize=9.5, color=INK, loc="left")
        ax.set_facecolor(SURFACE)
        ax.grid(axis="y", color=GRID, lw=1)
        ax.set_axisbelow(True)
        ax.set_xlabel("ticks of life, thousands", fontsize=9, color=MUTED_INK)
        ax.tick_params(colors=MUTED_INK, labelsize=8.5, length=0)
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax._ends = ends
    for r in range(nrow):
        axs[r][0].set_ylabel("error a pixel, grey levels (rms)", fontsize=9, color=MUTED_INK)
    fig.tight_layout()
    fig.canvas.draw()
    for ax in axs.ravel()[:len(runs)]:
        pts = [ax.transData.transform((xe, ye))[1] * 72.0 / fig.dpi for xe, ye, _ in ax._ends]
        for (xe, ye, text), y0, y1 in zip(ax._ends, pts, spread(pts, 9.0)):
            ax.annotate(text, xy=(xe, ye), xytext=(5, y1 - y0), textcoords="offset points", va="center", ha="left", fontsize=8, color=MUTED_INK)
    save(fig, path)
    return path


def pick(tick, want=(1, 100, 1000, 10000, 30000)):
    """The kept ticks shown in a strip: those wanted that are there, and the life's last two."""
    have = [int(t) for t in tick]
    show = [t for t in want if t in have and t < have[-2]]
    return show + have[-2:]


def strip(run, path, scale=2):
    """The real frame over the model's picture of it, at a few ticks of the life. Returns the ticks shown."""
    from PIL import Image, ImageDraw, ImageFont
    from readme_images import FONT, fit
    BG, INK, MUTED = (252, 252, 251), (11, 11, 11), (82, 81, 78)
    PAD, GAP, LEFT, HEAD = 8, 6, 104, 20
    z = np.load(os.path.join(run, "pred_frames.npz"))
    tick, real, pred = z["tick"], z["real"], z["pred"]
    show = pick(tick)
    S = real.shape[1] * scale
    names = ("the real frame", "its picture")
    im = Image.new("RGB", (2 * PAD + LEFT + len(show) * S + (len(show) - 1) * GAP, 2 * PAD + HEAD + 2 * S + GAP), BG)
    d = ImageDraw.Draw(im)
    f = ImageFont.truetype(FONT, 12)
    for r, name in enumerate(names):
        d.text((PAD, PAD + HEAD + r * (S + GAP) + S // 2 - 7), name, font=f, fill=INK)
    for col, t in enumerate(show):
        i = list(tick).index(t)
        x = PAD + LEFT + col * (S + GAP)
        d.text((x, PAD), "tick {:,}".format(t), font=f, fill=MUTED)
        for r, a in enumerate((real[i], pred[i])):
            y = PAD + HEAD + r * (S + GAP)
            im.paste(Image.fromarray(np.repeat(a[..., None], 3, -1)).resize((S, S), Image.NEAREST), (x, y))
            d.rectangle((x - 1, y - 1, x + S, y + S), outline=(230, 229, 225))
    fit(im, path)
    return show


def sheet(runs, path, ticks=(1000, 10000, 20000, 30000, 40000, 50000, 59900, 60000), scale=2, labels=None):
    """Lives of one world side by side (task 00141): the real frame, and under it every life's picture of it, at some
    ticks all of them kept. Returns the ticks shown."""
    from PIL import Image, ImageDraw, ImageFont
    from readme_images import FONT, fit
    BG, INK, MUTED = (252, 252, 251), (11, 11, 11), (82, 81, 78)
    PAD, GAP, LEFT, HEAD = 8, 6, 190, 20
    zs = [np.load(os.path.join(r, "pred_frames.npz")) for r in runs]
    show = [int(t) for t in ticks if all(t in z["tick"] for z in zs)]
    if not show:
        raise ValueError("the lives kept none of these ticks together")
    at = [{int(t): i for i, t in enumerate(z["tick"])} for z in zs]
    real = zs[0]["real"]
    if any((z["real"][a[t]] != real[at[0][t]]).any() for z, a in zip(zs, at) for t in show):
        raise ValueError("the lives are not of one world")
    S = real.shape[1] * scale
    names = ["the real frame"] + list(labels or [title_of(r) for r in runs])
    im = Image.new("RGB", (2 * PAD + LEFT + len(show) * S + (len(show) - 1) * GAP, 2 * PAD + HEAD + len(names) * S + (len(names) - 1) * GAP), BG)
    d = ImageDraw.Draw(im)
    f, small = ImageFont.truetype(FONT, 12), ImageFont.truetype(FONT, 11)
    for r, name in enumerate(names):
        head, _, tail = name.partition(": ")
        y = PAD + HEAD + r * (S + GAP) + S // 2
        if tail:                                      # a life: its name, then what it is, a part a line
            parts = tail.split(", ")
            top = y - 7 * (len(parts) + 1)
            d.text((PAD, top), head, font=f, fill=INK)
            for k, part in enumerate(parts):
                d.text((PAD, top + 16 + 14 * k), part, font=small, fill=MUTED)
        else:
            d.text((PAD, y - 7), name, font=f, fill=INK)
    for col, t in enumerate(show):
        x = PAD + LEFT + col * (S + GAP)
        d.text((x, PAD), "tick {:,}".format(t), font=f, fill=MUTED)
        for r, a in enumerate([real[at[0][t]]] + [z["pred"][k[t]] for z, k in zip(zs, at)]):
            y = PAD + HEAD + r * (S + GAP)
            im.paste(Image.fromarray(np.repeat(a[..., None], 3, -1)).resize((S, S), Image.NEAREST), (x, y))
            d.rectangle((x - 1, y - 1, x + S, y + S), outline=(230, 229, 225))
    fit(im, path)
    return show


def dream_curves(runs, path, labels=None, when="life", upto=12):
    """Task 00145: how long a true dream holds its things. A panel a kind of thing: the share of the dreams' things held
    within HELD px by dreamed tick, a line a life (the colours in their fixed order, named in the legend), and in grey
    the same share for the last real frame held still (the first life's dreams' floor: a thing that stays where it
    was). when: "life" (the dreams begun while the weights learn), "after" or None (all)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from readme_images import COLORS, GRID, INK, MUTED_INK, SURFACE, save
    got = [dreams_read(run, when) for run in runs]
    kinds = list(got[0]["things"])
    labels = list(labels or [name_of(r) for r in runs])
    x = np.arange(1, upto + 1)
    fig, axs = plt.subplots(1, len(kinds), figsize=(9.4, 3.9), dpi=100, facecolor=SURFACE, squeeze=False)
    for ax, kind in zip(axs[0], kinds):
        ax.plot(x, got[0]["things"][kind]["still"][:upto], color=MUTED_INK, lw=1.3, ls=(0, (4, 2)), label="the last real frame, held still")
        for k, (r, label) in enumerate(zip(got, labels)):
            ax.plot(x, r["things"][kind]["held"][:upto], color=COLORS[k % len(COLORS)], lw=2, solid_capstyle="round", marker="o", ms=3.5, label=label)
        ax.set_title("the %s held within 2 px" % kind, fontsize=9.5, color=INK, loc="left")
        ax.set_xlabel("dreamed tick", fontsize=9, color=MUTED_INK)
        ax.set_xticks(x)
        ax.set_ylim(0, 1.02)
        ax.set_facecolor(SURFACE)
        ax.grid(axis="y", color=GRID, lw=1)
        ax.set_axisbelow(True)
        ax.tick_params(colors=MUTED_INK, labelsize=8.5, length=0)
        for sp in ax.spines.values():
            sp.set_visible(False)
    axs[0][0].set_ylabel("share of the dreams' things", fontsize=9, color=MUTED_INK)
    h, l = axs[0][0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=min(3, len(l)), frameon=False, fontsize=8.5, labelcolor=INK)
    fig.tight_layout(rect=(0, 0, 1, 1.0 - 0.07 * -(-len(l) // min(3, len(l)))))
    save(fig, path)
    return path


DREAM_SHEET = (1, 2, 3, 4, 6, 8, 16, 32, 64, 128, 200)


def dream_sheet(runs, path, pick=1, when=None, ticks=DREAM_SHEET, scale=2, labels=None, nth=None):
    """Task 00144: free dreams beside the world as it went on. For each of `pick` dreams (evenly over those of `when`:
    "life", begun while the weights learn; "after", after the freeze; None: all; or the dreams numbered `nth`, from 0):
    a row of the world's frames at some dreamed ticks and under it a row a life with its dream at those ticks. The lives
    must be of one world and have dreamt from the same ticks. Returns the start ticks of the dreams shown."""
    from PIL import Image, ImageDraw, ImageFont
    from readme_images import FONT, fit
    BG, INK, MUTED = (252, 252, 251), (11, 11, 11), (82, 81, 78)
    PAD, GAP, LEFT, HEAD = 8, 6, 190, 20
    got = []
    for run in runs:
        z = np.load(os.path.join(run, "true_dreams.npz"))
        start, pred = z["tick"].astype(int), z["pred"]
        if when:
            m = start <= life_end(run) if when == "life" else start > life_end(run)
            start, pred = start[m], pred[m]
        got.append((start, pred))
    start = got[0][0]
    if any(len(g[0]) != len(start) or (g[0] != start).any() for g in got):
        raise ValueError("the lives dreamt from different ticks")
    take = list(nth) if nth is not None else np.unique(np.round(np.linspace(0, len(start) - 1, min(pick, len(start)))).astype(int)).tolist()
    show = [h for h in ticks if h <= got[0][1].shape[1]]
    real = lifes_world(runs[0], int(start.max()) + max(show))[0].frames[0]
    S = real.shape[1] * scale
    names = list(labels or [title_of(r) for r in runs])
    rows = len(take) * (1 + len(runs))
    im = Image.new("RGB", (2 * PAD + LEFT + len(show) * S + (len(show) - 1) * GAP, 2 * PAD + HEAD + rows * S + (rows - 1) * GAP + (len(take) - 1) * 2 * GAP), BG)
    d = ImageDraw.Draw(im)
    f, small = ImageFont.truetype(FONT, 12), ImageFont.truetype(FONT, 11)
    for col, h in enumerate(show):
        d.text((PAD + LEFT + col * (S + GAP), PAD), "dreamed tick %d" % h, font=small, fill=MUTED)
    r = 0
    for n_, i in enumerate(take):
        t0 = int(start[i])
        for k in range(1 + len(runs)):
            y = PAD + HEAD + r * (S + GAP) + n_ * 2 * GAP
            mid = y + S // 2
            if k == 0:
                d.text((PAD, mid - 14), "the world", font=f, fill=INK)
                d.text((PAD, mid + 2), "after tick {:,}".format(t0), font=small, fill=MUTED)
            else:
                head, _, tail = names[k - 1].partition(": ")
                parts = tail.split(", ") if tail else []
                top = mid - 7 * (len(parts) + 1)
                d.text((PAD, top), head + ": its dream" if not parts else head, font=f, fill=INK)
                for j, part in enumerate(parts):
                    d.text((PAD, top + 16 + 14 * j), part, font=small, fill=MUTED)
            for col, h in enumerate(show):
                a = real[t0 + h - 1] if k == 0 else got[k - 1][1][i, h - 1]
                x = PAD + LEFT + col * (S + GAP)
                im.paste(Image.fromarray(np.repeat(a[..., None], 3, -1)).resize((S, S), Image.NEAREST), (x, y))
                d.rectangle((x - 1, y - 1, x + S, y + S), outline=(230, 229, 225))
            r += 1
    fit(im, path)
    return [int(start[i]) for i in take]


def video(runs, path, scale=3, fps=12, labels=None, cols=3, every=0, head=0, frames="pred_frames.npz", what=None):
    """The kept ticks as a time-lapse: for every life the real frame beside the model's picture, `cols` lives a row.
    Returns the number of frames. The lives must have kept the same ticks. every (task 00141): of the ticks after the
    first `head` and before the last `head` kept ones, only the multiples of `every` are shown (0: all).
    what (task 00144): the word over the second panel ("its picture"; "the frame made again" for post_frames.npz). A
    file of frames may bring its own: `caption` (a line a frame in place of the tick), `hold` (how many video frames a
    frame stays) and `what` (dream_frames writes them)."""
    from PIL import Image, ImageDraw
    import wm_video as V
    zs = [{key: z[key] for key in z.files} for z in (np.load(os.path.join(r, frames)) for r in runs)]
    tick = zs[0]["tick"]
    what = what or (str(zs[0]["what"]) if "what" in zs[0] else "the frame made again" if frames == "post_frames.npz" else "its picture")
    if any(len(z["tick"]) != len(tick) or (z["tick"] != tick).any() for z in zs):
        raise ValueError("the lives kept different ticks")
    show = np.arange(len(tick))
    if every:
        show = show[(show < head) | (show >= len(tick) - head) | (tick % every == 0)]
    S = zs[0]["real"].shape[1] * scale
    PAD, GAP, TOP, HEAD = 10, 8, 26, 40
    labels = labels or [title_of(r).split(": ", 1)[1] for r in runs]
    cols = min(cols, len(runs))
    nrow = -(-len(runs) // cols)
    block = 2 * S + GAP                                   # a life: the world and its picture
    w, h = 2 * PAD + cols * block + (cols - 1) * 3 * GAP, 2 * PAD + TOP + nrow * (HEAD + S) + (nrow - 1) * GAP
    w, h = w + (-w) % 8, h + (-h) % 8                     # the encoder's blocks
    f, small = V.font(13), V.font(12)

    def one(i):
        im = Image.new("RGB", (w, h), (17, 17, 17))
        d = ImageDraw.Draw(im)
        d.text((PAD, PAD - 2), str(zs[0]["caption"][i]) if "caption" in zs[0] else "tick {:,}".format(int(tick[i])), font=f, fill=(240, 170, 80))
        for k, z in enumerate(zs):
            x, y = PAD + (k % cols) * (block + 3 * GAP), PAD + TOP + (k // cols) * (HEAD + S + GAP)
            d.text((x, y), labels[k], font=small, fill=(235, 235, 235))
            d.text((x, y + 18), "the world", font=small, fill=(150, 150, 150))
            d.text((x + S + GAP, y + 18), what, font=small, fill=(150, 150, 150))
            for c, a in enumerate((z["real"][i], z["pred"][i])):
                im.paste(Image.fromarray(np.repeat(a[..., None], 3, -1)).resize((S, S), Image.NEAREST), (x + c * (S + GAP), y + HEAD))
        return np.asarray(im)

    hold = lambda i: 6 if (i < 8 or i >= len(tick) - 1) else 1          # noqa: E731   the first ticks and the last one stay a while
    if "hold" in zs[0]:
        hold = lambda i: int(zs[0]["hold"][i])                          # noqa: E731
    return V.write_mp4(path, (one(i) for i in show for _ in range(hold(i))), fps)


def dream_frames(run, pick=4, when=None, length=0):
    """Task 00144: some of a life's free dreams as a file of frames for `video` (RUN/wm/true_dream_frames.npz: tick,
    real, pred, caption, hold, what): `pick` dreams evenly over those of `when` ("life": begun while the weights learn,
    "after": after the freeze, None: all), each with the 8 real ticks before it (the world in both panels: the model
    was not given them) and then its dreamed ticks beside the world as it really went on. length: only so many
    dreamed ticks of each (0: all). Returns the start ticks of the dreams taken."""
    z = np.load(os.path.join(run, "true_dreams.npz"))
    start, pred = z["tick"].astype(int), z["pred"]
    end = life_end(run)
    if when:
        m = start <= end if when == "life" else start > end
        start, pred = start[m], pred[m]
    if not len(start):
        raise ValueError("%s: no free dream %s" % (run, when or ""))
    take = np.unique(np.round(np.linspace(0, len(start) - 1, min(pick, len(start)))).astype(int))
    H = min(length, pred.shape[1]) if length else pred.shape[1]
    exam, _ = lifes_world(run, int(start.max()) + H)
    real = exam.frames[0]
    out = dict(tick=[], real=[], pred=[], caption=[], hold=[])
    for n_, i in enumerate(take):
        t0 = int(start[i])
        word = "dream %d of %d, begun after tick %s%s" % (n_ + 1, len(take), "{:,}".format(t0), "" if end >= t0 or not when and end >= start.max()
                                                           else " (the weights frozen)")
        for t in range(t0 - 7, t0 + 1):                       # the 8 real ticks before it
            out["tick"].append(t), out["real"].append(real[t - 1]), out["pred"].append(real[t - 1])
            out["caption"].append(word + ": the world before it, tick {:,}".format(t)), out["hold"].append(2)
        for h in range(H):
            out["tick"].append(t0 + h + 1), out["real"].append(real[t0 + h]), out["pred"].append(pred[i, h])
            out["caption"].append(word + ": dreamed tick %d" % (h + 1)), out["hold"].append(4 if h < 8 else 1)
        out["hold"][-1] = 12
    os.makedirs(os.path.join(run, "wm"), exist_ok=True)
    np.savez_compressed(os.path.join(run, "wm", "true_dream_frames.npz"), tick=np.array(out["tick"]), real=np.array(out["real"]),
                        pred=np.array(out["pred"]), caption=np.array(out["caption"]), hold=np.array(out["hold"]), what=np.array("its dream"))
    return start[take].tolist()


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for cmd in ("table", "curves", "video", "ways", "things", "trail", "dreams", "rests", "course"):
        a = sub.add_parser(cmd)
        a.add_argument("runs", nargs="+")
        if cmd == "course":   # task 00146
            a.add_argument("--when", default="life", choices=["life", "after"])
        if cmd not in ("table", "ways", "things", "trail", "dreams", "rests", "course"):
            a.add_argument("-o", "--path", required=True)
        if cmd == "things":   # task 00142
            a.add_argument("--frames", default="pred_frames.npz", help="another file of frames in every run (wm/dream_on_frames.npz)")
            a.add_argument("--after", action="store_true", help="task 00144: the ticks kept after the weights were frozen")
        if cmd == "video":   # task 00141
            a.add_argument("--every", type=int, default=0, help="between the first and the last --head kept ticks, only the multiples of this")
            a.add_argument("--head", type=int, default=0)
            a.add_argument("--cols", type=int, default=3)
            a.add_argument("--frames", default="pred_frames.npz", help="the file of frames in every run (wm/dream_on_frames.npz: the frozen dream; "
                           "post_frames.npz: the frames made again)")
            a.add_argument("--labels", nargs="+", default=None, help="a label a life in place of its title")
    a = sub.add_parser("dream_video")   # task 00144: some free dreams beside the world as it went on
    a.add_argument("runs", nargs="+")
    a.add_argument("-o", "--path", required=True)
    a.add_argument("--pick", type=int, default=4, help="so many dreams, evenly over those there are")
    a.add_argument("--when", default=None, choices=["life", "after"], help="the dreams begun while the weights learn, or after the freeze")
    a.add_argument("--length", type=int, default=0, help="only so many dreamed ticks of each (0: all)")
    a.add_argument("--cols", type=int, default=3)
    a.add_argument("--labels", nargs="+", default=None, help="a label a life in place of its title")
    a = sub.add_parser("strip")
    a.add_argument("run")
    a.add_argument("-o", "--path", required=True)
    a = sub.add_parser("sheet")   # task 00141
    a.add_argument("runs", nargs="+")
    a.add_argument("-o", "--path", required=True)
    a.add_argument("--ticks", type=int, nargs="+", default=[1000, 10000, 20000, 30000, 40000, 50000, 59900, 60000])
    a.add_argument("--labels", nargs="+", default=None, help="a label a life in place of its title (task 00153)")
    a = sub.add_parser("dream_sheet")   # task 00144: free dreams beside the world, a picture
    a.add_argument("runs", nargs="+")
    a.add_argument("-o", "--path", required=True)
    a.add_argument("--pick", type=int, default=1)
    a.add_argument("--nth", type=int, nargs="+", default=None, help="the dreams with these numbers (from 0) in place of --pick")
    a.add_argument("--when", default=None, choices=["life", "after"])
    a.add_argument("--labels", nargs="+", default=None)
    a = sub.add_parser("looks")   # task 00144: runs with frozen weights in a folder
    a.add_argument("folder")
    a = sub.add_parser("dream_curves")   # task 00145: the things held by dreamed tick, a line a life
    a.add_argument("runs", nargs="+")
    a.add_argument("-o", "--path", required=True)
    a.add_argument("--when", default="life", choices=["life", "after"])
    a.add_argument("--upto", type=int, default=12)
    a.add_argument("--labels", nargs="+", default=None)
    a = sub.add_parser("dream_on")   # task 00141
    a.add_argument("runs", nargs="+")
    a.add_argument("--ticks", type=int, default=2000)
    a.add_argument("--mix", type=float, default=None, help="task 00142: another share of the prediction's pixels than the life's (1: the real pixels stop)")
    a = sub.add_parser("after")
    a.add_argument("run")
    a.add_argument("--ticks", type=int, default=2000)
    a.add_argument("--decode", default="pair", choices=["pair", "mean"])
    a.add_argument("--whole", action="store_true", help="a blind life's model shown the real frames for the first time")
    for cmd in ("replay", "replayed", "film", "filmstrip", "held"):   # task 00140
        a = sub.add_parser(cmd)
        a.add_argument("runs", nargs="+")
        a.add_argument("--window", default="sliding", choices=["sliding", "chunk", "alone"])
        a.add_argument("--body", default="lived", choices=["lived", "mean"])
        a.add_argument("--decode", default="pair", choices=["pair", "mean"], help="the sharp picture, or every pixel's expected value")
        if cmd == "replay":
            a.add_argument("--extra", type=int, default=2000, help="ticks after the life's end")
            a.add_argument("--how", nargs="+", default=[""], help="several replays of each life, the world made once: words joined by '+' "
                           "(chunk, sliding, alone, meanbody, mean), e.g. --how sliding chunk chunk+mean")
        if cmd == "replayed":
            a.add_argument("--by", default="age", choices=["age", "step", "part"])
        if cmd in ("film", "filmstrip", "held"):
            a.add_argument("-o", "--path", required=True)
        if cmd == "film":
            a.add_argument("--span", type=int, default=160, help="ticks a stretch")
            a.add_argument("--fps", type=int, default=12)
    args = ap.parse_args()
    if args.cmd == "table":
        print(table(args.runs))
    elif args.cmd == "ways":
        print(ways(args.runs))
    elif args.cmd == "things":
        print(things(args.runs, frames=args.frames, after=args.after))
    elif args.cmd == "dreams":
        print(dreams(args.runs))
    elif args.cmd == "rests":
        print(rests(args.runs))
    elif args.cmd == "course":
        print(dreams_courses(args.runs, args.when))
    elif args.cmd == "trail":
        print(trails(args.runs))
    elif args.cmd == "sheet":
        print("wrote", args.path, "ticks", sheet(args.runs, args.path, tuple(args.ticks), labels=args.labels))
    elif args.cmd == "dream_sheet":
        print("wrote", args.path, "dreams begun after ticks", dream_sheet(args.runs, args.path, args.pick, args.when, labels=args.labels, nth=args.nth))
    elif args.cmd == "looks":
        print(looks(args.folder))
    elif args.cmd == "dream_curves":
        print("wrote", dream_curves(args.runs, args.path, args.labels, args.when, args.upto))
    elif args.cmd == "dream_on":
        for run in args.runs:
            dream_on(run, args.ticks, mix=args.mix)
            r = json.load(open(os.path.join(run, "wm", "after%s.json" % ("" if args.mix is None else "_mix%g" % args.mix))))
            t, e, c = np.array(r["tick"]), np.array(r["err"]), np.array(r["copy"])
            print("%s: the dream going on with the last weights: " % r["run"] + "; ".join(
                "ticks %d..%d the picture %.1f, copy %.1f" % (lo, hi, rms(e[(t >= lo) & (t <= hi)].mean(), pixels_of(run)),
                                                              rms(c[(t >= lo) & (t <= hi)].mean(), pixels_of(run))) for lo, hi in WINDOWS), flush=True)
    elif args.cmd == "curves":
        print("wrote", curves(args.runs, args.path))
    elif args.cmd == "strip":
        print("wrote", args.path, "ticks", strip(args.run, args.path))
    elif args.cmd == "dream_video":
        took = [dream_frames(run, args.pick, args.when, args.length) for run in args.runs]
        print("dreams begun after ticks", took[0])
        print("wrote %s: %d frames" % (args.path, video(args.runs, args.path, cols=args.cols, frames="wm/true_dream_frames.npz", labels=args.labels)))
    elif args.cmd == "video":
        print("wrote %s: %d frames" % (args.path, video(args.runs, args.path, cols=args.cols, every=args.every, head=args.head,
                                                        frames=args.frames, labels=args.labels)))
    elif args.cmd == "replay":
        for run in args.runs:
            steps = int(json.load(open(os.path.join(run, "info.json")))["config"]["online"]["steps"])
            world = lifes_world(run, steps + args.extra)
            for how in args.how:
                _, window, body, decode, _ = panel_of(run + "@" + how, args.window, args.body, args.decode)
                r = replay(run, args.extra, window=window, body=body, decode=decode, world=world)
                lived = r["tick"] <= r["steps"]
                print("%s: %s of %d ticks (%d kept frames checked): the picture %.1f grey levels a pixel over the life, the scenery %.1f" % (
                    os.path.basename(run.rstrip("/")), replay_name(window, body, decode), int(lived.sum()), int(r["checked"]),
                    rms(r["err"][lived].mean(), int(r["pixels"])), rms(r["scene"][lived].mean(), int(r["pixels"]))), flush=True)
    elif args.cmd == "replayed":
        print(replayed(args.runs, args.window, args.body, args.decode, args.by))
    elif args.cmd == "film":
        print("wrote %s: %d frames" % (args.path, film(args.runs, args.path, args.span, fps=args.fps, window=args.window, body=args.body,
                                                        decode=args.decode)))
    elif args.cmd == "held":
        print("wrote", held_figure(args.runs, args.path, window=args.window, body=args.body, decode=args.decode))
    elif args.cmd == "filmstrip":
        print("wrote", args.path, "ticks", filmstrip(args.runs, args.path, window=args.window, body=args.body, decode=args.decode))
    else:
        r = after(args.run, args.ticks, decode=args.decode, whole=args.whole)
        t, e, c = np.array(r["tick"]), np.array(r["err"]), np.array(r["copy"])
        print("%s: the frozen picture after the life's end: " % r["run"] + "; ".join(
            "ticks %d..%d skill against copy %.2f" % (lo, hi, skill(e[(t >= lo) & (t <= hi)].sum(), c[(t >= lo) & (t <= hi)].sum())) for lo, hi in WINDOWS))


if __name__ == "__main__":
    main()
