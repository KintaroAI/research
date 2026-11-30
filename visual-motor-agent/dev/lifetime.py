"""One lifetime of the target architecture (../ARCHITECTURE.md, task 00020): the self actor of online.py, learning
on every tick, with parallel bodies early in life. No reward anywhere.

Every tick:
  1. Act. Each active body b = 0..N(tick)-1 reads its own last ctx real states (frames, drives, moves, command) and
     makes the move the model predicts (sampled); with probability eps it babbles instead (dx, dy ~ N(0, babble_sigma),
     a click with probability babble_click). One batched forward pass for all bodies.
  2. Each body's world steps; the transition goes into that body's short-term buffer and, chunk by chunk, through its
     gate into the long-term memory that all bodies share (online.py's GatedMemory and ChunkStore).
  3. Learn: one gradient step on the newest window of every active body plus batch - 1 windows replayed from
     long-term memory.

The same weights drive every body; bodies have no identity input. N(tick) is online.bodies for the first
online.bodies_hold ticks, then halves every online.bodies_halve ticks down to 1; body 0 lives on. With online.bodies=1
this is online.py's self actor with gated memory (the same checkpoints, bit for bit, without surprise gating).

Surprise gating (online.store_surprise > 0) for the universal model on the GPU (task 00028): a step's surprise is the
largest of its tokens' cross-entropies in the update that trained on it (as the newest window), each divided by its
slot's recent mean (GatedMemory.note_tokens). It is read on the next tick, after acting, when the GPU is idle.

Clogged acting (online.clog_act = 1, task 00086): each transformer also acts on its own damaged view; the world and memory stay clean.
Delayed copies (env.delays, task 00091): the frame is a composite of the view now and in the past (world/delay_world.py); in training the composite is the
input and the present, tiled, the target (online.delay_targets).
Outage (online.off = q, task 00089): each transformer is off q of the time, its own two-state chain with off spells of online.off_span ticks on average;
an off transformer makes no move and takes no update, and its ring skips the ticks it missed (no compute, gaps in its context, ages in ticks). Memory
keeps which transformers were on at each tick; in an update, a transformer's missed steps are no keys and carry no loss.
World schedule (online.env_sched, task 00094): world settings changed at given ticks, {"key": [[tick, value], ...]}, through
env.reconfigure, before that tick's move; only keys the world lists in RUNTIME (CircleWorld: food_show, inertia, inertia_drag). The
metrics carry env_<key>. The frozen tests and videos take inertia and inertia_drag at their last scheduled value (env_at_end).
Input noise (online.noise_in = q, task 00088): the model acts and trains on frames noised as env.noise does, one draw for all transformers; the world, memory and targets stay clean.
A clock for an input (online.clock = 1, task 00140): the frame the model is given is a clock (every pixel a counter with its own constant step, back to 0 when it would be 256 or more) and has nothing of the world in it; the targets and memory are the real frames, every stored step keeps its tick, and a replayed step is given the clock of its own tick (RUN/clock.npy: the steps).
Its own prediction mixed in (online.mix = q, task 00136): each pixel of every frame the model sees comes from its own prediction of that frame with probability q; the targets and memory are the real frames, and the mix is made again at every update. online.mix_noise = r (task 00137): besides, a share r of the pixels is a random grey. The fast weights (online.fast, task 00105) for a life given other frames than the real ones (task 00143): with one transformer the fast step is given the newest window as the update gave it (black, the mix, noise); with online.blind and the four pieces it is refused. Input tokens that learn (online.tok = eta, task 00144; with online.mix, online.mix_live and online.batch = 1): the input vectors of the frame's tokens of the last ctx ticks carry an offset that takes a step against the update's gradient at it after every update, and the next frame is dreamed from the corrected tokens; online.tok_again = n: after the tokens' step the frame the model keeps of the present tick is made again from the corrected tokens of the ticks before it, n times a tick (each further time after one more step of the tokens; RUN/post_frames.npz, metric post_err); online.tok_last = 1: after the last time one more step of the tokens on the window as kept (without it the new frame's tokens start the next tick without an offset); online.tok_rest = [p, k]: rests, with chance p a tick begins 1..k ticks in which no token takes a step while the weights learn as always (the owner: nothing else teaches the model to do without the correction; RUN/rest_ticks.npz: every tick's place in its rest, 0 outside one, and its picture's error); online.tok_at = [places] (task 00145, the owner: "correct every token only once"): only the tokens of these places of the window take a step at an update (8: the newest tick; none named: all); online.tok_dump = N (task 00146): the last N ticks' frames as given and the offsets their tokens left the window with (RUN/tok_dump.npz; tok_predict.py); online.freeze_at = N: from tick N + 1 on the weights take no step; online.dreams = [every, length]: after the freeze, or after tick online.dreams_from, free dreams from the present window (RUN/true_dreams.npz). A life that only dreams (online.mix = 1, task 00141): every pixel the model is given is its own; with online.pred_score its picture of a tick is that dreamed frame. online.mix_live = 1 (task 00141): an update's newest window is given the frames the model was given while it lived (the life's running dream), not a mix made again.
Clogged channels (online.clog = p, task 00085): about p of the patches of each step are damaged in each transformer's input, its own damage, drawn fresh each time a
window is used, some for the whole window and some for one step, black or speckled, while the target stays clean. Memory and acting stay clean.

Hunger ahead (online.future_k = k, task 00082): the hunger the move token learns to predict, and the instinct reads, is
the mean over the next k ticks, labelled in hindsight from real futures (the newest window ends k - 1 ticks back).
A bootstrapped value (online.value_gamma = g, task 00096): in place of that mean, (1 - g) sum_{i<n} g^i h_{j+i} + g^n vh_{j+n}, n =
online.value_n (default future_k) real ticks and then the model's own predicted label of the move taken at tick j + n (the
transformer that made the move; the mean of all if the rule mixes them), stored while acting; the newest window ends n ticks back.
online.value_refresh = 1 (task 00098): the tail is made fresh at every update instead, the mean over every transformer of its
predicted label of the move made at tick j + n (a forward pass without gradient over the windows that start n ticks later).

Command (online.goal=1): online.goal_mode = "relief" (vm-00006: its hunger if a hit follows within goal_k steps, else
0) or "delta" (the change of hunger over the next goal_k steps: relief positive, hazards and time negative). When
acting, the command is the current hunger: "relieve all of it".

Pieces (online.pieces = 1 with model.band_n = S >= 2, task 00059): S separate transformers, band_k = 0..S-1, live
one lifetime on one world and one body. Each acts as the universal model does (its own move prediction and instinct);
the body's move comes from theirs by online.piece_rule: mean; max (per axis, the proposal of the largest magnitude);
gain (the whole move of the piece whose instinct predicts the lowest next hunger after it); random (the whole move of
a piece drawn at random); council, veto (every piece scores every piece's move; the lowest mean, or lowest worst, is
made). Every piece's move token holds the move made. They share the experience
(one memory) and each takes its own gradient step on the same rows; piece k starts from seed + 7919 k. Checkpoints
ckpt_NNNNNNNN_pK.bin per piece.

Exploration: eps falls linearly from online.explore_eps to online.explore_eps_end over online.explore_decay ticks
(explore_eps_end unset: constant).

Outputs (as online.py, so that `online.py --eval RUN` and the analysis scripts read them): info.json, metrics.jsonl
(body 0's hits and hazard shares under online.py's names; all_* over the active bodies), ckpt_NNNNNNNN.bin.

usage:
  ./venv/bin/python lifetime.py --config configs/AHR_gated.json --set model.patch=8 --set model.act_token=1 \\
      --set ppo.act_coef=0.5 --set online.goal_mode=delta --set online.bodies=32 --set online.bodies_hold=10000 \\
      --set online.bodies_halve=5000 --set online.device=cuda --seed 1 -o OUT
"""
import argparse
import dataclasses
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import agent_lib  # noqa: E402
from evaluate import executed_action  # noqa: E402
from online import (STAT_KEYS, ClogStream, GapTeacher, GatedMemory, free_dream, sf_copies, token_step, blind_frames, clock_frames, clock_steps, clog_frames, delay_targets, dream_inputs, mix_inputs, noise_frames, fill_rollout, load_config, sample_moves,  # noqa: E402
                    DECODE, NEED_FLOOR, UNI_CHUNK, MealMonitor, meal_target, panel_targets, thought_dream, uni_act, uni_frame)
from output_name import next_output  # noqa: E402
from train import git_hash  # noqa: E402
from world import make_config, make_world  # noqa: E402

LIFE_STATS = STAT_KEYS + ("act_drive_mse", "act_frame_mse", "uni_ce_body", "uni_ce_patch", "uni_ce_move",
                          "uni_mse_body", "uni_mse_patch", "uni_mse_move")


GATE_SHARED = ("ltm_chunks", "ltm_relief_share", "ltm_age_mean", "ltm_age_max", "ltm_label_share")


def gate_metrics(gates):
    """The gates' metrics since the last call (task 00053): counts summed over every body's gate, the shared long-term
    memory's state once, the surprise threshold and means body 0's. One gate: its own metrics."""
    ms = [g.metrics() for g in gates]
    out = dict(ms[0])
    for k in out:
        if k not in GATE_SHARED and not k.startswith("surprise_mean_") and k != "surprise_thr":
            out[k] = sum(m[k] for m in ms)
    return out


def ckpt_name(tick, k, S):
    """ckpt_NNNNNNNN.bin (ckpt_final.bin); with pieces (task 00059) piece k's: ckpt_NNNNNNNN_pK.bin."""
    base = "ckpt_final" if tick == "final" else "ckpt_%08d" % tick
    return base + ("_p%d" % k if S > 1 else "") + ".bin"


def piece_seed(seed, k):
    """Piece k's initial weights (task 00059): its own seed, so the pieces do not start the same."""
    return seed + 7919 * k


def body_move(moves, rule="mean", hunger=None, rng=None):
    """The body's move [N, 3] from the pieces' moves (S of [N, 3]) and which piece made each axis [N, 2] (task 00059).
    mean: dx, dy their mean, the click a majority (winners -1: everyone); max: per axis the proposal of the largest
    magnitude (ties, frequent with binned moves, broken at random by rng), the click a majority; gain: the whole move of the piece with the lowest predicted
    next hunger (hunger [S, N]); random: the whole move of a piece drawn by rng. One piece: its move unchanged."""
    S, N = len(moves), len(moves[0])
    if S == 1:
        return moves[0], np.zeros((N, 2), int)
    mv = np.stack(moves)                                                      # [S, N, 3]
    click = (mv[:, :, 2].mean(0) > 0.5).astype(np.float32)
    if rule == "mean":
        m, won = mv.mean(0), np.full((N, 2), -1)
    elif rule == "max":
        mag = np.abs(mv[:, :, :2]) + 1e-6 * (rng or np.random.default_rng()).random(mv[:, :, :2].shape)
        won = mag.argmax(0)                                                   # [N, 2]
        m = np.concatenate([np.take_along_axis(mv[:, :, :2], won[None], 0)[0], click[:, None]], 1)
    elif rule in ("gain", "random"):
        if rule == "random":
            w = rng.integers(S, size=N)
        elif hunger is None or np.isnan(hunger).any():
            raise ValueError("piece_rule gain needs the instinct (online.instinct_m > 1)")
        else:
            w = np.asarray(hunger).argmin(0)                                  # [N]
        m, won = mv[w, np.arange(N)].copy(), np.stack([w, w], 1)
    else:
        raise ValueError("online.piece_rule must be mean, max, gain or random")
    m[:, 2] = click
    return m.astype(np.float32), won


CLOSE = 0.005   # gain_sharp: predicted hungers this close are a tie (as online.instinct_tol)


TIED = {"in": ("uni_in_w", "uni_in_b"), "inout": ("uni_in_w", "uni_in_b", "uni_out_w", "uni_out_b")}   # online.tie_tables


def table_gap(models, ranges):
    """How far the pieces' tables have moved apart (task 00079): their spread around the mean, relative to the mean's size."""
    p = [m.params() for m in models]
    x = np.stack([np.concatenate([q[o:o + n] for o, n in ranges]) for q in p])
    mean = x.mean(0)
    return float(np.sqrt(((x - mean) ** 2).sum(1).mean() / (mean ** 2).sum()))


def boot_values(models, rows, ctx=None, mean=True, chan=0):
    """Task 00098: each window's fresh bootstrap tails [B, L], the mean over models of the move token's predicted
    label (the next body's hunger slot) of the move made at each step of the bootstrap windows (b_img, b_drv, b_act,
    b_es: the L steps that start n steps after each training window). No gradient: forward passes only. Task 00104
    (b_st, the reads stored while acting, [B, L, models, V]): each model reads its own, and windows longer than the
    context (pairs) go in pieces of ctx steps. mean=False (task 00108): each model's own tails [models, B, L]. chan (task
    00112): the next body's channel read (2: the body label)."""
    B, L = rows["b_img"].shape[:2]
    w = ctx or L
    out = []
    for k, m in enumerate(models):
        st = rows.get("b_st")
        out.append(np.concatenate([np.concatenate([
            m.forward_uni(rows["b_img"][i:i + UNI_CHUNK, t:t + w], rows["b_drv"][i:i + UNI_CHUNK, t:t + w],
                          rows["b_act"][i:i + UNI_CHUNK, t:t + w], rows["b_es"][i:i + UNI_CHUNK, t:t + w], values=False,
                          move_probs=False, next_body=True,
                          state=None if st is None else st[i:i + UNI_CHUNK, t:t + w, k].astype(np.float32))["next_body"][..., chan]
            for t in range(0, L, w)], 1) for i in range(0, B, UNI_CHUNK)]))
    return (np.mean(out, 0) if mean else np.stack(out)).astype(np.float32)


def hold_move(a, won, held, decide):
    """Action repeat (task 00131, online.act_every): on a deciding tick the move just chosen (a [N, 3]; won [N, 2], the
    piece that made it) is made and kept; on the ticks between, the kept move is made again, whatever was chosen. With
    nothing kept yet, or a different number of bodies, the tick decides. Returns the move to make, who made it, what is
    kept, and whether this tick decided."""
    if decide or held is None or held[0].shape != a.shape:
        return a, won, (a.copy(), won.copy()), True
    return held[0].copy(), held[1].copy(), held, False


def pieces_move(models, props, rule, rng, prev=None, lam=1.0, temp=0.01):
    """The body's move and who made it from the pieces' props (uni_act's, per_body), right after them: council and veto
    (task 00060) have every piece score every piece's move ([scorer, N, mover], only the move token computed; the GPU's
    uni_candidates) and make the one with the lowest mean or lowest worst predicted next hunger. sharp: the piece with
    the sharpest move prediction makes its move; gain_sharp: the sharpest among those within CLOSE of the lowest
    predicted hunger, so gain decides when something is at stake; gain_stay: as gain, but on a tie the piece that made
    the last move (prev [N]) makes this one. Task 00072: pessimism: as council, the lowest mean + lam x the scorers' spread (disagreement as a warning); rank:
    every piece ranks every move, the lowest sum of ranks (ties at random, within a scorer and between sums; rank_first: a tie between sums goes to the lowest piece, a fixed convention, vm-00063); soft: the proposals' mean, weighted by softmin(predicted hunger / temp), from
    the mean at a high temp to gain at a low one. Else body_move."""
    moves = [p[0] for p in props]
    hunger = np.stack([p[3] for p in props])
    N = len(moves[0])
    if rule == "gain_stay":
        best = hunger.argmin(0)
        if prev is not None:
            stay = hunger[prev, np.arange(N)] <= hunger.min(0) + CLOSE
            best = np.where(stay, prev, best)
        m, _ = body_move(moves, "mean")
        m[:, :2] = np.stack(moves, 1)[np.arange(N), best, :2]
        return m, np.stack([best, best], 1)
    if rule == "soft":
        w = np.exp(-(hunger - hunger.min(0)) / temp)
        w = (w / w.sum(0)).astype(np.float32)                                 # [S, N]
        m, won = body_move(moves, "mean")
        m[:, :2] = (w[:, :, None] * np.stack(moves)[:, :, :2]).sum(0)
        return m, won
    if rule not in ("council", "veto", "sharp", "gain_sharp", "pessimism", "rank", "rank_first"):
        return body_move(moves, rule, hunger, rng)
    cand = np.stack(moves, 1)
    if rule in ("sharp", "gain_sharp"):
        sharp = np.stack([p[4] for p in props])                               # [S, N]
        w = (sharp if rule == "sharp" else np.where(hunger <= hunger.min(0) + CLOSE, sharp, -np.inf)).argmax(0)
    else:
        scores = np.stack([m.uni_candidates(cand) for m in models])
        if rule in ("rank", "rank_first"):
            ranks = (scores + 1e-9 * rng.random(scores.shape)).argsort(2).argsort(2).sum(0)
            w = (ranks if rule == "rank_first" else ranks + rng.random(ranks.shape)).argmin(1)   # the sums are small integers and tie often
        elif rule == "pessimism":
            w = (scores.mean(0) + lam * scores.std(0)).argmin(1)
        else:
            w = (scores.mean(0) if rule == "council" else scores.max(0)).argmin(1)
    m, _ = body_move(moves, "mean")                                           # the click: a majority
    m[:, :2] = cand[np.arange(N), w, :2]
    return m, np.stack([w, w], 1)


def cosine(u, v):
    """Row-wise cosine of [N, 2] vectors (0 where either is zero)."""
    d = np.linalg.norm(u, axis=1) * np.linalg.norm(v, axis=1)
    return np.where(d > 0, (u * v).sum(1) / np.maximum(d, 1e-12), 0.0)


def bodies_at(on, tick):
    """Active bodies at tick (counted from 1)."""
    n0, hold, halve = int(on["bodies"]), int(on["bodies_hold"]), int(on["bodies_halve"])
    if n0 <= 1 or tick <= hold or halve <= 0:
        return max(1, n0)
    return max(1, n0 >> ((tick - hold - 1) // halve + 1))


def env_schedule(env, env_cfg, spec, steps):
    """online.env_sched (task 00094): {"key": [[tick, value], ...]} -> {tick: {key: value}}. Refused unless the world can
    change each key mid-life (env.RUNTIME), each tick is a whole number in 1..steps, increasing per key, and the world's
    config accepts every value."""
    if not spec:
        return {}
    keys = getattr(env, "RUNTIME", ())
    if not isinstance(spec, dict) or not hasattr(env, "reconfigure") or any(k not in keys for k in spec):
        raise ValueError(f"online.env_sched: {{key: [[tick, value], ...]}} with keys this world can change mid-life ({keys}), got {spec!r}")
    out = {}
    for k, pts in spec.items():
        ticks = [p[0] for p in pts]
        if not pts or any(len(p) != 2 or int(p[0]) != p[0] or not 1 <= p[0] <= steps for p in pts) or ticks != sorted(set(ticks)):
            raise ValueError(f"online.env_sched[{k!r}]: [[tick, value], ...], whole ticks in 1..{steps}, increasing, got {pts!r}")
        for t, v in pts:
            dataclasses.replace(env_cfg, **{k: v}).validate()
            out.setdefault(int(t), {})[k] = v
    return out


END_KEYS = ("inertia", "inertia_drag")   # task 00106: the scheduled settings a frozen test takes at their last value


def env_at_end(env, spec):
    """Task 00106: a run's world settings as its life ended them, for the frozen tests and videos: each online.env_sched key
    in END_KEYS at its last scheduled value (others, such as food_show, as the run began, as before)."""
    out = dict(env)
    for k, pts in (spec or {}).items():
        if k in END_KEYS:
            out[k] = pts[-1][1]
    return out


def eps_at(on, tick):
    e0, e1, k = on["explore_eps"], on["explore_eps_end"], on["explore_decay"]
    if e1 is None or k <= 0:
        return e0
    return e1 if tick - 1 >= k else e0 + (e1 - e0) * (tick - 1) / k


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--set", action="append", default=[], help="override, e.g. online.bodies=32")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--exp", type=int, default=16)
    ap.add_argument("-o", "--out", default=None)
    ap.add_argument("--init", default=None, help="start from this checkpoint instead of a random model (with online.pieces"
                    " the stem, e.g. run/ckpt_00010000, of the pieces' _pK.bin)")
    args = ap.parse_args()

    cfg = load_config(args.config, args.set)
    on = cfg["online"]
    if on["actor"] != "self" or on["memory"] != "gated":
        raise ValueError("lifetime.py runs the self actor with gated memory (online.actor=self, online.memory=gated)")
    name = cfg.get("name", os.path.splitext(os.path.basename(args.config))[0])
    out_dir = args.out or next_output(args.exp, "%s_s%d" % (name, args.seed))
    os.makedirs(out_dir, exist_ok=True)
    agent_lib.set_threads(on["threads"])

    N0 = max(1, int(on["bodies"]))
    env_cfg = make_config(cfg["env"], auto_reset=True)   # CircleWorld, or TextWorld with env.kind = text
    env = make_world(N0, env_cfg, seed=args.seed)
    S = int(cfg["model"].get("band_n", 0)) if on["pieces"] else 1   # task 00059: the pieces of one body
    if on["pieces"] and (S < 2 or not cfg["model"].get("universal")):
        raise ValueError("online.pieces needs the universal model with model.band_n >= 2")
    together = ("council", "veto", "pessimism", "rank", "rank_first")                     # every piece scores every move
    scored = on["piece_rule"] in ("gain", "gain_sharp", "soft") + together
    if on["piece_rule"] not in ("mean", "max", "random") + ("gain", "gain_sharp", "soft") + together or (scored and on["instinct_m"] <= 1):
        raise ValueError("online.piece_rule: mean, max, random, or gain, gain_sharp, soft, council, veto, pessimism, rank, rank_first (with online.instinct_m > 1)")
    if on["piece_rule"] in together and on["device"] != "cuda":
        raise ValueError("online.piece_rule council, veto, pessimism, rank and rank_first run on the GPU (online.device=cuda)")
    if on["tie_every"] < 1:
        raise ValueError("online.tie_every: at least 1")
    if on["tie_tables"] and (on["tie_tables"] not in TIED or S < 2 or on["device"] != "cuda"):
        raise ValueError("online.tie_tables: in or inout, for online.pieces on the GPU (online.device=cuda)")
    if S > 1:
        agents = [agent_lib.Agent.load("%s_p%d.bin" % (args.init, k)) if args.init   # --init a checkpoint's stem: ckpt_NNNNNNNN
                  else agent_lib.Agent(dict(cfg["model"], band_k=k), seed=piece_seed(args.seed, k)) for k in range(S)]
    else:
        agents = [agent_lib.Agent.load(args.init) if args.init else agent_lib.Agent(cfg["model"], seed=args.seed)]
    agent = agents[0]
    tied = [(o, n) for name, o, n in agent.param_layout() if name in TIED.get(on["tie_tables"], ())]   # task 00076
    last_tie = 0
    for a_ in agents[1:] if tied else ():                                         # from piece 0's tables
        for o, n in tied:
            a_.params()[o:o + n] = agent.params()[o:o + n]
        a_.params_changed()
    pib = {name: (o, n) for name, o, n in agent.param_layout()}["pi_b"]
    if on["click_bias"] is not None and not args.init and pib[1]:   # initial click-logit bias, e.g. -2.197 = p 0.1
        agent.params()[pib[0] + 2] = on["click_bias"]                 # (no policy head, e.g. the universal model: none)
        agent.params_changed()
    goal_k = on["goal_k"] if on["goal"] else 0
    uni = bool(agent.config["universal"])
    if on["sf_windows"] and not (uni and on["device"] == "cuda"):
        raise ValueError("self-forcing (online.sf_windows) needs the universal model on the GPU (online.device=cuda)")
    tok_sur = bool(on["store_surprise"])
    if on["ring"] and not (uni and agent.config["age_key"] and on["device"] == "cuda" and on["instinct_h"] == 1 and
                           (N0 == 1 or not on["bodies_halve"])):
        raise ValueError("online.ring needs model.age_key on the GPU, online.instinct_h=1 and a fixed number of bodies")
    if on["instinct_h"] > 1 and agent.config.get("body_label") and on["meal_size"]:
        raise ValueError("online.instinct_h > 1 reads a dream's meal as emptying hunger (task 00127): not with online.meal_size")
    if S > 1 and (on["sf_windows"] or tok_sur):
        raise ValueError("online.pieces runs without self-forcing and surprise gating")
    if tok_sur and not (uni and on["device"] == "cuda"):
        raise ValueError("lifetime.py measures surprise for the universal model on the GPU only (online.device=cuda)")
    if uni and goal_k:
        raise ValueError("the universal model has no command: set online.goal=0")
    future_k = on["future_k"]                 # task 00082: the hunger predicted is the mean over the next future_k ticks
    if future_k and (not uni or on["sf_windows"]):
        raise ValueError("online.future_k needs the universal model, without self-forcing")
    gamma = float(on["value_gamma"] or 0.0)   # task 00096: a bootstrapped value
    value_n = int(on["value_n"] or future_k) if gamma else 0
    if gamma and not (0.0 < gamma < 1.0 and future_k >= 1 and value_n >= 1 and on["instinct_m"] > 1):
        raise ValueError("online.value_gamma needs 0 < gamma < 1, online.future_k >= 1, online.value_n >= 1 and the instinct (online.instinct_m > 1)")
    clog = on["clog"]                         # task 00085: each transformer's inputs damaged, the targets clean
    if clog and (not uni or on["device"] != "cuda" or on["sf_windows"]):
        raise ValueError("online.clog needs the universal model on the GPU, without self-forcing")
    if on["clog_act"] and not (clog and on["ring"]):
        raise ValueError("online.clog_act needs online.clog above 0 and online.ring")
    q_in = on["noise_in"]                     # task 00088: noise on the model's input only, the world, memory and targets clean
    if q_in and (not uni or on["device"] != "cuda" or on["sf_windows"] or clog or not on["ring"]):
        raise ValueError("online.noise_in needs the universal model on the GPU with the ring, without self-forcing or online.clog")
    q_off = on["off"]                         # task 00089: transformers switched off at random
    if q_off and (S < 2 or not uni or on["device"] != "cuda" or not on["ring"] or on["sf_windows"] or on["tie_tables"]
                  or not 0 < q_off < 1 or on["off_span"] < 1):
        raise ValueError("online.off needs 0 < off < 1, several pieces, the universal model on the GPU with the ring, "
                         "without self-forcing or tied tables")
    delayed = bool(getattr(env_cfg, "delays", ()))   # task 00091: inputs the composite, targets the present tiled
    if delayed and (not uni or on["device"] != "cuda" or on["sf_windows"] or clog or q_in or q_off):
        raise ValueError("env.delays needs the universal model on the GPU, without self-forcing, online.clog, online.noise_in or online.off")
    panels = bool(on["panels"])   # task 00115: forecast panels; the world wrapped below, after the checks
    blind = [int(v) for v in (on["blind"] or [])]   # task 00118: a blind spot in everything the model sees
    if blind:
        H_, W_ = agent.config["img"], agent.config.get("img_w") or agent.config["img"]
        if len(blind) != 4 or min(blind) < 0 or blind[2] < 1 or blind[3] < 1 or blind[0] + blind[2] > W_ or blind[1] + blind[3] > H_:
            raise ValueError("online.blind is [x, y, w, h] inside the model's frame")
        if not uni or q_in or clog or delayed or panels or on["sf_windows"] or agent.config.get("state"):
            raise ValueError("online.blind needs the universal model, without noise_in, clog, env.delays, panels, self-forcing or model.state")
    if on["blind_target"] not in ("", "black", "motion") or (on["blind_target"] and not blind):   # task 00118 (vm-00106)
        raise ValueError("online.blind_target is '', 'black' or 'motion', with online.blind")
    if on["blind_target"] == "motion" and not (getattr(env_cfg, "egocentric", False) and getattr(env_cfg, "view", 0) == agent.config["img"]
                                                and (agent.config.get("img_w") or agent.config["img"]) == agent.config["img"]):
        raise ValueError("online.blind_target = motion needs CircleWorld's egocentric view, the model's frame the view")
    pred_score = bool(on["pred_score"])   # task 00139: the model's picture of every frame before it learns from it
    if pred_score and not (uni and on["device"] == "cuda" and on["ring"] and S == 1 and N0 == 1 and not panels and not q_in
                           and not clog and not delayed and not on["sf_windows"] and not agent.config.get("state")):
        raise ValueError("online.pred_score needs one universal transformer on the GPU with the ring and one body, without "
                         "panels, noise_in, clog, env.delays, self-forcing or model.state")
    if on["pred_every"] and not (pred_score and on["pred_record"]):
        raise ValueError("online.pred_every is a part of online.pred_record with online.pred_score")
    if on["pred_record"] and not pred_score and not (uni and on["device"] == "cuda" and S == 4 and agent.config.get("band_cols") == 2 and not panels):
        raise ValueError("online.pred_record needs the four quarter pieces (band_n 4, band_cols 2) on the GPU, without panels "
                         "(or one transformer with online.pred_score)")
    if panels and not (uni and on["device"] == "cuda" and S == 4 and agent.config["band_cols"] == 2 and on["ring"]
                       and agent.config["img"] == 2 * int(getattr(env_cfg, "view", 0) or env_cfg.size) and not agent.config["img_w"]
                       and not (delayed or on["sf_windows"] or clog or q_in or q_off or agent.config.get("state"))
                       and on["panel_decode"] in DECODE and on["panel_lag"] >= 0 and on["panel_noise"] >= 0 and N0 == 1):
        raise ValueError("online.panels needs the universal model on the GPU with the ring, four quarter pieces (band_n 4, band_cols 2), "
                         "model.img twice the view, one body, and none of env.delays, self-forcing, clog, noise_in, off or model.state")
    if panels:
        from world.panel_world import PanelWorld
        env = PanelWorld(env, on["panel_lag"], seed=args.seed)
    refresh = bool(on["value_refresh"])      # task 00098: the value's tail fresh at every update, the mean of the transformers
    if refresh and not (gamma and uni and on["device"] == "cuda" and not (clog or q_in or q_off or delayed)):
        raise ValueError("online.value_refresh needs online.value_gamma and the universal model on the GPU, "
                         "without online.clog, online.noise_in, online.off or env.delays")
    meal = on["value_target"] == "meal"   # task 00108: the meal label, each transformer its own
    if on["value_target"] not in ("hunger", "meal") or (meal and not (refresh and value_n == 1 and not agent.config.get("state"))):
        raise ValueError("online.value_target is 'hunger' or 'meal'; 'meal' needs online.value_refresh, online.value_n = 1 and no model.state")
    if on["need"] and on["instinct_m"] < 2:
        raise ValueError("online.need weighs the instinct's choice: it needs online.instinct_m > 1")
    slabel = on["label"] == "meal"   # task 00109: the stored meal label in the body's own channel
    if on["label"] not in ("", "meal") or bool(agent.config.get("body_label")) != slabel or (slabel and not (
            uni and on["device"] == "cuda" and on["instinct_m"] > 1 and not (gamma or future_k or refresh or on["need"]
                                                                              or agent.config.get("state") or on["off"] or clog
                                                                              or on["noise_in"] or on["sf_windows"] or tok_sur))):
        raise ValueError("online.label = meal goes with model.body_label = 1 (and only with it): the universal model on the GPU with "
                         "the instinct, without value_gamma, future_k, value_refresh, need, model.state, off, clog, noise_in, "
                         "self-forcing or surprise gating")
    dose = bool(on["full_dose"])   # task 00110: a poison costs its full dose at any hunger (the world's hunger_cut)
    if dose and not slabel:
        raise ValueError("online.full_dose goes with online.label = meal")
    if on["meal_size"] and not (slabel and dose and on["meal_size"] > 0):   # task 00117
        raise ValueError("online.meal_size (> 0) goes with online.label = meal and online.full_dose")
    lref = bool(on["label_refresh"])   # task 00112: the body label re-labeled at every update, each transformer its own
    if lref and not (slabel and S > 1 and not delayed):
        raise ValueError("online.label_refresh goes with online.label = meal, several transformers (online.pieces) and no env.delays")
    state = bool(agent.config.get("state")) and uni   # task 00104: a state carried across windows; updates on pairs of them
    if state and not (on["device"] == "cuda" and on["ring"] and on["batch"] >= 2 and on["batch"] % 2 == 0 and
                      not (on["sf_windows"] or clog or q_in or q_off or delayed or tok_sur or hasattr(env, "think"))):
        raise ValueError("model.state needs the GPU and the ring, an even online.batch, and none of self-forcing, online.clog, "
                         "online.noise_in, online.off, env.delays, env.thought or surprise gating")
    pg = bool(on["actor_pg"])   # task 00128: the move token as a policy-gradient actor, the label its critic
    if pg and not (slabel and on["instinct_h"] == 1 and on["pg_clip"] > 0 and 0.0 < on["pg_decay"] < 1.0):
        raise ValueError("online.actor_pg goes with online.label = meal (the GPU, the instinct's candidates: instinct_m > 1), "
                         "online.instinct_h = 1, pg_clip > 0 and 0 < pg_decay < 1")
    pg_m2, pg_n = 0.0, 0   # the advantages' running mean square (bias-corrected) and how many ticks it has seen
    act_every = int(on.get("act_every", 1))   # task 00131: action repeat, a move decided every act_every ticks and held between
    if act_every < 1 or (act_every > 1 and not (slabel and on["instinct_h"] == 1 and not pg and not q_off)):
        raise ValueError("online.act_every is at least 1; above 1 it goes with online.label = meal and online.instinct_h = 1, "
                         "without online.actor_pg and online.off")
    watch = bool(on.get("watch", 0))   # task 00132: the model only watches: the null move is made every tick
    if watch and not (uni and on["instinct_m"] == 0 and not (slabel or gamma or future_k or pg or on["need"]) and act_every == 1):
        raise ValueError("online.watch makes no moves: it needs the universal model, online.instinct_m = 0, and no label, value, "
                         "online.need, online.actor_pg or online.act_every")
    held = None   # the move kept and the piece that made it

    def pg_scale():
        return float(np.sqrt(pg_m2 / (1.0 - on["pg_decay"] ** pg_n))) if pg_n else 1.0

    def pg_weight(adv_, n_new):   # task 00128: stored advantages [B, L] -> the move's loss weights and the entropy bonus
        w_ = np.clip(adv_ / max(pg_scale(), 1e-8), -on["pg_clip"], on["pg_clip"]).astype(np.float32)
        if not on["pg_replay"]:   # only the newest windows (the first n_new rows): a replayed move is not pushed again and again
            w_[n_new:] = 0.0
        return w_, on["pg_ent"]
    fast = float(on["fast"] or 0.0)   # task 00105: the flexible layer, W = S + F
    if fast and not (0.0 < fast < 1.0 and on["device"] == "cuda" and uni and not (state or on["sf_windows"] or clog or q_in or q_off or delayed)):
        raise ValueError("online.fast needs 0 < fast < 1, the universal model on the GPU, and none of model.state, self-forcing, "
                         "online.clog, online.noise_in, online.off or env.delays")
    if fast and blind and S > 1:   # task 00143: the fast step is given the newest window as the update gave it only with one transformer
        raise ValueError("online.fast with online.blind needs one transformer: with the pieces the fast step would be run on the real frames")
    mem_on = bool(on["mem_score"]) and bool(getattr(env_cfg, "view", 0))   # task 00105: memory measured in life
    if on["mem_score"] and not mem_on:
        raise ValueError("online.mem_score needs a world larger than the view (env.view)")
    q_mix = float(on["mix"] or 0.0)   # task 00136: the model's own prediction of every frame mixed into what it sees of it
    q_noise = float(on["mix_noise"] or 0.0)   # task 00137: and a share of its pixels a random grey
    if q_noise and not q_mix:
        raise ValueError("online.mix_noise is a part of the mix: it needs online.mix")
    if q_mix:
        if not 0.0 < q_mix <= 1.0 or int(on["mix_jacobi"]) < 1 or q_noise < 0.0 or q_mix + q_noise > 1.0 + 1e-9:
            raise ValueError("online.mix is a share of the pixels in (0, 1], online.mix_jacobi at least 1, and online.mix "
                             "and online.mix_noise add to at most 1")
        if (not uni or on["device"] != "cuda" or not on["ring"] or S > 1 or N0 > 1 or q_in or clog or q_off or delayed or blind
                or panels or state or tok_sur or refresh or lref or on["instinct_h"] > 1 or hasattr(env, "think")
                or (on["pred_record"] and not pred_score)):
            raise ValueError("online.mix needs one universal transformer on the GPU with the ring and one body, without noise_in, "
                             "clog, off, env.delays, blind, panels, model.state, surprise gating, a refreshed value or label, "
                             "a lookahead (instinct_h above 1), env.thought or pred_record without pred_score")
    mix_live = bool(on["mix_live"])   # task 00141: an update's newest window as the model was given it while it lived
    if mix_live and not q_mix:
        raise ValueError("online.mix_live is a part of the mix: it needs online.mix")
    tok = float(on["tok"] or 0.0)   # task 00144: input tokens that learn: the step of the offsets of the window's tokens
    freeze_at = int(on["freeze_at"] or 0)   # task 00144: from the tick after this one on the weights take no step
    dreams = [int(v) for v in (on["dreams"] or [])]   # task 00144: after the freeze, [every, length] of the free dreams
    if tok and (tok < 0 or not (q_mix and mix_live) or on["batch"] != 1 or fast or q_noise):
        raise ValueError("online.tok needs online.mix with online.mix_live and online.batch = 1 (the newest window only), without online.fast "
                         "and online.mix_noise")
    if freeze_at and (not uni or on["device"] != "cuda" or S > 1 or fast or state or not 0 < freeze_at < on["steps"]):
        raise ValueError("online.freeze_at is a tick before the life's last, with one universal transformer on the GPU, without online.fast "
                         "and model.state")
    dreams_from = int(on["dreams_from"] or 0)   # task 00144: the free dreams begin after this tick (0: after the freeze)
    if dreams and (len(dreams) != 2 or min(dreams) < 1 or not (freeze_at or dreams_from) or q_mix != 1.0 or not mix_live or on["batch"] != 1):
        raise ValueError("online.dreams = [every, length] needs online.freeze_at or online.dreams_from and a life that only dreams and learns "
                         "on its running dream (online.mix = 1, online.mix_live = 1, online.batch = 1)")
    if dreams_from and (not dreams or not agent.config["ctx"] <= dreams_from < on["steps"]):
        raise ValueError("online.dreams_from is a tick of the life from which online.dreams are made (at least the window's length)")
    tok_again = int(on["tok_again"] or 0)   # task 00144: the present tick's frame made again from the corrected tokens, so many times a tick
    if tok_again and (tok_again < 0 or not tok or q_mix != 1.0):
        raise ValueError("online.tok_again needs online.tok and a life that only dreams (online.mix = 1)")
    # task 00144 (the owner: "nothing teaches model to compensate the absense of correction"): rests. online.tok_rest = [p, k]:
    # at a tick outside a rest, with probability p a rest of 1..k ticks begins (each length as likely). In a rest no token
    # takes a step (the offsets stay as they are, a new tick's are zero), while the weights learn from the real frames as
    # always: the window's corrections run out as in a free dream, with the world's frames for a teacher. Until the freeze only.
    tok_rest = [float(v) for v in (on["tok_rest"] or [])]
    if tok_rest and (len(tok_rest) != 2 or not tok or not 0.0 < tok_rest[0] < 1.0 or tok_rest[1] < 1 or tok_rest[1] != int(tok_rest[1])):
        raise ValueError("online.tok_rest = [p, k] needs online.tok, a chance p in (0, 1) and a whole number of ticks k of 1 or more")
    rest_rng, rest_left, rest_age = np.random.default_rng([args.seed, 0x0144]), 0, 0   # its own: no rests, no draws
    # every tick's place in its rest (0: its tokens took their step) and its picture's summed squared error (RUN/rest_ticks.npz)
    rest_of, err_of = np.zeros(on["steps"] + 1, np.uint8), np.full(on["steps"] + 1, np.nan, np.float32)
    # task 00145 (the owner: "correct every token only once"): online.tok_at = [places]: only the tokens of these places of
    # the window take a step at an update (8: the newest tick, 7: the tick before it, ...; none named: all, as task 00144
    # built it). With one place a tick's tokens are corrected once and then stay as they are while the window slides.
    tok_at = sorted(int(v) for v in (on["tok_at"] or []))
    if tok_at and (not tok or len(set(tok_at)) != len(tok_at) or tok_at[0] < 1 or tok_at[-1] > agent.config["ctx"]):
        raise ValueError("online.tok_at names places of the window, 1 (the oldest tick) to ctx (the newest), each once; it needs online.tok")
    tok_pos = None
    if tok_at:
        tok_pos = np.zeros(agent.config["ctx"], bool)
        tok_pos[[v - 1 for v in tok_at]] = True
    # task 00146: online.tok_dump = N: the last N ticks whose tokens have left the window, each with the frame the model was
    # given of it, its body and the offsets its tokens left the window with (RUN/tok_dump.npz), for a predictor of the offsets
    tok_dump = int(on["tok_dump"] or 0)
    if tok_dump and (tok_dump < 0 or not tok):
        raise ValueError("online.tok_dump keeps the tokens' offsets: it needs online.tok")
    dump = dict(tick=[], seen=[], drv=[], delta=[])
    tok_last = bool(on["tok_last"])   # task 00144: after the frame is made again for the last time, one more step of the tokens
    if tok_last and not tok_again:
        raise ValueError("online.tok_last is a step of the tokens after the frame is made again: it needs online.tok_again")
    clock = bool(on["clock"])   # task 00140: a clock for an input: the frame given is the clock of its tick, nothing of the world
    if clock and (not uni or on["device"] != "cuda" or not on["ring"] or S > 1 or N0 > 1 or blind or q_mix or q_in or clog or q_off
                  or delayed or panels or state or fast or refresh or lref or on["sf_windows"] or on["instinct_h"] > 1
                  or hasattr(env, "think")):
        raise ValueError("online.clock needs one universal transformer on the GPU with the ring and one body, without blind, the mix, "
                         "noise_in, clog, off, env.delays, panels, model.state, fast, a refreshed value or label, self-forcing, "
                         "a lookahead (instinct_h above 1) or env.thought")
    clock_d = clock_steps(args.seed, agent.config["img"], agent.config.get("img_w") or agent.config["img"]) if clock else None
    if (on["sf_beside"] or on["sf_fixed"]) and not on["sf_windows"]:   # task 00152
        raise ValueError("online.sf_beside and online.sf_fixed are options of self-forcing: they need online.sf_windows")
    if on["sf_windows"] and not 1 <= on["sf_steps"] <= agent.config["ctx"] - 1:
        raise ValueError("online.sf_steps must be 1 .. the window less 1 (model.ctx = %d)" % agent.config["ctx"])
    if on["sf_beside"] and (S > 1 or blind or q_mix or q_in or clog or q_off or delayed or panels or state or fast or tok or clock):
        raise ValueError("online.sf_beside needs one transformer and an update with the real frames as inputs: not with blind, the "
                         "mix, noise_in, clog, off, env.delays, panels, model.state, fast, tok or a clock")
    sched = env_schedule(env, env_cfg, on.get("env_sched"), on["steps"])   # task 00094: {tick: {key: value}}
    off_rng = np.random.default_rng([args.seed, 0x0FF])   # its own: off = 0 draws nothing
    is_off, missed = np.zeros(S, bool), np.zeros(S, int)
    p_back = 1.0 / on["off_span"]
    p_down = q_off / ((1.0 - q_off) * on["off_span"]) if q_off else 0.0
    if goal_k and not agent.config["use_prev_reward"]:
        raise ValueError("online.goal=1 needs model.use_prev_reward=1 (the scalar token slot carries the goal)")
    ppo = dict(agent_lib.DEFAULT_PPO)
    ppo.update(dict(use_ppo=0, epochs=1, minibatches=1))
    ppo.update(cfg["ppo"])
    if ppo["use_ppo"] or not env_cfg.drives:
        raise ValueError("lifetime.py is reward-free: needs ppo.use_ppo=0 and env.drives=true")
    L, B = agent.config["ctx"], on["batch"]
    Lm, Bm = (2 * L, B // 2) if state else (L, B)   # task 00104: memory's chunks are pairs of windows, Bm of them per update
    label_k = goal_k or (value_n + 1 if gamma else future_k)   # the steps a hindsight label looks ahead (value: n real, then the tail)
    lag = label_k - 1 if label_k else 0       # the newest window whose hindsight labels are complete
    if slabel:   # task 00109: step t's stored label is written at t + 1, so the newest window ends a step back
        lag = max(lag, 1)
    if panels:   # task 00115: the targets are panel 1 of the 4 steps after each step
        lag = max(lag, 4)
    if mix_live and lag:   # task 00141: the frames kept are those of the last ctx ticks
        raise ValueError("online.mix_live needs a newest window that ends at the present tick (no hindsight label, no stored label)")
    rng = np.random.default_rng(args.seed)
    clog_rng = np.random.default_rng([args.seed, 0xC106])   # its own, so that clog = 0 draws what it always drew
    in_rng, act_rng = np.random.default_rng([args.seed, 0x0154]), np.random.default_rng([args.seed, 0x0155])   # task 00088
    mix_rng, mix_act = np.random.default_rng([args.seed, 0x0136]), np.random.default_rng([args.seed, 0x0137])   # task 00136: the updates' masks, the life's
    seen_buf, mix_rec = [], dict(tick=[], real=[], pred=[], mask=[], seen=[])   # the last L - 1 frames as body 0 saw them; online.mix_record
    live_buf, mix_pic = [], None   # task 00141: the last L frames as body 0 saw them (online.mix_live); the mix's prediction of this tick
    # task 00144: the offsets of the last L ticks' tokens [ntok, d] each; the running mean of the gradient's square and its
    # count (token_step); the tokens that learn (those made from the frame: patches and summaries); the free dreams kept
    tok_buf, tok_state, true_dreams = [], [0.0, 0], dict(tick=[], pred=[])
    tok_mask = np.isin(agent_lib.uni_layout(agent.config)["kind"], (1, 2)) if tok else None
    tok_zero = np.zeros((agent_lib.uni_layout(agent.config)["nt"], agent.config["d_model"]), np.float32) if tok else None
    noised = lambda r: ((noise_frames(r["img"], in_rng, q_in), r["drv"]) if q_in   # noqa: E731
                        else (blind_frames(r["img"], blind), r["drv"]) if blind else None)   # task 00118: the blind spot, the same for every piece
    damaged = lambda r: (clog_frames(r["img"], clog_rng, agent.config["patch"], clog, on["clog_long"]), r["drv"]) if clog else None   # noqa: E731
    views = [None] * S                        # task 00086: each transformer's damaged view while acting, its own generator
    if on["clog_act"]:
        ac = agent.config
        views = [ClogStream(np.random.default_rng([args.seed, 0xC107, k]), N0, ac["img"], ac.get("img_w") or ac["img"], ac["patch"], clog, on["clog_long"]) for k in range(S)]
    # the universal model reads no next frames, and with model.gray one channel (task 00062)
    kept = dict(ch=1 if uni and agent.config["gray"] else 3, next_frames=not uni, img_w=agent.config["img_w"], pieces=bool(q_off),
                state=(S, agent.config["patch"] ** 2 * (1 if agent.config["gray"] else 3)) if state else None,
                labels=S if slabel else 0, fut=4 if panels else 0, adv=S if pg else 0, tick=clock)   # task 00109; task 00115; task 00128; task 00140
    gate_on = dict(on, goal_mode="value" if gamma else "future") if future_k else on
    gms = [GatedMemory(gate_on, Lm, agent.config["img"], label_k, args.seed, tokens=tok_sur, **kept)]   # the model's frame (task 00091: not the world's size)
    gms += [GatedMemory(gate_on, Lm, agent.config["img"], label_k, args.seed, store=gms[0].store, rng_key=(b,), tokens=tok_sur, **kept)
            for b in range(1, N0)]
    store = gms[0].store
    gpu, fwd, gpus = None, agent.forward, [None] * S
    if on["device"] == "cuda":
        import cuda_lib
        gpus = [cuda_lib.CudaModel(a) for a in agents]
        gpu = gpus[0]
        fwd = gpu.forward
    elif on["device"] != "cpu":
        raise ValueError("online.device must be 'cpu' or 'cuda'")
    umodel = (gpu or agent) if uni else None   # the universal model's forward (and, on the GPU, its fast candidates)
    umodels = [g or a for g, a in zip(gpus, agents)] if uni else None
    if on["ring"]:
        for g in gpus:
            g.uni_ring_reset(N0)
    if tok_sur and not cuda_lib.has("vmc_uni_token_ce"):
        raise ValueError("surprise gating needs a libvmcuda.so with vmc_uni_token_ce (task 00028): rebuild it")
    nt = agent_lib.uni_layout(agent.config)["nt"] if uni else 0
    kinds = np.array([0] * (nt - 2) + [1, 2]) if uni else None   # what each token predicts: patch (or a summary,
    # task 00047: no target, cross-entropy 0), move, body
    if panels:   # task 00115: the tokens that predict each piece's own patches (row-major in its block), and its block's side
        panel_lay = [agent_lib.uni_layout(a_.config)["patch"] - 1 for a_ in agents]
        panel_g = agent.config["img"] // agent.config["patch"] // 2
        panel_rng = np.random.default_rng([args.seed, 0x9A4F])
        panel_strip, panel_rec = [], []
    frame_rec = []   # task 00111: online.frame_record
    pred_rec, pred_true = [], []   # task 00118: online.pred_record
    see = dict(tick=[], real=[], pred=[])   # task 00139: online.pred_score's kept frames; the last real frame; the frames' sum
    post = dict(tick=[], real=[], pred=[])   # task 00144: online.tok_again: the kept ticks' frames as they were made again
    see_last, see_sum, see_n = None, None, 0
    see_lay = agent_lib.uni_layout(agent.config)["patch"] - 1 if pred_score else None
    teacher = GapTeacher(N0, env_cfg.size, env_cfg.view, blind) if on["blind_target"] == "motion" else None   # task 00118 (vm-00106)
    rec_lay = [agent_lib.uni_layout(a_.config)["patch"] - 1 for a_ in agents] if on["pred_record"] else None
    ce_n = prev_N = 0   # bodies whose newest window the last update trained on (their surprise is read next tick)
    rollouts = {}

    def rollout(n):   # one per batch size (the batch grows with the active bodies)
        if n not in rollouts:
            # the universal model needs no next frames; builds before task 00026 still expect them
            if not gpu:
                rollouts[n] = agent.new_rollout(L, n)
            else:
                nf = not (uni and cuda_lib.has("vmc_uni_candidates"))
                rollouts[n] = cuda_lib.Rollout(L, n, agent.config["img"], next_frames=nf, img_w=agent.config["img_w"])
        return rollouts[n]

    def pair_rollouts(n):   # task 00104: the first and the next windows of n pairs
        if ("pair", n) not in rollouts:
            rollouts[("pair", n)] = tuple(cuda_lib.Rollout(L, n, agent.config["img"], next_frames=False,
                                                           img_w=agent.config["img_w"]) for _ in range(2))
        return rollouts[("pair", n)]

    def piece_rollout(k, n):   # pieces on the CPU (task 00059): piece k's own C++ rollout
        if (k, n) not in rollouts:
            rollouts[(k, n)] = agents[k].new_rollout(L, n)
        return rollouts[(k, n)]

    info = dict(command=" ".join(sys.argv), git=git_hash(), config=cfg, seed=args.seed, out_dir=out_dir,
                model_config=agent.config, num_params=agent.num_params, threads=agent_lib.get_threads(), pieces=S,
                env_config=dataclasses.asdict(env_cfg), ppo=ppo, start_time=time.strftime("%Y-%m-%d %H:%M:%S"),
                script="lifetime.py")
    with open(os.path.join(out_dir, "info.json"), "w") as f:
        json.dump(info, f, indent=2)
    if clock:   # task 00140: every pixel's step, as drawn for this life
        np.save(os.path.join(out_dir, "clock.npy"), clock_d.astype(np.uint8))
    print("out: %s\nparams: %d  threads: %d  batch: bodies + %d replayed x %d steps%s  replay: %d  bodies: %d" % (
        out_dir, agent.num_params, agent_lib.get_threads(), Bm - 1, Lm, " (pairs of windows: task 00104)" if state else
        " + %d copies with dreamed steps" % min(on["sf_windows"], Bm - 1) if on["sf_beside"] else "",
        on["replay"], N0), flush=True)
    for k, a in enumerate(agents):
        a.save(os.path.join(out_dir, ckpt_name(0, k, S)), with_optimizer=False)

    mf = open(os.path.join(out_dir, "metrics.jsonl"), "w")
    if mem_on:   # task 00105: a blind world stepped with the same moves, for scoring only
        from eval_hunger import MemoryScore
        from eval_pieces import relative
        blind = make_world(N0, env_cfg, seed=args.seed + 7777)
        mscore = dict(seen=MemoryScore(N0), blind=MemoryScore(N0))
    mmon = MealMonitor(N0, gamma) if refresh and meal else None   # task 00108: the label's predictions against what happened
    smon = None
    if slabel:   # task 00109: the predictions, and the labels stored in memory, against what happened (no cost for the drift)
        mmon = MealMonitor(N0, on["label_gamma"], drift=False, size=on["meal_size"])   # task 00117: meal_size
        smon = MealMonitor(N0, on["label_gamma"], drift=False, size=on["meal_size"])
    thinking = hasattr(env, "think")   # task 00064: the thought half's next frame is the right piece's dream, and waves
    if thinking and env.cfg.mode == "dream" and (S != 2 or not gpu or agent.config["band_cols"] != 1):
        raise ValueError("a dreaming env.thought needs two pieces, left and right (online.pieces, model.band_cols=1), on the GPU")
    obs = env.observe()
    prev_a = np.zeros((N0, 3), np.float32)
    prev_r = np.zeros(N0, np.float32)
    ep_start = np.ones(N0, np.uint8)

    def new_window():
        return dict(eps=[], stats=[], step_hits=0, hazard=0, hazard_felt=0, capped=0, all_hits=0, all_hazard=0,
                    body_steps=0, babbled=0, poison=0, all_poison=0, override=0.0, gain=0.0, sf=0, t=time.time(), vh=0.0, vlab=0.0, vlab_n=0, vboot=0.0, vboot_n=0,
                    prop=np.zeros((S, 2)), agree=np.zeros(S), won=np.zeros((S, 2)), stats_k=[[] for _ in range(S)],
                    smooth=0.0, t_window=0.0, t_act=0.0, t_world=0.0, t_memory=0.0, t_batch=0.0, t_update=0.0, t_think=0.0,
                    t_mix=0.0, mix_px=0, mix_n=0, mix_wrong=0, mix_abs=0.0, mix_grey=0, tok_g=0.0, tok_d=0.0, tok_n=0, post_err=0.0, post_n=0, rest_n=0,
                    see_err=0.0, see_copy=0.0, see_mean=0.0, see_ticks=0,
                    on_k=np.zeros(S), st_n=0, st_sum=0.0, st_sq=0.0, pg_pos=0.0, pg_abs=0.0, move_ent=0.0, held=0)
    win = new_window()
    t0 = time.time()
    for tick in range(1, on["steps"] + 1):
        if tick in sched:   # task 00094: before this tick's move, so the frame the world draws next follows the new setting
            env.reconfigure(**sched[tick])
            if mem_on:   # task 00106: the blind world must move as the real one does
                blind.reconfigure(**sched[tick])
        N = bodies_at(on, tick)
        h = obs["drives"][:N, 0]
        cmd = (h if goal_k else np.zeros(N)).astype(np.float32)
        if q_off:   # task 00089: each transformer's chain; if all would be off, the lowest stays on
            r_ = off_rng.random(S)
            is_off = np.where(is_off, r_ >= p_back, r_ < p_down)
            if is_off.all():
                is_off[0] = False
        live = np.flatnonzero(~is_off)
        win["on_k"] += ~is_off
        # 1. act: each body's move, predicted from its own last L real states (this one included)
        k = min(gms[0].stm.n, L - 1)
        idx = [gm.stm.last(k) for gm in gms[:N]]
        t_ = time.time()
        if on["ring"]:   # task 00062: only the new step
            win_in = [obs["image"][:N, None], obs["drives"][:N, None], None, None, ep_start[:N, None],
                      np.zeros((N, 1, 3), np.float32)]
        else:
            win_in = [np.stack([np.concatenate([gm.stm.frames(ix) if f == "img" else getattr(gm.stm, f)[ix], cur])
                                for gm, ix, cur in zip(gms[:N], idx, cs)]) for f, cs in
                      (("img", obs["image"][:N, None]), ("drv", obs["drives"][:N, None]), ("pa", prev_a[:N, None]),
                       ("cmd", cmd[:, None]), ("es", ep_start[:N, None]), ("act", np.zeros((N, 1, 3), np.float32)))]
        win["t_window"] += time.time() - t_
        t_ = time.time()
        if q_mix:   # task 00136: the model's own prediction of this frame mixed into it; the ring holds the mix, memory the real frame
            t_m = time.time()
            kk, st_ = len(seen_buf), gms[0].stm
            ix = st_.last(kk)
            w_img = np.concatenate([np.stack(seen_buf), obs["image"][:1]] if kk else [obs["image"][:1]])[None]
            w_drv = np.concatenate([st_.drv[ix], obs["drives"][:1]])[None].astype(np.float32)
            w_act = np.concatenate([st_.act[ix], np.zeros((1, 3), np.float32)])[None].astype(np.float32)
            w_es = np.concatenate([st_.es[ix], ep_start[:1]])[None].astype(np.uint8)
            w_dl = None   # task 00144: the offsets the window's tokens have now; the new frame's are 0
            if tok:
                w_dl = np.stack(tok_buf[len(tok_buf) - kk:] + [tok_zero])[None]
            xi, hit_, pr_ = mix_inputs(gpu, w_img, w_drv, w_act, w_es, mix_act, q_mix, int(on["mix_jacobi"]), given=kk, noise=q_noise, delta=w_dl)
            seen, m_, p_ = xi[0, -1], hit_[0, -1], pr_[0, -1]      # m_: 0 the real pixel, 1 the prediction's, 2 a random grey
            off_ = np.abs(p_[..., 0].astype(np.int16) - obs["image"][0, ..., 0].astype(np.int16))[m_ == 1]
            win["mix_px"] += m_.size
            win["mix_n"] += int((m_ == 1).sum())
            win["mix_grey"] += int((m_ == 2).sum())
            win["mix_wrong"] += int((off_ > 0).sum())      # the pixels taken from the prediction that are not the real ones
            win["mix_abs"] += float(off_.sum())
            if tick <= on["mix_record"] or tick > on["steps"] - on["mix_record"]:
                for key, v_ in (("tick", tick), ("real", obs["image"][0, ..., 0].copy()), ("pred", p_[..., 0].copy()), ("mask", m_.copy()),
                                ("seen", seen[..., 0].copy())):
                    mix_rec[key].append(v_)
            seen_buf.append(seen)
            del seen_buf[:-(L - 1)]
            live_buf.append(seen)   # task 00141
            del live_buf[:-L]
            if tok:   # task 00144: the new tick's tokens start without an offset
                tok_buf.append(tok_zero)
                del tok_buf[:-L]
            mix_pic = p_[..., 0]
            win_in[0] = seen[None, None]
            win["t_mix"] += time.time() - t_m
        if q_in:   # task 00088: one noisy view for every transformer; the ring holds it, memory gets the clean frame
            win_in[0] = noise_frames(win_in[0], act_rng, q_in)
        if blind:   # task 00118: the blind spot in what every transformer sees; memory gets the whole frame
            win_in[0] = blind_frames(win_in[0], blind)
        if clock:   # task 00140: the clock of this tick in place of the frame; memory gets the real frame
            win_in[0] = clock_frames(clock_d, np.full((N, 1), tick))
        if uni:   # the universal model: its own move prediction, and the instinct; pieces: each its own, the mean made
            for k in live:   # task 00089: back from an outage: the ticks it missed, nothing computed
                if missed[k]:
                    gpus[k].uni_ring_skip(missed[k])
                    missed[k] = 0
            tol = on["instinct_tol"]   # task 00108, online.need: the label weighted by hunger when choosing
            if on["need"]:
                tol = (on["instinct_tol"] / np.maximum(h, NEED_FLOOR)).astype(np.float32)
            props = [uni_act(umodels[k], views[k](win_in[0][:, 0])[:, None] if views[k] else win_in[0], win_in[1], win_in[5].astype(np.float32), win_in[4].astype(np.uint8),
                             agent.config["bins"], rng, on["instinct_m"], tol, on["instinct_h"],
                             on["instinct_jacobi"], on["instinct_decode"], per_body=True, ring=on["ring"], temp=on["instinct_temp"],
                             gamma=on["label_gamma"], pg=pg)
                     for k in live]
            win["move_ent"] -= float(np.mean([p[4].mean() for p in props])) * N   # task 00128: the move's entropy (dx plus dy)
            a, won = pieces_move([umodels[k] for k in live], props, on["piece_rule"], rng, lam=on["piece_lambda"], temp=on["piece_temp"])
            if gamma or slabel:   # task 00096: the predicted label of the move taken, by the transformer that made it (a mixed move: their mean)
                hp = np.stack([p[3] for p in props])                                    # [live, N]
                vh = np.where(won[:, 0] >= 0, hp[np.maximum(won[:, 0], 0), np.arange(N)], hp.mean(0)).astype(np.float32)
                win["vh"] += float(vh.sum())
            won = np.where(won >= 0, live[np.maximum(won, 0)], won)   # the pieces' own numbers
            if act_every > 1:   # task 00131: decided on ticks 1, 1 + act_every, ...; the same move made again on the ticks between
                a, won, held, decided = hold_move(a, won, held, (tick - 1) % act_every == 0)
                win["held"] += 0 if decided else N
            win["override"] += np.mean([p[1] for p in props]) * N
            win["gain"] += np.mean([p[2] for p in props]) * N
            if S > 1:
                for k, p in zip(live, props):
                    win["prop"][k] += np.abs(p[0][:, :2]).sum(0)
                    win["agree"][k] += cosine(p[0][:, :2], a[:, :2]).sum()
                    win["won"][k] += (won == k).sum(0)
        else:
            out = fwd(win_in[0], win_in[1], win_in[2], win_in[3].astype(np.float32), win_in[4].astype(np.uint8))
            a = sample_moves(agent, out, rng)
        if tok_sur and prev_N:   # each body's previous step: its surprise in the last update (the GPU is idle now)
            ce = gpu.uni_token_ce(ce_n) if ce_n else None
            for b in range(prev_N):
                gms[b].note_tokens(None if ce is None else ce[b], kinds)
        bab = rng.random(N) < eps_at(on, tick)
        if bab.any():   # keeps trying: own moves alone drift to never clicking
            nb = np.concatenate([rng.normal(0, on["babble_sigma"], (N, 2)), rng.random((N, 1)) < on["babble_click"]], 1)
            a = np.where(bab[:, None], nb, a).astype(np.float32)
        if watch:   # task 00132: the null move, whatever the model's own move prediction said
            a = np.zeros_like(a)
        if slabel:   # task 00109: each transformer's predicted label of the move made (after babbling), before the ring takes it
            if on["instinct_h"] > 1:   # task 00127: the lookahead's passes replaced the policy pass uni_candidates reuses
                a_w = win_in[5].astype(np.float32)
                a_w[:, -1] = a
                vhs = np.stack([gpus[k].forward_uni(win_in[0], win_in[1], a_w, win_in[4].astype(np.uint8), values=False,
                                                    move_probs=False, next_body=True)["next_body"][:, -1, 2] for k in range(S)], 1)
            else:
                vhs = np.stack([gpus[k].uni_candidates(np.ascontiguousarray(a[:, None, :], np.float32))[:, 0] for k in range(S)], 1)
            if pg:   # task 00128: each transformer's advantage of the move made: its candidates' mean label minus the move's
                adv = (np.stack([p[5] for p in props], 1) - vhs).astype(np.float32)   # [N, S]; the label T: lower is better
                pg_n += 1
                pg_m2 = on["pg_decay"] * pg_m2 + (1.0 - on["pg_decay"]) * float(np.mean(adv ** 2))
                win["pg_pos"] += float((adv > 0).mean()) * N
                win["pg_abs"] += float(np.abs(adv).mean()) * N
        if on["ring"]:
            for k in live:
                gpus[k].uni_ring_move(a)
        if pred_score:   # task 00139: the model's picture of this frame, from the window as it saw it, before it learns from it
            if q_mix:   # task 00141: the mix's own prediction of this frame, made above from the frames before as the model saw them
                pf = mix_pic
            else:
                st_ = gms[0].stm
                kk = min(st_.n, L - 1)
                ix = st_.last(kk)
                w_img = np.concatenate([st_.frames(ix), obs["image"][:1]])[None]
                if blind:
                    w_img = blind_frames(w_img, blind)
                if clock:   # task 00140: the window as the model was given it: the clock of each of its ticks, as memory kept them
                    w_img = clock_frames(clock_d, np.concatenate([st_.tick[ix], [tick]]))[None]
                w_drv = np.concatenate([st_.drv[ix], obs["drives"][:1]])[None].astype(np.float32)
                w_act = np.concatenate([st_.act[ix], a[:1]])[None].astype(np.float32)
                w_es = np.concatenate([st_.es[ix], ep_start[:1]])[None].astype(np.uint8)
                v = gpus[0].forward_uni_step(w_img, w_drv, w_act, w_es, kk, mode=DECODE["pair"])["values_t"][:, see_lay]
                pf = uni_frame(agent.config, np.clip(v, 0.0, 1.0))[0, ..., 0]
            real_ = obs["image"][0, ..., 0]
            if see_last is not None:   # the two that need no model: the last real frame, and the mean of all frames so far
                r64 = real_.astype(np.float64)
                win["see_err"] += float(((pf.astype(np.float64) - r64) ** 2).sum())
                if tok_rest:
                    err_of[tick] = ((pf.astype(np.float64) - r64) ** 2).sum()
                win["see_copy"] += float(((see_last.astype(np.float64) - r64) ** 2).sum())
                win["see_mean"] += float(((np.rint(see_sum / see_n) - r64) ** 2).sum())
                win["see_ticks"] += 1
            see_last = real_.copy()
            see_sum = real_.astype(np.float64) if see_sum is None else see_sum + real_
            see_n += 1
            if on["pred_record"] and (tick <= on["pred_record"] or tick > on["steps"] - on["pred_record"]
                                      or (on["pred_every"] and tick % on["pred_every"] == 0)
                                      or (freeze_at and tick > freeze_at)):   # task 00144: every tick after the freeze
                see["tick"].append(tick), see["real"].append(real_.copy()), see["pred"].append(pf.copy())
        if on["pred_record"] and not pred_score and tick <= on["pred_record"]:   # task 00118: body 0's predicted current frame and the true one
            kk = min(gms[0].stm.n, L - 1)
            ix = gms[0].stm.last(kk)
            st_ = gms[0].stm
            w_img = np.concatenate([st_.frames(ix), obs["image"][:1]])[None]
            if blind:
                w_img = blind_frames(w_img, blind)
            w_drv = np.concatenate([st_.drv[ix], obs["drives"][:1]])[None].astype(np.float32)
            w_act = np.concatenate([st_.act[ix], a[:1]])[None].astype(np.float32)
            w_es = np.concatenate([st_.es[ix], ep_start[:1]])[None].astype(np.uint8)
            pf = np.zeros(obs["image"].shape[1:3], np.uint8)
            for k in range(S):
                ck = agents[k].config
                r0, r1, c0, c1 = agent_lib.band_piece(ck)
                v = gpus[k].forward_uni_step(w_img, w_drv, w_act, w_es, kk, mode=DECODE["pair"])["values_t"][:, rec_lay[k]]
                q = uni_frame(ck, np.clip(v, 0.0, 1.0), grid=(r1 - r0 + 1, c1 - c0 + 1))[0, ..., 0]
                pf[r0 * ck["patch"]:(r1 + 1) * ck["patch"], c0 * ck["patch"]:(c1 + 1) * ck["patch"]] = q
            pred_rec.append(pf)
            pred_true.append(obs["image"][0, ..., 0].copy())
            if tick == on["pred_record"]:
                np.save(os.path.join(out_dir, "pred_frames.npy"), np.stack(pred_rec))
                np.save(os.path.join(out_dir, "pred_truth.npy"), np.stack(pred_true))
                pred_rec, pred_true = [], []
        if panels:   # task 00115: transformers 1-3's forecasts of their own panels at this step, noised, are next tick's panels 2-4
            t_p = time.time()
            if on["panel_blank"]:
                env.set_forecasts(None)
            else:
                kk = min(gms[0].stm.n, L - 1)
                ix = gms[0].stm.last(kk)
                st_ = gms[0].stm
                w_img = np.concatenate([st_.frames(ix), obs["image"][:1]])[None]
                w_drv = np.concatenate([st_.drv[ix], obs["drives"][:1]])[None].astype(np.float32)
                w_act = np.concatenate([st_.act[ix], a[:1]])[None].astype(np.float32)
                w_es = np.concatenate([st_.es[ix], ep_start[:1]])[None].astype(np.uint8)
                fc = []
                for k in range(3):
                    o = gpus[k].forward_uni_step(w_img, w_drv, w_act, w_es, kk, mode=DECODE[on["panel_decode"]])
                    v = o["values_t"][:, panel_lay[k]]
                    if on["panel_noise"] > 0:
                        v = v + panel_rng.normal(0.0, on["panel_noise"], v.shape)
                    fc.append(uni_frame(agent.config, np.clip(v, 0.0, 1.0), grid=(panel_g, panel_g)))
                env.set_forecasts(np.stack(fc, 1))
            win["t_panels"] = win.get("t_panels", 0.0) + time.time() - t_p
        missed[is_off] += 1
        win["t_act"] += time.time() - t_
        t_ = time.time()
        if tick > 1:   # scoring only: how straight the path is
            win["smooth"] += float(cosine(a[:, :2].astype(np.float64), last_a[:N, :2].astype(np.float64)).sum())
        last_a = a.copy()
        # 2. the worlds step; each body remembers its transition
        full = np.zeros((N0, 3), np.float32)
        full[:N] = a
        img, drv = obs["image"][:N].copy(), obs["drives"][:N].copy()
        if teacher is not None:   # task 00118: the targets of this step, from the frame's visible part and the canvas (cursor before the step)
            timg = teacher.target(img[..., 0], env.cursor[:N])
        if mem_on:   # task 00105: before the step, as eval_hunger.py chain
            xy = full[:, :2].astype(np.float64)
            for name, e in (("seen", env), ("blind", blind)):
                mscore[name].see(e, cosine(xy, relative(e, e.target)))
        obs, rew, done, inf = env.step(full)
        if dose and "hunger_cut" not in inf:
            raise ValueError("online.full_dose needs a world that reports hunger_cut (CircleWorld, task 00110)")
        if mmon is not None:   # task 00108: each body's hunger before and after its move, and the label it predicted for it
            mmon.add(vh, h, inf["terminal_drives"][:N, 0], inf["hunger_cut"][:N] if dose else None)
        if mem_on:
            mscore["seen"].ate(inf["success"])
            mscore["blind"].ate(blind.step(full)[3]["success"])
        win["t_world"] += time.time() - t_
        t_ = time.time()
        on_bits = dict(on=np.uint64(sum(1 << int(k) for k in live))) if q_off else {}   # task 00089
        if state:   # task 00104: each transformer's reads this tick, for memory; body 0's for the state's spread
            reads = np.stack([gpus[k].last_read for k in range(S)], 1)                # [N, S, V]
            win["st_n"] += 1
            win["st_sum"] = win["st_sum"] + reads[0].astype(np.float64)
            win["st_sq"] = win["st_sq"] + reads[0].astype(np.float64) ** 2
        for b in range(N):
            vb = dict(vh=vh[b]) if gamma else (dict(vhs=vhs[b]) if slabel else {})    # task 00096; task 00109
            if pg:   # task 00128
                vb["adv"] = adv[b]
            if dose:   # task 00110
                vb["cut"] = inf["hunger_cut"][b]
            if teacher is not None:   # task 00118: this step's target, the gap filled from what was seen before
                vb["timg"] = timg[b][..., None]
            if state:
                vb["st"] = reads[b].astype(np.float16)
            if clock:   # task 00140: the tick this step was lived at
                vb["tick"] = tick
            gms[b].stm.add(img=img[b], nimg=inf["terminal_image"][b], drv=drv[b], ndrv=inf["terminal_drives"][b],
                           pa=prev_a[b], pr=prev_r[b], es=ep_start[b], act=a[b], rew=rew[b], done=done[b],
                           hit=inf["success"][b], cmd=cmd[b], **on_bits, **vb)
        if slabel:   # task 00109: the step before the new one gets its stored labels, once; the monitor of what memory holds
            ii = [gms[b].write_label(on["label_gamma"]) for b in range(N)]
            if ii[0] is not None:
                sm_ = [gms[b].stm for b in range(N)]
                smon.add(np.array([m_.lab[i_].mean() for m_, i_ in zip(sm_, ii)]), np.array([m_.drv[i_, 0] for m_, i_ in zip(sm_, ii)]),
                         np.array([m_.ndrv[i_, 0] for m_, i_ in zip(sm_, ii)]),
                         np.array([m_.cut[i_] for m_, i_ in zip(sm_, ii)]) if dose else None)   # task 00110
        if thinking:   # the window ending in the new step: the world's new half, the old thought; moves up to now
            t_think = time.time()
            ix = [gm.stm.last(min(gm.stm.n, L - 1)) for gm in gms[:N]]
            st_ = lambda f, new: np.stack([np.concatenate([gm.stm.frames(i) if f == "img" else getattr(gm.stm, f)[i], new[b:b + 1]])   # noqa: E501,E731
                                           for b, (gm, i) in enumerate(zip(gms[:N], ix))])
            dream = None
            if env.cfg.mode == "dream":
                dream = thought_dream(gpus[-1], st_("img", obs["image"]), st_("drv", obs["drives"]).astype(np.float32),
                                      st_("act", np.zeros((N, 3), np.float32)), st_("es", done.astype(np.uint8)),
                                      on["thought_jacobi"], on["thought_decode"])
            obs = dict(obs, image=env.think(dream))
            win["t_think"] += time.time() - t_think
        hz = inf["gt_in_hazard"][:N] if "gt_in_hazard" in inf else np.zeros(N, bool)     # scoring only
        win["step_hits"] += int(inf["success"][0])
        win["hazard"] += int(hz[0])
        win["hazard_felt"] += int(hz[0] and inf["terminal_drives"][0, 0] - drv[0, 0] > 1.5 * env_cfg.h_rate)
        win["capped"] += int(drv[0, 0] >= 1.0 - 1e-6)
        win["all_hits"] += int(inf["success"][:N].sum())
        if "gt_hazard_click" in inf:    # poison clicks (scoring only)
            win["poison"] += int(inf["gt_hazard_click"][0])
            win["all_poison"] += int(inf["gt_hazard_click"][:N].sum())
        win["all_hazard"] += int(hz.sum())
        win["body_steps"] += N
        win["babbled"] += int(bab.sum())
        if done[0]:
            win["eps"].append((bool(inf["ep_success"][0]), float(inf["ep_length"][0]), float(inf["ep_clicks"][0])))
        prev_a[:N] = executed_action(a)
        prev_r[:N] = (rew[:N] * ppo["reward_scale"]).astype(np.float32)   # stored for completeness; the model zeroes it
        prev_a[:N][done[:N].astype(bool)] = 0.0
        prev_r[:N][done[:N].astype(bool)] = 0.0
        ep_start[:N] = done[:N]
        for b in range(N):
            gms[b].decide(tick)
        # 3. learn from the newest window of every active body plus replayed ones
        ce_n, prev_N = 0, N
        win["t_memory"] += time.time() - t_
        t_ = time.time()
        if gms[0].stm.n >= Lm + lag:
            ce_n = N
            if N == 1:
                rows = gms[0].rows(Bm, rng, lag)
            else:
                parts = [gm.newest(lag) for gm in gms[:N]]
                if store.n:
                    parts.append(gms[0].replayed(Bm - 1, rng))
                else:
                    parts.append(gms[0]._from_stm(gms[0].stm.starts(Lm, Bm, rng, lag)[1:], lag))
                rows = {f: np.concatenate([p[f] for p in parts]) for f in gms[0].keys}
            brows = dict(rows, b_img=blind_frames(rows["b_img"], blind)) if blind and "b_img" in rows else rows   # task 00118
            if refresh and meal:   # task 00108: each transformer's own tail, and so its own label
                vbs = boot_values(gpus, brows, L if state else None, mean=False)
                labels = [meal_target(rows["pr_real"], rows["tw"], v_) for v_ in vbs]
                rows["pr"] = np.mean(labels, 0).astype(np.float32)
                vb = vbs.mean(0)
                win["vboot"] += float(vb.sum())
                win["vboot_n"] += vb.size
            elif refresh:   # task 00098: the tails from the current transformers, their mean prediction of the move made
                vb = boot_values(gpus, brows, L if state else None)
                rows["pr"] = rows["pr_real"] + rows["tw"] * vb
                win["vboot"] += float(vb.sum())
                win["vboot_n"] += vb.size
            if lref:   # task 00112: each transformer's own label, from its fresh prediction of the next move (label channel)
                vbs = boot_values(gpus, brows, mean=False, chan=2)
                labels = [meal_target(rows["pr_real"], rows["tw"], v_) for v_ in vbs]
                rows["pr"] = np.mean(labels, 0).astype(np.float32)
                win["vboot"] += float(vbs.mean(0).sum())
                win["vboot_n"] += vbs[0].size
            elif slabel:   # task 00109: the stored labels, each transformer its own (the mean in the shared rollout)
                rows["pr"] = rows["lab"].mean(2).astype(np.float32)
            if gamma or slabel:
                win["vlab"] += float(rows["pr"].sum())
                win["vlab_n"] += rows["pr"].size
            if future_k:   # the next body's hunger is only a target: the inputs keep the hunger of each step
                rows["ndrv"] = rows["ndrv"].copy()
                rows["ndrv"][..., 0] = rows["pr"]
            seen_in = None
            if delayed:   # task 00091: the composite as the input, the present tiled as the target
                seen_in = (rows["img"], rows["drv"])
                rows = dict(rows, img=delay_targets(rows["img"]))
            elif panels:   # task 00115: the composite as shown as the input; panel i's target the real frame i ticks after panel 1's
                seen_in = (rows["img"], rows["drv"])
                rows = dict(rows, img=panel_targets(rows["f_img"], L))
            elif blind and on["blind_target"]:   # task 00118 (vm-00106): the gap in the targets too, black or filled by the teacher
                seen_in = (blind_frames(rows["img"], blind), rows["drv"])
                rows = dict(rows, img=seen_in[0] if on["blind_target"] == "black" else rows["timg"])
            elif clock:   # task 00140: every step of every window is given the clock of its own tick; the targets are the real frames
                seen_in = (clock_frames(clock_d, rows["tick"]), rows["drv"])
            sf_idx = None
            if on["sf_beside"]:   # task 00152: the windows that get dreamed steps are copies; the batch's own keep their real inputs
                ok = np.flatnonzero(~rows["es"][:, 1:].any(1))
                ok = ok[ok >= ce_n]
                rows, sf_idx = sf_copies(rows, rng.choice(ok, min(on["sf_windows"], len(ok)), replace=False))
            if state:   # task 00104: the pairs' first and next windows
                ro1, ro2 = pair_rollouts(len(rows["img"]))
                fill_rollout(ro1, {k: v[:, :L] for k, v in rows.items()}, L)
                fill_rollout(ro2, {k: v[:, L:] for k, v in rows.items()}, L)
                reads1 = rows["st"][:, :L].astype(np.float32)                         # [pairs, L, S, V]
            else:
                ro = rollout(len(rows["img"]))
                fill_rollout(ro, rows, L)
            zeros = np.zeros(len(rows["img"]), np.float32)
            win["t_batch"] += time.time() - t_
            t_ = time.time()
            if state:   # task 00104: every piece its own update on the same pairs, from its own reads
                stats, who = [], []
                for k, g in enumerate(gpus):
                    stats.append(g.update_pairs(ro1, ro2, reads1[:, :, k], ppo, grad=bool(on["state_grad"]),
                                                stats=tick % on["stats_every"] == 0))
                    who.append(k)
                if stats[0] is not None:
                    win["stats"].append({key: float(np.mean([s_[key] for s_ in stats])) for key in stats[0]
                                         if isinstance(stats[0][key], (int, float))})
                    if S > 1:
                        for k, s_ in zip(who, stats):
                            win["stats_k"][k].append(s_)
                st = None
            elif S > 1:   # every piece its own gradient step on the same rows (task 00059)
                stats, who = [], []   # who: the piece of each stats entry (task 00089: off pieces take no update)
                shared = noised(rows)   # task 00088: one noisy input for all pieces, fresh each update
                for k, (g, ag) in enumerate(zip(gpus, agents)):
                    if is_off[k]:   # task 00089: an off transformer does not learn
                        continue
                    if g:   # a GPU rollout holds only the data: one for all pieces
                        if refresh and meal:   # task 00108: this transformer's own label (set_batch copies at once)
                            ro.ndrv[:, :, 0] = labels[k].T
                        elif slabel:   # task 00109: its own stored labels, the body label's target (the prev_reward slot); task 00112: re-labeled
                            ro.pr[:, :] = (labels[k] if lref else rows["lab"][:, :, k]).T
                        sm = ((rows["on"] >> np.uint64(k)) & np.uint64(1)).astype(np.uint8) if q_off else None   # the steps it saw
                        stats.append(g.update_rollout(ro, ppo, ag, sync=False, stats=tick % on["stats_every"] == 0,
                                                      inputs=seen_in if seen_in is not None else shared if q_in or blind else damaged(rows), step_mask=sm,
                                                      move_weight=pg_weight(rows["adv"][:, :, k], N) if pg else None))
                        who.append(k)
                    else:   # a C++ rollout belongs to its agent
                        rk = ro if k == 0 else piece_rollout(k, len(rows["img"]))
                        if k:
                            fill_rollout(rk, rows, L)
                        stats.append(ag.update(rk, zeros, ppo))
                if tied and tick - last_tie >= on["tie_every"]:   # task 00079: an average every so many ticks; 1: every update
                    if on["tie_every"] > 1:
                        win["tie_gap"] = table_gap(gpus, tied)
                    cuda_lib.tie(gpus, tied)
                    last_tie = tick
                if stats[0] is not None:
                    win["stats"].append({key: float(np.mean([s_[key] for s_ in stats])) for key in stats[0]
                                         if isinstance(stats[0][key], (int, float))})
                    for k, s_ in zip(who, stats):
                        win["stats_k"][k].append(s_)
            elif gpu:
                inputs = seen_in if seen_in is not None else noised(rows) if q_in or blind else damaged(rows)
                if q_mix and mix_live:   # task 00141: the newest window as the model was given it while it lived; the others made again
                    t_m = time.time()
                    if len(live_buf) != L or ce_n != 1:
                        raise RuntimeError("online.mix_live: the frames of the last %d ticks are not all kept" % L)
                    made = [np.stack(live_buf)[None]]
                    if len(rows["img"]) > 1:
                        made.append(mix_inputs(gpu, rows["img"][1:], rows["drv"][1:], rows["act"][1:], rows["es"][1:], mix_rng, q_mix,
                                               int(on["mix_jacobi"]), noise=q_noise)[0])
                    inputs = (np.concatenate(made), rows["drv"])
                    win["t_mix"] += time.time() - t_m
                    t_ += time.time() - t_m
                elif q_mix:   # task 00136: every window's mix made again from its first frame on, with the model as it is now
                    t_m = time.time()
                    inputs = (mix_inputs(gpu, rows["img"], rows["drv"], rows["act"], rows["es"], mix_rng, q_mix, int(on["mix_jacobi"]),
                                         noise=q_noise)[0], rows["drv"])
                    win["t_mix"] += time.time() - t_m
                    t_ += time.time() - t_m   # its time is its own, not the update's
                if on["sf_windows"]:   # self-forcing (task 00039): replayed windows only, none with an episode start
                    if sf_idx is not None:   # task 00152: the copies made above
                        idx = sf_idx
                    else:
                        ok = np.flatnonzero(~rows["es"][:, 1:].any(1))
                        ok = ok[ok >= ce_n]
                        idx = rng.choice(ok, min(on["sf_windows"], len(ok)), replace=False)
                    k = np.full(len(idx), on["sf_steps"]) if on["sf_fixed"] else rng.integers(1, on["sf_steps"] + 1, len(idx))
                    inputs = dream_inputs(gpu, inputs[0] if q_mix else rows["img"], rows["drv"], rows["act"], rows["es"], idx, k,
                                          on["sf_jacobi"])   # with the mix: the dreamed steps start from the frames as seen
                    win["sf"] += len(idx)
                frozen = bool(freeze_at and tick > freeze_at)   # task 00144: the weights take no step any more
                if tok and len(tok_buf) != L:
                    raise RuntimeError("online.tok: the offsets of the last %d ticks are not all kept" % L)
                if frozen and not tok:
                    st = None   # nothing learns: no pass
                else:
                    st = gpu.update_rollout(ro, ppo, agent, sync=False, stats=tick % on["stats_every"] == 0,
                                            inputs=inputs, move_weight=pg_weight(rows["adv"][:, :, 0], N) if pg else None,
                                            **(dict(delta=np.stack(tok_buf)[None], frozen=frozen) if tok or frozen else {}))
                resting = False
                if tok_rest and not frozen:   # a rest begins, goes on or ends; the picture of a tick in a rest is counted by its place in it
                    if rest_left == 0 and rest_rng.random() < tok_rest[0]:
                        rest_left, rest_age = int(rest_rng.integers(1, int(tok_rest[1]) + 1)), 0
                    if rest_left:
                        resting, rest_left, rest_age = True, rest_left - 1, rest_age + 1
                        win["rest_n"] += 1
                        rest_of[tick] = rest_age
                if tok and resting:   # no step of the tokens: the pass's gradient at them is left unused
                    g_rms = float(np.sqrt((gpu.uni_delta_grads(1, L)[0][slice(None) if tok_pos is None else tok_pos][:, tok_mask].astype(np.float64) ** 2).mean()))
                    win["tok_g"] += g_rms
                    win["tok_d"] += float(np.sqrt((np.stack(tok_buf)[:, tok_mask].astype(np.float64) ** 2).mean()))
                    win["tok_n"] += 1
                elif tok:   # task 00144: the window's tokens take their step against the pass's gradient at their offsets
                    new, g_rms = token_step(np.stack(tok_buf), gpu.uni_delta_grads(1, L)[0], tok_mask, tok_state, tok, steps=tok_pos)
                    tok_buf[:] = list(new)
                    win["tok_g"] += g_rms
                    win["tok_d"] += float(np.sqrt((new[:, tok_mask].astype(np.float64) ** 2).mean()))
                    win["tok_n"] += 1
                    # online.tok_again: the frame the model keeps of this tick is made again from the tokens of the ticks
                    # before it as the step has left them: the dream that had this error, with the correction the error
                    # gave. Then, for each further time, one more step of the tokens (a pass that changes no weight, on the
                    # window as it now is; its gradient measured against the usual size of the tick's first) and the frame
                    # again. The new frame's own tokens start without an offset. No pixel of the real frame is given.
                    for i_ in range(tok_again):
                        if i_:
                            gpu.update_rollout(ro, ppo, agent, sync=False, stats=False, inputs=(np.stack(live_buf)[None], rows["drv"]),
                                               delta=np.stack(tok_buf)[None], frozen=True)
                            tok_buf[:] = list(token_step(np.stack(tok_buf), gpu.uni_delta_grads(1, L)[0], tok_mask, tok_state, tok, keep=True, steps=tok_pos)[0])
                        made_ = mix_inputs(gpu, np.stack(live_buf)[None], rows["drv"][:1], rows["act"][:1], rows["es"][:1], np.random.default_rng(0),
                                           1.0, int(on["mix_jacobi"]), given=L - 1, delta=np.stack(tok_buf[:-1] + [tok_zero])[None])[2][0, -1]
                        live_buf[-1] = seen_buf[-1] = made_
                        tok_buf[-1] = tok_zero
                    if tok_last:   # one more step of the tokens on the window as it is kept: the new frame's tokens get a correction of their own
                        gpu.update_rollout(ro, ppo, agent, sync=False, stats=False, inputs=(np.stack(live_buf)[None], rows["drv"]),
                                           delta=np.stack(tok_buf)[None], frozen=True)
                        tok_buf[:] = list(token_step(np.stack(tok_buf), gpu.uni_delta_grads(1, L)[0], tok_mask, tok_state, tok, keep=True, steps=tok_pos)[0])
                    if tok_again:
                        truth_ = rows["img"][0, -1, ..., 0]
                        win["post_err"] += float(((made_[..., 0].astype(np.float64) - truth_) ** 2).sum())
                        win["post_n"] += 1
                        if see["tick"] and see["tick"][-1] == tick:   # a tick whose picture is kept: its frame made again too
                            post["tick"].append(tick), post["real"].append(truth_.copy()), post["pred"].append(made_[..., 0].copy())
                if tok_dump and tick - L + 1 > on["steps"] - L + 1 - tok_dump:   # the window's oldest tick: nothing of it changes any more
                    dump["tick"].append(tick - L + 1), dump["seen"].append(live_buf[0][..., 0].copy())
                    dump["drv"].append(np.array(rows["drv"][0, 0], np.float32)), dump["delta"].append(tok_buf[0][tok_mask].astype(np.float32))
                d0_ = dreams_from or freeze_at
                if dreams and tick > d0_ and (tick - d0_) % dreams[0] == 0:   # task 00144: a free dream from the present window
                    ix_ = gms[0].stm.last(L - 1)
                    true_dreams["tick"].append(tick)
                    true_dreams["pred"].append(free_dream(gpu, live_buf[1:], gms[0].stm.drv[ix_], dreams[1], int(on["mix_jacobi"]),
                                                          delta=tok_buf[1:] if tok else None))
            else:
                st = agent.update(ro, zeros, ppo)
            if S == 1 and st is not None:
                win["stats"].append(st)
            if fast:   # task 00105: each transformer's fast step, from the gradient of the newest window alone
                if ("new", 1) not in rollouts:
                    rollouts[("new", 1)] = cuda_lib.Rollout(L, 1, agent.config["img"], next_frames=False, img_w=agent.config["img_w"])
                ro_new = rollouts[("new", 1)]
                fill_rollout(ro_new, {k: v[:1] for k, v in rows.items()}, L)
                new_in = None   # task 00143: the newest window as the update gave it (black, the mix, noise), not the real frames
                if S == 1 and inputs is not None:
                    new_in = (np.ascontiguousarray(inputs[0][:1]), np.ascontiguousarray(inputs[1][:1]))
                for g in gpus:
                    g.newest_fast(ro_new, fast, on["fast_k"], ppo, inputs=new_in)
            if on["profile"] and gpu:   # wait for the updates, so that their time is theirs
                for g in gpus:
                    g.sync()
            win["t_update"] += time.time() - t_
        if panels and tick <= on["panel_record"]:   # task 00115: body 0's composites of the first panel_record ticks, for panel_video.py
            panel_rec.append(obs["image"][0].copy())
            if tick == on["panel_record"]:
                np.save(os.path.join(out_dir, "panel_frames.npy"), np.stack(panel_rec))
                panel_rec = []
        if tick <= on["frame_record"]:   # task 00111: body 0's frames of the first frame_record ticks (frames.npy), in any world
            frame_rec.append(obs["image"][0].copy())
            if tick == on["frame_record"]:
                np.save(os.path.join(out_dir, "frames.npy"), np.stack(frame_rec))
                frame_rec = []
        if panels and (tick - 1) % on["panel_snap"] < 6:   # task 00115: 6 consecutive composites of body 0 every panel_snap ticks (and at birth)
            panel_strip.append(obs["image"][0].copy())
            if len(panel_strip) == 6:
                from PIL import Image
                Image.fromarray(np.concatenate(panel_strip, 1)).save(os.path.join(out_dir, "panels_%07d.png" % (tick - 5)))
                panel_strip = []
        if tick % on["save_every"] == 0:
            for k, (g, ag) in enumerate(zip(gpus, agents)):
                if g:
                    g.sync_to(ag)
                ag.save(os.path.join(out_dir, ckpt_name(tick, k, S)), with_optimizer=False)
        if tick % on["log_every"] == 0:
            eps, le, bs = win["eps"], on["log_every"], max(1, win["body_steps"])
            row = dict(step=tick, time=time.time() - t0, sps=le / max(1e-9, time.time() - win["t"]), bodies=N,
                       episodes=len(eps), hits=sum(e[0] for e in eps),
                       ep_len=float(np.mean([e[1] for e in eps])) if eps else None,
                       step_hits=win["step_hits"], hazard_frac=win["hazard"] / le,
                       hazard_felt=win["hazard_felt"] / le, hunger_capped=win["capped"] / le, hunger=float(h[0]),
                       all_hits_per_1k=1000.0 * win["all_hits"] / bs, all_hazard_frac=win["all_hazard"] / bs,
                       babbled=win["babbled"] / bs, eps=eps_at(on, tick), poison=win["poison"],
                       all_poison_per_1k=1000.0 * win["all_poison"] / bs, instinct_override=win["override"] / bs,
                       instinct_gain=win["gain"] / bs, sf_dreamed=win["sf"], smooth=win["smooth"] / bs,
                       **{k: 1000.0 * win[k] / le for k in win if k.startswith("t_") and k != "t"})
            if gamma:   # task 00096: the mean predicted label of the moves taken, and the mean label trained on
                row.update(value_pred=win["vh"] / bs, value_label=win["vlab"] / max(1, win["vlab_n"]))
            if refresh:   # task 00098: the mean fresh tail
                row.update(value_boot=win["vboot"] / max(1, win["vboot_n"]))
            if pg:   # task 00128: the advantages' scale, the share of positive ones, their mean size; the move's entropy
                row.update(pg_scale=pg_scale(), pg_pos=win["pg_pos"] / bs, pg_abs=win["pg_abs"] / bs, move_ent=win["move_ent"] / bs)
            if act_every > 1:   # task 00131: the share of body-ticks whose move was a held one
                row.update(held=win["held"] / bs)
            if pred_score:   # task 00139: the summed squared error a frame, in grey levels: the picture, copy, the mean frame
                nt_ = max(1, win["see_ticks"])
                row.update(pred_err=win["see_err"] / nt_, pred_copy=win["see_copy"] / nt_, pred_mean=win["see_mean"] / nt_)
            if q_mix:   # task 00136: the share of the pixels seen that came from the prediction; of those, the share that
                # are not the real pixel, and their mean distance from it in grey levels (body 0, the life's own ticks)
                row.update(mix_share=win["mix_n"] / max(1, win["mix_px"]), mix_wrong=win["mix_wrong"] / max(1, win["mix_n"]),
                           mix_err=win["mix_abs"] / max(1, win["mix_n"]))
                if q_noise:   # task 00137: the share of the pixels seen that were a random grey
                    row.update(noise_share=win["mix_grey"] / max(1, win["mix_px"]))
            if tok:   # task 00144: the usual size (rms) of the gradient at the learning tokens' offsets, and of the offsets
                row.update(tok_grad=win["tok_g"] / max(1, win["tok_n"]), tok_rms=win["tok_d"] / max(1, win["tok_n"]))
                if tok_again:   # the frame made again against the real one: the summed squared error a frame, as pred_err
                    row.update(post_err=win["post_err"] / max(1, win["post_n"]))
                if tok_rest:   # the share of the ticks in a rest
                    row.update(rest_share=win["rest_n"] / max(1, win["tok_n"]))
            if fast:   # task 00105: |F| / |S| over all parameters, and the largest by tensor, the mean over transformers
                rat, worst = [], []
                lay = agent.param_layout()
                for g in gpus:
                    F_, P_ = g.fast(0), g.params()
                    S_ = P_ - F_
                    rat.append(float(np.linalg.norm(F_) / max(np.linalg.norm(S_), 1e-12)))
                    worst.append(max(float(np.linalg.norm(F_[o:o + n]) / max(np.linalg.norm(S_[o:o + n]), 1e-12)) for _, o, n in lay if n))
                row.update(fast_ratio=float(np.mean(rat)), fast_ratio_max=float(np.mean(worst)))
            if mem_on:   # task 00105: the memory measure's sums and counts since the last row, by bin
                row["mem"] = dict(seen=mscore["seen"].take(), blind=mscore["blind"].take())
            if mmon is not None:   # task 00108: predicted and real V by ticks to the next meal (MEAL_BIN_NAMES), since the last row
                row["meal"] = mmon.take()
            if smon is not None:   # task 00109: the labels stored in memory, by ticks to the next meal
                row["meal_stored"] = smon.take()
            if state and win["st_n"]:   # task 00104: how much body 0's reads vary over the window, mean over pieces and values
                mu = win["st_sum"] / win["st_n"]
                row["state_spread"] = float(np.sqrt(np.maximum(win["st_sq"] / win["st_n"] - mu ** 2, 0.0)).mean())
            if win["stats"]:
                row.update({k: float(np.mean([s[k] for s in win["stats"]])) for k in LIFE_STATS
                            if k in win["stats"][0]})
            if S > 1:   # per piece: its prediction, its proposals' size and their agreement with the move made
                for k in range(S):
                    if win["stats_k"][k]:
                        row.update({"%s_p%d" % (key, k): float(np.mean([s_[key] for s_ in win["stats_k"][k]]))
                                    for key in ("uni_ce_body", "uni_ce_patch", "uni_ce_move")
                                    if key in win["stats_k"][k][0]})
                    row["prop_dx_p%d" % k], row["prop_dy_p%d" % k] = (win["prop"][k] / bs).tolist()
                    row["agree_p%d" % k] = float(win["agree"][k] / bs)
                    row["won_x_p%d" % k], row["won_y_p%d" % k] = (win["won"][k] / bs).tolist()   # max, gain
            for k_ in (on.get("env_sched") or {}):   # task 00094: the scheduled settings as they stand
                row["env_" + k_] = getattr(env.config, k_)
            if q_off:   # task 00089: the share of ticks each piece was on
                row["off_share"] = 1.0 - float(win["on_k"].mean()) / le
                row.update({"on_p%d" % k: float(win["on_k"][k]) / le for k in range(S)})
            if "tie_gap" in win:
                row["tie_gap"] = win.pop("tie_gap")
            row.update(gate_metrics(gms))
            if hasattr(env, "stats"):
                row.update(env.stats())
            if teacher is not None:   # task 00118: the teacher's fill against the true gap (scoring only)
                row.update(teacher.take())
            mf.write(json.dumps(row) + "\n")
            mf.flush()
            print("tick %7d  %5.1f tps  bodies %2d  hits %3d (all bodies %5.1f per 1k)  pred %.5f  drive %.5f  "
                  "act %.5f/%.5f  in hazard %.3f" % (
                      tick, row["sps"], N, row["step_hits"] if env_cfg.respawn else row["hits"], row["all_hits_per_1k"],
                      row.get("pred_mse", float("nan")), row.get("drive_mse", float("nan")),
                      row.get("act_drive_mse", float("nan")), row.get("act_frame_mse", float("nan")),
                      row["hazard_frac"]), flush=True)
            win = new_window()
    for k, (g, ag) in enumerate(zip(gpus, agents)):
        if g:
            g.sync_to(ag)
            if fast:   # task 00105: F alone, so that S = the checkpoint - F can be recovered
                np.save(os.path.join(out_dir, ckpt_name("final", k, S).replace(".bin", "_fast.npy")), g.fast(0))
        ag.save(os.path.join(out_dir, ckpt_name("final", k, S)), with_optimizer=g is None)
    if see["tick"]:   # task 00139: the real frames and the model's pictures of them
        np.savez_compressed(os.path.join(out_dir, "pred_frames.npz"), **{key: np.array(v_) for key, v_ in see.items()})
    if tok_rest:   # task 00144: the rests: each tick's place in its rest (the picture of the next tick is that many ticks without correction)
        np.savez_compressed(os.path.join(out_dir, "rest_ticks.npz"), rest=rest_of, err=err_of)
    if dump["tick"]:   # task 00146: the frames as given and the offsets the ticks left the window with
        np.savez(os.path.join(out_dir, "tok_dump.npz"), **{key: np.array(v_) for key, v_ in dump.items()})
    if post["tick"]:   # task 00144: the same ticks' frames as the model kept them, made again from the corrected tokens
        np.savez_compressed(os.path.join(out_dir, "post_frames.npz"), **{key: np.array(v_) for key, v_ in post.items()})
    if true_dreams["tick"]:   # task 00144: the free dreams after the freeze: their start ticks and frames [n, length, H, W]
        np.savez_compressed(os.path.join(out_dir, "true_dreams.npz"), tick=np.array(true_dreams["tick"]), pred=np.array(true_dreams["pred"]))
    if q_mix and mix_rec["tick"]:   # task 00136: what body 0 was shown at the life's first and last ticks
        np.savez_compressed(os.path.join(out_dir, "mix_frames.npz"), **{key: np.array(v_) for key, v_ in mix_rec.items()})
    mf.close()


if __name__ == "__main__":
    main()
