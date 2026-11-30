"""One lifetime: a single agent in a single world, learning on every step. No reward anywhere.

Two ways to act (online.actor):
  planner  vm-00005: the CEM planner on the latent world model (below).
  self     vm-00006, the basic agent (babbles instead with probability explore_eps): the model reads its last ctx
           real states (frames, drives, moves) and predicts
           the next one: next move (policy head), next frame and drives (prediction head, given that move). It makes
           the predicted move (sampled) and learns, every step, from what actually happened: the real next frame and
           drives, and the move it made (ppo.move_coef). With online.goal=1 every token also carries the hunger to be
           relieved within the next goal_k steps: in training the true value from memory (hindsight), when acting
           the current hunger. It uses the scalar token slot (model.use_prev_reward=1), which carries no reward here.

Planner, every step:
  1. Act. The CEM planner of plan.py plans with the current weights. If its plan does not lower the imagined hunger
     below doing nothing by at least `explore_gain` per step (the model sees no way to relieve hunger), or with
     probability `explore_eps`, the agent babbles instead: dx, dy ~ N(0, babble_sigma), click with probability
     babble_click (as the vm-00002 babbler). Early in life the model imagines no relief, so the agent babbles;
     later the planner takes over near circles. There is no phase switch.
  2. The world steps (auto-reset after a hit or 200 steps). The transition goes into a replay memory: a ring buffer
     of the agent's own past `replay` steps.
  3. Learn: one gradient step on `batch` sequences of `ctx` consecutive steps. It always includes the newest sequence
     (ending at this step); the other batch-1 are drawn uniformly from the memory. Losses as in reward-free babbling
     (ppo.use_ppo=0): next frame, next drives, inverse dynamics and latent chains. With model.one_frame=1 every
     prediction uses only the current frame.

The world computes a reward (it always does), but nothing reads it: the model never sees it (use_prev_reward=0),
and the losses never use it (use_ppo=0).

Memory (online.memory):
  stream  vm-00005/6: every step enters the ring buffer; replayed sequences start anywhere in it.
  gated   vm-00007 (GatedMemory): a short-term buffer of the last `stm` steps, and a long-term memory of `replay`
          steps kept as whole chunks of ctx steps. Each chunk enters long-term memory when it leads to hunger relief
          (store_relief), when it was surprising (store_surprise: the top fraction of chunks by the error of the
          model's prediction of the next state: frame, drives and, for the self actor, the move), or else with
          probability store_base. Surprise is measured right after each step, before learning from it, and only
          decides what is stored: the model never sees it.

Outputs (default ~/data/research/visual-motor-agent/exp_NNNNN/RRR_name_sS/):
  info.json; metrics.jsonl (every log_every steps: hits, episode lengths, share of planner steps, losses, steps/s);
  ckpt_NNNNNNNN.bin every save_every steps (weights only); ckpt_final.bin.

Usage:
    ./venv/bin/python online.py --config configs/L_online.json --seed 1 --exp 5
    ./venv/bin/python online.py --config configs/L_online.json --set online.batch=1 --set online.replay=8   # no memory
"""
import argparse
import collections
import dataclasses
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import agent_lib  # noqa: E402
from evaluate import executed_action  # noqa: E402
from output_name import next_output  # noqa: E402
from plan import CEMPlanner  # noqa: E402
from train import git_hash, set_path  # noqa: E402
from world import CircleWorld, EnvConfig  # noqa: E402

DEFAULT_ONLINE = dict(steps=200_000, batch=8, replay=100_000, explore_gain=0.02, explore_eps=0.05,
                      babble_sigma=0.607, babble_click=0.1, save_every=10_000, log_every=1_000, threads=8,
                      planner=None, actor="planner", goal=0, goal_k=12, click_bias=None,
                      memory="stream", stm=256, relief_k=12, store_relief=0, store_surprise=0.0, store_base=1.0,
                      store_warmup=1_000, surprise_window=1_000, device="cpu",
                      # task 00031: which stored chunk a new one replaces once long-term memory is full
                      ltm_evict="oldest",
                      # task 00020 (lifetime.py; online.py reads goal_mode only): the hindsight command's form, and
                      # parallel bodies with a shrinking schedule, exploration decay
                      goal_mode="relief", bodies=1, bodies_hold=0, bodies_halve=0, explore_eps_end=None,
                      explore_decay=0,
                      # task 00023 (the universal model): the hunger instinct, one-step lookahead over instinct_m
                      # candidate moves (0: the policy alone), keeping the first sample within instinct_tol of the best
                      instinct_m=0, instinct_tol=0.005,
                      # task 00082: the hunger the move token predicts, and the instinct reads, is the mean over the next
                      # future_k ticks (0: the next tick; 1 is the same thing, through the hindsight labels)
                      future_k=0,
                      # task 00096: a bootstrapped value in place of the k-tick mean: the label of step j is (1 - g) sum_{i<n} g^i h_{j+i}
                      # + g^n vh_{j+n}, h the hunger after a step, vh the model's own predicted label of the move taken at that step
                      # (stored while acting); the exponentially weighted mean of all future hunger. 0: off. value_n: real
                      # ticks before the tail (None: future_k)
                      value_gamma=0.0, value_n=None,
                      # task 00098: the value's tail made fresh at every update, the mean of every transformer's predicted label of the
                      # move made n steps later (a forward pass without gradient over the windows that start n steps later), in place
                      # of the stored winner's prediction; long-term memory then keeps n steps past each chunk. 0: off
                      value_refresh=0,
                      # task 00108: what the value learns. hunger: the above. meal: how soon the next meal comes, learned back in time:
                      # V = 1 on the step whose hunger falls (a meal); else minus the hunger the step added (a poison's 0.5, the drift's
                      # 0.001) + value_gamma x each transformer's own fresh prediction for the next step (one step: value_n 1, with
                      # value_refresh); clipped to [-1, 1], stored as T = (1 - V) / 2 (lower is better, as hunger)
                      value_target="hunger",
                      # task 00108: the label weighted by hunger when choosing: the instinct's tolerance divided by max(hunger, NEED_FLOOR)
                      need=0,
                      # task 00109: the stored meal label in the body's own channel (model.body_label): when acting each transformer
                      # scores the move made; one tick later step t's label is written to memory once, never re-labeled: a meal 1,
                      # else label_gamma x that transformer's prediction for the next step's move, less the hunger a poison added
                      # (a rise above POISON_RISE; no cost for the drift). "": off
                      label="", label_gamma=0.95,
                      # task 00110 (with label = meal): a poison costs its full dose at any hunger, the hunger the cap at 1 cut off
                      # counted (the world's info hunger_cut, memory field cut); what the model senses is unchanged. 0: off
                      full_dose=0,
                      # task 00112 (with label = meal): the label re-labeled at every update in place of stored once: memory keeps the
                      # facts (hunger before and after, the cut, one step past each chunk) and each transformer's label of step t is
                      # the stored label's rule with its current prediction for the move made at t + 1 (a forward pass without
                      # gradient over the window one step later, the label channel). 0: off
                      label_refresh=0,
                      # task 00117 (with label = meal and full_dose): a meal worth its size, V = min(1, relief / meal_size), the
                      # relief counting what the floor at 0 cut off (the world's signed hunger_cut); a meal is a step whose full
                      # change, rise + cut, is negative. 0: off (every meal V = 1, as before)
                      meal_size=0.0,
                      # task 00118: a blind spot, [x, y, w, h] px of the model's frame set to 0 in everything the model sees (acting,
                      # every update's inputs, the label's bootstrap windows); the world, memory and targets stay whole. []: off
                      blind=[],
                      # task 00118: body 0's predicted current frame (each piece its own block, decoded pair, from the frame as the
                      # model sees it) and the true frame, for the first N ticks (pred_frames.npy, pred_truth.npy). 0: off
                      pred_record=0,
                      # task 00139 (one transformer on the GPU with the ring; a plain life or one with online.blind): at every
                      # tick, before the model learns from the frame, its picture of that frame: the sharp decoding (pair) of
                      # what it predicts for the current frame from the window as it saw it. In the metrics, the mean over
                      # the ticks of the summed squared error in grey levels: pred_err (the picture), pred_copy (the last
                      # real frame), pred_mean (the mean of all frames so far). With it, pred_record = N keeps the real
                      # frame and the picture of the first and last N ticks and of every pred_every-th tick
                      # (pred_frames.npz: tick, real, pred). 0: off
                      pred_score=0, pred_every=0,
                      # task 00140 (one transformer on the GPU with the ring and one body): a clock for an input. The frame the
                      # model is given has nothing of the world in it: every pixel is a counter with its own step, a whole
                      # number of grey levels 0..255 drawn once for the life (clock_steps; RUN/clock.npy). It is 0 at tick 1,
                      # grows by its step every tick and goes back to 0 when it would be 256 or more (clock_frames). The
                      # targets and memory are the real frames; every stored step keeps its tick (memory field tick), and a
                      # replayed step is given the clock of its own tick. 0: off
                      clock=0,
                      # task 00118 (vm-00106, with blind): the gap in the targets too. "black": the targets have the gap as the
                      # model sees it (the eye's own data); "motion": the gap of each step's target filled from a canvas of the
                      # world painted only with what was seen outside the gap (GapTeacher; the body's position from the world,
                      # a training signal, never an input). "": the targets whole (vm-00105)
                      blind_target="",
                      # task 00085: about this share of the patches of each step is damaged in each transformer's input, apart, with the target clean, drawn fresh per
                      # batch; memory and acting stay clean. clog_long: the share of that damage which lasts the whole window
                      clog=0.0, clog_long=0.5,
                      # task 00086: each transformer also acts on its own damaged view (ClogStream, the same p); needs clog and the ring. The world and memory stay clean
                      clog_act=0,
                      # task 00088: the model's input noised as env.noise does (acting and training, one draw for all transformers), the world, memory and targets clean
                      noise_in=0.0,
                      # task 00089: each transformer off this share of the time, its own two-state chain with off spells of off_span
                      # ticks on average: no forward pass, no move, no update; memory keeps which transformers were on
                      off=0.0, off_span=32,
                      # task 00094: world settings changed at given ticks, {"key": [[tick, value], ...]}, through env.reconfigure
                      # (only the keys the world lists in RUNTIME); None: the world as configured all life
                      env_sched=None,
                      # its horizon (task 00029): each candidate held for instinct_h steps, the steps after the first
                      # imagined by the model (patches decoded by instinct_jacobi Jacobi iterations); 1: one step
                      instinct_h=1, instinct_jacobi=2, instinct_decode="mean",
                      # task 00113: the instinct's candidates after the first drawn at this temperature (p^(1/T), renormalized per
                      # value); the first stays the model's own move at temperature 1. 1: unchanged
                      instinct_temp=1.0,
                      # task 00128 (lifetime.py, the GPU, the meal label): the move token as a policy-gradient actor. The move
                      # made is the first of the instinct_m samples (temperature 1, no override); its advantage per transformer
                      # is the candidates' mean label minus the move's, stored; the move's loss is weighted by it (divided by
                      # its running root mean square, decay pg_decay, clipped at +- pg_clip), plus pg_ent times minus the
                      # entropy of the move's bins; pg_replay 0: only the newest windows carry the weight (replayed ones none:
                      # a replayed move would be pushed again at every draw), 1: every window
                      actor_pg=0, pg_ent=0.01, pg_clip=3.0, pg_decay=0.999, pg_replay=0,
                      # task 00131 (lifetime.py, the meal label): action repeat. A move is decided every act_every ticks
                      # (ticks 1, 1 + act_every, ...) and made again on the ticks between, whatever the instinct picks there;
                      # the model still sees, predicts and learns every tick, and the move token's target is the move made.
                      # 1: a decision every tick, unchanged
                      act_every=1,
                      # task 00132 (lifetime.py, the universal model): the model only watches. The move made is always the
                      # null move (no push, no click), whatever the model's own move prediction says: the world gets it,
                      # the ring and memory hold it, and the move token's target is it. No instinct, label or actor with it.
                      # 0: the model acts, unchanged
                      watch=0,
                      panels=0,            # task 00115: forecast panels (world/panel_world.py): model.img twice env.view, 4 quarter pieces
                      panel_lag=0,          # task 00115: panel 1 is the view sensed this many ticks late (the body too)
                      panel_noise=0.0,      # task 00115: Gaussian noise (sd, on [0, 1] values) on the forecasts shown in panels 2-4
                      panel_decode="pair",  # task 00115: the forecasts decoded as each value's expectation (mean) or most probable pair
                      panel_blank=0,        # task 00115: panels 2-4 noise every tick (the no-forecast baseline)
                      panel_snap=10000, panel_record=0,     # task 00115: every so many ticks, 6 consecutive composites of body 0 (panels_TICK.png)
                      frame_record=0,       # task 00111: body 0's frames of the first N ticks saved as frames.npy (any world; panels: panel_record)
                      # lifetime.py on the GPU: read the update's stats every stats_every ticks (each read waits for
                      # the GPU; the metrics average the samples)
                      stats_every=10,
                      # task 00039 (lifetime.py, the universal model on the GPU): self-forcing: sf_windows replayed
                      # windows per update (0: off) get their last 1..sf_steps steps' inputs (frame, body) from the
                      # model's own predictions (sf_jacobi Jacobi iterations per frame, pair decoding); targets stay real
                      sf_windows=0, sf_steps=3, sf_jacobi=2,
                      # task 00152: sf_beside=1: the windows that get dreamed steps are copies added to the update, so
                      # every window of the usual batch keeps its real inputs (the dreamed steps are learned beside
                      # the real ones, not in their place); sf_fixed=1: every dreamed window gets exactly sf_steps
                      # dreamed steps, not a number drawn from 1..sf_steps
                      sf_beside=0, sf_fixed=0,
                      # task 00136 (lifetime.py, one universal transformer on the GPU with the ring, one body): each pixel of
                      # every frame the model sees is taken from its own prediction of that frame with probability mix
                      # (0: off), from the real frame otherwise (mix_inputs: mix_jacobi passes a frame, pair decoding). The
                      # targets are real; memory keeps real frames, and the mix is made again at every update with the model
                      # as it is then. mix_record: body 0's first and last so many ticks, as real, predicted, mask and seen
                      # (mix_frames.npz). mix_noise (task 00137): besides, this share of the pixels is a random grey, drawn
                      # anew whenever the mix is made (a pixel is the prediction's, a random grey, or the real one: three
                      # shares that add to 1). mix = 1 (task 00141): a life that only dreams; no pixel of a real frame is
                      # given. mix_live (task 00141): 1 = an update's newest window is given the frames the model was given
                      # while it lived (the life's running dream); only the replayed windows are made again
                      mix=0.0, mix_jacobi=2, mix_record=0, mix_noise=0.0, mix_live=0,
                      # task 00144 (lifetime.py; with online.mix, online.mix_live and online.batch = 1): input tokens that
                      # learn. tok = eta (0: off): the input vectors of the frame's tokens (patches and summaries) of the
                      # last ctx ticks carry an offset, which starts at 0 for a new tick and takes a step against the
                      # update's gradient at it after every update: eta x clamp(g / s, -30, 30), s the usual size of that
                      # gradient (token_step). freeze_at = N (0: never): from tick N + 1 on the weights take no step (the
                      # pass still gives the tokens their gradient). dreams = [every, length]: after the freeze, every so
                      # many ticks a free dream of that length from the present window (free_dream), kept in
                      # true_dreams.npz
                      tok=0.0, freeze_at=0, dreams=[], tok_again=0, tok_last=0, dreams_from=0, tok_rest=[], tok_at=[], tok_dump=0,
                      # task 00059 (lifetime.py, the universal model with model.band_n = S): 1 = all S pieces in one
                      # lifetime, one world and one body; each piece its own weights; the body's move from theirs by
                      # piece_rule: mean, max (per axis the proposal of the largest magnitude) or gain (the move of the
                      # piece whose instinct predicts the lowest next hunger), random (the move of a random piece),
                      # council or veto (every piece scores every move: the lowest mean, or lowest worst), and the
                      # rules of task 00072 (pieces_move in lifetime.py): gain_sharp, soft, pessimism, rank, rank_first
                      pieces=0, piece_rule="mean", piece_lambda=1.0, piece_temp=0.01, tie_tables="", tie_every=1,
                      # task 00062 (lifetime.py, model.age_key on the GPU): act on a key and value ring, computing only
                      # each new step's tokens; profile: split the tick's time in the metrics (waits for the GPU)
                      ring=0, profile=0,
                      # task 00064 (env.thought): Jacobi iterations of the thought transformer's dream of its next frame
                      thought_jacobi=2,
                      # task 00065: how a dream becomes the next thought: pair (snaps to a bin) or mean (the grey fix)
                      thought_decode="pair",
                      # task 00104 (model.state, lifetime.py on the GPU): updates on pairs of consecutive windows, the second reading
                      # the first's writes; state_grad 1: the second window's loss trains the first through them, 0: read as given
                      state_grad=1,
                      # task 00105: the flexible layer, W = S + F: fast = lambda (F's decay per tick; 0: off), fast_k (F's step, from the
                      # newest window's gradient, in Adam steps); mem_score: the aim at unseen food by ticks since the last sight measured
                      # in life, against a blind world stepped with the same moves (scoring only)
                      fast=0.0, fast_k=10.0, mem_score=0)
EVAL_SEED = 777_000          # the test episodes of train.py / plan.py


class Replay:
    """Ring buffer of single-world transitions; sequences of L consecutive steps never cross the write head. ch = 1:
    only each frame's first channel is kept, all a gray model reads; next_frames = False: no next frames, which the
    universal model never reads (task 00062: 12 KB + 12 KB a step down to 4 KB). frames() gives them back in three."""

    def __init__(self, cap, img, ch=3, next_frames=True, img_w=0, pieces=False, value=False, state=None, labels=0, cut=False,
                 timg=False, adv=0, tick=False):
        self.cap, self.n, self.w = cap, 0, 0
        self.ch = ch
        self.img = np.zeros((cap, img, img_w or img, ch), np.uint8)
        # the frame after the step (terminal frame if done)
        self.nimg = np.zeros((cap, img, img_w or img, 3), np.uint8) if next_frames else None
        self.fields = FIELDS if next_frames else tuple(f for f in FIELDS if f != "nimg")
        self.drv = np.zeros((cap, 2), np.float32)
        self.ndrv = np.zeros((cap, 2), np.float32)
        self.pa = np.zeros((cap, 3), np.float32)
        self.pr = np.zeros(cap, np.float32)
        self.es = np.zeros(cap, np.uint8)
        self.act = np.zeros((cap, 3), np.float32)
        self.rew = np.zeros(cap, np.float32)
        self.done = np.zeros(cap, np.uint8)
        self.hit = np.zeros(cap, np.uint8)
        self.cmd = np.zeros(cap, np.float32)      # self actor with goal: the hunger command used when acting
        if pieces:   # task 00089: which transformers were on at each step, a bit each
            self.on = np.zeros(cap, np.uint64)
            self.fields = self.fields + ("on",)
        if value:    # task 00096: the model's predicted label of the move taken at each step, the bootstrap's tail
            self.vh = np.zeros(cap, np.float32)
            self.fields = self.fields + ("vh",)
        if state:    # task 00104: each transformer's read at each step, state = (transformers, values); half precision
            self.st = np.full((cap,) + tuple(state), 0.5, np.float16)
            self.fields = self.fields + ("st",)
        if labels:   # task 00109: each transformer's predicted label (T) of the move made, and the stored label, written once
            self.vhs = np.zeros((cap, labels), np.float32)
            self.lab = np.full((cap, labels), 0.5, np.float32)
            self.fields = self.fields + ("vhs", "lab")
        if adv:      # task 00128: each transformer's advantage of the move made (the policy-gradient actor's weight)
            self.adv = np.zeros((cap, adv), np.float32)
            self.fields = self.fields + ("adv",)
        if cut:      # task 00110: the hunger the cap at 1 cut off at each step (the stored label's full dose)
            self.cut = np.zeros(cap, np.float32)
            self.fields = self.fields + ("cut",)
        if timg:     # task 00118: each step's target frame (the gap filled by GapTeacher), as img
            self.timg = np.zeros((cap, img, img_w or img, ch), np.uint8)
            self.fields = self.fields + ("timg",)
        if tick:     # task 00140: the tick of the life at which each step was lived (the clock of a replayed step)
            self.tick = np.zeros(cap, np.int64)
            self.fields = self.fields + ("tick",)

    def add(self, **kw):
        i = self.w
        for k, v in kw.items():
            if k in ("img", "timg"):
                getattr(self, k)[i] = v[..., :self.ch]
            elif k != "nimg" or self.nimg is not None:
                getattr(self, k)[i] = v
        self.w = (self.w + 1) % self.cap
        self.n = min(self.n + 1, self.cap)

    def frames(self, idx):
        """The frames at idx, three channels."""
        return as_frames(self.img[idx])

    def oldest(self):
        return (self.w - self.n) % self.cap

    def last(self, k):
        """Physical indices of the last k stored steps, oldest first."""
        return (self.w - k + np.arange(k)) % self.cap

    def starts(self, L, B, rng, lag=0):
        """Physical start indices of B sequences: the newest one (ending lag steps before the newest step) first,
        then B-1 uniform over the memory."""
        hi = self.n - L - lag
        logical = np.concatenate([[hi], rng.integers(0, hi + 1, B - 1)])
        return (self.oldest() + logical) % self.cap

    def fill(self, ro, starts, L, goal_k=0, goal_mode="relief"):
        """Write the sequences into a rollout [T=L, N=len(starts)]. With goal_k, the scalar input of each token is
        its hindsight command (goal_labels): relief, its hunger if a hit happens within its next goal_k steps, else 0;
        delta, the change of hunger over its next goal_k steps."""
        if goal_k and goal_mode != "relief":
            ext = (starts[:, None] + np.arange(L + goal_k - 1)[None]) % self.cap
            lab = np.stack([goal_labels(self, e, goal_k, goal_mode)[:L] for e in ext])
        for t in range(L):
            i = (starts + t) % self.cap
            if goal_k and goal_mode != "relief":
                pr = lab[:, t]
            elif goal_k:
                ahead = (i[:, None] + np.arange(goal_k)[None]) % self.cap
                pr = np.where(self.hit[ahead].any(1), self.drv[i, 0], 0.0).astype(np.float32)
            else:
                pr = self.pr[i]
            ro.store(t, self.img[i], self.drv[i], self.pa[i], pr, self.es[i], self.act[i])
            ro.outcome(t, self.rew[i], self.done[i], self.nimg[i], self.ndrv[i])


FIELDS = ("img", "nimg", "drv", "ndrv", "pa", "pr", "es", "act", "rew", "done", "hit", "cmd")


def as_frames(x):
    """Frames [..., H, W, ch] as three channels, without a copy if they are."""
    return x if x.shape[-1] == 3 else np.repeat(x, 3, axis=-1)
SURPRISE_PARTS = ("frame", "drives", "move")
TOKEN_KINDS = ("patch", "move", "body")   # what a universal model's token predicts (GatedMemory.note_tokens)
REASONS = ("dropped", "warmup", "relief", "surprise", "base")


def hindsight_labels(hit, done, value, k):
    """For each step j of a stretch of consecutive steps: value[j] if a hit happens at one of the steps j .. j+k-1 of
    the same episode, else 0. Labels near the end of the stretch need the k-1 steps after it to be included."""
    out = np.zeros(len(hit), np.float32)
    nxt = -1                      # the next hit at or after j within j's episode
    for j in range(len(hit) - 1, -1, -1):
        if done[j]:
            nxt = -1              # j ends its episode: hits after it belong to the next one
        if hit[j]:
            nxt = j
        if nxt >= 0 and nxt - j < k:
            out[j] = value[j]
    return out


def delta_labels(drv0, ndrv0, done, k):
    """For each step j of a stretch of consecutive steps: hunger_j minus the hunger after its next k steps (the step
    j+k-1's outcome), or after the end of j's episode if it ends sooner. Relief is positive, a rise (a hazard, or
    just time) negative. Labels near the end of the stretch need the k-1 steps after it to be included."""
    n = len(drv0)
    out = np.zeros(n, np.float32)
    end = n - 1                   # the step whose outcome closes j's window
    for j in range(n - 1, -1, -1):
        if done[j]:
            end = j
        e = min(j + k - 1, end)
        out[j] = drv0[j] - ndrv0[e]
        if done[j]:
            end = j
    return out


def future_labels(ndrv0, done, k):
    """For each step j of a stretch of consecutive steps: the mean hunger after its next k steps (the outcomes of the
    steps j .. j+k-1), or up to the end of j's episode if it ends sooner (task 00082). Labels near the end of the stretch
    need the k-1 steps after it to be included."""
    n = len(ndrv0)
    out = np.zeros(n, np.float32)
    end = n - 1                   # the last step of j's episode in the stretch
    for j in range(n - 1, -1, -1):
        if done[j]:
            end = j
        out[j] = ndrv0[j:min(j + k - 1, end) + 1].mean()
    return out


def value_labels(ndrv0, vh, done, gamma, n):
    """For each step j of a stretch of consecutive steps (task 00096): (1 - gamma) sum_{i<n} gamma^i ndrv0[j+i] +
    gamma^n vh[j+n], the exponentially weighted mean of the hunger after step j and all later ones, its tail after n real
    ticks the model's own prediction made at step j+n (vh: the predicted label of the move taken there). If j's episode
    ends within the n ticks, or the stretch does, the real part alone, its weights renormalized to sum to 1. Labels
    near the end of the stretch need the n steps after it to be included."""
    real, tw = value_parts(ndrv0, done, gamma, n)
    m = len(ndrv0)
    tail = vh[np.minimum(np.arange(m) + n, m - 1)]
    return (real + tw * tail).astype(np.float32)


def value_parts(ndrv0, done, gamma, n):
    """value_labels split (task 00098): the real part [m] and the tail's weight [m] (gamma^n where step j + n is in j's
    episode and in the stretch, else 0, the real part then renormalized), so that the label of step j is
    real[j] + tw[j] * vh[j + n] for any tail vh, stored or fresh."""
    m = len(ndrv0)
    real, tw = np.zeros(m, np.float64), np.zeros(m, np.float64)
    w = (1.0 - gamma) * gamma ** np.arange(n)
    end = m - 1                   # the last step of j's episode in the stretch
    for j in range(m - 1, -1, -1):
        if done[j]:
            end = j
        last = min(j + n - 1, end)
        if last == j + n - 1 and j + n <= end:   # all n real ticks and the step after them in j's episode
            real[j], tw[j] = (w * ndrv0[j:j + n]).sum(), gamma ** n
        else:
            ww = w[:last - j + 1]
            real[j] = (ww * ndrv0[j:last + 1]).sum() / ww.sum()
    return real.astype(np.float32), tw.astype(np.float32)


NEED_FLOOR = 0.05   # task 00108: online.need divides the tolerance by the hunger, at least this
POISON_RISE = 0.01  # task 00109: a rise of hunger above this in one step is a poison (the drift is 0.001)


def meal_parts(h0, h1, done, gamma, drift=True, cut=None, size=0.0):
    """Task 00108, the meal label: for each step j of a stretch, the parts of V[j] = real[j] + tw[j] * V_hat[j + 1].
    A step whose hunger falls (h1 < h0) is a meal: real 1, no tail. Any other step costs the hunger it added (a poison's
    0.5, the drift's 0.001): real -(h1 - h0), tail weight gamma, unless j's episode or the stretch ends there. Read from the
    hunger alone, as the hunger value is (the agent knows only its body). cut (task 00112, full_dose): the hunger the cap
    at 1 cut off at each step, counted in the rise as stored_labels does. size (task 00117, with cut): a meal is a step whose
    full change (rise + cut, the cut signed) is negative, worth min(1, -(rise + cut) / size)."""
    h0, h1 = np.asarray(h0, np.float64), np.asarray(h1, np.float64)
    meal = h1 < h0
    rise = h1 - h0
    worth = 1.0
    if size:
        full = rise + np.asarray(cut, np.float64)
        meal = full < 0
        worth = np.minimum(1.0, -full / size)
    if cut is not None:
        rise = np.where(meal, rise, rise + np.asarray(cut, np.float64))
    real = np.where(meal, worth, -rise if drift else np.where(rise > POISON_RISE, -rise, 0.0))   # task 00109: drift=False, poison only
    tw = np.where(meal | np.asarray(done, bool), 0.0, gamma)
    tw[-1] = 0.0
    return real.astype(np.float32), tw.astype(np.float32)


def stored_labels(h0, h1, done, nxt, gamma, cut=0.0, size=0.0):
    """Task 00109: step t's stored labels on the model's scale T, one per transformer, written once: from its hunger
    before and after, whether its episode ended there, and each transformer's prediction (T) for the move made at t + 1,
    nxt [S]. A meal 1 (T 0); else gamma x the prediction, less the hunger a poison added; no cost for the drift.
    cut (task 00110, full_dose): the hunger the cap at 1 cut off at t, counted in the rise, so a poison costs its full dose.
    size (task 00117): a meal (rise + cut < 0) is worth min(1, -(rise + cut) / size)."""
    nxt = np.asarray(nxt, np.float64)
    rise = float(h1) - float(h0)
    if size:
        full = rise + float(cut)
        if full < 0:
            return meal_target(np.full(len(nxt), min(1.0, -full / size)), np.zeros(len(nxt)), nxt)
    elif rise < 0:
        return np.zeros(len(nxt), np.float32)
    rise += float(cut)
    real = -rise if rise > POISON_RISE else 0.0
    return meal_target(np.full(len(nxt), real), np.full(len(nxt), 0.0 if done else gamma), nxt)


def meal_target(real, tw, tail):
    """Task 00108: the meal label on the model's scale, T = (1 - clip(real + tw * V_hat, -1, 1)) / 2, from its parts and the
    tail tail [...] on the same scale T (V_hat = 1 - 2 T)."""
    v = np.asarray(real, np.float64) + np.asarray(tw, np.float64) * (1.0 - 2.0 * np.asarray(tail, np.float64))
    return ((1.0 - np.clip(v, -1.0, 1.0)) / 2.0).astype(np.float32)


MEAL_BINS = (0, 1, 2, 4, 8, 16, 32, 64)                                # task 00108: ticks to the next meal, bin edges
MEAL_BIN_NAMES = ("0", "1", "2-3", "4-7", "8-15", "16-31", "32-63")


class MealMonitor:
    """Task 00108, in life: the meal label's predictions against what happened. Each body's ticks since its last meal wait
    for the next one; then each one's real value is known exactly (sum of gamma^i r up to and including the meal, clipped
    as the label is), and its predicted V (1 - 2 x the predicted label of the move taken) and real V add up by ticks to that
    meal (MEAL_BINS; 0: the move that ate). A tick still waiting after `wait` ticks is dropped. take() returns the sums since
    the last call: how far back in time the label is right, and how optimistic it is."""

    def __init__(self, bodies, gamma, wait=256, drift=True, size=0.0):
        self.gamma, self.wait, self.drift = gamma, wait, drift   # drift=False (task 00109): only a poison's rise costs
        self.size = size                                           # task 00117: a meal worth its size
        self.pend = [[] for _ in range(bodies)]   # (predicted V, r) of each tick since the body's last meal
        n = len(MEAL_BIN_NAMES)
        self.pred, self.real, self.n = np.zeros(n), np.zeros(n), np.zeros(n)

    def add(self, pred_t, h0, h1, cut=None):
        """One tick: each body's predicted label of its move (pred_t, T scale) and its hunger before and after it; cut (task
        00110, full_dose): the hunger the cap at 1 cut off, counted in the rise."""
        for b in range(len(h0)):
            meal, rise = h1[b] < h0[b], float(h1[b] - h0[b]) + (0.0 if cut is None or h1[b] < h0[b] else float(cut[b]))
            worth = 1.0
            if self.size:   # task 00117
                full = float(h1[b] - h0[b]) + float(cut[b])
                meal, worth = full < 0, min(1.0, -full / self.size)
                rise = full
            cost = -rise if self.drift or rise > POISON_RISE else 0.0
            self.pend[b].append((1.0 - 2.0 * float(pred_t[b]), worth if meal else cost))
            if meal:
                v = 0.0
                for k, (p, r) in enumerate(reversed(self.pend[b])):   # k: ticks to the meal
                    v = r + self.gamma * v
                    i = int(np.searchsorted(MEAL_BINS, k, side="right")) - 1
                    if i < len(MEAL_BIN_NAMES):
                        self.pred[i] += p
                        self.real[i] += min(1.0, max(-1.0, v))
                        self.n[i] += 1
                self.pend[b] = []
            elif len(self.pend[b]) > self.wait:
                self.pend[b].pop(0)

    def take(self):
        out = dict(pred=self.pred.tolist(), real=self.real.tolist(), n=self.n.tolist())
        self.pred[:], self.real[:], self.n[:] = 0.0, 0.0, 0.0
        return out


def goal_labels(m, idx, k, mode, gamma=0.0):
    """The hindsight labels of the steps idx (consecutive, physical indices into memory fields m) of form mode
    (value: k - 1 real ticks, then the bootstrap; task 00096)."""
    if mode == "relief":
        return hindsight_labels(m.hit[idx], m.done[idx], m.drv[idx, 0], k)
    if mode == "delta":
        return delta_labels(m.drv[idx, 0], m.ndrv[idx, 0], m.done[idx], k)
    if mode == "future":
        return future_labels(m.ndrv[idx, 0], m.done[idx], k)
    if mode == "value":
        return value_labels(m.ndrv[idx, 0], m.vh[idx], m.done[idx], gamma, k - 1)
    raise ValueError("online.goal_mode must be 'relief', 'delta', 'future' or 'value'")


def downsample_u8(img, f):
    """Block average of [..., S, S, 3] uint8 frames by f, rounded (the C++ prediction targets)."""
    s = img.shape[-3] // f
    x = img.reshape(img.shape[:-3] + (s, f, s, f, 3)).astype(np.int32).sum(axis=(-4, -2))
    return ((x + f * f // 2) // (f * f)).astype(np.uint8)


def surprise_parts(out, t, img, nimg, ndrv, act, sd, f, changed_weight, move=True):
    """How wrong the prediction at token t of a forward pass (with pred_actions) was about the next state:
      frame   weighted MSE of the predicted next frame; pixels that change between the frames count
              1 + changed_weight, as in training;
      drives  squared error of the predicted next drives;
      move    the part of -log pi(move made) that depends on the move: 0.5 sum ((a - mu) / sd)^2 over dx, dy, plus
              -log p of the click outcome. NaN when move=False (the planner chose the move, nothing predicted it)."""
    nxt = downsample_u8(nimg, f)
    w = np.where((nxt != downsample_u8(img, f)).any(-1, keepdims=True), 1.0 + changed_weight, 1.0)
    e = out["pred_frames"][0, t] - nxt / 255.0
    frame = float((w * e * e).mean())
    drives = float(((out["pred_drives"][0, t] - ndrv) ** 2).sum())
    if not move:
        return frame, drives, float("nan")
    z = (act[:2] - out["mu"][0, t]) / sd
    p = float(np.clip(out["click_p"][0, t], 1e-6, 1 - 1e-6))
    return frame, drives, 0.5 * float((z * z).sum()) - float(np.log(p) if act[2] > 0.5 else np.log1p(-p))


class ChunkStore:
    """Long-term memory of whole chunks of L steps (replay // L chunks); several GatedMemory gates (one per body,
    lifetime.py) can share one. Once full, a chunk the gate stores replaces (ltm_evict):
      oldest     the oldest stored chunk (a ring: the memory holds the most recent stored chunks);
      reservoir  a random stored chunk, and only with probability cap / k for the k-th stored chunk (reservoir
                 sampling: the memory stays a uniform sample of every chunk the gate ever stored, the oldest included)."""

    def __init__(self, on, L, fields_like, extra=0):
        """extra (task 00098): each chunk also keeps the extra steps after it (the bootstrap windows of a refreshed value),
        and in place of its labels their real parts (lbl) and tail weights (tw)."""
        if on.get("ltm_evict", "oldest") not in ("oldest", "reservoir"):
            raise ValueError("online.ltm_evict must be 'oldest' or 'reservoir'")
        self.evict = on.get("ltm_evict", "oldest")
        self.cap = on["replay"] // L
        self.extra = extra
        self.ltm = {k: np.zeros((self.cap, L + extra) + getattr(fields_like, k).shape[1:], getattr(fields_like, k).dtype)
                    for k in fields_like.fields}
        self.ltm["lbl"] = np.zeros((self.cap, L), np.float32)     # hindsight labels (goal), fixed at writing
        if extra:
            self.ltm["tw"] = np.zeros((self.cap, L), np.float32)  # task 00098: the tails' weights (lbl: the real parts)
        self.reason = np.zeros(self.cap, np.uint8)
        self.relief = np.zeros(self.cap, bool)                     # leads to relief, whatever the reason it was stored
        self.end = np.zeros(self.cap, np.int64)                    # the step each chunk ended
        self.n = self.w = 0                                        # chunks stored, write position
        self.k = 0                                                 # chunks the gates chose to store, ever

    def slot(self, rng):
        """Where the next chunk a gate chose goes (None: not kept, reservoir only)."""
        self.k += 1
        if self.n < self.cap or self.evict == "oldest":
            return self.w
        j = int(rng.integers(self.k))
        return j if j < self.cap else None


class GatedMemory:
    """online.memory = "gated": a short-term buffer of the recent stream (stm), a long-term memory of whole chunks of
    L consecutive steps, and a gate between them. The stream is cut into chunks (steps 1..L, L+1..2L, ...). The chunk
    that ended D = max(relief_k, goal_k) - 1 steps ago (at least 1 with token surprise, which is noted a tick late), so
    that whether relief follows it is known, is written to
    long-term memory when (the first that applies):
      warmup    it ends within the first store_warmup steps;
      relief    store_relief and a hit happens in it or in the relief_k - 1 steps after it (same episode);
      surprise  store_surprise = q > 0 and its surprise (the largest of its steps) is in the top fraction q of the
                last surprise_window chunks;
      base      a draw with probability store_base (1 = store everything: the uniform control).
    A step's surprise is the sum of its surprise_parts, each divided by its mean over the last surprise_window steps;
    with tokens (the universal model, note_tokens): the largest of its tokens' cross-entropies, each divided by its
    slot's mean over the last surprise_window steps.
    Training sequences: the newest one from stm, plus chunks drawn uniformly from long-term memory."""

    def __init__(self, on, L, img, goal_k, seed, store=None, rng_key=(), tokens=False, ch=3, next_frames=True, img_w=0,
                 pieces=False, state=None, labels=0, fut=0, adv=0, tick=False):
        self.on, self.L, self.goal_k = on, L, goal_k
        self.fut = int(fut)   # task 00115: windows also carry panel 1 of their steps and the fut steps after (f_img)
        self.goal_mode = on.get("goal_mode", "relief")
        self.gamma = float(on.get("value_gamma") or 0.0)            # task 00096 (goal_mode value)
        # task 00098: the value's tail recomputed at every update; windows carry the real part, the tail weight and the
        # bootstrap window (the L steps from n = goal_k - 1 steps later), long-term memory keeps n steps past each chunk
        self.refresh = bool(on.get("value_refresh")) and self.goal_mode == "value"
        self.vn = goal_k - 1 if self.refresh else 0
        self.meal = self.refresh and on.get("value_target", "hunger") == "meal"   # task 00108
        # task 00112: the body label re-labeled at every update: the meal label's parts (the stored label's rule) and one
        # bootstrap step, the tails made fresh by the caller from the label channel
        self.lrefresh = bool(labels and on.get("label_refresh"))
        if self.lrefresh:
            self.refresh, self.meal, self.vn, self.gamma = True, True, 1, float(on["label_gamma"])
            self.dose = bool(on.get("full_dose"))
        self.size = float(on.get("meal_size") or 0.0)   # task 00117
        # token surprise is noted one tick late (after the update that trained on the step), so a chunk is decided at
        # least one step after it ends (task 00053)
        self.D = max(on["relief_k"], goal_k, 2 if tokens else 1) - 1
        if self.D < max(self.vn, self.fut):
            raise ValueError("long-term memory must decide a chunk at least as late as its bootstrap steps")
        if on["stm"] < 2 * L + self.D:
            raise ValueError("online.stm must hold at least 2 ctx + D = %d steps" % (2 * L + self.D))
        self.stm = Replay(on["stm"], img, ch, next_frames, img_w, pieces, value=self.goal_mode == "value", state=state, labels=labels,
                          cut=bool(labels and on.get("full_dose")), timg=on.get("blind_target") == "motion", adv=adv,
                          tick=tick)   # task 00110; task 00118; task 00128; task 00140
        self.store = store or ChunkStore(on, L, self.stm, extra=max(self.vn, self.fut))   # long-term memory (shared between bodies or not)
        self.boot = ("img", "drv", "act", "es") + (("st",) if state else ())   # task 00104: the bootstrap windows' reads too
        self.keys = self.stm.fields + (tuple("b_" + k for k in self.boot) + ("pr_real", "tw") if self.refresh else ()) + (
            ("f_img",) if self.fut else ())
        self.sur = np.zeros(on["stm"])                             # surprise of the steps in stm
        self.top = np.zeros(on["stm"], np.int8)                    # and its largest part
        self.recent = [collections.deque(maxlen=on["surprise_window"]) for _ in SURPRISE_PARTS]
        self.hist = collections.deque(maxlen=on["surprise_window"])
        self.rng = np.random.default_rng([seed, 7, *rng_key])      # the gate's own draws
        self.thr = float("nan")
        self.last_end = 0
        self.counts = collections.Counter()
        self.part_names = TOKEN_KINDS if tokens else SURPRISE_PARTS
        self.tok, self.tok_n, self.kinds = None, 0, None             # tokens: the slots' recent cross-entropies

    # the long-term memory's state, under its earlier names
    ltm = property(lambda self: self.store.ltm)
    reason = property(lambda self: self.store.reason)
    relief = property(lambda self: self.store.relief)
    n = property(lambda self: self.store.n)
    cap = property(lambda self: self.store.cap)

    def note(self, parts):
        """The surprise parts of the step just added to stm (NaN: not measured)."""
        z = np.zeros(len(parts))
        for j, (q, d) in enumerate(zip(parts, self.recent)):
            if not np.isnan(q):
                d.append(q)
                z[j] = q / max(float(np.mean(d)), 1e-12)
        i = (self.stm.w - 1) % self.stm.cap
        self.sur[i] = z.sum()
        self.top[i] = int(np.argmax(z))

    def note_tokens(self, ce, kinds):
        """The universal model (task 00028): the cross-entropies ce [ntok] of the step just added to stm (each token's
        prediction of the next token; None: not measured), kinds [ntok] (index into TOKEN_KINDS). The step's surprise
        is the largest ratio of a token's cross-entropy to its slot's mean over the last surprise_window steps: one
        rule for every token."""
        i = (self.stm.w - 1) % self.stm.cap
        if ce is None:
            self.sur[i], self.top[i] = 0.0, 0
            return
        if self.tok is None:
            self.tok, self.kinds = np.zeros((self.on["surprise_window"], len(ce))), np.asarray(kinds)
        self.tok[self.tok_n % len(self.tok)] = ce
        self.tok_n += 1
        z = ce / np.maximum(self.tok[:min(self.tok_n, len(self.tok))].mean(0), 1e-12)
        j = int(np.argmax(z))
        self.sur[i], self.top[i] = z[j], self.kinds[j]

    def decide(self, step):
        """After step `step` (counted from 1) was added and noted: decide the chunk that ended D steps ago."""
        end, L, on, s = step - self.D, self.L, self.on, self.stm
        self.last_end = end
        if end < L or end % L:
            return
        ext = s.last(L + self.D)                                   # the chunk and the D steps after it
        idx = ext[:L]
        relief = bool(hindsight_labels(s.hit[ext], s.done[ext], np.ones(len(ext)), on["relief_k"])[:L].any())
        j = int(np.argmax(self.sur[idx]))
        sur = float(self.sur[idx][j])
        u = self.rng.random()
        q = on["store_surprise"]
        self.thr = float(np.quantile(self.hist, 1 - q)) if q > 0 and self.hist else float("inf")
        self.hist.append(sur)
        if end <= on["store_warmup"]:
            reason = 1
        elif on["store_relief"] and relief:
            reason = 2
        elif q > 0 and sur >= self.thr:
            reason = 3
            self.counts["top_" + self.part_names[self.top[idx][j]]] += 1
        elif u < on["store_base"]:
            reason = 4
        else:
            reason = 0
        self.counts["chunks"] += 1
        self.counts[REASONS[reason]] += 1
        self.counts["relief_seen"] += relief
        if not reason:
            return
        st = self.store
        w = st.slot(self.rng)
        if w is None:
            self.counts["evicted_new"] += 1
            return
        for k in s.fields:
            st.ltm[k][w] = getattr(s, k)[ext[:L + st.extra]]
        if self.refresh:   # task 00098: the real parts and tail weights; the tails are made fresh at each replay
            st.ltm["lbl"][w], st.ltm["tw"][w] = (x[:L] for x in self._parts(s, ext))
        elif self.goal_k:
            st.ltm["lbl"][w] = goal_labels(s, ext, self.goal_k, self.goal_mode, self.gamma)[:L]
        st.reason[w], st.relief[w], st.end[w] = reason, relief, end
        if st.n < st.cap or st.evict == "oldest":
            st.w = (w + 1) % st.cap
            st.n = min(st.n + 1, st.cap)

    def _from_stm(self, starts, lag):
        s, L = self.stm, self.L
        idx = (starts[:, None] + np.arange(L)[None]) % s.cap
        r = {k: getattr(s, k)[idx] for k in s.fields}
        r["img"] = as_frames(r["img"])
        if "timg" in r:   # task 00118
            r["timg"] = as_frames(r["timg"])
        ext = (starts[:, None] + np.arange(L + lag)[None]) % s.cap
        if self.fut:   # task 00115
            if lag < self.fut:
                raise ValueError("forecast panels need windows ending at least fut steps back")
            r["f_img"] = panel_one(s.img[ext[:, :L + self.fut]])
        if self.goal_k:
            r["pr"] = np.stack([goal_labels(s, e, self.goal_k, self.goal_mode, self.gamma)[:L] for e in ext])
        if self.refresh:   # task 00098
            n = self.vn
            if lag < n:
                raise ValueError("a refreshed value needs windows ending at least n steps back")
            parts = [self._parts(s, e) for e in ext]
            r["pr_real"] = np.stack([p[0][:L] for p in parts])
            r["tw"] = np.stack([p[1][:L] for p in parts])
            if self.meal and not self.lrefresh:   # task 00108: the stored tails, on the model's scale; the caller replaces them with fresh ones
                r["pr"] = meal_target(r["pr_real"], r["tw"], s.vh[ext[:, n:n + L]])
            self._boot(r, {k: getattr(s, k)[ext[:, n:n + L]] for k in self.boot})
        return r

    def write_label(self, gamma):
        """Task 00109: the step before the newest gets its stored labels, once, from its hunger before and after and each
        transformer's prediction for the newest step's move (vhs). Returns that step's index (None before two steps)."""
        s = self.stm
        if s.n < 2:
            return None
        i, j = (s.w - 2) % s.cap, (s.w - 1) % s.cap
        s.lab[i] = stored_labels(s.drv[i, 0], s.ndrv[i, 0], s.done[i], s.vhs[j], gamma, s.cut[i] if hasattr(s, "cut") else 0.0, self.size)
        return i

    def _parts(self, s, e):
        """The label's real parts and tail weights for the steps e of memory s: the hunger value's (task 00098) or the
        meal label's (task 00108)."""
        if self.lrefresh:   # task 00112: the stored label's rule (no cost for the drift; the full dose)
            return meal_parts(s.drv[e, 0], s.ndrv[e, 0], s.done[e], self.gamma, drift=False, cut=s.cut[e] if self.dose else None,
                              size=self.size)
        if self.meal:
            return meal_parts(s.drv[e, 0], s.ndrv[e, 0], s.done[e], self.gamma)
        return value_parts(s.ndrv[e, 0], s.done[e], self.gamma, self.vn)

    @staticmethod
    def _boot(r, b):
        """The bootstrap windows (task 00098), from fields b of the L steps that start n steps after each window."""
        r["b_img"], r["b_drv"], r["b_act"], r["b_es"] = as_frames(b["img"]), b["drv"], b["act"], b["es"]
        if "st" in b:   # task 00104
            r["b_st"] = b["st"]

    def newest(self, lag):
        """The newest training sequence of this memory's stream (ending lag steps back), [1, L, ...]."""
        return self._from_stm(np.array([(self.stm.w - self.L - lag) % self.stm.cap]), lag)

    def replayed(self, n, rng):
        """n chunks drawn uniformly from long-term memory, [n, L, ...]."""
        st = self.store
        ci = rng.integers(0, st.n, n)
        L, n = self.L, self.vn
        old = {k: st.ltm[k][ci, :L] for k in self.stm.fields}
        old["img"] = as_frames(old["img"])
        if "timg" in old:   # task 00118
            old["timg"] = as_frames(old["timg"])
        if self.fut:   # task 00115
            old["f_img"] = panel_one(st.ltm["img"][ci, :L + self.fut])
        if self.refresh:   # task 00098: the stored tails for pr; the caller replaces them with fresh ones
            old["pr_real"], old["tw"] = st.ltm["lbl"][ci], st.ltm["tw"][ci]
            if self.lrefresh:   # task 00112: no stored tails; the caller sets the labels
                pass
            elif self.meal:   # task 00108
                old["pr"] = meal_target(old["pr_real"], old["tw"], st.ltm["vh"][ci, n:n + L])
            else:
                old["pr"] = old["pr_real"] + old["tw"] * st.ltm["vh"][ci, n:n + L]
            self._boot(old, {k: st.ltm[k][ci, n:n + L] for k in self.boot})
        elif self.goal_k:
            old["pr"] = st.ltm["lbl"][ci]
        return old

    def rows(self, B, rng, lag):
        """B training sequences [B, L, ...]: the newest one (ending lag steps back), then B - 1 chunks drawn uniformly
        from long-term memory (from stm, as the stream memory does, until the first chunk is stored)."""
        s = self.stm
        if not self.store.n:
            return self._from_stm(s.starts(self.L, B, rng, lag), lag)
        new, old = self.newest(lag), self.replayed(B - 1, rng)
        return {k: np.concatenate([new[k], old[k]]) for k in self.keys}

    def metrics(self):
        """Gate counts since the last call, and the state of long-term memory."""
        c, n = self.counts, self.store.n
        m = dict(chunks=c["chunks"], stored=c["chunks"] - c["dropped"], relief_seen=c["relief_seen"],
                 ltm_chunks=n, ltm_relief_share=float(self.store.relief[:n].mean()) if n else None,
                 surprise_thr=self.thr if np.isfinite(self.thr) else None, ltm_not_kept=c["evicted_new"])
        if n:   # how far back long-term memory reaches, in steps
            age = self.last_end - self.store.end[:n]
            m.update(ltm_age_mean=float(age.mean()), ltm_age_max=int(age.max()))
        m.update({"stored_" + r: c[r] for r in REASONS[1:]})
        m.update({"surprise_top_" + p: c["top_" + p] for p in self.part_names})
        if self.tok is not None:   # tokens: the mean cross-entropy of each kind's slots
            mean = self.tok[:min(self.tok_n, len(self.tok))].mean(0)
            m.update({"surprise_mean_" + p: float(mean[self.kinds == j].mean()) for j, p in enumerate(TOKEN_KINDS)})
        elif self.part_names is SURPRISE_PARTS:
            m.update({"surprise_mean_" + p: float(np.mean(d)) if d else None
                      for p, d in zip(SURPRISE_PARTS, self.recent)})
        if self.goal_k:
            m["ltm_label_share"] = float((self.store.ltm["lbl"][:n] > 0).mean()) if n else None
        self.counts = collections.Counter()
        return m


def brief_rate(p, long_share):
    """The rate of one-step damage that, with long masks at p * long_share, damages p of the patches of a step (the two overlap)."""
    q = p * long_share
    return (p - q) / max(1.0 - q, 1e-9)


def clog_masks(rng, n, T, gh, gw, p, long_share):
    """Which patches are damaged [n, T, gh, gw] bool (task 00085): about p of them, long_share of that in all T steps and the rest in one step each, and the
    kind of each patch [n, 1, gh, gw] bool, True black, else speckle."""
    hit = rng.random((n, 1, gh, gw), dtype=np.float32) < p * long_share
    hit = hit | (rng.random((n, T, gh, gw), dtype=np.float32) < brief_rate(p, long_share))
    return hit, rng.random((n, 1, gh, gw), dtype=np.float32) < 0.5


def damage(frames, hit, black, patch, rng):
    """A copy of frames [n, T, H, W, 3] u8 with the patches of hit damaged: black patches at 0, the others with half of their pixels at random values."""
    out = np.array(frames, np.uint8, copy=True)
    n, T, gh, gw = hit.shape
    blocks = out.reshape(n, T, gh, patch, gw, patch, 3).transpose(0, 1, 2, 4, 3, 5, 6)   # a view: [n, T, gh, gw, patch, patch, 3]
    dark = hit & black
    blocks[dark] = 0
    speckle = hit & ~dark
    k = int(speckle.sum())
    if k:
        keep = rng.random((k, patch, patch, 1), dtype=np.float32) < 0.5
        blocks[speckle] = np.where(keep, blocks[speckle], rng.integers(0, 256, (k, patch, patch, 1), dtype=np.uint8))
    return out


def panel_one(frames):
    """Task 00115: panel 1 (the top-left quarter) of composites [..., 2h, 2w, ch], three channels."""
    h, w = frames.shape[-3] // 2, frames.shape[-2] // 2
    return as_frames(frames[..., :h, :w, :])


def panel_targets(f_img, L):
    """Task 00115: the target composites [n, L, 2h, 2w, 3] of windows of L steps from f_img [n, L + 4, h, w, 3], panel 1 of
    each step and the 4 after: at step j, panel i (1 top left, 2 top right, 3 bottom left, 4 bottom right) is panel 1 of
    step j + i, the real frame i ticks after the one panel 1 shows."""
    if f_img.shape[1] < L + 4:
        raise ValueError("panel targets need 4 steps past the window")
    p = [f_img[:, i:i + L] for i in range(1, 5)]
    return np.concatenate([np.concatenate(p[:2], -2), np.concatenate(p[2:], -2)], -3)


def delay_targets(frames):
    """Task 00091: frames [..., 2H, 2W, C], composites of the view now (top-left) and in the past, as targets: the present
    tiled four times, so every copy's transformers are trained to output the present."""
    h, w = frames.shape[-3] // 2, frames.shape[-2] // 2
    now = frames[..., :h, :w, :]
    return np.concatenate([np.concatenate([now, now], -2)] * 2, -3)


def noise_frames(frames, rng, q):
    """Task 00088: a copy of frames [..., H, W, 3] u8 with each pixel replaced by a random gray with probability q, as env.noise draws it."""
    shape = frames.shape[:-1]
    hit = rng.random(shape, dtype=np.float32) < q
    value = rng.integers(0, 256, shape, dtype=np.uint8)
    return np.where(hit[..., None], value[..., None], frames)


def blind_frames(frames, box):
    """Task 00118: a copy of frames [..., H, W, C] u8 with the box [x, y, w, h] set to 0 (the blind spot)."""
    x, y, w, h = (int(v) for v in box)
    out = np.array(frames, copy=True)
    out[..., y:y + h, x:x + w, :] = 0
    return out


CLOCK_TOP = 256   # task 00140: a pixel of the clock that would reach this goes back to 0 (a grey level has 0..255)


def clock_steps(seed, H, W):
    """Task 00140: every pixel's step of the clock [H, W], a whole number of grey levels 0..255, drawn once for a life
    from a generator of its own (the life's other draws are what they always were)."""
    return np.random.default_rng([int(seed), 0x0140]).integers(0, CLOCK_TOP, (int(H), int(W))).astype(np.int64)


def clock_frames(steps, ticks):
    """Task 00140: the clock at ticks [...] of a life (counted from 1): frames [..., H, W, 3] u8. A pixel is 0 at tick 1,
    grows by its step at every tick and goes back to 0 at the tick it would be CLOCK_TOP or more: its round is
    P = ceil(CLOCK_TOP / step) ticks and its value ((tick - 1) mod P) x step. A step of 0 stays 0."""
    steps = np.asarray(steps, np.int64)
    period = np.where(steps > 0, -(-CLOCK_TOP // np.maximum(steps, 1)), 1)
    v = ((np.asarray(ticks, np.int64)[..., None, None] - 1) % period) * steps
    return np.repeat(v.astype(np.uint8)[..., None], 3, axis=-1)


class GapTeacher:
    """Task 00118 (vm-00106, blind_target = motion): the gap's target from what was seen there before. A canvas of the
    (wrap-around) world per body holds the last grey seen at each world pixel, painted only from the visible part of each
    frame (never the gap). Each step's target is the frame as seen with its gap filled from the canvas at the gap's world
    pixels; never-seen pixels take the visible part's most common grey (the background). The view pixel (i, j) of a body
    at cursor c sees the world at x = j + m + 0.5 - size / 2 + c_x (CircleWorld's egocentric window, m its margin), the
    canvas cell floor(x) mod size; objects drawn at sub-pixel positions and the poison's screen-fixed checker make the
    fill inexact at edges and in texture, which take() measures against the true gap (scoring only)."""

    def __init__(self, n, size, view, box):
        self.S, self.m = int(size), (int(size) - int(view)) // 2
        x, y, w, h = (int(v) for v in box)
        self.gap = np.zeros((view, view), bool)
        self.gap[y:y + h, x:x + w] = True
        self.vis = ~self.gap
        self.canvas = np.zeros((n, self.S, self.S), np.uint8)
        self.seen = np.zeros((n, self.S, self.S), bool)
        self.ii, self.jj = np.mgrid[:view, :view]
        self.err = self.filled = self.px = 0.0

    def cells(self, cursor):
        """Each view pixel's canvas cell, (rows [n, V, V], columns [n, V, V])."""
        c = np.asarray(cursor, np.float64)
        off = self.m + 0.5 - 0.5 * self.S
        cx = np.floor(self.jj[None] + off + c[:, 0, None, None]).astype(np.int64) % self.S
        cy = np.floor(self.ii[None] + off + c[:, 1, None, None]).astype(np.int64) % self.S
        return cy, cx

    def target(self, frames, cursor):
        """frames [n, V, V] grey (only the visible part is read) -> the targets [n, V, V], the gap filled."""
        cy, cx = self.cells(cursor)
        out = np.array(frames, copy=True)
        for b in range(len(out)):
            vy, vx = cy[b][self.vis], cx[b][self.vis]
            self.canvas[b, vy, vx] = frames[b][self.vis]
            self.seen[b, vy, vx] = True
            gy, gx = cy[b][self.gap], cx[b][self.gap]
            bgv = np.bincount(frames[b][self.vis].ravel().astype(np.int64), minlength=256).argmax()
            out[b][self.gap] = np.where(self.seen[b, gy, gx], self.canvas[b, gy, gx], bgv)
            self.filled += float(self.seen[b, gy, gx].sum())
            self.err += float(np.abs(out[b][self.gap].astype(np.float64) - frames[b][self.gap]).sum())
            self.px += float(self.gap.sum())
        return out

    def take(self):
        """Since the last call: the fill's mean absolute error against the true gap (grey levels), the share filled from
        the canvas (scoring only)."""
        out = dict(teach_err=self.err / max(self.px, 1.0), teach_filled=self.filled / max(self.px, 1.0))
        self.err = self.filled = self.px = 0.0
        return out


def clog_frames(frames, rng, patch, p, long_share=0.5):
    """Task 00085: frames [n, T, H, W, 3] u8 as one transformer's input: about p of the patches of each step damaged, in a copy."""
    n, T, H, W = frames.shape[:4]
    hit, black = clog_masks(rng, n, T, H // patch, W // patch, p, long_share)
    return damage(frames, hit, black, patch, rng)


class ClogStream:
    """The same damage tick by tick, for one transformer acting in a frozen test: long masks drawn anew every span ticks, brief ones each tick."""

    def __init__(self, rng, n, H, W, patch, p, long_share=0.5, span=16):
        self.rng, self.n, self.gh, self.gw, self.patch, self.p, self.long_share, self.span = rng, n, H // patch, W // patch, patch, p, long_share, span
        self.t, self.long, self.black = 0, None, None

    def __call__(self, frame):
        """frame [n, H, W, 3] -> a damaged copy."""
        if self.t % self.span == 0:
            self.long = self.rng.random((self.n, 1, self.gh, self.gw), dtype=np.float32) < self.p * self.long_share
            self.black = self.rng.random((self.n, 1, self.gh, self.gw), dtype=np.float32) < 0.5
        self.t += 1
        hit = self.long | (self.rng.random((self.n, 1, self.gh, self.gw), dtype=np.float32) < brief_rate(self.p, self.long_share))
        return damage(frame[:, None], hit, self.black, self.patch, self.rng)[:, 0]


def fill_rollout(ro, r, L):
    """Write training sequences r[field] [N, L, ...] into a rollout [T=L, N]. Without next frames (the universal model
    does not read them) the rollout gets zeros."""
    none = np.zeros_like(r["img"][:, 0]) if "nimg" not in r else None
    for t in range(L):
        ro.store(t, r["img"][:, t], r["drv"][:, t], r["pa"][:, t], r["pr"][:, t], r["es"][:, t], r["act"][:, t])
        ro.outcome(t, r["rew"][:, t], r["done"][:, t], none if none is not None else r["nimg"][:, t], r["ndrv"][:, t])


UNI_CHUNK = 256   # windows per forward pass when acting


def uni_patches(cfg, img):
    """The patch tokens' values [n, patches, V] in [0, 1] of frames [n, H, W, 3] (as the universal model reads them)."""
    n, ps = img.shape[0], cfg["patch"]
    g = cfg["img"] // ps
    x = img.reshape(n, g, ps, g, ps, 3).astype(np.float32) / 255.0
    if cfg.get("gray"):
        x = x[..., :1]
    return x.transpose(0, 1, 3, 2, 4, 5).reshape(n, g * g, -1)


def uni_frame(cfg, pv, grid=None):
    """Frames [n, H, W, 3] u8 from patch values [n, patches, V] (uni_patches' inverse; gray: the value in every
    channel). grid (task 00107): (rows, columns) of patches, for a piece's block; default a square."""
    n, ps = pv.shape[0], cfg["patch"]
    gr, gc = grid if grid else (int(round((pv.shape[1]) ** 0.5)),) * 2
    ch = 1 if cfg.get("gray") else 3
    x = np.clip(np.rint(np.asarray(pv, np.float64) * 255.0), 0, 255).astype(np.uint8)
    x = x.reshape(n, gr, gc, ps, ps, ch).transpose(0, 1, 3, 2, 4, 5).reshape(n, gr * ps, gc * ps, ch)
    return np.repeat(x, 3, -1) if ch == 1 else x


# imagined pixels: the expected value, the most probable bin's centre, or the most probable two-hot pair (task 00038)
DECODE = dict(mean=0, mode=1, pair=2)


def dream_return(hun, lab, gamma):
    """Task 00127: a held candidate's H-step return on the label's scale T, from its dream: hun [S, H] the predicted hunger
    before each of its H moves (the first the real one), lab [S] the H-th move's own predicted label (T). Each imagined
    step k < H is read by the stored label's rule (stored_labels), softly, as the predicted hunger is an expectation: a
    fall is a meal with chance fall / hunger before (a meal empties hunger), worth 1 and ending the return; a rise above
    POISON_RISE costs the rise; v_k = q 1 + (1 - q)(-p + gamma v_{k+1}), clipped to [-1, 1] as each label is, from
    v_H = 1 - 2 lab. H = 1: lab itself."""
    hun = np.asarray(hun, np.float64)
    v = 1.0 - 2.0 * np.asarray(lab, np.float64)
    for k in range(hun.shape[1] - 2, -1, -1):
        rise = hun[:, k + 1] - hun[:, k]
        q = np.where(rise < 0, np.minimum(1.0, -rise / np.maximum(hun[:, k], 1e-6)), 0.0)
        p = np.where(rise > POISON_RISE, rise, 0.0)
        v = np.clip(q + (1.0 - q) * (-p + gamma * v), -1.0, 1.0)
    return ((1.0 - v) / 2.0).astype(np.float32)


def uni_lookahead(model, img, drv, act, es, cand, H, J=2, decode="mean", gamma=None):
    """The instinct's horizon (task 00029): each candidate move sequence cand [N, M, H, 3] (or [N, M, 3]: one move held
    for H steps) made from the end of the windows [N, T, ...] (act's last step ignored), and the model's predicted
    hunger after the H-th move [N, M]. The window keeps its last ctx - (H - 1) real steps; each imagined step's body is
    the previous move token's predicted next body, its patches are decoded from the model's own expected values by J
    Jacobi iterations from the current frame (J = patches + 1: exactly sequential decoding). decode: each imagined
    pixel the expected value ("mean"), the most probable bin's centre ("mode", sharp) or the most probable bin and its
    more probable neighbour, weighted ("pair": sharp, but a two-hot value exactly; task 00038); the last two on the GPU
    only. A piece (band_n >= 2, task 00107) predicts only its own block: its imagined frames are the current frame with that
    block replaced. With the label in the body (body_label) and H > 1 the score is the dream's H-step return (task 00127,
    dream_return, the label's gamma; refused without it): the H-th move's label alone misses a meal or a poison inside
    the dream."""
    lab_ret = model.config.get("body_label") and H > 1
    if lab_ret and gamma is None:
        raise ValueError("with body_label, instinct_h > 1 needs the label's gamma (task 00127: the dream's H-step return)")
    if decode not in DECODE:
        raise ValueError("decode must be one of %s" % ", ".join(DECODE))
    if decode != "mean" and not hasattr(model, "forward_uni_step"):
        raise ValueError("decode='%s' needs the GPU model (CudaModel.forward_uni_step)" % decode)
    c = model.config
    N, T = img.shape[:2]
    M = cand.shape[1]
    cs = np.asarray(cand, np.float32)
    if cs.ndim == 3:
        cs = np.repeat(cs[:, :, None], H, 2)
    R = min(T, c["ctx"] - (H - 1))
    if R < 1:
        raise ValueError("instinct_h must be at most ctx")
    pp = agent_lib.uni_layout(c)["patch"] - 1   # the tokens that predict the patches (task 00047: summaries between)
    blk = None
    if c.get("band_n", 0) >= 2:   # task 00107: a piece's block, in pixels, and its grid of patches
        r0, r1, c0, c1 = agent_lib.band_piece(c)
        ps = c["patch"]
        blk = (slice(r0 * ps, (r1 + 1) * ps), slice(c0 * ps, (c1 + 1) * ps), (r1 - r0 + 1, c1 - c0 + 1))
    rep = lambda x: np.repeat(x[:, T - R:], M, axis=0)   # noqa: E731
    im, dv = rep(img), rep(drv).astype(np.float32)
    im = np.concatenate([im] + [im[:, -1:]] * (H - 1), 1)       # the imagined frames start as the current one
    dv = np.concatenate([dv] + [dv[:, -1:]] * (H - 1), 1)
    ac = np.concatenate([rep(act).astype(np.float32), np.zeros((N * M, H - 1, 3), np.float32)], 1)
    ac[:, R - 1:] = cs.reshape(N * M, H, 3)
    e = np.concatenate([rep(es), np.zeros((N * M, H - 1), np.uint8)], 1)
    e[:, 0] = 1

    def fwd(j, st):   # windows j: the next bodies, and (st >= 0) step st's values
        x = (im[j:j + UNI_CHUNK], dv[j:j + UNI_CHUNK], ac[j:j + UNI_CHUNK], e[j:j + UNI_CHUNK])
        if st < 0:
            return model.forward_uni(*x, values=False, move_probs=False, next_body=True)
        if hasattr(model, "forward_uni_step"):   # the GPU: only step st's values come back
            return model.forward_uni_step(*x, st, mode=DECODE[decode])
        o = model.forward_uni(*x, values=True, move_probs=False, next_body=True)
        return dict(values_t=o["values"][:, st], next_body=o["next_body"])

    def run(st):
        outs = [fwd(j, st) for j in range(0, N * M, UNI_CHUNK)]
        return {k: np.concatenate([o[k] for o in outs]) for k in outs[0]}
    for st in range(R, R + H - 1):
        for _ in range(J):
            out = run(st)
            dv[:, st] = np.clip(out["next_body"][:, st - 1, :2], 0.0, 1.0)   # task 00109: the body's label is no input
            if blk is None:
                im[:, st] = uni_frame(c, out["values_t"][:, pp])
            else:   # task 00107: the piece's own block; the rest stays the current frame
                im[:, st, blk[0], blk[1]] = uni_frame(c, out["values_t"][:, pp], blk[2])
    last = run(-1)["next_body"][:, -1, 2 if c.get("body_label") else 0]   # task 00109: the label, if the body has one
    if lab_ret:   # task 00127: the hunger before each held move, the first real
        last = dream_return(dv[:, R - 1:R - 1 + H, 0], last, gamma)
    return last.reshape(N, M)


def thought_dream(model, img, drv, act, es, J=2, decode="pair"):
    """Task 00064: the right piece's dream of its own half of the last step of windows [N, T, H, W, 3]: that half starts as
    what the frames hold there, then J Jacobi iterations of the model's predictions of its patches. img's last step holds the
    world's new half and the old thought. Returns frames [N, H, H, 3] u8."""
    c = model.config
    pp = agent_lib.uni_layout(c)["patch"] - 1
    H, T = c["img"], img.shape[1]
    im = img.copy()
    out = None
    for _ in range(J):
        o = model.forward_uni_step(im, drv, act, es, T - 1, mode=DECODE[decode])
        out = uni_frame(dict(c, img_w=0), o["values_t"][:, pp])
        im[:, -1, :, H:] = out
    return out


def sf_copies(rows, idx):
    """Task 00152 (online.sf_beside): the update's windows with those of idx added a second time at the end. rows: a
    dict of arrays [N, ...]; returns the new dict (every array [N + len(idx), ...], the first N rows as they were) and
    the places of the copies, which are the windows that get the dreamed steps."""
    idx = np.asarray(idx, int)
    n = len(next(iter(rows.values())))
    if any(len(v) != n for v in rows.values()):
        raise ValueError("sf_copies: every array of the rows must have one entry a window")
    return {f: np.concatenate([v, v[idx]]) for f, v in rows.items()}, np.arange(n, n + len(idx))


def dream_inputs(model, img, drv, act, es, idx, k, J=2, decode="pair"):
    """Self-forcing (task 00039): the token inputs of windows [N, T, ...] with the last k[i] steps of window idx[i]
    replaced by the model's own predictions, in order: each dreamed step's body is the previous step's move token's
    prediction, its frame J Jacobi iterations from the previous frame (J = patches + 1: exactly sequential decoding),
    values decoded `decode` (DECODE). Moves and the other steps stay real. model: a CudaModel (forward_uni_step).
    Returns copies (frames u8, bodies f32) [N, T, ...]."""
    c = model.config
    T = img.shape[1]
    lay = agent_lib.uni_layout(c)
    pp, mv = lay["patch"] - 1, lay["move"]   # the tokens that predict the patches; the move token (the next body)
    im, dv = img.copy(), np.array(drv, np.float32)
    idx, k = np.asarray(idx, int), np.asarray(k, int)
    if not len(idx):
        return im, dv
    if k.min() < 1 or k.max() > T - 1:
        raise ValueError("dreamed steps must be 1 .. T - 1")
    wi, wd = im[idx], dv[idx]
    wa, we = np.ascontiguousarray(act[idx], np.float32), np.ascontiguousarray(es[idx], np.uint8)
    start = T - k
    for s in range(int(start.min()), T):
        on = s >= start
        o = model.forward_uni_step(wi, wd, wa, we, s - 1, mode=DECODE[decode])   # the move token's next body
        wd[on, s] = np.clip(o["values_t"][on, mv, :2], 0.0, 1.0)
        wi[on, s] = wi[on, s - 1]
        for _ in range(J):
            o = model.forward_uni_step(wi, wd, wa, we, s, mode=DECODE[decode])
            wi[on, s] = uni_frame(c, o["values_t"][on][:, pp])
    im[idx], dv[idx] = wi, wd
    return im, dv


def mix_inputs(model, img, drv, act, es, rng, q, J=2, given=0, decode="pair", noise=0.0, delta=None):
    """Task 00136 (the owner: "50% of pixels in current image comes from dream"): the frames a model sees when its own
    prediction of every frame is mixed into it. img [N, T, H, W, 3] u8: real frames; the first `given` steps are frames
    as seen already and are kept as they are. Every step s from `given` on, in order:
      the prediction: the model's dream of frame s from the steps before it as seen (their frames, bodies and moves): J
        passes of forward_uni_step starting from the frame before as seen, values decoded `decode`. The body it is made
        with is the model's own prediction of it (the move token's of step s - 1), read in the first pass and used from
        the second; the first pass uses the body of step s - 1;
      nothing before it (step 0, or an episode starting at s): the passes start from an empty (black) frame with the
        real body, so the prediction is what the model expects of a frame it knows nothing about;
      the frame as seen: each pixel from the prediction with probability q, a random grey (0 to 255, the same in
        every channel) with probability `noise` (task 00137; 0: none, and no draw for it), from the real frame
        otherwise. The draws are made for all N x T frames whatever `given` is, so a window made in parts has the
        masks and the greys of one made whole.
    Neither the real frame of step s nor anything after it enters the prediction of step s; the frames as seen before
    it do, their random greys included. The bodies shown stay the real ones. model: a CudaModel. Returns the frames as
    seen u8 [N, T, H, W, 3], what each pixel is, u8 [N, T, H, W] (0 the real one, 1 the prediction's, 2 a random grey;
    0 at the given steps) and the predictions u8 [N, T, H, W, 3] (at the given steps: as given).
    delta (task 00144): offsets [N, T, ntok, d] of the tokens' input vectors, those the given steps have now (a step
    that is made here has none: zeros); every pass is made with them."""
    c = model.config
    pp = agent_lib.uni_layout(c)["patch"] - 1
    N, T = img.shape[:2]
    if not 0 <= given <= T or J < 1 or noise < 0 or q + noise > 1.0 + 1e-9:
        raise ValueError("mix_inputs: given steps 0 .. T, at least one pass, shares that add to at most 1")
    im, dv = np.array(img, np.uint8), np.array(drv, np.float32)        # copies: img and drv stay as they are
    wa, we = np.ascontiguousarray(act, np.float32), np.ascontiguousarray(es, np.uint8)
    u = rng.random((N, T) + im.shape[2:4], dtype=np.float32)
    hit = (u < q).astype(np.uint8)
    if noise:   # drawn after the masks and only then, so that without it every draw is as it was
        hit[(u >= q) & (u < q + noise)] = 2
        grey = rng.integers(0, 256, hit.shape, dtype=np.uint8)
    hit[:, :given] = 0
    pred = im.copy()
    for s in range(given, T):
        cold = np.ones(N, bool) if s == 0 else we[:, s].astype(bool)
        real, body = im[:, s].copy(), dv[:, s].copy()
        if s:
            im[:, s], dv[:, s] = im[:, s - 1], dv[:, s - 1]
        im[cold, s], dv[cold, s] = 0, body[cold]
        for j in range(J):
            o = model.forward_uni_step(im[:, :s + 1], dv[:, :s + 1], wa[:, :s + 1], we[:, :s + 1], s, mode=DECODE[decode],
                                       delta=None if delta is None else delta[:, :s + 1])
            im[:, s] = uni_frame(c, o["values_t"][:, pp])
            if s and j == 0:   # the move token of the step before: the body this frame comes with, as the model expects it
                dv[~cold, s] = np.clip(o["next_body"][~cold, s - 1, :2], 0.0, 1.0)
        pred[:, s] = im[:, s]
        im[:, s] = np.where((hit[:, s] == 1)[..., None], pred[:, s], real)
        if noise:
            im[:, s] = np.where((hit[:, s] == 2)[..., None], grey[:, s, ..., None], im[:, s])
        dv[:, s] = body
    return im, hit, pred


TOK_BETA, TOK_CLAMP = 0.99, 30.0   # task 00144: the running mean of the token gradient's square; the largest step in etas


def token_step(deltas, g, mask, state, eta, keep=False, steps=None):
    """Task 00144, input tokens that learn: one step of the offsets [T, ntok, d] of a window's tokens against the loss's
    gradient g at them. Only the tokens of `mask` [ntok] learn (those made from the frame); the others keep an offset
    of 0. The step is eta x clamp(g / s, -TOK_CLAMP, TOK_CLAMP): s is the usual size of the gradient, the root of a
    running mean (rate TOK_BETA, with Adam's correction for its start) of the mean square of g over the learning tokens
    of a window; state = [that mean, the updates so far] and is changed in place. A token whose gradient is of the
    usual size moves by eta, and one that is right rests. keep: the usual size stays as it is (a further step of the
    same tick, online.tok_again: its gradient is measured against the size of the tick's first), so the steps of a
    tick shrink as its error does; it needs a first step before it. steps (task 00145, online.tok_at): bool [T], the
    steps of the window whose tokens learn at this update (None: all); the others keep their offsets, and the usual
    size is that of the learning steps' gradient. Returns the new offsets (a new array) and the gradient's root mean
    square over the learning tokens."""
    g = np.array(g, np.float64)
    g[:, ~mask] = 0.0
    if steps is not None:
        g[~np.asarray(steps, bool)] = 0.0
        ms = float((g[np.asarray(steps, bool)][:, mask] ** 2).mean())
    else:
        ms = float((g[:, mask] ** 2).mean())
    if keep and not state[1]:
        raise ValueError("token_step: the usual size of the gradient is kept only after a first step has set it")
    if not keep:
        state[1] += 1
        state[0] = TOK_BETA * state[0] + (1.0 - TOK_BETA) * ms
    s = np.sqrt(state[0] / (1.0 - TOK_BETA ** state[1])) + 1e-20
    return (np.asarray(deltas, np.float64) - eta * np.clip(g / s, -TOK_CLAMP, TOK_CLAMP)).astype(np.float32), float(np.sqrt(ms))


def free_dream(model, img, drv, steps, J=2, decode="pair", delta=None, predict=None):
    """Task 00144, the true dream: from a window of frames as given img [k, H, W, 3] u8 with their bodies drv [k, 2] (k
    at most ctx - 1 steps, the newest last) and, with learnable tokens, their offsets delta [k, ntok, d], the model
    dreams on by itself for `steps` ticks. Every new frame is made as the life makes its dream (mix_inputs: J passes
    that start from the frame before; the body from the second pass on is the model's own prediction of it), and then
    stays as it is: its body is the predicted one, its offset 0, and nothing of the world is taken. The window slides
    by itself. Returns the dreamed frames u8 [steps, H, W].
    predict (task 00146): a function of the window's frames as given (a list [H, W, 3] u8, the frame just dreamed
    last) that returns the offset [ntok, d] of the tick before the newest, or None for none: the dream's own guess of
    the correction that tick would have got in the life once the next frame was there. It needs `delta`."""
    c = model.config
    lay = agent_lib.uni_layout(c)
    pp, L = lay["patch"] - 1, c["ctx"]
    im, dv = [np.asarray(f, np.uint8) for f in img], [np.asarray(b, np.float32)[:2] for b in drv]
    dl = None if delta is None else [np.asarray(x, np.float32) for x in delta]
    if not 1 <= len(im) <= L - 1 or len(dv) != len(im) or (dl is not None and len(dl) != len(im)):
        raise ValueError("free_dream: a window of 1 .. ctx - 1 steps, with as many bodies (and offsets)")
    if predict is not None and dl is None:
        raise ValueError("free_dream: a predictor of the offsets needs the window's offsets (delta)")
    out = np.zeros((steps,) + im[0].shape[:2], np.uint8)
    for i in range(steps):
        k = len(im)
        wi = np.stack(im + [im[-1]])[None]                    # the new frame starts from the one before
        wd = np.stack(dv + [dv[-1]])[None]
        wl = None if dl is None else np.stack(dl + [np.zeros_like(dl[-1])])[None]
        wa, we = np.zeros((1, k + 1, 3), np.float32), np.zeros((1, k + 1), np.uint8)
        for j in range(J):
            o = model.forward_uni_step(wi, wd, wa, we, k, mode=DECODE[decode], delta=wl)
            wi[0, k] = uni_frame(c, o["values_t"][:, pp])[0]
            if j == 0:
                wd[0, k] = np.clip(o["next_body"][0, k - 1, :2], 0.0, 1.0)
        out[i] = wi[0, k, ..., 0]
        im.append(wi[0, k].copy()), dv.append(wd[0, k].copy())
        if dl is not None:
            if predict is not None:   # the tick that was the newest: its guessed correction, now that the next frame is dreamed
                guess = predict(im)
                if guess is not None:
                    dl[-1] = np.asarray(guess, np.float32)
            dl.append(np.zeros_like(dl[-1]))
            del dl[:-(L - 1)]
        del im[:-(L - 1)], dv[:-(L - 1)]
    return out


def uni_act(model, img, drv, act, es, bins, rng, m=0, tol=0.005, horizon=1, jacobi=2, decode="mean", per_body=False,
            first="sample", ring=False, temp=1.0, gamma=None, pg=False):
    """The universal model's moves for N windows [N, T, ...] (act: the moves made, the last step's ignored): sample each
    of (dx+1)/2, (dy+1)/2, click from the bins predicted for the current move; with the instinct (m > 0), sample m
    candidates, read each one's predicted next hunger (the move token's prediction of the next body) and make the
    lowest, keeping the first sample when it is within tol of the lowest. model: an Agent or CudaModel (forward_uni;
    with uni_candidates, the candidates reuse the policy pass instead of a full pass each). horizon > 1: each candidate
    held for that many steps and scored by the predicted hunger after the last (uni_lookahead). Returns the moves [N, 3]
    (dx, dy in [-1, 1], click 0 / 1), the share of bodies where the instinct overrode the first sample, and the mean
    predicted gain; per_body (task 00059): also each body's predicted next hunger after its move [N] (with the
    instinct; without it NaN) and the sharpness of its move prediction [N]: minus the entropy over the bins, dx plus
    dy. first = mode: the first candidate is the most likely bin of each value instead of a sample, so with nothing at
    stake the move is the most likely one. ring (task 00062): only the last step of img, drv, es is read, on top of the
    model's key and value ring; the caller writes the move made back with uni_ring_move. temp (task 00113): the candidates
    after the first redrawn at this temperature, from extra random numbers (1: the draws as before). gamma (task 00127):
    the label's, for a horizon's dream return with the label in the body. pg (task 00128, the move token as a
    policy-gradient actor; needs per_body): every candidate at temperature 1, the move made is always the first, and each
    body's baseline, the mean predicted label of its candidates [N], is returned last."""
    if pg and not per_body:
        raise ValueError("uni_act: pg returns each body's baseline (per_body=True)")
    if pg:
        temp, first = 1.0, "sample"
    N = img.shape[0]
    a0 = act.copy()
    a0[:, -1] = 0.0
    M = max(1, m)
    fast = m > 1 and horizon == 1 and hasattr(model, "uni_candidates")
    cand, h, sharp = [], [], []
    for i in range(0, N, UNI_CHUNK):   # at most UNI_CHUNK windows per forward pass (bounded memory)
        sl = slice(i, i + UNI_CHUNK)
        if ring:
            probs = model.uni_ring_step(img[:, -1], drv[:, -1], es[:, -1])
        else:
            probs = model.forward_uni(img[sl], drv[sl], a0[sl], es[sl], values=False, move_probs=True)["move_probs"][:, -1]
        n = probs.shape[0]
        if per_body:
            sharp.append((probs[:, :2] * np.log(np.maximum(probs[:, :2], 1e-12))).sum((1, 2)))
        idx = np.minimum((np.cumsum(probs, -1)[:, None] < rng.random((n, M, 3, 1))).sum(-1), bins - 1)   # [n, M, 3]
        if temp != 1.0 and M > 1:   # task 00113: the first stays at temperature 1, the others are redrawn flatter
            pt = np.maximum(probs, 0.0) ** (1.0 / temp)
            pt = pt / pt.sum(-1, keepdims=True)
            idx[:, 1:] = np.minimum((np.cumsum(pt, -1)[:, None] < rng.random((n, M - 1, 3, 1))).sum(-1), bins - 1)
        if first == "mode":
            idx[:, 0] = probs.argmax(-1)
        c = idx / (bins - 1)
        cc = np.stack([2 * c[..., 0] - 1, 2 * c[..., 1] - 1, (c[..., 2] > 0.5).astype(np.float64)], -1).astype(np.float32)
        cand.append(cc)
        if fast:   # right after the policy pass of these windows: its keys and values are reused
            h.append(model.uni_candidates(cc))
    cand = np.concatenate(cand)
    if m <= 1:
        return (cand[:, 0], 0.0, 0.0) + ((np.full(N, np.nan), np.concatenate(sharp)) if per_body else ())
    if horizon > 1:
        h = uni_lookahead(model, img, drv, act, es, cand, horizon, jacobi, decode, gamma)
    elif fast:
        h = np.concatenate(h)
    else:
        rep = lambda x: np.repeat(x, M, axis=0)   # noqa: E731
        ac = rep(a0)
        ac[:, -1] = cand.reshape(N * M, 3)
        ri, rd, re = rep(img), rep(drv), rep(es)
        h = np.concatenate([model.forward_uni(ri[j:j + UNI_CHUNK], rd[j:j + UNI_CHUNK], ac[j:j + UNI_CHUNK],
                                              re[j:j + UNI_CHUNK], values=False, move_probs=False,
                                              next_body=True)["next_body"][:, -1, 2 if model.config.get("body_label") else 0]
                            for j in range(0, N * M, UNI_CHUNK)]).reshape(N, M)
    best = np.argmin(h, 1)
    pick = np.zeros(N, int) if pg else np.where(h[:, 0] - h[np.arange(N), best] <= tol, 0, best)
    gain = h[:, 0] - h[np.arange(N), pick]
    out = cand[np.arange(N), pick], float((pick != 0).mean()), float(gain.mean())
    return out + ((h[np.arange(N), pick], np.concatenate(sharp)) if per_body else ()) + ((h.mean(1),) if pg else ())


def sample_moves(agent, out, rng):
    """Sample moves [n,3] from the last position of a forward pass: dx, dy ~ N(mu, std), click ~ Bernoulli(p)."""
    off = {name: o for name, o, _ in agent.param_layout()}["logstd"]
    sd = np.exp(np.clip(agent.params()[off:off + 2], -5.0, 1.0))
    mu, p = out["mu"][:, -1], out["click_p"][:, -1]
    n = mu.shape[0]
    return np.concatenate([mu + sd * rng.standard_normal((n, 2)), rng.random((n, 1)) < p[:, None]],
                          1).astype(np.float32)


def eval_moves(agent, win, rng, instinct=(0, 0.005)):
    """The frozen agent's moves from a window of steps (dicts of img, drv, pa, cmd, es, act; the last is the current
    step): the policy head's sample, or for the universal model its own prediction plus the instinct (m, tol)."""
    st = lambda k: np.stack([w[k] for w in win], 1)   # noqa: E731
    if agent.config.get("universal"):
        return uni_act(agent, st("img"), st("drv"), st("act").astype(np.float32), st("es"),
                       agent.config["bins"], rng, *instinct)[0]
    return sample_moves(agent, agent.forward(st("img"), st("drv"), st("pa"), st("cmd"), st("es")), rng)


def eval_self(agent, env_cfg, goal, n=128, seed=EVAL_SEED, rng_seed=0, instinct=(0, 0.005)):
    """The self actor on the n test episodes (auto-reset off): the moves it predicts from its last ctx real states."""
    # test episodes: the first hit within 200 steps, also in a continual world (its circles, motion and hazards kept)
    env = CircleWorld(n, dataclasses.replace(env_cfg, auto_reset=False, bonuses=False, end_on_success=True,
                                             respawn=False, max_steps=200), seed=seed)
    rng = np.random.default_rng(rng_seed)
    L = agent.config["ctx"]
    hist = []
    obs = env.observe()
    prev_a = np.zeros((n, 3), np.float32)
    es = np.ones(n, np.uint8)
    active = np.ones(n, bool)
    success = np.zeros(n, bool)
    length = np.zeros(n, int)
    clicks = np.zeros(n, int)
    for _ in range(env_cfg.max_steps):
        cur = dict(img=obs["image"], drv=obs["drives"], pa=prev_a,
                   cmd=(obs["drives"][:, 0] if goal else np.zeros(n)).astype(np.float32), es=es,
                   act=np.zeros((n, 3), np.float32))
        win = hist + [cur]
        a = np.where(active[:, None], eval_moves(agent, win, rng, instinct), 0.0).astype(np.float32)
        cur["act"] = a
        obs, _, done, inf = env.step(a)
        length += active
        clicks += active & inf["click"]
        success |= active & inf["success"]
        active &= ~done
        hist = (hist + [cur])[-(L - 1):] if L > 1 else []
        prev_a = executed_action(a)
        es = np.zeros(n, np.uint8)
        if not active.any():
            break
    return dict(success=float(success.mean()), median_steps=float(np.median(np.where(success, length, 200))),
                median_steps_hit=float(np.median(length[success])) if success.any() else float("nan"),
                clicks_per_episode=float(clicks.mean()), episodes=n,
                steps_success=[int(x) for x in np.where(success, length, -1)])


def eval_forage(agent, env_cfg, goal, n=32, steps=1000, seed=EVAL_SEED, rng_seed=0, instinct=(0, 0.005)):
    """A continual world (respawn): hits per 1000 steps of the frozen self actor over n worlds of `steps` steps, and
    the share of steps inside a hazard, of hazard steps that raised hunger (none at the cap of 1) and of steps at the
    cap. Acting window: the last ctx real states, as in online.py."""
    env = CircleWorld(n, dataclasses.replace(env_cfg, auto_reset=False, bonuses=False, max_steps=10 ** 9), seed=seed)
    rng = np.random.default_rng(rng_seed)
    L = agent.config["ctx"]
    hist, obs = [], env.observe()
    prev_a = np.zeros((n, 3), np.float32)
    es = np.ones(n, np.uint8)
    hits, in_hz, felt, capped, poison = np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n)
    for _ in range(steps):
        h0 = env.hunger.copy()
        cur = dict(img=obs["image"], drv=obs["drives"], pa=prev_a,
                   cmd=(obs["drives"][:, 0] if goal else np.zeros(n)).astype(np.float32), es=es,
                   act=np.zeros((n, 3), np.float32))
        win = hist + [cur]
        a = eval_moves(agent, win, rng, instinct)
        cur["act"] = a
        obs, _, _, inf = env.step(a)
        poison += inf.get("gt_hazard_click", np.zeros(n, bool))  # scoring only
        hits += inf["success"]
        in_hz += inf.get("gt_in_hazard", np.zeros(n, bool))      # scoring only
        felt += inf.get("gt_in_hazard", np.zeros(n, bool)) & (env.hunger - h0 > 1.5 * env_cfg.h_rate)
        capped += h0 >= 1.0 - 1e-6
        hist = (hist + [cur])[-(L - 1):] if L > 1 else []
        prev_a = executed_action(a)
        es = np.zeros(n, np.uint8)
    return dict(forage_hits_per_1k=float(hits.mean() * 1000 / steps), forage_hazard_frac=float(in_hz.mean() / steps),
                forage_hunger=float(env.hunger.mean()), forage_hazard_felt=float(felt.mean() / steps),
                forage_capped=float(capped.mean() / steps), forage_poison_per_1k=float(poison.mean() * 1000 / steps))


class _GpuEval:
    """An agent for eval_self / eval_forage: the C++ agent's weights and config, the GPU's forward."""

    def __init__(self, agent, gpu):
        self.config, self.params, self.param_layout, self.forward = agent.config, agent.params, agent.param_layout, gpu.forward
        self.forward_uni = gpu.forward_uni
        self.uni_candidates = gpu.uni_candidates
        self.forward_uni_step = gpu.forward_uni_step


def load_config(path, overrides):
    with open(path) as f:
        cfg = json.load(f)
    for ov in overrides or []:
        k, v = ov.split("=", 1)
        set_path(cfg, k, v)
    online = dict(DEFAULT_ONLINE)
    online.update(cfg.get("online", {}))
    cfg["online"] = online
    for k in ("env", "model", "ppo"):
        cfg.setdefault(k, {})
    return cfg


STAT_KEYS = ("pred_mse", "pred_changed_mse", "drive_mse", "inv_mse", "inv_r2", "dyn_mse", "dyn_hunger_mse",
             "dyn_recon_mse", "grad_norm", "move_nll", "click_p", "std_x")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", help="required unless --eval")
    ap.add_argument("--set", action="append", default=[], help="override, e.g. online.batch=1")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--exp", type=int, default=5)
    ap.add_argument("-o", "--out", default=None)
    ap.add_argument("--eval", metavar="RUN_DIR", help="evaluate a self-actor run's checkpoints on the test episodes "
                    "(-> RUN_DIR/eval/ckpt_NNNNNNNN.json) instead of training")
    ap.add_argument("--ckpts", type=int, nargs="*", default=[], help="with --eval: checkpoints (steps)")
    ap.add_argument("--eval-instinct", type=int, default=None,
                    help="universal model: the instinct's candidates in the frozen tests (default: the run's; 0: off)")
    ap.add_argument("--eval-tests", default="both", choices=["both", "forage"],
                    help="with --eval: both frozen tests, or the forage test alone (e.g. for a costly instinct)")
    ap.add_argument("--eval-worlds", type=int, default=32, help="with --eval: the forage test's worlds")
    ap.add_argument("--eval-horizon", type=int, default=None,
                    help="universal model: the instinct's horizon in the frozen tests (default: the run's)")
    ap.add_argument("--eval-decode", default=None, choices=["mean", "mode", "pair"],
                    help="universal model: how the lookahead decodes imagined frames (default: the run's)")
    ap.add_argument("--eval-device", default="cpu", choices=["cpu", "cuda"],
                    help="with --eval: run the forward passes on the GPU (libvmcuda.so; same outputs to float precision)")
    ap.add_argument("--init", metavar="CKPT", help="start from these weights instead of a random initialization "
                    "(the model config comes from the checkpoint; fresh optimizer, empty memory)")
    args = ap.parse_args()
    if args.eval:
        with open(os.path.join(args.eval, "info.json")) as f:
            info = json.load(f)
        agent_lib.set_threads(16)
        ec = dict(info["env_config"])
        for k in ("bg_color", "target_color", "cursor_color", "cursor_outline", "hazard_color"):
            if k in ec:
                ec[k] = tuple(ec[k])
        os.makedirs(os.path.join(args.eval, "eval"), exist_ok=True)
        for st in args.ckpts:
            agent = agent_lib.Agent.load(os.path.join(args.eval, "ckpt_%08d.bin" % st))
            ev = agent
            if args.eval_device == "cuda":   # the CPU agent's weights (for sampling) and config, the GPU forward
                import cuda_lib
                ev = _GpuEval(agent, cuda_lib.CudaModel(agent))
            ion = dict(DEFAULT_ONLINE, **info["config"]["online"])
            inst = (ion["instinct_m"] if args.eval_instinct is None else args.eval_instinct, ion["instinct_tol"],
                    ion["instinct_h"] if args.eval_horizon is None else args.eval_horizon, ion["instinct_jacobi"],
                    ion["instinct_decode"] if args.eval_decode is None else args.eval_decode)
            res = {} if args.eval_tests == "forage" else eval_self(ev, EnvConfig(**ec), info["config"]["online"]["goal"],
                                                                  instinct=inst)
            if ec.get("respawn"):
                res.update(eval_forage(ev, EnvConfig(**ec), info["config"]["online"]["goal"], n=args.eval_worlds,
                                       instinct=inst))
            res["instinct_m"], res["instinct_h"] = inst[0], inst[2]
            res.update(run=args.eval, step=st)
            tag = ("" if args.eval_instinct is None else "_instinct%d" % args.eval_instinct) + (
                "" if args.eval_horizon is None else "_h%d" % args.eval_horizon) + (
                "" if args.eval_decode is None else "_" + args.eval_decode) + (
                "" if args.eval_tests == "both" else "_forage%d" % args.eval_worlds)
            with open(os.path.join(args.eval, "eval", "ckpt_%08d%s.json" % (st, tag)), "w") as f:
                json.dump(res, f)
            print("%s %8d" % (os.path.basename(args.eval.rstrip("/")), st)
                  + ("  success %.3f  median %5.1f  clicks %5.1f" % (res["success"], res["median_steps"],
                                                                      res["clicks_per_episode"]) if "success" in res else "")
                  + ("  forage: hits/1k %.1f  in hazard %.3f (felt %.3f)  hunger capped %.2f" % (
                      res["forage_hits_per_1k"], res["forage_hazard_frac"], res["forage_hazard_felt"],
                      res["forage_capped"])
                     if "forage_hits_per_1k" in res else "")
                  + ("  poison clicks/1k %.1f" % res["forage_poison_per_1k"] if res.get("forage_poison_per_1k") else "")
                  + ("  instinct %d" % inst[0] if inst[0] else "") + ("  horizon %d" % inst[2] if inst[2] > 1 else ""),
                  flush=True)
            agent.close()
        return
    if not args.config:
        ap.error("--config is required")

    cfg = load_config(args.config, args.set)
    on = cfg["online"]
    name = cfg.get("name", os.path.splitext(os.path.basename(args.config))[0])
    out_dir = args.out or next_output(args.exp, "%s_s%d" % (name, args.seed))
    os.makedirs(out_dir, exist_ok=True)
    agent_lib.set_threads(on["threads"])

    env_cfg = dataclasses.replace(EnvConfig(**cfg["env"]), auto_reset=True)
    env = CircleWorld(1, env_cfg, seed=args.seed)
    agent = agent_lib.Agent.load(args.init) if args.init else agent_lib.Agent(cfg["model"], seed=args.seed)
    pib = {name: (o, n) for name, o, n in agent.param_layout()}["pi_b"]
    if on["click_bias"] is not None and not args.init and pib[1]:   # initial click-logit bias, e.g. -2.197 = p 0.1
        agent.params()[pib[0] + 2] = on["click_bias"]                 # (no policy head, e.g. the universal model: none)
        agent.params_changed()
    self_actor = on["actor"] == "self"
    if on["actor"] not in ("planner", "self"):
        raise ValueError("online.actor must be 'planner' or 'self'")
    if agent.config["patch"] and not self_actor:
        raise ValueError("model.patch (patch tokens) supports online.actor=self only: the planner imagines with the "
                         "CNN model's latent dynamics")
    goal_k = on["goal_k"] if (self_actor and on["goal"]) else 0
    if goal_k and not agent.config["use_prev_reward"]:
        raise ValueError("online.goal=1 needs model.use_prev_reward=1 (the scalar token slot carries the goal)")
    ppo = dict(agent_lib.DEFAULT_PPO)
    ppo.update(dict(use_ppo=0, epochs=1, minibatches=1))
    ppo.update(cfg["ppo"])
    if ppo["use_ppo"] or not env_cfg.drives:
        raise ValueError("online.py is reward-free: needs ppo.use_ppo=0 and env.drives=true")
    L, B = agent.config["ctx"], on["batch"]
    lag = goal_k - 1 if goal_k else 0         # the newest window whose hindsight labels are complete
    if on["replay"] < L + lag:
        raise ValueError("online.replay must hold at least ctx + goal_k - 1 = %d steps" % (L + lag))
    rng = np.random.default_rng(args.seed)
    if on["memory"] not in ("stream", "gated"):
        raise ValueError("online.memory must be 'stream' or 'gated'")
    gated = on["memory"] == "gated"
    if gated:
        gm = GatedMemory(on, L, env_cfg.size, goal_k, args.seed)
        mem = gm.stm                 # the acting window and the newest sequence; long-term memory is in gm
        ds = agent.config["img"] // agent.config["pred_img"]
        sd_off = {name: o for name, o, _ in agent.param_layout()}["logstd"]
    else:
        mem = Replay(on["replay"], env_cfg.size)
    gpu, fwd = None, agent.forward
    if on["device"] == "cuda":   # the lifetime on the GPU (tasks 00011, 00012): forward passes and updates
        import cuda_lib
        gpu = cuda_lib.CudaModel(agent)
        fwd = gpu.forward
        ro = cuda_lib.Rollout(L, B, agent.config["img"])
    elif on["device"] != "cpu":
        raise ValueError("online.device must be 'cpu' or 'cuda'")
    else:
        ro = agent.new_rollout(L, B)
    zeros_b = np.zeros(B, np.float32)
    dm = gpu or agent   # the model the planner imagines with
    planner = CEMPlanner(dm, 1, seed=args.seed, **(on["planner"] or {}))
    noop = np.zeros((1, planner.H, 3), np.float32)

    info = dict(command=" ".join(sys.argv), git=git_hash(), config=cfg, seed=args.seed, out_dir=out_dir,
                model_config=agent.config, num_params=agent.num_params, threads=agent_lib.get_threads(),
                env_config=dataclasses.asdict(env_cfg), ppo=ppo, start_time=time.strftime("%Y-%m-%d %H:%M:%S"))
    with open(os.path.join(out_dir, "info.json"), "w") as f:
        json.dump(info, f, indent=2)
    print("out: %s\nparams: %d  threads: %d  batch: %d x %d steps  replay: %d" % (
        out_dir, agent.num_params, agent_lib.get_threads(), B, L, on["replay"]), flush=True)
    agent.save(os.path.join(out_dir, "ckpt_%08d.bin" % 0), with_optimizer=False)

    mf = open(os.path.join(out_dir, "metrics.jsonl"), "w")
    obs = env.observe()
    prev_a = np.zeros((1, 3), np.float32)
    prev_r = np.zeros(1, np.float32)
    ep_start = 1
    win = dict(eps=[], planned=0, gain=[], stats=[], dyn_h1=[], step_hits=0, hazard=0, hazard_felt=0, capped=0,
               poison=0)
    t0 = time.time()
    for step in range(1, on["steps"] + 1):
        h = obs["drives"][:, 0]
        gain = 0.0
        cmd = float(h[0]) if goal_k else 0.0
        if self_actor:
            # 1. act: the move the model predicts from its last L real states (this one included)
            idx = mem.last(min(mem.n, L - 1))
            out = fwd(np.concatenate([mem.img[idx], obs["image"]])[None],
                                np.concatenate([mem.drv[idx], obs["drives"]])[None],
                                np.concatenate([mem.pa[idx], prev_a])[None],
                                np.concatenate([mem.cmd[idx], [cmd]]).astype(np.float32)[None],
                                np.concatenate([mem.es[idx], [ep_start]]).astype(np.uint8)[None])
            a = sample_moves(agent, out, rng)
            if rng.random() < on["explore_eps"]:     # keeps trying: own moves alone drift to never clicking
                a = np.concatenate([rng.normal(0, on["babble_sigma"], (1, 2)), rng.random((1, 1)) < on["babble_click"]],
                                   1).astype(np.float32)
        # 1. act (planner): plan, or babble when the model imagines no way to lower hunger
        elif on["explore_eps"] < 1:          # explore_eps >= 1: a pure babbler, no planning
            a_plan, _ = planner.act(obs["image"], h, np.ones(1, bool))
            plan = np.concatenate([np.clip(planner.plan, -1, 1), (planner.plan_click > 0.5)[..., None]], -1)
            s0 = dm.encode(obs["image"])["vf"]
            hp = dm.imagine(np.repeat(s0, 2, 0), np.repeat(h, 2).astype(np.float32),
                               np.concatenate([plan.astype(np.float32), noop]))["hunger"]
            gain = float((hp[1] - hp[0]).mean())
        if self_actor:
            pass
        elif on["explore_eps"] >= 1 or gain < on["explore_gain"] or rng.random() < on["explore_eps"]:
            a = np.concatenate([rng.normal(0, on["babble_sigma"], (1, 2)), rng.random((1, 1)) < on["babble_click"]],
                               1).astype(np.float32)
        else:
            a = a_plan.astype(np.float32)
            win["planned"] += 1
        win["gain"].append(gain)
        # 2. the world steps; remember the transition
        img, drv = obs["image"][0].copy(), obs["drives"][0].copy()
        obs, rew, done, inf = env.step(a)
        mem.add(img=img, nimg=inf["terminal_image"][0], drv=drv, ndrv=inf["terminal_drives"][0], pa=prev_a[0],
                pr=prev_r[0], es=ep_start, act=a[0], rew=rew[0], done=done[0], hit=inf["success"][0], cmd=cmd)
        win["step_hits"] += int(inf["success"][0])                      # every hit (a continual world has no episodes)
        win["hazard"] += int(inf["gt_in_hazard"][0]) if "gt_in_hazard" in inf else 0   # scoring only
        # scoring only: hazard steps whose cost showed in the drives (hunger is capped at 1: at the cap a hazard step
        # changes nothing), and steps at the cap
        dh = float(inf["terminal_drives"][0, 0] - drv[0])
        win["hazard_felt"] += int(bool(inf["gt_in_hazard"][0]) and dh > 1.5 * env_cfg.h_rate) if "gt_in_hazard" in inf else 0
        win["capped"] += int(drv[0] >= 1.0 - 1e-6)
        win["poison"] += int(inf["gt_hazard_click"][0]) if "gt_hazard_click" in inf else 0   # scoring only
        if done[0]:
            win["eps"].append((bool(inf["ep_success"][0]), float(inf["ep_length"][0]), float(inf["ep_clicks"][0])))
            planner.reset(np.ones(1, bool))
        prev_a = executed_action(a)
        prev_r = (rew * ppo["reward_scale"]).astype(np.float32)   # stored for completeness; the model zeroes it
        if done[0]:
            prev_a[:] = 0.0
            prev_r[:] = 0.0
        ep_start = int(done[0])
        if gated:
            # how wrong the prediction of this step's outcome was (before learning from it); then the gate
            i = mem.last(1)[0]
            if self_actor:     # the window the move was predicted from (this step's token last)
                idx = mem.last(min(mem.n, L))
                po = fwd(mem.img[idx][None], mem.drv[idx][None], mem.pa[idx][None], mem.cmd[idx][None],
                                   mem.es[idx][None], pred_actions=mem.act[idx][None])
                sd = np.exp(np.clip(agent.params()[sd_off:sd_off + 2], -5.0, 1.0))
                parts = surprise_parts(po, len(idx) - 1, mem.img[i], mem.nimg[i], mem.ndrv[i], mem.act[i], sd, ds,
                                       ppo["pred_changed_weight"])
            else:              # one-frame model: the token alone; the planner chose the move
                po = fwd(mem.img[i][None, None], mem.drv[i][None, None], mem.pa[i][None, None],
                                   np.zeros((1, 1), np.float32), mem.es[i][None, None],
                                   pred_actions=mem.act[i][None, None])
                parts = surprise_parts(po, 0, mem.img[i], mem.nimg[i], mem.ndrv[i], mem.act[i], None, ds,
                                       ppo["pred_changed_weight"], move=False)
                if on["explore_eps"] < 1:      # diagnostic: the latent hunger head that the planner imagines with
                    hd = dm.imagine(s0, h.astype(np.float32), a[None])["hunger"][0, 0]
                    win["dyn_h1"].append(float((hd - mem.ndrv[i][0]) ** 2))
            gm.note(parts)
            gm.decide(step)
        # 3. learn from the newest sequence plus replayed ones
        if mem.n >= L + lag:
            if gated:
                fill_rollout(ro, gm.rows(B, rng, lag), L)
            else:
                mem.fill(ro, mem.starts(L, B, rng, lag), L, goal_k, on["goal_mode"])
            win["stats"].append(gpu.update_rollout(ro, ppo, agent, sync=False) if gpu else agent.update(ro, zeros_b, ppo))
        if step % on["save_every"] == 0:
            if gpu:
                gpu.sync_to(agent)
            agent.save(os.path.join(out_dir, "ckpt_%08d.bin" % step), with_optimizer=False)
        if step % on["log_every"] == 0:
            eps = win["eps"]
            row = dict(step=step, time=time.time() - t0, sps=on["log_every"] / max(1e-9, time.time() - win.get("t", t0)),
                       episodes=len(eps), hits=sum(e[0] for e in eps),
                       ep_len=float(np.mean([e[1] for e in eps])) if eps else None,
                       ep_clicks=float(np.mean([e[2] for e in eps])) if eps else None,
                       planned=win["planned"] / on["log_every"], gain=float(np.mean(win["gain"])),
                       step_hits=win["step_hits"], hazard_frac=win["hazard"] / on["log_every"],
                       hazard_felt=win["hazard_felt"] / on["log_every"], hunger_capped=win["capped"] / on["log_every"],
                       poison=win["poison"],
                       hunger=float(h[0]))
            if win["stats"]:
                row.update({k: float(np.mean([s[k] for s in win["stats"]])) for k in STAT_KEYS})
            gate = ""
            if gated:
                row.update(gm.metrics())
                if win["dyn_h1"]:
                    row["dyn_h1_mse"] = float(np.mean(win["dyn_h1"]))
                gate = "  stored %3d/%3d (relief %d surprise %d base %d)  ltm %5d  relief share %.2f" % (
                    row["stored"], row["chunks"], row["stored_relief"], row["stored_surprise"], row["stored_base"],
                    row["ltm_chunks"], row["ltm_relief_share"] or 0.0)
                if goal_k:
                    gate += "  labelled %.3f" % (row["ltm_label_share"] or 0.0)
            mf.write(json.dumps(row) + "\n")
            mf.flush()
            print("step %7d  %5.1f sps  episodes %3d  hits %3d  len %5s  planned %.2f  gain %+.3f  pred %.5f  "
                  "inv_r2 %.2f  dyn_h %.5f" % (step, row["sps"], row["episodes"],
                                               row["step_hits"] if env_cfg.respawn else row["hits"],
                                               "%.0f" % row["ep_len"] if eps else "-", row["planned"], row["gain"],
                                               row.get("pred_mse", float("nan")), row.get("inv_r2", float("nan")),
                                               row.get("dyn_hunger_mse", float("nan"))) + gate
                  + ("  in hazard %.3f" % row["hazard_frac"] if env_cfg.hazards else ""), flush=True)
            win = dict(eps=[], planned=0, gain=[], stats=[], dyn_h1=[], t=time.time(), step_hits=0, hazard=0,
                       hazard_felt=0, capped=0, poison=0)
    if gpu:
        gpu.sync_to(agent)
    agent.save(os.path.join(out_dir, "ckpt_final.bin"), with_optimizer=gpu is None)   # GPU: the optimizer state stays there
    mf.close()


if __name__ == "__main__":
    main()
