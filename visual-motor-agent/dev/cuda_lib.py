"""ctypes wrapper of libvmcuda.so: the basic agent's update on the GPU (task 00011, src/vm_cuda.cu).

The model is created from a C++ agent (agent_lib.Agent): the same config and flat parameter layout, copied to the
device. A batch is S sequences of ctx steps as [S, ctx, ...] arrays (as tests/test_model_reference.seq_batch builds
them); prev_reward is the command slot.

    m = CudaModel(agent)
    m.set_batch(images, drives, prev_action, prev_reward, ep_start, action, next_small, next_drives)
    stats = m.update(ppo_cfg)          # forward, backward, clip, AdamW on the device
    params = m.params()                # back to the host (agent.params()[:] = params; agent.params_changed())

online.py (online.device=cuda) runs the whole lifetime on the GPU: it acts and computes the surprise with
forward() (the outputs of agent_lib.Agent.forward), fills a cuda_lib.Rollout like the C++ one and updates with
update_rollout(). After an update only the log-std goes back to the C++ agent (moves are sampled with it);
sync_to(agent) copies all the weights before a checkpoint. The optimizer state stays on the device.
"""
import ctypes as C
import os

import numpy as np

import agent_lib
from agent_lib import PPOConfig, VMConfig, DEFAULT_PPO, _struct

LIB_PATH = os.environ.get("VM_CUDA_LIB") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "libvmcuda.so")


class VMCStats(C.Structure):
    _fields_ = [(n, C.c_float) for n in ("loss", "pred_mse", "drive_mse", "move_nll", "click_p", "pred_changed_mse",
                                         "grad_norm", "gn_backbone", "gn_policy", "gn_pred", "inv_mse", "inv_r2",
                                         "dyn_mse", "dyn_hunger_mse", "dyn_recon_mse", "act_drive_mse",
                                         "act_frame_mse", "uni_ce_body", "uni_ce_patch", "uni_ce_move",
                                         "uni_mse_body", "uni_mse_patch", "uni_mse_move")]


_lib = None


def lib():
    global _lib
    if _lib is None:
        _lib = C.CDLL(LIB_PATH)
        vp, i32, fp, u8p = C.c_void_p, C.c_int, C.POINTER(C.c_float), C.POINTER(C.c_uint8)
        lp = C.POINTER(C.c_long)
        sig = {
            "vmc_create": (vp, [C.POINTER(VMConfig), fp, C.c_long, lp, lp, i32]),
            "vmc_free": (None, [vp]),
            "vmc_device_free": (C.c_long, []),
            "vmc_set_batch": (i32, [vp, i32, u8p, fp, fp, fp, u8p, fp, u8p, fp, i32]),
            "vmc_set_uni_inputs": (i32, [vp, i32, u8p, fp]),
            "vmc_set_step_mask": (i32, [vp, i32, u8p]),
            "vmc_set_move_weight": (i32, [vp, i32, fp, C.c_float]),
            "vmc_loss_and_grads": (i32, [vp, C.POINTER(PPOConfig)]),
            "vmc_update": (i32, [vp, C.POINTER(PPOConfig)]),
            "vmc_stats": (i32, [vp, C.POINTER(VMCStats)]),
            "vmc_params": (i32, [vp, fp]),
            "vmc_grads": (i32, [vp, fp]),
            "vmc_set_params": (i32, [vp, fp]),
            "vmc_sync": (i32, [vp]),
            "vmc_tie": (i32, [C.POINTER(vp), i32, C.c_long, C.c_long, i32]),
            "vmc_forward": (i32, [vp, i32, i32, u8p, fp, fp, fp, u8p, fp, fp, fp, fp, fp, fp, fp]),
            "vmc_forward_uni": (i32, [vp, i32, i32, u8p, fp, fp, u8p, fp, fp, fp]),
            "vmc_uni_candidates": (i32, [vp, i32, fp, fp]),
            "vmc_uni_ring_reset": (i32, [vp, i32]),
            "vmc_uni_ring_step": (i32, [vp, u8p, fp, u8p, fp]),
            "vmc_uni_ring_move": (i32, [vp, fp]),
            "vmc_uni_ring_skip": (i32, [vp, i32]),
            "vmc_uni_token_ce": (i32, [vp, i32, fp]),
            "vmc_forward_uni_step": (i32, [vp, i32, i32, u8p, fp, fp, u8p, i32, i32, fp, fp]),
            "vmc_forward_uni_draw": (i32, [vp, i32, i32, u8p, fp, fp, u8p, i32, C.c_float, i32, fp, fp, fp]),   # task 00138
            "vmc_draw_values": (i32, [fp, fp, C.c_long, i32, C.c_float, i32, fp]),
            "vmc_get_range": (i32, [vp, C.c_long, C.c_long, fp]),
            "vmc_encode": (i32, [vp, i32, u8p, fp]),
            "vmc_imagine": (i32, [vp, i32, i32, fp, fp, fp, fp, fp, fp]),
            "vmc_decode": (i32, [vp, i32, fp, fp]),
            "vmc_set_uni_state": (i32, [vp, i32, fp]),          # task 00104: the state
            "vmc_uni_writes": (i32, [vp, i32, fp]),
            "vmc_set_uni_carry": (i32, [vp, i32, fp]),
            "vmc_set_uni_train": (i32, [vp, C.c_float, i32, i32]),
            "vmc_uni_read_grads": (i32, [vp, i32, fp]),
            "vmc_apply_update": (i32, [vp, C.POINTER(PPOConfig)]),
            "vmc_fast_step": (i32, [vp, C.c_float, C.c_float, C.POINTER(PPOConfig), i32]),   # task 00105
            "vmc_fast_get": (i32, [vp, i32, fp]),
            "vmc_set_uni_delta": (i32, [vp, i32, fp]),          # task 00144: input tokens that learn
            "vmc_uni_delta_grads": (i32, [vp, i32, fp]),
        }
        for name, (res, args) in sig.items():
            if not hasattr(_lib, name):   # an older build without this function (e.g. one a running job loaded)
                continue
            f = getattr(_lib, name)
            f.restype, f.argtypes = res, args
    return _lib


def draw_values(prob, u, temp=1.0, peak=False):
    """Task 00138: the drawing rule of forward_uni_draw on given chances prob [n, K] (K at most 64) and dice u [n] in
    [0, 1): the values [n] in [0, 1], computed on the device (wm_measures.draw_values is the same rule in numpy)."""
    p, d = np.ascontiguousarray(prob, np.float32), np.ascontiguousarray(u, np.float32)
    if p.ndim != 2 or d.shape != p.shape[:1]:
        raise ValueError("draw_values: chances [n, K] and dice [n]")
    out = np.empty(p.shape[0], np.float32)
    _check(lib().vmc_draw_values(_p(p, C.c_float), _p(d, C.c_float), p.shape[0], p.shape[1], float(temp), int(bool(peak)),
                                 _p(out, C.c_float)), "draw_values")
    return out


def available():
    """True if libvmcuda.so loads (a GPU is needed to create a model)."""
    try:
        lib()
        return True
    except OSError:
        return False


class Rollout:
    """The store / outcome interface of agent_lib's rollout ([T, N]: N sequences of T = ctx steps), kept in numpy for
    the GPU update. The next frames are kept full size; the GPU downsamples them as the C++ rollout does."""

    def __init__(self, T, N, img, next_frames=True, img_w=0):
        self.T, self.N = T, N
        self.img = np.zeros((T, N, img, img_w or img, 3), np.uint8)
        # the next frames (next_frames=False: not kept, e.g. for the universal model, whose targets are in the window)
        self.nimg = np.zeros((T, N, img, img_w or img, 3), np.uint8) if next_frames else None
        self.drv, self.ndrv = np.zeros((T, N, 2), np.float32), np.zeros((T, N, 2), np.float32)
        self.pa, self.act = np.zeros((T, N, 3), np.float32), np.zeros((T, N, 3), np.float32)
        self.pr = np.zeros((T, N), np.float32)
        self.es = np.zeros((T, N), np.uint8)

    def store(self, t, images, drives, prev_action, prev_reward, ep_start, action):
        self.img[t], self.drv[t], self.pa[t], self.pr[t], self.es[t], self.act[t] = (
            images, drives, prev_action, prev_reward, ep_start, action)

    def outcome(self, t, reward, done, next_images, next_drives):
        if self.nimg is not None:
            self.nimg[t] = next_images
        self.ndrv[t] = next_drives

    def batch(self):
        return [None if a is None else np.ascontiguousarray(a.swapaxes(0, 1))
                for a in (self.img, self.drv, self.pa, self.pr, self.es, self.act, self.nimg, self.ndrv)]


def device_free():
    """The current device's free memory in bytes (vmc_device_free), or -1."""
    return int(lib().vmc_device_free())


def has(name):
    """Whether the loaded libvmcuda.so has a function (older builds lack the newer ones)."""
    return hasattr(lib(), name)


def tie(models, ranges, mean=1):
    """One table for several models (task 00076): each (offset, size) of their params becomes the mean (mean=0: models[0]'s)."""
    hs = (C.c_void_p * len(models))(*[m.handle for m in models])
    for off, size in ranges:
        _check(lib().vmc_tie(hs, len(models), off, size, mean), "tie")


def _p(a, ct):
    return a.ctypes.data_as(C.POINTER(ct))


def _check(rc, what):
    if rc != 0:
        raise RuntimeError("vm_cuda: %s failed" % what)


class CudaModel:
    def __init__(self, agent):
        cfg = _struct(VMConfig, agent.config)
        layout = agent.param_layout()
        self.n_params = agent.num_params
        params = np.ascontiguousarray(agent.params(), np.float32)
        offs = np.array([o for _, o, _ in layout], np.int64)
        sizes = np.array([s for _, _, s in layout], np.int64)
        self.handle = lib().vmc_create(C.byref(cfg), _p(params, C.c_float), self.n_params, _p(offs, C.c_long),
                                       _p(sizes, C.c_long), len(layout))
        if not self.handle:
            raise ValueError("vm_cuda does not support this model config")
        self.ctx = agent.config["ctx"]
        self.config = dict(agent.config)
        self.logstd_off = {name: o for name, o, _ in layout}["logstd"]
        # task 00104: the state. While acting on the ring, each body's writes of the last ctx ticks (st_q [ctx, N, V],
        # the oldest at st_i); a step reads the oldest and writes in its place. last_read: the reads of the last step [N, V],
        # for memory. Frozen ablations: state_blank, every read blank (0.5); state_shuffle, body b reads body b - 1's write
        # (another world's note: its values as usual, no information about this body's past).
        self.state = bool(agent.config.get("state"))
        self.V = agent.config["patch"] ** 2 * (1 if agent.config.get("gray") else 3) if agent.config.get("universal") else 0
        self.st_q, self.st_i, self.last_read, self.state_blank, self.state_shuffle = None, 0, None, False, False

    def set_batch(self, images, drives, prev_action, prev_reward, ep_start, action, next_small, next_drives):
        """next_small: [S, ctx, pred_img, pred_img, 3], or the full-size next frames (downsampled on the GPU)."""
        a = [None if x is None else np.ascontiguousarray(x, t) for x, t in ((images, np.uint8), (drives, np.float32),
                                                     (prev_action, np.float32), (prev_reward, np.float32),
                                                     (ep_start, np.uint8), (action, np.float32),
                                                     (next_small, np.uint8), (next_drives, np.float32))]
        S, T = a[0].shape[:2]
        if T != self.ctx:
            raise ValueError("sequences must be ctx = %d steps" % self.ctx)
        cts = (C.c_uint8, C.c_float, C.c_float, C.c_float, C.c_uint8, C.c_float, C.c_uint8, C.c_float)
        self._batch = a   # keep alive until copied
        full = int(next_small is not None and a[6].shape[2] == a[0].shape[2])
        _check(lib().vmc_set_batch(self.handle, S, *[None if x is None else _p(x, ct) for x, ct in zip(a, cts)], full),
               "set_batch")

    def tube_dense(self, on=True):
        """Task 00159: a model with model.attn_tube computes only the tube's pairs; on=True switches it to the masked dense
        attention (every pair computed and masked), which gives the same numbers to rounding: for tests and timing.
        Returns whether the model has a tube."""
        fn = lib().vmc_set_tube_dense
        fn.restype, fn.argtypes = C.c_int, [C.c_void_p, C.c_int]
        return bool(fn(self.handle, int(bool(on))))

    def set_uni_inputs(self, images, drives):
        """The universal model's token inputs (frames [S, ctx, H, W, 3], bodies [S, ctx, 2]) for the current batch,
        instead of its own; the targets stay the batch's (self-forcing, task 00039). Cleared by the next set_batch."""
        img, drv = np.ascontiguousarray(images, np.uint8), np.ascontiguousarray(drives, np.float32)
        self._inputs = (img, drv)
        _check(lib().vmc_set_uni_inputs(self.handle, img.shape[0], _p(img, C.c_uint8), _p(drv, C.c_float)),
               "set_uni_inputs")

    def set_uni_delta(self, delta):
        """Task 00144, input tokens that learn: offsets [S, T, ntok, d] added to the input vectors of the next pass's
        tokens, after the embedding and before the first block. The next forward pass or update pass of the universal
        model takes them and uses them up (a pass with another number of tokens fails). Set them after set_batch and
        set_uni_inputs for an update pass, and right before a forward pass."""
        if not hasattr(lib(), "vmc_set_uni_delta"):
            raise RuntimeError("libvmcuda.so has no vmc_set_uni_delta: build it again (make libvmcuda.so)")
        a = np.ascontiguousarray(delta, np.float32)
        d = self.config["d_model"]
        if a.ndim != 4 or a.shape[3] != d:
            raise ValueError("set_uni_delta: offsets are [S, T, ntok, %d]" % d)
        self._delta = a
        _check(lib().vmc_set_uni_delta(self.handle, a.shape[0] * a.shape[1] * a.shape[2], _p(a, C.c_float)), "set_uni_delta")

    def uni_delta_grads(self, S, T):
        """The loss's gradient at the offsets of the last update pass that had them (loss_and_grads, update or
        update_rollout after set_uni_delta), [S, T, ntok, d]."""
        nt, d = agent_lib.uni_layout(self.config)["nt"], self.config["d_model"]
        out = np.empty((S, T, nt, d), np.float32)
        _check(lib().vmc_uni_delta_grads(self.handle, S * T * nt, _p(out, C.c_float)), "uni_delta_grads")
        return out

    def set_step_mask(self, mask):
        """Task 00089: which steps [S, ctx] of the current batch this model saw (1) or missed (0). A missed step is no key
        for the seen steps and carries no loss. Cleared by the next set_batch."""
        m = np.ascontiguousarray(mask, np.uint8)
        self._mask = m
        _check(lib().vmc_set_step_mask(self.handle, m.shape[0], _p(m, C.c_uint8)), "set_step_mask")

    def set_move_weight(self, w, ent=0.0):
        """Task 00128: the move token as a policy-gradient actor. The move's loss of each step [S, ctx] of the current
        batch times w (an advantage: negative pushes the move away), plus ent times the gradient of minus the entropy of
        the move's bins. Cleared by the next set_batch."""
        w = np.ascontiguousarray(w, np.float32)
        self._mw = w
        _check(lib().vmc_set_move_weight(self.handle, w.shape[0], _p(w, C.c_float), float(ent)), "set_move_weight")

    def _pc(self, ppo_cfg):
        cfg = dict(DEFAULT_PPO)
        cfg.update(ppo_cfg or {})
        return _struct(PPOConfig, cfg)

    def loss_and_grads(self, ppo_cfg):
        _check(lib().vmc_loss_and_grads(self.handle, C.byref(self._pc(ppo_cfg))), "loss_and_grads")
        return self.stats()

    def update(self, ppo_cfg, stats=True):
        _check(lib().vmc_update(self.handle, C.byref(self._pc(ppo_cfg))), "update")
        return self.stats() if stats else None

    def update_rollout(self, ro, ppo_cfg, agent, sync=True, stats=True, inputs=None, step_mask=None, move_weight=None, delta=None,
                       frozen=False):
        """One update from a filled Rollout. sync: all the weights are copied back to the C++ agent; else only the
        log-std (for sampling moves; call sync_to(agent) before saving it). inputs: (frames, bodies) [N, T, ...] as the
        universal model's token inputs instead of the rollout's (set_uni_inputs). step_mask [N, T] (task 00089): the
        steps this model saw (set_step_mask). move_weight (task 00128): (w [N, T], ent) for set_move_weight. delta (task
        00144): offsets [N, T, ntok, d] of the tokens' input vectors (set_uni_delta); the gradient at them is
        uni_delta_grads' afterwards. frozen (task 00144): the pass and its gradients without the weights' step. Returns
        the stats under agent.update()'s names."""
        self.set_batch(*ro.batch())
        if inputs is not None:
            self.set_uni_inputs(*inputs)
        if delta is not None:
            self.set_uni_delta(delta)
        if frozen:   # no step of the weights: the loss and the gradients only
            st = self.loss_and_grads(ppo_cfg)
            return st if stats else None
        if step_mask is not None:
            self.set_step_mask(step_mask)
        if move_weight is not None:
            self.set_move_weight(*move_weight)
        st = self.update(ppo_cfg, stats=stats)   # stats=False: no wait for the GPU here
        p = agent.params()
        if sync:
            self.sync_to(agent)
        elif agent.config.get("universal"):   # no policy log-std to sample with
            return st
        else:
            ls = np.empty(2, np.float32)
            _check(lib().vmc_get_range(self.handle, self.logstd_off, 2, _p(ls, C.c_float)), "get_range")
            p[self.logstd_off:self.logstd_off + 2] = ls
        if st is not None:
            st.update(std_x=float(np.exp(np.clip(p[self.logstd_off], -5.0, 1.0))))
        return st

    def sync_to(self, agent):
        """Copies all the weights to the C++ agent."""
        agent.params()[:] = self.params()
        agent.params_changed()

    def encode(self, images):
        """agent_lib.Agent.encode on the GPU (v only): dict(vf [n, feat])."""
        img = np.ascontiguousarray(images, np.uint8)
        vf = np.empty((img.shape[0], self.config["feat"]), np.float32)
        _check(lib().vmc_encode(self.handle, img.shape[0], _p(img, C.c_uint8), _p(vf, C.c_float)), "encode")
        return dict(vf=vf)

    def imagine(self, s0, h0, actions, latents=False, frames=False):
        """agent_lib.Agent.imagine on the GPU: latent-dynamics rollouts from s0 [n, feat], h0 [n], actions [n, H, 3]."""
        s0 = np.ascontiguousarray(s0, np.float32)
        h0 = np.ascontiguousarray(h0, np.float32)
        act = np.ascontiguousarray(actions, np.float32)
        n, H = act.shape[:2]
        c = self.config
        r = c["pred_img"] // 2
        out = dict(hunger=np.empty((n, H), np.float32))
        if latents:
            out["latents"] = np.empty((n, H, c["feat"]), np.float32)
        if frames:
            out["frames"] = np.empty((n, H, r, r, 3), np.float32)
        opt = lambda a: None if a is None else _p(a, C.c_float)   # noqa: E731
        _check(lib().vmc_imagine(self.handle, n, H, _p(s0, C.c_float), _p(h0, C.c_float), _p(act, C.c_float),
                                 _p(out["hunger"], C.c_float), opt(out.get("latents")), opt(out.get("frames"))),
               "imagine")
        return out

    def decode(self, latents):
        """agent_lib.Agent.decode on the GPU: coarse frames [n, r, r, 3] from latents [n, feat]."""
        s = np.ascontiguousarray(latents, np.float32)
        r = self.config["pred_img"] // 2
        out = np.empty((s.shape[0], r, r, 3), np.float32)
        _check(lib().vmc_decode(self.handle, s.shape[0], _p(s, C.c_float), _p(out, C.c_float)), "decode")
        return out

    def forward(self, images, drives, prev_action, prev_reward, ep_start=None, pred_actions=None):
        """agent_lib.Agent.forward on the GPU: S sequences of T <= ctx steps ([S, T, ...] inputs)."""
        img = np.ascontiguousarray(images, np.uint8)
        S, T = img.shape[:2]
        drv, pa = np.ascontiguousarray(drives, np.float32), np.ascontiguousarray(prev_action, np.float32)
        pr = np.ascontiguousarray(prev_reward, np.float32)
        es = None if ep_start is None else np.ascontiguousarray(ep_start, np.uint8)
        act = None if pred_actions is None else np.ascontiguousarray(pred_actions, np.float32)
        d, p = self.config["d_model"], self.config["pred_img"]
        out = dict(z=np.empty((S, T, d), np.float32), value=np.empty((S, T), np.float32),
                   mu=np.empty((S, T, 2), np.float32), click_p=np.empty((S, T), np.float32))
        if act is not None:
            out["pred_frames"] = np.empty((S, T, p, p, 3), np.float32)
            out["pred_drives"] = np.empty((S, T, 2), np.float32)
        opt = lambda a, ct: None if a is None else _p(a, ct)   # noqa: E731
        _check(lib().vmc_forward(self.handle, S, T, _p(img, C.c_uint8), _p(drv, C.c_float), _p(pa, C.c_float),
                                 _p(pr, C.c_float), opt(es, C.c_uint8), opt(act, C.c_float),
                                 _p(out["z"], C.c_float), _p(out["value"], C.c_float), _p(out["mu"], C.c_float),
                                 _p(out["click_p"], C.c_float), opt(out.get("pred_frames"), C.c_float),
                                 opt(out.get("pred_drives"), C.c_float)), "forward")
        return out

    def forward_uni(self, images, drives, actions, ep_start=None, values=True, move_probs=True, next_body=False, state=None,
                    writes=False):
        """agent_lib.Agent.forward_uni on the GPU (the universal model). Task 00104: state [S, T, V], the reads (None: blank);
        writes: also out["writes"] [S, T, V], the state each step writes."""
        img = np.ascontiguousarray(images, np.uint8)
        if state is not None:
            self.set_uni_state(np.asarray(state, np.float32).reshape(-1, self.V))
        S, T = img.shape[:2]
        c = self.config
        nt, V, K = agent_lib.uni_layout(c)["nt"], c["patch"] ** 2 * (1 if c.get("gray") else 3), c["bins"]
        drv, act = np.ascontiguousarray(drives, np.float32), np.ascontiguousarray(actions, np.float32)
        es = None if ep_start is None else np.ascontiguousarray(ep_start, np.uint8)
        out = {}
        if values:
            out["values"] = np.empty((S, T, nt, V), np.float32)
        if move_probs:
            out["move_probs"] = np.empty((S, T, 3, K), np.float32)
        if next_body:
            out["next_body"] = np.empty((S, T, 2 + int(self.config.get("body_label", 0))), np.float32)   # task 00109: + the label
        opt = lambda a, ct: None if a is None else _p(a, ct)   # noqa: E731
        _check(lib().vmc_forward_uni(self.handle, S, T, _p(img, C.c_uint8), _p(drv, C.c_float), _p(act, C.c_float),
                                     opt(es, C.c_uint8), opt(out.get("values"), C.c_float),
                                     opt(out.get("move_probs"), C.c_float), opt(out.get("next_body"), C.c_float)),
               "forward_uni")
        self.cand_S = S   # task 00127: the windows uni_candidates would reuse
        if writes:
            out["writes"] = self.uni_writes(S * T).reshape(S, T, self.V)
        return out

    # ---- task 00105: the flexible layer ----
    def fast_step(self, lam, k, ppo_cfg, use_grad=True):
        """F <- lam F - k lr clamp(g / sqrt(v_hat), -1, 1) on the gradients as they are (loss_and_grads of the newest window;
        use_grad=False: F only decays); the parameters, which hold S + F, change by F's change."""
        _check(lib().vmc_fast_step(self.handle, float(lam), float(k), C.byref(self._pc(ppo_cfg)), int(use_grad)), "fast_step")

    def newest_fast(self, ro, lam, k, ppo_cfg, inputs=None):
        """Task 00105: the gradient of the newest window's loss alone (ro: a rollout of that one window), then the fast step on
        it, without waiting for the GPU. inputs (task 00143): (frames, bodies) [1, T, ...] as the universal model's token
        inputs instead of the rollout's (set_uni_inputs): what a life that is given other frames than the real ones (black,
        its own output) gave the newest window; the rollout's frames stay the targets."""
        self.set_batch(*ro.batch())
        if inputs is not None:
            self.set_uni_inputs(*inputs)
        pc = C.byref(self._pc(ppo_cfg))
        _check(lib().vmc_loss_and_grads(self.handle, pc), "loss_and_grads")
        _check(lib().vmc_fast_step(self.handle, float(lam), float(k), pc, 1), "fast_step")

    def fast(self, which=0):
        """F (which 0; zeros before the first step) or Adam's second moment v (1), [n_params]."""
        out = np.empty(self.n_params, np.float32)
        _check(lib().vmc_fast_get(self.handle, int(which), _p(out, C.c_float)), "fast_get")
        return out

    # ---- task 00104: the state ----
    def set_uni_state(self, st):
        """The reads [n, V] of the next pass (forward_uni, an update, or a ring step)."""
        a = np.ascontiguousarray(st, np.float32)
        self._st = a
        _check(lib().vmc_set_uni_state(self.handle, a.shape[0], _p(a, C.c_float)), "set_uni_state")

    def uni_writes(self, n):
        """The writes' expected values [n, V] of the last forward pass or ring step."""
        out = np.empty((n, self.V), np.float32)
        _check(lib().vmc_uni_writes(self.handle, n, _p(out, C.c_float)), "uni_writes")
        return out

    def update_pairs(self, ro1, ro2, reads1, ppo_cfg, grad=True, stats=True, apply=True):
        """One update on pairs of consecutive windows (task 00104): ro1 the first windows, ro2 the next ones (each
        [ctx, S] rollouts), reads1 [S, ctx, V] the first windows' reads (stored while acting). The first windows' writes
        are computed (a forward pass), and the next windows read them: step k of a next window reads step k of its first.
        The loss is the mean over both windows' tokens. grad (online.state_grad): the next windows' loss also trains the
        first windows through those writes (the gradient at the reads, carried to the writes' expected values); else the
        writes are read as given. Then one clip and AdamW step (apply=False: none, the gradients stay for grads()).
        Returns the stats of both passes."""
        b1 = ro1.batch()
        S, T, V = b1[0].shape[0], b1[0].shape[1], self.V
        r1 = np.ascontiguousarray(reads1, np.float32).reshape(S * T, V)
        w1 = self.forward_uni(b1[0], b1[1], b1[5], b1[4], values=False, move_probs=False, state=r1, writes=True)["writes"]
        pc = C.byref(self._pc(ppo_cfg))
        self.set_batch(*ro2.batch())
        self.set_uni_state(w1.reshape(S * T, V))
        _check(lib().vmc_set_uni_train(self.handle, 0.5, 0, int(grad)), "set_uni_train")
        _check(lib().vmc_loss_and_grads(self.handle, pc), "loss_and_grads")
        if grad:
            rg = np.empty((S * T, V), np.float32)
            _check(lib().vmc_uni_read_grads(self.handle, S * T, _p(rg, C.c_float)), "uni_read_grads")
        self.set_batch(*b1)
        self.set_uni_state(r1)
        if grad:
            self._cg = rg
            _check(lib().vmc_set_uni_carry(self.handle, S * T, _p(rg, C.c_float)), "set_uni_carry")
        _check(lib().vmc_set_uni_train(self.handle, 0.5, 1, 0), "set_uni_train")
        _check(lib().vmc_loss_and_grads(self.handle, pc), "loss_and_grads")
        if apply:
            _check(lib().vmc_apply_update(self.handle, pc), "apply_update")
        return self.stats() if stats else None

    def forward_uni_step(self, images, drives, actions, ep_start, t, mode=False, delta=None):
        """forward_uni's values of step t only, values_t [S, ntok, V], and next_body [S, T, 2] (task 00029). mode: 0
        (False) each value's expectation, 1 (True) its most probable bin's centre, 2 ("pair", task 00038) the most
        probable bin and its more probable neighbour, weighted by their probabilities. delta (task 00144): offsets
        [S, T, ntok, d] of the tokens' input vectors (set_uni_delta)."""
        img = np.ascontiguousarray(images, np.uint8)
        S, T = img.shape[:2]
        if delta is not None:
            if np.shape(delta)[:2] != (S, T):
                raise ValueError("forward_uni_step: the offsets are for [%d, %d] steps" % (S, T))
            self.set_uni_delta(delta)
        c = self.config
        nt, V = agent_lib.uni_layout(c)["nt"], c["patch"] ** 2 * (1 if c.get("gray") else 3)
        vt, nb = np.empty((S, nt, V), np.float32), np.empty((S, T, 2 + int(c.get("body_label", 0))), np.float32)
        es = None if ep_start is None else np.ascontiguousarray(ep_start, np.uint8)
        _check(lib().vmc_forward_uni_step(self.handle, S, T, _p(img, C.c_uint8),
                                          _p(np.ascontiguousarray(drives, np.float32), C.c_float),
                                          _p(np.ascontiguousarray(actions, np.float32), C.c_float),
                                          None if es is None else _p(es, C.c_uint8), t, int(mode), _p(vt, C.c_float),
                                          _p(nb, C.c_float)), "forward_uni_step")
        self.cand_S = S   # task 00127: these windows replace the policy pass's
        return dict(values_t=vt, next_body=nb)

    def forward_uni_draw(self, images, drives, actions, ep_start, t, u, temp=1.0, peak=False):
        """As forward_uni_step, with step t's values drawn (task 00138): every value picks one of the humps of its
        predicted chances by the dice u [S, ntok, V] in [0, 1) and takes the sharp value at that hump's peak (pair's at
        the most probable bin). A hump's weight is its chance, the sum of its bins' (peak False), or its tallest bin's
        (peak True: how pair ranks values), raised to 1 / temp (temp <= 0: the heaviest hump; with peak that is pair).
        A value with one hump is pair's, whatever the dice. The next bodies are the expected ones."""
        if not hasattr(lib(), "vmc_forward_uni_draw"):
            raise RuntimeError("libvmcuda.so has no vmc_forward_uni_draw: build it again (make libvmcuda.so)")
        img = np.ascontiguousarray(images, np.uint8)
        S, T = img.shape[:2]
        c = self.config
        nt, V = agent_lib.uni_layout(c)["nt"], c["patch"] ** 2 * (1 if c.get("gray") else 3)
        dice = np.ascontiguousarray(u, np.float32)
        if dice.shape != (S, nt, V) or not ((dice >= 0).all() and (dice < 1).all()):
            raise ValueError("forward_uni_draw: the dice must be [%d, %d, %d] numbers in [0, 1)" % (S, nt, V))
        vt, nb = np.empty((S, nt, V), np.float32), np.empty((S, T, 2 + int(c.get("body_label", 0))), np.float32)
        es = None if ep_start is None else np.ascontiguousarray(ep_start, np.uint8)
        _check(lib().vmc_forward_uni_draw(self.handle, S, T, _p(img, C.c_uint8),
                                          _p(np.ascontiguousarray(drives, np.float32), C.c_float),
                                          _p(np.ascontiguousarray(actions, np.float32), C.c_float),
                                          None if es is None else _p(es, C.c_uint8), t, float(temp), int(bool(peak)),
                                          _p(dice, C.c_float), _p(vt, C.c_float), _p(nb, C.c_float)), "forward_uni_draw")
        self.cand_S = S
        return dict(values_t=vt, next_body=nb)

    @property
    def uni_candidates(self):
        """The instinct's candidates, right after forward_uni of S windows: cand [S, Mc, 3] -> predicted next hunger
        [S, Mc] (only the move token is computed; the forward pass's keys and values are reused). Absent (an
        AttributeError) with an older libvmcuda.so, so callers fall back to full passes. Task 00127: refused when S is not
        the last forward_uni, forward_uni_step or uni_ring_step's (the C side writes that many rows: a heap overrun)."""
        if not hasattr(lib(), "vmc_uni_candidates"):
            raise AttributeError("uni_candidates")

        def run(cand):
            c = np.ascontiguousarray(cand, np.float32)
            if getattr(self, "cand_S", None) is not None and c.shape[0] != self.cand_S:   # task 00127: C writes cand_S rows
                raise ValueError("uni_candidates: %d windows given, the last forward pass had %d (a lookahead's pass in between?)"
                                 % (c.shape[0], self.cand_S))
            out = np.empty(c.shape[:2], np.float32)
            _check(lib().vmc_uni_candidates(self.handle, c.shape[1], _p(c, C.c_float), _p(out, C.c_float)),
                   "uni_candidates")
            return out
        return run

    def uni_ring_reset(self, N):
        """The ring (task 00062, model.age_key) for N bodies, empty. With the state (task 00104): every write blank."""
        _check(lib().vmc_uni_ring_reset(self.handle, N), "uni_ring_reset")
        if self.state:
            self.st_q, self.st_i, self.last_read = np.full((self.ctx, N, self.V), 0.5, np.float32), 0, None

    def uni_ring_step(self, images, drives, ep_start=None):
        """One new step [N, ...] of every body: only its tokens are computed. Move probabilities [N, 3, bins], as the
        last step of forward_uni's move_probs; uni_candidates then reads the ring."""
        img = np.ascontiguousarray(images, np.uint8)
        drv = np.ascontiguousarray(drives, np.float32)
        es = None if ep_start is None else np.ascontiguousarray(ep_start, np.uint8)
        out = np.empty((img.shape[0], 3, self.config["bins"]), np.float32)
        if self.state:   # task 00104: this step reads the state written ctx ticks ago (an episode start: blank)
            if es is not None and es.any():
                self.st_q[:, es.astype(bool)] = 0.5
            if self.state_blank:
                read = np.full_like(self.st_q[0], 0.5)
            elif self.state_shuffle:
                read = np.roll(self.st_q[self.st_i], 1, axis=0)
            else:
                read = self.st_q[self.st_i].copy()
            self.set_uni_state(read)
        _check(lib().vmc_uni_ring_step(self.handle, _p(img, C.c_uint8), _p(drv, C.c_float),
                                       None if es is None else _p(es, C.c_uint8), _p(out, C.c_float)), "uni_ring_step")
        self.cand_S = img.shape[0]
        if self.state:
            self.st_q[self.st_i] = self.uni_writes(img.shape[0])
            self.st_i = (self.st_i + 1) % self.ctx
            self.last_read = read
        return out

    def uni_ring_move(self, moves):
        """The move made [N, 3] goes into the ring, after uni_ring_step."""
        m = np.ascontiguousarray(moves, np.float32)
        _check(lib().vmc_uni_ring_move(self.handle, _p(m, C.c_float)), "uni_ring_move")

    def uni_ring_skip(self, n):
        """Task 00089: n ticks this model missed; their slots stay unseen, nothing is computed."""
        if self.state:
            raise ValueError("model.state runs without outages (task 00104)")
        _check(lib().vmc_uni_ring_skip(self.handle, int(n)), "uni_ring_skip")

    def uni_token_ce(self, S0):
        """The universal model's last update: each token's cross-entropy at the last step of the batch's first S0
        sequences [S0, ntok] (token k's prediction of token k + 1; the move token's of the next body)."""
        c = self.config
        out = np.empty((S0, agent_lib.uni_layout(c)["nt"]), np.float32)
        _check(lib().vmc_uni_token_ce(self.handle, S0, _p(out, C.c_float)), "uni_token_ce")
        return out

    def stats(self):
        st = VMCStats()
        _check(lib().vmc_stats(self.handle, C.byref(st)), "stats")
        return {n: getattr(st, n) for n, _ in VMCStats._fields_}

    def params(self):
        out = np.empty(self.n_params, np.float32)
        _check(lib().vmc_params(self.handle, _p(out, C.c_float)), "params")
        return out

    def grads(self):
        out = np.empty(self.n_params, np.float32)
        _check(lib().vmc_grads(self.handle, _p(out, C.c_float)), "grads")
        return out

    def set_params(self, params):
        p = np.ascontiguousarray(params, np.float32)
        _check(lib().vmc_set_params(self.handle, _p(p, C.c_float)), "set_params")

    def sync(self):
        _check(lib().vmc_sync(self.handle), "sync")

    def close(self):
        if self.handle:
            lib().vmc_free(self.handle)
            self.handle = None

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass
