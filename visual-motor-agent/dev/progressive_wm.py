"""Task 00179. Increase the frequency of training on predicted feedback.

Each update is exactly one of the two training procedures already in latent_wm.
The schedule also checkpoints the online world, replay and optimizers, allowing
a continuation in a fresh directory with --resume OLD/state_00060000.pt.
"""
import os
from pathlib import Path

import numpy as np
import torch

import clip_train as C
import latent_wm as L


def use_feedback(mode, tick, span):
    if mode == "always":
        return True
    if mode != "ramp" or span < 1:
        raise ValueError("Choose a valid curriculum and positive length")
    j = tick - span
    if j <= 0:
        return False
    if j >= span:
        return True
    # Deterministic allocation with the same cumulative count as rounding down
    # the integral of j/span at the end of each tick.
    return j * (j + 1) // (2 * span) > (j - 1) * j // (2 * span)


class Model(L.Model):
    def __init__(self, cfg):
        if (cfg.get("curriculum") not in ("always", "ramp") or not cfg.get("joint")
                or cfg.get("two_blocks") or cfg.get("span", 0) < 1):
            raise ValueError("The curriculum selects its own one- and two-block joint updates")
        super().__init__(cfg)


class Schedule:
    """All mutable online state belongs to training. Forecast inputs remain pixels alone."""

    def __init__(self, resume=None):
        self.resume = resume

    def begin(self, out, info, model, opt_ae, opt_p, world, rng, mem, log_every):
        self.out, self.model = Path(out), model
        self.optimizers = opt_ae, opt_p
        self.world, self.rng, self.mem = world, rng, mem
        self.cfg = model.cfg
        self.identity = dict(seed=info["seed"], env=info["config"]["env"], model=model.cfg)
        self.span = self.cfg["span"]
        if self.span % log_every or len(mem) % log_every:
            raise ValueError("State saves must coincide with a complete logging interval")
        self.draws = np.full((len(mem), self.cfg["batch"]), -1, dtype=np.int64)
        if not self.resume:
            return 0, None
        state = torch.load(self.resume, weights_only=True, map_location="cpu")
        if state["identity"] != self.identity:
            raise ValueError("Resume requires the same seed, world and model")
        t = state["tick"]
        if not 0 < t < len(mem) or t % log_every or state["frames"].shape != mem[:t].shape:
            raise ValueError("The state must end at a logging boundary before the new final tick")
        model.load_state_dict(state["weights"])
        for opt, saved in zip(self.optimizers, state["optimizers"], strict=True):
            opt.load_state_dict(saved)
        world.set_state({k: v.numpy() if torch.is_tensor(v) else v for k, v in state["world"].items()})
        rng.bit_generator.state = state["rng"]
        mem[:t].copy_(state["frames"])
        self.draws[:t] = state["draws"].numpy()
        torch.set_rng_state(state["cpu_rng"])
        if mem.is_cuda:
            if state["gpu_rng"] is None:
                raise ValueError("Cannot restore a CPU run's random stream on a GPU")
            torch.cuda.set_rng_state(state["gpu_rng"], mem.device)
        self.window(t)
        return t, mem[:t].sum(0, dtype=torch.float64)

    def window(self, tick):
        m = self.model
        m.two_blocks = int(use_feedback(self.cfg["curriculum"], tick, self.span))
        m.train_window = self.cfg["window"] + m.two_blocks * m.block
        return m.train_window

    def record(self, tick, starts):
        self.draws[tick - 1] = starts

    def checkpoint(self, tick):
        if tick % self.span and tick != len(self.mem):
            return
        path = self.out / f"state_{tick:08d}.pt"
        if path.exists():
            raise FileExistsError(path)
        world = {k: torch.from_numpy(v) if isinstance(v, np.ndarray) else v
                 for k, v in self.world.get_state().items()}
        payload = dict(identity=self.identity, tick=tick, world=world, rng=self.rng.bit_generator.state,
                       weights=self.model.state_dict(), optimizers=[o.state_dict() for o in self.optimizers],
                       frames=self.mem[:tick].cpu().clone(), draws=torch.from_numpy(self.draws[:tick].copy()),
                       cpu_rng=torch.get_rng_state(),
                       gpu_rng=torch.cuda.get_rng_state(self.mem.device) if self.mem.is_cuda else None)
        temp = path.with_suffix(".partial")
        torch.save(payload, temp)
        os.replace(temp, path)


def life(config, seed, out, *, curriculum, span=60000, resume=None, **options):
    if Path(out).exists() and any(Path(out).iterdir()):
        raise FileExistsError("Use an empty directory for training or resumption")
    return L.life(config, seed, out, model_factory=Model, schedule=Schedule(resume),
                  span=span, curriculum=curriculum, **options)


def load(path, device="cpu"):
    return C.load(Model, path, device)


class Latent(C.Latent):
    model_type = Model


if __name__ == "__main__":
    life(**C.life_args(__doc__, curriculum=dict(choices=("ramp", "always"), required=True),
                       span=dict(type=int, default=60000), resume=dict(type=Path)))
