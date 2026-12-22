"""Small rehearsal trials from a common fork, with conditional confirmation."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

import cross_scores
import joint_scores
import recovery_eval as E
import revisit_train as R
from revisit_train import T, data, check_base, shared_vision

CHECKS = (0, 500, 3000, 6000, 12000, 24000)
CONFIRM = 48000
STRIDES = (16, 8, 4, 2, 1)
LR = 7.5e-6


def old_ids(stride):
    """Preserve the vm-00253 draw even if we need more than 12 episodes."""
    if stride not in STRIDES:
        raise ValueError("Unsupported replay interval")
    remaining = sorted(set(range(960)) - {n//2 for n in R.OLD_A})
    extra = np.random.default_rng(275).choice(remaining, 84, replace=False)
    return (R.OLD_A + (2*extra).tolist())[:96//stride]


def steps(tick, stride):
    if tick % 500 or not 0 <= tick <= CONFIRM:
        raise ValueError("Expected a whole number of episodes")
    new = tick//500*469
    return new + (new+stride-1)//stride


@torch.inference_mode()
def histories(codec):
    inputs = {}
    for key in ("A", "D"):
        ids = data.exam(key)["history"].reshape(-1, 24, 16)
        inputs[key] = list(E.batches(codec, ids, True))
    inputs["Discs"] = list(E.batches(codec, E.cases()[0], False))
    return inputs


@torch.inference_mode()
def forecast(codec, predictor, weights, codes):
    # The optimizer owns separate execution slots. Bind only the evaluation copy.
    T.M.bind(weights, predictor.parameters())
    a, d = (E.decode(codec, predictor, codes[k]).reshape(7, 128, 8, 64, 64)
            for k in ("A", "D"))
    result = E.select(a, E.decode(codec, predictor, codes["Discs"]))
    result.update(D=d[:, :, 6].copy(), D_video=d[:, 0].copy())
    return result


def train(out, vision, discs, stride, lr, parity=False):
    ids = old_ids(stride)
    if not np.isfinite(lr) or lr <= 0:
        raise ValueError("Expected a positive learning rate")
    codec, predictor, trainer = T.setup("Pixels", vision, None)
    frozen = {k: x.cpu() for k, x in codec.state_dict().items()}
    source = R.restore("Gentle", trainer, discs, None)
    bank = trainer.bank
    for group in bank.opt.param_groups:
        group["lr"] = lr
    if parity:
        R.parity_check("Gentle", codec, predictor, trainer, data.frames("D", 0, None),
                       stride=stride, rate=lr)
        check_base(codec, frozen)
        return

    folder = out/"Run"
    folder.mkdir(parents=True, exist_ok=False)
    codes, targets = histories(codec), cross_scores.targets()
    digest = hashlib.sha256()
    prior = int(bank.steps.item())
    losses = bank.rows.new_empty((steps(CONFIRM, stride), 2))
    hashes, replay_hashes, saves, readings = [], [], [], {}
    clock = time.monotonic()

    def save(tick):
        check_base(codec, frozen)
        if (trainer.count != steps(tick, stride) or bank.steps.item() != prior+trainer.count
                or any(g["lr"] != lr for g in bank.opt.param_groups)):
            raise ValueError("Wrong optimizer clock or rate")
        if not bank.rows.isfinite().all() or not losses[:trainer.count].isfinite().all():
            raise ValueError("Nonfinite state")
        with (folder/f"{tick}.pt").open("xb") as f:
            torch.save(dict(mode="Pixels", seed=1, base_sha256=shared_vision.SHA256, tick=tick,
                            updates=prior+trainer.count, input_sha256=digest.hexdigest(),
                            weights=bank.rows[0, 0].cpu(), moments=bank.rows[0, 1:].cpu()), f)
        path = folder/f"{tick}.npz"
        E.record(path, forecast(codec, predictor, bank.rows[0, 0], codes), False)
        readings[str(tick)] = joint_scores.score(path, targets)
        saves.append(tick)
        print("D ticks", tick, "updates", trainer.count, "seconds", round(time.monotonic()-clock, 2),
              readings[str(tick)]["pct"], flush=True)

    def episode(rule, n, log):
        frames = data.frames(rule, n, None)
        if frames.dtype != np.uint8 or frames.shape != (500, 64, 64):
            raise ValueError("Bad training episode")
        log.append(np.frombuffer(hashlib.sha256(frames).digest(), np.uint8))
        if rule == "D":
            digest.update(frames)
        return torch.from_numpy(frames).cuda()

    save(0)
    for ep in range(CONFIRM//500):
        if ep % stride == 0:
            old = episode("A", ids[ep//stride], replay_hashes)
        batch = episode("D", ep, hashes)
        for window in R.windows(batch, ep, old, stride):
            row = trainer.step(window)
            losses[trainer.count-1].copy_(row[2:4])
        tick = 500*(ep+1)
        if tick in CHECKS or tick == CONFIRM:
            save(tick)
        if tick == CHECKS[-1] and not joint_scores.continue_trial(readings):
            print("No candidate by 24k, stopping before confirmation.", flush=True)
            break
    info = dict(seed=1, stride=stride, lr=lr, prior_updates=prior, mode="Pixels", source=source,
                base_sha256=shared_vision.SHA256, model=codec.cfg, saves=saves,
                replay_ids=ids[:len(replay_hashes)], device=torch.cuda.get_device_name(),
                torch=str(torch.__version__), cuda=torch.version.cuda)
    (folder/"info.json").write_text(json.dumps(info, indent=2)+"\n")
    np.savez(folder/"training.npz", losses=losses[:trainer.count].cpu().numpy(),
             sha256=np.stack(hashes), replay_sha256=np.stack(replay_hashes))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("out", "vision", "discs"):
        p.add_argument("--"+name, type=Path, required=True)
    p.add_argument("--stride", choices=STRIDES, type=int, required=True)
    p.add_argument("--lr", type=float, default=LR)
    p.add_argument("--parity", action="store_true")
    args = p.parse_args()
    data.check_grids()
    torch.use_deterministic_algorithms(True)
    with torch.cuda.stream(torch.cuda.Stream()):
        train(**vars(args))
