"""Tasks 00239 and 00240. A single fresh predictor per text display rate, without replay."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

from correction_model import check_base
from folio_data import ARMS, EPISODE, OFFSET, SAVES, WIDTH, episodes, exam
import held_data
import latent_wm as L
import shared_vision as V
import twenty_model as M

SEED, VALID = 1, EPISODE-31
FORMATS = (*ARMS, held_data.ARM)


def stream(arm, corpus):
    return held_data.episodes(corpus) if arm == held_data.ARM else episodes(arm, corpus)


def initial(vision, device):
    codec = V.load(device, folder=vision)
    # Match the first fresh predictor from the four-Transformer pilot.
    with torch.random.fork_rng(devices=[]):
        torch.set_rng_state(torch.Generator().manual_seed(23300+SEED).get_state())
        predictor = L.Model(codec.cfg).predictor.to(device).eval().requires_grad_(False)
    return codec, predictor


def metadata(arm, tick):
    if tick not in SAVES or arm not in FORMATS:
        raise ValueError("Unexpected display rate or checkpoint")
    return dict(arm=arm, seed=SEED, tick=tick, updates=tick//EPISODE*VALID, base_sha256=V.SHA256)


def restore(out, arm, tick, vision, device):
    meta = metadata(arm, tick)
    saved = torch.load(Path(out)/arm/f"{tick}.pt", map_location="cpu", weights_only=True)
    codec, predictor = initial(vision, device)
    weights, moments = saved.pop("weights"), saved.pop("moments")
    prefix = saved.pop("input_sha256")
    if (saved != meta or len(prefix) != 64 or weights.shape != (L.n_params(predictor),)
            or moments.shape != (2, len(weights)) or weights.dtype != torch.float32
            or moments.dtype != weights.dtype or not torch.isfinite(weights).all()
            or not torch.isfinite(moments).all() or (moments[1] < 0).any()):
        raise ValueError("Wrong snapshot")
    M.bind(weights.to(device), predictor.parameters())
    return codec, predictor


def parity(arm, vision, corpus):
    """Check the CUDA graph and flat AdamW against an ordinary per-parameter optimizer."""
    codec, predictor = initial(vision, "cuda")
    trainer = M.Trainer(codec, predictor, None)
    direct = copy.deepcopy(predictor).requires_grad_(True)
    optimizer = torch.optim.AdamW(direct.parameters(), lr=3e-5, weight_decay=0.,
                                  fused=True, capturable=True)
    video = torch.from_numpy(next(stream(arm, corpus))).cuda()
    for i in range(32):
        window = video[None, i:i+32]
        actual = trainer.step(window)
        z = codec.codes(window[:, :24])
        future = z[:, -1:]+direct.ahead_block(z)
        code = (future-codec.codes(window[:, 24:])).square().mean()
        pixel = (codec.paint(future)-window[:, 24:].float()/255.).square().mean()
        torch.testing.assert_close(actual[2:4], torch.stack((code, pixel)).detach(), atol=0, rtol=0)
        (code+pixel).backward()
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
    rows = trainer.bank.rows[0]
    torch.testing.assert_close(rows[0], M.flat(direct.parameters()), atol=0, rtol=0)
    for j, key in enumerate(("exp_avg", "exp_avg_sq"), 1):
        ref = M.flat(optimizer.state[p][key] for p in direct.parameters())
        torch.testing.assert_close(rows[j], ref, atol=0, rtol=0)
    if trainer.bank.steps.item() != 32 or any(optimizer.state[p]["step"] != 32 for p in direct.parameters()):
        raise ValueError("Optimizer clock mismatch")
    print("Matched 32 independent updates including losses, weights, clocks and moments", arm, flush=True)


def train(out, arm, vision, corpus):
    folder = out/arm
    folder.mkdir(parents=True, exist_ok=True)
    codec, predictor = initial(vision, "cuda")
    original = {k: v.cpu() for k, v in codec.state_dict().items()}
    trainer = M.Trainer(codec, predictor, None)
    inputs = hashlib.sha256()
    size = SAVES[-1]//EPISODE
    starts = np.arange(SAVES[-1])
    starts = starts[starts % EPISODE < VALID]
    losses = torch.empty((size*VALID, 2), device="cuda")
    hashes = np.empty((size, 32), np.uint8)
    weights = trainer.bank.rows[0, 0]
    init = hashlib.sha256(weights.cpu().numpy()).hexdigest()

    def save(tick):
        check_base(codec, original)
        meta = metadata(arm, tick)
        if trainer.count != meta["updates"] or trainer.bank.steps.item() != trainer.count:
            raise ValueError("Lost an update")
        if not torch.isfinite(trainer.bank.rows).all() or not torch.isfinite(losses[:trainer.count]).all():
            raise ValueError("Non-finite run")
        with (folder/f"{tick}.pt").open("xb") as f:
            torch.save(dict(**meta, input_sha256=inputs.hexdigest(), weights=weights.cpu(),
                            moments=trainer.bank.rows[0, 1:].cpu()), f)

    save(0)
    start = time.monotonic()
    for episode, frames in enumerate(stream(arm, corpus)):
        inputs.update(frames)
        hashes[episode] = np.frombuffer(hashlib.sha256(frames).digest(), np.uint8)
        video = torch.from_numpy(frames).cuda()
        for j in range(VALID):
            i = trainer.count
            losses[i].copy_(trainer.step(video[None, j:j+32])[2:4])
        tick = (episode+1)*EPISODE
        if tick in SAVES:
            save(tick)
        if tick % 1000 == 0:
            torch.cuda.synchronize()
            print(arm, tick, trainer.count, round(time.monotonic()-start, 2), "seconds", flush=True)
    if trainer.count != len(starts):
        raise ValueError("Incomplete training")
    np.savez(folder/"training.npz", starts=starts, losses=losses.cpu().numpy(), sha256=hashes)
    # The registration hash is computed after the final training update.
    held = arm == held_data.ARM
    history = (held_data.exam(corpus) if held else exam(arm, corpus))["history"]
    info = dict(arm=arm, seed=SEED, width=16 if held else WIDTH[arm], offset=OFFSET, frames=SAVES[-1],
                base_sha256=V.SHA256, initial_sha256=init, history_sha256=hashlib.sha256(history).hexdigest(),
                lr=M.LR, model=codec.cfg, parameters=weights.numel(), saves=SAVES,
                device=torch.cuda.get_device_name(), torch=str(torch.__version__), cuda=torch.version.cuda)
    if held:
        info["hold"] = held_data.HOLD
    with (folder/"info.json").open("x") as f:
        json.dump(info, f, indent=2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("out", "vision", "corpus"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--arm", choices=FORMATS, required=True)
    parser.add_argument("--parity", action="store_true")
    args = parser.parse_args()
    torch.use_deterministic_algorithms(True)
    with torch.cuda.stream(torch.cuda.Stream()):
        if args.parity:
            parity(args.arm, args.vision, args.corpus)
        else:
            train(args.out, args.arm, args.vision, args.corpus)
