"""Task 00237. Rebuild the exact shared-vision trajectory, then train for 40k more updates."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

import printed_train as P


SAVES = (40000, 50000, 60000, 70000, 80000)


def draws():
    """Continue the original stream of clip starts without resetting the generator at 40k."""
    candidates = np.arange(P.LENGTH).reshape(-1, P.EPISODE)[:, :P.EPISODE-P.CLIP+1].ravel()
    rng = np.random.default_rng([P.SEED, 234])
    starts = rng.choice(candidates, size=(SAVES[-1], len(P.DOMAINS), P.BATCH))
    np.testing.assert_array_equal(starts[:SAVES[0]], P.draws(), strict=True)
    return starts


def metadata(net):
    return dict(seed=P.SEED, domains=P.DOMAINS, cell=P.CELL, model=net.cfg)


def load(out, tick, device="cpu"):
    if tick not in SAVES:
        raise ValueError("Unexpected visual checkpoint")
    model = P.vision("cpu")
    obj = torch.load(out / f"vision_{tick}.pt", map_location="cpu", weights_only=True)
    state = obj.pop("state")
    if obj != dict(**metadata(model), tick=tick):
        raise ValueError("Wrong visual checkpoint metadata")
    model.load_state_dict(state)
    if not all(torch.isfinite(p).all() for p in model.parameters()):
        raise ValueError("Nonfinite visual checkpoint")
    return model.eval().to(device).requires_grad_(False)


def match(model, vision, tick, costs, prior):
    """Reject any changed weight, buffer or training loss on the original trajectory."""
    expected = torch.load(vision / f"vision_{tick}.pt", map_location="cpu", weights_only=True)
    state = expected.pop("state")
    if expected != dict(**metadata(model), tick=tick):
        raise ValueError("Wrong reference metadata")
    actual = model.state_dict()
    if actual.keys() != state.keys():
        raise ValueError("Wrong parameter names")
    for key, ref in state.items():
        torch.testing.assert_close(actual[key].cpu(), ref, atol=0, rtol=0)
    np.testing.assert_array_equal(costs[:tick].cpu().numpy(), prior[:tick], strict=True)
    print("Matched all parameters and losses through", tick, flush=True)


def save(out, model, tick, trainer):
    if any(trainer.opt.state[p]["step"].item() != tick for p in model.parameters()):
        raise ValueError("Missing AdamW step")
    if trainer.opt.param_groups[0]["lr"] != .0001:
        raise ValueError("Wrong continuation rate")
    state = {k: v.cpu() for k, v in model.state_dict().items()}
    if any(not torch.isfinite(v).all() for v in state.values()):
        raise ValueError("Nonfinite visual checkpoint")
    tmp = out / "vision.tmp"
    torch.save(dict(**metadata(model), tick=tick, state=state), tmp)
    tmp.replace(out / f"vision_{tick}.pt")


def train(out, cache, vision):
    out.mkdir(parents=True, exist_ok=True)
    starts = draws()
    prior = np.load(vision / "losses.npy", allow_pickle=False)
    if prior.shape != (SAVES[0], 3) or prior.dtype != np.float32 or not np.isfinite(prior).all():
        raise ValueError("Wrong original training trace")
    np.testing.assert_array_equal(starts[:SAVES[0]], np.load(vision / "starts.npy", allow_pickle=False),
                                  strict=True)
    data = np.stack([np.load(cache / f"{d}.npy", allow_pickle=False) for d in P.DOMAINS])
    if data.shape != (3, P.LENGTH, 64, 64) or data.dtype != np.uint8:
        raise ValueError("Expected three grayscale tapes")
    hashes = {d: P.digest(x) for d, x in zip(P.DOMAINS, data, strict=True)}
    if hashes != P.HASHES:
        raise ValueError("Training inputs differ from vm-00219")
    model = P.vision("cuda")
    trainer = P.Training(model, True)
    ref = vision / "vision_40000.pt"
    info = dict(**metadata(model), saves=SAVES, frames=hashes, starts=P.digest(starts),
                parameters=P.L.n_params(model), torch=torch.__version__, cuda=torch.version.cuda,
                gpu=torch.cuda.get_device_name(), source_sha256=hashlib.sha256(ref.read_bytes()).hexdigest(),
                rates=[[1, 30000, .0003], [30001, SAVES[-1], .0001]])
    with (out / "vision.json").open("x") as f:
        json.dump(info, f, indent=2)
    np.save(out / "starts.npy", starts, allow_pickle=False)
    positions = torch.from_numpy(starts + P.LENGTH*np.arange(3)[None, :, None]).cuda()
    bank = torch.from_numpy(data.reshape(-1, 64, 64)).cuda()
    offsets = torch.arange(P.CLIP, device="cuda")
    losses = torch.empty(SAVES[-1], 3, device="cuda")
    begin = time.monotonic()
    for i in range(SAVES[-1]):
        if i == 30000:
            trainer.decay()
        clips = bank.index_select(0, (positions[i].view(-1, 1)+offsets).flatten())
        losses[i].copy_(trainer.step(clips.view_as(trainer.buffer)))
        tick = i+1
        if tick % 1000 == 0:
            recent = losses[tick-1000:tick].mean(0).cpu().numpy()
            if not np.isfinite(recent).all():
                raise ValueError("Nonfinite training loss")
            print(tick, recent, round(time.monotonic()-begin, 2), "seconds", flush=True)
        if tick in P.SAVES:
            match(model, vision, tick, losses, prior)
        if tick in SAVES:
            save(out, model, tick, trainer)
    np.save(out / "losses.npy", losses.cpu().numpy(), allow_pickle=False)
    tmp = out / "optimizer.tmp"
    torch.save(trainer.opt.state_dict(), tmp)
    tmp.replace(out / f"optimizers_{SAVES[-1]}.pt")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("out", "vision", "cache"):
        parser.add_argument("--"+key, type=Path, required=True)
    torch.use_deterministic_algorithms(True)
    with torch.cuda.stream(torch.cuda.Stream()):
        train(**vars(parser.parse_args()))
