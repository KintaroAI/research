"""Task 00236. Vary channels per latent location. Share the vm-00219 training recipe."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

import printed_train as P


WIDTHS = (16, 32, 64, 128)
END, REFERENCE = 40000, 64


def model(width, device):
    if width not in WIDTHS:
        raise ValueError("Unregistered representation width")
    torch.manual_seed(P.SEED)
    net = P.L.Model(dict(P.MODEL, code=width))
    del net.predictor
    return net.to(device)


def load(vision, out, width, tick=END, device="cpu"):
    if tick != END:
        raise ValueError("Use the final checkpoint")
    if width == REFERENCE:
        return P.load(vision, tick, device)
    net = model(width, "cpu")
    data = torch.load(out / f"W{width}" / f"vision_{tick}.pt", map_location="cpu", weights_only=True)
    state = data.pop("state")
    if data != dict(tick=tick, seed=P.SEED, model=net.cfg, cell=P.CELL, domains=P.DOMAINS):
        raise ValueError("Mismatched visual training metadata")
    net.load_state_dict(state)
    if not all(torch.isfinite(p).all() for p in net.parameters()):
        raise ValueError("Nonfinite vision weights")
    return net.to(device).eval().requires_grad_(False)


def inputs(vision, cache):
    """Verify both the source frames and the complete ordered draw schedule."""
    source = json.loads((vision / "vision.json").read_text())
    starts = np.load(vision / "starts.npy", allow_pickle=False)
    np.testing.assert_array_equal(starts, P.draws(), strict=True)
    data = np.stack([np.load(cache / f"{d}.npy", allow_pickle=False) for d in P.DOMAINS])
    if data.shape != (3, P.LENGTH, 64, 64) or data.dtype != np.uint8:
        raise ValueError("Expected three matched grayscale tapes")
    hashes = {d: P.digest(x) for d, x in zip(P.DOMAINS, data, strict=True)}
    if (hashes != P.HASHES or hashes != source["frames"] or P.digest(starts) != source["starts"]
            or source["seed"] != P.SEED or source["cell"] != P.CELL):
        raise ValueError("Changed visual training inputs")
    return data, starts, hashes


def train(vision, cache, out, width):
    """At 64 channels check the first thousand steps and use the original final weights."""
    data, starts, hashes = inputs(vision, cache)
    net = model(width, "cuda")
    trainer = P.Training(net, True)
    record = dict(seed=P.SEED, domains=P.DOMAINS, cell=P.CELL, model=net.cfg)
    folder = out / f"W{width}"
    if width != REFERENCE:
        folder.mkdir(parents=True, exist_ok=False)
        info = dict(**record, saves=[END], frames=hashes, starts=P.digest(starts),
                    parameters=P.L.n_params(net), torch=torch.__version__, cuda=torch.version.cuda,
                    gpu=torch.cuda.get_device_name())
        (folder / "vision.json").write_text(json.dumps(info, indent=2))
        np.save(folder / "starts.npy", starts, allow_pickle=False)
    positions = torch.from_numpy(starts + P.LENGTH*np.arange(3)[None, :, None]).cuda()
    bank = torch.from_numpy(data.reshape(-1, 64, 64)).cuda()
    offsets = torch.arange(P.CLIP, device="cuda")
    count = 1000 if width == REFERENCE else END
    costs = torch.empty(count, 3, device="cuda")
    begin = time.monotonic()
    for i in range(count):
        if i == 30000:
            trainer.decay()
        clips = bank.index_select(0, (positions[i].view(-1, 1)+offsets).flatten())
        costs[i].copy_(trainer.step(clips.view_as(trainer.buffer)))
        if (i+1) % 1000 == 0:
            mean = costs[i-999:i+1].mean(0).cpu().numpy()
            if not np.isfinite(mean).all():
                raise ValueError("Nonfinite update")
            print(width, i+1, mean, round(time.monotonic()-begin, 2), "seconds", flush=True)
    if any(trainer.opt.state[p]["step"].item() != count for p in net.parameters()):
        raise ValueError("Missing private update")
    if width == REFERENCE:
        prior = np.load(vision / "losses.npy", allow_pickle=False)
        np.testing.assert_array_equal(prior[:count], costs.cpu().numpy(), strict=True)
        print("Matched 1,000 updates of all three reference losses exactly")
        return
    state = {k: v.cpu() for k, v in net.state_dict().items()}
    np.save(folder / "losses.npy", costs.cpu().numpy(), allow_pickle=False)
    tmp = folder / "vision.tmp"
    torch.save(dict(**record, tick=END, state=state), tmp)
    tmp.replace(folder / f"vision_{END}.pt")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("vision", "out", "cache"):
        cli.add_argument("--"+key, type=Path, required=True)
    cli.add_argument("--width", type=int, choices=WIDTHS, required=True)
    args = cli.parse_args()
    torch.use_deterministic_algorithms(True)
    with torch.cuda.stream(torch.cuda.Stream()):
        train(**vars(args))
