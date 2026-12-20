"""Task 00220. Restore two working halves and train an independent spare."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

import cadence as C
import cadence_tape as T
import fixed_mask as F
from recruit import restore, signature, stream, validate
import spare_model as M
import spare_plan as P


def import_pair(tr, source, frames, draws, seed, probe):
    """Keep the exact previous replay prefix and both optimizer histories."""
    info = json.loads((source / "info.json").read_text())
    if (info["seed"] != seed or info["start"] != "Long" or info["rule"] != "Known"
            or info["mask_sha256"] != F.MASK_HASH or info["config"]["model"] != tr.model.cfg
            or info["stream_sha256"] != T.digest(frames) or info["draws_sha256"] != T.digest(draws)):
        raise ValueError("Incompatible vm-00203 checkpoint")
    with np.load(source / "events.npz", allow_pickle=False) as events:
        np.testing.assert_array_equal(events["starts"], draws, strict=True)
        limits = P.thresholds(events["error"][-40000:, 0])
    tr.restore_pair(torch.load(source / "training.pt", map_location=tr.live.device,
                               weights_only=True), F.MASK_HASH)
    old = json.loads((source / "boundaries.jsonl").read_text().splitlines()[-1])
    new = signature(tr, P.BRANCH, probe)
    if (new["step"] != old["step"] or new["updates"] != old["updates"]
            or new["halves"][:2] != old["halves"] or new["forecasts"][:2] != old["forecasts"]
            or new["halves"][2]["step"] != 0):
        raise ValueError("Changing the number of paths changed a restored signature")
    return new, limits


def decisions(rule, labels, policy, raw, error, limits, tick):
    if rule == "Known":
        return labels, 0, False
    if rule != "Novel" or tick > P.WITHDRAW:
        return raw, 0, False
    surprise = error[0, 0] > limits[0] and error[0, 1] > limits[1]
    return policy.choose(raw, bool(surprise))


def train(tr, rule, seed, folder, frames, draws, before, limits, probe, log):
    start = P.BRANCH - T.WIDTH + 1
    origins = draws[start:]
    np.testing.assert_array_equal(origins[:, 0], np.arange(start, len(draws)))
    if np.any(origins < 0) or np.any(origins > origins[:, :1]):
        raise ValueError("Invalid replay prefix")
    device = tr.live.device
    windows = torch.from_numpy(frames).to(device).unfold(0, T.WIDTH, 1).movedim(-1, 1)
    indices = torch.from_numpy(origins).to(device)
    labels = P.labels(origins, seed, False) if rule == "Known" else None
    policy = P.Novelty() if rule == "Novel" else None
    choices = np.empty_like(origins, dtype=np.int8)
    actions = np.zeros(len(origins), dtype=np.uint8)
    opened = np.zeros(len(origins), dtype=bool)
    errors = torch.empty((*origins.shape, 3), device=device, dtype=torch.int64)
    begin = time.monotonic()
    left = 0
    for i in range(len(origins)):
        tick = i + P.BRANCH + 1
        batch = windows.index_select(0, indices[i])
        raw, error = tr.assign(batch)
        errors[i].copy_(error)
        if rule == "Novel" and tick <= P.WITHDRAW:
            observed = error.cpu().numpy()
            winner = observed.argmin(1).astype(np.int8)
        else:
            observed = None
            winner = raw.cpu().numpy() if labels is None else None
        choices[i], actions[i], opened[i] = decisions(
            rule, labels[i] if labels is not None else None, policy, winner, observed, limits, tick)
        tr.learn(batch, choices[i])
        if tick % P.BLOCK:
            continue
        after = signature(tr, tick, probe)
        validate(before, after, choices[left:i+1])
        if rule != "Known":
            natural = errors[left:i+1].argmin(2).cpu().numpy()
            natural[actions[left:i+1] == 1, 0] = 2
            np.testing.assert_array_equal(choices[left:i+1], natural)
        elapsed = time.monotonic() - begin
        print(json.dumps(dict(after, elapsed=elapsed)), file=log, flush=True)
        print(folder.name, tick, f"{(i+1)/elapsed:.2f} tps", "clocks",
              [h.clock for h in tr.halves], flush=True)
        if tick in P.CHECKPOINTS:
            tr.write(folder, tick, F.MASK_HASH)
        before, left = after, i+1
    saved = errors.cpu().numpy()
    surprise = (saved[:, 0, :2] > limits).all(1)
    np.savez_compressed(folder / "events.npz", starts=origins, choice=choices, error=saved,
                        action=actions, opportunity=opened, surprise=surprise)


def run_life(out, previous, tapes, run):
    rule, seed = P.SPECS[run]
    base = rule == "Base"
    folder = out / run
    if any(folder.iterdir()):
        raise FileExistsError("Use an empty output folder")
    frames, exposure = stream(tapes, seed, base)
    draws = T.draws(seed, len(frames))
    torch.manual_seed(220000+seed)
    model = C.L.Model(C.MODEL).cuda()
    bits, mask = F.load_mask(out, model)
    tr = M.Trainer(model, bits)
    probe = torch.from_numpy(np.random.default_rng(214).integers(
        256, size=(1, 24, 64, 64), dtype=np.uint8)).cuda()
    if base:
        if (out / "mask.bin").read_bytes() != (previous / "mask.bin").read_bytes():
            raise ValueError("Mask differs from vm-00203")
        before, limits = import_pair(tr, previous / f"LongKnown_s{seed}", frames, draws, seed, probe)
    else:
        path = out / f"Base_s{seed}"
        before = restore(tr, path, mask, probe, frames, draws, seed)
        limits = json.loads((path / "info.json").read_text())["thresholds"]
    info = dict(rule=rule, seed=seed, mask_sha256=mask, first=T.DOMAINS[seed-1], views=list(P.ROUTES),
                block=P.BLOCK, exposure=exposure, begin=P.BRANCH, kind="latent", layout="spare",
                thresholds=limits, stream_sha256=T.digest(frames), draws_sha256=T.digest(draws),
                device=torch.cuda.get_device_name(), torch=str(torch.__version__), cuda=torch.version.cuda,
                config=dict(model=model.cfg, online=dict(steps=len(frames), batch=T.BATCH, watch=1)))
    for route in P.ROUTES:
        (folder / route).mkdir()
    C.json_file(folder / "info.json", info)
    with (folder / "boundaries.jsonl").open("x") as log:
        print(json.dumps(dict(before, elapsed=0.)), file=log, flush=True)
        if base:
            tr.write(folder, P.BRANCH, mask)
            print(run, "restored vm-00203 at", P.BRANCH, "thresholds", limits, flush=True)
        else:
            train(tr, rule, seed, folder, frames, draws, before, limits, probe, log)
    C.save(folder / "training.pt", tr.training(mask))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("out", "previous", "tapes"):
        p.add_argument("--"+arg, type=Path, required=True)
    p.add_argument("--run", choices=P.SPECS, required=True)
    torch.use_deterministic_algorithms(True)
    with torch.cuda.stream(torch.cuda.Stream()):
        run_life(**vars(p.parse_args()))
