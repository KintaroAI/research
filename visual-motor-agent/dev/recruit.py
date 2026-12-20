"""Task 00219. Give three equal groups a shared two-world past and three possible futures."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

import cadence as C
import cadence_tape as T
import recruit_model as R
import recruit_plan as P
from returns_plan import LENGTH


def stream(tapes, seed, base):
    order = P.visits(seed, base)
    sources = [T.load(tapes, d, seed, length=LENGTH)[0] for d in T.DOMAINS]
    if not base:
        from orbit import tape
        sources.append(tape(seed))
    offsets = [0] * len(sources)
    frames = np.empty((P.BLOCK * len(order), 64, 64), np.uint8)
    for block, which in enumerate(order):
        lo = offsets[which]
        frames[block*P.BLOCK:(block+1)*P.BLOCK] = sources[which][lo:lo+P.BLOCK]
        offsets[which] += P.BLOCK
    expected = [120000, 120000] if base else [154000, 154000, 32000]
    if offsets != expected:
        raise RuntimeError("Unexpected exposures")
    return frames, offsets


def signature(tr, tick, probe):
    return dict(step=tick, updates=tr.count, halves=[tr.signature(i) for i in range(3)],
                forecasts=tr.probe(probe))


def restore(tr, path, mask, probe, frames, draws, seed):
    info = json.loads((path / "info.json").read_text())
    if (info["seed"] != seed or info["rule"] != "Base" or info["mask_sha256"] != mask
            or info["config"]["model"] != tr.model.cfg
            or info["stream_sha256"] != T.digest(frames[:P.BRANCH])
            or info["draws_sha256"] != T.digest(draws[:P.BRANCH-31])):
        raise ValueError("Incompatible training history")
    tr.restore(torch.load(path / "training.pt", weights_only=True, map_location="cuda"), mask)
    before = json.loads((path / "boundaries.jsonl").read_text().splitlines()[-1])
    actual = signature(tr, P.BRANCH, probe)
    if tr.halves[2].clock or any(before[k] != v for k, v in actual.items()):
        raise ValueError("Base model or spare group changed at restoration")
    return actual


def validate(before, after, decisions):
    for k in range(3):
        steps = int((decisions == k).any(axis=1).sum())
        old, new = before["halves"][k], after["halves"][k]
        if old["step"] + steps != new["step"]:
            raise ValueError("Clock mismatch")
        if not steps and (old != new or before["forecasts"][k] != after["forecasts"][k]):
            raise ValueError("Idle group changed")


def run_life(out, tapes, run):
    rule, seed = P.SPECS[run]
    base = rule == "Base"
    folder = out / run
    if any(folder.iterdir()):
        raise FileExistsError("Use an empty output folder")
    frames, exposure = stream(tapes, seed, base)
    draws = T.draws(seed, len(frames))
    offset = 0 if base else P.BRANCH-31
    origins = draws[offset:]
    np.testing.assert_array_equal(origins[:, 0], np.arange(offset, len(draws)))
    if np.any(origins > origins[:, :1]):
        raise ValueError("Replay from the future")
    # Labels exist only in the supplied-label arms.
    labels = P.labels(origins, seed, base) if rule in ("Base", "Known") else None
    policy = P.Hunger() if rule == "Hunger" else None
    windows = torch.from_numpy(frames).cuda().unfold(0, T.WIDTH, 1).movedim(-1, 1)
    indices = torch.from_numpy(origins).cuda()
    torch.manual_seed(seed)
    model = C.L.Model(C.MODEL).cuda()
    ids, mask = R.load_mask(out, model)
    tr = R.Trainer(model, ids)
    probe = torch.from_numpy(np.random.default_rng(219).integers(
        256, size=(1, 24, 64, 64), dtype=np.uint8)).cuda()
    if base:
        before = signature(tr, 0, probe)
    else:
        before = restore(tr, out / f"Base_s{seed}", mask, probe, frames, draws, seed)
    info = dict(rule=rule, seed=seed, mask_sha256=mask, first=T.DOMAINS[seed-1], views=list(P.ROUTES),
                block=P.BLOCK, exposure=exposure, begin=before["step"], kind="latent",
                stream_sha256=T.digest(frames), draws_sha256=T.digest(draws),
                device=torch.cuda.get_device_name(), torch=str(torch.__version__), cuda=torch.version.cuda,
                config=dict(model=model.cfg, online=dict(steps=len(frames), batch=T.BATCH, watch=1)))
    for route in P.ROUTES:
        (folder / route).mkdir()
    C.json_file(folder / "info.json", info)
    choices = np.empty_like(origins, dtype=np.int8)
    actions = np.zeros(len(origins), dtype=np.uint8)
    if not base:
        errors = torch.empty((*choices.shape, 3), device="cuda", dtype=torch.int64)
    begin = time.monotonic()
    left = 0
    with (folder / "boundaries.jsonl").open("x") as log:
        print(json.dumps(dict(before, elapsed=0.)), file=log, flush=True)
        for i in range(len(origins)):
            tick = i + offset + T.WIDTH
            batch = windows.index_select(0, indices[i])
            if not base:
                raw, error = tr.assign(batch)
                errors[i].copy_(error)
            if labels is not None:
                choices[i] = labels[i]
            elif policy is not None and tick <= P.WITHDRAW:
                choices[i], actions[i] = policy.choose(raw.cpu().numpy())
            else:
                choices[i] = raw.cpu().numpy()
            tr.learn(batch, choices[i])
            if tick % P.BLOCK:
                continue
            after = signature(tr, tick, probe)
            validate(before, after, choices[left:i+1])
            if base and tr.halves[2].clock:
                raise ValueError("Spare received an update")
            if rule == "Plain" or (rule == "Hunger" and tick > P.WITHDRAW):
                np.testing.assert_array_equal(choices[left:i+1], errors[left:i+1].argmin(2).cpu().numpy())
            elapsed = time.monotonic() - begin
            print(json.dumps(dict(after, elapsed=elapsed)), file=log, flush=True)
            print(run, tick, f"{(tick-info['begin'])/elapsed:.2f} tps", "clocks",
                  [h.clock for h in tr.halves], flush=True)
            if tick in ((P.BRANCH,) if base else P.CHECKPOINTS):
                tr.write(folder, tick, mask)
            before, left = after, i+1
    extras = {} if base else {"error": errors.cpu().numpy()}
    np.savez_compressed(folder / "events.npz", starts=origins, choice=choices, action=actions, **extras)
    C.save(folder / "training.pt", tr.training(mask))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--tapes", type=Path, required=True)
    p.add_argument("--run", choices=P.SPECS, required=True)
    torch.use_deterministic_algorithms(True)
    with torch.cuda.stream(torch.cuda.Stream()):
        run_life(**vars(p.parse_args()))
