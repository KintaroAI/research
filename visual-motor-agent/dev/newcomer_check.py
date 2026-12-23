"""Task 00415. Recount five-way routing and compare saved windows to private AdamW."""
import argparse
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

import tencontest_check as audit
from tencontest_check import require

N, END = 5, 60_000
SAVES = tuple(range(0, END+1, 6000))
FULL = (0, 6000, END)
# In bank order, vm-00391 T4, T6, T8 and T10 at one million ticks.
PARENTS = (
    "7cf99dada5b3710d5f830e438f7f3285ae95b94f61e110047e2e0abd6fe5a910",
    "c94aa521b1e1d137076a5a38d6f20c02c50783dfe7c8cfc62a1e85a3e45e5829",
    "6065b09106ee965c9b62f6b0044a3454f033d0308c8787588e2bd276e4e36f71",
    "3f05942f5333e10f5ecc0b8798a641eb12e17461cf507d1241cd59ce8596a4e6",
)


def stream(out):
    tape = out/"stream"
    meta = json.loads((tape/"inputs.json").read_text())
    frames = np.load(tape/"frames.npy", mmap_mode="r", allow_pickle=False)
    require(frames.shape == (END, 64, 64) and frames.dtype == np.uint8
            and frames.flags.c_contiguous and meta["ticks"] == END
            and meta["visits"] == 30 and meta["visit_ticks"] == 2000
            and meta["order"] == list(audit.WORLDS), "Wrong stream layout")
    digest = hashlib.sha256(frames).hexdigest()
    require(digest == meta["sha256"] and meta["A"]["first"] == 20000
            and meta["A"]["boards"] == 40, "Unexpected stream")
    for world in ("Discs", "Breakout"):
        require(meta[world]["batches"][0]["seed"] == 415
                and meta[world]["retained_matches"] == 0, "Unexpected motion source")
    info = json.loads((out/"Mixed/info.json").read_text())
    expected = dict(n=N, seed=41501, active=2, period=16, lr=3e-5, steps=list(SAVES),
                    frames_sha256=digest, base_sha256=audit.VISION)
    for key, value in expected.items():
        require(info[key] == value, f"Unexpected training metadata for {key}")
    initial = json.loads((out/"Mixed/state_0.json").read_text())
    require(tuple(initial["weights"][:4]) == PARENTS, "Incorrect experienced predictors")
    return frames


def samples(rows, log, frames):
    """Rounding a predicted pixel changes its normalized residual by at most half a level."""
    origins = log["origin"]
    wanted = [i for i, t in enumerate(origins) if i % 10 == 0 or not 160 <= t % 2000 < 1952]
    idx = audit.array(rows, "indices", (len(wanted),), np.int64)
    np.testing.assert_array_equal(idx, np.asarray(wanted, dtype=np.int64), strict=True)
    pixels = audit.array(rows, "pixels", (len(idx), 3, 8, 64, 64), np.uint8)
    result = {}
    for i, image in zip(idx, pixels, strict=True):
        t = origins[i]
        error = (image.astype(float)-frames[t:t+8])/255
        residual = np.concatenate((error, error[:2].mean(0, keepdims=True)))
        rmse = np.sqrt(np.square(residual).mean((1, 2, 3)))
        stored = np.sqrt(np.r_[log["errors"][i], log["mean"][i]].astype(float))
        require((np.abs(rmse-stored) <= .5/255+1e-6).all(), f"Wrong recorded forecast at {t}")
        result[int(i)] = image
    return result


def routing(log, first, end=END):
    # The archived verifier uses a module constant for bank size and a bound default for end.
    with patch.object(audit, "MODELS", N):
        times, pairs, admissions, flips = audit.contests(log, first, end=end)
    writes = audit.assignments(log, times, pairs, end=end)
    return times, pairs, writes, admissions, flips


def trace(out):
    frames = stream(out)
    folder = out/"Mixed"
    with np.load(folder/"calibration.npz", allow_pickle=False) as f:
        calibration = dict(f)
    with np.load(folder/"training.npz", allow_pickle=False) as f:
        log = dict(f)
    with patch.object(audit, "MODELS", N):
        first = audit.calibration(calibration, frames[24:32])
    times, pairs, writes, admissions, flips = routing(log, first)
    with np.load(folder/"samples.npz", allow_pickle=False) as rows:
        log["samples"] = samples(rows, log, frames)
    with patch.multiple(audit, MODELS=N, END=END):
        totals = audit.visits(folder, times, pairs, writes)
        files, idle = audit.checkpoints(folder, times, pairs, writes, saves=SAVES, full=FULL)
    require(len(times) == 3748 and writes.size == 119938, "Wrong number of events")
    print("Verified", len(times), "contests,", admissions, "admissions,", flips,
          "rank changes,", len(log["samples"]), "trio samples and", writes.size, "private updates")
    print("Updates by last target", totals, "unique rows", files, "idle checks", idle, flush=True)
    return frames, calibration, log


def span(log, start):
    """Cover at least 192 ticks and include an admitted challenger's first update if nearby."""
    decisions = log["origin"]+8
    won = (log["ids"][:, 2:3] == log["after"]).any(1)
    nearby = decisions[won & (decisions > start) & (decisions <= start+496)]
    return max(192, int(nearby[0])-start+16) if len(nearby) else 192


def segment(pair, active, tape, start, log):
    """Compare each earned update to per-identity optimizers, including after an admission."""
    import tencontest
    import tencontest_grad as grad

    route = tencontest.Contest(N)
    route.active = active
    width = span(log, start)
    # Replay the seeded queue from zero. For the later window use the full CPU queue
    # audit above to identify the trials, and recompute every forecast and decision.
    with patch.object(grad, "SPAN", width):
        return grad.segment(pair, route, tape, start, start+width, log)


def gradients(folder, vision, frames, calibration, log):
    import torch
    import tencontest as train
    import tencontest_grad as grad

    codec = train.shared_vision.load("cuda", folder=vision)
    frozen = {k: x.cpu().clone() for k, x in codec.state_dict().items()}
    with torch.random.fork_rng(devices=[]):
        torch.set_rng_state(torch.Generator().manual_seed(41501).get_state())
        template = train.C.L.Model(codec.cfg).predictor.eval().requires_grad_(False)
    new = train.M.flat(template.parameters()).cpu().numpy()
    template.cuda()
    for start in FULL[:-1]:
        bank = train.M.Bank(template, N, 2)
        pair = train.Pair(codec, template, bank, graph=True)
        with patch.object(grad, "MODELS", N):
            active = grad.snapshot(folder, start, bank, restore=True)
        tape = torch.from_numpy(frames[max(0, start-31):start+span(log, start)].copy()).cuda()
        if start == 0:
            require(not active and not bank.steps.any() and not bank.rows[:, 1:].any(),
                    "Expected empty private optimizers")
            np.testing.assert_array_equal(bank.rows[-1, 0].cpu().numpy(), new, strict=True)
            # The last block is padded to the same decoder batch size as every contest.
            blocks = [pair.issue(tape[None, :24], ids) for ids in ([0, 1, 2], [3, 4, 0])]
            opening = torch.cat(blocks)[:N]
            np.testing.assert_array_equal(opening.cpu().numpy(), calibration["pixels"], strict=True)
            costs = train.errors(opening, tape[None, 24:32])
            np.testing.assert_array_equal(costs, calibration["errors"], strict=True)
            active = calibration["active"].tolist()
        segment(pair, active, tape, start, log)
        del pair, bank
    train.check_base(codec, frozen)
    print("Verified initial random row, frozen vision, paired forecasts, private moments and clocks")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--vision", type=Path)
    parser.add_argument("--trace-only", action="store_true", help="Run just the CPU trace audit")
    args = parser.parse_args()
    if not args.trace_only and args.vision is None:
        parser.error("--vision is needed for gradient verification")
    frames, calibration, log = trace(args.out)
    if not args.trace_only:
        import torch
        torch.use_deterministic_algorithms(True)
        with torch.cuda.stream(torch.cuda.Stream()):
            gradients(args.out/"Mixed", args.vision, frames, calibration, log)


if __name__ == "__main__":
    main()
